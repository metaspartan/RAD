use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AudioArch {
    LibraTts,
    Qwen3Tts,
    VoxCpm2,
    FishDrama3,
    Kokoro82M,
    OmniVoice,
    Chatterbox,
    VibeVoice,
    YuE2,
    MiniMaxMusic3,
    StableAudio3,
    MagentaRealtime2,
    MagentaRealtime3,
    AceStep15,
    AceMusicFlash,
    HeartMuLa,
    DiffRhythm2,
    Haru4B,
    SophonRealtime2,
    FishRealtime1Mini,
}

impl AudioArch {
    pub fn id(self) -> &'static str {
        match self {
            Self::LibraTts => "libra-tts",
            Self::Qwen3Tts => "qwen3-tts",
            Self::VoxCpm2 => "voxcpm2",
            Self::FishDrama3 => "fish-drama-3",
            Self::Kokoro82M => "kokoro-82m",
            Self::OmniVoice => "omnivoice",
            Self::Chatterbox => "chatterbox",
            Self::VibeVoice => "vibevoice-1.5b",
            Self::YuE2 => "yue2-3b",
            Self::MiniMaxMusic3 => "minimax-music3",
            Self::StableAudio3 => "stable-audio-3-medium",
            Self::MagentaRealtime2 => "magenta-realtime-2",
            Self::MagentaRealtime3 => "magenta-realtime-3",
            Self::AceStep15 => "ace-step-1.5",
            Self::AceMusicFlash => "ace-music-v1-flash",
            Self::HeartMuLa => "heartmula-3b",
            Self::DiffRhythm2 => "diffrhythm2",
            Self::Haru4B => "haru-4b",
            Self::SophonRealtime2 => "sophon-realtime-v2-29b",
            Self::FishRealtime1Mini => "realtime1-mini-thinker",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AudioModality {
    Speech,
    Music,
    AudioSfx,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AudioFormat {
    Wav,
    Pcm16,
    PcmF32,
}

impl AudioFormat {
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.unwrap_or("wav").trim().to_ascii_lowercase().as_str() {
            "pcm" | "pcm16" | "s16le" => Self::Pcm16,
            "f32" | "pcm_f32" | "float" => Self::PcmF32,
            _ => Self::Wav,
        }
    }

    pub fn content_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Pcm16 | Self::PcmF32 => "audio/pcm",
        }
    }

    pub fn ext(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Pcm16 | Self::PcmF32 => "pcm",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioConfig {
    pub arch: AudioArch,
    pub modality: AudioModality,
    pub name: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub frame_rate: f32,
    pub num_codebooks: usize,
    pub codebook_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub pred_layers: usize,
    pub pred_hidden: usize,
    pub pred_intermediate: usize,
    pub pred_heads: usize,
    pub pred_kv_heads: usize,
    pub pred_vocab: usize,
    pub talker_vocab: usize,
    pub latent_dim: usize,
    pub patch_size: usize,
    pub default_steps: usize,
    pub default_guidance: f32,
    pub timestep_shift: f32,
    pub max_frames: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub voices: HashMap<String, i32>,
    pub languages: HashMap<String, i32>,
    pub styles: HashMap<String, String>,
    pub default_voice: String,
    pub default_language: String,
}

impl AudioConfig {
    pub fn arch_name(&self) -> &'static str {
        match self.arch {
            AudioArch::LibraTts => "libra-tts",
            AudioArch::Qwen3Tts => "qwen3-tts",
            AudioArch::VoxCpm2 => "voxcpm2",
            AudioArch::FishDrama3 => "fish-drama-3",
            AudioArch::Kokoro82M => "kokoro-82m",
            AudioArch::OmniVoice => "omnivoice",
            AudioArch::Chatterbox => "chatterbox",
            AudioArch::VibeVoice => "vibevoice",
            AudioArch::YuE2 => "yue2-3b",
            AudioArch::MiniMaxMusic3 => "minimax-music3",
            AudioArch::StableAudio3 => "stable-audio-3",
            AudioArch::MagentaRealtime2 => "magenta-realtime-2",
            AudioArch::MagentaRealtime3 => "magenta-realtime-3",
            AudioArch::AceStep15 => "ace-step-1.5",
            AudioArch::AceMusicFlash => "ace-music-v1-flash",
            AudioArch::HeartMuLa => "heartmula",
            AudioArch::DiffRhythm2 => "diffrhythm2",
            AudioArch::Haru4B => "haru-4b",
            AudioArch::SophonRealtime2 => "sophon-realtime-v2-29b",
            AudioArch::FishRealtime1Mini => "realtime1-mini-thinker",
        }
    }

    pub fn for_arch(arch: AudioArch) -> Self {
        let mut voices = HashMap::new();
        let mut languages = HashMap::new();
        let mut styles = HashMap::new();
        match arch {
            AudioArch::LibraTts => {
                for (k, v) in [
                    ("nina", 3062), ("sofia", 3063), ("aliya", 3064), ("omar", 3067),
                    ("jon", 3068), ("bob", 3069), ("maya", 3070), ("sam", 3071),
                ] {
                    voices.insert(k.to_string(), v);
                }
                for (k, v) in [
                    ("en", 2050), ("english", 2050), ("hi", 2051), ("pa", 2052),
                    ("de", 2053), ("es", 2054), ("zh", 2055), ("ar", 2056),
                    ("ja", 2058), ("fr", 2061), ("ko", 2064), ("ru", 2069),
                    ("it", 2070), ("pt", 2071),
                ] {
                    languages.insert(k.to_string(), v);
                }
                for (k, v) in [
                    ("neutral", "Speak clearly in a natural neutral tone."),
                    ("warm", "Speak in a warm, friendly, conversational tone."),
                    ("excited", "Speak with bright energy and enthusiasm."),
                    ("calm", "Speak slowly in a calm, soothing voice."),
                    ("whisper", "Speak softly in an intimate whisper."),
                ] {
                    styles.insert(k.to_string(), v.to_string());
                }
                Self {
                    arch,
                    modality: AudioModality::Speech,
                    name: "Libra-TTS".to_string(),
                    sample_rate: 24000,
                    channels: 1,
                    frame_rate: 12.5,
                    num_codebooks: 16,
                    codebook_size: 2048,
                    hidden_size: 2048,
                    intermediate_size: 6144,
                    num_layers: 14,
                    num_heads: 16,
                    num_kv_heads: 8,
                    head_dim: 128,
                    pred_layers: 5,
                    pred_hidden: 1024,
                    pred_intermediate: 3072,
                    pred_heads: 16,
                    pred_kv_heads: 8,
                    pred_vocab: 2048,
                    talker_vocab: 3072,
                    latent_dim: 256,
                    patch_size: 1,
                    default_steps: 1,
                    default_guidance: 1.0,
                    timestep_shift: 1.0,
                    max_frames: 1200,
                    rope_theta: 1_000_000.0,
                    rms_eps: 1e-6,
                    voices,
                    languages,
                    styles,
                    default_voice: "nina".to_string(),
                    default_language: "en".to_string(),
                }
            }
            AudioArch::Qwen3Tts => {
                for (k, v) in [
                    ("serena", 3066), ("vivian", 3065), ("uncle_fu", 3010),
                    ("ryan", 3061), ("aiden", 2861), ("ono_anna", 2873),
                    ("sohee", 2864), ("eric", 2875), ("dylan", 2878),
                ] {
                    voices.insert(k.to_string(), v);
                }
                for (k, v) in [
                    ("en", 2050), ("english", 2050), ("de", 2053), ("es", 2054),
                    ("zh", 2055), ("chinese", 2055), ("ja", 2058), ("fr", 2061),
                    ("ko", 2064), ("ru", 2069), ("it", 2070), ("pt", 2071),
                ] {
                    languages.insert(k.to_string(), v);
                }
                Self {
                    arch,
                    modality: AudioModality::Speech,
                    name: "Qwen3-TTS-12Hz".to_string(),
                    sample_rate: 24000,
                    channels: 1,
                    frame_rate: 12.5,
                    num_codebooks: 16,
                    codebook_size: 2048,
                    hidden_size: 2048,
                    intermediate_size: 6144,
                    num_layers: 28,
                    num_heads: 16,
                    num_kv_heads: 8,
                    head_dim: 128,
                    pred_layers: 5,
                    pred_hidden: 1024,
                    pred_intermediate: 3072,
                    pred_heads: 16,
                    pred_kv_heads: 8,
                    pred_vocab: 2048,
                    talker_vocab: 3072,
                    latent_dim: 256,
                    patch_size: 1,
                    default_steps: 1,
                    default_guidance: 1.0,
                    timestep_shift: 1.0,
                    max_frames: 2048,
                    rope_theta: 1_000_000.0,
                    rms_eps: 1e-6,
                    voices,
                    languages,
                    styles,
                    default_voice: "serena".to_string(),
                    default_language: "en".to_string(),
                }
            }
            AudioArch::VoxCpm2 => Self {
                arch,
                modality: AudioModality::Speech,
                name: "VoxCPM2".to_string(),
                sample_rate: 48000,
                channels: 1,
                frame_rate: 25.0,
                num_codebooks: 0,
                codebook_size: 0,
                hidden_size: 2048,
                intermediate_size: 6144,
                num_layers: 28,
                num_heads: 16,
                num_kv_heads: 2,
                head_dim: 128,
                pred_layers: 8,
                pred_hidden: 1024,
                pred_intermediate: 4096,
                pred_heads: 16,
                pred_kv_heads: 2,
                pred_vocab: 0,
                talker_vocab: 73448,
                latent_dim: 64,
                patch_size: 4,
                default_steps: 10,
                default_guidance: 2.0,
                timestep_shift: 1.0,
                max_frames: 1500,
                rope_theta: 10_000.0,
                rms_eps: 1e-5,
                voices,
                languages,
                styles,
                default_voice: "default".to_string(),
                default_language: "en".to_string(),
            },
            AudioArch::FishDrama3 => {
                for i in 0..16 {
                    voices.insert(format!("speaker:{i}"), i);
                }
                Self {
                    arch,
                    modality: AudioModality::Speech,
                    name: "FishAudio-Drama-3".to_string(),
                    sample_rate: 44100,
                    channels: 1,
                    frame_rate: 21.533203,
                    num_codebooks: 10,
                    codebook_size: 4096,
                    hidden_size: 2048,
                    intermediate_size: 512,
                    num_layers: 40,
                    num_heads: 16,
                    num_kv_heads: 2,
                    head_dim: 256,
                    pred_layers: 4,
                    pred_hidden: 2048,
                    pred_intermediate: 6144,
                    pred_heads: 16,
                    pred_kv_heads: 2,
                    pred_vocab: 4096,
                    talker_vocab: 252288,
                    latent_dim: 1024,
                    patch_size: 1,
                    default_steps: 1,
                    default_guidance: 1.0,
                    timestep_shift: 1.0,
                    max_frames: 4096,
                    rope_theta: 10_000_000.0,
                    rms_eps: 1e-6,
                    voices,
                    languages,
                    styles,
                    default_voice: "speaker:0".to_string(),
                    default_language: "en".to_string(),
                }
            }
            AudioArch::Kokoro82M => {
                for (i, v) in ["af_heart", "af_bella", "af_sarah", "am_adam", "am_michael", "bf_emma", "bm_george"].iter().enumerate() {
                    voices.insert((*v).to_string(), i as i32);
                }
                Self {
                    arch,
                    modality: AudioModality::Speech,
                    name: "Kokoro-82M".to_string(),
                    sample_rate: 24000,
                    channels: 1,
                    frame_rate: 40.0,
                    num_codebooks: 0,
                    codebook_size: 0,
                    hidden_size: 512,
                    intermediate_size: 2048,
                    num_layers: 12,
                    num_heads: 12,
                    num_kv_heads: 12,
                    head_dim: 64,
                    pred_layers: 0,
                    pred_hidden: 0,
                    pred_intermediate: 0,
                    pred_heads: 0,
                    pred_kv_heads: 0,
                    pred_vocab: 0,
                    talker_vocab: 178,
                    latent_dim: 128,
                    patch_size: 1,
                    default_steps: 1,
                    default_guidance: 1.0,
                    timestep_shift: 1.0,
                    max_frames: 2048,
                    rope_theta: 10_000.0,
                    rms_eps: 1e-5,
                    voices,
                    languages,
                    styles,
                    default_voice: "af_heart".to_string(),
                    default_language: "en".to_string(),
                }
            }
            AudioArch::OmniVoice => Self {
                arch,
                modality: AudioModality::Speech,
                name: "OmniVoice".to_string(),
                sample_rate: 24000,
                channels: 1,
                frame_rate: 25.0,
                num_codebooks: 8,
                codebook_size: 1024,
                hidden_size: 1024,
                intermediate_size: 3072,
                num_layers: 28,
                num_heads: 16,
                num_kv_heads: 8,
                head_dim: 128,
                pred_layers: 0,
                pred_hidden: 0,
                pred_intermediate: 0,
                pred_heads: 0,
                pred_kv_heads: 0,
                pred_vocab: 1025,
                talker_vocab: 8200,
                latent_dim: 128,
                patch_size: 1,
                default_steps: 16,
                default_guidance: 2.0,
                timestep_shift: 1.0,
                max_frames: 2048,
                rope_theta: 1_000_000.0,
                rms_eps: 1e-6,
                voices,
                languages,
                styles,
                default_voice: "default".to_string(),
                default_language: "en".to_string(),
            },
            AudioArch::Chatterbox => Self {
                arch,
                modality: AudioModality::Speech,
                name: "Chatterbox".to_string(),
                sample_rate: 24000,
                channels: 1,
                frame_rate: 25.0,
                num_codebooks: 1,
                codebook_size: 8194,
                hidden_size: 1024,
                intermediate_size: 4096,
                num_layers: 30,
                num_heads: 16,
                num_kv_heads: 16,
                head_dim: 64,
                pred_layers: 0,
                pred_hidden: 0,
                pred_intermediate: 0,
                pred_heads: 0,
                pred_kv_heads: 0,
                pred_vocab: 8194,
                talker_vocab: 8194,
                latent_dim: 80,
                patch_size: 1,
                default_steps: 10,
                default_guidance: 0.5,
                timestep_shift: 1.0,
                max_frames: 2048,
                rope_theta: 10_000.0,
                rms_eps: 1e-5,
                voices,
                languages,
                styles,
                default_voice: "default".to_string(),
                default_language: "en".to_string(),
            },
            AudioArch::VibeVoice => Self {
                arch,
                modality: AudioModality::Speech,
                name: "VibeVoice-1.5B".to_string(),
                sample_rate: 24000,
                channels: 1,
                frame_rate: 7.5,
                num_codebooks: 0,
                codebook_size: 0,
                hidden_size: 1536,
                intermediate_size: 8960,
                num_layers: 28,
                num_heads: 12,
                num_kv_heads: 2,
                head_dim: 128,
                pred_layers: 4,
                pred_hidden: 1536,
                pred_intermediate: 4096,
                pred_heads: 12,
                pred_kv_heads: 2,
                pred_vocab: 0,
                talker_vocab: 151936,
                latent_dim: 64,
                patch_size: 1,
                default_steps: 20,
                default_guidance: 1.3,
                timestep_shift: 1.0,
                max_frames: 4096,
                rope_theta: 1_000_000.0,
                rms_eps: 1e-6,
                voices,
                languages,
                styles,
                default_voice: "speaker0".to_string(),
                default_language: "en".to_string(),
            },
            AudioArch::YuE2 => Self {
                arch,
                modality: AudioModality::Music,
                name: "YuE2-3B".to_string(),
                sample_rate: 48000,
                channels: 2,
                frame_rate: 25.0,
                num_codebooks: 1,
                codebook_size: 16384,
                hidden_size: 2048,
                intermediate_size: 6144,
                num_layers: 28,
                num_heads: 16,
                num_kv_heads: 8,
                head_dim: 128,
                pred_layers: 0,
                pred_hidden: 0,
                pred_intermediate: 0,
                pred_heads: 0,
                pred_kv_heads: 0,
                pred_vocab: 0,
                talker_vocab: 184704,
                latent_dim: 64,
                patch_size: 1,
                default_steps: 16,
                default_guidance: 2.0,
                timestep_shift: 1.0,
                max_frames: 7500,
                rope_theta: 1_000_000.0,
                rms_eps: 1e-6,
                voices,
                languages,
                styles,
                default_voice: "vocal".to_string(),
                default_language: "en".to_string(),
            },
            AudioArch::MiniMaxMusic3 => Self {
                arch,
                modality: AudioModality::Music,
                name: "MiniMax-Music3".to_string(),
                sample_rate: 44100,
                channels: 2,
                frame_rate: 25.0,
                num_codebooks: 8,
                codebook_size: 16384,
                hidden_size: 4096,
                intermediate_size: 12288,
                num_layers: 36,
                num_heads: 32,
                num_kv_heads: 8,
                head_dim: 128,
                pred_layers: 4,
                pred_hidden: 4096,
                pred_intermediate: 6144,
                pred_heads: 16,
                pred_kv_heads: 16,
                pred_vocab: 1024,
                talker_vocab: 200000,
                latent_dim: 128,
                patch_size: 1,
                default_steps: 30,
                default_guidance: 1.7,
                timestep_shift: 1.0,
                max_frames: 7500,
                rope_theta: 1_000_000.0,
                rms_eps: 1e-6,
                voices,
                languages,
                styles,
                default_voice: "vocal".to_string(),
                default_language: "en".to_string(),
            },
            AudioArch::StableAudio3 => Self {
                arch,
                modality: AudioModality::AudioSfx,
                name: "Stable-Audio-3-Medium".to_string(),
                sample_rate: 44100,
                channels: 2,
                frame_rate: 44100.0 / 4096.0,
                num_codebooks: 0,
                codebook_size: 0,
                hidden_size: 1536,
                intermediate_size: 6144,
                num_layers: 24,
                num_heads: 24,
                num_kv_heads: 24,
                head_dim: 64,
                pred_layers: 0,
                pred_hidden: 768,
                pred_intermediate: 0,
                pred_heads: 0,
                pred_kv_heads: 0,
                pred_vocab: 0,
                talker_vocab: 0,
                latent_dim: 256,
                patch_size: 1,
                default_steps: 8,
                default_guidance: 1.0,
                timestep_shift: 1.0,
                max_frames: 4096,
                rope_theta: 10_000.0,
                rms_eps: 1e-6,
                voices,
                languages,
                styles,
                default_voice: "stereo".to_string(),
                default_language: "en".to_string(),
            },
            AudioArch::MagentaRealtime2 => Self {
                arch,
                modality: AudioModality::Music,
                name: "Magenta-Realtime-2".to_string(),
                sample_rate: 48000,
                channels: 2,
                frame_rate: 25.0,
                num_codebooks: 12,
                codebook_size: 1024,
                hidden_size: 1024,
                intermediate_size: 4096,
                num_layers: 20,
                num_heads: 16,
                num_kv_heads: 8,
                head_dim: 128,
                pred_layers: 4,
                pred_hidden: 1024,
                pred_intermediate: 4096,
                pred_heads: 8,
                pred_kv_heads: 8,
                pred_vocab: 1024,
                talker_vocab: 1024,
                latent_dim: 128,
                patch_size: 1,
                default_steps: 1,
                default_guidance: 1.5,
                timestep_shift: 1.0,
                max_frames: 3000,
                rope_theta: 10_000.0,
                rms_eps: 1e-6,
                voices,
                languages,
                styles,
                default_voice: "realtime".to_string(),
                default_language: "en".to_string(),
            },
            AudioArch::AceStep15 => Self {
                arch,
                modality: AudioModality::Music,
                name: "ACE-Step-1.5".to_string(),
                sample_rate: 48000,
                channels: 2,
                frame_rate: 25.0,
                num_codebooks: 0,
                codebook_size: 0,
                hidden_size: 2048,
                intermediate_size: 6144,
                num_layers: 24,
                num_heads: 16,
                num_kv_heads: 8,
                head_dim: 128,
                pred_layers: 0,
                pred_hidden: 0,
                pred_intermediate: 0,
                pred_heads: 0,
                pred_kv_heads: 0,
                pred_vocab: 0,
                talker_vocab: 0,
                latent_dim: 64,
                patch_size: 2,
                default_steps: 8,
                default_guidance: 3.0,
                timestep_shift: 3.0,
                max_frames: 15000,
                rope_theta: 1_000_000.0,
                rms_eps: 1e-6,
                voices,
                languages,
                styles,
                default_voice: "vocal".to_string(),
                default_language: "en".to_string(),
            },
            AudioArch::AceMusicFlash => Self {
                arch,
                modality: AudioModality::Music,
                name: "ACE-Music-V1-Flash".to_string(),
                sample_rate: 48000,
                channels: 2,
                frame_rate: 25.0,
                num_codebooks: 1,
                codebook_size: 32768,
                hidden_size: 2048,
                intermediate_size: 6144,
                num_layers: 24,
                num_heads: 8,
                num_kv_heads: 2,
                head_dim: 256,
                pred_layers: 5,
                pred_hidden: 2048,
                pred_intermediate: 6144,
                pred_heads: 16,
                pred_kv_heads: 8,
                pred_vocab: 32768,
                talker_vocab: 281088,
                latent_dim: 64,
                patch_size: 1,
                default_steps: 15,
                default_guidance: 1.0,
                timestep_shift: 1.0,
                max_frames: 15000,
                rope_theta: 10_000_000.0,
                rms_eps: 1e-6,
                voices,
                languages,
                styles,
                default_voice: "vocal".to_string(),
                default_language: "en".to_string(),
            },
            AudioArch::HeartMuLa => Self {
                arch,
                modality: AudioModality::Music,
                name: "HeartMuLa-3B".to_string(),
                sample_rate: 48000,
                channels: 2,
                frame_rate: 12.5,
                num_codebooks: 8,
                codebook_size: 8192,
                hidden_size: 3072,
                intermediate_size: 8192,
                num_layers: 28,
                num_heads: 24,
                num_kv_heads: 8,
                head_dim: 128,
                pred_layers: 3,
                pred_hidden: 1024,
                pred_intermediate: 3072,
                pred_heads: 8,
                pred_kv_heads: 8,
                pred_vocab: 8192,
                talker_vocab: 128256,
                latent_dim: 128,
                patch_size: 1,
                default_steps: 1,
                default_guidance: 1.5,
                timestep_shift: 1.0,
                max_frames: 3750,
                rope_theta: 500_000.0,
                rms_eps: 1e-5,
                voices,
                languages,
                styles,
                default_voice: "vocal".to_string(),
                default_language: "en".to_string(),
            },
            AudioArch::DiffRhythm2 => Self {
                arch,
                modality: AudioModality::Music,
                name: "DiffRhythm2".to_string(),
                sample_rate: 48000,
                channels: 2,
                frame_rate: 5.0,
                num_codebooks: 0,
                codebook_size: 0,
                hidden_size: 2048,
                intermediate_size: 8192,
                num_layers: 16,
                num_heads: 16,
                num_kv_heads: 16,
                head_dim: 128,
                pred_layers: 0,
                pred_hidden: 512,
                pred_intermediate: 0,
                pred_heads: 0,
                pred_kv_heads: 0,
                pred_vocab: 0,
                talker_vocab: 1000,
                latent_dim: 64,
                patch_size: 10,
                default_steps: 16,
                default_guidance: 2.0,
                timestep_shift: 1.0,
                max_frames: 1500,
                rope_theta: 10_000.0,
                rms_eps: 1e-6,
                voices,
                languages,
                styles,
                default_voice: "vocal".to_string(),
                default_language: "en".to_string(),
            },
            AudioArch::MagentaRealtime3 => Self {
                arch,
                modality: AudioModality::Music,
                name: "Magenta-RealTime-3".to_string(),
                sample_rate: 48000,
                channels: 2,
                frame_rate: 25.0,
                num_codebooks: 16,
                codebook_size: 1024,
                hidden_size: 3072,
                intermediate_size: 8192,
                num_layers: 24,
                num_heads: 24,
                num_kv_heads: 8,
                head_dim: 128,
                pred_layers: 6,
                pred_hidden: 1024,
                pred_intermediate: 4096,
                pred_heads: 8,
                pred_kv_heads: 8,
                pred_vocab: 1024,
                talker_vocab: 12294,
                latent_dim: 64,
                patch_size: 50,
                default_steps: 1,
                default_guidance: 1.5,
                timestep_shift: 1.0,
                max_frames: 1500,
                rope_theta: 10_000.0,
                rms_eps: 1e-6,
                voices,
                languages,
                styles,
                default_voice: "ambient".to_string(),
                default_language: "en".to_string(),
            },
            AudioArch::Haru4B => {
                voices.insert("haru".to_string(), 0);
                voices.insert("natural".to_string(), 1);
                languages.insert("en".to_string(), 0);
                languages.insert("ja".to_string(), 1);
                Self {
                    arch,
                    modality: AudioModality::Speech,
                    name: "Haru-4B".to_string(),
                    sample_rate: 24000,
                    channels: 1,
                    frame_rate: 7.5,
                    num_codebooks: 0,
                    codebook_size: 0,
                    hidden_size: 2560,
                    intermediate_size: 9216,
                    num_layers: 32,
                    num_heads: 16,
                    num_kv_heads: 4,
                    head_dim: 256,
                    pred_layers: 4,
                    pred_hidden: 2560,
                    pred_intermediate: 9216,
                    pred_heads: 16,
                    pred_kv_heads: 4,
                    pred_vocab: 0,
                    talker_vocab: 248320,
                    latent_dim: 64,
                    patch_size: 1,
                    default_steps: 1,
                    default_guidance: 1.5,
                    timestep_shift: 1.0,
                    max_frames: 900,
                    rope_theta: 10_000_000.0,
                    rms_eps: 1e-6,
                    voices,
                    languages,
                    styles,
                    default_voice: "haru".to_string(),
                    default_language: "en".to_string(),
                }
            }
            AudioArch::SophonRealtime2 => {
                for (k, v) in [
                    ("sophon", 3066), ("serena", 3066), ("vivian", 3065), ("ryan", 3061), ("aiden", 2861),
                ] {
                    voices.insert(k.to_string(), v);
                }
                languages.insert("en".to_string(), 2050);
                languages.insert("zh".to_string(), 2055);
                Self {
                    arch,
                    modality: AudioModality::Speech,
                    name: "Sophon-Realtime-v2-29B".to_string(),
                    sample_rate: 24000,
                    channels: 1,
                    frame_rate: 12.5,
                    num_codebooks: 16,
                    codebook_size: 2048,
                    hidden_size: 5120,
                    intermediate_size: 17408,
                    num_layers: 64,
                    num_heads: 40,
                    num_kv_heads: 8,
                    head_dim: 128,
                    pred_layers: 28,
                    pred_hidden: 2048,
                    pred_intermediate: 6144,
                    pred_heads: 16,
                    pred_kv_heads: 8,
                    pred_vocab: 2048,
                    talker_vocab: 3072,
                    latent_dim: 256,
                    patch_size: 1,
                    default_steps: 1,
                    default_guidance: 1.0,
                    timestep_shift: 1.0,
                    max_frames: 2048,
                    rope_theta: 1_000_000.0,
                    rms_eps: 1e-6,
                    voices,
                    languages,
                    styles,
                    default_voice: "sophon".to_string(),
                    default_language: "en".to_string(),
                }
            }
            AudioArch::FishRealtime1Mini => {
                for (k, v) in [("default", 0), ("en", 1), ("zh", 2)] {
                    voices.insert(k.to_string(), v);
                }
                for (k, v) in [("en", 0), ("english", 0), ("zh", 1), ("chinese", 1)] {
                    languages.insert(k.to_string(), v);
                }
                Self {
                    arch,
                    modality: AudioModality::Speech,
                    name: "FishAudio-Realtime1-Mini-Thinker".to_string(),
                    sample_rate: 24000,
                    channels: 1,
                    frame_rate: 13.0,
                    num_codebooks: 0,
                    codebook_size: 4096,
                    hidden_size: 2048,
                    intermediate_size: 512,
                    num_layers: 40,
                    num_heads: 16,
                    num_kv_heads: 4,
                    head_dim: 256,
                    pred_layers: 0,
                    pred_hidden: 1280,
                    pred_intermediate: 5120,
                    pred_heads: 20,
                    pred_kv_heads: 20,
                    pred_vocab: 0,
                    talker_vocab: 252195,
                    latent_dim: 128,
                    patch_size: 1,
                    default_steps: 1,
                    default_guidance: 1.0,
                    timestep_shift: 1.0,
                    max_frames: 2048,
                    rope_theta: 10_000.0,
                    rms_eps: 1e-6,
                    voices,
                    languages,
                    styles,
                    default_voice: "default".to_string(),
                    default_language: "en".to_string(),
                }
            }
        }
    }

    pub fn detect_from_dir(path: &Path) -> Result<Self> {
        let base = if path.is_file() {
            path.parent().unwrap_or(path)
        } else {
            path
        };
        let cfg_path = base.join("config.json");
        let mc_path = base.join("model_config.json");
        let idx_path = base.join("model_index.json");
        let json_val: Option<serde_json::Value> = [&cfg_path, &mc_path, &idx_path]
            .iter()
            .find_map(|p| std::fs::read_to_string(p).ok().and_then(|s| serde_json::from_str(&s).ok()));

        let path_low = path.to_string_lossy().to_ascii_lowercase();
        let arch = if let Some(ref v) = json_val {
            let mt = v["model_type"].as_str().unwrap_or("").to_ascii_lowercase();
            let ar = v["architecture"].as_str().unwrap_or("").to_ascii_lowercase();
            let cls = v["architectures"]
                .as_array()
                .and_then(|a| a.first())
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let mname = v["model"].as_str().unwrap_or("").to_ascii_lowercase();
            if mname.contains("ace-music") || (base.join("lm").is_dir() && base.join("dit").is_dir() && base.join("decoder").is_dir()) {
                AudioArch::AceMusicFlash
            } else if mt == "haru" || cls.contains("haru") {
                AudioArch::Haru4B
            } else if mt == "sophon_realtime" || cls.contains("sophonrealtime") || (base.join("thinker").is_dir() && base.join("talker").is_dir()) {
                AudioArch::SophonRealtime2
            } else if mt == "libra-tts" || mt == "libra_tts" {
                AudioArch::LibraTts
            } else if mt == "qwen3_tts" || cls.contains("qwen3tts") {
                AudioArch::Qwen3Tts
            } else if ar == "voxcpm2" || mt == "voxcpm2" || base.join("audiovae.pth").is_file() {
                AudioArch::VoxCpm2
            } else if (mt == "fish_omni" || cls.contains("fishomni")) && (v.get("audio_encoder_config").is_some() || path_low.contains("realtime1")) && !base.join("codec.pth").is_file() {
                AudioArch::FishRealtime1Mini
            } else if mt == "fish_omni" || cls.contains("fishomni") || base.join("codec.pth").is_file() {
                AudioArch::FishDrama3
            } else if mt == "yue2" || cls.contains("yue2") {
                AudioArch::YuE2
            } else if cls.contains("minimaxmusic3") || mt.contains("minimax_music") {
                AudioArch::MiniMaxMusic3
            } else if mt == "diffusion_cond_inpaint" || mt == "diffusion_cond" || mc_path.is_file() {
                AudioArch::StableAudio3
            } else if mt == "acestep" || cls.contains("acestep") {
                AudioArch::AceStep15
            } else if mt == "omnivoice" || cls.contains("omnivoice") {
                AudioArch::OmniVoice
            } else if cls.contains("vibevoice") || mt.contains("vibevoice") {
                AudioArch::VibeVoice
            } else if v.get("block_size").is_some() && v.get("mel_dim").is_some() {
                AudioArch::DiffRhythm2
            } else if v.get("istftnet").is_some() || base.join("kokoro-v1_0.pth").is_file() {
                AudioArch::Kokoro82M
            } else {
                Self::detect_from_path_hint(&path_low, base)
            }
        } else {
            Self::detect_from_path_hint(&path_low, base)
        };

        let mut cfg = Self::for_arch(arch);
        if arch == AudioArch::VoxCpm2 {
            for (k, desc) in [
                ("natural", "Warm, natural, clear conversational voice with relaxed pacing"),
                ("studio", "Crisp broadcast studio narrator voice, clear articulation"),
                ("calm", "Calm, soft-spoken, reassuring tone with gentle cadence"),
                ("energetic", "Bright, upbeat, lively expressive voice"),
                ("deep", "Deep, resonant, authoritative baritone voice"),
            ] {
                cfg.styles.insert(k.to_string(), desc.to_string());
                cfg.voices.insert(k.to_string(), 0);
            }
            if cfg.default_voice.is_empty() {
                cfg.default_voice = "natural".to_string();
            }
        }
        if arch == AudioArch::SophonRealtime2 {
            let talker_cfg_path = base.join("talker").join("config.json");
            if talker_cfg_path.is_file() {
                if let Ok(raw) = std::fs::read_to_string(&talker_cfg_path) {
                    if let Ok(tv) = serde_json::from_str::<serde_json::Value>(&raw) {
                        cfg.apply_json_overrides(&tv);
                    }
                }
            }
        }
        if let Some(ref v) = json_val {
            cfg.apply_json_overrides(v);
        }
        if arch == AudioArch::SophonRealtime2 && !cfg.voices.is_empty() {
            if !cfg.voices.contains_key(&cfg.default_voice.to_ascii_lowercase()) {
                if cfg.voices.contains_key("chelsie_en") {
                    cfg.default_voice = "chelsie_en".to_string();
                } else if let Some(first_k) = cfg.voices.keys().min() {
                    cfg.default_voice = first_k.clone();
                }
            }
        }
        Ok(cfg)
    }

    fn detect_from_path_hint(path_low: &str, base: &Path) -> AudioArch {
        if base.join("t3_23lang.safetensors").is_file() || path_low.contains("chatterbox") {
            AudioArch::Chatterbox
        } else if base.join("checkpoints").join("mrt3_base.safetensors").is_file()
            || base.join("checkpoints").join("mrt3_small.safetensors").is_file()
            || path_low.contains("magenta-realtime-3")
            || path_low.contains("magenta_realtime_3")
            || path_low.contains("mrt3")
        {
            AudioArch::MagentaRealtime3
        } else if base.join("thinker").is_dir() && base.join("talker").is_dir() || path_low.contains("sophon") {
            AudioArch::SophonRealtime2
        } else if path_low.contains("haru") {
            AudioArch::Haru4B
        } else if base.join("checkpoints").join("mrt2_base.safetensors").is_file()
            || base.join("checkpoints").join("mrt2_small.safetensors").is_file()
            || path_low.contains("magenta")
        {
            AudioArch::MagentaRealtime2
        } else if path_low.contains("libra") {
            AudioArch::LibraTts
        } else if path_low.contains("qwen3-tts") || path_low.contains("qwen3_tts") {
            AudioArch::Qwen3Tts
        } else if path_low.contains("voxcpm") {
            AudioArch::VoxCpm2
        } else if path_low.contains("realtime1") || path_low.contains("fish-realtime") {
            AudioArch::FishRealtime1Mini
        } else if path_low.contains("drama-3") || path_low.contains("fish") {
            AudioArch::FishDrama3
        } else if path_low.contains("kokoro") {
            AudioArch::Kokoro82M
        } else if path_low.contains("omnivoice") {
            AudioArch::OmniVoice
        } else if path_low.contains("vibevoice") {
            AudioArch::VibeVoice
        } else if path_low.contains("yue2") || path_low.contains("yue") {
            AudioArch::YuE2
        } else if path_low.contains("minimax-music") || path_low.contains("music3") {
            AudioArch::MiniMaxMusic3
        } else if path_low.contains("stable-audio") || path_low.contains("stable_audio") || base.join("checkpoints").join("stable_audio_3_medium.safetensors").is_file() || base.join("stable_audio_3_medium.safetensors").is_file() || base.join("stable_audio_3_small_music.safetensors").is_file() || base.join("stable_audio_3_small_sfx.safetensors").is_file() {
            AudioArch::StableAudio3
        } else if (base.join("lm").is_dir() && base.join("dit").is_dir() && base.join("decoder").is_dir())
            || path_low.contains("ace-music")
            || path_low.contains("acemusic")
        {
            AudioArch::AceMusicFlash
        } else if path_low.contains("ace-step") || path_low.contains("acestep") {
            AudioArch::AceStep15
        } else if path_low.contains("heartmula") {
            AudioArch::HeartMuLa
        } else if path_low.contains("diffrhythm") {
            AudioArch::DiffRhythm2
        } else {
            AudioArch::LibraTts
        }
    }

    fn apply_json_overrides(&mut self, v: &serde_json::Value) {
        if let Some(sr) = v["sample_rate"].as_u64() {
            self.sample_rate = sr as u32;
        }
        if let Some(ch) = v["audio_channels"].as_u64() {
            self.channels = ch as u16;
        }
        if let Some(fr) = v["frame_rate"].as_f64() {
            self.frame_rate = fr as f32;
        }
        if let Some(mf) = v["max_frames"].as_u64() {
            self.max_frames = mf as usize;
        }
        if let Some(nc) = v["num_code_groups"].as_u64().or_else(|| v["num_codebooks"].as_u64()) {
            self.num_codebooks = nc as usize;
        }
        if let Some(cs) = v["codebook_size"].as_u64() {
            self.codebook_size = cs as usize;
        }
        if let Some(ts) = v["timestep_shift"].as_f64() {
            self.timestep_shift = ts as f32;
        }
        if let Some(ld) = v["latent_dim"].as_u64().or_else(|| v["mel_dim"].as_u64()) {
            self.latent_dim = ld as usize;
        }
        if let Some(t) = v.get("talker").and_then(|x| x.as_object()) {
            if let Some(x) = t.get("layers").and_then(|n| n.as_u64()) { self.num_layers = x as usize; }
            if let Some(x) = t.get("hidden").and_then(|n| n.as_u64()) { self.hidden_size = x as usize; }
            if let Some(x) = t.get("heads").and_then(|n| n.as_u64()) { self.num_heads = x as usize; }
            if let Some(x) = t.get("kv_heads").and_then(|n| n.as_u64()) { self.num_kv_heads = x as usize; }
            if let Some(x) = t.get("head_dim").and_then(|n| n.as_u64()) { self.head_dim = x as usize; }
            if let Some(x) = t.get("intermediate").and_then(|n| n.as_u64()) { self.intermediate_size = x as usize; }
            if let Some(x) = t.get("vocab").and_then(|n| n.as_u64()) { self.talker_vocab = x as usize; }
            if let Some(x) = t.get("rope_theta").and_then(|n| n.as_f64()) { self.rope_theta = x as f32; }
            if let Some(x) = t.get("eps").and_then(|n| n.as_f64()) { self.rms_eps = x as f32; }
        }
        if let Some(t) = v.get("talker_config").and_then(|x| x.as_object()) {
            if let Some(x) = t.get("num_hidden_layers").and_then(|n| n.as_u64()) { self.num_layers = x as usize; }
            if let Some(x) = t.get("hidden_size").and_then(|n| n.as_u64()) { self.hidden_size = x as usize; }
            if let Some(x) = t.get("num_attention_heads").and_then(|n| n.as_u64()) { self.num_heads = x as usize; }
            if let Some(x) = t.get("num_key_value_heads").and_then(|n| n.as_u64()) { self.num_kv_heads = x as usize; }
            if let Some(x) = t.get("intermediate_size").and_then(|n| n.as_u64()) { self.intermediate_size = x as usize; }
            if let Some(x) = t.get("vocab_size").and_then(|n| n.as_u64()) { self.talker_vocab = x as usize; }
            if let Some(spks) = t.get("spk_id").and_then(|n| n.as_object()) {
                if !spks.is_empty() {
                    self.voices.clear();
                }
                for (k, val) in spks {
                    if let Some(id) = val.as_i64() {
                        self.voices.insert(k.to_ascii_lowercase(), id as i32);
                    }
                }
            }
            if let Some(langs) = t.get("codec_language_id").and_then(|n| n.as_object()) {
                for (k, val) in langs {
                    if let Some(id) = val.as_i64() {
                        self.languages.insert(k.to_ascii_lowercase(), id as i32);
                    }
                }
            }
        }
        if let Some(p) = v.get("predictor").and_then(|x| x.as_object()) {
            if let Some(x) = p.get("layers").and_then(|n| n.as_u64()) { self.pred_layers = x as usize; }
            if let Some(x) = p.get("hidden").and_then(|n| n.as_u64()) { self.pred_hidden = x as usize; }
            if let Some(x) = p.get("heads").and_then(|n| n.as_u64()) { self.pred_heads = x as usize; }
            if let Some(x) = p.get("kv_heads").and_then(|n| n.as_u64()) { self.pred_kv_heads = x as usize; }
            if let Some(x) = p.get("intermediate").and_then(|n| n.as_u64()) { self.pred_intermediate = x as usize; }
            if let Some(x) = p.get("vocab").and_then(|n| n.as_u64()) { self.pred_vocab = x as usize; }
        }
        if let Some(vs) = v.get("voices").and_then(|x| x.as_object()) {
            for (k, val) in vs {
                if let Some(id) = val.as_i64().or_else(|| val.get("id").and_then(|n| n.as_i64())) {
                    self.voices.insert(k.to_ascii_lowercase(), id as i32);
                }
            }
        }
        if let Some(ls) = v.get("languages").and_then(|x| x.as_object()) {
            for (k, val) in ls {
                if let Some(id) = val.as_i64().or_else(|| val.get("id").and_then(|n| n.as_i64())) {
                    self.languages.insert(k.to_ascii_lowercase(), id as i32);
                }
                if let (Some(nm), Some(id)) = (
                    val.get("name").and_then(|n| n.as_str()),
                    val.get("id").and_then(|n| n.as_i64()),
                ) {
                    self.languages.insert(nm.to_ascii_lowercase(), id as i32);
                }
            }
        }
        if let Some(st) = v.get("styles").and_then(|x| x.as_object()) {
            for (k, val) in st {
                if let Some(s) = val.as_str() {
                    self.styles.insert(k.to_ascii_lowercase(), s.to_string());
                }
            }
        }
        if let Some(dv) = v.get("default_voice").and_then(|x| x.as_str()) {
            let clean = dv.trim().to_ascii_lowercase();
            if !clean.is_empty() {
                self.default_voice = clean;
            }
        }
        if let Some(dl) = v.get("default_language").and_then(|x| x.as_str()) {
            let clean = dl.trim().to_ascii_lowercase();
            if !clean.is_empty() {
                self.default_language = clean;
            }
        }
        if let Some(x) = v["hidden_size"].as_u64().or_else(|| v["dim"].as_u64()) {
            self.hidden_size = x as usize;
        }
        if let Some(x) = v["num_hidden_layers"].as_u64().or_else(|| v["depth"].as_u64()) {
            self.num_layers = x as usize;
        }
        if let Some(x) = v["num_attention_heads"].as_u64().or_else(|| v["heads"].as_u64()) {
            self.num_heads = x as usize;
        }
        if let Some(x) = v["num_key_value_heads"].as_u64() {
            self.num_kv_heads = x as usize;
        }
        if let Some(x) = v["intermediate_size"].as_u64() {
            self.intermediate_size = x as usize;
        }
        if let Some(diff) = v.get("model").and_then(|m| m.get("diffusion")).and_then(|d| d.get("config")) {
            if let Some(x) = diff["io_channels"].as_u64() { self.latent_dim = x as usize; }
            if let Some(x) = diff["embed_dim"].as_u64() { self.hidden_size = x as usize; }
            if let Some(x) = diff["depth"].as_u64() { self.num_layers = x as usize; }
            if let Some(x) = diff["num_heads"].as_u64() { self.num_heads = x as usize; }
        }
    }
}
