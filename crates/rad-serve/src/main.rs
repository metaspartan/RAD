mod audio_api;
mod bench;
mod builtin_tools;
mod cluster_run;
mod decision_api;
mod tp_serve;
mod grammar;
mod handlers;
mod image_api;
mod mesh3d_api;
mod metrics;
mod mflash_hook;
mod models_hub;
mod prompt;
mod realtime_api;
mod scheduler;
mod std_worker;
mod train_eval_cmd;
mod transformers_worker;
mod types;
mod ui;
mod ui_state;
mod ui_tls;
mod video_cluster;
mod weightdojo_cmd;

use std::path::Path;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::Instant;
use axum::middleware;
use axum::routing::{get, post};
use axum::Router;
use rad_core::{ArchKind, DFlash2Drafter, DStreamerDrafter, DsparkDrafter, GpuTopology, InklingEngine, LlmConfig, LoopAdapterOpts, QwenMtpDrafter, StandardLlm, Tokenizer, UBTreeDrafter, VisionEncoder};
use rad_core::weights::WeightSource;
use rad_image::{decode_b64_or_path, Flux3Pipeline, ImageFormat, ImageGenRequest};
use tokio::sync::mpsc;
use crate::bench::run_bench;
use crate::handlers::*;
use crate::image_api::*;
use crate::prompt::format_prompt;
use crate::scheduler::{prefill_with_drafter, run_scheduler};
use crate::std_worker::{run_standard_worker, StdReloadSpec};
use crate::types::{AppState, ChatMessage, Drafter, WorkerHandle};

pub(crate) struct CliOpts {
    pub(crate) cmd: String,
    pub(crate) prompt: Option<String>,
    pub(crate) image: Option<String>,
    pub(crate) images: Vec<String>,
    pub(crate) mask: Option<String>,
    pub(crate) model: String,
    pub(crate) model_name: Option<String>,
    pub(crate) model_explicit: bool,
    pub(crate) tokenizer: Option<String>,
    pub(crate) dflash2: Option<String>,
    pub(crate) dspark: Option<String>,
    pub(crate) ubtree: Option<String>,
    pub(crate) ubtree_nodes: usize,
    pub(crate) dstreamer: Option<String>,
    pub(crate) dstreamer_window: usize,
    pub(crate) mtp: Option<String>,
    pub(crate) mtp_depth: usize,
    pub(crate) engine: String,
    pub(crate) trust_remote_code: bool,
    pub(crate) mmproj: Option<String>,
    pub(crate) mmproj_explicit: bool,
    pub(crate) lora: Option<String>,
    pub(crate) loop_adapter: Option<String>,
    pub(crate) loop_depth: Option<usize>,
    pub(crate) loopcd_omega: Option<f32>,
    pub(crate) loopcd_ref: Option<String>,
    pub(crate) image_model: Option<String>,
    pub(crate) video_model: Option<String>,
    pub(crate) mesh3d_model: Option<String>,
    pub(crate) mesh3d_dino: Option<String>,
    pub(crate) mesh3d_resolution: usize,
    pub(crate) mesh3d_no_texture: bool,
    pub(crate) lipsync_model: Option<String>,
    pub(crate) lipsync_video: Option<String>,
    pub(crate) lipsync_audio: Option<String>,
    pub(crate) lipsync_face_box: Option<String>,
    pub(crate) audio_model: Option<String>,
    pub(crate) audio_voice: Option<String>,
    pub(crate) audio_language: Option<String>,
    pub(crate) audio_instructions: Option<String>,
    pub(crate) audio_lyrics: Option<String>,
    pub(crate) audio_duration: Option<f32>,
    pub(crate) audio_speed: Option<f32>,
    pub(crate) audio_bpm: Option<f32>,
    pub(crate) audio_ref: Option<String>,
    pub(crate) video_turbo: bool,
    pub(crate) video_ref2va: bool,
    pub(crate) audio_vae: Option<String>,
    pub(crate) video_frames: usize,
    pub(crate) video_fps: usize,
    pub(crate) cluster_enabled: bool,
    pub(crate) cluster_port: u16,
    pub(crate) cluster_join: String,
    pub(crate) cluster_mode: String,
    pub(crate) cluster_codec: String,
    pub(crate) cluster_prompt: Option<String>,
    pub(crate) vae: Option<String>,
    pub(crate) text_encoder: Option<String>,
    pub(crate) te_tokenizer: Option<String>,
    pub(crate) out_path: String,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) steps: Option<usize>,
    pub(crate) guidance: Option<f32>,
    pub(crate) seed: Option<u64>,
    pub(crate) prefer_q4: bool,
    pub(crate) api_key: String,
    pub(crate) metrics_auth: bool,
    pub(crate) prefill_chunk_size: usize,
    pub(crate) kv_block_size: usize,
    pub(crate) ctx: usize,
    pub(crate) max_seqs: usize,
    pub(crate) max_tokens: usize,
    pub(crate) port: u16,
    pub(crate) image_port: Option<u16>,
    pub(crate) gpus: String,
    pub(crate) tp: usize,
    pub(crate) tp_auto: bool,
    pub(crate) ep: usize,
    pub(crate) use_spec: bool,
    pub(crate) use_vision: bool,
    pub(crate) thinking: bool,
    pub(crate) ui_enabled: bool,
    pub(crate) ui_port: u16,
    pub(crate) ui_tls_port: Option<u16>,
    pub(crate) ui_tls_cert: Option<String>,
    pub(crate) ui_tls_key: Option<String>,
    pub(crate) ui_host: String,
    pub(crate) ui_no_auth: bool,
    pub(crate) smart_unload: bool,
    pub(crate) idle_unload_secs: u64,
    pub(crate) models_dir: Option<String>,
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn pin_to_performance_cores() {
    if std::env::var("RAD_NO_PCORE_PIN").map(|v| v == "1").unwrap_or(false) {
        return;
    }
    let mut freqs: Vec<(usize, u64)> = Vec::new();
    for cpu in 0..128usize {
        let p = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq");
        if let Ok(s) = std::fs::read_to_string(&p) {
            if let Ok(f) = s.trim().parse::<u64>() {
                freqs.push((cpu, f));
            }
        }
    }
    if freqs.len() < 8 {
        return;
    }
    let max_f = freqs.iter().map(|&(_, f)| f).max().unwrap_or(0);
    let min_f = freqs.iter().map(|&(_, f)| f).min().unwrap_or(0);
    if max_f == 0 || max_f <= min_f + min_f / 10 {
        return;
    }
    let thr = max_f - max_f / 20;
    let pcores: Vec<usize> = freqs.iter().filter(|&&(_, f)| f >= thr).map(|&(c, _)| c).collect();
    if pcores.len() < 4 || pcores.len() == freqs.len() {
        return;
    }
    extern "C" {
        fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut u64) -> i32;
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
    }
    let mut cur = [0u64; 16];
    if unsafe { sched_getaffinity(0, std::mem::size_of_val(&cur), cur.as_mut_ptr()) } != 0 {
        return;
    }
    let mut has_ecore = false;
    for &(c, f) in &freqs {
        if f < thr && (cur[c / 64] & (1u64 << (c % 64))) != 0 {
            has_ecore = true;
            break;
        }
    }
    if !has_ecore {
        return;
    }
    let mut mask = [0u64; 16];
    for &c in &pcores {
        if c < 1024 {
            mask[c / 64] |= 1u64 << (c % 64);
        }
    }
    unsafe {
        let _ = sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr());
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
fn pin_to_performance_cores() {}

pub(crate) fn print_usage() {
    println!("RAD - High-performance Rust + Metal/ROCm/CUDA LLM & Image Generation engine");
    println!();
    println!("USAGE:");
    println!("  rad serve [ALIAS|REPO] [OPTS]  Start OpenAI / fal.ai / ComfyUI HTTP server (e.g. `rad serve z-image-turbo`)");
    println!("  rad pull <ALIAS|ORG/REPO>      Download and cache a model from HuggingFace");
    println!("  rad list                       List built-in Ollama-style model aliases and local cache status");
    println!("  rad run [ALIAS] <PROMPT>       Run one-shot local LLM generation");
    println!("  rad imagine [ALIAS] <PROMPT>   Generate an image (FLUX.3 Klein, FLUX.2, Z-Image-Turbo, Qwen-Image-2.1)");
    println!("  rad video [ALIAS] <PROMPT>     Generate a video with MiniMax H3 / Wan2.2 / LTX-2.5");
    println!("  rad lipsync [OPTIONS]          Native GPU lip-sync (MuseTalk 1.5 across Metal/CUDA/ROCm)");
    println!("  rad audio [ALIAS] <TEXT>       Synthesize speech, music, or SFX (VoxCPM2, Qwen3-TTS, Drama-3, Libra-TTS, YuE2, Music3, SA3, Magenta RT 2)");
    println!("  rad speak [ALIAS] <TEXT>       Alias for `rad audio` (text-to-speech)");
    println!("  rad music [ALIAS] <PROMPT>     Alias for `rad audio` (music & audio generation)");
    println!("  rad cluster [serve|run|bench]  Optional HAT-TP/HAT-PP multi-device auto-discovery, live generation & benchmark");
    println!("  rad bench [OPTIONS]            Run built-in decode, prefill, and multi-user benchmarks");
    println!("  rad distill [OPTIONS]          Distill teacher traces (DeepSeek-1017, Opus, Fable, etc.) to JSONL");
    println!("  rad train [OPTIONS]            Train a native GPU-accelerated LoRA adapter (.radlora)");
    println!("  rad eval [OPTIONS]             Evaluate models or Base vs LoRA (HumanEval, Terminal-Bench, SWE, GSM8K)");
    println!("  rad weightdojo <CMD> [OPTS]    Native EXL3 trellis quantizer, repacker, inspector, and verifier");
    println!("  rad info [OPTIONS]             Print engine configuration and detected files");
    println!();
    println!("OPTIONS:");
    println!("  -m, --model <PATH>             LLM model (GGUF, Safetensors dir/file, or MLX 4-bit/8-bit) [env: RAD_MODEL]");
    println!("  -t, --tokenizer <PATH>         HuggingFace tokenizer.json (auto-detected if next to model)");
    println!("      --dflash2 <PATH>           DFlash 2 safetensors/GGUF dir/file (explicit linear-KV DFlash-2 mode)");
    println!("  -d, --dspark <PATH>            DSpark draft GGUF (auto-detected if next to model)");
    println!("      --ubtree <PATH>            UBTree drafter dir/safetensors (Qwen3.8-27B-UBTree, Ling-3.0-UBTree) [env: RAD_UBTREE]");
    println!("      --ubtree-nodes <N>         UBTree verification node budget (2..64, 0=checkpoint default) [env: RAD_UBTREE_NODES]");
    println!("      --dstreamer <PATH>         dStreamer adapter/drafter dir/file (auto-enabled by default for supported models) [env: RAD_DSTREAMER]");
    println!("      --dstreamer-window <K>     dStreamer speculative window size K (2..32, 0=checkpoint default) [env: RAD_DSTREAMER_K]");
    println!("      --mtp <PATH>               Native Qwen3.8/3.5/3.6 MTP weights (model_mtp.safetensors or dir) [env: RAD_MTP]");
    println!("      --mtp-depth <N>            MTP speculative draft depth (1..12, default 4) [env: RAD_MTP_DEPTH]");
    println!("      --suffix                   Enable standalone adaptive Suffix Decoding speculator (zero draft VRAM)");
    println!("      --engine <MODE>            Runtime backend: native (default), transformers (Day-0 HF PyTorch), or auto [env: RAD_ENGINE]");
    println!("      --trust-remote-code        Allow trust_remote_code when using --engine transformers");
    println!("      --mask <PATH>              Optional mask image (white=edit, black=lock) for `rad imagine` masked editing");
    println!("      --mmproj <PATH>            Vision mmproj GGUF (auto-detected, enabled by default)");
    println!("      --lora <PATH>              Optional .radlora or GGUF LoRA adapter to apply onto the LLM");
    println!("      --loop <PATH>              Optional Looped-Qwen4 adapter dir/safetensors (auto-detects loop/) [env: RAD_LOOP_ADAPTER]");
    println!("      --loop-depth <N>           Recurrent core loop passes (e.g. 2 or 3) [env: RAD_LOOP_DEPTH]");
    println!("      --loopcd-omega <F>         Optional LoopCD-Hidden contrastive weight [env: RAD_LOOPCD_OMEGA]");
    println!("      --loopcd-ref <first|prev>  LoopCD-Hidden reference pass [env: RAD_LOOPCD_REF]");
    println!("      --image-model <PATH>       FLUX.3 Klein DiT path (GGUF or diffusers dir) [env: RAD_IMAGE_MODEL]");
    println!("      --video-model <PATH>       MiniMax H3 / Wan2.2 / LTX-2.5 DiT path (GGUF or diffusers dir) [env: RAD_VIDEO_MODEL]");
    println!("      --lipsync-model <PATH>     MuseTalk 1.5 model dir (unet/vae/whisper safetensors) [env: RAD_LIPSYNC_MODEL]");
    println!("      --video <PATH>             Input video path (.mp4) for `rad lipsync`");
    println!("      --audio <PATH>             Input audio path (.wav) for `rad lipsync`");
    println!("      --face-box <X1,Y1,X2,Y2>   Optional face bounding box for `rad lipsync`");
    println!("      --audio-model <PATH>       Audio/TTS/Music model path or alias [env: RAD_AUDIO_MODEL]");
    println!("      --voice <NAME>             Speaker voice name for TTS models (e.g. vivian, nina, af_heart)");
    println!("      --language <LANG>          Target language for multilingual TTS models");
    println!("      --instructions <TEXT>      Voice style or prosody instruction for TTS");
    println!("      --lyrics <TEXT>            Song lyrics for YuE2 / MiniMax-Music3 / ACE-Step / HeartMuLa / DiffRhythm2");
    println!("      --duration <SECS>          Target audio/music duration in seconds");
    println!("      --speed <F>                Speech playback speed multiplier [default: 1.0]");
    println!("      --bpm <F>                  Target tempo in BPM for music models");
    println!("      --ref-audio <PATH>         Reference WAV path for zero-shot voice cloning");
    println!("      --turbo / --no-turbo       Enable/disable MiniMax H3 Turbo 4/6/8-step mode [default: turbo]");
    println!("      --frames <N>               Video frame count for `rad video` [default: 49]");
    println!("      --fps <N>                  Video FPS for `rad video` [default: 24]");
    println!("      --cluster                  Enable optional HAT-TP multi-device networking (OFF by default) [env: RAD_CLUSTER=1]");
    println!("      --cluster-port <PORT>      Cluster RPC port [default: 6735]");
    println!("      --cluster-join <HOST:PORT> Comma-separated peer RPC addresses (optional; LAN auto-discovery is active when --cluster is set)");
    println!("      --vae <PATH>               FLUX.2/3 VAE safetensors dir/file [env: RAD_VAE]");
    println!("      --text-encoder <PATH>      Qwen3-VL text encoder dir/GGUF [env: RAD_TEXT_ENCODER]");
    println!("      --te-tokenizer <PATH>      Text encoder tokenizer.json (auto-detected)");
    println!("  -o, --out <PATH>               Output path for `rad imagine` [default: out.png]");
    println!("      --width <PX>               Image width [default: 1024]");
    println!("      --height <PX>              Image height [default: 1024]");
    println!("      --steps <N>                Denoising steps (default: 16 distilled / 50 base)");
    println!("      --guidance <F>             Guidance scale (CFG for base checkpoints)");
    println!("      --seed <U64>               Deterministic RNG seed");
    println!("      --q8                       Use Q8_0 instead of Q4_0 for generic LLM / DiT linear layers");
    println!("      --q4                       Force Q4_0 for generic LLM / DiT linear layers");
    println!("  -i, --image <PATH>             Image file for multimodal `rad run` or `rad imagine` reference edit");
    println!("  -p, --port <PORT>              Server port [default: 6733] (env: RAD_PORT)");
    println!("      --ctx <TOKENS>             Context length per sequence [default: 8192] (env: RAD_CTX)");
    println!("      --max-seqs <N>             Max concurrent sequences [default: 32] (env: RAD_MAX_SEQS)");
    println!("      --prefill-chunk-size <N>   Chunked prefill tokens per tick [default: 512] (env: RAD_PREFILL_CHUNK_SIZE)");
    println!("      --kv-block-size <N>        Paged KV cache block size [default: 16] (env: RAD_KV_BLOCK_SIZE)");
    println!("      --kv-cache <MODE>          KV cache format: f16, tq4 (TurboQuant 4-bit), tq3 (TurboQuant 3-bit) [env: RAD_KV_CACHE]");
    mflash_hook::mflash_help_lines();
    println!("  -n, --max-tokens <N>           Max tokens for `rad run` [default: 256]");
    println!("      --api-key <KEY[,KEY2]>     Optional Bearer/X-API-Key auth (env: RAD_API_KEY)");
    println!("      --metrics-auth             Require API key for GET /metrics");
    println!("      --gpus <LIST|auto>         GPU IDs for multi-GPU data-parallel serving [env: RAD_GPUS]");
    println!("      --tp <1|2|auto>            Tensor-parallel degree (auto enables 2x p150a 800G TT-Fabric TP=2 when linked) [default: 1, env: RAD_TP]");
    println!("      --ep <1|2>                 Expert-parallel degree for MoE across 2x p150a [default: 1, env: RAD_EP]");
    println!("      --no-spec                  Disable speculative decoding (DFlash 2 / DSpark)");
    println!("      --no-vision                Disable vision encoder loading");
    println!("      --thinking                 Enable thinking tokens for `rad run`");
    println!("      --ui                       Enable optional Web UI console (OFF by default) [env: RAD_UI=1]");
    println!("      --ui-port <PORT>           Web UI console port [default: 3342] (implies --ui) [env: RAD_UI_PORT]");
    println!("      --ui-tls-port <PORT>       Web UI HTTPS port for LAN mic/wss [default: ui-port+1] [env: RAD_UI_TLS_PORT]");
    println!("      --ui-no-tls                Disable automatic Web UI HTTPS listener [env: RAD_UI_NO_TLS=1]");
    println!("      --ui-tls-cert <PEM>        Optional custom TLS certificate PEM for Web UI HTTPS");
    println!("      --ui-tls-key <PEM>         Optional custom TLS private key PEM for Web UI HTTPS");
    println!("      --ui-host <HOST>           Web UI bind address [default: 0.0.0.0] [env: RAD_UI_HOST]");
    println!("      --ui-no-auth               Allow unauthenticated Web UI access when --api-key is set");
    println!("      --smart-unload             Auto-unload idle models to standby and reload on demand [env: RAD_SMART_UNLOAD=1]");
    println!("      --idle-unload-secs <N>     Idle timeout in seconds for smart unload [default: 1800] [env: RAD_IDLE_UNLOAD_SECS]");
    println!("      --image-port <PORT>        Optional secondary HTTP port for RAD image API [env: RAD_IMAGE_PORT]");
    println!("      --models-dir <DIR>         Directory scanned for local models in Web UI [env: RAD_MODELS_DIR]");
    println!("      --ssd-stream               Stream cold MoE experts & large n-gram tables from NVMe SSD (auto-enabled when model exceeds VRAM) [env: RAD_SSD_STREAM=1]");
    println!("      --ssd-cache-mb <MB>        VRAM LRU cache budget in MB for SSD-streamed MoE experts [env: RAD_SSD_CACHE_MB]");
    println!("      --max-vram-mb <MB>         Cap total VRAM footprint (e.g. 11500 for <=12 GB GPUs, auto-enables hybrid streaming) [env: RAD_MAX_VRAM_MB]");
    println!("      --ngram <PATH>             Path to Qwen4 n-gram / PLE companion GGUF shard [env: RAD_NGRAM_PATH]");
    println!("      --device <auto|gpu|cpu|tt> Compute backend selection (auto probes GPU/TT then CPU) [env: RAD_DEVICE]");
    println!("      --backend <auto|gpu|cpu|tt> Alias for compute backend selection (e.g. tt for Tenstorrent Blackhole) [env: RAD_BACKEND]");
    println!("  -h, --help                     Show this help message");
}

fn strip_shard_suffix(name: &str) -> String {
    if let Some(of_pos) = name.rfind("-of-") {
        let after = &name[of_pos + 4..];
        let before = &name[..of_pos];
        if !after.is_empty() && after.bytes().all(|b| b.is_ascii_digit()) {
            if let Some(dash) = before.rfind('-') {
                let idx = &before[dash + 1..];
                if !idx.is_empty() && idx.bytes().all(|b| b.is_ascii_digit()) {
                    return before[..dash].to_string();
                }
            }
        }
    }
    name.to_string()
}

pub(crate) fn resolve_sibling(model_path: &str, candidates: &[&str]) -> Option<String> {
    let mp = Path::new(model_path);
    let base = if mp.is_dir() { mp } else { mp.parent()? };
    for c in candidates {
        let p = base.join(c);
        if p.exists() {
            return Some(p.to_string_lossy().into_owned());
        }
    }
    None
}

pub(crate) fn parse_cli() -> anyhow::Result<CliOpts> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cmd = "serve".to_string();
    let mut idx = 0usize;
    if let Some(first) = args.first() {
        match first.as_str() {
            "serve" | "run" | "imagine" | "video" | "3d" | "lipsync" | "audio" | "speak" | "music" | "cluster" | "bench" | "info" => {
                cmd = first.clone();
                idx = 1;
            }
            "-h" | "--help" | "help" => {
                print_usage();
                std::process::exit(0);
            }
            _ => {}
        }
    }
    let mut prompt: Option<String> = None;
    let mut image: Option<String> = None;
    let mut images: Vec<String> = Vec::new();
    let mut mask: Option<String> = None;
    let env_model = std::env::var("RAD_MODEL").ok();
    let mut model_explicit = env_model.is_some();
    let mut model = env_model.unwrap_or_else(|| "./models/Inkling-2-Mini-UD-Q4_K_XL-v2.gguf".into());
    let mut model_name = std::env::var("RAD_MODEL_NAME").ok().filter(|s| !s.trim().is_empty());
    let mut tokenizer = std::env::var("RAD_TOKENIZER").ok();
    let mut dflash2 = std::env::var("RAD_DFLASH2").ok();
    let mut dflash2_explicit = dflash2.is_some();
    let mut dspark = std::env::var("RAD_DSPARK").ok();
    let mut ubtree = std::env::var("RAD_UBTREE").ok();
    let mut ubtree_nodes: usize = std::env::var("RAD_UBTREE_NODES").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let mut dstreamer = std::env::var("RAD_DSTREAMER").ok();
    let mut dstreamer_window: usize = std::env::var("RAD_DSTREAMER_K").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let mut mtp = std::env::var("RAD_MTP").ok();
    let mut mtp_depth: usize = std::env::var("RAD_MTP_DEPTH").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let mut engine = std::env::var("RAD_ENGINE").unwrap_or_else(|_| "native".to_string());
    let mut trust_remote_code = std::env::var("RAD_TRUST_REMOTE_CODE").map(|v| v == "1").unwrap_or(false);
    let mut mmproj = std::env::var("RAD_MMPROJ").ok();
    let mut mmproj_explicit = mmproj.is_some();
    let mut lora = std::env::var("RAD_LORA").ok();
    let mut image_model = std::env::var("RAD_IMAGE_MODEL").ok();
    let mut video_model = std::env::var("RAD_VIDEO_MODEL").ok();
    let mut mesh3d_model = std::env::var("RAD_3D_MODEL").ok();
    let mut mesh3d_dino = std::env::var("RAD_3D_DINO").ok();
    let mut mesh3d_resolution = 512usize;
    let mut mesh3d_no_texture = false;
    let mut lipsync_model = std::env::var("RAD_LIPSYNC_MODEL").ok();
    let mut lipsync_video: Option<String> = None;
    let mut lipsync_audio: Option<String> = None;
    let mut lipsync_face_box: Option<String> = None;
    let mut audio_model = std::env::var("RAD_AUDIO_MODEL").ok();
    let mut audio_voice: Option<String> = None;
    let mut audio_language: Option<String> = None;
    let mut audio_instructions: Option<String> = None;
    let mut audio_lyrics: Option<String> = None;
    let mut audio_duration: Option<f32> = None;
    let mut audio_speed: Option<f32> = None;
    let mut audio_bpm: Option<f32> = None;
    let mut audio_ref: Option<String> = None;
    let mut video_turbo = true;
    let mut video_ref2va = false;
    let mut audio_vae = std::env::var("RAD_H3_AUDIO_VAE").ok();
    let mut video_frames = 49usize;
    let mut video_fps = 24usize;
    let mut cluster_enabled = std::env::var("RAD_CLUSTER").map(|v| v == "1" || v.eq_ignore_ascii_case("true")).unwrap_or(false);
    let mut cluster_port: u16 = std::env::var("RAD_CLUSTER_PORT").ok().and_then(|s| s.parse().ok()).unwrap_or(rad_cluster::DEFAULT_RPC_PORT);
    let mut cluster_join = std::env::var("RAD_CLUSTER_JOIN").unwrap_or_default();
    let mut cluster_mode = std::env::var("RAD_CLUSTER_MODE").unwrap_or_else(|_| "auto".to_string());
    let mut cluster_codec = std::env::var("RAD_CLUSTER_CODEC").unwrap_or_else(|_| "auto".to_string());
    let mut cluster_prompt: Option<String> = None;
    let mut vae = std::env::var("RAD_VAE").ok();
    let mut text_encoder = std::env::var("RAD_TEXT_ENCODER").ok();
    let mut te_tokenizer = std::env::var("RAD_TE_TOKENIZER").ok();
    let mut out_path = "out.png".to_string();
    let mut width = 1024usize;
    let mut height = 1024usize;
    let mut steps: Option<usize> = None;
    let mut guidance: Option<f32> = None;
    let mut seed: Option<u64> = None;
    let mut prefer_q4 = true;
    let mut quant_explicit = false;
    let mut positional_model: Option<String> = None;
    let mut api_key = std::env::var("RAD_API_KEY").unwrap_or_default();
    let mut metrics_auth = std::env::var("RAD_METRICS_AUTH").map(|v| v == "1").unwrap_or(false);
    let mut prefill_chunk_size: usize = std::env::var("RAD_PREFILL_CHUNK_SIZE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(if cfg!(target_os = "macos") { rad_core::model::MAX_BATCH } else { 512 });
    let mut kv_block_size: usize = std::env::var("RAD_KV_BLOCK_SIZE").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
    let mut ctx: usize = std::env::var("RAD_CTX").ok().and_then(|s| s.parse().ok()).unwrap_or(8192);
    let mut max_seqs: usize = std::env::var("RAD_MAX_SEQS").ok().and_then(|s| s.parse().ok()).unwrap_or(32);
    let mut max_tokens: usize = 256;
    let mut port: u16 = std::env::var("RAD_PORT").ok().and_then(|s| s.parse().ok()).unwrap_or(6733);
    let mut image_port: Option<u16> = std::env::var("RAD_IMAGE_PORT").ok().and_then(|s| s.parse().ok());
    let mut gpus = std::env::var("RAD_GPUS").unwrap_or_default();
    let (mut tp, mut tp_auto): (usize, bool) = match std::env::var("RAD_TP") {
        Ok(raw) if raw.trim().eq_ignore_ascii_case("auto") => (1, true),
        Ok(raw) => (raw.trim().parse().unwrap_or(1), false),
        Err(_) => (1, false),
    };
    let mut ep: usize = std::env::var("RAD_EP").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(1);
    let mut use_spec = std::env::var("RAD_SPEC").map(|v| v != "0").unwrap_or(true);
    let mut use_vision = std::env::var("RAD_VISION").map(|v| v != "0").unwrap_or(true);
    let mut thinking = false;
    let mut ui_enabled = std::env::var("RAD_UI").map(|v| v == "1" || v.eq_ignore_ascii_case("true")).unwrap_or(false);
    let mut ui_port: u16 = std::env::var("RAD_UI_PORT").ok().and_then(|s| s.parse().ok()).unwrap_or(3342);
    let mut ui_no_tls = std::env::var("RAD_UI_NO_TLS").map(|v| v == "1" || v.eq_ignore_ascii_case("true")).unwrap_or(false);
    let mut ui_tls_port_explicit: Option<u16> = std::env::var("RAD_UI_TLS_PORT").ok().and_then(|s| s.parse().ok());
    let mut ui_tls_cert = std::env::var("RAD_UI_TLS_CERT").ok().filter(|s| !s.trim().is_empty());
    let mut ui_tls_key = std::env::var("RAD_UI_TLS_KEY").ok().filter(|s| !s.trim().is_empty());
    let mut ui_host = std::env::var("RAD_UI_HOST").unwrap_or_else(|_| "0.0.0.0".to_string());
    let mut ui_no_auth = std::env::var("RAD_UI_NO_AUTH").map(|v| v == "1" || v.eq_ignore_ascii_case("true")).unwrap_or(false);
    let mut smart_unload = std::env::var("RAD_SMART_UNLOAD").map(|v| v == "1" || v.eq_ignore_ascii_case("true")).unwrap_or(false);
    let mut idle_unload_secs: u64 = std::env::var("RAD_IDLE_UNLOAD_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(1800);
    let mut models_dir = std::env::var("RAD_MODELS_DIR").ok().filter(|s| !s.trim().is_empty());
    let mut loop_adapter = std::env::var("RAD_LOOP_ADAPTER").ok().filter(|s| !s.trim().is_empty());
    let mut loop_depth: Option<usize> = std::env::var("RAD_LOOP_DEPTH").ok().and_then(|s| s.parse().ok());
    let mut loopcd_omega: Option<f32> = std::env::var("RAD_LOOPCD_OMEGA").ok().and_then(|s| s.parse().ok());
    let mut loopcd_ref = std::env::var("RAD_LOOPCD_REF").ok().filter(|s| !s.trim().is_empty());

    while idx < args.len() {
        match args[idx].as_str() {
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            "-m" | "--model" => {
                idx += 1;
                model = args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --model value"))?;
                model_explicit = true;
            }
            "-t" | "--tokenizer" => {
                idx += 1;
                tokenizer = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --tokenizer value"))?);
            }
            "--dflash2" => {
                idx += 1;
                dflash2 = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --dflash2 value"))?);
                dflash2_explicit = true;
            }
            "-d" | "--dspark" => {
                idx += 1;
                dspark = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --dspark value"))?);
            }
            "--ubtree" => {
                idx += 1;
                ubtree = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --ubtree value"))?);
            }
            "--ubtree-nodes" => {
                idx += 1;
                ubtree_nodes = args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --ubtree-nodes value"))?.parse()?;
            }
            "--dstreamer" => {
                idx += 1;
                dstreamer = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --dstreamer value"))?);
            }
            "--dstreamer-window" => {
                idx += 1;
                dstreamer_window = args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --dstreamer-window value"))?.parse()?;
            }
            "--mtp" => {
                idx += 1;
                mtp = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --mtp value"))?);
            }
            "--mtp-depth" => {
                idx += 1;
                mtp_depth = args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --mtp-depth value"))?.parse()?;
            }
            "--engine" => {
                idx += 1;
                engine = args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --engine value"))?;
            }
            "--ssd-stream" => {
                std::env::set_var("RAD_SSD_STREAM", "1");
                std::env::set_var("RAD_NO_GRAPH", "1");
            }
            "--ssd-cache-mb" => {
                idx += 1;
                let v = args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --ssd-cache-mb value"))?;
                let _: usize = v.parse()?;
                std::env::set_var("RAD_SSD_STREAM", "1");
                std::env::set_var("RAD_SSD_CACHE_MB", v);
                std::env::set_var("RAD_NO_GRAPH", "1");
            }
            "--max-vram-mb" => {
                idx += 1;
                let v = args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --max-vram-mb value"))?;
                let _: usize = v.parse()?;
                std::env::set_var("RAD_MAX_VRAM_MB", v);
                std::env::set_var("RAD_NO_GRAPH", "1");
            }
            "--ngram" => {
                idx += 1;
                let v = args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --ngram value"))?;
                std::env::set_var("RAD_NGRAM_PATH", v);
            }
            "--device" | "--backend" => {
                idx += 1;
                let v = args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --device/--backend value"))?;
                std::env::set_var("RAD_DEVICE", &v);
                std::env::set_var("RAD_BACKEND", &v);
                if v.eq_ignore_ascii_case("cpu") || v.eq_ignore_ascii_case("tt") || v.eq_ignore_ascii_case("tenstorrent") {
                    std::env::set_var("RAD_NO_GRAPH", "1");
                }
            }
            "--trust-remote-code" => {
                trust_remote_code = true;
            }
            "--mask" => {
                idx += 1;
                mask = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --mask value"))?);
            }
            "--mmproj" => {
                idx += 1;
                mmproj = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --mmproj value"))?);
                mmproj_explicit = true;
            }
            "--lora" => {
                idx += 1;
                lora = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --lora value"))?);
            }
            "--loop" | "--loop-adapter" => {
                idx += 1;
                loop_adapter = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --loop value"))?);
            }
            "--loop-depth" => {
                idx += 1;
                loop_depth = Some(args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --loop-depth value"))?.parse()?);
            }
            "--loopcd-omega" => {
                idx += 1;
                loopcd_omega = Some(args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --loopcd-omega value"))?.parse()?);
            }
            "--loopcd-ref" => {
                idx += 1;
                loopcd_ref = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --loopcd-ref value"))?);
            }
            "--image-model" => {
                idx += 1;
                image_model = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --image-model value"))?);
            }
            "--video-model" => {
                idx += 1;
                video_model = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --video-model value"))?);
            }
            "--mesh3d-model" | "--3d-model" => {
                idx += 1;
                mesh3d_model = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --mesh3d-model value"))?);
            }
            "--mesh3d-dino" | "--3d-dino" => {
                idx += 1;
                mesh3d_dino = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --mesh3d-dino value"))?);
            }
            "--mesh3d-resolution" | "--3d-res" => {
                idx += 1;
                mesh3d_resolution = args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --mesh3d-resolution value"))?.parse()?;
            }
            "--no-texture" => {
                mesh3d_no_texture = true;
            }
            "--lipsync-model" => {
                idx += 1;
                lipsync_model = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --lipsync-model value"))?);
            }
            "--video" => {
                idx += 1;
                lipsync_video = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --video value"))?);
            }
            "--audio" => {
                idx += 1;
                lipsync_audio = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --audio value"))?);
            }
            "--face-box" => {
                idx += 1;
                lipsync_face_box = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --face-box value"))?);
            }
            "--audio-model" => {
                idx += 1;
                audio_model = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --audio-model value"))?);
            }
            "--voice" => {
                idx += 1;
                audio_voice = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --voice value"))?);
            }
            "--language" | "--lang" => {
                idx += 1;
                audio_language = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --language value"))?);
            }
            "--instructions" | "--style" => {
                idx += 1;
                audio_instructions = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --instructions value"))?);
            }
            "--lyrics" => {
                idx += 1;
                audio_lyrics = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --lyrics value"))?);
            }
            "--duration" => {
                idx += 1;
                audio_duration = Some(args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --duration value"))?.parse()?);
            }
            "--speed" => {
                idx += 1;
                audio_speed = Some(args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --speed value"))?.parse()?);
            }
            "--bpm" => {
                idx += 1;
                audio_bpm = Some(args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --bpm value"))?.parse()?);
            }
            "--ref-audio" => {
                idx += 1;
                audio_ref = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --ref-audio value"))?);
            }
            "--turbo" => {
                video_turbo = true;
            }
            "--no-turbo" => {
                video_turbo = false;
            }
            "--ref2va" => {
                video_ref2va = true;
            }
            "--audio-vae" => {
                idx += 1;
                audio_vae = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --audio-vae value"))?);
            }
            "--frames" => {
                idx += 1;
                video_frames = args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --frames value"))?.parse()?;
            }
            "--fps" => {
                idx += 1;
                video_fps = args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --fps value"))?.parse()?;
            }
            "--cluster" => {
                cluster_enabled = true;
            }
            "--cluster-port" => {
                idx += 1;
                cluster_port = args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --cluster-port value"))?.parse()?;
            }
            "--cluster-join" => {
                idx += 1;
                cluster_join = args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --cluster-join value"))?;
                cluster_enabled = true;
            }
            "--cluster-mode" => {
                idx += 1;
                cluster_mode = args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --cluster-mode value"))?;
            }
            "--cluster-codec" => {
                idx += 1;
                cluster_codec = args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --cluster-codec value"))?;
            }
            "--vae" => {
                idx += 1;
                vae = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --vae value"))?);
            }
            "--text-encoder" => {
                idx += 1;
                text_encoder = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --text-encoder value"))?);
            }
            "--te-tokenizer" => {
                idx += 1;
                te_tokenizer = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --te-tokenizer value"))?);
            }
            "-o" | "--out" => {
                idx += 1;
                out_path = args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --out value"))?;
            }
            "--width" => {
                idx += 1;
                width = args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --width value"))?.parse()?;
            }
            "--height" => {
                idx += 1;
                height = args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --height value"))?.parse()?;
            }
            "--steps" => {
                idx += 1;
                steps = Some(args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --steps value"))?.parse()?);
            }
            "--guidance" => {
                idx += 1;
                guidance = Some(args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --guidance value"))?.parse()?);
            }
            "--seed" => {
                idx += 1;
                seed = Some(args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --seed value"))?.parse()?);
            }
            "--q8" => {
                prefer_q4 = false;
                quant_explicit = true;
            }
            "--q4" => {
                prefer_q4 = true;
                quant_explicit = true;
            }
            "-i" | "--image" | "--ref-image" => {
                idx += 1;
                let val = args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --image value"))?;
                if image.is_none() {
                    image = Some(val.clone());
                }
                images.push(val);
            }
            "-p" | "--port" => {
                idx += 1;
                port = args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --port value"))?.parse()?;
            }
            "--ctx" => {
                idx += 1;
                ctx = args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --ctx value"))?.parse()?;
            }
            "--max-seqs" => {
                idx += 1;
                max_seqs = args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --max-seqs value"))?.parse()?;
            }
            "-n" | "--max-tokens" => {
                idx += 1;
                max_tokens = args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --max-tokens value"))?.parse()?;
            }
            "--api-key" => {
                idx += 1;
                api_key = args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --api-key value"))?;
            }
            "--metrics-auth" => {
                metrics_auth = true;
            }
            "--gpus" => {
                idx += 1;
                gpus = args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --gpus value"))?;
            }
            "--tp" => {
                idx += 1;
                let raw = args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --tp value"))?;
                if raw.trim().eq_ignore_ascii_case("auto") {
                    tp_auto = true;
                    tp = 1;
                } else {
                    tp_auto = false;
                    let parsed: usize = raw.trim().parse()?;
                    if parsed == 0 || parsed > 2 {
                        anyhow::bail!("--tp must be 1, 2, or auto (got {raw})");
                    }
                    tp = parsed;
                }
            }
            "--ep" => {
                idx += 1;
                let raw = args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --ep value"))?;
                let parsed: usize = raw.trim().parse()?;
                if parsed == 0 || parsed > 2 {
                    anyhow::bail!("--ep must be 1 or 2 (got {raw})");
                }
                ep = parsed;
            }
            "--prefill-chunk-size" => {
                idx += 1;
                prefill_chunk_size = args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --prefill-chunk-size value"))?.parse()?;
            }
            "--kv-block-size" => {
                idx += 1;
                kv_block_size = args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --kv-block-size value"))?.parse()?;
            }
            "--kv-cache" => {
                idx += 1;
                let v = args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --kv-cache value"))?;
                std::env::set_var("RAD_KV_CACHE", &v);
            }
            "--no-spec" => {
                use_spec = false;
            }
            "--suffix" => {
                use_spec = true;
                std::env::set_var("RAD_SUFFIX_SPEC", "1");
                std::env::set_var("RAD_AUTO_MTP", "0");
                dflash2 = None;
                ubtree = None;
                mtp = None;
            }
            "--no-vision" => {
                use_vision = false;
            }
            "--model-name" | "--name" => {
                idx += 1;
                model_name = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --model-name value"))?);
            }
            "--thinking" => {
                thinking = true;
            }
            "--ui" => {
                ui_enabled = true;
            }
            "--ui-port" => {
                idx += 1;
                ui_port = args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --ui-port value"))?.parse()?;
                ui_enabled = true;
            }
            "--ui-tls-port" => {
                idx += 1;
                ui_tls_port_explicit = Some(args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --ui-tls-port value"))?.parse()?);
                ui_enabled = true;
            }
            "--ui-no-tls" => {
                ui_no_tls = true;
            }
            "--ui-tls-cert" => {
                idx += 1;
                ui_tls_cert = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --ui-tls-cert value"))?);
            }
            "--ui-tls-key" => {
                idx += 1;
                ui_tls_key = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --ui-tls-key value"))?);
            }
            "--ui-host" => {
                idx += 1;
                ui_host = args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --ui-host value"))?;
            }
            "--ui-no-auth" => {
                ui_no_auth = true;
            }
            "--smart-unload" => {
                smart_unload = true;
            }
            "--idle-unload-secs" => {
                idx += 1;
                idle_unload_secs = args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --idle-unload-secs value"))?.parse()?;
                smart_unload = true;
            }
            "--image-port" => {
                idx += 1;
                image_port = Some(args.get(idx).ok_or_else(|| anyhow::anyhow!("missing --image-port value"))?.parse()?);
            }
            "--models-dir" => {
                idx += 1;
                models_dir = Some(args.get(idx).cloned().ok_or_else(|| anyhow::anyhow!("missing --models-dir value"))?);
            }
            other if !other.starts_with('-') && cmd == "serve" && positional_model.is_none() => {
                positional_model = Some(other.to_string());
            }
            other if !other.starts_with('-') && (cmd == "run" || cmd == "imagine" || cmd == "video" || cmd == "audio" || cmd == "speak" || cmd == "music") && positional_model.is_none() && prompt.is_none() && models_hub::looks_like_model_spec(other) && args.get(idx + 1).map(|s| !s.starts_with('-')).unwrap_or(false) => {
                positional_model = Some(other.to_string());
            }
            other if !other.starts_with('-') && (cmd == "run" || cmd == "imagine" || cmd == "video" || cmd == "audio" || cmd == "speak" || cmd == "music" || cmd == "cluster") && prompt.is_none() => {
                prompt = Some(other.to_string());
            }
            other if !other.starts_with('-') && cmd == "cluster" && cluster_prompt.is_none() => {
                cluster_prompt = Some(other.to_string());
            }
            other if !mflash_hook::parse_mflash_cli_flag(&args, &mut idx)? => anyhow::bail!("unknown argument: {other} (run `rad --help`)"),
            _ => {}
        }
        idx += 1;
    }

    if let Some(ref pspec) = positional_model {
        let expected = match cmd.as_str() {
            "imagine" => Some(models_hub::ModelModality::Image),
            "video" => Some(models_hub::ModelModality::Video),
            "audio" | "speak" | "music" => Some(models_hub::ModelModality::Audio),
            "run" => Some(models_hub::ModelModality::Llm),
            _ => None,
        };
        let resolved = models_hub::resolve_or_download(pspec, expected)?;
        if !quant_explicit && resolved.prefer_q8 {
            prefer_q4 = false;
        }
        if use_spec && !dflash2_explicit && dstreamer.is_none() && dflash2.is_none() && ubtree.is_none() && mtp.is_none() {
            if let Some(df) = resolved.dflash2 {
                dstreamer = Some(df.clone());
                dflash2 = Some(df);
            }
        } else if dflash2.is_none() {
            dflash2 = resolved.dflash2;
        }
        match resolved.modality {
            models_hub::ModelModality::Image => {
                if image_model.is_none() {
                    image_model = Some(resolved.path);
                }
            }
            models_hub::ModelModality::Video => {
                if video_model.is_none() {
                    video_model = Some(resolved.path);
                }
            }
            models_hub::ModelModality::Audio => {
                if audio_model.is_none() {
                    audio_model = Some(resolved.path);
                }
            }
            models_hub::ModelModality::ThreeD => {
                if mesh3d_model.is_none() {
                    mesh3d_model = Some(resolved.path);
                }
            }
            models_hub::ModelModality::Llm => {
                if !model_explicit {
                    model = resolved.path;
                    model_explicit = true;
                }
            }
            models_hub::ModelModality::Drafter => {
                if dstreamer.is_none() {
                    dstreamer = Some(resolved.path);
                }
            }
            models_hub::ModelModality::Decision => {}
        }
    }

    if model_explicit && !Path::new(&model).exists() && models_hub::looks_like_model_spec(&model) {
        let resolved = models_hub::resolve_or_download(&model, Some(models_hub::ModelModality::Llm))?;
        if !quant_explicit && resolved.prefer_q8 {
            prefer_q4 = false;
        }
        if use_spec && !dflash2_explicit && dstreamer.is_none() && dflash2.is_none() && ubtree.is_none() && mtp.is_none() {
            if let Some(df) = resolved.dflash2 {
                dstreamer = Some(df.clone());
                dflash2 = Some(df);
            }
        } else if dflash2.is_none() {
            dflash2 = resolved.dflash2;
        }
        model = resolved.path;
    }

    if let Some(ref im) = image_model.clone() {
        if !Path::new(im).exists() && models_hub::looks_like_model_spec(im) {
            let resolved = models_hub::resolve_or_download(im, Some(models_hub::ModelModality::Image))?;
            if !quant_explicit && resolved.prefer_q8 {
                prefer_q4 = false;
            }
            image_model = Some(resolved.path);
        }
    }

    if let Some(ref vm) = video_model.clone() {
        if !Path::new(vm).exists() && models_hub::looks_like_model_spec(vm) {
            let resolved = models_hub::resolve_or_download(vm, Some(models_hub::ModelModality::Video))?;
            video_model = Some(resolved.path);
        }
    }

    if let Some(ref am) = audio_model.clone() {
        if !Path::new(am).exists() && models_hub::looks_like_model_spec(am) {
            let resolved = models_hub::resolve_or_download(am, Some(models_hub::ModelModality::Audio))?;
            audio_model = Some(resolved.path);
        }
    }

    if tokenizer.is_none() {
        let is_ink = model.to_ascii_lowercase().contains("inkling");
        tokenizer = if is_ink {
            resolve_sibling(&model, &["tokenizer.json", "../inkling2-src/tokenizer.json"])
        } else {
            resolve_sibling(&model, &["tokenizer.json", "tokenizer-compat/tokenizer.json", "tiktoken.model"])
        };
        if tokenizer.is_none() && (model.ends_with(".gguf") || rad_core::weights::radfile::is_rad_file(Path::new(&model))) {
            tokenizer = Some(model.clone());
        } else if tokenizer.is_none() && Path::new(&model).is_dir() {
            if let Ok(rd) = std::fs::read_dir(&model) {
                let mut ggufs: Vec<std::path::PathBuf> = rd
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_file()
                            && matches!(p.extension().and_then(|s| s.to_str()), Some("gguf") | Some("rad"))
                            && !p
                                .file_name()
                                .and_then(|s| s.to_str())
                                .map(|n| {
                                    let l = n.to_ascii_lowercase();
                                    l.contains("mmproj") || l.contains("lora") || l.starts_with("dflash")
                                })
                                .unwrap_or(false)
                    })
                    .collect();
                ggufs.sort();
                if let Some(first) = ggufs.first() {
                    tokenizer = Some(first.to_string_lossy().into_owned());
                }
            }
        }
    }
    if ubtree.is_none() {
        if let Some(ref df) = dflash2 {
            if df.to_ascii_lowercase().contains("ubtree") {
                ubtree = Some(df.clone());
            }
        }
    }
    if ubtree.is_none() {
        ubtree = resolve_sibling(&model, &["ubtree/model.safetensors", "ubtree"]);
    }
    if use_spec && !dflash2_explicit && dstreamer.is_none() && dflash2.is_none() && ubtree.is_none() && mtp.is_none() {
        if let Some(auto_spec) = auto_detect_llm_drafter(Path::new(&model), models_dir.as_deref().map(Path::new)) {
            if let Some(ds_path) = auto_spec.strip_prefix("dstreamer:") {
                dstreamer = Some(ds_path.to_string());
                dflash2 = Some(ds_path.to_string());
            } else {
                dflash2 = Some(auto_spec);
            }
        }
    }
    if dflash2.is_none() && dstreamer.is_none() && mtp.is_none() {
        let lo = model.to_ascii_lowercase();
        let is_ink = lo.contains("inkling");
        let is_q4 = lo.contains("qwen4") || lo.contains("luceqwen4");
        let detected = if is_ink {
            resolve_sibling(&model, &["../inkling2-dflash2/model.safetensors", "dflash2/model.safetensors"])
        } else if is_q4 {
            resolve_sibling(&model, &["dflash2/model.safetensors", "../qwen4-35b-a3b-dflash2/model.safetensors"])
        } else {
            resolve_sibling(&model, &["dflash2/model.safetensors"])
        };
        if let Some(found) = detected {
            if use_spec && !dflash2_explicit && !is_ink {
                dstreamer = Some(found.clone());
            }
            dflash2 = Some(found);
        }
        if dflash2.is_none() && dstreamer.is_none() {
            let p = Path::new(&model);
            let dir = if p.is_dir() { p } else { p.parent().unwrap_or(Path::new(".")) };
            if let Ok(rd) = std::fs::read_dir(dir) {
                let mut cands: Vec<String> = rd
                    .flatten()
                    .map(|e| e.path())
                    .filter(|f| {
                        f.is_file()
                            && f.file_name()
                                .and_then(|s| s.to_str())
                                .map(|n| {
                                    let lo = n.to_ascii_lowercase();
                                    lo.starts_with("dflash") && lo.ends_with(".gguf")
                                })
                                .unwrap_or(false)
                    })
                    .filter_map(|f| f.to_str().map(|s| s.to_string()))
                    .collect();
                cands.sort();
                if let Some(found) = cands.into_iter().next() {
                    if use_spec && !dflash2_explicit {
                        dstreamer = Some(found.clone());
                    }
                    dflash2 = Some(found);
                }
            }
        }
    }
    if dspark.is_none() {
        dspark = resolve_sibling(&model, &["dspark-Inkling-2-Mini-Q8_0.gguf", "dspark.gguf"]);
    }
    if mmproj.is_none() {
        if rad_core::weights::radfile::is_rad_file(Path::new(&model)) {
            if let Ok(r) = rad_core::weights::radfile::RadFile::open(Path::new(&model)) {
                if r.has_vision() {
                    mmproj = Some(model.clone());
                }
            }
        }
    }
    if mmproj.is_none() {
        mmproj = resolve_sibling(&model, &["mmproj-F16.gguf", "mmproj.gguf", "../mmproj-F16.gguf", "../mmproj.gguf"]);
        if mmproj.is_none() {
            let p = Path::new(&model);
            let dir = if p.is_dir() { p } else { p.parent().unwrap_or(Path::new(".")) };
            let mut search_dirs = vec![dir.to_path_buf()];
            if let Some(par) = dir.parent() {
                search_dirs.push(par.to_path_buf());
            }
            for sdir in search_dirs {
                if let Ok(rd) = std::fs::read_dir(&sdir) {
                    let mut cands: Vec<String> = rd
                        .flatten()
                        .map(|e| e.path())
                        .filter(|f| {
                            f.is_file()
                                && f.file_name()
                                    .and_then(|s| s.to_str())
                                    .map(|n| {
                                        let lo = n.to_ascii_lowercase();
                                        lo.starts_with("mmproj") && lo.ends_with(".gguf")
                                    })
                                    .unwrap_or(false)
                        })
                        .filter_map(|f| f.to_str().map(|s| s.to_string()))
                        .collect();
                    cands.sort();
                    if let Some(found) = cands.into_iter().next() {
                        mmproj = Some(found);
                        break;
                    }
                }
            }
        }
    }
    if loop_adapter.is_none() {
        if let Some(lp) = resolve_sibling(&model, &["loop/loop_adapter_mlx.safetensors"]) {
            loop_adapter = Some(lp);
        }
    }

    Ok(CliOpts {
        cmd,
        prompt,
        image,
        images,
        mask,
        model,
        model_name,
        model_explicit,
        tokenizer,
        dflash2,
        dspark,
        ubtree,
        ubtree_nodes,
        dstreamer,
        dstreamer_window,
        mtp,
        mtp_depth,
        engine,
        trust_remote_code,
        mmproj,
        mmproj_explicit,
        lora,
        loop_adapter,
        loop_depth,
        loopcd_omega,
        loopcd_ref,
        image_model,
        video_model,
        mesh3d_model,
        mesh3d_dino,
        mesh3d_resolution,
        mesh3d_no_texture,
        lipsync_model,
        lipsync_video,
        lipsync_audio,
        lipsync_face_box,
        audio_model,
        audio_voice,
        audio_language,
        audio_instructions,
        audio_lyrics,
        audio_duration,
        audio_speed,
        audio_bpm,
        audio_ref,
        video_turbo,
        video_ref2va,
        audio_vae,
        video_frames,
        video_fps,
        cluster_enabled,
        cluster_port,
        cluster_join,
        cluster_mode,
        cluster_codec,
        cluster_prompt,
        vae,
        text_encoder,
        te_tokenizer,
        out_path,
        width,
        height,
        steps,
        guidance,
        seed,
        prefer_q4,
        api_key,
        metrics_auth,
        prefill_chunk_size,
        kv_block_size,
        ctx,
        max_seqs,
        max_tokens,
        port,
        image_port,
        gpus,
        tp,
        tp_auto,
        ep,
        use_spec,
        use_vision,
        thinking,
        ui_enabled,
        ui_port,
        ui_tls_port: if ui_no_tls { None } else { Some(ui_tls_port_explicit.unwrap_or_else(|| ui_port.saturating_add(1))) },
        ui_tls_cert,
        ui_tls_key,
        ui_host,
        ui_no_auth,
        smart_unload,
        idle_unload_secs,
        models_dir,
    })
}

pub(crate) fn build_loop_opts(opts: &CliOpts) -> Option<LoopAdapterOpts> {
    opts.loop_adapter.as_ref().map(|p| LoopAdapterOpts {
        path: std::path::PathBuf::from(p),
        depth: opts.loop_depth,
        cd_omega: opts.loopcd_omega,
        cd_ref: opts.loopcd_ref.clone(),
    })
}

pub(crate) fn load_standard_with_adapters(
    model_path: &str,
    ctx: usize,
    prefer_q4: bool,
    lora: Option<&str>,
    loop_opts: Option<&LoopAdapterOpts>,
) -> anyhow::Result<StandardLlm> {
    let gguf_lora = lora.filter(|p| p.to_ascii_lowercase().ends_with(".gguf")).map(Path::new);
    let mut engine = StandardLlm::load_with_lora(Path::new(model_path), ctx, prefer_q4, gguf_lora)?;
    if let Some(lo) = loop_opts {
        engine.attach_loop_adapter(lo)?;
    }
    Ok(engine)
}

pub(crate) fn load_drafter(opts: &CliOpts, engine: &mut InklingEngine, max_seqs: usize) -> anyhow::Result<Option<Drafter>> {
    if !opts.use_spec {
        return Ok(None);
    }
    if let Some(ref p) = opts.dflash2 {
        if Path::new(p).exists() {
            for &bk in &[8usize, 12, 16, 24, 32, 48, 64, 96, 128] {
                engine.capture_verify_graph(bk)?;
            }
            let mut d = DFlash2Drafter::load_multi(Path::new(p), opts.ctx, max_seqs)?;
            d.capture_draft_graph(engine, 8)?;
            return Ok(Some(Drafter::DFlash2(d)));
        }
    }
    if let Some(ref p) = opts.dspark {
        if Path::new(p).exists() {
            engine.capture_verify_graph(6)?;
            let mut d = DsparkDrafter::load_multi(Path::new(p), opts.ctx, max_seqs)?;
            d.capture_draft_graph(engine, 6)?;
            return Ok(Some(Drafter::Dspark(d)));
        }
    }
    Ok(None)
}

pub(crate) fn load_vision(opts: &CliOpts) -> anyhow::Result<Option<VisionEncoder>> {
    if !opts.use_vision {
        return Ok(None);
    }
    if let Some(ref p) = opts.mmproj {
        let path = Path::new(p);
        if path.exists() {
            let v = VisionEncoder::load(path)?;
            eprintln!(
                "rad vision: loaded {} (kind={:?}, {}x{}, patch={}, {} vision tokens, dim={})",
                p, v.kind, v.image_size, v.image_size, v.patch_size, v.out_tokens, v.proj_dim
            );
            return Ok(Some(v));
        }
        anyhow::bail!("vision mmproj path not found: {p}");
    }
    Ok(None)
}

fn resolve_image_tok_id(arch: ArchKind, tok: &Tokenizer) -> Option<i32> {
    if arch == ArchKind::MuseGlimmer {
        if let Some(id) = tok.token_to_id("<|patch|>") {
            return Some(id as i32);
        }
        return Some(200092);
    }
    if matches!(arch, ArchKind::Qwen4 | ArchKind::Qwen4Moe | ArchKind::Qwen3 | ArchKind::Qwen3Moe | ArchKind::Qwen2) {
        if let Some(id) = tok.token_to_id("<|image_pad|>") {
            return Some(id as i32);
        }
        if matches!(arch, ArchKind::Qwen4 | ArchKind::Qwen4Moe) {
            return Some(248056);
        }
    }
    tok.token_to_id("<|content_image|>")
        .or_else(|| tok.token_to_id("<|image_pad|>"))
        .or_else(|| tok.token_to_id("<|patch|>"))
        .or_else(|| tok.token_to_id("<image>"))
        .map(|id| id as i32)
}

fn resolve_gpu_ids(gpus_arg: &str) -> anyhow::Result<(Vec<i32>, usize)> {
    let trimmed = gpus_arg.trim();
    if trimmed.is_empty() {
        let topo = GpuTopology::probe(Some(&[0]))?;
        return Ok((vec![0], topo.p2p_pairs()));
    }
    if trimmed.eq_ignore_ascii_case("auto") {
        let topo = GpuTopology::probe(None)?;
        let min_vram = 16usize * 1024 * 1024 * 1024;
        let mut selected: Vec<i32> = topo
            .devices
            .iter()
            .filter(|d| d.total_bytes >= min_vram)
            .map(|d| d.id)
            .collect();
        if selected.is_empty() && !topo.devices.is_empty() {
            selected.push(topo.devices[0].id);
        }
        let sel_topo = GpuTopology::probe(Some(&selected))?;
        return Ok((selected, sel_topo.p2p_pairs()));
    }
    let mut ids = Vec::new();
    for part in trimmed.split(',') {
        let p = part.trim();
        if !p.is_empty() {
            ids.push(p.parse::<i32>().map_err(|_| anyhow::anyhow!("invalid GPU id: {p}"))?);
        }
    }
    if ids.is_empty() {
        ids.push(0);
    }
    let topo = GpuTopology::probe(Some(&ids))?;
    Ok((ids, topo.p2p_pairs()))
}

pub(crate) fn load_tokenizer_auto(path: &str) -> anyhow::Result<Tokenizer> {
    let mut tok = if rad_core::weights::radfile::is_rad_file(Path::new(path)) {
        rad_core::weights::radfile::load_tokenizer_from_rad(Path::new(path))?
    } else if path.ends_with(".gguf") {
        rad_image::load_tokenizer_from_gguf(Path::new(path))?
    } else if path.ends_with(".model") || path.ends_with(".tiktoken") {
        rad_image::load_tokenizer_from_tiktoken(Path::new(path))?
    } else {
        Tokenizer::from_file(path).map_err(|e| anyhow::anyhow!("tokenizer {path}: {e}"))?
    };
    let _ = tok.with_truncation(None);
    Ok(tok)
}

pub(crate) fn detect_arch(path: &str) -> ArchKind {
    if let Ok(src) = WeightSource::open(Path::new(path)) {
        if let Ok(cfg) = LlmConfig::detect(&src) {
            return cfg.arch;
        }
    }
    ArchKind::Inkling2
}

fn resolve_llm_model_file(raw: &Path) -> std::path::PathBuf {
    if !raw.is_dir() {
        return raw.to_path_buf();
    }
    let Ok(rd) = std::fs::read_dir(raw) else {
        return raw.to_path_buf();
    };
    let mut ggufs: Vec<std::path::PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            if !p.is_file() {
                return false;
            }
            let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
            (n.ends_with(".gguf") || n.ends_with(".rad"))
                && !n.contains("mmproj")
                && !n.contains("dflash")
                && !n.contains("ubtree")
                && !n.contains("draft")
                && !n.contains("lora")
                && !n.contains("vae")
                && !n.contains("encoder")
        })
        .collect();
    ggufs.sort();
    if let Some(first_shard) = ggufs.iter().find(|p| {
        let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        n.contains("00001-of-")
    }) {
        return first_shard.clone();
    }
    if let Some(first) = ggufs.into_iter().next() {
        return first;
    }
    raw.to_path_buf()
}

fn is_dstreamer_checkpoint(path: &Path) -> bool {
    if path.is_file() {
        let n = path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        return n.ends_with(".pt") || n.contains("adapter.safetensors");
    }
    if path.is_dir() {
        return path.join("dstreamer_config.json").is_file()
            || path.join("adapter.pt").exists()
            || path.join("adapter.safetensors").exists();
    }
    false
}

fn find_colocated_dflash_gguf(base: &Path) -> Option<std::path::PathBuf> {
    let rd = std::fs::read_dir(base).ok()?;
    let mut hits: Vec<std::path::PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file() && {
                let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                n.contains("dflash") && n.ends_with(".gguf")
            }
        })
        .collect();
    hits.sort();
    hits.into_iter().next()
}

fn auto_detect_llm_drafter(model_path: &Path, models_dir: Option<&Path>) -> Option<String> {
    if rad_core::weights::radfile::is_rad_file(model_path) {
        if let Ok(r) = rad_core::weights::radfile::RadFile::open(model_path) {
            if r.has_dflash() {
                return Some(format!("dstreamer:{}", model_path.to_string_lossy()));
            }
        }
    }
    let base = if model_path.is_dir() { model_path } else { model_path.parent()? };
    if base.join("dstreamer").is_dir() {
        return Some(format!("dstreamer:{}", base.join("dstreamer").to_string_lossy()));
    }
    let root = models_dir.or_else(|| base.parent());
    let dir_name = base.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let file_name = model_path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let low = format!("{} {}", dir_name.to_ascii_lowercase(), file_name.to_ascii_lowercase());
    if let Some(root) = root {
        let ds_root = root.join("dstreamer");
        let dr_root = root.join("drafters");
        let mut pref_ds: Vec<std::path::PathBuf> = vec![
            root.join(format!("{dir_name}-dstreamer")),
            ds_root.join(dir_name),
        ];
        if low.contains("qwen4") && low.contains("35b") {
            pref_ds.push(ds_root.join("qwen4-35b-a3b-ring5-k8"));
            pref_ds.push(ds_root.join("qwen4-35b-a3b-ring-k12"));
            pref_ds.push(ds_root.join("qwen4-35b-a3b-hybrid-gru-k8"));
            pref_ds.push(ds_root.join("qwen4-35b-a3b-taps-k4"));
            pref_ds.push(ds_root.join("qwen4-35b-a3b-hybrid-k4"));
            pref_ds.push(dr_root.join("dflash2-qwen4-35b-a3b"));
            pref_ds.push(root.join("drafts").join("dflash2-qwen4-35b-a3b"));
            pref_ds.push(root.join("drafts").join("qwen4-35b-a3b-dflash2"));
            pref_ds.push(root.join("dflash2-qwen4-35b-a3b"));
            pref_ds.push(root.join("qwen4-35b-a3b-dflash2"));
        }
        if low.contains("qwen3") && low.contains("4b") {
            pref_ds.push(ds_root.join("qwen3-4b-gru-k16"));
            pref_ds.push(ds_root.join("qwen3-4b-k4"));
            pref_ds.push(root.join("dstreamer-qwen3-4b-gru-k16"));
            pref_ds.push(root.join("dstreamer-qwen3-4b-k4"));
            pref_ds.push(dr_root.join("dflash-qwen3-4b-b16"));
            pref_ds.push(root.join("dflash-qwen3-4b-b16"));
            pref_ds.push(root.join("qwen3-4b-dflash"));
        }
        if low.contains("muse") && low.contains("glimmer") {
            if let Some(gg) = find_colocated_dflash_gguf(base) {
                pref_ds.push(gg);
            }
            pref_ds.push(dr_root.join("dflash2-muse-glimmer-1.5-30b").join("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"));
            pref_ds.push(root.join("dflash2-muse-glimmer-1.5-30b").join("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"));
        }
        for c in pref_ds {
            if c.exists() {
                return Some(format!("dstreamer:{}", c.to_string_lossy()));
            }
        }
    }
    if let Some(gg) = find_colocated_dflash_gguf(base) {
        return Some(format!("dstreamer:{}", gg.to_string_lossy()));
    }
    if base.join("dflash2").is_dir() {
        return Some(format!("dstreamer:{}", base.join("dflash2").to_string_lossy()));
    }
    let root = root?;
    let ds_cands: Vec<std::path::PathBuf> = vec![
        root.join(format!("{dir_name}-dflash2")),
    ];
    for c in ds_cands {
        if c.exists() {
            return Some(format!("dstreamer:{}", c.to_string_lossy()));
        }
    }
    let mut cands: Vec<std::path::PathBuf> = vec![
        root.join(format!("{dir_name}-ubtree")),
    ];
    if low.contains("inkling2") || low.contains("inkling-2") {
        cands.push(root.join("dflash2-inkling-2-mini"));
        cands.push(root.join("drafters").join("dflash2-inkling-2-mini"));
        cands.push(root.join("inkling2-dflash2"));
    }
    for c in cands {
        if c.exists() {
            return Some(c.to_string_lossy().into_owned());
        }
    }
    None
}

fn auto_detect_llm_mmproj(model_path: &Path) -> Option<String> {
    if rad_core::weights::radfile::is_rad_file(model_path) {
        if let Ok(r) = rad_core::weights::radfile::RadFile::open(model_path) {
            if r.has_vision() {
                return Some(model_path.to_string_lossy().into_owned());
            }
        }
    }
    let base = if model_path.is_dir() { model_path } else { model_path.parent()? };
    let rd = std::fs::read_dir(base).ok()?;
    let mut hits: Vec<std::path::PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file() && {
                let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                n.contains("mmproj") && (n.ends_with(".gguf") || n.ends_with(".safetensors"))
            }
        })
        .collect();
    hits.sort();
    hits.into_iter().next().map(|p| p.to_string_lossy().into_owned())
}

fn load_llm_tokenizer_for_path(resolved: &Path) -> anyhow::Result<Arc<Tokenizer>> {
    let base = if resolved.is_dir() { resolved } else { resolved.parent().unwrap_or(Path::new(".")) };
    let cands = [
        base.join("tokenizer.json"),
        base.parent().map(|p| p.join("tokenizer.json")).unwrap_or_else(|| std::path::PathBuf::from("tokenizer.json")),
    ];
    for c in cands {
        if c.is_file() {
            if let Ok(t) = Tokenizer::from_file(&c) {
                return Ok(Arc::new(t));
            }
        }
    }
    let tekken_cands = [
        base.join("tekken.json"),
        base.parent().map(|p| p.join("tekken.json")).unwrap_or_else(|| std::path::PathBuf::from("tekken.json")),
    ];
    for tc in tekken_cands {
        if tc.is_file() {
            if let Ok(t) = rad_image::load_tokenizer_from_tekken(&tc) {
                return Ok(Arc::new(t));
            }
        }
    }
    if resolved.is_file() && rad_core::weights::radfile::is_rad_file(resolved) {
        return Ok(Arc::new(rad_core::weights::radfile::load_tokenizer_from_rad(resolved)?));
    }
    if resolved.is_file() && resolved.extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("gguf")).unwrap_or(false) {
        return Ok(Arc::new(rad_image::load_tokenizer_from_gguf(resolved)?));
    }
    anyhow::bail!("could not locate tokenizer.json or GGUF tokenizer for {}", resolved.display())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_llm_runtime_from_path(
    model_path: std::path::PathBuf,
    alias_override: Option<String>,
    drafter_override: Option<String>,
    ctx: usize,
    max_seqs: usize,
    gpu_ids: &[i32],
    prefer_q4: bool,
    use_spec: bool,
    ubtree_nodes: usize,
    mtp_depth: usize,
    prefill_chunk_size: usize,
    metrics: Arc<metrics::Metrics>,
    ui: Arc<ui_state::UiTelemetry>,
) -> anyhow::Result<(Arc<types::LlmRuntime>, ui_state::ModelArchMeta)> {
    let resolved = resolve_llm_model_file(&model_path);
    let resolved_str = resolved.to_string_lossy().into_owned();
    let tokenizer = load_llm_tokenizer_for_path(&resolved)?;
    let arch_kind = detect_arch(&resolved_str);
    let arch_meta = detect_arch_meta(&resolved_str);
    let raw_stem = if resolved.is_file() {
        resolved.file_stem().and_then(|s| s.to_str()).unwrap_or("rad")
    } else {
        resolved.file_name().and_then(|s| s.to_str()).unwrap_or("rad")
    };
    let clean_stem = strip_shard_suffix(raw_stem);
    let model_name = alias_override
        .as_deref()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .unwrap_or(clean_stem);
    let models_dir_cur = ui.get_models_dir();
    let raw_drafter_spec = match drafter_override.as_deref().map(|s| s.trim()) {
        Some("none") | Some("off") => None,
        Some("auto") | Some("auto:dstreamer") | None | Some("") => auto_detect_llm_drafter(&resolved, models_dir_cur.as_deref()),
        Some("auto:dflash2") => auto_detect_llm_drafter(&resolved, models_dir_cur.as_deref())
            .map(|s| s.trim_start_matches("dstreamer:").to_string()),
        Some(custom) => Some(custom.to_string()),
    };
    let (force_dstreamer, drafter_path) = match raw_drafter_spec.as_deref() {
        Some(s) if s.starts_with("dstreamer:") => (true, Some(s.trim_start_matches("dstreamer:").to_string())),
        Some(s) => (false, Some(s.to_string())),
        None => (false, None),
    };
    let mmproj_path = auto_detect_llm_mmproj(&resolved);
    let image_tok_id = tokenizer.token_to_id("<|content_image|>").map(|id| id as i32);
    let mut workers: Vec<WorkerHandle> = Vec::with_capacity(gpu_ids.len());
    let mut spec_enabled = false;
    let mut spec_mode: &'static str = "none";
    let mut vision_enabled = false;
    let mut vocab_grammar: Option<Arc<grammar::VocabGrammarTable>> = None;
    ui.set_llm_loading(true);
    let _ = ui.acquire_vram_owner(1, 180_000);
    for &dev_id in gpu_ids {
        rad_hip::set_device(dev_id).map_err(|e| anyhow::anyhow!("hipSetDevice({dev_id}) failed: rc={e}"))?;
        let _ = rad_hip::set_device_spin();
        let (job_tx, job_rx) = mpsc::unbounded_channel();
        let sched_metrics = metrics.clone();
        let worker_ui = ui.clone();
        let worker_model_name = model_name.clone();
        if arch_kind == ArchKind::Inkling2 {
            let mut engine = InklingEngine::load_multi(Path::new(&resolved_str), ctx, max_seqs)?;
            engine.capture_decode_graph()?;
            let drafter = if use_spec {
                if let Some(ref dp) = drafter_path {
                    if Path::new(dp).exists() {
                        let low_d = dp.to_ascii_lowercase();
                        if low_d.contains("dspark") {
                            let _ = engine.capture_verify_graph(6);
                            DsparkDrafter::load_multi(Path::new(dp), ctx, max_seqs.min(16))
                                .ok()
                                .map(|mut d| {
                                    let _ = d.capture_draft_graph(&engine, 6);
                                    Drafter::Dspark(d)
                                })
                        } else {
                            for &bk in &[8usize, 12, 16, 24, 32, 48, 64, 96, 128] {
                                let _ = engine.capture_verify_graph(bk);
                            }
                            DFlash2Drafter::load_multi(Path::new(dp), ctx, max_seqs.min(16))
                                .ok()
                                .map(|mut d| {
                                    let _ = d.capture_draft_graph(&engine, 8);
                                    Drafter::DFlash2(d)
                                })
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let vision = if let Some(ref mp) = mmproj_path {
                VisionEncoder::load(Path::new(mp)).ok()
            } else {
                None
            };
            spec_enabled = drafter.is_some();
            spec_mode = drafter.as_ref().map(|d| d.mode_name()).unwrap_or("none");
            vision_enabled = vision.is_some();
            let vg = vocab_grammar
                .get_or_insert_with(|| Arc::new(grammar::VocabGrammarTable::build(&tokenizer, engine.cfg.vocab_unpadded)))
                .clone();
            std::thread::spawn(move || {
                let _ = rad_hip::set_device(dev_id);
                run_scheduler(engine, drafter, vision, image_tok_id, vg, sched_metrics, prefill_chunk_size, job_rx);
                rad_core::clear_gpu_caches();
                worker_ui.set_llm_resident(false);
                worker_ui.release_vram_owner(1);
            });
        } else {
            let mut engine = load_standard_with_adapters(&resolved_str, ctx, prefer_q4, None, None)?;
            let ds_drafter = if use_spec {
                if let Some(ref dp) = drafter_path {
                    let p = Path::new(dp);
                    if p.exists() && (force_dstreamer || is_dstreamer_checkpoint(p)) {
                        if let Ok(ds) = DStreamerDrafter::load(p, &engine, prefer_q4) {
                            let _ = ds.configure_target(&mut engine);
                            Some(ds)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let ubt = if use_spec && ds_drafter.is_none() {
                if let Some(ref up) = drafter_path {
                    if Path::new(up).exists() {
                        UBTreeDrafter::load(Path::new(up), ctx, prefer_q4).ok()
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let auto_mtp = engine.cfg.n_nextn_layers > 0 && std::env::var("RAD_AUTO_MTP").map(|v| v != "0").unwrap_or(true);
            let mtp_path = if auto_mtp { Some(resolved_str.clone()) } else { None };
            let mtp = if use_spec && ds_drafter.is_none() && ubt.is_none() {
                mtp_path.as_deref().and_then(|mp| QwenMtpDrafter::load(Path::new(mp), &engine, prefer_q4).ok())
            } else {
                None
            };
            if ds_drafter.is_some() {
                spec_enabled = true;
                spec_mode = "dstreamer";
            } else if let Some(ref dr) = ubt {
                spec_enabled = true;
                spec_mode = if dr.is_pure_dflash { "dflash+suffix" } else { "ubtree+suffix" };
            } else if mtp.is_some() {
                spec_enabled = true;
                spec_mode = "mtp+suffix";
            } else if use_spec && engine.supports_suffix_spec() && std::env::var("RAD_SUFFIX_SPEC").map(|v| v != "0").unwrap_or(true) {
                spec_enabled = true;
                spec_mode = "suffix";
            }
            let std_img_tok_id = resolve_image_tok_id(arch_kind, &tokenizer);
            let vision = if let Some(ref mp) = mmproj_path {
                match VisionEncoder::load(Path::new(mp)) {
                    Ok(v) if v.proj_dim == engine.cfg.n_embd && std_img_tok_id.is_some() => Some(v),
                    _ => None,
                }
            } else {
                None
            };
            vision_enabled = vision.is_some();
            let reload_spec = StdReloadSpec {
                model_path: resolved_str.clone(),
                ctx,
                prefer_q4,
                use_spec,
                ubt_path: if ds_drafter.is_some() { None } else { drafter_path.clone() },
                dstreamer_path: if ds_drafter.is_some() { drafter_path.clone() } else { None },
                dstreamer_window: 0,
                mtp_path,
                mmproj_path: if vision_enabled { mmproj_path.clone() } else { None },
                lora_path: None,
                loop_opts: None,
                dev_id,
            };
            let vg = vocab_grammar
                .get_or_insert_with(|| Arc::new(grammar::VocabGrammarTable::build(&tokenizer, engine.cfg.vocab_size)))
                .clone();
            let warm_n = if engine.max_batch >= 4096 && engine.max_ctx > 4100 { 4096usize } else { 256usize };
            if engine.max_batch >= 256 && engine.max_ctx > warm_n + 24 && !cfg!(target_os = "macos") {
                let warm_toks = vec![1i32; warm_n];
                if let Ok(t0) = engine.prefill(&warm_toks) {
                    let _ = engine.step(t0);
                    engine.reset();
                }
            }
            let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<()>(1);
            std::thread::spawn(move || {
                let _ = rad_hip::set_device(dev_id);
                run_standard_worker(engine, ubt, ubtree_nodes, ds_drafter, mtp, mtp_depth, vision, std_img_tok_id, reload_spec, vg, sched_metrics, worker_ui, worker_model_name, prefill_chunk_size, job_rx, ready_tx, None);
            });
            let _ = ready_rx.recv();
        }
        workers.push(WorkerHandle {
            dev_id,
            job_tx,
            in_flight: Arc::new(AtomicU64::new(0)),
            last_prefix_hash: Arc::new(AtomicU64::new(0)),
        });
    }
    ui.set_llm_resident(true);
    let rt = Arc::new(types::LlmRuntime {
        workers,
        arch_kind,
        model_name,
        model_path: resolved_str,
        tokenizer,
        spec_enabled,
        spec_mode,
        vision_enabled,
        mmproj_path: if vision_enabled { mmproj_path } else { None },
        drafter_path,
        max_ctx: ctx,
        max_seqs,
    });
    Ok((rt, arch_meta))
}

fn detect_arch_meta(path: &str) -> ui_state::ModelArchMeta {
    if let Ok(src) = WeightSource::open(Path::new(path)) {
        if let Ok(cfg) = LlmConfig::detect(&src) {
            let mut layer_kinds = Vec::with_capacity(cfg.n_layer);
            let mut n_linear = 0usize;
            let mut n_attn = 0usize;
            for l in 0..cfg.n_layer {
                let is_lin = cfg.layer_is_linear.get(l).copied().unwrap_or(false);
                let is_ple = cfg.ple_layers.contains(&l);
                if is_lin {
                    n_linear += 1;
                    layer_kinds.push(if is_ple { 3 } else { 1 });
                } else {
                    n_attn += 1;
                    layer_kinds.push(if is_ple { 4 } else { 2 });
                }
            }
            return ui_state::ModelArchMeta {
                arch_name: cfg.arch_name,
                n_layer: cfg.n_layer,
                n_embd: cfg.n_embd,
                n_head: cfg.n_head,
                n_head_kv: cfg.n_head_kv,
                vocab_size: cfg.vocab_size,
                n_expert: cfg.n_expert,
                n_expert_used: cfg.n_expert_used,
                hc_mult: cfg.hc_mult,
                n_linear_layers: n_linear,
                n_attn_layers: n_attn,
                n_ple_layers: cfg.ple_layers.len(),
                n_mtp_layers: cfg.n_nextn_layers,
                layer_kinds,
            };
        }
    }
    ui_state::ModelArchMeta::default()
}

fn infer_models_dir(explicit: Option<&str>, model_path: &str, image_model: Option<&str>) -> Option<std::path::PathBuf> {
    if let Some(d) = explicit {
        return Some(rad_http::expand_tilde_path(d));
    }
    if let Some(saved) = ui_state::load_persisted_models_dir() {
        return Some(saved);
    }
    let mp = Path::new(model_path);
    if mp.exists() {
        if mp.is_file() {
            if let Some(parent) = mp.parent() {
                if let Some(grand) = parent.parent() {
                    let subdirs = std::fs::read_dir(grand)
                        .ok()
                        .map(|rd| rd.flatten().filter(|e| e.path().is_dir()).count())
                        .unwrap_or(0);
                    if subdirs >= 2 {
                        return Some(grand.to_path_buf());
                    }
                }
                return Some(parent.to_path_buf());
            }
        } else if let Some(parent) = mp.parent() {
            return Some(parent.to_path_buf());
        }
    }
    if let Some(im) = image_model {
        let ip = Path::new(im);
        if let Some(parent) = ip.parent() {
            return Some(parent.to_path_buf());
        }
    }
    Some(rad_http::default_hf_cache_dir())
}

fn main() -> anyhow::Result<()> {
    pin_to_performance_cores();
    tokio::runtime::Builder::new_multi_thread().enable_all().build()?.block_on(async_main())
}

async fn async_main() -> anyhow::Result<()> {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(first) = raw_args.first().map(|s| s.as_str()) {
        match first {
            "distill" => return train_eval_cmd::run_distill_cmd(&raw_args[1..]),
            "train" => return train_eval_cmd::run_train_cmd(&raw_args[1..]),
            "eval" => return train_eval_cmd::run_eval_cmd(&raw_args[1..]),
            "weightdojo" | "dojo" => return weightdojo_cmd::run_weightdojo_cmd(&raw_args[1..]),
            "pull" => return models_hub::run_pull_cmd(&raw_args[1..]),
            "list" | "models" => return models_hub::run_list_cmd(&raw_args[1..]),
            _ => {}
        }
    }
    let opts = parse_cli()?;
    let tok_path = opts.tokenizer.clone().unwrap_or_else(|| "./models/tokenizer.json".into());

    if opts.cmd == "bench" {
        return run_bench(&opts, &tok_path);
    }

    if opts.cmd == "video" {
        return video_cluster::run_video_cli(&opts);
    }

    if opts.cmd == "3d" {
        return mesh3d_api::run_mesh3d_cli(&opts);
    }

    if opts.cmd == "lipsync" {
        return video_cluster::run_lipsync_cli(&opts);
    }

    if opts.cmd == "audio" || opts.cmd == "speak" || opts.cmd == "music" {
        return audio_api::run_audio_cli(&opts);
    }

    if opts.cmd == "cluster" {
        return video_cluster::run_cluster_cli(&opts, &tok_path);
    }

    if opts.cmd == "imagine" {
        let user_prompt = opts.prompt.clone().ok_or_else(|| anyhow::anyhow!("rad imagine requires a <PROMPT>"))?;
        let img_m = opts.image_model.as_deref().ok_or_else(|| anyhow::anyhow!("rad imagine requires --image-model <PATH>"))?;
        let (dit_p, vae_p, te_p, te_tok_p) = resolve_flux3_paths(
            img_m,
            opts.vae.as_deref(),
            opts.text_encoder.as_deref(),
            opts.te_tokenizer.as_deref(),
        )?;
        let mut pipe = Flux3Pipeline::load_with_lora(&dit_p, &vae_p, &te_p, &te_tok_p, opts.prefer_q4, opts.lora.as_deref())?;
        let mut refs = Vec::new();
        for rp in &opts.images {
            refs.push(decode_b64_or_path(rp)?);
        }
        let mask_image = if let Some(ref mp) = opts.mask {
            Some(decode_b64_or_path(mp)?)
        } else {
            None
        };
        let fmt = ImageFormat::from_str_opt(Path::new(&opts.out_path).extension().and_then(|s| s.to_str()));
        let res = pipe.generate(&ImageGenRequest {
            prompt: user_prompt,
            negative_prompt: None,
            width: opts.width,
            height: opts.height,
            steps: opts.steps,
            guidance_scale: opts.guidance,
            seed: opts.seed,
            format: fmt,
            reference_images: refs,
            mask_image,
        })?;
        std::fs::write(&opts.out_path, &res.encoded)?;
        eprintln!(
            "saved {} ({}x{}, seed={}, text={:.0}ms, denoise={:.0}ms, vae={:.0}ms, total={:.2}s)",
            opts.out_path,
            res.width,
            res.height,
            res.seed,
            res.text_ms,
            res.denoise_ms,
            res.vae_ms,
            res.total_ms / 1000.0
        );
        return Ok(());
    }

    if opts.cmd == "info" {
        println!("RAD v{}", env!("CARGO_PKG_VERSION"));
        println!("  model:       {} (exists={})", opts.model, Path::new(&opts.model).exists());
        println!("  tokenizer:   {} (exists={})", tok_path, Path::new(&tok_path).exists());
        println!("  image_model: {:?}", opts.image_model);
        println!("  video_model: {:?}", opts.video_model);
        println!("  audio_model: {:?}", opts.audio_model);
        println!("  dflash2:     {:?}", opts.dflash2);
        println!("  dspark:      {:?}", opts.dspark);
        println!("  ubtree:      {:?} (nodes={})", opts.ubtree, opts.ubtree_nodes);
        println!("  dstreamer:   {:?} (window={})", opts.dstreamer, opts.dstreamer_window);
        println!("  mtp:         {:?} (depth={})", opts.mtp, opts.mtp_depth);
        println!("  engine:      {} (trust_remote_code={})", opts.engine, opts.trust_remote_code);
        println!("  mmproj:      {:?} (vision={})", opts.mmproj, opts.use_vision && opts.mmproj.is_some());
        println!("  ctx:         {}", opts.ctx);
        println!("  max_seqs:    {}", opts.max_seqs);
        println!("  port:        {}", opts.port);
        if let Ok(topo) = GpuTopology::probe(None) {
            println!("  gpus:        {} detected (p2p_pairs={})", topo.devices.len(), topo.p2p_pairs());
            for d in &topo.devices {
                let free_gb = d.free_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                let tot_gb = d.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                println!("    GPU {}: {:.2} / {:.2} GB free", d.id, free_gb, tot_gb);
            }
        }
        println!("  endpoints:   /v1/chat/completions, /v1/completions, /v1/responses, /v1/messages, /v1/images/generations, /v1/images/edits, /v1/videos/generations, /v1/audio/speech, /v1/audio/generations, /v1/audio/music, /v1/audio/voices, /fal-ai/*, /prompt");
        return Ok(());
    }

    if opts.cmd == "run" {
        let user_prompt = opts.prompt.clone().ok_or_else(|| anyhow::anyhow!("rad run requires a <PROMPT>"))?;
        let t0 = Instant::now();
        let tokenizer = load_tokenizer_auto(&tok_path)?;
        let arch = detect_arch(&opts.model);
        if arch != ArchKind::Inkling2 {
            let loop_opts = build_loop_opts(&opts);
            let mut engine = load_standard_with_adapters(&opts.model, opts.ctx, opts.prefer_q4, opts.lora.as_deref(), loop_opts.as_ref())?;
            let mut ds_drafter = if opts.use_spec && loop_opts.is_none() {
                if let Some(ref dp) = opts.dstreamer {
                    match DStreamerDrafter::load(Path::new(dp), &engine, opts.prefer_q4) {
                        Ok(ds) => {
                            ds.configure_target(&mut engine)?;
                            Some(ds)
                        }
                        Err(e) if opts.dflash2.is_some() => {
                            eprintln!("rad run: dStreamer unavailable for {} ({e}), falling back to DFlash-2", dp);
                            None
                        }
                        Err(e) => return Err(e),
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let ubt_path = opts.ubtree.as_deref().or(opts.dflash2.as_deref());
            let mut ubt = if opts.use_spec && ds_drafter.is_none() && loop_opts.is_none() {
                if let Some(up) = ubt_path {
                    if Path::new(up).exists() {
                        Some(UBTreeDrafter::load(Path::new(up), opts.ctx, opts.prefer_q4)?)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let auto_mtp = loop_opts.is_none() && engine.cfg.n_nextn_layers > 0 && std::env::var("RAD_AUTO_MTP").map(|v| v != "0").unwrap_or(true);
            let mtp_path = opts.mtp.as_deref().or(if auto_mtp { Some(opts.model.as_str()) } else { None });
            let mut mtp = if opts.use_spec && ds_drafter.is_none() && ubt.is_none() {
                if let Some(mp) = mtp_path {
                    if Path::new(mp).exists() {
                        QwenMtpDrafter::load(Path::new(mp), &engine, opts.prefer_q4).ok()
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            eprintln!(
                "rad loaded {} ({:?}, spec={}) in {:.2}s",
                engine.cfg.arch_name,
                arch,
                if let Some(ref ds) = ds_drafter {
                    ds.mode_label()
                } else if let Some(ref dr) = ubt {
                    if dr.is_pure_dflash { "dflash" } else { "ubtree" }
                } else if mtp.is_some() {
                    "mtp"
                } else {
                    "none"
                },
                t0.elapsed().as_secs_f64()
            );
            let mut vision = if opts.image.is_some() {
                let v = load_vision(&opts)?;
                if v.is_none() {
                    anyhow::bail!("--image was provided, but no mmproj GGUF was found or --no-vision was set (pass --mmproj <PATH>)");
                }
                if let Some(ref enc) = v {
                    if enc.proj_dim != engine.cfg.n_embd {
                        anyhow::bail!("vision mmproj dim {} != model hidden size {}", enc.proj_dim, engine.cfg.n_embd);
                    }
                }
                v
            } else {
                None
            };
            let msg_content = if let Some(ref img_p) = opts.image {
                serde_json::json!([
                    {"type": "image_url", "image_url": {"url": img_p}},
                    {"type": "text", "text": user_prompt}
                ])
            } else {
                serde_json::Value::String(user_prompt)
            };
            let (formatted, req_images, _) = crate::std_worker::format_prompt_for_arch_with_tools(
                arch,
                &[ChatMessage {
                    role: "user".into(),
                    content: msg_content,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    reasoning_content: None,
                }],
                None,
                opts.thinking,
            );
            let mut ids: Vec<i32> = tokenizer.encode(formatted, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
            let tp = Instant::now();
            let mut cur_tok = if !req_images.is_empty() {
                let vis = vision.as_mut().ok_or_else(|| anyhow::anyhow!("vision encoder not loaded"))?;
                let img_id = resolve_image_tok_id(arch, &tokenizer)
                    .ok_or_else(|| anyhow::anyhow!("tokenizer missing image placeholder token"))?;
                let mut encs: Vec<(Vec<f32>, usize)> = Vec::with_capacity(req_images.len());
                for u in &req_images {
                    encs.push(vis.encode_data_url_dynamic(u)?);
                }
                let mut exp: Vec<i32> = Vec::with_capacity(ids.len() + encs.iter().map(|(_, n)| *n).sum::<usize>());
                let mut spans: Vec<(usize, usize)> = Vec::new();
                let mut ii = 0usize;
                for &tid in &ids {
                    if tid == img_id && ii < encs.len() {
                        let start = exp.len();
                        for _ in 0..encs[ii].1 {
                            exp.push(img_id);
                        }
                        spans.push((start, ii));
                        ii += 1;
                    } else {
                        exp.push(tid);
                    }
                }
                if spans.is_empty() {
                    anyhow::bail!("image was provided, but prompt contained no image placeholder token");
                }
                ids = exp;
                let span_refs: Vec<(usize, &[f32])> = spans.iter().map(|&(s, idx)| (s, encs[idx].0.as_slice())).collect();
                engine.prefill_seq_with_embeds(0, &ids, &span_refs, ubt.as_mut())?
            } else if let Some(ref mut dr) = ubt {
                dr.reset();
                let (t, feats) = engine.prefill_with_capture(&ids, &dr.target_layer_ids)?;
                dr.inject_context(&feats, 0, ids.len())?;
                t
            } else if let Some(ref mut md) = mtp {
                let (t, d_hid0) = engine.prefill_for_mtp(&ids)?;
                md.prefill_from_target(&mut engine, &ids, t, &d_hid0)?;
                t
            } else {
                engine.prefill(&ids)?
            };
            let pp_ms = tp.elapsed().as_secs_f64() * 1000.0;
            let td = Instant::now();
            let mut emitted: Vec<u32> = Vec::new();
            let mut prev_len = 0usize;
            if let Some(ref mut ds) = ds_drafter {
                let win_k = if opts.dstreamer_window >= 2 { Some(opts.dstreamer_window) } else { None };
                while emitted.len() < opts.max_tokens {
                    if engine.is_eos(cur_tok) {
                        break;
                    }
                    let remain = opts.max_tokens - emitted.len();
                    let eff_k = win_k.unwrap_or_else(|| ds.window_size()).min(remain).max(1);
                    let res = ds.verify_and_commit_single(&mut engine, cur_tok, None, Some(eff_k))?;
                    let mut stop = false;
                    for &tk in &res.accepted_tokens {
                        if engine.is_eos(tk) {
                            stop = true;
                            break;
                        }
                        emitted.push(tk as u32);
                        if emitted.len() >= opts.max_tokens {
                            stop = true;
                            break;
                        }
                    }
                    let txt = tokenizer.decode(&emitted, true).unwrap_or_default();
                    if txt.len() > prev_len && txt.is_char_boundary(prev_len) && !txt.ends_with('\u{FFFD}') {
                        print!("{}", &txt[prev_len..]);
                        let _ = std::io::Write::flush(&mut std::io::stdout());
                        prev_len = txt.len();
                    }
                    cur_tok = res.next_pending;
                    if stop || engine.is_eos(cur_tok) {
                        break;
                    }
                }
            } else if let Some(ref mut dr) = ubt {
                let n_nodes = if opts.ubtree_nodes >= 2 { opts.ubtree_nodes } else { dr.default_tree_nodes };
                dr.index_prompt(&ids, cur_tok);
                while emitted.len() < opts.max_tokens {
                    if engine.is_eos(cur_tok) {
                        break;
                    }
                    let prop = if let Some(sp) = dr.propose_suffix(cur_tok, n_nodes.max(17) - 1) { sp } else { dr.draft_tree(cur_tok, &mut engine, n_nodes)? };
                    let pos0 = engine.pos;
                    let preds = engine.verify_ubtree(
                        &prop.tokens,
                        &prop.parents,
                        &prop.depths,
                        &prop.anc,
                        &dr.target_layer_ids,
                    )?;
                    let mut path: Vec<i32> = Vec::with_capacity(dr.block_size.max(prop.tokens.len()));
                    let mut obs: Vec<i32> = Vec::with_capacity(dr.block_size.max(prop.tokens.len()));
                    let mut cur = 0usize;
                    path.push(0);
                    let mut stop = false;
                    let last_pred;
                    loop {
                        let tok_here = prop.tokens[cur];
                        if engine.is_eos(tok_here) {
                            stop = true;
                            last_pred = tok_here;
                            break;
                        }
                        emitted.push(tok_here as u32);
                        if emitted.len() >= opts.max_tokens {
                            stop = true;
                            last_pred = preds[cur];
                            break;
                        }
                        let pred = preds[cur];
                        if engine.is_eos(pred) {
                            last_pred = pred;
                            break;
                        }
                        if let Some(ch) = (1..prop.tokens.len()).find(|&c| prop.parents[c] == cur as i32 && prop.tokens[c] == pred) {
                            path.push(ch as i32);
                            obs.push(prop.tokens[ch]);
                            cur = ch;
                        } else {
                            last_pred = pred;
                            break;
                        }
                    }
                    engine.commit_ubtree_async(&path)?;
                    dr.inject_accepted_path_dev(&engine, &path, pos0)?;
                    obs.push(last_pred);
                    dr.observe_tokens(&obs);
                    let txt = tokenizer.decode(&emitted, true).unwrap_or_default();
                    if txt.len() > prev_len {
                        print!("{}", &txt[prev_len..]);
                        let _ = std::io::Write::flush(&mut std::io::stdout());
                        prev_len = txt.len();
                    }
                    cur_tok = last_pred;
                    if stop || engine.is_eos(cur_tok) {
                        break;
                    }
                }
                engine.sync_stream();
            } else if let Some(ref mut md) = mtp {
                let depth = if opts.mtp_depth >= 1 { opts.mtp_depth } else { md.default_depth };
                while emitted.len() < opts.max_tokens {
                    if engine.is_eos(cur_tok) {
                        break;
                    }
                    let drafts = if let Some(suf) = md.propose_suffix(depth.max(8)) {
                        suf
                    } else {
                        md.sync_and_draft_chain(&mut engine, &[], std::ptr::null(), md.mtp_pos, depth, None)?
                    };
                    let mut chain = Vec::with_capacity(1 + drafts.len());
                    chain.push(cur_tok);
                    chain.extend_from_slice(&drafts);
                    let pos0 = engine.pos;
                    let preds = engine.verify_mtp_chain(&chain, None)?;
                    let mut n_acc = 1usize;
                    let mut stop = false;
                    for j in 0..drafts.len() {
                        if preds[j] == drafts[j] && !engine.is_eos(preds[j]) {
                            n_acc += 1;
                        } else {
                            break;
                        }
                    }
                    for j in 0..n_acc {
                        let tk = chain[j];
                        if engine.is_eos(tk) {
                            stop = true;
                            break;
                        }
                        emitted.push(tk as u32);
                        if emitted.len() >= opts.max_tokens {
                            stop = true;
                            break;
                        }
                    }
                    let last_pred = preds[n_acc - 1];
                    let path: Vec<i32> = (0..n_acc as i32).collect();
                    engine.commit_ubtree_async(&path)?;
                    let mut next_toks = Vec::with_capacity(n_acc);
                    for j in 0..(n_acc - 1) { next_toks.push(drafts[j]); }
                    next_toks.push(last_pred);
                    md.observe_tokens(&next_toks);
                    let h_ptr = engine.last_hidden_dev_ptr();
                    md.sync_and_draft_chain(&mut engine, &next_toks, h_ptr, pos0, 0, None)?;
                    let txt = tokenizer.decode(&emitted, true).unwrap_or_default();
                    if txt.len() > prev_len && txt.is_char_boundary(prev_len) && !txt.ends_with('\u{FFFD}') {
                        print!("{}", &txt[prev_len..]);
                        let _ = std::io::Write::flush(&mut std::io::stdout());
                        prev_len = txt.len();
                    }
                    cur_tok = last_pred;
                    if stop || engine.is_eos(cur_tok) {
                        break;
                    }
                }
            } else {
                while emitted.len() < opts.max_tokens {
                    if engine.is_eos(cur_tok) {
                        break;
                    }
                    emitted.push(cur_tok as u32);
                    let txt = tokenizer.decode(&emitted, true).unwrap_or_default();
                    if txt.len() > prev_len && txt.is_char_boundary(prev_len) && !txt.ends_with('\u{FFFD}') {
                        print!("{}", &txt[prev_len..]);
                        let _ = std::io::Write::flush(&mut std::io::stdout());
                        prev_len = txt.len();
                    }
                    cur_tok = engine.step(cur_tok)?;
                }
            }
            let dec_s = td.elapsed().as_secs_f64();
            println!();
            eprintln!(
                "stats: prompt={} tok ({:.1}ms, {:.1} tok/s) | gen={} tok ({:.2}s, {:.1} tok/s)",
                ids.len(),
                pp_ms,
                ids.len() as f64 / (pp_ms / 1000.0).max(1e-6),
                emitted.len(),
                dec_s,
                emitted.len() as f64 / dec_s.max(1e-6)
            );
            return Ok(());
        }

        let image_tok_id = tokenizer.token_to_id("<|content_image|>").map(|id| id as i32);
        let mut engine = InklingEngine::load(Path::new(&opts.model), opts.ctx)?;
        if let Some(ref lp) = opts.lora {
            let meta = engine.load_lora_file(Path::new(lp))?;
            eprintln!("rad loaded LoRA {} (rank={}, alpha={})", lp, meta.rank, meta.alpha);
        }
        engine.capture_decode_graph()?;
        let mut drafter = load_drafter(&opts, &mut engine, 1)?;
        let mut vision = if opts.image.is_some() {
            let v = load_vision(&opts)?;
            if v.is_none() {
                anyhow::bail!("--image was provided, but no mmproj GGUF was found or --no-vision was set (pass --mmproj <PATH>)");
            }
            v
        } else {
            None
        };
        let spec_mode = drafter.as_ref().map(|d| d.mode_name()).unwrap_or("none");
        eprintln!("rad loaded in {:.2}s (spec={}, vision={})", t0.elapsed().as_secs_f64(), spec_mode, vision.is_some());
        let (images, prompt_content) = if let Some(ref img_path) = opts.image {
            (vec![img_path.clone()], format!("<|content_image|>{user_prompt}"))
        } else {
            (Vec::new(), user_prompt)
        };
        let formatted = format_prompt(
            &[ChatMessage { role: "user".into(), content: serde_json::Value::String(prompt_content), tool_calls: None, tool_call_id: None, name: None, reasoning_content: None }],
            opts.thinking,
        );
        let ids: Vec<i32> = tokenizer.encode(formatted, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
        let tp = Instant::now();
        let (mut cur_tok, _, actual_prompt_n) = prefill_with_drafter(&mut engine, 0, &ids, &images, image_tok_id, drafter.as_mut(), vision.as_mut())?;
        let pp_ms = tp.elapsed().as_secs_f64() * 1000.0;
        let td = Instant::now();
        let mut emitted: Vec<u32> = Vec::new();
        let mut prev_len = 0usize;
        if let Some(ref mut dr) = drafter {
            let k_len = dr.spec_k();
            while emitted.len() < opts.max_tokens {
                if cur_tok == 200006 || cur_tok == 200008 { break; }
                let draft = dr.draft(cur_tok, &engine, k_len)?;
                let pos_before = engine.pos;
                let preds = engine.verify_batch(&draft)?;
                let mut n_acc = 1usize;
                for j in 0..(k_len - 1) {
                    if preds[j] == draft[j + 1] { n_acc += 1; } else { break; }
                }
                let mut stop = false;
                for j in 0..n_acc {
                    let t = draft[j];
                    if t == 200006 || t == 200008 { stop = true; break; }
                    emitted.push(t as u32);
                    if emitted.len() >= opts.max_tokens { stop = true; break; }
                }
                dr.inject_batch_seq(0, &engine, 0, pos_before, n_acc)?;
                let txt = tokenizer.decode(&emitted, true).unwrap_or_default();
                if txt.len() > prev_len {
                    print!("{}", &txt[prev_len..]);
                    let _ = std::io::Write::flush(&mut std::io::stdout());
                    prev_len = txt.len();
                }
                engine.rewind_verify_to(n_acc, k_len)?;
                cur_tok = preds[n_acc - 1];
                if stop { break; }
            }
        } else {
            while emitted.len() < opts.max_tokens {
                if cur_tok == 200006 || cur_tok == 200008 { break; }
                emitted.push(cur_tok as u32);
                let txt = tokenizer.decode(&emitted, true).unwrap_or_default();
                if txt.len() > prev_len {
                    print!("{}", &txt[prev_len..]);
                    let _ = std::io::Write::flush(&mut std::io::stdout());
                    prev_len = txt.len();
                }
                cur_tok = engine.step(cur_tok)?;
            }
        }
        let dec_s = td.elapsed().as_secs_f64();
        println!();
        eprintln!(
            "stats: prompt={} tok ({:.1}ms, {:.1} tok/s) | gen={} tok ({:.2}s, {:.1} tok/s)",
            actual_prompt_n, pp_ms, actual_prompt_n as f64 / (pp_ms / 1000.0).max(1e-6),
            emitted.len(), dec_s, emitted.len() as f64 / dec_s.max(1e-6)
        );
        return Ok(());
    }

    let t0 = Instant::now();
    if opts.engine.eq_ignore_ascii_case("transformers") {
        let api_keys: Vec<String> = opts
            .api_key
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        return transformers_worker::serve_transformers(&opts.model, opts.trust_remote_code, api_keys, opts.port).await;
    }
    let (mut gpu_ids, p2p_links) = resolve_gpu_ids(&opts.gpus)?;
    let tt_devs = rad_tenstorrent::discover_devices();
    let tt_800g_up = tt_devs.len() >= 2 && {
        let board = tt_devs.first().map(|d| d.board).unwrap_or(rad_tenstorrent::BlackholeBoard::P150a);
        let topo = rad_tenstorrent::probe_tp2_topology(0, 1, board);
        topo.link.is_800g_fabric() && tt_devs.iter().any(|d| d.active_eth_channels() > 0)
    };
    let eff_tp: usize = if opts.tp_auto {
        if tt_800g_up { 2 } else { 1 }
    } else {
        opts.tp
    };
    let eff_ep: usize = opts.ep.clamp(1, 2);
    let mut tt_tp2_active = false;
    if eff_tp > 1 || eff_ep > 1 {
        std::env::set_var("RAD_TP", eff_tp.to_string());
        std::env::set_var("RAD_EP", eff_ep.to_string());
        if !tt_devs.is_empty() || rad_tenstorrent::resident::is_tt_backend_requested() {
            if tt_devs.len() >= 2 {
                let mesh_ok = rad_tenstorrent::resident::mesh_init_tp2(0, 1);
                tt_tp2_active = mesh_ok || tt_800g_up || eff_tp == 2;
                gpu_ids = vec![0];
                eprintln!(
                    "rad serve: Blackhole 2x p150a TP={} EP={} (1x2 mesh_init={}, 800G_fabric={})",
                    eff_tp, eff_ep, mesh_ok, tt_800g_up
                );
            } else if std::env::var("RAD_TT_TP2_LOOPBACK").map(|v| v == "1").unwrap_or(false) {
                tt_tp2_active = true;
                gpu_ids = vec![0];
                eprintln!("rad serve: Blackhole TP={} EP={} single-card loopback mode active", eff_tp, eff_ep);
            } else {
                eprintln!(
                    "rad serve: --tp {} requested with {} Blackhole device(s); running with RAD_TP={} RAD_EP={}",
                    eff_tp,
                    tt_devs.len(),
                    eff_tp,
                    eff_ep
                );
            }
        } else {
            eprintln!(
                "rad serve: TP={} EP={} requested on {} GPU(s) (p2p_links={})",
                eff_tp,
                eff_ep,
                gpu_ids.len(),
                p2p_links
            );
        }
    }

    let load_llm = opts.model_explicit || (opts.image_model.is_none() && opts.video_model.is_none() && opts.mesh3d_model.is_none() && opts.audio_model.is_none());
    let cluster = if opts.cluster_enabled {
        let joins: Vec<String> = opts
            .cluster_join
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        Some(Arc::new(rad_cluster::ClusterRuntime::start(
            opts.cluster_port,
            rad_cluster::DEFAULT_DISCOVERY_PORT,
            opts.port,
            &joins,
        )?))
    } else {
        None
    };
    let kv_cache_mode = std::env::var("RAD_KV_CACHE").unwrap_or_else(|_| "f16".to_string());
    let arch_meta = if load_llm {
        detect_arch_meta(&opts.model)
    } else {
        ui_state::ModelArchMeta::default()
    };
    let models_dir = infer_models_dir(opts.models_dir.as_deref(), &opts.model, opts.image_model.as_deref());
    let init_ui_settings = ui_state::UiRuntimeSettings {
        spec_enabled: opts.use_spec,
        mtp_depth: opts.mtp_depth,
        prefix_cache_enabled: std::env::var("RAD_PREFIX_CACHE").map(|v| v != "0").unwrap_or(true),
        smart_unload_enabled: opts.smart_unload,
        idle_unload_secs: opts.idle_unload_secs.clamp(15, 86400),
        ..ui_state::UiRuntimeSettings::default()
    };
    let n_modalities = (load_llm as usize)
        + (opts.image_model.is_some() as usize)
        + (opts.audio_model.is_some() as usize)
        + (opts.video_model.is_some() as usize)
        + (opts.mesh3d_model.is_some() as usize);
    let vram_swap = opts.smart_unload || n_modalities >= 2;
    let models_dir_for_img = models_dir.clone();
    let ui = Arc::new(ui_state::UiTelemetry::new(
        if load_llm { opts.model.clone() } else { String::new() },
        opts.image_model.clone(),
        None,
        opts.audio_model.clone(),
        opts.video_model.clone(),
        opts.mesh3d_model.clone(),
        models_dir,
        kv_cache_mode,
        arch_meta,
        opts.ctx,
        opts.max_seqs,
        "none",
        init_ui_settings,
        opts.ui_port,
        opts.ui_enabled,
    ));
    ui.set_vram_swap(vram_swap);
    let audio_standby = (load_llm || opts.image_model.is_some()) && vram_swap;
    let audio_worker = audio_api::spawn_audio_worker(&opts, ui.clone(), audio_standby)?;
    let video_standby = (load_llm || opts.image_model.is_some() || opts.audio_model.is_some()) && vram_swap;
    let video_worker = video_cluster::spawn_video_worker(&opts, ui.clone(), video_standby)?;
    let mesh3d_standby = (load_llm || opts.image_model.is_some() || opts.audio_model.is_some() || opts.video_model.is_some()) && vram_swap;
    let mesh3d_worker = mesh3d_api::spawn_mesh3d_worker(&opts, ui.clone(), mesh3d_standby)?;

    let mut image_worker: Option<Arc<ImageWorker>> = None;
    let mut fallback_tok_path: Option<String> = None;
    if let Some(ref img_m) = opts.image_model {
        let (dit_p, vae_p, te_p, te_tok_p) = resolve_flux3_paths(
            img_m,
            opts.vae.as_deref(),
            opts.text_encoder.as_deref(),
            opts.te_tokenizer.as_deref(),
        )?;
        fallback_tok_path = Some(te_tok_p.to_string_lossy().into_owned());
        let start_standby = load_llm && vram_swap;
        image_worker = Some(ImageWorker::spawn(
            dit_p,
            vae_p,
            te_p,
            te_tok_p,
            opts.prefer_q4,
            opts.lora.clone(),
            start_standby,
            models_dir_for_img,
            ui.clone(),
        )?);
    }

    if fallback_tok_path.is_none() {
        if let Some(ref am) = opts.audio_model {
            if let Some(tp) = resolve_sibling(am, &["tokenizer.json"]) {
                fallback_tok_path = Some(tp);
            }
        }
    }

    let eff_tok_path = if load_llm {
        tok_path.clone()
    } else {
        fallback_tok_path.unwrap_or(tok_path.clone())
    };
    let tokenizer = Arc::new(if rad_core::weights::radfile::is_rad_file(Path::new(&eff_tok_path)) {
        rad_core::weights::radfile::load_tokenizer_from_rad(Path::new(&eff_tok_path))?
    } else if eff_tok_path.ends_with(".gguf") && Path::new(&eff_tok_path).is_file() {
        rad_image::load_tokenizer_from_gguf(Path::new(&eff_tok_path))?
    } else if Path::new(&eff_tok_path).is_file() {
        Tokenizer::from_file(&eff_tok_path).map_err(|e| anyhow::anyhow!("tokenizer {eff_tok_path}: {e}"))?
    } else if !load_llm {
        Tokenizer::from_bytes(br#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"<unk>":0},"unk_token":"<unk>"}}"#)
            .map_err(|e| anyhow::anyhow!("fallback tokenizer: {e}"))?
    } else {
        Tokenizer::from_file(&eff_tok_path).map_err(|e| anyhow::anyhow!("tokenizer {eff_tok_path}: {e}"))?
    });
    let image_tok_id = tokenizer.token_to_id("<|content_image|>").map(|id| id as i32);
    std::env::set_var("RAD_KV_BLOCK_SIZE", opts.kv_block_size.to_string());
    if std::env::var("RAD_STD_MAX_SEQS").is_err() && opts.max_seqs <= 256 {
        std::env::set_var("RAD_STD_MAX_SEQS", opts.max_seqs.to_string());
    }
    let metrics = Arc::new(metrics::Metrics::new());
    let api_keys: Vec<String> = opts
        .api_key
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    let mut workers: Vec<WorkerHandle> = Vec::with_capacity(gpu_ids.len());
    let mut spec_enabled = false;
    let mut spec_mode: &'static str = "none";
    let mut vision_enabled = false;
    let mut arch_kind = ArchKind::Inkling2;
    let mut tp_serve_active = false;
    let raw_stem = Path::new(&opts.model)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("rad");
    let clean_stem = strip_shard_suffix(raw_stem);
    let mut model_name = opts
        .model_name
        .as_deref()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .unwrap_or(clean_stem);
    if !load_llm {
        if let Some(ref iw) = image_worker {
            model_name = iw.model_id.clone();
        } else if let Some(ref aw) = audio_worker {
            model_name = aw.model_id.clone();
        } else if let Some(ref vw) = video_worker {
            model_name = vw.model_id.clone();
        }
    }

    if load_llm {
        arch_kind = detect_arch(&opts.model);
        let mut vocab_grammar: Option<Arc<grammar::VocabGrammarTable>> = None;
        for &dev_id in &gpu_ids {
            rad_hip::set_device(dev_id).map_err(|e| anyhow::anyhow!("hipSetDevice({dev_id}) failed: rc={e}"))?;
            let _ = rad_hip::set_device_spin();
            let (job_tx, job_rx) = mpsc::unbounded_channel();
            let sched_metrics = metrics.clone();
            let worker_ui = ui.clone();
            let worker_model_name = model_name.clone();
            if arch_kind == ArchKind::Inkling2 {
                let mut engine = InklingEngine::load_multi(Path::new(&opts.model), opts.ctx, opts.max_seqs)?;
                if let Some(ref lp) = opts.lora {
                    let meta = engine.load_lora_file(Path::new(lp))?;
                    eprintln!("rad loaded LoRA {} (rank={}, alpha={})", lp, meta.rank, meta.alpha);
                }
                engine.capture_decode_graph()?;
                let drafter = load_drafter(&opts, &mut engine, opts.max_seqs.min(16))?;
                let vision = load_vision(&opts)?;
                spec_enabled = drafter.is_some();
                spec_mode = drafter.as_ref().map(|d| d.mode_name()).unwrap_or("none");
                vision_enabled = vision.is_some();
                let vg = vocab_grammar
                    .get_or_insert_with(|| Arc::new(grammar::VocabGrammarTable::build(&tokenizer, engine.cfg.vocab_unpadded)))
                    .clone();
                let prefill_chunk = opts.prefill_chunk_size;
                std::thread::spawn(move || {
                    let _ = rad_hip::set_device(dev_id);
                    run_scheduler(engine, drafter, vision, image_tok_id, vg, sched_metrics, prefill_chunk, job_rx);
                });
            } else {
                let loop_opts = build_loop_opts(&opts);
                let want_tp = opts.cluster_enabled && matches!(opts.cluster_mode.to_ascii_lowercase().as_str(), "tp" | "hat-tp" | "hat_tp");
                let (mut engine, tp_coord) = if want_tp {
                    let rt = cluster.as_ref().ok_or_else(|| anyhow::anyhow!("cluster runtime missing"))?;
                    let (eng, coord) = tp_serve::init_tp_serve(&opts.model, opts.ctx, opts.prefer_q4, rt, &opts.cluster_join, &opts.cluster_codec)?;
                    tp_serve_active = true;
                    (eng, Some(coord))
                } else {
                    (load_standard_with_adapters(&opts.model, opts.ctx, opts.prefer_q4, opts.lora.as_deref(), loop_opts.as_ref())?, None)
                };
                let ds_drafter = if opts.use_spec && loop_opts.is_none() {
                    let tt_native = engine.tt_qwen4.is_some() || engine.tt_muse().is_some();
                    let ds_path = opts.dstreamer.as_deref().or(if tt_native { opts.dflash2.as_deref() } else { None });
                    if let Some(dp) = ds_path {
                        let ds = DStreamerDrafter::load(Path::new(dp), &engine, opts.prefer_q4)?;
                        ds.configure_target(&mut engine)?;
                        Some(ds)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let ubt_path = opts.ubtree.as_deref().or(opts.dflash2.as_deref());
                let ubt = if opts.use_spec && ds_drafter.is_none() && loop_opts.is_none() {
                    if let Some(up) = ubt_path {
                        if Path::new(up).exists() {
                            Some(UBTreeDrafter::load(Path::new(up), opts.ctx, opts.prefer_q4)?)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                let auto_mtp = loop_opts.is_none() && engine.cfg.n_nextn_layers > 0 && std::env::var("RAD_AUTO_MTP").map(|v| v != "0").unwrap_or(true);
                let mtp_path = opts.mtp.as_deref().or(if auto_mtp { Some(opts.model.as_str()) } else { None });
                let mtp = if opts.use_spec && ds_drafter.is_none() && ubt.is_none() {
                    if let Some(mp) = mtp_path {
                        if Path::new(mp).exists() {
                            QwenMtpDrafter::load(Path::new(mp), &engine, opts.prefer_q4).ok()
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                if ds_drafter.is_some() {
                    spec_enabled = true;
                    spec_mode = "dstreamer";
                } else if let Some(ref dr) = ubt {
                    spec_enabled = true;
                    spec_mode = if dr.is_pure_dflash { "dflash+suffix" } else { "ubtree+suffix" };
                } else if mtp.is_some() {
                    spec_enabled = true;
                    spec_mode = "mtp+suffix";
                } else if opts.use_spec && engine.supports_suffix_spec() && std::env::var("RAD_SUFFIX_SPEC").map(|v| v != "0").unwrap_or(true) {
                    spec_enabled = true;
                    spec_mode = "suffix";
                }
                let image_tok_id = resolve_image_tok_id(arch_kind, &tokenizer);
                let vision = if opts.use_vision && opts.mmproj.is_some() {
                    match load_vision(&opts) {
                        Ok(Some(v)) => {
                            if v.proj_dim != engine.cfg.n_embd {
                                let msg = format!(
                                    "vision mmproj projection_dim ({}) does not match model hidden size ({}) for arch {:?}",
                                    v.proj_dim, engine.cfg.n_embd, arch_kind
                                );
                                if opts.mmproj_explicit {
                                    anyhow::bail!("{msg}");
                                }
                                eprintln!("rad vision: skipping auto-detected mmproj ({msg})");
                                None
                            } else if image_tok_id.is_none() {
                                let msg = format!("vision is not supported for arch {:?} (tokenizer has no image placeholder token)", arch_kind);
                                if opts.mmproj_explicit {
                                    anyhow::bail!("{msg}");
                                }
                                eprintln!("rad vision: skipping auto-detected mmproj ({msg})");
                                None
                            } else {
                                Some(v)
                            }
                        }
                        Ok(None) => None,
                        Err(e) => {
                            if opts.mmproj_explicit {
                                return Err(e);
                            }
                            eprintln!("rad vision: skipping auto-detected mmproj ({e})");
                            None
                        }
                    }
                } else {
                    None
                };
                vision_enabled = vision.is_some();
                let ubt_nodes = opts.ubtree_nodes;
                let mtp_d = opts.mtp_depth;
                let reload_spec = StdReloadSpec {
                    model_path: opts.model.clone(),
                    ctx: opts.ctx,
                    prefer_q4: opts.prefer_q4,
                    use_spec: opts.use_spec,
                    ubt_path: ubt_path.map(|s| s.to_string()),
                    dstreamer_path: opts.dstreamer.clone(),
                    dstreamer_window: opts.dstreamer_window,
                    mtp_path: mtp_path.map(|s| s.to_string()),
                    mmproj_path: if vision_enabled { opts.mmproj.clone() } else { None },
                    lora_path: opts.lora.clone(),
                    loop_opts: loop_opts.clone(),
                    dev_id,
                };
                let vg = vocab_grammar
                    .get_or_insert_with(|| Arc::new(grammar::VocabGrammarTable::build(&tokenizer, engine.cfg.vocab_size)))
                    .clone();
                let worker_prefill_chunk = opts.prefill_chunk_size;
                let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<()>(1);
                std::thread::spawn(move || {
                    let _ = rad_hip::set_device(dev_id);
                    run_standard_worker(engine, ubt, ubt_nodes, ds_drafter, mtp, mtp_d, vision, image_tok_id, reload_spec, vg, sched_metrics, worker_ui, worker_model_name, worker_prefill_chunk, job_rx, ready_tx, tp_coord);
                });
                let _ = ready_rx.recv();
            }
            workers.push(WorkerHandle {
                dev_id,
                job_tx,
                in_flight: Arc::new(AtomicU64::new(0)),
                last_prefix_hash: Arc::new(AtomicU64::new(0)),
            });
        }
    }

    let parallel_mode = if tt_tp2_active {
        if eff_ep > 1 { "tt-tp2-ep2" } else { "tt-tp2" }
    } else if tp_serve_active {
        "tp"
    } else if gpu_ids.len() > 1 {
        "data-parallel"
    } else {
        "single"
    };
    ui.push_log(
        "info",
        "server",
        format!(
            "Ready in {:.2}s · model={} · image={} · spec={} · ctx={} · api=:{}",
            t0.elapsed().as_secs_f64(),
            model_name,
            image_worker.as_ref().map(|w| w.model_id.as_str()).unwrap_or("none"),
            spec_mode,
            opts.ctx,
            opts.port
        ),
    );
    eprintln!(
        "rad serve ready in {:.2}s (arch={:?}, llm={}, image={}, video={}, audio={}, gpus={:?}, spec={}, vision={}, port={})",
        t0.elapsed().as_secs_f64(),
        arch_kind,
        load_llm,
        image_worker.is_some(),
        video_worker.is_some(),
        audio_worker.is_some(),
        gpu_ids,
        spec_mode,
        vision_enabled,
        opts.port
    );

    let security = Arc::new(rad_http::SecurityManager::load_or_init(
        api_keys.clone(),
        opts.ui_no_auth,
        rad_http::SecurityManager::default_store_path(opts.port),
    ));
    let host_label = std::env::var("HOSTNAME")
        .or_else(|_| std::env::var("COMPUTERNAME"))
        .unwrap_or_else(|_| format!("rad-{}", opts.port));
    let fleet = rad_http::FleetManager::load_or_init(
        host_label,
        opts.port,
        if opts.ui_enabled { opts.ui_port } else { 0 },
        ui.collect_hardware().backend,
        security.pqc_fingerprint(),
        rad_http::FleetManager::default_store_path(opts.port),
    );
    let updater = rad_http::UpdateManager::new(
        env!("CARGO_PKG_VERSION"),
        "rad-serve",
        "rad",
    );
    let hf = rad_http::HfManager::new(ui.get_models_dir());
    let init_drafter = opts.dstreamer.clone().or_else(|| opts.ubtree.clone()).or_else(|| opts.dflash2.clone()).or_else(|| opts.dspark.clone());
    ui.set_active_drafter_path(init_drafter.clone());
    let init_llm = Arc::new(types::LlmRuntime {
        workers,
        arch_kind,
        model_name,
        model_path: if load_llm { opts.model.clone() } else { String::new() },
        tokenizer,
        spec_enabled,
        spec_mode,
        vision_enabled,
        mmproj_path: opts.mmproj,
        drafter_path: init_drafter,
        max_ctx: opts.ctx,
        max_seqs: opts.max_seqs,
    });
    let state = Arc::new(AppState {
        llm: std::sync::RwLock::new(init_llm),
        image_worker: std::sync::RwLock::new(image_worker),
        video_worker: std::sync::RwLock::new(video_worker),
        mesh3d_worker: std::sync::RwLock::new(mesh3d_worker),
        audio_worker: std::sync::RwLock::new(audio_worker),
        decision_engine: std::sync::RwLock::new(None),
        embed_engine: std::sync::RwLock::new(None),
        prefer_q4: opts.prefer_q4,
        use_spec: opts.use_spec,
        ubtree_nodes: opts.ubtree_nodes,
        mtp_depth: opts.mtp_depth,
        cluster,
        gpu_ids,
        parallel_mode,
        p2p_links,
        metrics,
        ui,
        security,
        fleet,
        updater,
        hf,
        metrics_auth: opts.metrics_auth,
        prefill_chunk_size: opts.prefill_chunk_size,
        kv_block_size: opts.kv_block_size,
        port: opts.port,
        switch_lock: tokio::sync::Mutex::new(()),
    });
    if opts.ui_enabled {
        let ui_state = state.clone();
        ui::spawn_ui_sampler(ui_state.clone());
        let ui_router = ui::build_ui_router(ui_state);
        let ui_bind = format!("{}:{}", opts.ui_host, opts.ui_port);
        let ui_listener = tokio::net::TcpListener::bind(&ui_bind).await?;
        eprintln!("rad web ui listening on http://{ui_bind}");
        state.ui.push_log("info", "ui", format!("Web UI console bound on http://{ui_bind}"));
        let ui_router_tls = ui_router.clone();
        tokio::spawn(async move {
            let _ = axum::serve(ui_listener, ui_router).await;
        });
        if let Some(tls_port) = opts.ui_tls_port {
            let tls_bind = format!("{}:{tls_port}", opts.ui_host);
            match ui_tls::build_tls_acceptor(opts.ui_tls_cert.as_deref(), opts.ui_tls_key.as_deref()) {
                Ok(acceptor) => match tokio::net::TcpListener::bind(&tls_bind).await {
                    Ok(tls_listener) => {
                        state.ui.ui_tls_port.store(tls_port, std::sync::atomic::Ordering::Relaxed);
                        eprintln!("rad web ui HTTPS listening on https://{tls_bind}");
                        state.ui.push_log("info", "ui", format!("Web UI HTTPS console bound on https://{tls_bind} (enables LAN mic & wss://)"));
                        tokio::spawn(async move {
                            ui_tls::serve_ui_tls(tls_listener, ui_router_tls, acceptor).await;
                        });
                    }
                    Err(e) => {
                        eprintln!("rad web ui HTTPS bind {tls_bind} skipped: {e}");
                    }
                },
                Err(e) => {
                    eprintln!("rad web ui HTTPS setup skipped: {e:#}");
                }
            }
        }
    }
    let app = Router::new()
        .route("/health", get(health)).route("/ping", get(ping_endpoint)).route("/ready", get(ping_endpoint)).route("/live", get(ping_endpoint))
        .route("/version", get(version_endpoint)).route("/props", get(props_endpoint)).route("/slots", get(slots_endpoint)).route("/metrics", get(metrics_endpoint))
        .route("/models", get(models)).route("/v1/models", get(models)).route("/v1/models/:id", get(model_by_id))
        .route("/tokenize", post(tokenize_endpoint)).route("/detokenize", post(detokenize_endpoint))
        .route("/v1/tokenize", post(tokenize_endpoint)).route("/v1/detokenize", post(detokenize_endpoint))
        .route("/v1/chat/completions", post(chat_completions)).route("/v1/completions", post(completions))
        .route("/v1/systemone", post(decision_api::handle_systemone))
        .route("/v1/decisions", post(decision_api::handle_openai_decisions))
        .route("/v1/classify", post(decision_api::handle_classify))
        .route("/v1/embeddings", post(decision_api::handle_embeddings))
        .route("/v1/tools/route", post(decision_api::handle_tools_route))
        .route("/v1/extract", post(decision_api::handle_extract))
        .route("/v1/responses", post(responses_http).get(responses_ws))
        .route("/v1/messages", post(anthropic_messages)).route("/v1/messages/count_tokens", post(anthropic_count_tokens))
        .route("/v1/images/generations", post(openai_images_generations)).route("/v1/images/edits", post(openai_images_edits))
        .route("/v1/videos/generations", post(video_cluster::openai_videos_generations))
        .route("/v1/3d/generations", post(mesh3d_api::openai_3d_generations))
        .route("/v1/3d/view/:id", get(mesh3d_api::view_3d_mesh))
        .route("/fal-ai/trellis-2", post(mesh3d_api::openai_3d_generations))
        .route("/fal-ai/direct3d-v3", post(mesh3d_api::openai_3d_generations))
        .route("/v1/audio/speech", post(audio_api::openai_audio_speech))
        .route("/v1/audio/generations", post(audio_api::openai_audio_generations)).route("/v1/audio/music", post(audio_api::openai_audio_generations))
        .route("/v1/audio/voices", get(audio_api::audio_voices_endpoint))
        .route("/v1/realtime", get(realtime_api::openai_realtime_ws))
        .route("/fal-ai/minimax-h3", post(video_cluster::openai_videos_generations))
        .route("/fal-ai/voxcpm2", post(audio_api::openai_audio_generations))
        .route("/fal-ai/libra-tts", post(audio_api::openai_audio_generations))
        .route("/fal-ai/yue2", post(audio_api::openai_audio_generations))
        .route("/fal-ai/yue2-3b", post(audio_api::openai_audio_generations))
        .route("/fal-ai/minimax-music3", post(audio_api::openai_audio_generations))
        .route("/fal-ai/ace-music-flash", post(audio_api::openai_audio_generations))
        .route("/fal-ai/ace-music-v1-flash", post(audio_api::openai_audio_generations))
        .route("/fal-ai/magenta-realtime-3", post(audio_api::openai_audio_generations))
        .route("/fal-ai/haru-4b", post(audio_api::openai_audio_generations))
        .route("/fal-ai/sophon-realtime-v2", post(audio_api::openai_audio_generations))
        .route("/v1/cluster", get(video_cluster::cluster_status_endpoint))
        .route("/fal-ai/flux-3-klein", post(fal_flux3_generate))
        .route("/fal-ai/flux-2-dev", post(fal_flux3_generate))
        .route("/fal-ai/flux-2-klein", post(fal_flux3_generate))
        .route("/fal-ai/ideogram-4.6-dev", post(fal_flux3_generate))
        .route("/fal-ai/z-image-turbo", post(fal_flux3_generate))
        .route("/fal-ai/qwen-image-2.1", post(fal_flux3_generate))
        .route("/fal-ai/qwen-image-2.1-turbo", post(fal_flux3_generate))
        .route("/v1/fal/flux-3-klein", post(fal_flux3_generate))
        .route("/v1/fal/flux-2-dev", post(fal_flux3_generate))
        .route("/v1/fal/flux-2-klein", post(fal_flux3_generate))
        .route("/v1/fal/ideogram-4.6-dev", post(fal_flux3_generate))
        .route("/v1/fal/z-image-turbo", post(fal_flux3_generate))
        .route("/v1/fal/qwen-image-2.1", post(fal_flux3_generate))
        .route("/v1/fal/qwen-image-2.1-turbo", post(fal_flux3_generate))
        .route("/prompt", post(comfy_prompt))
        .route("/history", get(comfy_history_all))
        .route("/history/:prompt_id", get(comfy_history_one))
        .route("/view", get(comfy_view))
        .route("/object_info", get(comfy_object_info))
        .route("/system_stats", get(comfy_system_stats))
        .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn(cors_and_req_id))
        .with_state(state);

    if let Some(img_port) = opts.image_port {
        if img_port != opts.port {
            let img_app = app.clone();
            let img_listener = tokio::net::TcpListener::bind(("0.0.0.0", img_port)).await?;
            eprintln!("rad image api listening on http://0.0.0.0:{img_port}");
            tokio::spawn(async move {
                let _ = axum::serve(img_listener, img_app).await;
            });
        }
    }
    #[cfg(unix)]
    {
        #[repr(C)]
        struct Rlimit { rlim_cur: u64, rlim_max: u64 }
        extern "C" {
            fn getrlimit(resource: i32, rlp: *mut Rlimit) -> i32;
            fn setrlimit(resource: i32, rlp: *const Rlimit) -> i32;
        }
        #[cfg(target_os = "macos")]
        const RLIMIT_NOFILE: i32 = 8;
        #[cfg(not(target_os = "macos"))]
        const RLIMIT_NOFILE: i32 = 7;
        let mut rl = Rlimit { rlim_cur: 0, rlim_max: 0 };
        if unsafe { getrlimit(RLIMIT_NOFILE, &mut rl) } == 0 {
            let want = 65536u64.min(rl.rlim_max);
            if rl.rlim_cur < want {
                rl.rlim_cur = want;
                let _ = unsafe { setrlimit(RLIMIT_NOFILE, &rl) };
            }
        }
    }
    let listener = tokio::net::TcpListener::bind(("0.0.0.0", opts.port)).await?;
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        extern "C" {
            fn setsockopt(fd: i32, level: i32, optname: i32, optval: *const std::ffi::c_void, optlen: u32) -> i32;
        }
        let one: i32 = 1;
        unsafe {
            setsockopt(listener.as_raw_fd(), 6, 1, &one as *const i32 as *const std::ffi::c_void, 4);
        }
    }
    axum::serve(listener, app).await?;
    Ok(())
}
