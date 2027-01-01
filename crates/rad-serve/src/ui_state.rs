use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::Notify;

const MAX_HISTORY_POINTS: usize = 180;
const MAX_RECENT_REQUESTS: usize = 120;
const MAX_LOG_ENTRIES: usize = 200;
const TOOL_WAIT_TTL_MS: u64 = 45_000;

fn clean_f64(v: f64) -> f64 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        0.0
    }
}

fn percentile_f64(vals: &mut [f64], q: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((vals.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    clean_f64(vals[idx.min(vals.len() - 1)])
}

pub(crate) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub(crate) fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ModelArchMeta {
    pub(crate) arch_name: String,
    pub(crate) n_layer: usize,
    pub(crate) n_embd: usize,
    pub(crate) n_head: usize,
    pub(crate) n_head_kv: usize,
    pub(crate) vocab_size: usize,
    pub(crate) n_expert: usize,
    pub(crate) n_expert_used: usize,
    pub(crate) hc_mult: usize,
    pub(crate) n_linear_layers: usize,
    pub(crate) n_attn_layers: usize,
    pub(crate) n_ple_layers: usize,
    pub(crate) n_mtp_layers: usize,
    pub(crate) layer_kinds: Vec<u8>,
}

impl Default for ModelArchMeta {
    fn default() -> Self {
        Self {
            arch_name: "rad".to_string(),
            n_layer: 0,
            n_embd: 0,
            n_head: 0,
            n_head_kv: 0,
            vocab_size: 0,
            n_expert: 0,
            n_expert_used: 0,
            hc_mult: 0,
            n_linear_layers: 0,
            n_attn_layers: 0,
            n_ple_layers: 0,
            n_mtp_layers: 0,
            layer_kinds: Vec::new(),
        }
    }
}

fn default_idle_unload_secs() -> u64 {
    1800
}

fn default_rep_penalty() -> f32 {
    1.0
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct UiRuntimeSettings {
    pub(crate) override_sampling: bool,
    #[serde(default)]
    pub(crate) force_override_all: bool,
    pub(crate) default_temperature: f32,
    pub(crate) default_top_p: f32,
    pub(crate) default_top_k: usize,
    #[serde(default)]
    pub(crate) default_min_p: f32,
    #[serde(default = "default_rep_penalty")]
    pub(crate) default_repetition_penalty: f32,
    pub(crate) default_max_tokens: usize,
    pub(crate) default_thinking: bool,
    #[serde(default)]
    pub(crate) default_system_prompt: String,
    pub(crate) spec_enabled: bool,
    pub(crate) mtp_depth: usize,
    pub(crate) prefix_cache_enabled: bool,
    #[serde(default)]
    pub(crate) smart_unload_enabled: bool,
    #[serde(default = "default_idle_unload_secs")]
    pub(crate) idle_unload_secs: u64,
    pub(crate) flux_default_steps: usize,
    pub(crate) flux_default_width: usize,
    pub(crate) flux_default_height: usize,
}

impl Default for UiRuntimeSettings {
    fn default() -> Self {
        Self {
            override_sampling: false,
            force_override_all: false,
            default_temperature: 0.0,
            default_top_p: 0.95,
            default_top_k: 0,
            default_min_p: 0.0,
            default_repetition_penalty: 1.0,
            default_max_tokens: 4096,
            default_thinking: false,
            default_system_prompt: String::new(),
            spec_enabled: true,
            mtp_depth: 0,
            prefix_cache_enabled: true,
            smart_unload_enabled: false,
            idle_unload_secs: 1800,
            flux_default_steps: 16,
            flux_default_width: 1024,
            flux_default_height: 1024,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct SlotLive {
    pub(crate) id: usize,
    pub(crate) status: String,
    pub(crate) endpoint: String,
    pub(crate) prompt_tokens: usize,
    pub(crate) cached_tokens: usize,
    pub(crate) generated_tokens: usize,
    pub(crate) max_tokens: usize,
    pub(crate) ctx_used: usize,
    pub(crate) ctx_limit: usize,
    pub(crate) live_decode_tps: f64,
    pub(crate) live_avg_tps: f64,
    pub(crate) last_prefill_tps: f64,
    pub(crate) last_decode_tps: f64,
    pub(crate) spec_mode: String,
    pub(crate) spec_rounds: u64,
    pub(crate) spec_accepted: u64,
    pub(crate) updated_ms: u64,
    #[serde(skip)]
    window: VecDeque<(f64, usize)>,
}

impl SlotLive {
    fn idle(id: usize, ctx_limit: usize, spec_mode: &str) -> Self {
        Self {
            id,
            status: "idle".to_string(),
            endpoint: String::new(),
            prompt_tokens: 0,
            cached_tokens: 0,
            generated_tokens: 0,
            max_tokens: 0,
            ctx_used: 0,
            ctx_limit,
            live_decode_tps: 0.0,
            live_avg_tps: 0.0,
            last_prefill_tps: 0.0,
            last_decode_tps: 0.0,
            spec_mode: spec_mode.to_string(),
            spec_rounds: 0,
            spec_accepted: 0,
            updated_ms: now_ms(),
            window: VecDeque::with_capacity(24),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct ImageLive {
    pub(crate) loaded: bool,
    pub(crate) model_id: String,
    pub(crate) status: String,
    pub(crate) prompt_preview: String,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) steps: usize,
    pub(crate) images_generated: u64,
    pub(crate) last_total_ms: f64,
    pub(crate) last_text_ms: f64,
    pub(crate) last_denoise_ms: f64,
    pub(crate) last_vae_ms: f64,
    pub(crate) last_seed: u64,
    pub(crate) last_url: Option<String>,
}

impl Default for ImageLive {
    fn default() -> Self {
        Self {
            loaded: false,
            model_id: String::new(),
            status: "idle".to_string(),
            prompt_preview: String::new(),
            width: 1024,
            height: 1024,
            steps: 16,
            images_generated: 0,
            last_total_ms: 0.0,
            last_text_ms: 0.0,
            last_denoise_ms: 0.0,
            last_vae_ms: 0.0,
            last_seed: 0,
            last_url: None,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct AudioLive {
    pub(crate) loaded: bool,
    pub(crate) model_id: String,
    pub(crate) status: String,
    pub(crate) sample_rate: u32,
    pub(crate) clips_generated: u64,
    pub(crate) last_duration_secs: f64,
    pub(crate) last_elapsed_ms: f64,
    pub(crate) last_rtf: f64,
}

impl Default for AudioLive {
    fn default() -> Self {
        Self {
            loaded: false,
            model_id: String::new(),
            status: "idle".to_string(),
            sample_rate: 48000,
            clips_generated: 0,
            last_duration_secs: 0.0,
            last_elapsed_ms: 0.0,
            last_rtf: 0.0,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct VideoLive {
    pub(crate) loaded: bool,
    pub(crate) model_id: String,
    pub(crate) status: String,
    pub(crate) clips_generated: u64,
    pub(crate) last_elapsed_ms: f64,
    pub(crate) last_dit_ms: f64,
    pub(crate) last_vae_ms: f64,
}

impl Default for VideoLive {
    fn default() -> Self {
        Self {
            loaded: false,
            model_id: String::new(),
            status: "idle".to_string(),
            clips_generated: 0,
            last_elapsed_ms: 0.0,
            last_dit_ms: 0.0,
            last_vae_ms: 0.0,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct Mesh3DLive {
    pub(crate) loaded: bool,
    pub(crate) model_id: String,
    pub(crate) status: String,
    pub(crate) meshes_generated: u64,
    pub(crate) last_elapsed_ms: f64,
    pub(crate) last_vertices: usize,
    pub(crate) last_faces: usize,
}

impl Default for Mesh3DLive {
    fn default() -> Self {
        Self {
            loaded: false,
            model_id: String::new(),
            status: "idle".to_string(),
            meshes_generated: 0,
            last_elapsed_ms: 0.0,
            last_vertices: 0,
            last_faces: 0,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct MFlashKvLive {
    pub(crate) enabled: bool,
    pub(crate) backend: String,
    pub(crate) native_rdma: bool,
    pub(crate) entries: usize,
    pub(crate) ram_used_bytes: usize,
    pub(crate) ram_budget_bytes: usize,
    pub(crate) ssd_used_bytes: u64,
    pub(crate) ssd_budget_bytes: u64,
    pub(crate) blocks_read: u64,
    pub(crate) blocks_written: u64,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) lookahead_hits: u64,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct HistoryPoint {
    pub(crate) ts_ms: u64,
    pub(crate) decode_tps: f64,
    pub(crate) prefill_tps: f64,
    pub(crate) active_reqs: i64,
    pub(crate) vram_used_gb: f64,
    pub(crate) gpu_util_pct: f32,
    pub(crate) power_w: f32,
    pub(crate) temp_c: f32,
    pub(crate) ttft_ms: f64,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct RequestRecord {
    pub(crate) id: String,
    pub(crate) ts_unix: u64,
    pub(crate) kind: String,
    pub(crate) model: String,
    pub(crate) prompt_tokens: usize,
    pub(crate) cached_tokens: usize,
    pub(crate) output_tokens: usize,
    pub(crate) ttft_ms: f64,
    pub(crate) itl_ms: f64,
    pub(crate) prefill_tps: f64,
    pub(crate) decode_tps: f64,
    pub(crate) duration_ms: f64,
    pub(crate) spec_avg_emit: f64,
    pub(crate) slot_id: Option<usize>,
    pub(crate) status: String,
    pub(crate) finish_reason: String,
    pub(crate) extra: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct LogEntry {
    pub(crate) seq: u64,
    pub(crate) ts_unix: u64,
    pub(crate) level: String,
    pub(crate) subsystem: String,
    pub(crate) message: String,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct GpuHwInfo {
    pub(crate) id: usize,
    pub(crate) card: String,
    pub(crate) name: String,
    pub(crate) vendor: String,
    pub(crate) vram_used_bytes: u64,
    pub(crate) vram_total_bytes: u64,
    pub(crate) gpu_util_pct: f32,
    pub(crate) temp_c: Option<f32>,
    pub(crate) junction_temp_c: Option<f32>,
    pub(crate) power_w: Option<f32>,
    pub(crate) sclk_mhz: Option<u32>,
    pub(crate) mclk_mhz: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) l1_used_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) l1_total_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) worker_tensix_cores: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) eth_active_channels: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) eth_retrains: Option<u32>,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct HardwareSnapshot {
    pub(crate) backend: String,
    pub(crate) os_arch: String,
    pub(crate) cpu_model: String,
    pub(crate) cpu_cores: usize,
    pub(crate) cpu_util_pct: f32,
    pub(crate) ram_used_bytes: u64,
    pub(crate) ram_total_bytes: u64,
    pub(crate) gpus: Vec<GpuHwInfo>,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct LocalModelEntry {
    pub(crate) name: String,
    pub(crate) path: String,
    pub(crate) kind: String,
    pub(crate) modality: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) audio_role: Option<String>,
    pub(crate) size_bytes: u64,
    pub(crate) active: bool,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct LocalLoraEntry {
    pub(crate) name: String,
    pub(crate) path: String,
    pub(crate) kind: String,
    pub(crate) size_bytes: u64,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct DojoJob {
    pub(crate) id: String,
    pub(crate) kind: String,
    pub(crate) status: String,
    pub(crate) input: String,
    pub(crate) output: String,
    pub(crate) format: String,
    pub(crate) codebook: String,
    pub(crate) started_unix: u64,
    pub(crate) elapsed_secs: f64,
    pub(crate) result: Option<serde_json::Value>,
    pub(crate) error: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct TrainJob {
    pub(crate) id: String,
    pub(crate) kind: String,
    pub(crate) status: String,
    pub(crate) model: String,
    pub(crate) dataset: String,
    pub(crate) output: String,
    pub(crate) rank: usize,
    pub(crate) alpha: f32,
    pub(crate) epochs: usize,
    pub(crate) lr: f32,
    pub(crate) started_unix: u64,
    pub(crate) elapsed_secs: f64,
    pub(crate) result: Option<serde_json::Value>,
    pub(crate) error: Option<String>,
}

#[derive(Default)]
struct TelemetryInner {
    history: VecDeque<HistoryPoint>,
    requests: VecDeque<RequestRecord>,
    logs: VecDeque<LogEntry>,
    best_decode_tps: f64,
    best_prefill_tps: f64,
    last_decode_tps: f64,
    last_prefill_tps: f64,
    last_prompt_tokens: usize,
    last_cached_tokens: usize,
    last_prefill_ms: f64,
    session_decode_tokens: u64,
    session_decode_ms: f64,
    session_prefill_tokens: u64,
    session_prefill_ms: f64,
    prefix_cache_entries: usize,
    prefix_cache_tokens_held: usize,
    pending_tools: VecDeque<(u64, Vec<String>)>,
    tool_wait_started_ms: u64,
    tool_wait_until_ms: u64,
    tool_wait_names: Vec<String>,
    tool_wait_req_id: String,
}

#[derive(Default)]
#[allow(dead_code)]
struct CpuPrev {
    total: u64,
    idle: u64,
    last_pct: f32,
}

pub(crate) struct UiTelemetry {
    pub(crate) started_at: Instant,
    pub(crate) started_unix: u64,
    active_llm_path: RwLock<String>,
    active_drafter_path: RwLock<Option<String>>,
    active_image_path: RwLock<Option<String>>,
    active_audio_path: RwLock<Option<String>>,
    active_video_path: RwLock<Option<String>>,
    active_mesh3d_path: RwLock<Option<String>>,
    models_dir: RwLock<Option<PathBuf>>,
    pub(crate) kv_cache_mode: String,
    arch_meta: RwLock<ModelArchMeta>,
    pub(crate) max_seqs: usize,
    pub(crate) ui_port: u16,
    pub(crate) ui_tls_port: AtomicU16,
    #[allow(dead_code)]
    pub(crate) ui_enabled: bool,
    pub(crate) settings: RwLock<UiRuntimeSettings>,
    slots: Mutex<Vec<SlotLive>>,
    image: Mutex<ImageLive>,
    audio: Mutex<AudioLive>,
    video: Mutex<VideoLive>,
    mesh3d: Mutex<Mesh3DLive>,
    mflashkv: Mutex<MFlashKvLive>,
    dojo_jobs: Mutex<VecDeque<DojoJob>>,
    train_jobs: Mutex<VecDeque<TrainJob>>,
    job_seq: AtomicU64,
    inner: Mutex<TelemetryInner>,
    #[allow(dead_code)]
    cpu_prev: Mutex<CpuPrev>,
    log_seq: AtomicU64,
    req_counter: AtomicU64,
    last_activity_ms: AtomicU64,
    clear_cache_flag: AtomicBool,
    llm_resident: AtomicBool,
    llm_loading: AtomicBool,
    image_resident: AtomicBool,
    image_loading: AtomicBool,
    audio_resident: AtomicBool,
    audio_loading: AtomicBool,
    video_resident: AtomicBool,
    video_loading: AtomicBool,
    mesh3d_resident: AtomicBool,
    mesh3d_loading: AtomicBool,
    llm_unload_flag: AtomicBool,
    llm_load_flag: AtomicBool,
    image_unload_flag: AtomicBool,
    image_load_flag: AtomicBool,
    audio_unload_flag: AtomicBool,
    audio_load_flag: AtomicBool,
    video_unload_flag: AtomicBool,
    video_load_flag: AtomicBool,
    mesh3d_unload_flag: AtomicBool,
    mesh3d_load_flag: AtomicBool,
    vram_swap: AtomicBool,
    vram_owner: AtomicU8,
    notify: Notify,
}

impl UiTelemetry {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        model_path: String,
        image_model_path: Option<String>,
        image_model_id: Option<String>,
        audio_model_path: Option<String>,
        video_model_path: Option<String>,
        mesh3d_model_path: Option<String>,
        models_dir: Option<PathBuf>,
        kv_cache_mode: String,
        arch_meta: ModelArchMeta,
        max_ctx: usize,
        max_seqs: usize,
        spec_mode: &str,
        settings: UiRuntimeSettings,
        ui_port: u16,
        ui_enabled: bool,
    ) -> Self {
        let slot_count = max_seqs.max(1).min(32);
        let slots = (0..slot_count)
            .map(|i| SlotLive::idle(i, max_ctx, spec_mode))
            .collect();
        let mut img = ImageLive::default();
        let has_img = image_model_id.is_some();
        if let Some(id) = image_model_id {
            img.loaded = true;
            img.model_id = id;
        }
        let has_llm = !model_path.is_empty();
        let me = Self {
            started_at: Instant::now(),
            started_unix: now_secs(),
            active_llm_path: RwLock::new(model_path),
            active_drafter_path: RwLock::new(None),
            active_image_path: RwLock::new(image_model_path),
            active_audio_path: RwLock::new(audio_model_path),
            active_video_path: RwLock::new(video_model_path),
            active_mesh3d_path: RwLock::new(mesh3d_model_path),
            models_dir: RwLock::new(models_dir),
            kv_cache_mode,
            arch_meta: RwLock::new(arch_meta),
            max_seqs: slot_count,
            ui_port,
            ui_tls_port: AtomicU16::new(0),
            ui_enabled,
            settings: RwLock::new(settings),
            slots: Mutex::new(slots),
            image: Mutex::new(img),
            audio: Mutex::new(AudioLive::default()),
            video: Mutex::new(VideoLive::default()),
            mesh3d: Mutex::new(Mesh3DLive::default()),
            mflashkv: Mutex::new(MFlashKvLive::default()),
            dojo_jobs: Mutex::new(VecDeque::new()),
            train_jobs: Mutex::new(VecDeque::new()),
            job_seq: AtomicU64::new(1),
            inner: Mutex::new(TelemetryInner::default()),
            cpu_prev: Mutex::new(CpuPrev::default()),
            log_seq: AtomicU64::new(1),
            req_counter: AtomicU64::new(1),
            last_activity_ms: AtomicU64::new(now_ms()),
            clear_cache_flag: AtomicBool::new(false),
            llm_resident: AtomicBool::new(has_llm),
            llm_loading: AtomicBool::new(false),
            image_resident: AtomicBool::new(has_img),
            image_loading: AtomicBool::new(false),
            audio_resident: AtomicBool::new(false),
            audio_loading: AtomicBool::new(false),
            video_resident: AtomicBool::new(false),
            video_loading: AtomicBool::new(false),
            mesh3d_resident: AtomicBool::new(false),
            mesh3d_loading: AtomicBool::new(false),
            llm_unload_flag: AtomicBool::new(false),
            llm_load_flag: AtomicBool::new(false),
            image_unload_flag: AtomicBool::new(false),
            image_load_flag: AtomicBool::new(false),
            audio_unload_flag: AtomicBool::new(false),
            audio_load_flag: AtomicBool::new(false),
            video_unload_flag: AtomicBool::new(false),
            video_load_flag: AtomicBool::new(false),
            mesh3d_unload_flag: AtomicBool::new(false),
            mesh3d_load_flag: AtomicBool::new(false),
            vram_swap: AtomicBool::new(false),
            vram_owner: AtomicU8::new(if has_llm { 1 } else if has_img { 2 } else { 0 }),
            notify: Notify::new(),
        };
        me.push_log("info", "engine", "RAD runtime initialized");
        me
    }

    pub(crate) fn set_mflashkv_stats(&self, st: rad_core::MFlashKvStats) {
        if let Ok(mut g) = self.mflashkv.lock() {
            *g = MFlashKvLive {
                enabled: st.enabled,
                backend: st.backend,
                native_rdma: st.native_rdma,
                entries: st.entries,
                ram_used_bytes: st.ram_used_bytes,
                ram_budget_bytes: st.ram_budget_bytes,
                ssd_used_bytes: st.ssd_used_bytes,
                ssd_budget_bytes: st.ssd_budget_bytes,
                blocks_read: st.blocks_read,
                blocks_written: st.blocks_written,
                hits: st.hits,
                misses: st.misses,
                lookahead_hits: st.lookahead_hits,
            };
        }
    }

    pub(crate) fn mflashkv_snapshot(&self) -> MFlashKvLive {
        self.mflashkv.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub(crate) fn set_video_model_id(&self, id: String) {
        if let Ok(mut g) = self.video.lock() {
            g.loaded = true;
            g.model_id = id;
            g.status = "idle".to_string();
        }
        self.video_resident.store(true, Ordering::Relaxed);
        self.wake();
    }

    pub(crate) fn is_video_resident(&self) -> bool {
        self.video_resident.load(Ordering::Relaxed)
    }

    pub(crate) fn is_video_loading(&self) -> bool {
        self.video_loading.load(Ordering::Relaxed)
    }

    pub(crate) fn set_video_resident(&self, v: bool) {
        self.video_resident.store(v, Ordering::Relaxed);
        if v {
            self.video_loading.store(false, Ordering::Relaxed);
        }
        if let Ok(mut g) = self.video.lock() {
            if g.loaded {
                g.status = if v { "idle".to_string() } else { "standby".to_string() };
            }
        }
        self.wake();
    }

    pub(crate) fn set_video_loading(&self, v: bool) {
        self.video_loading.store(v, Ordering::Relaxed);
        if let Ok(mut g) = self.video.lock() {
            if g.loaded && v {
                g.status = "loading".to_string();
            }
        }
        self.wake();
    }

    pub(crate) fn request_video_unload(&self) {
        self.video_load_flag.store(false, Ordering::Relaxed);
        self.video_unload_flag.store(true, Ordering::Relaxed);
        self.wake();
    }

    pub(crate) fn take_video_unload(&self) -> bool {
        self.video_unload_flag.swap(false, Ordering::Relaxed)
    }

    pub(crate) fn has_video_unload_pending(&self) -> bool {
        self.video_unload_flag.load(Ordering::Relaxed)
    }

    pub(crate) fn request_video_load(&self) {
        self.video_unload_flag.store(false, Ordering::Relaxed);
        self.video_load_flag.store(true, Ordering::Relaxed);
        self.wake();
    }

    pub(crate) fn take_video_load(&self) -> bool {
        self.video_load_flag.swap(false, Ordering::Relaxed)
    }

    pub(crate) fn on_video_start(&self, prompt: &str) {
        let preview: String = prompt.chars().take(96).collect();
        if let Ok(mut g) = self.video.lock() {
            g.status = "generating".to_string();
        }
        self.push_log("info", "video", format!("Generating video: {preview}"));
        self.wake();
    }

    pub(crate) fn on_video_finish(&self, model_id: &str, width: usize, height: usize, frames: usize, elapsed_s: f64, dit_s: f64, vae_s: f64) {
        let elapsed_ms = elapsed_s * 1000.0;
        if let Ok(mut g) = self.video.lock() {
            g.status = "idle".to_string();
            g.clips_generated += 1;
            g.last_elapsed_ms = elapsed_ms;
            g.last_dit_ms = dit_s * 1000.0;
            g.last_vae_ms = vae_s * 1000.0;
        }
        let n = self.req_counter.fetch_add(1, Ordering::Relaxed);
        let rec = RequestRecord {
            id: format!("vid-{n:04}"),
            ts_unix: now_secs(),
            kind: "video".to_string(),
            model: model_id.to_string(),
            prompt_tokens: 0,
            cached_tokens: 0,
            output_tokens: frames,
            ttft_ms: dit_s * 1000.0,
            itl_ms: 0.0,
            prefill_tps: 0.0,
            decode_tps: 0.0,
            duration_ms: elapsed_ms,
            spec_avg_emit: 0.0,
            slot_id: None,
            status: "ok".to_string(),
            finish_reason: "video".to_string(),
            extra: Some(format!("{width}x{height} · {frames}f · {elapsed_s:.2}s")),
        };
        if let Ok(mut g) = self.inner.lock() {
            if g.requests.len() >= MAX_RECENT_REQUESTS {
                g.requests.pop_back();
            }
            g.requests.push_front(rec);
        }
        self.push_log("info", "video", format!("{model_id} done: {width}x{height} {frames}f in {elapsed_s:.2}s (dit={dit_s:.2}s, vae={vae_s:.2}s)"));
        self.wake();
    }

    pub(crate) fn on_video_error(&self, err: &str) {
        if let Ok(mut g) = self.video.lock() {
            g.status = "idle".to_string();
        }
        self.push_log("error", "video", format!("Video error: {err}"));
        self.wake();
    }

    pub(crate) fn set_mesh3d_model_id(&self, id: String) {
        if let Ok(mut g) = self.mesh3d.lock() {
            g.loaded = true;
            g.model_id = id;
            g.status = "idle".to_string();
        }
        self.mesh3d_resident.store(true, Ordering::Relaxed);
        self.wake();
    }

    pub(crate) fn is_mesh3d_resident(&self) -> bool {
        self.mesh3d_resident.load(Ordering::Relaxed)
    }

    pub(crate) fn is_mesh3d_loading(&self) -> bool {
        self.mesh3d_loading.load(Ordering::Relaxed)
    }

    pub(crate) fn set_mesh3d_resident(&self, v: bool) {
        self.mesh3d_resident.store(v, Ordering::Relaxed);
        if v {
            self.mesh3d_loading.store(false, Ordering::Relaxed);
        }
        if let Ok(mut g) = self.mesh3d.lock() {
            if g.loaded {
                g.status = if v { "idle".to_string() } else { "standby".to_string() };
            }
        }
        self.wake();
    }

    pub(crate) fn set_mesh3d_loading(&self, v: bool) {
        self.mesh3d_loading.store(v, Ordering::Relaxed);
        if let Ok(mut g) = self.mesh3d.lock() {
            if g.loaded && v {
                g.status = "loading".to_string();
            }
        }
        self.wake();
    }

    pub(crate) fn request_mesh3d_unload(&self) {
        self.mesh3d_load_flag.store(false, Ordering::Relaxed);
        self.mesh3d_unload_flag.store(true, Ordering::Relaxed);
        self.wake();
    }

    pub(crate) fn take_mesh3d_unload(&self) -> bool {
        self.mesh3d_unload_flag.swap(false, Ordering::Relaxed)
    }

    pub(crate) fn has_mesh3d_unload_pending(&self) -> bool {
        self.mesh3d_unload_flag.load(Ordering::Relaxed)
    }

    pub(crate) fn request_mesh3d_load(&self) {
        self.mesh3d_unload_flag.store(false, Ordering::Relaxed);
        self.mesh3d_load_flag.store(true, Ordering::Relaxed);
        self.wake();
    }

    pub(crate) fn take_mesh3d_load(&self) -> bool {
        self.mesh3d_load_flag.swap(false, Ordering::Relaxed)
    }

    pub(crate) fn on_mesh3d_start(&self, res: usize) {
        if let Ok(mut g) = self.mesh3d.lock() {
            g.status = "generating".to_string();
        }
        self.push_log("info", "3d", format!("Generating 3D mesh ({res}^3)"));
        self.wake();
    }

    pub(crate) fn on_mesh3d_finish(&self, model_id: &str, vertices: usize, faces: usize, elapsed_s: f64) {
        let elapsed_ms = elapsed_s * 1000.0;
        if let Ok(mut g) = self.mesh3d.lock() {
            g.status = "idle".to_string();
            g.meshes_generated += 1;
            g.last_elapsed_ms = elapsed_ms;
            g.last_vertices = vertices;
            g.last_faces = faces;
        }
        let n = self.req_counter.fetch_add(1, Ordering::Relaxed);
        let rec = RequestRecord {
            id: format!("3d-{n:04}"),
            ts_unix: now_secs(),
            kind: "3d".to_string(),
            model: model_id.to_string(),
            prompt_tokens: 0,
            cached_tokens: 0,
            output_tokens: faces,
            ttft_ms: elapsed_ms,
            itl_ms: 0.0,
            prefill_tps: 0.0,
            decode_tps: 0.0,
            duration_ms: elapsed_ms,
            spec_avg_emit: 0.0,
            slot_id: None,
            status: "ok".to_string(),
            finish_reason: "3d".to_string(),
            extra: Some(format!("{vertices}v · {faces}f · {elapsed_s:.2}s")),
        };
        if let Ok(mut g) = self.inner.lock() {
            if g.requests.len() >= MAX_RECENT_REQUESTS {
                g.requests.pop_back();
            }
            g.requests.push_front(rec);
        }
        self.push_log("info", "3d", format!("{model_id} done: {vertices} verts, {faces} faces in {elapsed_s:.2}s"));
        self.wake();
    }

    pub(crate) fn on_mesh3d_error(&self, err: &str) {
        if let Ok(mut g) = self.mesh3d.lock() {
            g.status = "idle".to_string();
        }
        self.push_log("error", "3d", format!("3D error: {err}"));
        self.wake();
    }

    pub(crate) fn set_audio_model_id(&self, id: String, sample_rate: u32) {
        if let Ok(mut g) = self.audio.lock() {
            g.loaded = true;
            g.model_id = id;
            g.sample_rate = sample_rate;
            g.status = "idle".to_string();
        }
        self.audio_resident.store(true, Ordering::Relaxed);
        self.wake();
    }

    pub(crate) fn is_audio_resident(&self) -> bool {
        self.audio_resident.load(Ordering::Relaxed)
    }

    pub(crate) fn is_audio_loading(&self) -> bool {
        self.audio_loading.load(Ordering::Relaxed)
    }

    pub(crate) fn set_audio_resident(&self, v: bool) {
        self.audio_resident.store(v, Ordering::Relaxed);
        if v {
            self.audio_loading.store(false, Ordering::Relaxed);
        }
        if let Ok(mut g) = self.audio.lock() {
            if g.loaded {
                g.status = if v { "idle".to_string() } else { "standby".to_string() };
            }
        }
        self.wake();
    }

    pub(crate) fn set_audio_loading(&self, v: bool) {
        self.audio_loading.store(v, Ordering::Relaxed);
        if let Ok(mut g) = self.audio.lock() {
            if g.loaded && v {
                g.status = "loading".to_string();
            }
        }
        self.wake();
    }

    pub(crate) fn request_audio_unload(&self) {
        self.audio_load_flag.store(false, Ordering::Relaxed);
        self.audio_unload_flag.store(true, Ordering::Relaxed);
        self.wake();
    }

    pub(crate) fn take_audio_unload(&self) -> bool {
        self.audio_unload_flag.swap(false, Ordering::Relaxed)
    }

    pub(crate) fn has_audio_unload_pending(&self) -> bool {
        self.audio_unload_flag.load(Ordering::Relaxed)
    }

    pub(crate) fn request_audio_load(&self) {
        self.audio_unload_flag.store(false, Ordering::Relaxed);
        self.audio_load_flag.store(true, Ordering::Relaxed);
        self.wake();
    }

    pub(crate) fn take_audio_load(&self) -> bool {
        self.audio_load_flag.swap(false, Ordering::Relaxed)
    }

    pub(crate) fn on_audio_start(&self, text: &str) {
        let preview: String = text.chars().take(96).collect();
        if let Ok(mut g) = self.audio.lock() {
            g.status = "generating".to_string();
        }
        self.push_log("info", "audio", format!("Synthesizing audio: {preview}"));
        self.wake();
    }

    pub(crate) fn on_audio_finish(&self, model_id: &str, sample_rate: u32, dur_s: f64, elapsed_ms: f64, rtf: f64) {
        if let Ok(mut g) = self.audio.lock() {
            g.status = "idle".to_string();
            g.sample_rate = sample_rate;
            g.clips_generated += 1;
            g.last_duration_secs = dur_s;
            g.last_elapsed_ms = elapsed_ms;
            g.last_rtf = rtf;
        }
        let n = self.req_counter.fetch_add(1, Ordering::Relaxed);
        let rec = RequestRecord {
            id: format!("aud-{n:04}"),
            ts_unix: now_secs(),
            kind: "audio".to_string(),
            model: model_id.to_string(),
            prompt_tokens: 0,
            cached_tokens: 0,
            output_tokens: 1,
            ttft_ms: elapsed_ms,
            itl_ms: 0.0,
            prefill_tps: 0.0,
            decode_tps: 0.0,
            duration_ms: elapsed_ms,
            spec_avg_emit: 0.0,
            slot_id: None,
            status: "ok".to_string(),
            finish_reason: "audio".to_string(),
            extra: Some(format!("{sample_rate}Hz · {dur_s:.2}s · RTF={rtf:.3}")),
        };
        if let Ok(mut g) = self.inner.lock() {
            if g.requests.len() >= MAX_RECENT_REQUESTS {
                g.requests.pop_back();
            }
            g.requests.push_front(rec);
        }
        self.push_log(
            "info",
            "audio",
            format!("{model_id} done: {dur_s:.2}s @ {sample_rate}Hz in {:.2}s (RTF={rtf:.3})", elapsed_ms / 1000.0),
        );
        self.wake();
    }

    pub(crate) fn on_audio_error(&self, err: &str) {
        if let Ok(mut g) = self.audio.lock() {
            g.status = "idle".to_string();
        }
        self.push_log("error", "audio", format!("Audio error: {err}"));
        self.wake();
    }

    pub(crate) fn set_image_model_id(&self, id: String) {
        if let Ok(mut g) = self.image.lock() {
            g.loaded = true;
            g.model_id = id;
            g.status = "idle".to_string();
        }
        self.image_resident.store(true, Ordering::Relaxed);
        self.wake();
    }

    pub(crate) fn is_llm_resident(&self) -> bool {
        self.llm_resident.load(Ordering::Relaxed)
    }

    pub(crate) fn is_llm_loading(&self) -> bool {
        self.llm_loading.load(Ordering::Relaxed)
    }

    pub(crate) fn set_llm_resident(&self, v: bool) {
        self.llm_resident.store(v, Ordering::Relaxed);
        if v {
            self.llm_loading.store(false, Ordering::Relaxed);
            self.last_activity_ms.store(now_ms(), Ordering::Relaxed);
        }
        self.wake();
    }

    pub(crate) fn set_llm_loading(&self, v: bool) {
        self.llm_loading.store(v, Ordering::Relaxed);
        self.wake();
    }

    pub(crate) fn is_image_resident(&self) -> bool {
        self.image_resident.load(Ordering::Relaxed)
    }

    pub(crate) fn is_image_loading(&self) -> bool {
        self.image_loading.load(Ordering::Relaxed)
    }

    pub(crate) fn set_image_resident(&self, v: bool) {
        self.image_resident.store(v, Ordering::Relaxed);
        if v {
            self.image_loading.store(false, Ordering::Relaxed);
            self.last_activity_ms.store(now_ms(), Ordering::Relaxed);
        }
        if let Ok(mut g) = self.image.lock() {
            if g.loaded {
                g.status = if v { "idle".to_string() } else { "standby".to_string() };
            }
        }
        self.wake();
    }

    pub(crate) fn set_image_loading(&self, v: bool) {
        self.image_loading.store(v, Ordering::Relaxed);
        if let Ok(mut g) = self.image.lock() {
            if g.loaded && v {
                g.status = "loading".to_string();
            }
        }
        self.wake();
    }

    pub(crate) fn request_llm_unload(&self) {
        self.llm_load_flag.store(false, Ordering::Relaxed);
        self.llm_unload_flag.store(true, Ordering::Relaxed);
        self.wake();
    }

    pub(crate) fn take_llm_unload(&self) -> bool {
        self.llm_unload_flag.swap(false, Ordering::Relaxed)
    }

    pub(crate) fn request_llm_load(&self) {
        self.llm_unload_flag.store(false, Ordering::Relaxed);
        self.llm_load_flag.store(true, Ordering::Relaxed);
        self.wake();
    }

    pub(crate) fn take_llm_load(&self) -> bool {
        self.llm_load_flag.swap(false, Ordering::Relaxed)
    }

    pub(crate) fn request_image_unload(&self) {
        self.image_load_flag.store(false, Ordering::Relaxed);
        self.image_unload_flag.store(true, Ordering::Relaxed);
        self.wake();
    }

    pub(crate) fn take_image_unload(&self) -> bool {
        self.image_unload_flag.swap(false, Ordering::Relaxed)
    }

    pub(crate) fn request_image_load(&self) {
        self.image_unload_flag.store(false, Ordering::Relaxed);
        self.image_load_flag.store(true, Ordering::Relaxed);
        self.wake();
    }

    pub(crate) fn take_image_load(&self) -> bool {
        self.image_load_flag.swap(false, Ordering::Relaxed)
    }

    pub(crate) fn set_vram_swap(&self, enabled: bool) {
        self.vram_swap.store(enabled, Ordering::Relaxed);
    }

    #[allow(dead_code)]
    pub(crate) fn vram_swap_active(&self) -> bool {
        self.vram_swap.load(Ordering::Relaxed)
    }

    pub(crate) fn has_llm_unload_pending(&self) -> bool {
        self.llm_unload_flag.load(Ordering::Relaxed)
    }

    pub(crate) fn has_image_unload_pending(&self) -> bool {
        self.image_unload_flag.load(Ordering::Relaxed)
    }

    pub(crate) fn acquire_vram_owner(&self, target: u8, timeout_ms: u64) -> bool {
        if !self.vram_swap.load(Ordering::Relaxed) {
            return true;
        }
        let deadline = Instant::now() + std::time::Duration::from_millis(timeout_ms);
        loop {
            let cur = self.vram_owner.load(Ordering::Acquire);
            if cur == target {
                return true;
            }
            if cur == 0 {
                if self
                    .vram_owner
                    .compare_exchange(0, target, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    return true;
                }
                continue;
            }
            if cur == 1 && target != 1 {
                self.request_llm_unload();
            } else if cur == 2 && target != 2 {
                self.request_image_unload();
            } else if cur == 3 && target != 3 {
                self.request_audio_unload();
            } else if cur == 4 && target != 4 {
                self.request_video_unload();
            } else if cur == 5 && target != 5 {
                self.request_mesh3d_unload();
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    }

    pub(crate) fn release_vram_owner(&self, owner: u8) {
        let _ = self
            .vram_owner
            .compare_exchange(owner, 0, Ordering::AcqRel, Ordering::Acquire);
        self.wake();
    }

    pub(crate) fn notified(&self) -> tokio::sync::futures::Notified<'_> {
        self.notify.notified()
    }

    fn wake(&self) {
        self.notify.notify_waiters();
    }

    pub(crate) fn next_req_uid(&self) -> u64 {
        self.req_counter.fetch_add(1, Ordering::Relaxed)
    }

    pub(crate) fn is_busy(&self) -> bool {
        let slot_busy = self
            .slots
            .lock()
            .map(|sl| sl.iter().any(|s| s.status != "idle"))
            .unwrap_or(false);
        if slot_busy {
            return true;
        }
        let img_busy = self
            .image
            .lock()
            .map(|im| im.status == "generating")
            .unwrap_or(false);
        if img_busy {
            return true;
        }
        let aud_busy = self
            .audio
            .lock()
            .map(|au| au.status == "generating")
            .unwrap_or(false);
        if aud_busy {
            return true;
        }
        let vid_busy = self
            .video
            .lock()
            .map(|vd| vd.status == "generating")
            .unwrap_or(false);
        if vid_busy {
            return true;
        }
        self.mesh3d
            .lock()
            .map(|m3| m3.status == "generating")
            .unwrap_or(false)
    }

    pub(crate) fn get_settings(&self) -> UiRuntimeSettings {
        self.settings.read().map(|g| g.clone()).unwrap_or_default()
    }

    pub(crate) fn request_unload_all(&self) {
        self.llm_load_flag.store(false, Ordering::Relaxed);
        self.llm_unload_flag.store(true, Ordering::Relaxed);
        self.image_load_flag.store(false, Ordering::Relaxed);
        self.image_unload_flag.store(true, Ordering::Relaxed);
        self.audio_load_flag.store(false, Ordering::Relaxed);
        self.audio_unload_flag.store(true, Ordering::Relaxed);
        self.video_load_flag.store(false, Ordering::Relaxed);
        self.video_unload_flag.store(true, Ordering::Relaxed);
        self.mesh3d_load_flag.store(false, Ordering::Relaxed);
        self.mesh3d_unload_flag.store(true, Ordering::Relaxed);
        self.clear_cache_flag.store(true, Ordering::Relaxed);
        self.push_log("warn", "memory", "Unload all pipelines requested to reclaim GPU VRAM");
        self.wake();
    }

    pub(crate) fn audio_snapshot(&self) -> AudioLive {
        self.audio.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub(crate) fn start_dojo_job(
        &self,
        kind: &str,
        input: String,
        output: String,
        format: String,
        codebook: String,
    ) -> DojoJob {
        let n = self.job_seq.fetch_add(1, Ordering::Relaxed);
        let job = DojoJob {
            id: format!("dojo-{n:04}"),
            kind: kind.to_string(),
            status: "running".to_string(),
            input,
            output,
            format,
            codebook,
            started_unix: now_secs(),
            elapsed_secs: 0.0,
            result: None,
            error: None,
        };
        if let Ok(mut g) = self.dojo_jobs.lock() {
            if g.len() >= 32 {
                g.pop_back();
            }
            g.push_front(job.clone());
        }
        self.push_log("info", "weightdojo", format!("Started {} ({})", job.id, job.kind));
        self.wake();
        job
    }

    pub(crate) fn finish_dojo_job(
        &self,
        id: &str,
        elapsed_secs: f64,
        result: Option<serde_json::Value>,
        error: Option<String>,
    ) {
        let is_err = error.is_some();
        if let Ok(mut g) = self.dojo_jobs.lock() {
            if let Some(j) = g.iter_mut().find(|j| j.id == id) {
                j.status = if is_err { "error".to_string() } else { "done".to_string() };
                j.elapsed_secs = elapsed_secs;
                j.result = result;
                j.error = error.clone();
            }
        }
        if let Some(err) = error {
            self.push_log("error", "weightdojo", format!("{id} failed: {err}"));
        } else {
            self.push_log("info", "weightdojo", format!("{id} completed in {elapsed_secs:.2}s"));
        }
        self.wake();
    }

    pub(crate) fn list_dojo_jobs(&self) -> Vec<DojoJob> {
        self.dojo_jobs
            .lock()
            .map(|g| g.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub(crate) fn start_train_job(
        &self,
        kind: &str,
        model: String,
        dataset: String,
        output: String,
        rank: usize,
        alpha: f32,
        epochs: usize,
        lr: f32,
    ) -> TrainJob {
        let n = self.job_seq.fetch_add(1, Ordering::Relaxed);
        let job = TrainJob {
            id: format!("train-{n:04}"),
            kind: kind.to_string(),
            status: "running".to_string(),
            model,
            dataset,
            output,
            rank,
            alpha,
            epochs,
            lr,
            started_unix: now_secs(),
            elapsed_secs: 0.0,
            result: None,
            error: None,
        };
        if let Ok(mut g) = self.train_jobs.lock() {
            if g.len() >= 32 {
                g.pop_back();
            }
            g.push_front(job.clone());
        }
        self.push_log("info", "train", format!("Started {} ({})", job.id, job.kind));
        self.wake();
        job
    }

    pub(crate) fn finish_train_job(
        &self,
        id: &str,
        elapsed_secs: f64,
        result: Option<serde_json::Value>,
        error: Option<String>,
    ) {
        let is_err = error.is_some();
        if let Ok(mut g) = self.train_jobs.lock() {
            if let Some(j) = g.iter_mut().find(|j| j.id == id) {
                j.status = if is_err { "error".to_string() } else { "done".to_string() };
                j.elapsed_secs = elapsed_secs;
                j.result = result;
                j.error = error.clone();
            }
        }
        if let Some(err) = error {
            self.push_log("error", "train", format!("{id} failed: {err}"));
        } else {
            self.push_log("info", "train", format!("{id} completed in {elapsed_secs:.2}s"));
        }
        self.wake();
    }

    pub(crate) fn list_train_jobs(&self) -> Vec<TrainJob> {
        self.train_jobs
            .lock()
            .map(|g| g.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub(crate) fn scan_local_loras(&self) -> Vec<LocalLoraEntry> {
        let mut out = Vec::new();
        let mut dirs: Vec<PathBuf> = Vec::new();
        if let Some(d) = self.get_models_dir() {
            dirs.push(d.clone());
            let sub = d.join("loras");
            if sub.is_dir() {
                dirs.push(sub);
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            if !dirs.iter().any(|p| p == &cwd) {
                dirs.push(cwd);
            }
        }
        let mut seen = std::collections::HashSet::new();
        for dir in dirs {
            let Ok(rd) = std::fs::read_dir(&dir) else {
                continue;
            };
            for ent in rd.flatten() {
                let p = ent.path();
                if !p.is_file() {
                    continue;
                }
                let name = ent.file_name().to_string_lossy().to_string();
                let low = name.to_ascii_lowercase();
                let kind = if low.ends_with(".radlora") {
                    "radlora"
                } else if (low.ends_with(".safetensors") || low.ends_with(".gguf")) && low.contains("lora") {
                    "lora"
                } else {
                    continue;
                };
                let full = p.to_string_lossy().to_string();
                if !seen.insert(full.clone()) {
                    continue;
                }
                let sz = ent.metadata().map(|m| m.len()).unwrap_or(0);
                out.push(LocalLoraEntry {
                    name,
                    path: full,
                    kind: kind.to_string(),
                    size_bytes: sz,
                });
            }
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    pub(crate) fn update_settings(&self, next: UiRuntimeSettings) -> UiRuntimeSettings {
        let mut clamped = next;
        clamped.default_temperature = clamped.default_temperature.clamp(0.0, 2.0);
        clamped.default_top_p = clamped.default_top_p.clamp(0.05, 1.0);
        clamped.default_top_k = clamped.default_top_k.min(2048);
        clamped.default_min_p = clamped.default_min_p.clamp(0.0, 1.0);
        clamped.default_repetition_penalty = clamped.default_repetition_penalty.clamp(1.0, 2.0);
        clamped.default_max_tokens = clamped.default_max_tokens.clamp(16, 131072);
        if clamped.default_system_prompt.len() > 8192 {
            clamped.default_system_prompt.truncate(8192);
        }
        clamped.mtp_depth = clamped.mtp_depth.min(12);
        clamped.idle_unload_secs = clamped.idle_unload_secs.clamp(15, 86400);
        clamped.flux_default_steps = clamped.flux_default_steps.clamp(1, 64);
        clamped.flux_default_width = clamped.flux_default_width.clamp(256, 4096);
        clamped.flux_default_height = clamped.flux_default_height.clamp(256, 4096);
        if let Ok(mut g) = self.settings.write() {
            *g = clamped.clone();
        }
        self.push_log(
            "info",
            "settings",
            format!(
                "Runtime settings updated (temp={:.2}, top_p={:.2}, min_p={:.2}, rep={:.2}, spec={}, cache={}, unload={}s)",
                clamped.default_temperature,
                clamped.default_top_p,
                clamped.default_min_p,
                clamped.default_repetition_penalty,
                clamped.spec_enabled,
                clamped.prefix_cache_enabled,
                if clamped.smart_unload_enabled { clamped.idle_unload_secs } else { 0 }
            ),
        );
        self.wake();
        clamped
    }

    pub(crate) fn reset_settings(&self) -> UiRuntimeSettings {
        let def = UiRuntimeSettings::default();
        if let Ok(mut g) = self.settings.write() {
            *g = def.clone();
        }
        self.push_log("info", "settings", "Runtime settings restored to defaults");
        self.wake();
        def
    }

    pub(crate) fn request_clear_cache(&self) {
        self.clear_cache_flag.store(true, Ordering::Relaxed);
        if let Ok(mut g) = self.inner.lock() {
            g.prefix_cache_entries = 0;
            g.prefix_cache_tokens_held = 0;
        }
        self.push_log("warn", "cache", "Prefix cache flush requested");
        self.wake();
    }

    pub(crate) fn take_clear_cache(&self) -> bool {
        self.clear_cache_flag.swap(false, Ordering::Relaxed)
    }

    pub(crate) fn set_prefix_cache_stats(&self, entries: usize, tokens_held: usize) {
        if let Ok(mut g) = self.inner.lock() {
            g.prefix_cache_entries = entries;
            g.prefix_cache_tokens_held = tokens_held;
        }
    }

    pub(crate) fn push_log(&self, level: &str, subsystem: &str, message: impl Into<String>) {
        let seq = self.log_seq.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut g) = self.inner.lock() {
            if g.logs.len() >= MAX_LOG_ENTRIES {
                g.logs.pop_front();
            }
            g.logs.push_back(LogEntry {
                seq,
                ts_unix: now_secs(),
                level: level.to_string(),
                subsystem: subsystem.to_string(),
                message: message.into(),
            });
        }
    }

    pub(crate) fn on_slot_prefill_start(
        &self,
        seq: usize,
        endpoint: &str,
        prompt_tokens: usize,
        max_tokens: usize,
    ) {
        if let Ok(mut g) = self.inner.lock() {
            g.tool_wait_until_ms = 0;
            g.tool_wait_names.clear();
        }
        if let Ok(mut g) = self.slots.lock() {
            if let Some(s) = g.get_mut(seq) {
                s.status = "prefilling".to_string();
                s.endpoint = endpoint.to_string();
                s.prompt_tokens = prompt_tokens;
                s.cached_tokens = 0;
                s.generated_tokens = 0;
                s.max_tokens = max_tokens;
                s.ctx_used = prompt_tokens;
                s.live_decode_tps = 0.0;
                s.live_avg_tps = 0.0;
                s.spec_rounds = 0;
                s.spec_accepted = 0;
                s.window.clear();
                s.updated_ms = now_ms();
            }
        }
        self.wake();
    }

    pub(crate) fn on_slot_prefill_done(
        &self,
        seq: usize,
        prompt_tokens: usize,
        cached_tokens: usize,
        pp_ms: f64,
        spec_mode: &str,
    ) {
        let pp_tps = if pp_ms > 0.05 {
            clean_f64(prompt_tokens as f64 / (pp_ms / 1000.0))
        } else {
            0.0
        };
        if let Ok(mut g) = self.slots.lock() {
            if let Some(s) = g.get_mut(seq) {
                s.status = "generating".to_string();
                s.prompt_tokens = prompt_tokens;
                s.cached_tokens = cached_tokens;
                s.ctx_used = prompt_tokens;
                s.last_prefill_tps = pp_tps;
                s.spec_mode = spec_mode.to_string();
                s.window.clear();
                s.updated_ms = now_ms();
            }
        }
        if let Ok(mut g) = self.inner.lock() {
            g.last_prefill_tps = pp_tps;
            g.last_prompt_tokens = prompt_tokens;
            g.last_cached_tokens = cached_tokens;
            g.last_prefill_ms = pp_ms;
            if pp_tps > g.best_prefill_tps {
                g.best_prefill_tps = pp_tps;
            }
            let (last_dec, last_vram, last_util, last_pwr, last_tmp) = g
                .history
                .back()
                .map(|p| (p.decode_tps, p.vram_used_gb, p.gpu_util_pct, p.power_w, p.temp_c))
                .unwrap_or((0.0, 0.0, 0.0, 0.0, 0.0));
            if g.history.len() >= MAX_HISTORY_POINTS {
                g.history.pop_front();
            }
            g.history.push_back(HistoryPoint {
                ts_ms: now_ms(),
                decode_tps: last_dec,
                prefill_tps: pp_tps,
                active_reqs: 1,
                vram_used_gb: last_vram,
                gpu_util_pct: last_util,
                power_w: last_pwr,
                temp_c: last_tmp,
                ttft_ms: clean_f64(pp_ms),
            });
        }
        self.wake();
    }

    pub(crate) fn on_slot_decode_progress(
        &self,
        seq: usize,
        emitted: usize,
        ctx_used: usize,
        dec_ms: f64,
        spec_rounds_delta: u64,
        spec_accepted_delta: u64,
    ) {
        let avg_tps = if dec_ms > 2.0 && emitted > 0 {
            clean_f64(emitted as f64 / (dec_ms / 1000.0))
        } else {
            0.0
        };
        let mut live_tps = avg_tps;
        if let Ok(mut g) = self.slots.lock() {
            if let Some(s) = g.get_mut(seq) {
                s.status = "generating".to_string();
                s.generated_tokens = emitted;
                s.ctx_used = ctx_used;
                s.window.push_back((dec_ms, emitted));
                while s.window.len() > 2 {
                    if let Some(&(t0, _)) = s.window.front() {
                        if dec_ms - t0 > 550.0 {
                            s.window.pop_front();
                            continue;
                        }
                    }
                    break;
                }
                while s.window.len() > 24 {
                    s.window.pop_front();
                }
                let raw_inst = if let (Some(&(t0, e0)), Some(&(t1, e1))) =
                    (s.window.front(), s.window.back())
                {
                    let dt = t1 - t0;
                    let de = e1.saturating_sub(e0);
                    if dt >= 25.0 && de >= 2 {
                        clean_f64(de as f64 / (dt / 1000.0))
                    } else {
                        avg_tps
                    }
                } else {
                    avg_tps
                };
                live_tps = if s.live_decode_tps > 0.0 && raw_inst > 0.0 {
                    clean_f64(0.45 * raw_inst + 0.55 * s.live_decode_tps)
                } else {
                    raw_inst
                };
                s.live_avg_tps = avg_tps;
                s.live_decode_tps = live_tps;
                s.spec_rounds += spec_rounds_delta;
                s.spec_accepted += spec_accepted_delta;
                s.updated_ms = now_ms();
            }
        }
        if emitted >= 8 && dec_ms >= 35.0 && live_tps > 0.0 {
            if let Ok(mut g) = self.inner.lock() {
                if live_tps > g.best_decode_tps {
                    g.best_decode_tps = live_tps;
                }
            }
        }
    }

    pub(crate) fn on_slot_error(&self, seq: usize, err: &str) {
        if let Ok(mut g) = self.slots.lock() {
            if let Some(s) = g.get_mut(seq) {
                s.status = "idle".to_string();
                s.live_decode_tps = 0.0;
                s.live_avg_tps = 0.0;
                s.window.clear();
                s.updated_ms = now_ms();
            }
        }
        self.push_log("error", "llm", format!("slot {seq} error: {err}"));
        self.wake();
    }

    pub(crate) fn on_tool_call_detected(&self, req_uid: u64, tool_name: &str) {
        let name = tool_name.trim();
        if name.is_empty() {
            return;
        }
        let target_id = format!("req-{req_uid:04}");
        let now = now_ms();
        let mut woke = false;
        if let Ok(mut g) = self.inner.lock() {
            if let Some(entry) = g.pending_tools.iter_mut().find(|(id, _)| *id == req_uid) {
                if !entry.1.iter().any(|n| n == name) {
                    entry.1.push(name.to_string());
                }
            } else {
                if g.pending_tools.len() >= 16 {
                    g.pending_tools.pop_front();
                }
                g.pending_tools.push_back((req_uid, vec![name.to_string()]));
            }
            if let Some(rec) = g.requests.iter_mut().find(|r| r.id == target_id) {
                rec.finish_reason = "tool_calls".to_string();
                let mut names: Vec<String> = rec
                    .extra
                    .as_deref()
                    .map(|s| s.split(", ").filter(|v| !v.is_empty()).map(|v| v.to_string()).collect())
                    .unwrap_or_default();
                if !names.iter().any(|n| n == name) {
                    names.push(name.to_string());
                }
                rec.extra = Some(names.join(", "));
                g.tool_wait_started_ms = if g.tool_wait_req_id == target_id && g.tool_wait_started_ms > 0 {
                    g.tool_wait_started_ms
                } else {
                    now
                };
                g.tool_wait_until_ms = now + TOOL_WAIT_TTL_MS;
                g.tool_wait_names = names;
                g.tool_wait_req_id = target_id;
                woke = true;
            }
        }
        if woke {
            self.wake();
        }
    }

    pub(crate) fn on_request_tool_calls(&self, req_uid: u64, tool_names: &[String]) {
        if tool_names.is_empty() {
            return;
        }
        for name in tool_names {
            self.on_tool_call_detected(req_uid, name);
        }
        self.push_log(
            "info",
            "tool",
            format!("tool call emitted ({}): awaiting client tool execution", tool_names.join(", ")),
        );
        self.wake();
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_slot_finish(
        &self,
        seq: usize,
        req_uid: u64,
        endpoint: &str,
        model: &str,
        prompt_tokens: usize,
        cached_tokens: usize,
        output_tokens: usize,
        pp_ms: f64,
        dec_ms: f64,
        finish_reason: &str,
    ) {
        let pp_tps = if pp_ms > 0.05 {
            clean_f64(prompt_tokens as f64 / (pp_ms / 1000.0))
        } else {
            0.0
        };
        let dec_tps = if dec_ms > 0.5 && output_tokens > 0 {
            clean_f64(output_tokens as f64 / (dec_ms / 1000.0))
        } else {
            0.0
        };
        let mut spec_avg = 0.0;
        if let Ok(mut g) = self.slots.lock() {
            if let Some(s) = g.get_mut(seq) {
                if s.spec_rounds > 0 {
                    spec_avg = s.spec_accepted as f64 / s.spec_rounds as f64;
                }
                s.status = "idle".to_string();
                s.generated_tokens = output_tokens;
                s.live_decode_tps = 0.0;
                s.live_avg_tps = 0.0;
                s.window.clear();
                if dec_tps > 0.0 {
                    s.last_decode_tps = dec_tps;
                }
                if pp_tps > 0.0 {
                    s.last_prefill_tps = pp_tps;
                }
                s.updated_ms = now_ms();
            }
        }
        let rec_id = format!("req-{req_uid:04}");
        let mut eff_fr = finish_reason.to_string();
        let mut eff_extra: Option<String> = None;
        if let Ok(mut g) = self.inner.lock() {
            let mut found_tools: Option<Vec<String>> = None;
            if let Some(pos) = g.pending_tools.iter().position(|(id, _)| *id == req_uid) {
                if let Some((_, names)) = g.pending_tools.remove(pos) {
                    if !names.is_empty() {
                        found_tools = Some(names);
                    }
                }
            }
            if let Some(names) = found_tools {
                let now = now_ms();
                eff_fr = "tool_calls".to_string();
                eff_extra = Some(names.join(", "));
                g.tool_wait_started_ms = now;
                g.tool_wait_until_ms = now + TOOL_WAIT_TTL_MS;
                g.tool_wait_names = names;
                g.tool_wait_req_id = rec_id.clone();
            } else {
                g.tool_wait_until_ms = 0;
                g.tool_wait_names.clear();
            }
            if dec_tps > 0.0 {
                g.last_decode_tps = dec_tps;
                if output_tokens >= 4 && dec_ms >= 15.0 && dec_tps > g.best_decode_tps {
                    g.best_decode_tps = dec_tps;
                }
            }
            if pp_tps > 0.0 {
                g.last_prefill_tps = pp_tps;
                if pp_tps > g.best_prefill_tps {
                    g.best_prefill_tps = pp_tps;
                }
            }
            if output_tokens > 0 && dec_ms > 0.5 {
                g.session_decode_tokens += output_tokens as u64;
                g.session_decode_ms += dec_ms;
            }
            if prompt_tokens > 0 && pp_ms > 0.05 {
                g.session_prefill_tokens += prompt_tokens as u64;
                g.session_prefill_ms += pp_ms;
            }
            let (last_vram, last_util, last_pwr, last_tmp) = g
                .history
                .back()
                .map(|p| (p.vram_used_gb, p.gpu_util_pct, p.power_w, p.temp_c))
                .unwrap_or((0.0, 0.0, 0.0, 0.0));
            if g.history.len() >= MAX_HISTORY_POINTS {
                g.history.pop_front();
            }
            g.history.push_back(HistoryPoint {
                ts_ms: now_ms(),
                decode_tps: dec_tps,
                prefill_tps: pp_tps,
                active_reqs: 1,
                vram_used_gb: last_vram,
                gpu_util_pct: last_util,
                power_w: last_pwr,
                temp_c: last_tmp,
                ttft_ms: clean_f64(pp_ms),
            });
            let itl_ms = if output_tokens > 1 && dec_ms > 0.5 {
                clean_f64(dec_ms / (output_tokens - 1) as f64)
            } else if output_tokens == 1 && dec_ms > 0.5 {
                clean_f64(dec_ms)
            } else {
                0.0
            };
            let req_status = match eff_fr.as_str() {
                "error" => "error",
                "cancelled" => "cancelled",
                _ => "ok",
            };
            let rec = RequestRecord {
                id: rec_id,
                ts_unix: now_secs(),
                kind: endpoint.to_string(),
                model: model.to_string(),
                prompt_tokens,
                cached_tokens,
                output_tokens,
                ttft_ms: pp_ms,
                itl_ms,
                prefill_tps: pp_tps,
                decode_tps: dec_tps,
                duration_ms: pp_ms + dec_ms,
                spec_avg_emit: spec_avg,
                slot_id: Some(seq),
                status: req_status.to_string(),
                finish_reason: eff_fr.clone(),
                extra: eff_extra.clone(),
            };
            if g.requests.len() >= MAX_RECENT_REQUESTS {
                g.requests.pop_back();
            }
            g.requests.push_front(rec);
        }
        let cache_pct = if prompt_tokens > 0 {
            (cached_tokens as f64 * 100.0) / prompt_tokens as f64
        } else {
            0.0
        };
        let tool_suffix = eff_extra
            .as_deref()
            .map(|t| format!(" · tool[{t}]"))
            .unwrap_or_default();
        self.push_log(
            "info",
            "llm",
            format!(
                "slot {seq} done ({eff_fr}{tool_suffix}): {prompt_tokens} in ({cache_pct:.0}% cached) / {output_tokens} out · {:.1} tok/s decode · {:.0}ms TTFT",
                dec_tps, pp_ms
            ),
        );
        self.wake();
    }

    pub(crate) fn on_image_start(&self, prompt: &str, width: usize, height: usize, steps: usize) {
        let preview: String = prompt.chars().take(96).collect();
        if let Ok(mut g) = self.image.lock() {
            g.status = "generating".to_string();
            g.prompt_preview = preview.clone();
            g.width = width;
            g.height = height;
            g.steps = steps;
        }
        self.push_log(
            "info",
            "image",
            format!("FLUX.3 generating {width}x{height} ({steps} steps): {preview}"),
        );
        self.wake();
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_image_finish(
        &self,
        model_id: &str,
        width: usize,
        height: usize,
        steps: usize,
        text_ms: f64,
        denoise_ms: f64,
        vae_ms: f64,
        total_ms: f64,
        seed: u64,
        url: Option<String>,
    ) {
        if let Ok(mut g) = self.image.lock() {
            g.status = "idle".to_string();
            g.width = width;
            g.height = height;
            g.steps = steps;
            g.images_generated += 1;
            g.last_text_ms = text_ms;
            g.last_denoise_ms = denoise_ms;
            g.last_vae_ms = vae_ms;
            g.last_total_ms = total_ms;
            g.last_seed = seed;
            if url.is_some() {
                g.last_url = url;
            }
        }
        let n = self.req_counter.fetch_add(1, Ordering::Relaxed);
        let rec = RequestRecord {
            id: format!("img-{n:04}"),
            ts_unix: now_secs(),
            kind: "image".to_string(),
            model: model_id.to_string(),
            prompt_tokens: 0,
            cached_tokens: 0,
            output_tokens: 1,
            ttft_ms: text_ms,
            itl_ms: 0.0,
            prefill_tps: 0.0,
            decode_tps: 0.0,
            duration_ms: total_ms,
            spec_avg_emit: 0.0,
            slot_id: None,
            status: "ok".to_string(),
            finish_reason: "image".to_string(),
            extra: Some(format!("{width}x{height} · {steps}st · {:.2}s", total_ms / 1000.0)),
        };
        if let Ok(mut g) = self.inner.lock() {
            if g.requests.len() >= MAX_RECENT_REQUESTS {
                g.requests.pop_back();
            }
            g.requests.push_front(rec);
        }
        self.push_log(
            "info",
            "image",
            format!(
                "FLUX.3 done {width}x{height} seed={seed} in {:.2}s (te={:.0}ms, dit={:.0}ms, vae={:.0}ms)",
                total_ms / 1000.0,
                text_ms,
                denoise_ms,
                vae_ms
            ),
        );
        self.wake();
    }

    pub(crate) fn on_image_error(&self, err: &str) {
        if let Ok(mut g) = self.image.lock() {
            g.status = "idle".to_string();
        }
        self.push_log("error", "image", format!("FLUX.3 error: {err}"));
        self.wake();
    }

    pub(crate) fn reset_stats(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.history.clear();
            g.requests.clear();
            g.best_decode_tps = 0.0;
            g.best_prefill_tps = 0.0;
            g.last_decode_tps = 0.0;
            g.last_prefill_tps = 0.0;
            g.last_prompt_tokens = 0;
            g.last_cached_tokens = 0;
            g.last_prefill_ms = 0.0;
            g.session_decode_tokens = 0;
            g.session_decode_ms = 0.0;
            g.session_prefill_tokens = 0;
            g.session_prefill_ms = 0.0;
            g.pending_tools.clear();
            g.tool_wait_until_ms = 0;
            g.tool_wait_names.clear();
        }
        self.push_log("info", "ui", "Session telemetry history reset");
        self.wake();
    }

    pub(crate) fn sample_tick(&self, active_reqs: i64) -> HardwareSnapshot {
        let hw = self.collect_hardware();
        let (vram_gb, gpu_util, total_power_w, max_temp_c) = if hw.gpus.is_empty() {
            (0.0, 0.0, 0.0f32, 0.0f32)
        } else {
            let v_bytes: u64 = hw.gpus.iter().map(|g| g.vram_used_bytes).sum();
            let avg_u = hw.gpus.iter().map(|g| g.gpu_util_pct).sum::<f32>() / hw.gpus.len() as f32;
            let pwr = hw.gpus.iter().filter_map(|g| g.power_w).sum::<f32>();
            let tmp = hw
                .gpus
                .iter()
                .filter_map(|g| g.temp_c)
                .fold(0.0f32, f32::max);
            (v_bytes as f64 / (1024.0 * 1024.0 * 1024.0), avg_u, pwr, tmp)
        };
        let (active_dec_tps, any_prefilling, any_generating, has_stable_dec) = self
            .slots
            .lock()
            .map(|sl| {
                let mut sum = 0.0f64;
                let mut pf = false;
                let mut gn = false;
                let mut stable = false;
                for s in sl.iter() {
                    if s.status == "prefilling" {
                        pf = true;
                    } else if s.status == "generating" {
                        gn = true;
                        sum += clean_f64(s.live_decode_tps);
                        if s.generated_tokens >= 8 {
                            stable = true;
                        }
                    }
                }
                (clean_f64(sum), pf, gn, stable)
            })
            .unwrap_or((0.0, false, false, false));
        let eff_active = if any_prefilling || any_generating {
            active_reqs.max(1)
        } else {
            active_reqs
        };
        if let Ok(mut g) = self.inner.lock() {
            let dec_val = active_dec_tps;
            let pp_val = g.last_prefill_tps;
            if has_stable_dec && active_dec_tps > g.best_decode_tps {
                g.best_decode_tps = active_dec_tps;
            }
            if g.history.len() >= MAX_HISTORY_POINTS {
                g.history.pop_front();
            }
            let last_ttft = g.last_prefill_ms;
            g.history.push_back(HistoryPoint {
                ts_ms: now_ms(),
                decode_tps: dec_val,
                prefill_tps: if any_prefilling || eff_active > 0 { pp_val } else { 0.0 },
                active_reqs: eff_active,
                vram_used_gb: (vram_gb * 100.0).round() / 100.0,
                gpu_util_pct: gpu_util,
                power_w: (total_power_w * 10.0).round() / 10.0,
                temp_c: (max_temp_c * 10.0).round() / 10.0,
                ttft_ms: clean_f64(last_ttft),
            });
        }
        hw
    }

    pub(crate) fn snapshot_parts(
        &self,
    ) -> (
        Vec<SlotLive>,
        ImageLive,
        Vec<HistoryPoint>,
        Vec<RequestRecord>,
        Vec<LogEntry>,
        serde_json::Value,
    ) {
        let slots = self.slots.lock().map(|g| g.clone()).unwrap_or_default();
        let image = self.image.lock().map(|g| g.clone()).unwrap_or_default();
        let now = now_ms();
        let (hist, reqs, logs, summary) = if let Ok(g) = self.inner.lock() {
            let mut active_dec = 0.0f64;
            let mut active_avg_dec = 0.0f64;
            let mut active_tokens = 0usize;
            let mut active_prompt = 0usize;
            let mut active_spec_r = 0u64;
            let mut active_spec_a = 0u64;
            for s in &slots {
                if s.status == "generating" {
                    active_dec += clean_f64(s.live_decode_tps);
                    active_avg_dec += clean_f64(s.live_avg_tps);
                    active_tokens += s.generated_tokens;
                    active_prompt += s.prompt_tokens;
                    active_spec_r += s.spec_rounds;
                    active_spec_a += s.spec_accepted;
                } else if s.status == "prefilling" {
                    active_prompt += s.prompt_tokens;
                }
            }
            active_dec = clean_f64(active_dec);
            active_avg_dec = clean_f64(active_avg_dec);
            let active_spec_emit = if active_spec_r > 0 {
                clean_f64(active_spec_a as f64 / active_spec_r as f64)
            } else {
                0.0
            };
            let display_dec = if active_dec > 0.0 {
                active_dec
            } else if active_avg_dec > 0.0 {
                active_avg_dec
            } else {
                clean_f64(g.last_decode_tps)
            };
            let tool_waiting = g.tool_wait_until_ms > now && !g.tool_wait_names.is_empty();
            let llm_res = self.is_llm_resident();
            let llm_load = self.is_llm_loading();
            let img_res = self.is_image_resident();
            let img_load = self.is_image_loading();
            let aud_res = self.is_audio_resident();
            let aud_load = self.is_audio_loading();
            let aud_gen = self.audio.lock().map(|a| a.status == "generating").unwrap_or(false);
            let vid_res = self.is_video_resident();
            let vid_load = self.is_video_loading();
            let vid_gen = self.video.lock().map(|v| v.status == "generating").unwrap_or(false);
            let m3d_res = self.is_mesh3d_resident();
            let m3d_load = self.is_mesh3d_loading();
            let m3d_gen = self.mesh3d.lock().map(|m| m.status == "generating").unwrap_or(false);
            let phase = if llm_load || img_load || aud_load || vid_load || m3d_load {
                "loading"
            } else if image.status == "generating" {
                "imaging"
            } else if vid_gen {
                "video"
            } else if m3d_gen {
                "3d"
            } else if aud_gen {
                "audio"
            } else if slots.iter().any(|s| s.status == "prefilling") {
                "prefilling"
            } else if slots.iter().any(|s| s.status == "generating") {
                "generating"
            } else if tool_waiting {
                "tool_wait"
            } else if !llm_res && !self.active_llm_path().is_empty() {
                "standby"
            } else {
                "idle"
            };
            let session_avg_dec = if g.session_decode_ms > 1.0 && g.session_decode_tokens > 0 {
                clean_f64(g.session_decode_tokens as f64 / (g.session_decode_ms / 1000.0))
            } else {
                0.0
            };
            let session_avg_pp = if g.session_prefill_ms > 0.5 && g.session_prefill_tokens > 0 {
                clean_f64(g.session_prefill_tokens as f64 / (g.session_prefill_ms / 1000.0))
            } else {
                0.0
            };
            let active_tools: Vec<String> = if phase == "tool_wait" {
                g.tool_wait_names.clone()
            } else {
                Vec::new()
            };
            let tool_wait_secs = if phase == "tool_wait" {
                now.saturating_sub(g.tool_wait_started_ms) / 1000
            } else {
                0
            };
            let is_active_gpu = matches!(
                phase,
                "loading" | "prefilling" | "generating" | "imaging" | "video" | "3d" | "audio"
            );
            if is_active_gpu {
                self.last_activity_ms.store(now, Ordering::Relaxed);
            }
            let last_act = self.last_activity_ms.load(Ordering::Relaxed);
            let idle_secs = if is_active_gpu {
                0
            } else {
                now.saturating_sub(last_act) / 1000
            };
            let any_resident = llm_res || img_res || aud_res || vid_res || m3d_res;
            let rt_cfg = self.get_settings();
            let unload_in_secs: Option<u64> = if rt_cfg.smart_unload_enabled && any_resident && !is_active_gpu {
                let lim = rt_cfg.idle_unload_secs.max(15);
                Some(lim.saturating_sub(idle_secs))
            } else {
                None
            };
            let mut ttft_samples: Vec<f64> = g
                .requests
                .iter()
                .filter(|r| !matches!(r.kind.as_str(), "image" | "video" | "3d" | "audio") && r.ttft_ms > 0.0)
                .map(|r| r.ttft_ms)
                .collect();
            let mut itl_samples: Vec<f64> = g
                .requests
                .iter()
                .filter(|r| !matches!(r.kind.as_str(), "image" | "video" | "3d" | "audio") && r.itl_ms > 0.0)
                .map(|r| r.itl_ms)
                .collect();
            let ttft_p50_ms = percentile_f64(&mut ttft_samples, 0.50);
            let ttft_p99_ms = percentile_f64(&mut ttft_samples, 0.99);
            let itl_p50_ms = percentile_f64(&mut itl_samples, 0.50);
            let itl_p99_ms = percentile_f64(&mut itl_samples, 0.99);
            let sum = serde_json::json!({
                "phase": phase,
                "idle_secs": idle_secs,
                "unload_in_secs": unload_in_secs,
                "live_decode_tps": active_dec,
                "live_avg_decode_tps": active_avg_dec,
                "live_tokens": active_tokens,
                "live_prompt_tokens": active_prompt,
                "live_spec_emit": active_spec_emit,
                "display_decode_tps": display_dec,
                "last_decode_tps": clean_f64(g.last_decode_tps),
                "best_decode_tps": clean_f64(g.best_decode_tps),
                "session_avg_decode_tps": session_avg_dec,
                "session_avg_prefill_tps": session_avg_pp,
                "last_prefill_tps": clean_f64(g.last_prefill_tps),
                "best_prefill_tps": clean_f64(g.best_prefill_tps),
                "last_prompt_tokens": g.last_prompt_tokens,
                "last_cached_tokens": g.last_cached_tokens,
                "last_prefill_ms": clean_f64(g.last_prefill_ms),
                "ttft_p50_ms": ttft_p50_ms,
                "ttft_p99_ms": ttft_p99_ms,
                "itl_p50_ms": itl_p50_ms,
                "itl_p99_ms": itl_p99_ms,
                "active_tools": active_tools,
                "tool_wait_secs": tool_wait_secs,
                "prefix_cache_entries": g.prefix_cache_entries,
                "prefix_cache_tokens_held": g.prefix_cache_tokens_held,
                "llm_resident": llm_res,
                "llm_loading": llm_load,
                "image_resident": img_res,
                "image_loading": img_load,
                "audio_resident": aud_res,
                "audio_loading": aud_load,
                "video_resident": vid_res,
                "video_loading": vid_load,
                "mesh3d_resident": m3d_res,
                "mesh3d_loading": m3d_load,
                "uptime_secs": self.started_at.elapsed().as_secs(),
                "started_unix": self.started_unix,
            });
            (
                g.history.iter().cloned().collect(),
                g.requests.iter().cloned().collect(),
                g.logs.iter().cloned().collect(),
                sum,
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), serde_json::json!({}))
        };
        (slots, image, hist, reqs, logs, summary)
    }

    pub(crate) fn active_llm_path(&self) -> String {
        self.active_llm_path.read().map(|g| g.clone()).unwrap_or_default()
    }

    pub(crate) fn active_drafter_path(&self) -> Option<String> {
        self.active_drafter_path.read().ok().and_then(|g| g.clone())
    }

    pub(crate) fn set_active_drafter_path(&self, path: Option<String>) {
        let cleaned = path
            .map(|s| s.trim().trim_start_matches("dstreamer:").to_string())
            .filter(|s| !s.is_empty());
        if let Ok(mut g) = self.active_drafter_path.write() {
            *g = cleaned;
        }
    }

    pub(crate) fn get_arch_meta(&self) -> ModelArchMeta {
        self.arch_meta.read().map(|g| g.clone()).unwrap_or_default()
    }

    pub(crate) fn set_llm_meta(&self, path: String, arch: ModelArchMeta, max_ctx: usize, spec_mode: &str) {
        if let Ok(mut g) = self.active_llm_path.write() {
            *g = path;
        }
        if let Ok(mut g) = self.arch_meta.write() {
            *g = arch;
        }
        if let Ok(mut sl) = self.slots.lock() {
            for s in sl.iter_mut() {
                s.ctx_limit = max_ctx;
                s.spec_mode = spec_mode.to_string();
            }
        }
        self.wake();
    }

    pub(crate) fn set_active_model_path(&self, target: &str, path: Option<String>) {
        if target == "llm" {
            if let Ok(mut g) = self.active_llm_path.write() {
                *g = path.unwrap_or_default();
            }
            return;
        }
        let slot = match target {
            "image" => &self.active_image_path,
            "audio" => &self.active_audio_path,
            "video" => &self.active_video_path,
            "3d" | "mesh3d" => &self.active_mesh3d_path,
            _ => return,
        };
        if let Ok(mut g) = slot.write() {
            *g = path;
        }
    }

    pub(crate) fn active_model_path(&self, target: &str) -> Option<String> {
        if target == "llm" {
            let p = self.active_llm_path();
            return if p.is_empty() { None } else { Some(p) };
        }
        let slot = match target {
            "image" => &self.active_image_path,
            "audio" => &self.active_audio_path,
            "video" => &self.active_video_path,
            "3d" | "mesh3d" => &self.active_mesh3d_path,
            _ => return None,
        };
        slot.read().ok().and_then(|g| g.clone())
    }

    pub(crate) fn wait_for_vram_clear(&self, timeout_ms: u64) {
        let start = Instant::now();
        while start.elapsed().as_millis() < timeout_ms as u128 {
            if !self.is_llm_resident()
                && !self.is_image_resident()
                && !self.is_audio_resident()
                && !self.is_video_resident()
                && !self.is_mesh3d_resident()
            {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(40));
        }
    }

    pub(crate) fn get_models_dir(&self) -> Option<PathBuf> {
        self.models_dir.read().ok().and_then(|g| g.clone())
    }

    pub(crate) fn set_models_dir(&self, raw_dir: PathBuf) -> Result<PathBuf, String> {
        std::fs::create_dir_all(&raw_dir)
            .map_err(|e| format!("failed to create models directory {}: {e}", raw_dir.display()))?;
        let final_dir = std::fs::canonicalize(&raw_dir).unwrap_or(raw_dir);
        #[cfg(windows)]
        let final_dir = {
            let s = final_dir.to_string_lossy();
            if let Some(stripped) = s.strip_prefix(r"\\?\") {
                PathBuf::from(stripped)
            } else {
                final_dir
            }
        };
        if let Ok(mut g) = self.models_dir.write() {
            *g = Some(final_dir.clone());
        }
        if let Some(pref) = models_dir_pref_path() {
            if let Some(parent) = pref.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(&pref, final_dir.to_string_lossy().as_bytes());
        }
        self.push_log("info", "models", format!("Models directory switched to {}", final_dir.display()));
        Ok(final_dir)
    }

    pub(crate) fn storage_info(&self, local: &[LocalModelEntry]) -> serde_json::Value {
        let cur_dir = self.get_models_dir().unwrap_or_else(rad_http::default_models_dir);
        let hf_cache = rad_http::default_hf_cache_dir();
        let models_total_bytes: u64 = local.iter().map(|m| m.size_bytes).sum();
        let (disk_total_bytes, disk_free_bytes) = disk_space_for_path(&cur_dir).unwrap_or((0, 0));
        let disk_used_bytes = disk_total_bytes.saturating_sub(disk_free_bytes);
        serde_json::json!({
            "models_dir": cur_dir.to_string_lossy(),
            "hf_cache_dir": hf_cache.to_string_lossy(),
            "models_total_bytes": models_total_bytes,
            "local_count": local.len(),
            "disk_total_bytes": disk_total_bytes,
            "disk_free_bytes": disk_free_bytes,
            "disk_used_bytes": disk_used_bytes,
        })
    }

    pub(crate) fn scan_local_models(&self) -> Vec<LocalModelEntry> {
        let Some(dir) = self.get_models_dir() else {
            return Vec::new();
        };
        let active_llm_s = self.active_llm_path();
        let active_drafter_s = self.active_drafter_path().unwrap_or_default();
        let active_img_s = self.active_model_path("image");
        let active_aud_s = self.active_model_path("audio");
        let active_vid_s = self.active_model_path("video");
        let active_3d_s = self.active_model_path("mesh3d");
        scan_local_models_in_dir(
            &dir,
            &active_llm_s,
            &active_drafter_s,
            active_img_s.as_deref().map(Path::new),
            active_aud_s.as_deref().map(Path::new),
            active_vid_s.as_deref().map(Path::new),
            active_3d_s.as_deref().map(Path::new),
        )
    }

    pub(crate) fn collect_hardware(&self) -> HardwareSnapshot {
        let mut backend = detect_backend_name().to_string();
        let os_arch = format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH);
        let cpu_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let cpu_model = cached_cpu_model().to_string();
        let cpu_util_pct = self.read_cpu_util();
        let (ram_used_bytes, ram_total_bytes) = read_host_mem();
        let tt_devs = rad_tenstorrent::discover_devices();
        let tt_cluster = rad_tenstorrent::summarize_cluster(&tt_devs);
        let tt_preferred = rad_tenstorrent::resident::is_tt_backend_requested()
            || rad_tenstorrent::resident::dram_bytes_allocated() > 0
            || rad_tenstorrent::resident::l1_bytes_allocated() > 0;
        let mut gpus = if tt_preferred && !tt_devs.is_empty() {
            Vec::new()
        } else {
            read_gpus()
        };
        let tt_mesh_active = rad_tenstorrent::resident::mesh_is_tp2_active();
        let tt_active_eth_channels: usize = tt_devs.iter().map(|d| d.active_eth_channels()).max().unwrap_or(0);
        let tt_fabric_up = tt_mesh_active || tt_active_eth_channels > 0;
        let tt_link_label = if tt_cluster.card_count >= 2 {
            if tt_fabric_up {
                "800G QSFP-DD TT-Fabric"
            } else {
                "800G Unlinked"
            }
        } else {
            ""
        };
        for tt in &tt_devs {
            let next_id = gpus.len();
            let l1_mb = tt.l1_used_bytes as f64 / (1024.0 * 1024.0);
            let l1_tot_mb = tt.spec.sram_bytes as f64 / (1024.0 * 1024.0);
            let eth_ch = tt.active_eth_channels();
            let eth_ret = tt.eth_retrains();
            let mut tags = Vec::new();
            tags.push(format!("{}/{} Tensix", tt.worker_tensix_cores(), tt.spec.total_tensix_cores));
            if tt.l1_used_bytes > 0 {
                tags.push(format!("L1 {:.0}/{:.0} MB", l1_mb, l1_tot_mb));
            } else {
                tags.push(format!("{:.0} MB L1", l1_tot_mb));
            }
            if tt_cluster.tp2_ready {
                if tt_fabric_up {
                    tags.push(format!("TP=2 · 800G ({}ch)", eth_ch.max(2)));
                } else {
                    tags.push("800G Unlinked".to_string());
                }
            }
            if let Some(ref fw) = tt.fw_version {
                tags.push(format!("FW {}", fw));
            }
            if tt.is_idle {
                tags.push("Idle".to_string());
            }
            let card_name = format!("{} ({})", tt.spec.model_name, tags.join(" · "));
            gpus.push(GpuHwInfo {
                id: next_id,
                card: tt.pci_bdf.clone(),
                name: card_name,
                vendor: "Tenstorrent".to_string(),
                vram_used_bytes: tt.dram_used_bytes,
                vram_total_bytes: tt.dram_total_bytes,
                gpu_util_pct: if tt.is_idle { 0.0 } else if tt.dram_used_bytes > 0 || tt.l1_used_bytes > 0 { 5.0 } else { 0.0 },
                temp_c: tt.asic_temp_c,
                junction_temp_c: None,
                power_w: tt.power_w,
                sclk_mhz: tt.aiclk_mhz,
                mclk_mhz: None,
                l1_used_bytes: Some(tt.l1_used_bytes),
                l1_total_bytes: Some(tt.spec.sram_bytes),
                worker_tensix_cores: Some(tt.worker_tensix_cores()),
                eth_active_channels: Some(eth_ch),
                eth_retrains: Some(eth_ret),
            });
        }
        if gpus.is_empty() {
            gpus = read_gpus();
        }
        if tt_preferred && tt_cluster.card_count > 0 {
            backend = if tt_cluster.tp2_ready {
                let first_tag = tt_devs.first().map(|d| format!("{:?}", d.board).to_lowercase()).unwrap_or_else(|| "blackhole".to_string());
                format!(
                    "Tenstorrent {} ({}x {} · {} Tensix · {} MB L1 · {})",
                    if tt_fabric_up { "TP=2" } else { "2x" },
                    tt_cluster.card_count,
                    first_tag,
                    tt_cluster.total_tensix_cores,
                    tt_cluster.total_sram_bytes / (1024 * 1024),
                    tt_link_label
                )
            } else {
                let first_name = tt_devs.first().map(|d| d.spec.model_name.as_str()).unwrap_or("Blackhole");
                format!("Tenstorrent ({})", first_name.trim_start_matches("Tenstorrent "))
            };
        } else if backend == "Native" || backend == "Tenstorrent" {
            if tt_cluster.card_count > 0 {
                let first_name = tt_devs.first().map(|d| d.spec.model_name.as_str()).unwrap_or("Blackhole");
                backend = if tt_cluster.tp2_ready {
                    format!(
                        "Tenstorrent {} ({}x {} Tensix · {})",
                        if tt_fabric_up { "TP=2" } else { "2x" },
                        tt_cluster.card_count,
                        tt_cluster.total_tensix_cores / tt_cluster.card_count.max(1),
                        tt_link_label
                    )
                } else {
                    format!("Tenstorrent ({})", first_name.trim_start_matches("Tenstorrent "))
                };
            } else if gpus.iter().any(|g| g.vendor.eq_ignore_ascii_case("NVIDIA")) {
                backend = "CUDA".to_string();
            } else if gpus.iter().any(|g| g.vendor.eq_ignore_ascii_case("AMD")) {
                backend = "ROCm".to_string();
            }
        }
        HardwareSnapshot {
            backend,
            os_arch,
            cpu_model,
            cpu_cores,
            cpu_util_pct,
            ram_used_bytes,
            ram_total_bytes,
            gpus,
        }
    }

    fn read_cpu_util(&self) -> f32 {
        #[cfg(target_os = "linux")]
        {
            if let Ok(txt) = std::fs::read_to_string("/proc/stat") {
                if let Some(line) = txt.lines().next() {
                    let vals: Vec<u64> = line
                        .split_whitespace()
                        .skip(1)
                        .filter_map(|s| s.parse::<u64>().ok())
                        .collect();
                    if vals.len() >= 4 {
                        let idle = vals[3] + vals.get(4).copied().unwrap_or(0);
                        let total: u64 = vals.iter().sum();
                        if let Ok(mut prev) = self.cpu_prev.lock() {
                            let dt = total.saturating_sub(prev.total);
                            let di = idle.saturating_sub(prev.idle);
                            prev.total = total;
                            prev.idle = idle;
                            if dt > 0 {
                                let busy = dt.saturating_sub(di) as f32 * 100.0 / dt as f32;
                                prev.last_pct = (busy * 10.0).round() / 10.0;
                            }
                            return prev.last_pct;
                        }
                    }
                }
            }
        }
        0.0
    }
}

fn dir_weight_size_depth(dir: &Path, depth: u8) -> u64 {
    let mut sum = 0u64;
    let Ok(rd) = std::fs::read_dir(dir) else {
        return 0;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_file() {
            sum += e.metadata().map(|m| m.len()).unwrap_or(0);
        } else if p.is_dir() && depth > 0 {
            let sub = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !sub.is_empty() && !sub.starts_with('.') {
                sum += dir_weight_size_depth(&p, depth - 1);
            }
        }
    }
    sum
}

fn dir_weight_size(dir: &Path) -> u64 {
    dir_weight_size_depth(dir, 4)
}

fn models_dir_pref_path() -> Option<PathBuf> {
    let home = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")).ok()?;
    let trimmed = home.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(PathBuf::from(trimmed).join(".rad").join("models_dir.txt"))
}

pub(crate) fn load_persisted_models_dir() -> Option<PathBuf> {
    let pref = models_dir_pref_path()?;
    let saved = std::fs::read_to_string(pref).ok()?;
    let t = saved.trim();
    if t.is_empty() {
        return None;
    }
    Some(rad_http::expand_tilde_path(t))
}

fn resolve_hf_cache_snapshot(repo_dir: &Path) -> Option<PathBuf> {
    let snaps = repo_dir.join("snapshots");
    if !snaps.is_dir() {
        return None;
    }
    if let Ok(rev) = std::fs::read_to_string(repo_dir.join("refs").join("main")) {
        let rev_t = rev.trim();
        if !rev_t.is_empty() {
            let cand = snaps.join(rev_t);
            if cand.is_dir() && dir_weight_size(&cand) > 0 {
                return Some(cand);
            }
        }
    }
    let rd = std::fs::read_dir(&snaps).ok()?;
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for ent in rd.flatten() {
        let p = ent.path();
        if !p.is_dir() {
            continue;
        }
        if dir_weight_size(&p) == 0 {
            continue;
        }
        let mtime = ent
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
        if best.as_ref().map(|(t, _)| mtime > *t).unwrap_or(true) {
            best = Some((mtime, p));
        }
    }
    best.map(|(_, p)| p)
}

pub(crate) fn disk_space_for_path(path: &Path) -> Option<(u64, u64)> {
    let mut probe = path.to_path_buf();
    while !probe.exists() {
        if !probe.pop() {
            break;
        }
    }
    if !probe.exists() {
        probe = std::env::current_dir().ok()?;
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        extern "system" {
            fn GetDiskFreeSpaceExW(
                lp_directory_name: *const u16,
                lp_free_bytes_available_to_caller: *mut u64,
                lp_total_number_of_bytes: *mut u64,
                lp_total_number_of_free_bytes: *mut u64,
            ) -> i32;
        }
        let wide: Vec<u16> = probe
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let mut free_avail = 0u64;
        let mut total = 0u64;
        let mut total_free = 0u64;
        let ok = unsafe {
            GetDiskFreeSpaceExW(wide.as_ptr(), &mut free_avail, &mut total, &mut total_free)
        };
        if ok != 0 && total > 0 {
            return Some((total, free_avail));
        }
        None
    }
    #[cfg(unix)]
    {
        let out = std::process::Command::new("df")
            .args(["-k", "-P"])
            .arg(&probe)
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let txt = String::from_utf8_lossy(&out.stdout);
        let line = txt.lines().nth(1)?;
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() >= 4 {
            let total_kb = cols[1].parse::<u64>().ok()?;
            let avail_kb = cols[3].parse::<u64>().ok()?;
            return Some((total_kb.saturating_mul(1024), avail_kb.saturating_mul(1024)));
        }
        None
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = probe;
        None
    }
}

pub(crate) fn audio_role_for_arch(arch: rad_audio::AudioArch, modality: rad_audio::AudioModality) -> &'static str {
    match arch {
        rad_audio::AudioArch::Haru4B
        | rad_audio::AudioArch::SophonRealtime2
        | rad_audio::AudioArch::FishRealtime1Mini => "duplex",
        rad_audio::AudioArch::MagentaRealtime3
        | rad_audio::AudioArch::MagentaRealtime2
        | rad_audio::AudioArch::StableAudio3
        | rad_audio::AudioArch::YuE2
        | rad_audio::AudioArch::MiniMaxMusic3
        | rad_audio::AudioArch::AceStep15
        | rad_audio::AudioArch::AceMusicFlash
        | rad_audio::AudioArch::HeartMuLa
        | rad_audio::AudioArch::DiffRhythm2 => "music",
        _ => match modality {
            rad_audio::AudioModality::Speech => "tts",
            rad_audio::AudioModality::Music => "music",
            rad_audio::AudioModality::AudioSfx => "sfx",
        },
    }
}

pub(crate) fn classify_audio_role(path: &Path, name_lower: &str) -> &'static str {
    if path.is_dir() {
        if let Ok(cfg) = rad_audio::AudioConfig::detect_from_dir(path) {
            return audio_role_for_arch(cfg.arch, cfg.modality);
        }
    }
    if name_lower.contains("haru") || name_lower.contains("sophon") || name_lower.contains("realtime1") {
        "duplex"
    } else if name_lower.contains("voxcpm")
        || name_lower.contains("tts")
        || name_lower.contains("kokoro")
        || name_lower.contains("chatterbox")
        || name_lower.contains("omnivoice")
        || name_lower.contains("vibevoice")
        || name_lower.contains("drama")
        || name_lower.contains("libra")
    {
        "tts"
    } else if name_lower.contains("sfx") {
        "sfx"
    } else {
        "music"
    }
}

fn has_ext_in_dir(dir: &Path, ext: &str) -> bool {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return false;
    };
    rd.flatten().any(|e| {
        e.path()
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case(ext))
            .unwrap_or(false)
    })
}

fn detect_backend_name() -> &'static str {
    if rad_tenstorrent::resident::is_tt_backend_requested()
        || rad_tenstorrent::resident::dram_bytes_allocated() > 0
        || rad_tenstorrent::resident::l1_bytes_allocated() > 0
    {
        "Tenstorrent"
    } else if cfg!(target_os = "macos") {
        "Metal"
    } else if Path::new("/opt/rocm").exists() || Path::new("/sys/class/kfd").exists() {
        "ROCm"
    } else if Path::new("/proc/driver/nvidia").exists() || Path::new("/dev/nvidia0").exists() {
        "CUDA"
    } else {
        "Native"
    }
}

fn cached_cpu_model() -> &'static str {
    static CPU: OnceLock<String> = OnceLock::new();
    CPU.get_or_init(|| {
        #[cfg(target_os = "linux")]
        {
            if let Ok(txt) = std::fs::read_to_string("/proc/cpuinfo") {
                for line in txt.lines() {
                    if let Some(rest) = line.strip_prefix("model name") {
                        if let Some((_, val)) = rest.split_once(':') {
                            let s = val.trim();
                            if !s.is_empty() {
                                return s.to_string();
                            }
                        }
                    }
                }
            }
        }
        format!("{} CPU", std::env::consts::ARCH)
    })
}

fn read_host_mem() -> (u64, u64) {
    #[cfg(target_os = "linux")]
    {
        if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
            let mut total_kb = 0u64;
            let mut avail_kb = 0u64;
            for line in txt.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    total_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
                } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    avail_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
                }
            }
            if total_kb > 0 {
                let total = total_kb * 1024;
                let used = total_kb.saturating_sub(avail_kb) * 1024;
                return (used, total);
            }
        }
    }
    (0, 0)
}

#[cfg(target_os = "linux")]
fn parse_active_dpm_mhz(path: &Path) -> Option<u32> {
    let txt = std::fs::read_to_string(path).ok()?;
    for line in txt.lines() {
        if line.contains('*') {
            for tok in line.split_whitespace() {
                if let Some(num) = tok.strip_suffix("Mhz").or_else(|| tok.strip_suffix("MHz")) {
                    if let Ok(v) = num.parse::<u32>() {
                        return Some(v);
                    }
                }
            }
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn cached_amd_gpu_names() -> &'static std::collections::HashMap<String, String> {
    static NAMES: OnceLock<std::collections::HashMap<String, String>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let mut map = std::collections::HashMap::new();
        if let Ok(out) = std::process::Command::new("rocminfo").output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout);
                let mut idx = 0usize;
                let mut mkt = String::new();
                for line in s.lines() {
                    let t = line.trim();
                    if let Some(rest) = t.strip_prefix("Marketing Name:") {
                        mkt = rest.trim().to_string();
                    } else if t.starts_with("Device Type:") && t.contains("GPU") {
                        if !mkt.is_empty() {
                            map.insert(format!("gpu{idx}"), mkt.clone());
                        }
                        idx += 1;
                    }
                }
            }
        }
        map
    })
}

fn read_gpus() -> Vec<GpuHwInfo> {
    let mut gpus: Vec<GpuHwInfo> = Vec::new();
    #[cfg(target_os = "linux")]
    {
        if let Ok(rd) = std::fs::read_dir("/sys/class/drm") {
            let mut cards: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    n.starts_with("card") && !n.contains('-') && p.join("device/mem_info_vram_total").is_file()
                })
                .collect();
            cards.sort();
            let amd_names = cached_amd_gpu_names();
            for (i, cpath) in cards.into_iter().enumerate() {
                let card = cpath.file_name().and_then(|s| s.to_str()).unwrap_or("card").to_string();
                let dev = cpath.join("device");
                let vram_total = std::fs::read_to_string(dev.join("mem_info_vram_total"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .unwrap_or(0);
                let vram_used = std::fs::read_to_string(dev.join("mem_info_vram_used"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .unwrap_or(0);
                let util = std::fs::read_to_string(dev.join("gpu_busy_percent"))
                    .ok()
                    .and_then(|s| s.trim().parse::<f32>().ok())
                    .unwrap_or(0.0);
                let mut temp_c = None;
                let mut junction_temp_c = None;
                let mut power_w = None;
                if let Ok(hrd) = std::fs::read_dir(dev.join("hwmon")) {
                    if let Some(hp) = hrd.flatten().next().map(|e| e.path()) {
                        temp_c = std::fs::read_to_string(hp.join("temp1_input"))
                            .ok()
                            .and_then(|s| s.trim().parse::<f32>().ok())
                            .map(|v| (v / 100.0).round() / 10.0);
                        junction_temp_c = std::fs::read_to_string(hp.join("temp2_input"))
                            .ok()
                            .and_then(|s| s.trim().parse::<f32>().ok())
                            .map(|v| (v / 100.0).round() / 10.0);
                        power_w = std::fs::read_to_string(hp.join("power1_average"))
                            .or_else(|_| std::fs::read_to_string(hp.join("power1_input")))
                            .ok()
                            .and_then(|s| s.trim().parse::<f32>().ok())
                            .map(|v| (v / 100_000.0).round() / 10.0);
                    }
                }
                let sclk_mhz = parse_active_dpm_mhz(&dev.join("pp_dpm_sclk"));
                let mclk_mhz = parse_active_dpm_mhz(&dev.join("pp_dpm_mclk"));
                let raw_name = std::fs::read_to_string(dev.join("product_name"))
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .or_else(|| amd_names.get(&format!("gpu{i}")).cloned())
                    .unwrap_or_else(|| {
                        let gb = vram_total as f64 / (1024.0 * 1024.0 * 1024.0);
                        format!("AMD Radeon GPU ({gb:.0} GB)")
                    });
                gpus.push(GpuHwInfo {
                    id: i,
                    card,
                    name: raw_name,
                    vendor: "AMD".to_string(),
                    vram_used_bytes: vram_used,
                    vram_total_bytes: vram_total,
                    gpu_util_pct: util,
                    temp_c,
                    junction_temp_c,
                    power_w,
                    sclk_mhz,
                    mclk_mhz,
                    l1_used_bytes: None,
                    l1_total_bytes: None,
                    worker_tensix_cores: None,
                    eth_active_channels: None,
                    eth_retrains: None,
                });
            }
            gpus.sort_by(|a, b| b.vram_total_bytes.cmp(&a.vram_total_bytes));
            for (idx, g) in gpus.iter_mut().enumerate() {
                g.id = idx;
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(out) = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,clocks.current.graphics,clocks.current.memory",
                "--format=csv,noheader,nounits",
            ])
            .output()
        {
            if out.status.success() {
                let txt = String::from_utf8_lossy(&out.stdout);
                for (idx, line) in txt.lines().enumerate() {
                    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                    if parts.len() >= 4 {
                        let name = parts[0].to_string();
                        let used_mb = parts[1].parse::<f64>().unwrap_or(0.0);
                        let total_mb = parts[2].parse::<f64>().unwrap_or(0.0);
                        let util = parts[3].parse::<f32>().unwrap_or(0.0);
                        let temp = parts.get(4).and_then(|s| s.parse::<f32>().ok());
                        let power = parts.get(5).and_then(|s| s.parse::<f32>().ok());
                        let sclk = parts.get(6).and_then(|s| s.parse::<u32>().ok());
                        let mclk = parts.get(7).and_then(|s| s.parse::<u32>().ok());
                        gpus.push(GpuHwInfo {
                            id: idx,
                            card: format!("gpu{idx}"),
                            name,
                            vendor: "NVIDIA".to_string(),
                            vram_used_bytes: (used_mb * 1024.0 * 1024.0) as u64,
                            vram_total_bytes: (total_mb * 1024.0 * 1024.0) as u64,
                            gpu_util_pct: util,
                            temp_c: temp,
                            junction_temp_c: None,
                            power_w: power,
                            sclk_mhz: sclk,
                            mclk_mhz: mclk,
                            l1_used_bytes: None,
                            l1_total_bytes: None,
                            worker_tensix_cores: None,
                            eth_active_channels: None,
                            eth_retrains: None,
                        });
                    }
                }
            }
        }
    }
    if gpus.is_empty() {
        if let Ok((free_b, total_b)) = rad_hip::mem_info(0) {
            #[cfg(target_os = "macos")]
            let gpu_label = {
                static MAC_CHIP: std::sync::OnceLock<String> = std::sync::OnceLock::new();
                MAC_CHIP
                    .get_or_init(|| {
                        std::process::Command::new("sysctl")
                            .args(["-n", "machdep.cpu.brand_string"])
                            .output()
                            .ok()
                            .filter(|o| o.status.success())
                            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(|| "Apple Silicon Metal".to_string())
                    })
                    .clone()
            };
            #[cfg(not(target_os = "macos"))]
            let gpu_label = format!("{} Accelerator", detect_backend_name());
            gpus.push(GpuHwInfo {
                id: 0,
                card: "gpu0".to_string(),
                name: gpu_label,
                vendor: detect_backend_name().to_string(),
                vram_used_bytes: total_b.saturating_sub(free_b) as u64,
                vram_total_bytes: total_b as u64,
                gpu_util_pct: 0.0,
                temp_c: None,
                junction_temp_c: None,
                power_w: None,
                sclk_mhz: None,
                mclk_mhz: None,
                l1_used_bytes: None,
                l1_total_bytes: None,
                worker_tensix_cores: None,
                eth_active_channels: None,
                eth_retrains: None,
            });
        }
    }
    gpus
}

fn is_drafter_checkpoint_dir(dir: &Path) -> bool {
    dir.join("dstreamer_config.json").is_file()
        || dir.join("adapter.pt").is_file()
        || dir.join("adapter.safetensors").is_file()
        || dir.join("head.pt").is_file()
        || dir.join("draft_config.json").is_file()
}

fn is_drafter_filename(lower: &str) -> bool {
    lower.contains("dflash")
        || lower.contains("dstreamer")
        || lower.contains("ubtree")
        || lower.contains("draft")
        || lower.contains("dspark")
        || lower.contains("adapter")
}

pub(crate) fn scan_local_models_in_dir(
    dir: &Path,
    active_llm_s: &str,
    active_drafter_s: &str,
    active_img: Option<&Path>,
    active_aud: Option<&Path>,
    active_vid: Option<&Path>,
    active_3d: Option<&Path>,
) -> Vec<LocalModelEntry> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return out;
    };
    let active_llm = Path::new(active_llm_s);
    let active_drafter_clean = active_drafter_s.trim().trim_start_matches("dstreamer:");
    let active_drafter = Path::new(active_drafter_clean);
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    let mut expanded: Vec<(String, PathBuf, Option<&'static str>, u64)> = Vec::new();
    for p in entries {
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        if name.is_empty() || name.starts_with('.') || name.starts_with('_') {
            continue;
        }
        if p.is_dir() && name.starts_with("models--") {
            if let Some(snap_dir) = resolve_hf_cache_snapshot(&p) {
                let friendly = name
                    .trim_start_matches("models--")
                    .replace("--", "/");
                expanded.push((friendly, snap_dir, None, 0));
                continue;
            }
        }
        let low = name.to_ascii_lowercase();
        let is_drafter_container = matches!(
            low.as_str(),
            "dstreamer" | "drafter" | "drafters" | "drafts" | "dflash" | "dflash2" | "ubtree"
        ) && !is_drafter_checkpoint_dir(&p)
            && !p.join("model.safetensors").is_file();
        if p.is_dir()
            && (is_drafter_container
                || low == "3d"
                || low == "audio"
                || low == "video"
                || low == "image"
                || low == "tts"
                || low == "voice"
                || low == "speech")
        {
            if let Ok(sub_rd) = std::fs::read_dir(&p) {
                let mut subs: Vec<PathBuf> = sub_rd.flatten().map(|e| e.path()).collect();
                subs.sort();
                let forced = match low.as_str() {
                    "3d" => Some("3d"),
                    "audio" | "tts" | "voice" | "speech" => Some("audio"),
                    "video" => Some("video"),
                    "image" => Some("image"),
                    "dstreamer" | "drafter" | "drafters" | "drafts" | "dflash" | "dflash2" | "ubtree" => {
                        Some("drafter")
                    }
                    _ => None,
                };
                let mut added_sub = false;
                for sp in subs {
                    let sname = sp.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
                    if sname.is_empty() || sname.starts_with('.') {
                        continue;
                    }
                    if sp.is_dir() && dir_weight_size(&sp) > 0 {
                        let slow = sname.to_ascii_lowercase();
                        let sub_mod = if slow.contains("dinov") || slow.contains("upscaler") {
                            Some("drafter")
                        } else {
                            forced
                        };
                        expanded.push((format!("{name}/{sname}"), sp, sub_mod, 0));
                        added_sub = true;
                    } else if is_drafter_container && sp.is_file() {
                        let ext_l = sp
                            .extension()
                            .and_then(|s| s.to_str())
                            .map(|s| s.to_ascii_lowercase())
                            .unwrap_or_default();
                        if matches!(ext_l.as_str(), "gguf" | "safetensors" | "pt") {
                            expanded.push((format!("{name}/{sname}"), sp, Some("drafter"), 0));
                            added_sub = true;
                        }
                    }
                }
                if added_sub {
                    continue;
                }
            }
        }
        let mut colocated_drafter_bytes = 0u64;
        let mut colocated: Vec<(String, PathBuf)> = Vec::new();
        if p.is_dir() && !is_drafter_checkpoint_dir(&p) && !is_drafter_filename(&low) {
            if let Ok(sub_rd) = std::fs::read_dir(&p) {
                let mut subs: Vec<PathBuf> = sub_rd.flatten().map(|e| e.path()).collect();
                subs.sort();
                for sp in subs {
                    let sname = sp.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
                    if sname.is_empty() || sname.starts_with('.') {
                        continue;
                    }
                    let slow = sname.to_ascii_lowercase();
                    if sp.is_dir()
                        && (matches!(slow.as_str(), "dstreamer" | "dflash" | "dflash2" | "ubtree")
                            || is_drafter_checkpoint_dir(&sp))
                    {
                        let dsz = dir_weight_size(&sp);
                        if dsz > 0 {
                            colocated_drafter_bytes = colocated_drafter_bytes.saturating_add(dsz);
                            colocated.push((format!("{name}/{sname}"), sp));
                        }
                    } else if sp.is_file() {
                        let ext_l = sp
                            .extension()
                            .and_then(|s| s.to_str())
                            .map(|s| s.to_ascii_lowercase())
                            .unwrap_or_default();
                        if matches!(ext_l.as_str(), "gguf" | "safetensors" | "pt")
                            && (slow.contains("dflash")
                                || slow.contains("dstreamer")
                                || slow.contains("ubtree")
                                || slow.contains("dspark"))
                        {
                            let fsz = std::fs::metadata(&sp).map(|m| m.len()).unwrap_or(0);
                            if fsz > 0 {
                                colocated_drafter_bytes = colocated_drafter_bytes.saturating_add(fsz);
                                colocated.push((format!("{name}/{sname}"), sp));
                            }
                        }
                    }
                }
            }
        }
        expanded.push((name, p, None, colocated_drafter_bytes));
        for (cname, cp) in colocated {
            expanded.push((cname, cp, Some("drafter"), 0));
        }
    }
    for (name, p, forced_mod, subtract_bytes) in expanded {
        let lower = name.to_ascii_lowercase();
        let (kind, modality, size_bytes) = if p.is_dir() {
            let sz = dir_weight_size(&p).saturating_sub(subtract_bytes);
            if sz == 0 {
                continue;
            }
            let mod_str = if let Some(fm) = forced_mod {
                fm
            } else if is_drafter_checkpoint_dir(&p)
                || lower.contains("dflash")
                || lower.contains("dstreamer")
                || lower.contains("ubtree")
                || lower.contains("draft")
                || lower.contains("dspark")
                || lower.contains("lora")
                || lower.contains("dinov")
                || lower.contains("upscaler")
            {
                "drafter"
            } else if lower.contains("trellis")
                || lower.contains("direct3d")
                || lower.contains("mesh3d")
                || lower == "3d"
            {
                "3d"
            } else if lower.contains("video")
                || lower.contains("minimax-h3")
                || lower.contains("wan2")
                || lower.contains("ltx")
                || lower.contains("musetalk")
            {
                "video"
            } else if lower.contains("audio")
                || lower.contains("voxcpm")
                || lower.contains("tts")
                || lower.contains("ace-music")
                || lower.contains("music")
                || lower.contains("yue")
                || lower.contains("kokoro")
                || lower.contains("chatterbox")
                || lower.contains("omnivoice")
                || lower.contains("heartmula")
                || lower.contains("diffrhythm")
                || lower.contains("magenta")
                || lower.contains("mrt3")
                || lower.contains("haru")
                || lower.contains("sophon")
                || lower.contains("realtime1")
                || lower.contains("drama")
                || lower.contains("vibevoice")
                || lower.contains("libra")
                || p.join("audiovae.pth").is_file()
                || p.join("audiovae.safetensors").is_file()
                || (p.join("thinker").is_dir() && p.join("talker").is_dir())
            {
                "audio"
            } else if lower.contains("flux")
                || lower.contains("z-image")
                || lower.contains("qwen-image")
                || lower.contains("ideogram")
                || lower.contains("krea")
                || lower.contains("moss-image")
                || lower.contains("sensenova")
                || p.join("transformer").is_dir()
            {
                "image"
            } else {
                "llm"
            };
            let kind_str = if p.join("transformer").is_dir() || p.join("vae").is_dir() {
                "diffusers"
            } else if has_ext_in_dir(&p, "gguf") {
                "gguf"
            } else if has_ext_in_dir(&p, "safetensors") {
                "safetensors"
            } else if has_ext_in_dir(&p, "pt") {
                "pt"
            } else {
                "dir"
            };
            (kind_str.to_string(), mod_str.to_string(), sz)
        } else if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
            let ext_l = ext.to_ascii_lowercase();
            let allow_pt = ext_l == "pt" && (forced_mod == Some("drafter") || is_drafter_filename(&lower));
            if ext_l != "gguf" && ext_l != "safetensors" && !allow_pt {
                continue;
            }
            let sz = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            let mod_str = if let Some(fm) = forced_mod {
                fm
            } else if lower.contains("dflash")
                || lower.contains("dstreamer")
                || lower.contains("ubtree")
                || lower.contains("draft")
                || lower.contains("dspark")
                || allow_pt
            {
                "drafter"
            } else if lower.contains("trellis") || lower.contains("direct3d") {
                "3d"
            } else if lower.contains("minimax-h3") || lower.contains("wan2") || lower.contains("ltx") {
                "video"
            } else if lower.contains("audio")
                || lower.contains("music")
                || lower.contains("tts")
                || lower.contains("haru")
                || lower.contains("sophon")
                || lower.contains("realtime1")
                || lower.contains("magenta")
            {
                "audio"
            } else if lower.contains("flux")
                || lower.contains("z-image")
                || lower.contains("qwen-image")
                || lower.contains("ideogram")
            {
                "image"
            } else {
                "llm"
            };
            (ext_l, mod_str.to_string(), sz)
        } else {
            continue;
        };
        let is_active = if modality == "drafter" {
            !active_drafter_clean.is_empty()
                && (active_drafter.starts_with(&p) || p.starts_with(active_drafter))
        } else {
            (!active_llm_s.is_empty() && (active_llm.starts_with(&p) || p.starts_with(active_llm)))
                || active_img.map(|ip| ip.starts_with(&p) || p.starts_with(ip)).unwrap_or(false)
                || active_aud.map(|ap| ap.starts_with(&p) || p.starts_with(ap)).unwrap_or(false)
                || active_vid.map(|vp| vp.starts_with(&p) || p.starts_with(vp)).unwrap_or(false)
                || active_3d.map(|mp| mp.starts_with(&p) || p.starts_with(mp)).unwrap_or(false)
        };
        let audio_role = if modality == "audio" {
            Some(classify_audio_role(&p, &lower).to_string())
        } else {
            None
        };
        out.push(LocalModelEntry {
            name,
            path: p.to_string_lossy().into_owned(),
            kind,
            modality,
            audio_role,
            size_bytes,
            active: is_active,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scan_local_models_classifies_dstreamer_and_drafters() {
        let tmp = std::env::temp_dir().join(format!(
            "rad_ui_scan_test_{}_{}",
            std::process::id(),
            now_secs()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("dstreamer").join("qwen3-4b-k4")).unwrap();
        std::fs::write(tmp.join("dstreamer").join("qwen3-4b-k4").join("adapter.pt"), vec![1u8; 64]).unwrap();
        std::fs::create_dir_all(tmp.join("dstreamer").join("qwen4-35b-a3b-ring5-k8")).unwrap();
        std::fs::write(
            tmp.join("dstreamer").join("qwen4-35b-a3b-ring5-k8").join("adapter.safetensors"),
            vec![2u8; 128],
        )
        .unwrap();
        std::fs::create_dir_all(tmp.join("custom-unnamed-adapter")).unwrap();
        std::fs::write(tmp.join("custom-unnamed-adapter").join("dstreamer_config.json"), b"{}").unwrap();
        std::fs::write(tmp.join("custom-unnamed-adapter").join("adapter.pt"), vec![3u8; 32]).unwrap();
        std::fs::create_dir_all(tmp.join("muse-glimmer-1.5-30b")).unwrap();
        std::fs::write(
            tmp.join("muse-glimmer-1.5-30b").join("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"),
            vec![4u8; 256],
        )
        .unwrap();
        std::fs::write(
            tmp.join("muse-glimmer-1.5-30b").join("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"),
            vec![5u8; 96],
        )
        .unwrap();
        std::fs::write(tmp.join("standalone-dstreamer-adapter.pt"), vec![6u8; 48]).unwrap();

        let active_llm = tmp
            .join("muse-glimmer-1.5-30b")
            .join("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf");
        let active_dr = format!(
            "dstreamer:{}",
            tmp.join("dstreamer").join("qwen4-35b-a3b-ring5-k8").display()
        );
        let items = scan_local_models_in_dir(
            &tmp,
            &active_llm.to_string_lossy(),
            &active_dr,
            None,
            None,
            None,
            None,
        );
        let find = |n: &str| items.iter().find(|e| e.name == n).cloned();

        let k4 = find("dstreamer/qwen3-4b-k4").expect("dstreamer/qwen3-4b-k4 missing");
        assert_eq!(k4.modality, "drafter");
        assert_eq!(k4.kind, "pt");
        assert!(!k4.active);

        let r5 = find("dstreamer/qwen4-35b-a3b-ring5-k8").expect("ring5-k8 missing");
        assert_eq!(r5.modality, "drafter");
        assert_eq!(r5.kind, "safetensors");
        assert!(r5.active);

        let custom = find("custom-unnamed-adapter").expect("custom adapter missing");
        assert_eq!(custom.modality, "drafter");

        let muse_llm = find("muse-glimmer-1.5-30b").expect("muse llm missing");
        assert_eq!(muse_llm.modality, "llm");
        assert_eq!(muse_llm.size_bytes, 256);
        assert!(muse_llm.active);

        let muse_dr = find("muse-glimmer-1.5-30b/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
            .expect("colocated muse drafter missing");
        assert_eq!(muse_dr.modality, "drafter");
        assert_eq!(muse_dr.size_bytes, 96);
        assert!(!muse_dr.active);

        let pt_file = find("standalone-dstreamer-adapter.pt").expect("standalone pt missing");
        assert_eq!(pt_file.modality, "drafter");
        assert_eq!(pt_file.kind, "pt");

        assert!(items.iter().all(|e| e.name != "dstreamer"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
