use crate::server::{chat_completions_ui, health, models_ui, ServerState};
use axum::extract::{Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use rad_http::{apply_common_layers, now_unix};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

const UI_HTML: &str = include_str!("../../rad-serve/assets/ui/index.html");
const UI_CSS: &str = include_str!("../../rad-serve/assets/ui/app.css");
const UI_JS: &str = include_str!("../../rad-serve/assets/ui/app.js");
const UI_VIEWER3D_JS: &str = include_str!("../../rad-serve/assets/ui/viewer3d.js");

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Dsv41UiSettings {
    #[serde(default)]
    pub override_sampling: bool,
    #[serde(default)]
    pub force_override_all: bool,
    #[serde(default)]
    pub default_temperature: f32,
    #[serde(default = "default_top_p")]
    pub default_top_p: f32,
    #[serde(default)]
    pub default_top_k: usize,
    #[serde(default)]
    pub default_min_p: f32,
    #[serde(default = "default_rep")]
    pub default_repetition_penalty: f32,
    #[serde(default = "default_max_tok")]
    pub default_max_tokens: usize,
    #[serde(default)]
    pub default_thinking: bool,
    #[serde(default)]
    pub default_system_prompt: String,
    #[serde(default = "default_true")]
    pub spec_enabled: bool,
    #[serde(default)]
    pub mtp_depth: usize,
    #[serde(default = "default_true")]
    pub prefix_cache_enabled: bool,
    #[serde(default)]
    pub smart_unload_enabled: bool,
    #[serde(default = "default_idle_secs")]
    pub idle_unload_secs: u64,
    #[serde(default = "default_flux_steps")]
    pub flux_default_steps: usize,
    #[serde(default = "default_flux_dim")]
    pub flux_default_width: usize,
    #[serde(default = "default_flux_dim")]
    pub flux_default_height: usize,
}

fn default_top_p() -> f32 { 0.95 }
fn default_rep() -> f32 { 1.0 }
fn default_max_tok() -> usize { 4096 }
fn default_true() -> bool { true }
fn default_idle_secs() -> u64 { 1800 }
fn default_flux_steps() -> usize { 16 }
fn default_flux_dim() -> usize { 1024 }

impl Dsv41UiSettings {
    pub fn with_defaults(mtp_enabled: bool) -> Self {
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
            spec_enabled: mtp_enabled,
            mtp_depth: if mtp_enabled { 3 } else { 0 },
            prefix_cache_enabled: true,
            smart_unload_enabled: false,
            idle_unload_secs: 1800,
            flux_default_steps: 16,
            flux_default_width: 1024,
            flux_default_height: 1024,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct NodeHwTelemetry {
    pub rank: usize,
    pub role: String,
    pub host: String,
    pub gpu_name: String,
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub ram_used_bytes: u64,
    pub ram_total_bytes: u64,
    pub gpu_util_pct: f32,
    pub temp_c: Option<f32>,
    pub power_w: Option<f32>,
    pub sclk_mhz: Option<u32>,
    pub mclk_mhz: Option<u32>,
    pub status: String,
    pub interconnect: String,
    pub link_speed: String,
}

#[derive(Clone, Debug, Default)]
pub struct CachedClusterHw {
    pub cpu_model: String,
    pub cpu_cores: usize,
    pub cpu_util_pct: f32,
    pub ram_used_bytes: u64,
    pub ram_total_bytes: u64,
    pub rdma_summary: String,
    pub nodes: Vec<NodeHwTelemetry>,
}

#[derive(Clone, Debug, Serialize)]
pub struct BgJob {
    pub id: String,
    pub kind: String,
    pub status: String,
    pub input: String,
    pub output: String,
    pub format: String,
    pub codebook: String,
    pub model: String,
    pub dataset: String,
    pub rank: usize,
    pub alpha: f32,
    pub epochs: usize,
    pub lr: f32,
    pub started_unix: u64,
    pub elapsed_secs: f64,
    pub result: Option<Value>,
    pub error: Option<String>,
}

pub struct Dsv41UiState {
    pub settings: RwLock<Dsv41UiSettings>,
    pub default_mtp: bool,
    pub hw_cache: RwLock<CachedClusterHw>,
    pub logs: Mutex<VecDeque<Value>>,
    pub history: Mutex<VecDeque<Value>>,
    pub dojo_jobs: Mutex<VecDeque<BgJob>>,
    pub train_jobs: Mutex<VecDeque<BgJob>>,
    pub log_seq: AtomicU64,
    pub job_seq: AtomicU64,
}

impl Dsv41UiState {
    pub fn new(mtp_enabled: bool, max_ctx: usize) -> Self {
        let st = Self {
            settings: RwLock::new(Dsv41UiSettings::with_defaults(mtp_enabled)),
            default_mtp: mtp_enabled,
            hw_cache: RwLock::new(CachedClusterHw::default()),
            logs: Mutex::new(VecDeque::new()),
            history: Mutex::new(VecDeque::new()),
            dojo_jobs: Mutex::new(VecDeque::new()),
            train_jobs: Mutex::new(VecDeque::new()),
            log_seq: AtomicU64::new(1),
            job_seq: AtomicU64::new(1),
        };
        st.push_log("info", "engine", format!("rad-dsv41 DeepSeek-V4.1-Flash ready (ctx={max_ctx})"));
        st
    }

    pub fn push_log(&self, level: &str, subsystem: &str, message: String) {
        let id = self.log_seq.fetch_add(1, Ordering::Relaxed);
        let entry = json!({
            "id": id,
            "ts_unix": now_unix(),
            "level": level,
            "subsystem": subsystem,
            "message": message,
        });
        if let Ok(mut g) = self.logs.lock() {
            if g.len() >= 200 {
                g.pop_back();
            }
            g.push_front(entry);
        }
    }
}

#[derive(Deserialize, Default)]
struct UiAuthQuery {
    #[serde(default)]
    api_key: Option<String>,
}

fn check_ui_auth(headers: &HeaderMap, query_key: Option<&str>, st: &ServerState) -> bool {
    st.security.check_ui_access(headers, query_key)
}

fn parse_meminfo_text(text: &str) -> (u64, u64) {
    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
        }
    }
    let total = total_kb * 1024;
    let used = total.saturating_sub(avail_kb * 1024);
    (used, total)
}

fn parse_nvidia_smi_line(line: &str) -> (String, f32, Option<f32>, Option<f32>, Option<u32>, Option<u32>) {
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    let name = parts.first().copied().unwrap_or("NVIDIA GB10").to_string();
    let util = parts.get(1).and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0);
    let temp = parts.get(2).and_then(|s| s.parse::<f32>().ok());
    let power = parts.get(3).and_then(|s| s.parse::<f32>().ok());
    let sclk = parts.get(4).and_then(|s| s.parse::<u32>().ok());
    let mclk = parts.get(5).and_then(|s| s.parse::<u32>().ok());
    (name, util, temp, power, sclk, mclk)
}

fn detect_local_rdma() -> String {
    let mut rates = Vec::new();
    if let Ok(rd) = std::fs::read_dir("/sys/class/infiniband") {
        for ent in rd.flatten() {
            let ports_dir = ent.path().join("ports");
            if let Ok(prd) = std::fs::read_dir(ports_dir) {
                for pent in prd.flatten() {
                    let st = std::fs::read_to_string(pent.path().join("state")).unwrap_or_default();
                    if st.contains("ACTIVE") {
                        let rate = std::fs::read_to_string(pent.path().join("rate")).unwrap_or_default();
                        let r_clean = rate.split('(').next().unwrap_or("").trim().to_string();
                        if !r_clean.is_empty() {
                            rates.push(r_clean);
                        }
                    }
                }
            }
        }
    }
    if rates.is_empty() {
        "RoCE v2 RDMA".to_string()
    } else if rates.len() > 1 {
        format!("{}x {} RoCE v2", rates.len(), rates[0])
    } else {
        format!("{} RoCE v2", rates[0])
    }
}

fn probe_local_node(rank: usize, host: String, rdma: &str) -> (NodeHwTelemetry, String, usize, u64, u64) {
    let mem_txt = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let (ram_used, ram_total) = parse_meminfo_text(&mem_txt);
    let (free_b, tot_b) = rad_cuda::mem_info().unwrap_or((0, 0));
    let vram_total = if tot_b > 0 { tot_b as u64 } else { ram_total };
    let vram_used = if tot_b > 0 {
        tot_b.saturating_sub(free_b) as u64
    } else {
        ram_used
    };
    let smi_out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,utilization.gpu,temperature.gpu,power.draw,clocks.current.graphics,clocks.current.memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()
        .and_then(|o| if o.status.success() { String::from_utf8(o.stdout).ok() } else { None })
        .unwrap_or_default();
    let first_line = smi_out.lines().next().unwrap_or("NVIDIA GB10,0,0,0,0,0");
    let (gpu_name, gpu_util_pct, temp_c, power_w, sclk_mhz, mclk_mhz) = parse_nvidia_smi_line(first_line);
    let cpu_info = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let mut cpu_model = "ARM64 Grace".to_string();
    for line in cpu_info.lines() {
        if let Some(v) = line.strip_prefix("model name").or_else(|| line.strip_prefix("Model")) {
            if let Some((_, rhs)) = v.split_once(':') {
                let s = rhs.trim();
                if !s.is_empty() {
                    cpu_model = s.to_string();
                    break;
                }
            }
        }
    }
    let cpu_cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(20);
    let node = NodeHwTelemetry {
        rank,
        role: if rank == 0 { "master".to_string() } else { "worker".to_string() },
        host,
        gpu_name,
        vram_used_bytes: vram_used,
        vram_total_bytes: vram_total,
        ram_used_bytes: ram_used,
        ram_total_bytes: ram_total,
        gpu_util_pct,
        temp_c,
        power_w,
        sclk_mhz,
        mclk_mhz,
        status: "online".to_string(),
        interconnect: rdma.to_string(),
        link_speed: rdma.to_string(),
    };
    (node, cpu_model, cpu_cores, ram_used, ram_total)
}

fn probe_remote_node(rank: usize, peer_host: &str, rdma: &str) -> NodeHwTelemetry {
    let cmd = "nvidia-smi --query-gpu=name,utilization.gpu,temperature.gpu,power.draw,clocks.current.graphics,clocks.current.memory --format=csv,noheader,nounits 2>/dev/null | head -n 1; echo '---MEM---'; grep -E '^(MemTotal|MemAvailable):' /proc/meminfo 2>/dev/null";
    let out = Command::new("ssh")
        .args([
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=2",
            "-o", "StrictHostKeyChecking=no",
            peer_host,
            cmd,
        ])
        .output();
    if let Ok(o) = out {
        if o.status.success() {
            let txt = String::from_utf8_lossy(&o.stdout);
            let mut parts = txt.split("---MEM---");
            let smi = parts.next().unwrap_or("").trim();
            let mem = parts.next().unwrap_or("");
            let (gpu_name, gpu_util_pct, temp_c, power_w, sclk_mhz, mclk_mhz) = parse_nvidia_smi_line(smi);
            let (ram_used, ram_total) = parse_meminfo_text(mem);
            return NodeHwTelemetry {
                rank,
                role: "worker".to_string(),
                host: peer_host.to_string(),
                gpu_name: if gpu_name.is_empty() { "NVIDIA GB10".to_string() } else { gpu_name },
                vram_used_bytes: ram_used,
                vram_total_bytes: ram_total,
                ram_used_bytes: ram_used,
                ram_total_bytes: ram_total,
                gpu_util_pct,
                temp_c,
                power_w,
                sclk_mhz,
                mclk_mhz,
                status: "online".to_string(),
                interconnect: rdma.to_string(),
                link_speed: rdma.to_string(),
            };
        }
    }
    NodeHwTelemetry {
        rank,
        role: "worker".to_string(),
        host: peer_host.to_string(),
        gpu_name: "NVIDIA GB10".to_string(),
        vram_used_bytes: 0,
        vram_total_bytes: 0,
        ram_used_bytes: 0,
        ram_total_bytes: 0,
        gpu_util_pct: 0.0,
        temp_c: None,
        power_w: None,
        sclk_mhz: None,
        mclk_mhz: None,
        status: "connected".to_string(),
        interconnect: rdma.to_string(),
        link_speed: rdma.to_string(),
    }
}

pub fn spawn_hw_poller(st: Arc<ServerState>) {
    std::thread::spawn(move || {
        let mut have_sample = false;
        let mut idle_since: Option<Instant> = None;
        let mut last_active_seen = Instant::now() - Duration::from_secs(30);
        let mut last_probe = Instant::now() - Duration::from_secs(120);
        let mut prev_reqs_ok = st.metrics.requests_completed.load(Ordering::Relaxed);
        let mut prev_gen_tot = st.metrics.generated_tokens.load(Ordering::Relaxed);
        let mut prev_prompt_tot = st.metrics.prompt_tokens.load(Ordering::Relaxed);
        let mut cached_nodes: Vec<NodeHwTelemetry> = Vec::new();
        loop {
            let now = Instant::now();
            let active = st.metrics.requests_active.load(Ordering::Relaxed).max(0) as u64;
            let queued = st.metrics.requests_queued.load(Ordering::Relaxed).max(0) as u64;
            let reqs_ok = st.metrics.requests_completed.load(Ordering::Relaxed);
            let gen_now = st.metrics.generated_tokens.load(Ordering::Relaxed);
            let prompt_now = st.metrics.prompt_tokens.load(Ordering::Relaxed);
            let had_activity = active > 0
                || queued > 0
                || reqs_ok != prev_reqs_ok
                || gen_now != prev_gen_tot
                || prompt_now != prev_prompt_tot;
            prev_reqs_ok = reqs_ok;
            prev_gen_tot = gen_now;
            prev_prompt_tot = prompt_now;
            if had_activity {
                last_active_seen = now;
                idle_since = None;
            } else if idle_since.is_none() {
                idle_since = Some(now);
            }
            let continuously_idle = idle_since
                .map(|t| t.elapsed() >= Duration::from_secs(2))
                .unwrap_or(false);
            let allow_probe = (!have_sample && active == 0 && queued == 0)
                || (continuously_idle
                    && last_active_seen.elapsed() >= Duration::from_secs(10)
                    && last_probe.elapsed() >= Duration::from_secs(15));
            if allow_probe {
                let rdma = detect_local_rdma();
                let local_host = st
                    .tp_addr
                    .as_deref()
                    .and_then(|a| a.split(':').next())
                    .unwrap_or("127.0.0.1")
                    .to_string();
                let (n0, cpu_model, cpu_cores, ram_used, ram_total) = probe_local_node(0, local_host, &rdma);
                let mut nodes = vec![n0];
                if st.world_size > 1 {
                    if let Some(ref peer) = st.peer_host {
                        let still_idle = st.metrics.requests_active.load(Ordering::Relaxed) <= 0
                            && st.metrics.requests_queued.load(Ordering::Relaxed) <= 0;
                        if still_idle {
                            nodes.push(probe_remote_node(1, peer, &rdma));
                        } else if let Some(prev_peer) = cached_nodes.get(1) {
                            nodes.push(prev_peer.clone());
                        }
                    }
                }
                if let Ok(mut g) = st.ui_state.hw_cache.write() {
                    g.cpu_model = cpu_model;
                    g.cpu_cores = cpu_cores;
                    g.ram_used_bytes = ram_used;
                    g.ram_total_bytes = ram_total;
                    g.rdma_summary = rdma;
                    g.nodes = nodes.clone();
                }
                cached_nodes = nodes;
                have_sample = true;
                last_probe = Instant::now();
            }
            let nodes = &cached_nodes;
            let gen_tot = st.metrics.generated_tokens.load(Ordering::Relaxed);
            let dec_us = st.metrics.decode_us_sum.load(Ordering::Relaxed);
            let prompt_tot = st.metrics.prompt_tokens.load(Ordering::Relaxed);
            let ttft_us = st.metrics.ttft_us_sum.load(Ordering::Relaxed);
            let dec_tps = if dec_us > 0 { gen_tot as f64 / (dec_us as f64 / 1e6) } else { 0.0 };
            let pp_tps = if ttft_us > 0 { prompt_tot as f64 / (ttft_us as f64 / 1e6) } else { 0.0 };
            let comb_used: u64 = nodes.iter().map(|n| n.vram_used_bytes).sum();
            let comb_tot: u64 = nodes.iter().map(|n| n.vram_total_bytes).sum();
            let gname0 = nodes.first().map(|n| n.gpu_name.as_str()).unwrap_or("NVIDIA GB10");
            let gsum = if nodes.len() > 1 {
                format!("{}x {} (TP={})", nodes.len(), gname0, st.world_size)
            } else {
                gname0.to_string()
            };
            let node_name = std::env::var("HOSTNAME").unwrap_or_else(|_| {
                if st.world_size > 1 {
                    format!("dgx-spark-tp{}", st.world_size)
                } else {
                    format!("dgx-spark-{}", st.api_port)
                }
            });
            st.fleet.update_local(rad_http::LocalNodeInfo {
                node_id: String::new(),
                name: node_name,
                host: String::new(),
                api_port: st.api_port,
                ui_port: st.ui_port,
                backend: "CUDA (Blackwell GB10)".to_string(),
                gpu_count: nodes.len().max(st.world_size),
                gpu_summary: gsum,
                vram_used_bytes: comb_used,
                vram_total_bytes: comb_tot,
                models: vec![st.model_name.clone()],
                active_reqs: active,
                decode_tps: dec_tps,
                prefill_tps: pp_tps,
                pqc_fingerprint: st.security.pqc_fingerprint(),
                open_endpoint: !st.security.require_api_key(),
                version: env!("CARGO_PKG_VERSION").to_string(),
                git_commit: st.updater.current_commit_short(),
                link_speed_mbps: 0,
                link_label: String::new(),
            });
            let gpu_pct = if active > 0 {
                99.0f32
            } else if !nodes.is_empty() {
                nodes.iter().map(|n| n.gpu_util_pct).sum::<f32>() / nodes.len() as f32
            } else {
                0.0
            };
            let pt = json!({
                "ts_unix": now_unix(),
                "decode_tps": if active > 0 { dec_tps } else { 0.0 },
                "prefill_tps": 0.0,
                "gpu_util_pct": gpu_pct,
                "active_slots": active,
            });
            if let Ok(mut h) = st.ui_state.history.lock() {
                if h.len() >= 180 {
                    h.pop_front();
                }
                h.push_back(pt);
            }
            std::thread::sleep(Duration::from_secs(4));
        }
    });
}

async fn ui_index() -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8")),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        ],
        UI_HTML,
    )
}

async fn ui_css() -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("text/css; charset=utf-8")),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        ],
        UI_CSS,
    )
}

async fn ui_js() -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("application/javascript; charset=utf-8")),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        ],
        UI_JS,
    )
}

async fn ui_viewer3d_js() -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("application/javascript; charset=utf-8")),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        ],
        UI_VIEWER3D_JS,
    )
}

async fn ui_bootstrap(State(st): State<Arc<ServerState>>) -> impl IntoResponse {
    Json(json!({
        "engine": "rad",
        "version": env!("CARGO_PKG_VERSION"),
        "api_port": st.api_port,
        "ui_port": st.ui_port,
        "auth_required": st.security.ui_auth_required(),
        "ui_password_set": st.security.has_ui_password(),
        "require_api_key": st.security.require_api_key(),
        "model_name": st.model_name,
        "llm_loaded": true,
        "image_model": Value::Null,
        "audio_model": Value::Null,
        "video_loaded": false,
        "mesh3d_loaded": false,
        "vision_enabled": st.vision_enabled,
        "spec_enabled": st.mtp_enabled,
        "spec_mode": if st.mtp_enabled { "dspark-mtp" } else { "none" },
        "kv_cache_mode": "f16",
        "max_ctx": st.max_ctx,
        "max_seqs": 8,
        "arch": {
            "arch_name": "DeepSeek-V4.1-Flash",
            "n_layer": st.n_layers,
            "n_expert": 384,
            "n_expert_used": 8,
            "n_mtp_layers": if st.mtp_enabled { 3 } else { 0 },
            "world_size": st.world_size
        }
    }))
}

fn build_snapshot(st: &ServerState) -> Value {
    let active = st.metrics.requests_active.load(Ordering::Relaxed).max(0) as u64;
    let queued = st.metrics.requests_queued.load(Ordering::Relaxed).max(0) as u64;
    let ok = st.metrics.requests_completed.load(Ordering::Relaxed);
    let prompt_tot = st.metrics.prompt_tokens.load(Ordering::Relaxed);
    let gen_tot = st.metrics.generated_tokens.load(Ordering::Relaxed);
    let spec_rounds = st.metrics.spec_rounds.load(Ordering::Relaxed);
    let spec_acc = st.metrics.spec_accepted.load(Ordering::Relaxed);
    let pc_hits = st.metrics.prefix_cache_hits.load(Ordering::Relaxed);
    let pc_saved = st.metrics.cached_prompt_tokens.load(Ordering::Relaxed);
    let dec_us = st.metrics.decode_us_sum.load(Ordering::Relaxed);
    let ttft_us = st.metrics.ttft_us_sum.load(Ordering::Relaxed);
    let ttft_cnt = st.metrics.ttft_count.load(Ordering::Relaxed);
    let kv_pos = st.metrics.kv_pos.load(Ordering::Relaxed);
    let gen_tps = if dec_us > 0 { gen_tot as f64 / (dec_us as f64 / 1e6) } else { 0.0 };
    let avg_ttft_ms = if ttft_cnt > 0 { (ttft_us as f64 / ttft_cnt as f64) / 1000.0 } else { 0.0 };
    let prefill_tps = if ttft_us > 0 { prompt_tot as f64 / (ttft_us as f64 / 1e6) } else { 0.0 };
    let spec_avg = if spec_rounds > 0 {
        (spec_acc + spec_rounds) as f64 / spec_rounds as f64
    } else {
        0.0
    };
    let hw = st.ui_state.hw_cache.read().map(|g| g.clone()).unwrap_or_default();
    let gpus: Vec<Value> = if !hw.nodes.is_empty() {
        hw.nodes
            .iter()
            .map(|n| {
                json!({
                    "id": n.rank,
                    "card": format!("rank{}@{}", n.rank, n.host),
                    "name": n.gpu_name,
                    "vendor": "NVIDIA",
                    "vram_used_bytes": n.vram_used_bytes,
                    "vram_total_bytes": n.vram_total_bytes,
                    "gpu_util_pct": n.gpu_util_pct,
                    "temp_c": n.temp_c,
                    "junction_temp_c": Value::Null,
                    "power_w": n.power_w,
                    "sclk_mhz": n.sclk_mhz,
                    "mclk_mhz": n.mclk_mhz,
                })
            })
            .collect()
    } else {
        let (free_b, tot_b) = rad_cuda::mem_info().unwrap_or((0, 0));
        vec![json!({
            "id": 0,
            "card": "cuda:0",
            "name": "NVIDIA GB10",
            "vendor": "NVIDIA",
            "vram_used_bytes": tot_b.saturating_sub(free_b),
            "vram_total_bytes": tot_b,
            "gpu_util_pct": if active > 0 { 95.0 } else { 0.0 },
            "temp_c": Value::Null,
            "junction_temp_c": Value::Null,
            "power_w": Value::Null,
            "sclk_mhz": Value::Null,
            "mclk_mhz": Value::Null,
        })]
    };
    let cluster = if st.world_size > 1 || hw.nodes.len() > 1 {
        let comb_vram_used: u64 = hw.nodes.iter().map(|n| n.vram_used_bytes).sum();
        let comb_vram_total: u64 = hw.nodes.iter().map(|n| n.vram_total_bytes).sum();
        let comb_ram_used: u64 = hw.nodes.iter().map(|n| n.ram_used_bytes).sum();
        let comb_ram_total: u64 = hw.nodes.iter().map(|n| n.ram_total_bytes).sum();
        let avg_util: f32 = if !hw.nodes.is_empty() {
            hw.nodes.iter().map(|n| n.gpu_util_pct).sum::<f32>() / hw.nodes.len() as f32
        } else {
            0.0
        };
        let comb_power: f32 = hw.nodes.iter().filter_map(|n| n.power_w).sum();
        let max_temp: Option<f32> = hw.nodes.iter().filter_map(|n| n.temp_c).reduce(f32::max);
        json!({
            "enabled": true,
            "world_size": st.world_size.max(hw.nodes.len()),
            "topology": format!("TP={} · {}x NVIDIA DGX Spark", st.world_size, st.world_size),
            "interconnect": if hw.rdma_summary.is_empty() { "Dual-Rail ConnectX-7 200GbE RoCE v2 RDMA".to_string() } else { hw.rdma_summary.clone() },
            "combined_vram_used_bytes": comb_vram_used,
            "combined_vram_total_bytes": comb_vram_total,
            "combined_ram_used_bytes": comb_ram_used,
            "combined_ram_total_bytes": comb_ram_total,
            "avg_gpu_util_pct": avg_util,
            "combined_power_w": if comb_power > 0.0 { json!(comb_power) } else { Value::Null },
            "max_temp_c": max_temp,
            "nodes": hw.nodes,
        })
    } else {
        json!({ "enabled": false, "nodes": [] })
    };
    let phase = if active > 0 { "generating" } else { "idle" };
    let uptime_secs = now_unix().saturating_sub(st.started_unix);
    let slot_ctx = if st.max_ctx >= 65536 { (st.max_ctx / 8).min(65536) } else { st.max_ctx };
    let slots: Vec<Value> = (0..8usize)
        .map(|i| {
            let busy = (i as u64) < active;
            json!({
                "id": i,
                "status": if busy { "generating" } else { "idle" },
                "endpoint": if busy { "chat" } else { "" },
                "prompt_tokens": 0,
                "cached_tokens": 0,
                "generated_tokens": 0,
                "max_tokens": 0,
                "ctx_used": if i == 0 { kv_pos } else { 0 },
                "ctx_limit": if i == 0 { st.max_ctx } else { slot_ctx },
                "live_decode_tps": if busy { gen_tps } else { 0.0 },
                "live_avg_tps": if busy { gen_tps } else { 0.0 },
                "last_prefill_tps": if i == 0 { prefill_tps } else { 0.0 },
                "last_decode_tps": if i == 0 { gen_tps } else { 0.0 },
                "spec_mode": if st.mtp_enabled { "dspark-mtp" } else { "none" },
                "spec_rounds": if i == 0 { spec_rounds } else { 0 },
                "spec_accepted": if i == 0 { spec_acc } else { 0 },
                "updated_ms": now_unix() * 1000,
            })
        })
        .collect();
    let settings = st.ui_state.settings.read().map(|g| g.clone()).unwrap_or_else(|_| Dsv41UiSettings::with_defaults(st.mtp_enabled));
    let logs: Vec<Value> = st.ui_state.logs.lock().map(|g| g.iter().cloned().collect()).unwrap_or_default();
    let history: Vec<Value> = st.ui_state.history.lock().map(|g| g.iter().cloned().collect()).unwrap_or_default();
    let dojo_jobs: Vec<BgJob> = st.ui_state.dojo_jobs.lock().map(|g| g.iter().cloned().collect()).unwrap_or_default();
    let train_jobs: Vec<BgJob> = st.ui_state.train_jobs.lock().map(|g| g.iter().cloned().collect()).unwrap_or_default();
    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "api_port": st.api_port,
        "ui_port": st.ui_port,
        "model": {
            "name": st.model_name,
            "path": st.model_path,
            "llm_loaded": true,
            "image_model": Value::Null,
            "audio_model": Value::Null,
            "video_model": Value::Null,
            "mesh3d_model": Value::Null,
            "spec_enabled": st.mtp_enabled,
            "spec_mode": if st.mtp_enabled { "dspark-mtp" } else { "none" },
            "vision_enabled": st.vision_enabled,
            "kv_cache_mode": "f16",
            "kv_block_size": 16,
            "prefill_chunk_size": 1024,
            "max_ctx": st.max_ctx,
            "max_seqs": 8,
            "parallel_mode": if st.world_size > 1 { format!("tp{}", st.world_size) } else { "single".to_string() },
            "gpu_count": st.world_size,
            "arch": {
                "arch_name": "DeepSeek-V4.1-Flash",
                "n_layer": st.n_layers,
                "n_embd": 5120,
                "n_expert": 384,
                "n_expert_used": 8,
                "n_mtp_layers": if st.mtp_enabled { 3 } else { 0 },
                "n_attn_layers": st.n_layers,
                "layer_kinds": vec![1u8; st.n_layers],
            }
        },
        "summary": {
            "phase": phase,
            "active_tools": [],
            "tool_wait_secs": 0,
            "live_decode_tps": if active > 0 { gen_tps } else { 0.0 },
            "live_avg_decode_tps": if active > 0 { gen_tps } else { 0.0 },
            "display_decode_tps": gen_tps,
            "live_tokens": 0,
            "live_prompt_tokens": 0,
            "live_spec_emit": spec_avg,
            "last_decode_tps": gen_tps,
            "last_prefill_tps": prefill_tps,
            "last_prompt_tokens": 0,
            "last_cached_tokens": 0,
            "last_prefill_ms": avg_ttft_ms,
            "best_decode_tps": gen_tps,
            "best_prefill_tps": prefill_tps,
            "session_avg_decode_tps": gen_tps,
            "session_avg_prefill_tps": prefill_tps,
            "prefix_cache_entries": if pc_hits > 0 { 1 } else { 0 },
            "prefix_cache_tokens_held": kv_pos,
            "llm_resident": true,
            "llm_loading": false,
            "image_resident": false,
            "image_loading": false,
            "audio_resident": false,
            "audio_loading": false,
            "video_resident": false,
            "video_loading": false,
            "mesh3d_resident": false,
            "mesh3d_loading": false,
            "started_unix": st.started_unix,
            "uptime_secs": uptime_secs,
            "idle_secs": 0,
            "unload_in_secs": Value::Null,
        },
        "mflashkv": { "enabled": false },
        "counters": {
            "requests_ok": ok,
            "requests_err": 0,
            "requests_active": active,
            "requests_queued": queued,
            "requests_prefilling": 0,
            "prompt_tokens_total": prompt_tot,
            "generated_tokens_total": gen_tot,
            "spec_rounds_total": spec_rounds,
            "spec_accepted_tokens_total": spec_acc,
            "spec_avg_emit": spec_avg,
            "prefix_cache_hits_total": pc_hits,
            "prefix_cache_tokens_saved_total": pc_saved,
            "kv_blocks_total": st.max_ctx / 16,
            "kv_blocks_used": kv_pos / 16,
            "kv_blocks_shared": 0
        },
        "slots": slots,
        "image": { "loaded": false, "status": "idle", "images_generated": 0 },
        "audio": { "loaded": false, "status": "idle", "clips_generated": 0 },
        "history": history,
        "requests": [],
        "logs": logs,
        "hardware": {
            "backend": "CUDA (Blackwell GB10)",
            "os_arch": format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
            "cpu_model": if hw.cpu_model.is_empty() { "NVIDIA Grace ARM64".to_string() } else { hw.cpu_model },
            "cpu_cores": if hw.cpu_cores > 0 { hw.cpu_cores } else { 20 },
            "cpu_util_pct": hw.cpu_util_pct,
            "ram_used_bytes": hw.ram_used_bytes,
            "ram_total_bytes": hw.ram_total_bytes,
            "gpus": gpus,
            "cluster": cluster,
        },
        "settings": settings,
        "security": st.security.snapshot_json(),
        "fleet": st.fleet.snapshot_json(),
        "update": st.updater.snapshot_json(),
        "hf": st.hf.snapshot_json(),
        "dojo_jobs": dojo_jobs,
        "train_jobs": train_jobs,
    })
}

async fn ui_snapshot(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    Json(build_snapshot(&st)).into_response()
}

async fn ui_events(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        loop {
            if tx.is_closed() {
                break;
            }
            let payload = build_snapshot(&st);
            let active = payload["counters"]["requests_active"].as_u64().unwrap_or(0);
            if tx
                .send(Ok(Event::default().event("telemetry").data(payload.to_string())))
                .is_err()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(if active > 0 { 250 } else { 1000 })).await;
        }
    });
    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn dir_size_quick(p: &Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(p) else {
        return 0;
    };
    let mut sum = 0u64;
    for ent in rd.flatten() {
        if let Ok(m) = ent.metadata() {
            if m.is_file() {
                sum = sum.saturating_add(m.len());
            }
        }
    }
    sum
}

fn scan_local_models(model_path: &str) -> Vec<Value> {
    let p = Path::new(model_path);
    let root = p.parent().unwrap_or(p);
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(root) else {
        return out;
    };
    for ent in rd.flatten() {
        let ep = ent.path();
        let name = ent.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        let active = ep.to_string_lossy() == model_path;
        if let Ok(meta) = ent.metadata() {
            if meta.is_file() && name.to_ascii_lowercase().ends_with(".gguf") {
                out.push(json!({
                    "name": name,
                    "path": ep.to_string_lossy(),
                    "size_bytes": meta.len(),
                    "kind": "gguf",
                    "modality": "llm",
                    "active": active
                }));
            } else if meta.is_dir() && ep.join("config.json").is_file() {
                out.push(json!({
                    "name": name,
                    "path": ep.to_string_lossy(),
                    "size_bytes": dir_size_quick(&ep),
                    "kind": "safetensors",
                    "modality": "llm",
                    "active": active
                }));
            }
        }
    }
    out
}

async fn ui_models(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let p = Path::new(&st.model_path);
    let models_dir = p.parent().map(|d| d.to_string_lossy().into_owned());
    let local = scan_local_models(&st.model_path);
    Json(json!({
        "models_dir": models_dir,
        "loaded": {
            "llm": {
                "name": st.model_name,
                "path": st.model_path,
                "arch": "DeepSeek-V4.1-Flash",
                "max_ctx": st.max_ctx,
                "kv_cache": "f16",
                "spec_mode": if st.mtp_enabled { "dspark-mtp" } else { "none" },
                "resident": true,
                "loading": false
            },
            "image": Value::Null,
            "audio": Value::Null,
            "video": Value::Null,
            "mesh3d": Value::Null
        },
        "local": local,
        "catalog": []
    }))
    .into_response()
}

async fn ui_settings_get(State(st): State<Arc<ServerState>>) -> impl IntoResponse {
    let cur = st
        .ui_state
        .settings
        .read()
        .map(|g| g.clone())
        .unwrap_or_else(|_| Dsv41UiSettings::with_defaults(st.mtp_enabled));
    Json(cur)
}

async fn ui_settings_post(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(mut next): Json<Dsv41UiSettings>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    next.default_temperature = next.default_temperature.clamp(0.0, 2.0);
    next.default_top_p = next.default_top_p.clamp(0.05, 1.0);
    next.default_top_k = next.default_top_k.min(2048);
    next.default_min_p = next.default_min_p.clamp(0.0, 1.0);
    next.default_repetition_penalty = next.default_repetition_penalty.clamp(1.0, 2.0);
    next.default_max_tokens = next.default_max_tokens.clamp(16, 131072);
    next.smart_unload_enabled = false;
    if let Ok(mut g) = st.ui_state.settings.write() {
        *g = next.clone();
    }
    st.ui_state.push_log(
        "info",
        "settings",
        format!(
            "Updated runtime defaults (temp={:.2}, top_p={:.2}, min_p={:.2}, rep={:.2})",
            next.default_temperature, next.default_top_p, next.default_min_p, next.default_repetition_penalty
        ),
    );
    Json(json!({"ok": true, "settings": next})).into_response()
}

async fn ui_settings_reset(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let def = Dsv41UiSettings::with_defaults(st.ui_state.default_mtp);
    if let Ok(mut g) = st.ui_state.settings.write() {
        *g = def.clone();
    }
    st.ui_state.push_log("info", "settings", "Restored runtime settings to defaults".to_string());
    Json(json!({"ok": true, "settings": def})).into_response()
}

async fn ui_diagnostics(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let body = serde_json::to_string_pretty(&build_snapshot(&st)).unwrap_or_else(|_| "{}".to_string());
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, HeaderValue::from_static("application/json; charset=utf-8")),
            (
                header::CONTENT_DISPOSITION,
                HeaderValue::from_static("attachment; filename=\"rad-spark-diagnostics.json\""),
            ),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        ],
        body,
    )
        .into_response()
}

async fn ui_cache_clear(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    st.ui_state.push_log("info", "cache", "Prefix KV cache slots refresh signaled".to_string());
    Json(json!({"ok": true})).into_response()
}

async fn ui_stats_reset(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    st.metrics.reset();
    st.ui_state.push_log("info", "metrics", "Session metrics reset".to_string());
    Json(json!({ "ok": true })).into_response()
}

fn find_rad_cli() -> PathBuf {
    if let Ok(p) = std::env::var("RAD_CLI_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    for cand in [
        "/home/carsen/RAD/target/release/rad",
        "/usr/local/bin/rad",
    ] {
        let pb = PathBuf::from(cand);
        if pb.is_file() {
            return pb;
        }
    }
    PathBuf::from("rad")
}

#[derive(Deserialize)]
struct DojoInspectReq {
    path: String,
}

async fn ui_dojo_inspect(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<DojoInspectReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let path_s = req.path.trim().to_string();
    if path_s.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": "missing path"}))).into_response();
    }
    let res = tokio::task::spawn_blocking(move || -> anyhow::Result<Value> {
        let p = Path::new(&path_s);
        let mut idx = crate::safetensors::SafetensorsIndex::open(p)?;
        let names = idx.tensor_names();
        let mut total_bytes = 0u64;
        let mut exl3_matrices = 0usize;
        let mut categories: BTreeMap<String, (usize, u64)> = BTreeMap::new();
        let mut dtype_hist: BTreeMap<String, usize> = BTreeMap::new();
        let mut codebooks: BTreeMap<String, usize> = BTreeMap::new();
        let mut bpw_hist: BTreeMap<String, usize> = BTreeMap::new();
        for name in &names {
            if let Some(meta) = idx.get_meta(name) {
                let sz = (meta.data_offsets[1] - meta.data_offsets[0]) as u64;
                total_bytes += sz;
                *dtype_hist.entry(meta.dtype.clone()).or_insert(0) += 1;
                let cat = if name.contains("engram") {
                    "engram"
                } else if name.starts_with("vision.") {
                    "vision"
                } else if name.contains(".experts.") {
                    "moe_routed"
                } else if name.contains(".shared_experts.") {
                    "moe_shared"
                } else if name.contains("head") || name.contains("lm_head") {
                    "lm_head"
                } else if name.contains("embed") {
                    "embed"
                } else {
                    "dense_attn_norm"
                };
                let e = categories.entry(cat.to_string()).or_insert((0, 0));
                e.0 += 1;
                e.1 += sz;
                if let Some(prefix) = name.strip_suffix(".trellis") {
                    if meta.shape.len() == 3 {
                        exl3_matrices += 1;
                        let bpw = (meta.shape[2] as f64) / 16.0;
                        *bpw_hist.entry(format!("{bpw:.2}bpw")).or_insert(0) += 1;
                        let cb = if idx.contains(&format!("{prefix}.mul1")) {
                            "mul1"
                        } else if idx.contains(&format!("{prefix}.mcg")) {
                            "mcg"
                        } else {
                            "3inst"
                        };
                        *codebooks.entry(cb.to_string()).or_insert(0) += 1;
                    }
                }
            }
        }
        let arch = std::fs::read_to_string(p.join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .and_then(|v| v["model_type"].as_str().map(|s| s.to_string()))
            .unwrap_or_else(|| "deepseek_v41_flash".to_string());
        Ok(json!({
            "container": "Safetensors",
            "architecture": arch,
            "total_tensors": names.len(),
            "total_bytes": total_bytes,
            "dtype_hist": dtype_hist,
            "categories": categories,
            "exl3_matrices": exl3_matrices,
            "codebooks": codebooks,
            "bpw_hist": bpw_hist,
        }))
    })
    .await;
    match res {
        Ok(Ok(rep)) => Json(json!({"ok": true, "report": rep})).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

#[derive(Deserialize)]
struct DojoConvertReq {
    input: String,
    output: String,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    codebook: Option<String>,
    #[serde(default)]
    bits: Option<f32>,
    #[serde(default)]
    expert_bits: Option<f32>,
    #[serde(default)]
    dense_bits: Option<f32>,
    #[serde(default)]
    head_bits: Option<f32>,
    #[serde(default)]
    beam: Option<usize>,
    #[serde(default)]
    adaptive_eb: Option<bool>,
    #[serde(default)]
    overlay_path: Option<String>,
    #[serde(default)]
    only_overlay: Option<bool>,
    #[serde(default)]
    threads: Option<usize>,
}

async fn ui_dojo_convert(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<DojoConvertReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let fmt = req.format.clone().unwrap_or_else(|| "exl3".to_string());
    let cb = req.codebook.clone().unwrap_or_else(|| "mul1".to_string());
    let n = st.ui_state.job_seq.fetch_add(1, Ordering::Relaxed);
    let job_id = format!("dojo-{n:04}");
    let job = BgJob {
        id: job_id.clone(),
        kind: "convert".to_string(),
        status: "running".to_string(),
        input: req.input.clone(),
        output: req.output.clone(),
        format: fmt.clone(),
        codebook: cb.clone(),
        model: String::new(),
        dataset: String::new(),
        rank: 0,
        alpha: 0.0,
        epochs: 0,
        lr: 0.0,
        started_unix: now_unix(),
        elapsed_secs: 0.0,
        result: None,
        error: None,
    };
    if let Ok(mut g) = st.ui_state.dojo_jobs.lock() {
        g.push_front(job.clone());
    }
    let st_bg = st.clone();
    tokio::task::spawn_blocking(move || {
        let t0 = Instant::now();
        let rad_bin = find_rad_cli();
        let mut cmd = Command::new(&rad_bin);
        cmd.args(["weightdojo", "convert", &req.input, "-o", &req.output, "-f", &fmt]);
        if fmt == "exl3" {
            cmd.args(["--codebook", &cb]);
            if let Some(b) = req.bits {
                cmd.args(["--bits", &format!("{b}")]);
            }
            if let Some(b) = req.expert_bits {
                cmd.args(["--expert-bits", &format!("{b}")]);
            }
            if let Some(b) = req.dense_bits {
                cmd.args(["--dense-bits", &format!("{b}")]);
            }
            if let Some(b) = req.head_bits {
                cmd.args(["--head-bits", &format!("{b}")]);
            }
            if let Some(bm) = req.beam {
                cmd.args(["--beam", &format!("{bm}")]);
            }
            if req.adaptive_eb.unwrap_or(false) {
                cmd.arg("--adaptive-eb");
            }
        }
        if let Some(ref ov) = req.overlay_path {
            if !ov.trim().is_empty() {
                cmd.args(["--overlay", ov.trim()]);
            }
        }
        if req.only_overlay.unwrap_or(false) {
            cmd.arg("--only-overlay");
        }
        if let Some(th) = req.threads {
            cmd.args(["--threads", &format!("{th}")]);
        }
        let out = cmd.output();
        let elapsed = t0.elapsed().as_secs_f64();
        let (res_v, err_v) = match out {
            Ok(o) if o.status.success() => (
                Some(json!({"stdout": String::from_utf8_lossy(&o.stdout).trim().to_string()})),
                None,
            ),
            Ok(o) => (
                None,
                Some(format!(
                    "{} {}",
                    String::from_utf8_lossy(&o.stderr).trim(),
                    String::from_utf8_lossy(&o.stdout).trim()
                )),
            ),
            Err(e) => (None, Some(format!("failed to spawn {}: {e}", rad_bin.display()))),
        };
        if let Ok(mut g) = st_bg.ui_state.dojo_jobs.lock() {
            if let Some(j) = g.iter_mut().find(|j| j.id == job_id) {
                j.status = if err_v.is_some() { "error".to_string() } else { "done".to_string() };
                j.elapsed_secs = elapsed;
                j.result = res_v;
                j.error = err_v;
            }
        }
    });
    Json(json!({"ok": true, "job": job})).into_response()
}

#[derive(Deserialize)]
struct DojoVerifyReq {
    ref_path: String,
    quant_path: String,
    #[serde(default)]
    max_tensors: Option<usize>,
}

async fn ui_dojo_verify(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<DojoVerifyReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let n = st.ui_state.job_seq.fetch_add(1, Ordering::Relaxed);
    let job_id = format!("dojo-{n:04}");
    let job = BgJob {
        id: job_id.clone(),
        kind: "verify".to_string(),
        status: "running".to_string(),
        input: req.ref_path.clone(),
        output: req.quant_path.clone(),
        format: "verify".to_string(),
        codebook: "-".to_string(),
        model: String::new(),
        dataset: String::new(),
        rank: 0,
        alpha: 0.0,
        epochs: 0,
        lr: 0.0,
        started_unix: now_unix(),
        elapsed_secs: 0.0,
        result: None,
        error: None,
    };
    if let Ok(mut g) = st.ui_state.dojo_jobs.lock() {
        g.push_front(job.clone());
    }
    let st_bg = st.clone();
    tokio::task::spawn_blocking(move || {
        let t0 = Instant::now();
        let rad_bin = find_rad_cli();
        let mut cmd = Command::new(&rad_bin);
        cmd.args(["weightdojo", "verify", &req.ref_path, &req.quant_path]);
        if let Some(mt) = req.max_tensors {
            cmd.args(["--max-tensors", &format!("{mt}")]);
        }
        let out = cmd.output();
        let elapsed = t0.elapsed().as_secs_f64();
        let (res_v, err_v) = match out {
            Ok(o) if o.status.success() => (
                Some(json!({"stdout": String::from_utf8_lossy(&o.stdout).trim().to_string()})),
                None,
            ),
            Ok(o) => (None, Some(String::from_utf8_lossy(&o.stderr).trim().to_string())),
            Err(e) => (None, Some(format!("failed to spawn {}: {e}", rad_bin.display()))),
        };
        if let Ok(mut g) = st_bg.ui_state.dojo_jobs.lock() {
            if let Some(j) = g.iter_mut().find(|j| j.id == job_id) {
                j.status = if err_v.is_some() { "error".to_string() } else { "done".to_string() };
                j.elapsed_secs = elapsed;
                j.result = res_v;
                j.error = err_v;
            }
        }
    });
    Json(json!({"ok": true, "job": job})).into_response()
}

async fn ui_dojo_jobs(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let jobs: Vec<BgJob> = st.ui_state.dojo_jobs.lock().map(|g| g.iter().cloned().collect()).unwrap_or_default();
    Json(json!({"jobs": jobs})).into_response()
}

async fn ui_train_jobs(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let jobs: Vec<BgJob> = st.ui_state.train_jobs.lock().map(|g| g.iter().cloned().collect()).unwrap_or_default();
    Json(json!({"jobs": jobs, "loras": []})).into_response()
}

#[derive(Deserialize)]
struct TrainCliReq {
    model: String,
    #[serde(default)]
    tokenizer: Option<String>,
    #[serde(default)]
    dataset_path: Option<String>,
    #[serde(default)]
    inline_jsonl: Option<String>,
    output: String,
    #[serde(default)]
    rank: Option<usize>,
    #[serde(default)]
    alpha: Option<f32>,
    #[serde(default)]
    epochs: Option<usize>,
    #[serde(default)]
    lr: Option<f32>,
    #[serde(default)]
    max_seq_len: Option<usize>,
    #[serde(default)]
    ctx: Option<usize>,
}

async fn ui_train_lora(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<TrainCliReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let n = st.ui_state.job_seq.fetch_add(1, Ordering::Relaxed);
    let job_id = format!("train-{n:04}");
    let ds_file = if let Some(ref dp) = req.dataset_path {
        dp.trim().to_string()
    } else if let Some(ref inline) = req.inline_jsonl {
        let tmp = format!("/tmp/rad_train_{job_id}.jsonl");
        let _ = std::fs::write(&tmp, inline);
        tmp
    } else {
        return (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": "dataset_path or inline_jsonl required"}))).into_response();
    };
    let job = BgJob {
        id: job_id.clone(),
        kind: "lora".to_string(),
        status: "running".to_string(),
        input: req.model.clone(),
        output: req.output.clone(),
        format: "radlora".to_string(),
        codebook: "-".to_string(),
        model: req.model.clone(),
        dataset: ds_file.clone(),
        rank: req.rank.unwrap_or(16),
        alpha: req.alpha.unwrap_or(32.0),
        epochs: req.epochs.unwrap_or(12),
        lr: req.lr.unwrap_or(0.0025),
        started_unix: now_unix(),
        elapsed_secs: 0.0,
        result: None,
        error: None,
    };
    if let Ok(mut g) = st.ui_state.train_jobs.lock() {
        g.push_front(job.clone());
    }
    let st_bg = st.clone();
    tokio::task::spawn_blocking(move || {
        let t0 = Instant::now();
        let rad_bin = find_rad_cli();
        let mut cmd = Command::new(&rad_bin);
        cmd.args([
            "train",
            "--model", &req.model,
            "--dataset", &ds_file,
            "--out", &req.output,
            "--rank", &format!("{}", req.rank.unwrap_or(16)),
            "--alpha", &format!("{}", req.alpha.unwrap_or(32.0)),
            "--epochs", &format!("{}", req.epochs.unwrap_or(12)),
            "--lr", &format!("{}", req.lr.unwrap_or(0.0025)),
            "--max-seq-len", &format!("{}", req.max_seq_len.unwrap_or(512)),
            "--ctx", &format!("{}", req.ctx.unwrap_or(4096)),
        ]);
        if let Some(ref tok) = req.tokenizer {
            if !tok.trim().is_empty() {
                cmd.args(["--tokenizer", tok.trim()]);
            }
        }
        let out = cmd.output();
        let elapsed = t0.elapsed().as_secs_f64();
        let (res_v, err_v) = match out {
            Ok(o) if o.status.success() => (
                Some(json!({"stdout": String::from_utf8_lossy(&o.stdout).trim().to_string()})),
                None,
            ),
            Ok(o) => (None, Some(String::from_utf8_lossy(&o.stderr).trim().to_string())),
            Err(e) => (None, Some(format!("failed to spawn {}: {e}", rad_bin.display()))),
        };
        if let Ok(mut g) = st_bg.ui_state.train_jobs.lock() {
            if let Some(j) = g.iter_mut().find(|j| j.id == job_id) {
                j.status = if err_v.is_some() { "error".to_string() } else { "done".to_string() };
                j.elapsed_secs = elapsed;
                j.result = res_v;
                j.error = err_v;
            }
        }
    });
    Json(json!({"ok": true, "job": job})).into_response()
}

#[derive(Deserialize)]
struct DistillCliReq {
    endpoint: String,
    model: String,
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    inline_prompts: Option<String>,
    output: String,
    #[serde(default)]
    concurrency: Option<usize>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    limit: Option<usize>,
}

async fn ui_train_distill(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<DistillCliReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let n = st.ui_state.job_seq.fetch_add(1, Ordering::Relaxed);
    let job_id = format!("train-{n:04}");
    let prompts_file = req.inline_prompts.as_ref().and_then(|s| {
        let t = s.trim();
        if t.is_empty() {
            None
        } else {
            let p = format!("/tmp/rad_distill_{job_id}.txt");
            let _ = std::fs::write(&p, t);
            Some(p)
        }
    });
    let job = BgJob {
        id: job_id.clone(),
        kind: "distill".to_string(),
        status: "running".to_string(),
        input: req.endpoint.clone(),
        output: req.output.clone(),
        format: "jsonl".to_string(),
        codebook: "-".to_string(),
        model: req.model.clone(),
        dataset: req.endpoint.clone(),
        rank: 0,
        alpha: 0.0,
        epochs: 0,
        lr: 0.0,
        started_unix: now_unix(),
        elapsed_secs: 0.0,
        result: None,
        error: None,
    };
    if let Ok(mut g) = st.ui_state.train_jobs.lock() {
        g.push_front(job.clone());
    }
    let st_bg = st.clone();
    tokio::task::spawn_blocking(move || {
        let t0 = Instant::now();
        let rad_bin = find_rad_cli();
        let mut cmd = Command::new(&rad_bin);
        cmd.args([
            "distill",
            "--endpoint", &req.endpoint,
            "--teacher-model", &req.model,
            "--out", &req.output,
            "--concurrency", &format!("{}", req.concurrency.unwrap_or(4)),
            "--max-tokens", &format!("{}", req.max_tokens.unwrap_or(512)),
            "--temperature", &format!("{}", req.temperature.unwrap_or(0.0)),
        ]);
        if let Some(lim) = req.limit {
            if lim > 0 {
                cmd.args(["--limit", &format!("{lim}")]);
            }
        }
        if let Some(ref ak) = req.api_key {
            if !ak.trim().is_empty() {
                cmd.args(["--api-key", ak.trim()]);
            }
        }
        if let Some(ref pf) = prompts_file {
            cmd.args(["--prompts", pf]);
        }
        let out = cmd.output();
        let elapsed = t0.elapsed().as_secs_f64();
        let (res_v, err_v) = match out {
            Ok(o) if o.status.success() => (
                Some(json!({"stdout": String::from_utf8_lossy(&o.stdout).trim().to_string()})),
                None,
            ),
            Ok(o) => (None, Some(String::from_utf8_lossy(&o.stderr).trim().to_string())),
            Err(e) => (None, Some(format!("failed to spawn {}: {e}", rad_bin.display()))),
        };
        if let Ok(mut g) = st_bg.ui_state.train_jobs.lock() {
            if let Some(j) = g.iter_mut().find(|j| j.id == job_id) {
                j.status = if err_v.is_some() { "error".to_string() } else { "done".to_string() };
                j.elapsed_secs = elapsed;
                j.result = res_v;
                j.error = err_v;
            }
        }
    });
    Json(json!({"ok": true, "job": job})).into_response()
}

#[derive(Deserialize)]
struct AuthLoginReq {
    secret: String,
}

#[derive(Deserialize)]
struct SecurityPolicyReq {
    require_api_key: bool,
}

#[derive(Deserialize)]
struct CreateApiKeyReq {
    #[serde(default)]
    label: String,
    #[serde(default)]
    custom_key: Option<String>,
}

#[derive(Deserialize)]
struct ToggleApiKeyReq {
    id: String,
    enabled: bool,
}

#[derive(Deserialize)]
struct RevokeApiKeyReq {
    id: String,
}

#[derive(Deserialize)]
struct SetPasswordReq {
    #[serde(default)]
    current_password: Option<String>,
    new_password: String,
}

#[derive(Deserialize)]
struct ClearPasswordReq {
    #[serde(default)]
    current_password: String,
}

async fn ui_auth_login(
    State(st): State<Arc<ServerState>>,
    Json(req): Json<AuthLoginReq>,
) -> Response {
    match st.security.login(&req.secret) {
        Ok(tok) => {
            let mut resp = Json(json!({
                "ok": true,
                "token": tok,
                "security": st.security.snapshot_json(),
            }))
            .into_response();
            if let Ok(c) = HeaderValue::from_str(&format!(
                "rad_session={tok}; Path=/; HttpOnly; SameSite=Lax; Max-Age=86400"
            )) {
                resp.headers_mut().insert(header::SET_COOKIE, c);
            }
            st.ui_state.push_log("info", "security", "Web UI session unlocked".to_string());
            resp
        }
        Err(msg) => (StatusCode::UNAUTHORIZED, Json(json!({"ok": false, "error": msg}))).into_response(),
    }
}

async fn ui_auth_logout(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
) -> Response {
    st.security.logout(&headers);
    let mut resp = Json(json!({"ok": true})).into_response();
    if let Ok(c) = HeaderValue::from_str("rad_session=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0") {
        resp.headers_mut().insert(header::SET_COOKIE, c);
    }
    st.ui_state.push_log("info", "security", "Web UI session signed out".to_string());
    resp
}

async fn ui_security_get(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    Json(st.security.snapshot_json()).into_response()
}

async fn ui_security_policy(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<SecurityPolicyReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let val = st.security.set_require_api_key(req.require_api_key);
    st.ui_state.push_log(
        "info",
        "security",
        if val {
            "API endpoint authentication enabled (API key required)".to_string()
        } else {
            "API endpoint set to open local-net mode (no key required)".to_string()
        },
    );
    Json(json!({"ok": true, "security": st.security.snapshot_json()})).into_response()
}

async fn ui_security_create_key(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<CreateApiKeyReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.security.create_key(&req.label, req.custom_key.as_deref()) {
        Ok(created) => {
            st.ui_state.push_log("info", "security", format!("Created API key '{}' ({})", created.label, created.masked));
            Json(json!({"ok": true, "key": created, "security": st.security.snapshot_json()})).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_security_toggle_key(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<ToggleApiKeyReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.security.toggle_key(&req.id, req.enabled) {
        Ok(()) => {
            st.ui_state.push_log("info", "security", format!("API key {} {}", req.id, if req.enabled { "enabled" } else { "disabled" }));
            Json(json!({"ok": true, "security": st.security.snapshot_json()})).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_security_revoke_key(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<RevokeApiKeyReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.security.revoke_key(&req.id) {
        Ok(()) => {
            st.ui_state.push_log("warn", "security", format!("Revoked API key {}", req.id));
            Json(json!({"ok": true, "security": st.security.snapshot_json()})).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_security_set_password(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<SetPasswordReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.security.set_ui_password(req.current_password.as_deref(), &req.new_password) {
        Ok(tok) => {
            let mut resp = Json(json!({
                "ok": true,
                "token": tok,
                "security": st.security.snapshot_json(),
            }))
            .into_response();
            if let Ok(c) = HeaderValue::from_str(&format!(
                "rad_session={tok}; Path=/; HttpOnly; SameSite=Lax; Max-Age=86400"
            )) {
                resp.headers_mut().insert(header::SET_COOKIE, c);
            }
            st.ui_state.push_log("info", "security", "Web UI password protection enabled/updated".to_string());
            resp
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_security_clear_password(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<ClearPasswordReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.security.clear_ui_password(&req.current_password) {
        Ok(()) => {
            let mut resp = Json(json!({
                "ok": true,
                "security": st.security.snapshot_json(),
            }))
            .into_response();
            if let Ok(c) = HeaderValue::from_str("rad_session=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0") {
                resp.headers_mut().insert(header::SET_COOKIE, c);
            }
            st.ui_state.push_log("warn", "security", "Web UI password protection removed".to_string());
            resp
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

#[derive(Deserialize)]
struct PqcHandshakeReq {
    ciphertext_hex: String,
    #[serde(default)]
    client_nonce: String,
}

#[derive(Deserialize)]
struct FleetConfigReq {
    #[serde(default)]
    discovery_enabled: Option<bool>,
    #[serde(default)]
    routing_enabled: Option<bool>,
    #[serde(default)]
    require_fleet_secret: Option<bool>,
    #[serde(default)]
    allow_private_lan_only: Option<bool>,
    #[serde(default)]
    routing_strategy: Option<String>,
    #[serde(default)]
    fleet_secret: Option<String>,
    #[serde(default)]
    generate_secret: bool,
}

#[derive(Deserialize)]
struct FleetAddPeerReq {
    #[serde(default)]
    name: String,
    api_url: String,
    #[serde(default)]
    ui_url: Option<String>,
    #[serde(default)]
    api_key: Option<String>,
}

#[derive(Deserialize)]
struct FleetRemovePeerReq {
    id: String,
}

async fn ui_security_pqc_info(State(st): State<Arc<ServerState>>) -> Response {
    Json(st.security.pqc_info_json()).into_response()
}

async fn ui_security_pqc_handshake(
    State(st): State<Arc<ServerState>>,
    Json(req): Json<PqcHandshakeReq>,
) -> Response {
    match st.security.pqc_decapsulate(&req.ciphertext_hex, &req.client_nonce) {
        Ok(val) => Json(val).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_security_pqc_selftest(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.security.pqc_self_test() {
        Ok(val) => {
            st.ui_state.push_log("info", "security", format!("ML-KEM-1024 post-quantum self-test verified ({})", st.security.pqc_fingerprint()));
            Json(val).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_fleet_get(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    Json(st.fleet.snapshot_json()).into_response()
}

async fn ui_fleet_config(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<FleetConfigReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let snap = st.fleet.update_config_full(
        req.discovery_enabled,
        req.routing_enabled,
        req.require_fleet_secret,
        req.allow_private_lan_only,
        req.routing_strategy,
        req.fleet_secret,
        req.generate_secret,
    );
    st.ui_state.push_log("info", "fleet", "Updated LAN Fleet discovery & routing policy".to_string());
    Json(json!({"ok": true, "fleet": snap})).into_response()
}

async fn ui_fleet_add_peer(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<FleetAddPeerReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let fleet = st.fleet.clone();
    let res = tokio::task::spawn_blocking(move || {
        fleet.add_manual_peer(req.name, req.api_url, req.ui_url, req.api_key)
    })
    .await;
    match res {
        Ok(Ok(snap)) => {
            st.ui_state.push_log("info", "fleet", "Added manual LAN Fleet peer".to_string());
            Json(json!({"ok": true, "fleet": snap})).into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

async fn ui_fleet_remove_peer(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<FleetRemovePeerReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.fleet.remove_peer(&req.id) {
        Ok(snap) => {
            st.ui_state.push_log("warn", "fleet", format!("Removed LAN Fleet peer {}", req.id));
            Json(json!({"ok": true, "fleet": snap})).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_fleet_probe(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let fleet = st.fleet.clone();
    let _ = tokio::task::spawn_blocking(move || fleet.probe_all_peers()).await;
    Json(json!({"ok": true, "fleet": st.fleet.snapshot_json()})).into_response()
}

#[derive(Deserialize)]
struct UpdateApplyReq {
    #[serde(default)]
    auto_restart: bool,
    #[serde(default)]
    force_reset: bool,
}

#[derive(Deserialize)]
struct FleetPeerUpdateReq {
    id: String,
    #[serde(default = "default_true")]
    auto_restart: bool,
    #[serde(default)]
    force_reset: bool,
}

async fn ui_update_status(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    Json(json!({"ok": true, "update": st.updater.snapshot_json()})).into_response()
}

async fn ui_update_check(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let updater = st.updater.clone();
    let res = tokio::task::spawn_blocking(move || updater.check_github()).await;
    match res {
        Ok(snap) => {
            st.ui_state.push_log("info", "update", "Checked GitHub metaspartan/RAD for updates".to_string());
            Json(json!({"ok": true, "update": snap})).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

async fn ui_update_apply(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<UpdateApplyReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.updater.start_update(req.auto_restart, req.force_reset) {
        Ok(snap) => {
            st.ui_state.push_log("info", "update", "Started GitHub pull & release rebuild job".to_string());
            Json(json!({"ok": true, "update": snap})).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_update_restart(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    st.ui_state.push_log("warn", "update", "Restarting RAD server to apply updated binary".to_string());
    match st.updater.trigger_restart() {
        Ok(val) => Json(val).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_fleet_peer_update(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<FleetPeerUpdateReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let fleet = st.fleet.clone();
    let id = req.id.clone();
    let res = tokio::task::spawn_blocking(move || {
        fleet.trigger_peer_update(&id, req.auto_restart, req.force_reset)
    })
    .await;
    match res {
        Ok(Ok(v)) => {
            st.ui_state.push_log("info", "fleet", format!("Triggered remote update on peer {}", req.id));
            Json(v).into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

#[derive(Deserialize)]
struct FleetPeerPolicyReq {
    id: String,
    #[serde(default)]
    routing_enabled: Option<bool>,
    #[serde(default)]
    priority: Option<u8>,
    #[serde(default)]
    tags: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Deserialize)]
struct FleetLinkTestReq {
    id: String,
    #[serde(default = "default_link_mb")]
    mb: u32,
}

fn default_link_mb() -> u32 {
    4
}

#[derive(Deserialize)]
struct FleetLinkPayloadQuery {
    #[serde(default = "default_link_mb")]
    mb: u32,
}

#[derive(Deserialize)]
struct FleetRemoteConfigReq {
    id: String,
    #[serde(default)]
    discovery_enabled: Option<bool>,
    #[serde(default)]
    routing_enabled: Option<bool>,
    #[serde(default)]
    require_api_key: Option<bool>,
    #[serde(default)]
    idle_unload_secs: Option<u64>,
}

#[derive(Deserialize)]
struct FleetRemoteActionReq {
    id: String,
    action: String,
}

#[derive(Deserialize)]
struct FleetUpdateAllReq {
    #[serde(default = "default_true")]
    auto_restart: bool,
    #[serde(default)]
    force_reset: bool,
}

#[derive(Deserialize)]
struct HfSearchQuery {
    #[serde(default)]
    q: String,
    #[serde(default)]
    filter: String,
    #[serde(default = "default_hf_limit")]
    limit: usize,
    #[serde(default)]
    api_key: Option<String>,
}

fn default_hf_limit() -> usize {
    15
}

#[derive(Deserialize)]
struct HfFilesQuery {
    repo: String,
    #[serde(default)]
    rev: Option<String>,
    #[serde(default)]
    api_key: Option<String>,
}

#[derive(Deserialize)]
struct HfDownloadReq {
    repo_id: String,
    #[serde(default)]
    files: Vec<String>,
    #[serde(default)]
    dest_subdir: Option<String>,
    #[serde(default)]
    revision: Option<String>,
}

#[derive(Deserialize)]
struct HfCancelReq {
    job_id: String,
}

#[derive(Deserialize)]
struct HfTokenReq {
    #[serde(default)]
    token: Option<String>,
}

async fn ui_fleet_peer_policy(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<FleetPeerPolicyReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.fleet.update_peer_policy(&req.id, req.routing_enabled, req.priority, req.tags, req.name) {
        Ok(snap) => {
            st.ui_state.push_log("info", "fleet", format!("Updated routing policy for peer {}", req.id));
            Json(json!({"ok": true, "fleet": snap})).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_fleet_linkpayload(Query(q): Query<FleetLinkPayloadQuery>) -> Response {
    let mb = q.mb.clamp(1, 16) as usize;
    let buf = vec![0x5Au8; mb * 1024 * 1024];
    (
        StatusCode::OK,
        [(axum::http::header::CONTENT_TYPE, "application/octet-stream")],
        buf,
    )
        .into_response()
}

async fn ui_fleet_peer_linktest(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<FleetLinkTestReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let fleet = st.fleet.clone();
    let res = tokio::task::spawn_blocking(move || fleet.measure_peer_link_speed(&req.id, req.mb)).await;
    match res {
        Ok(Ok(v)) => {
            st.ui_state.push_log("info", "fleet", format!("Measured link speed to {}: {:.1} Mbps", v["peer_name"].as_str().unwrap_or("peer"), v["measured_mbps"].as_f64().unwrap_or(0.0)));
            Json(v).into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

async fn ui_fleet_peer_remote_config(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<FleetRemoteConfigReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let fleet = st.fleet.clone();
    let res = tokio::task::spawn_blocking(move || {
        fleet.remote_update_peer_config(
            &req.id,
            req.discovery_enabled,
            req.routing_enabled,
            req.require_api_key,
            req.idle_unload_secs,
        )
    })
    .await;
    match res {
        Ok(Ok(v)) => {
            st.ui_state.push_log("info", "fleet", format!("Applied remote settings to peer {}", v["peer"].as_str().unwrap_or("peer")));
            Json(v).into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

async fn ui_fleet_peer_remote_action(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<FleetRemoteActionReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let fleet = st.fleet.clone();
    let act = req.action.clone();
    let res = tokio::task::spawn_blocking(move || fleet.remote_peer_action(&req.id, &act)).await;
    match res {
        Ok(Ok(v)) => {
            st.ui_state.push_log("info", "fleet", format!("Executed remote action {} on {}", req.action, v["peer"].as_str().unwrap_or("peer")));
            Json(v).into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

async fn ui_fleet_update_all(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<FleetUpdateAllReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let fleet = st.fleet.clone();
    let res = tokio::task::spawn_blocking(move || fleet.update_all_online_peers(req.auto_restart, req.force_reset)).await;
    match res {
        Ok(v) => {
            st.ui_state.push_log("info", "fleet", format!("Triggered fleet-wide update on {} peers", v["triggered"].as_u64().unwrap_or(0)));
            Json(v).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

async fn ui_hf_status(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    Json(json!({"ok": true, "hf": st.hf.snapshot_json()})).into_response()
}

async fn ui_hf_search(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<HfSearchQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let hf = st.hf.clone();
    let res = tokio::task::spawn_blocking(move || hf.search_models(&q.q, &q.filter, q.limit)).await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

async fn ui_hf_files(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<HfFilesQuery>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let hf = st.hf.clone();
    let res = tokio::task::spawn_blocking(move || hf.list_repo_files(&q.repo, q.rev.as_deref())).await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

async fn ui_hf_download(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<HfDownloadReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    let hf = st.hf.clone();
    let repo_log = req.repo_id.clone();
    let res = tokio::task::spawn_blocking(move || {
        hf.start_download(&req.repo_id, req.files, req.dest_subdir, req.revision)
    })
    .await;
    match res {
        Ok(Ok(v)) => {
            st.ui_state.push_log("info", "hub", format!("Started HuggingFace download: {repo_log}"));
            Json(v).into_response()
        }
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"ok": false, "error": format!("{e}")}))).into_response(),
    }
}

async fn ui_hf_cancel(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<HfCancelReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.hf.cancel_download(&req.job_id) {
        Ok(v) => {
            st.ui_state.push_log("warn", "hub", format!("Cancelled HuggingFace download {}", req.job_id));
            Json(v).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

async fn ui_hf_token(
    State(st): State<Arc<ServerState>>,
    headers: HeaderMap,
    Query(q): Query<UiAuthQuery>,
    Json(req): Json<HfTokenReq>,
) -> Response {
    if !check_ui_auth(&headers, q.api_key.as_deref(), &st) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "unauthorized"}))).into_response();
    }
    match st.hf.set_token(req.token) {
        Ok(hf) => {
            st.ui_state.push_log("info", "hub", "Updated HuggingFace access token".to_string());
            Json(json!({"ok": true, "hf": hf})).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"ok": false, "error": e}))).into_response(),
    }
}

pub fn build_ui_router(state: Arc<ServerState>) -> Router {
    apply_common_layers(
        Router::new()
            .route("/", get(ui_index))
            .route("/app.css", get(ui_css))
            .route("/app.js", get(ui_js))
            .route("/viewer3d.js", get(ui_viewer3d_js))
            .route("/api/ui/bootstrap", get(ui_bootstrap))
            .route("/api/ui/snapshot", get(ui_snapshot))
            .route("/api/ui/events", get(ui_events))
            .route("/api/ui/models", get(ui_models))
            .route("/api/ui/settings", get(ui_settings_get).post(ui_settings_post))
            .route("/api/ui/settings/reset", post(ui_settings_reset))
            .route("/api/ui/diagnostics", get(ui_diagnostics))
            .route("/api/ui/cache/clear", post(ui_cache_clear))
            .route("/api/ui/stats/reset", post(ui_stats_reset))
            .route("/api/ui/weightdojo/inspect", post(ui_dojo_inspect))
            .route("/api/ui/weightdojo/convert", post(ui_dojo_convert))
            .route("/api/ui/weightdojo/verify", post(ui_dojo_verify))
            .route("/api/ui/weightdojo/jobs", get(ui_dojo_jobs))
            .route("/api/ui/train/lora", post(ui_train_lora))
            .route("/api/ui/train/distill", post(ui_train_distill))
            .route("/api/ui/train/jobs", get(ui_train_jobs))
            .route("/api/ui/auth/login", post(ui_auth_login))
            .route("/api/ui/auth/logout", post(ui_auth_logout))
            .route("/api/ui/security", get(ui_security_get))
            .route("/api/ui/security/policy", post(ui_security_policy))
            .route("/api/ui/security/keys", post(ui_security_create_key))
            .route("/api/ui/security/keys/toggle", post(ui_security_toggle_key))
            .route("/api/ui/security/keys/revoke", post(ui_security_revoke_key))
            .route("/api/ui/security/password", post(ui_security_set_password))
            .route("/api/ui/security/password/clear", post(ui_security_clear_password))
            .route("/api/ui/security/pqc", get(ui_security_pqc_info))
            .route("/api/ui/security/pqc/handshake", post(ui_security_pqc_handshake))
            .route("/api/ui/security/pqc/selftest", post(ui_security_pqc_selftest))
            .route("/api/ui/fleet", get(ui_fleet_get))
            .route("/api/ui/fleet/config", post(ui_fleet_config))
            .route("/api/ui/fleet/peers/add", post(ui_fleet_add_peer))
            .route("/api/ui/fleet/peers/remove", post(ui_fleet_remove_peer))
            .route("/api/ui/fleet/peers/update", post(ui_fleet_peer_update))
            .route("/api/ui/fleet/peers/policy", post(ui_fleet_peer_policy))
            .route("/api/ui/fleet/peers/linktest", post(ui_fleet_peer_linktest))
            .route("/api/ui/fleet/peers/remote_config", post(ui_fleet_peer_remote_config))
            .route("/api/ui/fleet/peers/remote_action", post(ui_fleet_peer_remote_action))
            .route("/api/ui/fleet/linkpayload", get(ui_fleet_linkpayload))
            .route("/api/ui/fleet/update_all", post(ui_fleet_update_all))
            .route("/api/ui/fleet/probe", post(ui_fleet_probe))
            .route("/api/ui/hf/status", get(ui_hf_status))
            .route("/api/ui/hf/search", get(ui_hf_search))
            .route("/api/ui/hf/files", get(ui_hf_files))
            .route("/api/ui/hf/download", post(ui_hf_download))
            .route("/api/ui/hf/cancel", post(ui_hf_cancel))
            .route("/api/ui/hf/token", post(ui_hf_token))
            .route("/api/ui/update/status", get(ui_update_status))
            .route("/api/ui/update/check", get(ui_update_check).post(ui_update_check))
            .route("/api/ui/update/apply", post(ui_update_apply))
            .route("/api/ui/update/restart", post(ui_update_restart))
            .route("/health", get(health))
            .route("/v1/models", get(models_ui))
            .route("/v1/chat/completions", post(chat_completions_ui)),
    )
    .with_state(state)
}
