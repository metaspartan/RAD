use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

static HF_JOB_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HfDownloadJob {
    pub id: String,
    pub repo_id: String,
    pub revision: String,
    pub dest_dir: String,
    pub files: Vec<String>,
    pub current_file: String,
    pub files_done: usize,
    pub files_total: usize,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub progress_pct: f64,
    pub speed_bytes_per_sec: f64,
    pub eta_secs: Option<u64>,
    pub status: String,
    pub error: Option<String>,
    pub started_at_unix: u64,
    pub finished_at_unix: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PersistedHfToken {
    token: String,
}

struct ActiveJobControl {
    cancel: Arc<AtomicBool>,
    child_pid: Arc<AtomicU64>,
}

struct HfInner {
    token: Option<String>,
    jobs: Vec<HfDownloadJob>,
    controls: HashMap<String, ActiveJobControl>,
}

pub struct HfManager {
    models_dir: RwLock<PathBuf>,
    token_path: Option<PathBuf>,
    inner: RwLock<HfInner>,
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn expand_tilde_path(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed == "~" {
        if let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
            if !home.trim().is_empty() {
                return PathBuf::from(home);
            }
        }
    } else if let Some(rest) = trimmed.strip_prefix("~/").or_else(|| trimmed.strip_prefix("~\\")) {
        if let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
            if !home.trim().is_empty() {
                return PathBuf::from(home).join(rest);
            }
        }
    }
    PathBuf::from(trimmed)
}

pub fn default_hf_cache_dir() -> PathBuf {
    if let Ok(hub) = std::env::var("HF_HUB_CACHE") {
        let t = hub.trim();
        if !t.is_empty() {
            return expand_tilde_path(t);
        }
    }
    if let Ok(hf_home) = std::env::var("HF_HOME") {
        let t = hf_home.trim();
        if !t.is_empty() {
            return expand_tilde_path(t).join("hub");
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let t = xdg.trim();
        if !t.is_empty() {
            return expand_tilde_path(t).join("huggingface").join("hub");
        }
    }
    if let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        let t = home.trim();
        if !t.is_empty() {
            return PathBuf::from(t).join(".cache").join("huggingface").join("hub");
        }
    }
    PathBuf::from("./models")
}

pub fn default_models_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("RAD_MODELS_DIR") {
        let t = env_dir.trim();
        if !t.is_empty() {
            return expand_tilde_path(t);
        }
    }
    if let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        let pref = PathBuf::from(&home).join(".rad").join("models_dir.txt");
        if let Ok(saved) = fs::read_to_string(&pref) {
            let t = saved.trim();
            if !t.is_empty() {
                return expand_tilde_path(t);
            }
        }
    }
    default_hf_cache_dir()
}

fn default_token_path() -> Option<PathBuf> {
    let home = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")).ok()?;
    Some(PathBuf::from(home).join(".rad").join("hf_token.json"))
}

fn url_encode_query(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~' | b'/') {
            out.push(b as char);
        } else if b == b' ' {
            out.push_str("%20");
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

pub fn normalize_repo_id(raw: &str) -> Result<String, String> {
    let mut s = raw.trim().to_string();
    for prefix in [
        "https://huggingface.co/",
        "http://huggingface.co/",
        "https://hf.co/",
        "http://hf.co/",
        "huggingface.co/",
        "hf.co/",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.to_string();
            break;
        }
    }
    if let Some(idx) = s.find("/tree/") {
        s.truncate(idx);
    }
    if let Some(idx) = s.find("/blob/") {
        s.truncate(idx);
    }
    if let Some(idx) = s.find('?') {
        s.truncate(idx);
    }
    s = s.trim_matches('/').to_string();
    let parts: Vec<&str> = s.split('/').collect();
    if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
        return Err("repo must be in owner/name format (e.g. unsloth/Qwen4-35B-A3B-GGUF)".to_string());
    }
    for p in &parts {
        if *p == "." || *p == ".." || p.contains('\\') {
            return Err("invalid repository identifier".to_string());
        }
        if !p
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        {
            return Err("repository contains unsupported characters".to_string());
        }
    }
    Ok(format!("{}/{}", parts[0], parts[1]))
}

fn sanitize_rel_path(rel: &str) -> Result<PathBuf, String> {
    let clean = rel.trim().trim_start_matches('/');
    if clean.is_empty() || clean.contains("..") || clean.contains('\\') {
        return Err(format!("unsafe file path: {rel}"));
    }
    Ok(PathBuf::from(clean))
}

fn sanitize_subdir(raw: &str) -> Result<String, String> {
    let clean = raw.trim().trim_matches('/').trim_matches('\\');
    if clean.is_empty() || clean.contains("..") || clean.contains('/') || clean.contains('\\') {
        return Err("destination folder must be a simple folder name".to_string());
    }
    if !clean
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err("destination folder contains unsupported characters".to_string());
    }
    Ok(clean.to_string())
}

fn curl_get_json(url: &str, token: Option<&str>) -> Result<Value, String> {
    let mut cmd = Command::new("curl");
    cmd.args([
        "-fsSL",
        "--max-time",
        "15",
        "-H",
        "Accept: application/json",
        "-H",
        "User-Agent: RAD-Hub/0.91",
    ]);
    if let Some(t) = token {
        if !t.is_empty() {
            cmd.args(["-H", &format!("Authorization: Bearer {t}")]);
        }
    }
    cmd.arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let out = cmd.output().map_err(|e| format!("curl failed: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if err.is_empty() {
            format!("HTTP request failed ({})", out.status)
        } else {
            err
        });
    }
    serde_json::from_slice(&out.stdout).map_err(|e| format!("invalid json from HuggingFace: {e}"))
}

fn infer_quant_hint(path: &str) -> String {
    let upper = path.to_ascii_uppercase();
    for tag in [
        "UD-Q4_K_XL",
        "UD-Q4_K_M",
        "UD-Q5_K_XL",
        "UD-Q6_K_XL",
        "UD-IQ4_XS",
        "IQ4_XS",
        "IQ4_NL",
        "IQ3_XXS",
        "Q4_K_M",
        "Q4_K_S",
        "Q5_K_M",
        "Q6_K",
        "Q8_0",
        "Q4_0",
        "MXFP4",
        "NVFP4",
        "FP8",
        "EXL3",
        "BF16",
        "F16",
        "MMPROJ",
    ] {
        if upper.contains(tag) {
            return tag.to_string();
        }
    }
    if upper.ends_with(".GGUF") {
        return "GGUF".to_string();
    }
    if upper.ends_with(".SAFETENSORS") {
        return "SAFETENSORS".to_string();
    }
    String::new()
}

fn is_weight_or_config(path: &str) -> bool {
    let low = path.to_ascii_lowercase();
    low.ends_with(".gguf")
        || low.ends_with(".gguf_file")
        || low.ends_with(".safetensors")
        || low.ends_with(".pt")
        || low.ends_with(".pth")
        || low.ends_with(".bin")
        || low.ends_with(".radlora")
        || low.ends_with("config.json")
        || low.ends_with("tokenizer.json")
        || low.ends_with("tokenizer_config.json")
        || low.ends_with("vocab.json")
        || low.ends_with("merges.txt")
        || low.ends_with("tokenizer.model")
        || low.ends_with("preprocessor_config.json")
        || low.ends_with("chat_template.jinja")
        || low.ends_with("generation_config.json")
        || low.ends_with("special_tokens_map.json")
        || low.ends_with("model.safetensors.index.json")
        || low.ends_with("quantization_config.json")
}

fn mask_token(tok: &str) -> String {
    let c: Vec<char> = tok.chars().collect();
    if c.len() <= 8 {
        "*".repeat(c.len())
    } else {
        let h: String = c[..5].iter().collect();
        let t: String = c[c.len() - 4..].iter().collect();
        format!("{h}••••{t}")
    }
}

impl HfManager {
    pub fn new(models_dir: Option<PathBuf>) -> Arc<Self> {
        let mdir = models_dir.unwrap_or_else(default_models_dir);
        let token_path = default_token_path();
        let persisted = token_path
            .as_ref()
            .and_then(|p| fs::read_to_string(p).ok())
            .and_then(|s| serde_json::from_str::<PersistedHfToken>(&s).ok())
            .map(|t| t.token)
            .filter(|t| !t.trim().is_empty());
        let env_tok = std::env::var("HF_TOKEN")
            .or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
            .ok()
            .filter(|t| !t.trim().is_empty());
        Arc::new(Self {
            models_dir: RwLock::new(mdir),
            token_path,
            inner: RwLock::new(HfInner {
                token: persisted.or(env_tok),
                jobs: Vec::new(),
                controls: HashMap::new(),
            }),
        })
    }

    pub fn models_dir(&self) -> PathBuf {
        self.models_dir
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| default_models_dir())
    }

    pub fn set_models_dir(&self, dir: PathBuf) {
        if let Ok(mut g) = self.models_dir.write() {
            *g = dir;
        }
    }

    fn active_token(&self) -> Option<String> {
        self.inner.read().ok().and_then(|g| g.token.clone())
    }

    pub fn set_token(&self, token: Option<String>) -> Result<Value, String> {
        let cleaned = token.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        if let Ok(mut g) = self.inner.write() {
            g.token = cleaned.clone();
        }
        if let Some(ref p) = self.token_path {
            if let Some(ref t) = cleaned {
                if let Some(parent) = p.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                let data = serde_json::to_string_pretty(&PersistedHfToken { token: t.clone() })
                    .map_err(|e| format!("{e}"))?;
                fs::write(p, data).map_err(|e| format!("{e}"))?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = fs::set_permissions(p, fs::Permissions::from_mode(0o600));
                }
            } else {
                let _ = fs::remove_file(p);
            }
        }
        Ok(self.snapshot_json())
    }

    pub fn snapshot_json(&self) -> Value {
        let Ok(g) = self.inner.read() else {
            return json!({});
        };
        let mut jobs = g.jobs.clone();
        jobs.reverse();
        let cur_dir = self.models_dir();
        json!({
            "models_dir": cur_dir.to_string_lossy(),
            "hf_cache_dir": default_hf_cache_dir().to_string_lossy(),
            "token_set": g.token.is_some(),
            "token_preview": g.token.as_deref().map(mask_token),
            "active_downloads": g.jobs.iter().filter(|j| j.status == "downloading" || j.status == "queued").count(),
            "jobs": jobs,
        })
    }

    pub fn search_models(&self, query: &str, filter: &str, limit: usize) -> Result<Value, String> {
        let q = query.trim();
        let lim = limit.clamp(1, 30);
        let mut url = format!(
            "https://huggingface.co/api/models?sort=downloads&direction=-1&limit={lim}"
        );
        if !q.is_empty() {
            url.push_str("&search=");
            url.push_str(&url_encode_query(q));
        }
        let flt = filter.trim().to_ascii_lowercase();
        match flt.as_str() {
            "gguf" => url.push_str("&filter=gguf"),
            "safetensors" => url.push_str("&filter=safetensors"),
            "image" => url.push_str("&pipeline_tag=text-to-image"),
            "video" => url.push_str("&pipeline_tag=text-to-video"),
            "audio" => url.push_str("&pipeline_tag=text-to-audio"),
            "3d" => url.push_str("&pipeline_tag=image-to-3d"),
            "exl3" => {
                if !q.to_ascii_lowercase().contains("exl3") {
                    url = format!(
                        "https://huggingface.co/api/models?sort=downloads&direction=-1&limit={lim}&search={}",
                        url_encode_query(&format!("{q} exl3").trim())
                    );
                }
            }
            _ => {}
        }
        let raw = curl_get_json(&url, self.active_token().as_deref())?;
        let arr = raw.as_array().cloned().unwrap_or_default();
        let mut items = Vec::with_capacity(arr.len());
        for m in arr {
            let id = m
                .get("id")
                .or_else(|| m.get("modelId"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if id.is_empty() {
                continue;
            }
            let tags: Vec<String> = m
                .get("tags")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .take(8)
                        .collect()
                })
                .unwrap_or_default();
            let gated = match m.get("gated") {
                Some(Value::Bool(b)) => *b,
                Some(Value::String(s)) => !s.is_empty() && s != "false",
                _ => false,
            };
            items.push(json!({
                "id": id,
                "downloads": m.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0),
                "likes": m.get("likes").and_then(|v| v.as_u64()).unwrap_or(0),
                "pipeline_tag": m.get("pipeline_tag").and_then(|v| v.as_str()).unwrap_or(""),
                "last_modified": m.get("lastModified").and_then(|v| v.as_str()).unwrap_or(""),
                "gated": gated,
                "tags": tags,
            }));
        }
        Ok(json!({
            "ok": true,
            "query": q,
            "filter": flt,
            "models": items,
        }))
    }

    pub fn list_repo_files(&self, raw_repo: &str, revision: Option<&str>) -> Result<Value, String> {
        let repo = normalize_repo_id(raw_repo)?;
        let rev = revision
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or("main");
        let url = format!(
            "https://huggingface.co/api/models/{repo}/tree/{}?recursive=true",
            url_encode_query(rev)
        );
        let raw = curl_get_json(&url, self.active_token().as_deref())?;
        let arr = raw.as_array().cloned().unwrap_or_default();
        let mut files = Vec::new();
        let mut total_bytes = 0u64;
        for entry in arr {
            if entry.get("type").and_then(|v| v.as_str()) != Some("file") {
                continue;
            }
            let Some(path) = entry.get("path").and_then(|v| v.as_str()) else {
                continue;
            };
            let size = entry
                .get("lfs")
                .and_then(|l| l.get("size"))
                .and_then(|v| v.as_u64())
                .or_else(|| entry.get("size").and_then(|v| v.as_u64()))
                .unwrap_or(0);
            let low = path.to_ascii_lowercase();
            let is_weight = low.ends_with(".gguf")
                || low.ends_with(".gguf_file")
                || low.ends_with(".safetensors")
                || low.ends_with(".bin")
                || low.ends_with(".radlora");
            let is_meta = is_weight_or_config(path) && !is_weight;
            total_bytes = total_bytes.saturating_add(size);
            files.push(json!({
                "path": path,
                "size_bytes": size,
                "is_weight": is_weight,
                "is_meta": is_meta,
                "quant": infer_quant_hint(path),
            }));
        }
        files.sort_by(|a, b| {
            let wa = a["is_weight"].as_bool().unwrap_or(false);
            let wb = b["is_weight"].as_bool().unwrap_or(false);
            wb.cmp(&wa).then_with(|| {
                let pa = a["path"].as_str().unwrap_or("");
                let pb = b["path"].as_str().unwrap_or("");
                pa.cmp(pb)
            })
        });
        Ok(json!({
            "ok": true,
            "repo_id": repo,
            "revision": rev,
            "total_bytes": total_bytes,
            "files": files,
        }))
    }

    pub fn start_download(
        self: &Arc<Self>,
        raw_repo: &str,
        requested_files: Vec<String>,
        dest_subdir: Option<String>,
        revision: Option<String>,
    ) -> Result<Value, String> {
        let repo = normalize_repo_id(raw_repo)?;
        let rev = revision
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "main".to_string());
        let default_sub = repo.split('/').nth(1).unwrap_or("hf-model").to_lowercase();
        let sub = match dest_subdir.as_deref().map(|s| s.trim()).filter(|s| !s.is_empty()) {
            Some(s) => sanitize_subdir(s)?,
            None => sanitize_subdir(&default_sub)?,
        };
        let dest_root = self.models_dir().join(&sub);
        fs::create_dir_all(&dest_root).map_err(|e| format!("failed to create {}: {e}", dest_root.display()))?;

        let tree = self.list_repo_files(&repo, Some(&rev))?;
        let tree_files = tree["files"].as_array().cloned().unwrap_or_default();
        let mut size_map: HashMap<String, u64> = HashMap::new();
        for f in &tree_files {
            if let Some(p) = f.get("path").and_then(|v| v.as_str()) {
                size_map.insert(p.to_string(), f.get("size_bytes").and_then(|v| v.as_u64()).unwrap_or(0));
            }
        }

        let mut target_files: Vec<String> = Vec::new();
        if requested_files.is_empty() {
            for f in &tree_files {
                let Some(p) = f.get("path").and_then(|v| v.as_str()) else {
                    continue;
                };
                if is_weight_or_config(p) {
                    target_files.push(p.to_string());
                }
            }
        } else {
            for rf in requested_files {
                let clean = sanitize_rel_path(&rf)?;
                let s = clean.to_string_lossy().replace('\\', "/");
                if !target_files.contains(&s) {
                    target_files.push(s);
                }
            }
            for f in &tree_files {
                if let Some(p) = f.get("path").and_then(|v| v.as_str()) {
                    if !p.contains('/')
                        && matches!(
                            p,
                            "config.json"
                                | "tokenizer.json"
                                | "tokenizer_config.json"
                                | "generation_config.json"
                                | "quantization_config.json"
                        )
                        && !target_files.iter().any(|x| x == p)
                    {
                        target_files.push(p.to_string());
                    }
                }
            }
        }

        if target_files.is_empty() {
            return Err("no downloadable model or config files matched in repository".to_string());
        }

        let total_bytes: u64 = target_files
            .iter()
            .map(|p| size_map.get(p).copied().unwrap_or(0))
            .sum();

        let job_id = format!("hf-{}", HF_JOB_SEQ.fetch_add(1, Ordering::Relaxed));
        let job = HfDownloadJob {
            id: job_id.clone(),
            repo_id: repo.clone(),
            revision: rev.clone(),
            dest_dir: dest_root.to_string_lossy().into_owned(),
            files: target_files.clone(),
            current_file: target_files[0].clone(),
            files_done: 0,
            files_total: target_files.len(),
            downloaded_bytes: 0,
            total_bytes,
            progress_pct: 0.0,
            speed_bytes_per_sec: 0.0,
            eta_secs: None,
            status: "downloading".to_string(),
            error: None,
            started_at_unix: now_unix(),
            finished_at_unix: 0,
        };

        let cancel = Arc::new(AtomicBool::new(false));
        let child_pid = Arc::new(AtomicU64::new(0));
        if let Ok(mut g) = self.inner.write() {
            g.jobs.push(job.clone());
            if g.jobs.len() > 24 {
                g.jobs.remove(0);
            }
            g.controls.insert(
                job_id.clone(),
                ActiveJobControl {
                    cancel: cancel.clone(),
                    child_pid: child_pid.clone(),
                },
            );
        }

        let mgr = Arc::clone(self);
        let token = self.active_token();
        std::thread::spawn(move || {
            mgr.run_download_job(
                job_id,
                repo,
                rev,
                dest_root,
                target_files,
                size_map,
                token,
                cancel,
                child_pid,
            );
        });

        Ok(json!({
            "ok": true,
            "job": job,
            "hf": self.snapshot_json(),
        }))
    }

    pub fn cancel_download(&self, job_id: &str) -> Result<Value, String> {
        let ctrl = {
            let g = self.inner.read().map_err(|_| "lock error".to_string())?;
            g.controls.get(job_id).map(|c| (c.cancel.clone(), c.child_pid.clone()))
        };
        let Some((cancel, pid_atom)) = ctrl else {
            return Err("download job not active".to_string());
        };
        cancel.store(true, Ordering::SeqCst);
        let pid = pid_atom.load(Ordering::SeqCst);
        if pid > 0 {
            #[cfg(unix)]
            {
                let _ = Command::new("kill")
                    .args(["-TERM", &pid.to_string()])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
            #[cfg(windows)]
            {
                let _ = Command::new("taskkill")
                    .args(["/PID", &pid.to_string(), "/F"])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
        }
        if let Ok(mut g) = self.inner.write() {
            if let Some(j) = g.jobs.iter_mut().find(|j| j.id == job_id) {
                j.status = "cancelled".to_string();
                j.finished_at_unix = now_unix();
            }
        }
        Ok(json!({"ok": true, "hf": self.snapshot_json()}))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_download_job(
        &self,
        job_id: String,
        repo: String,
        rev: String,
        dest_root: PathBuf,
        files: Vec<String>,
        size_map: HashMap<String, u64>,
        token: Option<String>,
        cancel: Arc<AtomicBool>,
        child_pid: Arc<AtomicU64>,
    ) {
        let t_start = Instant::now();
        let mut completed_bytes = 0u64;
        let total_bytes: u64 = files.iter().map(|p| size_map.get(p).copied().unwrap_or(0)).sum();

        for (idx, rel) in files.iter().enumerate() {
            if cancel.load(Ordering::SeqCst) {
                break;
            }
            let Ok(rel_path) = sanitize_rel_path(rel) else {
                continue;
            };
            let out_path = dest_root.join(&rel_path);
            if let Some(parent) = out_path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let expected_sz = size_map.get(rel).copied().unwrap_or(0);
            if let Ok(meta) = fs::metadata(&out_path) {
                if expected_sz > 0 && meta.len() == expected_sz {
                    completed_bytes = completed_bytes.saturating_add(expected_sz);
                    self.update_job_progress(&job_id, rel, idx + 1, completed_bytes, total_bytes, t_start);
                    continue;
                }
            }

            self.update_job_progress(&job_id, rel, idx, completed_bytes, total_bytes, t_start);
            let encoded_rel: String = rel
                .split('/')
                .map(url_encode_query)
                .collect::<Vec<_>>()
                .join("/");
            let url = format!(
                "https://huggingface.co/{repo}/resolve/{}/{}?download=true",
                url_encode_query(&rev),
                encoded_rel
            );
            let mut cmd = Command::new("curl");
            cmd.args([
                "-fSL",
                "-C",
                "-",
                "--retry",
                "3",
                "--retry-delay",
                "2",
                "-H",
                "User-Agent: RAD-Hub/0.91",
            ]);
            if let Some(ref t) = token {
                if !t.is_empty() {
                    cmd.args(["-H", &format!("Authorization: Bearer {t}")]);
                }
            }
            cmd.args(["-o", &out_path.to_string_lossy(), &url])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped());

            let spawn_res = cmd.spawn();
            let mut child = match spawn_res {
                Ok(c) => c,
                Err(e) => {
                    self.finish_job_err(&job_id, format!("failed to launch curl: {e}"));
                    return;
                }
            };
            child_pid.store(child.id() as u64, Ordering::SeqCst);

            loop {
                match child.try_wait() {
                    Ok(Some(status)) => {
                        child_pid.store(0, Ordering::SeqCst);
                        if cancel.load(Ordering::SeqCst) {
                            break;
                        }
                        if !status.success() {
                            let mut err_txt = String::new();
                            if let Some(mut se) = child.stderr.take() {
                                use std::io::Read;
                                let _ = se.read_to_string(&mut err_txt);
                            }
                            let msg = err_txt.lines().last().unwrap_or("curl download failed").trim().to_string();
                            self.finish_job_err(&job_id, format!("{rel}: {msg}"));
                            return;
                        }
                        let final_sz = fs::metadata(&out_path)
                            .map(|m| m.len())
                            .unwrap_or(expected_sz);
                        completed_bytes = completed_bytes.saturating_add(final_sz);
                        self.update_job_progress(&job_id, rel, idx + 1, completed_bytes, total_bytes, t_start);
                        break;
                    }
                    Ok(None) => {
                        let cur_sz = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
                        let live_done = completed_bytes.saturating_add(cur_sz);
                        self.update_job_progress(&job_id, rel, idx, live_done, total_bytes, t_start);
                        std::thread::sleep(std::time::Duration::from_millis(350));
                    }
                    Err(e) => {
                        child_pid.store(0, Ordering::SeqCst);
                        self.finish_job_err(&job_id, format!("wait error: {e}"));
                        return;
                    }
                }
            }
        }

        if let Ok(mut g) = self.inner.write() {
            g.controls.remove(&job_id);
            if let Some(j) = g.jobs.iter_mut().find(|j| j.id == job_id) {
                if cancel.load(Ordering::SeqCst) {
                    j.status = "cancelled".to_string();
                } else {
                    j.status = "completed".to_string();
                    j.progress_pct = 100.0;
                    j.files_done = j.files_total;
                    j.eta_secs = Some(0);
                }
                j.finished_at_unix = now_unix();
            }
        }
    }

    fn update_job_progress(
        &self,
        job_id: &str,
        current_file: &str,
        files_done: usize,
        downloaded: u64,
        total: u64,
        t_start: Instant,
    ) {
        let elapsed = t_start.elapsed().as_secs_f64().max(0.1);
        let speed = downloaded as f64 / elapsed;
        let pct = if total > 0 {
            ((downloaded as f64 / total as f64) * 100.0).min(100.0)
        } else {
            0.0
        };
        let eta = if speed > 1024.0 && total > downloaded {
            Some(((total - downloaded) as f64 / speed) as u64)
        } else {
            None
        };
        if let Ok(mut g) = self.inner.write() {
            if let Some(j) = g.jobs.iter_mut().find(|j| j.id == job_id) {
                j.current_file = current_file.to_string();
                j.files_done = files_done;
                j.downloaded_bytes = downloaded;
                if total > j.total_bytes {
                    j.total_bytes = total;
                }
                j.progress_pct = pct;
                j.speed_bytes_per_sec = speed;
                j.eta_secs = eta;
            }
        }
    }

    fn finish_job_err(&self, job_id: &str, err: String) {
        if let Ok(mut g) = self.inner.write() {
            g.controls.remove(job_id);
            if let Some(j) = g.jobs.iter_mut().find(|j| j.id == job_id) {
                j.status = "error".to_string();
                j.error = Some(err);
                j.finished_at_unix = now_unix();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_hf_repo_urls_and_rejects_traversal() {
        assert_eq!(
            normalize_repo_id("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main").unwrap(),
            "unsloth/Qwen4-35B-A3B-GGUF"
        );
        assert_eq!(
            normalize_repo_id("hf.co/AtomicChat/DeepSeek-V4.1-Flash-1214").unwrap(),
            "AtomicChat/DeepSeek-V4.1-Flash-1214"
        );
        assert!(normalize_repo_id("../etc/passwd").is_err());
        assert!(normalize_repo_id("justoneword").is_err());
    }

    #[test]
    fn infers_quant_tags() {
        assert_eq!(infer_quant_hint("LuceQwen4-35B-Fast-UD-Q4_K_XL-00001-of-00002.gguf"), "UD-Q4_K_XL");
        assert_eq!(infer_quant_hint("qwen4-reap-20b-12gb-iq4_xs.gguf"), "IQ4_XS");
        assert_eq!(infer_quant_hint("mmproj-F16.gguf"), "F16");
    }
}
