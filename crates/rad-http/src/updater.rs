use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

const DEFAULT_REPO_OWNER: &str = "metaspartan";
const DEFAULT_REPO_NAME: &str = "RAD";
const DEFAULT_REPO_URL: &str = "https://github.com/metaspartan/RAD.git";
const MAX_LOG_LINES: usize = 240;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UpdateCheckInfo {
    pub repo: String,
    pub branch: String,
    pub current_version: String,
    pub current_commit: String,
    pub current_commit_full: String,
    pub repo_dir: Option<String>,
    pub git_dirty: bool,
    pub binary_package: String,
    pub binary_name: String,
    pub latest_commit: String,
    pub latest_commit_full: String,
    pub latest_commit_message: String,
    pub latest_commit_date: String,
    pub latest_commit_author: String,
    pub latest_release_tag: String,
    pub latest_release_url: String,
    pub commits_behind: Option<u64>,
    pub update_available: bool,
    pub checked_at_unix: u64,
    pub check_error: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UpdateJobState {
    pub status: String,
    pub phase: String,
    pub progress_pct: u8,
    pub auto_restart: bool,
    pub force_reset: bool,
    pub started_at_unix: u64,
    pub finished_at_unix: u64,
    pub error: Option<String>,
    pub logs: Vec<String>,
}

impl Default for UpdateJobState {
    fn default() -> Self {
        Self {
            status: "idle".to_string(),
            phase: "Ready".to_string(),
            progress_pct: 0,
            auto_restart: false,
            force_reset: false,
            started_at_unix: 0,
            finished_at_unix: 0,
            error: None,
            logs: Vec::new(),
        }
    }
}

struct UpdaterInner {
    info: UpdateCheckInfo,
    job: UpdateJobState,
    running: bool,
    built_commit_full: String,
}

pub struct UpdateManager {
    inner: RwLock<UpdaterInner>,
    repo_dir: Option<PathBuf>,
    binary_package: String,
    binary_name: String,
    running_commit_short: String,
    running_commit_full: String,
    launch_exe: Option<PathBuf>,
    launch_args: Vec<String>,
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn is_rad_repo(p: &Path) -> bool {
    p.join(".git").exists() && p.join("Cargo.toml").is_file() && p.join("crates").is_dir()
}

pub fn detect_repo_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("RAD_REPO_DIR") {
        let p = PathBuf::from(env_dir);
        if is_rad_repo(&p) {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.as_path();
        while let Some(parent) = cur.parent() {
            if is_rad_repo(parent) {
                return Some(parent.to_path_buf());
            }
            cur = parent;
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur = cwd.as_path();
        loop {
            if is_rad_repo(cur) {
                return Some(cur.to_path_buf());
            }
            match cur.parent() {
                Some(parent) => cur = parent,
                None => break,
            }
        }
    }
    if let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        for name in ["RAD_latest", "RAD"] {
            let cand = PathBuf::from(&home).join(name);
            if is_rad_repo(&cand) {
                return Some(cand);
            }
        }
    }
    None
}

fn run_cmd_capture(cwd: Option<&Path>, prog: &str, args: &[&str]) -> Result<String, String> {
    let mut cmd = Command::new(prog);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    let out = cmd.output().map_err(|e| format!("{prog} failed: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    } else {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
        Err(if !err.is_empty() { err } else { stdout })
    }
}

pub fn local_git_commit(repo_dir: Option<&Path>) -> (String, String, String, bool) {
    let Some(dir) = repo_dir else {
        return (String::new(), String::new(), "main".to_string(), false);
    };
    let short = run_cmd_capture(Some(dir), "git", &["rev-parse", "--short", "HEAD"])
        .unwrap_or_default();
    let full = run_cmd_capture(Some(dir), "git", &["rev-parse", "HEAD"]).unwrap_or_default();
    let branch = run_cmd_capture(Some(dir), "git", &["rev-parse", "--abbrev-ref", "HEAD"])
        .ok()
        .filter(|b| !b.is_empty() && b != "HEAD")
        .unwrap_or_else(|| "main".to_string());
    let dirty = run_cmd_capture(Some(dir), "git", &["status", "--porcelain", "--untracked-files=no"])
        .map(|s| !s.is_empty())
        .unwrap_or(false);
    (short, full, branch, dirty)
}

fn fetch_github_json(url: &str) -> Result<Value, String> {
    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let raw = run_cmd_capture(
        None,
        curl_bin,
        &[
            "-fsSL",
            "--max-time",
            "8",
            "-H",
            "Accept: application/vnd.github+json",
            "-H",
            "User-Agent: RAD-Updater",
            url,
        ],
    )?;
    serde_json::from_str(&raw).map_err(|e| format!("invalid github json: {e}"))
}

fn resolve_cargo_bin() -> String {
    if let Ok(c) = std::env::var("CARGO") {
        if Path::new(&c).is_file() {
            return c;
        }
    }
    if cfg!(windows) {
        if let Ok(profile) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
            let p = PathBuf::from(profile).join(".cargo").join("bin").join("cargo.exe");
            if p.is_file() {
                return p.to_string_lossy().into_owned();
            }
        }
        "cargo.exe".to_string()
    } else {
        if let Ok(home) = std::env::var("HOME") {
            let p = PathBuf::from(home).join(".cargo").join("bin").join("cargo");
            if p.is_file() {
                return p.to_string_lossy().into_owned();
            }
        }
        "cargo".to_string()
    }
}

fn resolve_path_env() -> String {
    let sep = if cfg!(windows) { ";" } else { ":" };
    let cur = std::env::var("PATH").unwrap_or_default();
    let mut extras: Vec<String> = Vec::new();
    if cfg!(windows) {
        if let Ok(profile) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
            let cb = PathBuf::from(profile).join(".cargo").join("bin");
            if cb.is_dir() {
                extras.push(cb.to_string_lossy().into_owned());
            }
        }
        if let Some(cuda_bin) = find_windows_cuda_bin() {
            extras.push(cuda_bin.to_string_lossy().into_owned());
        }
        if let Some(rocm_bin) = find_windows_rocm_bin() {
            extras.push(rocm_bin.to_string_lossy().into_owned());
        }
    } else {
        if let Ok(home) = std::env::var("HOME") {
            let cb = PathBuf::from(&home).join(".cargo").join("bin");
            if cb.is_dir() {
                extras.push(cb.to_string_lossy().into_owned());
            }
        }
        for d in ["/opt/rocm/bin", "/usr/local/cuda/bin", "/opt/homebrew/bin", "/usr/local/bin"] {
            if Path::new(d).is_dir() {
                extras.push(d.to_string());
            }
        }
    }
    let mut parts: Vec<String> = Vec::new();
    for e in extras {
        if !cur.split(sep).any(|p| p.eq_ignore_ascii_case(&e)) && !parts.iter().any(|p| p.eq_ignore_ascii_case(&e)) {
            parts.push(e);
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts.join(sep)
}

fn find_windows_cuda_bin() -> Option<PathBuf> {
    if let Ok(cp) = std::env::var("CUDA_PATH") {
        let b = PathBuf::from(cp).join("bin");
        if b.join("nvcc.exe").is_file() {
            return Some(b);
        }
    }
    let root = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
    let entries = std::fs::read_dir(root).ok()?;
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("bin").join("nvcc.exe").is_file())
        .collect();
    dirs.sort();
    dirs.pop().map(|p| p.join("bin"))
}

fn find_windows_rocm_bin() -> Option<PathBuf> {
    for var in ["ROCM_PATH", "HIP_PATH"] {
        if let Ok(rp) = std::env::var(var) {
            let b = PathBuf::from(rp).join("bin");
            if b.join("hipcc.exe").is_file() || b.join("hipcc.bat").is_file() {
                return Some(b);
            }
        }
    }
    let root = Path::new(r"C:\Program Files\AMD\ROCm");
    let entries = std::fs::read_dir(root).ok()?;
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("bin").join("hipcc.exe").is_file() || p.join("bin").join("hipcc.bat").is_file())
        .collect();
    dirs.sort();
    dirs.pop().map(|p| p.join("bin"))
}

#[cfg(windows)]
fn find_windows_vcvars64() -> Option<PathBuf> {
    let vswhere = Path::new(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe");
    if vswhere.is_file() {
        let queries: [&[&str]; 2] = [
            &[
                "-version",
                "[17.0,18.0)",
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            &[
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
        ];
        for args in queries {
            if let Ok(path) = run_cmd_capture(None, &vswhere.to_string_lossy(), args) {
                let p = PathBuf::from(path.trim()).join("VC").join("Auxiliary").join("Build").join("vcvars64.bat");
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    for yr in ["2022", "2019", "2025"] {
        for ed in ["Community", "BuildTools", "Professional", "Enterprise"] {
            let p = PathBuf::from(format!(
                r"C:\Program Files\Microsoft Visual Studio\{yr}\{ed}\VC\Auxiliary\Build\vcvars64.bat"
            ));
            if p.is_file() {
                return Some(p);
            }
            let p86 = PathBuf::from(format!(
                r"C:\Program Files (x86)\Microsoft Visual Studio\{yr}\{ed}\VC\Auxiliary\Build\vcvars64.bat"
            ));
            if p86.is_file() {
                return Some(p86);
            }
        }
    }
    None
}

fn dir_has_newer_file(dir: &Path, target: &Path) -> bool {
    let Ok(t_meta) = std::fs::metadata(target) else {
        return true;
    };
    let Ok(t_mtime) = t_meta.modified() else {
        return true;
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for e in entries.flatten() {
        let p = e.path();
        if !p.is_file() {
            continue;
        }
        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
        if matches!(ext, "metal" | "mm" | "h" | "hip" | "cuh" | "cu" | "c" | "cpp" | "sh" | "ps1") {
            if let Ok(m) = std::fs::metadata(&p).and_then(|m| m.modified()) {
                if m > t_mtime {
                    return true;
                }
            }
        }
    }
    false
}

fn atomic_copy_file(src: &Path, dst: &Path) -> Result<(), String> {
    if !src.is_file() {
        return Ok(());
    }
    if let Some(parent) = dst.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    #[cfg(windows)]
    {
        if dst.is_file() {
            let old = dst.with_extension(format!(
                "{}.old",
                dst.extension().and_then(|s| s.to_str()).unwrap_or("bin")
            ));
            let _ = std::fs::remove_file(&old);
            let _ = std::fs::rename(dst, &old);
        }
        std::fs::copy(src, dst).map_err(|e| format!("copy {} -> {} failed: {e}", src.display(), dst.display()))?;
        return Ok(());
    }
    #[cfg(not(windows))]
    {
        let tmp = dst.with_extension("rad_upd_tmp");
        std::fs::copy(src, &tmp).map_err(|e| format!("copy {} -> {} failed: {e}", src.display(), tmp.display()))?;
        std::fs::rename(&tmp, dst).map_err(|e| format!("rename {} -> {} failed: {e}", tmp.display(), dst.display()))?;
        Ok(())
    }
}

#[cfg(windows)]
fn cleanup_stale_windows_old(repo_dir: &Path, binary_name: &str) {
    let rel = repo_dir.join("target").join("release");
    let candidates = [
        rel.join(format!("{binary_name}.exe.old")),
        rel.join("rad_ops.dll.old"),
        repo_dir.join("kernels").join("cuda").join("rad_ops.dll.old"),
        repo_dir.join("kernels").join("rocm").join("rad_ops.dll.old"),
    ];
    for p in candidates {
        if p.is_file() {
            let _ = std::fs::remove_file(&p);
        }
    }
}

#[cfg(windows)]
fn encode_ps_utf16_b64(script: &str) -> String {
    let utf16: Vec<u8> = script.encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((utf16.len() + 2) / 3 * 4);
    let mut i = 0usize;
    while i < utf16.len() {
        let b0 = utf16[i] as u32;
        let b1 = if i + 1 < utf16.len() { utf16[i + 1] as u32 } else { 0 };
        let b2 = if i + 2 < utf16.len() { utf16[i + 2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if i + 1 < utf16.len() {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if i + 2 < utf16.len() {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        i += 3;
    }
    out
}

#[cfg(windows)]
fn ps_single_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

#[cfg(windows)]
fn ps_start_process_arg(s: &str) -> String {
    if s.is_empty() || s.contains([' ', '\t', '"']) {
        let escaped = s.replace('"', "\\\"");
        ps_single_quote(&format!("\"{escaped}\""))
    } else {
        ps_single_quote(s)
    }
}

#[cfg(windows)]
fn build_windows_vcvars_ps_cmd(vcvars: &Path, ps_script: &Path) -> Command {
    use std::os::windows::process::CommandExt;
    let mut c = Command::new("cmd.exe");
    c.arg("/D").arg("/C").raw_arg(format!(
        "\"call \"{}\" && powershell -NoProfile -ExecutionPolicy Bypass -File \"{}\"\"",
        vcvars.display(),
        ps_script.display()
    ));
    c
}

#[cfg(windows)]
fn spawn_windows_detached_ps(script: &str) -> Result<(), String> {
    use std::os::windows::process::CommandExt;
    let enc = encode_ps_utf16_b64(script);
    let flag_sets = [
        0x08000000u32 | 0x00000200u32 | 0x01000000u32,
        0x08000000u32 | 0x00000200u32,
        0x08000000u32,
    ];
    let mut last_err = String::new();
    for flags in flag_sets {
        let mut cmd = Command::new("powershell.exe");
        cmd.args(["-NoProfile", "-WindowStyle", "Hidden", "-EncodedCommand", &enc])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(flags);
        match cmd.spawn() {
            Ok(_) => return Ok(()),
            Err(e) => last_err = e.to_string(),
        }
    }
    Err(last_err)
}

impl UpdateManager {
    pub fn new(current_version: impl Into<String>, binary_package: impl Into<String>, binary_name: impl Into<String>) -> Arc<Self> {
        let repo_dir = detect_repo_dir();
        let (short, full, branch, dirty) = local_git_commit(repo_dir.as_deref());
        let launch_exe = std::env::current_exe().ok();
        let launch_args: Vec<String> = std::env::args().skip(1).collect();
        let pkg = binary_package.into();
        let bin = binary_name.into();
        #[cfg(windows)]
        if let Some(ref rd) = repo_dir {
            cleanup_stale_windows_old(rd, &bin);
        }
        let info = UpdateCheckInfo {
            repo: format!("{DEFAULT_REPO_OWNER}/{DEFAULT_REPO_NAME}"),
            branch,
            current_version: current_version.into(),
            current_commit: short.clone(),
            current_commit_full: full.clone(),
            repo_dir: repo_dir.as_ref().map(|p| p.to_string_lossy().into_owned()),
            git_dirty: dirty,
            binary_package: pkg.clone(),
            binary_name: bin.clone(),
            latest_commit: String::new(),
            latest_commit_full: String::new(),
            latest_commit_message: String::new(),
            latest_commit_date: String::new(),
            latest_commit_author: String::new(),
            latest_release_tag: String::new(),
            latest_release_url: format!("https://github.com/{DEFAULT_REPO_OWNER}/{DEFAULT_REPO_NAME}/releases"),
            commits_behind: None,
            update_available: false,
            checked_at_unix: 0,
            check_error: None,
        };
        Arc::new(Self {
            inner: RwLock::new(UpdaterInner {
                info,
                job: UpdateJobState::default(),
                running: false,
                built_commit_full: String::new(),
            }),
            repo_dir,
            binary_package: pkg,
            binary_name: bin,
            running_commit_short: short,
            running_commit_full: full,
            launch_exe,
            launch_args,
        })
    }

    pub fn current_commit_short(&self) -> String {
        self.inner
            .read()
            .map(|g| g.info.current_commit.clone())
            .unwrap_or_default()
    }

    pub fn current_version(&self) -> String {
        self.inner
            .read()
            .map(|g| g.info.current_version.clone())
            .unwrap_or_default()
    }

    pub fn snapshot_json(&self) -> Value {
        let Ok(g) = self.inner.read() else {
            return json!({});
        };
        json!({
            "info": g.info,
            "job": g.job,
            "running": g.running,
        })
    }

    pub fn check_github(&self) -> Value {
        let repo_dir = self.repo_dir.clone();
        let (disk_short, disk_full, branch, dirty) = local_git_commit(repo_dir.as_deref());
        let running_short = if !self.running_commit_short.is_empty() {
            self.running_commit_short.clone()
        } else {
            disk_short
        };
        let running_full = if !self.running_commit_full.is_empty() {
            self.running_commit_full.clone()
        } else {
            disk_full
        };
        let repo_slug = format!("{DEFAULT_REPO_OWNER}/{DEFAULT_REPO_NAME}");

        let mut latest_full = String::new();
        let mut latest_short = String::new();
        let mut latest_msg = String::new();
        let mut latest_date = String::new();
        let mut latest_author = String::new();
        let mut release_tag = String::new();
        let mut release_url = format!("https://github.com/{repo_slug}/releases");
        let mut check_err: Option<String> = None;

        let commit_url = format!("https://api.github.com/repos/{repo_slug}/commits/main");
        match fetch_github_json(&commit_url) {
            Ok(v) => {
                if let Some(sha) = v.get("sha").and_then(|s| s.as_str()) {
                    latest_full = sha.to_string();
                    latest_short = sha.chars().take(7).collect();
                }
                if let Some(c) = v.get("commit") {
                    latest_msg = c
                        .get("message")
                        .and_then(|s| s.as_str())
                        .unwrap_or("")
                        .lines()
                        .next()
                        .unwrap_or("")
                        .to_string();
                    latest_date = c
                        .get("committer")
                        .and_then(|cm| cm.get("date"))
                        .and_then(|s| s.as_str())
                        .unwrap_or("")
                        .to_string();
                    latest_author = c
                        .get("author")
                        .and_then(|a| a.get("name"))
                        .and_then(|s| s.as_str())
                        .unwrap_or("")
                        .to_string();
                }
            }
            Err(api_err) => {
                if let Some(ref dir) = repo_dir {
                    match run_cmd_capture(Some(dir), "git", &["ls-remote", DEFAULT_REPO_URL, "refs/heads/main"]) {
                        Ok(line) => {
                            if let Some(sha) = line.split_whitespace().next() {
                                latest_full = sha.to_string();
                                latest_short = sha.chars().take(7).collect();
                                latest_msg = "Verified via git ls-remote main".to_string();
                            }
                        }
                        Err(git_err) => {
                            check_err = Some(format!("GitHub API: {api_err}; git ls-remote: {git_err}"));
                        }
                    }
                } else {
                    check_err = Some(api_err);
                }
            }
        }

        let rel_url = format!("https://api.github.com/repos/{repo_slug}/releases/latest");
        if let Ok(rv) = fetch_github_json(&rel_url) {
            if let Some(tag) = rv.get("tag_name").and_then(|s| s.as_str()) {
                release_tag = tag.to_string();
            }
            if let Some(hurl) = rv.get("html_url").and_then(|s| s.as_str()) {
                release_url = hurl.to_string();
            }
        }

        let mut commits_behind: Option<u64> = None;
        if !running_full.is_empty() && !latest_full.is_empty() {
            if running_full == latest_full {
                commits_behind = Some(0);
            } else {
                let cmp_url = format!("https://api.github.com/repos/{repo_slug}/compare/{running_full}...{latest_full}");
                if let Ok(cv) = fetch_github_json(&cmp_url) {
                    if let Some(ab) = cv.get("ahead_by").and_then(|n| n.as_u64()) {
                        commits_behind = Some(ab);
                    }
                }
            }
        }

        let update_available = if !running_full.is_empty() && !latest_full.is_empty() {
            running_full != latest_full && commits_behind.map(|b| b > 0).unwrap_or(true)
        } else {
            false
        };

        if let Ok(mut g) = self.inner.write() {
            g.info.current_commit = running_short;
            g.info.current_commit_full = running_full;
            g.info.branch = branch;
            g.info.git_dirty = dirty;
            if !latest_short.is_empty() {
                g.info.latest_commit = latest_short;
                g.info.latest_commit_full = latest_full;
            }
            if !latest_msg.is_empty() {
                g.info.latest_commit_message = latest_msg;
            }
            if !latest_date.is_empty() {
                g.info.latest_commit_date = latest_date;
            }
            if !latest_author.is_empty() {
                g.info.latest_commit_author = latest_author;
            }
            if !release_tag.is_empty() {
                g.info.latest_release_tag = release_tag;
                g.info.latest_release_url = release_url;
            }
            g.info.commits_behind = commits_behind;
            g.info.update_available = update_available;
            g.info.checked_at_unix = now_unix();
            g.info.check_error = check_err;
        }
        self.snapshot_json()
    }

    fn push_log(&self, line: impl Into<String>) {
        if let Ok(mut g) = self.inner.write() {
            g.job.logs.push(line.into());
            if g.job.logs.len() > MAX_LOG_LINES {
                let drop_n = g.job.logs.len() - MAX_LOG_LINES;
                g.job.logs.drain(0..drop_n);
            }
        }
    }

    fn set_phase(&self, status: &str, phase: &str, pct: u8) {
        if let Ok(mut g) = self.inner.write() {
            g.job.status = status.to_string();
            g.job.phase = phase.to_string();
            g.job.progress_pct = pct;
        }
    }

    fn bump_progress(&self, ceiling: u8) {
        if let Ok(mut g) = self.inner.write() {
            if g.job.progress_pct < ceiling {
                g.job.progress_pct = g.job.progress_pct.saturating_add(1).min(ceiling);
            }
        }
    }

    fn run_cmd_streaming(
        self: &Arc<Self>,
        mut cmd: Command,
        label: &str,
        progress_ceiling: u8,
    ) -> Result<(), String> {
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().map_err(|e| format!("{label} failed to spawn: {e}"))?;
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let last_err = Arc::new(RwLock::new(String::new()));

        let mgr_out = Arc::clone(self);
        let t_out = std::thread::spawn(move || {
            if let Some(out) = stdout {
                let reader = BufReader::new(out);
                for line in reader.lines().map_while(Result::ok) {
                    let t = line.trim();
                    if !t.is_empty() {
                        mgr_out.push_log(t.to_string());
                        if t.starts_with("Compiling ") || t.contains("Built ") || t.contains("Linking ") {
                            mgr_out.bump_progress(progress_ceiling);
                        }
                    }
                }
            }
        });

        let mgr_err = Arc::clone(self);
        let err_tail = Arc::clone(&last_err);
        let t_err = std::thread::spawn(move || {
            if let Some(err) = stderr {
                let reader = BufReader::new(err);
                for line in reader.lines().map_while(Result::ok) {
                    let t = line.trim();
                    if !t.is_empty() {
                        mgr_err.push_log(t.to_string());
                        if t.starts_with("Compiling ") || t.starts_with("Finished ") {
                            mgr_err.bump_progress(progress_ceiling);
                        }
                        if t.starts_with("error") || t.contains("FAILED") || t.contains("Access is denied") {
                            if let Ok(mut le) = err_tail.write() {
                                *le = t.to_string();
                            }
                        }
                    }
                }
            }
        });

        let status = child.wait().map_err(|e| format!("{label} wait failed: {e}"))?;
        let _ = t_out.join();
        let _ = t_err.join();
        if status.success() {
            Ok(())
        } else {
            let detail = last_err.read().map(|s| s.clone()).unwrap_or_default();
            if !detail.is_empty() {
                Err(format!("{label} failed ({status}): {detail}"))
            } else {
                Err(format!("{label} failed with status {status}"))
            }
        }
    }

    pub fn start_update(self: &Arc<Self>, auto_restart: bool, force_reset: bool) -> Result<Value, String> {
        let Some(repo_dir) = self.repo_dir.clone() else {
            return Err("RAD git repository directory was not detected on this host (set RAD_REPO_DIR)".to_string());
        };
        {
            let mut g = self.inner.write().map_err(|_| "lock error".to_string())?;
            if g.running {
                return Err("An update build is already in progress".to_string());
            }
            g.running = true;
            g.job = UpdateJobState {
                status: "pulling".to_string(),
                phase: "Fetching latest commits from GitHub...".to_string(),
                progress_pct: 8,
                auto_restart,
                force_reset,
                started_at_unix: now_unix(),
                finished_at_unix: 0,
                error: None,
                logs: vec![format!("Repository: {}", repo_dir.display())],
            };
        }

        let mgr = Arc::clone(self);
        std::thread::spawn(move || {
            let res = mgr.execute_update_pipeline(&repo_dir, auto_restart, force_reset);
            match res {
                Ok(()) => {
                    let (short, full, branch, dirty) = local_git_commit(Some(&repo_dir));
                    if let Ok(mut g) = mgr.inner.write() {
                        g.built_commit_full = full.clone();
                        g.info.branch = branch;
                        g.info.git_dirty = dirty;
                        if !g.info.latest_commit_full.is_empty() && g.info.latest_commit_full == full {
                            g.info.commits_behind = Some(0);
                        }
                        g.running = false;
                        g.job.finished_at_unix = now_unix();
                        g.job.progress_pct = 100;
                        g.job.status = if auto_restart {
                            "restarting".to_string()
                        } else {
                            "ready_to_restart".to_string()
                        };
                        g.job.phase = if auto_restart {
                            format!("Built {short} — restarting RAD server...")
                        } else {
                            format!("Built {short} — ready to restart")
                        };
                    }
                    if auto_restart {
                        if let Err(e) = mgr.trigger_restart() {
                            mgr.push_log(format!("Restart error: {e}"));
                            if let Ok(mut g) = mgr.inner.write() {
                                g.job.status = "ready_to_restart".to_string();
                                g.job.error = Some(e);
                            }
                        }
                    }
                }
                Err(e) => {
                    mgr.push_log(format!("ERROR: {e}"));
                    if let Ok(mut g) = mgr.inner.write() {
                        g.running = false;
                        g.job.status = "error".to_string();
                        g.job.phase = format!("Update failed: {e}");
                        g.job.error = Some(e);
                        g.job.finished_at_unix = now_unix();
                    }
                }
            }
        });
        Ok(self.snapshot_json())
    }

    fn rebuild_backend_kernels(
        self: &Arc<Self>,
        repo_dir: &Path,
        prev_head: &str,
        new_head: &str,
        path_env: &str,
    ) -> Result<(), String> {
        let diff = if !prev_head.is_empty() && prev_head != new_head {
            run_cmd_capture(Some(repo_dir), "git", &["diff", "--name-only", prev_head, "HEAD"]).unwrap_or_default()
        } else {
            String::new()
        };
        let force_check = prev_head.is_empty() || prev_head == new_head;
        let rel_dir = repo_dir.join("target").join("release");

        #[cfg(target_os = "macos")]
        {
            let kdir = repo_dir.join("kernels").join("metal");
            let script = kdir.join("build.sh");
            let out_lib = kdir.join("librad_ops.dylib");
            let need = script.is_file()
                && (force_check || diff.contains("kernels/metal/") || dir_has_newer_file(&kdir, &out_lib));
            if need {
                self.set_phase("building", "Rebuilding Metal 4 kernels...", 36);
                self.push_log("$ bash kernels/metal/build.sh");
                let mut cmd = Command::new("bash");
                cmd.arg("kernels/metal/build.sh")
                    .current_dir(repo_dir)
                    .env("PATH", path_env);
                self.run_cmd_streaming(cmd, "kernels/metal/build.sh", 52)?;
            }
            if out_lib.is_file() {
                let dst = rel_dir.join("librad_ops.dylib");
                if dir_has_newer_file(&kdir, &dst) || !dst.is_file() {
                    let _ = atomic_copy_file(&out_lib, &dst);
                }
            }
            return Ok(());
        }

        #[cfg(target_os = "linux")]
        {
            if self.binary_package == "rad-dsv41" {
                let kdir = repo_dir.join("kernels").join("cuda");
                let script = kdir.join("build.sh");
                let out_lib = kdir.join("librad_cuda_ops.so");
                let need = script.is_file()
                    && (force_check || diff.contains("kernels/cuda/") || dir_has_newer_file(&kdir, &out_lib));
                if need {
                    self.set_phase("building", "Rebuilding CUDA kernels for rad-dsv41...", 36);
                    self.push_log("$ bash kernels/cuda/build.sh");
                    let mut cmd = Command::new("bash");
                    cmd.arg("kernels/cuda/build.sh")
                        .current_dir(repo_dir)
                        .env("PATH", path_env);
                    self.run_cmd_streaming(cmd, "kernels/cuda/build.sh", 54)?;
                }
                if out_lib.is_file() {
                    let _ = atomic_copy_file(&out_lib, &rel_dir.join("librad_cuda_ops.so"));
                }
                return Ok(());
            }

            let rocm_dir = repo_dir.join("kernels").join("rocm");
            let cuda_dir = repo_dir.join("kernels").join("cuda");
            let has_rocm = rocm_dir.join("librad_ops.so").is_file()
                || Path::new("/opt/rocm/bin/hipcc").is_file()
                || Path::new("/usr/bin/hipcc").is_file();
            let has_cuda = cuda_dir.join("librad_ops.so").is_file()
                || Path::new("/usr/local/cuda/bin/nvcc").is_file();
            let use_rocm = has_rocm && !cuda_dir.join("librad_ops.so").is_file();

            if use_rocm && rocm_dir.join("build.sh").is_file() {
                let out_lib = rocm_dir.join("librad_ops.so");
                let need = force_check || diff.contains("kernels/rocm/") || dir_has_newer_file(&rocm_dir, &out_lib);
                if need {
                    self.set_phase("building", "Rebuilding ROCm/HIP kernels...", 36);
                    self.push_log("$ bash kernels/rocm/build.sh");
                    let mut cmd = Command::new("bash");
                    cmd.arg("kernels/rocm/build.sh")
                        .current_dir(repo_dir)
                        .env("PATH", path_env);
                    self.run_cmd_streaming(cmd, "kernels/rocm/build.sh", 54)?;
                }
                if out_lib.is_file() {
                    let _ = atomic_copy_file(&out_lib, &rel_dir.join("librad_ops.so"));
                    let sub = rel_dir.join("lib").join("rocm");
                    if sub.is_dir() {
                        let _ = atomic_copy_file(&out_lib, &sub.join("librad_ops.so"));
                    }
                }
            } else if has_cuda && cuda_dir.join("build_rad_ops.sh").is_file() {
                let out_lib = cuda_dir.join("librad_ops.so");
                let need = force_check || diff.contains("kernels/cuda/") || dir_has_newer_file(&cuda_dir, &out_lib);
                if need {
                    self.set_phase("building", "Rebuilding CUDA kernels...", 36);
                    self.push_log("$ bash kernels/cuda/build_rad_ops.sh");
                    let mut cmd = Command::new("bash");
                    cmd.arg("kernels/cuda/build_rad_ops.sh")
                        .current_dir(repo_dir)
                        .env("PATH", path_env);
                    self.run_cmd_streaming(cmd, "kernels/cuda/build_rad_ops.sh", 54)?;
                }
                if out_lib.is_file() {
                    let _ = atomic_copy_file(&out_lib, &rel_dir.join("librad_ops.so"));
                    let sub = rel_dir.join("lib").join("cuda");
                    if sub.is_dir() {
                        let _ = atomic_copy_file(&out_lib, &sub.join("librad_ops.so"));
                    }
                }
            }
            return Ok(());
        }

        #[cfg(windows)]
        {
            let cuda_dir = repo_dir.join("kernels").join("cuda");
            let rocm_dir = repo_dir.join("kernels").join("rocm");
            let has_cuda = find_windows_cuda_bin().is_some() && cuda_dir.join("build_rad_ops.ps1").is_file();
            let has_rocm = find_windows_rocm_bin().is_some() && rocm_dir.join("build_win.ps1").is_file();
            let prefer_cuda = has_cuda && (cuda_dir.join("rad_ops.dll").is_file() || !rocm_dir.join("rad_ops.dll").is_file());

            if prefer_cuda {
                let out_dll = cuda_dir.join("rad_ops.dll");
                let need = force_check || diff.contains("kernels/cuda/") || dir_has_newer_file(&cuda_dir, &out_dll);
                if need {
                    if out_dll.is_file() {
                        let old = cuda_dir.join("rad_ops.dll.old");
                        let _ = std::fs::remove_file(&old);
                        let _ = std::fs::rename(&out_dll, &old);
                    }
                    self.set_phase("building", "Rebuilding Windows CUDA kernels...", 36);
                    let ps_script = cuda_dir.join("build_rad_ops.ps1");
                    let mut cmd = if let Some(vcvars) = find_windows_vcvars64() {
                        self.push_log(format!("$ vcvars64 && powershell -File {}", ps_script.display()));
                        build_windows_vcvars_ps_cmd(&vcvars, &ps_script)
                    } else {
                        self.push_log(format!("$ powershell -File {}", ps_script.display()));
                        let mut c = Command::new("powershell.exe");
                        c.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", &ps_script.to_string_lossy()]);
                        c
                    };
                    cmd.current_dir(repo_dir).env("PATH", path_env);
                    self.run_cmd_streaming(cmd, "kernels/cuda/build_rad_ops.ps1", 54)?;
                }
                if out_dll.is_file() {
                    atomic_copy_file(&out_dll, &rel_dir.join("rad_ops.dll"))?;
                    let sub = rel_dir.join("lib").join("cuda");
                    if sub.is_dir() {
                        let _ = atomic_copy_file(&out_dll, &sub.join("rad_ops.dll"));
                    }
                }
            } else if has_rocm {
                let out_dll = rocm_dir.join("rad_ops.dll");
                let need = force_check || diff.contains("kernels/rocm/") || dir_has_newer_file(&rocm_dir, &out_dll);
                if need {
                    if out_dll.is_file() {
                        let old = rocm_dir.join("rad_ops.dll.old");
                        let _ = std::fs::remove_file(&old);
                        let _ = std::fs::rename(&out_dll, &old);
                    }
                    self.set_phase("building", "Rebuilding Windows ROCm kernels...", 36);
                    let ps_script = rocm_dir.join("build_win.ps1");
                    self.push_log(format!("$ powershell -File {}", ps_script.display()));
                    let mut cmd = Command::new("powershell.exe");
                    cmd.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", &ps_script.to_string_lossy()])
                        .current_dir(repo_dir)
                        .env("PATH", path_env);
                    self.run_cmd_streaming(cmd, "kernels/rocm/build_win.ps1", 54)?;
                }
                if out_dll.is_file() {
                    atomic_copy_file(&out_dll, &rel_dir.join("rad_ops.dll"))?;
                    let sub = rel_dir.join("lib").join("rocm");
                    if sub.is_dir() {
                        let _ = atomic_copy_file(&out_dll, &sub.join("rad_ops.dll"));
                    }
                }
            }
            return Ok(());
        }

        #[allow(unreachable_code)]
        Ok(())
    }

    fn execute_update_pipeline(
        self: &Arc<Self>,
        repo_dir: &Path,
        _auto_restart: bool,
        force_reset: bool,
    ) -> Result<(), String> {
        let prev_head = run_cmd_capture(Some(repo_dir), "git", &["rev-parse", "HEAD"]).unwrap_or_default();

        self.set_phase("pulling", "Fetching latest commits from GitHub...", 14);
        self.push_log(format!("$ git fetch {DEFAULT_REPO_URL} main"));
        let fetch_out = run_cmd_capture(Some(repo_dir), "git", &["fetch", DEFAULT_REPO_URL, "main"])?;
        if !fetch_out.is_empty() {
            self.push_log(fetch_out);
        }

        self.set_phase("pulling", "Updating working tree to main...", 26);
        if force_reset {
            self.push_log("$ git checkout -B main FETCH_HEAD && git reset --hard FETCH_HEAD");
            let out = run_cmd_capture(Some(repo_dir), "git", &["checkout", "-B", "main", "FETCH_HEAD"])?;
            if !out.is_empty() {
                self.push_log(out);
            }
            let out2 = run_cmd_capture(Some(repo_dir), "git", &["reset", "--hard", "FETCH_HEAD"])?;
            if !out2.is_empty() {
                self.push_log(out2);
            }
        } else {
            self.push_log("$ git merge --ff-only FETCH_HEAD");
            match run_cmd_capture(Some(repo_dir), "git", &["merge", "--ff-only", "FETCH_HEAD"]) {
                Ok(out) => {
                    if !out.is_empty() {
                        for line in out.lines().take(24) {
                            self.push_log(line.to_string());
                        }
                    }
                }
                Err(e) => {
                    return Err(format!(
                        "git fast-forward failed (enable 'Force clean reset' to discard local changes): {e}"
                    ));
                }
            }
        }

        let new_head = run_cmd_capture(Some(repo_dir), "git", &["rev-parse", "HEAD"]).unwrap_or_default();
        let new_short: String = new_head.chars().take(7).collect();
        self.push_log(format!("Checked out HEAD: {new_short}"));

        let path_env = resolve_path_env();

        #[cfg(windows)]
        cleanup_stale_windows_old(repo_dir, &self.binary_name);

        self.rebuild_backend_kernels(repo_dir, &prev_head, &new_head, &path_env)?;

        self.set_phase(
            "building",
            &format!("Compiling release binary ({})...", self.binary_name),
            56,
        );
        let cargo_bin = resolve_cargo_bin();
        let target_dir = repo_dir.join("target");

        #[cfg(windows)]
        let swapped_exe: Option<(PathBuf, PathBuf)> = {
            let exe_path = target_dir.join("release").join(format!("{}.exe", self.binary_name));
            if exe_path.is_file() {
                let old_path = target_dir.join("release").join(format!("{}.exe.old", self.binary_name));
                let _ = std::fs::remove_file(&old_path);
                match std::fs::rename(&exe_path, &old_path) {
                    Ok(()) => {
                        self.push_log(format!("Staged running binary {} -> .old", exe_path.display()));
                        Some((exe_path, old_path))
                    }
                    Err(e) => {
                        self.push_log(format!("Warning: could not stage running exe: {e}"));
                        None
                    }
                }
            } else {
                None
            }
        };

        let mut cmd = Command::new(&cargo_bin);
        if self.binary_package == "rad-dsv41" {
            let manifest = repo_dir.join("crates").join("rad-dsv41").join("Cargo.toml");
            self.push_log(format!(
                "$ cargo build --release --manifest-path {} --target-dir {} --bin {}",
                manifest.display(),
                target_dir.display(),
                self.binary_name
            ));
            cmd.args([
                "build",
                "--release",
                "--manifest-path",
                &manifest.to_string_lossy(),
                "--target-dir",
                &target_dir.to_string_lossy(),
                "--bin",
                &self.binary_name,
            ]);
        } else {
            self.push_log(format!(
                "$ cargo build --release -p {} --bin {}",
                self.binary_package, self.binary_name
            ));
            cmd.args([
                "build",
                "--release",
                "-p",
                &self.binary_package,
                "--bin",
                &self.binary_name,
            ]);
        }
        cmd.current_dir(repo_dir).env("PATH", &path_env);

        let local_cargo_home = repo_dir.join(".cargo_home");
        if local_cargo_home.is_dir() {
            cmd.env("CARGO_HOME", &local_cargo_home);
        }

        let build_res = self.run_cmd_streaming(cmd, "cargo build", 94);

        #[cfg(windows)]
        if build_res.is_err() {
            if let Some((orig, old)) = swapped_exe {
                if !orig.is_file() && old.is_file() {
                    let _ = std::fs::rename(&old, &orig);
                }
            }
        }

        build_res?;

        self.set_phase("ready_to_restart", "Build succeeded — ready to restart", 96);
        self.push_log("Release build succeeded.");
        Ok(())
    }

    pub fn trigger_restart(&self) -> Result<Value, String> {
        let built_exe = self.repo_dir.as_ref().map(|rd| {
            let name = if cfg!(windows) {
                format!("{}.exe", self.binary_name)
            } else {
                self.binary_name.clone()
            };
            rd.join("target").join("release").join(name)
        });
        let exe = match built_exe {
            Some(p) if p.is_file() => p,
            _ => self
                .launch_exe
                .clone()
                .ok_or_else(|| "cannot determine current executable path".to_string())?,
        };
        let args = self.launch_args.clone();
        let cwd = std::env::current_dir().ok().or_else(|| self.repo_dir.clone());
        #[cfg(unix)]
        let rel_dir = self.repo_dir.as_ref().map(|rd| rd.join("target").join("release"));
        let cur_pid = std::process::id();

        self.push_log(format!("Scheduling restart of {}...", exe.display()));
        if let Ok(mut g) = self.inner.write() {
            g.job.status = "restarting".to_string();
            g.job.phase = "Restarting RAD server process...".to_string();
        }

        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(650));
            #[cfg(unix)]
            {
                let mut script = format!(
                    "i=0; while kill -0 {cur_pid} 2>/dev/null && [ $i -lt 60 ]; do sleep 0.25; i=$((i+1)); done; sleep 0.4; "
                );
                if let Some(ref rd) = rel_dir {
                    let rd_s = shell_escape(&rd.to_string_lossy());
                    #[cfg(target_os = "macos")]
                    {
                        script.push_str(&format!("export DYLD_LIBRARY_PATH={rd_s}:${{DYLD_LIBRARY_PATH:-}}; "));
                    }
                    #[cfg(not(target_os = "macos"))]
                    {
                        let kcuda = rd.parent().and_then(|p| p.parent()).map(|r| r.join("kernels").join("cuda"));
                        let extra = if let Some(ref kc) = kcuda {
                            format!("{}:/opt/rocm/lib:/usr/local/cuda/lib64", shell_escape(&kc.to_string_lossy()))
                        } else {
                            "/opt/rocm/lib:/usr/local/cuda/lib64".to_string()
                        };
                        script.push_str(&format!("export LD_LIBRARY_PATH={rd_s}:{extra}:${{LD_LIBRARY_PATH:-}}; "));
                    }
                }
                script.push_str("exec ");
                script.push_str(&shell_escape(&exe.to_string_lossy()));
                for a in &args {
                    script.push(' ');
                    script.push_str(&shell_escape(a));
                }
                let mut cmd = Command::new("/bin/sh");
                cmd.args(["-c", &format!("nohup /bin/sh -c {} >/dev/null 2>&1 &", shell_escape(&script))])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null());
                if let Some(ref d) = cwd {
                    cmd.current_dir(d);
                }
                let _ = cmd.spawn();
                std::thread::sleep(std::time::Duration::from_millis(150));
                std::process::exit(0);
            }
            #[cfg(windows)]
            {
                let exe_q = ps_single_quote(&exe.to_string_lossy());
                let wd_q = cwd
                    .as_ref()
                    .map(|d| ps_single_quote(&d.to_string_lossy()))
                    .unwrap_or_else(|| ps_single_quote("."));
                let start_cmd = if args.is_empty() {
                    format!("Start-Process -FilePath {exe_q} -WorkingDirectory {wd_q} -WindowStyle Hidden")
                } else {
                    let items: Vec<String> = args.iter().map(|a| ps_start_process_arg(a)).collect();
                    format!(
                        "Start-Process -FilePath {exe_q} -ArgumentList @({}) -WorkingDirectory {wd_q} -WindowStyle Hidden",
                        items.join(", ")
                    )
                };
                let ps = format!(
                    "Wait-Process -Id {cur_pid} -Timeout 15 -ErrorAction SilentlyContinue; Start-Sleep -Milliseconds 700; {start_cmd}"
                );
                if spawn_windows_detached_ps(&ps).is_ok() {
                    std::thread::sleep(std::time::Duration::from_millis(250));
                    std::process::exit(0);
                }
            }
        });

        Ok(json!({
            "ok": true,
            "message": "Restart scheduled — reconnecting in a few seconds"
        }))
    }
}

#[cfg(unix)]
fn shell_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn updater_initializes_and_snapshots() {
        let mgr = UpdateManager::new("0.98.3", "rad-serve", "rad");
        let snap = mgr.snapshot_json();
        assert_eq!(snap["info"]["current_version"], "0.98.3");
        assert_eq!(snap["info"]["repo"], "metaspartan/RAD");
        assert_eq!(snap["job"]["status"], "idle");
        assert_eq!(snap["running"], false);
    }

    #[cfg(windows)]
    #[test]
    fn windows_detached_restart_spawns_cleanly() {
        assert!(spawn_windows_detached_ps("exit 0").is_ok());
        assert_eq!(ps_start_process_arg("--port"), "'--port'");
        assert_eq!(ps_start_process_arg("C:\\My Models\\a.gguf"), "'\"C:\\My Models\\a.gguf\"'");
    }

    #[cfg(windows)]
    #[test]
    fn windows_vcvars_cmd_handles_spaces_in_paths() {
        let dir = std::env::temp_dir().join(format!("rad updater test {}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let bat = dir.join("fake vcvars.bat");
        let ps1 = dir.join("fake build.ps1");
        std::fs::write(&bat, "@echo off\r\nset RAD_VCVARS_TEST=ok123\r\n").unwrap();
        std::fs::write(&ps1, "Write-Output $env:RAD_VCVARS_TEST\r\n").unwrap();
        let out = build_windows_vcvars_ps_cmd(&bat, &ps1).output().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "ok123");
    }
}
