use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

const DEFAULT_REPO_OWNER: &str = "metaspartan";
const DEFAULT_REPO_NAME: &str = "RAD";
const MAX_LOG_LINES: usize = 160;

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
}

pub struct UpdateManager {
    inner: RwLock<UpdaterInner>,
    repo_dir: Option<PathBuf>,
    binary_package: String,
    binary_name: String,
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
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.as_path();
        while let Some(parent) = cur.parent() {
            if is_rad_repo(parent) {
                return Some(parent.to_path_buf());
            }
            cur = parent;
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
    let raw = run_cmd_capture(
        None,
        "curl",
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
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(home).join(".cargo").join("bin").join("cargo");
        if p.is_file() {
            return p.to_string_lossy().into_owned();
        }
    }
    "cargo".to_string()
}

fn resolve_path_env() -> String {
    let cur = std::env::var("PATH").unwrap_or_default();
    if let Ok(home) = std::env::var("HOME") {
        let cargo_bin = format!("{home}/.cargo/bin");
        if !cur.contains(&cargo_bin) {
            return if cur.is_empty() {
                cargo_bin
            } else {
                format!("{cargo_bin}:{cur}")
            };
        }
    }
    cur
}

impl UpdateManager {
    pub fn new(current_version: impl Into<String>, binary_package: impl Into<String>, binary_name: impl Into<String>) -> Arc<Self> {
        let repo_dir = detect_repo_dir();
        let (short, full, branch, dirty) = local_git_commit(repo_dir.as_deref());
        let launch_exe = std::env::current_exe().ok();
        let launch_args: Vec<String> = std::env::args().skip(1).collect();
        let pkg = binary_package.into();
        let bin = binary_name.into();
        let info = UpdateCheckInfo {
            repo: format!("{DEFAULT_REPO_OWNER}/{DEFAULT_REPO_NAME}"),
            branch,
            current_version: current_version.into(),
            current_commit: short,
            current_commit_full: full,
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
            }),
            repo_dir,
            binary_package: pkg,
            binary_name: bin,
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
        let (short, full, branch, dirty) = local_git_commit(repo_dir.as_deref());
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
                    match run_cmd_capture(Some(dir), "git", &["ls-remote", "origin", "refs/heads/main"]) {
                        Ok(line) => {
                            if let Some(sha) = line.split_whitespace().next() {
                                latest_full = sha.to_string();
                                latest_short = sha.chars().take(7).collect();
                                latest_msg = "Verified via git ls-remote origin/main".to_string();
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
        if !full.is_empty() && !latest_full.is_empty() {
            if full == latest_full {
                commits_behind = Some(0);
            } else {
                let cmp_url = format!("https://api.github.com/repos/{repo_slug}/compare/{full}...{latest_full}");
                if let Ok(cv) = fetch_github_json(&cmp_url) {
                    if let Some(ab) = cv.get("ahead_by").and_then(|n| n.as_u64()) {
                        commits_behind = Some(ab);
                    }
                }
            }
        }

        let update_available = if !full.is_empty() && !latest_full.is_empty() {
            full != latest_full && commits_behind.map(|b| b > 0).unwrap_or(true)
        } else {
            false
        };

        if let Ok(mut g) = self.inner.write() {
            g.info.current_commit = short;
            g.info.current_commit_full = full;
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
                progress_pct: 10,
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
                        g.info.current_commit = short.clone();
                        g.info.current_commit_full = full.clone();
                        g.info.branch = branch;
                        g.info.git_dirty = dirty;
                        if !g.info.latest_commit_full.is_empty() && g.info.latest_commit_full == full {
                            g.info.update_available = false;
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
                        let _ = mgr.trigger_restart();
                    }
                }
                Err(e) => {
                    mgr.push_log(format!("ERROR: {e}"));
                    if let Ok(mut g) = mgr.inner.write() {
                        g.running = false;
                        g.job.status = "error".to_string();
                        g.job.phase = "Update failed".to_string();
                        g.job.error = Some(e);
                        g.job.finished_at_unix = now_unix();
                    }
                }
            }
        });
        Ok(self.snapshot_json())
    }

    fn execute_update_pipeline(&self, repo_dir: &Path, _auto_restart: bool, force_reset: bool) -> Result<(), String> {
        let prev_head = run_cmd_capture(Some(repo_dir), "git", &["rev-parse", "HEAD"]).unwrap_or_default();

        self.set_phase("pulling", "git fetch origin main", 18);
        self.push_log("$ git fetch origin main");
        let fetch_out = run_cmd_capture(Some(repo_dir), "git", &["fetch", "origin", "main"])?;
        if !fetch_out.is_empty() {
            self.push_log(fetch_out);
        }

        self.set_phase("pulling", "Updating working tree from origin/main", 32);
        if force_reset {
            self.push_log("$ git reset --hard origin/main");
            let out = run_cmd_capture(Some(repo_dir), "git", &["reset", "--hard", "origin/main"])?;
            if !out.is_empty() {
                self.push_log(out);
            }
        } else {
            self.push_log("$ git pull --ff-only origin main");
            let out = run_cmd_capture(Some(repo_dir), "git", &["pull", "--ff-only", "origin", "main"])?;
            if !out.is_empty() {
                self.push_log(out);
            }
        }

        let new_head = run_cmd_capture(Some(repo_dir), "git", &["rev-parse", "--short", "HEAD"]).unwrap_or_default();
        self.push_log(format!("Checked out HEAD: {new_head}"));

        #[cfg(target_os = "macos")]
        {
            let diff = if !prev_head.is_empty() {
                run_cmd_capture(Some(repo_dir), "git", &["diff", "--name-only", &prev_head, "HEAD"]).unwrap_or_default()
            } else {
                String::new()
            };
            if diff.contains("kernels/metal/") && repo_dir.join("kernels/metal/build.sh").is_file() {
                self.set_phase("building", "Rebuilding Metal 4 kernels...", 45);
                self.push_log("$ bash kernels/metal/build.sh");
                let out = run_cmd_capture(Some(repo_dir), "bash", &["kernels/metal/build.sh"])?;
                for l in out.lines().rev().take(12).collect::<Vec<_>>().into_iter().rev() {
                    self.push_log(l.to_string());
                }
            }
        }

        #[cfg(not(target_os = "macos"))]
        let _ = prev_head;

        self.set_phase(
            "building",
            &format!("Compiling release binary ({})...", self.binary_name),
            55,
        );
        let cargo_bin = resolve_cargo_bin();
        let path_env = resolve_path_env();
        self.push_log(format!(
            "$ cargo build --release -p {} --bin {}",
            self.binary_package, self.binary_name
        ));

        let mut cmd = Command::new(&cargo_bin);
        cmd.args([
            "build",
            "--release",
            "-p",
            &self.binary_package,
            "--bin",
            &self.binary_name,
        ])
        .current_dir(repo_dir)
        .env("PATH", &path_env)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

        let local_cargo_home = repo_dir.join(".cargo_home");
        if local_cargo_home.is_dir() {
            cmd.env("CARGO_HOME", &local_cargo_home);
        }

        let output = cmd.output().map_err(|e| format!("failed to invoke cargo: {e}"))?;
        let stderr_str = String::from_utf8_lossy(&output.stderr);
        for l in stderr_str.lines() {
            let t = l.trim();
            if !t.is_empty() {
                self.push_log(t.to_string());
            }
        }
        if !output.status.success() {
            return Err(format!("cargo build failed with status {}", output.status));
        }

        self.set_phase("ready_to_restart", "Build succeeded — ready to restart", 96);
        self.push_log("Release build succeeded.");
        Ok(())
    }

    pub fn trigger_restart(&self) -> Result<Value, String> {
        let exe = self
            .launch_exe
            .clone()
            .ok_or_else(|| "cannot determine current executable path".to_string())?;
        let args = self.launch_args.clone();
        let cwd = std::env::current_dir().ok();

        self.push_log(format!("Scheduling restart of {}...", exe.display()));
        if let Ok(mut g) = self.inner.write() {
            g.job.status = "restarting".to_string();
            g.job.phase = "Restarting RAD server process...".to_string();
        }

        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(650));
            #[cfg(unix)]
            {
                let mut script = String::from("sleep 1; exec ");
                script.push_str(&shell_escape(&exe.to_string_lossy()));
                for a in &args {
                    script.push(' ');
                    script.push_str(&shell_escape(a));
                }
                let mut cmd = Command::new("/bin/sh");
                cmd.args(["-c", &script])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null());
                if let Some(ref d) = cwd {
                    cmd.current_dir(d);
                }
                let _ = cmd.spawn();
                std::process::exit(0);
            }
            #[cfg(windows)]
            {
                let mut cmd = Command::new(&exe);
                cmd.args(&args)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null());
                if let Some(ref d) = cwd {
                    cmd.current_dir(d);
                }
                let _ = cmd.spawn();
                std::process::exit(0);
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
        let mgr = UpdateManager::new("0.90.0", "rad-serve", "rad");
        let snap = mgr.snapshot_json();
        assert_eq!(snap["info"]["current_version"], "0.90.0");
        assert_eq!(snap["info"]["repo"], "metaspartan/RAD");
        assert_eq!(snap["job"]["status"], "idle");
        assert_eq!(snap["running"], false);
    }
}
