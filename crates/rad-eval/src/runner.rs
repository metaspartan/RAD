use anyhow::{anyhow, Result};
use rad_core::{InklingEngine, Tokenizer};
use rad_train::http_post_json;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;
use std::time::Instant;
use crate::suites::{EvalTask, TaskKind};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskOutcome {
    pub id: String,
    pub suite: String,
    pub passed: bool,
    pub ttft_ms: f64,
    pub decode_tok_s: f64,
    pub gen_tokens: usize,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuiteSummary {
    pub suite: String,
    pub passed: usize,
    pub total: usize,
    pub pass_at_1: f64,
    pub avg_ttft_ms: f64,
    pub avg_tok_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReport {
    pub label: String,
    pub total_passed: usize,
    pub total_tasks: usize,
    pub overall_pass_at_1: f64,
    pub avg_ttft_ms: f64,
    pub avg_tok_s: f64,
    pub suites: Vec<SuiteSummary>,
    pub tasks: Vec<TaskOutcome>,
}

impl EvalReport {
    pub fn to_markdown(&self) -> String {
        let mut s = format!(
            "### RAD Eval Report: `{}`\n\n| Suite | Passed | Pass@1 | Avg TTFT | Avg Decode |\n|---|---:|---:|---:|---:|\n",
            self.label
        );
        for st in &self.suites {
            s.push_str(&format!(
                "| {} | {}/{} | {:.1}% | {:.1} ms | {:.1} tok/s |\n",
                st.suite,
                st.passed,
                st.total,
                st.pass_at_1 * 100.0,
                st.avg_ttft_ms,
                st.avg_tok_s
            ));
        }
        s.push_str(&format!(
            "| **Overall** | **{}/{}** | **{:.1}%** | **{:.1} ms** | **{:.1} tok/s** |\n",
            self.total_passed,
            self.total_tasks,
            self.overall_pass_at_1 * 100.0,
            self.avg_ttft_ms,
            self.avg_tok_s
        ));
        s
    }
}

pub trait EvalGenerator {
    fn generate(&mut self, prompt: &str, max_tokens: usize) -> Result<(String, f64, f64, usize)>;
}

pub struct RemoteEndpointGen {
    pub endpoint: String,
    pub model: String,
    pub api_key: Option<String>,
    pub enable_thinking: bool,
}

impl EvalGenerator for RemoteEndpointGen {
    fn generate(&mut self, prompt: &str, max_tokens: usize) -> Result<(String, f64, f64, usize)> {
        let base = self.endpoint.trim_end_matches('/');
        let url = if base.ends_with("/chat/completions") {
            base.to_string()
        } else {
            format!("{base}/chat/completions")
        };
        let body = serde_json::json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": "Follow instructions precisely. When asked for code or bash scripts, output clean executable code."},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": false,
            "chat_template_kwargs": { "enable_thinking": self.enable_thinking }
        })
        .to_string();
        let t0 = Instant::now();
        let resp = http_post_json(&url, self.api_key.as_deref(), &body, 180)?;
        let elapsed = t0.elapsed().as_secs_f64();
        let v: serde_json::Value = serde_json::from_str(&resp)?;
        let content = v["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .to_string();
        let toks = v["usage"]["completion_tokens"]
            .as_u64()
            .unwrap_or((content.len() / 4).max(1) as u64) as usize;
        let tok_s = toks as f64 / elapsed.max(1e-6);
        Ok((content, elapsed * 1000.0, tok_s, toks))
    }
}

pub struct LocalInklingGen<'a> {
    pub engine: &'a mut InklingEngine,
    pub tokenizer: &'a Tokenizer,
}

impl<'a> EvalGenerator for LocalInklingGen<'a> {
    fn generate(&mut self, prompt: &str, max_tokens: usize) -> Result<(String, f64, f64, usize)> {
        let formatted = format!(
            "<|startoftext|><|start|>system<|message|>Follow instructions precisely. When asked for code or bash scripts, output clean executable code.<|end|><|start|>user<|message|>{prompt}<|end|><|start|>assistant<|channel|>final<|message|>"
        );
        let enc = self.tokenizer.encode(formatted, false).map_err(|e| anyhow!("{e}"))?;
        let ids: Vec<i32> = enc.get_ids().iter().map(|&x| x as i32).collect();
        self.engine.reset_seq(0)?;
        let t_pre = Instant::now();
        let (mut tok, _) = self.engine.prefill_seq(0, &ids)?;
        let ttft_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let stop_ids: Vec<i32> = ["<|return|>", "<|end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|s| self.tokenizer.token_to_id(s).map(|id| id as i32))
            .collect();
        let t_dec = Instant::now();
        let mut gen_ids: Vec<u32> = Vec::with_capacity(max_tokens);
        while gen_ids.len() < max_tokens {
            if tok == 200006 || tok == 200008 || tok == 200002 || stop_ids.contains(&tok) {
                break;
            }
            gen_ids.push(tok as u32);
            if gen_ids.len() >= max_tokens {
                break;
            }
            tok = self.engine.step(tok)?;
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let mut text = self.tokenizer.decode(&gen_ids, true).unwrap_or_default();
        if let Some(p) = text.find("<|return|>") {
            text.truncate(p);
        }
        if let Some(p) = text.find("<|end|>") {
            text.truncate(p);
        }
        let tok_s = gen_ids.len() as f64 / dec_s.max(1e-6);
        Ok((text, ttft_ms, tok_s, gen_ids.len()))
    }
}

pub fn extract_code_block(text: &str, preferred_langs: &[&str]) -> String {
    let mut blocks: Vec<(String, String)> = Vec::new();
    let mut rem = text;
    while let Some(s) = rem.find("```") {
        let after = &rem[s + 3..];
        let Some(nl) = after.find('\n') else { break };
        let lang = after[..nl].trim().to_ascii_lowercase();
        let body_start = &after[nl + 1..];
        let Some(end) = body_start.find("```") else {
            blocks.push((lang, body_start.trim().to_string()));
            break;
        };
        blocks.push((lang, body_start[..end].trim().to_string()));
        rem = &body_start[end + 3..];
    }
    for pl in preferred_langs {
        if let Some((_, code)) = blocks.iter().find(|(l, _)| l == pl) {
            return code.clone();
        }
    }
    if let Some((_, code)) = blocks.first() {
        return code.clone();
    }
    text.trim().to_string()
}

fn find_python() -> &'static str {
    if Command::new("python3").arg("--version").output().is_ok() {
        "python3"
    } else {
        "python"
    }
}

fn eval_single_task(task: &EvalTask, response: &str) -> (bool, String) {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let work_dir = std::env::temp_dir().join(format!("rad_eval_{}_{}", std::process::id(), ts));
    let _ = std::fs::create_dir_all(&work_dir);

    let res = match &task.spec {
        TaskKind::HumanEval { tests, .. } => {
            let code = extract_code_block(response, &["python", "py"]);
            let full = format!("{code}\n\n{tests}\nprint('RAD_EVAL_OK')\n");
            let py_path = work_dir.join("solution.py");
            if std::fs::write(&py_path, &full).is_err() {
                (false, "failed to write solution.py".into())
            } else {
                match Command::new(find_python()).arg(&py_path).current_dir(&work_dir).output() {
                    Ok(out) => {
                        let ok = out.status.success() && String::from_utf8_lossy(&out.stdout).contains("RAD_EVAL_OK");
                        let msg = if ok {
                            "ok".into()
                        } else {
                            String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or("test failed").to_string()
                        };
                        (ok, msg)
                    }
                    Err(e) => (false, format!("python exec failed: {e}")),
                }
            }
        }
        TaskKind::TerminalBench { setup_files, verify_script } => {
            for (rel, content) in setup_files {
                let p = work_dir.join(rel);
                if let Some(parent) = p.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::write(p, content);
            }
            let script = extract_code_block(response, &["bash", "sh", "shell"]);
            let sh_path = work_dir.join("run.sh");
            let _ = std::fs::write(&sh_path, &script);
            let run = Command::new("bash").arg(&sh_path).current_dir(&work_dir).output();
            match run {
                Ok(_) => match Command::new("bash").args(["-c", verify_script]).current_dir(&work_dir).output() {
                    Ok(v) if v.status.success() => (true, "verified".into()),
                    Ok(v) => (false, format!("verify exit={:?} {}", v.status.code(), String::from_utf8_lossy(&v.stderr).trim())),
                    Err(e) => (false, format!("verify err: {e}")),
                },
                Err(e) => (false, format!("bash exec err: {e}")),
            }
        }
        TaskKind::SweBench { repo_files, target_file, test_cmd } => {
            for (rel, content) in repo_files {
                let p = work_dir.join(rel);
                if let Some(parent) = p.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::write(p, content);
            }
            let fixed = extract_code_block(response, &["python", "py"]);
            let _ = std::fs::write(work_dir.join(target_file), &fixed);
            let parts: Vec<&str> = test_cmd.split_whitespace().collect();
            let bin = if parts.first() == Some(&"python3") { find_python() } else { parts.first().copied().unwrap_or("python3") };
            match Command::new(bin).args(&parts[1..]).current_dir(&work_dir).output() {
                Ok(out) if out.status.success() => (true, "resolved".into()),
                Ok(out) => (false, String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or("test failed").to_string()),
                Err(e) => (false, format!("test exec err: {e}")),
            }
        }
        TaskKind::Math { expected } => {
            let exp_clean = expected.trim().replace(',', "");
            let mut found = None;
            for line in response.lines().rev() {
                if let Some(pos) = line.to_ascii_uppercase().find("FINAL:") {
                    let tail = line[pos + 6..].trim();
                    let num: String = tail
                        .chars()
                        .skip_while(|c| !c.is_ascii_digit() && *c != '-')
                        .take_while(|c| c.is_ascii_digit() || *c == ',' || *c == '-')
                        .filter(|c| *c != ',')
                        .collect();
                    if !num.is_empty() && num != "-" {
                        found = Some(num);
                        break;
                    }
                }
            }
            let ok = if let Some(ref f) = found {
                f == &exp_clean
            } else {
                let mut last_num = String::new();
                let mut cur = String::new();
                for ch in response.chars() {
                    if ch.is_ascii_digit() || (ch == '-' && cur.is_empty()) {
                        cur.push(ch);
                    } else if !cur.is_empty() && cur != "-" {
                        last_num = cur.clone();
                        cur.clear();
                    } else {
                        cur.clear();
                    }
                }
                if !cur.is_empty() && cur != "-" {
                    last_num = cur;
                }
                last_num == exp_clean
            };
            (ok, format!("expected={exp_clean} parsed={:?}", found))
        }
    };

    let _ = std::fs::remove_dir_all(&work_dir);
    res
}

pub fn run_eval(
    label: &str,
    gen: &mut dyn EvalGenerator,
    tasks: &[EvalTask],
    max_tokens: usize,
) -> Result<EvalReport> {
    let mut outcomes = Vec::with_capacity(tasks.len());
    let mut by_suite: BTreeMap<String, Vec<usize>> = BTreeMap::new();

    for (idx, task) in tasks.iter().enumerate() {
        let (resp, ttft_ms, tok_s, n_tok) = match gen.generate(&task.prompt, max_tokens) {
            Ok(v) => v,
            Err(e) => (String::new(), 0.0, 0.0, 0) .tap_err(&task.id, &e),
        };
        let (passed, detail) = if resp.is_empty() {
            (false, "generation error".into())
        } else {
            eval_single_task(task, &resp)
        };
        eprintln!(
            "[eval] {:26} {:6} ttft={:6.1}ms tok/s={:5.1} ({detail})",
            task.id,
            if passed { "PASS" } else { "FAIL" },
            ttft_ms,
            tok_s
        );
        by_suite.entry(task.suite.clone()).or_default().push(idx);
        outcomes.push(TaskOutcome {
            id: task.id.clone(),
            suite: task.suite.clone(),
            passed,
            ttft_ms,
            decode_tok_s: tok_s,
            gen_tokens: n_tok,
            detail,
        });
    }

    let mut suites = Vec::new();
    for (name, idxs) in by_suite {
        let total = idxs.len();
        let passed = idxs.iter().filter(|&&i| outcomes[i].passed).count();
        let avg_ttft = idxs.iter().map(|&i| outcomes[i].ttft_ms).sum::<f64>() / total.max(1) as f64;
        let avg_tps = idxs.iter().map(|&i| outcomes[i].decode_tok_s).sum::<f64>() / total.max(1) as f64;
        suites.push(SuiteSummary {
            suite: name,
            passed,
            total,
            pass_at_1: passed as f64 / total.max(1) as f64,
            avg_ttft_ms: avg_ttft,
            avg_tok_s: avg_tps,
        });
    }
    let total_tasks = outcomes.len();
    let total_passed = outcomes.iter().filter(|o| o.passed).count();
    let avg_ttft_ms = outcomes.iter().map(|o| o.ttft_ms).sum::<f64>() / total_tasks.max(1) as f64;
    let avg_tok_s = outcomes.iter().map(|o| o.decode_tok_s).sum::<f64>() / total_tasks.max(1) as f64;

    Ok(EvalReport {
        label: label.to_string(),
        total_passed,
        total_tasks,
        overall_pass_at_1: total_passed as f64 / total_tasks.max(1) as f64,
        avg_ttft_ms,
        avg_tok_s,
        suites,
        tasks: outcomes,
    })
}

trait TapErr {
    fn tap_err(self, id: &str, e: &anyhow::Error) -> Self;
}
impl TapErr for (String, f64, f64, usize) {
    fn tap_err(self, id: &str, e: &anyhow::Error) -> Self {
        eprintln!("[eval] {id} generation failed: {e}");
        self
    }
}

pub fn save_report_json(report: &EvalReport, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(path, serde_json::to_string_pretty(report)?)?;
    Ok(())
}
