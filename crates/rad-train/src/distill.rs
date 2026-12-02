use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use crate::dataset::{save_jsonl, TrainExample, TrainMessage};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TeacherConfig {
    pub endpoint: String,
    pub model: String,
    pub api_key: Option<String>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub concurrency: usize,
    pub enable_thinking: bool,
    pub system_prompt: Option<String>,
}

impl Default for TeacherConfig {
    fn default() -> Self {
        Self {
            endpoint: "http://127.0.0.1:8888/v1".to_string(),
            model: "deepseek-v4-flash-vision-exp".to_string(),
            api_key: None,
            max_tokens: 512,
            temperature: 0.0,
            concurrency: 4,
            enable_thinking: false,
            system_prompt: Some("You are an expert software engineer. Give concise, exact, self-contained answers and clean code.".to_string()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillStats {
    pub total_prompts: usize,
    pub succeeded: usize,
    pub failed: usize,
    pub total_chars: usize,
    pub elapsed_secs: f64,
    pub avg_latency_ms: f64,
}

pub fn http_post_json(url: &str, api_key: Option<&str>, body: &str, timeout_secs: u64) -> Result<String> {
    if url.starts_with("http://") {
        let rest = &url[7..];
        let (host_port, path) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, "/"),
        };
        let mut stream = TcpStream::connect(host_port)?;
        stream.set_read_timeout(Some(Duration::from_secs(timeout_secs)))?;
        stream.set_write_timeout(Some(Duration::from_secs(30)))?;
        let mut req = format!(
            "POST {path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            body.len()
        );
        if let Some(k) = api_key {
            if !k.is_empty() {
                req.push_str(&format!("Authorization: Bearer {k}\r\n"));
            }
        }
        req.push_str("\r\n");
        req.push_str(body);
        stream.write_all(req.as_bytes())?;
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw)?;
        let text = String::from_utf8_lossy(&raw);
        let Some(sep) = text.find("\r\n\r\n") else {
            return Err(anyhow!("malformed HTTP response from {url}"));
        };
        let hdr = &text[..sep];
        let payload = &text[sep + 4..];
        if hdr.to_ascii_lowercase().contains("transfer-encoding: chunked") {
            return Ok(decode_chunked(payload));
        }
        return Ok(payload.to_string());
    }
    let mut cmd = Command::new("curl");
    cmd.args(["-sS", "--max-time", &timeout_secs.to_string(), "-X", "POST", url, "-H", "Content-Type: application/json"]);
    if let Some(k) = api_key {
        if !k.is_empty() {
            cmd.args(["-H", &format!("Authorization: Bearer {k}")]);
        }
    }
    cmd.args(["-d", body]);
    let out = cmd.output()?;
    if !out.status.success() {
        return Err(anyhow!("curl failed: {}", String::from_utf8_lossy(&out.stderr)));
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

fn decode_chunked(s: &str) -> String {
    let mut out = String::new();
    let mut rem = s;
    while let Some(pos) = rem.find("\r\n") {
        let len_hex = rem[..pos].trim().split(';').next().unwrap_or("");
        let Ok(n) = usize::from_str_radix(len_hex, 16) else {
            break;
        };
        if n == 0 {
            break;
        }
        let after = &rem[pos + 2..];
        if after.len() < n {
            out.push_str(after);
            break;
        }
        out.push_str(&after[..n]);
        rem = after[n..].strip_prefix("\r\n").unwrap_or(&after[n..]);
    }
    out
}

pub fn query_teacher_once(cfg: &TeacherConfig, prompt: &str) -> Result<String> {
    let base = cfg.endpoint.trim_end_matches('/');
    let url = if base.ends_with("/chat/completions") {
        base.to_string()
    } else {
        format!("{base}/chat/completions")
    };
    let mut messages = Vec::new();
    if let Some(ref sys) = cfg.system_prompt {
        if !sys.is_empty() {
            messages.push(serde_json::json!({"role": "system", "content": sys}));
        }
    }
    messages.push(serde_json::json!({"role": "user", "content": prompt}));
    let body = serde_json::json!({
        "model": cfg.model,
        "messages": messages,
        "max_tokens": cfg.max_tokens,
        "temperature": cfg.temperature,
        "stream": false,
        "chat_template_kwargs": { "enable_thinking": cfg.enable_thinking }
    })
    .to_string();
    let resp = http_post_json(&url, cfg.api_key.as_deref(), &body, 180)?;
    let v: serde_json::Value = serde_json::from_str(&resp)
        .map_err(|e| anyhow!("invalid teacher JSON ({e}): {}", &resp[..resp.len().min(200)]))?;
    if let Some(err) = v.get("error") {
        return Err(anyhow!("teacher API error: {err}"));
    }
    let content = v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .trim()
        .to_string();
    if content.is_empty() {
        return Err(anyhow!("empty completion from teacher"));
    }
    Ok(content)
}

pub fn distill_from_teacher(
    cfg: &TeacherConfig,
    prompts: &[String],
    out_jsonl: &std::path::Path,
) -> Result<(Vec<TrainExample>, DistillStats)> {
    let t0 = Instant::now();
    let next_idx = Arc::new(Mutex::new(0usize));
    let results: Arc<Mutex<Vec<(usize, Option<(TrainExample, f64)>)>>> =
        Arc::new(Mutex::new(Vec::with_capacity(prompts.len())));
    let n_workers = cfg.concurrency.max(1).min(prompts.len().max(1));

    std::thread::scope(|scope| {
        for _ in 0..n_workers {
            let next_idx = Arc::clone(&next_idx);
            let results = Arc::clone(&results);
            scope.spawn(move || loop {
                let idx = {
                    let mut guard = next_idx.lock().unwrap();
                    if *guard >= prompts.len() {
                        break;
                    }
                    let i = *guard;
                    *guard += 1;
                    i
                };
                let t_req = Instant::now();
                let item = match query_teacher_once(cfg, &prompts[idx]) {
                    Ok(ans) => {
                        let ex = TrainExample {
                            messages: vec![
                                TrainMessage { role: "user".into(), content: prompts[idx].clone() },
                                TrainMessage { role: "assistant".into(), content: ans },
                            ],
                            prompt: None,
                            completion: None,
                            teacher: Some(cfg.model.clone()),
                        };
                        Some((ex, t_req.elapsed().as_secs_f64() * 1000.0))
                    }
                    Err(e) => {
                        eprintln!("[distill] prompt {idx} failed: {e}");
                        None
                    }
                };
                results.lock().unwrap().push((idx, item));
            });
        }
    });

    let mut collected = Arc::try_unwrap(results).unwrap().into_inner().unwrap();
    collected.sort_by_key(|(i, _)| *i);
    let mut examples = Vec::new();
    let mut lat_sum = 0.0f64;
    let mut total_chars = 0usize;
    let mut failed = 0usize;
    for (_, item) in collected {
        match item {
            Some((ex, ms)) => {
                total_chars += ex.messages.last().map(|m| m.content.len()).unwrap_or(0);
                lat_sum += ms;
                examples.push(ex);
            }
            None => failed += 1,
        }
    }
    if !examples.is_empty() {
        save_jsonl(out_jsonl, &examples)?;
    }
    let succeeded = examples.len();
    let stats = DistillStats {
        total_prompts: prompts.len(),
        succeeded,
        failed,
        total_chars,
        elapsed_secs: t0.elapsed().as_secs_f64(),
        avg_latency_ms: if succeeded > 0 { lat_sum / succeeded as f64 } else { 0.0 },
    };
    Ok((examples, stats))
}
