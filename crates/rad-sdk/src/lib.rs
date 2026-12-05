pub mod capi;

pub use rad_core::{InklingConfig, InklingEngine, LoraGpuAdapter, LoraMetadata, LoraWeights, Tokenizer};
pub use rad_eval::{
    run_eval, save_report_json, tasks_for_suites, EvalGenerator, EvalReport, EvalTask,
    LocalInklingGen, RemoteEndpointGen, SuiteSummary, TaskKind, TaskOutcome,
};
pub use rad_train::{
    builtin_distill_prompts, distill_from_teacher, load_jsonl, save_jsonl, train_lora_inkling,
    DistillStats, TeacherConfig, TrainConfig, TrainExample, TrainMessage, TrainReport,
};

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub enable_thinking: bool,
}

impl ChatRequest {
    pub fn user(prompt: impl Into<String>) -> Self {
        Self {
            messages: vec![ChatMessage {
                role: "user".into(),
                content: prompt.into(),
            }],
            max_tokens: 512,
            temperature: 0.0,
            enable_thinking: false,
        }
    }

    pub fn with_system(mut self, sys: impl Into<String>) -> Self {
        self.messages.insert(
            0,
            ChatMessage {
                role: "system".into(),
                content: sys.into(),
            },
        );
        self
    }

    pub fn with_max_tokens(mut self, n: usize) -> Self {
        self.max_tokens = n;
        self
    }

    pub fn with_temperature(mut self, t: f32) -> Self {
        self.temperature = t;
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub content: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub ttft_ms: f64,
    pub decode_tok_s: f64,
}

pub struct LocalEngineBuilder {
    model_path: PathBuf,
    tokenizer_path: Option<PathBuf>,
    lora_path: Option<PathBuf>,
    max_ctx: usize,
    max_seqs: usize,
}

impl LocalEngineBuilder {
    pub fn new(model_path: impl AsRef<Path>) -> Self {
        Self {
            model_path: model_path.as_ref().to_path_buf(),
            tokenizer_path: None,
            lora_path: None,
            max_ctx: 8192,
            max_seqs: 4,
        }
    }

    pub fn with_tokenizer(mut self, p: impl AsRef<Path>) -> Self {
        self.tokenizer_path = Some(p.as_ref().to_path_buf());
        self
    }

    pub fn with_lora(mut self, p: impl AsRef<Path>) -> Self {
        self.lora_path = Some(p.as_ref().to_path_buf());
        self
    }

    pub fn with_max_ctx(mut self, ctx: usize) -> Self {
        self.max_ctx = ctx;
        self
    }

    pub fn with_max_seqs(mut self, seqs: usize) -> Self {
        self.max_seqs = seqs;
        self
    }

    pub fn build(self) -> Result<LocalClient> {
        let tok_path = match self.tokenizer_path {
            Some(p) => p,
            None => {
                let base = if self.model_path.is_dir() {
                    self.model_path.as_path()
                } else {
                    self.model_path.parent().unwrap_or_else(|| Path::new("."))
                };
                let direct = base.join("tokenizer.json");
                if direct.is_file() {
                    direct
                } else {
                    base.join("tokenizer-compat").join("tokenizer.json")
                }
            }
        };
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow!("tokenizer load failed ({}): {e}", tok_path.display()))?;
        let mut engine = InklingEngine::load_multi(&self.model_path, self.max_ctx, self.max_seqs)?;
        if let Some(ref lp) = self.lora_path {
            engine.load_lora_file(lp)?;
        }
        Ok(LocalClient { engine, tokenizer })
    }
}

pub struct LocalClient {
    pub engine: InklingEngine,
    pub tokenizer: Tokenizer,
}

impl LocalClient {
    pub fn builder(model_path: impl AsRef<Path>) -> LocalEngineBuilder {
        LocalEngineBuilder::new(model_path)
    }

    pub fn load_lora(&mut self, path: impl AsRef<Path>) -> Result<LoraMetadata> {
        self.engine.load_lora_file(path.as_ref())
    }

    pub fn clear_lora(&mut self) {
        self.engine.clear_lora();
    }

    pub fn chat(&mut self, req: &ChatRequest) -> Result<ChatResponse> {
        self.chat_stream(req, |_| {})
    }

    pub fn chat_stream<F: FnMut(&str)>(&mut self, req: &ChatRequest, mut on_delta: F) -> Result<ChatResponse> {
        let mut prompt = String::from("<|startoftext|>");
        for m in &req.messages {
            prompt.push_str("<|start|>");
            prompt.push_str(&m.role);
            prompt.push_str("<|message|>");
            prompt.push_str(&m.content);
            prompt.push_str("<|end|>");
        }
        prompt.push_str("<|start|>assistant<|channel|>final<|message|>");
        let enc = self.tokenizer.encode(prompt, false).map_err(|e| anyhow!("{e}"))?;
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
        let mut gen_ids: Vec<u32> = Vec::with_capacity(req.max_tokens);
        let mut full = String::new();
        while gen_ids.len() < req.max_tokens {
            if tok == 200006 || tok == 200008 || tok == 200002 || stop_ids.contains(&tok) {
                break;
            }
            gen_ids.push(tok as u32);
            if let Ok(piece) = self.tokenizer.decode(&[tok as u32], true) {
                if !piece.is_empty() {
                    on_delta(&piece);
                    full.push_str(&piece);
                }
            }
            if gen_ids.len() >= req.max_tokens {
                break;
            }
            tok = self.engine.step(tok)?;
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let decoded = self.tokenizer.decode(&gen_ids, true).unwrap_or(full);
        Ok(ChatResponse {
            content: decoded,
            prompt_tokens: ids.len(),
            completion_tokens: gen_ids.len(),
            ttft_ms,
            decode_tok_s: gen_ids.len() as f64 / dec_s.max(1e-6),
        })
    }

    pub fn train_lora(
        &mut self,
        examples: &[TrainExample],
        cfg: &TrainConfig,
        out_path: impl AsRef<Path>,
    ) -> Result<(LoraWeights, TrainReport)> {
        train_lora_inkling(&mut self.engine, &self.tokenizer, examples, cfg, out_path.as_ref())
    }

    pub fn eval_suites(&mut self, label: &str, suites: &[String], max_tokens: usize) -> Result<EvalReport> {
        let tasks = tasks_for_suites(suites);
        let mut gen = LocalInklingGen {
            engine: &mut self.engine,
            tokenizer: &self.tokenizer,
        };
        run_eval(label, &mut gen, &tasks, max_tokens)
    }
}

pub struct RemoteClient {
    pub endpoint: String,
    pub model: String,
    pub api_key: Option<String>,
}

impl RemoteClient {
    pub fn new(endpoint: impl Into<String>, model: impl Into<String>, api_key: Option<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            model: model.into(),
            api_key,
        }
    }

    pub fn chat(&self, req: &ChatRequest) -> Result<ChatResponse> {
        let base = self.endpoint.trim_end_matches('/');
        let url = if base.ends_with("/chat/completions") {
            base.to_string()
        } else {
            format!("{base}/chat/completions")
        };
        let body = serde_json::json!({
            "model": self.model,
            "messages": req.messages,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "stream": false,
            "chat_template_kwargs": { "enable_thinking": req.enable_thinking }
        })
        .to_string();
        let t0 = Instant::now();
        let resp = rad_train::http_post_json(&url, self.api_key.as_deref(), &body, 180)?;
        let dt = t0.elapsed().as_secs_f64();
        let v: serde_json::Value = serde_json::from_str(&resp)?;
        if let Some(err) = v.get("error") {
            return Err(anyhow!("API error: {err}"));
        }
        let content = v["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .to_string();
        let prompt_tokens = v["usage"]["prompt_tokens"].as_u64().unwrap_or(0) as usize;
        let completion_tokens = v["usage"]["completion_tokens"]
            .as_u64()
            .unwrap_or((content.len() / 4).max(1) as u64) as usize;
        Ok(ChatResponse {
            content,
            prompt_tokens,
            completion_tokens,
            ttft_ms: dt * 1000.0,
            decode_tok_s: completion_tokens as f64 / dt.max(1e-6),
        })
    }

    pub fn eval_suites(&self, label: &str, suites: &[String], max_tokens: usize) -> Result<EvalReport> {
        let tasks = tasks_for_suites(suites);
        let mut gen = RemoteEndpointGen {
            endpoint: self.endpoint.clone(),
            model: self.model.clone(),
            api_key: self.api_key.clone(),
            enable_thinking: false,
        };
        run_eval(label, &mut gen, &tasks, max_tokens)
    }
}
