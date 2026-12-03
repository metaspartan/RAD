use anyhow::{anyhow, Result};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use crate::types::{check_auth_keys, next_id, now_unix};

const PY_BRIDGE: &str = r#"
import sys, json, os, base64, io, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel, AutoModelForSequenceClassification, TextIteratorStreamer
from threading import Thread

model_path = sys.argv[1]
trust_rc = sys.argv[2] == "1"
device = "cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_rc)
mode = "causal"
try:
    mdl = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, device_map="auto" if device == "cuda" else None, trust_remote_code=trust_rc)
    if device != "cuda":
        mdl = mdl.to(device)
except Exception:
    try:
        mdl = AutoModelForSequenceClassification.from_pretrained(model_path, torch_dtype=dtype, trust_remote_code=trust_rc).to(device)
        mode = "rerank"
    except Exception:
        mdl = AutoModel.from_pretrained(model_path, torch_dtype=dtype, trust_remote_code=trust_rc).to(device)
        mode = "embed"
mdl.eval()
print(json.dumps({"event": "ready", "device": device, "mode": mode}), flush=True)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    op = req.get("op", "chat")
    try:
        if op == "embed":
            texts = req.get("input", [])
            if isinstance(texts, str):
                texts = [texts]
            enc = tok(texts, padding=True, truncation=True, return_tensors="pt").to(device)
            with torch.no_grad():
                out = mdl(**enc)
                hs = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                mask = enc["attention_mask"].unsqueeze(-1).float()
                emb = (hs.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
            print(json.dumps({"event": "embed_done", "vectors": emb.cpu().tolist()}), flush=True)
        elif op == "rerank":
            query = req.get("query", "")
            docs = req.get("documents", [])
            pairs = [[query, d if isinstance(d, str) else d.get("text", "")] for d in docs]
            enc = tok(pairs, padding=True, truncation=True, return_tensors="pt").to(device)
            with torch.no_grad():
                logits = mdl(**enc).logits.float().squeeze(-1)
                scores = logits.cpu().tolist() if logits.ndim > 0 else [float(logits.item())]
            print(json.dumps({"event": "rerank_done", "scores": scores}), flush=True)
        else:
            msgs = req.get("messages", [])
            if hasattr(tok, "apply_chat_template"):
                prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            else:
                prompt = "\n".join(f"{m.get('role','user')}: {m.get('content','')}" for m in msgs) + "\nassistant: "
            enc = tok(prompt, return_tensors="pt").to(mdl.device)
            max_new = int(req.get("max_tokens", 256))
            temp = float(req.get("temperature", 0.0))
            top_p = float(req.get("top_p", 0.95))
            top_k = int(req.get("top_k", 20))
            streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
            gen_kw = dict(**enc, max_new_tokens=max_new, streamer=streamer, do_sample=(temp > 1e-5))
            if temp > 1e-5:
                gen_kw["temperature"] = temp
                gen_kw["top_p"] = top_p
                if top_k > 0:
                    gen_kw["top_k"] = top_k
            th = Thread(target=mdl.generate, kwargs=gen_kw)
            th.start()
            n_tok = 0
            for piece in streamer:
                if piece:
                    n_tok += 1
                    print(json.dumps({"event": "delta", "text": piece}), flush=True)
            th.join()
            print(json.dumps({"event": "done", "prompt_tokens": int(enc["input_ids"].shape[1]), "completion_tokens": n_tok}), flush=True)
    except Exception as e:
        print(json.dumps({"event": "error", "message": str(e)}), flush=True)
"#;

struct PyProc {
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

pub(crate) struct TransformersState {
    model_id: String,
    device: String,
    mode: String,
    api_keys: Vec<String>,
    proc: Mutex<PyProc>,
}

impl TransformersState {
    pub(crate) fn spawn(model_path: &str, trust_remote_code: bool, api_keys: Vec<String>) -> Result<Arc<Self>> {
        let py = std::env::var("RAD_PYTHON").unwrap_or_else(|_| "python3".to_string());
        let mut child = Command::new(&py)
            .arg("-u")
            .arg("-c")
            .arg(PY_BRIDGE)
            .arg(model_path)
            .arg(if trust_remote_code { "1" } else { "0" })
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| anyhow!("failed to spawn {py} for --engine transformers: {e}"))?;
        let stdin = child.stdin.take().ok_or_else(|| anyhow!("missing python stdin"))?;
        let mut stdout = BufReader::new(child.stdout.take().ok_or_else(|| anyhow!("missing python stdout"))?);
        let mut ready_line = String::new();
        stdout.read_line(&mut ready_line)?;
        let rv: Value = serde_json::from_str(ready_line.trim())
            .map_err(|e| anyhow!("transformers worker failed startup ({ready_line:?}): {e}"))?;
        let device = rv["device"].as_str().unwrap_or("cpu").to_string();
        let mode = rv["mode"].as_str().unwrap_or("causal").to_string();
        let model_id = std::path::Path::new(model_path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(model_path)
            .to_string();
        Ok(Arc::new(Self {
            model_id,
            device,
            mode,
            api_keys,
            proc: Mutex::new(PyProc { _child: child, stdin, stdout }),
        }))
    }
}

async fn tf_health(State(st): State<Arc<TransformersState>>) -> Response {
    Json(json!({
        "status": "ok",
        "engine": "rad-transformers",
        "device": st.device,
        "mode": st.mode,
        "model": st.model_id,
    }))
    .into_response()
}

async fn tf_models(State(st): State<Arc<TransformersState>>) -> Response {
    Json(json!({
        "object": "list",
        "data": [{
            "id": st.model_id,
            "object": "model",
            "created": now_unix(),
            "owned_by": "rad-transformers",
        }]
    }))
    .into_response()
}

async fn tf_chat(
    State(st): State<Arc<TransformersState>>,
    headers: HeaderMap,
    Json(req): Json<Value>,
) -> Response {
    if !check_auth_keys(&headers, &st.api_keys) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": {"message": "invalid api key"}}))).into_response();
    }
    let stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let payload = json!({
        "op": "chat",
        "messages": req.get("messages").cloned().unwrap_or_else(|| json!([])),
        "max_tokens": req.get("max_tokens").and_then(|v| v.as_u64()).unwrap_or(256),
        "temperature": req.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0),
        "top_p": req.get("top_p").and_then(|v| v.as_f64()).unwrap_or(0.95),
        "top_k": req.get("top_k").and_then(|v| v.as_i64()).unwrap_or(20),
    });
    let req_id = next_id("chatcmpl-tf");
    let model_id = st.model_id.clone();

    if stream {
        let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        let st_bg = st.clone();
        tokio::task::spawn_blocking(move || {
            let mut guard = st_bg.proc.lock().unwrap();
            let line = format!("{}\n", payload);
            if guard.stdin.write_all(line.as_bytes()).is_err() || guard.stdin.flush().is_err() {
                return;
            }
            loop {
                let mut resp = String::new();
                if guard.stdout.read_line(&mut resp).unwrap_or(0) == 0 {
                    break;
                }
                let Ok(v) = serde_json::from_str::<Value>(resp.trim()) else { continue };
                match v["event"].as_str().unwrap_or("") {
                    "delta" => {
                        let txt = v["text"].as_str().unwrap_or("");
                        let chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": now_unix(),
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"content": txt}, "finish_reason": null}]
                        });
                        let _ = tx.send(Ok(Event::default().data(chunk.to_string())));
                    }
                    "done" => {
                        let fin = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": now_unix(),
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
                        });
                        let _ = tx.send(Ok(Event::default().data(fin.to_string())));
                        let _ = tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                    _ => break,
                }
            }
        });
        return Sse::new(UnboundedReceiverStream::new(rx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let st_bg = st.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<(String, u64, u64)> {
        let mut guard = st_bg.proc.lock().unwrap();
        let line = format!("{}\n", payload);
        guard.stdin.write_all(line.as_bytes())?;
        guard.stdin.flush()?;
        let mut full = String::new();
        let mut pt = 0u64;
        let mut ct = 0u64;
        loop {
            let mut resp = String::new();
            if guard.stdout.read_line(&mut resp)? == 0 {
                break;
            }
            let v: Value = serde_json::from_str(resp.trim())?;
            match v["event"].as_str().unwrap_or("") {
                "delta" => full.push_str(v["text"].as_str().unwrap_or("")),
                "done" => {
                    pt = v["prompt_tokens"].as_u64().unwrap_or(0);
                    ct = v["completion_tokens"].as_u64().unwrap_or(0);
                    break;
                }
                "error" => return Err(anyhow!("{}", v["message"].as_str().unwrap_or("transformers error"))),
                _ => break,
            }
        }
        Ok((full, pt, ct))
    })
    .await;

    match res {
        Ok(Ok((text, pt, ct))) => Json(json!({
            "id": req_id,
            "object": "chat.completion",
            "created": now_unix(),
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
        }))
        .into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e.to_string()}}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": e.to_string()}}))).into_response(),
    }
}

async fn tf_embeddings(
    State(st): State<Arc<TransformersState>>,
    headers: HeaderMap,
    Json(req): Json<Value>,
) -> Response {
    if !check_auth_keys(&headers, &st.api_keys) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": {"message": "invalid api key"}}))).into_response();
    }
    let payload = json!({"op": "embed", "input": req.get("input").cloned().unwrap_or_else(|| json!([]))});
    let model_id = st.model_id.clone();
    let st_bg = st.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<Value> {
        let mut guard = st_bg.proc.lock().unwrap();
        guard.stdin.write_all(format!("{payload}\n").as_bytes())?;
        guard.stdin.flush()?;
        let mut resp = String::new();
        guard.stdout.read_line(&mut resp)?;
        Ok(serde_json::from_str(resp.trim())?)
    })
    .await;
    match res {
        Ok(Ok(v)) if v["event"] == "embed_done" => {
            let vecs = v["vectors"].as_array().cloned().unwrap_or_default();
            let data: Vec<Value> = vecs
                .into_iter()
                .enumerate()
                .map(|(i, e)| json!({"object": "embedding", "index": i, "embedding": e}))
                .collect();
            Json(json!({"object": "list", "data": data, "model": model_id})).into_response()
        }
        Ok(Ok(v)) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": v["message"]}}))).into_response(),
        _ => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": "embedding worker failed"}}))).into_response(),
    }
}

async fn tf_rerank(
    State(st): State<Arc<TransformersState>>,
    headers: HeaderMap,
    Json(req): Json<Value>,
) -> Response {
    if !check_auth_keys(&headers, &st.api_keys) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": {"message": "invalid api key"}}))).into_response();
    }
    let payload = json!({
        "op": "rerank",
        "query": req.get("query").cloned().unwrap_or_else(|| json!("")),
        "documents": req.get("documents").cloned().unwrap_or_else(|| json!([])),
    });
    let model_id = st.model_id.clone();
    let st_bg = st.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<Value> {
        let mut guard = st_bg.proc.lock().unwrap();
        guard.stdin.write_all(format!("{payload}\n").as_bytes())?;
        guard.stdin.flush()?;
        let mut resp = String::new();
        guard.stdout.read_line(&mut resp)?;
        Ok(serde_json::from_str(resp.trim())?)
    })
    .await;
    match res {
        Ok(Ok(v)) if v["event"] == "rerank_done" => {
            let mut results: Vec<(usize, f64)> = v["scores"]
                .as_array()
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .enumerate()
                .map(|(i, s)| (i, s.as_f64().unwrap_or(0.0)))
                .collect();
            results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let out: Vec<Value> = results
                .into_iter()
                .map(|(idx, sc)| json!({"index": idx, "relevance_score": sc}))
                .collect();
            Json(json!({"model": model_id, "results": out})).into_response()
        }
        Ok(Ok(v)) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": v["message"]}}))).into_response(),
        _ => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": "rerank worker failed"}}))).into_response(),
    }
}

pub(crate) async fn serve_transformers(
    model_path: &str,
    trust_remote_code: bool,
    api_keys: Vec<String>,
    port: u16,
) -> Result<()> {
    let st = TransformersState::spawn(model_path, trust_remote_code, api_keys)?;
    eprintln!(
        "rad serve (transformers day-0 engine) ready on :{} (model={}, device={}, mode={})",
        port, st.model_id, st.device, st.mode
    );
    let app = Router::new()
        .route("/health", get(tf_health))
        .route("/models", get(tf_models))
        .route("/v1/models", get(tf_models))
        .route("/v1/chat/completions", post(tf_chat))
        .route("/v1/embeddings", post(tf_embeddings))
        .route("/v1/rerank", post(tf_rerank))
        .with_state(st);
    let listener = tokio::net::TcpListener::bind(("0.0.0.0", port)).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
