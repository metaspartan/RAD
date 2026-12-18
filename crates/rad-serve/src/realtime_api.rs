use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::IntoResponse;
use base64::Engine;
use futures_util::{SinkExt, StreamExt};
use rad_audio::AudioArch;
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot};
use crate::audio_api::RealtimeAudioJob;
use crate::grammar::SamplingParams;
use crate::types::{AppState, GenEvent, GenJob, REQ_SEQ};

static RT_SESSION_SEQ: AtomicU64 = AtomicU64::new(1);

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn next_id(prefix: &str) -> String {
    let seq = RT_SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{:x}_{seq}", now_ms())
}

struct VadTracker {
    speaking: bool,
    speech_frames: usize,
    silence_frames: usize,
    threshold: f32,
    silence_limit: usize,
}

impl VadTracker {
    fn new() -> Self {
        Self {
            speaking: false,
            speech_frames: 0,
            silence_frames: 0,
            threshold: 0.018,
            silence_limit: 8,
        }
    }

    fn push_pcm16(&mut self, samples: &[i16]) -> (f32, Option<bool>) {
        if samples.is_empty() {
            return (0.0, None);
        }
        let mut sq = 0.0f64;
        for &s in samples {
            let f = (s as f64) / 32768.0;
            sq += f * f;
        }
        let rms = (sq / samples.len() as f64).sqrt() as f32;
        if rms >= self.threshold {
            self.speech_frames += 1;
            self.silence_frames = 0;
            if !self.speaking && self.speech_frames >= 2 {
                self.speaking = true;
                return (rms, Some(true));
            }
        } else {
            self.silence_frames += 1;
            if self.speaking && self.silence_frames >= self.silence_limit {
                self.speaking = false;
                self.speech_frames = 0;
                return (rms, Some(false));
            }
        }
        (rms, None)
    }

    fn reset(&mut self) {
        self.speaking = false;
        self.speech_frames = 0;
        self.silence_frames = 0;
    }
}

pub(crate) async fn openai_realtime_ws(
    State(state): State<Arc<AppState>>,
    ws: WebSocketUpgrade,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_realtime_socket(state, socket))
}

fn resolve_model_voice(requested: &str, cfg: &rad_audio::AudioConfig) -> Option<String> {
    let req = requested.trim().to_ascii_lowercase();
    if cfg.voices.is_empty() {
        return if req.is_empty() || req == "default" { None } else { Some(req) };
    }
    if !req.is_empty() && req != "default" && cfg.voices.contains_key(&req) {
        return Some(req);
    }
    let prefer_male = matches!(req.as_str(), "echo" | "ash" | "onyx" | "verse");
    let prefer_warm = matches!(req.as_str(), "coral" | "ballad" | "sage");
    let candidates: &[&str] = if prefer_male {
        &["brand_en", "ryan", "aiden", "deep", "eric", "dylan", "omar", "studio"]
    } else if prefer_warm {
        &["chelsie_en", "vivian", "calm", "natural", "serena", "sofia"]
    } else {
        &["chelsie_en", "chelsie", "serena", "natural", "nina", "brand_en"]
    };
    for cand in candidates {
        if cfg.voices.contains_key(*cand) {
            return Some((*cand).to_string());
        }
    }
    let def_l = cfg.default_voice.to_ascii_lowercase();
    if !def_l.is_empty() && cfg.voices.contains_key(&def_l) {
        return Some(def_l);
    }
    let mut keys: Vec<&String> = cfg.voices.keys().collect();
    keys.sort();
    keys.first().map(|k| (*k).clone())
}

fn current_capabilities(state: &AppState) -> (String, Value) {
    let llm_rt = state.get_llm();
    let audio_w = state.get_audio_worker();
    let native_duplex = audio_w
        .as_ref()
        .map(|w| matches!(w.arch, AudioArch::Haru4B | AudioArch::SophonRealtime2))
        .unwrap_or(false);
    let has_tts = audio_w
        .as_ref()
        .map(|w| w.cfg.modality == rad_audio::AudioModality::Speech)
        .unwrap_or(false);
    let audio_role = audio_w
        .as_ref()
        .map(|w| crate::ui_state::audio_role_for_arch(w.arch, w.cfg.modality));
    let mut voices: Vec<String> = audio_w
        .as_ref()
        .map(|w| {
            let mut ks: Vec<String> = w.cfg.voices.keys().cloned().collect();
            ks.sort();
            ks
        })
        .unwrap_or_default();
    let mut languages: Vec<String> = audio_w
        .as_ref()
        .map(|w| {
            let mut ks: Vec<String> = w.cfg.languages.keys().cloned().collect();
            ks.sort();
            ks
        })
        .unwrap_or_default();
    let default_voice = audio_w
        .as_ref()
        .and_then(|w| resolve_model_voice("", &w.cfg))
        .unwrap_or_else(|| "default".to_string());
    let supports_voice_clone = audio_w
        .as_ref()
        .map(|w| matches!(w.arch, AudioArch::Haru4B | AudioArch::VoxCpm2 | AudioArch::Qwen3Tts))
        .unwrap_or(false);
    if voices.is_empty() && supports_voice_clone {
        voices.push("default".to_string());
    }
    languages.dedup();
    let active_model = if native_duplex && llm_rt.workers.is_empty() {
        audio_w.as_ref().map(|w| w.model_id.clone()).unwrap_or_else(|| llm_rt.model_name.clone())
    } else if !llm_rt.workers.is_empty() {
        llm_rt.model_name.clone()
    } else {
        audio_w.as_ref().map(|w| w.model_id.clone()).unwrap_or_else(|| "rad-realtime".to_string())
    };
    let caps = json!({
        "native_duplex": native_duplex,
        "audio_model": audio_w.as_ref().map(|w| w.model_id.clone()),
        "audio_role": audio_role,
        "audio_resident": state.ui.is_audio_resident(),
        "tts_available": has_tts,
        "voices": voices,
        "default_voice": default_voice,
        "languages": languages,
        "supports_voice_clone": supports_voice_clone,
        "llm_model": if llm_rt.workers.is_empty() { None::<String> } else { Some(llm_rt.model_name.clone()) },
    });
    (active_model, caps)
}

async fn handle_realtime_socket(state: Arc<AppState>, socket: WebSocket) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<Value>();
    let send_task = tokio::spawn(async move {
        while let Some(ev) = out_rx.recv().await {
            if let Ok(txt) = serde_json::to_string(&ev) {
                if ws_tx.send(Message::Text(txt)).await.is_err() {
                    break;
                }
            }
        }
    });

    let session_id = next_id("sess");
    let (active_model, caps) = current_capabilities(&state);
    let mut voice = caps
        .get("default_voice")
        .and_then(|v| v.as_str())
        .unwrap_or("default")
        .to_string();
    let mut instructions = "You are RAD Realtime Voice, a concise, helpful, natural conversational AI assistant. Keep spoken replies crisp, natural, and direct without markdown formatting.".to_string();
    let mut vad_enabled = true;
    let mut input_sr: u32 = 24000;
    let mut temperature: f32 = 0.7;
    let mut max_response_tokens: usize = 192;
    let mut modalities: Vec<String> = vec!["text".to_string(), "audio".to_string()];
    let mut pcm_buf: Vec<i16> = Vec::new();
    let history = Arc::new(tokio::sync::Mutex::new(Vec::<(String, String)>::new()));
    let mut vad = VadTracker::new();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let mut turn_seed: u64 = 1001;

    let _ = out_tx.send(json!({
        "type": "session.created",
        "event_id": next_id("evt"),
        "session": {
            "id": session_id,
            "object": "realtime.session",
            "model": active_model,
            "modalities": modalities,
            "voice": voice,
            "instructions": instructions,
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "input_audio_transcription": { "model": "rad-realtime-stt" },
            "sample_rate": input_sr,
            "temperature": temperature,
            "max_response_output_tokens": max_response_tokens,
            "turn_detection": {
                "type": "server_vad",
                "threshold": vad.threshold,
                "prefix_padding_ms": 300,
                "silence_duration_ms": 500
            },
            "rad_capabilities": caps
        }
    }));

    while let Some(Ok(msg)) = ws_rx.next().await {
        let text = match msg {
            Message::Text(t) => t,
            Message::Binary(bin) => {
                let mut samples = Vec::with_capacity(bin.len() / 2);
                for ch in bin.chunks_exact(2) {
                    samples.push(i16::from_le_bytes([ch[0], ch[1]]));
                }
                let (rms, edge) = vad.push_pcm16(&samples);
                pcm_buf.extend_from_slice(&samples);
                let _ = out_tx.send(json!({ "type": "rad.input_level", "rms": rms }));
                if vad_enabled {
                    if let Some(true) = edge {
                        cancel_flag.store(true, Ordering::SeqCst);
                        let _ = out_tx.send(json!({ "type": "input_audio_buffer.speech_started", "event_id": next_id("evt") }));
                    } else if let Some(false) = edge {
                        let _ = out_tx.send(json!({ "type": "input_audio_buffer.speech_stopped", "event_id": next_id("evt") }));
                        let committed = std::mem::take(&mut pcm_buf);
                        if committed.len() >= 1600 {
                            turn_seed = turn_seed.wrapping_add(1);
                            spawn_realtime_response(
                                state.clone(),
                                out_tx.clone(),
                                cancel_flag.clone(),
                                committed,
                                input_sr,
                                None,
                                voice.clone(),
                                instructions.clone(),
                                history.clone(),
                                turn_seed,
                                temperature,
                                max_response_tokens,
                            );
                        }
                    }
                }
                continue;
            }
            Message::Close(_) => break,
            _ => continue,
        };

        let Ok(v) = serde_json::from_str::<Value>(&text) else { continue };
        let ev_type = v.get("type").and_then(|x| x.as_str()).unwrap_or("");
        match ev_type {
            "session.update" => {
                if let Some(sess) = v.get("session") {
                    if let Some(vc) = sess.get("voice").and_then(|x| x.as_str()) {
                        if !vc.trim().is_empty() {
                            voice = vc.trim().to_string();
                        }
                    }
                    if let Some(ins) = sess.get("instructions").and_then(|x| x.as_str()) {
                        instructions = ins.to_string();
                    }
                    if let Some(sr) = sess.get("sample_rate").and_then(|x| x.as_u64()) {
                        input_sr = (sr as u32).clamp(8000, 48000);
                    }
                    if let Some(t) = sess.get("temperature").and_then(|x| x.as_f64()) {
                        temperature = (t as f32).clamp(0.0, 2.0);
                    }
                    if let Some(mt) = sess.get("max_response_output_tokens").and_then(|x| x.as_u64()) {
                        max_response_tokens = (mt as usize).clamp(16, 2048);
                    }
                    if let Some(mods) = sess.get("modalities").and_then(|x| x.as_array()) {
                        let parsed: Vec<String> = mods
                            .iter()
                            .filter_map(|m| m.as_str().map(|s| s.to_string()))
                            .collect();
                        if !parsed.is_empty() {
                            modalities = parsed;
                        }
                    }
                    if let Some(td) = sess.get("turn_detection") {
                        if td.is_null() {
                            vad_enabled = false;
                        } else {
                            vad_enabled = true;
                            if let Some(th) = td.get("threshold").and_then(|x| x.as_f64()) {
                                vad.threshold = (th as f32).clamp(0.002, 0.5);
                            }
                            if let Some(sil_ms) = td.get("silence_duration_ms").and_then(|x| x.as_u64()) {
                                vad.silence_limit = ((sil_ms / 60).max(3).min(40)) as usize;
                            }
                        }
                    }
                }
                let (active_model, caps) = current_capabilities(&state);
                let _ = out_tx.send(json!({
                    "type": "session.updated",
                    "event_id": next_id("evt"),
                    "session": {
                        "id": session_id,
                        "object": "realtime.session",
                        "model": active_model,
                        "modalities": modalities,
                        "voice": voice,
                        "instructions": instructions,
                        "input_audio_format": "pcm16",
                        "output_audio_format": "pcm16",
                        "input_audio_transcription": { "model": "rad-realtime-stt" },
                        "sample_rate": input_sr,
                        "temperature": temperature,
                        "max_response_output_tokens": max_response_tokens,
                        "turn_detection": if vad_enabled {
                            json!({
                                "type": "server_vad",
                                "threshold": vad.threshold,
                                "prefix_padding_ms": 300,
                                "silence_duration_ms": (vad.silence_limit as u64) * 60
                            })
                        } else {
                            Value::Null
                        },
                        "rad_capabilities": caps
                    }
                }));
            }
            "input_audio_buffer.append" => {
                if let Some(b64) = v.get("audio").and_then(|x| x.as_str()) {
                    if let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(b64) {
                        let mut samples = Vec::with_capacity(bytes.len() / 2);
                        for ch in bytes.chunks_exact(2) {
                            samples.push(i16::from_le_bytes([ch[0], ch[1]]));
                        }
                        let (rms, edge) = vad.push_pcm16(&samples);
                        pcm_buf.extend_from_slice(&samples);
                        let _ = out_tx.send(json!({ "type": "rad.input_level", "rms": rms }));
                        if vad_enabled {
                            if let Some(true) = edge {
                                cancel_flag.store(true, Ordering::SeqCst);
                                let _ = out_tx.send(json!({ "type": "input_audio_buffer.speech_started", "event_id": next_id("evt") }));
                            } else if let Some(false) = edge {
                                let _ = out_tx.send(json!({ "type": "input_audio_buffer.speech_stopped", "event_id": next_id("evt") }));
                                let committed = std::mem::take(&mut pcm_buf);
                                if committed.len() >= 1600 {
                                    turn_seed = turn_seed.wrapping_add(1);
                                    spawn_realtime_response(
                                        state.clone(),
                                        out_tx.clone(),
                                        cancel_flag.clone(),
                                        committed,
                                        input_sr,
                                        None,
                                        voice.clone(),
                                        instructions.clone(),
                                        history.clone(),
                                        turn_seed,
                                        temperature,
                                        max_response_tokens,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            "input_audio_buffer.clear" => {
                pcm_buf.clear();
                vad.reset();
                let _ = out_tx.send(json!({ "type": "input_audio_buffer.cleared", "event_id": next_id("evt") }));
            }
            "input_audio_buffer.commit" => {
                let committed = std::mem::take(&mut pcm_buf);
                vad.reset();
                let item_id = next_id("item");
                let _ = out_tx.send(json!({
                    "type": "input_audio_buffer.committed",
                    "event_id": next_id("evt"),
                    "item_id": item_id
                }));
                if !committed.is_empty() {
                    turn_seed = turn_seed.wrapping_add(1);
                    spawn_realtime_response(
                        state.clone(),
                        out_tx.clone(),
                        cancel_flag.clone(),
                        committed,
                        input_sr,
                        None,
                        voice.clone(),
                        instructions.clone(),
                        history.clone(),
                        turn_seed,
                        temperature,
                        max_response_tokens,
                    );
                }
            }
            "conversation.item.create" => {
                if let Some(txt) = extract_item_text(&v) {
                    let trimmed = txt.trim().to_string();
                    if !trimmed.is_empty() {
                        let role = v
                            .get("item")
                            .and_then(|i| i.get("role"))
                            .and_then(|r| r.as_str())
                            .unwrap_or("user")
                            .to_string();
                        {
                            let mut h = history.lock().await;
                            h.push((role.clone(), trimmed.clone()));
                            if h.len() > 24 {
                                let drain = h.len() - 24;
                                h.drain(0..drain);
                            }
                        }
                        let item_id = next_id("item");
                        let _ = out_tx.send(json!({
                            "type": "conversation.item.created",
                            "event_id": next_id("evt"),
                            "item": {
                                "id": item_id,
                                "object": "realtime.item",
                                "type": "message",
                                "status": "completed",
                                "role": role,
                                "content": [{ "type": "input_text", "text": trimmed }]
                            }
                        }));
                        if role == "user" {
                            let _ = out_tx.send(json!({
                                "type": "conversation.item.input_audio_transcription.completed",
                                "event_id": next_id("evt"),
                                "item_id": item_id,
                                "content_index": 0,
                                "transcript": trimmed
                            }));
                        }
                    }
                }
            }
            "response.create" => {
                let last_user = {
                    let h = history.lock().await;
                    h.last().filter(|(r, _)| r == "user").map(|(_, t)| t.clone())
                };
                let explicit_txt = v
                    .get("response")
                    .and_then(|r| r.get("instructions").or_else(|| r.get("input_text")))
                    .and_then(|x| x.as_str())
                    .map(|s| s.to_string())
                    .or(last_user);
                let committed = std::mem::take(&mut pcm_buf);
                turn_seed = turn_seed.wrapping_add(1);
                spawn_realtime_response(
                    state.clone(),
                    out_tx.clone(),
                    cancel_flag.clone(),
                    committed,
                    input_sr,
                    explicit_txt,
                    voice.clone(),
                    instructions.clone(),
                    history.clone(),
                    turn_seed,
                    temperature,
                    max_response_tokens,
                );
            }
            "response.cancel" => {
                cancel_flag.store(true, Ordering::SeqCst);
                let _ = out_tx.send(json!({ "type": "response.cancelled", "event_id": next_id("evt") }));
            }
            _ => {}
        }
    }
    cancel_flag.store(true, Ordering::SeqCst);
    drop(out_tx);
    let _ = send_task.await;
}

fn extract_item_text(v: &Value) -> Option<String> {
    let item = v.get("item")?;
    if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
        return Some(t.to_string());
    }
    if let Some(arr) = item.get("content").and_then(|x| x.as_array()) {
        let mut parts = Vec::new();
        for c in arr {
            if let Some(t) = c.get("text").or_else(|| c.get("transcript")).and_then(|x| x.as_str()) {
                parts.push(t);
            }
        }
        if !parts.is_empty() {
            return Some(parts.join(" "));
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn spawn_realtime_response(
    state: Arc<AppState>,
    out_tx: mpsc::UnboundedSender<Value>,
    cancel_flag: Arc<AtomicBool>,
    user_pcm: Vec<i16>,
    sample_rate: u32,
    user_text: Option<String>,
    voice: String,
    instructions: String,
    history: Arc<tokio::sync::Mutex<Vec<(String, String)>>>,
    seed: u64,
    temperature: f32,
    max_tokens: usize,
) {
    cancel_flag.store(false, Ordering::SeqCst);
    tokio::spawn(async move {
        let resp_id = next_id("resp");
        let item_id = next_id("item");
        let t0 = Instant::now();
        let has_user_text = user_text.as_deref().map(|s| !s.trim().is_empty()).unwrap_or(false);
        let llm = state.get_llm();
        let has_llm = !llm.workers.is_empty();

        if !has_user_text && !user_pcm.is_empty() {
            if let Some(aw) = state.get_audio_worker() {
                if matches!(aw.arch, AudioArch::Haru4B | AudioArch::SophonRealtime2) {
                    let (tx, rx) = oneshot::channel();
                    let ch = aw.cfg.channels.max(1);
                    let eff_voice = resolve_model_voice(&voice, &aw.cfg);
                    let job = RealtimeAudioJob {
                        pcm_i16: user_pcm.clone(),
                        sample_rate,
                        prompt: None,
                        voice: eff_voice,
                        reset: false,
                        seed,
                        tx,
                    };
                    if aw.rt_tx.send(job).is_ok() {
                        if let Ok(Ok((pcm_out, out_sr, transcript))) = rx.await {
                            if !cancel_flag.load(Ordering::SeqCst) && (!pcm_out.is_empty() || !transcript.is_empty()) {
                                let _ = out_tx.send(json!({
                                    "type": "response.created",
                                    "event_id": next_id("evt"),
                                    "response": { "id": resp_id, "object": "realtime.response", "status": "in_progress" }
                                }));
                                let ttfa_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                if !transcript.is_empty() {
                                    let _ = out_tx.send(json!({
                                        "type": "response.audio_transcript.delta",
                                        "event_id": next_id("evt"),
                                        "response_id": resp_id,
                                        "item_id": item_id,
                                        "output_index": 0,
                                        "content_index": 0,
                                        "delta": transcript
                                    }));
                                }
                                if !pcm_out.is_empty() {
                                    emit_pcm_chunks(&out_tx, &cancel_flag, &resp_id, &item_id, &pcm_out, out_sr, ch as usize, ttfa_ms);
                                }
                                let _ = out_tx.send(json!({
                                    "type": "response.done",
                                    "event_id": next_id("evt"),
                                    "response": { "id": resp_id, "object": "realtime.response", "status": "completed", "ttfa_ms": ttfa_ms, "transcript": transcript }
                                }));
                                return;
                            }
                        }
                    }
                }
            }
            let _ = out_tx.send(json!({
                "type": "rad.stt_notice",
                "event_id": next_id("evt"),
                "message": "Audio turn received without speech transcript. Enable browser speech recognition or send text via conversation.item.create."
            }));
            return;
        }

        let Some(prompt_str) = user_text.filter(|s| !s.trim().is_empty()) else {
            return;
        };

        let _ = out_tx.send(json!({
            "type": "response.created",
            "event_id": next_id("evt"),
            "response": { "id": resp_id, "object": "realtime.response", "status": "in_progress" }
        }));
        let _ = out_tx.send(json!({
            "type": "response.output_item.added",
            "event_id": next_id("evt"),
            "response_id": resp_id,
            "output_index": 0,
            "item": { "id": item_id, "object": "realtime.item", "type": "message", "status": "in_progress", "role": "assistant", "content": [] }
        }));
        let _ = out_tx.send(json!({
            "type": "response.content_part.added",
            "event_id": next_id("evt"),
            "response_id": resp_id,
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
            "part": { "type": "audio", "transcript": "" }
        }));

        if !has_llm {
            let _ = out_tx.send(json!({
                "type": "error",
                "event_id": next_id("evt"),
                "error": { "type": "invalid_request_error", "message": "No LLM is currently loaded on this node. Keep an LLM resident alongside your voice model." }
            }));
            let _ = out_tx.send(json!({ "type": "response.done", "event_id": next_id("evt"), "response": { "id": resp_id, "status": "failed" } }));
            return;
        }

        let hist_snap = { history.lock().await.clone() };
        let mut prompt = format!("<|im_start|>system\n{instructions}<|im_end|>\n");
        for (role, text) in hist_snap.iter().rev().take(6).rev() {
            prompt.push_str(&format!("<|im_start|>{role}\n{text}<|im_end|>\n"));
        }
        if hist_snap.last().map(|(_, t)| t != &prompt_str).unwrap_or(true) {
            prompt.push_str(&format!("<|im_start|>user\n{prompt_str}<|im_end|>\n"));
        }
        prompt.push_str("<|im_start|>assistant\n<think>\n</think>\n");

        let prompt_ids: Vec<i32> = match llm.tokenizer.encode(prompt.as_str(), false) {
            Ok(enc) => enc.get_ids().iter().map(|&x| x as i32).collect(),
            Err(e) => {
                let _ = out_tx.send(json!({ "type": "error", "error": { "message": format!("tokenize failed: {e}") } }));
                return;
            }
        };

        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<GenEvent>();
        let job = GenJob {
            req_uid: REQ_SEQ.fetch_add(1, Ordering::Relaxed),
            endpoint: "/v1/realtime",
            prompt_ids,
            images: Vec::new(),
            max_tokens: max_tokens.clamp(16, 2048),
            enable_thinking: false,
            json_grammar: false,
            ignore_eos: false,
            cache_salt: 0,
            echo_logprobs: false,
            sampling: SamplingParams {
                temperature: temperature.clamp(0.0, 2.0),
                top_p: 0.9,
                top_k: 40,
                min_p: 0.0,
                repetition_penalty: 1.05,
                seed,
            },
            tx: ev_tx,
        };
        let _ = llm.workers[0].job_tx.send(job);

        let mut full_text = String::new();
        let mut pending_sentence = String::new();
        let mut ttfa_ms: Option<f64> = None;
        let mut token_ids: Vec<u32> = Vec::new();
        let mut prev_decoded_len = 0usize;

        let stream_tts_inline = state
            .get_audio_worker()
            .map(|w| w.cfg.modality == rad_audio::AudioModality::Speech)
            .unwrap_or(false);

        while let Some(ev) = ev_rx.recv().await {
            if cancel_flag.load(Ordering::SeqCst) {
                break;
            }
            match ev {
                GenEvent::Token(tid) => {
                    token_ids.push(tid);
                    if let Ok(decoded) = llm.tokenizer.decode(&token_ids, true) {
                        if decoded.ends_with('\u{FFFD}') {
                            continue;
                        }
                        let mut start = prev_decoded_len.min(decoded.len());
                        while start > 0 && !decoded.is_char_boundary(start) {
                            start -= 1;
                        }
                        if decoded.len() > start {
                            let delta = decoded[start..].to_string();
                            prev_decoded_len = decoded.len();
                            if ttfa_ms.is_none() {
                                ttfa_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                            }
                            full_text.push_str(&delta);
                            pending_sentence.push_str(&delta);
                            let _ = out_tx.send(json!({
                                "type": "response.audio_transcript.delta",
                                "response_id": resp_id,
                                "item_id": item_id,
                                "delta": delta
                            }));
                            let trimmed = pending_sentence.trim();
                            if stream_tts_inline
                                && trimmed.len() >= 24
                                && (trimmed.ends_with('.') || trimmed.ends_with('!') || trimmed.ends_with('?') || trimmed.ends_with('\n'))
                            {
                                let speak = std::mem::take(&mut pending_sentence);
                                maybe_synth_tts_sentence(&state, &out_tx, &cancel_flag, &resp_id, &item_id, &speak, &voice, seed, t0).await;
                            }
                        }
                    }
                }
                GenEvent::Done { .. } | GenEvent::Error(_) => break,
                _ => {}
            }
        }
        if !cancel_flag.load(Ordering::SeqCst) && !pending_sentence.trim().is_empty() {
            maybe_synth_tts_sentence(&state, &out_tx, &cancel_flag, &resp_id, &item_id, &pending_sentence, &voice, seed.wrapping_add(1), t0).await;
        }
        if !full_text.trim().is_empty() {
            let mut h = history.lock().await;
            h.push(("assistant".to_string(), full_text.clone()));
            if h.len() > 24 {
                let drain = h.len() - 24;
                h.drain(0..drain);
            }
        }
        let elapsed_ms = ttfa_ms.unwrap_or_else(|| t0.elapsed().as_secs_f64() * 1000.0);
        let status_str = if cancel_flag.load(Ordering::SeqCst) { "cancelled" } else { "completed" };
        let _ = out_tx.send(json!({
            "type": "response.audio_transcript.done",
            "event_id": next_id("evt"),
            "response_id": resp_id,
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
            "transcript": full_text
        }));
        let _ = out_tx.send(json!({
            "type": "response.audio.done",
            "event_id": next_id("evt"),
            "response_id": resp_id,
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0
        }));
        let _ = out_tx.send(json!({
            "type": "response.content_part.done",
            "event_id": next_id("evt"),
            "response_id": resp_id,
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
            "part": { "type": "audio", "transcript": full_text }
        }));
        let _ = out_tx.send(json!({
            "type": "response.output_item.done",
            "event_id": next_id("evt"),
            "response_id": resp_id,
            "output_index": 0,
            "item": {
                "id": item_id,
                "object": "realtime.item",
                "type": "message",
                "status": status_str,
                "role": "assistant",
                "content": [{ "type": "audio", "transcript": full_text }]
            }
        }));
        let _ = out_tx.send(json!({
            "type": "response.done",
            "event_id": next_id("evt"),
            "response": {
                "id": resp_id,
                "object": "realtime.response",
                "status": status_str,
                "ttfa_ms": elapsed_ms,
                "transcript": full_text
            }
        }));
    });
}

#[allow(clippy::too_many_arguments)]
async fn maybe_synth_tts_sentence(
    state: &Arc<AppState>,
    out_tx: &mpsc::UnboundedSender<Value>,
    cancel_flag: &Arc<AtomicBool>,
    resp_id: &str,
    item_id: &str,
    sentence: &str,
    voice: &str,
    seed: u64,
    t0: Instant,
) {
    let Some(aw) = state.get_audio_worker() else { return };
    if aw.cfg.modality != rad_audio::AudioModality::Speech {
        return;
    }
    let clean = sentence.trim();
    if clean.is_empty() {
        return;
    }
    let ch = aw.cfg.channels.max(1);
    let eff_voice = resolve_model_voice(voice, &aw.cfg);
    let (tx, rx) = oneshot::channel();
    let job = RealtimeAudioJob {
        pcm_i16: Vec::new(),
        sample_rate: 24000,
        prompt: Some(clean.to_string()),
        voice: eff_voice,
        reset: false,
        seed,
        tx,
    };
    if aw.rt_tx.send(job).is_ok() {
        match rx.await {
            Ok(Ok((pcm, out_sr, _))) => {
                if !cancel_flag.load(Ordering::SeqCst) && !pcm.is_empty() {
                    let ttfa_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    emit_pcm_chunks(out_tx, cancel_flag, resp_id, item_id, &pcm, out_sr, ch as usize, ttfa_ms);
                }
            }
            Ok(Err(e)) => {
                let _ = out_tx.send(json!({ "type": "rad.tts_error", "message": e }));
            }
            Err(_) => {
                let _ = out_tx.send(json!({ "type": "rad.tts_error", "message": "TTS audio worker disconnected" }));
            }
        }
    }
}

fn emit_pcm_chunks(
    out_tx: &mpsc::UnboundedSender<Value>,
    cancel_flag: &Arc<AtomicBool>,
    resp_id: &str,
    item_id: &str,
    pcm: &[i16],
    sample_rate: u32,
    channels: usize,
    ttfa_ms: f64,
) {
    let ch = channels.max(1);
    let chunk_samples = ((sample_rate as usize / 10).max(1600)) * ch;
    for (ci, chunk) in pcm.chunks(chunk_samples).enumerate() {
        if cancel_flag.load(Ordering::SeqCst) {
            break;
        }
        let mut bytes = Vec::with_capacity(chunk.len() * 2);
        let mut sq = 0.0f64;
        for &s in chunk {
            bytes.extend_from_slice(&s.to_le_bytes());
            let f = (s as f64) / 32768.0;
            sq += f * f;
        }
        let rms = (sq / chunk.len().max(1) as f64).sqrt() as f32;
        let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
        let _ = out_tx.send(json!({
            "type": "response.audio.delta",
            "response_id": resp_id,
            "item_id": item_id,
            "delta": b64,
            "sample_rate": sample_rate,
            "channels": ch,
            "rms": rms,
            "ttfa_ms": if ci == 0 { Some(ttfa_ms) } else { None::<f64> }
        }));
    }
}
