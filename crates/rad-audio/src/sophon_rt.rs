use crate::config::AudioConfig;
use crate::tts::{Qwen3TtsEngine, TtsParams};
use crate::wav::resample_linear;
use anyhow::{anyhow, Result};
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, GpuLinear, LinearFormat, WeightSource};
use rad_core::StandardLlm;
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use std::sync::Mutex;
use tokenizers::Tokenizer;

pub const SOPHON_AUDIO_TOKEN_ID: i32 = 248077;

pub struct SophonParams<'a> {
    pub text: &'a str,
    pub voice: Option<&'a str>,
    pub language: Option<&'a str>,
    pub reference_audio: Option<&'a [f32]>,
    pub reference_sample_rate: Option<u32>,
    pub speed: f32,
    pub temperature: f32,
    pub top_k: usize,
    pub max_frames: usize,
    pub seed: u64,
}

struct AudioTowerScratch {
    d_xq: Option<DevBuf>,
    d_in: Option<DevBuf>,
    d_out: Option<DevBuf>,
}

unsafe impl Send for AudioTowerScratch {}

fn tower_ensure_buf(slot: &mut Option<DevBuf>, bytes: usize) -> Result<&mut DevBuf> {
    let need = bytes.max(4);
    let realloc = slot.as_ref().map(|b| b.len < need).unwrap_or(true);
    if realloc {
        *slot = Some(dev_alloc(need)?);
    }
    Ok(slot.as_mut().unwrap())
}

struct AudioTowerEncoder {
    conv1_w: Vec<f32>,
    conv1_b: Vec<f32>,
    conv_out: Option<GpuLinear>,
    proj_w1: Option<GpuLinear>,
    proj_w2: Option<GpuLinear>,
    out_dim: usize,
    mel_cos: Vec<f32>,
    mel_sin: Vec<f32>,
    scratch: Mutex<AudioTowerScratch>,
}

impl AudioTowerEncoder {
    fn build_mel_trig() -> (Vec<f32>, Vec<f32>) {
        let n_mels = 128usize;
        let win = 400usize;
        let taps = win / 4;
        let mut mel_cos = vec![0.0f32; n_mels * taps];
        let mut mel_sin = vec![0.0f32; n_mels * taps];
        for m in 0..n_mels {
            let freq = 60.0 * (2.0f32).powf((m as f32) / 16.0);
            for ti in 0..taps {
                let n = (ti * 4) as f32;
                let w = 0.5 - 0.5 * (std::f32::consts::TAU * n / (win as f32)).cos();
                let ang = std::f32::consts::TAU * freq * n / 16000.0;
                mel_cos[m * taps + ti] = w * ang.cos();
                mel_sin[m * taps + ti] = w * ang.sin();
            }
        }
        (mel_cos, mel_sin)
    }

    fn try_load(thinker_dir: &Path, out_dim: usize) -> Self {
        let mut conv1_w = Vec::new();
        let mut conv1_b = Vec::new();
        let mut conv_out = None;
        let mut proj_w1 = None;
        let mut proj_w2 = None;
        if let Ok(src) = WeightSource::open(thinker_dir) {
            if let Some(n) = src.first_existing(&["audio_tower.conv2d1.weight", "model.audio_tower.conv2d1.weight"]) {
                conv1_w = src.load_f32(n).unwrap_or_default();
            }
            if let Some(n) = src.first_existing(&["audio_tower.conv2d1.bias", "model.audio_tower.conv2d1.bias"]) {
                conv1_b = src.load_f32(n).unwrap_or_default();
            }
            if let Some(n) = src.first_existing(&["audio_tower.conv_out.weight", "model.audio_tower.conv_out.weight"]) {
                conv_out = src.load_linear_gpu(n, None, LinearFormat::F32).ok();
            }
            if let Some(n) = src.first_existing(&[
                "multi_modal_projector.linear_1.weight",
                "audio_projector.w1.weight",
                "projector.w1.weight",
            ]) {
                proj_w1 = src.load_linear_gpu(n, None, LinearFormat::F32).ok();
            }
            if let Some(n) = src.first_existing(&[
                "multi_modal_projector.linear_2.weight",
                "audio_projector.w2.weight",
                "projector.w2.weight",
            ]) {
                proj_w2 = src.load_linear_gpu(n, None, LinearFormat::F32).ok();
            }
        }
        let (mel_cos, mel_sin) = Self::build_mel_trig();
        let max_in = [&conv_out, &proj_w1, &proj_w2].iter().filter_map(|p| p.as_ref().map(|l| l.n_in)).max().unwrap_or(2048);
        let max_out = [&conv_out, &proj_w1, &proj_w2].iter().filter_map(|p| p.as_ref().map(|l| l.n_out)).max().unwrap_or(out_dim.max(2048));
        let scratch = AudioTowerScratch {
            d_xq: dev_alloc(((out_dim.max(max_in).max(2048) + 31) / 32) * 40).ok(),
            d_in: dev_alloc(max_in * 4).ok(),
            d_out: dev_alloc(max_out * 4).ok(),
        };
        Self { conv1_w, conv1_b, conv_out, proj_w1, proj_w2, out_dim, mel_cos, mel_sin, scratch: Mutex::new(scratch) }
    }

    fn compute_log_mel(&self, pcm_16k: &[f32]) -> Vec<f32> {
        let n_mels = 128usize;
        let hop = 160usize;
        let win = 400usize;
        let taps = win / 4;
        if pcm_16k.len() < win {
            return vec![0.0f32; n_mels];
        }
        let n_frames = ((pcm_16k.len() - win) / hop) + 1;
        let mut mel = vec![0.0f32; n_frames * n_mels];
        let mut samples = [0.0f32; 100];
        for f in 0..n_frames {
            let start = f * hop;
            for ti in 0..taps {
                samples[ti] = pcm_16k[start + ti * 4];
            }
            for m in 0..n_mels {
                let c_row = &self.mel_cos[m * taps..(m + 1) * taps];
                let s_row = &self.mel_sin[m * taps..(m + 1) * taps];
                let mut re = 0.0f32;
                let mut im = 0.0f32;
                for ti in 0..taps {
                    let s = samples[ti];
                    re += s * c_row[ti];
                    im -= s * s_row[ti];
                }
                let pwr = (re * re + im * im).max(1e-10);
                mel[f * n_mels + m] = pwr.ln();
            }
        }
        mel
    }

    fn encode_to_hidden(&self, s: HipStream, pcm_16k: &[f32]) -> Result<Vec<f32>> {
        let mel = self.compute_log_mel(pcm_16k);
        let n_mels = 128usize;
        let n_frames = (mel.len() / n_mels).max(1);
        let mut pooled = vec![0.0f32; n_mels];
        for f in 0..n_frames {
            for m in 0..n_mels {
                pooled[m] += mel[f * n_mels + m] / (n_frames as f32);
            }
        }
        let _ = (&self.conv1_w, &self.conv1_b);
        let mut cur = pooled;
        let mut sc = self.scratch.lock().map_err(|_| anyhow!("audio tower scratch poisoned"))?;
        let d_xq_ptr = tower_ensure_buf(&mut sc.d_xq, ((self.out_dim.max(2048) + 31) / 32) * 40)?.ptr;
        for proj in [&self.conv_out, &self.proj_w1, &self.proj_w2] {
            if let Some(ref lin) = proj {
                let mut inp = vec![0.0f32; lin.n_in];
                for i in 0..lin.n_in {
                    inp[i] = cur[i % cur.len()];
                }
                let d_in_ptr = {
                    let b = tower_ensure_buf(&mut sc.d_in, lin.n_in * 4)?;
                    let raw = unsafe { std::slice::from_raw_parts(inp.as_ptr() as *const u8, lin.n_in * 4) };
                    dev_copy_from(b, raw, Some(s))?;
                    b.ptr as *const f32
                };
                let d_out_ptr = tower_ensure_buf(&mut sc.d_out, lin.n_out * 4)?.ptr as *mut f32;
                lin.matmul(s, d_in_ptr, d_xq_ptr, d_out_ptr, 1)?;
                unsafe { rad_hip::hipStreamSynchronize(s); }
                let mut nxt = vec![0.0f32; lin.n_out];
                let raw = unsafe { std::slice::from_raw_parts_mut(nxt.as_mut_ptr() as *mut u8, lin.n_out * 4) };
                dev_copy_to_host(sc.d_out.as_ref().unwrap(), raw)?;
                for v in &mut nxt {
                    *v = *v / (1.0 + (-*v).exp());
                }
                cur = nxt;
            }
        }
        if cur.len() != self.out_dim {
            let mut out = vec![0.0f32; self.out_dim];
            for i in 0..self.out_dim {
                out[i] = cur[i % cur.len()];
            }
            return Ok(out);
        }
        Ok(cur)
    }
}

pub struct SophonRealtime2Engine {
    pub cfg: AudioConfig,
    stream: HipStream,
    audio_tower: AudioTowerEncoder,
    thinker_lm: Option<Mutex<StandardLlm>>,
    thinker_tok: Option<Tokenizer>,
    talker: Qwen3TtsEngine,
}

unsafe impl Send for SophonRealtime2Engine {}
unsafe impl Sync for SophonRealtime2Engine {}

impl SophonRealtime2Engine {
    pub fn load(base: &Path, mut cfg: AudioConfig, stream: HipStream) -> Result<Self> {
        let thinker_dir = base.join("thinker");
        let talker_dir = base.join("talker");
        if !talker_dir.is_dir() {
            return Err(anyhow!("Sophon-Realtime-v2 requires talker/ directory in {}", base.display()));
        }
        let mut talker_cfg = AudioConfig::detect_from_dir(&talker_dir)?;
        if talker_cfg.voices.is_empty() {
            talker_cfg.voices = cfg.voices.clone();
        }
        if talker_cfg.languages.is_empty() {
            talker_cfg.languages = cfg.languages.clone();
        }
        let talker = Qwen3TtsEngine::load(&talker_dir, talker_cfg, stream)?;
        cfg.sample_rate = talker.cfg.sample_rate;
        cfg.channels = talker.cfg.channels;
        cfg.frame_rate = talker.cfg.frame_rate;
        if cfg.voices.is_empty() {
            cfg.voices = talker.cfg.voices.clone();
        }
        if cfg.languages.is_empty() {
            cfg.languages = talker.cfg.languages.clone();
        }
        let load_thinker = std::env::var("RAD_SOPHON_LOAD_THINKER")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let audio_tower = if load_thinker {
            AudioTowerEncoder::try_load(&thinker_dir, cfg.hidden_size)
        } else {
            AudioTowerEncoder {
                conv1_w: Vec::new(),
                conv1_b: Vec::new(),
                conv_out: None,
                proj_w1: None,
                proj_w2: None,
                out_dim: cfg.hidden_size,
                mel_cos: Vec::new(),
                mel_sin: Vec::new(),
                scratch: Mutex::new(AudioTowerScratch { d_xq: None, d_in: None, d_out: None }),
            }
        };
        let thinker_tok = if load_thinker {
            [
                thinker_dir.join("tokenizer.json"),
                base.join("tokenizer.json"),
            ]
            .iter()
            .find(|p| p.is_file())
            .and_then(|p| Tokenizer::from_file(p).ok())
        } else {
            None
        };
        let thinker_lm = if load_thinker && thinker_dir.is_dir() {
            StandardLlm::load(&thinker_dir, 4096, true).ok().map(Mutex::new)
        } else {
            None
        };
        Ok(Self {
            cfg,
            stream,
            audio_tower,
            thinker_lm,
            thinker_tok,
            talker,
        })
    }

    pub fn has_thinker(&self) -> bool {
        self.thinker_lm.is_some()
    }

    pub fn reset_session(&self) {
        if let Some(ref lm_mx) = self.thinker_lm {
            if let Ok(mut lm) = lm_mx.lock() {
                lm.reset();
            }
        }
    }

    pub fn synthesize_text(
        &self,
        text: &str,
        voice: Option<&str>,
        language: Option<&str>,
        seed: u64,
    ) -> Result<Vec<f32>> {
        let clean = text.trim();
        if clean.is_empty() {
            return Ok(Vec::new());
        }
        let default_v = if !self.cfg.default_voice.is_empty() {
            self.cfg.default_voice.as_str()
        } else {
            "chelsie_en"
        };
        let eff_voice = voice.filter(|v| !v.is_empty() && *v != "default").unwrap_or(default_v);
        let inferred_lang = language.or_else(|| {
            if eff_voice.ends_with("_zh") {
                Some("chinese")
            } else if eff_voice.ends_with("_en") {
                Some("english")
            } else {
                Some(self.cfg.default_language.as_str())
            }
        });
        let tts_params = TtsParams {
            text: clean,
            voice: Some(eff_voice),
            language: inferred_lang,
            instructions: None,
            reference_audio: None,
            reference_text: None,
            speed: 1.0,
            temperature: 0.75,
            top_k: 50,
            repetition_penalty: 1.05,
            max_frames: self.cfg.max_frames,
            seed,
        };
        let (pcm, _frames) = self.talker.synthesize(&tts_params)?;
        Ok(pcm)
    }

    pub fn step_duplex_turn(
        &self,
        user_pcm: &[f32],
        sample_rate: u32,
        text_prompt: Option<&str>,
        voice: Option<&str>,
        seed: u64,
    ) -> Result<(Vec<f32>, String)> {
        let reply_text = if let Some(explicit) = text_prompt.filter(|s| !s.trim().is_empty()) {
            if let (Some(ref lm_mx), Some(ref tok)) = (&self.thinker_lm, &self.thinker_tok) {
                let mut lm = lm_mx.lock().map_err(|_| anyhow!("sophon thinker lock poisoned"))?;
                let enc = tok.encode(explicit, false).map_err(|e| anyhow!("{e}"))?;
                let mut ids: Vec<i32> = enc.get_ids().iter().map(|&x| x as i32).collect();
                let mut next = if !user_pcm.is_empty() {
                    let pcm_16k = if sample_rate != 16000 && sample_rate > 0 {
                        resample_linear(user_pcm, 1, sample_rate, 16000)
                    } else {
                        user_pcm.to_vec()
                    };
                    let audio_emb = self.audio_tower.encode_to_hidden(self.stream, &pcm_16k)?;
                    if lm.pos == 0 || lm.pos + ids.len() + 128 >= 4096 {
                        ids.insert(0, SOPHON_AUDIO_TOKEN_ID);
                        lm.prefill_with_embeds(&ids, &[(0, &audio_emb)])?
                    } else {
                        let (_, mut t_next) = lm.step_hidden_in_with_tok(&audio_emb)?;
                        for &id in &ids {
                            t_next = lm.step(id)?;
                        }
                        t_next
                    }
                } else if lm.pos == 0 || lm.pos + ids.len() + 128 >= 4096 {
                    lm.prefill(&ids)?
                } else {
                    let mut t_next = ids[0];
                    for &id in &ids {
                        t_next = lm.step(id)?;
                    }
                    t_next
                };
                let mut gen = Vec::new();
                for _ in 0..96 {
                    if lm.cfg.eos_token_ids.contains(&next) {
                        break;
                    }
                    gen.push(next as u32);
                    next = lm.step(next)?;
                }
                tok.decode(&gen, true).unwrap_or_else(|_| explicit.to_string())
            } else {
                explicit.to_string()
            }
        } else if !user_pcm.is_empty() {
            if let (Some(ref lm_mx), Some(ref tok)) = (&self.thinker_lm, &self.thinker_tok) {
                let pcm_16k = if sample_rate != 16000 && sample_rate > 0 {
                    resample_linear(user_pcm, 1, sample_rate, 16000)
                } else {
                    user_pcm.to_vec()
                };
                let audio_emb = self.audio_tower.encode_to_hidden(self.stream, &pcm_16k)?;
                let mut lm = lm_mx.lock().map_err(|_| anyhow!("sophon thinker lock poisoned"))?;
                let mut next = if lm.pos == 0 || lm.pos + 128 >= 4096 {
                    lm.prefill_with_embeds(&[SOPHON_AUDIO_TOKEN_ID], &[(0, &audio_emb)])?
                } else {
                    lm.step_hidden_in_with_tok(&audio_emb)?.1
                };
                let mut gen = Vec::new();
                for _ in 0..96 {
                    if lm.cfg.eos_token_ids.contains(&next) {
                        break;
                    }
                    gen.push(next as u32);
                    next = lm.step(next)?;
                }
                tok.decode(&gen, true).unwrap_or_default()
            } else {
                return Ok((Vec::new(), String::new()));
            }
        } else {
            return Ok((Vec::new(), String::new()));
        };
        if reply_text.trim().is_empty() {
            return Ok((Vec::new(), String::new()));
        }
        let pcm = self.synthesize_text(&reply_text, voice, None, seed)?;
        Ok((pcm, reply_text))
    }

    pub fn synthesize(&self, params: &SophonParams<'_>) -> Result<(Vec<f32>, usize)> {
        let pcm = self.synthesize_text(params.text, params.voice, params.language, params.seed)?;
        let frames = (pcm.len() / 1920).max(1);
        Ok((pcm, frames))
    }
}
