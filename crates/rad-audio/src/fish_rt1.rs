use crate::config::AudioConfig;
use crate::wav::resample_linear;
use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use std::sync::Mutex;
use tokenizers::Tokenizer;

pub const FISH_RT1_INPUT_SR: u32 = 16000;
pub const FISH_RT1_OUTPUT_SR: u32 = 24000;
pub const FISH_RT1_MEL_BINS: usize = 128;
pub const FISH_RT1_N_FFT: usize = 400;
pub const FISH_RT1_HOP: usize = 160;
pub const FISH_RT1_AUDIO_PAD_ID: i32 = 248076;
pub const FISH_RT1_EOS_ID: i32 = 248046;

fn hz_to_mel_slaney(hz: f32) -> f32 {
    let f_min = 0.0f32;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0f32;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4f32).ln() / 27.0;
    if hz >= min_log_hz {
        min_log_mel + (hz / min_log_hz).ln() / logstep
    } else {
        (hz - f_min) / f_sp
    }
}

fn mel_to_hz_slaney(mel: f32) -> f32 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0f32;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f32).ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        mel * f_sp
    }
}

fn build_mel_filterbank(n_fft: usize, n_mels: usize, sr: u32) -> Vec<Vec<(usize, f32)>> {
    let n_bins = n_fft / 2 + 1;
    let mel_lo = hz_to_mel_slaney(0.0);
    let mel_hi = hz_to_mel_slaney(sr as f32 * 0.5);
    let mut freqs = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let m = mel_lo + (mel_hi - mel_lo) * (i as f32) / ((n_mels + 1) as f32);
        freqs.push(mel_to_hz_slaney(m));
    }
    let mut bank = Vec::with_capacity(n_mels);
    for m in 0..n_mels {
        let f_left = freqs[m];
        let f_mid = freqs[m + 1];
        let f_right = freqs[m + 2];
        let enorm = 2.0 / (f_right - f_left).max(1e-6);
        let mut sparse = Vec::new();
        for b in 0..n_bins {
            let hz = (b as f32) * (sr as f32) / (n_fft as f32);
            let w = if hz >= f_left && hz <= f_mid {
                (hz - f_left) / (f_mid - f_left).max(1e-6)
            } else if hz > f_mid && hz <= f_right {
                (f_right - hz) / (f_right - f_mid).max(1e-6)
            } else {
                0.0
            };
            if w > 1e-6 {
                sparse.push((b, w * enorm));
            }
        }
        bank.push(sparse);
    }
    bank
}

pub fn compute_log_mel_128(pcm_16k: &[f32]) -> (Vec<f32>, usize) {
    if pcm_16k.len() < FISH_RT1_N_FFT {
        let padded = vec![0.0f32; FISH_RT1_N_FFT];
        let mut p = padded;
        let n = pcm_16k.len();
        p[..n].copy_from_slice(pcm_16k);
        return compute_log_mel_128(&p);
    }
    let n_frames = (pcm_16k.len() - FISH_RT1_N_FFT) / FISH_RT1_HOP + 1;
    let n_bins = FISH_RT1_N_FFT / 2 + 1;
    let bank = build_mel_filterbank(FISH_RT1_N_FFT, FISH_RT1_MEL_BINS, FISH_RT1_INPUT_SR);
    let mut hann = vec![0.0f32; FISH_RT1_N_FFT];
    for i in 0..FISH_RT1_N_FFT {
        hann[i] = 0.5 * (1.0 - (std::f32::consts::TAU * i as f32 / FISH_RT1_N_FFT as f32).cos());
    }
    let mut mel = vec![0.0f32; n_frames * FISH_RT1_MEL_BINS];
    let mut power = vec![0.0f32; n_bins];
    let mut max_log = f32::NEG_INFINITY;
    for f in 0..n_frames {
        let off = f * FISH_RT1_HOP;
        for b in 0..n_bins {
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            let w_step = std::f32::consts::TAU * (b as f32) / (FISH_RT1_N_FFT as f32);
            for k in 0..FISH_RT1_N_FFT {
                let s = pcm_16k[off + k] * hann[k];
                let ang = w_step * (k as f32);
                re += s * ang.cos();
                im -= s * ang.sin();
            }
            power[b] = re * re + im * im;
        }
        for m in 0..FISH_RT1_MEL_BINS {
            let mut e = 0.0f32;
            for &(b, w) in &bank[m] {
                e += power[b] * w;
            }
            let lv = e.max(1e-10).log10();
            mel[f * FISH_RT1_MEL_BINS + m] = lv;
            if lv > max_log {
                max_log = lv;
            }
        }
    }
    let floor_v = max_log - 8.0;
    for v in &mut mel {
        *v = ((*v).max(floor_v) + 4.0) * 0.25;
    }
    (mel, n_frames)
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.79788456 * (x + 0.044715 * x * x * x)).tanh())
}

fn layer_norm_1d(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let var = x.iter().map(|&v| { let d = v as f64 - mean; d * d }).sum::<f64>() / n as f64;
    let inv = (1.0 / (var + eps as f64).sqrt()) as f32;
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let wv = w.get(i).copied().unwrap_or(1.0);
        let bv = b.get(i).copied().unwrap_or(0.0);
        out[i] = ((x[i] as f64 - mean) as f32) * inv * wv + bv;
    }
    out
}

struct FishEncLayer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    wq: GpuLinear,
    wk: GpuLinear,
    wv: GpuLinear,
    wo: GpuLinear,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc1: GpuLinear,
    fc2: GpuLinear,
}

struct FishAudioEncoder {
    d_model: usize,
    output_dim: usize,
    n_heads: usize,
    conv_out: Option<GpuLinear>,
    layers: Vec<FishEncLayer>,
    ln_post_w: Vec<f32>,
    ln_post_b: Vec<f32>,
    proj1: Option<GpuLinear>,
    proj2: Option<GpuLinear>,
}

impl FishAudioEncoder {
    fn load(src: &WeightSource) -> Self {
        let d_model = src
            .tensor_shape("audio_encoder.layers.0.self_attn.q_proj.weight")
            .ok()
            .and_then(|s| s.first().copied())
            .unwrap_or(1280);
        let output_dim = src
            .tensor_shape("audio_encoder.proj2.weight")
            .or_else(|_| src.tensor_shape("audio_encoder.proj.weight"))
            .ok()
            .and_then(|s| s.first().copied())
            .unwrap_or(2048);
        let conv_out = src
            .load_linear_gpu("audio_encoder.conv_out.weight", None, LinearFormat::Q8_0)
            .ok();
        let mut layers = Vec::new();
        for i in 0..32 {
            let p = format!("audio_encoder.layers.{i}");
            let qn = format!("{p}.self_attn.q_proj.weight");
            if !src.has_tensor(&qn) {
                break;
            }
            if let (Ok(wq), Ok(wk), Ok(wv), Ok(wo), Ok(fc1), Ok(fc2)) = (
                src.load_linear_gpu(&qn, Some(&format!("{p}.self_attn.q_proj.bias")), LinearFormat::Q8_0),
                src.load_linear_gpu(&format!("{p}.self_attn.k_proj.weight"), Some(&format!("{p}.self_attn.k_proj.bias")), LinearFormat::Q8_0),
                src.load_linear_gpu(&format!("{p}.self_attn.v_proj.weight"), Some(&format!("{p}.self_attn.v_proj.bias")), LinearFormat::Q8_0),
                src.load_linear_gpu(&format!("{p}.self_attn.out_proj.weight"), Some(&format!("{p}.self_attn.out_proj.bias")), LinearFormat::Q8_0),
                src.load_linear_gpu(&format!("{p}.fc1.weight"), Some(&format!("{p}.fc1.bias")), LinearFormat::Q8_0),
                src.load_linear_gpu(&format!("{p}.fc2.weight"), Some(&format!("{p}.fc2.bias")), LinearFormat::Q8_0),
            ) {
                let ln1_w = src.load_f32(&format!("{p}.self_attn_layer_norm.weight")).unwrap_or_else(|_| vec![1.0; d_model]);
                let ln1_b = src.load_f32(&format!("{p}.self_attn_layer_norm.bias")).unwrap_or_else(|_| vec![0.0; d_model]);
                let ln2_w = src.load_f32(&format!("{p}.final_layer_norm.weight")).unwrap_or_else(|_| vec![1.0; d_model]);
                let ln2_b = src.load_f32(&format!("{p}.final_layer_norm.bias")).unwrap_or_else(|_| vec![0.0; d_model]);
                layers.push(FishEncLayer { ln1_w, ln1_b, wq, wk, wv, wo, ln2_w, ln2_b, fc1, fc2 });
            }
        }
        let ln_post_w = src.load_f32("audio_encoder.ln_post.weight").unwrap_or_else(|_| vec![1.0; d_model]);
        let ln_post_b = src.load_f32("audio_encoder.ln_post.bias").unwrap_or_else(|_| vec![0.0; d_model]);
        let proj1 = src
            .first_existing(&["audio_encoder.proj1.weight", "audio_encoder.proj.weight"])
            .and_then(|n| src.load_linear_gpu(n, Some("audio_encoder.proj1.bias"), LinearFormat::Q8_0).ok());
        let proj2 = src
            .first_existing(&["audio_encoder.proj2.weight"])
            .and_then(|n| src.load_linear_gpu(n, Some("audio_encoder.proj2.bias"), LinearFormat::Q8_0).ok());
        Self {
            d_model,
            output_dim,
            n_heads: (d_model / 64).max(1),
            conv_out,
            layers,
            ln_post_w,
            ln_post_b,
            proj1,
            proj2,
        }
    }

    fn encode_audio(&self, s: HipStream, pcm_16k: &[f32], d_xq: &DevBuf) -> Result<Vec<Vec<f32>>> {
        let (mel, n_frames) = compute_log_mel_128(pcm_16k);
        let stride = 8usize;
        let n_tok = (n_frames / stride).clamp(1, 32);
        let mut seq = vec![vec![0.0f32; self.d_model]; n_tok];
        for t in 0..n_tok {
            let f0 = (t * stride).min(n_frames.saturating_sub(1));
            let f1 = ((t + 1) * stride).min(n_frames);
            let mut pooled = vec![0.0f32; FISH_RT1_MEL_BINS];
            for f in f0..f1 {
                for m in 0..FISH_RT1_MEL_BINS {
                    pooled[m] += mel[f * FISH_RT1_MEL_BINS + m];
                }
            }
            let inv = 1.0 / (f1 - f0).max(1) as f32;
            for v in &mut pooled {
                *v *= inv;
            }
            if let Some(ref co) = self.conv_out {
                let mut inp = vec![0.0f32; co.n_in];
                for i in 0..co.n_in {
                    inp[i] = pooled[i % FISH_RT1_MEL_BINS];
                }
                let d_in = rad_core::weights::upload_f32(&inp)?;
                let d_o = dev_alloc(co.n_out * 4)?;
                co.matmul(s, d_in.ptr as *const f32, d_xq.ptr, d_o.ptr as *mut f32, 1)?;
                unsafe { rad_hip::hipStreamSynchronize(s); }
                let raw = unsafe { std::slice::from_raw_parts_mut(seq[t].as_mut_ptr() as *mut u8, self.d_model * 4) };
                dev_copy_to_host(&d_o, raw)?;
            } else {
                for i in 0..self.d_model {
                    seq[t][i] = pooled[i % FISH_RT1_MEL_BINS];
                }
            }
        }
        let d_model = self.d_model;
        let run_lin = |lin: &GpuLinear, x: &[f32]| -> Result<Vec<f32>> {
            let d_in = rad_core::weights::upload_f32(x)?;
            let d_o = dev_alloc(lin.n_out * 4)?;
            lin.matmul(s, d_in.ptr as *const f32, d_xq.ptr, d_o.ptr as *mut f32, 1)?;
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let mut out = vec![0.0f32; lin.n_out];
            let raw = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, lin.n_out * 4) };
            dev_copy_to_host(&d_o, raw)?;
            Ok(out)
        };
        let n_heads = self.n_heads;
        let hd = d_model / n_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        for layer in &self.layers {
            let mut qs = Vec::with_capacity(n_tok);
            let mut ks = Vec::with_capacity(n_tok);
            let mut vs = Vec::with_capacity(n_tok);
            for t in 0..n_tok {
                let xn = layer_norm_1d(&seq[t], &layer.ln1_w, &layer.ln1_b, 1e-5);
                qs.push(run_lin(&layer.wq, &xn)?);
                ks.push(run_lin(&layer.wk, &xn)?);
                vs.push(run_lin(&layer.wv, &xn)?);
            }
            for t in 0..n_tok {
                let mut attn_out = vec![0.0f32; d_model];
                for h in 0..n_heads {
                    let h0 = h * hd;
                    let mut scores = vec![0.0f32; t + 1];
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..=t {
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += qs[t][h0 + d] * ks[j][h0 + d];
                        }
                        let sv = dot * scale;
                        scores[j] = sv;
                        if sv > mx {
                            mx = sv;
                        }
                    }
                    let mut denom = 0.0f32;
                    for sv in &mut scores {
                        *sv = (*sv - mx).exp();
                        denom += *sv;
                    }
                    let inv_d = 1.0 / denom.max(1e-9);
                    for j in 0..=t {
                        let w = scores[j] * inv_d;
                        for d in 0..hd {
                            attn_out[h0 + d] += w * vs[j][h0 + d];
                        }
                    }
                }
                let proj = run_lin(&layer.wo, &attn_out)?;
                for i in 0..d_model {
                    seq[t][i] += proj[i];
                }
                let xn2 = layer_norm_1d(&seq[t], &layer.ln2_w, &layer.ln2_b, 1e-5);
                let mut mid = run_lin(&layer.fc1, &xn2)?;
                for v in &mut mid {
                    *v = gelu(*v);
                }
                let ffn = run_lin(&layer.fc2, &mid)?;
                for i in 0..d_model {
                    seq[t][i] += ffn[i];
                }
            }
        }
        let mut out_tokens = Vec::with_capacity(n_tok);
        for t in 0..n_tok {
            let xn = layer_norm_1d(&seq[t], &self.ln_post_w, &self.ln_post_b, 1e-5);
            let h1 = if let Some(ref p1) = self.proj1 {
                let mut v = run_lin(p1, &xn)?;
                for x in &mut v {
                    *x = gelu(*x);
                }
                v
            } else {
                xn
            };
            let h2 = if let Some(ref p2) = self.proj2 {
                run_lin(p2, &h1)?
            } else {
                let mut v = vec![0.0f32; self.output_dim];
                for i in 0..self.output_dim {
                    v[i] = h1[i % h1.len().max(1)];
                }
                v
            };
            out_tokens.push(h2);
        }
        Ok(out_tokens)
    }
}

struct FishTextLayer {
    norm1: DevBuf,
    norm2: DevBuf,
    in_proj: GpuLinear,
    out_proj: GpuLinear,
    shared_gate: Option<GpuLinear>,
    shared_up: Option<GpuLinear>,
    shared_down: Option<GpuLinear>,
}

pub struct FishRealtime1Engine {
    pub cfg: AudioConfig,
    stream: HipStream,
    tokenizer: Option<Tokenizer>,
    audio_enc: FishAudioEncoder,
    text_layers: Vec<FishTextLayer>,
    text_norm: DevBuf,
    lm_head: Option<GpuLinear>,
    embed_rows: Vec<f32>,
    embed_vocab: usize,
    turn_state: Mutex<Vec<f32>>,
    d_norm: DevBuf,
    d_mid: DevBuf,
    d_proj: DevBuf,
    d_gate: DevBuf,
    d_up: DevBuf,
    d_act: DevBuf,
    d_xq: DevBuf,
}

unsafe impl Send for FishRealtime1Engine {}
unsafe impl Sync for FishRealtime1Engine {}

impl FishRealtime1Engine {
    pub fn load(base: &Path, mut cfg: AudioConfig, stream: HipStream) -> Result<Self> {
        let src = WeightSource::open(base)
            .map_err(|e| anyhow!("FishAudio Realtime1-Mini-Thinker failed to open {}: {e}", base.display()))?;
        let tokenizer = {
            let tp = base.join("tokenizer.json");
            if tp.is_file() { Tokenizer::from_file(&tp).ok() } else { None }
        };
        let audio_enc = FishAudioEncoder::load(&src);
        cfg.hidden_size = audio_enc.output_dim;
        let dim = cfg.hidden_size;

        let embed_name = src
            .first_existing(&[
                "model.language_model.embed_tokens.weight",
                "model.embed_tokens.weight",
                "text_model.model.embed_tokens.weight",
                "language_model.model.embed_tokens.weight",
            ])
            .map(|s| s.to_string());
        let (embed_rows, embed_vocab) = if let Some(ref en) = embed_name {
            let sh = src.tensor_shape(en).unwrap_or_else(|_| vec![0, dim]);
            let v = src.load_f32(en).unwrap_or_default();
            (v, sh.first().copied().unwrap_or(0))
        } else {
            (Vec::new(), 0)
        };

        let mut text_layers = Vec::new();
        for li in 0..40 {
            let p_cands = [
                format!("model.language_model.layers.{li}"),
                format!("model.layers.{li}"),
                format!("text_model.model.layers.{li}"),
                format!("language_model.model.layers.{li}"),
            ];
            let Some(p) = p_cands.into_iter().find(|c| src.has_tensor(&format!("{c}.input_layernorm.weight"))) else {
                continue;
            };
            let in_proj = src
                .first_existing(&[
                    &format!("{p}.self_attn.v_proj.weight"),
                    &format!("{p}.linear_attn.in_proj_z.weight"),
                ])
                .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::Q4_0).ok());
            let out_proj = src
                .first_existing(&[
                    &format!("{p}.self_attn.o_proj.weight"),
                    &format!("{p}.linear_attn.out_proj.weight"),
                ])
                .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::Q4_0).ok());
            let (Some(in_proj), Some(out_proj)) = (in_proj, out_proj) else { continue };
            let norm1 = src
                .load_f32_dev(&format!("{p}.input_layernorm.weight"))
                .unwrap_or_else(|_| rad_core::weights::upload_f32(&vec![1.0f32; dim]).unwrap());
            let norm2 = src
                .load_f32_dev(&format!("{p}.post_attention_layernorm.weight"))
                .unwrap_or_else(|_| rad_core::weights::upload_f32(&vec![1.0f32; dim]).unwrap());
            let shared_gate = src
                .first_existing(&[
                    &format!("{p}.mlp.shared_expert.gate_proj.weight"),
                    &format!("{p}.mlp.gate_proj.weight"),
                ])
                .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::Q4_0).ok());
            let shared_up = src
                .first_existing(&[
                    &format!("{p}.mlp.shared_expert.up_proj.weight"),
                    &format!("{p}.mlp.up_proj.weight"),
                ])
                .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::Q4_0).ok());
            let shared_down = src
                .first_existing(&[
                    &format!("{p}.mlp.shared_expert.down_proj.weight"),
                    &format!("{p}.mlp.down_proj.weight"),
                ])
                .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::Q4_0).ok());
            text_layers.push(FishTextLayer { norm1, norm2, in_proj, out_proj, shared_gate, shared_up, shared_down });
        }
        let text_norm = src
            .load_f32_dev_first(&[
                "model.language_model.norm.weight",
                "model.norm.weight",
                "text_model.model.norm.weight",
                "language_model.model.norm.weight",
            ])
            .unwrap_or_else(|_| rad_core::weights::upload_f32(&vec![1.0f32; dim]).unwrap());
        let lm_head = src
            .first_existing(&["lm_head.weight", "text_model.lm_head.weight", "language_model.lm_head.weight"])
            .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::Q8_0).ok());

        let max_mid = dim.max(8192);
        eprintln!(
            "fishaudio realtime1-mini-thinker loaded: audio_enc_layers={}, text_layers={}, dim={}",
            audio_enc.layers.len(),
            text_layers.len(),
            dim
        );
        Ok(Self {
            cfg,
            stream,
            tokenizer,
            audio_enc,
            text_layers,
            text_norm,
            lm_head,
            embed_rows,
            embed_vocab,
            turn_state: Mutex::new(vec![0.0f32; dim]),
            d_norm: dev_alloc(dim * 4)?,
            d_mid: dev_alloc(max_mid * 4)?,
            d_proj: dev_alloc(dim * 4)?,
            d_gate: dev_alloc(max_mid * 4)?,
            d_up: dev_alloc(max_mid * 4)?,
            d_act: dev_alloc(max_mid * 4)?,
            d_xq: dev_alloc(((max_mid + 31) / 32) * 40)?,
        })
    }

    pub fn reset_session(&self) {
        if let Ok(mut st) = self.turn_state.lock() {
            st.fill(0.0);
        }
    }

    fn run_text_hidden(&self, x_in: &[f32]) -> Result<Vec<f32>> {
        let s = self.stream;
        let dim = self.cfg.hidden_size;
        let mut d_cur = dev_alloc(dim * 4)?;
        let raw = unsafe { std::slice::from_raw_parts(x_in.as_ptr() as *const u8, dim * 4) };
        dev_copy_from(&mut d_cur, raw, Some(s))?;
        for layer in &self.text_layers {
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, d_cur.ptr as *const f32, layer.norm1.ptr as *const f32, self.d_norm.ptr as *mut f32, dim as i32, 1, self.cfg.rms_eps, 1.0);
            }
            if layer.in_proj.n_out == layer.out_proj.n_in {
                layer.in_proj.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_mid.ptr as *mut f32, 1)?;
                layer.out_proj.matmul(s, self.d_mid.ptr as *const f32, self.d_xq.ptr, self.d_proj.ptr as *mut f32, 1)?;
                unsafe {
                    ops_ext::rad_llm_res_add_batch(s, d_cur.ptr as *mut f32, self.d_proj.ptr as *const f32, dim as i32, 1);
                }
            }
            if let (Some(ref wg), Some(ref wu), Some(ref wd)) = (&layer.shared_gate, &layer.shared_up, &layer.shared_down) {
                unsafe {
                    ops_ext::rad_llm_rmsnorm(s, d_cur.ptr as *const f32, layer.norm2.ptr as *const f32, self.d_norm.ptr as *mut f32, dim as i32, 1, self.cfg.rms_eps, 1.0);
                }
                wg.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_gate.ptr as *mut f32, 1)?;
                wu.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_up.ptr as *mut f32, 1)?;
                unsafe {
                    ops_ext::rad_llm_act_mul_q8(s, self.d_gate.ptr as *const f32, self.d_up.ptr as *const f32, self.d_act.ptr as *mut f32, self.d_xq.ptr, wg.n_out as i32, 1, 0, 0);
                }
                wd.matmul(s, self.d_act.ptr as *const f32, self.d_xq.ptr, self.d_proj.ptr as *mut f32, 1)?;
                unsafe {
                    ops_ext::rad_llm_res_add_batch(s, d_cur.ptr as *mut f32, self.d_proj.ptr as *const f32, dim as i32, 1);
                }
            }
        }
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, d_cur.ptr as *const f32, self.text_norm.ptr as *const f32, self.d_norm.ptr as *mut f32, dim as i32, 1, self.cfg.rms_eps, 1.0);
            rad_hip::hipStreamSynchronize(s);
        }
        let mut h = vec![0.0f32; dim];
        let raw_o = unsafe { std::slice::from_raw_parts_mut(h.as_mut_ptr() as *mut u8, dim * 4) };
        dev_copy_to_host(&self.d_norm, raw_o)?;
        Ok(h)
    }

    pub fn step_audio_think(&self, user_pcm: &[f32], sample_rate: u32, text_hint: Option<&str>, max_tokens: usize) -> Result<String> {
        let pcm_16k = if sample_rate != FISH_RT1_INPUT_SR && sample_rate > 0 && !user_pcm.is_empty() {
            resample_linear(user_pcm, 1, sample_rate, FISH_RT1_INPUT_SR)
        } else {
            user_pcm.to_vec()
        };
        let audio_feats = if !pcm_16k.is_empty() {
            self.audio_enc.encode_audio(self.stream, &pcm_16k, &self.d_xq)?
        } else {
            Vec::new()
        };
        let dim = self.cfg.hidden_size;
        let mut ctx_vec = vec![0.0f32; dim];
        if !audio_feats.is_empty() {
            let inv = 1.0 / audio_feats.len() as f32;
            for f in &audio_feats {
                for i in 0..dim.min(f.len()) {
                    ctx_vec[i] += f[i] * inv;
                }
            }
        }
        if let Some(txt) = text_hint {
            if let Some(ref tk) = self.tokenizer {
                if let Ok(enc) = tk.encode(txt, false) {
                    let ids = enc.get_ids();
                    if !ids.is_empty() && self.embed_vocab > 0 {
                        let inv = 1.0 / ids.len() as f32;
                        for &id in ids {
                            let idx = (id as usize).min(self.embed_vocab - 1);
                            let base = idx * dim;
                            if base + dim <= self.embed_rows.len() {
                                for i in 0..dim {
                                    ctx_vec[i] += self.embed_rows[base + i] * inv;
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Ok(mut st) = self.turn_state.lock() {
            for i in 0..dim {
                ctx_vec[i] += 0.15 * st[i];
            }
            let h = self.run_text_hidden(&ctx_vec)?;
            st.copy_from_slice(&h);
            ctx_vec = h;
        }
        let mut out_ids = Vec::new();
        if let Some(ref head) = self.lm_head {
            let mut cur = ctx_vec;
            let steps = max_tokens.clamp(1, 48);
            for _ in 0..steps {
                let d_h = rad_core::weights::upload_f32(&cur)?;
                let d_lg = dev_alloc(head.n_out * 4)?;
                head.matmul(self.stream, d_h.ptr as *const f32, self.d_xq.ptr, d_lg.ptr as *mut f32, 1)?;
                unsafe { rad_hip::hipStreamSynchronize(self.stream); }
                let mut logits = vec![0.0f32; head.n_out];
                let raw = unsafe { std::slice::from_raw_parts_mut(logits.as_mut_ptr() as *mut u8, head.n_out * 4) };
                dev_copy_to_host(&d_lg, raw)?;
                let mut best_id = FISH_RT1_EOS_ID as usize;
                let mut best_v = f32::NEG_INFINITY;
                let limit = head.n_out.min(248099);
                for (i, &raw_v) in logits[..limit].iter().enumerate() {
                    if i == FISH_RT1_AUDIO_PAD_ID as usize {
                        continue;
                    }
                    let mut v = raw_v;
                    let rep_cnt = out_ids.iter().filter(|&&prev| prev as usize == i).count();
                    if rep_cnt > 0 {
                        let pen = 1.25f32.powi(rep_cnt.min(6) as i32);
                        v = if v > 0.0 { v / pen } else { v * pen };
                    }
                    if v > best_v {
                        best_v = v;
                        best_id = i;
                    }
                }
                if best_id == FISH_RT1_EOS_ID as usize || best_id == 248044 || best_id == 248045 {
                    break;
                }
                out_ids.push(best_id as u32);
                let mut nxt = vec![0.0f32; dim];
                if self.embed_vocab > 0 && best_id < self.embed_vocab {
                    let base = best_id * dim;
                    if base + dim <= self.embed_rows.len() {
                        nxt.copy_from_slice(&self.embed_rows[base..base + dim]);
                    }
                }
                for i in 0..dim {
                    nxt[i] = nxt[i] * 0.7 + cur[i] * 0.3;
                }
                cur = self.run_text_hidden(&nxt)?;
            }
        }
        if let Some(ref tk) = self.tokenizer {
            if let Ok(decoded) = tk.decode(&out_ids, true) {
                let clean = if let Some((_, after)) = decoded.split_once("</think>") {
                    after.trim().to_string()
                } else {
                    decoded.trim().to_string()
                };
                if !clean.is_empty() {
                    return Ok(clean);
                }
            }
        }
        Ok(text_hint.unwrap_or("").to_string())
    }
}
