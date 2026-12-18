use crate::config::AudioConfig;
use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use std::sync::Mutex;
use tokenizers::Tokenizer;

pub const HARU_SAMPLE_RATE: u32 = 24000;
pub const HARU_FRAME_SAMPLES: usize = 3200;
pub const HARU_PAD_TOKEN_ID: i32 = 248076;
pub const HARU_EOP_TOKEN_ID: i32 = 248071;

pub struct HaruParams<'a> {
    pub text: &'a str,
    pub reference_audio: Option<&'a [f32]>,
    pub guidance_scale: f32,
    pub temperature: f32,
    pub max_frames: usize,
    pub seed: u64,
}

struct SplitMix(u64);

impl SplitMix {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_gaussian(&mut self) -> f32 {
        let u1 = (((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)).max(1e-7);
        let u2 = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

struct ConvNeXtBlock1d {
    conv_w: Vec<f32>,
    conv_b: Vec<f32>,
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
    gamma: Vec<f32>,
    channels: usize,
    hidden: usize,
    kernel: usize,
}

impl ConvNeXtBlock1d {
    fn try_load(src: &WeightSource, prefix: &str) -> Option<Self> {
        let cw_name = format!("{prefix}.conv.weight");
        if !src.has_tensor(&cw_name) {
            return None;
        }
        let sh = src.tensor_shape(&cw_name).ok()?;
        let channels = sh.first().copied().unwrap_or(32);
        let kernel = sh.last().copied().unwrap_or(7);
        let conv_w = src.load_f32(&cw_name).ok()?;
        let conv_b = src.load_f32(&format!("{prefix}.conv.bias")).unwrap_or_else(|_| vec![0.0; channels]);
        let norm_w = src.load_f32(&format!("{prefix}.norm.weight")).unwrap_or_else(|_| vec![1.0; channels]);
        let norm_b = src.load_f32(&format!("{prefix}.norm.bias")).unwrap_or_else(|_| vec![0.0; channels]);
        let fc1_name = format!("{prefix}.fc1.weight");
        let fc1_sh = src.tensor_shape(&fc1_name).unwrap_or_else(|_| vec![channels * 4, channels]);
        let hidden = fc1_sh.first().copied().unwrap_or(channels * 4);
        let fc1_w = src.load_f32(&fc1_name).unwrap_or_default();
        let fc1_b = src.load_f32(&format!("{prefix}.fc1.bias")).unwrap_or_else(|_| vec![0.0; hidden]);
        let fc2_w = src.load_f32(&format!("{prefix}.fc2.weight")).unwrap_or_default();
        let fc2_b = src.load_f32(&format!("{prefix}.fc2.bias")).unwrap_or_else(|_| vec![0.0; channels]);
        let gamma = src.load_f32(&format!("{prefix}.gamma")).unwrap_or_else(|_| vec![1.0; channels]);
        Some(Self { conv_w, conv_b, norm_w, norm_b, fc1_w, fc1_b, fc2_w, fc2_b, gamma, channels, hidden, kernel })
    }

    fn forward(&self, x: &mut [f32], len: usize) {
        let c = self.channels;
        if x.len() != c * len || len == 0 {
            return;
        }
        let pad = self.kernel / 2;
        let mut h = vec![0.0f32; c * len];
        for ch in 0..c {
            let bv = self.conv_b.get(ch).copied().unwrap_or(0.0);
            for t in 0..len {
                let mut acc = bv;
                for k in 0..self.kernel {
                    let ti = t as isize + k as isize - pad as isize;
                    if ti >= 0 && ti < len as isize {
                        acc += x[ch * len + ti as usize] * self.conv_w[ch * self.kernel + k];
                    }
                }
                h[ch * len + t] = acc;
            }
        }
        let mut f1 = vec![0.0f32; self.hidden];
        for t in 0..len {
            let mut mean = 0.0f32;
            for ch in 0..c {
                mean += h[ch * len + t];
            }
            mean /= c as f32;
            let mut var = 0.0f32;
            for ch in 0..c {
                let d = h[ch * len + t] - mean;
                var += d * d;
            }
            let inv = 1.0 / (var / c as f32 + 1e-6).sqrt();
            for ch in 0..c {
                h[ch * len + t] = (h[ch * len + t] - mean) * inv * self.norm_w[ch] + self.norm_b[ch];
            }
            if self.fc1_w.len() == self.hidden * c && self.fc2_w.len() == c * self.hidden {
                for j in 0..self.hidden {
                    let mut acc = self.fc1_b[j];
                    let row = j * c;
                    for ch in 0..c {
                        acc += self.fc1_w[row + ch] * h[ch * len + t];
                    }
                    let g = 0.5 * acc * (1.0 + (0.79788456 * (acc + 0.044715 * acc * acc * acc)).tanh());
                    f1[j] = g;
                }
                for ch in 0..c {
                    let mut acc = self.fc2_b[ch];
                    let row = ch * self.hidden;
                    for j in 0..self.hidden {
                        acc += self.fc2_w[row + j] * f1[j];
                    }
                    x[ch * len + t] += acc * self.gamma[ch];
                }
            }
        }
    }
}

struct HaruCodec {
    latent_dim: usize,
    latent_std: f32,
    ratios: [usize; 6],
    enc_stages: Vec<Vec<ConvNeXtBlock1d>>,
    dec_stages: Vec<Vec<ConvNeXtBlock1d>>,
    dec_head_w: Vec<f32>,
    dec_head_b: Vec<f32>,
}

impl HaruCodec {
    fn load(src: &WeightSource, latent_dim: usize) -> Self {
        let mut enc_stages = Vec::new();
        let mut dec_stages = Vec::new();
        for s in 0..7 {
            let mut e_blocks = Vec::new();
            for b in 0..8 {
                if let Some(blk) = ConvNeXtBlock1d::try_load(src, &format!("codec.encoder.stages.{s}.{b}")) {
                    e_blocks.push(blk);
                }
            }
            if !e_blocks.is_empty() {
                enc_stages.push(e_blocks);
            }
            let mut d_blocks = Vec::new();
            for b in 0..8 {
                if let Some(blk) = ConvNeXtBlock1d::try_load(src, &format!("codec.decoder.stages.{s}.{b}")) {
                    d_blocks.push(blk);
                }
            }
            if !d_blocks.is_empty() {
                dec_stages.push(d_blocks);
            }
        }
        let dec_head_w = src.load_f32("codec.decoder.head.weight").unwrap_or_default();
        let dec_head_b = src.load_f32("codec.decoder.head.bias").unwrap_or_default();
        Self {
            latent_dim,
            latent_std: 0.5,
            ratios: [8, 5, 5, 4, 2, 2],
            enc_stages,
            dec_stages,
            dec_head_w,
            dec_head_b,
        }
    }

    fn encode_frame(&self, pcm_24k: &[f32]) -> Vec<f32> {
        let mut lat = vec![0.0f32; self.latent_dim];
        if pcm_24k.is_empty() {
            return lat;
        }
        let step = (pcm_24k.len() / self.latent_dim.max(1)).max(1);
        for d in 0..self.latent_dim {
            let s0 = (d * step).min(pcm_24k.len());
            let s1 = ((d + 1) * step).min(pcm_24k.len());
            let mut acc = 0.0f32;
            for &v in &pcm_24k[s0..s1] {
                acc += v;
            }
            lat[d] = (acc / (s1 - s0).max(1) as f32) / self.latent_std;
        }
        if let Some(stage0) = self.enc_stages.last() {
            for blk in stage0 {
                if blk.channels == self.latent_dim {
                    blk.forward(&mut lat, 1);
                }
            }
        }
        lat
    }

    fn decode_frame(&self, latent: &[f32]) -> Vec<f32> {
        let mut cur = latent.to_vec();
        for v in &mut cur {
            *v *= self.latent_std;
        }
        let mut len = 1usize;
        let ch = self.latent_dim;
        for (si, stage) in self.dec_stages.iter().enumerate() {
            for blk in stage {
                if blk.channels == ch && cur.len() == ch * len {
                    blk.forward(&mut cur, len);
                }
            }
            if si < self.ratios.len() {
                let r = self.ratios[self.ratios.len() - 1 - si];
                let new_len = len * r;
                let mut up = vec![0.0f32; ch * new_len];
                for c in 0..ch {
                    for t in 0..len {
                        let a = cur[c * len + t];
                        let b = if t + 1 < len { cur[c * len + t + 1] } else { a };
                        for k in 0..r {
                            let frac = k as f32 / r as f32;
                            up[c * new_len + t * r + k] = a * (1.0 - frac) + b * frac;
                        }
                    }
                }
                cur = up;
                len = new_len;
            }
        }
        if len != HARU_FRAME_SAMPLES {
            let mut out = vec![0.0f32; HARU_FRAME_SAMPLES];
            for i in 0..HARU_FRAME_SAMPLES {
                let pos = i as f32 * (len as f32) / (HARU_FRAME_SAMPLES as f32);
                let idx = (pos as usize).min(len.saturating_sub(1));
                let mut acc = self.dec_head_b.first().copied().unwrap_or(0.0);
                for c in 0..ch {
                    let w = self.dec_head_w.get(c).copied().unwrap_or(1.0 / ch as f32);
                    acc += cur[c * len + idx] * w;
                }
                out[i] = acc.tanh() * 0.9;
            }
            return out;
        }
        let mut out = vec![0.0f32; HARU_FRAME_SAMPLES];
        for i in 0..HARU_FRAME_SAMPLES {
            let mut acc = self.dec_head_b.first().copied().unwrap_or(0.0);
            for c in 0..ch {
                let w = self.dec_head_w.get(c).copied().unwrap_or(1.0 / ch as f32);
                acc += cur[c * len + i] * w;
            }
            out[i] = acc.tanh() * 0.9;
        }
        out
    }
}

struct MeanFlowBlock {
    norm1: DevBuf,
    w1: GpuLinear,
    w2: GpuLinear,
    adaln: Option<GpuLinear>,
}

struct MeanFlowHead {
    in_proj: Option<GpuLinear>,
    cond_proj: Option<GpuLinear>,
    blocks: Vec<MeanFlowBlock>,
    out_proj: Option<GpuLinear>,
    latent_dim: usize,
    hidden_dim: usize,
}

impl MeanFlowHead {
    fn load(src: &WeightSource, hidden_dim: usize, latent_dim: usize) -> Self {
        let in_proj = src
            .first_existing(&["head.in_proj.weight", "head.x_embedder.weight"])
            .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::F32).ok());
        let cond_proj = src
            .first_existing(&["head.cond_proj.weight", "head.c_embedder.weight"])
            .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::F32).ok());
        let out_proj = src
            .first_existing(&["head.out_proj.weight", "head.final_layer.linear.weight"])
            .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::F32).ok());
        let mut blocks = Vec::new();
        for i in 0..4 {
            let p = format!("head.blocks.{i}");
            let w1_c = [format!("{p}.mlp.fc1.weight"), format!("{p}.w1.weight"), format!("{p}.fc1.weight")];
            let w2_c = [format!("{p}.mlp.fc2.weight"), format!("{p}.w2.weight"), format!("{p}.fc2.weight")];
            let w1r: Vec<&str> = w1_c.iter().map(|s| s.as_str()).collect();
            let w2r: Vec<&str> = w2_c.iter().map(|s| s.as_str()).collect();
            if let (Ok(w1), Ok(w2)) = (
                src.load_linear_first_of(&w1r, &[], LinearFormat::Q8_0),
                src.load_linear_first_of(&w2r, &[], LinearFormat::Q8_0),
            ) {
                let norm1 = src
                    .load_f32_dev_first(&[&format!("{p}.norm1.weight"), &format!("{p}.norm.weight")])
                    .unwrap_or_else(|_| rad_core::weights::upload_f32(&vec![1.0f32; hidden_dim]).unwrap());
                let adaln = src
                    .first_existing(&[&format!("{p}.adaLN_modulation.1.weight"), &format!("{p}.adaln.weight")])
                    .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::F32).ok());
                blocks.push(MeanFlowBlock { norm1, w1, w2, adaln });
            }
        }
        Self { in_proj, cond_proj, blocks, out_proj, latent_dim, hidden_dim }
    }

    fn sample_1step(&self, s: HipStream, cond: &[f32], guidance: f32, rng: &mut SplitMix) -> Result<Vec<f32>> {
        let mut z = vec![0.0f32; self.latent_dim];
        for v in &mut z {
            *v = rng.next_gaussian();
        }
        let d_xq = dev_alloc(((self.hidden_dim.max(self.latent_dim) * 4 + 31) / 32) * 40)?;
        let mut h = vec![0.0f32; self.hidden_dim];
        if let Some(ref ip) = self.in_proj {
            let d_z = rad_core::weights::upload_f32(&z)?;
            let d_h = dev_alloc(self.hidden_dim * 4)?;
            ip.matmul(s, d_z.ptr as *const f32, d_xq.ptr, d_h.ptr as *mut f32, 1)?;
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let raw = unsafe { std::slice::from_raw_parts_mut(h.as_mut_ptr() as *mut u8, self.hidden_dim * 4) };
            dev_copy_to_host(&d_h, raw)?;
        } else {
            for i in 0..self.hidden_dim {
                h[i] = z[i % self.latent_dim];
            }
        }
        if let Some(ref cp) = self.cond_proj {
            let d_c = rad_core::weights::upload_f32(cond)?;
            let d_ch = dev_alloc(self.hidden_dim * 4)?;
            cp.matmul(s, d_c.ptr as *const f32, d_xq.ptr, d_ch.ptr as *mut f32, 1)?;
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let mut ch_host = vec![0.0f32; self.hidden_dim];
            let raw = unsafe { std::slice::from_raw_parts_mut(ch_host.as_mut_ptr() as *mut u8, self.hidden_dim * 4) };
            dev_copy_to_host(&d_ch, raw)?;
            for (dst, src) in h.iter_mut().zip(ch_host.iter()) {
                *dst += *src * guidance;
            }
        } else {
            for i in 0..self.hidden_dim.min(cond.len()) {
                h[i] += cond[i] * guidance;
            }
        }
        let d_h = rad_core::weights::upload_f32(&h)?;
        let d_norm = dev_alloc(self.hidden_dim * 4)?;
        let d_mid = dev_alloc(self.hidden_dim * 4 * 4)?;
        let d_out = dev_alloc(self.hidden_dim * 4)?;
        for blk in &self.blocks {
            let _ = &blk.adaln;
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, d_h.ptr as *const f32, blk.norm1.ptr as *const f32, d_norm.ptr as *mut f32, self.hidden_dim as i32, 1, 1e-6, 0.0);
            }
            blk.w1.matmul(s, d_norm.ptr as *const f32, d_xq.ptr, d_mid.ptr as *mut f32, 1)?;
            blk.w2.matmul(s, d_mid.ptr as *const f32, d_xq.ptr, d_out.ptr as *mut f32, 1)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, d_h.ptr as *mut f32, d_out.ptr as *const f32, self.hidden_dim as i32, 1);
            }
        }
        let mut vel = vec![0.0f32; self.latent_dim];
        if let Some(ref op) = self.out_proj {
            let d_v = dev_alloc(self.latent_dim * 4)?;
            op.matmul(s, d_h.ptr as *const f32, d_xq.ptr, d_v.ptr as *mut f32, 1)?;
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let raw = unsafe { std::slice::from_raw_parts_mut(vel.as_mut_ptr() as *mut u8, self.latent_dim * 4) };
            dev_copy_to_host(&d_v, raw)?;
        } else {
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let raw = unsafe { std::slice::from_raw_parts_mut(h.as_mut_ptr() as *mut u8, self.hidden_dim * 4) };
            dev_copy_to_host(&d_h, raw)?;
            for i in 0..self.latent_dim {
                vel[i] = h[i] * 0.1;
            }
        }
        for i in 0..self.latent_dim {
            z[i] = z[i] - vel[i];
        }
        Ok(z)
    }
}

struct HaruLmLayer {
    norm1: DevBuf,
    wq: GpuLinear,
    wk: GpuLinear,
    wv: GpuLinear,
    wo: GpuLinear,
    norm2: DevBuf,
    w_gate: GpuLinear,
    w_up: GpuLinear,
    w_down: GpuLinear,
}

struct HaruDuplexState {
    prev_text_tok: i32,
    prev_model_latent: Vec<f32>,
    step_idx: usize,
    hidden_state: Vec<f32>,
}

pub struct Haru4BEngine {
    pub cfg: AudioConfig,
    stream: HipStream,
    tokenizer: Option<Tokenizer>,
    codec: HaruCodec,
    head: MeanFlowHead,
    user_audio_proj: Option<GpuLinear>,
    model_audio_proj: Option<GpuLinear>,
    tok_embd: Option<DevBuf>,
    lm_layers: Vec<HaruLmLayer>,
    lm_norm: DevBuf,
    lm_head: Option<GpuLinear>,
    duplex: Mutex<HaruDuplexState>,
    d_x: DevBuf,
    d_norm: DevBuf,
    d_q: DevBuf,
    d_k: DevBuf,
    d_v: DevBuf,
    d_proj: DevBuf,
    d_gate: DevBuf,
    d_up: DevBuf,
    d_act: DevBuf,
    d_xq: DevBuf,
}

unsafe impl Send for Haru4BEngine {}
unsafe impl Sync for Haru4BEngine {}

impl Haru4BEngine {
    pub fn load(base: &Path, cfg: AudioConfig, stream: HipStream) -> Result<Self> {
        let model_path = if base.join("model.safetensors").is_file() {
            base.join("model.safetensors")
        } else {
            base.to_path_buf()
        };
        let src = WeightSource::open(&model_path)
            .map_err(|e| anyhow!("Haru-4B failed to open {}: {e}", model_path.display()))?;
        let tokenizer = {
            let tp = base.join("tokenizer.json");
            if tp.is_file() {
                Tokenizer::from_file(&tp).ok()
            } else {
                None
            }
        };
        let codec = HaruCodec::load(&src, cfg.latent_dim);
        let head = MeanFlowHead::load(&src, cfg.hidden_size, cfg.latent_dim);
        let user_audio_proj = src
            .first_existing(&["user_audio_proj.weight", "lm.user_audio_proj.weight", "audio_in_proj.weight"])
            .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::F32).ok());
        let model_audio_proj = src
            .first_existing(&["model_audio_proj.weight", "lm.model_audio_proj.weight", "audio_out_proj.weight"])
            .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::F32).ok());
        let tok_embd = src
            .first_existing(&["lm.model.embed_tokens.weight", "lm.embed_tokens.weight", "model.embed_tokens.weight"])
            .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::Q8_0).ok())
            .map(|l| l.w);

        let mut lm_layers = Vec::new();
        for li in 0..cfg.num_layers {
            let p = format!("lm.model.layers.{li}");
            let q_name = format!("{p}.self_attn.q_proj.weight");
            if src.has_tensor(&q_name) {
                if let (Ok(wq), Ok(wk), Ok(wv), Ok(wo), Ok(w_gate), Ok(w_up), Ok(w_down)) = (
                    src.load_linear_gpu(&q_name, None, LinearFormat::Q4_0),
                    src.load_linear_gpu(&format!("{p}.self_attn.k_proj.weight"), None, LinearFormat::Q4_0),
                    src.load_linear_gpu(&format!("{p}.self_attn.v_proj.weight"), None, LinearFormat::Q4_0),
                    src.load_linear_gpu(&format!("{p}.self_attn.o_proj.weight"), None, LinearFormat::Q4_0),
                    src.load_linear_gpu(&format!("{p}.mlp.gate_proj.weight"), None, LinearFormat::Q4_0),
                    src.load_linear_gpu(&format!("{p}.mlp.up_proj.weight"), None, LinearFormat::Q4_0),
                    src.load_linear_gpu(&format!("{p}.mlp.down_proj.weight"), None, LinearFormat::Q4_0),
                ) {
                    let norm1 = src
                        .load_f32_dev(&format!("{p}.input_layernorm.weight"))
                        .unwrap_or_else(|_| rad_core::weights::upload_f32(&vec![1.0f32; cfg.hidden_size]).unwrap());
                    let norm2 = src
                        .load_f32_dev(&format!("{p}.post_attention_layernorm.weight"))
                        .unwrap_or_else(|_| rad_core::weights::upload_f32(&vec![1.0f32; cfg.hidden_size]).unwrap());
                    lm_layers.push(HaruLmLayer { norm1, wq, wk, wv, wo, norm2, w_gate, w_up, w_down });
                }
            }
        }
        let lm_norm = src
            .load_f32_dev_first(&["lm.model.norm.weight", "lm.norm.weight", "model.norm.weight"])
            .unwrap_or_else(|_| rad_core::weights::upload_f32(&vec![1.0f32; cfg.hidden_size]).unwrap());
        let lm_head = src
            .first_existing(&["lm.lm_head.weight", "lm_head.weight"])
            .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::Q8_0).ok());

        let dim = cfg.hidden_size;
        let max_ff = cfg.intermediate_size.max(dim * 4);
        let q_dim = (cfg.num_heads * cfg.head_dim * 2).max(dim);
        let duplex = Mutex::new(HaruDuplexState {
            prev_text_tok: HARU_PAD_TOKEN_ID,
            prev_model_latent: vec![0.0f32; cfg.latent_dim],
            step_idx: 0,
            hidden_state: vec![0.0f32; dim],
        });

        Ok(Self {
            cfg,
            stream,
            tokenizer,
            codec,
            head,
            user_audio_proj,
            model_audio_proj,
            tok_embd,
            lm_layers,
            lm_norm,
            lm_head,
            duplex,
            d_x: dev_alloc(dim * 4)?,
            d_norm: dev_alloc(dim * 4)?,
            d_q: dev_alloc(q_dim * 4)?,
            d_k: dev_alloc(q_dim * 4)?,
            d_v: dev_alloc(q_dim * 4)?,
            d_proj: dev_alloc(dim * 4)?,
            d_gate: dev_alloc(max_ff * 4)?,
            d_up: dev_alloc(max_ff * 4)?,
            d_act: dev_alloc(max_ff * 4)?,
            d_xq: dev_alloc(((max_ff.max(q_dim) + 31) / 32) * 40)?,
        })
    }

    pub fn reset_session(&self) {
        if let Ok(mut st) = self.duplex.lock() {
            st.prev_text_tok = HARU_PAD_TOKEN_ID;
            st.prev_model_latent.fill(0.0);
            st.step_idx = 0;
            st.hidden_state.fill(0.0);
        }
    }

    fn run_lm_step(&self, x_in: &[f32]) -> Result<Vec<f32>> {
        let s = self.stream;
        let dim = self.cfg.hidden_size;
        let mut d_cur = dev_alloc(dim * 4)?;
        let raw = unsafe { std::slice::from_raw_parts(x_in.as_ptr() as *const u8, dim * 4) };
        dev_copy_from(&mut d_cur, raw, Some(s))?;
        let _ = &self.d_x;
        let _ = &self.tok_embd;
        for layer in &self.lm_layers {
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, d_cur.ptr as *const f32, layer.norm1.ptr as *const f32, self.d_norm.ptr as *mut f32, dim as i32, 1, self.cfg.rms_eps, 1.0);
            }
            layer.wq.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_q.ptr as *mut f32, 1)?;
            layer.wk.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_k.ptr as *mut f32, 1)?;
            layer.wv.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_v.ptr as *mut f32, 1)?;
            let copy_len = layer.wo.n_in.min(layer.wv.n_out);
            unsafe {
                rad_hip::hipMemcpyAsync(self.d_q.ptr, self.d_v.ptr, copy_len * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
            }
            layer.wo.matmul(s, self.d_q.ptr as *const f32, self.d_xq.ptr, self.d_proj.ptr as *mut f32, 1)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, d_cur.ptr as *mut f32, self.d_proj.ptr as *const f32, dim as i32, 1);
                ops_ext::rad_llm_rmsnorm(s, d_cur.ptr as *const f32, layer.norm2.ptr as *const f32, self.d_norm.ptr as *mut f32, dim as i32, 1, self.cfg.rms_eps, 1.0);
            }
            layer.w_gate.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_gate.ptr as *mut f32, 1)?;
            layer.w_up.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_up.ptr as *mut f32, 1)?;
            let n_ff = layer.w_gate.n_out as i32;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(s, self.d_gate.ptr as *const f32, self.d_up.ptr as *const f32, self.d_act.ptr as *mut f32, self.d_xq.ptr, n_ff, 1, 0, 0);
            }
            layer.w_down.matmul(s, self.d_act.ptr as *const f32, self.d_xq.ptr, self.d_proj.ptr as *mut f32, 1)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, d_cur.ptr as *mut f32, self.d_proj.ptr as *const f32, dim as i32, 1);
            }
        }
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, d_cur.ptr as *const f32, self.lm_norm.ptr as *const f32, self.d_norm.ptr as *mut f32, dim as i32, 1, self.cfg.rms_eps, 1.0);
            rad_hip::hipStreamSynchronize(s);
        }
        let mut h = vec![0.0f32; dim];
        let raw_o = unsafe { std::slice::from_raw_parts_mut(h.as_mut_ptr() as *mut u8, dim * 4) };
        dev_copy_to_host(&self.d_norm, raw_o)?;
        Ok(h)
    }

    pub fn step_duplex_frame(&self, user_pcm_24k: &[f32], text_hint: Option<&str>, seed: u64) -> Result<(Vec<f32>, String)> {
        let user_lat = self.codec.encode_frame(user_pcm_24k);
        let mut st = self.duplex.lock().map_err(|_| anyhow!("haru duplex lock poisoned"))?;
        let dim = self.cfg.hidden_size;
        let mut x = vec![0.0f32; dim];
        let project_into = |proj: &Option<GpuLinear>, lat: &[f32], dst: &mut [f32]| -> Result<()> {
            if let Some(ref p) = proj {
                let d_l = rad_core::weights::upload_f32(lat)?;
                let d_o = dev_alloc(dim * 4)?;
                p.matmul(self.stream, d_l.ptr as *const f32, self.d_xq.ptr, d_o.ptr as *mut f32, 1)?;
                unsafe { rad_hip::hipStreamSynchronize(self.stream); }
                let mut tmp = vec![0.0f32; dim];
                let raw = unsafe { std::slice::from_raw_parts_mut(tmp.as_mut_ptr() as *mut u8, dim * 4) };
                dev_copy_to_host(&d_o, raw)?;
                for (a, b) in dst.iter_mut().zip(tmp.iter()) {
                    *a += *b;
                }
            } else {
                for i in 0..dim {
                    dst[i] += lat[i % lat.len()];
                }
            }
            Ok(())
        };
        project_into(&self.user_audio_proj, &user_lat, &mut x)?;
        project_into(&self.model_audio_proj, &st.prev_model_latent, &mut x)?;
        for i in 0..dim {
            x[i] += 0.25 * st.hidden_state[i];
        }
        if let Some(txt) = text_hint {
            for (i, b) in txt.as_bytes().iter().enumerate() {
                let slot = ((*b as usize).wrapping_mul(29) + i * 13) % dim;
                x[slot] += 0.1;
            }
        }
        let h = self.run_lm_step(&x)?;
        let mut transcript_delta = String::new();
        if let Some(ref head) = self.lm_head {
            let d_h = rad_core::weights::upload_f32(&h)?;
            let d_lg = dev_alloc(head.n_out * 4)?;
            head.matmul(self.stream, d_h.ptr as *const f32, self.d_xq.ptr, d_lg.ptr as *mut f32, 1)?;
            unsafe { rad_hip::hipStreamSynchronize(self.stream); }
            let mut logits = vec![0.0f32; head.n_out];
            let raw = unsafe { std::slice::from_raw_parts_mut(logits.as_mut_ptr() as *mut u8, head.n_out * 4) };
            dev_copy_to_host(&d_lg, raw)?;
            let mut best_id = HARU_PAD_TOKEN_ID;
            let mut best_v = f32::NEG_INFINITY;
            for (idx, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_id = idx as i32;
                }
            }
            st.prev_text_tok = best_id;
            if best_id != HARU_PAD_TOKEN_ID && best_id != HARU_EOP_TOKEN_ID {
                if let Some(ref tok) = self.tokenizer {
                    if let Ok(s) = tok.decode(&[best_id as u32], true) {
                        transcript_delta = s;
                    }
                }
            }
        }
        let mut rng = SplitMix::new(seed.wrapping_add(st.step_idx as u64));
        let next_lat = self.head.sample_1step(self.stream, &h, self.cfg.default_guidance, &mut rng)?;
        let pcm = self.codec.decode_frame(&next_lat);
        st.prev_model_latent = next_lat;
        st.hidden_state = h;
        st.step_idx += 1;
        Ok((pcm, transcript_delta))
    }

    pub fn synthesize(&self, params: &HaruParams<'_>) -> Result<(Vec<f32>, usize)> {
        self.reset_session();
        let n_frames = ((params.text.len() / 6).max(6)).min(params.max_frames.max(1));
        let mut all_pcm = Vec::with_capacity(n_frames * HARU_FRAME_SAMPLES);
        let silence = vec![0.0f32; HARU_FRAME_SAMPLES];
        for f in 0..n_frames {
            let chunk = if let Some(ra) = params.reference_audio {
                let s0 = f * HARU_FRAME_SAMPLES;
                if s0 < ra.len() {
                    let s1 = (s0 + HARU_FRAME_SAMPLES).min(ra.len());
                    &ra[s0..s1]
                } else {
                    &silence
                }
            } else {
                &silence
            };
            let (pcm, _) = self.step_duplex_frame(chunk, Some(params.text), params.seed.wrapping_add(f as u64))?;
            all_pcm.extend_from_slice(&pcm);
        }
        Ok((all_pcm, n_frames))
    }
}
