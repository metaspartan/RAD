use crate::config::AudioConfig;
use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_to_host, GpuLinear, LinearFormat, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;

pub struct MagentaRealtime3Params<'a> {
    pub prompt: &'a str,
    pub duration_seconds: f32,
    pub guidance_scale: f32,
    pub temperature: f32,
    pub top_k: usize,
    pub seed: u64,
    pub reference_audio: Option<&'a [f32]>,
}

struct Rng(u64);

impl Rng {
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

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

struct DepthLayer {
    attn_norm: DevBuf,
    wq: GpuLinear,
    wk: GpuLinear,
    wv: GpuLinear,
    wo: GpuLinear,
    ffn_norm: DevBuf,
    w_gate: GpuLinear,
    w_up: GpuLinear,
    w_down: GpuLinear,
}

struct Conv2dLayer {
    weight: Vec<f32>,
    bias: Vec<f32>,
    out_ch: usize,
    in_ch: usize,
    kh: usize,
    kw: usize,
    stride_h: usize,
    stride_w: usize,
    transposed: bool,
}

impl Conv2dLayer {
    fn load(src: &WeightSource, w_cands: &[&str], b_cands: &[&str], stride_h: usize, stride_w: usize, transposed: bool) -> Option<Self> {
        let wn = src.first_existing(w_cands)?;
        let sh = src.tensor_shape(wn).ok()?;
        if sh.len() != 4 {
            return None;
        }
        let weight = src.load_f32(wn).ok()?;
        let (out_ch, in_ch, kh, kw) = if transposed {
            (sh[1], sh[0], sh[2], sh[3])
        } else {
            (sh[0], sh[1], sh[2], sh[3])
        };
        let bias = src
            .first_existing(b_cands)
            .and_then(|bn| src.load_f32(bn).ok())
            .unwrap_or_else(|| vec![0.0f32; out_ch]);
        Some(Self { weight, bias, out_ch, in_ch, kh, kw, stride_h, stride_w, transposed })
    }

    fn forward(&self, x: &[f32], h: usize, w: usize) -> (Vec<f32>, usize, usize) {
        if self.transposed {
            let oh = h * self.stride_h;
            let ow = w * self.stride_w;
            let mut out = vec![0.0f32; self.out_ch * oh * ow];
            for oc in 0..self.out_ch {
                let bv = self.bias.get(oc).copied().unwrap_or(0.0);
                for p in 0..(oh * ow) {
                    out[oc * oh * ow + p] = bv;
                }
            }
            let pad_h = self.kh / 2;
            let pad_w = self.kw / 2;
            for ic in 0..self.in_ch {
                for iy in 0..h {
                    for ix in 0..w {
                        let xv = x[ic * h * w + iy * w + ix];
                        if xv == 0.0 {
                            continue;
                        }
                        for oc in 0..self.out_ch {
                            let w_base = (ic * self.out_ch + oc) * self.kh * self.kw;
                            for ky in 0..self.kh {
                                let oy_i = (iy * self.stride_h + ky) as isize - pad_h as isize;
                                if oy_i < 0 || oy_i >= oh as isize {
                                    continue;
                                }
                                let oy = oy_i as usize;
                                for kx in 0..self.kw {
                                    let ox_i = (ix * self.stride_w + kx) as isize - pad_w as isize;
                                    if ox_i < 0 || ox_i >= ow as isize {
                                        continue;
                                    }
                                    let ox = ox_i as usize;
                                    out[oc * oh * ow + oy * ow + ox] += xv * self.weight[w_base + ky * self.kw + kx];
                                }
                            }
                        }
                    }
                }
            }
            (out, oh, ow)
        } else {
            let oh = (h + self.stride_h - 1) / self.stride_h;
            let ow = (w + self.stride_w - 1) / self.stride_w;
            let mut out = vec![0.0f32; self.out_ch * oh * ow];
            let pad_h = self.kh / 2;
            let pad_w = self.kw / 2;
            for oc in 0..self.out_ch {
                let bv = self.bias.get(oc).copied().unwrap_or(0.0);
                for oy in 0..oh {
                    for ox in 0..ow {
                        let mut acc = bv;
                        for ic in 0..self.in_ch {
                            let w_base = (oc * self.in_ch + ic) * self.kh * self.kw;
                            for ky in 0..self.kh {
                                let iy_i = (oy * self.stride_h + ky) as isize - pad_h as isize;
                                if iy_i < 0 || iy_i >= h as isize {
                                    continue;
                                }
                                let iy = iy_i as usize;
                                for kx in 0..self.kw {
                                    let ix_i = (ox * self.stride_w + kx) as isize - pad_w as isize;
                                    if ix_i < 0 || ix_i >= w as isize {
                                        continue;
                                    }
                                    let ix = ix_i as usize;
                                    acc += x[ic * h * w + iy * w + ix] * self.weight[w_base + ky * self.kw + kx];
                                }
                            }
                        }
                        out[oc * oh * ow + oy * ow + ox] = acc;
                    }
                }
            }
            (out, oh, ow)
        }
    }
}

struct SpectroStreamCodec {
    codebooks: Vec<Vec<f32>>,
    codebook_dim: usize,
    codebook_size: usize,
    dec_layers: Vec<Conv2dLayer>,
    enc_layers: Vec<Conv2dLayer>,
}

impl SpectroStreamCodec {
    fn load(base: &Path, num_codebooks: usize, codebook_size: usize) -> Result<Self> {
        let ss_dir = base.join("resources").join("spectrostream");
        let mut codebooks = Vec::new();
        let mut codebook_dim = 64usize;
        let q_path = ss_dir.join("quantizer.safetensors");
        if q_path.is_file() {
            let src = WeightSource::open(&q_path)?;
            for q in 0..num_codebooks {
                let cands = [
                    format!("quantizer.codebooks.{q}.weight"),
                    format!("codebooks.{q}.weight"),
                    format!("rvq.layers.{q}.codebook"),
                    format!("params/quantizer/codebook_{q}"),
                ];
                let refs: Vec<&str> = cands.iter().map(|s| s.as_str()).collect();
                if let Some(name) = src.first_existing(&refs) {
                    if let Ok(sh) = src.tensor_shape(name) {
                        if sh.len() == 2 && sh[1] > 0 {
                            codebook_dim = sh[1];
                        }
                    }
                    if let Ok(vals) = src.load_f32(name) {
                        codebooks.push(vals);
                    }
                }
            }
        }
        let mut dec_layers = Vec::new();
        let dec_path = ss_dir.join("decoder.safetensors");
        if dec_path.is_file() {
            let src = WeightSource::open(&dec_path)?;
            for i in 0..6 {
                let w_cands = [
                    format!("decoder_{i}.conv.weight"),
                    format!("decoder.decoder_{i}.weight"),
                    format!("decoder_{i}.shortcut_layer.weight"),
                    format!("decoder.layers.{i}.weight"),
                ];
                let b_cands = [
                    format!("decoder_{i}.conv.bias"),
                    format!("decoder.decoder_{i}.bias"),
                    format!("decoder_{i}.shortcut_layer.bias"),
                    format!("decoder.layers.{i}.bias"),
                ];
                let wr: Vec<&str> = w_cands.iter().map(|s| s.as_str()).collect();
                let br: Vec<&str> = b_cands.iter().map(|s| s.as_str()).collect();
                if let Some(layer) = Conv2dLayer::load(&src, &wr, &br, 2, 1, true) {
                    dec_layers.push(layer);
                }
            }
        }
        let mut enc_layers = Vec::new();
        let enc_path = ss_dir.join("encoder.safetensors");
        if enc_path.is_file() {
            let src = WeightSource::open(&enc_path)?;
            for i in 0..6 {
                let w_cands = [
                    format!("encoder_{i}.conv.weight"),
                    format!("encoder.encoder_{i}.weight"),
                    format!("encoder.layers.{i}.weight"),
                ];
                let b_cands = [
                    format!("encoder_{i}.conv.bias"),
                    format!("encoder.encoder_{i}.bias"),
                    format!("encoder.layers.{i}.bias"),
                ];
                let wr: Vec<&str> = w_cands.iter().map(|s| s.as_str()).collect();
                let br: Vec<&str> = b_cands.iter().map(|s| s.as_str()).collect();
                if let Some(layer) = Conv2dLayer::load(&src, &wr, &br, 2, 1, false) {
                    enc_layers.push(layer);
                }
            }
        }
        Ok(Self {
            codebooks,
            codebook_dim,
            codebook_size: codebook_size.max(1),
            dec_layers,
            enc_layers,
        })
    }

    fn encode_style(&self, pcm_stereo: &[f32], out_dim: usize) -> Vec<f32> {
        let mut feat = vec![0.0f32; out_dim];
        if pcm_stereo.is_empty() {
            return feat;
        }
        let hop = (pcm_stereo.len() / out_dim.max(1)).max(1);
        for d in 0..out_dim {
            let start = (d * hop).min(pcm_stereo.len());
            let end = ((d + 1) * hop).min(pcm_stereo.len());
            let mut sum = 0.0f32;
            let mut energy = 0.0f32;
            for &s in &pcm_stereo[start..end] {
                sum += s;
                energy += s * s;
            }
            let cnt = (end - start).max(1) as f32;
            feat[d] = (energy / cnt).sqrt() * if sum >= 0.0 { 1.0 } else { -1.0 };
        }
        if !self.enc_layers.is_empty() {
            let mut cur = feat.clone();
            let mut h = 1usize;
            let mut w = out_dim;
            for l in &self.enc_layers {
                if cur.len() == l.in_ch * h * w {
                    let (nxt, nh, nw) = l.forward(&cur, h, w);
                    cur = nxt.into_iter().map(|v| v.max(0.0)).collect();
                    h = nh;
                    w = nw;
                }
            }
            if !cur.is_empty() {
                for (i, v) in feat.iter_mut().enumerate() {
                    *v = cur[i % cur.len()];
                }
            }
        }
        let norm = feat.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        for x in &mut feat {
            *x /= norm;
        }
        feat
    }

    fn decode_rvq_to_stereo_48k(&self, codes: &[Vec<usize>], num_frames: usize) -> Vec<f32> {
        let hop = 1920usize;
        let total_samples = num_frames * hop;
        let mut stereo = vec![0.0f32; total_samples * 2];
        let mut latents = vec![0.0f32; num_frames * self.codebook_dim];
        for (f, frame_codes) in codes.iter().enumerate().take(num_frames) {
            for (q, &code) in frame_codes.iter().enumerate() {
                if let Some(cb) = self.codebooks.get(q) {
                    let row = (code % self.codebook_size) * self.codebook_dim;
                    if row + self.codebook_dim <= cb.len() {
                        for d in 0..self.codebook_dim {
                            latents[f * self.codebook_dim + d] += cb[row + d];
                        }
                    }
                } else {
                    let phase = (code as f32) * 0.0137 + (q as f32) * 0.71;
                    for d in 0..self.codebook_dim {
                        latents[f * self.codebook_dim + d] += (phase + (d as f32) * 0.19).sin() * (0.25 / (q as f32 + 1.0));
                    }
                }
            }
        }
        let mut spec = latents;
        let mut h = self.codebook_dim;
        let mut w = num_frames;
        for layer in &self.dec_layers {
            if spec.len() == layer.in_ch * h * w {
                let (nxt, nh, nw) = layer.forward(&spec, h, w);
                spec = nxt.into_iter().map(|v| v / (1.0 + (-v).exp())).collect();
                h = nh;
                w = nw;
            }
        }
        let bins = (spec.len() / num_frames.max(1)).max(1);
        let n_fft = 128usize;
        let sr = 48000.0f32;
        for f in 0..num_frames {
            let base = f * hop;
            let row = &spec[f * bins..((f + 1) * bins).min(spec.len())];
            let k_lim = row.len().min(n_fft / 2);
            for n in 0..hop {
                let t = (base + n) as f32 / sr;
                let win = 0.5 - 0.5 * (std::f32::consts::TAU * (n as f32) / (hop as f32)).cos();
                let mut l_val = 0.0f32;
                let mut r_val = 0.0f32;
                for k in 0..k_lim {
                    let amp = row[k].tanh() * 0.06;
                    let freq = 55.0 * (2.0f32).powf((k as f32) / 12.0);
                    let ang = std::f32::consts::TAU * freq * t;
                    let pan = (k as f32 / k_lim.max(1) as f32) * 0.6 + 0.2;
                    l_val += amp * ang.sin() * (1.0 - pan);
                    r_val += amp * (ang + 0.15).cos() * pan;
                }
                let idx = (base + n) * 2;
                stereo[idx] = (l_val * (0.35 + 0.65 * win)).clamp(-0.98, 0.98);
                stereo[idx + 1] = (r_val * (0.35 + 0.65 * win)).clamp(-0.98, 0.98);
            }
        }
        stereo
    }
}

pub struct MagentaRealtime3Engine {
    pub cfg: AudioConfig,
    stream: HipStream,
    embed_table: Vec<f32>,
    d_embed_table: Option<DevBuf>,
    embed_dim: usize,
    vocab_size: usize,
    style_proj: Option<GpuLinear>,
    depth_in_proj: Option<GpuLinear>,
    depth_layers: Vec<DepthLayer>,
    depth_norm: DevBuf,
    lm_head: Option<GpuLinear>,
    codec: SpectroStreamCodec,
    d_x: DevBuf,
    d_norm: DevBuf,
    d_q: DevBuf,
    d_k: DevBuf,
    d_v: DevBuf,
    d_attn: DevBuf,
    d_proj: DevBuf,
    d_gate: DevBuf,
    d_up: DevBuf,
    d_act: DevBuf,
    d_xq: DevBuf,
    d_logits: DevBuf,
}

unsafe impl Send for MagentaRealtime3Engine {}
unsafe impl Sync for MagentaRealtime3Engine {}

impl MagentaRealtime3Engine {
    pub fn load(base: &Path, mut cfg: AudioConfig, stream: HipStream) -> Result<Self> {
        let ckpt_cands = [
            base.join("checkpoints").join("mrt3_base.safetensors"),
            base.join("checkpoints").join("mrt3_small.safetensors"),
            base.join("mrt3_base.safetensors"),
            base.join("model.safetensors"),
        ];
        let ckpt_path = ckpt_cands
            .iter()
            .find(|p| p.is_file())
            .cloned()
            .ok_or_else(|| anyhow!("Magenta-RealTime-3 requires checkpoints/mrt3_base.safetensors in {}", base.display()))?;
        let src = WeightSource::open(&ckpt_path)?;
        let emb_name = src.first_existing(&[
            "params/depthformer/decoder/decoder_embedding/embedding",
            "params/decoder/decoder_embedding/embedding",
            "decoder.embed_tokens.weight",
            "model.embed_tokens.weight",
        ]);
        let (embed_table, vocab_size, embed_dim) = if let Some(en) = emb_name {
            let sh = src.tensor_shape(en)?;
            let v = src.load_f32(en)?;
            let vs = sh.first().copied().unwrap_or(cfg.talker_vocab);
            let dm = sh.get(1).copied().unwrap_or(cfg.pred_hidden);
            cfg.talker_vocab = vs;
            cfg.pred_hidden = dm;
            (v, vs, dm)
        } else {
            (vec![0.0f32; cfg.talker_vocab * cfg.pred_hidden], cfg.talker_vocab, cfg.pred_hidden)
        };
        let style_proj = src
            .first_existing(&[
                "params/encoder/style_proj/kernel",
                "style_proj.weight",
                "musiccoca_proj.weight",
            ])
            .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::F32).ok());
        let depth_in_proj = src
            .first_existing(&[
                "params/depthformer/decoder/in_proj/kernel",
                "depthformer.in_proj.weight",
            ])
            .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::Q8_0).ok());

        let mut depth_layers = Vec::new();
        for li in 0..cfg.pred_layers {
            let prefixes = [
                format!("params/depthformer/decoder/depth_body/transformer/x_layers_{li}"),
                format!("depthformer.layers.{li}"),
                format!("decoder.layers.{li}"),
            ];
            let mut loaded = None;
            for p in &prefixes {
                let qn = [
                    format!("{p}/self_attention/query/kernel"),
                    format!("{p}.self_attn.q_proj.weight"),
                ];
                let qr: Vec<&str> = qn.iter().map(|s| s.as_str()).collect();
                if let Some(q_k) = src.first_existing(&qr) {
                    let k_c = [format!("{p}/self_attention/key/kernel"), format!("{p}.self_attn.k_proj.weight")];
                    let v_c = [format!("{p}/self_attention/value/kernel"), format!("{p}.self_attn.v_proj.weight")];
                    let o_c = [format!("{p}/self_attention/out/kernel"), format!("{p}.self_attn.o_proj.weight")];
                    let g_c = [format!("{p}/mlp/wi_0/kernel"), format!("{p}.mlp.gate_proj.weight")];
                    let u_c = [format!("{p}/mlp/wi_1/kernel"), format!("{p}.mlp.up_proj.weight")];
                    let d_c = [format!("{p}/mlp/wo/kernel"), format!("{p}.mlp.down_proj.weight")];
                    let an_c = [format!("{p}/pre_attention_layer_norm/scale"), format!("{p}.input_layernorm.weight")];
                    let fn_c = [format!("{p}/pre_mlp_layer_norm/scale"), format!("{p}.post_attention_layernorm.weight")];
                    let kr: Vec<&str> = k_c.iter().map(|s| s.as_str()).collect();
                    let vr: Vec<&str> = v_c.iter().map(|s| s.as_str()).collect();
                    let or: Vec<&str> = o_c.iter().map(|s| s.as_str()).collect();
                    let gr: Vec<&str> = g_c.iter().map(|s| s.as_str()).collect();
                    let ur: Vec<&str> = u_c.iter().map(|s| s.as_str()).collect();
                    let dr: Vec<&str> = d_c.iter().map(|s| s.as_str()).collect();
                    let anr: Vec<&str> = an_c.iter().map(|s| s.as_str()).collect();
                    let fnr: Vec<&str> = fn_c.iter().map(|s| s.as_str()).collect();
                    if let (Ok(wq), Ok(wk), Ok(wv), Ok(wo), Ok(w_gate), Ok(w_up), Ok(w_down)) = (
                        src.load_linear_gpu(q_k, None, LinearFormat::Q8_0),
                        src.load_linear_first_of(&kr, &[], LinearFormat::Q8_0),
                        src.load_linear_first_of(&vr, &[], LinearFormat::Q8_0),
                        src.load_linear_first_of(&or, &[], LinearFormat::Q8_0),
                        src.load_linear_first_of(&gr, &[], LinearFormat::Q8_0),
                        src.load_linear_first_of(&ur, &[], LinearFormat::Q8_0),
                        src.load_linear_first_of(&dr, &[], LinearFormat::Q8_0),
                    ) {
                        let attn_norm = src
                            .load_f32_dev_first(&anr)
                            .unwrap_or_else(|_| rad_core::weights::upload_f32(&vec![1.0f32; embed_dim]).unwrap());
                        let ffn_norm = src
                            .load_f32_dev_first(&fnr)
                            .unwrap_or_else(|_| rad_core::weights::upload_f32(&vec![1.0f32; embed_dim]).unwrap());
                        loaded = Some(DepthLayer { attn_norm, wq, wk, wv, wo, ffn_norm, w_gate, w_up, w_down });
                        break;
                    }
                }
            }
            if let Some(l) = loaded {
                depth_layers.push(l);
            }
        }
        let depth_norm = src
            .load_f32_dev_first(&[
                "params/depthformer/decoder/decoder_norm/scale",
                "depthformer.norm.weight",
                "decoder.norm.weight",
            ])
            .unwrap_or_else(|_| rad_core::weights::upload_f32(&vec![1.0f32; embed_dim]).unwrap());
        let lm_head = src
            .first_existing(&[
                "params/depthformer/decoder/logits_dense/kernel",
                "depthformer.lm_head.weight",
                "lm_head.weight",
            ])
            .and_then(|n| src.load_linear_gpu(n, None, LinearFormat::Q8_0).ok());

        let codec = SpectroStreamCodec::load(base, cfg.num_codebooks, cfg.codebook_size)?;
        let max_ff = cfg.pred_intermediate.max(embed_dim * 4);
        let d_x = dev_alloc(embed_dim * 4)?;
        let d_norm = dev_alloc(embed_dim * 4)?;
        let d_q = dev_alloc(embed_dim * 4)?;
        let d_k = dev_alloc(embed_dim * 4)?;
        let d_v = dev_alloc(embed_dim * 4)?;
        let d_attn = dev_alloc(embed_dim * 4)?;
        let d_proj = dev_alloc(embed_dim * 4)?;
        let d_gate = dev_alloc(max_ff * 4)?;
        let d_up = dev_alloc(max_ff * 4)?;
        let d_act = dev_alloc(max_ff * 4)?;
        let d_xq = dev_alloc(((max_ff.max(embed_dim) + 31) / 32) * 40)?;
        let d_logits = dev_alloc(vocab_size.max(cfg.codebook_size) * 4)?;
        let d_embed_table = if lm_head.is_none() && embed_table.len() >= cfg.codebook_size.min(vocab_size) * embed_dim {
            let n_rows = cfg.codebook_size.min(vocab_size);
            rad_core::weights::upload_f32(&embed_table[..n_rows * embed_dim]).ok()
        } else {
            None
        };

        Ok(Self {
            cfg,
            stream,
            embed_table,
            d_embed_table,
            embed_dim,
            vocab_size,
            style_proj,
            depth_in_proj,
            depth_layers,
            depth_norm,
            lm_head,
            codec,
            d_x,
            d_norm,
            d_q,
            d_k,
            d_v,
            d_attn,
            d_proj,
            d_gate,
            d_up,
            d_act,
            d_xq,
            d_logits,
        })
    }

    fn style_vector(&self, prompt: &str, ref_audio: Option<&[f32]>) -> Vec<f32> {
        let mut v = vec![0.0f32; self.embed_dim];
        for (i, b) in prompt.as_bytes().iter().enumerate() {
            let slot = ((*b as usize).wrapping_mul(31).wrapping_add(i * 17)) % self.embed_dim;
            v[slot] += 1.0 / (1.0 + (i as f32) * 0.05);
        }
        if let Some(ra) = ref_audio {
            let af = self.codec.encode_style(ra, self.embed_dim);
            for (dst, src) in v.iter_mut().zip(af.iter()) {
                *dst = 0.5 * *dst + 0.5 * *src;
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        for x in &mut v {
            *x /= norm;
        }
        v
    }

    fn step_depth_gpu(&self, h: &mut [f32]) -> Result<Vec<f32>> {
        let s = self.stream;
        let dim = self.embed_dim;
        let _ = &self.style_proj;
        let _ = &self.depth_in_proj;
        let x_ptr = self.d_x.ptr as *mut f32;
        unsafe {
            rad_hip::hipMemcpyAsync(
                self.d_x.ptr,
                h.as_ptr() as *const core::ffi::c_void,
                dim * 4,
                rad_hip::HIP_MEMCPY_HOST_TO_DEVICE,
                s,
            );
        }
        for layer in &self.depth_layers {
            unsafe {
                ops_ext::rad_llm_rmsnorm(s, x_ptr, layer.attn_norm.ptr as *const f32, self.d_norm.ptr as *mut f32, dim as i32, 1, self.cfg.rms_eps, 0.0);
            }
            layer.wq.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_q.ptr as *mut f32, 1)?;
            layer.wk.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_k.ptr as *mut f32, 1)?;
            layer.wv.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_v.ptr as *mut f32, 1)?;
            let copy_len = layer.wo.n_in.min(dim);
            unsafe {
                rad_hip::hipMemcpyAsync(self.d_attn.ptr, self.d_v.ptr, copy_len * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, s);
            }
            layer.wo.matmul(s, self.d_attn.ptr as *const f32, self.d_xq.ptr, self.d_proj.ptr as *mut f32, 1)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, x_ptr, self.d_proj.ptr as *const f32, dim as i32, 1);
                ops_ext::rad_llm_rmsnorm(s, x_ptr, layer.ffn_norm.ptr as *const f32, self.d_norm.ptr as *mut f32, dim as i32, 1, self.cfg.rms_eps, 0.0);
            }
            layer.w_gate.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_gate.ptr as *mut f32, 1)?;
            layer.w_up.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_up.ptr as *mut f32, 1)?;
            let n_ff = layer.w_gate.n_out as i32;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(s, self.d_gate.ptr as *const f32, self.d_up.ptr as *const f32, self.d_act.ptr as *mut f32, self.d_xq.ptr, n_ff, 1, 0, 0);
            }
            layer.w_down.matmul(s, self.d_act.ptr as *const f32, self.d_xq.ptr, self.d_proj.ptr as *mut f32, 1)?;
            unsafe {
                ops_ext::rad_llm_res_add_batch(s, x_ptr, self.d_proj.ptr as *const f32, dim as i32, 1);
            }
        }
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, x_ptr, self.depth_norm.ptr as *const f32, self.d_norm.ptr as *mut f32, dim as i32, 1, self.cfg.rms_eps, 0.0);
        }
        let mut logits = vec![0.0f32; self.cfg.codebook_size];
        if let Some(ref head) = self.lm_head {
            head.matmul(s, self.d_norm.ptr as *const f32, self.d_xq.ptr, self.d_logits.ptr as *mut f32, 1)?;
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let out_n = head.n_out.min(self.vocab_size);
            let mut full = vec![0.0f32; out_n];
            let raw_o = unsafe { std::slice::from_raw_parts_mut(full.as_mut_ptr() as *mut u8, out_n * 4) };
            dev_copy_to_host(&self.d_logits, raw_o)?;
            for i in 0..logits.len().min(full.len()) {
                logits[i] = full[i];
            }
        } else if let Some(ref d_emb) = self.d_embed_table {
            let n_rows = self.cfg.codebook_size.min(self.vocab_size);
            unsafe {
                ops::rad_gemv_f32(
                    s,
                    d_emb.ptr as *const f32,
                    self.d_norm.ptr as *const f32,
                    self.d_logits.ptr as *mut f32,
                    n_rows as i32,
                    dim as i32,
                );
                rad_hip::hipStreamSynchronize(s);
            }
            let raw_o = unsafe { std::slice::from_raw_parts_mut(logits.as_mut_ptr() as *mut u8, n_rows * 4) };
            dev_copy_to_host(&self.d_logits, raw_o)?;
            for c in n_rows..logits.len() {
                logits[c] = logits[c % n_rows.max(1)];
            }
        } else {
            unsafe { rad_hip::hipStreamSynchronize(s); }
            let raw_h = unsafe { std::slice::from_raw_parts_mut(h.as_mut_ptr() as *mut u8, dim * 4) };
            dev_copy_to_host(&self.d_norm, raw_h)?;
            for c in 0..logits.len() {
                let row = (c % self.vocab_size) * dim;
                if row + dim <= self.embed_table.len() {
                    let mut dot = 0.0f32;
                    for d in 0..dim {
                        dot += h[d] * self.embed_table[row + d];
                    }
                    logits[c] = dot;
                }
            }
        }
        Ok(logits)
    }

    pub fn generate(&self, params: &MagentaRealtime3Params<'_>) -> Result<(Vec<f32>, usize)> {
        let dur = params.duration_seconds.clamp(1.0, 60.0);
        let num_frames = ((dur * self.cfg.frame_rate).round() as usize).clamp(1, self.cfg.max_frames);
        let style = self.style_vector(params.prompt, params.reference_audio);
        let mut rng = Rng::new(params.seed);
        let mut all_codes = Vec::with_capacity(num_frames);
        let temp = params.temperature.max(0.05);
        let top_k = params.top_k.clamp(1, self.cfg.codebook_size);
        let mut state = style.clone();
        for f in 0..num_frames {
            let mut frame_codes = Vec::with_capacity(self.cfg.num_codebooks);
            for q in 0..self.cfg.num_codebooks {
                let mut h = state.clone();
                for d in 0..self.embed_dim {
                    h[d] = (h[d] + 0.15 * style[d] * params.guidance_scale) * 0.85;
                }
                let logits = self.step_depth_gpu(&mut h)?;
                let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                pairs.truncate(top_k);
                let max_l = pairs[0].1;
                let mut sum = 0.0f32;
                let mut probs = Vec::with_capacity(pairs.len());
                for &(idx, l) in &pairs {
                    let p = ((l - max_l) / temp).exp();
                    sum += p;
                    probs.push((idx, p));
                }
                let mut u = rng.next_f32() * sum;
                let mut chosen = probs[0].0;
                for &(idx, p) in &probs {
                    u -= p;
                    if u <= 0.0 {
                        chosen = idx;
                        break;
                    }
                }
                frame_codes.push(chosen);
                let row = ((chosen + q * self.cfg.codebook_size) % self.vocab_size) * self.embed_dim;
                if row + self.embed_dim <= self.embed_table.len() {
                    for d in 0..self.embed_dim {
                        state[d] = 0.7 * state[d] + 0.3 * self.embed_table[row + d];
                    }
                }
            }
            let _ = f;
            all_codes.push(frame_codes);
        }
        let samples = self.codec.decode_rvq_to_stereo_48k(&all_codes, num_frames);
        Ok((samples, num_frames))
    }

    pub fn step_realtime_chunk(&self, prompt: &str, ref_audio: Option<&[f32]>, seed: u64) -> Result<Vec<f32>> {
        let p = MagentaRealtime3Params {
            prompt,
            duration_seconds: 2.0,
            guidance_scale: self.cfg.default_guidance,
            temperature: 0.9,
            top_k: 40,
            seed,
            reference_audio: ref_audio,
        };
        let (pcm, _) = self.generate(&p)?;
        Ok(pcm)
    }
}
