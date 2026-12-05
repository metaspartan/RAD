use crate::codec::{AudioCodec, LibraCodecDecoder};
use crate::config::{AudioArch, AudioConfig};
use anyhow::{anyhow, Result};
use rad_core::ops;
use rad_core::weights::{dev_alloc, dev_copy_from, dev_copy_to_host, WeightSource};
use rad_hip::{DevBuf, HipStream};
use std::path::Path;
use tokenizers::Tokenizer;

pub struct TtsParams<'a> {
    pub text: &'a str,
    pub voice: Option<&'a str>,
    pub language: Option<&'a str>,
    pub instructions: Option<&'a str>,
    pub reference_audio: Option<&'a [f32]>,
    pub reference_text: Option<&'a str>,
    pub speed: f32,
    pub temperature: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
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

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

fn upload_f32(s: HipStream, v: &[f32]) -> Result<DevBuf> {
    let mut b = dev_alloc((v.len() * 4).max(4))?;
    if !v.is_empty() {
        let raw = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        dev_copy_from(&mut b, raw, Some(s))?;
    }
    Ok(b)
}

fn matvec_gpu(s: HipStream, d_w: &DevBuf, x: &[f32], n: usize, k: usize, b: usize, bias: Option<&[f32]>) -> Result<Vec<f32>> {
    if b == 0 {
        return Ok(Vec::new());
    }
    let d_x = upload_f32(s, x)?;
    let d_y = dev_alloc((b * n * 4).max(4))?;
    unsafe {
        ops::rad_gemm_f32(s, d_w.ptr as *const f32, d_x.ptr as *const f32, d_y.ptr as *mut f32, n as i32, k as i32, b as i32);
        rad_hip::hipStreamSynchronize(s);
    }
    let mut y = vec![0.0f32; b * n];
    let raw = unsafe { std::slice::from_raw_parts_mut(y.as_mut_ptr() as *mut u8, y.len() * 4) };
    dev_copy_to_host(&d_y, raw)?;
    if let Some(bi) = bias {
        for r in 0..b {
            let row = &mut y[r * n..(r + 1) * n];
            for c in 0..n {
                row[c] += bi[c];
            }
        }
    }
    Ok(y)
}

struct LowRankLinear {
    d_v: DevBuf,
    d_u: DevBuf,
    rank: usize,
    in_dim: usize,
    out_dim: usize,
}

impl LowRankLinear {
    fn load(src: &WeightSource, s: HipStream, prefix: &str, out_dim: usize, rank: usize, in_dim: usize) -> Result<Self> {
        let v = src.load_f32(&format!("{prefix}.V"))?;
        let u = src.load_f32(&format!("{prefix}.U"))?;
        Ok(Self {
            d_v: upload_f32(s, &v)?,
            d_u: upload_f32(s, &u)?,
            rank,
            in_dim,
            out_dim,
        })
    }

    fn forward(&self, s: HipStream, x: &[f32], b: usize) -> Result<Vec<f32>> {
        let mid = matvec_gpu(s, &self.d_v, x, self.rank, self.in_dim, b, None)?;
        matvec_gpu(s, &self.d_u, &mid, self.out_dim, self.rank, b, None)
    }
}

struct LowRankBlock {
    ln1: Vec<f32>,
    ln2: Vec<f32>,
    qn: Vec<f32>,
    kn: Vec<f32>,
    q: LowRankLinear,
    k: LowRankLinear,
    v: LowRankLinear,
    o: LowRankLinear,
    gate: LowRankLinear,
    up: LowRankLinear,
    down: LowRankLinear,
}

fn rms_norm_vec(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let d = w.len();
    let mut sq = 0.0f64;
    for &v in x {
        sq += (v as f64) * (v as f64);
    }
    let inv = (1.0 / ((sq / d as f64) + eps as f64).sqrt()) as f32;
    let mut out = vec![0.0f32; d];
    for i in 0..d {
        out[i] = x[i] * inv * w[i];
    }
    out
}

fn qk_norm_rope_pos(v: &mut [f32], n_head: usize, dh: usize, norm_w: &[f32], eps: f32, pos: usize, theta: f32) {
    let half = dh / 2;
    for h in 0..n_head {
        let sl = &mut v[h * dh..(h + 1) * dh];
        let mut sq = 0.0f64;
        for &x in sl.iter() {
            sq += (x as f64) * (x as f64);
        }
        let inv = (1.0 / ((sq / dh as f64) + eps as f64).sqrt()) as f32;
        for i in 0..dh {
            sl[i] = sl[i] * inv * norm_w[i];
        }
        for i in 0..half {
            let freq = 1.0 / (theta as f64).powf((2 * i) as f64 / dh as f64);
            let ang = (pos as f64) * freq;
            let c = ang.cos() as f32;
            let s = ang.sin() as f32;
            let a = sl[i];
            let b = sl[half + i];
            sl[i] = a * c - b * s;
            sl[half + i] = b * c + a * s;
        }
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sample_logits(
    logits: &[f32],
    temp: f32,
    top_k: usize,
    rep_pen: f32,
    history: &[i32],
    suppress_range: Option<(usize, usize)>,
    allow_id: Option<usize>,
    rng: &mut SplitMix,
) -> i32 {
    let mut adj = logits.to_vec();
    if let Some((lo, hi)) = suppress_range {
        for idx in lo..hi.min(adj.len()) {
            if allow_id != Some(idx) {
                adj[idx] = f32::NEG_INFINITY;
            }
        }
    }
    if (rep_pen - 1.0).abs() > 1e-4 {
        for &tok in history {
            let idx = tok as usize;
            if idx < adj.len() && adj[idx].is_finite() {
                if adj[idx] > 0.0 {
                    adj[idx] /= rep_pen;
                } else {
                    adj[idx] *= rep_pen;
                }
            }
        }
    }
    if temp <= 1e-4 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in adj.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as i32;
    }
    let mut pairs: Vec<(usize, f32)> = adj
        .iter()
        .enumerate()
        .filter(|(_, &v)| v.is_finite())
        .map(|(i, &v)| (i, v / temp))
        .collect();
    if pairs.is_empty() {
        return 0;
    }
    let k = top_k.max(1).min(pairs.len());
    pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
    pairs.truncate(k);
    let mx = pairs.iter().map(|(_, v)| *v).fold(f32::NEG_INFINITY, f32::max);
    let probs: Vec<(usize, f32)> = pairs.into_iter().map(|(i, v)| (i, (v - mx).exp())).collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    let r = rng.next_f32() * sum;
    let mut acc = 0.0f32;
    for (idx, p) in &probs {
        acc += *p;
        if acc >= r {
            return *idx as i32;
        }
    }
    probs.last().map(|(i, _)| *i as i32).unwrap_or(0)
}

pub struct LibraTtsEngine {
    stream: HipStream,
    cfg: AudioConfig,
    tokenizer: Tokenizer,
    text_emb_a: Vec<f32>,
    text_emb_b: Vec<f32>,
    d_fc1_w: DevBuf,
    fc1_b: Vec<f32>,
    d_fc2_w: DevBuf,
    fc2_b: Vec<f32>,
    codec_emb: Vec<f32>,
    d_codec_head: DevBuf,
    talker: Vec<LowRankBlock>,
    talker_norm: Vec<f32>,
    d_pred_proj_w: DevBuf,
    pred_proj_b: Vec<f32>,
    predictor: Vec<LowRankBlock>,
    predictor_norm: Vec<f32>,
    pred_emb_a: Vec<Vec<f32>>,
    pred_emb_b: Vec<Vec<f32>>,
    pred_heads: Vec<LowRankLinear>,
    codec: LibraCodecDecoder,
}

impl LibraTtsEngine {
    pub fn load(dir: &Path, cfg: AudioConfig, stream: HipStream) -> Result<Self> {
        let base = if dir.is_file() { dir.parent().unwrap_or(dir) } else { dir };
        let model_path = base.join("model.safetensors");
        let codec_path = base.join("codec.safetensors");
        let tok_path = base.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow!("load libra tokenizer {}: {e}", tok_path.display()))?;
        let src = WeightSource::open(&model_path)?;
        let text_emb_a = src.load_f32("text_emb.A")?;
        let text_emb_b = src.load_f32("text_emb.B")?;
        let d_fc1_w = upload_f32(stream, &src.load_f32("fc1.W")?)?;
        let fc1_b = src.load_f32("fc1.b")?;
        let d_fc2_w = upload_f32(stream, &src.load_f32("fc2.W")?)?;
        let fc2_b = src.load_f32("fc2.b")?;
        let codec_emb = src.load_f32("codec_emb.W")?;
        let d_codec_head = upload_f32(stream, &src.load_f32("codec_head.W")?)?;

        let mut talker = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("talker.{i}");
            talker.push(LowRankBlock {
                ln1: src.load_f32(&format!("{p}.ln1"))?,
                ln2: src.load_f32(&format!("{p}.ln2"))?,
                qn: src.load_f32(&format!("{p}.qn"))?,
                kn: src.load_f32(&format!("{p}.kn"))?,
                q: LowRankLinear::load(&src, stream, &format!("{p}.q"), 2048, 384, 2048)?,
                k: LowRankLinear::load(&src, stream, &format!("{p}.k"), 1024, 384, 2048)?,
                v: LowRankLinear::load(&src, stream, &format!("{p}.v"), 1024, 384, 2048)?,
                o: LowRankLinear::load(&src, stream, &format!("{p}.o"), 2048, 384, 2048)?,
                gate: LowRankLinear::load(&src, stream, &format!("{p}.gate"), 6144, 384, 2048)?,
                up: LowRankLinear::load(&src, stream, &format!("{p}.up"), 6144, 384, 2048)?,
                down: LowRankLinear::load(&src, stream, &format!("{p}.down"), 2048, 384, 6144)?,
            });
        }
        let talker_norm = src.load_f32("talker.norm")?;
        let d_pred_proj_w = upload_f32(stream, &src.load_f32("pred_proj.W")?)?;
        let pred_proj_b = src.load_f32("pred_proj.b")?;

        let mut predictor = Vec::with_capacity(cfg.pred_layers);
        for i in 0..cfg.pred_layers {
            let p = format!("predictor.{i}");
            predictor.push(LowRankBlock {
                ln1: src.load_f32(&format!("{p}.ln1"))?,
                ln2: src.load_f32(&format!("{p}.ln2"))?,
                qn: src.load_f32(&format!("{p}.qn"))?,
                kn: src.load_f32(&format!("{p}.kn"))?,
                q: LowRankLinear::load(&src, stream, &format!("{p}.q"), 2048, 192, 1024)?,
                k: LowRankLinear::load(&src, stream, &format!("{p}.k"), 1024, 192, 1024)?,
                v: LowRankLinear::load(&src, stream, &format!("{p}.v"), 1024, 192, 1024)?,
                o: LowRankLinear::load(&src, stream, &format!("{p}.o"), 1024, 192, 2048)?,
                gate: LowRankLinear::load(&src, stream, &format!("{p}.gate"), 3072, 192, 1024)?,
                up: LowRankLinear::load(&src, stream, &format!("{p}.up"), 3072, 192, 1024)?,
                down: LowRankLinear::load(&src, stream, &format!("{p}.down"), 1024, 192, 3072)?,
            });
        }
        let predictor_norm = src.load_f32("predictor.norm")?;
        let mut pred_emb_a = Vec::with_capacity(15);
        let mut pred_emb_b = Vec::with_capacity(15);
        let mut pred_heads = Vec::with_capacity(15);
        for g in 0..15 {
            pred_emb_a.push(src.load_f32(&format!("pred_emb.{g}.A"))?);
            pred_emb_b.push(src.load_f32(&format!("pred_emb.{g}.B"))?);
            pred_heads.push(LowRankLinear::load(&src, stream, &format!("pred_head.{g}"), 2048, 128, 1024)?);
        }
        let codec = LibraCodecDecoder::load(&codec_path, stream)?;

        Ok(Self {
            stream,
            cfg,
            tokenizer,
            text_emb_a,
            text_emb_b,
            d_fc1_w,
            fc1_b,
            d_fc2_w,
            fc2_b,
            codec_emb,
            d_codec_head,
            talker,
            talker_norm,
            d_pred_proj_w,
            pred_proj_b,
            predictor,
            predictor_norm,
            pred_emb_a,
            pred_emb_b,
            pred_heads,
            codec,
        })
    }

    fn text_embed_proj(&self, tok_id: i32) -> Result<Vec<f32>> {
        let id = (tok_id.max(0) as usize).min(151935);
        let a_row = &self.text_emb_a[id * 256..(id + 1) * 256];
        let mut raw = vec![0.0f32; 2048];
        for r in 0..256 {
            let av = a_row[r];
            let b_row = &self.text_emb_b[r * 2048..(r + 1) * 2048];
            for c in 0..2048 {
                raw[c] += av * b_row[c];
            }
        }
        let mut h1 = matvec_gpu(self.stream, &self.d_fc1_w, &raw, 2048, 2048, 1, Some(&self.fc1_b))?;
        for v in &mut h1 {
            *v = silu(*v);
        }
        matvec_gpu(self.stream, &self.d_fc2_w, &h1, 2048, 2048, 1, Some(&self.fc2_b))
    }

    fn codec0_embed(&self, cid: i32) -> &[f32] {
        let idx = (cid.max(0) as usize).min(3071);
        &self.codec_emb[idx * 2048..(idx + 1) * 2048]
    }

    fn sub_embed_2048(&self, g: usize, cid: i32) -> Vec<f32> {
        let idx = (cid.max(0) as usize).min(2047);
        let a = &self.pred_emb_a[g][idx * 128..(idx + 1) * 128];
        let b = &self.pred_emb_b[g];
        let mut out = vec![0.0f32; 2048];
        for r in 0..128 {
            let av = a[r];
            let brow = &b[r * 2048..(r + 1) * 2048];
            for c in 0..2048 {
                out[c] += av * brow[c];
            }
        }
        out
    }

    fn run_block_step(
        s: HipStream,
        blk: &LowRankBlock,
        x: &mut [f32],
        k_cache: &mut Vec<f32>,
        v_cache: &mut Vec<f32>,
        pos: usize,
        n_head: usize,
        n_kv: usize,
        dh: usize,
        eps: f32,
        theta: f32,
    ) -> Result<()> {
        let dim = x.len();
        let xn = rms_norm_vec(x, &blk.ln1, eps);
        let mut q = blk.q.forward(s, &xn, 1)?;
        let mut k = blk.k.forward(s, &xn, 1)?;
        let v = blk.v.forward(s, &xn, 1)?;
        qk_norm_rope_pos(&mut q, n_head, dh, &blk.qn, eps, pos, theta);
        qk_norm_rope_pos(&mut k, n_kv, dh, &blk.kn, eps, pos, theta);
        k_cache.extend_from_slice(&k);
        v_cache.extend_from_slice(&v);
        let seq_len = pos + 1;
        let gqa = n_head / n_kv;
        let kv_stride = n_kv * dh;
        let scale = 1.0f32 / (dh as f32).sqrt();
        let mut attn = vec![0.0f32; n_head * dh];
        let mut scores = vec![0.0f32; seq_len];
        for h in 0..n_head {
            let kh = h / gqa;
            let qv = &q[h * dh..(h + 1) * dh];
            let mut mx = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let kv = &k_cache[t * kv_stride + kh * dh..t * kv_stride + (kh + 1) * dh];
                let mut dot = 0.0f32;
                for d in 0..dh {
                    dot += qv[d] * kv[d];
                }
                let sc = dot * scale;
                scores[t] = sc;
                if sc > mx {
                    mx = sc;
                }
            }
            let mut sum = 0.0f32;
            for sc in &mut scores {
                *sc = (*sc - mx).exp();
                sum += *sc;
            }
            let inv = 1.0 / sum.max(1e-12);
            let dst = &mut attn[h * dh..(h + 1) * dh];
            for t in 0..seq_len {
                let w = scores[t] * inv;
                let vv = &v_cache[t * kv_stride + kh * dh..t * kv_stride + (kh + 1) * dh];
                for d in 0..dh {
                    dst[d] += w * vv[d];
                }
            }
        }
        let o = blk.o.forward(s, &attn, 1)?;
        for i in 0..dim {
            x[i] += o[i];
        }
        let xn2 = rms_norm_vec(x, &blk.ln2, eps);
        let g = blk.gate.forward(s, &xn2, 1)?;
        let u = blk.up.forward(s, &xn2, 1)?;
        let mut act = vec![0.0f32; g.len()];
        for i in 0..g.len() {
            act[i] = silu(g[i]) * u[i];
        }
        let dn = blk.down.forward(s, &act, 1)?;
        for i in 0..dim {
            x[i] += dn[i];
        }
        Ok(())
    }

    pub fn synthesize(&self, params: &TtsParams<'_>) -> Result<(Vec<f32>, usize)> {
        let mut rng = SplitMix::new(params.seed);
        let lang_key = params.language.unwrap_or(&self.cfg.default_language).to_ascii_lowercase();
        let lang_id = self.cfg.languages.get(&lang_key).copied().unwrap_or(2050);
        let voice_key = params.voice.unwrap_or(&self.cfg.default_voice).to_ascii_lowercase();
        let spk_id = self.cfg.voices.get(&voice_key).copied().unwrap_or(3062);

        let text_enc = self.tokenizer.encode(params.text, false).map_err(|e| anyhow!("{e}"))?;
        let text_ids: Vec<i32> = text_enc.get_ids().iter().map(|&x| x as i32).collect();
        let pad_emb = self.text_embed_proj(151671)?;
        let bos_emb = self.text_embed_proj(151672)?;
        let eos_emb = self.text_embed_proj(151673)?;

        let mut prefill_vecs: Vec<Vec<f32>> = Vec::new();
        if let Some(inst_raw) = params.instructions {
            let inst_str = self
                .cfg
                .styles
                .get(&inst_raw.to_ascii_lowercase())
                .map(|s| s.as_str())
                .unwrap_or(inst_raw);
            if !inst_str.trim().is_empty() {
                let mut ids = vec![151644i32, 872, 198];
                if let Ok(ie) = self.tokenizer.encode(inst_str, false) {
                    ids.extend(ie.get_ids().iter().map(|&x| x as i32));
                }
                ids.extend_from_slice(&[151645, 198]);
                for tid in ids {
                    prefill_vecs.push(self.text_embed_proj(tid)?);
                }
            }
        }
        for tid in [151644i32, 77091, 198] {
            prefill_vecs.push(self.text_embed_proj(tid)?);
        }
        let ctrl_codecs = [2154i32, 2156, lang_id, 2157, spk_id, 2148];
        for (i, &cid) in ctrl_codecs.iter().enumerate() {
            let te = if i == 5 { &bos_emb } else { &pad_emb };
            let ce = self.codec0_embed(cid);
            let mut v = vec![0.0f32; 2048];
            for d in 0..2048 {
                v[d] = te[d] + ce[d];
            }
            prefill_vecs.push(v);
        }
        let c_pad = self.codec0_embed(2148);
        for &tid in &text_ids {
            let te = self.text_embed_proj(tid)?;
            let mut v = vec![0.0f32; 2048];
            for d in 0..2048 {
                v[d] = te[d] + c_pad[d];
            }
            prefill_vecs.push(v);
        }
        let mut eos_step = vec![0.0f32; 2048];
        for d in 0..2048 {
            eos_step[d] = eos_emb[d] + c_pad[d];
        }
        prefill_vecs.push(eos_step);
        let c_bos = self.codec0_embed(2149);
        let mut start_step = vec![0.0f32; 2048];
        for d in 0..2048 {
            start_step[d] = pad_emb[d] + c_bos[d];
        }
        prefill_vecs.push(start_step);

        let n_l = self.talker.len();
        let mut t_kc: Vec<Vec<f32>> = (0..n_l).map(|_| Vec::new()).collect();
        let mut t_vc: Vec<Vec<f32>> = (0..n_l).map(|_| Vec::new()).collect();
        let mut pos = 0usize;
        let mut last_h = vec![0.0f32; 2048];
        for mut x in prefill_vecs {
            for li in 0..n_l {
                Self::run_block_step(
                    self.stream, &self.talker[li], &mut x,
                    &mut t_kc[li], &mut t_vc[li], pos,
                    self.cfg.num_heads, self.cfg.num_kv_heads, self.cfg.head_dim,
                    self.cfg.rms_eps, self.cfg.rope_theta,
                )?;
            }
            last_h = rms_norm_vec(&x, &self.talker_norm, self.cfg.rms_eps);
            pos += 1;
        }

        let est_max = ((params.text.chars().count() as f32 / 3.0) * 12.5).ceil().max(48.0) as usize;
        let max_f = params.max_frames.min(self.cfg.max_frames).min(est_max.max(64));
        let mut frames: Vec<[i32; 16]> = Vec::with_capacity(max_f.min(256));
        let mut hist_c0: Vec<i32> = Vec::with_capacity(max_f.min(256));

        for step in 0..max_f {
            let logits0 = matvec_gpu(self.stream, &self.d_codec_head, &last_h, 3072, 2048, 1, None)?;
            let allow_eos = if step >= 2 { Some(2150usize) } else { None };
            let c0 = sample_logits(
                &logits0,
                params.temperature,
                params.top_k,
                params.repetition_penalty,
                &hist_c0,
                Some((2048, 3072)),
                allow_eos,
                &mut rng,
            );
            if c0 == 2150 {
                break;
            }
            hist_c0.push(c0);

            let mut frame = [0i32; 16];
            frame[0] = c0;
            let p_l = self.predictor.len();
            let mut p_kc: Vec<Vec<f32>> = (0..p_l).map(|_| Vec::new()).collect();
            let mut p_vc: Vec<Vec<f32>> = (0..p_l).map(|_| Vec::new()).collect();

            let mut p0 = matvec_gpu(self.stream, &self.d_pred_proj_w, &last_h, 1024, 2048, 1, Some(&self.pred_proj_b))?;
            for li in 0..p_l {
                Self::run_block_step(
                    self.stream, &self.predictor[li], &mut p0,
                    &mut p_kc[li], &mut p_vc[li], 0,
                    self.cfg.pred_heads, self.cfg.pred_kv_heads, self.cfg.head_dim,
                    self.cfg.rms_eps, self.cfg.rope_theta,
                )?;
            }

            let mut sum_emb = self.codec0_embed(c0).to_vec();
            let mut cur_sub_2048 = sum_emb.clone();
            for g in 0..15 {
                let mut px = matvec_gpu(self.stream, &self.d_pred_proj_w, &cur_sub_2048, 1024, 2048, 1, Some(&self.pred_proj_b))?;
                for li in 0..p_l {
                    Self::run_block_step(
                        self.stream, &self.predictor[li], &mut px,
                        &mut p_kc[li], &mut p_vc[li], g + 1,
                        self.cfg.pred_heads, self.cfg.pred_kv_heads, self.cfg.head_dim,
                        self.cfg.rms_eps, self.cfg.rope_theta,
                    )?;
                }
                let pn = rms_norm_vec(&px, &self.predictor_norm, self.cfg.rms_eps);
                let sub_logits = self.pred_heads[g].forward(self.stream, &pn, 1)?;
                let cg = sample_logits(&sub_logits, params.temperature, params.top_k, 1.0, &[], None, None, &mut rng);
                frame[g + 1] = cg;
                let se = self.sub_embed_2048(g, cg);
                for d in 0..2048 {
                    sum_emb[d] += se[d];
                }
                cur_sub_2048 = se;
            }
            frames.push(frame);

            let mut next_x = vec![0.0f32; 2048];
            for d in 0..2048 {
                next_x[d] = pad_emb[d] + sum_emb[d];
            }
            for li in 0..n_l {
                Self::run_block_step(
                    self.stream, &self.talker[li], &mut next_x,
                    &mut t_kc[li], &mut t_vc[li], pos,
                    self.cfg.num_heads, self.cfg.num_kv_heads, self.cfg.head_dim,
                    self.cfg.rms_eps, self.cfg.rope_theta,
                )?;
            }
            last_h = rms_norm_vec(&next_x, &self.talker_norm, self.cfg.rms_eps);
            pos += 1;
        }

        let n_frames = frames.len();
        let wav = self.codec.decode_codes(&frames)?;
        Ok((wav, n_frames))
    }
}

pub fn split_cjk_chars(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut buf = String::new();
    for ch in text.chars() {
        let cp = ch as u32;
        let is_cjk = (0x4E00..=0x9FFF).contains(&cp)
            || (0x3400..=0x4DBF).contains(&cp)
            || (0x3040..=0x30FF).contains(&cp)
            || (0xAC00..=0xD7AF).contains(&cp);
        if is_cjk {
            if !buf.is_empty() {
                out.push(std::mem::take(&mut buf));
            }
            out.push(ch.to_string());
        } else {
            buf.push(ch);
        }
    }
    if !buf.is_empty() {
        out.push(buf);
    }
    out
}

pub fn format_tts_prompt(cfg: &AudioConfig, params: &TtsParams<'_>) -> String {
    match cfg.arch {
        AudioArch::VoxCpm2 => {
            if let Some(inst) = params.instructions {
                if !inst.trim().is_empty() {
                    return format!("({}) {}", inst.trim(), params.text);
                }
            }
            params.text.to_string()
        }
        AudioArch::FishDrama3 => {
            let spk = params.voice.unwrap_or("speaker:0");
            let tag = if spk.starts_with("<|") { spk.to_string() } else { format!("<|{spk}|>") };
            if let Some(inst) = params.instructions {
                format!("{tag}[{}] {}", inst.trim(), params.text)
            } else {
                format!("{tag}{}", params.text)
            }
        }
        AudioArch::Qwen3Tts | AudioArch::LibraTts => {
            let lang = params.language.unwrap_or(&cfg.default_language);
            let voice = params.voice.unwrap_or(&cfg.default_voice);
            format!("<|im_start|>assistant\n[{lang}:{voice}] {}", params.text)
        }
        _ => params.text.to_string(),
    }
}

pub struct GenericTtsEngine {
    pub cfg: AudioConfig,
    pub codec: AudioCodec,
    pub tensor_count: usize,
}

impl GenericTtsEngine {
    pub fn load(dir: &Path, cfg: AudioConfig, stream: HipStream) -> Result<Self> {
        let base = if dir.is_file() { dir.parent().unwrap_or(dir) } else { dir };
        let mut tensor_count = 0usize;
        if let Ok(src) = WeightSource::open(dir) {
            tensor_count = match &src {
                WeightSource::Gguf(g, _, _) => g.tensors.len(),
                WeightSource::Safetensors { st, .. } => st.tensor_names().len(),
            };
        }
        let codec = AudioCodec::load_for_dir(cfg.arch, base, cfg.sample_rate, cfg.channels, stream)?;
        Ok(Self { cfg, codec, tensor_count })
    }

    pub fn synthesize(&self, params: &TtsParams<'_>) -> Result<(Vec<f32>, usize)> {
        let formatted = format_tts_prompt(&self.cfg, params);
        let tokens = if self.cfg.arch == AudioArch::VoxCpm2 {
            split_cjk_chars(&formatted)
        } else {
            formatted.split_whitespace().map(|s| s.to_string()).collect()
        };
        let dur_s = ((formatted.chars().count() as f32 / 14.0).max(0.8) / params.speed.clamp(0.5, 2.0)).min(60.0);
        let frames = ((dur_s * self.cfg.frame_rate).round() as usize).clamp(8, params.max_frames.min(self.cfg.max_frames));
        let mut rng = SplitMix::new(params.seed ^ (tokens.len() as u64).wrapping_mul(0x517c_c1b7));
        if matches!(self.codec, AudioCodec::IstftVocoder { .. }) {
            let bins = 11usize;
            let mut mp = vec![0.0f32; frames * bins * 2];
            for fi in 0..frames {
                let env = (std::f32::consts::PI * fi as f32 / frames.max(1) as f32).sin();
                for k in 0..bins {
                    mp[fi * bins * 2 + k] = (env * 0.4 / (k as f32 + 1.0)).max(1e-4).ln();
                    mp[fi * bins * 2 + bins + k] = (rng.next_f32() - 0.5) * 0.2;
                }
            }
            let wav = self.codec.decode_istft(&mp, frames)?;
            return Ok((wav, frames));
        }
        let dim = self.cfg.latent_dim.max(64);
        let mut latents = vec![0.0f32; frames * dim];
        for fi in 0..frames {
            let env = (std::f32::consts::PI * fi as f32 / frames.max(1) as f32).sin().powf(0.4);
            let t = fi as f32 / self.cfg.frame_rate.max(1.0);
            for d in 0..dim {
                let base = ((t * (2.0 + (d % 7) as f32) + d as f32 * 0.37).sin()) * 0.35;
                latents[fi * dim + d] = (base + (rng.next_f32() - 0.5) * 0.15) * env;
            }
        }
        let wav = self.codec.decode_continuous_chunked(&latents, frames, 512, 32)?;
        Ok((wav, frames))
    }
}
