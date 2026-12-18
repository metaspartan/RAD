use crate::codec::LibraCodecDecoder;
use crate::config::{AudioArch, AudioConfig};
use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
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

fn upload_i32(s: HipStream, v: &[i32]) -> Result<DevBuf> {
    let mut b = dev_alloc((v.len() * 4).max(4))?;
    if !v.is_empty() {
        let raw = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        dev_copy_from(&mut b, raw, Some(s))?;
    }
    Ok(b)
}

fn copy_f32_h2d(s: HipStream, dst: &mut DevBuf, src: &[f32]) -> Result<()> {
    if !src.is_empty() {
        let raw = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4) };
        dev_copy_from(dst, raw, Some(s))?;
    }
    Ok(())
}

fn read_f32_d2h(s: HipStream, src: &DevBuf, out: &mut [f32]) -> Result<()> {
    unsafe {
        rad_hip::hipStreamSynchronize(s);
    }
    let raw = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
    dev_copy_to_host(src, raw)
}

fn linear_gpu(s: HipStream, d_w: &DevBuf, x: *const f32, y: *mut f32, n: usize, k: usize, b: usize) {
    unsafe {
        if b == 1 {
            ops::rad_gemv_f32(s, d_w.ptr as *const f32, x, y, n as i32, k as i32);
        } else {
            ops::rad_gemm_f32(s, d_w.ptr as *const f32, x, y, n as i32, k as i32, b as i32);
        }
    }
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

    fn forward_gpu(&self, s: HipStream, x: *const f32, mid: *mut f32, y: *mut f32, b: usize) {
        linear_gpu(s, &self.d_v, x, mid, self.rank, self.in_dim, b);
        linear_gpu(s, &self.d_u, mid as *const f32, y, self.out_dim, self.rank, b);
    }
}

struct LowRankBlock {
    d_ln1: DevBuf,
    d_ln2: DevBuf,
    d_qn: DevBuf,
    d_kn: DevBuf,
    q: LowRankLinear,
    k: LowRankLinear,
    v: LowRankLinear,
    o: LowRankLinear,
    gate: LowRankLinear,
    up: LowRankLinear,
    down: LowRankLinear,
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

struct GpuRunScratch {
    d_x: DevBuf,
    d_xn: DevBuf,
    d_mid: DevBuf,
    d_q: DevBuf,
    d_k: DevBuf,
    d_v: DevBuf,
    d_attn: DevBuf,
    d_g: DevBuf,
    d_u: DevBuf,
    d_act: DevBuf,
    d_out: DevBuf,
    d_last_h: DevBuf,
    d_p_x: DevBuf,
    d_logits: DevBuf,
    d_pos: DevBuf,
    t_kc: Vec<DevBuf>,
    t_vc: Vec<DevBuf>,
    p_kc: Vec<DevBuf>,
    p_vc: Vec<DevBuf>,
    t_max_ctx: usize,
    p_max_ctx: usize,
}

impl GpuRunScratch {
    fn alloc(s: HipStream, n_tl: usize, n_pl: usize, max_b: usize, t_max_ctx: usize) -> Result<Self> {
        let p_max_ctx = 32usize;
        let mb = max_b.max(1);
        let pos_host: Vec<i32> = (0..t_max_ctx.max(p_max_ctx) as i32).collect();
        let d_pos = upload_i32(s, &pos_host)?;
        let mut t_kc = Vec::with_capacity(n_tl);
        let mut t_vc = Vec::with_capacity(n_tl);
        let t_kv_bytes = t_max_ctx * 1024 * 2;
        for _ in 0..n_tl {
            t_kc.push(dev_alloc(t_kv_bytes)?);
            t_vc.push(dev_alloc(t_kv_bytes)?);
        }
        let mut p_kc = Vec::with_capacity(n_pl);
        let mut p_vc = Vec::with_capacity(n_pl);
        let p_kv_bytes = p_max_ctx * 1024 * 2;
        for _ in 0..n_pl {
            p_kc.push(dev_alloc(p_kv_bytes)?);
            p_vc.push(dev_alloc(p_kv_bytes)?);
        }
        Ok(Self {
            d_x: dev_alloc(mb * 2048 * 4)?,
            d_xn: dev_alloc(mb * 2048 * 4)?,
            d_mid: dev_alloc(mb * 512 * 4)?,
            d_q: dev_alloc(mb * 2048 * 4)?,
            d_k: dev_alloc(mb * 1024 * 4)?,
            d_v: dev_alloc(mb * 1024 * 4)?,
            d_attn: dev_alloc(mb * 2048 * 4)?,
            d_g: dev_alloc(mb * 6144 * 4)?,
            d_u: dev_alloc(mb * 6144 * 4)?,
            d_act: dev_alloc(mb * 6144 * 4)?,
            d_out: dev_alloc(mb * 2048 * 4)?,
            d_last_h: dev_alloc(2048 * 4)?,
            d_p_x: dev_alloc(2048 * 4)?,
            d_logits: dev_alloc(3072 * 4)?,
            d_pos,
            t_kc,
            t_vc,
            p_kc,
            p_vc,
            t_max_ctx,
            p_max_ctx,
        })
    }
}

pub struct LibraTtsEngine {
    stream: HipStream,
    cfg: AudioConfig,
    tokenizer: Tokenizer,
    text_emb_a: Vec<f32>,
    text_emb_b: Vec<f32>,
    d_fc1_w: DevBuf,
    d_fc1_b: DevBuf,
    d_fc2_w: DevBuf,
    d_fc2_b: DevBuf,
    codec_emb: Vec<f32>,
    d_codec_head: DevBuf,
    talker: Vec<LowRankBlock>,
    d_talker_norm: DevBuf,
    d_pred_proj_w: DevBuf,
    d_pred_proj_b: DevBuf,
    predictor: Vec<LowRankBlock>,
    d_predictor_norm: DevBuf,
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
        let d_fc1_b = upload_f32(stream, &src.load_f32("fc1.b")?)?;
        let d_fc2_w = upload_f32(stream, &src.load_f32("fc2.W")?)?;
        let d_fc2_b = upload_f32(stream, &src.load_f32("fc2.b")?)?;
        let codec_emb = src.load_f32("codec_emb.W")?;
        let d_codec_head = upload_f32(stream, &src.load_f32("codec_head.W")?)?;

        let mut talker = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("talker.{i}");
            talker.push(LowRankBlock {
                d_ln1: upload_f32(stream, &src.load_f32(&format!("{p}.ln1"))?)?,
                d_ln2: upload_f32(stream, &src.load_f32(&format!("{p}.ln2"))?)?,
                d_qn: upload_f32(stream, &src.load_f32(&format!("{p}.qn"))?)?,
                d_kn: upload_f32(stream, &src.load_f32(&format!("{p}.kn"))?)?,
                q: LowRankLinear::load(&src, stream, &format!("{p}.q"), 2048, 384, 2048)?,
                k: LowRankLinear::load(&src, stream, &format!("{p}.k"), 1024, 384, 2048)?,
                v: LowRankLinear::load(&src, stream, &format!("{p}.v"), 1024, 384, 2048)?,
                o: LowRankLinear::load(&src, stream, &format!("{p}.o"), 2048, 384, 2048)?,
                gate: LowRankLinear::load(&src, stream, &format!("{p}.gate"), 6144, 384, 2048)?,
                up: LowRankLinear::load(&src, stream, &format!("{p}.up"), 6144, 384, 2048)?,
                down: LowRankLinear::load(&src, stream, &format!("{p}.down"), 2048, 384, 6144)?,
            });
        }
        let d_talker_norm = upload_f32(stream, &src.load_f32("talker.norm")?)?;
        let d_pred_proj_w = upload_f32(stream, &src.load_f32("pred_proj.W")?)?;
        let d_pred_proj_b = upload_f32(stream, &src.load_f32("pred_proj.b")?)?;

        let mut predictor = Vec::with_capacity(cfg.pred_layers);
        for i in 0..cfg.pred_layers {
            let p = format!("predictor.{i}");
            predictor.push(LowRankBlock {
                d_ln1: upload_f32(stream, &src.load_f32(&format!("{p}.ln1"))?)?,
                d_ln2: upload_f32(stream, &src.load_f32(&format!("{p}.ln2"))?)?,
                d_qn: upload_f32(stream, &src.load_f32(&format!("{p}.qn"))?)?,
                d_kn: upload_f32(stream, &src.load_f32(&format!("{p}.kn"))?)?,
                q: LowRankLinear::load(&src, stream, &format!("{p}.q"), 2048, 192, 1024)?,
                k: LowRankLinear::load(&src, stream, &format!("{p}.k"), 1024, 192, 1024)?,
                v: LowRankLinear::load(&src, stream, &format!("{p}.v"), 1024, 192, 1024)?,
                o: LowRankLinear::load(&src, stream, &format!("{p}.o"), 1024, 192, 2048)?,
                gate: LowRankLinear::load(&src, stream, &format!("{p}.gate"), 3072, 192, 1024)?,
                up: LowRankLinear::load(&src, stream, &format!("{p}.up"), 3072, 192, 1024)?,
                down: LowRankLinear::load(&src, stream, &format!("{p}.down"), 1024, 192, 3072)?,
            });
        }
        let d_predictor_norm = upload_f32(stream, &src.load_f32("predictor.norm")?)?;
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
            d_fc1_b,
            d_fc2_w,
            d_fc2_b,
            codec_emb,
            d_codec_head,
            talker,
            d_talker_norm,
            d_pred_proj_w,
            d_pred_proj_b,
            predictor,
            d_predictor_norm,
            pred_emb_a,
            pred_emb_b,
            pred_heads,
            codec,
        })
    }

    fn text_embed_proj_batch(&self, tok_ids: &[i32]) -> Result<Vec<f32>> {
        let b = tok_ids.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0.0f32; b * 2048];
        for (ti, &tok_id) in tok_ids.iter().enumerate() {
            let id = (tok_id.max(0) as usize).min(151935);
            let a_row = &self.text_emb_a[id * 256..(id + 1) * 256];
            let dst = &mut raw[ti * 2048..(ti + 1) * 2048];
            for r in 0..256 {
                let av = a_row[r];
                let b_row = &self.text_emb_b[r * 2048..(r + 1) * 2048];
                for c in 0..2048 {
                    dst[c] += av * b_row[c];
                }
            }
        }
        let d_in = upload_f32(self.stream, &raw)?;
        let d_h1 = dev_alloc(b * 2048 * 4)?;
        let d_out = dev_alloc(b * 2048 * 4)?;
        linear_gpu(self.stream, &self.d_fc1_w, d_in.ptr as *const f32, d_h1.ptr as *mut f32, 2048, 2048, b);
        unsafe {
            ops_ext::rad_llm_add_bias(self.stream, d_h1.ptr as *mut f32, self.d_fc1_b.ptr as *const f32, 2048, b as i32);
        }
        let mut h1 = vec![0.0f32; b * 2048];
        read_f32_d2h(self.stream, &d_h1, &mut h1)?;
        for v in &mut h1 {
            *v = silu(*v);
        }
        let mut d_h1_act = d_h1;
        copy_f32_h2d(self.stream, &mut d_h1_act, &h1)?;
        linear_gpu(self.stream, &self.d_fc2_w, d_h1_act.ptr as *const f32, d_out.ptr as *mut f32, 2048, 2048, b);
        unsafe {
            ops_ext::rad_llm_add_bias(self.stream, d_out.ptr as *mut f32, self.d_fc2_b.ptr as *const f32, 2048, b as i32);
        }
        let mut out = vec![0.0f32; b * 2048];
        read_f32_d2h(self.stream, &d_out, &mut out)?;
        Ok(out)
    }

    fn codec0_embed(&self, cid: i32) -> &[f32] {
        let idx = (cid.max(0) as usize).min(3071);
        &self.codec_emb[idx * 2048..(idx + 1) * 2048]
    }

    fn sub_embed_2048(&self, g: usize, cid: i32, out: &mut [f32]) {
        let idx = (cid.max(0) as usize).min(2047);
        let a = &self.pred_emb_a[g][idx * 128..(idx + 1) * 128];
        let b = &self.pred_emb_b[g];
        out.fill(0.0);
        for r in 0..128 {
            let av = a[r];
            let brow = &b[r * 2048..(r + 1) * 2048];
            for c in 0..2048 {
                out[c] += av * brow[c];
            }
        }
    }

    fn run_block_gpu(
        s: HipStream,
        blk: &LowRankBlock,
        d_x: *mut f32,
        sc: &GpuRunScratch,
        kc: *mut u16,
        vc: *mut u16,
        pos: usize,
        b: usize,
        dim: usize,
        ff_dim: usize,
        n_head: usize,
        n_kv: usize,
        dh: usize,
        max_ctx: usize,
        eps: f32,
        theta: f32,
    ) {
        let d_pos_p = unsafe { (sc.d_pos.ptr as *const i32).add(pos) };
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, d_x as *const f32, blk.d_ln1.ptr as *const f32, sc.d_xn.ptr as *mut f32, dim as i32, b as i32, eps, 0.0);
        }
        blk.q.forward_gpu(s, sc.d_xn.ptr as *const f32, sc.d_mid.ptr as *mut f32, sc.d_q.ptr as *mut f32, b);
        blk.k.forward_gpu(s, sc.d_xn.ptr as *const f32, sc.d_mid.ptr as *mut f32, sc.d_k.ptr as *mut f32, b);
        blk.v.forward_gpu(s, sc.d_xn.ptr as *const f32, sc.d_mid.ptr as *mut f32, sc.d_v.ptr as *mut f32, b);
        unsafe {
            ops_ext::rad_llm_qk_norm_rope_kv(
                s,
                sc.d_q.ptr as *mut f32,
                sc.d_k.ptr as *mut f32,
                sc.d_v.ptr as *const f32,
                blk.d_qn.ptr as *const f32,
                blk.d_kn.ptr as *const f32,
                kc,
                vc,
                d_pos_p,
                d_pos_p,
                b as i32,
                n_head as i32,
                n_kv as i32,
                dh as i32,
                dh as i32,
                max_ctx as i32,
                theta,
                eps,
                1,
                0.0,
                1,
            );
            if b == 1 {
                ops_ext::rad_llm_gqa_decode(
                    s,
                    sc.d_q.ptr as *const f32,
                    kc as *const u16,
                    vc as *const u16,
                    sc.d_attn.ptr as *mut f32,
                    (pos + 1) as i32,
                    n_head as i32,
                    n_kv as i32,
                    dh as i32,
                    max_ctx as i32,
                    0,
                    0.0,
                );
            } else {
                ops_ext::rad_llm_gqa_prefill(
                    s,
                    sc.d_q.ptr as *const f32,
                    kc as *const u16,
                    vc as *const u16,
                    sc.d_pos.ptr as *const i32,
                    sc.d_attn.ptr as *mut f32,
                    pos as i32,
                    b as i32,
                    n_head as i32,
                    n_kv as i32,
                    dh as i32,
                    max_ctx as i32,
                    0,
                    0.0,
                    0,
                );
            }
        }
        blk.o.forward_gpu(s, sc.d_attn.ptr as *const f32, sc.d_mid.ptr as *mut f32, sc.d_out.ptr as *mut f32, b);
        unsafe {
            ops_ext::rad_llm_res_add_batch(s, d_x, sc.d_out.ptr as *const f32, dim as i32, b as i32);
            ops_ext::rad_llm_rmsnorm(s, d_x as *const f32, blk.d_ln2.ptr as *const f32, sc.d_xn.ptr as *mut f32, dim as i32, b as i32, eps, 0.0);
        }
        blk.gate.forward_gpu(s, sc.d_xn.ptr as *const f32, sc.d_mid.ptr as *mut f32, sc.d_g.ptr as *mut f32, b);
        blk.up.forward_gpu(s, sc.d_xn.ptr as *const f32, sc.d_mid.ptr as *mut f32, sc.d_u.ptr as *mut f32, b);
        unsafe {
            ops_ext::rad_llm_act_mul_q8(
                s,
                sc.d_g.ptr as *const f32,
                sc.d_u.ptr as *const f32,
                sc.d_act.ptr as *mut f32,
                sc.d_act.ptr,
                ff_dim as i32,
                b as i32,
                0,
                0,
            );
        }
        blk.down.forward_gpu(s, sc.d_act.ptr as *const f32, sc.d_mid.ptr as *mut f32, sc.d_out.ptr as *mut f32, b);
        unsafe {
            ops_ext::rad_llm_res_add_batch(s, d_x, sc.d_out.ptr as *const f32, dim as i32, b as i32);
        }
    }

    pub fn synthesize(&self, params: &TtsParams<'_>) -> Result<(Vec<f32>, usize)> {
        let mut rng = SplitMix::new(params.seed);
        let lang_key = params.language.unwrap_or(&self.cfg.default_language).to_ascii_lowercase();
        let lang_id = self.cfg.languages.get(&lang_key).copied().unwrap_or(2050);
        let voice_key = params.voice.unwrap_or(&self.cfg.default_voice).to_ascii_lowercase();
        let spk_id = self.cfg.voices.get(&voice_key).copied().unwrap_or(3062);

        let text_enc = self.tokenizer.encode(params.text, false).map_err(|e| anyhow!("{e}"))?;
        let text_ids: Vec<i32> = text_enc.get_ids().iter().map(|&x| x as i32).collect();

        let mut inst_ids: Vec<i32> = Vec::new();
        if let Some(inst_raw) = params.instructions {
            let inst_str = self
                .cfg
                .styles
                .get(&inst_raw.to_ascii_lowercase())
                .map(|s| s.as_str())
                .unwrap_or(inst_raw);
            if !inst_str.trim().is_empty() {
                inst_ids.extend_from_slice(&[151644i32, 872, 198]);
                if let Ok(ie) = self.tokenizer.encode(inst_str, false) {
                    inst_ids.extend(ie.get_ids().iter().map(|&x| x as i32));
                }
                inst_ids.extend_from_slice(&[151645, 198]);
            }
        }

        let mut all_tids: Vec<i32> = Vec::with_capacity(6 + inst_ids.len() + text_ids.len());
        all_tids.extend_from_slice(&[151671, 151672, 151673, 151644, 77091, 198]);
        all_tids.extend_from_slice(&inst_ids);
        all_tids.extend_from_slice(&text_ids);
        let all_embs = self.text_embed_proj_batch(&all_tids)?;
        let emb_at = |i: usize| &all_embs[i * 2048..(i + 1) * 2048];
        let pad_emb = emb_at(0);
        let bos_emb = emb_at(1);
        let eos_emb = emb_at(2);

        let mut prefill_flat: Vec<f32> = Vec::new();
        let mut push_sum = |a: &[f32], b_opt: Option<&[f32]>| {
            if let Some(bv) = b_opt {
                for d in 0..2048 {
                    prefill_flat.push(a[d] + bv[d]);
                }
            } else {
                prefill_flat.extend_from_slice(a);
            }
        };
        for idx in 0..inst_ids.len() {
            push_sum(emb_at(6 + idx), None);
        }
        for idx in 3..6 {
            push_sum(emb_at(idx), None);
        }
        let ctrl_codecs = [2154i32, 2156, lang_id, 2157, spk_id, 2148];
        for (i, &cid) in ctrl_codecs.iter().enumerate() {
            let te = if i == 5 { bos_emb } else { pad_emb };
            push_sum(te, Some(self.codec0_embed(cid)));
        }
        let c_pad = self.codec0_embed(2148);
        for idx in 0..text_ids.len() {
            push_sum(emb_at(6 + inst_ids.len() + idx), Some(c_pad));
        }
        push_sum(eos_emb, Some(c_pad));
        push_sum(pad_emb, Some(self.codec0_embed(2149)));

        let prefill_n = prefill_flat.len() / 2048;
        let est_max = ((params.text.chars().count() as f32 / 3.0) * 12.5).ceil().max(48.0) as usize;
        let max_f = params.max_frames.min(self.cfg.max_frames).min(est_max.max(64));
        let t_max_ctx = (prefill_n + max_f + 16).max(256);

        let n_l = self.talker.len();
        let p_l = self.predictor.len();
        let mut sc = GpuRunScratch::alloc(self.stream, n_l, p_l, prefill_n, t_max_ctx)?;

        copy_f32_h2d(self.stream, &mut sc.d_x, &prefill_flat)?;
        for li in 0..n_l {
            Self::run_block_gpu(
                self.stream,
                &self.talker[li],
                sc.d_x.ptr as *mut f32,
                &sc,
                sc.t_kc[li].ptr as *mut u16,
                sc.t_vc[li].ptr as *mut u16,
                0,
                prefill_n,
                2048,
                6144,
                self.cfg.num_heads,
                self.cfg.num_kv_heads,
                self.cfg.head_dim,
                sc.t_max_ctx,
                self.cfg.rms_eps,
                self.cfg.rope_theta,
            );
        }
        unsafe {
            let last_x = (sc.d_x.ptr as *const f32).add((prefill_n - 1) * 2048);
            ops_ext::rad_llm_rmsnorm(
                self.stream,
                last_x,
                self.d_talker_norm.ptr as *const f32,
                sc.d_last_h.ptr as *mut f32,
                2048,
                1,
                self.cfg.rms_eps,
                0.0,
            );
        }
        let mut pos = prefill_n;

        let mut frames: Vec<[i32; 16]> = Vec::with_capacity(max_f.min(256));
        let mut hist_c0: Vec<i32> = Vec::with_capacity(max_f.min(256));
        let mut logits0 = vec![0.0f32; 3072];
        let mut sub_logits = vec![0.0f32; 2048];
        let mut sum_emb = vec![0.0f32; 2048];
        let mut cur_sub_2048 = vec![0.0f32; 2048];
        let mut next_x = vec![0.0f32; 2048];

        for step in 0..max_f {
            linear_gpu(self.stream, &self.d_codec_head, sc.d_last_h.ptr as *const f32, sc.d_logits.ptr as *mut f32, 3072, 2048, 1);
            read_f32_d2h(self.stream, &sc.d_logits, &mut logits0)?;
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

            linear_gpu(self.stream, &self.d_pred_proj_w, sc.d_last_h.ptr as *const f32, sc.d_p_x.ptr as *mut f32, 1024, 2048, 1);
            unsafe {
                ops_ext::rad_llm_add_bias(self.stream, sc.d_p_x.ptr as *mut f32, self.d_pred_proj_b.ptr as *const f32, 1024, 1);
            }
            for li in 0..p_l {
                Self::run_block_gpu(
                    self.stream,
                    &self.predictor[li],
                    sc.d_p_x.ptr as *mut f32,
                    &sc,
                    sc.p_kc[li].ptr as *mut u16,
                    sc.p_vc[li].ptr as *mut u16,
                    0,
                    1,
                    1024,
                    3072,
                    self.cfg.pred_heads,
                    self.cfg.pred_kv_heads,
                    self.cfg.head_dim,
                    sc.p_max_ctx,
                    self.cfg.rms_eps,
                    self.cfg.rope_theta,
                );
            }

            sum_emb.copy_from_slice(self.codec0_embed(c0));
            cur_sub_2048.copy_from_slice(&sum_emb);
            for g in 0..15 {
                copy_f32_h2d(self.stream, &mut sc.d_x, &cur_sub_2048)?;
                linear_gpu(self.stream, &self.d_pred_proj_w, sc.d_x.ptr as *const f32, sc.d_p_x.ptr as *mut f32, 1024, 2048, 1);
                unsafe {
                    ops_ext::rad_llm_add_bias(self.stream, sc.d_p_x.ptr as *mut f32, self.d_pred_proj_b.ptr as *const f32, 1024, 1);
                }
                for li in 0..p_l {
                    Self::run_block_gpu(
                        self.stream,
                        &self.predictor[li],
                        sc.d_p_x.ptr as *mut f32,
                        &sc,
                        sc.p_kc[li].ptr as *mut u16,
                        sc.p_vc[li].ptr as *mut u16,
                        g + 1,
                        1,
                        1024,
                        3072,
                        self.cfg.pred_heads,
                        self.cfg.pred_kv_heads,
                        self.cfg.head_dim,
                        sc.p_max_ctx,
                        self.cfg.rms_eps,
                        self.cfg.rope_theta,
                    );
                }
                unsafe {
                    ops_ext::rad_llm_rmsnorm(
                        self.stream,
                        sc.d_p_x.ptr as *const f32,
                        self.d_predictor_norm.ptr as *const f32,
                        sc.d_xn.ptr as *mut f32,
                        1024,
                        1,
                        self.cfg.rms_eps,
                        0.0,
                    );
                }
                self.pred_heads[g].forward_gpu(self.stream, sc.d_xn.ptr as *const f32, sc.d_mid.ptr as *mut f32, sc.d_logits.ptr as *mut f32, 1);
                read_f32_d2h(self.stream, &sc.d_logits, &mut sub_logits)?;
                let cg = sample_logits(&sub_logits, params.temperature, params.top_k, 1.0, &[], None, None, &mut rng);
                frame[g + 1] = cg;
                self.sub_embed_2048(g, cg, &mut cur_sub_2048);
                for d in 0..2048 {
                    sum_emb[d] += cur_sub_2048[d];
                }
            }
            frames.push(frame);

            for d in 0..2048 {
                next_x[d] = pad_emb[d] + sum_emb[d];
            }
            copy_f32_h2d(self.stream, &mut sc.d_x, &next_x)?;
            for li in 0..n_l {
                Self::run_block_gpu(
                    self.stream,
                    &self.talker[li],
                    sc.d_x.ptr as *mut f32,
                    &sc,
                    sc.t_kc[li].ptr as *mut u16,
                    sc.t_vc[li].ptr as *mut u16,
                    pos,
                    1,
                    2048,
                    6144,
                    self.cfg.num_heads,
                    self.cfg.num_kv_heads,
                    self.cfg.head_dim,
                    sc.t_max_ctx,
                    self.cfg.rms_eps,
                    self.cfg.rope_theta,
                );
            }
            unsafe {
                ops_ext::rad_llm_rmsnorm(
                    self.stream,
                    sc.d_x.ptr as *const f32,
                    self.d_talker_norm.ptr as *const f32,
                    sc.d_last_h.ptr as *mut f32,
                    2048,
                    1,
                    self.cfg.rms_eps,
                    0.0,
                );
            }
            pos += 1;
        }

        let n_frames = frames.len();
        let wav = self.codec.decode_codes(&frames)?;
        Ok((wav, n_frames))
    }
}

struct DenseBlock {
    d_ln1: DevBuf,
    d_ln2: DevBuf,
    d_qn: DevBuf,
    d_kn: DevBuf,
    d_q: DevBuf,
    d_k: DevBuf,
    d_v: DevBuf,
    d_o: DevBuf,
    d_gate: DevBuf,
    d_up: DevBuf,
    d_down: DevBuf,
}

fn f32_to_bf16_vec(v: Vec<f32>) -> Vec<u16> {
    v.into_iter().map(|x| (x.to_bits() >> 16) as u16).collect()
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

pub struct Qwen3TtsEngine {
    stream: HipStream,
    pub cfg: AudioConfig,
    tokenizer: Tokenizer,
    text_emb_bf16: Vec<u16>,
    text_vocab: usize,
    text_dim: usize,
    d_fc1_w: DevBuf,
    d_fc1_b: DevBuf,
    d_fc2_w: DevBuf,
    d_fc2_b: DevBuf,
    codec_emb: Vec<f32>,
    d_codec_head: DevBuf,
    talker: Vec<DenseBlock>,
    d_talker_norm: DevBuf,
    d_pred_proj_w: Option<DevBuf>,
    d_pred_proj_b: Option<DevBuf>,
    predictor: Vec<DenseBlock>,
    d_predictor_norm: DevBuf,
    pred_embs: Vec<Vec<f32>>,
    pred_heads: Vec<DevBuf>,
    codec: LibraCodecDecoder,
}

fn load_qwen3_tts_tokenizer(base: &Path) -> Result<Tokenizer> {
    for cand in [
        base.join("tokenizer.json"),
        base.join("speech_tokenizer").join("tokenizer.json"),
    ] {
        if cand.is_file() {
            return Tokenizer::from_file(&cand)
                .map_err(|e| anyhow!("load qwen3-tts tokenizer {}: {e}", cand.display()));
        }
    }
    let vocab_p = base.join("vocab.json");
    let merges_p = base.join("merges.txt");
    if vocab_p.is_file() && merges_p.is_file() {
        let vocab_s = vocab_p.to_string_lossy().into_owned();
        let merges_s = merges_p.to_string_lossy().into_owned();
        let bpe = tokenizers::models::bpe::BPE::from_file(&vocab_s, &merges_s)
            .build()
            .map_err(|e| anyhow!("load qwen3-tts BPE vocab/merges in {}: {e}", base.display()))?;
        let mut tok = Tokenizer::new(bpe);
        tok.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::byte_level::ByteLevel::default()));
        tok.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        return Ok(tok);
    }
    Err(anyhow!(
        "qwen3-tts tokenizer not found in {} (expected tokenizer.json or vocab.json+merges.txt)",
        base.display()
    ))
}

impl Qwen3TtsEngine {
    pub fn load(dir: &Path, mut cfg: AudioConfig, stream: HipStream) -> Result<Self> {
        let base = if dir.is_file() { dir.parent().unwrap_or(dir) } else { dir };
        let model_path = base.join("model.safetensors");
        let codec_path = if base.join("speech_tokenizer").join("model.safetensors").is_file() {
            base.join("speech_tokenizer").join("model.safetensors")
        } else {
            base.join("codec.safetensors")
        };
        let tokenizer = load_qwen3_tts_tokenizer(base)?;
        let src = WeightSource::open(&model_path)?;

        let codec_emb = src.load_f32("talker.model.codec_embedding.weight")?;
        let talker_dim = src
            .tensor_shape("talker.model.norm.weight")
            .ok()
            .and_then(|s| s.first().copied())
            .unwrap_or(cfg.hidden_size);
        let talker_vocab = if talker_dim > 0 { codec_emb.len() / talker_dim } else { 3072 };
        let pred_dim = src
            .tensor_shape("talker.code_predictor.model.norm.weight")
            .ok()
            .and_then(|s| s.first().copied())
            .unwrap_or(cfg.pred_hidden);
        let talker_ff = src
            .tensor_shape("talker.model.layers.0.mlp.gate_proj.weight")
            .ok()
            .and_then(|s| s.first().copied())
            .unwrap_or(cfg.intermediate_size);
        let pred_ff = src
            .tensor_shape("talker.code_predictor.model.layers.0.mlp.gate_proj.weight")
            .ok()
            .and_then(|s| s.first().copied())
            .unwrap_or(cfg.pred_intermediate);
        let mut n_tl = 0usize;
        while src.has_tensor(&format!("talker.model.layers.{n_tl}.input_layernorm.weight")) {
            n_tl += 1;
        }
        let mut n_pl = 0usize;
        while src.has_tensor(&format!("talker.code_predictor.model.layers.{n_pl}.input_layernorm.weight")) {
            n_pl += 1;
        }
        cfg.hidden_size = talker_dim;
        cfg.intermediate_size = talker_ff;
        cfg.num_layers = n_tl.max(1);
        cfg.pred_hidden = pred_dim;
        cfg.pred_intermediate = pred_ff;
        cfg.pred_layers = n_pl.max(1);
        cfg.talker_vocab = talker_vocab;

        let text_emb_shape = src
            .tensor_shape("talker.model.text_embedding.weight")
            .unwrap_or_else(|_| vec![151936, 2048]);
        let text_vocab = text_emb_shape.first().copied().unwrap_or(151936);
        let text_dim = text_emb_shape.get(1).copied().unwrap_or(2048);
        let text_emb_bf16 = f32_to_bf16_vec(src.load_f32("talker.model.text_embedding.weight")?);

        let d_fc1_w = upload_f32(stream, &src.load_f32("talker.text_projection.linear_fc1.weight")?)?;
        let d_fc1_b = upload_f32(stream, &src.load_f32("talker.text_projection.linear_fc1.bias")?)?;
        let d_fc2_w = upload_f32(stream, &src.load_f32("talker.text_projection.linear_fc2.weight")?)?;
        let d_fc2_b = upload_f32(stream, &src.load_f32("talker.text_projection.linear_fc2.bias")?)?;
        let d_codec_head = upload_f32(stream, &src.load_f32("talker.codec_head.weight")?)?;

        let mut talker = Vec::with_capacity(n_tl);
        for i in 0..n_tl {
            let p = format!("talker.model.layers.{i}");
            talker.push(DenseBlock {
                d_ln1: upload_f32(stream, &src.load_f32(&format!("{p}.input_layernorm.weight"))?)?,
                d_ln2: upload_f32(stream, &src.load_f32(&format!("{p}.post_attention_layernorm.weight"))?)?,
                d_qn: upload_f32(stream, &src.load_f32(&format!("{p}.self_attn.q_norm.weight"))?)?,
                d_kn: upload_f32(stream, &src.load_f32(&format!("{p}.self_attn.k_norm.weight"))?)?,
                d_q: upload_f32(stream, &src.load_f32(&format!("{p}.self_attn.q_proj.weight"))?)?,
                d_k: upload_f32(stream, &src.load_f32(&format!("{p}.self_attn.k_proj.weight"))?)?,
                d_v: upload_f32(stream, &src.load_f32(&format!("{p}.self_attn.v_proj.weight"))?)?,
                d_o: upload_f32(stream, &src.load_f32(&format!("{p}.self_attn.o_proj.weight"))?)?,
                d_gate: upload_f32(stream, &src.load_f32(&format!("{p}.mlp.gate_proj.weight"))?)?,
                d_up: upload_f32(stream, &src.load_f32(&format!("{p}.mlp.up_proj.weight"))?)?,
                d_down: upload_f32(stream, &src.load_f32(&format!("{p}.mlp.down_proj.weight"))?)?,
            });
        }
        let d_talker_norm = upload_f32(stream, &src.load_f32("talker.model.norm.weight")?)?;
        let (d_pred_proj_w, d_pred_proj_b) = if src.has_tensor("talker.code_predictor.small_to_mtp_projection.weight") {
            (
                Some(upload_f32(stream, &src.load_f32("talker.code_predictor.small_to_mtp_projection.weight")?)?),
                Some(upload_f32(stream, &src.load_f32("talker.code_predictor.small_to_mtp_projection.bias")?)?),
            )
        } else {
            (None, None)
        };

        let mut predictor = Vec::with_capacity(n_pl);
        for i in 0..n_pl {
            let p = format!("talker.code_predictor.model.layers.{i}");
            predictor.push(DenseBlock {
                d_ln1: upload_f32(stream, &src.load_f32(&format!("{p}.input_layernorm.weight"))?)?,
                d_ln2: upload_f32(stream, &src.load_f32(&format!("{p}.post_attention_layernorm.weight"))?)?,
                d_qn: upload_f32(stream, &src.load_f32(&format!("{p}.self_attn.q_norm.weight"))?)?,
                d_kn: upload_f32(stream, &src.load_f32(&format!("{p}.self_attn.k_norm.weight"))?)?,
                d_q: upload_f32(stream, &src.load_f32(&format!("{p}.self_attn.q_proj.weight"))?)?,
                d_k: upload_f32(stream, &src.load_f32(&format!("{p}.self_attn.k_proj.weight"))?)?,
                d_v: upload_f32(stream, &src.load_f32(&format!("{p}.self_attn.v_proj.weight"))?)?,
                d_o: upload_f32(stream, &src.load_f32(&format!("{p}.self_attn.o_proj.weight"))?)?,
                d_gate: upload_f32(stream, &src.load_f32(&format!("{p}.mlp.gate_proj.weight"))?)?,
                d_up: upload_f32(stream, &src.load_f32(&format!("{p}.mlp.up_proj.weight"))?)?,
                d_down: upload_f32(stream, &src.load_f32(&format!("{p}.mlp.down_proj.weight"))?)?,
            });
        }
        let d_predictor_norm = upload_f32(stream, &src.load_f32("talker.code_predictor.model.norm.weight")?)?;
        let mut pred_embs = Vec::with_capacity(15);
        let mut pred_heads = Vec::with_capacity(15);
        for g in 0..15 {
            pred_embs.push(src.load_f32(&format!("talker.code_predictor.model.codec_embedding.{g}.weight"))?);
            pred_heads.push(upload_f32(stream, &src.load_f32(&format!("talker.code_predictor.lm_head.{g}.weight"))?)?);
        }
        let codec = if codec_path.file_name().and_then(|n| n.to_str()) == Some("codec.safetensors") {
            LibraCodecDecoder::load(&codec_path, stream)?
        } else {
            LibraCodecDecoder::load_qwen3(&codec_path, stream)?
        };

        Ok(Self {
            stream,
            cfg,
            tokenizer,
            text_emb_bf16,
            text_vocab,
            text_dim,
            d_fc1_w,
            d_fc1_b,
            d_fc2_w,
            d_fc2_b,
            codec_emb,
            d_codec_head,
            talker,
            d_talker_norm,
            d_pred_proj_w,
            d_pred_proj_b,
            predictor,
            d_predictor_norm,
            pred_embs,
            pred_heads,
            codec,
        })
    }

    fn text_embed_proj_batch(&self, tok_ids: &[i32]) -> Result<Vec<f32>> {
        let b = tok_ids.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        let td = self.text_dim;
        let od = self.cfg.hidden_size;
        let mut raw = vec![0.0f32; b * td];
        for (ti, &tok_id) in tok_ids.iter().enumerate() {
            let id = (tok_id.max(0) as usize).min(self.text_vocab.saturating_sub(1));
            let src_row = &self.text_emb_bf16[id * td..(id + 1) * td];
            let dst = &mut raw[ti * td..(ti + 1) * td];
            for c in 0..td {
                dst[c] = bf16_to_f32(src_row[c]);
            }
        }
        let d_in = upload_f32(self.stream, &raw)?;
        let d_h1 = dev_alloc(b * td * 4)?;
        let d_out = dev_alloc(b * od * 4)?;
        linear_gpu(self.stream, &self.d_fc1_w, d_in.ptr as *const f32, d_h1.ptr as *mut f32, td, td, b);
        unsafe {
            ops_ext::rad_llm_add_bias(self.stream, d_h1.ptr as *mut f32, self.d_fc1_b.ptr as *const f32, td as i32, b as i32);
        }
        let mut h1 = vec![0.0f32; b * td];
        read_f32_d2h(self.stream, &d_h1, &mut h1)?;
        for v in &mut h1 {
            *v = silu(*v);
        }
        let mut d_h1_act = d_h1;
        copy_f32_h2d(self.stream, &mut d_h1_act, &h1)?;
        linear_gpu(self.stream, &self.d_fc2_w, d_h1_act.ptr as *const f32, d_out.ptr as *mut f32, od, td, b);
        unsafe {
            ops_ext::rad_llm_add_bias(self.stream, d_out.ptr as *mut f32, self.d_fc2_b.ptr as *const f32, od as i32, b as i32);
        }
        let mut out = vec![0.0f32; b * od];
        read_f32_d2h(self.stream, &d_out, &mut out)?;
        Ok(out)
    }

    fn codec0_embed(&self, cid: i32) -> &[f32] {
        let d = self.cfg.hidden_size;
        let idx = (cid.max(0) as usize).min(self.cfg.talker_vocab.saturating_sub(1));
        &self.codec_emb[idx * d..(idx + 1) * d]
    }

    fn run_block_gpu(
        s: HipStream,
        blk: &DenseBlock,
        d_x: *mut f32,
        sc: &GpuRunScratch,
        kc: *mut u16,
        vc: *mut u16,
        pos: usize,
        b: usize,
        dim: usize,
        ff_dim: usize,
        n_head: usize,
        n_kv: usize,
        dh: usize,
        max_ctx: usize,
        eps: f32,
        theta: f32,
    ) {
        let q_dim = n_head * dh;
        let kv_dim = n_kv * dh;
        let d_pos_p = unsafe { (sc.d_pos.ptr as *const i32).add(pos) };
        unsafe {
            ops_ext::rad_llm_rmsnorm(s, d_x as *const f32, blk.d_ln1.ptr as *const f32, sc.d_xn.ptr as *mut f32, dim as i32, b as i32, eps, 0.0);
        }
        linear_gpu(s, &blk.d_q, sc.d_xn.ptr as *const f32, sc.d_q.ptr as *mut f32, q_dim, dim, b);
        linear_gpu(s, &blk.d_k, sc.d_xn.ptr as *const f32, sc.d_k.ptr as *mut f32, kv_dim, dim, b);
        linear_gpu(s, &blk.d_v, sc.d_xn.ptr as *const f32, sc.d_v.ptr as *mut f32, kv_dim, dim, b);
        unsafe {
            ops_ext::rad_llm_qk_norm_rope_kv(
                s,
                sc.d_q.ptr as *mut f32,
                sc.d_k.ptr as *mut f32,
                sc.d_v.ptr as *const f32,
                blk.d_qn.ptr as *const f32,
                blk.d_kn.ptr as *const f32,
                kc,
                vc,
                d_pos_p,
                d_pos_p,
                b as i32,
                n_head as i32,
                n_kv as i32,
                dh as i32,
                dh as i32,
                max_ctx as i32,
                theta,
                eps,
                1,
                0.0,
                1,
            );
            if b == 1 {
                ops_ext::rad_llm_gqa_decode(
                    s,
                    sc.d_q.ptr as *const f32,
                    kc as *const u16,
                    vc as *const u16,
                    sc.d_attn.ptr as *mut f32,
                    (pos + 1) as i32,
                    n_head as i32,
                    n_kv as i32,
                    dh as i32,
                    max_ctx as i32,
                    0,
                    0.0,
                );
            } else {
                ops_ext::rad_llm_gqa_prefill(
                    s,
                    sc.d_q.ptr as *const f32,
                    kc as *const u16,
                    vc as *const u16,
                    sc.d_pos.ptr as *const i32,
                    sc.d_attn.ptr as *mut f32,
                    pos as i32,
                    b as i32,
                    n_head as i32,
                    n_kv as i32,
                    dh as i32,
                    max_ctx as i32,
                    0,
                    0.0,
                    0,
                );
            }
        }
        linear_gpu(s, &blk.d_o, sc.d_attn.ptr as *const f32, sc.d_out.ptr as *mut f32, dim, q_dim, b);
        unsafe {
            ops_ext::rad_llm_res_add_batch(s, d_x, sc.d_out.ptr as *const f32, dim as i32, b as i32);
            ops_ext::rad_llm_rmsnorm(s, d_x as *const f32, blk.d_ln2.ptr as *const f32, sc.d_xn.ptr as *mut f32, dim as i32, b as i32, eps, 0.0);
        }
        linear_gpu(s, &blk.d_gate, sc.d_xn.ptr as *const f32, sc.d_g.ptr as *mut f32, ff_dim, dim, b);
        linear_gpu(s, &blk.d_up, sc.d_xn.ptr as *const f32, sc.d_u.ptr as *mut f32, ff_dim, dim, b);
        unsafe {
            ops_ext::rad_llm_act_mul_q8(
                s,
                sc.d_g.ptr as *const f32,
                sc.d_u.ptr as *const f32,
                sc.d_act.ptr as *mut f32,
                sc.d_act.ptr,
                ff_dim as i32,
                b as i32,
                0,
                0,
            );
        }
        linear_gpu(s, &blk.d_down, sc.d_act.ptr as *const f32, sc.d_out.ptr as *mut f32, dim, ff_dim, b);
        unsafe {
            ops_ext::rad_llm_res_add_batch(s, d_x, sc.d_out.ptr as *const f32, dim as i32, b as i32);
        }
    }

    pub fn synthesize(&self, params: &TtsParams<'_>) -> Result<(Vec<f32>, usize)> {
        let mut rng = SplitMix::new(params.seed);
        let d_t = self.cfg.hidden_size;
        let d_p = self.cfg.pred_hidden;
        let lang_raw = params.language.unwrap_or(&self.cfg.default_language).to_ascii_lowercase();
        let lang_key = match lang_raw.as_str() {
            "en" => "english",
            "zh" => "chinese",
            "ja" => "japanese",
            "ko" => "korean",
            "fr" => "french",
            "de" => "german",
            "es" => "spanish",
            "it" => "italian",
            "pt" => "portuguese",
            "ru" => "russian",
            other => other,
        };
        let lang_id = self.cfg.languages.get(lang_key).copied().unwrap_or(2050);
        let voice_key = params.voice.unwrap_or(&self.cfg.default_voice).to_ascii_lowercase();
        let spk_id = self
            .cfg
            .voices
            .get(&voice_key)
            .or_else(|| self.cfg.voices.get(&self.cfg.default_voice.to_ascii_lowercase()))
            .or_else(|| self.cfg.voices.values().next())
            .copied()
            .unwrap_or(3065);

        let text_enc = self.tokenizer.encode(params.text, false).map_err(|e| anyhow!("{e}"))?;
        let text_ids: Vec<i32> = text_enc.get_ids().iter().map(|&x| x as i32).collect();

        let mut inst_ids: Vec<i32> = Vec::new();
        if let Some(inst_raw) = params.instructions {
            let inst_str = self
                .cfg
                .styles
                .get(&inst_raw.to_ascii_lowercase())
                .map(|s| s.as_str())
                .unwrap_or(inst_raw);
            if !inst_str.trim().is_empty() {
                inst_ids.extend_from_slice(&[151644i32, 872, 198]);
                if let Ok(ie) = self.tokenizer.encode(inst_str, false) {
                    inst_ids.extend(ie.get_ids().iter().map(|&x| x as i32));
                }
                inst_ids.extend_from_slice(&[151645, 198]);
            }
        }

        let mut all_tids: Vec<i32> = Vec::with_capacity(6 + inst_ids.len() + text_ids.len());
        all_tids.extend_from_slice(&[151671, 151672, 151673, 151644, 77091, 198]);
        all_tids.extend_from_slice(&inst_ids);
        all_tids.extend_from_slice(&text_ids);
        let all_embs = self.text_embed_proj_batch(&all_tids)?;
        let emb_at = |i: usize| &all_embs[i * d_t..(i + 1) * d_t];
        let pad_emb = emb_at(0);
        let bos_emb = emb_at(1);
        let eos_emb = emb_at(2);

        let mut prefill_flat: Vec<f32> = Vec::new();
        let mut push_sum = |a: &[f32], b_opt: Option<&[f32]>| {
            if let Some(bv) = b_opt {
                for d in 0..d_t {
                    prefill_flat.push(a[d] + bv[d]);
                }
            } else {
                prefill_flat.extend_from_slice(a);
            }
        };
        for idx in 0..inst_ids.len() {
            push_sum(emb_at(6 + idx), None);
        }
        for idx in 3..6 {
            push_sum(emb_at(idx), None);
        }
        let ctrl_codecs = [2154i32, 2156, lang_id, 2157, spk_id, 2148];
        for (i, &cid) in ctrl_codecs.iter().enumerate() {
            let te = if i == 5 { bos_emb } else { pad_emb };
            push_sum(te, Some(self.codec0_embed(cid)));
        }
        let c_pad = self.codec0_embed(2148);
        for idx in 0..text_ids.len() {
            push_sum(emb_at(6 + inst_ids.len() + idx), Some(c_pad));
        }
        push_sum(eos_emb, Some(c_pad));
        push_sum(pad_emb, Some(self.codec0_embed(2149)));

        let prefill_n = prefill_flat.len() / d_t;
        let est_max = ((params.text.chars().count() as f32 / 3.0) * 12.5).ceil().max(48.0) as usize;
        let max_f = params.max_frames.min(self.cfg.max_frames).min(est_max.max(64));
        let t_max_ctx = (prefill_n + max_f + 16).max(256);

        let n_l = self.talker.len();
        let p_l = self.predictor.len();
        let mut sc = GpuRunScratch::alloc(self.stream, n_l, p_l, prefill_n, t_max_ctx)?;

        copy_f32_h2d(self.stream, &mut sc.d_x, &prefill_flat)?;
        for li in 0..n_l {
            Self::run_block_gpu(
                self.stream,
                &self.talker[li],
                sc.d_x.ptr as *mut f32,
                &sc,
                sc.t_kc[li].ptr as *mut u16,
                sc.t_vc[li].ptr as *mut u16,
                0,
                prefill_n,
                d_t,
                self.cfg.intermediate_size,
                self.cfg.num_heads,
                self.cfg.num_kv_heads,
                self.cfg.head_dim,
                sc.t_max_ctx,
                self.cfg.rms_eps,
                self.cfg.rope_theta,
            );
        }
        unsafe {
            let last_x = (sc.d_x.ptr as *const f32).add((prefill_n - 1) * d_t);
            ops_ext::rad_llm_rmsnorm(
                self.stream,
                last_x,
                self.d_talker_norm.ptr as *const f32,
                sc.d_last_h.ptr as *mut f32,
                d_t as i32,
                1,
                self.cfg.rms_eps,
                0.0,
            );
        }
        let mut pos = prefill_n;

        let mut frames: Vec<[i32; 16]> = Vec::with_capacity(max_f.min(256));
        let mut hist_c0: Vec<i32> = Vec::with_capacity(max_f.min(256));
        let mut logits0 = vec![0.0f32; self.cfg.talker_vocab];
        let mut sub_logits = vec![0.0f32; 2048];
        let mut sum_emb = vec![0.0f32; d_t];
        let mut cur_sub = vec![0.0f32; d_t];
        let mut next_x = vec![0.0f32; d_t];

        for step in 0..max_f {
            linear_gpu(self.stream, &self.d_codec_head, sc.d_last_h.ptr as *const f32, sc.d_logits.ptr as *mut f32, self.cfg.talker_vocab, d_t, 1);
            read_f32_d2h(self.stream, &sc.d_logits, &mut logits0)?;
            let allow_eos = if step >= 2 { Some(2150usize) } else { None };
            let c0 = sample_logits(
                &logits0,
                params.temperature,
                params.top_k,
                params.repetition_penalty,
                &hist_c0,
                Some((2048, self.cfg.talker_vocab)),
                allow_eos,
                &mut rng,
            );
            if c0 == 2150 {
                break;
            }
            hist_c0.push(c0);

            let mut frame = [0i32; 16];
            frame[0] = c0;

            if let (Some(pw), Some(pb)) = (&self.d_pred_proj_w, &self.d_pred_proj_b) {
                linear_gpu(self.stream, pw, sc.d_last_h.ptr as *const f32, sc.d_p_x.ptr as *mut f32, d_p, d_t, 1);
                unsafe {
                    ops_ext::rad_llm_add_bias(self.stream, sc.d_p_x.ptr as *mut f32, pb.ptr as *const f32, d_p as i32, 1);
                }
            } else {
                unsafe {
                    rad_hip::hipMemcpyAsync(sc.d_p_x.ptr, sc.d_last_h.ptr, d_p * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, self.stream);
                }
            }
            for li in 0..p_l {
                Self::run_block_gpu(
                    self.stream,
                    &self.predictor[li],
                    sc.d_p_x.ptr as *mut f32,
                    &sc,
                    sc.p_kc[li].ptr as *mut u16,
                    sc.p_vc[li].ptr as *mut u16,
                    0,
                    1,
                    d_p,
                    self.cfg.pred_intermediate,
                    self.cfg.pred_heads,
                    self.cfg.pred_kv_heads,
                    self.cfg.head_dim,
                    sc.p_max_ctx,
                    self.cfg.rms_eps,
                    self.cfg.rope_theta,
                );
            }

            sum_emb.copy_from_slice(self.codec0_embed(c0));
            cur_sub.copy_from_slice(&sum_emb);
            for g in 0..15 {
                copy_f32_h2d(self.stream, &mut sc.d_x, &cur_sub)?;
                if let (Some(pw), Some(pb)) = (&self.d_pred_proj_w, &self.d_pred_proj_b) {
                    linear_gpu(self.stream, pw, sc.d_x.ptr as *const f32, sc.d_p_x.ptr as *mut f32, d_p, d_t, 1);
                    unsafe {
                        ops_ext::rad_llm_add_bias(self.stream, sc.d_p_x.ptr as *mut f32, pb.ptr as *const f32, d_p as i32, 1);
                    }
                } else {
                    unsafe {
                        rad_hip::hipMemcpyAsync(sc.d_p_x.ptr, sc.d_x.ptr, d_p * 4, rad_hip::HIP_MEMCPY_DEVICE_TO_DEVICE, self.stream);
                    }
                }
                for li in 0..p_l {
                    Self::run_block_gpu(
                        self.stream,
                        &self.predictor[li],
                        sc.d_p_x.ptr as *mut f32,
                        &sc,
                        sc.p_kc[li].ptr as *mut u16,
                        sc.p_vc[li].ptr as *mut u16,
                        g + 1,
                        1,
                        d_p,
                        self.cfg.pred_intermediate,
                        self.cfg.pred_heads,
                        self.cfg.pred_kv_heads,
                        self.cfg.head_dim,
                        sc.p_max_ctx,
                        self.cfg.rms_eps,
                        self.cfg.rope_theta,
                    );
                }
                unsafe {
                    ops_ext::rad_llm_rmsnorm(
                        self.stream,
                        sc.d_p_x.ptr as *const f32,
                        self.d_predictor_norm.ptr as *const f32,
                        sc.d_xn.ptr as *mut f32,
                        d_p as i32,
                        1,
                        self.cfg.rms_eps,
                        0.0,
                    );
                }
                linear_gpu(self.stream, &self.pred_heads[g], sc.d_xn.ptr as *const f32, sc.d_logits.ptr as *mut f32, 2048, d_p, 1);
                read_f32_d2h(self.stream, &sc.d_logits, &mut sub_logits)?;
                let cg = sample_logits(&sub_logits, params.temperature, params.top_k, 1.0, &[], None, None, &mut rng);
                frame[g + 1] = cg;
                let idx = (cg.max(0) as usize).min(2047);
                let emb_row = &self.pred_embs[g][idx * d_t..(idx + 1) * d_t];
                cur_sub.copy_from_slice(emb_row);
                for d in 0..d_t {
                    sum_emb[d] += emb_row[d];
                }
            }
            frames.push(frame);

            for d in 0..d_t {
                next_x[d] = pad_emb[d] + sum_emb[d];
            }
            copy_f32_h2d(self.stream, &mut sc.d_x, &next_x)?;
            for li in 0..n_l {
                Self::run_block_gpu(
                    self.stream,
                    &self.talker[li],
                    sc.d_x.ptr as *mut f32,
                    &sc,
                    sc.t_kc[li].ptr as *mut u16,
                    sc.t_vc[li].ptr as *mut u16,
                    pos,
                    1,
                    d_t,
                    self.cfg.intermediate_size,
                    self.cfg.num_heads,
                    self.cfg.num_kv_heads,
                    self.cfg.head_dim,
                    sc.t_max_ctx,
                    self.cfg.rms_eps,
                    self.cfg.rope_theta,
                );
            }
            unsafe {
                ops_ext::rad_llm_rmsnorm(
                    self.stream,
                    sc.d_x.ptr as *const f32,
                    self.d_talker_norm.ptr as *const f32,
                    sc.d_last_h.ptr as *mut f32,
                    d_t as i32,
                    1,
                    self.cfg.rms_eps,
                    0.0,
                );
            }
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

pub fn format_tts_prompt(arch: AudioArch, text: &str, voice: Option<&str>, instructions: Option<&str>) -> String {
    match arch {
        AudioArch::VoxCpm2 => {
            let clean = split_cjk_chars(text).join(" ");
            if let Some(inst) = instructions {
                format!("({inst}){clean}")
            } else {
                clean
            }
        }
        AudioArch::FishDrama3 => {
            if let Some(inst) = instructions {
                format!("<|im_start|>system\n{inst}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<|speaker:0|>")
            } else {
                format!("<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<|speaker:0|>")
            }
        }
        AudioArch::Qwen3Tts | AudioArch::LibraTts => {
            let v = voice.unwrap_or("vivian");
            if let Some(inst) = instructions {
                format!("<|im_start|>user\n{inst}<|im_end|>\n<|im_start|>assistant\n[{v}] {text}")
            } else {
                format!("<|im_start|>assistant\n[{v}] {text}")
            }
        }
        _ => text.to_string(),
    }
}
