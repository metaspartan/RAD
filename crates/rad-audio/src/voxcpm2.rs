use crate::config::AudioConfig;
use crate::voxcpm2_vae::{AudioVaeV2, AudioVaeV2Config};
use anyhow::{anyhow, Result};
use rad_core::arch::ops_ext;
use rad_core::ops;
use rad_core::weights::{
    dev_alloc, dev_copy_from, dev_copy_to_host, GpuLinear, LinearFormat, WeightSource,
};

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
}
use rad_hip::{DevBuf, HipStream};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;
use tokenizers::Tokenizer;

#[derive(Debug, Deserialize)]
struct RopeScalingJson {
    #[serde(default)]
    short_factor: Vec<f64>,
    #[serde(default)]
    long_factor: Vec<f64>,
    #[serde(default = "default_32768")]
    original_max_position_embeddings: usize,
}

fn default_32768() -> usize {
    32768
}

#[derive(Debug, Deserialize)]
struct LmConfigJson {
    #[serde(default = "default_2048")]
    hidden_size: usize,
    #[serde(default = "default_6144")]
    intermediate_size: usize,
    #[serde(default = "default_32768")]
    max_position_embeddings: usize,
    #[serde(default = "default_16")]
    num_attention_heads: usize,
    #[serde(default = "default_28")]
    num_hidden_layers: usize,
    #[serde(default = "default_2")]
    num_key_value_heads: usize,
    #[serde(default = "default_eps")]
    rms_norm_eps: f32,
    #[serde(default = "default_theta")]
    rope_theta: f64,
    kv_channels: Option<usize>,
    rope_scaling: Option<RopeScalingJson>,
    #[serde(default)]
    use_mup: bool,
    #[serde(default = "default_12")]
    scale_emb: f32,
    #[serde(default = "default_1_4")]
    scale_depth: f32,
}

fn default_2048() -> usize { 2048 }
fn default_6144() -> usize { 6144 }
fn default_16() -> usize { 16 }
fn default_28() -> usize { 28 }
fn default_2() -> usize { 2 }
fn default_eps() -> f32 { 1e-5 }
fn default_theta() -> f64 { 10000.0 }
fn default_12() -> f32 { 12.0 }
fn default_1_4() -> f32 { 1.4 }

#[derive(Debug, Deserialize)]
struct SubTransformerJson {
    #[serde(default = "default_1024")]
    hidden_dim: usize,
    #[serde(default = "default_4096")]
    ffn_dim: usize,
    #[serde(default = "default_16")]
    num_heads: usize,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    #[serde(default = "default_12_u")]
    num_layers: usize,
    kv_channels: Option<usize>,
}

fn default_1024() -> usize { 1024 }
fn default_4096() -> usize { 4096 }
fn default_12_u() -> usize { 12 }

#[derive(Debug, Deserialize)]
struct AudioVaeJson {
    #[serde(default = "default_128")]
    encoder_dim: usize,
    #[serde(default = "default_enc_rates")]
    encoder_rates: Vec<usize>,
    #[serde(default = "default_64")]
    latent_dim: usize,
    #[serde(default = "default_2048")]
    decoder_dim: usize,
    #[serde(default = "default_dec_rates")]
    decoder_rates: Vec<usize>,
    #[serde(default = "default_sr_bounds")]
    sr_bin_boundaries: Vec<i32>,
    #[serde(default = "default_16000")]
    sample_rate: u32,
    #[serde(default = "default_48000")]
    out_sample_rate: u32,
}

fn default_128() -> usize { 128 }
fn default_64() -> usize { 64 }
fn default_enc_rates() -> Vec<usize> { vec![2, 5, 8, 8] }
fn default_dec_rates() -> Vec<usize> { vec![8, 6, 5, 2, 2, 2] }
fn default_sr_bounds() -> Vec<i32> { vec![20000, 30000, 40000] }
fn default_16000() -> u32 { 16000 }
fn default_48000() -> u32 { 48000 }

#[derive(Debug, Deserialize)]
struct VoxCpm2Json {
    lm_config: LmConfigJson,
    #[serde(default = "default_4")]
    patch_size: usize,
    #[serde(default = "default_64")]
    feat_dim: usize,
    #[serde(default = "default_512")]
    scalar_quantization_latent_dim: usize,
    #[serde(default = "default_9")]
    scalar_quantization_scale: usize,
    #[serde(default = "default_8")]
    residual_lm_num_layers: usize,
    #[serde(default = "default_true")]
    residual_lm_no_rope: bool,
    encoder_config: SubTransformerJson,
    dit_config: SubTransformerJson,
    audio_vae_config: Option<AudioVaeJson>,
}

fn default_4() -> usize { 4 }
fn default_512() -> usize { 512 }
fn default_9() -> usize { 9 }
fn default_8() -> usize { 8 }
fn default_true() -> bool { true }

pub struct VoxCpm2Params<'a> {
    pub text: &'a str,
    pub instructions: Option<&'a str>,
    pub reference_audio_16k: Option<&'a [f32]>,
    pub reference_text: Option<&'a str>,
    pub steps: usize,
    pub cfg_value: f32,
    pub max_patches: usize,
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

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        (r * theta.cos()) as f32
    }
}

fn is_voxcpm2_cjk(c: char) -> bool {
    let cp = c as u32;
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x20000..=0x2A6DF).contains(&cp)
}

struct VoxCpm2Tokenizer {
    tok: Tokenizer,
    split_map: HashMap<u32, Vec<u32>>,
}

impl VoxCpm2Tokenizer {
    fn load(path: &Path) -> Result<Self> {
        let tok = Tokenizer::from_file(path).map_err(|e| anyhow!("load tokenizer {}: {e}", path.display()))?;
        let unk_id = tok.token_to_id("<unk>").unwrap_or(0);
        let vocab = tok.get_vocab(true);
        let mut split_map = HashMap::new();
        for (token, tid) in &vocab {
            let clean = token.replace('\u{2581}', "");
            let chars: Vec<char> = clean.chars().collect();
            if chars.len() >= 2 && chars.iter().all(|&c| is_voxcpm2_cjk(c)) {
                let mut ids = Vec::with_capacity(chars.len());
                let mut ok = true;
                for ch in chars {
                    let s = ch.to_string();
                    match tok.token_to_id(&s) {
                        Some(cid) if cid != unk_id => ids.push(cid),
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    split_map.insert(*tid, ids);
                }
            }
        }
        Ok(Self { tok, split_map })
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.tok.encode(text, false).map_err(|e| anyhow!("tokenize failed: {e}"))?;
        let mut out = Vec::with_capacity(enc.len() + 4);
        for &id in enc.get_ids() {
            if let Some(exp) = self.split_map.get(&id) {
                out.extend_from_slice(exp);
            } else {
                out.push(id);
            }
        }
        Ok(out)
    }
}

struct LongRope {
    eff_freq: Vec<f64>,
    cos_cache: Vec<f32>,
    sin_cache: Vec<f32>,
    cache_len: usize,
    scaling_factor: f32,
    head_dim: usize,
}

impl LongRope {
    fn new(head_dim: usize, theta: f64, max_pos: usize, rs: Option<&RopeScalingJson>) -> Self {
        let half = head_dim / 2;
        let orig_max = rs.map(|r| r.original_max_position_embeddings).unwrap_or(max_pos).max(2);
        let scale = (max_pos as f64) / (orig_max as f64);
        let scaling_factor = if scale > 1.0 {
            (1.0 + scale.ln() / (orig_max as f64).ln()).sqrt() as f32
        } else {
            1.0f32
        };
        let factors: Vec<f64> = if let Some(r) = rs {
            let src: &[f64] = if max_pos > orig_max && r.long_factor.len() == half {
                &r.long_factor
            } else if r.short_factor.len() == half {
                &r.short_factor
            } else {
                &[]
            };
            if src.len() == half {
                src.to_vec()
            } else {
                vec![1.0; half]
            }
        } else {
            vec![1.0; half]
        };
        let mut eff_freq = Vec::with_capacity(half);
        for i in 0..half {
            let inv = 1.0 / theta.powf((2 * i) as f64 / (head_dim as f64));
            eff_freq.push(inv / factors[i]);
        }
        let cache_len = 2048usize;
        let mut cos_cache = vec![0.0f32; cache_len * half];
        let mut sin_cache = vec![0.0f32; cache_len * half];
        for p in 0..cache_len {
            let pf = p as f64;
            let row = p * half;
            for i in 0..half {
                let ang = pf * eff_freq[i];
                cos_cache[row + i] = (ang.cos() as f32) * scaling_factor;
                sin_cache[row + i] = (ang.sin() as f32) * scaling_factor;
            }
        }
        Self { eff_freq, cos_cache, sin_cache, cache_len, scaling_factor, head_dim }
    }

    fn apply_vec(&self, data: &mut [f32], n_heads: usize, pos: usize) {
        let hd = self.head_dim;
        let half = hd / 2;
        if pos < self.cache_len {
            let c_row = &self.cos_cache[pos * half..(pos + 1) * half];
            let s_row = &self.sin_cache[pos * half..(pos + 1) * half];
            for h in 0..n_heads {
                let base = h * hd;
                for i in 0..half {
                    let x1 = data[base + i];
                    let x2 = data[base + i + half];
                    let c = c_row[i];
                    let s = s_row[i];
                    data[base + i] = x1 * c - x2 * s;
                    data[base + i + half] = x2 * c + x1 * s;
                }
            }
            return;
        }
        let sf = self.scaling_factor;
        let pf = pos as f64;
        for i in 0..half {
            let ang = pf * self.eff_freq[i];
            let c = (ang.cos() as f32) * sf;
            let s = (ang.sin() as f32) * sf;
            for h in 0..n_heads {
                let base = h * hd;
                let x1 = data[base + i];
                let x2 = data[base + i + half];
                data[base + i] = x1 * c - x2 * s;
                data[base + i + half] = x2 * c + x1 * s;
            }
        }
    }
}

struct MiniCpmLayer {
    ln1: DevBuf,
    qkv: GpuLinear,
    o: GpuLinear,
    ln2: DevBuf,
    gate: GpuLinear,
    up: GpuLinear,
    down: GpuLinear,
}

struct MiniCpmStack {
    layers: Vec<MiniCpmLayer>,
    norm: DevBuf,
    hidden_size: usize,
    inter_size: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    eps: f32,
    res_scale: f32,
    use_q8: bool,
    rope: Option<LongRope>,
}

struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    len: usize,
}

impl KvCache {
    fn new(n_layers: usize) -> Self {
        Self {
            k: (0..n_layers).map(|_| Vec::new()).collect(),
            v: (0..n_layers).map(|_| Vec::new()).collect(),
            len: 0,
        }
    }
}

struct StackScratch {
    d_x: DevBuf,
    d_norm: DevBuf,
    d_qkv: DevBuf,
    d_attn: DevBuf,
    d_proj: DevBuf,
    d_gate: DevBuf,
    d_up: DevBuf,
    d_mid: DevBuf,
    d_xq: DevBuf,
    qkv_host: Vec<f32>,
    attn_host: Vec<f32>,
    scores: Vec<f32>,
    cap_rows: usize,
}

impl StackScratch {
    fn alloc(hidden: usize, q_dim: usize, kv_dim: usize, inter: usize, rows: usize) -> Result<Self> {
        let r = rows.max(1);
        let qkv_dim = q_dim + 2 * kv_dim;
        let max_k = hidden.max(q_dim).max(inter);
        let q8_bytes = r * ((max_k + 31) / 32) * 48;
        Ok(Self {
            d_x: dev_alloc(r * hidden * 4)?,
            d_norm: dev_alloc(r * hidden * 4)?,
            d_qkv: dev_alloc(r * qkv_dim * 4)?,
            d_attn: dev_alloc(r * q_dim * 4)?,
            d_proj: dev_alloc(r * hidden * 4)?,
            d_gate: dev_alloc(r * inter * 4)?,
            d_up: dev_alloc(r * inter * 4)?,
            d_mid: dev_alloc(r * inter * 4)?,
            d_xq: dev_alloc(q8_bytes.max(64))?,
            qkv_host: vec![0.0f32; r * qkv_dim],
            attn_host: vec![0.0f32; r * q_dim],
            scores: vec![0.0f32; 256],
            cap_rows: r,
        })
    }

    fn ensure(&mut self, hidden: usize, q_dim: usize, kv_dim: usize, inter: usize, rows: usize) -> Result<()> {
        if rows > self.cap_rows {
            *self = Self::alloc(hidden, q_dim, kv_dim, inter, rows)?;
        }
        Ok(())
    }
}

fn h2d_f32(s: HipStream, dst: &mut DevBuf, src: &[f32]) -> Result<()> {
    if !src.is_empty() {
        let raw = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4) };
        dev_copy_from(dst, raw, Some(s))?;
    }
    Ok(())
}

fn d2h_f32(s: HipStream, src: &DevBuf, dst: &mut [f32]) -> Result<()> {
    unsafe {
        rad_hip::hipStreamSynchronize(s);
    }
    if !dst.is_empty() {
        let raw = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, dst.len() * 4) };
        dev_copy_to_host(src, raw)?;
    }
    Ok(())
}

fn run_linear_cpu_io(
    s: HipStream,
    lin: &GpuLinear,
    d_in: &mut DevBuf,
    d_out: &mut DevBuf,
    x: &[f32],
    batch: usize,
) -> Result<Vec<f32>> {
    h2d_f32(s, d_in, x)?;
    lin.matmul(s, d_in.ptr as *const f32, std::ptr::null_mut(), d_out.ptr as *mut f32, batch)?;
    let mut y = vec![0.0f32; batch * lin.n_out];
    d2h_f32(s, d_out, &mut y)?;
    Ok(y)
}

impl MiniCpmStack {
    fn load(
        src: &WeightSource,
        prefix: &str,
        n_layers: usize,
        hidden_size: usize,
        inter_size: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        eps: f32,
        use_mup: bool,
        scale_depth: f32,
        rope: Option<LongRope>,
    ) -> Result<Self> {
        let force_bf16 = std::env::var("RAD_VOXCPM_BF16").map(|v| v != "0").unwrap_or(false);
        let fmt = if force_bf16 { LinearFormat::Bf16 } else { LinearFormat::Q8_0 };
        let use_q8 = fmt == LinearFormat::Q8_0;
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let lp = format!("{prefix}.layers.{i}");
            let qn = format!("{lp}.self_attn.q_proj.weight");
            let kn = format!("{lp}.self_attn.k_proj.weight");
            let vn = format!("{lp}.self_attn.v_proj.weight");
            layers.push(MiniCpmLayer {
                ln1: src.load_f32_dev(&format!("{lp}.input_layernorm.weight"))?,
                qkv: src.load_linear_gpu_concat_padded(&[&qn, &kn, &vn], fmt, 1)?,
                o: src.load_linear_gpu(&format!("{lp}.self_attn.o_proj.weight"), None, fmt)?,
                ln2: src.load_f32_dev(&format!("{lp}.post_attention_layernorm.weight"))?,
                gate: src.load_linear_gpu(&format!("{lp}.mlp.gate_proj.weight"), None, fmt)?,
                up: src.load_linear_gpu(&format!("{lp}.mlp.up_proj.weight"), None, fmt)?,
                down: src.load_linear_gpu(&format!("{lp}.mlp.down_proj.weight"), None, fmt)?,
            });
        }
        let norm = src.load_f32_dev(&format!("{prefix}.norm.weight"))?;
        let res_scale = if use_mup {
            scale_depth / (n_layers as f32).sqrt()
        } else {
            1.0
        };
        Ok(Self {
            layers,
            norm,
            hidden_size,
            inter_size,
            n_heads,
            n_kv_heads,
            head_dim,
            eps,
            res_scale,
            use_q8,
            rope,
        })
    }

    fn forward_batch(
        &self,
        s: HipStream,
        sc: &mut StackScratch,
        x_in: &[f32],
        bsz: usize,
        seq_len: usize,
        is_causal: bool,
        mut kv_cache: Option<&mut KvCache>,
    ) -> Result<Vec<f32>> {
        let total = bsz * seq_len;
        let q_dim = self.n_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        sc.ensure(self.hidden_size, q_dim, kv_dim, self.inter_size, total)?;
        if sc.scores.len() < seq_len {
            sc.scores.resize(seq_len, 0.0);
        }
        h2d_f32(s, &mut sc.d_x, x_in)?;

        let inv_sqrt_hd = 1.0f32 / (self.head_dim as f32).sqrt();
        let groups = self.n_heads / self.n_kv_heads;
        let hd = self.head_dim;
        let need_q8 = if self.use_q8 { 1 } else { 0 };

        for (li, layer) in self.layers.iter().enumerate() {
            unsafe {
                ops_ext::rad_llm_rmsnorm(
                    s,
                    sc.d_x.ptr as *const f32,
                    layer.ln1.ptr as *const f32,
                    sc.d_norm.ptr as *mut f32,
                    self.hidden_size as i32,
                    total as i32,
                    self.eps,
                    0.0,
                );
                if self.use_q8 {
                    ops::rad_quantize_q8_1(s, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, self.hidden_size as i32, total as i32);
                }
            }
            layer.qkv.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_qkv.ptr as *mut f32, total)?;
            d2h_f32(s, &sc.d_qkv, &mut sc.qkv_host[..total * qkv_dim])?;

            if let Some(ref rope) = self.rope {
                for b in 0..bsz {
                    for t in 0..seq_len {
                        let r = b * seq_len + t;
                        let rb = r * qkv_dim;
                        rope.apply_vec(&mut sc.qkv_host[rb..rb + q_dim], self.n_heads, t);
                        rope.apply_vec(&mut sc.qkv_host[rb + q_dim..rb + q_dim + kv_dim], self.n_kv_heads, t);
                    }
                }
            }

            if let Some(ref mut kv) = kv_cache {
                kv.k[li].clear();
                kv.k[li].reserve(total * kv_dim);
                kv.v[li].clear();
                kv.v[li].reserve(total * kv_dim);
                for r in 0..total {
                    let rb = r * qkv_dim;
                    kv.k[li].extend_from_slice(&sc.qkv_host[rb + q_dim..rb + q_dim + kv_dim]);
                    kv.v[li].extend_from_slice(&sc.qkv_host[rb + q_dim + kv_dim..rb + qkv_dim]);
                }
            }

            let qkv_h = &sc.qkv_host[..total * qkv_dim];
            let attn_h = &mut sc.attn_host[..total * q_dim];
            let scores = &mut sc.scores[..seq_len];
            for b in 0..bsz {
                let row0 = b * seq_len;
                for tq in 0..seq_len {
                    let max_k = if is_causal { tq + 1 } else { seq_len };
                    let qr_base = (row0 + tq) * qkv_dim;
                    let out_base = (row0 + tq) * q_dim;
                    for h in 0..self.n_heads {
                        let kvh = h / groups;
                        let qv = &qkv_h[qr_base + h * hd..qr_base + (h + 1) * hd];
                        let mut mx = f32::NEG_INFINITY;
                        for tk in 0..max_k {
                            let kv_base = (row0 + tk) * qkv_dim + q_dim + kvh * hd;
                            let kv_slice = &qkv_h[kv_base..kv_base + hd];
                            let mut dot = 0.0f32;
                            for d in 0..hd {
                                dot += qv[d] * kv_slice[d];
                            }
                            let sc_v = dot * inv_sqrt_hd;
                            scores[tk] = sc_v;
                            if sc_v > mx {
                                mx = sc_v;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for tk in 0..max_k {
                            let e = (scores[tk] - mx).exp();
                            scores[tk] = e;
                            sum_e += e;
                        }
                        let inv_s = 1.0f32 / sum_e.max(1e-12);
                        let out_slice = &mut attn_h[out_base + h * hd..out_base + (h + 1) * hd];
                        out_slice.fill(0.0);
                        for tk in 0..max_k {
                            let w = scores[tk] * inv_s;
                            let v_base = (row0 + tk) * qkv_dim + q_dim + kv_dim + kvh * hd;
                            let vs = &qkv_h[v_base..v_base + hd];
                            for d in 0..hd {
                                out_slice[d] += w * vs[d];
                            }
                        }
                    }
                }
            }

            h2d_f32(s, &mut sc.d_attn, &sc.attn_host[..total * q_dim])?;
            if self.use_q8 {
                unsafe {
                    ops::rad_quantize_q8_1(s, sc.d_attn.ptr as *const f32, sc.d_xq.ptr, q_dim as i32, total as i32);
                }
            }
            layer.o.matmul_prequant(s, sc.d_xq.ptr, sc.d_attn.ptr as *const f32, sc.d_proj.ptr as *mut f32, total)?;
            unsafe {
                if (self.res_scale - 1.0).abs() < 1e-6 {
                    ops_ext::rad_llm_res_add_batch(s, sc.d_x.ptr as *mut f32, sc.d_proj.ptr as *const f32, self.hidden_size as i32, total as i32);
                } else {
                    ops_ext::rad_llm_scale_add(s, sc.d_x.ptr as *mut f32, sc.d_proj.ptr as *const f32, self.res_scale, self.hidden_size as i32, total as i32);
                }
                ops_ext::rad_llm_rmsnorm(
                    s,
                    sc.d_x.ptr as *const f32,
                    layer.ln2.ptr as *const f32,
                    sc.d_norm.ptr as *mut f32,
                    self.hidden_size as i32,
                    total as i32,
                    self.eps,
                    0.0,
                );
                if self.use_q8 {
                    ops::rad_quantize_q8_1(s, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, self.hidden_size as i32, total as i32);
                }
            }
            layer.gate.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_gate.ptr as *mut f32, total)?;
            layer.up.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_up.ptr as *mut f32, total)?;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(
                    s,
                    sc.d_gate.ptr as *const f32,
                    sc.d_up.ptr as *const f32,
                    sc.d_mid.ptr as *mut f32,
                    sc.d_xq.ptr,
                    self.inter_size as i32,
                    total as i32,
                    0,
                    need_q8,
                );
            }
            layer.down.matmul_prequant(s, sc.d_xq.ptr, sc.d_mid.ptr as *const f32, sc.d_proj.ptr as *mut f32, total)?;
            unsafe {
                if (self.res_scale - 1.0).abs() < 1e-6 {
                    ops_ext::rad_llm_res_add_batch(s, sc.d_x.ptr as *mut f32, sc.d_proj.ptr as *const f32, self.hidden_size as i32, total as i32);
                } else {
                    ops_ext::rad_llm_scale_add(s, sc.d_x.ptr as *mut f32, sc.d_proj.ptr as *const f32, self.res_scale, self.hidden_size as i32, total as i32);
                }
            }
        }
        if let Some(ref mut kv) = kv_cache {
            kv.len = seq_len;
        }
        unsafe {
            ops_ext::rad_llm_rmsnorm(
                s,
                sc.d_x.ptr as *const f32,
                self.norm.ptr as *const f32,
                sc.d_norm.ptr as *mut f32,
                self.hidden_size as i32,
                total as i32,
                self.eps,
                0.0,
            );
        }
        let mut out = vec![0.0f32; total * self.hidden_size];
        d2h_f32(s, &sc.d_norm, &mut out)?;
        Ok(out)
    }

    fn forward_step(
        &self,
        s: HipStream,
        sc: &mut StackScratch,
        x_in: &[f32],
        kv: &mut KvCache,
    ) -> Result<Vec<f32>> {
        let pos = kv.len;
        let q_dim = self.n_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        sc.ensure(self.hidden_size, q_dim, kv_dim, self.inter_size, 1)?;
        let seq_total = pos + 1;
        if sc.scores.len() < seq_total {
            sc.scores.resize(seq_total, 0.0);
        }
        h2d_f32(s, &mut sc.d_x, x_in)?;

        let inv_sqrt_hd = 1.0f32 / (self.head_dim as f32).sqrt();
        let groups = self.n_heads / self.n_kv_heads;
        let hd = self.head_dim;
        let need_q8 = if self.use_q8 { 1 } else { 0 };

        for (li, layer) in self.layers.iter().enumerate() {
            unsafe {
                ops_ext::rad_llm_rmsnorm(
                    s,
                    sc.d_x.ptr as *const f32,
                    layer.ln1.ptr as *const f32,
                    sc.d_norm.ptr as *mut f32,
                    self.hidden_size as i32,
                    1,
                    self.eps,
                    0.0,
                );
                if self.use_q8 {
                    ops::rad_quantize_q8_1(s, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, self.hidden_size as i32, 1);
                }
            }
            layer.qkv.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_qkv.ptr as *mut f32, 1)?;
            d2h_f32(s, &sc.d_qkv, &mut sc.qkv_host[..qkv_dim])?;

            if let Some(ref rope) = self.rope {
                rope.apply_vec(&mut sc.qkv_host[..q_dim], self.n_heads, pos);
                rope.apply_vec(&mut sc.qkv_host[q_dim..q_dim + kv_dim], self.n_kv_heads, pos);
            }
            kv.k[li].extend_from_slice(&sc.qkv_host[q_dim..q_dim + kv_dim]);
            kv.v[li].extend_from_slice(&sc.qkv_host[q_dim + kv_dim..qkv_dim]);

            let q_host = &sc.qkv_host[..q_dim];
            let attn_host = &mut sc.attn_host[..q_dim];
            let scores = &mut sc.scores[..seq_total];
            let kc = &kv.k[li];
            let vc = &kv.v[li];
            for h in 0..self.n_heads {
                let kvh = h / groups;
                let qv = &q_host[h * hd..(h + 1) * hd];
                let mut mx = f32::NEG_INFINITY;
                for tk in 0..seq_total {
                    let kb = tk * kv_dim + kvh * hd;
                    let ks = &kc[kb..kb + hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qv[d] * ks[d];
                    }
                    let sc_v = dot * inv_sqrt_hd;
                    scores[tk] = sc_v;
                    if sc_v > mx {
                        mx = sc_v;
                    }
                }
                let mut sum_e = 0.0f32;
                for tk in 0..seq_total {
                    let e = (scores[tk] - mx).exp();
                    scores[tk] = e;
                    sum_e += e;
                }
                let inv_s = 1.0f32 / sum_e.max(1e-12);
                let out_s = &mut attn_host[h * hd..(h + 1) * hd];
                out_s.fill(0.0);
                for tk in 0..seq_total {
                    let w = scores[tk] * inv_s;
                    let vb = tk * kv_dim + kvh * hd;
                    let vs = &vc[vb..vb + hd];
                    for d in 0..hd {
                        out_s[d] += w * vs[d];
                    }
                }
            }

            h2d_f32(s, &mut sc.d_attn, &sc.attn_host[..q_dim])?;
            if self.use_q8 {
                unsafe {
                    ops::rad_quantize_q8_1(s, sc.d_attn.ptr as *const f32, sc.d_xq.ptr, q_dim as i32, 1);
                }
            }
            layer.o.matmul_prequant(s, sc.d_xq.ptr, sc.d_attn.ptr as *const f32, sc.d_proj.ptr as *mut f32, 1)?;
            unsafe {
                if (self.res_scale - 1.0).abs() < 1e-6 {
                    ops_ext::rad_llm_res_add_batch(s, sc.d_x.ptr as *mut f32, sc.d_proj.ptr as *const f32, self.hidden_size as i32, 1);
                } else {
                    ops_ext::rad_llm_scale_add(s, sc.d_x.ptr as *mut f32, sc.d_proj.ptr as *const f32, self.res_scale, self.hidden_size as i32, 1);
                }
                ops_ext::rad_llm_rmsnorm(
                    s,
                    sc.d_x.ptr as *const f32,
                    layer.ln2.ptr as *const f32,
                    sc.d_norm.ptr as *mut f32,
                    self.hidden_size as i32,
                    1,
                    self.eps,
                    0.0,
                );
                if self.use_q8 {
                    ops::rad_quantize_q8_1(s, sc.d_norm.ptr as *const f32, sc.d_xq.ptr, self.hidden_size as i32, 1);
                }
            }
            layer.gate.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_gate.ptr as *mut f32, 1)?;
            layer.up.matmul_prequant(s, sc.d_xq.ptr, sc.d_norm.ptr as *const f32, sc.d_up.ptr as *mut f32, 1)?;
            unsafe {
                ops_ext::rad_llm_act_mul_q8(
                    s,
                    sc.d_gate.ptr as *const f32,
                    sc.d_up.ptr as *const f32,
                    sc.d_mid.ptr as *mut f32,
                    sc.d_xq.ptr,
                    self.inter_size as i32,
                    1,
                    0,
                    need_q8,
                );
            }
            layer.down.matmul_prequant(s, sc.d_xq.ptr, sc.d_mid.ptr as *const f32, sc.d_proj.ptr as *mut f32, 1)?;
            unsafe {
                if (self.res_scale - 1.0).abs() < 1e-6 {
                    ops_ext::rad_llm_res_add_batch(s, sc.d_x.ptr as *mut f32, sc.d_proj.ptr as *const f32, self.hidden_size as i32, 1);
                } else {
                    ops_ext::rad_llm_scale_add(s, sc.d_x.ptr as *mut f32, sc.d_proj.ptr as *const f32, self.res_scale, self.hidden_size as i32, 1);
                }
            }
        }
        kv.len = seq_total;
        unsafe {
            ops_ext::rad_llm_rmsnorm(
                s,
                sc.d_x.ptr as *const f32,
                self.norm.ptr as *const f32,
                sc.d_norm.ptr as *mut f32,
                self.hidden_size as i32,
                1,
                self.eps,
                0.0,
            );
        }
        let mut out = vec![0.0f32; self.hidden_size];
        d2h_f32(s, &sc.d_norm, &mut out)?;
        Ok(out)
    }
}

fn sinusoidal_pos_emb(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let coeff = -(10000.0f64.ln()) / ((half - 1) as f64);
    let mut out = vec![0.0f32; dim];
    for i in 0..half {
        let freq = ((i as f64) * coeff).exp() as f32;
        let ang = 1000.0 * t * freq;
        out[i] = ang.sin();
        out[i + half] = ang.cos();
    }
    out
}

fn silu_vec(v: &mut [f32]) {
    for x in v.iter_mut() {
        *x = *x / (1.0 + (-*x).exp());
    }
}

pub struct VoxCpm2Engine {
    pub cfg: AudioConfig,
    stream: HipStream,
    tokenizer: VoxCpm2Tokenizer,
    embed_tokens_bf16: Vec<u16>,
    embed_dim: usize,
    embed_vocab: usize,
    scale_emb: f32,
    patch_size: usize,
    feat_dim: usize,
    fsq_scale: f32,
    base_lm: MiniCpmStack,
    residual_lm: MiniCpmStack,
    enc_special_token: Vec<f32>,
    enc_in_proj: GpuLinear,
    feat_encoder: MiniCpmStack,
    dit_in_proj: GpuLinear,
    dit_cond_proj: GpuLinear,
    dit_out_proj: GpuLinear,
    dit_time_1: GpuLinear,
    dit_time_2: GpuLinear,
    dit_dtime_1: GpuLinear,
    dit_dtime_2: GpuLinear,
    feat_decoder: MiniCpmStack,
    fsq_in: GpuLinear,
    fsq_out: GpuLinear,
    enc_to_lm: GpuLinear,
    lm_to_dit: GpuLinear,
    res_to_dit: GpuLinear,
    fusion_concat: GpuLinear,
    stop_proj: GpuLinear,
    stop_head: GpuLinear,
    vae: AudioVaeV2,
}

unsafe impl Send for VoxCpm2Engine {}
unsafe impl Sync for VoxCpm2Engine {}

impl VoxCpm2Engine {
    pub fn load(dir: &Path, mut cfg: AudioConfig, stream: HipStream) -> Result<Self> {
        let cfg_text = std::fs::read_to_string(dir.join("config.json"))?;
        let jc: VoxCpm2Json = serde_json::from_str(&cfg_text)?;
        let tok_path = dir.join("tokenizer.json");
        let tokenizer = VoxCpm2Tokenizer::load(&tok_path)?;

        let model_path = if dir.join("model.safetensors").is_file() {
            dir.join("model.safetensors")
        } else {
            dir.to_path_buf()
        };
        let src = WeightSource::open(&model_path)?;

        let emb_shape = src.tensor_shape("base_lm.embed_tokens.weight")?;
        let embed_vocab = emb_shape[0];
        let embed_dim = emb_shape[1];
        let embed_f32 = src.load_f32("base_lm.embed_tokens.weight")?;
        let embed_tokens_bf16: Vec<u16> = embed_f32
            .into_iter()
            .map(f32_to_bf16)
            .collect();

        let lm = &jc.lm_config;
        let lm_hd = lm.kv_channels.unwrap_or(lm.hidden_size / lm.num_attention_heads);
        let scale_emb = if lm.use_mup { lm.scale_emb } else { 1.0 };

        let base_rope = LongRope::new(lm_hd, lm.rope_theta, lm.max_position_embeddings, lm.rope_scaling.as_ref());
        let base_lm = MiniCpmStack::load(
            &src, "base_lm", lm.num_hidden_layers, lm.hidden_size, lm.intermediate_size,
            lm.num_attention_heads, lm.num_key_value_heads, lm_hd, lm.rms_norm_eps,
            lm.use_mup, lm.scale_depth, Some(base_rope),
        )?;

        let res_rope = if jc.residual_lm_no_rope {
            None
        } else {
            Some(LongRope::new(lm_hd, lm.rope_theta, lm.max_position_embeddings, lm.rope_scaling.as_ref()))
        };
        let residual_lm = MiniCpmStack::load(
            &src, "residual_lm", jc.residual_lm_num_layers, lm.hidden_size, lm.intermediate_size,
            lm.num_attention_heads, lm.num_key_value_heads, lm_hd, lm.rms_norm_eps,
            lm.use_mup, lm.scale_depth, res_rope,
        )?;

        let ec = &jc.encoder_config;
        let enc_hd = ec.kv_channels.unwrap_or(ec.hidden_dim / ec.num_heads);
        let enc_rope = LongRope::new(enc_hd, lm.rope_theta, lm.max_position_embeddings, lm.rope_scaling.as_ref());
        let enc_special_token = src.load_f32("feat_encoder.special_token")?;
        let enc_in_proj = src.load_linear_gpu(
            "feat_encoder.in_proj.weight", Some("feat_encoder.in_proj.bias"), LinearFormat::Bf16,
        )?;
        let feat_encoder = MiniCpmStack::load(
            &src, "feat_encoder.encoder", ec.num_layers, ec.hidden_dim, ec.ffn_dim,
            ec.num_heads, ec.num_key_value_heads.unwrap_or(lm.num_key_value_heads), enc_hd, lm.rms_norm_eps,
            lm.use_mup, lm.scale_depth, Some(enc_rope),
        )?;

        let dc = &jc.dit_config;
        let dit_hd = dc.kv_channels.unwrap_or(dc.hidden_dim / dc.num_heads);
        let dit_rope = LongRope::new(dit_hd, lm.rope_theta, lm.max_position_embeddings, lm.rope_scaling.as_ref());
        let dit_in_proj = src.load_linear_gpu(
            "feat_decoder.estimator.in_proj.weight", Some("feat_decoder.estimator.in_proj.bias"), LinearFormat::Bf16,
        )?;
        let dit_cond_proj = src.load_linear_gpu(
            "feat_decoder.estimator.cond_proj.weight", Some("feat_decoder.estimator.cond_proj.bias"), LinearFormat::Bf16,
        )?;
        let dit_out_proj = src.load_linear_gpu(
            "feat_decoder.estimator.out_proj.weight", Some("feat_decoder.estimator.out_proj.bias"), LinearFormat::Bf16,
        )?;
        let dit_time_1 = src.load_linear_gpu(
            "feat_decoder.estimator.time_mlp.linear_1.weight", Some("feat_decoder.estimator.time_mlp.linear_1.bias"), LinearFormat::Bf16,
        )?;
        let dit_time_2 = src.load_linear_gpu(
            "feat_decoder.estimator.time_mlp.linear_2.weight", Some("feat_decoder.estimator.time_mlp.linear_2.bias"), LinearFormat::Bf16,
        )?;
        let dit_dtime_1 = src.load_linear_gpu(
            "feat_decoder.estimator.delta_time_mlp.linear_1.weight", Some("feat_decoder.estimator.delta_time_mlp.linear_1.bias"), LinearFormat::Bf16,
        )?;
        let dit_dtime_2 = src.load_linear_gpu(
            "feat_decoder.estimator.delta_time_mlp.linear_2.weight", Some("feat_decoder.estimator.delta_time_mlp.linear_2.bias"), LinearFormat::Bf16,
        )?;
        let feat_decoder = MiniCpmStack::load(
            &src, "feat_decoder.estimator.decoder", dc.num_layers, dc.hidden_dim, dc.ffn_dim,
            dc.num_heads, dc.num_key_value_heads.unwrap_or(lm.num_key_value_heads), dit_hd, lm.rms_norm_eps,
            lm.use_mup, lm.scale_depth, Some(dit_rope),
        )?;

        let fsq_in = src.load_linear_gpu("fsq_layer.in_proj.weight", Some("fsq_layer.in_proj.bias"), LinearFormat::Bf16)?;
        let fsq_out = src.load_linear_gpu("fsq_layer.out_proj.weight", Some("fsq_layer.out_proj.bias"), LinearFormat::Bf16)?;
        let enc_to_lm = src.load_linear_gpu("enc_to_lm_proj.weight", Some("enc_to_lm_proj.bias"), LinearFormat::Bf16)?;
        let lm_to_dit = src.load_linear_gpu("lm_to_dit_proj.weight", Some("lm_to_dit_proj.bias"), LinearFormat::Bf16)?;
        let res_to_dit = src.load_linear_gpu("res_to_dit_proj.weight", Some("res_to_dit_proj.bias"), LinearFormat::Bf16)?;
        let fusion_concat = src.load_linear_gpu("fusion_concat_proj.weight", Some("fusion_concat_proj.bias"), LinearFormat::Bf16)?;
        let stop_proj = src.load_linear_gpu("stop_proj.weight", Some("stop_proj.bias"), LinearFormat::Bf16)?;
        let stop_head = src.load_linear_gpu("stop_head.weight", None, LinearFormat::Bf16)?;

        let vae_cfg = if let Some(ref vc) = jc.audio_vae_config {
            AudioVaeV2Config {
                encoder_dim: vc.encoder_dim,
                encoder_rates: vc.encoder_rates.clone(),
                latent_dim: vc.latent_dim,
                decoder_dim: vc.decoder_dim,
                decoder_rates: vc.decoder_rates.clone(),
                sr_bin_boundaries: vc.sr_bin_boundaries.clone(),
                sample_rate: vc.sample_rate,
                out_sample_rate: vc.out_sample_rate,
            }
        } else {
            AudioVaeV2Config::default()
        };
        cfg.sample_rate = vae_cfg.out_sample_rate;
        cfg.patch_size = jc.patch_size;
        cfg.latent_dim = jc.feat_dim;
        let _ = jc.scalar_quantization_latent_dim;
        let vae = AudioVaeV2::load(dir, vae_cfg, stream)?;

        Ok(Self {
            cfg,
            stream,
            tokenizer,
            embed_tokens_bf16,
            embed_dim,
            embed_vocab,
            scale_emb,
            patch_size: jc.patch_size,
            feat_dim: jc.feat_dim,
            fsq_scale: jc.scalar_quantization_scale as f32,
            base_lm,
            residual_lm,
            enc_special_token,
            enc_in_proj,
            feat_encoder,
            dit_in_proj,
            dit_cond_proj,
            dit_out_proj,
            dit_time_1,
            dit_time_2,
            dit_dtime_1,
            dit_dtime_2,
            feat_decoder,
            fsq_in,
            fsq_out,
            enc_to_lm,
            lm_to_dit,
            res_to_dit,
            fusion_concat,
            stop_proj,
            stop_head,
            vae,
        })
    }

    fn lookup_embed(&self, tok: u32, dst: &mut [f32]) {
        let tid = (tok as usize).min(self.embed_vocab.saturating_sub(1));
        let row = &self.embed_tokens_bf16[tid * self.embed_dim..(tid + 1) * self.embed_dim];
        let sc = self.scale_emb;
        for i in 0..self.embed_dim {
            dst[i] = bf16_to_f32(row[i]) * sc;
        }
    }

    fn run_fsq(&self, h: &[f32], batch: usize, d_in: &mut DevBuf, d_mid: &mut DevBuf) -> Result<Vec<f32>> {
        let mut lat = run_linear_cpu_io(self.stream, &self.fsq_in, d_in, d_mid, h, batch)?;
        let sc = self.fsq_scale;
        for v in &mut lat {
            let t = v.tanh();
            *v = (t * sc).round_ties_even() / sc;
        }
        run_linear_cpu_io(self.stream, &self.fsq_out, d_in, d_mid, &lat, batch)
    }

    fn run_loc_enc(
        &self,
        feats_tpd: &[f32],
        t_patches: usize,
        enc_sc: &mut StackScratch,
        d_in: &mut DevBuf,
        d_out: &mut DevBuf,
    ) -> Result<Vec<f32>> {
        let p = self.patch_size;
        let d_enc = self.feat_encoder.hidden_size;
        let proj = run_linear_cpu_io(self.stream, &self.enc_in_proj, d_in, d_out, feats_tpd, t_patches * p)?;
        let seq = p + 1;
        let mut enc_in = vec![0.0f32; t_patches * seq * d_enc];
        for t in 0..t_patches {
            let base = t * seq * d_enc;
            enc_in[base..base + d_enc].copy_from_slice(&self.enc_special_token[..d_enc]);
            enc_in[base + d_enc..base + seq * d_enc]
                .copy_from_slice(&proj[t * p * d_enc..(t + 1) * p * d_enc]);
        }
        let enc_out = self.feat_encoder.forward_batch(self.stream, enc_sc, &enc_in, t_patches, seq, false, None)?;
        let mut cls = vec![0.0f32; t_patches * d_enc];
        for t in 0..t_patches {
            let src_b = t * seq * d_enc;
            cls[t * d_enc..(t + 1) * d_enc].copy_from_slice(&enc_out[src_b..src_b + d_enc]);
        }
        run_linear_cpu_io(self.stream, &self.enc_to_lm, d_in, d_out, &cls, t_patches)
    }

    fn precompute_cfm_time_embs(
        &self,
        n_timesteps: usize,
        d_in: &mut DevBuf,
        d_out: &mut DevBuf,
    ) -> Result<(Vec<f32>, usize, Vec<Vec<f32>>)> {
        let d_dit = self.feat_decoder.hidden_size;
        let steps = n_timesteps.max(2);
        let mut t_span = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let u = 1.0f32 - (i as f32) / (steps as f32);
            let ts = u + ((std::f32::consts::FRAC_PI_2 * u).cos() - 1.0 + u);
            t_span.push(ts);
        }
        let zero_dt_sin = sinusoidal_pos_emb(0.0, d_dit);
        let mut dt_h = run_linear_cpu_io(self.stream, &self.dit_dtime_1, d_in, d_out, &zero_dt_sin, 1)?;
        silu_vec(&mut dt_h);
        let dt_emb = run_linear_cpu_io(self.stream, &self.dit_dtime_2, d_in, d_out, &dt_h, 1)?;
        let zero_init_steps = (((steps + 1) as f32) * 0.04).floor().max(1.0) as usize;
        let mut t_embs = Vec::with_capacity(steps);
        let mut t = t_span[0];
        let mut dt = t_span[0] - t_span[1];
        for step in 1..=steps {
            if step > zero_init_steps {
                let t_sin = sinusoidal_pos_emb(t, d_dit);
                let mut t_h = run_linear_cpu_io(self.stream, &self.dit_time_1, d_in, d_out, &t_sin, 1)?;
                silu_vec(&mut t_h);
                let mut t_emb = run_linear_cpu_io(self.stream, &self.dit_time_2, d_in, d_out, &t_h, 1)?;
                for i in 0..d_dit {
                    t_emb[i] += dt_emb[i];
                }
                t_embs.push(t_emb);
            } else {
                t_embs.push(Vec::new());
            }
            t -= dt;
            if step < steps {
                dt = t - t_span[step + 1];
            }
        }
        Ok((t_span, zero_init_steps, t_embs))
    }

    fn run_cfm_euler(
        &self,
        mu: &[f32],
        cond_pd: &[f32],
        t_span: &[f32],
        zero_init_steps: usize,
        t_embs: &[Vec<f32>],
        cfg_value: f32,
        rng: &mut SplitMix,
        dit_sc: &mut StackScratch,
        d_in: &mut DevBuf,
        d_out: &mut DevBuf,
        dit_in: &mut Vec<f32>,
        tail: &mut Vec<f32>,
    ) -> Result<Vec<f32>> {
        let p = self.patch_size;
        let fd = self.feat_dim;
        let d_dit = self.feat_decoder.hidden_size;
        let mut x = vec![0.0f32; p * fd];
        for v in &mut x {
            *v = rng.next_normal();
        }
        let steps = t_embs.len();
        let cond_emb = run_linear_cpu_io(self.stream, &self.dit_cond_proj, d_in, d_out, cond_pd, p)?;
        let mu_toks = mu.len() / d_dit;
        let seq_len = mu_toks + 1 + p + p;
        dit_in.resize(2 * seq_len * d_dit, 0.0);
        tail.resize(2 * p * d_dit, 0.0);

        let mut t = t_span[0];
        let mut dt = t_span[0] - t_span[1];

        for step in 1..=steps {
            if step > zero_init_steps {
                let x_emb = run_linear_cpu_io(self.stream, &self.dit_in_proj, d_in, d_out, &x, p)?;
                let t_emb = &t_embs[step - 1];

                dit_in.fill(0.0);
                let b0 = 0;
                let b1 = seq_len * d_dit;
                dit_in[b0..b0 + mu.len()].copy_from_slice(mu);
                let t_off = mu_toks * d_dit;
                let c_off = (mu_toks + 1) * d_dit;
                let x_off = (mu_toks + 1 + p) * d_dit;
                for &b_off in &[b0, b1] {
                    dit_in[b_off + t_off..b_off + t_off + d_dit].copy_from_slice(t_emb);
                    dit_in[b_off + c_off..b_off + c_off + p * d_dit].copy_from_slice(&cond_emb);
                    dit_in[b_off + x_off..b_off + x_off + p * d_dit].copy_from_slice(&x_emb);
                }

                let hidden = self.feat_decoder.forward_batch(self.stream, dit_sc, dit_in, 2, seq_len, false, None)?;
                tail[..p * d_dit].copy_from_slice(&hidden[b0 + x_off..b0 + x_off + p * d_dit]);
                tail[p * d_dit..].copy_from_slice(&hidden[b1 + x_off..b1 + x_off + p * d_dit]);
                let vel = run_linear_cpu_io(self.stream, &self.dit_out_proj, d_in, d_out, tail, 2 * p)?;
                let pos = &vel[..p * fd];
                let neg = &vel[p * fd..];

                let mut dot = 0.0f64;
                let mut neg_sq = 0.0f64;
                for i in 0..p * fd {
                    dot += (pos[i] as f64) * (neg[i] as f64);
                    neg_sq += (neg[i] as f64) * (neg[i] as f64);
                }
                let st_star = (dot / (neg_sq + 1e-8)) as f32;
                for i in 0..p * fd {
                    let n_scaled = neg[i] * st_star;
                    let dphi = n_scaled + cfg_value * (pos[i] - n_scaled);
                    x[i] -= dt * dphi;
                }
            }
            t -= dt;
            if step < steps {
                dt = t - t_span[step + 1];
            }
        }
        Ok(x)
    }

    pub fn synthesize(&self, params: &VoxCpm2Params<'_>) -> Result<(Vec<f32>, usize)> {
        let formatted_target = if let Some(inst) = params.instructions {
            let trimmed = inst.trim();
            if !trimmed.is_empty() {
                format!("({trimmed}){}", params.text)
            } else {
                params.text.to_string()
            }
        } else {
            params.text.to_string()
        };

        let target_ids = self.tokenizer.encode(&formatted_target)?;
        let target_text_len = target_ids.len().max(1);

        let p = self.patch_size;
        let fd = self.feat_dim;
        let pd = p * fd;
        let audio_start_tok = 101u32;
        let ref_start_tok = 103u32;
        let ref_end_tok = 104u32;

        let mut tokens: Vec<u32> = Vec::new();
        let mut feats_tpd: Vec<f32> = Vec::new();
        let mut text_mask: Vec<bool> = Vec::new();
        let mut audio_mask: Vec<bool> = Vec::new();

        let has_ref_audio = params.reference_audio_16k.map(|a| !a.is_empty()).unwrap_or(false);
        let has_ref_text = params.reference_text.map(|t| !t.trim().is_empty()).unwrap_or(false);

        if has_ref_audio && has_ref_text {
            let full_text = format!("{}{}", params.reference_text.unwrap_or(""), formatted_target);
            let mut tids = self.tokenizer.encode(&full_text)?;
            tids.push(audio_start_tok);
            let t_len = tids.len();
            let (enc_mu, enc_t) = self.vae.encode_16k(params.reference_audio_16k.unwrap(), true, p)?;
            let a_patches = enc_t / p;
            tokens.extend_from_slice(&tids);
            tokens.extend(std::iter::repeat(0u32).take(a_patches));
            feats_tpd.extend(std::iter::repeat(0.0f32).take(t_len * pd));
            feats_tpd.extend_from_slice(&enc_mu[..a_patches * pd]);
            text_mask.extend(std::iter::repeat(true).take(t_len));
            text_mask.extend(std::iter::repeat(false).take(a_patches));
            audio_mask.extend(std::iter::repeat(false).take(t_len));
            audio_mask.extend(std::iter::repeat(true).take(a_patches));
        } else if has_ref_audio {
            let (enc_mu, enc_t) = self.vae.encode_16k(params.reference_audio_16k.unwrap(), false, p)?;
            let ref_patches = enc_t / p;
            tokens.push(ref_start_tok);
            tokens.extend(std::iter::repeat(0u32).take(ref_patches));
            tokens.push(ref_end_tok);
            feats_tpd.extend(std::iter::repeat(0.0f32).take(pd));
            feats_tpd.extend_from_slice(&enc_mu[..ref_patches * pd]);
            feats_tpd.extend(std::iter::repeat(0.0f32).take(pd));
            text_mask.push(true);
            text_mask.extend(std::iter::repeat(false).take(ref_patches));
            text_mask.push(true);
            audio_mask.push(false);
            audio_mask.extend(std::iter::repeat(true).take(ref_patches));
            audio_mask.push(false);

            let mut tids = target_ids.clone();
            tids.push(audio_start_tok);
            let t_len = tids.len();
            tokens.extend_from_slice(&tids);
            feats_tpd.extend(std::iter::repeat(0.0f32).take(t_len * pd));
            text_mask.extend(std::iter::repeat(true).take(t_len));
            audio_mask.extend(std::iter::repeat(false).take(t_len));
        } else {
            let mut tids = target_ids.clone();
            tids.push(audio_start_tok);
            let t_len = tids.len();
            tokens.extend_from_slice(&tids);
            feats_tpd.extend(std::iter::repeat(0.0f32).take(t_len * pd));
            text_mask.extend(std::iter::repeat(true).take(t_len));
            audio_mask.extend(std::iter::repeat(false).take(t_len));
        }

        let seq_t = tokens.len();
        let d_lm = self.base_lm.hidden_size;
        let max_lin_elems = (seq_t * p).max(32) * (d_lm * 2).max(4096);
        let mut d_in = dev_alloc(max_lin_elems * 4)?;
        let mut d_out = dev_alloc(max_lin_elems * 4)?;

        let mut base_sc = StackScratch::alloc(
            d_lm,
            self.base_lm.n_heads * self.base_lm.head_dim,
            self.base_lm.n_kv_heads * self.base_lm.head_dim,
            self.base_lm.inter_size,
            seq_t.max(8),
        )?;
        let mut enc_sc = StackScratch::alloc(
            self.feat_encoder.hidden_size,
            self.feat_encoder.n_heads * self.feat_encoder.head_dim,
            self.feat_encoder.n_kv_heads * self.feat_encoder.head_dim,
            self.feat_encoder.inter_size,
            (seq_t * (p + 1)).max(16),
        )?;
        let mut dit_sc = StackScratch::alloc(
            self.feat_decoder.hidden_size,
            self.feat_decoder.n_heads * self.feat_decoder.head_dim,
            self.feat_decoder.n_kv_heads * self.feat_decoder.head_dim,
            self.feat_decoder.inter_size,
            2 * (2 + 1 + p + p),
        )?;

        let prof = std::env::var("RAD_VOXCPM_PROFILE").map(|v| v != "0").unwrap_or(false);
        let t_prefill0 = std::time::Instant::now();
        let feat_embed = self.run_loc_enc(&feats_tpd, seq_t, &mut enc_sc, &mut d_in, &mut d_out)?;
        let mut combined = vec![0.0f32; seq_t * d_lm];
        let mut tok_row = vec![0.0f32; d_lm];
        for t in 0..seq_t {
            let dst = &mut combined[t * d_lm..(t + 1) * d_lm];
            if text_mask[t] {
                self.lookup_embed(tokens[t], &mut tok_row);
                for c in 0..d_lm {
                    dst[c] += tok_row[c];
                }
            }
            if audio_mask[t] {
                let fe = &feat_embed[t * d_lm..(t + 1) * d_lm];
                for c in 0..d_lm {
                    dst[c] += fe[c];
                }
            }
        }

        let has_cont = *audio_mask.last().unwrap_or(&false);
        let mut init_context_patches: Vec<Vec<f32>> = Vec::new();
        if has_cont {
            let audio_indices: Vec<usize> = audio_mask
                .iter()
                .enumerate()
                .filter_map(|(i, &m)| if m { Some(i) } else { None })
                .collect();
            let ctx_n = audio_indices.len().min(3);
            for &idx in &audio_indices[audio_indices.len() - ctx_n..] {
                init_context_patches.push(feats_tpd[idx * pd..(idx + 1) * pd].to_vec());
            }
        }
        let context_len = init_context_patches.len();

        let ratio_cap = ((target_text_len as f32) * 6.0 + 10.0) as usize;
        let max_len = ratio_cap.min(params.max_patches.max(16)).min(2000);
        let min_len = 2usize;

        let mut base_kv_prefill = KvCache::new(self.base_lm.layers.len());
        let mut enc_outputs = self.base_lm.forward_batch(
            self.stream, &mut base_sc, &combined, 1, seq_t, true, Some(&mut base_kv_prefill),
        )?;
        let fsq_all = self.run_fsq(&enc_outputs, seq_t, &mut d_in, &mut d_out)?;
        for t in 0..seq_t {
            if audio_mask[t] {
                enc_outputs[t * d_lm..(t + 1) * d_lm].copy_from_slice(&fsq_all[t * d_lm..(t + 1) * d_lm]);
            }
        }
        let init_lm_hidden = enc_outputs[(seq_t - 1) * d_lm..seq_t * d_lm].to_vec();

        let mut res_in_cat = vec![0.0f32; seq_t * d_lm * 2];
        for t in 0..seq_t {
            res_in_cat[t * 2 * d_lm..t * 2 * d_lm + d_lm]
                .copy_from_slice(&enc_outputs[t * d_lm..(t + 1) * d_lm]);
            if audio_mask[t] {
                res_in_cat[t * 2 * d_lm + d_lm..(t + 1) * 2 * d_lm]
                    .copy_from_slice(&feat_embed[t * d_lm..(t + 1) * d_lm]);
            }
        }
        let res_in = run_linear_cpu_io(self.stream, &self.fusion_concat, &mut d_in, &mut d_out, &res_in_cat, seq_t)?;
        let mut res_kv_prefill = KvCache::new(self.residual_lm.layers.len());
        let res_outputs = self.residual_lm.forward_batch(
            self.stream, &mut base_sc, &res_in, 1, seq_t, true, Some(&mut res_kv_prefill),
        )?;
        let init_res_hidden = res_outputs[(seq_t - 1) * d_lm..seq_t * d_lm].to_vec();
        let init_prefix_cond = feats_tpd[(seq_t - 1) * pd..seq_t * pd].to_vec();
        let prefill_ms = t_prefill0.elapsed().as_secs_f64() * 1000.0;
        let mut cfm_ms = 0.0f64;
        let mut enc_ms = 0.0f64;
        let mut base_ms = 0.0f64;
        let mut res_ms = 0.0f64;

        let (cfm_t_span, cfm_zero_init, cfm_t_embs) =
            self.precompute_cfm_time_embs(params.steps, &mut d_in, &mut d_out)?;
        let mut dit_in_buf = Vec::new();
        let mut tail_buf = Vec::new();
        let mut final_patches: Vec<Vec<f32>> = Vec::new();
        for attempt in 0..3u64 {
            let mut rng = SplitMix::new(params.seed.wrapping_add(attempt));
            let mut base_kv = KvCache {
                k: base_kv_prefill.k.clone(),
                v: base_kv_prefill.v.clone(),
                len: base_kv_prefill.len,
            };
            let mut res_kv = KvCache {
                k: res_kv_prefill.k.clone(),
                v: res_kv_prefill.v.clone(),
                len: res_kv_prefill.len,
            };
            let mut lm_hidden = init_lm_hidden.clone();
            let mut res_hidden = init_res_hidden.clone();
            let mut prefix_cond = init_prefix_cond.clone();
            let mut pred_seq = init_context_patches.clone();

            for i in 0..max_len {
                let tc0 = std::time::Instant::now();
                let d1 = run_linear_cpu_io(self.stream, &self.lm_to_dit, &mut d_in, &mut d_out, &lm_hidden, 1)?;
                let d2 = run_linear_cpu_io(self.stream, &self.res_to_dit, &mut d_in, &mut d_out, &res_hidden, 1)?;
                let mut dit_mu = Vec::with_capacity(d1.len() + d2.len());
                dit_mu.extend_from_slice(&d1);
                dit_mu.extend_from_slice(&d2);

                let pred_feat = self.run_cfm_euler(
                    &dit_mu, &prefix_cond, &cfm_t_span, cfm_zero_init, &cfm_t_embs,
                    params.cfg_value, &mut rng, &mut dit_sc, &mut d_in, &mut d_out,
                    &mut dit_in_buf, &mut tail_buf,
                )?;
                cfm_ms += tc0.elapsed().as_secs_f64() * 1000.0;
                let te0 = std::time::Instant::now();
                let curr_embed = self.run_loc_enc(&pred_feat, 1, &mut enc_sc, &mut d_in, &mut d_out)?;
                enc_ms += te0.elapsed().as_secs_f64() * 1000.0;
                pred_seq.push(pred_feat.clone());
                prefix_cond = pred_feat;

                let mut sh = run_linear_cpu_io(self.stream, &self.stop_proj, &mut d_in, &mut d_out, &lm_hidden, 1)?;
                silu_vec(&mut sh);
                let stop_logits = run_linear_cpu_io(self.stream, &self.stop_head, &mut d_in, &mut d_out, &sh, 1)?;
                if i > min_len && stop_logits.len() >= 2 && stop_logits[1] > stop_logits[0] {
                    break;
                }

                let tb0 = std::time::Instant::now();
                let next_lm = self.base_lm.forward_step(self.stream, &mut base_sc, &curr_embed, &mut base_kv)?;
                lm_hidden = self.run_fsq(&next_lm, 1, &mut d_in, &mut d_out)?;
                base_ms += tb0.elapsed().as_secs_f64() * 1000.0;

                let tr0 = std::time::Instant::now();
                let mut cat = Vec::with_capacity(d_lm * 2);
                cat.extend_from_slice(&lm_hidden);
                cat.extend_from_slice(&curr_embed);
                let next_res_in = run_linear_cpu_io(self.stream, &self.fusion_concat, &mut d_in, &mut d_out, &cat, 1)?;
                res_hidden = self.residual_lm.forward_step(self.stream, &mut base_sc, &next_res_in, &mut res_kv)?;
                res_ms += tr0.elapsed().as_secs_f64() * 1000.0;
            }

            let gen_patches = pred_seq.len().saturating_sub(context_len);
            final_patches = pred_seq;
            if (gen_patches as f32) < (target_text_len as f32) * 6.0 || attempt == 2 {
                break;
            }
        }

        let t_lat = final_patches.len() * p;
        let mut lat_tc = Vec::with_capacity(t_lat * fd);
        for patch in &final_patches {
            lat_tc.extend_from_slice(patch);
        }
        let tv0 = std::time::Instant::now();
        let mut pcm = self.vae.decode_tc(&lat_tc, t_lat)?;
        let vae_ms = tv0.elapsed().as_secs_f64() * 1000.0;
        if prof {
            eprintln!(
                "voxcpm2 profile: patches={} prefill={:.1}ms cfm={:.1}ms enc={:.1}ms base={:.1}ms res={:.1}ms vae={:.1}ms",
                final_patches.len(),
                prefill_ms,
                cfm_ms,
                enc_ms,
                base_ms,
                res_ms,
                vae_ms
            );
        }
        let trim_samples = context_len * p * self.vae.decode_chunk_size();
        if trim_samples > 0 && trim_samples < pcm.len() {
            pcm = pcm[trim_samples..].to_vec();
        }
        Ok((pcm, t_lat))
    }
}
