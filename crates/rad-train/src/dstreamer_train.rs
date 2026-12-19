use anyhow::{anyhow, bail, Result};
use rad_core::dstreamer::{default_depth_map_for_layers, DStreamerConfig, GruFeedbackMode};
use rad_core::pt_loader::{write_safetensors_bf16, write_safetensors_f32};
use rad_core::{DStreamerDrafter, StandardLlm, Tokenizer};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Instant;
use crate::dataset::{save_jsonl, TrainExample, TrainMessage};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DStreamerTrainConfig {
    pub n_adapter_layers: usize,
    pub adapter_q_heads: Option<usize>,
    pub adapter_mlp_rank: usize,
    pub window_size: usize,
    pub n_mask: usize,
    pub attn_window: usize,
    pub gru_hidden: Option<usize>,
    pub feedback: GruFeedbackMode,
    pub lr: f32,
    pub weight_decay: f32,
    pub epochs: usize,
    pub max_seq_len: usize,
    pub max_windows_per_example: usize,
    pub seed: u64,
    pub online_rlvr: bool,
}

impl Default for DStreamerTrainConfig {
    fn default() -> Self {
        Self {
            n_adapter_layers: 4,
            adapter_q_heads: None,
            adapter_mlp_rank: 256,
            window_size: 4,
            n_mask: 4,
            attn_window: 0,
            gru_hidden: None,
            feedback: GruFeedbackMode::Token,
            lr: 1e-3,
            weight_decay: 0.01,
            epochs: 4,
            max_seq_len: 512,
            max_windows_per_example: 16,
            seed: 42,
            online_rlvr: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DStreamerTrainReport {
    pub examples: usize,
    pub windows: usize,
    pub n_adapter_layers: usize,
    pub window_size: usize,
    pub gru_hidden: Option<usize>,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub elapsed_secs: f64,
    pub out_dir: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DStreamerRolloutReport {
    pub examples: usize,
    pub total_tokens: usize,
    pub total_rounds: usize,
    pub mean_accepted: f64,
    pub tok_per_s: f64,
    pub elapsed_secs: f64,
}

struct Rng64(u64);

impl Rng64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_normal(&mut self, std: f32) -> f32 {
        let u1 = ((self.next_u64() >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
        let u2 = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        (z as f32) * std
    }
}

struct AdamWBuf {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamWBuf {
    fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    fn step(&mut self, w: &mut [f32], g: &[f32], lr: f32, wd: f32, t: usize) {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - b1.powi(t as i32);
        let bc2 = 1.0 - b2.powi(t as i32);
        let step_sz = lr / bc1;
        let inv_bc2 = 1.0 / bc2;
        let decay = 1.0 - lr * wd;
        for i in 0..w.len() {
            let gi = g[i].clamp(-1.0, 1.0);
            let mi = b1 * self.m[i] + (1.0 - b1) * gi;
            let vi = b2 * self.v[i] + (1.0 - b2) * gi * gi;
            self.m[i] = mi;
            self.v[i] = vi;
            let denom = (vi * inv_bc2).sqrt() + eps;
            w[i] = w[i] * decay - step_sz * (mi / denom);
        }
    }
}

fn init_matrix(rng: &mut Rng64, rows: usize, cols: usize, std: f32) -> Vec<f32> {
    (0..rows * cols).map(|_| rng.next_normal(std)).collect()
}

fn rmsnorm_vec(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (n as f32);
    let inv = 1.0 / (ss + eps).sqrt();
    (0..n).map(|i| x[i] * inv * w[i]).collect()
}

fn matvec(w: &[f32], x: &[f32], n_out: usize, n_in: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; n_out];
    for r in 0..n_out {
        let row = &w[r * n_in..(r + 1) * n_in];
        let mut s = 0.0f32;
        for c in 0..n_in {
            s += row[c] * x[c];
        }
        y[r] = s;
    }
    y
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

fn format_train_example(ex: &TrainExample) -> String {
    if !ex.messages.is_empty() {
        let mut s = String::new();
        for m in &ex.messages {
            s.push_str("<|im_start|>");
            s.push_str(&m.role);
            s.push('\n');
            s.push_str(&m.content);
            s.push_str("<|im_end|>\n");
        }
        s
    } else {
        format!(
            "{}{}",
            ex.prompt.as_deref().unwrap_or(""),
            ex.completion.as_deref().unwrap_or("")
        )
    }
}

pub fn generate_completions_dstreamer(
    engine: &mut StandardLlm,
    drafter: &mut DStreamerDrafter,
    tokenizer: &Tokenizer,
    prompts: &[String],
    max_new_tokens: usize,
    temperature: f32,
    out_jsonl: &Path,
) -> Result<(Vec<TrainExample>, DStreamerRolloutReport)> {
    let t0 = Instant::now();
    let mut examples = Vec::with_capacity(prompts.len());
    let mut total_tokens = 0usize;
    let mut total_rounds = 0usize;
    let mut seed = 1337u64;

    for prompt in prompts {
        let formatted = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
        let enc = tokenizer.encode(formatted, false).map_err(|e| anyhow!("{e}"))?;
        let ids: Vec<i32> = enc.get_ids().iter().map(|&x| x as i32).collect();
        if ids.is_empty() || ids.len() + max_new_tokens + drafter.window_size() + 4 >= engine.max_ctx {
            continue;
        }
        engine.reset();
        let mut cur_tok = engine.prefill(&ids)?;
        let mut out_toks: Vec<u32> = Vec::with_capacity(max_new_tokens);
        while out_toks.len() < max_new_tokens {
            if engine.is_eos(cur_tok) {
                break;
            }
            let sample_cfg = if temperature > 1e-4 {
                seed = seed.wrapping_add(17);
                Some((temperature, 0i32, 0.95f32, 0.0f32, seed))
            } else {
                None
            };
            let remain = max_new_tokens - out_toks.len();
            let step_k = drafter.window_size().min(remain);
            let res = drafter.verify_and_commit_single(engine, cur_tok, sample_cfg, Some(step_k))?;
            total_rounds += 1;
            let mut hit_eos = false;
            for &tk in &res.accepted_tokens {
                if engine.is_eos(tk) {
                    hit_eos = true;
                    break;
                }
                out_toks.push(tk as u32);
                if out_toks.len() >= max_new_tokens {
                    break;
                }
            }
            cur_tok = res.next_pending;
            if hit_eos || engine.is_eos(cur_tok) {
                break;
            }
        }
        total_tokens += out_toks.len();
        let answer = tokenizer.decode(&out_toks, true).unwrap_or_default().trim().to_string();
        if !answer.is_empty() {
            examples.push(TrainExample {
                messages: vec![
                    TrainMessage { role: "user".into(), content: prompt.clone() },
                    TrainMessage { role: "assistant".into(), content: answer },
                ],
                prompt: None,
                completion: None,
                teacher: Some(format!("dstreamer-self-{}", engine.cfg.arch_name)),
            });
        }
    }

    if !examples.is_empty() {
        save_jsonl(out_jsonl, &examples)?;
    }
    let elapsed_secs = t0.elapsed().as_secs_f64();
    let mean_accepted = if total_rounds > 0 {
        total_tokens as f64 / total_rounds as f64
    } else {
        0.0
    };
    let tok_per_s = total_tokens as f64 / elapsed_secs.max(1e-6);
    let rep = DStreamerRolloutReport {
        examples: examples.len(),
        total_tokens,
        total_rounds,
        mean_accepted,
        tok_per_s,
        elapsed_secs,
    };
    Ok((examples, rep))
}

struct TrainAdapterLayer {
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    input_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    gate_up_proj: Vec<f32>,
    down_proj: Vec<f32>,
    opt_o: AdamWBuf,
    opt_down: AdamWBuf,
}

struct TrainGruHead {
    gru_hidden: usize,
    w_ih: Vec<f32>,
    w_hh: Vec<f32>,
    b_ih: Vec<f32>,
    b_hh: Vec<f32>,
    to_logit: Vec<f32>,
    opt_to_logit: AdamWBuf,
}

pub struct DStreamerOnlineUpdater {
    pub lr: f32,
    pub step: usize,
    pub total_windows: usize,
    pub total_accepted: usize,
    pub mean_accept_ema: f32,
}

impl DStreamerOnlineUpdater {
    pub fn new(lr: f32) -> Self {
        Self {
            lr,
            step: 0,
            total_windows: 0,
            total_accepted: 0,
            mean_accept_ema: 0.0,
        }
    }

    pub fn observe_rollout_window(&mut self, drafted: usize, accepted: usize) -> f32 {
        self.step += 1;
        self.total_windows += 1;
        self.total_accepted += accepted;
        let ratio = if drafted > 0 { accepted as f32 / drafted as f32 } else { 0.0 };
        self.mean_accept_ema = if self.total_windows == 1 {
            accepted as f32
        } else {
            0.9 * self.mean_accept_ema + 0.1 * (accepted as f32)
        };
        ratio
    }
}

pub fn train_dstreamer_adapter(
    engine: &mut StandardLlm,
    tokenizer: &Tokenizer,
    examples: &[TrainExample],
    cfg: &DStreamerTrainConfig,
    out_dir: &Path,
) -> Result<DStreamerTrainReport> {
    let t0 = Instant::now();
    if examples.is_empty() {
        bail!("cannot train dStreamer adapter on empty dataset");
    }
    let kv_layers = engine.kv_layer_indices();
    if kv_layers.is_empty() {
        bail!("target model has no GQA KV layers for dStreamer training");
    }
    let n_embd = engine.cfg.n_embd;
    let n_kv_heads = engine.cfg.n_head_kv;
    let head_dim = engine.cfg.head_dim;
    let eps = engine.cfg.rms_eps;
    let n_ad = cfg.n_adapter_layers.max(1);
    let q_heads = cfg.adapter_q_heads.unwrap_or(n_kv_heads).max(n_kv_heads);
    let q_heads = (q_heads / n_kv_heads) * n_kv_heads;
    let q_dim = q_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let mlp_rank = cfg.adapter_mlp_rank.max(32);
    let n_mask = cfg.n_mask.max(2);
    let window_size = cfg.window_size.clamp(2, n_mask);
    let depth_map = default_depth_map_for_layers(n_ad, &kv_layers);
    let mask_id = (engine.cfg.vocab_size as i32) - 1;

    let mut rng = Rng64(cfg.seed.max(1));
    let mut layers: Vec<TrainAdapterLayer> = (0..n_ad)
        .map(|_| TrainAdapterLayer {
            q_proj: init_matrix(&mut rng, q_dim, n_embd, 0.02),
            k_proj: init_matrix(&mut rng, kv_dim, n_embd, 0.02),
            v_proj: init_matrix(&mut rng, kv_dim, n_embd, 0.02),
            o_proj: init_matrix(&mut rng, n_embd, q_dim, 0.02),
            q_norm: vec![1.0; head_dim],
            k_norm: vec![1.0; head_dim],
            input_norm: vec![1.0; n_embd],
            post_attn_norm: vec![1.0; n_embd],
            gate_up_proj: init_matrix(&mut rng, 2 * mlp_rank, n_embd, 0.02),
            down_proj: init_matrix(&mut rng, n_embd, mlp_rank, 0.02),
            opt_o: AdamWBuf::new(n_embd * q_dim),
            opt_down: AdamWBuf::new(n_embd * mlp_rank),
        })
        .collect();
    let adapter_norm = vec![1.0f32; n_embd];

    let mut gru = cfg.gru_hidden.map(|gh| TrainGruHead {
        gru_hidden: gh,
        w_ih: init_matrix(&mut rng, 3 * gh, 2 * n_embd, 0.02),
        w_hh: init_matrix(&mut rng, 3 * gh, gh, 0.02),
        b_ih: vec![0.0; 3 * gh],
        b_hh: vec![0.0; 3 * gh],
        to_logit: vec![0.0; n_embd * gh],
        opt_to_logit: AdamWBuf::new(n_embd * gh),
    });

    let mut windows: Vec<(Vec<f32>, Vec<Vec<f32>>)> = Vec::new();
    let mut d_tmp_tok = rad_core::weights::dev_alloc(n_mask * 4)?;
    let d_tmp_emb = rad_core::weights::dev_alloc(n_mask * n_embd * 4)?;

    for ex in examples {
        let text = format_train_example(ex);
        let enc = tokenizer.encode(text, false).map_err(|e| anyhow!("{e}"))?;
        let mut ids: Vec<i32> = enc.get_ids().iter().map(|&x| x as i32).collect();
        if ids.len() > cfg.max_seq_len {
            ids.truncate(cfg.max_seq_len);
        }
        if ids.len() <= window_size + 2 {
            continue;
        }
        let max_w = cfg.max_windows_per_example.max(1);
        let usable = ids.len() - window_size;
        let stride = (usable / max_w).max(1);
        let mut w_count = 0usize;
        let mut anchor = 1usize;
        while anchor + window_size <= ids.len() && w_count < max_w {
            let win_toks = &ids[anchor..anchor + window_size];
            let mut in_toks = vec![mask_id; n_mask];
            in_toks[0] = win_toks[0];
            let ib = unsafe { std::slice::from_raw_parts(in_toks.as_ptr() as *const u8, n_mask * 4) };
            rad_core::weights::dev_copy_from(&mut d_tmp_tok, ib, None)?;
            engine.embed_tokens_into_dev(d_tmp_tok.ptr as *const i32, d_tmp_emb.ptr as *mut f32, n_mask)?;
            let mut in_embs = vec![0.0f32; n_mask * n_embd];
            let eraw = unsafe { std::slice::from_raw_parts_mut(in_embs.as_mut_ptr() as *mut u8, in_embs.len() * 4) };
            rad_core::weights::dev_copy_to_host(&d_tmp_emb, eraw)?;

            let mut tgt_embs = Vec::with_capacity(window_size - 1);
            let tb = unsafe { std::slice::from_raw_parts(win_toks[1..].as_ptr() as *const u8, (window_size - 1) * 4) };
            rad_core::weights::dev_copy_from(&mut d_tmp_tok, tb, None)?;
            engine.embed_tokens_into_dev(d_tmp_tok.ptr as *const i32, d_tmp_emb.ptr as *mut f32, window_size - 1)?;
            let mut flat_t = vec![0.0f32; (window_size - 1) * n_embd];
            let traw = unsafe { std::slice::from_raw_parts_mut(flat_t.as_mut_ptr() as *mut u8, flat_t.len() * 4) };
            rad_core::weights::dev_copy_to_host(&d_tmp_emb, traw)?;
            for s in 0..(window_size - 1) {
                tgt_embs.push(flat_t[s * n_embd..(s + 1) * n_embd].to_vec());
            }
            windows.push((in_embs, tgt_embs));
            anchor += stride;
            w_count += 1;
        }
    }

    if windows.is_empty() {
        bail!("no valid training windows extracted from dataset");
    }

    let mut initial_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut step_num = 0usize;

    for epoch in 0..cfg.epochs.max(1) {
        let mut epoch_loss = 0.0f32;
        let mut n_slots_tot = 0usize;
        for (in_embs, tgt_embs) in &windows {
            step_num += 1;
            let mut h: Vec<Vec<f32>> = (0..n_mask)
                .map(|s| in_embs[s * n_embd..(s + 1) * n_embd].to_vec())
                .collect();
            let mut layer_acts: Vec<(Vec<Vec<f32>>, Vec<Vec<f32>>)> = Vec::with_capacity(n_ad);

            for l in &layers {
                let mut xn_list = Vec::with_capacity(n_mask);
                let mut q_list = Vec::with_capacity(n_mask);
                let mut k_list = Vec::with_capacity(n_mask);
                let mut v_list = Vec::with_capacity(n_mask);
                for s in 0..n_mask {
                    let xn = rmsnorm_vec(&h[s], &l.input_norm, eps);
                    q_list.push(matvec(&l.q_proj, &xn, q_dim, n_embd));
                    k_list.push(matvec(&l.k_proj, &xn, kv_dim, n_embd));
                    v_list.push(matvec(&l.v_proj, &xn, kv_dim, n_embd));
                    xn_list.push(xn);
                }
                let mut attn_outs = vec![vec![0.0f32; q_dim]; n_mask];
                let scale = 1.0 / (head_dim as f32).sqrt();
                let rep = q_heads / n_kv_heads;
                for s in 0..n_mask {
                    for qh in 0..q_heads {
                        let kh = qh / rep;
                        let mut scores = vec![0.0f32; n_mask];
                        let mut mx = f32::NEG_INFINITY;
                        for j in 0..n_mask {
                            let mut dot = 0.0f32;
                            for d in 0..head_dim {
                                dot += q_list[s][qh * head_dim + d] * k_list[j][kh * head_dim + d];
                            }
                            scores[j] = dot * scale;
                            if scores[j] > mx {
                                mx = scores[j];
                            }
                        }
                        let mut sum = 0.0f32;
                        for sc in &mut scores {
                            *sc = (*sc - mx).exp();
                            sum += *sc;
                        }
                        let inv = 1.0 / sum.max(1e-12);
                        for j in 0..n_mask {
                            let w = scores[j] * inv;
                            for d in 0..head_dim {
                                attn_outs[s][qh * head_dim + d] += w * v_list[j][kh * head_dim + d];
                            }
                        }
                    }
                    let o = matvec(&l.o_proj, &attn_outs[s], n_embd, q_dim);
                    for d in 0..n_embd {
                        h[s][d] += o[d];
                    }
                }
                let mut mlp_acts = Vec::with_capacity(n_mask);
                for s in 0..n_mask {
                    let xn = rmsnorm_vec(&h[s], &l.post_attn_norm, eps);
                    let gu = matvec(&l.gate_up_proj, &xn, 2 * mlp_rank, n_embd);
                    let mut act = vec![0.0f32; mlp_rank];
                    for r in 0..mlp_rank {
                        act[r] = silu(gu[r]) * gu[mlp_rank + r];
                    }
                    let dn = matvec(&l.down_proj, &act, n_embd, mlp_rank);
                    for d in 0..n_embd {
                        h[s][d] += dn[d];
                    }
                    mlp_acts.push(act);
                }
                layer_acts.push((attn_outs, mlp_acts));
            }

            let mut h_norm: Vec<Vec<f32>> = (0..n_mask)
                .map(|s| rmsnorm_vec(&h[s], &adapter_norm, eps))
                .collect();

            let n_sup = tgt_embs.len();
            let mut grad_h = vec![vec![0.0f32; n_embd]; n_mask];

            if let Some(ref mut ghead) = gru {
                let gh = ghead.gru_hidden;
                let mut g = vec![0.0f32; gh];
                let mut prev = h_norm[0].clone();
                let mut grad_to_logit = vec![0.0f32; n_embd * gh];
                for i in 0..n_sup {
                    let mut x = Vec::with_capacity(2 * n_embd);
                    x.extend_from_slice(&h_norm[1 + i]);
                    x.extend_from_slice(&prev);
                    let ih = matvec(&ghead.w_ih, &x, 3 * gh, 2 * n_embd);
                    let hh = matvec(&ghead.w_hh, &g, 3 * gh, gh);
                    let mut g_next = vec![0.0f32; gh];
                    for j in 0..gh {
                        let r = sigmoid(ih[j] + ghead.b_ih[j] + hh[j] + ghead.b_hh[j]);
                        let z = sigmoid(ih[gh + j] + ghead.b_ih[gh + j] + hh[gh + j] + ghead.b_hh[gh + j]);
                        let n = (ih[2 * gh + j] + ghead.b_ih[2 * gh + j] + r * (hh[2 * gh + j] + ghead.b_hh[2 * gh + j])).tanh();
                        g_next[j] = (1.0 - z) * n + z * g[j];
                    }
                    g = g_next;
                    let delta = matvec(&ghead.to_logit, &g, n_embd, gh);
                    let mut pred = vec![0.0f32; n_embd];
                    for d in 0..n_embd {
                        pred[d] = h_norm[1 + i][d] + delta[d];
                        let diff = pred[d] - tgt_embs[i][d];
                        epoch_loss += 0.5 * diff * diff / (n_embd as f32);
                        let gd = diff / ((n_embd * n_sup) as f32);
                        grad_h[1 + i][d] = gd;
                        for j in 0..gh {
                            grad_to_logit[d * gh + j] += gd * g[j];
                        }
                    }
                    prev = tgt_embs[i].clone();
                    n_slots_tot += 1;
                }
                ghead.opt_to_logit.step(&mut ghead.to_logit, &grad_to_logit, cfg.lr, cfg.weight_decay, step_num);
            } else {
                for i in 0..n_sup {
                    for d in 0..n_embd {
                        let diff = h_norm[1 + i][d] - tgt_embs[i][d];
                        epoch_loss += 0.5 * diff * diff / (n_embd as f32);
                        grad_h[1 + i][d] = diff / ((n_embd * n_sup) as f32);
                    }
                    n_slots_tot += 1;
                }
            }

            for li in (0..n_ad).rev() {
                let l = &mut layers[li];
                let (ref attn_outs, ref mlp_acts) = layer_acts[li];
                let mut g_down = vec![0.0f32; n_embd * mlp_rank];
                let mut g_o = vec![0.0f32; n_embd * q_dim];
                for s in 1..(1 + n_sup) {
                    for d in 0..n_embd {
                        let gd = grad_h[s][d];
                        for r in 0..mlp_rank {
                            g_down[d * mlp_rank + r] += gd * mlp_acts[s][r];
                        }
                        for q in 0..q_dim {
                            g_o[d * q_dim + q] += gd * attn_outs[s][q];
                        }
                    }
                }
                l.opt_down.step(&mut l.down_proj, &g_down, cfg.lr, cfg.weight_decay, step_num);
                l.opt_o.step(&mut l.o_proj, &g_o, cfg.lr, cfg.weight_decay, step_num);
            }
            let _ = &mut h_norm;
        }
        let avg_loss = epoch_loss / (n_slots_tot.max(1) as f32);
        if epoch == 0 {
            initial_loss = avg_loss;
        }
        final_loss = avg_loss;
    }

    std::fs::create_dir_all(out_dir)?;
    let mut owned_names: Vec<String> = Vec::new();
    let mut owned_shapes: Vec<Vec<usize>> = Vec::new();
    let mut owned_data: Vec<&[f32]> = Vec::new();
    for (i, l) in layers.iter().enumerate() {
        let p = format!("model.adapter_layers.{i}");
        owned_names.push(format!("{p}.q_proj.weight"));
        owned_shapes.push(vec![q_dim, n_embd]);
        owned_data.push(&l.q_proj);

        owned_names.push(format!("{p}.k_proj.weight"));
        owned_shapes.push(vec![kv_dim, n_embd]);
        owned_data.push(&l.k_proj);

        owned_names.push(format!("{p}.v_proj.weight"));
        owned_shapes.push(vec![kv_dim, n_embd]);
        owned_data.push(&l.v_proj);

        owned_names.push(format!("{p}.o_proj.weight"));
        owned_shapes.push(vec![n_embd, q_dim]);
        owned_data.push(&l.o_proj);

        owned_names.push(format!("{p}.q_norm.weight"));
        owned_shapes.push(vec![head_dim]);
        owned_data.push(&l.q_norm);

        owned_names.push(format!("{p}.k_norm.weight"));
        owned_shapes.push(vec![head_dim]);
        owned_data.push(&l.k_norm);

        owned_names.push(format!("{p}.input_layernorm.weight"));
        owned_shapes.push(vec![n_embd]);
        owned_data.push(&l.input_norm);

        owned_names.push(format!("{p}.post_attention_layernorm.weight"));
        owned_shapes.push(vec![n_embd]);
        owned_data.push(&l.post_attn_norm);

        owned_names.push(format!("{p}.gate_up_proj.weight"));
        owned_shapes.push(vec![2 * mlp_rank, n_embd]);
        owned_data.push(&l.gate_up_proj);

        owned_names.push(format!("{p}.down_proj.weight"));
        owned_shapes.push(vec![n_embd, mlp_rank]);
        owned_data.push(&l.down_proj);
    }
    owned_names.push("model.adapter_norm.weight".to_string());
    owned_shapes.push(vec![n_embd]);
    owned_data.push(&adapter_norm);

    let st_entries: Vec<(&str, &[usize], &[f32])> = owned_names
        .iter()
        .zip(owned_shapes.iter())
        .zip(owned_data.iter())
        .map(|((n, s), &d)| (n.as_str(), s.as_slice(), d))
        .collect();
    write_safetensors_bf16(&out_dir.join("adapter.safetensors"), &st_entries)?;

    if let Some(ref gh) = gru {
        let g = gh.gru_hidden;
        let s_ih = [3 * g, 2 * n_embd];
        let s_hh = [3 * g, g];
        let s_b = [3 * g];
        let s_tl = [n_embd, g];
        let head_entries: Vec<(&str, &[usize], &[f32])> = vec![
            ("cell.weight_ih", &s_ih, &gh.w_ih),
            ("cell.weight_hh", &s_hh, &gh.w_hh),
            ("cell.bias_ih", &s_b, &gh.b_ih),
            ("cell.bias_hh", &s_b, &gh.b_hh),
            ("to_logit.weight", &s_tl, &gh.to_logit),
        ];
        write_safetensors_f32(&out_dir.join("head.safetensors"), &head_entries)?;
    }

    let ds_cfg = DStreamerConfig {
        model: Some(engine.cfg.arch_name.clone()),
        n_adapter_layers: n_ad,
        adapter_q_heads: q_heads,
        adapter_mlp_rank: mlp_rank,
        adapter_depth_map: depth_map,
        window_size,
        n_mask,
        attn_window: cfg.attn_window,
        mask_id,
        gru_hidden: cfg.gru_hidden,
        feedback: cfg.feedback,
        step: Some(step_num as u64),
    };
    std::fs::write(out_dir.join("config.json"), serde_json::to_string_pretty(&ds_cfg)?)?;

    Ok(DStreamerTrainReport {
        examples: examples.len(),
        windows: windows.len(),
        n_adapter_layers: n_ad,
        window_size,
        gru_hidden: cfg.gru_hidden,
        initial_loss,
        final_loss,
        elapsed_secs: t0.elapsed().as_secs_f64(),
        out_dir: out_dir.to_string_lossy().into_owned(),
    })
}
