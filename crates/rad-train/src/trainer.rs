use anyhow::{anyhow, Result};
use rad_core::{InklingEngine, LoraWeights, Tokenizer};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;
use crate::dataset::{tokenize_examples, TrainExample};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainConfig {
    pub rank: usize,
    pub alpha: f32,
    pub lr: f32,
    pub min_lr: f32,
    pub weight_decay: f32,
    pub epochs: usize,
    pub warmup_steps: usize,
    pub grad_clip: f32,
    pub max_seq_len: usize,
    pub topk_active: usize,
    pub seed: u64,
    pub teacher_model: Option<String>,
    pub base_model_name: String,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            rank: 16,
            alpha: 32.0,
            lr: 2.5e-3,
            min_lr: 1.0e-4,
            weight_decay: 0.01,
            epochs: 12,
            warmup_steps: 2,
            grad_clip: 1.0,
            max_seq_len: 512,
            topk_active: 96,
            seed: 42,
            teacher_model: None,
            base_model_name: "inkling-2-mini".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainReport {
    pub examples: usize,
    pub total_tokens: usize,
    pub supervised_tokens: usize,
    pub active_vocab: usize,
    pub rank: usize,
    pub epochs: usize,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub initial_ppl: f32,
    pub final_ppl: f32,
    pub extract_tok_s: f64,
    pub train_tok_s: f64,
    pub total_secs: f64,
    pub loss_history: Vec<f32>,
}

struct SampleCache {
    h: Vec<f32>,
    z_active: Vec<f32>,
    tail_lse: Vec<f32>,
    targets_local: Vec<usize>,
    n_sup: usize,
}

struct AdamWState {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamWState {
    fn new(len: usize) -> Self {
        Self {
            m: vec![0.0f32; len],
            v: vec![0.0f32; len],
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
            let gi = g[i];
            let mi = b1 * self.m[i] + (1.0 - b1) * gi;
            let vi = b2 * self.v[i] + (1.0 - b2) * gi * gi;
            self.m[i] = mi;
            self.v[i] = vi;
            let denom = (vi * inv_bc2).sqrt() + eps;
            w[i] = w[i] * decay - step_sz * (mi / denom);
        }
    }
}

fn log_sum_exp(vals: &[f32]) -> f32 {
    let mut mx = f32::NEG_INFINITY;
    for &v in vals {
        if v > mx {
            mx = v;
        }
    }
    if !mx.is_finite() {
        return f32::NEG_INFINITY;
    }
    let mut sum = 0.0f64;
    for &v in vals {
        sum += ((v - mx) as f64).exp();
    }
    mx + (sum.ln() as f32)
}

pub fn train_lora_inkling(
    engine: &mut InklingEngine,
    tokenizer: &Tokenizer,
    examples: &[TrainExample],
    cfg: &TrainConfig,
    out_lora: &Path,
) -> Result<(LoraWeights, TrainReport)> {
    let t_total = Instant::now();
    let tok_examples = tokenize_examples(examples, tokenizer, cfg.max_seq_len)?;
    let e = engine.cfg.n_embd;
    let vu = engine.cfg.vocab_unpadded;
    let r = cfg.rank.max(4);
    let r = ((r + 3) / 4) * 4;
    let sc = cfg.alpha / (r as f32);

    let t_ext = Instant::now();
    let mut raw_h_rows: Vec<Vec<f32>> = Vec::new();
    let mut raw_z_rows: Vec<Vec<f32>> = Vec::new();
    let mut raw_targets: Vec<usize> = Vec::new();
    let mut active_set: HashSet<usize> = HashSet::new();
    let mut total_tokens = 0usize;

    for ex in &tok_examples {
        let n = ex.tokens.len();
        total_tokens += n;
        let (h_all, z_all) = engine.extract_hidden_and_logits(&ex.tokens)?;
        let start_p = ex.assistant_start.saturating_sub(1);
        for pos in start_p..(n - 1) {
            let tgt = ex.tokens[pos + 1] as usize;
            if tgt >= vu {
                continue;
            }
            active_set.insert(tgt);
            let z_row = &z_all[pos * vu..(pos + 1) * vu];
            let mut top: Vec<(f32, usize)> = Vec::with_capacity(cfg.topk_active + 1);
            let mut min_val = f32::NEG_INFINITY;
            for (vid, &zv) in z_row.iter().enumerate() {
                if top.len() < cfg.topk_active {
                    top.push((zv, vid));
                    if top.len() == cfg.topk_active {
                        top.sort_by(|a, b| b.0.total_cmp(&a.0));
                        min_val = top.last().unwrap().0;
                    }
                } else if zv > min_val {
                    top.pop();
                    top.push((zv, vid));
                    top.sort_by(|a, b| b.0.total_cmp(&a.0));
                    min_val = top.last().unwrap().0;
                }
            }
            for &(_, vid) in &top {
                active_set.insert(vid);
            }
            raw_h_rows.push(h_all[pos * e..(pos + 1) * e].to_vec());
            raw_z_rows.push(z_row.to_vec());
            raw_targets.push(tgt);
        }
    }
    let extract_secs = t_ext.elapsed().as_secs_f64();
    let extract_tok_s = total_tokens as f64 / extract_secs.max(1e-6);

    let n_sup = raw_targets.len();
    if n_sup == 0 {
        return Err(anyhow!("no supervised assistant tokens found in dataset"));
    }

    let mut active_vocab: Vec<usize> = active_set.into_iter().collect();
    active_vocab.sort_unstable();
    let va = active_vocab.len();
    let mut vid_to_local: HashMap<usize, usize> = HashMap::with_capacity(va);
    for (li, &vid) in active_vocab.iter().enumerate() {
        vid_to_local.insert(vid, li);
    }

    let mut h_flat = vec![0.0f32; n_sup * e];
    let mut z_active = vec![0.0f32; n_sup * va];
    let mut tail_lse = vec![f32::NEG_INFINITY; n_sup];
    let mut targets_local = vec![0usize; n_sup];
    let mut is_active = vec![false; vu];
    for &vid in &active_vocab {
        is_active[vid] = true;
    }

    for i in 0..n_sup {
        h_flat[i * e..(i + 1) * e].copy_from_slice(&raw_h_rows[i]);
        targets_local[i] = vid_to_local[&raw_targets[i]];
        let z_full = &raw_z_rows[i];
        let z_dst = &mut z_active[i * va..(i + 1) * va];
        for (li, &vid) in active_vocab.iter().enumerate() {
            z_dst[li] = z_full[vid];
        }
        let mut mx_tail = f32::NEG_INFINITY;
        for vid in 0..vu {
            if !is_active[vid] && z_full[vid] > mx_tail {
                mx_tail = z_full[vid];
            }
        }
        if mx_tail.is_finite() {
            let mut sum_tail = 0.0f64;
            for vid in 0..vu {
                if !is_active[vid] {
                    sum_tail += ((z_full[vid] - mx_tail) as f64).exp();
                }
            }
            tail_lse[i] = mx_tail + (sum_tail.ln() as f32);
        }
    }
    drop(raw_h_rows);
    drop(raw_z_rows);

    let cache = SampleCache {
        h: h_flat,
        z_active,
        tail_lse,
        targets_local,
        n_sup,
    };

    let mut w = LoraWeights::init_random(
        cfg.base_model_name.clone(),
        cfg.teacher_model.clone(),
        e,
        vu,
        r,
        cfg.alpha,
        cfg.seed,
    );
    let mut bo_active = vec![0.0f32; va * r];
    let mut opt_ah = AdamWState::new(w.a_h.len());
    let mut opt_bh = AdamWState::new(w.b_h.len());
    let mut opt_ao = AdamWState::new(w.a_o.len());
    let mut opt_bo = AdamWState::new(bo_active.len());

    let eval_base_loss = || -> f32 {
        let mut loss_sum = 0.0f64;
        for i in 0..cache.n_sup {
            let z_row = &cache.z_active[i * va..(i + 1) * va];
            let lse_a = log_sum_exp(z_row);
            let tl = cache.tail_lse[i];
            let lse = if tl.is_finite() {
                let m = lse_a.max(tl);
                m + (((lse_a - m) as f64).exp() + ((tl - m) as f64).exp()).ln() as f32
            } else {
                lse_a
            };
            loss_sum += (lse - z_row[cache.targets_local[i]]) as f64;
        }
        (loss_sum / cache.n_sup as f64) as f32
    };

    let initial_loss = eval_base_loss();
    let mut loss_history = vec![initial_loss];
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16).min(cache.n_sup.max(1));
    let total_steps = cfg.epochs.max(1);
    let t_train = Instant::now();

    for step in 1..=total_steps {
        let lr = if step <= cfg.warmup_steps && cfg.warmup_steps > 0 {
            cfg.lr * (step as f32 / cfg.warmup_steps as f32)
        } else {
            let prog = (step.saturating_sub(cfg.warmup_steps)) as f32
                / (total_steps.saturating_sub(cfg.warmup_steps).max(1) as f32);
            let cos_f = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
            cfg.min_lr + (cfg.lr - cfg.min_lr) * cos_f
        };

        let chunk = (cache.n_sup + n_threads - 1) / n_threads;
        let a_h_ref = &w.a_h;
        let b_h_ref = &w.b_h;
        let a_o_ref = &w.a_o;
        let bo_ref = &bo_active;
        let cache_ref = &cache;

        let partials: Vec<(f64, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for tid in 0..n_threads {
                let start = tid * chunk;
                let end = (start + chunk).min(cache_ref.n_sup);
                handles.push(s.spawn(move || {
                    let mut g_ah = vec![0.0f32; r * e];
                    let mut g_bh = vec![0.0f32; e * r];
                    let mut g_ao = vec![0.0f32; r * e];
                    let mut g_bo = vec![0.0f32; va * r];
                    let mut loss_acc = 0.0f64;
                    if start >= end {
                        return (loss_acc, g_ah, g_bh, g_ao, g_bo);
                    }
                    let inv_n = 1.0f32 / (cache_ref.n_sup as f32);
                    let mut u = vec![0.0f32; r];
                    let mut sig_u = vec![0.0f32; r];
                    let mut a_act = vec![0.0f32; r];
                    let mut h_adj = vec![0.0f32; e];
                    let mut p = vec![0.0f32; r];
                    let mut logits = vec![0.0f32; va];
                    let mut dp = vec![0.0f32; r];
                    let mut dh_adj = vec![0.0f32; e];
                    let mut da = vec![0.0f32; r];

                    for i in start..end {
                        let h_i = &cache_ref.h[i * e..(i + 1) * e];
                        for k in 0..r {
                            let row = &a_h_ref[k * e..(k + 1) * e];
                            let mut dot = 0.0f32;
                            for j in 0..e {
                                dot += row[j] * h_i[j];
                            }
                            u[k] = dot;
                            let sg = 1.0f32 / (1.0 + (-dot).exp());
                            sig_u[k] = sg;
                            a_act[k] = dot * sg;
                        }
                        for j in 0..e {
                            let row = &b_h_ref[j * r..(j + 1) * r];
                            let mut dot = 0.0f32;
                            for k in 0..r {
                                dot += row[k] * a_act[k];
                            }
                            h_adj[j] = h_i[j] + sc * dot;
                        }
                        for k in 0..r {
                            let row = &a_o_ref[k * e..(k + 1) * e];
                            let mut dot = 0.0f32;
                            for j in 0..e {
                                dot += row[j] * h_adj[j];
                            }
                            p[k] = dot;
                        }
                        let z_base = &cache_ref.z_active[i * va..(i + 1) * va];
                        let mut mx = cache_ref.tail_lse[i];
                        for v_i in 0..va {
                            let row = &bo_ref[v_i * r..(v_i + 1) * r];
                            let mut dot = 0.0f32;
                            for k in 0..r {
                                dot += row[k] * p[k];
                            }
                            let lv = z_base[v_i] + sc * dot;
                            logits[v_i] = lv;
                            if lv > mx {
                                mx = lv;
                            }
                        }
                        let mut sum_exp = if cache_ref.tail_lse[i].is_finite() {
                            ((cache_ref.tail_lse[i] - mx) as f64).exp()
                        } else {
                            0.0f64
                        };
                        for v_i in 0..va {
                            let ex = ((logits[v_i] - mx) as f64).exp();
                            logits[v_i] = ex as f32;
                            sum_exp += ex;
                        }
                        let inv_sum = (1.0 / sum_exp) as f32;
                        let tgt = cache_ref.targets_local[i];
                        let p_tgt = (logits[tgt] * inv_sum).max(1e-20);
                        loss_acc += -(p_tgt.ln() as f64);

                        dp.fill(0.0);
                        for v_i in 0..va {
                            let prob = logits[v_i] * inv_sum;
                            let dz = if v_i == tgt { (prob - 1.0) * inv_n } else { prob * inv_n };
                            let sdz = sc * dz;
                            if sdz.abs() < 1e-12 {
                                continue;
                            }
                            let bo_row = &bo_ref[v_i * r..(v_i + 1) * r];
                            let gbo_row = &mut g_bo[v_i * r..(v_i + 1) * r];
                            for k in 0..r {
                                gbo_row[k] += sdz * p[k];
                                dp[k] += sdz * bo_row[k];
                            }
                        }
                        dh_adj.fill(0.0);
                        for k in 0..r {
                            let dpk = dp[k];
                            let ao_row = &a_o_ref[k * e..(k + 1) * e];
                            let gao_row = &mut g_ao[k * e..(k + 1) * e];
                            for j in 0..e {
                                gao_row[j] += dpk * h_adj[j];
                                dh_adj[j] += dpk * ao_row[j];
                            }
                        }
                        da.fill(0.0);
                        for j in 0..e {
                            let sd = sc * dh_adj[j];
                            let bh_row = &b_h_ref[j * r..(j + 1) * r];
                            let gbh_row = &mut g_bh[j * r..(j + 1) * r];
                            for k in 0..r {
                                gbh_row[k] += sd * a_act[k];
                                da[k] += sd * bh_row[k];
                            }
                        }
                        for k in 0..r {
                            let sg = sig_u[k];
                            let silu_grad = sg * (1.0 + u[k] * (1.0 - sg));
                            let duk = da[k] * silu_grad;
                            let gah_row = &mut g_ah[k * e..(k + 1) * e];
                            for j in 0..e {
                                gah_row[j] += duk * h_i[j];
                            }
                        }
                    }
                    (loss_acc, g_ah, g_bh, g_ao, g_bo)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut g_ah = vec![0.0f32; r * e];
        let mut g_bh = vec![0.0f32; e * r];
        let mut g_ao = vec![0.0f32; r * e];
        let mut g_bo = vec![0.0f32; va * r];
        let mut step_loss = 0.0f64;
        for (l, pah, pbh, pao, pbo) in partials {
            step_loss += l;
            for i in 0..g_ah.len() { g_ah[i] += pah[i]; }
            for i in 0..g_bh.len() { g_bh[i] += pbh[i]; }
            for i in 0..g_ao.len() { g_ao[i] += pao[i]; }
            for i in 0..g_bo.len() { g_bo[i] += pbo[i]; }
        }
        let loss_f = (step_loss / cache.n_sup as f64) as f32;
        loss_history.push(loss_f);

        let mut norm_sq = 0.0f64;
        for sl in [&g_ah, &g_bh, &g_ao, &g_bo] {
            for &x in sl {
                norm_sq += (x as f64) * (x as f64);
            }
        }
        let gnorm = norm_sq.sqrt() as f32;
        if cfg.grad_clip > 0.0 && gnorm > cfg.grad_clip {
            let clip_s = cfg.grad_clip / (gnorm + 1e-6);
            for sl in [&mut g_ah, &mut g_bh, &mut g_ao, &mut g_bo] {
                for x in sl.iter_mut() {
                    *x *= clip_s;
                }
            }
        }
        opt_ah.step(&mut w.a_h, &g_ah, lr, cfg.weight_decay, step);
        opt_bh.step(&mut w.b_h, &g_bh, lr, cfg.weight_decay, step);
        opt_ao.step(&mut w.a_o, &g_ao, lr, cfg.weight_decay, step);
        opt_bo.step(&mut bo_active, &g_bo, lr, cfg.weight_decay, step);
        eprintln!(
            "[train] epoch {step:2}/{total_steps} loss={loss_f:.4} ppl={:.2} gnorm={gnorm:.3} lr={lr:.5}",
            loss_f.min(20.0).exp()
        );
    }

    let train_secs = t_train.elapsed().as_secs_f64();
    let train_tok_s = (cache.n_sup * total_steps) as f64 / train_secs.max(1e-6);

    w.b_o.fill(0.0);
    for (li, &vid) in active_vocab.iter().enumerate() {
        w.b_o[vid * r..(vid + 1) * r].copy_from_slice(&bo_active[li * r..(li + 1) * r]);
    }
    let final_loss = *loss_history.last().unwrap_or(&initial_loss);
    w.meta.train_steps = total_steps;
    w.meta.initial_loss = initial_loss;
    w.meta.final_loss = final_loss;
    w.save(out_lora)?;

    let report = TrainReport {
        examples: tok_examples.len(),
        total_tokens,
        supervised_tokens: cache.n_sup,
        active_vocab: va,
        rank: r,
        epochs: total_steps,
        initial_loss,
        final_loss,
        initial_ppl: initial_loss.min(20.0).exp(),
        final_ppl: final_loss.min(20.0).exp(),
        extract_tok_s,
        train_tok_s,
        total_secs: t_total.elapsed().as_secs_f64(),
        loss_history,
    };
    Ok((w, report))
}
