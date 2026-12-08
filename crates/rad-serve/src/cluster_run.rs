use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;
use anyhow::{anyhow, Result};
use rad_cluster::{
    allreduce_group, build_hat_tp_plan, ClusterRpcHandler, ClusterRuntime, NodeShard,
    ParallelMode, PeerChannel, PpForwardResp, ReduceCodec, ShardLoadReq, ShardLoadResp,
    TpForwardReq, WorkerLink,
};
use rad_core::weights::WeightSource;
use rad_core::{LlmConfig, StandardLlm, StandardShardSpec, Tokenizer};
use crate::std_worker::format_prompt_for_arch;
use crate::types::ChatMessage;
use crate::CliOpts;

#[derive(Debug, Clone, PartialEq, Eq)]
struct ShardCacheKey {
    resolved_path: PathBuf,
    max_ctx: usize,
    prefer_q4: bool,
    mode: ParallelMode,
    rank: usize,
    world_size: usize,
    layer_start: usize,
    layer_end: usize,
    q_head_start: usize,
    q_head_count: usize,
    kv_head_start: usize,
    kv_head_count: usize,
    ff_col_start: usize,
    ff_col_count: usize,
    conv_start: usize,
    conv_count: usize,
}

struct LoadedWorkerShard {
    key: ShardCacheKey,
    llm: StandardLlm,
    snaps: std::collections::HashMap<u64, rad_core::StdPrefixSnap>,
}

pub(crate) struct GpuClusterWorker {
    default_model: Option<String>,
    state: Mutex<Option<LoadedWorkerShard>>,
}

impl GpuClusterWorker {
    pub(crate) fn new(default_model: Option<String>) -> Self {
        Self {
            default_model,
            state: Mutex::new(None),
        }
    }

    fn resolve_model_path(&self, req: &ShardLoadReq) -> Option<PathBuf> {
        let p = PathBuf::from(&req.model_path);
        if p.exists() {
            return Some(p);
        }
        if let Some(ref dm) = self.default_model {
            let dp = PathBuf::from(dm);
            if dp.exists() {
                return Some(dp);
            }
        }
        let mut roots: Vec<PathBuf> = Vec::new();
        if let Ok(home) = std::env::var("HOME") {
            roots.push(PathBuf::from(&home).join("models"));
        }
        roots.push(PathBuf::from("/mnt/data4tb/models"));
        roots.push(PathBuf::from("./models"));
        for root in roots {
            if let Some(found) = find_by_basename(&root, &req.model_basename, 3) {
                return Some(found);
            }
        }
        None
    }
}

fn find_by_basename(dir: &Path, target: &str, depth: usize) -> Option<PathBuf> {
    if !dir.is_dir() || target.is_empty() {
        return None;
    }
    let rd = std::fs::read_dir(dir).ok()?;
    for ent in rd.flatten() {
        let p = ent.path();
        if p.file_name().and_then(|s| s.to_str()) == Some(target) {
            return Some(p);
        }
        if depth > 0 && p.is_dir() {
            if let Some(f) = find_by_basename(&p, target, depth - 1) {
                return Some(f);
            }
        }
    }
    None
}

impl ClusterRpcHandler for GpuClusterWorker {
    fn on_load_shard(&self, req: &ShardLoadReq) -> Result<ShardLoadResp> {
        let t0 = Instant::now();
        let resolved = self
            .resolve_model_path(req)
            .ok_or_else(|| anyhow!("cannot find model '{}' (basename '{}') on worker", req.model_path, req.model_basename))?;
        let key = ShardCacheKey {
            resolved_path: resolved.clone(),
            max_ctx: req.max_ctx,
            prefer_q4: req.prefer_q4,
            mode: req.mode,
            rank: req.rank,
            world_size: req.world_size,
            layer_start: req.layer_start,
            layer_end: req.layer_end,
            q_head_start: req.q_head_start,
            q_head_count: req.q_head_count,
            kv_head_start: req.kv_head_start,
            kv_head_count: req.kv_head_count,
            ff_col_start: req.ff_col_start,
            ff_col_count: req.ff_col_count,
            conv_start: req.conv_start,
            conv_count: req.conv_count,
        };
        {
            let mut g = self.state.lock().unwrap();
            if let Some(ref mut cached) = *g {
                if cached.key == key {
                    cached.llm.reset();
                    cached.snaps.clear();
                    let resp = ShardLoadResp {
                        ok: true,
                        error: None,
                        resolved_path: resolved.to_string_lossy().into_owned(),
                        n_layer: cached.llm.cfg.n_layer,
                        n_embd: cached.llm.cfg.n_embd,
                        n_head: cached.llm.cfg.n_head,
                        n_head_kv: cached.llm.cfg.n_head_kv,
                        vocab_size: cached.llm.cfg.vocab_size,
                        load_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    };
                    return Ok(resp);
                }
            }
            *g = None;
        }
        let spec = StandardShardSpec {
            rank: req.rank,
            world_size: req.world_size,
            is_tp: req.mode == ParallelMode::HatTp,
            layer_start: req.layer_start,
            layer_end: req.layer_end,
            q_head_start: req.q_head_start,
            q_head_count: req.q_head_count,
            kv_head_start: req.kv_head_start,
            kv_head_count: req.kv_head_count,
            ff_col_start: req.ff_col_start,
            ff_col_count: req.ff_col_count,
            conv_start: req.conv_start,
            conv_count: req.conv_count,
        };
        let llm = StandardLlm::load_sharded(&resolved, req.max_ctx, req.prefer_q4, &spec)?;
        let resp = ShardLoadResp {
            ok: true,
            error: None,
            resolved_path: resolved.to_string_lossy().into_owned(),
            n_layer: llm.cfg.n_layer,
            n_embd: llm.cfg.n_embd,
            n_head: llm.cfg.n_head,
            n_head_kv: llm.cfg.n_head_kv,
            vocab_size: llm.cfg.vocab_size,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
        eprintln!(
            "rad cluster worker loaded rank {}/{} ({:?}, layers={}..{}, kv_h={}..{}, ff={}..{}, conv={}..{}) in {:.1}ms from {}",
            req.rank,
            req.world_size,
            req.mode,
            req.layer_start,
            req.layer_end,
            req.kv_head_start,
            req.kv_head_start + req.kv_head_count,
            req.ff_col_start,
            req.ff_col_start + req.ff_col_count,
            req.conv_start,
            req.conv_start + req.conv_count,
            resp.load_ms,
            resp.resolved_path
        );
        *self.state.lock().unwrap() = Some(LoadedWorkerShard { key, llm, snaps: std::collections::HashMap::new() });
        Ok(resp)
    }

    fn on_reset(&self) -> Result<()> {
        let mut g = self.state.lock().unwrap();
        if let Some(ref mut cached) = *g {
            cached.llm.reset();
            cached.snaps.clear();
        }
        Ok(())
    }

    fn on_tp_cmd(&self, payload: &[u8], link: &mut WorkerLink) -> Result<()> {
        let mut g = self.state.lock().unwrap();
        let shard = g.as_mut().ok_or_else(|| anyhow!("worker has no model loaded"))?;
        crate::tp_serve::exec_worker_tp_cmd(&mut shard.llm, &mut shard.snaps, payload, link)
    }

    fn on_tp_forward(&self, req: &TpForwardReq, link: &mut WorkerLink) -> Result<f64> {
        let t0 = Instant::now();
        let mut g = self.state.lock().unwrap();
        let llm = &mut g.as_mut().ok_or_else(|| anyhow!("worker has no model loaded"))?.llm;
        let codec = req.codec;
        let _ = llm.forward_tp_tokens(&req.tokens, req.pos0, &mut |buf, tag| {
            link.allreduce_sum(buf, tag, codec)
        })?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    fn on_pp_forward(
        &self,
        pos0: usize,
        n_tok: usize,
        hidden_in: &[f32],
        _codec: ReduceCodec,
        hidden_out: &mut Vec<f32>,
    ) -> Result<PpForwardResp> {
        let t0 = Instant::now();
        let mut g = self.state.lock().unwrap();
        let llm = &mut g.as_mut().ok_or_else(|| anyhow!("worker has no model loaded"))?.llm;
        let tok_opt = llm.forward_pp_stage(hidden_in, pos0, n_tok, hidden_out)?;
        Ok(PpForwardResp {
            is_final: tok_opt.is_some(),
            next_token: tok_opt.unwrap_or(-1),
            compute_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

fn shard_to_spec(sh: &NodeShard, world_size: usize, mode: ParallelMode) -> StandardShardSpec {
    StandardShardSpec {
        rank: sh.rank,
        world_size,
        is_tp: mode == ParallelMode::HatTp,
        layer_start: sh.layer_start,
        layer_end: sh.layer_end,
        q_head_start: sh.q_head_start,
        q_head_count: sh.q_head_count,
        kv_head_start: sh.kv_head_start,
        kv_head_count: sh.kv_head_count,
        ff_col_start: sh.ff_col_start,
        ff_col_count: sh.ff_col_count,
        conv_start: sh.conv_start,
        conv_count: sh.conv_count,
    }
}

pub(crate) fn run_cluster_e2e(opts: &CliOpts, rt: &ClusterRuntime, tok_path: &str) -> Result<()> {
    let prompt_text = opts
        .cluster_prompt
        .clone()
        .unwrap_or_else(|| "Explain the difference between TCP and UDP in three concise bullet points.".to_string());
    let tokenizer = Tokenizer::from_file(tok_path).map_err(|e| anyhow!("tokenizer ({tok_path}): {e}"))?;
    let model_path = Path::new(&opts.model);
    let src = WeightSource::open(model_path)?;
    let cfg = LlmConfig::detect(&src)?;
    let model_bytes = std::fs::metadata(model_path).map(|m| m.len()).unwrap_or(2_000_000_000);
    let has_hadamard_or_gdn = src.has_tensor("blk.0.ssm_conv1d.weight")
        || src.has_tensor("blk.1.ssm_conv1d.weight")
        || cfg.arch_name.contains("qwen35")
        || cfg.arch_name.contains("qwen4")
        || cfg.n_expert > 0
        || cfg.hc_mult > 1;
    drop(src);

    let discovered = if opts.cluster_join.trim().is_empty() {
        rt.wait_for_discovery(2500)
    } else {
        rt.snapshot_peers()
    };
    let (mut peers, mut channels) = rt.connect_all_peers();
    if peers.is_empty() && !discovered.is_empty() {
        anyhow::bail!("discovered {} peer(s) but none were reachable over TCP", discovered.len());
    }
    if channels.is_empty() {
        anyhow::bail!("no cluster peers connected (start `rad cluster serve` on another device or pass --cluster-join HOST:PORT)");
    }

    let use_rdma = channels.len() == 1 && channels[0].has_rdma();
    let probe_us = if use_rdma {
        channels[0]
            .bench_rdma_allreduce(cfg.n_embd, 16, ReduceCodec::F16)
            .map(|(us, _)| us)
            .unwrap_or(50.0)
    } else {
        let mut probe_vec = vec![0.5f32; cfg.n_embd];
        let t_probe = Instant::now();
        for i in 0..8u32 {
            for ch in channels.iter_mut() {
                let _ = ch.allreduce_sum(&mut probe_vec, i, ReduceCodec::F16)?;
            }
        }
        (t_probe.elapsed().as_secs_f64() * 1e6) / 8.0
    };
    let meas_gbps = ((cfg.n_embd as f64 * 2.0 * 2.0 * 8.0) / (probe_us.max(1.0) * 1e-6)) / 1e9;
    for p in &mut peers {
        p.link_gbps = meas_gbps.max(0.5);
    }

    let mut plan = build_hat_tp_plan(
        &rt.local,
        &peers,
        cfg.n_head,
        cfg.n_head_kv,
        cfg.n_ff,
        cfg.n_layer,
        cfg.n_embd,
        model_bytes,
    );
    let mode = match opts.cluster_mode.to_ascii_lowercase().as_str() {
        "tp" | "hat-tp" | "hat_tp" => ParallelMode::HatTp,
        "pp" | "pipeline" | "hat-pp" | "hat_pp" => ParallelMode::Pipeline,
        _ => {
            if has_hadamard_or_gdn {
                ParallelMode::Pipeline
            } else if use_rdma && probe_us < 60.0 {
                ParallelMode::HatTp
            } else {
                plan.mode
            }
        }
    };
    plan.mode = mode;

    let codec = match opts.cluster_codec.to_ascii_lowercase().as_str() {
        "f32" | "fp32" => ReduceCodec::F32,
        "f16" | "fp16" => ReduceCodec::F16,
        "q8" | "q8-delta" => ReduceCodec::Q8Block32,
        _ => {
            if use_rdma {
                ReduceCodec::F32
            } else if mode == ParallelMode::Pipeline {
                ReduceCodec::F16
            } else {
                ReduceCodec::from_name(&plan.codec)
            }
        }
    };

    eprintln!(
        "rad cluster plan: mode={:?} transport={} codec={} world_size={} total_bw={:.1} GB/s avg_rtt={:.1}us probe_ar_f16={:.1}us",
        mode,
        if use_rdma { "RDMA" } else { "TCP" },
        codec.name(),
        plan.world_size,
        plan.total_bw_gbps,
        plan.avg_rtt_us,
        probe_us
    );
    for sh in &plan.shards {
        eprintln!(
            "  rank {}: host={} bw={:.1}GB/s frac={:.1}% layers={}..{} kv_h={}..{} ff={}..{} conv={}..{}",
            sh.rank,
            sh.hostname,
            sh.mem_bw_gbps,
            sh.weight_fraction * 100.0,
            sh.layer_start,
            sh.layer_end,
            sh.kv_head_start,
            sh.kv_head_start + sh.kv_head_count,
            sh.ff_col_start,
            sh.ff_col_start + sh.ff_col_count,
            sh.conv_start,
            sh.conv_start + sh.conv_count,
        );
    }

    let basename = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();

    let mut ordered_channels: Vec<(usize, PeerChannel)> = Vec::with_capacity(channels.len());
    for ch in channels {
        let rank = plan
            .shards
            .iter()
            .find(|s| s.node_id == ch.cap.node_id)
            .map(|s| s.rank)
            .ok_or_else(|| anyhow!("peer {} missing from plan", ch.cap.node_id))?;
        ordered_channels.push((rank, ch));
    }
    ordered_channels.sort_by_key(|(r, _)| *r);
    let mut worker_channels: Vec<PeerChannel> = ordered_channels.into_iter().map(|(_, c)| c).collect();

    let t_load = Instant::now();
    let local_spec = shard_to_spec(&plan.shards[0], plan.world_size, mode);
    let mut local_llm: Option<StandardLlm> = None;
    let load_reqs: Vec<ShardLoadReq> = plan.shards[1..]
        .iter()
        .map(|sh| ShardLoadReq {
            model_path: opts.model.clone(),
            model_basename: basename.clone(),
            max_ctx: opts.ctx,
            prefer_q4: opts.prefer_q4,
            mode,
            rank: sh.rank,
            world_size: plan.world_size,
            layer_start: sh.layer_start,
            layer_end: sh.layer_end,
            q_head_start: sh.q_head_start,
            q_head_count: sh.q_head_count,
            kv_head_start: sh.kv_head_start,
            kv_head_count: sh.kv_head_count,
            ff_col_start: sh.ff_col_start,
            ff_col_count: sh.ff_col_count,
            conv_start: sh.conv_start,
            conv_count: sh.conv_count,
            codec,
        })
        .collect();

    std::thread::scope(|s| -> Result<()> {
        let mut r_handles = Vec::with_capacity(worker_channels.len());
        for (ch, req) in worker_channels.iter_mut().zip(load_reqs.iter()) {
            r_handles.push(s.spawn(move || ch.load_shard(req)));
        }
        local_llm = Some(StandardLlm::load_sharded(model_path, opts.ctx, opts.prefer_q4, &local_spec)?);
        for (idx, h) in r_handles.into_iter().enumerate() {
            let resp = h.join().map_err(|_| anyhow!("remote load thread panicked"))??;
            eprintln!("  rank {} loaded in {:.1}ms ({})", idx + 1, resp.load_ms, resp.resolved_path);
        }
        Ok(())
    })?;
    let mut engine = local_llm.unwrap();
    eprintln!("rad cluster all {} node(s) loaded in {:.2}s", plan.world_size, t_load.elapsed().as_secs_f64());

    let formatted = format_prompt_for_arch(
        cfg.arch,
        &[ChatMessage {
            role: "user".into(),
            content: serde_json::Value::String(prompt_text),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        }],
        opts.thinking,
    );
    let ids: Vec<i32> = tokenizer
        .encode(formatted, false)
        .map_err(|e| anyhow!("{e}"))?
        .get_ids()
        .iter()
        .map(|&x| x as i32)
        .collect();

    engine.reset();
    for ch in &mut worker_channels {
        ch.reset_state()?;
    }

    let mut total_comm_s = 0.0f64;
    let mut total_comm_calls = 0usize;
    let mut total_wire_bytes = 0usize;
    let mut pp_buf_a: Vec<f32> = Vec::new();
    let mut pp_buf_b: Vec<f32> = Vec::new();

    let run_step = |engine: &mut StandardLlm,
                    chans: &mut [PeerChannel],
                    toks: &[i32],
                    pos0: usize,
                    comm_s: &mut f64,
                    comm_calls: &mut usize,
                    wire_bytes: &mut usize,
                    buf_a: &mut Vec<f32>,
                    buf_b: &mut Vec<f32>|
     -> Result<i32> {
        if mode == ParallelMode::HatTp {
            let req = TpForwardReq {
                pos0,
                tokens: toks.to_vec(),
                codec,
            };
            for ch in chans.iter_mut() {
                ch.start_tp_forward(&req)?;
            }
            let tok = engine
                .forward_tp_tokens(toks, pos0, &mut |buf, tag| {
                    let tc = Instant::now();
                    let wb = allreduce_group(chans, buf, tag, codec)?;
                    *comm_s += tc.elapsed().as_secs_f64();
                    *comm_calls += 1;
                    *wire_bytes += wb;
                    Ok(())
                })?
                .ok_or_else(|| anyhow!("rank 0 missing lm_head in HAT-TP"))?;
            for ch in chans.iter_mut() {
                let _ = ch.finish_tp_forward()?;
            }
            Ok(tok)
        } else {
            engine.forward_pp_entry(toks, pos0, buf_a)?;
            let mut cur_tok = -1i32;
            let n_tok = toks.len();
            let tc = Instant::now();
            for (si, ch) in chans.iter_mut().enumerate() {
                let (src, dst) = if si % 2 == 0 {
                    (buf_a.as_slice(), &mut *buf_b)
                } else {
                    (buf_b.as_slice(), &mut *buf_a)
                };
                let resp = ch.pp_forward(pos0, n_tok, src, codec, dst)?;
                *comm_calls += 1;
                *wire_bytes += src.len() * match codec {
                    ReduceCodec::F32 => 4,
                    ReduceCodec::F16 => 2,
                    ReduceCodec::Q8Block32 => 1,
                };
                if resp.is_final {
                    cur_tok = resp.next_token;
                }
            }
            *comm_s += tc.elapsed().as_secs_f64();
            Ok(cur_tok)
        }
    };

    let t_pp = Instant::now();
    let mut cur_tok = if mode == ParallelMode::Pipeline && worker_channels.len() == 1 && ids.len() >= 128 {
        let mb = (ids.len() / 4).clamp(64, 256);
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut off = 0usize;
        while off < ids.len() {
            let end = (off + mb).min(ids.len());
            ranges.push((off, end));
            off = end;
        }
        let mut hidden_cur: Vec<f32> = Vec::new();
        let mut hidden_next: Vec<f32> = Vec::new();
        let mut scratch_out: Vec<f32> = Vec::new();
        let (s0, e0) = ranges[0];
        engine.forward_pp_entry(&ids[s0..e0], s0, &mut hidden_cur)?;
        let mut last_tok = -1i32;
        let wch = &mut worker_channels[0];
        for idx in 0..ranges.len() {
            let (ps, pe) = ranges[idx];
            let n_tok = pe - ps;
            let has_next = idx + 1 < ranges.len();
            let tc = Instant::now();
            if has_next {
                let (ns, ne) = ranges[idx + 1];
                let h_send = &hidden_cur;
                let resp = std::thread::scope(|sc| -> Result<PpForwardResp> {
                    let h = sc.spawn(|| wch.pp_forward(ps, n_tok, h_send, codec, &mut scratch_out));
                    engine.forward_pp_entry(&ids[ns..ne], ns, &mut hidden_next)?;
                    h.join().map_err(|_| anyhow!("pp microbatch thread panicked"))?
                })?;
                if resp.is_final {
                    last_tok = resp.next_token;
                }
                std::mem::swap(&mut hidden_cur, &mut hidden_next);
            } else {
                let resp = wch.pp_forward(ps, n_tok, &hidden_cur, codec, &mut scratch_out)?;
                if resp.is_final {
                    last_tok = resp.next_token;
                }
            }
            total_comm_s += tc.elapsed().as_secs_f64();
            total_comm_calls += 1;
            total_wire_bytes += rad_cluster::comm::codec_wire_len(codec, n_tok * cfg.n_embd);
        }
        last_tok
    } else {
        run_step(
            &mut engine,
            &mut worker_channels,
            &ids,
            0,
            &mut total_comm_s,
            &mut total_comm_calls,
            &mut total_wire_bytes,
            &mut pp_buf_a,
            &mut pp_buf_b,
        )?
    };
    let pp_ms = t_pp.elapsed().as_secs_f64() * 1000.0;

    let dec_comm_s0 = total_comm_s;
    let dec_comm_calls0 = total_comm_calls;
    let dec_wire0 = total_wire_bytes;
    let t_dec = Instant::now();
    let mut emitted: Vec<u32> = Vec::new();
    let mut prev_len = 0usize;
    let mut pos = ids.len();
    while emitted.len() < opts.max_tokens {
        if engine.is_eos(cur_tok) {
            break;
        }
        emitted.push(cur_tok as u32);
        let txt = tokenizer.decode(&emitted, true).unwrap_or_default();
        if txt.len() > prev_len && txt.is_char_boundary(prev_len) {
            print!("{}", &txt[prev_len..]);
            let _ = std::io::Write::flush(&mut std::io::stdout());
            prev_len = txt.len();
        } else if !txt.is_char_boundary(prev_len) {
            prev_len = txt.len();
        }
        if emitted.len() >= opts.max_tokens {
            break;
        }
        cur_tok = run_step(
            &mut engine,
            &mut worker_channels,
            &[cur_tok],
            pos,
            &mut total_comm_s,
            &mut total_comm_calls,
            &mut total_wire_bytes,
            &mut pp_buf_a,
            &mut pp_buf_b,
        )?;
        pos += 1;
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let dec_comm_ms = (total_comm_s - dec_comm_s0) * 1000.0;
    let dec_calls = total_comm_calls - dec_comm_calls0;
    let dec_wire = total_wire_bytes - dec_wire0;
    let n_gen = emitted.len().max(1);
    println!();
    eprintln!(
        "cluster-stats ({:?}, {}, W={}): prompt={} tok ({:.1}ms TTFT, {:.1} tok/s) | gen={} tok ({:.2}s, {:.1} tok/s) | comm={:.2}ms/tok ({:.1}us/call, {:.1}KB/tok)",
        mode,
        codec.name(),
        plan.world_size,
        ids.len(),
        pp_ms,
        ids.len() as f64 / (pp_ms / 1000.0).max(1e-6),
        emitted.len(),
        dec_s,
        emitted.len() as f64 / dec_s.max(1e-6),
        dec_comm_ms / n_gen as f64,
        if dec_calls > 0 { (dec_comm_ms * 1000.0) / dec_calls as f64 } else { 0.0 },
        (dec_wire as f64 / 1024.0) / n_gen as f64,
    );
    Ok(())
}
