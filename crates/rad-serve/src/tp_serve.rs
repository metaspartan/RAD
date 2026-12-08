use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use anyhow::{anyhow, Result};
use rad_cluster::{
    allreduce_group, build_hat_tp_plan, ClusterRuntime, NodeShard, ParallelMode, PeerChannel,
    ReduceCodec, ShardLoadReq, WorkerLink,
};
use rad_core::weights::WeightSource;
use rad_core::{LlmConfig, StandardLlm, StandardShardSpec, StdPrefixSnap};
use serde::{Deserialize, Serialize};

pub(crate) fn tp_snap_key(tokens: &[i32], kv_in_place: bool) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h ^= (tokens.len() as u64).wrapping_mul(0x9e3779b97f4a7c15);
    h ^= if kv_in_place { 0x55aaff0055aaff00 } else { 0 };
    h.wrapping_mul(0x100000001b3)
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct TpCmdWire {
    pub(crate) codec: u8,
    pub(crate) cmd: TpCmd,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum TpCmd {
    Reset,
    ResetSeq { seq: usize },
    EnableMulti { max_seqs: usize },
    Prefill { tokens: Vec<i32> },
    PrefillSeq { seq: usize, tokens: Vec<i32> },
    PrefillChunk { seq: usize, tokens: Vec<i32>, pos0: usize, is_last: bool },
    PrefillFromPos { tokens: Vec<i32>, start_pos: usize, cp_pos: Option<usize>, turn_cp: Option<usize> },
    PrefillMulti { seqs: Vec<usize>, prompts: Vec<Vec<i32>> },
    Step { tok: i32 },
    StepSeq { seq: usize, tok: i32 },
    StepMulti { seqs: Vec<usize>, toks: Vec<i32> },
    VerifyUbtree { tokens: Vec<i32>, parents: Vec<i32>, depths: Vec<i32>, anc: Vec<u64> },
    VerifyMtp { chain: Vec<i32> },
    CommitUbtree { path: Vec<i32> },
    VerifyMulti { seqs: Vec<usize>, chains: Vec<Vec<i32>> },
    CommitMulti { seqs: Vec<usize>, offsets: Vec<usize>, acc_lens: Vec<usize>, acc_tokens: Vec<Vec<i32>> },
    EvalLogprobs { tokens: Vec<i32> },
    SaveSnap { tokens: Vec<i32>, kv_in_place: bool },
    RestoreSnap { id: u64 },
    RestoreSnapSeq { seq: usize, id: u64 },
}

fn codec_to_u8(c: ReduceCodec) -> u8 {
    match c {
        ReduceCodec::F32 => 0,
        ReduceCodec::F16 => 1,
        ReduceCodec::Q8Block32 => 2,
    }
}

fn u8_to_codec(v: u8) -> ReduceCodec {
    match v {
        1 => ReduceCodec::F16,
        2 => ReduceCodec::Q8Block32,
        _ => ReduceCodec::F32,
    }
}

pub(crate) struct TpCoordinator {
    peers: Arc<Mutex<Vec<PeerChannel>>>,
    pub(crate) codec: ReduceCodec,
}

impl TpCoordinator {
    pub(crate) fn attach_to_engine(&self, engine: &mut StandardLlm) {
        let peers = self.peers.clone();
        let codec = self.codec;
        engine.set_tp_allreduce(Some(Box::new(move |buf, tag| {
            let mut g = peers.lock().unwrap();
            let _ = allreduce_group(&mut g, buf, tag, codec)?;
            Ok(())
        })));
    }

    pub(crate) fn begin(&self, cmd: TpCmd) -> Result<()> {
        let wire = TpCmdWire { codec: codec_to_u8(self.codec), cmd };
        let payload = serde_json::to_vec(&wire)?;
        let mut g = self.peers.lock().unwrap();
        for ch in g.iter_mut() {
            ch.tp_cmd_begin(&payload)?;
        }
        Ok(())
    }

    pub(crate) fn finish(&self) -> Result<()> {
        let mut g = self.peers.lock().unwrap();
        for ch in g.iter_mut() {
            ch.tp_cmd_finish()?;
        }
        Ok(())
    }

    pub(crate) fn exec<T, F: FnOnce() -> Result<T>>(&self, cmd: TpCmd, f: F) -> Result<T> {
        self.begin(cmd)?;
        let r = f();
        let fin = self.finish();
        match (r, fin) {
            (Ok(v), Ok(())) => Ok(v),
            (Err(e), _) => Err(e),
            (Ok(_), Err(e)) => Err(e),
        }
    }

    pub(crate) fn exec_unit<F: FnOnce()>(&self, cmd: TpCmd, f: F) {
        if self.begin(cmd).is_ok() {
            f();
            let _ = self.finish();
        }
    }
}

pub(crate) fn tp_exec<T, F: FnOnce() -> Result<T>>(tp: Option<&TpCoordinator>, cmd: impl FnOnce() -> TpCmd, f: F) -> Result<T> {
    if let Some(c) = tp {
        c.exec(cmd(), f)
    } else {
        f()
    }
}

pub(crate) fn tp_exec_unit<F: FnOnce()>(tp: Option<&TpCoordinator>, cmd: impl FnOnce() -> TpCmd, f: F) {
    if let Some(c) = tp {
        c.exec_unit(cmd(), f);
    } else {
        f();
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

pub(crate) fn init_tp_serve(
    model_path: &str,
    ctx: usize,
    prefer_q4: bool,
    rt: &ClusterRuntime,
    cluster_join: &str,
    codec_name: &str,
) -> Result<(StandardLlm, TpCoordinator)> {
    let mp = Path::new(model_path);
    let src = WeightSource::open(mp)?;
    let cfg = LlmConfig::detect(&src)?;
    let model_bytes = std::fs::metadata(mp).map(|m| m.len()).unwrap_or(2_000_000_000);
    drop(src);

    let discovered = if cluster_join.trim().is_empty() {
        rt.wait_for_discovery(2500)
    } else {
        rt.snapshot_peers()
    };
    let (mut peers, mut channels) = rt.connect_all_peers();
    if peers.is_empty() && !discovered.is_empty() {
        anyhow::bail!("discovered {} cluster peer(s) but none were reachable over TCP", discovered.len());
    }
    if channels.is_empty() {
        anyhow::bail!("no cluster peers connected for TP serving (start `rad cluster serve` on peer or pass --cluster-join HOST:PORT)");
    }
    let use_rdma = channels.len() == 1 && channels[0].has_rdma();
    let probe_us = if use_rdma {
        channels[0]
            .bench_rdma_allreduce(cfg.n_embd, 16, ReduceCodec::F32)
            .map(|(us, _)| us)
            .unwrap_or(50.0)
    } else {
        let mut probe_vec = vec![0.5f32; cfg.n_embd];
        let t0 = std::time::Instant::now();
        for i in 0..8u32 {
            for ch in channels.iter_mut() {
                let _ = ch.allreduce_sum(&mut probe_vec, i, ReduceCodec::F32)?;
            }
        }
        (t0.elapsed().as_secs_f64() * 1e6) / 8.0
    };
    let meas_gbps = ((cfg.n_embd as f64 * 4.0 * 2.0 * 8.0) / (probe_us.max(1.0) * 1e-6)) / 1e9;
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
    plan.mode = ParallelMode::HatTp;
    let world_size = plan.shards.len();
    if world_size != channels.len() + 1 {
        anyhow::bail!("unexpected shard count {} vs {} peers", world_size, channels.len());
    }
    let codec = match codec_name.to_ascii_lowercase().as_str() {
        "f16" | "fp16" => ReduceCodec::F16,
        "q8" | "q8-delta" => ReduceCodec::Q8Block32,
        _ => ReduceCodec::F32,
    };
    let basename = mp.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
    let local_spec = shard_to_spec(&plan.shards[0], world_size, ParallelMode::HatTp);

    let mut load_reqs: Vec<ShardLoadReq> = Vec::with_capacity(channels.len());
    for (idx, sh) in plan.shards.iter().enumerate().skip(1) {
        let _ = idx;
        load_reqs.push(ShardLoadReq {
            model_path: model_path.to_string(),
            model_basename: basename.clone(),
            max_ctx: ctx,
            prefer_q4,
            mode: ParallelMode::HatTp,
            codec,
            rank: sh.rank,
            world_size,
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
        });
    }

    let engine = std::thread::scope(|sc| -> Result<StandardLlm> {
        let mut peer_handles = Vec::with_capacity(channels.len());
        for (ch, req) in channels.iter_mut().zip(load_reqs.iter()) {
            peer_handles.push(sc.spawn(move || ch.load_shard(req)));
        }
        let local_res = StandardLlm::load_sharded(mp, ctx, prefer_q4, &local_spec);
        for h in peer_handles {
            let resp = h.join().map_err(|_| anyhow!("peer load_shard thread panicked"))??;
            if !resp.ok {
                anyhow::bail!("peer shard load failed: {:?}", resp.error);
            }
        }
        local_res
    })?;

    eprintln!(
        "rad tp-serve ready: world_size={} rdma={} codec={:?} probe_us={:.1} ({:.1} Gbps)",
        world_size, use_rdma, codec, probe_us, meas_gbps
    );
    let mut engine = engine;
    let coord = TpCoordinator {
        peers: Arc::new(Mutex::new(channels)),
        codec,
    };
    coord.attach_to_engine(&mut engine);
    Ok((engine, coord))
}

fn insert_worker_snap(snaps: &mut HashMap<u64, StdPrefixSnap>, snap: StdPrefixSnap) {
    if snap.kv_in_place {
        snaps.retain(|_, v| !v.kv_in_place);
    } else if snaps.len() >= 16 {
        if let Some(&k) = snaps.iter().find(|(_, v)| !v.kv_in_place).map(|(k, _)| k) {
            snaps.remove(&k);
        }
    }
    let key = tp_snap_key(&snap.tokens, snap.kv_in_place);
    snaps.insert(key, snap);
}

pub(crate) fn exec_worker_tp_cmd(
    llm: &mut StandardLlm,
    snaps: &mut HashMap<u64, StdPrefixSnap>,
    payload: &[u8],
    link: &mut WorkerLink,
) -> Result<()> {
    let wire: TpCmdWire = serde_json::from_slice(payload)?;
    let codec = u8_to_codec(wire.codec);
    let needs_ar = matches!(
        wire.cmd,
        TpCmd::Prefill { .. }
            | TpCmd::PrefillSeq { .. }
            | TpCmd::PrefillChunk { .. }
            | TpCmd::PrefillFromPos { .. }
            | TpCmd::PrefillMulti { .. }
            | TpCmd::Step { .. }
            | TpCmd::StepSeq { .. }
            | TpCmd::StepMulti { .. }
            | TpCmd::VerifyUbtree { .. }
            | TpCmd::VerifyMtp { .. }
            | TpCmd::VerifyMulti { .. }
            | TpCmd::EvalLogprobs { .. }
    );
    if needs_ar {
        let link_addr = link as *mut WorkerLink as usize;
        llm.set_tp_allreduce(Some(Box::new(move |buf, tag| {
            let l = unsafe { &mut *(link_addr as *mut WorkerLink) };
            l.allreduce_sum(buf, tag, codec)
        })));
    }
    let res: Result<()> = match wire.cmd {
        TpCmd::Reset => {
            llm.reset();
            Ok(())
        }
        TpCmd::ResetSeq { seq } => {
            llm.reset_seq(seq);
            Ok(())
        }
        TpCmd::EnableMulti { max_seqs } => {
            let _ = llm.enable_multi(max_seqs)?;
            Ok(())
        }
        TpCmd::Prefill { tokens } => {
            let _ = llm.prefill(&tokens)?;
            Ok(())
        }
        TpCmd::PrefillSeq { seq, tokens } => {
            let _ = llm.prefill_seq(seq, &tokens)?;
            Ok(())
        }
        TpCmd::PrefillChunk { seq, tokens, pos0, is_last } => {
            let _ = llm.prefill_seq_chunk(seq, &tokens, pos0, is_last)?;
            Ok(())
        }
        TpCmd::PrefillFromPos { tokens, start_pos, cp_pos, turn_cp } => {
            let (_, _, saved_cp, saved_turn) = llm.prefill_from_pos_with_mtp(None, &tokens, start_pos, None, cp_pos, turn_cp)?;
            if let Some((ts, _)) = saved_cp {
                insert_worker_snap(snaps, ts);
            }
            if let Some((ts, _)) = saved_turn {
                insert_worker_snap(snaps, ts);
            }
            Ok(())
        }
        TpCmd::PrefillMulti { seqs, prompts } => {
            let slices: Vec<&[i32]> = prompts.iter().map(|v| v.as_slice()).collect();
            let _ = llm.prefill_multi_seqs(&seqs, &slices, None)?;
            Ok(())
        }
        TpCmd::Step { tok } => {
            let _ = llm.step(tok)?;
            Ok(())
        }
        TpCmd::StepSeq { seq, tok } => {
            let _ = llm.step_seq(seq, tok)?;
            Ok(())
        }
        TpCmd::StepMulti { seqs, toks } => {
            let _ = llm.step_multi(&seqs, &toks)?;
            Ok(())
        }
        TpCmd::VerifyUbtree { tokens, parents, depths, anc } => {
            let _ = llm.verify_ubtree(&tokens, &parents, &depths, &anc, &[])?;
            Ok(())
        }
        TpCmd::VerifyMtp { chain } => {
            let _ = llm.verify_mtp_chain(&chain, None)?;
            Ok(())
        }
        TpCmd::CommitUbtree { path } => llm.commit_ubtree_async(&path),
        TpCmd::VerifyMulti { seqs, chains } => {
            let cfgs: Vec<Option<(f32, i32, f32, f32, u64)>> = vec![None; seqs.len()];
            let _ = llm.verify_multi_chains(&seqs, &chains, &[], &cfgs)?;
            Ok(())
        }
        TpCmd::CommitMulti { seqs, offsets, acc_lens, acc_tokens } => {
            llm.commit_multi_chains_async(&seqs, &offsets, &acc_lens, &acc_tokens)
        }
        TpCmd::EvalLogprobs { tokens } => {
            let _ = llm.eval_prompt_logprobs(&tokens)?;
            Ok(())
        }
        TpCmd::SaveSnap { tokens, kv_in_place } => {
            let ts = llm.save_prefix_snapshot_ext(&tokens, std::ptr::null(), kv_in_place)?;
            insert_worker_snap(snaps, ts);
            Ok(())
        }
        TpCmd::RestoreSnap { id } => {
            let snap = snaps.get(&id).ok_or_else(|| anyhow!("missing worker prefix snap {id:#x}"))?;
            llm.restore_prefix_snapshot(snap)
        }
        TpCmd::RestoreSnapSeq { seq, id } => {
            let snap = snaps.get(&id).ok_or_else(|| anyhow!("missing worker prefix snap {id:#x}"))?;
            llm.restore_prefix_seq(seq, snap)
        }
    };
    if needs_ar {
        llm.set_tp_allreduce(None);
    }
    res
}
