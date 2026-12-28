mod config;
mod cuda_ops;
mod engram;
mod engine;
mod glm5_next;
mod mtp;
mod multi;
mod safetensors;
mod sched;
mod server;
mod ui;
mod vision;
mod weights;

use anyhow::Result;
use clap::Parser;
use config::DeepseekV41Config;
use engine::Dsv41Engine;
use rad_cuda::comm::Tp2Comm;
use rad_cuda::{CudaBuf, CudaFail};
use safetensors::SafetensorsIndex;
use server::{build_router, format_dsv41_prompt, RadMetrics, ServeJob, ServerState};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

#[derive(Parser, Debug)]
#[command(name = "rad-dsv41", about = "RAD CUDA DeepSeek-V4.1-Flash EXL3 Engine")]
struct Cli {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    overlay: Option<PathBuf>,
    #[arg(long)]
    engram_dir: Option<PathBuf>,
    #[arg(long, default_value_t = false)]
    enable_mtp: bool,
    #[arg(long, default_value_t = false)]
    bench_exl3: bool,
    #[arg(long, default_value_t = false)]
    bench_layer: bool,
    #[arg(long, default_value_t = false)]
    bench_multi: bool,
    #[arg(long)]
    prompt: Option<String>,
    #[arg(long, default_value_t = 64)]
    gen_tokens: usize,
    #[arg(long, default_value_t = false)]
    serve: bool,
    #[arg(long, default_value = "0.0.0.0")]
    host: String,
    #[arg(long, default_value_t = 8888)]
    port: u16,
    #[arg(long, default_value = "deepseek-v4-flash-vision-exp")]
    name: String,
    #[arg(long)]
    api_key: Option<String>,
    #[arg(long)]
    api_key_file: Option<PathBuf>,
    #[arg(long, default_value_t = false)]
    ui: bool,
    #[arg(long)]
    ui_port: Option<u16>,
    #[arg(long, default_value = "0.0.0.0")]
    ui_host: String,
    #[arg(long, default_value_t = false)]
    ui_no_auth: bool,
    #[arg(long, default_value_t = 40)]
    max_layers: usize,
    #[arg(long, default_value_t = 8192)]
    max_ctx: usize,
    #[arg(long, default_value_t = 0)]
    rank: usize,
    #[arg(long)]
    tp_addr: Option<String>,
    #[arg(long)]
    peer_host: Option<String>,
    #[arg(long)]
    expert_top_p: Option<f32>,
    #[arg(long)]
    engram_host_rank: Option<usize>,
    #[arg(long, default_value_t = 0)]
    weights_rank: usize,
}

fn run_bench_exl3(model_dir: &PathBuf, comm: &mut Tp2Comm) -> Result<()> {
    let cfg = DeepseekV41Config::load(model_dir)?;
    let mut idx = SafetensorsIndex::open(model_dir)?;
    let (free_b, tot_b) = rad_cuda::mem_info().map_err(CudaFail)?;
    println!(
        "rad-dsv41 rank={} world={} layers={} hidden={} experts={}x{} mtp={} dspark_blk={} vram_free={:.1}/{:.1}GB tensors={}",
        comm.rank,
        comm.world_size(),
        cfg.text_config.num_hidden_layers,
        cfg.text_config.hidden_size,
        cfg.text_config.n_routed_experts,
        cfg.text_config.num_experts_per_tok,
        cfg.text_config.num_nextn_predict_layers,
        cfg.text_config.dspark_block_size,
        free_b as f64 / 1e9,
        tot_b as f64 / 1e9,
        idx.tensor_count()
    );

    let scale = 1.0f32 / 128.0f32.sqrt();
    for prefix in ["layers.0.attn.wkv", "layers.0.attn.wq_b", "layers.0.ffn.experts.0.w1", "head"] {
        let (k, n, bits) = idx.exl3_shape_and_bits(prefix)?;
        let (_, trel) = idx.get_tensor(&format!("{prefix}.trellis"))?;
        let trel_tiled = weights::tile_exl3_nbk8(trel, k, n, bits);
        let trel_len = trel_tiled.len();
        let mut d_trel = CudaBuf::new(trel_len).map_err(CudaFail)?;
        d_trel.copy_from(&trel_tiled, None).map_err(CudaFail)?;
        let (_, suh) = idx.get_tensor(&format!("{prefix}.suh"))?;
        let mut d_suh = CudaBuf::new(suh.len()).map_err(CudaFail)?;
        d_suh.copy_from(suh, None).map_err(CudaFail)?;
        let (_, svh) = idx.get_tensor(&format!("{prefix}.svh"))?;
        let mut d_svh = CudaBuf::new(svh.len()).map_err(CudaFail)?;
        d_svh.copy_from(svh, None).map_err(CudaFail)?;

        let d_x = CudaBuf::new(k * 2 * 16).map_err(CudaFail)?;
        let d_xrot = CudaBuf::new(k * 2 * 16).map_err(CudaFail)?;
        let d_z = CudaBuf::new(n * 4 * 256).map_err(CudaFail)?;
        let d_y = CudaBuf::new(n * 2 * 16).map_err(CudaFail)?;

        for m in [1i32, 5i32, 16i32] {
            for _ in 0..10 {
                unsafe {
                    cuda_ops::rad_cuda_wht128_pre_mul_f16(d_x.ptr, d_suh.ptr, d_xrot.ptr, m, k as i32, scale, std::ptr::null_mut());
                    cuda_ops::rad_cuda_exl3_mma_f16(d_xrot.ptr, d_trel.ptr, d_svh.ptr, d_z.ptr, d_y.ptr, m, k as i32, n as i32, bits as i32, scale, 0, std::ptr::null_mut());
                }
            }
            rad_cuda::sync_device().map_err(CudaFail)?;
            let t0 = Instant::now();
            let iters = 100;
            for _ in 0..iters {
                unsafe {
                    cuda_ops::rad_cuda_wht128_pre_mul_f16(d_x.ptr, d_suh.ptr, d_xrot.ptr, m, k as i32, scale, std::ptr::null_mut());
                    cuda_ops::rad_cuda_exl3_mma_f16(d_xrot.ptr, d_trel.ptr, d_svh.ptr, d_z.ptr, d_y.ptr, m, k as i32, n as i32, bits as i32, scale, 0, std::ptr::null_mut());
                }
            }
            rad_cuda::sync_device().map_err(CudaFail)?;
            let dt = t0.elapsed().as_secs_f64() / iters as f64;
            let gb_s = (trel_len as f64) / dt / 1e9;
            println!(
                "  [{prefix:24} {bits}b K={k:5} N={n:6} M={m:2}] {:7.1} us  {:5.1} GB/s",
                dt * 1e6,
                gb_s
            );
        }
    }
    Ok(())
}

fn worker_loop(eng: &mut Dsv41Engine, comm: &mut Tp2Comm) -> Result<()> {
    let mut toks = Vec::new();
    loop {
        let mut cmd = 0u32;
        if comm.broadcast_u32(&mut cmd).is_err() {
            break;
        }
        match cmd {
            0 => eng.pos = 0,
            1 => {
                comm.broadcast_i32_vec(&mut toks)?;
                eng.step_batch_no_head(&toks, comm, true)?;
            }
            7 => {
                comm.broadcast_i32_vec(&mut toks)?;
                eng.step_batch_no_head(&toks, comm, false)?;
            }
            2 => {
                comm.broadcast_i32_vec(&mut toks)?;
                let _ = eng.step_batch(&toks, comm)?;
            }
            3 => {
                let mut pargs = [0u32; 2];
                comm.broadcast_u32_array(&mut pargs)?;
                eng.pos = pargs[0] as usize;
                if let Some(ref mut mtp) = eng.mtp {
                    mtp.last_ctx_row = pargs[1] as usize;
                }
            }
            4 => {
                eng.profile_step(eng.cfg.bos_token_id, comm)?;
            }
            5 => {
                let mut dargs = [0u32; 2];
                comm.broadcast_u32_array(&mut dargs)?;
                let _ = eng.draft_dspark(dargs[0] as i32, dargs[1] as usize, comm)?;
            }
            6 => {
                comm.broadcast_i32_vec(&mut toks)?;
                let _ = eng.step_batch_last(&toks, comm)?;
            }
            8 => {
                let mut hdr = [0u32; 2];
                comm.broadcast_u32_array(&mut hdr)?;
                let n_spans = hdr[0] as usize;
                if n_spans == 0 {
                    eng.clear_vision_spans();
                } else {
                    let mut flat = Vec::new();
                    comm.broadcast_i32_vec(&mut flat)?;
                    let bytes = comm.recv_bytes()?;
                    let mut spans = Vec::with_capacity(n_spans);
                    for i in 0..n_spans {
                        spans.push((flat[i * 3] as usize, flat[i * 3 + 1] as usize, flat[i * 3 + 2] as usize));
                    }
                    eng.set_vision_spans(spans, &bytes)?;
                }
            }
            9 => {
                let mut args = [0u32; 3];
                comm.broadcast_u32_array(&mut args)?;
                eng.set_kv_slot_with_dsa(args[0] as usize, args[1] as usize, args[2] != 0);
            }
            10 => {
                let mut flat = Vec::new();
                comm.broadcast_i32_vec(&mut flat)?;
                let slot_ctx = flat[0] as usize;
                let m = (flat.len() - 1) / 3;
                let _ = eng.step_multi(&flat[1..1 + m], &flat[1 + m..1 + 2 * m], &flat[1 + 2 * m..1 + 3 * m], slot_ctx, comm)?;
            }
            11 => {
                let mut flat = Vec::new();
                comm.broadcast_i32_vec(&mut flat)?;
                let slot_ctx = flat[0] as usize;
                let m = flat[1] as usize;
                let n_out = flat[2] as usize;
                let o1 = 3;
                let o2 = o1 + m;
                let o3 = o2 + m;
                let o4 = o3 + m;
                let _ = eng.prefill_multi(&flat[o1..o2], &flat[o2..o3], &flat[o3..o4], &flat[o4..o4 + n_out], slot_ctx, comm)?;
            }
            12 => {
                let mut flat = Vec::new();
                comm.broadcast_i32_vec(&mut flat)?;
                let slot_ctx = flat[0] as usize;
                let n_draft = flat[1] as usize;
                let n = (flat.len() - 2) / 3;
                let _ = eng.draft_dspark_multi(&flat[2..2 + n], &flat[2 + n..2 + 2 * n], &flat[2 + 2 * n..2 + 3 * n], slot_ctx, n_draft, comm)?;
            }
            13 => {
                comm.broadcast_i32_vec(&mut toks)?;
                let _ = eng.step_batch_topk(&toks, comm)?;
            }
            14 => {
                comm.broadcast_i32_vec(&mut toks)?;
                let _ = eng.step_batch_last_topk(&toks, comm)?;
            }
            15 => {
                let mut flat = Vec::new();
                comm.broadcast_i32_vec(&mut flat)?;
                let slot_ctx = flat[0] as usize;
                let m = (flat.len() - 1) / 3;
                let _ = eng.step_multi_topk(&flat[1..1 + m], &flat[1 + m..1 + 2 * m], &flat[1 + 2 * m..1 + 3 * m], slot_ctx, comm)?;
            }
            16 => {
                let mut dargs = [0u32; 7];
                comm.broadcast_u32_array(&mut dargs)?;
                let params = engine::SamplingParams {
                    temperature: f32::from_bits(dargs[2]),
                    top_p: f32::from_bits(dargs[3]),
                    top_k: dargs[4] as usize,
                    ..Default::default()
                };
                let seed = (dargs[5] as u64) | ((dargs[6] as u64) << 32);
                let _ = eng.draft_dspark_sampled(dargs[0] as i32, dargs[1] as usize, &params, seed, comm)?;
            }
            17 => {
                let mut flat = Vec::new();
                comm.broadcast_i32_vec(&mut flat)?;
                let slot_ctx = flat[0] as usize;
                let n_draft = flat[1] as usize;
                let n = flat[2] as usize;
                let anchors = &flat[3..3 + n];
                let bases = &flat[3 + n..3 + 2 * n];
                let poss = &flat[3 + 2 * n..3 + 3 * n];
                let p_off = 3 + 3 * n;
                let mut user_params = Vec::with_capacity(n);
                let mut user_seeds = Vec::with_capacity(n);
                for u in 0..n {
                    let k = p_off + u * 5;
                    user_params.push(engine::SamplingParams {
                        temperature: f32::from_bits(flat[k] as u32),
                        top_p: f32::from_bits(flat[k + 1] as u32),
                        top_k: flat[k + 2] as usize,
                        ..Default::default()
                    });
                    let lo = (flat[k + 3] as u32) as u64;
                    let hi = (flat[k + 4] as u32) as u64;
                    user_seeds.push(lo | (hi << 32));
                }
                let _ = eng.draft_dspark_multi_sampled(anchors, bases, poss, &user_params, &user_seeds, slot_ctx, n_draft, comm)?;
            }
            18 => {
                let mut plan = Vec::new();
                comm.broadcast_i32_vec(&mut plan)?;
                eng.start_r1_engram_plan(&plan, comm.rdma_ptrs().is_some());
            }
            19 => {
                eng.clear_r1_engram_plan();
            }
            20 => {
                let mut flat = Vec::new();
                comm.broadcast_i32_vec(&mut flat)?;
                let m = flat[0] as usize;
                let _ = eng.score_prompt_logprobs_chunk(&flat[1..1 + m], &flat[1 + m..1 + 2 * m], comm)?;
            }
            21 => {
                let mut flat = Vec::new();
                comm.broadcast_i32_vec(&mut flat)?;
                let main_len = flat[0] as usize;
                let fork_depth = flat[1] as usize;
                let _ = eng.step_batch_tree(&flat[2..], main_len, fork_depth, comm)?;
            }
            22 => {
                let mut cargs = [0u32; 3];
                comm.broadcast_u32_array(&mut cargs)?;
                eng.copy_kv_rows_all_layers(cargs[0] as i32, cargs[1] as i32, cargs[2] as i32)?;
            }
            23 => {
                let mut hargs = [0u32; 1];
                comm.broadcast_u32_array(&mut hargs)?;
                eng.hfd_reset_slot(hargs[0] as usize);
            }
            24 => {
                let mut flat = Vec::new();
                comm.broadcast_i32_vec(&mut flat)?;
                for ch in flat.chunks_exact(4) {
                    eng.hfd_update_miss(ch[0] as usize, ch[1], ch[2], ch[3]);
                }
            }
            25 => {
                let mut flat = Vec::new();
                comm.broadcast_i32_vec(&mut flat)?;
                let n_blk = flat[0] as usize;
                let anchor = flat[1];
                let pref = &flat[2..];
                let _ = eng.draft_dspark_prefix(anchor, pref, &[], n_blk, comm)?;
            }
            26 => {
                comm.broadcast_i32_vec(&mut toks)?;
                eng.step_batch_no_head_shrink(&toks, comm)?;
            }
            27 => {
                let mut flat = Vec::new();
                comm.broadcast_i32_vec(&mut flat)?;
                eng.warm_engram_flat(&flat);
            }
            28 => {
                let mut pargs = [0u32; 6];
                comm.broadcast_u32_array(&mut pargs)?;
                eng.pos = pargs[0] as usize;
                if let Some(ref mut mtp) = eng.mtp {
                    mtp.last_ctx_row = pargs[1] as usize;
                }
                eng.warm_engram_one([pargs[2] as i32, pargs[3] as i32, pargs[4] as i32, pargs[5] as i32]);
            }
            29 => {
                let mut flat = Vec::new();
                comm.broadcast_i32_vec(&mut flat)?;
                let m = flat[0] as usize;
                let main_len = flat[1] as usize;
                let tokens = &flat[2..2 + m];
                let pos_off = &flat[2 + m..2 + 2 * m];
                let anc_mask: Vec<u32> = flat[2 + 2 * m..2 + 3 * m].iter().map(|&v| v as u32).collect();
                let comp_lim_off = &flat[2 + 3 * m..2 + 4 * m];
                let parent_row = &flat[2 + 4 * m..2 + 5 * m];
                let _ = eng.step_batch_tree_multi(tokens, main_len, pos_off, &anc_mask, comp_lim_off, parent_row, comm)?;
            }
            31 => {
                let mut vals = Vec::new();
                comm.broadcast_i32_vec(&mut vals)?;
                eng.apply_tune_sync(&vals);
            }
            32 => {
                let mut seq = Vec::new();
                comm.broadcast_i32_vec(&mut seq)?;
                eng.start_inflight_engram_chunk(&seq);
            }
            33 => {
                eng.clear_inflight_engram();
            }
            34 => {
                eng.activate_inflight_engram();
            }
            99 => break,
            _ => {}
        }
    }
    Ok(())
}

fn run_bench_layer(cli: &Cli, comm: &mut Tp2Comm) -> Result<()> {
    let t_load = Instant::now();
    let mut eng = Dsv41Engine::load(
        &cli.model,
        cli.overlay.as_deref(),
        cli.engram_dir.as_deref(),
        cli.max_ctx,
        comm,
        Some(cli.max_layers),
        cli.enable_mtp,
    )?;
    println!(
        "loaded {} layer(s) (rank={}/{}) in {:.2}s",
        eng.layers.len(),
        eng.rank,
        eng.world,
        t_load.elapsed().as_secs_f64()
    );
    if comm.rank != 0 {
        return worker_loop(&mut eng, comm);
    }
    let mut tok = eng.cfg.bos_token_id;
    for _ in 0..5 {
        let mut one = vec![tok];
        let mut cmd = 2u32;
        comm.broadcast_u32(&mut cmd)?;
        comm.broadcast_i32_vec(&mut one)?;
        tok = eng.step_decode(tok, comm)?;
    }
    let t0 = Instant::now();
    let steps = 20;
    for _ in 0..steps {
        let mut one = vec![tok];
        let mut cmd = 2u32;
        comm.broadcast_u32(&mut cmd)?;
        comm.broadcast_i32_vec(&mut one)?;
        tok = eng.step_decode(tok, comm)?;
    }
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0 / steps as f64;
    println!(
        "step_decode ({} layer + head): {:.2} ms/step ({:.1} tok/s), last_tok={}",
        eng.layers.len(),
        dt_ms,
        1000.0 / dt_ms,
        tok
    );
    let mut pcmd = 4u32;
    comm.broadcast_u32(&mut pcmd)?;
    eng.profile_step(eng.cfg.bos_token_id, comm)?;

    let parity_m: usize = std::env::var("RAD_PARITY_M").ok().and_then(|s| s.parse().ok()).unwrap_or(4);
    let test_seq: Vec<i32> = if parity_m == 4 {
        vec![0i32, 1000, 2000, 3000]
    } else {
        (0..parity_m).map(|i| if i == 0 { 0 } else { 100 + ((i * 37) % 8000) as i32 }).collect()
    };
    let mut r0 = 0u32;
    comm.broadcast_u32(&mut r0)?;
    eng.pos = 0;
    let mut seq_preds = Vec::new();
    for &t in &test_seq {
        let mut one = vec![t];
        let mut c = 2u32;
        comm.broadcast_u32(&mut c)?;
        comm.broadcast_i32_vec(&mut one)?;
        seq_preds.push(eng.step_decode(t, comm)?);
    }
    let mut r1 = 0u32;
    comm.broadcast_u32(&mut r1)?;
    eng.pos = 0;
    let mut b_in = test_seq.clone();
    if parity_m <= 64 {
        let mut c2 = 2u32;
        comm.broadcast_u32(&mut c2)?;
        comm.broadcast_i32_vec(&mut b_in)?;
        let batch_preds = eng.step_batch(&test_seq, comm)?;
        println!("PARITY M=1 vs M={parity_m}: seq_last={:?} batch_last={:?} match={}", seq_preds.last(), batch_preds.last(), seq_preds == batch_preds);
    } else {
        let mut c2 = 6u32;
        comm.broadcast_u32(&mut c2)?;
        comm.broadcast_i32_vec(&mut b_in)?;
        let batch_last = eng.step_batch_last(&test_seq, comm)?;
        let seq_last = *seq_preds.last().unwrap();
        println!("PARITY M=1 vs M={parity_m}: seq_last={seq_last} batch_last={batch_last} match={}", seq_last == batch_last);
    }

    let mut quit = 99u32;
    let _ = comm.broadcast_u32(&mut quit);
    Ok(())
}

fn run_prompt(cli: &Cli, prompt_text: &str, comm: &mut Tp2Comm) -> Result<()> {
    let t_load = Instant::now();
    let mut eng = Dsv41Engine::load(
        &cli.model,
        cli.overlay.as_deref(),
        cli.engram_dir.as_deref(),
        cli.max_ctx,
        comm,
        Some(cli.max_layers),
        cli.enable_mtp,
    )?;
    println!(
        "loaded {} layer(s) (rank={}/{}) in {:.2}s",
        eng.layers.len(),
        eng.rank,
        eng.world,
        t_load.elapsed().as_secs_f64()
    );
    if comm.rank != 0 {
        return worker_loop(&mut eng, comm);
    }
    let tok = Tokenizer::from_file(cli.model.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("tokenizer load failed: {e}"))?;
    let formatted = format_dsv41_prompt(
        &[serde_json::json!({"role": "user", "content": prompt_text})],
        None,
        true,
        50,
    );
    let enc = tok.encode(formatted, false).map_err(|e| anyhow::anyhow!("{e}"))?;
    let p_ids: Vec<i32> = enc.get_ids().iter().map(|&x| x as i32).collect();
    let t_pre = Instant::now();
    let mut next_tok = eng.prefill_tokens(&p_ids, comm)?;
    let ttft_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let mut history = p_ids.clone();
    let mut gen: Vec<u32> = Vec::new();
    let t_dec = Instant::now();
    while gen.len() < cli.gen_tokens && next_tok != eng.cfg.eos_token_id {
        gen.push(next_tok as u32);
        history.push(next_tok);
        let accepted = eng.step_speculative(&history, next_tok, comm)?;
        let last = *accepted.last().unwrap_or(&eng.cfg.eos_token_id);
        for &a in &accepted[..accepted.len().saturating_sub(1)] {
            if a == eng.cfg.eos_token_id || gen.len() >= cli.gen_tokens {
                break;
            }
            gen.push(a as u32);
            history.push(a);
        }
        next_tok = last;
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let text = tok.decode(&gen, false).unwrap_or_default();
    println!(
        "prefill={} toks in {:.1} ms ({:.1} tok/s) | decode={} toks in {:.2}s ({:.1} tok/s)",
        p_ids.len(),
        ttft_ms,
        p_ids.len() as f64 / (ttft_ms / 1000.0),
        gen.len(),
        dec_s,
        gen.len() as f64 / dec_s.max(1e-6)
    );
    println!("--- OUTPUT ---\n{text}\n--------------");
    let mut quit = 99u32;
    let _ = comm.broadcast_u32(&mut quit);
    Ok(())
}

fn run_bench_multi(cli: &Cli, comm: &mut Tp2Comm) -> Result<()> {
    let t_load = Instant::now();
    let mut eng = Dsv41Engine::load(
        &cli.model,
        cli.overlay.as_deref(),
        cli.engram_dir.as_deref(),
        cli.max_ctx,
        comm,
        Some(cli.max_layers),
        cli.enable_mtp,
    )?;
    println!(
        "loaded {} layer(s) (rank={}/{}) in {:.2}s",
        eng.layers.len(),
        eng.rank,
        eng.world,
        t_load.elapsed().as_secs_f64()
    );
    if comm.rank != 0 {
        return worker_loop(&mut eng, comm);
    }
    let slot_ctx = (cli.max_ctx / 8).min(65536).max(256);
    let max_b = (cli.max_ctx / slot_ctx).clamp(1, 8);
    let prompts: [&[i32]; 4] = [
        &[0, 1000, 2000, 3000, 4000, 5000],
        &[0, 1234, 5678, 9012, 3456],
        &[0, 42, 43, 44, 45, 46, 47, 48],
        &[0, 999, 888, 777, 666, 555, 444],
    ];
    let mut ref_outs: Vec<Vec<i32>> = Vec::new();
    for p in &prompts {
        eng.set_kv_slot_synced(0, eng.max_ctx, comm)?;
        eng.set_pos_synced(0, 0, comm)?;
        let mut tok = eng.prefill_tokens(p, comm)?;
        let mut out = vec![tok];
        for _ in 0..8 {
            let mut one = vec![tok];
            let mut cmd = 2u32;
            comm.broadcast_u32(&mut cmd)?;
            comm.broadcast_i32_vec(&mut one)?;
            tok = eng.step_batch(&[tok], comm)?[0];
            out.push(tok);
        }
        ref_outs.push(out);
    }
    let parity_b = max_b.min(4);
    let mut cur_toks = Vec::with_capacity(parity_b);
    let mut bases = Vec::with_capacity(parity_b);
    let mut poss = Vec::with_capacity(parity_b);
    let mut par_outs: Vec<Vec<i32>> = Vec::with_capacity(parity_b);
    for s in 0..parity_b {
        let base = s * slot_ctx;
        eng.set_kv_slot_synced(base, slot_ctx, comm)?;
        eng.set_pos_synced(0, 0, comm)?;
        let t0 = eng.prefill_tokens(prompts[s], comm)?;
        cur_toks.push(t0);
        bases.push(base as i32);
        poss.push(prompts[s].len() as i32);
        par_outs.push(vec![t0]);
    }
    for _ in 0..8 {
        let preds = eng.step_multi_synced(&cur_toks, &bases, &poss, slot_ctx, comm)?;
        for s in 0..parity_b {
            par_outs[s].push(preds[s]);
            cur_toks[s] = preds[s];
            poss[s] += 1;
        }
    }
    let mut matched = 0usize;
    let mut total_cmp = 0usize;
    for s in 0..parity_b {
        let mut sm = 0usize;
        for (a, b) in ref_outs[s].iter().zip(par_outs[s].iter()) {
            total_cmp += 1;
            if a == b {
                matched += 1;
                sm += 1;
            }
        }
        if sm != ref_outs[s].len() {
            println!("PARITY DIFF slot={s} ({sm}/{}): ref={:?} got={:?}", ref_outs[s].len(), ref_outs[s], par_outs[s]);
        }
    }
    println!("MULTI-SLOT PARITY (B={parity_b}, 8 steps): {matched}/{total_cmp} tokens exact match");

    for &b in &[1usize, 2, 4, 8] {
        if b > max_b {
            continue;
        }
        let mut toks = Vec::with_capacity(b);
        let mut bs = Vec::with_capacity(b);
        let mut ps = Vec::with_capacity(b);
        for s in 0..b {
            let base = s * slot_ctx;
            eng.set_kv_slot_synced(base, slot_ctx, comm)?;
            eng.set_pos_synced(0, 0, comm)?;
            let mut p = vec![0i32; 64];
            for (i, v) in p.iter_mut().enumerate().skip(1) {
                *v = 1000 + (s * 100 + i) as i32;
            }
            let t0 = eng.prefill_tokens(&p, comm)?;
            toks.push(t0);
            bs.push(base as i32);
            ps.push(p.len() as i32);
        }
        for _ in 0..4 {
            let preds = eng.step_multi_synced(&toks, &bs, &ps, slot_ctx, comm)?;
            for s in 0..b {
                toks[s] = preds[s];
                ps[s] += 1;
            }
        }
        let steps = 32usize;
        let t0 = Instant::now();
        for _ in 0..steps {
            let preds = eng.step_multi_synced(&toks, &bs, &ps, slot_ctx, comm)?;
            for s in 0..b {
                toks[s] = preds[s];
                ps[s] += 1;
            }
        }
        let dt_s = t0.elapsed().as_secs_f64();
        let agg_tps = (b * steps) as f64 / dt_s;
        let user_tps = steps as f64 / dt_s;
        let ms_step = dt_s * 1000.0 / steps as f64;
        println!(
            "BENCH_MULTI B={b} ({} layers): {agg_tps:.1} agg tok/s ({user_tps:.1} tok/s/user, {ms_step:.2} ms/step)",
            eng.layers.len()
        );
    }
    let mut quit = 99u32;
    let _ = comm.broadcast_u32(&mut quit);
    Ok(())
}

fn run_serve(cli: &Cli, mut comm: Tp2Comm) -> Result<()> {
    let t_load = Instant::now();
    let world_size = comm.world_size();
    let mut eng = Dsv41Engine::load(
        &cli.model,
        cli.overlay.as_deref(),
        cli.engram_dir.as_deref(),
        cli.max_ctx,
        &mut comm,
        Some(cli.max_layers),
        cli.enable_mtp,
    )?;
    let n_layers = eng.layers.len();
    trim_heap();
    println!(
        "rad-dsv41 serve ready in {:.2}s (rank={}/{}, layers={}, ctx={}, port={})",
        t_load.elapsed().as_secs_f64(),
        eng.rank,
        eng.world,
        n_layers,
        cli.max_ctx,
        cli.port
    );

    if comm.rank != 0 {
        return worker_loop(&mut eng, &mut comm);
    }

    let tok_path = cli.model.join("tokenizer.json");
    let tok = Arc::new(Tokenizer::from_file(&tok_path).map_err(|e| anyhow::anyhow!("tokenizer load failed: {e}"))?);

    let mut api_keys = Vec::new();
    if let Some(ref k) = cli.api_key {
        for part in k.split(',') {
            let p = part.trim();
            if !p.is_empty() {
                api_keys.push(p.to_string());
            }
        }
    }
    if let Some(ref kf) = cli.api_key_file {
        if let Ok(s) = std::fs::read_to_string(kf) {
            for part in s.split(',') {
                let p = part.trim();
                if !p.is_empty() {
                    api_keys.push(p.to_string());
                }
            }
        }
    }

    let metrics = Arc::new(RadMetrics::default());
    let vision_enabled = eng.vision.is_some();
    let mtp_enabled = eng.mtp.is_some();
    let m_worker = metrics.clone();
    let tok_worker = tok.clone();
    let (job_tx, job_rx) = mpsc::unbounded_channel::<ServeJob>();
    std::thread::spawn(move || {
        sched::run_scheduler_loop(eng, comm, tok_worker, m_worker, job_rx);
    });

    let ui_enabled = cli.ui || cli.ui_port.is_some();
    let ui_port = cli.ui_port.unwrap_or(3342);
    let inferred_peer = cli.peer_host.clone().or_else(|| {
        std::env::var("RAD_PEER_HOST").ok().filter(|s| !s.trim().is_empty())
    }).or_else(|| {
        if world_size > 1 {
            cli.tp_addr.as_deref().and_then(|a| {
                let ip = a.split(':').next()?;
                let parts: Vec<&str> = ip.split('.').collect();
                if parts.len() == 4 {
                    if let Ok(last) = parts[3].parse::<u8>() {
                        let peer_last = if last == 1 { 2 } else { 1 };
                        return Some(format!("{}.{}.{}.{}", parts[0], parts[1], parts[2], peer_last));
                    }
                }
                None
            })
        } else {
            None
        }
    });
    let security = Arc::new(rad_http::SecurityManager::load_or_init(
        api_keys.clone(),
        cli.ui_no_auth,
        rad_http::SecurityManager::default_store_path(cli.port),
    ));
    let host_label = std::env::var("HOSTNAME").unwrap_or_else(|_| {
        if world_size > 1 {
            format!("dgx-spark-tp{world_size}")
        } else {
            format!("dgx-spark-{}", cli.port)
        }
    });
    let fleet = rad_http::FleetManager::load_or_init(
        host_label,
        cli.port,
        if ui_enabled { ui_port } else { 0 },
        "CUDA (Blackwell GB10)".to_string(),
        security.pqc_fingerprint(),
        rad_http::FleetManager::default_store_path(cli.port),
    );
    let updater = rad_http::UpdateManager::new(
        env!("CARGO_PKG_VERSION"),
        "rad-dsv41",
        "rad-dsv41",
    );
    let hf_models_dir = cli.model.parent().map(|p| p.to_path_buf());
    let hf = rad_http::HfManager::new(hf_models_dir);
    let ui_state = Arc::new(ui::Dsv41UiState::new(mtp_enabled, cli.max_ctx));
    let state = Arc::new(ServerState {
        model_name: cli.name.clone(),
        model_path: cli.model.display().to_string(),
        security,
        fleet,
        updater,
        hf,
        api_port: cli.port,
        ui_port,
        max_ctx: cli.max_ctx,
        n_layers,
        world_size,
        tp_addr: cli.tp_addr.clone(),
        peer_host: inferred_peer,
        started_unix: rad_http::now_unix(),
        vision_enabled,
        mtp_enabled,
        tokenizer: tok,
        metrics,
        job_tx,
        ui_state,
    });
    let app = build_router(state.clone());
    let ui_app = if ui_enabled {
        ui::spawn_hw_poller(state.clone());
        Some(ui::build_ui_router(state))
    } else {
        None
    };
    let addr = format!("{}:{}", cli.host, cli.port);
    let ui_addr = format!("{}:{}", cli.ui_host, ui_port);
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(&addr).await?;
        if let Some(uapp) = ui_app {
            let ui_listener = tokio::net::TcpListener::bind(&ui_addr).await?;
            println!("rad-dsv41 web ui listening on http://{ui_addr}");
            tokio::try_join!(
                async { axum::serve(listener, app).await.map_err(anyhow::Error::from) },
                async { axum::serve(ui_listener, uapp).await.map_err(anyhow::Error::from) }
            )?;
        } else {
            axum::serve(listener, app).await?;
        }
        Ok::<(), anyhow::Error>(())
    })?;
    Ok(())
}

#[cfg(target_os = "linux")]
extern "C" {
    fn mallopt(param: i32, value: i32) -> i32;
    fn malloc_trim(pad: usize) -> i32;
}

#[cfg(target_os = "linux")]
fn configure_allocator() {
    unsafe {
        mallopt(-8, 2);
        mallopt(-3, 256 * 1024);
    }
}

#[cfg(not(target_os = "linux"))]
fn configure_allocator() {}

#[cfg(target_os = "linux")]
fn trim_heap() {
    unsafe {
        malloc_trim(0);
    }
}

#[cfg(not(target_os = "linux"))]
fn trim_heap() {}

fn main() -> Result<()> {
    configure_allocator();
    let cli = Cli::parse();
    if let Some(etp) = cli.expert_top_p {
        std::env::set_var("RAD_DSV41_EXPERT_TOPP", format!("{etp}"));
    }
    if let Some(ehr) = cli.engram_host_rank {
        std::env::set_var("RAD_ENGRAM_HOST_RANK", format!("{ehr}"));
    }
    rad_cuda::set_device(0).map_err(CudaFail)?;
    let mut comm = match cli.tp_addr {
        Some(ref addr) => Tp2Comm::connect(cli.rank, addr)?,
        None => Tp2Comm::single(),
    };
    comm.set_weights_rank(cli.weights_rank);
    if cli.bench_exl3 {
        run_bench_exl3(&cli.model, &mut comm)?;
    }
    if cli.bench_layer {
        run_bench_layer(&cli, &mut comm)?;
    }
    if cli.bench_multi {
        run_bench_multi(&cli, &mut comm)?;
    }
    if let Some(ref p) = cli.prompt {
        if glm5_next::is_glm5_next_model(&cli.model) {
            glm5_next::run_glm5_next_prompt(&cli.model, p, cli.gen_tokens, cli.max_ctx, Some(cli.max_layers), &mut comm)?;
            return Ok(());
        }
        run_prompt(&cli, p, &mut comm)?;
    }
    if cli.serve {
        run_serve(&cli, comm)?;
    }
    Ok(())
}
