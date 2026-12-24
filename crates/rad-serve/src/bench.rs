use std::path::Path;
use std::time::Instant;
use rad_core::{ArchKind, DStreamerDrafter, InklingEngine, QwenMtpDrafter, SuffixIndex, UBTreeDrafter};
use serde_json::json;
use crate::prompt::format_prompt;
use crate::scheduler::{ngram_bucket_len, ngram_lookup_draft, prefill_with_drafter};
use crate::std_worker::format_prompt_for_arch;
use crate::types::ChatMessage;
use crate::{build_loop_opts, detect_arch, load_drafter, load_standard_with_adapters, load_tokenizer_auto, CliOpts};

pub(crate) fn mean_std(vals: &[f64]) -> (f64, f64) {
    let n = vals.len().max(1) as f64;
    let m = vals.iter().sum::<f64>() / n;
    let v = vals.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n;
    (m, v.sqrt())
}

fn find_yukon_golden_path(opts: &CliOpts) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    for i in 0..args.len() {
        if args[i] == "--yukon-golden" {
            if let Some(p) = args.get(i + 1) {
                if !p.is_empty() {
                    return Some(p.clone());
                }
            }
        } else if let Some(rest) = args[i].strip_prefix("--yukon-golden=") {
            if !rest.is_empty() {
                return Some(rest.to_string());
            }
        }
    }
    if let Ok(p) = std::env::var("RAD_YUKON_GOLDEN") {
        let t = p.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    if let Some(ref p) = opts.prompt {
        if p.ends_with(".golden.json") && Path::new(p).is_file() {
            return Some(p.clone());
        }
    }
    None
}

struct YukonGoldenCase {
    name: String,
    prompt_tokens: Vec<i32>,
    expected_tokens: Vec<i32>,
}

fn load_yukon_golden_cases(path: &str) -> anyhow::Result<Vec<YukonGoldenCase>> {
    let raw = std::fs::read_to_string(path)?;
    let val: serde_json::Value = serde_json::from_str(&raw)?;
    let mut out = Vec::new();
    let parse_case = |obj: &serde_json::Value, idx: usize| -> anyhow::Result<YukonGoldenCase> {
        let name = obj
            .get("name")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("case_{idx}"));
        let p_arr = obj
            .get("prompt_tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow::anyhow!("missing prompt_tokens in {path}"))?;
        let e_arr = obj
            .get("expected_tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow::anyhow!("missing expected_tokens in {path}"))?;
        let prompt_tokens: Vec<i32> = p_arr
            .iter()
            .map(|v| v.as_i64().unwrap_or(0) as i32)
            .collect();
        let expected_tokens: Vec<i32> = e_arr
            .iter()
            .map(|v| v.as_i64().unwrap_or(0) as i32)
            .collect();
        Ok(YukonGoldenCase { name, prompt_tokens, expected_tokens })
    };
    if let Some(arr) = val.get("cases").and_then(|v| v.as_array()) {
        for (i, item) in arr.iter().enumerate() {
            out.push(parse_case(item, i)?);
        }
    } else {
        out.push(parse_case(&val, 0)?);
    }
    Ok(out)
}

fn run_yukon_golden_bench(
    path: &str,
    opts: &CliOpts,
    engine: &mut rad_core::StandardLlm,
    ds_drafter: &mut Option<DStreamerDrafter>,
    mtp: &mut Option<QwenMtpDrafter>,
    spec_mode: &str,
) -> anyhow::Result<()> {
    let cases = load_yukon_golden_cases(path)?;
    if cases.is_empty() {
        anyhow::bail!("no cases found in {path}");
    }
    let max_steps_env = std::env::var("RAD_YUKON_STEPS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok());
    println!("Yukon Golden Mode: {} ({} case(s), spec={spec_mode})", path, cases.len());
    println!("| Case | Stage | Speed | Parity / Details |");
    println!("| --- | --- | --- | --- |");

    for case in &cases {
        let pids = &case.prompt_tokens;
        let expected = &case.expected_tokens;
        let full_target = max_steps_env.unwrap_or(expected.len()).min(expected.len()).max(1);
        let mut stages: Vec<usize> = Vec::new();
        if full_target > 128 {
            stages.push(128);
        }
        stages.push(full_target);

        engine.reset();
        let _ = engine.prefill(pids)?;
        let mut pp_runs = Vec::new();
        for _ in 0..3 {
            engine.reset();
            let tp = Instant::now();
            let _ = engine.prefill(pids)?;
            pp_runs.push(pids.len() as f64 / tp.elapsed().as_secs_f64());
        }
        let (pp_tps, pp_sd) = mean_std(&pp_runs);
        println!(
            "| {} | pp{} | {:.1} ± {:.1} tok/s | {:.2} ms (3 warm runs) |",
            case.name,
            pids.len(),
            pp_tps,
            pp_sd,
            (pids.len() as f64 / pp_tps.max(1e-6)) * 1000.0
        );

        for &target_n in &stages {
            let mut got: Vec<i32> = Vec::with_capacity(target_n);
            let mut rounds = 0usize;
            let dec_s: f64;
            if let Some(ref mut md) = mtp {
                let depth = if opts.mtp_depth >= 1 { opts.mtp_depth } else { md.default_depth };
                engine.reset();
                let (mut ct, d_hid0) = engine.prefill_for_mtp(pids)?;
                md.prefill_from_target(engine, pids, ct, &d_hid0)?;
                let td = Instant::now();
                while got.len() < target_n {
                    let rem = target_n - got.len();
                    let avail = engine.max_ctx.saturating_sub(engine.pos + 1);
                    let cap = rem.saturating_sub(1).min(avail).min(127);
                    let drafts = if cap >= 2 {
                        if let Some(suf) = md.propose_suffix(cap) {
                            suf
                        } else {
                            let mut d = md.sync_and_draft_chain(engine, &[], std::ptr::null(), md.mtp_pos, depth.min(cap), None)?;
                            if d.len() > cap {
                                d.truncate(cap);
                            }
                            d
                        }
                    } else {
                        Vec::new()
                    };
                    if drafts.is_empty() {
                        got.push(ct);
                        rounds += 1;
                        if got.len() >= target_n || engine.is_eos(ct) {
                            break;
                        }
                        ct = engine.step(ct)?;
                        continue;
                    }
                    let mut chain = Vec::with_capacity(1 + drafts.len());
                    chain.push(ct);
                    chain.extend_from_slice(&drafts);
                    let pos0 = engine.pos;
                    let preds = engine.verify_mtp_chain(&chain, None)?;
                    let mut n_acc = 1usize;
                    for j in 0..drafts.len() {
                        if preds[j] == drafts[j] && !engine.is_eos(preds[j]) {
                            n_acc += 1;
                        } else {
                            break;
                        }
                    }
                    for j in 0..n_acc {
                        if got.len() < target_n {
                            got.push(chain[j]);
                        }
                    }
                    let last_pred = preds[n_acc - 1];
                    let path: Vec<i32> = (0..n_acc as i32).collect();
                    engine.commit_ubtree_async(&path)?;
                    let mut next_toks = Vec::with_capacity(n_acc);
                    for j in 0..(n_acc - 1) {
                        next_toks.push(drafts[j]);
                    }
                    next_toks.push(last_pred);
                    md.observe_tokens(&next_toks);
                    let h_ptr = engine.last_hidden_dev_ptr();
                    md.sync_and_draft_chain(engine, &next_toks, h_ptr, pos0, 0, None)?;
                    ct = last_pred;
                    rounds += 1;
                    if got.len() >= target_n || engine.is_eos(ct) {
                        break;
                    }
                }
                engine.sync_stream();
                dec_s = td.elapsed().as_secs_f64();
            } else if let Some(ref mut ds) = ds_drafter {
                let win_k = if opts.dstreamer_window >= 2 { opts.dstreamer_window } else { ds.window_size() };
                engine.reset();
                ds.reset_suffix();
                let (mut ct, p_feats, p_start) = engine.prefill_tail_capture_seq(0, pids, ds.tap_ring_window())?;
                if ds.has_tap_ring() {
                    ds.inject_ring_taps_seq(0, engine, &p_feats, p_start, pids.len() - p_start)?;
                }
                ds.index_prompt(pids, ct);
                let td = Instant::now();
                while got.len() < target_n {
                    let remain = target_n - got.len();
                    let res = ds.verify_and_commit_single(engine, ct, None, Some(win_k.min(remain).max(1)))?;
                    for &tk in &res.accepted_tokens {
                        got.push(tk);
                        if got.len() >= target_n || engine.is_eos(tk) {
                            break;
                        }
                    }
                    ct = res.next_pending;
                    rounds += 1;
                    if engine.is_eos(ct) {
                        break;
                    }
                }
                engine.sync_stream();
                dec_s = td.elapsed().as_secs_f64();
            } else if spec_mode == "suffix" {
                engine.reset();
                let mut ct = engine.prefill(pids)?;
                let mut si = SuffixIndex::new();
                si.index_prompt(pids);
                si.push(ct);
                let td = Instant::now();
                while got.len() < target_n {
                    let rem = target_n - got.len();
                    let avail = engine.max_ctx.saturating_sub(engine.pos + 1);
                    let cap = rem.saturating_sub(1).min(avail).min(127);
                    if cap >= 2 {
                        if let Some(drafts) = si.propose(cap) {
                            let mut chain = Vec::with_capacity(1 + drafts.len());
                            chain.push(ct);
                            chain.extend_from_slice(&drafts);
                            let preds = engine.verify_mtp_chain(&chain, None)?;
                            let mut n_acc = 1usize;
                            for j in 0..drafts.len() {
                                if preds[j] == drafts[j] && !engine.is_eos(preds[j]) {
                                    n_acc += 1;
                                } else {
                                    break;
                                }
                            }
                            for j in 0..n_acc {
                                if got.len() < target_n {
                                    got.push(chain[j]);
                                }
                            }
                            let last_pred = preds[n_acc - 1];
                            let path: Vec<i32> = (0..n_acc as i32).collect();
                            engine.commit_ubtree_async(&path)?;
                            engine.sync_stream();
                            for j in 0..(n_acc - 1) {
                                si.push(drafts[j]);
                            }
                            si.push(last_pred);
                            ct = last_pred;
                            rounds += 1;
                            if engine.is_eos(ct) {
                                break;
                            }
                            continue;
                        }
                    }
                    got.push(ct);
                    rounds += 1;
                    if got.len() >= target_n || engine.is_eos(ct) {
                        break;
                    }
                    ct = engine.step(ct)?;
                    si.push(ct);
                }
                dec_s = td.elapsed().as_secs_f64();
            } else {
                engine.reset();
                let mut ct = engine.prefill(pids)?;
                let td = Instant::now();
                while got.len() < target_n {
                    got.push(ct);
                    rounds += 1;
                    if got.len() >= target_n || engine.is_eos(ct) {
                        break;
                    }
                    ct = engine.step(ct)?;
                }
                dec_s = td.elapsed().as_secs_f64();
            }
            let cmp_n = got.len().min(expected.len());
            let mut matched = 0usize;
            while matched < cmp_n && got[matched] == expected[matched] {
                matched += 1;
            }
            let dec_tps = got.len() as f64 / dec_s.max(1e-9);
            let avg_e = got.len() as f64 / rounds.max(1) as f64;
            let mismatch_info = if matched < cmp_n {
                format!(" first_diff@{}: got={} exp={}", matched, got[matched], expected[matched])
            } else {
                String::new()
            };
            println!(
                "| {} | decode@{} | {:.1} tok/s | parity={}/{} emit={:.2} rounds={}{} |",
                case.name,
                got.len(),
                dec_tps,
                matched,
                cmp_n,
                avg_e,
                rounds,
                mismatch_info
            );
        }
    }
    Ok(())
}

fn run_bench_standard(opts: &CliOpts, tok_path: &str, arch: ArchKind) -> anyhow::Result<()> {
    println!("RAD StandardLlm Benchmark Suite (v{}, arch={:?})", env!("CARGO_PKG_VERSION"), arch);
    let t0 = Instant::now();
    let tokenizer = load_tokenizer_auto(tok_path)?;
    let loop_opts = build_loop_opts(opts);
    let mut engine = load_standard_with_adapters(&opts.model, opts.ctx.max(4096), opts.prefer_q4, opts.lora.as_deref(), loop_opts.as_ref())?;
    let mut ds_drafter = if opts.use_spec && loop_opts.is_none() {
        if let Some(ref dp) = opts.dstreamer {
            match DStreamerDrafter::load(Path::new(dp), &engine, opts.prefer_q4) {
                Ok(ds) => {
                    ds.configure_target(&mut engine)?;
                    Some(ds)
                }
                Err(e) if opts.dflash2.is_some() => {
                    eprintln!("rad bench: dStreamer unavailable for {} ({e}), falling back to DFlash-2", dp);
                    None
                }
                Err(e) => return Err(e),
            }
        } else {
            None
        }
    } else {
        None
    };
    let ubt_path = opts.ubtree.as_deref().or(opts.dflash2.as_deref());
    let mut ubt = if opts.use_spec && ds_drafter.is_none() && loop_opts.is_none() {
        if let Some(up) = ubt_path {
            if Path::new(up).exists() {
                Some(UBTreeDrafter::load(Path::new(up), opts.ctx.max(4096), opts.prefer_q4)?)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    let auto_mtp = loop_opts.is_none() && engine.cfg.n_nextn_layers > 0 && std::env::var("RAD_AUTO_MTP").map(|v| v != "0").unwrap_or(true);
    let mtp_path = opts.mtp.as_deref().or(if auto_mtp { Some(opts.model.as_str()) } else { None });
    let mut mtp = if opts.use_spec && ds_drafter.is_none() && ubt.is_none() {
        if let Some(mp) = mtp_path {
            if Path::new(mp).exists() {
                QwenMtpDrafter::load(Path::new(mp), &engine, opts.prefer_q4).ok()
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    let load_s = t0.elapsed().as_secs_f64();
    let spec_mode = if let Some(ref ds) = ds_drafter {
        ds.mode_label()
    } else if let Some(ref dr) = ubt {
        if dr.is_pure_dflash { "dflash+suffix" } else { "ubtree+suffix" }
    } else if mtp.is_some() {
        "mtp+suffix"
    } else if opts.use_spec && engine.supports_suffix_spec() && std::env::var("RAD_SUFFIX_SPEC").map(|v| v != "0").unwrap_or(true) {
        "suffix"
    } else {
        "none"
    };
    let kv_desc = if engine.kv_tq_bits > 0 {
        format!("{} ({:.2}x)", engine.kv_mode_str(), engine.kv_compression_ratio())
    } else {
        "f16".to_string()
    };
    println!("Loaded {} in {:.2}s (spec={spec_mode}, kv={kv_desc}, ctx={})", engine.cfg.arch_name, load_s, opts.ctx);
    println!();

    if let Some(golden_path) = find_yukon_golden_path(opts) {
        return run_yukon_golden_bench(&golden_path, opts, &mut engine, &mut ds_drafter, &mut mtp, spec_mode);
    }

    let short_p = format_prompt_for_arch(
        arch,
        &[ChatMessage { role: "user".into(), content: json!("Explain GPU memory bandwidth in one paragraph."), tool_calls: None, tool_call_id: None, name: None, reasoning_content: None }],
        opts.thinking,
    );
    let short_ids: Vec<i32> = tokenizer.encode(short_p, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
    engine.reset();
    let _ = engine.prefill(&short_ids)?;
    let mut ttft_runs = Vec::new();
    for _ in 0..3 {
        engine.reset();
        let ts = Instant::now();
        let _ = engine.prefill(&short_ids)?;
        ttft_runs.push(ts.elapsed().as_secs_f64() * 1000.0);
    }
    let (ttft_ms, ttft_sd) = mean_std(&ttft_runs);

    let dec_n = 128usize;
    let mut tg128_runs = Vec::new();
    for _ in 0..2 {
        engine.reset();
        let mut ct = engine.prefill(&short_ids)?;
        let td = Instant::now();
        for _ in 0..dec_n {
            ct = engine.step(ct)?;
        }
        let _ = ct;
        tg128_runs.push(dec_n as f64 / td.elapsed().as_secs_f64());
    }
    let (tg128_tps, tg128_sd) = mean_std(&tg128_runs);

    let long_chunk = "Modern GPU architectures execute thousands of lightweight threads in parallel across SIMD wavefronts while hiding global HBM latency with large register files, shared local data store memory, and multi-level caches. ";
    let mut long_text = String::from("Summarize the following technical notes:\n");
    for _ in 0..80 {
        long_text.push_str(long_chunk);
    }
    let long_p = format_prompt_for_arch(
        arch,
        &[ChatMessage { role: "user".into(), content: json!(long_text), tool_calls: None, tool_call_id: None, name: None, reasoning_content: None }],
        opts.thinking,
    );
    let base_ids: Vec<i32> = tokenizer.encode(long_p, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
    let pp512_ids = &base_ids[..512.min(base_ids.len())];
    let pp2048_ids = &base_ids[..2048.min(base_ids.len())];

    engine.reset();
    let _ = engine.prefill(pp512_ids)?;
    let mut pp512_runs = Vec::new();
    for _ in 0..3 {
        engine.reset();
        let tpp512 = Instant::now();
        let _ = engine.prefill(pp512_ids)?;
        pp512_runs.push(pp512_ids.len() as f64 / tpp512.elapsed().as_secs_f64());
    }
    let (pp512_tps, pp512_sd) = mean_std(&pp512_runs);

    engine.reset();
    let _ = engine.prefill(pp2048_ids)?;
    let mut pp2048_runs = Vec::new();
    for _ in 0..2 {
        engine.reset();
        let tpp2048 = Instant::now();
        let _ = engine.prefill(pp2048_ids)?;
        pp2048_runs.push(pp2048_ids.len() as f64 / tpp2048.elapsed().as_secs_f64());
    }
    let (pp2048_tps, pp2048_sd) = mean_std(&pp2048_runs);

    println!("| Benchmark | Result | Details |");
    println!("| --- | --- | --- |");
    println!("| Cold Load | {:.2} s | spec={spec_mode}, kv={kv_desc}, {} |", load_s, engine.cfg.arch_name);
    println!("| Short Prompt TTFT | {:.1} ± {:.1} ms | {} tokens (3 runs) |", ttft_ms, ttft_sd, short_ids.len());
    println!("| pp512 (No-Spec) | {:.1} ± {:.1} tok/s | {} tokens (3 warm runs) |", pp512_tps, pp512_sd, pp512_ids.len());
    println!("| pp2048 (No-Spec) | {:.1} ± {:.1} tok/s | {} tokens (2 warm runs) |", pp2048_tps, pp2048_sd, pp2048_ids.len());
    println!("| tg128 (No-Spec AR) | {:.1} ± {:.1} tok/s | B=1 baseline (2 runs) |", tg128_tps, tg128_sd);

    if let Some(ref mut ds) = ds_drafter {
        let win_k = if opts.dstreamer_window >= 2 { opts.dstreamer_window } else { ds.window_size() };
        let parity_p = format_prompt_for_arch(
            arch,
            &[ChatMessage { role: "user".into(), content: json!("Write a Python function to compute Fibonacci numbers iteratively."), tool_calls: None, tool_call_id: None, name: None, reasoning_content: None }],
            opts.thinking,
        );
        let pids: Vec<i32> = tokenizer.encode(parity_p, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
        let parity_n = 64usize;
        engine.reset();
        let mut ar_toks = Vec::with_capacity(parity_n);
        let mut ct = engine.prefill(&pids)?;
        for _ in 0..parity_n {
            ar_toks.push(ct);
            if engine.is_eos(ct) { break; }
            ct = engine.step(ct)?;
        }

        engine.reset();
        ds.reset_suffix();
        let mut ds_toks = Vec::with_capacity(parity_n);
        let (mut ct, p_feats, p_start) = engine.prefill_tail_capture_seq(0, &pids, ds.tap_ring_window())?;
        if ds.has_tap_ring() {
            ds.inject_ring_taps_seq(0, &engine, &p_feats, p_start, pids.len() - p_start)?;
        }
        ds.index_prompt(&pids, ct);
        while ds_toks.len() < ar_toks.len() {
            let remain = ar_toks.len() - ds_toks.len();
            let res = ds.verify_and_commit_single(&mut engine, ct, None, Some(win_k.min(remain).max(1)))?;
            for &tk in &res.accepted_tokens {
                ds_toks.push(tk);
                if ds_toks.len() >= ar_toks.len() || engine.is_eos(tk) { break; }
            }
            ct = res.next_pending;
            if engine.is_eos(ct) { break; }
        }
        let mut exact_match = 0usize;
        for (a, b) in ar_toks.iter().zip(ds_toks.iter()) {
            if a == b { exact_match += 1; } else { break; }
        }
        println!(
            "| Greedy Parity (AR vs {}) | {}/{} exact | K={win_k}, draft_kv={}B{} |",
            ds.mode_label(),
            exact_match,
            ar_toks.len(),
            ds.extra_kv_bytes(),
            if exact_match < ar_toks.len() {
                format!(" (first diff @{}: ar={} ds={})", exact_match, ar_toks[exact_match], ds_toks[exact_match])
            } else {
                String::new()
            }
        );

        let mut ds_long_code_ctx = String::from("Here is an existing Rust networking library:\n```rust\n");
        for i in 0..38 {
            ds_long_code_ctx.push_str(&format!(
                "pub struct BufferPool{i} {{ cap: usize, used: usize }}\nimpl BufferPool{i} {{ pub fn new(cap: usize) -> Self {{ Self {{ cap, used: 0 }} }} pub fn remaining(&self) -> usize {{ self.cap - self.used }} }}\n"
            ));
        }
        ds_long_code_ctx.push_str("```\nNow write a complete Python implementation of quicksort and mergesort with a benchmark comparing them on random arrays.");
        let ds_rewrite_src = "pub struct CachePool {\n    pub cap: usize,\n    pub used: usize,\n    pub hits: u64,\n    pub misses: u64,\n}\nimpl CachePool {\n    pub fn new(cap: usize) -> Self {\n        Self { cap, used: 0, hits: 0, misses: 0 }\n    }\n    pub fn remaining(&self) -> usize {\n        self.cap.saturating_sub(self.used)\n    }\n    pub fn alloc(&mut self, n: usize) -> bool {\n        if self.remaining() < n { return false; }\n        self.used += n;\n        self.hits += 1;\n        true\n    }\n    pub fn free(&mut self, n: usize) {\n        self.used = self.used.saturating_sub(n);\n    }\n}\n";
        let ds_rewrite_prompt = format!("Rewrite this exact Rust code with only the struct renamed to KvCachePool (keep every method identical):\n```rust\n{ds_rewrite_src}```");
        let prompts: [(&str, &str); 5] = [
            ("Code", "Show me a Python implementation of quicksort and mergesort with a benchmark comparing them on random arrays."),
            ("Code (2K ctx)", &ds_long_code_ctx),
            ("Math", "Derive the closed-form formula for the sum of squares 1^2 + 2^2 + ... + n^2 step by step and verify for n=5."),
            ("Prose", "Explain how modern GPU memory hierarchies work, from registers to L1/L2 caches and HBM, and why memory bandwidth limits LLM decoding."),
            ("Code Rewrite (Suffix+UBTree)", &ds_rewrite_prompt),
        ];
        for (label, text) in prompts {
            let p = format_prompt_for_arch(
                arch,
                &[ChatMessage { role: "user".into(), content: json!(text), tool_calls: None, tool_call_id: None, name: None, reasoning_content: None }],
                opts.thinking,
            );
            let ids: Vec<i32> = tokenizer.encode(p, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
            engine.reset();
            ds.reset_suffix();
            let (mut ct, t_feats, t_start) = engine.prefill_tail_capture_seq(0, &ids, ds.tap_ring_window())?;
            if ds.has_tap_ring() {
                ds.inject_ring_taps_seq(0, &engine, &t_feats, t_start, ids.len() - t_start)?;
            }
            ds.index_prompt(&ids, ct);
            let mut gen = 0usize;
            let mut rounds = 0usize;
            let mut d_ms = 0.0f64;
            let mut v_ms = 0.0f64;
            let mut c_ms = 0.0f64;
            let mut suf_stats = rad_core::AdaptiveSuffixStats::new();
            let default_max_lin = if cfg!(target_os = "macos") {
                if engine.cfg.n_expert == 0 && engine.cfg.n_embd >= 4096 {
                    32
                } else {
                    128
                }
            } else {
                160
            };
            let max_lin = std::env::var("RAD_DSTREAMER_MAX_LIN")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(default_max_lin)
                .clamp(8, if cfg!(target_os = "macos") { 128 } else { 160 });
            let t1 = Instant::now();
            while gen < 160 {
                if engine.is_eos(ct) { break; }
                let td0 = Instant::now();
                let avail_c = engine.max_ctx.saturating_sub(engine.pos + 1);
                let suf_cap = max_lin.min(avail_c).saturating_sub(1);
                let mut used_suf = false;
                let prop = if ds.has_tap_ring() {
                    if let Some(sp) = ds.propose_suffix(ct, suf_cap, 2) {
                        used_suf = true;
                        sp
                    } else {
                        let mut dp = ds.draft_tree_seq(0, ct, &mut engine, Some(win_k))?;
                        let before_n = dp.tokens.len();
                        ds.try_graft_suffix(&mut dp, None, &suf_stats, avail_c, max_lin.min(avail_c));
                        if dp.tokens.len() > before_n {
                            used_suf = true;
                        }
                        dp
                    }
                } else if let Some(sp) = ds.propose_suffix_adaptive(ct, None, &suf_stats, suf_cap) {
                    used_suf = true;
                    sp
                } else {
                    let mut dp = ds.draft_tree_seq(0, ct, &mut engine, Some(win_k))?;
                    let before_n = dp.tokens.len();
                    ds.try_graft_suffix(&mut dp, None, &suf_stats, avail_c, max_lin.min(avail_c));
                    if dp.tokens.len() > before_n {
                        used_suf = true;
                    }
                    dp
                };
                d_ms += td0.elapsed().as_secs_f64() * 1000.0;
                let pos0 = engine.pos;
                let tv0 = Instant::now();
                let preds = engine.verify_ubtree(&prop.tokens, &prop.parents, &prop.depths, &prop.anc, &[])?;
                v_ms += tv0.elapsed().as_secs_f64() * 1000.0;
                let mut path: Vec<i32> = Vec::with_capacity(prop.tokens.len());
                let mut obs: Vec<i32> = Vec::with_capacity(prop.tokens.len());
                let mut cur = 0usize;
                path.push(0);
                let next_tok;
                loop {
                    let pred = preds[cur];
                    if engine.is_eos(pred) {
                        next_tok = pred;
                        break;
                    }
                    if let Some(ch) = (1..prop.tokens.len()).find(|&c| prop.parents[c] == cur as i32 && prop.tokens[c] == pred) {
                        path.push(ch as i32);
                        obs.push(prop.tokens[ch]);
                        cur = ch;
                    } else {
                        next_tok = pred;
                        break;
                    }
                }
                let tc0 = Instant::now();
                engine.commit_ubtree_async(&path)?;
                ds.inject_ring_accepted_dev(0, &engine, &path, pos0)?;
                if used_suf {
                    ds.observe_suffix_verdict(&mut suf_stats, path.len().saturating_sub(1));
                }
                obs.push(next_tok);
                ds.observe_tokens(&obs);
                c_ms += tc0.elapsed().as_secs_f64() * 1000.0;
                gen += path.len();
                rounds += 1;
                ct = next_tok;
            }
            engine.sync_stream();
            let dt = t1.elapsed().as_secs_f64();
            let tps = gen as f64 / dt.max(1e-9);
            let speedup = tps / tg128_tps.max(1e-6);
            let avg_acc = gen as f64 / rounds.max(1) as f64;
            let r_f = rounds.max(1) as f64;
            println!(
                "| Single-User {} ({} K={}) | {:.1} tok/s ({:.2}x) | emit={:.2}, draft={:.2}ms, verify={:.2}ms, commit={:.2}ms |",
                label,
                ds.mode_label(),
                win_k,
                tps,
                speedup,
                avg_acc,
                d_ms / r_f,
                v_ms / r_f,
                c_ms / r_f
            );
        }
    }

    if let Some(ref mut dr) = ubt {
        let n_nodes = if opts.ubtree_nodes >= 2 { opts.ubtree_nodes } else { dr.default_tree_nodes };
        let parity_p = format_prompt_for_arch(
            arch,
            &[ChatMessage { role: "user".into(), content: json!("Write a Python function to compute Fibonacci numbers iteratively."), tool_calls: None, tool_call_id: None, name: None, reasoning_content: None }],
            opts.thinking,
        );
        let pids: Vec<i32> = tokenizer.encode(parity_p, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
        let parity_n = 64usize;
        engine.reset();
        let mut ar_toks = Vec::with_capacity(parity_n);
        let mut ct = engine.prefill(&pids)?;
        for _ in 0..parity_n {
            ar_toks.push(ct);
            if engine.is_eos(ct) { break; }
            ct = engine.step(ct)?;
        }

        engine.reset();
        dr.reset();
        let mut ub_toks = Vec::with_capacity(parity_n);
        let (mut ct, feats0) = engine.prefill_with_capture(&pids, &dr.target_layer_ids)?;
        dr.inject_context(&feats0, 0, pids.len())?;
        while ub_toks.len() < ar_toks.len() {
            let prop = dr.draft_tree(ct, &mut engine, n_nodes)?;
            let pos0 = engine.pos;
            let preds = engine.verify_ubtree(&prop.tokens, &prop.parents, &prop.depths, &prop.anc, &dr.target_layer_ids)?;
            let mut path: Vec<i32> = Vec::with_capacity(dr.block_size);
            let mut cur = 0usize;
            path.push(0);
            let last_pred;
            loop {
                ub_toks.push(prop.tokens[cur]);
                if ub_toks.len() >= ar_toks.len() || engine.is_eos(prop.tokens[cur]) {
                    last_pred = preds[cur];
                    break;
                }
                let pred = preds[cur];
                if let Some(ch) = (1..prop.tokens.len()).find(|&c| prop.parents[c] == cur as i32 && prop.tokens[c] == pred) {
                    path.push(ch as i32);
                    cur = ch;
                } else {
                    last_pred = pred;
                    break;
                }
            }
            engine.commit_ubtree_async(&path)?;
            dr.inject_accepted_path_dev(&engine, &path, pos0)?;
            engine.sync_stream();
            ct = last_pred;
        }
        let mut exact_match = 0usize;
        for (a, b) in ar_toks.iter().zip(ub_toks.iter()) {
            if a == b { exact_match += 1; } else { break; }
        }
        let dr_tag = if dr.is_pure_dflash { "DFlash" } else { "UBTree" };
        println!(
            "| Greedy Parity (AR vs {dr_tag}) | {}/{} exact | nodes={n_nodes}{} |",
            exact_match,
            ar_toks.len(),
            if exact_match < ar_toks.len() {
                format!(" (first diff @{}: ar={} ub={})", exact_match, ar_toks[exact_match], ub_toks[exact_match])
            } else {
                String::new()
            }
        );

        let mut long_code_ctx = String::from("Here is an existing Rust networking library:\n```rust\n");
        for i in 0..38 {
            long_code_ctx.push_str(&format!(
                "pub struct BufferPool{i} {{ cap: usize, used: usize }}\nimpl BufferPool{i} {{ pub fn new(cap: usize) -> Self {{ Self {{ cap, used: 0 }} }} pub fn remaining(&self) -> usize {{ self.cap - self.used }} }}\n"
            ));
        }
        long_code_ctx.push_str("```\nNow write a complete Python implementation of quicksort and mergesort with a benchmark comparing them on random arrays.");
        let ub_rewrite_src = "pub struct CachePool {\n    pub cap: usize,\n    pub used: usize,\n    pub hits: u64,\n    pub misses: u64,\n}\nimpl CachePool {\n    pub fn new(cap: usize) -> Self {\n        Self { cap, used: 0, hits: 0, misses: 0 }\n    }\n    pub fn remaining(&self) -> usize {\n        self.cap.saturating_sub(self.used)\n    }\n    pub fn alloc(&mut self, n: usize) -> bool {\n        if self.remaining() < n { return false; }\n        self.used += n;\n        self.hits += 1;\n        true\n    }\n    pub fn free(&mut self, n: usize) {\n        self.used = self.used.saturating_sub(n);\n    }\n}\n";
        let ub_rewrite_prompt = format!("Rewrite this exact Rust code with only the struct renamed to KvCachePool (keep every method identical):\n```rust\n{ub_rewrite_src}```");
        let prompts: [(&str, &str); 5] = [
            ("Code", "Show me a Python implementation of quicksort and mergesort with a benchmark comparing them on random arrays."),
            ("Code (2K ctx)", &long_code_ctx),
            ("Math", "Derive the closed-form formula for the sum of squares 1^2 + 2^2 + ... + n^2 step by step and verify for n=5."),
            ("Prose", "Explain how modern GPU memory hierarchies work, from registers to L1/L2 caches and HBM, and why memory bandwidth limits LLM decoding."),
            ("Code Rewrite (Suffix+UBTree)", &ub_rewrite_prompt),
        ];
        for (label, text) in prompts {
            let p = format_prompt_for_arch(
                arch,
                &[ChatMessage { role: "user".into(), content: json!(text), tool_calls: None, tool_call_id: None, name: None, reasoning_content: None }],
                opts.thinking,
            );
            let ids: Vec<i32> = tokenizer.encode(p, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
            engine.reset();
            dr.reset();
            let (mut ct, feats0) = engine.prefill_with_capture(&ids, &dr.target_layer_ids)?;
            dr.inject_context(&feats0, 0, ids.len())?;
            dr.index_prompt(&ids, ct);
            let mut gen = 0usize;
            let mut rounds = 0usize;
            let mut d_ms = 0.0f64;
            let mut v_ms = 0.0f64;
            let mut ci_ms = 0.0f64;
            let t1 = Instant::now();
            while gen < 160 {
                if engine.is_eos(ct) { break; }
                let td0 = Instant::now();
                let prop = if let Some(sp) = dr.propose_suffix(ct, n_nodes.max(48) - 1) {
                    sp
                } else {
                    dr.draft_tree(ct, &mut engine, n_nodes)?
                };
                d_ms += td0.elapsed().as_secs_f64() * 1000.0;
                let pos0 = engine.pos;
                let tv0 = Instant::now();
                let preds = engine.verify_ubtree(&prop.tokens, &prop.parents, &prop.depths, &prop.anc, &dr.target_layer_ids)?;
                v_ms += tv0.elapsed().as_secs_f64() * 1000.0;
                let mut path: Vec<i32> = Vec::with_capacity(dr.block_size.max(prop.tokens.len()));
                let mut obs: Vec<i32> = Vec::with_capacity(dr.block_size.max(prop.tokens.len()));
                let mut cur = 0usize;
                path.push(0);
                let last_pred;
                loop {
                    let pred = preds[cur];
                    if engine.is_eos(pred) {
                        last_pred = pred;
                        break;
                    }
                    if let Some(ch) = (1..prop.tokens.len()).find(|&c| prop.parents[c] == cur as i32 && prop.tokens[c] == pred) {
                        path.push(ch as i32);
                        obs.push(prop.tokens[ch]);
                        cur = ch;
                    } else {
                        last_pred = pred;
                        break;
                    }
                }
                let tci0 = Instant::now();
                engine.commit_ubtree_async(&path)?;
                dr.inject_accepted_path_dev(&engine, &path, pos0)?;
                obs.push(last_pred);
                dr.observe_tokens(&obs);
                ci_ms += tci0.elapsed().as_secs_f64() * 1000.0;
                ct = last_pred;
                gen += path.len();
                rounds += 1;
                if engine.is_eos(ct) { break; }
            }
            let tps = gen as f64 / t1.elapsed().as_secs_f64();
            let avg_e = gen as f64 / rounds.max(1) as f64;
            let speedup = tps / tg128_tps.max(1e-6);
            let dr_tag = if dr.is_pure_dflash { "DFlash" } else { "UBTree" };
            println!(
                "| Single-User {label} ({dr_tag} N={n_nodes}) | {:.1} tok/s ({:.2}x) | emit={:.2}, draft={:.2}ms, verify={:.2}ms, commit+inj={:.2}ms |",
                tps, speedup, avg_e, d_ms / rounds.max(1) as f64, v_ms / rounds.max(1) as f64, ci_ms / rounds.max(1) as f64
            );
        }
    }

    if let Some(ref mut md) = mtp {
        let depth = if opts.mtp_depth >= 1 { opts.mtp_depth } else { md.default_depth };
        let parity_p = format_prompt_for_arch(
            arch,
            &[ChatMessage { role: "user".into(), content: json!("Write a Python function to compute Fibonacci numbers iteratively."), tool_calls: None, tool_call_id: None, name: None, reasoning_content: None }],
            opts.thinking,
        );
        let pids: Vec<i32> = tokenizer.encode(parity_p, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
        let parity_n = 64usize;
        engine.reset();
        let mut ar_toks = Vec::with_capacity(parity_n);
        let mut ct = engine.prefill(&pids)?;
        for _ in 0..parity_n {
            ar_toks.push(ct);
            if engine.is_eos(ct) { break; }
            ct = engine.step(ct)?;
        }

        engine.reset();
        let mut mtp_toks = Vec::with_capacity(parity_n);
        let (mut ct, d_hid0) = engine.prefill_for_mtp(&pids)?;
        md.prefill_from_target(&mut engine, &pids, ct, &d_hid0)?;
        while mtp_toks.len() < ar_toks.len() {
            let drafts = md.sync_and_draft_chain(&mut engine, &[], std::ptr::null(), md.mtp_pos, depth, None)?;
            let mut chain = Vec::with_capacity(1 + drafts.len());
            chain.push(ct);
            chain.extend_from_slice(&drafts);
            let pos0 = engine.pos;
            let preds = engine.verify_mtp_chain(&chain, None)?;
            let mut n_acc = 1usize;
            for j in 0..drafts.len() {
                if preds[j] == drafts[j] { n_acc += 1; } else { break; }
            }
            for j in 0..n_acc {
                if mtp_toks.len() < ar_toks.len() {
                    mtp_toks.push(chain[j]);
                }
            }
            let last_pred = preds[n_acc - 1];
            let path: Vec<i32> = (0..n_acc as i32).collect();
            engine.commit_ubtree_async(&path)?;
            let mut next_toks = Vec::with_capacity(n_acc);
            for j in 0..(n_acc - 1) { next_toks.push(drafts[j]); }
            next_toks.push(last_pred);
            let h_ptr = engine.last_hidden_dev_ptr();
            md.sync_and_draft_chain(&mut engine, &next_toks, h_ptr, pos0, 0, None)?;
            ct = last_pred;
            if engine.is_eos(ct) { break; }
        }
        let mut exact_match = 0usize;
        for (a, b) in ar_toks.iter().zip(mtp_toks.iter()) {
            if a == b { exact_match += 1; } else { break; }
        }
        println!(
            "| Greedy Parity (AR vs MTP) | {}/{} exact | depth={depth}{} |",
            exact_match,
            ar_toks.len(),
            if exact_match < ar_toks.len() {
                format!(" (first diff @{}: ar={} mtp={})", exact_match, ar_toks[exact_match], mtp_toks[exact_match])
            } else {
                String::new()
            }
        );

        let rewrite_src = "pub struct CachePool {\n    pub cap: usize,\n    pub used: usize,\n    pub hits: u64,\n    pub misses: u64,\n}\nimpl CachePool {\n    pub fn new(cap: usize) -> Self {\n        Self { cap, used: 0, hits: 0, misses: 0 }\n    }\n    pub fn remaining(&self) -> usize {\n        self.cap.saturating_sub(self.used)\n    }\n    pub fn alloc(&mut self, n: usize) -> bool {\n        if self.remaining() < n { return false; }\n        self.used += n;\n        self.hits += 1;\n        true\n    }\n    pub fn free(&mut self, n: usize) {\n        self.used = self.used.saturating_sub(n);\n    }\n}\n";
        let rewrite_prompt = format!("Rewrite this exact Rust code with only the struct renamed to KvCachePool (keep every method identical):\n```rust\n{rewrite_src}```");
        let bench_cases: [(&str, &str, Option<(f32, i32, f32, f32)>); 5] = [
            ("Code", "Show me a Python implementation of quicksort and mergesort with a benchmark comparing them on random arrays.", None),
            ("Math", "Derive the closed-form formula for the sum of squares 1^2 + 2^2 + ... + n^2 step by step and verify for n=5.", None),
            ("Prose", "Explain how modern GPU memory hierarchies work, from registers to L1/L2 caches and HBM, and why memory bandwidth limits LLM decoding.", None),
            ("Code Rewrite (Suffix+MTP)", &rewrite_prompt, None),
            ("Code Sampled (T=1.0, k=20, p=0.95)", "Show me a Python implementation of quicksort and mergesort with a benchmark comparing them on random arrays.", Some((1.0, 20, 0.95, 0.0))),
        ];
        for (label, text, scfg) in bench_cases {
            let p = format_prompt_for_arch(
                arch,
                &[ChatMessage { role: "user".into(), content: json!(text), tool_calls: None, tool_call_id: None, name: None, reasoning_content: None }],
                opts.thinking,
            );
            let ids: Vec<i32> = tokenizer.encode(p, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
            engine.reset();
            let (mut ct, d_hid0) = engine.prefill_for_mtp(&ids)?;
            md.prefill_from_target(&mut engine, &ids, ct, &d_hid0)?;
            let mut gen = 0usize;
            let mut rounds = 0usize;
            let mut d_ms = 0.0f64;
            let mut v_ms = 0.0f64;
            let mut s_ms = 0.0f64;
            let mut seed = 1337u64;
            let t1 = Instant::now();
            while gen < 160 {
                if engine.is_eos(ct) { break; }
                let td0 = Instant::now();
                let step_s = scfg.map(|(t, k, p, mp)| {
                    seed = seed.wrapping_add(17);
                    (t, k, p, mp, seed)
                });
                let suf_cap = engine.max_ctx.saturating_sub(engine.pos + 1).min(127);
                let drafts = if let Some(suf) = md.propose_suffix(depth.max(suf_cap)) {
                    suf
                } else {
                    md.sync_and_draft_chain(&mut engine, &[], std::ptr::null(), md.mtp_pos, depth, step_s)?
                };
                d_ms += td0.elapsed().as_secs_f64() * 1000.0;
                let mut chain = Vec::with_capacity(1 + drafts.len());
                chain.push(ct);
                chain.extend_from_slice(&drafts);
                let pos0 = engine.pos;
                let tv0 = Instant::now();
                let preds = engine.verify_mtp_chain(&chain, step_s)?;
                v_ms += tv0.elapsed().as_secs_f64() * 1000.0;
                let mut n_acc = 1usize;
                for j in 0..drafts.len() {
                    if preds[j] == drafts[j] && !engine.is_eos(preds[j]) {
                        n_acc += 1;
                    } else {
                        break;
                    }
                }
                let last_pred = preds[n_acc - 1];
                let ts0 = Instant::now();
                let path: Vec<i32> = (0..n_acc as i32).collect();
                engine.commit_ubtree_async(&path)?;
                let mut next_toks = Vec::with_capacity(n_acc);
                for j in 0..(n_acc - 1) { next_toks.push(drafts[j]); }
                next_toks.push(last_pred);
                md.observe_tokens(&next_toks);
                let h_ptr = engine.last_hidden_dev_ptr();
                md.sync_and_draft_chain(&mut engine, &next_toks, h_ptr, pos0, 0, None)?;
                s_ms += ts0.elapsed().as_secs_f64() * 1000.0;
                ct = last_pred;
                gen += n_acc;
                rounds += 1;
                if engine.is_eos(ct) { break; }
            }
            let tps = gen as f64 / t1.elapsed().as_secs_f64();
            let avg_e = gen as f64 / rounds.max(1) as f64;
            let speedup = tps / tg128_tps.max(1e-6);
            println!(
                "| Single-User {label} (MTP K={depth}) | {:.1} tok/s ({:.2}x) | emit={:.2}, draft={:.2}ms, verify={:.2}ms, sync={:.2}ms |",
                tps, speedup, avg_e, d_ms / rounds.max(1) as f64, v_ms / rounds.max(1) as f64, s_ms / rounds.max(1) as f64
            );
        }
    }

    if ubt.is_none() && mtp.is_none() && spec_mode == "suffix" {
        let rewrite_src = "pub struct CachePool {\n    pub cap: usize,\n    pub used: usize,\n    pub hits: u64,\n    pub misses: u64,\n}\nimpl CachePool {\n    pub fn new(cap: usize) -> Self {\n        Self { cap, used: 0, hits: 0, misses: 0 }\n    }\n    pub fn remaining(&self) -> usize {\n        self.cap.saturating_sub(self.used)\n    }\n    pub fn alloc(&mut self, n: usize) -> bool {\n        if self.remaining() < n { return false; }\n        self.used += n;\n        self.hits += 1;\n        true\n    }\n    pub fn free(&mut self, n: usize) {\n        self.used = self.used.saturating_sub(n);\n    }\n}\n";
        let rewrite_prompt = format!("Rewrite this exact Rust code with only the struct renamed to KvCachePool (keep every method identical):\n```rust\n{rewrite_src}```");
        let parity_p = format_prompt_for_arch(
            arch,
            &[ChatMessage { role: "user".into(), content: json!(rewrite_prompt), tool_calls: None, tool_call_id: None, name: None, reasoning_content: None }],
            opts.thinking,
        );
        let pids: Vec<i32> = tokenizer.encode(parity_p, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
        let parity_n = 64usize;
        engine.reset();
        let mut ar_toks = Vec::with_capacity(parity_n);
        let mut ct = engine.prefill(&pids)?;
        for _ in 0..parity_n {
            ar_toks.push(ct);
            if engine.is_eos(ct) { break; }
            ct = engine.step(ct)?;
        }

        engine.reset();
        let mut sf_toks = Vec::with_capacity(parity_n);
        let mut ct = engine.prefill(&pids)?;
        let mut si = SuffixIndex::new();
        si.index_prompt(&pids);
        si.push(ct);
        while sf_toks.len() < ar_toks.len() {
            let cap = engine.max_ctx.saturating_sub(engine.pos + 1).min(127);
            if let Some(drafts) = si.propose(cap) {
                let mut chain = Vec::with_capacity(1 + drafts.len());
                chain.push(ct);
                chain.extend_from_slice(&drafts);
                let preds = engine.verify_mtp_chain(&chain, None)?;
                let mut n_acc = 1usize;
                for j in 0..drafts.len() {
                    if preds[j] == drafts[j] { n_acc += 1; } else { break; }
                }
                for j in 0..n_acc {
                    if sf_toks.len() < ar_toks.len() {
                        sf_toks.push(chain[j]);
                    }
                }
                let last_pred = preds[n_acc - 1];
                let path: Vec<i32> = (0..n_acc as i32).collect();
                engine.commit_ubtree_async(&path)?;
                engine.sync_stream();
                for j in 0..(n_acc - 1) { si.push(drafts[j]); }
                si.push(last_pred);
                ct = last_pred;
                if engine.is_eos(ct) { break; }
            } else {
                sf_toks.push(ct);
                if sf_toks.len() >= ar_toks.len() || engine.is_eos(ct) { break; }
                ct = engine.step(ct)?;
                si.push(ct);
            }
        }
        let mut exact_match = 0usize;
        for (a, b) in ar_toks.iter().zip(sf_toks.iter()) {
            if a == b { exact_match += 1; } else { break; }
        }
        println!(
            "| Greedy Parity (AR vs SuffixSpec) | {}/{} exact | zero-weight suffix |",
            exact_match,
            ar_toks.len()
        );

        let sf_cases: [(&str, &str); 2] = [
            ("Code Rewrite", &rewrite_prompt),
            ("Code", "Show me a Python implementation of quicksort and mergesort with a benchmark comparing them on random arrays."),
        ];
        for (label, text) in sf_cases {
            let p = format_prompt_for_arch(
                arch,
                &[ChatMessage { role: "user".into(), content: json!(text), tool_calls: None, tool_call_id: None, name: None, reasoning_content: None }],
                opts.thinking,
            );
            let ids: Vec<i32> = tokenizer.encode(p, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
            engine.reset();
            let mut ct = engine.prefill(&ids)?;
            let mut si = SuffixIndex::new();
            si.index_prompt(&ids);
            si.push(ct);
            let mut gen = 0usize;
            let mut rounds = 0usize;
            let mut hits = 0usize;
            let t1 = Instant::now();
            while gen < 160 {
                if engine.is_eos(ct) { break; }
                let cap = engine.max_ctx.saturating_sub(engine.pos + 1).min(127);
                if let Some(drafts) = si.propose(cap) {
                    let mut chain = Vec::with_capacity(1 + drafts.len());
                    chain.push(ct);
                    chain.extend_from_slice(&drafts);
                    let preds = engine.verify_mtp_chain(&chain, None)?;
                    let mut n_acc = 1usize;
                    for j in 0..drafts.len() {
                        if preds[j] == drafts[j] && !engine.is_eos(preds[j]) {
                            n_acc += 1;
                        } else {
                            break;
                        }
                    }
                    let last_pred = preds[n_acc - 1];
                    let path: Vec<i32> = (0..n_acc as i32).collect();
                    engine.commit_ubtree_async(&path)?;
                    engine.sync_stream();
                    for j in 0..(n_acc - 1) { si.push(drafts[j]); }
                    si.push(last_pred);
                    ct = last_pred;
                    gen += n_acc;
                    rounds += 1;
                    hits += 1;
                } else {
                    ct = engine.step(ct)?;
                    si.push(ct);
                    gen += 1;
                    rounds += 1;
                }
            }
            let tps = gen as f64 / t1.elapsed().as_secs_f64();
            let avg_e = gen as f64 / rounds.max(1) as f64;
            let speedup = tps / tg128_tps.max(1e-6);
            println!(
                "| Single-User {label} (SuffixSpec) | {:.1} tok/s ({:.2}x) | emit={:.2}, suffix_hits={hits}/{rounds} |",
                tps, speedup, avg_e
            );
        }
    }
    let max_m = engine.enable_multi(8)?;
    if max_m >= 4 {
        let mp = format_prompt_for_arch(
            arch,
            &[ChatMessage { role: "user".into(), content: json!("Show me a Python implementation of quicksort and mergesort."), tool_calls: None, tool_call_id: None, name: None, reasoning_content: None }],
            opts.thinking,
        );
        let mids: Vec<i32> = tokenizer.encode(mp, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
        for &b in &[4usize, 8usize] {
            if b > max_m { continue; }
            let seqs: Vec<usize> = (0..b).collect();
            let mut cur = vec![0i32; b];
            for u in 0..b {
                engine.reset_seq(u);
                cur[u] = engine.prefill_seq(u, &mids)?;
            }
            let _ = engine.step_multi(&seqs, &cur)?;
            let steps = 64usize;
            let t1 = Instant::now();
            for _ in 0..steps {
                cur = engine.step_multi(&seqs, &cur)?;
            }
            let tot = b * steps;
            let agg = tot as f64 / t1.elapsed().as_secs_f64();
            let per_u = agg / b as f64;
            println!("| Multi-User B={b} (Continuous Batching) | {:.1} agg tok/s | {:.1} tok/s/user (ITL {:.1}ms) |", agg, per_u, 1000.0 / per_u);

            if let Some(ref mut ds) = ds_drafter {
                let win_k = if opts.dstreamer_window >= 2 { opts.dstreamer_window } else { ds.window_size() };
                let env_mk = std::env::var("RAD_DSTREAMER_MULTI_K").ok().and_then(|s| s.parse::<usize>().ok());
                let default_mk = if ds.has_tap_ring() {
                    if engine.cfg.n_expert > 0 {
                        if b >= 8 { win_k.min(4) } else { win_k.min(6) }
                    } else {
                        if b >= 8 { win_k.min(6) } else { win_k.min(8) }
                    }
                } else if engine.cfg.n_expert > 0 && b >= 4 {
                    win_k.min(2)
                } else {
                    win_k.min(8)
                };
                let mk = env_mk.unwrap_or(default_mk).min(ds.cfg.n_mask).max(2);
                let mut cur_s = vec![0i32; b];
                for u in 0..b {
                    engine.reset_seq(u);
                    ds.reset_ring_seq(u);
                    let (t0, m_feats, m_start) = engine.prefill_tail_capture_seq(u, &mids, ds.tap_ring_window())?;
                    if ds.has_tap_ring() {
                        ds.inject_ring_taps_seq(u, &engine, &m_feats, m_start, mids.len() - m_start)?;
                    }
                    cur_s[u] = t0;
                }
                let mut tot_s = 0usize;
                let mut rds_s = 0usize;
                let t2 = Instant::now();
                let target_toks = b * 96;
                while tot_s < target_toks {
                    let pos0s: Vec<usize> = seqs.iter().map(|&sq| engine.seq_pos(sq)).collect();
                    let chains = ds.draft_multi(&seqs, &cur_s, &mut engine, mk)?;
                    let mut offsets = Vec::with_capacity(b);
                    let mut off = 0usize;
                    for ch in &chains {
                        offsets.push(off);
                        off += ch.len();
                    }
                    let sample_none = vec![None; b];
                    let preds = engine.verify_multi_chains(&seqs, &chains, &[], &sample_none)?;
                    let mut acc_lens = Vec::with_capacity(b);
                    let mut acc_tokens: Vec<Vec<i32>> = Vec::with_capacity(b);
                    for u in 0..b {
                        let (n_e, nxt) = rad_core::dstreamer::verify_accept_chain_greedy(&chains[u], &preds[u]);
                        acc_lens.push(n_e);
                        acc_tokens.push(chains[u][..n_e].to_vec());
                        cur_s[u] = nxt;
                        tot_s += n_e;
                    }
                    engine.commit_multi_chains_async(&seqs, &offsets, &acc_lens, &acc_tokens)?;
                    ds.inject_ring_accepted_multi_dev(&engine, &seqs, &offsets, &acc_lens, &pos0s)?;
                    rds_s += 1;
                }
                engine.sync_stream();
                let agg_s = tot_s as f64 / t2.elapsed().as_secs_f64();
                let per_us = agg_s / b as f64;
                let avg_u = tot_s as f64 / (rds_s.max(1) * b) as f64;
                let kv_tag = if ds.has_tap_ring() {
                    format!("{}KB fixed ring", ds.extra_kv_bytes() / 1024)
                } else {
                    "0B draft KV".to_string()
                };
                println!(
                    "| Multi-User B={b} ({} Spec, {kv_tag}) | {:.1} agg tok/s ({:.2}x vs AR) | {:.1} tok/s/user, avg_acc={:.2}/K={mk} |",
                    ds.mode_label(),
                    agg_s,
                    agg_s / agg.max(1e-6),
                    per_us,
                    avg_u
                );
            }
        }
    }
    Ok(())
}

pub(crate) fn run_bench(opts: &CliOpts, tok_path: &str) -> anyhow::Result<()> {
    let arch = detect_arch(&opts.model);
    if arch != ArchKind::Inkling2 {
        return run_bench_standard(opts, tok_path, arch);
    }
    println!("RAD Benchmark Suite (v{})", env!("CARGO_PKG_VERSION"));
    let t0 = Instant::now();
    let tokenizer = load_tokenizer_auto(tok_path)?;
    let max_seqs = if opts.ctx > 32768 {
        opts.max_seqs.max(1)
    } else if opts.ctx > 8192 {
        opts.max_seqs.max(4)
    } else {
        opts.max_seqs.max(16)
    };
    let mut engine = InklingEngine::load_multi(Path::new(&opts.model), opts.ctx.max(4096), max_seqs)?;
    engine.capture_decode_graph()?;
    let mut drafter = load_drafter(opts, &mut engine, max_seqs.min(16))?;
    let load_s = t0.elapsed().as_secs_f64();
    let spec_mode = drafter.as_ref().map(|d| d.mode_name()).unwrap_or("none");
    println!("Loaded model in {:.2}s (spec={spec_mode}, ctx={}, max_seqs={max_seqs})", load_s, opts.ctx);
    println!();

    let short_p = format_prompt(
        &[ChatMessage { role: "user".into(), content: json!("Explain GPU memory bandwidth in one paragraph."), tool_calls: None, tool_call_id: None, name: None, reasoning_content: None }],
        false,
    );
    let short_ids: Vec<i32> = tokenizer.encode(short_p, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
    engine.reset_seq(0)?;
    let _ = engine.prefill_tokens_seq(0, &short_ids)?;
    let mut ttft_runs = Vec::new();
    let mut cur_tok = 0i32;
    for _ in 0..3 {
        engine.reset_seq(0)?;
        let ts = Instant::now();
        cur_tok = engine.prefill_tokens_seq(0, &short_ids)?;
        ttft_runs.push(ts.elapsed().as_secs_f64() * 1000.0);
    }
    let (ttft_ms, ttft_sd) = mean_std(&ttft_runs);

    let dec_n = 128usize;
    let mut tg128_runs = Vec::new();
    for _ in 0..3 {
        engine.reset_seq(0)?;
        let mut ct = engine.prefill_tokens_seq(0, &short_ids)?;
        let td = Instant::now();
        for _ in 0..dec_n {
            ct = engine.step(ct)?;
        }
        let _ = ct;
        tg128_runs.push(dec_n as f64 / td.elapsed().as_secs_f64());
    }
    let (tg128_tps, tg128_sd) = mean_std(&tg128_runs);

    let long_chunk = "Modern GPU architectures execute thousands of lightweight threads in parallel across SIMD wavefronts while hiding global HBM latency with large register files, shared local data store memory, and multi-level caches. ";
    let mut long_text = String::from("Summarize the following technical notes:\n");
    for _ in 0..80 {
        long_text.push_str(long_chunk);
    }
    let long_p = format_prompt(
        &[ChatMessage { role: "user".into(), content: json!(long_text), tool_calls: None, tool_call_id: None, name: None, reasoning_content: None }],
        false,
    );
    let base_ids: Vec<i32> = tokenizer.encode(long_p, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
    let pp512_ids = &base_ids[..512.min(base_ids.len())];
    let pp2048_ids = &base_ids[..2048.min(base_ids.len())];

    engine.reset_seq(0)?;
    let _ = engine.prefill_tokens_seq(0, pp512_ids)?;
    let mut pp512_runs = Vec::new();
    for _ in 0..3 {
        engine.reset_seq(0)?;
        let tpp = Instant::now();
        let _ = engine.prefill_tokens_seq(0, pp512_ids)?;
        pp512_runs.push(pp512_ids.len() as f64 / tpp.elapsed().as_secs_f64());
    }
    let (pp512_tps, pp512_sd) = mean_std(&pp512_runs);

    engine.reset_seq(0)?;
    let _ = engine.prefill_tokens_seq(0, pp2048_ids)?;
    let mut pp2048_runs = Vec::new();
    let mut last_d2048 = 0i32;
    for _ in 0..3 {
        engine.reset_seq(0)?;
        let tpp = Instant::now();
        last_d2048 = engine.prefill_tokens_seq(0, pp2048_ids)?;
        pp2048_runs.push(pp2048_ids.len() as f64 / tpp.elapsed().as_secs_f64());
    }
    let (pp2048_tps, pp2048_sd) = mean_std(&pp2048_runs);

    let td2k = Instant::now();
    let mut ct2k = last_d2048;
    for _ in 0..dec_n {
        ct2k = engine.step(ct2k)?;
    }
    let _ = ct2k;
    let tg128_d2048_tps = dec_n as f64 / td2k.elapsed().as_secs_f64();

    let mut pp2048_spec_tps = 0.0f64;
    let mut pp2048_spec_sd = 0.0f64;
    if let Some(ref mut d) = drafter {
        engine.reset_seq(0)?;
        d.reset_seq(0);
        let _ = prefill_with_drafter(&mut engine, 0, pp2048_ids, &[], None, Some(d), None)?;
        let mut s_runs = Vec::new();
        for _ in 0..3 {
            engine.reset_seq(0)?;
            d.reset_seq(0);
            let tps = Instant::now();
            let _ = prefill_with_drafter(&mut engine, 0, pp2048_ids, &[], None, Some(d), None)?;
            s_runs.push(pp2048_ids.len() as f64 / tps.elapsed().as_secs_f64());
        }
        let (m, s) = mean_std(&s_runs);
        pp2048_spec_tps = m;
        pp2048_spec_sd = s;
    }

    let _ = cur_tok;
    println!("| Benchmark | Result | Details |");
    println!("| --- | --- | --- |");
    println!("| Cold Load | {:.2} s | spec={spec_mode}, hipGraph captured |", load_s);
    println!("| Short Prompt TTFT | {:.1} ± {:.1} ms | {} tokens (3 runs) |", ttft_ms, ttft_sd, short_ids.len());
    println!("| pp512 (No-Spec) | {:.1} ± {:.1} tok/s | {} tokens, llama-bench parity (3 runs) |", pp512_tps, pp512_sd, pp512_ids.len());
    println!("| pp2048 (No-Spec) | {:.1} ± {:.1} tok/s | {} tokens, llama-bench parity (3 runs) |", pp2048_tps, pp2048_sd, pp2048_ids.len());
    if pp2048_spec_tps > 0.0 {
        println!("| pp2048 ({spec_mode}) | {:.1} ± {:.1} tok/s | {} tokens, batched feature inject (3 runs) |", pp2048_spec_tps, pp2048_spec_sd, pp2048_ids.len());
    }
    println!("| tg128 (No-Spec) | {:.1} ± {:.1} tok/s | B=1 hipGraph, d=0 (3 runs) |", tg128_tps, tg128_sd);
    println!("| tg128 @ d=2048 (No-Spec) | {:.1} tok/s | B=1 hipGraph, 2K KV depth |", tg128_d2048_tps);

    if let Some(ref mut d) = drafter {
        let k_len = d.spec_k();
        let mut long_code_ctx = String::from("Here is an existing Rust networking library:\n```rust\n");
        for i in 0..38 {
            long_code_ctx.push_str(&format!(
                "pub struct BufferPool{i} {{ cap: usize, used: usize }}\nimpl BufferPool{i} {{ pub fn new(cap: usize) -> Self {{ Self {{ cap, used: 0 }} }} pub fn remaining(&self) -> usize {{ self.cap - self.used }} }}\n"
            ));
        }
        long_code_ctx.push_str("```\nNow write a complete Python implementation of quicksort and mergesort with a benchmark comparing them on random arrays.");
        let prompts: [(&str, &str); 4] = [
            ("Code", "Show me a Python implementation of quicksort and mergesort with a benchmark comparing them on random arrays."),
            ("Code (2K ctx)", &long_code_ctx),
            ("Math", "Derive the closed-form formula for the sum of squares 1^2 + 2^2 + ... + n^2 step by step and verify for n=5."),
            ("Prose", "Explain how modern GPU memory hierarchies work, from registers to L1/L2 caches and HBM, and why memory bandwidth limits LLM decoding."),
        ];
        for (label, text) in prompts {
            let p = format_prompt(&[ChatMessage { role: "user".into(), content: json!(text), tool_calls: None, tool_call_id: None, name: None, reasoning_content: None }], false);
            let ids: Vec<i32> = tokenizer.encode(p, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
            engine.reset_seq(0)?;
            d.reset_seq(0);
            let (mut ct, _, _) = prefill_with_drafter(&mut engine, 0, &ids, &[], None, Some(d), None)?;
            let mut gen = 0usize;
            let mut rounds = 0usize;
            let mut d_ms = 0.0f64;
            let mut v_ms = 0.0f64;
            let mut i_ms = 0.0f64;
            let t1 = Instant::now();
            let use_tree = d.tree_b() >= 2;
            while gen < 160 {
                if use_tree {
                    let pos0 = engine.seq_pos[0];
                    let tv0 = Instant::now();
                    let (tree_toks, tree_par, preds) = d.draft_and_verify_tree_seq(0, ct, &mut engine, k_len)?;
                    v_ms += tv0.elapsed().as_secs_f64() * 1000.0;
                    let tb = tree_toks.len();
                    let mut path: Vec<i32> = Vec::with_capacity(k_len);
                    let mut cur = 0usize;
                    path.push(0);
                    let last_pred;
                    loop {
                        let pred = preds[cur];
                        if pred == 200006 || pred == 200008 {
                            last_pred = pred;
                            break;
                        }
                        if let Some(ch) = (1..tb).find(|&c| tree_par[c] == cur as i32 && tree_toks[c] == pred) {
                            path.push(ch as i32);
                            cur = ch;
                        } else {
                            last_pred = pred;
                            break;
                        }
                    }
                    let ds = d.stream_opt().unwrap_or(std::ptr::null_mut());
                    engine.commit_tree_seq_on(0, pos0, &path, ds)?;
                    let ti0 = Instant::now();
                    d.inject_tree_seq_async(0, &engine, &path, pos0)?;
                    i_ms += ti0.elapsed().as_secs_f64() * 1000.0;
                    ct = last_pred;
                    gen += path.len();
                    rounds += 1;
                    if ct == 200006 || ct == 200008 { break; }
                    continue;
                }
                let _ = use_tree;
                let td0 = Instant::now();
                let draft = d.draft(ct, &engine, k_len)?;
                d_ms += td0.elapsed().as_secs_f64() * 1000.0;
                let pos0 = engine.pos;
                let tv0 = Instant::now();
                let preds = engine.verify_batch(&draft)?;
                v_ms += tv0.elapsed().as_secs_f64() * 1000.0;
                let mut n_acc = 1usize;
                for j in 0..(k_len - 1) {
                    if preds[j] == draft[j + 1] { n_acc += 1; } else { break; }
                }
                engine.rewind_verify_to(n_acc, k_len)?;
                engine.seq_pos[0] = engine.pos;
                let ti0 = Instant::now();
                d.inject_batch_seq_async(0, &engine, 0, pos0, n_acc)?;
                i_ms += ti0.elapsed().as_secs_f64() * 1000.0;
                ct = preds[n_acc - 1];
                gen += n_acc;
                rounds += 1;
                if ct == 200006 || ct == 200008 { break; }
            }
            let tps = gen as f64 / t1.elapsed().as_secs_f64();
            let avg_e = gen as f64 / rounds.max(1) as f64;
            println!(
                "| Single-User {label} ({spec_mode} K={k_len}) | {:.1} tok/s | emit={:.2}, draft={:.2}ms, verify={:.2}ms, inject={:.2}ms |",
                tps, avg_e, d_ms / rounds as f64, v_ms / rounds as f64, i_ms / rounds as f64
            );
        }

        for &b in &[4usize, 8usize, 16usize] {
            if b <= d.max_seqs() {
                let mk = if b * d.spec_k() <= engine.multi_verify_cap { d.spec_k() } else { 4usize };
                let code_p = format_prompt(
                    &[ChatMessage { role: "user".into(), content: json!("Show me a Python implementation of quicksort and mergesort."), tool_calls: None, tool_call_id: None, name: None, reasoning_content: None }],
                    false,
                );
                let ids: Vec<i32> = tokenizer.encode(code_p, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
                let seq_ids: Vec<i32> = (0..b as i32).collect();
                let mut cur = vec![0i32; b];
                for u in 0..b {
                    engine.reset_seq(u)?;
                    d.reset_seq(u);
                    let (t, _, _) = prefill_with_drafter(&mut engine, u, &ids, &[], None, Some(d), None)?;
                    cur[u] = t;
                }
                let _ = d.draft_multi(&seq_ids, &cur, &engine, mk)?;
                let mut tot = 0usize;
                let t1 = Instant::now();
                while tot < b * 80 {
                    let pos0: Vec<i32> = (0..b).map(|u| engine.seq_pos[u]).collect();
                    let (drafts, preds) = d.draft_and_verify_multi(&seq_ids, &cur, &mut engine, mk)?;
                    let mut emits = vec![0usize; b];
                    for u in 0..b {
                        let mut n_acc = 1usize;
                        for j in 0..(mk - 1) {
                            if preds[u][j] == drafts[u][j + 1] { n_acc += 1; } else { break; }
                        }
                        emits[u] = n_acc;
                        cur[u] = preds[u][n_acc - 1];
                        tot += n_acc;
                    }
                    if let Some(ds) = d.stream_opt() {
                        engine.rewind_verify_multi_on(&seq_ids, &emits, mk, ds, cfg!(not(target_os = "macos")))?;
                    } else {
                        engine.rewind_verify_multi(&seq_ids, &emits, mk)?;
                    }
                    d.inject_multi_async(&seq_ids, &engine, mk, &pos0, &emits)?;
                }
                d.sync();
                let agg = tot as f64 / t1.elapsed().as_secs_f64();
                let per_u = agg / b as f64;
                println!("| Multi-User B={b} ({spec_mode} K={mk}) | {:.1} agg tok/s | {:.1} tok/s/user (ITL {:.1}ms) |", agg, per_u, 1000.0 / per_u);

                let hk_max = (engine.multi_verify_cap / b).min(128);
                if hk_max >= 16 {
                    let edit_txt = "pub struct KvCachePool {\n    pub blocks: Vec<KvBlock>,\n    pub free_list: Vec<usize>,\n    pub block_size: usize,\n    pub max_blocks: usize,\n    pub hits: u64,\n    pub misses: u64,\n}\nimpl KvCachePool {\n    pub fn with_capacity(max_blocks: usize, block_size: usize) -> Self {\n        let mut blocks = Vec::with_capacity(max_blocks);\n        let mut free_list = Vec::with_capacity(max_blocks);\n        for i in 0..max_blocks {\n            blocks.push(KvBlock::new(i));\n            free_list.push(max_blocks - 1 - i);\n        }\n        Self { blocks, free_list, block_size, max_blocks, hits: 0, misses: 0 }\n    }\n    pub fn alloc_block(&mut self) -> Option<usize> {\n        let id = self.free_list.pop()?;\n        self.blocks[id].ref_count = 1;\n        self.blocks[id].dirty = true;\n        Some(id)\n    }\n    pub fn free_block(&mut self, id: usize) {\n        if id < self.blocks.len() && self.blocks[id].release() {\n            self.blocks[id].dirty = false;\n            self.free_list.push(id);\n        }\n    }\n    pub fn used_blocks(&self) -> usize {\n        self.max_blocks.saturating_sub(self.free_list.len())\n    }\n    pub fn free_blocks(&self) -> usize {\n        self.free_list.len()\n    }\n    pub fn utilization(&self) -> f64 {\n        if self.max_blocks == 0 { 0.0 } else { self.used_blocks() as f64 / self.max_blocks as f64 }\n    }\n}\n";
                    let hp = format_prompt(
                        &[ChatMessage { role: "user".into(), content: json!(format!("Output ONLY the exact `KvCachePool` struct and `impl KvCachePool` code verbatim (no markdown fences, no commentary):\n{edit_txt}")), tool_calls: None, tool_call_id: None, name: None, reasoning_content: None }],
                        false,
                    );
                    let hids: Vec<i32> = tokenizer.encode(hp, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
                    let mut hcur = vec![0i32; b];
                    for u in 0..b {
                        engine.reset_seq(u)?;
                        d.reset_seq(u);
                        let (t, _, _) = prefill_with_drafter(&mut engine, u, &hids, &[], None, Some(d), None)?;
                        hcur[u] = t;
                    }
                    let warm_d: Vec<Vec<i32>> = (0..b).map(|u| vec![hcur[u]; hk_max]).collect();
                    let _ = engine.verify_multi(&seq_ids, &warm_d)?;
                    for u in 0..b {
                        engine.reset_seq(u)?;
                        d.reset_seq(u);
                        let (t, _, _) = prefill_with_drafter(&mut engine, u, &hids, &[], None, Some(d), None)?;
                        hcur[u] = t;
                    }
                    let mut htot = 0usize;
                    let ht0 = Instant::now();
                    let mut hrounds = 0usize;
                    while htot < b * 240 && hrounds < 40 {
                        let mut cands: Vec<Vec<i32>> = Vec::with_capacity(b);
                        let mut min_l = hk_max;
                        let mut all_ng = true;
                        for u in 0..b {
                            if let Some(ng) = ngram_lookup_draft(&engine.seq_tokens[u], hcur[u], hk_max) {
                                min_l = min_l.min(ng.len());
                                cands.push(ng);
                            } else {
                                all_ng = false;
                                break;
                            }
                        }
                        let (drafts, rk) = if all_ng && ngram_bucket_len(min_l) >= 8 {
                            let bk = ngram_bucket_len(min_l);
                            for c in &mut cands { c.truncate(bk); }
                            (cands, bk)
                        } else {
                            (d.draft_multi(&seq_ids, &hcur, &engine, mk)?, mk)
                        };
                        let pos0: Vec<i32> = (0..b).map(|u| engine.seq_pos[u]).collect();
                        let preds = engine.verify_multi(&seq_ids, &drafts)?;
                        let mut emits = vec![0usize; b];
                        for u in 0..b {
                            let mut n_acc = 1usize;
                            for j in 0..(rk - 1) {
                                if preds[u][j] == drafts[u][j + 1] { n_acc += 1; } else { break; }
                            }
                            emits[u] = n_acc;
                            for j in 0..n_acc {
                                engine.seq_tokens[u].push(drafts[u][j]);
                            }
                            hcur[u] = preds[u][n_acc - 1];
                            htot += n_acc;
                        }
                        engine.rewind_verify_multi(&seq_ids, &emits, rk)?;
                        d.inject_multi_async(&seq_ids, &engine, rk, &pos0, &emits)?;
                        d.sync();
                        hrounds += 1;
                    }
                    let hagg = htot as f64 / ht0.elapsed().as_secs_f64();
                    let hpu = hagg / b as f64;
                    println!("| Multi-User B={b} (Hybrid {spec_mode}+K={hk_max}) | {:.1} agg tok/s | {:.1} tok/s/user (ITL {:.1}ms) |", hagg, hpu, 1000.0 / hpu);
                }
            }
        }
    }

    for &b in &[8usize, 16usize, 32usize, 64usize] {
        if b <= max_seqs {
            let seq_ids: Vec<i32> = (0..b as i32).collect();
            let mut cur = vec![0i32; b];
            for u in 0..b {
                engine.reset_seq(u)?;
                cur[u] = engine.prefill_tokens_seq(u, &short_ids)?;
            }
            let _ = engine.step_multi(&seq_ids, &cur)?;
            let steps = 48usize;
            let t1 = Instant::now();
            for _ in 0..steps {
                cur = engine.step_multi(&seq_ids, &cur)?;
            }
            let agg = (b * steps) as f64 / t1.elapsed().as_secs_f64();
            let per_u = agg / b as f64;
            println!("| Multi-User B={b} (No-Spec) | {:.1} agg tok/s | {:.1} tok/s/user (ITL {:.1}ms) |", agg, per_u, 1000.0 / per_u);
        }
    }

    if let Some(ref mut d) = drafter {
        let k_len = d.spec_k();
        let targets: &[usize] = &[2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144];
        let mut long_targets: Vec<usize> = targets
            .iter()
            .copied()
            .filter(|&t| t <= opts.ctx)
            .map(|t| t.min(opts.ctx.saturating_sub(768)))
            .collect();
        if long_targets.len() >= 2 {
            println!();
            println!("Long-Context Scaling (prefill + hybrid {spec_mode}/ngram K=128 decode):");
            let block_txt = "pub struct KvBlock {\n    pub block_id: usize,\n    pub ref_count: u32,\n    pub tokens: [i32; 16],\n    pub dirty: bool,\n}\nimpl KvBlock {\n    pub fn new(block_id: usize) -> Self {\n        Self { block_id, ref_count: 1, tokens: [0; 16], dirty: false }\n    }\n    pub fn retain(&mut self) {\n        self.ref_count = self.ref_count.saturating_add(1);\n    }\n    pub fn release(&mut self) -> bool {\n        self.ref_count = self.ref_count.saturating_sub(1);\n        self.ref_count == 0\n    }\n}\n";
            let target_txt = "pub struct KvCachePool {\n    pub blocks: Vec<KvBlock>,\n    pub free_list: Vec<usize>,\n    pub block_size: usize,\n    pub max_blocks: usize,\n    pub hits: u64,\n    pub misses: u64,\n}\nimpl KvCachePool {\n    pub fn with_capacity(max_blocks: usize, block_size: usize) -> Self {\n        let mut blocks = Vec::with_capacity(max_blocks);\n        let mut free_list = Vec::with_capacity(max_blocks);\n        for i in 0..max_blocks {\n            blocks.push(KvBlock::new(i));\n            free_list.push(max_blocks - 1 - i);\n        }\n        Self { blocks, free_list, block_size, max_blocks, hits: 0, misses: 0 }\n    }\n    pub fn alloc_block(&mut self) -> Option<usize> {\n        let id = self.free_list.pop()?;\n        self.blocks[id].ref_count = 1;\n        self.blocks[id].dirty = true;\n        Some(id)\n    }\n    pub fn free_block(&mut self, id: usize) {\n        if id < self.blocks.len() && self.blocks[id].release() {\n            self.blocks[id].dirty = false;\n            self.free_list.push(id);\n        }\n    }\n    pub fn retain_block(&mut self, id: usize) -> bool {\n        if id < self.blocks.len() && self.blocks[id].ref_count > 0 {\n            self.blocks[id].retain();\n            self.hits += 1;\n            true\n        } else {\n            self.misses += 1;\n            false\n        }\n    }\n    pub fn write_token(&mut self, id: usize, slot: usize, tok: i32) -> bool {\n        if id < self.blocks.len() && slot < 16 {\n            self.blocks[id].tokens[slot] = tok;\n            self.blocks[id].dirty = true;\n            true\n        } else {\n            false\n        }\n    }\n    pub fn read_token(&self, id: usize, slot: usize) -> Option<i32> {\n        if id < self.blocks.len() && slot < 16 {\n            Some(self.blocks[id].tokens[slot])\n        } else {\n            None\n        }\n    }\n    pub fn used_blocks(&self) -> usize {\n        self.max_blocks.saturating_sub(self.free_list.len())\n    }\n    pub fn free_blocks(&self) -> usize {\n        self.free_list.len()\n    }\n    pub fn utilization(&self) -> f64 {\n        if self.max_blocks == 0 { 0.0 } else { self.used_blocks() as f64 / self.max_blocks as f64 }\n    }\n    pub fn hit_rate(&self) -> f64 {\n        let total = self.hits + self.misses;\n        if total == 0 { 0.0 } else { self.hits as f64 / total as f64 }\n    }\n    pub fn reset_all(&mut self) {\n        self.free_list.clear();\n        for i in 0..self.max_blocks {\n            self.blocks[i].ref_count = 0;\n            self.blocks[i].dirty = false;\n            self.free_list.push(self.max_blocks - 1 - i);\n        }\n        self.hits = 0;\n        self.misses = 0;\n    }\n}\n";
            let block_ids: Vec<i32> = tokenizer.encode(block_txt, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
            let target_ids: Vec<i32> = tokenizer.encode(target_txt, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
            let prefix_p = format_prompt(
                &[ChatMessage { role: "user".into(), content: json!("Here is a large Rust codebase file. At the end is `KvCachePool`. Output ONLY the exact `KvCachePool` struct and `impl KvCachePool` code verbatim from the file (no markdown fences, no commentary):\n"), tool_calls: None, tool_call_id: None, name: None, reasoning_content: None }],
                false,
            );
            let mut prefix_ids: Vec<i32> = tokenizer.encode(prefix_p, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().iter().map(|&x| x as i32).collect();
            let tail_ids = if prefix_ids.len() >= 2 { prefix_ids.split_off(prefix_ids.len() - 2) } else { Vec::new() };
            for tgt in long_targets.drain(..) {
                let mut ids = Vec::with_capacity(tgt + 64);
                ids.extend_from_slice(&prefix_ids);
                while ids.len() + block_ids.len() + target_ids.len() + tail_ids.len() <= tgt {
                    ids.extend_from_slice(&block_ids);
                }
                ids.extend_from_slice(&target_ids);
                ids.extend_from_slice(&tail_ids);
                engine.reset_seq(0)?;
                d.reset_seq(0);
                let tp = Instant::now();
                let (mut ct, _, _) = prefill_with_drafter(&mut engine, 0, &ids, &[], None, Some(d), None)?;
                let pp_s = tp.elapsed().as_secs_f64();
                let pp_tps = ids.len() as f64 / pp_s.max(1e-6);
                let mut gen = 0usize;
                let mut rounds = 0usize;
                let td = Instant::now();
                while gen < 512 {
                    let rem_kv = engine.max_ctx.saturating_sub(engine.pos as usize);
                    let draft = if let Some(ng) = ngram_lookup_draft(&engine.seq_tokens[0], ct, 128usize.min(rem_kv)) {
                        ng
                    } else {
                        d.draft(ct, &engine, k_len)?
                    };
                    let dk = draft.len();
                    let pos0 = engine.pos;
                    let preds = engine.verify_batch(&draft)?;
                    let mut n_acc = 1usize;
                    for j in 0..(dk - 1) {
                        if preds[j] == draft[j + 1] { n_acc += 1; } else { break; }
                    }
                    engine.rewind_verify_to(n_acc, dk)?;
                    engine.seq_pos[0] = engine.pos;
                    d.inject_batch_seq_async(0, &engine, 0, pos0, n_acc)?;
                    for j in 0..n_acc {
                        engine.seq_tokens[0].push(draft[j]);
                    }
                    ct = preds[n_acc - 1];
                    gen += n_acc;
                    rounds += 1;
                    if ct == 200006 || ct == 199999 { break; }
                }
                let dec_s = td.elapsed().as_secs_f64().max(1e-6);
                let dec_tps = gen as f64 / dec_s;
                println!(
                    "| Long-Ctx {:>6} tok | prefill {:>6.1} tok/s ({:.2}s) | decode {:>6.1} tok/s (emit={:.1}, {gen} tok) |",
                    ids.len(), pp_tps, pp_s, dec_tps, gen as f64 / rounds.max(1) as f64
                );
            }
        }
    }

    Ok(())
}
