use anyhow::{anyhow, Result};
use rad_core::{DStreamerDrafter, InklingEngine, StandardLlm, Tokenizer, UBTreeDrafter};
use rad_eval::{
    load_tasks_jsonl, run_eval, save_report_json, tasks_for_suites, LocalInklingGen,
    RemoteEndpointGen,
};
use rad_train::{
    builtin_distill_prompts, distill_from_teacher, export_dstreamer_distill_dataset,
    generate_completions_dstreamer, load_jsonl, train_dstreamer_adapter, train_lora_inkling,
    DStreamerTrainConfig, TeacherConfig, TrainConfig,
};
use std::path::Path;
use crate::{load_tokenizer_auto, resolve_sibling};

fn read_api_key(key: Option<String>, file: Option<String>) -> Option<String> {
    if let Some(k) = key {
        if !k.trim().is_empty() {
            return Some(k.trim().to_string());
        }
    }
    if let Some(f) = file {
        if let Ok(s) = std::fs::read_to_string(f) {
            if !s.trim().is_empty() {
                return Some(s.trim().to_string());
            }
        }
    }
    std::env::var("RAD_API_KEY").ok().filter(|s| !s.trim().is_empty())
}

pub(crate) fn run_distill_cmd(args: &[String]) -> Result<()> {
    let mut cfg = TeacherConfig::default();
    let mut api_key_file: Option<String> = None;
    let mut prompts_file: Option<String> = None;
    let mut out_path = "distill_dataset.jsonl".to_string();
    let mut limit: Option<usize> = None;
    let mut local_model: Option<String> = None;
    let mut local_tokenizer: Option<String> = None;
    let mut dstreamer_path: Option<String> = None;
    let mut dflash2_path: Option<String> = None;
    let mut dstreamer_export: Option<String> = None;
    let mut dstreamer_layers: usize = 5;
    let mut kv_layers_override: Option<Vec<usize>> = None;
    let mut prefill_corpus: Option<String> = None;
    let mut mask_id_opt: Option<i32> = None;
    let mut ctx = 4096usize;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--endpoint" => { i += 1; cfg.endpoint = args.get(i).cloned().unwrap_or(cfg.endpoint); }
            "--teacher-model" | "--model-name" | "-m" => { i += 1; cfg.model = args.get(i).cloned().unwrap_or(cfg.model); }
            "--local-model" => { i += 1; local_model = args.get(i).cloned(); }
            "-t" | "--tokenizer" => { i += 1; local_tokenizer = args.get(i).cloned(); }
            "--dstreamer" => { i += 1; dstreamer_path = args.get(i).cloned(); }
            "--dflash2" => { i += 1; dflash2_path = args.get(i).cloned(); }
            "--dstreamer-export" => { i += 1; dstreamer_export = args.get(i).cloned(); }
            "--dstreamer-layers" => { i += 1; dstreamer_layers = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(5); }
            "--kv-layers" => {
                i += 1;
                if let Some(s) = args.get(i) {
                    let v: Vec<usize> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                    if !v.is_empty() {
                        kv_layers_override = Some(v);
                    }
                }
            }
            "--prefill-corpus" => { i += 1; prefill_corpus = args.get(i).cloned(); }
            "--mask-id" => { i += 1; mask_id_opt = args.get(i).and_then(|s| s.parse().ok()); }
            "--ctx" => { i += 1; ctx = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4096); }
            "--api-key" => { i += 1; cfg.api_key = args.get(i).cloned(); }
            "--api-key-file" => { i += 1; api_key_file = args.get(i).cloned(); }
            "--prompts" => { i += 1; prompts_file = args.get(i).cloned(); }
            "-o" | "--out" => { i += 1; out_path = args.get(i).cloned().unwrap_or(out_path); }
            "--concurrency" => { i += 1; cfg.concurrency = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4); }
            "--max-tokens" | "-n" => { i += 1; cfg.max_tokens = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(512); }
            "--temperature" => { i += 1; cfg.temperature = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.0); }
            "--thinking" => { cfg.enable_thinking = true; }
            "--limit" => { i += 1; limit = args.get(i).and_then(|s| s.parse().ok()); }
            _ => {}
        }
        i += 1;
    }
    cfg.api_key = read_api_key(cfg.api_key.take(), api_key_file);
    let mut prompts = if let Some(ref pf) = prompts_file {
        let text = std::fs::read_to_string(pf)?;
        let mut v = Vec::new();
        for line in text.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if t.starts_with('{') {
                if let Ok(j) = serde_json::from_str::<serde_json::Value>(t) {
                    if let Some(p) = j["prompt"].as_str() {
                        v.push(p.to_string());
                        continue;
                    }
                }
            }
            v.push(t.to_string());
        }
        v
    } else {
        builtin_distill_prompts()
    };
    if let Some(lim) = limit {
        prompts.truncate(lim);
    }
    if let Some(ref exp_dir) = dstreamer_export {
        let lm = local_model.ok_or_else(|| anyhow!("--dstreamer-export requires --local-model <PATH>"))?;
        let tok_p = local_tokenizer
            .or_else(|| resolve_sibling(&lm, &["tokenizer.json", "tokenizer-compat/tokenizer.json"]))
            .unwrap_or_else(|| lm.clone());
        let tokenizer = load_tokenizer_auto(&tok_p)?;
        let mut engine = StandardLlm::load(Path::new(&lm), ctx, true)?;
        let mut ubtree = if let Some(ref dfp) = dflash2_path {
            Some(UBTreeDrafter::load(Path::new(dfp), ctx.max(4096), true)?)
        } else {
            None
        };
        let mut prefill_texts = Vec::new();
        if let Some(ref pc) = prefill_corpus {
            let raw = std::fs::read_to_string(pc)?;
            for line in raw.lines() {
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                if t.starts_with('{') {
                    if let Ok(j) = serde_json::from_str::<serde_json::Value>(t) {
                        if let Some(s) = j["text"].as_str() {
                            prefill_texts.push(s.to_string());
                            continue;
                        }
                    }
                }
                prefill_texts.push(t.to_string());
            }
        }
        let use_prompts: Vec<String> = if prompts_file.is_none() && !prefill_texts.is_empty() {
            Vec::new()
        } else {
            prompts
        };
        let rep = export_dstreamer_distill_dataset(
            &mut engine,
            ubtree.as_mut(),
            &tokenizer,
            &use_prompts,
            &prefill_texts,
            cfg.max_tokens,
            dstreamer_layers,
            kv_layers_override.as_deref(),
            mask_id_opt,
            cfg.enable_thinking,
            Path::new(exp_dir),
        )?;
        println!(
            "Exported dStreamer distill dataset -> {} | seqs={} tokens={} active_vocab={} kv_layers={:?} ({:.1}s)",
            rep.out_dir, rep.sequences, rep.total_tokens, rep.active_vocab, rep.kv_layers, rep.elapsed_secs
        );
        return Ok(());
    }
    if let (Some(lm), Some(dp)) = (local_model, dstreamer_path) {
        let tok_p = local_tokenizer
            .or_else(|| resolve_sibling(&lm, &["tokenizer.json", "tokenizer-compat/tokenizer.json"]))
            .ok_or_else(|| anyhow!("tokenizer.json not found; pass --tokenizer"))?;
        let tokenizer = Tokenizer::from_file(&tok_p).map_err(|e| anyhow!("{e}"))?;
        let mut engine = StandardLlm::load(Path::new(&lm), ctx, true)?;
        let mut drafter = DStreamerDrafter::load(Path::new(&dp), &engine, true)?;
        let (_, rep) = generate_completions_dstreamer(
            &mut engine,
            &mut drafter,
            &tokenizer,
            &prompts,
            cfg.max_tokens,
            cfg.temperature,
            Path::new(&out_path),
        )?;
        println!(
            "DStreamer rollouts: {}/{} examples -> {} ({} tokens, {:.2} avg_acc, {:.1} tok/s, {:.2}s)",
            rep.examples, prompts.len(), out_path, rep.total_tokens, rep.mean_accepted, rep.tok_per_s, rep.elapsed_secs
        );
        return Ok(());
    }
    eprintln!(
        "[distill] teacher={} endpoint={} prompts={} concurrency={}",
        cfg.model, cfg.endpoint, prompts.len(), cfg.concurrency
    );
    let (_, stats) = distill_from_teacher(&cfg, &prompts, Path::new(&out_path))?;
    println!(
        "Distilled {}/{} examples -> {} ({} chars, {:.2}s, avg {:.1} ms/req)",
        stats.succeeded, stats.total_prompts, out_path, stats.total_chars, stats.elapsed_secs, stats.avg_latency_ms
    );
    Ok(())
}

pub(crate) fn run_train_cmd(args: &[String]) -> Result<()> {
    let mut model = std::env::var("RAD_MODEL").unwrap_or_default();
    let mut tokenizer_path: Option<String> = None;
    let mut dataset = String::new();
    let mut out_lora = "adapter.radlora".to_string();
    let mut ctx = 4096usize;
    let mut cfg = TrainConfig::default();
    let mut train_dstreamer = false;
    let mut dstreamer_rollout_path: Option<String> = None;
    let mut dstreamer_out: Option<String> = None;
    let mut ds_cfg = DStreamerTrainConfig::default();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-m" | "--model" => { i += 1; model = args.get(i).cloned().unwrap_or_default(); }
            "-t" | "--tokenizer" => { i += 1; tokenizer_path = args.get(i).cloned(); }
            "-d" | "--dataset" => { i += 1; dataset = args.get(i).cloned().unwrap_or_default(); }
            "-o" | "--out" | "--lora-out" => { i += 1; out_lora = args.get(i).cloned().unwrap_or(out_lora); }
            "--train-dstreamer" => { train_dstreamer = true; }
            "--dstreamer" => { i += 1; dstreamer_rollout_path = args.get(i).cloned(); }
            "--dstreamer-out" => { i += 1; train_dstreamer = true; dstreamer_out = args.get(i).cloned(); }
            "--dstreamer-layers" => { i += 1; ds_cfg.n_adapter_layers = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4); }
            "--dstreamer-window" => { i += 1; let w = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4); ds_cfg.window_size = w; ds_cfg.n_mask = w; }
            "--dstreamer-mlp-rank" => { i += 1; ds_cfg.adapter_mlp_rank = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(256); }
            "--dstreamer-gru-hidden" => { i += 1; ds_cfg.gru_hidden = args.get(i).and_then(|s| s.parse().ok()); }
            "--dstreamer-online" => { ds_cfg.online_rlvr = true; }
            "--rank" => { i += 1; cfg.rank = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(16); }
            "--alpha" => { i += 1; cfg.alpha = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(32.0); }
            "--epochs" => { i += 1; let ep = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(12); cfg.epochs = ep; ds_cfg.epochs = ep; }
            "--lr" => { i += 1; let lr = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(2.5e-3); cfg.lr = lr; ds_cfg.lr = lr; }
            "--max-seq-len" => { i += 1; let ml = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(512); cfg.max_seq_len = ml; ds_cfg.max_seq_len = ml; }
            "--ctx" => { i += 1; ctx = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4096); }
            "--teacher" => { i += 1; cfg.teacher_model = args.get(i).cloned(); }
            _ => {}
        }
        i += 1;
    }
    if model.is_empty() {
        return Err(anyhow!("usage: rad train --model <MODEL> --dataset <JSONL> [--out <ADAPTER.radlora> | --train-dstreamer --dstreamer-out <DIR>]"));
    }
    let tok_p = tokenizer_path
        .or_else(|| resolve_sibling(&model, &["tokenizer.json", "tokenizer-compat/tokenizer.json"]))
        .ok_or_else(|| anyhow!("tokenizer.json not found; pass --tokenizer"))?;
    let tokenizer = Tokenizer::from_file(&tok_p).map_err(|e| anyhow!("{e}"))?;
    if train_dstreamer {
        let mut engine = StandardLlm::load(Path::new(&model), ctx, true)?;
        let examples = if !dataset.is_empty() {
            load_jsonl(Path::new(&dataset))?
        } else if let Some(ref dp) = dstreamer_rollout_path {
            let mut dr = DStreamerDrafter::load(Path::new(dp), &engine, true)?;
            let prompts = builtin_distill_prompts();
            let tmp_jsonl = Path::new(&out_lora).with_extension("rollouts.jsonl");
            let (exs, rrep) = generate_completions_dstreamer(
                &mut engine,
                &mut dr,
                &tokenizer,
                &prompts[..prompts.len().min(16)],
                256,
                0.0,
                &tmp_jsonl,
            )?;
            println!(
                "Generated {} dStreamer rollouts ({:.1} tok/s, avg_acc={:.2})",
                rrep.examples, rrep.tok_per_s, rrep.mean_accepted
            );
            exs
        } else {
            return Err(anyhow!("pass --dataset <JSONL> or --dstreamer <CKPT> for self-rollout training"));
        };
        let out_dir_str = dstreamer_out.unwrap_or_else(|| out_lora.clone());
        let rep = train_dstreamer_adapter(&mut engine, &tokenizer, &examples, &ds_cfg, Path::new(&out_dir_str))?;
        println!(
            "Saved dStreamer adapter -> {} | examples={} windows={} layers={} K={} gru={:?} | loss {:.4}->{:.4} | total={:.2}s",
            rep.out_dir,
            rep.examples,
            rep.windows,
            rep.n_adapter_layers,
            rep.window_size,
            rep.gru_hidden,
            rep.initial_loss,
            rep.final_loss,
            rep.elapsed_secs
        );
        return Ok(());
    }
    if dataset.is_empty() {
        return Err(anyhow!("usage: rad train --model <GGUF> --dataset <JSONL> --out <ADAPTER.radlora>"));
    }
    cfg.base_model_name = Path::new(&model)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("inkling-2-mini")
        .to_string();
    let examples = load_jsonl(Path::new(&dataset))?;
    if cfg.teacher_model.is_none() {
        cfg.teacher_model = examples.first().and_then(|e| e.teacher.clone());
    }
    let mut engine = InklingEngine::load_multi(Path::new(&model), ctx, 1)?;
    let (_, rep) = train_lora_inkling(&mut engine, &tokenizer, &examples, &cfg, Path::new(&out_lora))?;
    println!(
        "Saved LoRA -> {} | examples={} sup_toks={} active_vocab={} rank={} | loss {:.4}->{:.4} (ppl {:.2}->{:.2}) | extract={:.1} tok/s train={:.1} tok/s total={:.2}s",
        out_lora,
        rep.examples,
        rep.supervised_tokens,
        rep.active_vocab,
        rep.rank,
        rep.initial_loss,
        rep.final_loss,
        rep.initial_ppl,
        rep.final_ppl,
        rep.extract_tok_s,
        rep.train_tok_s,
        rep.total_secs
    );
    Ok(())
}

pub(crate) fn run_eval_cmd(args: &[String]) -> Result<()> {
    let mut model = String::new();
    let mut tokenizer_path: Option<String> = None;
    let mut lora_path: Option<String> = None;
    let mut compare_lora: Option<String> = None;
    let mut endpoint: Option<String> = None;
    let mut model_name = "deepseek-v4-flash-vision-exp".to_string();
    let mut api_key: Option<String> = None;
    let mut api_key_file: Option<String> = None;
    let mut suites_raw = "humaneval,terminal-bench,swe-bench,gsm8k".to_string();
    let mut dataset_file: Option<String> = None;
    let mut out_json: Option<String> = None;
    let mut max_tokens = 512usize;
    let mut ctx = 4096usize;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-m" | "--model" => { i += 1; model = args.get(i).cloned().unwrap_or_default(); }
            "-t" | "--tokenizer" => { i += 1; tokenizer_path = args.get(i).cloned(); }
            "--lora" => { i += 1; lora_path = args.get(i).cloned(); }
            "--compare-lora" => { i += 1; compare_lora = args.get(i).cloned(); }
            "--endpoint" => { i += 1; endpoint = args.get(i).cloned(); }
            "--model-name" => { i += 1; model_name = args.get(i).cloned().unwrap_or(model_name); }
            "--api-key" => { i += 1; api_key = args.get(i).cloned(); }
            "--api-key-file" => { i += 1; api_key_file = args.get(i).cloned(); }
            "--suite" | "--suites" => { i += 1; suites_raw = args.get(i).cloned().unwrap_or(suites_raw); }
            "--dataset" => { i += 1; dataset_file = args.get(i).cloned(); }
            "-o" | "--out" => { i += 1; out_json = args.get(i).cloned(); }
            "-n" | "--max-tokens" => { i += 1; max_tokens = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(512); }
            "--ctx" => { i += 1; ctx = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4096); }
            _ => {}
        }
        i += 1;
    }
    let tasks = if let Some(ref df) = dataset_file {
        load_tasks_jsonl(Path::new(df))?
    } else {
        let suites: Vec<String> = suites_raw.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        tasks_for_suites(&suites)
    };
    if tasks.is_empty() {
        return Err(anyhow!("no eval tasks selected"));
    }

    if let Some(ep) = endpoint {
        let key = read_api_key(api_key, api_key_file);
        let mut gen = RemoteEndpointGen {
            endpoint: ep,
            model: model_name.clone(),
            api_key: key,
            enable_thinking: false,
        };
        let rep = run_eval(&model_name, &mut gen, &tasks, max_tokens)?;
        println!("\n{}", rep.to_markdown());
        if let Some(ref op) = out_json {
            save_report_json(&rep, Path::new(op))?;
        }
        return Ok(());
    }

    if model.is_empty() {
        return Err(anyhow!("pass --model <GGUF> or --endpoint <URL>"));
    }
    let tok_p = tokenizer_path
        .or_else(|| resolve_sibling(&model, &["tokenizer.json", "tokenizer-compat/tokenizer.json"]))
        .ok_or_else(|| anyhow!("tokenizer.json not found; pass --tokenizer"))?;
    let tokenizer = Tokenizer::from_file(&tok_p).map_err(|e| anyhow!("{e}"))?;
    let mut engine = InklingEngine::load_multi(Path::new(&model), ctx, 1)?;
    let base_name = Path::new(&model).file_stem().and_then(|s| s.to_str()).unwrap_or("rad").to_string();

    if let Some(ref cmp_lora) = compare_lora {
        engine.clear_lora();
        let base_rep = {
            let mut gen = LocalInklingGen { engine: &mut engine, tokenizer: &tokenizer };
            run_eval(&format!("{base_name} (base)"), &mut gen, &tasks, max_tokens)?
        };
        engine.load_lora_file(Path::new(cmp_lora))?;
        let lora_rep = {
            let mut gen = LocalInklingGen { engine: &mut engine, tokenizer: &tokenizer };
            run_eval(&format!("{base_name} (+LoRA)"), &mut gen, &tasks, max_tokens)?
        };
        println!("\n{}", base_rep.to_markdown());
        println!("\n{}", lora_rep.to_markdown());
        println!(
            "### Base vs LoRA Summary: {:.1}% ({}/{}) -> {:.1}% ({}/{}) | delta={:+.1} pp | decode {:.1} -> {:.1} tok/s",
            base_rep.overall_pass_at_1 * 100.0,
            base_rep.total_passed,
            base_rep.total_tasks,
            lora_rep.overall_pass_at_1 * 100.0,
            lora_rep.total_passed,
            lora_rep.total_tasks,
            (lora_rep.overall_pass_at_1 - base_rep.overall_pass_at_1) * 100.0,
            base_rep.avg_tok_s,
            lora_rep.avg_tok_s
        );
        if let Some(ref op) = out_json {
            let combined = serde_json::json!({ "base": base_rep, "lora": lora_rep });
            std::fs::write(op, serde_json::to_string_pretty(&combined)?)?;
        }
        return Ok(());
    }

    let label = if let Some(ref lp) = lora_path {
        engine.load_lora_file(Path::new(lp))?;
        format!("{base_name} (+LoRA)")
    } else {
        base_name
    };
    let mut gen = LocalInklingGen { engine: &mut engine, tokenizer: &tokenizer };
    let rep = run_eval(&label, &mut gen, &tasks, max_tokens)?;
    println!("\n{}", rep.to_markdown());
    if let Some(ref op) = out_json {
        save_report_json(&rep, Path::new(op))?;
    }
    Ok(())
}
