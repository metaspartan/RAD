use anyhow::{anyhow, Result};
use rad_core::{InklingEngine, Tokenizer};
use rad_eval::{
    load_tasks_jsonl, run_eval, save_report_json, tasks_for_suites, LocalInklingGen,
    RemoteEndpointGen,
};
use rad_train::{
    builtin_distill_prompts, distill_from_teacher, load_jsonl, train_lora_inkling, TeacherConfig,
    TrainConfig,
};
use std::path::Path;
use crate::resolve_sibling;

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
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--endpoint" => { i += 1; cfg.endpoint = args.get(i).cloned().unwrap_or(cfg.endpoint); }
            "--teacher-model" | "--model-name" | "-m" => { i += 1; cfg.model = args.get(i).cloned().unwrap_or(cfg.model); }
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
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-m" | "--model" => { i += 1; model = args.get(i).cloned().unwrap_or_default(); }
            "-t" | "--tokenizer" => { i += 1; tokenizer_path = args.get(i).cloned(); }
            "-d" | "--dataset" => { i += 1; dataset = args.get(i).cloned().unwrap_or_default(); }
            "-o" | "--out" | "--lora-out" => { i += 1; out_lora = args.get(i).cloned().unwrap_or(out_lora); }
            "--rank" => { i += 1; cfg.rank = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(16); }
            "--alpha" => { i += 1; cfg.alpha = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(32.0); }
            "--epochs" => { i += 1; cfg.epochs = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(12); }
            "--lr" => { i += 1; cfg.lr = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(2.5e-3); }
            "--max-seq-len" => { i += 1; cfg.max_seq_len = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(512); }
            "--ctx" => { i += 1; ctx = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4096); }
            "--teacher" => { i += 1; cfg.teacher_model = args.get(i).cloned(); }
            _ => {}
        }
        i += 1;
    }
    if model.is_empty() || dataset.is_empty() {
        return Err(anyhow!("usage: rad train --model <GGUF> --dataset <JSONL> --out <ADAPTER.radlora>"));
    }
    let tok_p = tokenizer_path
        .or_else(|| resolve_sibling(&model, &["tokenizer.json", "tokenizer-compat/tokenizer.json"]))
        .ok_or_else(|| anyhow!("tokenizer.json not found; pass --tokenizer"))?;
    cfg.base_model_name = Path::new(&model)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("inkling-2-mini")
        .to_string();
    let examples = load_jsonl(Path::new(&dataset))?;
    if cfg.teacher_model.is_none() {
        cfg.teacher_model = examples.first().and_then(|e| e.teacher.clone());
    }
    let tokenizer = Tokenizer::from_file(&tok_p).map_err(|e| anyhow!("{e}"))?;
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
