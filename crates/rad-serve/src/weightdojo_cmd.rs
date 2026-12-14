use anyhow::{anyhow, Result};
use rad_core::weights::weightdojo::{
    codebook_name, inspect_model, parse_codebook, quantize_model_exl3, verify_exl3_against_ref,
    WeightDojoConfig,
};
use std::path::PathBuf;

fn print_weightdojo_usage() {
    println!("RAD WeightDojo - Native EXL3 trellis quantizer, repacker, and verifier");
    println!();
    println!("USAGE:");
    println!("  rad weightdojo quantize <INPUT> -o <OUT_DIR> [OPTIONS]");
    println!("  rad weightdojo repack   <INPUT> -o <OUT_DIR> [OPTIONS]");
    println!("  rad weightdojo inspect  <MODEL_PATH>");
    println!("  rad weightdojo verify   <REF_MODEL> <QUANT_MODEL> [--max-tensors N]");
    println!();
    println!("OPTIONS:");
    println!("  -o, --out <DIR>             Output safetensors directory");
    println!("  -b, --bits <F>              Default EXL3 bits/weight (2.0..8.0, default 4.0)");
    println!("      --expert-bits <F>       Override BPW for MoE routed experts (.experts.)");
    println!("      --dense-bits <F>        Override BPW for dense attention/MLP layers");
    println!("      --head-bits <F>         Override BPW for lm_head / head (default max(8.0, bits))");
    println!("      --codebook <NAME>       EXL3 codebook: mcg (default), mul1, int8, 3inst");
    println!("      --adaptive-eb           Bump edge layers (0, 1, L-2, L-1) to higher BPW");
    println!("      --beam <N>              Viterbi trellis beam width (8..1024, default 64)");
    println!("      --overlay <PATH>        Apply safetensors overlay before quantizing/repacking");
    println!("      --only-overlay          Only re-quantize tensors touched by --overlay");
    println!("      --max-shard-gb <F>      Max output shard size in GB (default 4.5)");
    println!("      --threads <N>           CPU worker threads");
    println!("      --max-tensors <N>       Limit tensors checked in verify (0 = all)");
}

fn parse_quant_opts(args: &[String]) -> Result<(PathBuf, PathBuf, WeightDojoConfig)> {
    let mut cfg = WeightDojoConfig::default();
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-i" | "--input" | "-m" | "--model" => {
                i += 1;
                input = Some(PathBuf::from(args.get(i).ok_or_else(|| anyhow!("missing input path"))?));
            }
            "-o" | "--out" | "--output" => {
                i += 1;
                output = Some(PathBuf::from(args.get(i).ok_or_else(|| anyhow!("missing output dir"))?));
            }
            "-b" | "--bits" | "--bpw" => {
                i += 1;
                cfg.default_bits = args.get(i).ok_or_else(|| anyhow!("missing --bits"))?.parse()?;
            }
            "--expert-bits" => {
                i += 1;
                cfg.expert_bits = Some(args.get(i).ok_or_else(|| anyhow!("missing --expert-bits"))?.parse()?);
            }
            "--dense-bits" => {
                i += 1;
                cfg.dense_bits = Some(args.get(i).ok_or_else(|| anyhow!("missing --dense-bits"))?.parse()?);
            }
            "--head-bits" => {
                i += 1;
                cfg.head_bits = Some(args.get(i).ok_or_else(|| anyhow!("missing --head-bits"))?.parse()?);
            }
            "--codebook" | "--cb" => {
                i += 1;
                cfg.codebook = parse_codebook(args.get(i).ok_or_else(|| anyhow!("missing --codebook"))?)?;
            }
            "--adaptive-eb" => {
                cfg.adaptive_eb = true;
            }
            "--beam" | "--beam-width" => {
                i += 1;
                cfg.beam_width = args.get(i).ok_or_else(|| anyhow!("missing --beam"))?.parse()?;
            }
            "--overlay" => {
                i += 1;
                cfg.overlay_path = Some(PathBuf::from(args.get(i).ok_or_else(|| anyhow!("missing --overlay"))?));
            }
            "--only-overlay" => {
                cfg.only_overlay = true;
            }
            "--max-shard-gb" => {
                i += 1;
                let gb: f64 = args.get(i).ok_or_else(|| anyhow!("missing --max-shard-gb"))?.parse()?;
                cfg.max_shard_bytes = (gb * 1_000_000_000.0) as usize;
            }
            "--threads" | "-j" => {
                i += 1;
                cfg.threads = args.get(i).ok_or_else(|| anyhow!("missing --threads"))?.parse()?;
            }
            other if !other.starts_with('-') => {
                if input.is_none() {
                    input = Some(PathBuf::from(other));
                } else if output.is_none() {
                    output = Some(PathBuf::from(other));
                } else {
                    return Err(anyhow!("unexpected positional argument: {other}"));
                }
            }
            other => return Err(anyhow!("unknown weightdojo flag: {other}")),
        }
        i += 1;
    }
    let inp = input.ok_or_else(|| anyhow!("missing input model path (run `rad weightdojo --help`)"))?;
    let out = output.ok_or_else(|| anyhow!("missing output directory `-o <OUT_DIR>`"))?;
    Ok((inp, out, cfg))
}

pub(crate) fn run_weightdojo_cmd(args: &[String]) -> Result<()> {
    let Some(sub) = args.first().map(|s| s.as_str()) else {
        print_weightdojo_usage();
        return Ok(());
    };
    if matches!(sub, "-h" | "--help" | "help") {
        print_weightdojo_usage();
        return Ok(());
    }
    let rest = &args[1..];
    match sub {
        "quantize" | "quant" | "q" | "repack" | "convert" => {
            if rest.iter().any(|s| s == "-h" || s == "--help") {
                print_weightdojo_usage();
                return Ok(());
            }
            let (inp, out, cfg) = parse_quant_opts(rest)?;
            println!(
                "[weightdojo] {sub}: {} -> {} (codebook={}, bits={:.2}, expert={:?}, dense={:?}, head={:?}, beam={}, threads={})",
                inp.display(),
                out.display(),
                codebook_name(cfg.codebook),
                cfg.default_bits,
                cfg.expert_bits,
                cfg.dense_bits,
                cfg.head_bits,
                cfg.beam_width,
                cfg.threads,
            );
            let st = quantize_model_exl3(&inp, &out, &cfg)?;
            let ratio = if st.total_output_bytes > 0 {
                st.total_input_bytes as f64 / st.total_output_bytes as f64
            } else {
                0.0
            };
            println!(
                "[weightdojo] done in {:.2}s | quantized={} copied={} | {:.2} GB -> {:.2} GB ({:.2}x) | avg={:.2}bpw | cos_mean={:.5} cos_min={:.5}",
                st.elapsed_secs,
                st.tensors_quantized,
                st.tensors_copied,
                st.total_input_bytes as f64 / 1e9,
                st.total_output_bytes as f64 / 1e9,
                ratio,
                st.avg_bpw,
                st.mean_cosine,
                st.min_cosine,
            );
            Ok(())
        }
        "inspect" | "info" => {
            let path = rest
                .iter()
                .find(|s| !s.starts_with('-'))
                .ok_or_else(|| anyhow!("usage: rad weightdojo inspect <MODEL_PATH>"))?;
            let rep = inspect_model(std::path::Path::new(path))?;
            println!(
                "[weightdojo] inspect {} | tensors={} exl3_matrices={} dense_matrices={} total={:.2} GB",
                path,
                rep.total_tensors,
                rep.exl3_matrices,
                rep.dense_matrices,
                rep.total_bytes as f64 / 1e9
            );
            for (cat, (cnt, sz)) in &rep.categories {
                println!("  {:18}: {:6} tensors  {:7.2} GB", cat, cnt, *sz as f64 / 1e9);
            }
            if !rep.codebooks.is_empty() {
                println!("  codebooks: {:?}", rep.codebooks);
                println!("  bpw_hist : {:?}", rep.bpw_hist);
            }
            Ok(())
        }
        "verify" | "eval" => {
            let mut pos = Vec::new();
            let mut max_tensors = 0usize;
            let mut i = 0usize;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--max-tensors" => {
                        i += 1;
                        max_tensors = rest.get(i).ok_or_else(|| anyhow!("missing --max-tensors"))?.parse()?;
                    }
                    other if !other.starts_with('-') => pos.push(other),
                    other => return Err(anyhow!("unknown verify flag: {other}")),
                }
                i += 1;
            }
            if pos.len() < 2 {
                return Err(anyhow!("usage: rad weightdojo verify <REF_MODEL> <QUANT_MODEL> [--max-tensors N]"));
            }
            let rep = verify_exl3_against_ref(
                std::path::Path::new(pos[0]),
                std::path::Path::new(pos[1]),
                max_tensors,
            )?;
            println!(
                "[weightdojo] verify checked={} | mean_cos={:.6} min_cos={:.6} ({}) | mean_snr={:.2} dB",
                rep.matrices_checked,
                rep.mean_cosine,
                rep.min_cosine,
                rep.min_cosine_name,
                rep.mean_snr_db,
            );
            Ok(())
        }
        other => Err(anyhow!("unknown weightdojo subcommand '{other}' (run `rad weightdojo --help`)")),
    }
}
