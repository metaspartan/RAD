use anyhow::{anyhow, Result};
use rad_core::weights::weightdojo::{
    codebook_name, convert_model, inspect_any, parse_codebook, parse_weight_format,
    verify_any_against_ref, WeightDojoConfig, WeightFormat,
};
use std::path::PathBuf;

fn print_weightdojo_usage() {
    println!("RAD WeightDojo - Universal native quantizer, converter, repacker, and verifier");
    println!();
    println!("USAGE:");
    println!("  rad weightdojo convert  <INPUT> -o <OUT> -f <FORMAT> [OPTIONS]");
    println!("  rad weightdojo quantize <INPUT> -o <OUT> [-f <FORMAT>] [OPTIONS]");
    println!("  rad weightdojo repack   <INPUT> -o <OUT> [OPTIONS]");
    println!("  rad weightdojo inspect  <MODEL_PATH>");
    println!("  rad weightdojo verify   <REF_MODEL> <QUANT_MODEL> [--max-tensors N]");
    println!();
    println!("FORMATS (-f / --format):");
    println!("  GGUF v3      : q8_0, q4_0, q4_k, q4_k_m, q5_k, q5_k_m, q6_k, q2_k, iq4_nl, f16, bf16, f32");
    println!("  Safetensors  : exl3 (default), janght3.0, janght1.4, jangt, jangh, fp8 (ue8m0), nvfp4, mlx4, mlx8, st_bf16, st_f16");
    println!("  Inputs       : Safetensors (BF16/F16/F32/FP8/MXFP8/NVFP4/MLX/EXL3/JANGHT) or GGUF (any GGML type)");
    println!();
    println!("OPTIONS:");
    println!("  -o, --out <PATH>            Output file (.gguf) or directory (safetensors / gguf)");
    println!("  -f, --format <FMT>          Target weight format (default exl3, or inferred from .gguf)");
    println!("      --expert-format <FMT>   Override GGUF format for MoE routed experts");
    println!("      --dense-format <FMT>    Override GGUF format for dense attention/MLP layers");
    println!("      --head-format <FMT>     Override GGUF format for lm_head / output");
    println!("      --embd-format <FMT>     Override GGUF format for token embeddings");
    println!("      --keep-names            Preserve input tensor names across GGUF/HF conversion");
    println!("  -b, --bits <F>              EXL3 default bits/weight (2.0..8.0, default 4.0)");
    println!("      --expert-bits <F>       EXL3 override BPW for MoE routed experts (.experts.)");
    println!("      --dense-bits <F>        EXL3 override BPW for dense attention/MLP layers");
    println!("      --head-bits <F>         EXL3 override BPW for lm_head / head (default max(8.0, bits))");
    println!("      --codebook <NAME>       EXL3 codebook: mcg (default), mul1, int8, 3inst");
    println!("      --adaptive-eb           EXL3 bump edge layers (0, 1, L-2, L-1) to higher BPW");
    println!("      --beam <N>              EXL3 Viterbi trellis beam width (8..1024, default 64)");
    println!("      --overlay <PATH>        Apply safetensors overlay before quantizing/converting");
    println!("      --only-overlay          EXL3 only re-quantize tensors touched by --overlay");
    println!("      --max-shard-gb <F>      Max output safetensors shard size in GB (default 4.5)");
    println!("      --threads <N>           CPU worker threads");
    println!("      --max-tensors <N>       Limit tensors checked in verify (0 = all)");
}

fn parse_quant_opts(args: &[String]) -> Result<(PathBuf, PathBuf, WeightDojoConfig)> {
    let mut cfg = WeightDojoConfig::default();
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut explicit_fmt = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-i" | "--input" | "-m" | "--model" => {
                i += 1;
                input = Some(PathBuf::from(args.get(i).ok_or_else(|| anyhow!("missing input path"))?));
            }
            "-o" | "--out" | "--output" => {
                i += 1;
                output = Some(PathBuf::from(args.get(i).ok_or_else(|| anyhow!("missing output path"))?));
            }
            "-f" | "--format" | "--quant" | "--type" => {
                i += 1;
                cfg.format = parse_weight_format(args.get(i).ok_or_else(|| anyhow!("missing --format"))?)?;
                explicit_fmt = true;
            }
            "--expert-format" => {
                i += 1;
                cfg.expert_format = Some(parse_weight_format(
                    args.get(i).ok_or_else(|| anyhow!("missing --expert-format"))?,
                )?);
            }
            "--dense-format" => {
                i += 1;
                cfg.dense_format = Some(parse_weight_format(
                    args.get(i).ok_or_else(|| anyhow!("missing --dense-format"))?,
                )?);
            }
            "--head-format" => {
                i += 1;
                cfg.head_format = Some(parse_weight_format(
                    args.get(i).ok_or_else(|| anyhow!("missing --head-format"))?,
                )?);
            }
            "--embd-format" => {
                i += 1;
                cfg.embd_format = Some(parse_weight_format(
                    args.get(i).ok_or_else(|| anyhow!("missing --embd-format"))?,
                )?);
            }
            "--keep-names" => {
                cfg.keep_names = true;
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
    let out = output.ok_or_else(|| anyhow!("missing output path `-o <OUT>`"))?;
    if !explicit_fmt
        && out
            .extension()
            .and_then(|s| s.to_str())
            .map(|e| e.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false)
    {
        cfg.format = WeightFormat::GgufQ4KM;
    }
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
        "quantize" | "quant" | "q" | "repack" | "convert" | "export" => {
            if rest.iter().any(|s| s == "-h" || s == "--help") {
                print_weightdojo_usage();
                return Ok(());
            }
            let (inp, out, cfg) = parse_quant_opts(rest)?;
            if cfg.format == WeightFormat::Exl3 {
                println!(
                    "[weightdojo] {sub}: {} -> {} (format=exl3, codebook={}, bits={:.2}, expert={:?}, dense={:?}, head={:?}, beam={}, threads={})",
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
            } else {
                println!(
                    "[weightdojo] {sub}: {} -> {} (format={}, expert={:?}, dense={:?}, head={:?}, embd={:?}, threads={})",
                    inp.display(),
                    out.display(),
                    cfg.format.name(),
                    cfg.expert_format.map(|f| f.name()),
                    cfg.dense_format.map(|f| f.name()),
                    cfg.head_format.map(|f| f.name()),
                    cfg.embd_format.map(|f| f.name()),
                    cfg.threads,
                );
            }
            let st = convert_model(&inp, &out, &cfg)?;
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
            let rep = inspect_any(std::path::Path::new(path))?;
            println!(
                "[weightdojo] inspect {} | {} | arch={} | tensors={} total={:.2} GB",
                path,
                rep.container,
                rep.architecture,
                rep.total_tensors,
                rep.total_bytes as f64 / 1e9
            );
            for (cat, (cnt, sz)) in &rep.categories {
                println!("  {:18}: {:6} tensors  {:7.2} GB", cat, cnt, *sz as f64 / 1e9);
            }
            println!("  dtypes   : {:?}", rep.dtype_hist);
            if rep.exl3_matrices > 0 {
                println!("  exl3     : {} matrices | codebooks={:?} | bpw={:?}", rep.exl3_matrices, rep.codebooks, rep.bpw_hist);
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
            let rep = verify_any_against_ref(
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
