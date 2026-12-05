# RAD

**RAD** is a native multimodal LLM, VLM, image, video, LoRA fine-tuning, and benchmarking engine written in **Rust**, **Metal 4 / 4.1**, **ROCm/HIP**, and **CUDA**, with zero external inference framework dependencies.

![Qwen4-35B-A3B: RAD v0.53.0 vs oMLX, llama.cpp & TensorFold](assets/rad_qwen4_35b_a3b.svg)

## Supported Hardware

- **Apple Silicon (M1-M5):** Metal 3 / 4.0 / 4.1 NAX + CoreML ANE
- **AMD GPUs (Linux & Windows):** RDNA 3 / 3.5 / 4 (`gfx1100`-`gfx1201`), CDNA 1-4 (`gfx908`-`gfx950`), and MI50/MI50X (`gfx906`)
- **NVIDIA GPUs (Linux `amd64`/`arm64` & Windows):** Ampere through Blackwell (`sm_80`-`sm_121`, Jetson/Grace/DGX Spark) + ConnectX-7 RoCE v2 RDMA
- **Multi-Device Networking:** Optional HAT-TP / HAT-PP cluster mode (off by default, auto-discovers peers and RDMA)

## Highlights

| Platform | Workload | RAD Speed |
| --- | --- | ---: |
| **Apple M5 Max** | **Qwen4-35B-A3B** (`UD-Q4_K_M` / `oQ4e-mtp`, Metal 4.1 NAX Split-K Tree FA + **DFlash 2** + HC-MTP + FP16 GDN + `Q2_U` LM Head) | **`283.4`** Code (**`2.15x`** vs oMLX, `303.3` `rad run`) / **`216.8`** 2K Code / **`290.5`** Math (**`2.19x`**) / **`349.3`** Rewrite (**`2.64x`**) / **`203.9-251.9`** MTP / **`365.4`** `B=4` (**`2.38x`**) / **`604.6 tok/s`** `B=8` (**`2.24x`**, **`4,479.0`** `pp2048`, **`31.5-54.1 ms`** TTFT, `133.9` AR) |
| **AMD R9700** | **Qwen4-35B-A3B** (`UD-Q4_K_M`, RDNA 4 INT8 WMMA + Zero-LDS Small-`b` MoE + Chunk32 GDN + **DFlash 2** + `Q2_U` LM Head + **1M Ctx**) | **`302.9`** Code (**`3.11x`** vs llama.cpp, `330.6` `rad run`) / **`307.8`** 2K Code / **`350.0`** Math (**`2.91x`**) / **`210.4`** Prose / **`388.1`** Rewrite (**`3.99x`**) / **`230.7-284.1`** MTP (`213.4` Sampled) / **`148.2`** AR (**`2.26x`**) / **`366.6`** `B=4` (**`2.26x`**) / **`507.2 tok/s`** `B=8` (**`2.15x`**, **`6,127.8`** `pp2048`, **`31.5 ms`** TTFT) |
| **NVIDIA DGX Spark** | **Qwen4-35B-A3B** (`UD-Q4_K_M`, CUDA `sm_121` `dh=256` WMMA FA + `M=16xN=64` WMMA MoE + Split-K Tree FA + **DFlash 2**, vs **TensorFold v1.3.8**) | **`201.2`** Code (**`4.86x`** vs TensorFold `41.4`, `227.1` `rad run`) / **`150.7`** 2K Code (**`+31%`**) / **`211.2`** Math (**`5.10x`**) / **`217.1`** Rewrite (**`5.24x`**) / **`138.4-171.1`** MTP (**`2.38x-2.94x`** vs `58.1`) / **`80.0`** AR (**`2.42x`** vs `33.1`, `64/64` exact) / **`223.6`** `B=4` / **`338.5`** `B=8` (**`1,772.9`** `pp2048` **`+47%`**, **`57.2 ms`** TTFT) |
| **Apple M5 Max** | Inkling-2-Mini (DFlash 2 / `B=8` / `B=16` / Hybrid `B=16`) | **`302.3`** / **`1,292`** / **`1,646`** / **`3,608 tok/s`** (`5,335` 4K PP) |
| **Apple M5 Max** | **Qwen3.8-27B** (UBTree NAX Tree-FA + MTP) & **Qwen3.6-35B-A3B** (NAX `Q4_0_TP` MoE MTP) | **`155.7 tok/s`** Q3.8 UBTree 2K (`4.93x`, `150.3` Code, **`224.3`** MTP Rewrite) \| **`224.4 tok/s`** Q3.6 Sampled (`218.7` Code, **`575.9`** Rewrite `4.19x`, `4,995` `pp2048`) |
| **Apple M5 Max** | LFM3-1.7B (`B=1` / `SuffixSpec` Rewrite / `B=16` Live SSE / `pp2048`) | **`327.6`** / **`1,220.5`** (`3.98x`, `64/64`) / **`1,810`** / **`22,705 tok/s`** (`6.4 ms` TTFT) |
| **Apple M5 Max** | Ternary-Bonsai-1.7B / 2.5-27B (`B=1` / `SuffixSpec` Rewrite / `B=16` Live) | **`513`** / **`521`** / **`1,030`** \| **`61.3`** / **`212.3`** (`3.49x`, `64/64`) / **`166.1 tok/s`** |
| **Apple M5 Max** | FLUX.3 Klein 5.6B (`512` / `1K` / `2K` / `4K`, 4-step) | **`0.53 s`** / **`2.06 s`** / **`13.43 s`** / **`49.54 s`** (`1K` 16-step `7.57 s`) |
| **Apple M5 Max** | **Z-Image-Turbo** & **Qwen-Image-2.1-Turbo** (8-step Metal 4.1 NAX Sage2 + Fused Norm-I8) | **`1.22 s`** / **`5.60 s`** Z-Image (`1.20x` vs Diffusers R9700) \| **`1.53 s`** / **`7.49 s`** Qwen-2.1 (`3.42x` vs Diffusers) |
| **Apple M5 Max / R9700 / Spark** | MiniMax H3 & H3 Turbo (`dh=64` 3D VAE FlashAttn v2 + INT8 Q8_0) | **`0.149 s`** / **`0.135 s`** (`36.7 TFLOPS`, `cos=0.9999`) / **`0.097 s`** (`50.9 TFLOPS`, `409x`) |
| **AMD R9700** | Inkling-2-Mini (DFlash 2 / `B=16` DFlash 2 / `B=32` No-Spec / Hybrid `B=16`) | **`283.6`** (`108.5` GQA-3 tree prose) / **`1,508.4`** / **`1,731.7`** (**`+46.7%`**) / **`4,274.4 tok/s`** (`4,767` `pp2048`) |
| **AMD R9700** | **Qwen3.8-27B** & **Qwen3.6-35B-A3B** (Native GPU MTP / MoE MTP + Tiled `dh=256` GQA) | **`84.0 tok/s`** Q3.8 Code (`2.51x`, **`239.5`** Rewrite `7.16x`, `1,689` `pp2048` `2.03x`) \| **`258.5 tok/s`** Q3.6 Code (`1.90x`, **`516.8`** Rewrite `3.80x`, `3,105` `pp512`, `64/64` exact) |
| **Apple M4 Pro** | **Qwen3.8-27B** & **Qwen3.6-35B-A3B** (Native MTP + `16x8` Split-K `simdgroup_half8x8`) & Inkling-2-Mini | **`23.3`** Q3.8 Sampled (`37.9` Rewrite, `2.2x` faster verify) \| **`83.0`** Q3.6 Sampled (`78.8` Code, **`117.2`** Rewrite, `64/64` exact) \| **`411.9 agg tok/s`** Inkling `B=16` Hybrid |
| **AMD R9700 / DGX Spark** | FLUX.3 Klein 5.6B (`512` / `1K`, 4-step L2-swizzled WMMA + fused F16-SwiGLU-I8 + FA2 v2) | **`0.432 s`** / **`1.878 s`** (`2.49x` vs mflux, sub-1.9s 1K) \| **`0.85 s`** / **`3.68 s`** (`1.27x` vs mflux) |
| **AMD R9700 / DGX Spark / M4 Pro** | Z-Image-Turbo (`Q8_0` / `Q4_0`, 8-step, **`30.71-31.88 dB` PSNR** vs Diffusers) | **`0.933 s`** / **`4.298 s`** (`1.56x` vs Diffusers) \| **`1.93 s`** / **`8.92 s`** \| **`15.85 s`** / **`76.13 s`** (`-15.61 s` cold) |
| **AMD R9700 / DGX Spark / M4 Pro** | Qwen-Image-2.1-Turbo (`Q8_0`, 8-step, 64-ch RGBA VAE, Direct AdaLN-I8 + Fused F16-SwiGLU-I8) | **`1.090 s`** (**`11.39x`**) / **`5.088 s`** (**`5.04x`** vs Diffusers) \| **`2.30 s`** / **`10.25 s`** \| **`20.01 s`** / **`93.61 s`** |
| **AMD 8060S (Win11)** | LFM3-1.7B (`gfx1151` RDNA 3.5 WMMA) | **`117.4`** dec / **`2,462 tok/s`** PP (`29.5 ms` TTFT) |
| **NVIDIA DGX Spark** | Qwen3.8-Flash-Next (`125B-A6B`, `qwen4exp`, 100% GPU HC + Stacked `Q4_0` MoE + CUDA Graph) | **`32.0 tok/s`** decode (**`+7.0%`** CUDA Graph) \| **`169.3 tok/s`** short PP (`165 ms`) \| 2-node HAT-PP ready |
| **NVIDIA DGX Spark** | Qwen3.8-27B + **Native MTP** (`--mtp`, CUDA Graph verify + 2-row DP4A + `Q4_0` LM head) / **UBTree** / **TurboQuant** | **`39.7 tok/s`** Code (`3.00x`, `64/64` exact) \| **`30.8 tok/s`** Math/Sampled (`T=1.0`, GPU sampler) \| **`121.0 tok/s`** Rewrite (`9.12x`) \| **`63.9 tok/s`** UBTree \| **`60.6 tok/s`** `tq4` |
| **NVIDIA DGX Spark** | Qwen3.6-35B-A3B (`UD-Q4_K_M`, 256x8 **Native GPU MoE MTP** + Expert-Grouped MoE + CUDA Graph verify) | **`154.4 tok/s`** Code (`1.87x`, `64/64` exact) \| **`142.6 tok/s`** Sampled (`T=1.0`) \| **`127.2`** Math \| **`104.6`** Prose \| **`1,124.3 tok/s`** `pp2048` (**`2.39x`**) |
| **2x DGX Spark** | DeepSeek-V4.1-Flash-1017 EXL3 (`TP=2` RDMA + Fused `wq_b` WHT + 48-SM `wo_a` + Multi-Block DSpark) & **GLM-5.3-Flash** (`KDA+DSA`) | **`80.9-83.7`** (`+22.8%` `B=1` code) / **`59.9-73.7`** (`+28.3%` `B=2`) / **`107.5-123.5`** (`B=8`) / **`269.5 tok/s`** (`33.4-38.0 ms` TTFT) |

See [docs/benchmarks.md](docs/benchmarks.md) for full cross-engine comparisons, scaling curves, and kernel breakdowns.

![Qwen4-35B-A3B: RAD v0.53.0 vs TensorFold v1.3.8](assets/rad_vs_tensorfold_qwen4.svg)

![Inkling-2-Mini + DFlash 2: RAD vs. Other Engines Across Hardware](assets/rad_hardware_overview.svg)

![Image Generation Speed: RAD vs. Diffusers and mflux Across Hardware](assets/rad_image_gen_comparison.svg)

## Quickstart

Prebuilt binaries, `.deb` packages, and multi-arch Docker images (`linux/amd64` ROCm/CUDA and `linux/arm64` CUDA, Windows `.exe`/`.zip`, macOS ARM64) are on [GitHub Releases](https://github.com/metaspartan/RAD/releases) and `ghcr.io/metaspartan/rad`.

```bash
# Build from source (Apple Silicon)
bash kernels/metal/build.sh && cargo build --release

# Ollama-style one-command auto-download & serve (see `rad list` and docs/models.md for all HuggingFace links)
./target/release/rad list
./target/release/rad serve z-image-turbo
./target/release/rad serve qwen-image-2.1-turbo
./target/release/rad serve inkling-2-mini
./target/release/rad serve qwen3.8-27b

# Or serve any local GGUF / Safetensors path directly (OpenAI, Anthropic, fal.ai & ComfyUI APIs on :6733)
# Optional TurboQuant KV cache compression: --kv-cache tq4 (3.46x KV) or --kv-cache tq3 (4.41x KV)
# Optional zero-dependency Web UI console (OFF by default): --ui --ui-port 3342
./target/release/rad serve -m /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --kv-cache tq3 --port 6733 --ui --ui-port 3342

# Generate or edit images (FLUX.3 Klein, FLUX.2, Z-Image-Turbo, Qwen-Image-2.1) or videos (MiniMax H3 Turbo)
./target/release/rad imagine z-image-turbo "A neon sign reading Z IMAGE RAD" -o out.png
./target/release/rad imagine qwen-image-2.1-turbo "A neon sign reading QWEN 2.1 RAD" -o out.png
./target/release/rad video minimax-h3-turbo "A drone flight over snow-capped Alps" --turbo --steps 4 -o out.mp4

# Optional multi-device cluster (OFF by default)
./target/release/rad cluster serve --cluster-port 6735
./target/release/rad cluster run "Explain RDMA tensor parallelism" -m /path/to/model.gguf

# Distill a teacher model, train a native GPU LoRA (.radlora), and run built-in evals
./target/release/rad distill --teacher-url http://127.0.0.1:8888 --teacher-model DeepSeek-V4.1-Flash-1017 -o distilled.jsonl
./target/release/rad train -m /path/to/student.gguf --dataset distilled.jsonl --rank 16 -o adapter.radlora
./target/release/rad eval -m /path/to/student.gguf --compare-lora adapter.radlora --suites humaneval,terminal-bench,swe-bench,gsm8k

# Interactive CLI / TUI chat client
cargo build --release -p rad-chat && ./target/release/rad-chat --url http://127.0.0.1:6733
```

## Documentation

- [Benchmarks & Scaling](docs/benchmarks.md) - Full M5 Max, M4 Pro, R9700, 8060S, and DGX Spark results
- [SDK & Library Usage](docs/sdk.md) - Embed RAD in Rust (`rad-sdk`), C/C++/Go/Swift (`librad_sdk`), and Python (`rad_sdk`)
- [LoRA Training, Distillation & Benchmarks](docs/training.md) - Native GPU LoRA training (`.radlora`), teacher distillation, and `rad eval`
- [Supported Models & Formats](docs/models.md) - LLMs, VLMs, Hybrid SSM/GDN, MoE, image/video, and quant formats
- [Building & Deployment](docs/building.md) - Metal, ROCm, CUDA, Windows, universal builds, Docker, `.deb`, Homebrew
- [API & Configuration](docs/api.md) - OpenAI, Anthropic, fal.ai, ComfyUI, WebSocket, `/metrics`, env vars
- [FLUX.3 Klein Image Generation](docs/flux3.md) - W8A8 INT8 DiT, ANE text encoder, and 4K tiled VAE

## Demo Videos

[RAD Chat CLI](assets/rad_chat_cli.mp4) | [RAD Chat TUI](assets/rad_chat_tui.mp4) | [8-User SSE (`2,342 tok/s`)](assets/rad_multiuser_x.mp4) | [Code Edit (`1,075 tok/s`)](assets/rad_promo_x.mp4)

## License

MIT - Copyright (c) 2026 Carsen Klock. See [LICENSE](LICENSE).
