# RAD

**RAD** is a native multimodal LLM, VLM, image, video, LoRA fine-tuning, and benchmarking engine written in **Rust**, **Metal 4 / 4.1**, **ROCm/HIP**, and **CUDA**, with zero external inference framework dependencies.

![Inkling-2-Mini + DFlash 2: RAD vs. Other Engines Across Hardware](assets/rad_hardware_overview.svg)

## Supported Hardware

- **Apple Silicon (M1-M5):** Metal 3 / 4.0 / 4.1 NAX + CoreML ANE
- **AMD GPUs (Linux & Windows):** RDNA 3 / 3.5 / 4 (`gfx1100`-`gfx1201`), CDNA 1-4 (`gfx908`-`gfx950`), and MI50/MI50X (`gfx906`)
- **NVIDIA GPUs (Linux `amd64`/`arm64` & Windows):** Ampere through Blackwell (`sm_80`-`sm_121`, Jetson/Grace/DGX Spark) + ConnectX-7 RoCE v2 RDMA
- **Multi-Device Networking:** Optional HAT-TP / HAT-PP cluster mode (off by default, auto-discovers peers and RDMA)

## Highlights

| Platform | Workload | RAD Speed |
| --- | --- | ---: |
| **Apple M5 Max** | Inkling-2-Mini (DFlash 2 / `B=8` / `B=16` / Hybrid `B=16`) | **`302.3`** / **`1,292`** / **`1,646`** / **`3,608 tok/s`** (`5,335` 4K PP) |
| **Apple M5 Max** | LFM3-1.7B (`B=1` / `B=16` Live SSE / `pp2048`) | **`327.6`** / **`1,810`** / **`17,701 tok/s`** |
| **Apple M5 Max** | Ternary-Bonsai-1.7B / 2.5-27B (`B=1` -> `B=16` Live) | **`513 -> 1,030`** / **`61.3 -> 166.1 tok/s`** |
| **Apple M5 Max** | FLUX.3 Klein 5.6B (`512` / `1K` / `2K` / `4K`, 4-step) | **`0.53 s`** / **`2.06 s`** / **`13.43 s`** / **`49.54 s`** (`1K` 16-step `7.57 s`) |
| **Apple M5 Max / R9700 / Spark** | MiniMax H3 & H3 Turbo (`dh=64` 3D VAE FlashAttn + INT8 Q8_0) | **`0.149 s`** / **`0.108 s`** (`45.8 TFLOPS`, `368x`) / **`0.120 s`** (`41.3 TFLOPS`, `332x`) |
| **AMD R9700** | Inkling-2-Mini (DFlash 2 / `B=8` SSE / Hybrid `B=16` / `pp2048`) | **`302.2`** / **`381.2`** (`103.0 ms` TTFT) / **`4,104`** / **`4,435 tok/s`** |
| **AMD R9700** | FLUX.3 Klein 5.6B (`512` / `1K` / `2K`, 4-step Fused QK-RoPE + WMMA) | **`0.66 s`** (`97 ms` VAE) / **`2.86 s`** (`409 ms` VAE) / **`20.44 s`** (`-1.13 s`) |
| **AMD R9700 / DGX Spark / M4 Pro** | Z-Image-Turbo (`Q8_0`, 8-step, **`31.88 dB` PSNR** vs Diffusers BF16) | **`1.32 s`** / **`6.27 s`** (`1K`, faster than Diffusers) \| **`2.02 s`** / **`9.21 s`** \| **`18.34 s`** / **`83.83 s`** |
| **AMD R9700 / DGX Spark / M4 Pro** | Qwen-Image-2.1-Turbo (`Q8_0`, 8-step, 64-ch RGBA VAE, Prefix KV Cache) | **`1.84 s`** (**`6.75x`**) / **`8.03 s`** (**`3.19x`** vs Diffusers) \| **`2.83 s`** / **`10.76 s`** \| **`23.84 s`** / **`104.28 s`** |
| **AMD 8060S (Win11)** | LFM3-1.7B (`gfx1151` RDNA 3.5 WMMA) | **`117.4`** dec / **`2,462 tok/s`** PP (`29.5 ms` TTFT) |
| **2x DGX Spark** | DeepSeek-V4.1-Flash-1017 EXL3 (`TP=2` RDMA, `B=1` / `B=8` / Hybrid) | **`83.7`** / **`123.5`** / **`269.5 tok/s`** (`33.4-140.4 ms` TTFT) |

See [docs/benchmarks.md](docs/benchmarks.md) for full cross-engine comparisons, scaling curves, and kernel breakdowns.

## Quickstart

Prebuilt binaries, `.deb` packages, and multi-arch Docker images (`linux/amd64` ROCm/CUDA and `linux/arm64` CUDA, Windows `.exe`/`.zip`, macOS ARM64) are on [GitHub Releases](https://github.com/metaspartan/RAD/releases) and `ghcr.io/metaspartan/rad`.

```bash
# Build from source (Apple Silicon)
bash kernels/metal/build.sh && cargo build --release

# Serve an LLM or VLM (OpenAI & Anthropic APIs on :6733)
./target/release/rad serve -m /path/to/model-or-gguf --port 6733

# Generate or edit images (FLUX.3 Klein, FLUX.2, Z-Image-Turbo, Qwen-Image-2.1) or videos (MiniMax H3 Turbo)
./target/release/rad serve --image-model /path/to/flux3-klein --port 6733
./target/release/rad imagine "A neon sign reading Z IMAGE RAD" --image-model /path/to/z-image-turbo --q8 -o out.png
./target/release/rad imagine "A neon sign reading QWEN 2.1 RAD" --image-model /path/to/qwen-image-2.1-turbo --q8 -o out.png
./target/release/rad video "A drone flight over snow-capped Alps" --video-model /path/to/minimax-h3-turbo --turbo --steps 4 -o out.mp4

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
