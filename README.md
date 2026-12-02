# RAD

**RAD** is a native multimodal LLM, VLM, image, and video inference engine written in **Rust**, **Metal 4 / 4.1**, **ROCm/HIP**, and **CUDA**, with zero external inference framework dependencies.

![Inkling-2-Mini + DFlash 2: RAD vs. Other Engines Across Hardware](assets/rad_hardware_overview.svg)

## Supported Hardware

- **Apple Silicon (M1-M5):** Metal 3 / 4.0 / 4.1 NAX + CoreML ANE
- **AMD GPUs (Linux & Windows):** RDNA 3 / 3.5 / 4 (`gfx1100`-`gfx1201`), CDNA 1-4 (`gfx908`-`gfx950`), and MI50/MI50X (`gfx906`)
- **NVIDIA GPUs (Linux `amd64`/`arm64` & Windows):** Ampere through Blackwell (`sm_80`-`sm_121`, Jetson/Grace/DGX Spark) + ConnectX-7 RoCE v2 RDMA
- **Multi-Device Networking:** Optional HAT-TP / HAT-PP cluster mode (off by default, auto-discovers peers and RDMA)

## Highlights

| Platform | Workload | RAD Speed |
| --- | --- | ---: |
| **Apple M5 Max** | Inkling-2-Mini (DFlash 2 / `B=16` / Hybrid `B=16`) | **`302.3`** / **`1,335`** / **`2,456 tok/s`** (`5,275` `pp2048`) |
| **Apple M5 Max** | LFM3-1.7B (`B=1` / `B=16` Live SSE / `pp2048`) | **`327.6`** / **`1,810`** / **`17,701 tok/s`** |
| **Apple M5 Max** | Ternary-Bonsai-1.7B / 2.5-27B (`B=1` -> `B=16` Live) | **`513 -> 1,030`** / **`61.3 -> 166.1 tok/s`** |
| **Apple M5 Max** | FLUX.3 Klein 5.6B (`512` / `1K` / `4K`, 4-step) | **`0.62 s`** / **`2.06 s`** / **`49.54 s`** |
| **AMD R9700** | Inkling-2-Mini (DFlash 2 / Hybrid / `B=16` / `pp2048`) | **`302.2`** / **`1,225`** / **`4,104`** / **`4,435 tok/s`** |
| **AMD 8060S (Win11)** | LFM3-1.7B (`gfx1151` RDNA 3.5 WMMA) | **`117.4`** dec / **`2,462 tok/s`** PP (`29.5 ms` TTFT) |
| **2x DGX Spark** | DeepSeek-V4.1-Flash-1017 EXL3 (`TP=2` RDMA) | **`63.3`** pure / **`269.5 tok/s`** hybrid (`2.0x` TTFT vs vLLM) |

See [docs/benchmarks.md](docs/benchmarks.md) for full cross-engine comparisons, scaling curves, and kernel breakdowns.

## Quickstart

Prebuilt binaries, `.deb` packages, and multi-arch Docker images (`linux/amd64` ROCm/CUDA and `linux/arm64` CUDA, Windows `.exe`/`.zip`, macOS ARM64) are on [GitHub Releases](https://github.com/metaspartan/RAD/releases) and `ghcr.io/metaspartan/rad`.

```bash
# Build from source (Apple Silicon)
bash kernels/metal/build.sh && cargo build --release

# Serve an LLM or VLM (OpenAI & Anthropic APIs on :6733)
./target/release/rad serve -m /path/to/model-or-gguf --port 6733

# Generate images (FLUX.3 Klein) or videos (MiniMax H3 Turbo)
./target/release/rad serve --image-model /path/to/flux3-klein --port 6733
./target/release/rad video "A drone flight over snow-capped Alps" --video-model /path/to/minimax-h3-turbo --turbo --steps 4 -o out.mp4

# Optional multi-device cluster (OFF by default)
./target/release/rad cluster serve --cluster-port 6735
./target/release/rad cluster run "Explain RDMA tensor parallelism" -m /path/to/model.gguf

# Interactive CLI / TUI chat client
cargo build --release -p rad-chat && ./target/release/rad-chat --url http://127.0.0.1:6733
```

## Documentation

- [Benchmarks & Scaling](docs/benchmarks.md) - Full M5 Max, M4 Pro, R9700, 8060S, and DGX Spark results
- [Supported Models & Formats](docs/models.md) - LLMs, VLMs, Hybrid SSM/GDN, MoE, image/video, and quant formats
- [Building & Deployment](docs/building.md) - Metal, ROCm, CUDA, Windows, universal builds, Docker, `.deb`, Homebrew
- [API & Configuration](docs/api.md) - OpenAI, Anthropic, fal.ai, ComfyUI, WebSocket, `/metrics`, env vars
- [FLUX.3 Klein Image Generation](docs/flux3.md) - W8A8 INT8 DiT, ANE text encoder, and 4K tiled VAE

## Demo Videos

[RAD Chat CLI](assets/rad_chat_cli.mp4) | [RAD Chat TUI](assets/rad_chat_tui.mp4) | [8-User SSE (`2,342 tok/s`)](assets/rad_multiuser_x.mp4) | [Code Edit (`1,075 tok/s`)](assets/rad_promo_x.mp4)

## License

MIT - Copyright (c) 2026 Carsen Klock. See [LICENSE](LICENSE).
