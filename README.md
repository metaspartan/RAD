# RAD

**RAD** is a native multimodal LLM, VLM, image, and video generation inference engine in **Rust**, **Metal 4 / 4.1 (NAX + ANE)**, **ROCm/HIP (RDNA 3 / 3.5 / 4 WMMA + CDNA 1-4 / MI50)**, and **CUDA (Ampere / Ada / Hopper / Blackwell Tensor Cores + RDMA)**. Zero external inference framework dependencies across Apple Silicon (M1-M5), AMD RDNA 3/3.5/4 & CDNA/MI50 (`gfx906`-`gfx1201`), and NVIDIA Ampere through Blackwell (`sm_80`-`sm_121`), with optional multi-device HAT-TP networking (off by default).

![RAD Cross-Hardware & Cross-Engine Speedup Overview](assets/rad_hardware_overview.svg)

## Headline Benchmarks

| Platform | Workload | RAD | Comparison |
| --- | --- | --- | --- |
| **Apple M5 Max** | Inkling-2-Mini `UD-Q4_K_M` + DFlash2 | **`214.9 avg` / `276.1 tok/s`** (`7.0 ms` warm TTFT) | **`+17.1%`** vs Splash 1.7.3, **`3.19x`** oMLX, **`5.84x`** mlx-serve |
| **Apple M5 Max** | Inkling-2-Mini `UD-Q4_K_XL-v2` (No-Spec / `d=2048` / `B=32` / DFlash2) | **`107.3`** / **`101.9`** / **`2,038.7 agg`** / **`217.0 avg`** (**`3,319` `pp512`**, **`5,268` `pp2048`**, `31.8 ms` TTFT) | **`+51.5%`** `pp2048` (W8A8 NAX MoE worklist + `64x128` dynamic-K `I8` + direct-K Q8KV FA), **`+66.8%`** `B=32`, **`+44.3%`** vs Splash 1.7.3 |
| **Apple M5 Max** | Inkling-2-Mini Vision (Cold / Turn 2) | **`152.1 ms`** / **`57.3 ms`** (`194.4` / `253.4 tok/s`) | **`2.18x-2.22x`** faster TTFT vs Splash 1.7.3 |
| **Apple M5 Max** | Ternary-Bonsai-2.5-27B (`PQ2_0` / `PTQ1_0`, Metal 4.1) | **`61.3 tok/s`** (`1,122` `PP2048`, `100.6 ms` warm / **`120.2-126.9 ms`** cold TTFT) | **`2.03x`** dec / **`2.70x`** PP vs M5 Pro `llama.cpp`; **`2.10x-2.24x`** faster cold TTFT via load-time `Q2->T4` + `Q8->Q8_TP` pre-pack |
| **Apple M4 Pro** | Ternary-Bonsai-2.5-27B (`PQ2_0` / `PTQ1_0`, Plain) | **`26.58 tok/s`** (`136.0` `PP512`, `131.4` `PP2048`, `291 ms` TTFT) | **`+19.8%`** vs M4 Pro `llama.cpp` plain (`22.19`); beats MTP-on (`25.17`) & `125.9` PP |
| **Apple M5 Max** | Ternary-Bonsai-1.7B (`PQ2_0`) | **`513.3 tok/s`** (**`16,066` `PP512`**, **`9.2 ms`** warm / **`42.5 ms`** cold TTFT, `0.20 s` load) | Native `2.00 bpw` `T4_7B` + NAX `32x64` short-prompt (`-56%` cold TTFT) + `direct64` FA |
| **Apple M5 Max** | LFM3-1.7B Tri-Hybrid (`QAD-Q4_0`, Metal 4.1) | **`327.6 tok/s`** (**`17,701` `PP2048`**, **`6.8 ms`** warm / **`19.7-23.0 ms`** cold TTFT) | **`3.56x`** 2K decode, load-time `Q8_TP` + `float4` quad-Q8 RMSNorm + 8-SG FFN |
| **Apple M4 Pro** | Inkling-2-Mini + LFM3-1.7B (Apple9 + ANE) | **`181.3`** 4K / **`156.2`** LFM3 (`2,602` PP, `25.6 ms` TTFT) | Concurrent GPU + INT8 ANE FFN, `3.91 ms` ANE ViT |
| **Apple M5 Max** | FLUX.3 Klein 5.6B (`512` / `1K` / `2K` / `4K`, 4-step) | **`0.62 s`** / **`2.06 s`** / **`14.56 s`** / **`49.54 s`** | **`1.63x-2.27x`** faster than `mflux 0.24.0` |
| **AMD R9700** | FLUX.3 Klein 5.6B (`512` / `1K` / `2K` / `4K`, 4-step) | **`0.78 s`** / **`3.51 s`** / **`24.65 s`** / **`73.72 s`** | W8A8 INT8 `128x128` WMMA + head-major FP16 FA (**`1.44x`** 4K) |
| **DGX Spark (`sm_121`)** | FLUX.3 Klein 5.6B (`512` 4s / 16s / `1K` 4s / 16s) | **`1.06 s`** / **`3.35 s`** / **`4.61 s`** / **`14.84 s`** | W8A8 INT8 `cublasGemmEx` + pure-reg PTX FA2 (**`1.96x-2.40x`**) |
| **AMD R9700** | Inkling-2-Mini (`DFlash 2` / Hybrid `K=128` / `B=16`) | **`302.2`** / **`1,224.9`** / **`4,103.8 agg tok/s`** (`4,435` `pp2048`) | **`4.29x-17.37x`** decode & **`5.79x`** `pp2048` vs `llama.cpp` |
| **AMD Radeon 8060S (`gfx1151`, Win11)** | LFM3-1.7B Tri-Hybrid (`QAD-Q4_0`, RDNA 3.5 WMMA) | **`117.4 tok/s`** decode (`32.2 ms` TTFT) / **`1,593.8 tok/s`** prefill (`560 tok`) | Native RDNA 3 / 3.5 hardware WMMA + universal Windows auto-detect (`gfx906`-`gfx1201`) |
| **2x DGX Spark** | DeepSeek-V4.1-Flash-1017 EXL3 (`TP=2` RDMA) | **`63.3`** pure / **`269.5 tok/s`** hybrid (`132.5 ms` TTFT) | **`2.0x`** faster TTFT vs vLLM, `7 us` RDMA AllReduce |
| **1x / 2x DGX Spark** | LFM3-1.7B / Qwen3-VL-4B / Qwen3.8-27B (CUDA Graph + 200GbE RDMA) | **`166.9`** (`171.9` RDMA) / **`70.9`** (`94.9` RDMA) / **`13.2 tok/s`** | **`15.6 ms`** (`23.7x`) / **`35.2 ms`** (`12.1x`) cold TTFT via `tile8` Q4 DP4A + 32-lane coalesced SwiGLU/QKV + CUDA Graph |

Full tables, scaling curves, and architecture details are in [docs/benchmarks.md](docs/benchmarks.md).

## Quickstart

Prebuilt binaries and installers (Windows `setup.exe` / `.zip`, Linux universal/CUDA/ROCm + `.deb`, macOS ARM64) are on [GitHub Releases](https://github.com/metaspartan/RAD/releases).

```bash
# Build from source (Apple Silicon)
bash kernels/metal/build.sh && cargo build --release

# Serve an LLM or VLM (OpenAI & Anthropic APIs on :6733)
./target/release/rad serve -m /path/to/model-or-gguf --port 6733

# Serve FLUX.3 Klein image generation (up to 4K) or MiniMax H3 Turbo video generation
./target/release/rad serve --image-model /path/to/flux3-klein --port 6733
./target/release/rad video "A drone flight over snow-capped Alps at dawn" --video-model /path/to/minimax-h3-turbo --turbo --steps 4 -o out.mp4

# Optional multi-device HAT-TP / HAT-PP cluster networking (OFF by default; auto-RDMA on 200GbE)
./target/release/rad cluster serve --cluster-port 6735
./target/release/rad cluster run "Explain RDMA tensor parallelism" -m /path/to/model.gguf --cluster-mode auto
./target/release/rad cluster bench

# Interactive CLI / TUI chat client
cargo build --release -p rad-chat && ./target/release/rad-chat --url http://127.0.0.1:6733
```

See [docs/building.md](docs/building.md) for Linux ROCm/CUDA, Windows PowerShell, universal auto-detecting builds, Docker, Homebrew, and `.deb` packaging.

## Documentation

- [Benchmarks & Scaling](docs/benchmarks.md) - Full M5 Max, M4 Pro ANE, R9700 ROCm, and 2x DGX Spark CUDA results
- [Supported Models & Formats](docs/models.md) - All LLM, VLM, Hybrid SSM/GDN, MoE, and image architectures + GGUF/Safetensors/EXL3 formats
- [Building & Deployment](docs/building.md) - Metal, ROCm, CUDA, Windows, universal builds, `rad bench`, Docker, `.deb`, Homebrew
- [API & Configuration](docs/api.md) - OpenAI, Anthropic, fal.ai, ComfyUI, WebSocket, `/metrics`, environment variables
- [FLUX.3 Klein Image Generation](docs/flux3.md) - W8A8 INT8 DiT, ANE text encoder, and 4K tiled VAE

## Demo Videos

[RAD Chat CLI](assets/rad_chat_cli.mp4) | [RAD Chat TUI](assets/rad_chat_tui.mp4) | [8-User SSE (`2,342 tok/s`)](assets/rad_multiuser_x.mp4) | [Code Edit (`1,075 tok/s`)](assets/rad_promo_x.mp4)

## License

MIT - Copyright (c) 2026 Carsen Klock. See [LICENSE](LICENSE).
