# RAD

**RAD** is a high-performance multimodal LLM and image generation inference engine written in **Rust**, **Metal 4 (NAX + ANE)**, **ROCm/HIP**, and **CUDA**.

It natively accelerates Apple Silicon (**M4 / M5 Max**), **AMD Radeon AI PRO R9700 (`gfx1201`)**, and **NVIDIA Blackwell (`sm_121`, 2x DGX Spark over ConnectX-7 RDMA)** with zero external inference framework dependencies.

## Supported Models & Modalities

| Model / Family | Platforms | Key Capabilities |
| --- | --- | --- |
| **Inkling-2-Mini** (`Q4_K_M`, `Q4_K_XL-v2`, `NVFP4`, `Q8_0`) | Apple Silicon (Metal 4 NAX), AMD R9700 (ROCm), CUDA | DFlash 2 tree speculation, DSpark, hybrid `K=128` lookup, GPU Vision (`mmproj-F16.gguf`), 256K context |
| **DeepSeek-V4.1-Flash-1017** (EXL3 2-6 bpw) | 2x NVIDIA DGX Spark (`sm_121`, CUDA + RoCE v2 RDMA) | EXL3 `mul1` Tensor Core MMA, 384-expert EP=2 MoE, Engram FP8, DSpark MTP, DSML tools |
| **FLUX.3 Klein** (`Q4_K_M`, `Q8_0`) | Apple Silicon (Metal 4 NAX), AMD ROCm, CUDA | W8A8 INT8 NAX GEMM, `32x128` SageAttention, tiled VAE up to **4K (`3840x2160` / `4096x4096`)**, OpenAI / fal.ai / ComfyUI APIs |
| **General LLMs** (Llama, Qwen, Gemma, Mistral) | Metal, ROCm, CUDA | GGUF & Safetensors, GQA, RoPE/YaRN, QK-Norm, SwiGLU/GeGLU, continuous batching |

## Headline Benchmarks

| Platform | Workload | RAD Performance | Comparison |
| --- | --- | --- | --- |
| **Apple M5 Max (Metal 4 NAX)** | Inkling-2-Mini `UD-Q4_K_M` + DFlash2 (5-prompt avg) | **`214.9 tok/s`** (`76.1 ms` TTFT, `7.0 ms` warm) | **`+17.1%`** vs Splash 1.7.3 (`183.5`), **`3.19x`** oMLX, **`5.84x`** mlx-serve |
| **Apple M5 Max (Metal 4 NAX)** | Inkling-2-Mini `UD-Q4_K_XL-v2` + DFlash2 (5-prompt avg) | **`217.0 tok/s`** (`958.6 ms` 3K TTFT) | **`+44.3%`** vs Splash 1.7.3 (`150.4`), sweeps every prompt (`160.6` 3K) |
| **Apple M5 Max (Metal 4 NAX)** | FLUX.3 Klein (`512px` / `1024px` / `2K` / `4K`, 4 steps) | **`0.86 s`** / **`3.27 s`** / **`23.45 s`** / **`71.88 s`** | **`1.17x-1.47x`** faster than `mflux 0.24.0` (`MLX 0.32.5`) across all sizes |
| **AMD R9700 (`gfx1201`, ROCm)** | Inkling-2-Mini (`DFlash 2` / Hybrid `K=128` / `B=16`) | **`302.2`** / **`1,224.9`** / **`4,103.8 agg tok/s`** | **`4.29x-17.37x`** decode & **`5.79x`** `pp2048` vs `llama.cpp` |
| **2x DGX Spark (`sm_121`, CUDA)** | DeepSeek-V4.1-Flash-1017 EXL3 (`TP=2` RDMA) | **`63.3`** pure / **`269.5 tok/s`** hybrid (`132.5 ms` TTFT) | **`2.0x`** faster TTFT vs vLLM, `7 us` ConnectX-7 RDMA AllReduce |

Full benchmark tables, charts, and long-context scaling are in [docs/benchmarks.md](docs/benchmarks.md).

## Quickstart

### Build (Apple Silicon / AMD ROCm)

```bash
bash kernels/build.sh
cargo build --release
```

### Serve an LLM (OpenAI & Anthropic APIs on `:6733`)

```bash
./target/release/rad serve -m /path/to/Inkling-2-Mini-UD-Q4_K_XL-v2.gguf --port 6733
```

### Serve FLUX.3 Klein Image Generation (up to 4K)

```bash
./target/release/rad serve --image-model /path/to/flux3-klein --port 6733
```

### Interactive Chat CLI / TUI (`rad-chat`)

```bash
cargo build --release -p rad-chat
./target/release/rad-chat --url http://127.0.0.1:6733
```

### Build & Run CUDA Backend (2x DGX Spark `sm_121`)

```bash
bash kernels/cuda/build.sh
cargo build --release --manifest-path crates/rad-dsv41/Cargo.toml
```

## Documentation

- [Benchmarks & Scaling](docs/benchmarks.md) - M5 Max (LLM + FLUX.3), R9700 (2K-256K + multi-user), and 2x DGX Spark RDMA results
- [Building & Deployment](docs/building.md) - Platform setup, model weights, `rad bench`, Docker, `.deb`, Homebrew, Flatpak, and repo layout
- [API & Configuration](docs/api.md) - OpenAI, Anthropic, fal.ai, ComfyUI, WebSocket, `/metrics`, and environment variables
- [FLUX.3 Klein Image Generation](docs/flux3.md) - W8A8 INT8 NAX + SageAttention, 4K tiled VAE decoding, and image API examples

## Demo Videos

- [RAD Chat CLI Demo](assets/rad_chat_cli.mp4) | [RAD Chat TUI Demo](assets/rad_chat_tui.mp4) | [8-User Concurrent SSE (`2,342 tok/s`)](assets/rad_multiuser_x.mp4) | [Single-User Code Edit (`1,075 tok/s`)](assets/rad_promo_x.mp4)

## License

MIT - Copyright (c) 2026 Carsen Klock. See [LICENSE](LICENSE).
