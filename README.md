# RAD

**RAD** is a high-performance multimodal LLM, VLM, and image generation inference engine written in **Rust**, **Metal 4 (NAX + ANE)**, **ROCm/HIP (RDNA 4 WMMA)**, and **CUDA (Blackwell Tensor Cores + cuBLAS)**.

It natively accelerates **Apple Silicon (M1-M5 Max)**, **AMD Radeon AI PRO R9700 (`gfx1201`)**, and **NVIDIA Blackwell (`sm_121`, DGX Spark + ConnectX-7 RDMA)** with zero external inference framework dependencies.

## Supported Models & Formats

| Family / Modality | Platforms | Key Capabilities |
| --- | --- | --- |
| **Inkling-2-Mini** | Metal 4 NAX + ANE, ROCm, CUDA | DFlash 2 tree speculation, DSpark, hybrid `K=128`, GPU/ANE Vision (`mmproj-F16.gguf`), 256K ctx |
| **DeepSeek-V4.1-Flash-1017** | 2x DGX Spark (`sm_121`, CUDA + RDMA) | EXL3 `mul1` Tensor Core MMA, 384-expert EP=2 MoE, Engram FP8, DSpark MTP, DSML tools |
| **FLUX.3 Klein 5.6B (up to 4K)** | Metal 4 NAX + ANE, ROCm WMMA, CUDA Tensor Cores | W8A8 INT8 NAX / WMMA / cuBLAS DiT + tiled VAE up to `4096x4096`, OpenAI / fal.ai / ComfyUI APIs |
| **General Dense & Hybrid LLMs / VLMs** | Metal 4 NAX + ANE, ROCm WMMA, CUDA Tensor Cores | **LiquidAI LFM3-1.7B (Tri-Hybrid ShortConv + SWA + Partial-RoPE Full Attn)**, **LFM2 / LFM2.5 / LFM2-MoE**, **PrismML Ternary-Bonsai 1 / 2 / 2.5 (`Q1_0`, `PQ1_0`, `Q2_0`, `PQ2_0`, `PTQ1_0`)**, **GLM-5.3-Flash (`glm5-next` MLA + mHC + KDA + DSA)**, **GLM-5 / GLM-4.5**, **Qwen3 / Qwen3-MoE / Qwen3-VL / Qwen3.8**, **Llama 3.x / Llama 4 (MoE + iRoPE)**, **Gemma 2/3/4**, **BitNet (1.58-bit ternary)**, **Mistral 3 / Mixtral**, **DeepSeek-V3/R1 (MLA)**, **Phi-4**, **gpt-oss**, **MiniMax-M2**, **Olmo 2/3**, **Cohere** |

**Weight Formats:** GGUF (`Q1_0`, `PQ1_0` Bonsai 1-bit, `Q2_0`, `PQ2_0`, `PTQ1_0` Bonsai 2/2.5 Ternary, `TQ1_0`, `TQ2_0`, `Q2_K`, `Q3_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q4_0`, `Q4_K_M`, `Q4_K_XL`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, `FP8`, `BF16`, `F16`, `F32`) and Safetensors (`BF16`, `F16`, `F32`, block-scaled `FP8`, `MXFP4`, `NVFP4`, `MLX 2/3/4/5/6/8-bit`).

## Headline Benchmarks

![RAD Cross-Hardware & Cross-Engine Speedup Overview](assets/rad_hardware_overview.svg)

| Platform | Workload | RAD Performance | Comparison |
| --- | --- | --- | --- |
| **Apple M5 Max (Metal 4 NAX)** | Inkling-2-Mini `UD-Q4_K_M` + DFlash2 (5-prompt avg / peak) | **`214.9 avg` / `276.1 tok/s`** (`865.4 ms` 3K TTFT, `7.0 ms` warm) | **`+17.1%` avg (`+38%` Math)** vs Splash 1.7.3 (`183.5`), **`3.19x`** oMLX, **`5.84x`** mlx-serve |
| **Apple M5 Max (Metal 4 NAX)** | Inkling-2-Mini `UD-Q4_K_XL-v2` (No-Spec / + DFlash2 avg / peak) | **`103.3` No-Spec (`77.0` @ 2K) / `217.0 avg` / `271.4 tok/s`** | **`+13.9%`** No-Spec (`half4` NAX MoE + Split-K + fused router/tail), **`+44.3%`** vs Splash 1.7.3 |
| **Apple M5 Max (Metal 4 NAX)** | Inkling-2-Mini Vision (`mmproj-F16.gguf`, Cold / Turn 2) | **`152.1 ms`** / **`57.3 ms`** (`194.4` / `253.4 tok/s`) | **`2.18x`** / **`2.22x`** faster TTFT & **`1.36x-1.77x`** decode vs Splash 1.7.3 |
| **Apple M5 Max (Metal 4 NAX)** | PrismML Ternary-Bonsai-1.7B (`PQ2_0`, `442 MB` native GPU `Q2_0`) | **`416.6` CLI / `402.2 tok/s` Short** (`9,587 tok/s` PP, `0.20 s` load) | Native 2-bit ternary `PQ2_0`/`PTQ1_0`/`Q2_0` + fused GU-Act & QKV (`15.1 ms` TTFT) |
| **Apple M5 Max (Metal 4 NAX)** | LiquidAI LFM3-1.7B Tri-Hybrid (`QAD-Q4_0`, Short / 2K ctx / PP2048) | **`288.3` CLI / `285.4` Short / `275.1 tok/s` @ 2K** (`13,039 tok/s` PP) | **`3.52x`** faster 2K decode via fused ShortConv/GU-Act/RMSNorm + Split-K GQA (`14.7 ms` TTFT) |
| **Apple M5 Max (Metal 4 NAX)** | FLUX.3 Klein 5.6B (`512px` / `1024px` / `2K` / `4K`, 4 steps) | **`0.68 s`** warm (`0.74 s` cold) / **`2.62 s`** warm (`2.67 s` cold) / **`16.36 s`** / **`49.54 s`** | **`1.49x-1.95x`** faster than `mflux 0.24.0` (`MLX 0.32.5`) across all sizes (`9.20 s` 16-step 1024px) |
| **Apple M4 Pro (Apple9 + ANE)** | Inkling-2-Mini (`DFlash 2`) + LFM3-1.7B + ANE ViT (`1024x4096`) | **`174.0`** Long3K / **`149.5`** LFM3 (`142.1` @ 2K) / **`3.91 ms`** ANE MLP | Zero-spill `32x64` SG Q4/F32/BF16 + fused Apple9 Q4/Split-K GQA + CoreML ANE |
| **AMD R9700 (`gfx1201`, ROCm 10.2)** | Inkling-2-Mini (`DFlash 2` / Hybrid `K=128` / `B=16`) | **`302.2`** / **`1,224.9`** / **`4,103.8 agg tok/s`** | **`4.29x-17.37x`** decode & **`5.79x`** `pp2048` vs `llama.cpp` |
| **AMD R9700 (`gfx1201`, ROCm 10.2)** | FLUX.3 RDNA 4 WMMA Kernels (Q4 GEMM / Bidir Attn / VAE Conv) | **`82.1`** / **`30.9`** / **`15.5 TFLOPS`** | `0.24 ms` / `0.42 ms` / `0.31 ms` (`1.9e-5` parity) |
| **2x DGX Spark (`sm_121`, CUDA)** | DeepSeek-V4.1-Flash-1017 EXL3 (`TP=2` RDMA) | **`63.3`** pure / **`269.5 tok/s`** hybrid (`132.5 ms` TTFT) | **`2.0x`** faster TTFT vs vLLM, `7 us` ConnectX-7 RDMA AllReduce |

Full benchmark tables and scaling curves are in [docs/benchmarks.md](docs/benchmarks.md).

## Quickstart

### Build (Apple Silicon / Windows / Linux ROCm / CUDA / Universal)

```bash
# Apple Silicon (universal M1-M5 Metal 4 NAX + Apple9 + ANE)
bash kernels/metal/build.sh && cargo build --release

# AMD ROCm Linux (gfx1201 RDNA 4 WMMA)
RAD_ARCH=gfx1201 bash kernels/rocm/build.sh && cargo build --release

# NVIDIA CUDA Linux (multi-arch fatbin or single arch like sm_121)
RAD_CUDA_ARCH=80,86,89,90,100,120 bash kernels/cuda/build_rad_ops.sh && RAD_BACKEND=cuda cargo build --release

# Unified Linux binary (zero direct CUDA/ROCm link deps; auto-detects NVIDIA vs AMD at runtime)
RAD_BACKEND=universal cargo build --release --bin rad
```

```powershell
# Windows (PowerShell): build NVIDIA CUDA and/or AMD ROCm DLLs + auto-detecting universal rad.exe
pwsh -File kernels/cuda/build_rad_ops.ps1
pwsh -File kernels/rocm/build_win.ps1
$env:RAD_BACKEND="universal"; cargo build --release --bin rad
```

Prebuilt Windows installer (`rad-<ver>-windows-x86_64-setup.exe`), universal/CUDA/ROCm `.zip` archives, Linux universal/CUDA/ROCm tarballs + `.deb`, and macOS ARM64 tarballs are published on [GitHub Releases](https://github.com/metaspartan/RAD/releases).

### Serve an LLM or VLM (OpenAI & Anthropic APIs on `:6733`)

```bash
./target/release/rad serve -m /path/to/model-or-gguf --port 6733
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

## Documentation

- [Benchmarks & Scaling](docs/benchmarks.md) - M5 Max, M4 Pro ANE, R9700 ROCm WMMA, and 2x DGX Spark CUDA results
- [Building & Deployment](docs/building.md) - Platform setup (Metal, ROCm, CUDA), weights, `rad bench`, Docker, `.deb`, Homebrew, Flatpak
- [API & Configuration](docs/api.md) - OpenAI, Anthropic, fal.ai, ComfyUI, WebSocket, `/metrics`, and environment variables
- [FLUX.3 Klein Image Generation](docs/flux3.md) - Metal 4 NAX INT8 + ANE, ROCm RDNA 4 WMMA, CUDA Tensor Cores, and 4K tiled VAE

## Demo Videos

- [RAD Chat CLI Demo](assets/rad_chat_cli.mp4) | [RAD Chat TUI Demo](assets/rad_chat_tui.mp4) | [8-User Concurrent SSE (`2,342 tok/s`)](assets/rad_multiuser_x.mp4) | [Single-User Code Edit (`1,075 tok/s`)](assets/rad_promo_x.mp4)

## License

MIT - Copyright (c) 2026 Carsen Klock. See [LICENSE](LICENSE).
