# RAD

**RAD** is a high-performance multimodal LLM, VLM, and image generation inference engine written in **Rust**, **Metal 4 (NAX + ANE)**, **ROCm/HIP (RDNA 4 WMMA)**, and **CUDA (Blackwell Tensor Cores + cuBLAS)**.

It natively accelerates **Apple Silicon (M1-M5 Max)**, **AMD Radeon AI PRO R9700 (`gfx1201`)**, and **NVIDIA Blackwell (`sm_121`, DGX Spark + ConnectX-7 RDMA)** with zero external inference framework dependencies.

## Supported Models & Formats

| Family / Modality | Platforms | Key Capabilities |
| --- | --- | --- |
| **Inkling-2-Mini** | Metal 4 NAX + ANE, ROCm, CUDA | DFlash 2 tree speculation, DSpark, hybrid `K=128`, GPU/ANE Vision (`mmproj-F16.gguf`), 256K ctx |
| **DeepSeek-V4.1-Flash-1017** | 2x DGX Spark (`sm_121`, CUDA + RDMA) | EXL3 `mul1` Tensor Core MMA, 384-expert EP=2 MoE, Engram FP8, DSpark MTP, DSML tools |
| **FLUX.3 Klein 5.6B (up to 4K)** | Metal 4 NAX + ANE, ROCm WMMA, CUDA Tensor Cores | W8A8 INT8 NAX / WMMA / cuBLAS DiT + tiled VAE up to `4096x4096`, OpenAI / fal.ai / ComfyUI APIs |
| **General Dense & Hybrid LLMs / VLMs** | Metal 4 NAX + ANE, ROCm WMMA, CUDA Tensor Cores | **PrismML Ternary-Bonsai-2.5-27B (`qwen35` Hybrid Gated DeltaNet + Hadamard, `PQ2_0` / `PTQ1_0` / `Q2_0`)**, **Ternary-Bonsai 1 / 2 (`Q1_0`, `PQ1_0`, `Q2_0`, `PQ2_0`, `PTQ1_0`)**, **Qwen3.5 / Qwen3.8 / Qwen4 (`qwen4_exp`, `qwen4_moe`)**, **LiquidAI LFM3-1.7B (Tri-Hybrid ShortConv + SWA + Partial-RoPE Full Attn)**, **LFM2 / LFM2.5 / LFM2-MoE**, **GLM-5.3-Flash (`glm5-next` MLA + mHC + KDA + DSA)**, **GLM-5 / GLM-4.5**, **Qwen3 / Qwen3-MoE / Qwen3-VL**, **Llama 3.x / Llama 4 (MoE + iRoPE)**, **Gemma 2/3/4**, **BitNet (1.58-bit ternary)**, **Mistral 3 / Mixtral**, **DeepSeek-V3/R1 (MLA)**, **Phi-4**, **gpt-oss**, **MiniMax-M2**, **Olmo 2/3**, **Cohere** |

**Weight Formats:** GGUF (`Q1_0`, `PQ1_0` Bonsai 1-bit, `Q2_0`, `PQ2_0`, `PTQ1_0` Bonsai 2/2.5 Ternary, `TQ1_0`, `TQ2_0`, `Q2_K`, `Q3_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q4_0`, `Q4_K_M`, `Q4_K_XL`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, `FP8`, `BF16`, `F16`, `F32`) and Safetensors (`BF16`, `F16`, `F32`, block-scaled `FP8`, `MXFP4`, `NVFP4`, `MLX 2/3/4/5/6/8-bit`).

## Headline Benchmarks

![RAD Cross-Hardware & Cross-Engine Speedup Overview](assets/rad_hardware_overview.svg)

| Platform | Workload | RAD Performance | Comparison |
| --- | --- | --- | --- |
| **Apple M5 Max (Metal 4 NAX)** | Inkling-2-Mini `UD-Q4_K_M` + DFlash2 (5-prompt avg / peak) | **`214.9 avg` / `276.1 tok/s`** (`865.4 ms` 3K TTFT, `7.0 ms` warm) | **`+17.1%` avg (`+38%` Math)** vs Splash 1.7.3 (`183.5`), **`3.19x`** oMLX, **`5.84x`** mlx-serve |
| **Apple M5 Max (Metal 4 NAX)** | Inkling-2-Mini `UD-Q4_K_XL-v2` (No-Spec / `pp2048` / `B=32` / + DFlash2) | **`103.0` (`77.2` @ 2K) / `3,885.9` `pp2048` / `1,235.0 agg` (`B=32`) / `217.0 avg` (`271.4` peak)** | **`+65.2%`** `B=32`, FP16 MoE slot reduce (`+100 tok/s` `pp2048`), **`+44.3%`** vs Splash 1.7.3 |
| **Apple M5 Max (Metal 4 NAX)** | Inkling-2-Mini Vision (`mmproj-F16.gguf`, Cold / Turn 2) | **`152.1 ms`** / **`57.3 ms`** (`194.4` / `253.4 tok/s`) | **`2.18x`** / **`2.22x`** faster TTFT & **`1.36x-1.77x`** decode vs Splash 1.7.3 |
| **Apple M5 Max (Metal 4 NAX)** | PrismML Ternary-Bonsai-2.5-27B (`PQ2_0` / `PTQ1_0` / `Q2_0`, `qwen35` GDN + FWHT) | **`54.89 tok/s`** Short (`54.58` @ 512, `53.38` @ 2K), **`987.8` `PP512`** / **`1,018.5` `PP2048`** (`516 ms` 512 / `2.01 s` 2K TTFT, `1.82 s` load) | Hybrid `T4_7B` exact `2.00 bpw` decode + cached `W_i8` direct-NAX `128x128x128` prefill + NAX `dh=256` FlashAttn + 8-row GDN (**`1.82x`** dec / **`2.45x`** PP vs M5 Pro `llama.cpp`; **`2.53x`** / **`2.93x`** vs MLX) |
| **Apple M4 Pro (Apple9 + ANE)** | PrismML Ternary-Bonsai-2.5-27B (`PQ2_0` / `PTQ1_0`, Same-Hardware Head-to-Head) | **`26.03 tok/s`** plain (`25.63` @ 512, `25.26` @ 2K), **`134.0` `PP512`** / **`128.2` `PP2048`** (`294.6 ms` TTFT, `1.58 s` load) | Beats PrismML published M4 Pro `llama.cpp` plain (`22.19` dec, **`+17.3%`**; `20.3` Sept, **`+28.2%`**), beats `prism-b12128` MTP-on (`25.17`) without MTP, and beats `125.9` `PP2048` prefill |
| **Apple M5 Max (Metal 4 NAX)** | PrismML Ternary-Bonsai-1.7B (`PQ2_0`, `442 MB` native GPU `T4_7B` + `W_i8` NAX) | **`452.0` Short / `406.5` PP512** (**`15,193` `PP512`**, `13.5 ms` short / `32.4 ms` 512 TTFT, `0.20 s` load) | Exact `2.00 bpw` `T4_7B` decode + cached `W_i8` direct-NAX `128x128x128` prefill (**`+42.0%`** `PP512`, **`+6.6%`** Short) |
| **Apple M5 Max (Metal 4 NAX)** | LiquidAI LFM3-1.7B Tri-Hybrid (`QAD-Q4_0`, Short / 2K ctx / PP512-2K) | **`288.3` CLI / `285.7` Short / `277.7 tok/s` @ 2K** (**`14,252-15,380` PP**, **`7.0 ms` TTFT**) | **`2.04x` `PP512` (`36.8-37.2 ms`)**, **`3.56x`** 2K decode via 2D ShortConv + `I8` `b>=128` + 8-SG Q4 |
| **Apple M5 Max (Metal 4 NAX)** | FLUX.3 Klein 5.6B (`512px` / `1024px` / `2K` / `4K`, 4 steps) | **`0.66 s`** warm (`0.70 s` cold) / **`2.39 s`** warm (`2.45 s` cold) / **`15.10 s`** / **`49.54 s`** | **`1.53x-2.11x`** faster than `mflux 0.24.0` (`MLX 0.32.5`) across all sizes (`8.87 s` 16-step 1024px) |
| **Apple M4 Pro (Apple9 + ANE)** | Inkling-2-Mini (`DFlash 2`) + LFM3-1.7B (GPU+ANE) + ANE ViT | **`480.5` `pp2048` / `181.3` 4K / `154.3` LFM3 (`2,480-2,602` PP, `25.9 ms` TTFT) / `3.91 ms` ANE ViT** | Concurrent GPU + INT8 ANE SwiGLU FFN + Apple9 `simdgroup_matrix` FlashAttn + `Q8_0_SOA` (**`3.41x`** `PP2048`) |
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
