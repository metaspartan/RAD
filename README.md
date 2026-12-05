# RAD

**RAD** is a native multimodal LLM, VLM, image, video, LoRA fine-tuning, and benchmarking engine written in **Rust**, **Metal 3/4/4.1 + ANE**, **ROCm/HIP**, and **CUDA**, with zero external inference framework dependencies.

![Qwen4-35B-A3B: RAD vs oMLX, llama.cpp & TensorFold](assets/rad_qwen4_35b_a3b.svg)

## Highlights (`v0.56.0`)

| Hardware | Model / Workload | Single-User | Multi-User / Prefill |
| --- | --- | --- | --- |
| **AMD R9700** | **Qwen4-35B-A3B** (DFlash 2 + HIP Graphs + `Q2_U` LM Head) | **`332.2`** Code 2K / **`351.9`** Math / **`379.0 tok/s`** Rewrite (`156.2` AR) | **`744.6 tok/s`** `B=8` (`481.5` `B=4`, **`6,532`** `pp2048`, **`31.6 ms`** TTFT) |
| **Apple M5 Max** | **Qwen4-35B-A3B** (Metal 4.1 NAX + DFlash 2 + HC-MTP) | **`283.4`** Code / **`290.5`** Math / **`349.3 tok/s`** Rewrite (`133.9` AR) | **`604.6 tok/s`** `B=8` (`365.4` `B=4`, **`4,479`** `pp2048`, `31.5 ms` TTFT) |
| **Apple M4 Pro** | **Qwen4-35B-A3B** (`JANGHT2.3` + DFlash 2 + Chunk32 GDN) | **`78.7`** live / **`63.4`** Code / **`155.9 tok/s`** Rewrite (`64.5` AR) | **`142.7 tok/s`** `B=8` (`101.8` `B=4`, **`707.8`** `pp2048`) |
| **NVIDIA DGX Spark** | **Qwen4-35B-A3B** (CUDA `sm_121` WMMA + DFlash 2 + CUDA Graphs) | **`201.2`** Code (`4.86x` vs TensorFold) / **`217.1 tok/s`** Rewrite | **`338.5 tok/s`** `B=8` (`223.6` `B=4`, **`1,773`** `pp2048`) |
| **AMD R9700 / M5 Max** | **Inkling-2-Mini** (DFlash 2 / Continuous Batching / Hybrid) | **`283.6 - 302.3 tok/s`** | **`1,508 - 1,646 tok/s`** `B=16` (**`4,274 tok/s`** Hybrid) |
| **AMD R9700 / M5 Max** | **FLUX.3 Klein 5.6B** (4-step + DiT Graphs + Fast VAE) | **`0.43 s`** (`512px`) / **`1.88 s`** (`1024px`, `390 ms` VAE) R9700 | **`0.53 s`** (`512px`) / **`2.06 s`** (`1024px`) M5 Max |
| **AMD R9700 / M5 Max** | **Z-Image-Turbo** & **Qwen-Image-2.1-Turbo** (8-step + DiT Graphs) | **`0.93 s`** / **`4.30 s`** Z-Image (`3.91 s` DiT, `390 ms` VAE) | **`1.09 s`** / **`5.09 s`** Qwen-2.1 (`455 ms` VAE, `11.4x` vs Diffusers) |
| **R9700 / Spark / M5** | **MiniMax H3 Turbo** (3D VAE + FlashAttn v2) | **`0.097 s`** Spark / **`0.135 s`** R9700 | **`0.149 s`** M5 Max |

Full cross-engine comparisons and scaling curves: [docs/benchmarks.md](docs/benchmarks.md).

## Hardware & Format Support

- **Hardware:** Apple Silicon **M1-M6** (Metal 3 / 4.0 / 4.1 NAX + CoreML ANE), **AMD** RDNA 3/3.5/4 & CDNA 1-4 (Linux & Windows), **NVIDIA** Ampere-Blackwell (`sm_80`-`sm_121`, Linux `amd64`/`arm64` & Windows), plus optional **HAT-TP / HAT-PP** multi-device clustering over LAN/RDMA.
- **Weight Formats:** GGUF (all K-quants & I-quants), HuggingFace Safetensors, MLX 4/8-bit, **JANGHT** (`JANGHT2.3`/`3.0`/`JANG_4M`), **QTIP** trellis (`trymirai`), **NVFP4**, **Looped-Qwen4** (`--loop`), and **LoRA** (`.radlora` & GGUF).
- **Inference Features:** **DFlash 2**, **UBTree**, **Native MTP**, **SuffixSpec**, **TurboQuant KV** (`--kv-cache tq4` `3.46x` / `tq3` `4.41x`), **1M context**, **Smart Unload**, OpenAI / Anthropic / fal.ai / ComfyUI APIs, and an optional zero-dependency **Web UI** (`--ui`).

## Quickstart

Prebuilt binaries, `.deb` packages, and Docker images (`ghcr.io/metaspartan/rad`) are on [GitHub Releases](https://github.com/metaspartan/RAD/releases).

```bash
# Build from source (Apple Silicon; see docs/building.md for ROCm & CUDA)
bash kernels/metal/build.sh && cargo build --release

# One-command download & serve (OpenAI, Anthropic, fal.ai & ComfyUI APIs on :6733)
./target/release/rad list
./target/release/rad serve qwen4-35b-a3b
./target/release/rad serve z-image-turbo

# Serve any local GGUF / Safetensors / JANGHT / QTIP / NVFP4 model with DFlash 2, TurboQuant KV & Web UI
./target/release/rad serve -m /path/to/model --dflash2 /path/to/dflash2 --kv-cache tq3 --ui --ui-port 3342

# One-shot text, image, and video generation
./target/release/rad run -m /path/to/model "Explain FlashAttention in 3 bullets"
./target/release/rad imagine flux3-klein "Misty dawn in the Lofoten Islands, Norway, red fisherman cabins on granite shore, Hasselblad 500C film" --steps 4 -o out.png
./target/release/rad video minimax-h3-turbo "Drone flight over snow-capped Alps" --turbo --steps 4 -o out.mp4

# Native GPU LoRA training, distillation, evals, and built-in benchmarks
./target/release/rad bench -m /path/to/model
./target/release/rad train -m /path/to/model --dataset traces.jsonl --rank 16 -o adapter.radlora
./target/release/rad eval -m /path/to/model --compare-lora adapter.radlora --suites humaneval,gsm8k
```

## Showcase Videos

- [Multi-User `tok/s` Visualizer (`744.6 agg tok/s`, Dark Studio)](assets/rad_multiuser_dark.mp4)
- [Native Image Generation (`FLUX.3 Klein`, `Z-Image-Turbo`, `Qwen-Image-2.1`, Dark Studio)](assets/rad_image_gen_dark.mp4)
- [RAD Chat CLI](assets/rad_chat_cli.mp4) | [RAD Chat TUI](assets/rad_chat_tui.mp4)

## Documentation

- [Benchmarks & Scaling](docs/benchmarks.md) · [Supported Models & Formats](docs/models.md) · [Building & Deployment](docs/building.md)
- [API & Configuration](docs/api.md) · [SDK (Rust / C / Python)](docs/sdk.md) · [LoRA Training & Evals](docs/training.md) · [FLUX.3 Klein](docs/flux3.md)

## License

MIT - Copyright (c) 2026 Carsen Klock. See [LICENSE](LICENSE).
