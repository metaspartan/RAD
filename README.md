# RAD

**RAD** is a native multimodal LLM, VLM, image, video, 3D, audio (TTS & music), LoRA fine-tuning, and benchmarking engine written in **Rust**, **Metal 3/4/4.1 + ANE**, **ROCm/HIP**, **CUDA**, and **Tenstorrent Blackhole**, with zero external inference framework dependencies.

![RAD Live Web UI Console running qwen4-35b-a3b-luce (LuceQwen4-35B-Fast) at 695+ tok/s avg (1,264.7 tok/s peak) and 5,276 tok/s prefill with live Topology matrix on AMD Radeon AI PRO R9700](assets/rad_webui_live.gif)

## Highlights (`v0.91.0`)

| Hardware | Model / Workload | Single-User (Short -> `1M` Context) | Multi-User & Prefill |
| --- | --- | --- | --- |
| **AMD R9700** (`32 GB`, ROCm `gfx1201`) | **Qwen4-35B-A3B** (Native **EXL3-INT8** Fused MoE/ShExp WMMA + `UD-Q4_K_M` + 2-bit WMMA LM Screen `0.288ms` + DFlash 2 + Suffix + `PLE-Ngram4` + TQ3 `1M`) | **`732.5`** Rewrite (`714.9` bench Q4) · **`466.7`** P3 LRU (`EXL3`, cold) · **`442.1`** P2 Math (`Q4`, beats Plasm UEFI GGUF `387.0`) · **`423.0`** P5 LRU (cold Linux GPU, `10.8-11.6ms` verify matches UEFI `11.4ms`) · **`688.0 -> 672.5 tok/s` @ `16K-128K`** (`131.9` @ `1M`, **64/64 exact**) | **`483.0`** `B=4` (`120.8/u`, `8.3ms` ITL) / **`802.0`** `B=8` (`100.3/u`, `10.0ms` ITL, **`776.2`** EXL3) · **`5.74K`** `pp2048` / **`4.27K`** `128K` (`28.5s`, **36x** Plasm `<=145`) / **`2.98K`** `1M` PP |
| **NVIDIA DGX Spark** (`128 GB`, CUDA `sm_121a`) | **Qwen4-35B-A3B** (Blackwell `mxf4nvf4` MoE + `Q64` INT8 QSA + 2-Pass SRAM Top-K + DFlash 2 + UBTree, [SparkModelBench PR #8](https://github.com/Enntity/sparkmodelbench/pull/8)) | **`156.3` GM** (`155.6` code / `98.7` prose / **`248.8`** structured) · **`10/12`** Quality · **`24/24`** Needles · **`71.0-73.0 tok/s` @ `1M`** (`1M` NIAH PASS) | **`240.5`** `B=4` / **`312.3`** `B=8` (`337.4` pk) · **`3.67K`** `124K` / **`3.41K`** `256K` / **`3.03K`** `512K` / **`2.50K`** `1M` PP (`412s`, **`3.28x`** vs `v0.62`!) |
| **Apple M5 Max** (`128 GB`, Metal 4.1 NAX) | **Qwen4-35B-A3B** (`Q32` MMA QSA + Threadgroup Hist + 2-Pass SRAM Top-K + NAX + FP16 KV) | **`119.3` -> `106.7`** (`124K`) -> **`106.5`** (`512K`) -> **`99.2-102.5 tok/s` @ `1M`** (`1,030K` FP16, **1M NIAH PASS**) · **`163.9`** DFlash 2 | **`240.3`** `B=4` (`128K` KV) / **`351.8`** `B=8` (`256K` KV) · **`1.96K`** `124K` / **`1.84K`** `256K` / **`1.59K`** `512K` / **`1.34K`** `1M` PP (`+33%` vs `v0.63`) |
| **Apple M4 Pro** (`64 GB`, Metal 4.0 Apple9) | **Qwen4-35B-A3B** & **GSQ-RCO-GGUF (`IQ2_S`)** (`Q32` MMA QSA + `IQ1_S`/`IQ1_M` + Companion N-Gram + TQ3) | **`58.2` -> `55.5`** (`124K`) -> **`52.4`** (`256K`) -> **`30.7 tok/s` @ `480K`** (**480K NIAH PASS**) · **`62.3 tok/s`** `GSQ-RCO-IQ2_S` (`2.19s` SSD cold start) | **`86.0`** `B=4` (`128K` KV) · **`317`** `124K` / **`296`** `256K` / **`276`** `480K` PP (`Qwen4`) · **`2,787`** `pp2048` / **`712.1`** `B=8` (`LFM3`) |
| **Low-RAM / CPU-Only** (`Linux` / `Windows` / `macOS`) | **Tiered NVMe SSD Streaming (`--ssd-stream`)** & **Native SIMD CPU Backend (`--device cpu`)** | **`2.19s` - `9.89s` cold start** for `35B` MoE + `21.76 GB` PLE on **`2 GB` VRAM cache** (`VRAM LRU -> RAM -> NVMe pread/seek_read`) | Pure **AVX2 / ARMv8.2 NEON DotProd** CPU backend (`44.9` PP / `10.6` decode `LFM3-1.7B` on ARM64; automatic GPU -> CPU fallback in universal builds) |
| **AMD R9700 / M5 Max** | **Inkling-2-Mini** (DFlash 2 / Continuous Batching / Hybrid) | **`283.6 - 302.3 tok/s`** | **`1,508 - 1,646 tok/s`** `B=16` (**`4,274 tok/s`** Hybrid) |
| **AMD R9700 / M5 Max** | **FLUX.3 Klein 5.6B** (16-step Diffusers-exact + INT8 WMMA SageAttention + Segmented `write_q8` + Fused VAE) | **`5.98 s`** (`1024px`, 16-step, `5.56 s` DiT, `378 ms` VAE, `2.75x` vs `mflux`) / **`1.88 s`** (`4-step`) R9700 | **`0.53 s`** (`512px`) / **`2.06 s`** (`1024px`) M5 Max |
| **AMD R9700 / M5 Max** | **Z-Image-Turbo** & **Qwen-Image-2.1-Turbo** (8-step + DiT Graphs + Fused VAE) | **`0.93 s`** / **`4.30 s`** Z-Image (`3.91 s` DiT, `391 ms` VAE) | **`1.09 s`** / **`5.09 s`** Qwen-2.1 (`11.4x` vs Diffusers) |
| **R9700 / Spark / M5** | **MiniMax H3 Turbo** (3D VAE + FlashAttn v2) | **`0.097 s`** Spark / **`0.135 s`** R9700 | **`0.149 s`** M5 Max |
| **Metal / ROCm / CUDA** | **Native Audio (TTS & Music)** (100% GPU-Resident Talker+CodePredictor + Multi-Threaded Codec) | **`RTF 0.321 - 0.322`** (**`3.1x` faster than real-time**, **`6.9x` speedup** on M4 Pro & R9700 `Libra-TTS`, `1.48 s` for `4.6 s` 24 kHz audio) | OpenAI `/v1/audio/speech`, `/v1/audio/generations`, `/v1/audio/music`, `/v1/audio/voices` & `/fal-ai/*` |

Full cross-engine comparisons and scaling curves: [docs/benchmarks.md](docs/benchmarks.md).

## Hardware & Format Support

- **Hardware:** Apple Silicon **M1-M6** (Metal 3 / 4.0 / 4.1 NAX + CoreML ANE), **AMD** RDNA 3/3.5/4 & CDNA 1-4 (Linux & Windows), **NVIDIA** Ampere-Blackwell (`sm_80`-`sm_121`, Linux `amd64`/`arm64` & Windows), **Tenstorrent Blackhole** (`p150a`, `p150b`, `p150c`, `p300a`, `p300c`, `p300x2` dual-ASIC TP=2 with custom Tensix BFP8/BFP4/EXL3 LLK kernels), portable multi-threaded **AVX2 / ARMv8.2 NEON CPU** backend (`--device cpu` with automatic GPU -> CPU fallback in universal binaries), plus **HAT-TP / HAT-PP** multi-device clustering and opt-in **LAN Fleet auto-discovery & OpenAI smart routing** across RAD nodes.
- **Vision-Language (VLM):** Native GPU vision encoders for **Qwen4-VL / Qwen3-VL** (`qwen3vl_merger`, dynamic-resolution bicubic `smart_resize`, 2D Vision M-RoPE, 2x2 spatial merge) and **Inkling-2-Mini** via `--mmproj` / `RAD_MMPROJ` (auto-detected from model or parent directory; fail-loud on incompatible `--mmproj` or image requests without vision).
- **Image Engines:** **FLUX.3 Klein**, **FLUX.2**, **Z-Image-Turbo**, **Qwen-Image-2.1-Turbo**, **Krea-2-Turbo**, **MiniMax-H3-Image**, **MOSS-Image-SFT**, and **SenseNova-U1.6-8B-MoT** (VAE-free pixel-space MoT), all with stacked `.safetensors`/`.gguf` `--lora` (`path:scale`) and uncensored variant support.
- **Video & 3D Engines:** **MiniMax H3 Turbo**, **Wan2.2-TI2V-5B** (native GPU UMT5-XXL + 3D DiT + 48ch 3D VAE, T2V & `--image` I2V), **LTX-2.5** (dual-stream 48L Audio+Video DiT + 3D VAE + 48 kHz stereo MP4 muxing), **Microsoft TRELLIS.2-4B** (O-Voxel Image-to-3D with full PBR + ComfyUI ConvRot INT8), and **Direct3D-V3** (512³ Sparse SDF + Marching Cubes, `rad 3d` / `/v1/3d/generations` + WebGL2 3D viewer in `--ui`).
- **Audio Engines (TTS, Music & SFX):** **VoxCPM2** (48 kHz LocDiT + AudioVAE), **Qwen3-TTS-12Hz-1.7B** (CustomVoice / Base / VoiceDesign), **Fish Audio Drama-3** (4B Dual-AR 44.1 kHz DAC), **Libra-TTS** (307M SVD-compressed 24 kHz 16-RVQ), **Kokoro-82M**, **OmniVoice** (600+ langs), **Chatterbox**, **VibeVoice-1.5B**, **YuE2-3B**, **MiniMax-Music3**, **Stable Audio 3 Medium** (8-step ping-pong MMDiT), **Magenta Realtime 2** (live 2s stereo + MIDI), **ACE-Step v1.5 Turbo**, **HeartMuLa-3B**, and **DiffRhythm2** (`rad speak` / `rad music` + OpenAI `/v1/audio/*` & `/fal-ai/*`).
- **Weight Formats:** GGUF (all K-quants & I-quants incl. **`IQ1_S`/`IQ1_M`**, **`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`** non-uniform quants with automatic companion `ngram/*.gguf` discovery), **EXL3 & Native GPU EXL3-INT8** (`mul1`/`mcg`/`3inst` trellis + `Int8W32` + `PLE-Ngram4` `lloyd-row-f16` / `RAD_PLE_GGUF`), HuggingFace Safetensors (FP16/BF16/FP8/INT8-scaled), **TensorFold `TFQ`** (`.tffp6` pure-ALU `IH-4` + `FWHT-128`, Metal/ROCm/CUDA), universal **MLX** (`2-8 bit` affine, `mxfp4`, `nvfp4` across Metal/ROCm/CUDA), **JANGHT** (`JANGHT2.3`/`3.0`/`JANG_4M`), **QTIP** trellis (`trymirai`), **NVFP4**, **Looped-Qwen4** (`--loop`), and **LoRA** (`.radlora`, `.safetensors`, `.gguf`).
- **Inference & Console Features:** **Tiered NVMe SSD Weight Streaming** (`--ssd-stream`, `--ssd-cache-mb <MB>`, `--ngram <PATH>` for low-RAM/low-VRAM MoE & PLE streaming), **DFlash 2** (greedy & sampled + prefix cache), **UBTree**, **Native MTP**, **Adaptive Suffix Speculator** (`--suffix` zero-VRAM + cross-request corpus + Hybrid `DFlash 2/MTP + Suffix`), **Multi-Turn Turn-Checkpoint Prefix Cache**, **TurboQuant KV** (`--kv-cache tq4` `3.46x` / `tq3` `4.41x`), **1M context**, **Smart Unload**, OpenAI / Anthropic / fal.ai / ComfyUI APIs, and a zero-dependency **Web UI** (`--ui`) featuring live Topology telemetry, **HuggingFace Model Hub browser & resumable downloader**, **one-click GitHub Updater**, **WeightDojo** quantization, **LoRA Training**, **LAN Fleet** per-node management / link speed benchmarks / smart routing, and **Post-Quantum Security** (**NIST FIPS 203 ML-KEM-1024** + **FIPS 202 PBKDF2-HMAC-SHA3-512** + 256-bit API keys & optional UI password).

## Quickstart

Prebuilt binaries, `.deb` packages, and Docker images (`ghcr.io/metaspartan/rad`) are on [GitHub Releases](https://github.com/metaspartan/RAD/releases).

```bash
# Build from source (Apple Silicon; see docs/building.md for ROCm & CUDA)
bash kernels/metal/build.sh && cargo build --release

# One-command download & serve (OpenAI, Anthropic, fal.ai & ComfyUI APIs on :6733)
./target/release/rad list
./target/release/rad serve qwen4-35b-a3b
./target/release/rad serve z-image-turbo

# Serve any local GGUF / Safetensors / TFQ / MLX / JANGHT / QTIP / NVFP4 model with DFlash 2, Adaptive Suffix, TurboQuant KV & Web UI
./target/release/rad serve -m /path/to/model --dflash2 /path/to/dflash2 --kv-cache tq3 --ui --ui-port 3342
./target/release/rad serve qwen4-35b-a3b-tfq-micro --suffix --kv-cache tq3

# One-shot text, image (with optional stacked --lora), video, and audio (TTS / music) generation
./target/release/rad run -m /path/to/model "Explain FlashAttention in 3 bullets"
./target/release/rad imagine flux3-klein "Misty dawn in the Lofoten Islands, Norway, red fisherman cabins on granite shore, Hasselblad 500C film" --steps 16 -o out.png
./target/release/rad imagine krea-2-turbo "Misty dawn in the Lofoten Islands, Norway" --lora style.safetensors:0.8 -o out.png
./target/release/rad video wan2.2-ti2v-5b "Drone flight over snow-capped fjords" --image start.png -o out.mp4
./target/release/rad video ltx-2.5 "Ocean waves crashing on basalt cliffs with thunder" --steps 8 -o out.mp4
./target/release/rad speak libra-tts "Welcome to RAD audio synthesis running natively on GPU." --voice nina -o speech.wav
./target/release/rad music stable-audio-3-medium "Warm analog synth pad with soft rain" --duration 12 -o track.wav
./target/release/rad serve --audio-model libra-tts --port 6733

# Native GPU LoRA training, distillation, evals, and built-in benchmarks
./target/release/rad bench -m /path/to/model
./target/release/rad train -m /path/to/model --dataset traces.jsonl --rank 16 -o adapter.radlora
./target/release/rad eval -m /path/to/model --compare-lora adapter.radlora --suites humaneval,gsm8k
```

## Showcase Videos

- [Multi-User `tok/s` Visualizer (`744.6 agg tok/s`, Dark Studio)](assets/rad_multiuser_dark.mp4)
- [Same-Prompt Model Comparison (`FLUX.3 Klein`, `Z-Image-Turbo`, `Qwen-Image-2.1`, Dark Studio)](assets/rad_image_gen_dark.mp4)
- [RAD Chat CLI](assets/rad_chat_cli.mp4) | [RAD Chat TUI](assets/rad_chat_tui.mp4)

## Documentation

- [Benchmarks & Scaling](docs/benchmarks.md) · [Supported Models & Formats](docs/models.md) · [Building & Deployment](docs/building.md)
- [API & Configuration](docs/api.md) · [SDK (Rust / C / Python)](docs/sdk.md) · [LoRA Training & Evals](docs/training.md) · [FLUX.3 Klein](docs/flux3.md)

## License

MIT - Copyright (c) 2026 Carsen Klock. See [LICENSE](LICENSE).
