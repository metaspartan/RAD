# RAD

**RAD** is a native multimodal LLM, VLM, image, video, audio (TTS & music), LoRA fine-tuning, and benchmarking engine written in **Rust**, **Metal 3/4/4.1 + ANE**, **ROCm/HIP**, and **CUDA**, with zero external inference framework dependencies.

![Qwen4-35B-A3B: RAD vs oMLX, llama.cpp & TensorFold](assets/rad_qwen4_35b_a3b.svg)

![Qwen4-35B-A3B Single-Card AMD R9700 Context-Length Scaling (0.6K to 124K Tokens)](assets/rad_qwen4_r9700_scaling.png)

## Highlights (`v0.61.0`)

| Hardware | Model / Workload | Single-User | Multi-User / Long-Context / Prefill |
| --- | --- | --- | --- |
| **AMD R9700** | **Qwen4-35B-A3B** (Native QSA Block-Union Sparse + DFlash 2 + Suffix + 4-Warp WMMA128 TQ3 + Zero-Atomic MoE) | **`394.3`** Code Edit (**`396.2`** `--suffix` 0-VRAM) / **`347.8`** Math / **`156.8`** AR (`138.7` @ `124K`, `-7.9%`) | **`124K` Flat Scaling:** **`195.3`** DFlash 2 TQ3 / **`183.5`** FP16 / **`169.5`** MTP-3 / **`4.49K`** PP (`27.9s` TTFT, `2.15x`) · **`485.4`** `B=4` / **`744.6`** `B=8` · **`6,644`** `pp2048` |
| **Apple M5 Max** | **Qwen4-35B-A3B** (Metal 4.1 NAX + DFlash 2 + HC-MTP) | **`283.4`** Code / **`290.5`** Math / **`349.3 tok/s`** Rewrite (`133.9` AR) | **`604.6 tok/s`** `B=8` (`365.4` `B=4`, **`4,479`** `pp2048`, `31.5 ms` TTFT) |
| **Apple M4 Pro** | **Qwen4-35B-A3B** / **LFM3-1.7B** (Metal 4 + 6G-FLOPs MPS Gate + Non-NAX FP16 GEMV) | **`162.8`** AR / **`571.8 tok/s`** Suffix Rewrite (`LFM3`) · **`155.9`** Rewrite (`Qwen4`) | **`1,748`** `pp512` (`+57%`) / **`2,787`** `pp2048` / **`712.1`** `B=8` (`LFM3`) |
| **NVIDIA DGX Spark** | **Qwen4-35B-A3B** (CUDA `sm_121` WMMA + Multi-Token `hc_down` + DFlash 2 + CUDA Graphs) | **`201.2`** Code (`4.86x` vs TensorFold) / **`217.1 tok/s`** Rewrite | **`338.5 tok/s`** `B=8` (`223.6` `B=4`, **`1,773`** `pp2048`) |
| **AMD R9700 / M5 Max** | **Inkling-2-Mini** (DFlash 2 / Continuous Batching / Hybrid) | **`283.6 - 302.3 tok/s`** | **`1,508 - 1,646 tok/s`** `B=16` (**`4,274 tok/s`** Hybrid) |
| **AMD R9700 / M5 Max** | **FLUX.3 Klein 5.6B** (16-step Diffusers-exact + INT8 WMMA SageAttention + Segmented `write_q8` + Fused VAE) | **`5.98 s`** (`1024px`, 16-step, `5.56 s` DiT, `378 ms` VAE, `2.75x` vs `mflux`) / **`1.88 s`** (`4-step`) R9700 | **`0.53 s`** (`512px`) / **`2.06 s`** (`1024px`) M5 Max |
| **AMD R9700 / M5 Max** | **Z-Image-Turbo** & **Qwen-Image-2.1-Turbo** (8-step + DiT Graphs + Fused VAE) | **`0.93 s`** / **`4.30 s`** Z-Image (`3.91 s` DiT, `391 ms` VAE) | **`1.09 s`** / **`5.09 s`** Qwen-2.1 (`11.4x` vs Diffusers) |
| **R9700 / Spark / M5** | **MiniMax H3 Turbo** (3D VAE + FlashAttn v2) | **`0.097 s`** Spark / **`0.135 s`** R9700 | **`0.149 s`** M5 Max |
| **Metal / ROCm / CUDA** | **Native Audio (TTS & Music)** (100% GPU-Resident Talker+CodePredictor + Multi-Threaded Codec) | **`RTF 0.321 - 0.322`** (**`3.1x` faster than real-time**, **`6.9x` speedup** on M4 Pro & R9700 `Libra-TTS`, `1.48 s` for `4.6 s` 24 kHz audio) | OpenAI `/v1/audio/speech`, `/v1/audio/generations`, `/v1/audio/music`, `/v1/audio/voices` & `/fal-ai/*` |

Full cross-engine comparisons and scaling curves: [docs/benchmarks.md](docs/benchmarks.md).

## Hardware & Format Support

- **Hardware:** Apple Silicon **M1-M6** (Metal 3 / 4.0 / 4.1 NAX + CoreML ANE), **AMD** RDNA 3/3.5/4 & CDNA 1-4 (Linux & Windows), **NVIDIA** Ampere-Blackwell (`sm_80`-`sm_121`, Linux `amd64`/`arm64` & Windows), plus optional **HAT-TP / HAT-PP** multi-device clustering over LAN/RDMA.
- **Image Engines:** **FLUX.3 Klein**, **FLUX.2**, **Z-Image-Turbo**, **Qwen-Image-2.1-Turbo**, **Krea-2-Turbo**, **MiniMax-H3-Image**, **MOSS-Image-SFT**, and **SenseNova-U1.6-8B-MoT** (VAE-free pixel-space MoT), all with stacked `.safetensors`/`.gguf` `--lora` (`path:scale`) and uncensored variant support.
- **Video Engines:** **MiniMax H3 Turbo**, **Wan2.2-TI2V-5B** (native GPU UMT5-XXL + 3D DiT + 48ch 3D VAE, T2V & `--image` I2V), and **LTX-2.5** (dual-stream 48L Audio+Video DiT + 3D VAE + 48 kHz stereo MP4 muxing), with Turbo/Distilled/Uncensored checkpoints & LoRAs.
- **Audio Engines (TTS, Music & SFX):** **VoxCPM2** (48 kHz LocDiT + AudioVAE), **Qwen3-TTS-12Hz-1.7B** (CustomVoice / Base / VoiceDesign), **Fish Audio Drama-3** (4B Dual-AR 44.1 kHz DAC), **Libra-TTS** (307M SVD-compressed 24 kHz 16-RVQ), **Kokoro-82M**, **OmniVoice** (600+ langs), **Chatterbox**, **VibeVoice-1.5B**, **YuE2-3B**, **MiniMax-Music3**, **Stable Audio 3 Medium** (8-step ping-pong MMDiT), **Magenta Realtime 2** (live 2s stereo + MIDI), **ACE-Step v1.5 Turbo**, **HeartMuLa-3B**, and **DiffRhythm2** (`rad speak` / `rad music` + OpenAI `/v1/audio/*` & `/fal-ai/*`).
- **Weight Formats:** GGUF (all K-quants & I-quants), HuggingFace Safetensors (FP16/BF16/FP8/INT8-scaled), **TensorFold `TFQ`** (`.tffp6` pure-ALU `IH-4` + `FWHT-128`, Metal/ROCm/CUDA), universal **MLX** (`2-8 bit` affine, `mxfp4`, `nvfp4` across Metal/ROCm/CUDA), **JANGHT** (`JANGHT2.3`/`3.0`/`JANG_4M`), **QTIP** trellis (`trymirai`), **NVFP4**, **Looped-Qwen4** (`--loop`), and **LoRA** (`.radlora`, `.safetensors`, `.gguf`).
- **Inference Features:** **DFlash 2** (greedy & sampled + prefix cache), **UBTree**, **Native MTP**, **Adaptive Suffix Speculator** (`--suffix` zero-VRAM + cross-request corpus + Hybrid `DFlash 2/MTP + Suffix`), **Multi-Turn Turn-Checkpoint Prefix Cache**, **TurboQuant KV** (`--kv-cache tq4` `3.46x` / `tq3` `4.41x`), **1M context**, **Smart Unload**, OpenAI / Anthropic / fal.ai / ComfyUI APIs, and an optional zero-dependency **Web UI** (`--ui`).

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
