# RAD

**RAD** is a native multimodal LLM, VLM, image, video, 3D, audio (TTS, music & full-duplex realtime voice), decision-model, LoRA fine-tuning, and benchmarking engine written in **Rust**, **Metal 3/4/4.1 + ANE**, **ROCm/HIP**, **CUDA**, and **Tenstorrent Blackhole**, with zero external inference framework dependencies.

![RAD Live Web UI Console running qwen4-35b-a3b-luce (LuceQwen4-35B-Fast) at 695+ tok/s avg (1,264.7 tok/s peak) and 5,276 tok/s prefill with live Topology matrix on AMD Radeon AI PRO R9700](assets/rad_webui_live.gif)

## Highlights (`v0.109.0`)

| Hardware | Model / Workload | Single-User (Short -> Long Context) | Multi-User & Prefill |
| --- | --- | --- | --- |
| **Tenstorrent Blackhole p150a** (`32 GB` GDDR6, `1×` & `2×` 800G QSFP-DD) | **Qwen4-35B-A3B** (`UD-Q4_K_M`, `LuceQwen4`, `Swift-Qwen4`, Native Tensix BFP4/BFP8 LLK + SRAM `dStreamer` + **`HybridDrafter`** + **Width-2 Y-Tree** + **Exact `temp > 0` Tree Verify** + **1M `TQ4` KV** + **Native `mmproj` Vision E2E** + `2× p150a` 4–8 Lane 800G Fabric & Pinned DMA Mailbox) & **Muse-Glimmer-1.5-30B** (K-Strip L1 Prefill + No-Rescale FP32 Attn + Batched `B×K` Multi-User DFlash-2) | **Qwen4**: **`595.0`** JSON (`2.07×` RapidTT peak) · **`599.4`** Short (`30.4 ms` TTFT) · **`282.9`** Edit · **`224.1`** Code (beats RapidTT `218`) · **`146.0`** Prose (`81.3–94.3` @ `T=0.7`) · **Vision E2E `186–213 ms` cached** · **Muse**: **`215.8`** JSON (`2.72×` RapidTT `79.4`) · **`203.0`** Short · **`108.0`** Edit (`200.5` peak) · **`95.0`** Code · **`51.3`** Prose | **Qwen4**: **`18,335 tok/s`** engine 4K chunk · **`16,921 / 17,219 / 17,256 / 16,565 tok/s`** cold 8K/16K/32K/128K E2E (100% NIAH) · **`9.5 ms` (`985K–1.18M eff.`)** warm prefix · **`621.8 agg tok/s`** `B=16` (beats RapidTT `541–579`) / **`440.9`** `B=8` · **Muse**: **`3,825`** engine / **`3,454 / 3,256 / 3,252`** cold 2K/4K/8K E2E · **`322.7 agg`** `B=8` JSON (`2.07×`) / **`202.3`** mixed |
| **AMD R9700** (`32 GB`, ROCm `gfx1201`) | **Qwen4-35B-A3B** & **LuceQwen4-35B-Fast** (`UD-Q4_K_XL` / EXL3-INT8, BF16 WMMA GDN Chunk Prefill + Wave `s_setprio` FP8 `128×256` WMMA + Race-Free Fused PLE Mix + `Q4_0_SOA` Q2U Screener + `dStreamer` + **`TQ3` Exact** + **Fixed Cross-Stream `mmproj` Vision**) | **`518.9`** Short · **`450.5`** JSON · **`365.4–427.7`** Edit · **`298.4–373.0`** Code · **`196.2–254.3`** Prose · **`20.9 ms`** TTFT (`18.2 ms` peak) · **Vision 7/7 resolutions (`512×512`–`5120×4080`, `0` `rc=700`)** | **`853.4–865.2 agg tok/s`** cold `B=8` (**`+19.2%`** over Paiton `716`; **`913.6`** w/ prefix hit) · **`10,300`** cold 8K / **`10,028`** peak 32K (**`20/20` NIAH, 0 NaNs**) / **`9,716.3 tok/s`** cold 64K (**#1** over Saber `9,703`) |
| **AMD R9700** (`32 GB`, ROCm `gfx1201`) | **Muse-Glimmer-1.5-30B** (Dense 30B, **64K–256K ctx + 8 seats**, `4096`-batch Wave-Scheduled FP8 `128×256` WMMA + `Q4_0` Q2U LM Screener + **`TQ3` Exact** + `dStreamer` / DFlash-2) | **`311.8–361.8`** Short · **`174.1–191.5`** JSON · **`136.9–144.4`** Code · **`136.2`** Edit · **`65.8`** Prose · **`91.1 ms`** TTFT | **`554.9 agg tok/s`** `B=8` / **`415.2`** `B=4` · **`2,911–2,996 tok/s`** cold 8K / **`2,718–2,743`** cold 32K / **`3,167.0`** `pp2048` |
| **Apple M5 Max** (`128 GB`, Metal 4.1 `MTL4` + NAX + ANE) | **Qwen4-35B-A3B** & **LuceQwen4** (Native **`MTL4CommandBuffer` + `MTL4ArgumentTable`** Graph Replay + Concurrent NAX + Fixed NAX `mmproj` Vision + `MTP K=3` & `dStreamer` + Wide Copy) | **`1,502.3 tok/s`** Yukon Submit (**2.41× `mlxfast` #1**, `129/129` exact) · **`1,033.9–1,143.6`** Code Rewrite · **`221.9–299.5`** Code (`+25%`) · **`159.8`** Prose (`+38%`) · **`314.0`** JSON · **Vision 7/7 resolutions (`0.33s`–`6.79s`)** | **`1,254.1 agg tok/s`** `B=8` Spec (`+22.2%`, `503.9` AR `+31.6%`) / **`772.2`** `B=4` · **`9,203.9–9,316.2 tok/s`** `pp2048` (**`+32.4%`**) / **`8,736.1`** `pp4096` / **`7,543.9`** `pp512` (beats `mlxfast` #1) |
| **Apple M5 Max** (`128 GB`, Metal 4.1 `MTL4` + NAX) | **Muse-Glimmer-1.5-30B** (Dense 30B `UD-Q4_K_XL` / Radiance `.rad`, Native `MTL4` + Multi-Format Cauchy-Schwarz Q2U LM Head + `dStreamer`) | **`100.0–134.6`** Code (`+17.6%` MTL4, `64/64` exact) · **`80.2–85.4`** Math (`+28.5%`) · **`32.3–53.5`** Prose (`+23.3%`) | **`248.6 agg tok/s`** `B=8` / **`217.3`** `B=4` (`+19.0%` MTL4) · **`1,883.8 tok/s`** `pp512` / **`1,768.4`** `pp2048` |
| **NVIDIA DGX Spark** (`1×` & `2× TP=2`, CUDA `sm_121a`) | **DeepSeek-V4.1-Flash-1214** (`JANGHT3.0` / EXL3, `TP=2` dual-rail 200GbE RoCEv2, 2-Stage `Q4+Q2` 0-Flip LM Head + `sm_121a` `mxf4` Prefill + Hybrid MoE Overlap + **`blk64` DSA 1M Filter** + Vision) & **Qwen4-35B-A3B** (`TP=1`) | **DeepSeek-V4.1**: **`99.4`** JSON (`+5.1%`) · **`75.8–85.5`** Code · **`58.1`** Prose (`+8.0%`, TTFT `-75%`) · **`91.0` @ `64K`** (`+81%`) · **`75.0` @ `256K`** (`+45%`) · **Qwen4**: `162.4 / 104.0 / 478.7` (`73` @ `1M`) | **DeepSeek-V4.1**: **`6,622`** `32K` / **`6,806`** `64K` / **`7,163 tok/s`** `256K` cold PP (`+12.6%`) · **`227.3 agg`** `C=8` (`+11.6%`, TTFT `-49%`) / **`142.7`** `C=4` (`+14.6%`) · **Qwen4**: **`9,440`** `16K` / **`8,757`** `128K` PP |
| **NVIDIA RTX 5080** (`16 GB`, CUDA `sm_120`) | **Swift-Qwen4-35B-A3B** (`GSQ-RCO-IQ2_S` + `dStreamer`, SMEM-LUT `__dp4a` Decode + `ldmatrix`/`mma.sync` Tensor Core Prefill across all 13 IQ/K types + Pinned Async DMA) | **`174.4`** JSON (`1.73×`) · **`117.8`** Edit (`1.84×`) · **`107.7`** Code (`1.84×`, TTFT `-75%`) · **`93.2`** Prose (**`2.00×`**, TTFT `-63%`) · **`72.3`** Sampled (`T=0.7`) | **`2,480.1 tok/s`** cold 4K PP (**`1.69–2.0×`**, NIAH PASS) / **`2,135`** cold 8K PP · **`139.1 agg tok/s`** `B=4` (`1.77×`) |
| **Apple M4 Pro** (`64 GB`, Metal 4.0 Apple9) | **Qwen4-35B-A3B** & **GSQ-RCO-GGUF (`IQ2_S`)** (`Q32` MMA QSA + Companion N-Gram + TQ3 + Verified `mmproj` Vision 7/7 resolutions) | **`58.2` -> `55.5`** (`124K`) -> **`52.4`** (`256K`) -> **`30.7 tok/s` @ `480K`** (**480K NIAH PASS**) · **`62.3 tok/s`** `GSQ-RCO-IQ2_S` (`2.19s` SSD cold start) | **`86.0`** `B=4` (`128K` KV) · **`317`** `124K` / **`296`** `256K` / **`276`** `480K` PP (`Qwen4`) · **`2,787`** `pp2048` / **`712.1`** `B=8` (`LFM3`) |
| **Low-RAM / CPU-Only** (`Linux` / `Windows` / `macOS`) | **Tiered NVMe SSD Streaming (`--ssd-stream`)** & **Native SIMD CPU Backend (`--device cpu`)** | **`2.19s` - `9.89s` cold start** for `35B` MoE + `21.76 GB` PLE on **`2 GB` VRAM cache** (`VRAM LRU -> RAM -> NVMe pread/seek_read`) | Pure **AVX2 / ARMv8.2 NEON DotProd** CPU backend (`44.9` PP / `10.6` decode `LFM3-1.7B` on ARM64; automatic GPU -> CPU fallback in universal builds) |
| **AMD R9700 / M5 Max** | **Inkling-2-Mini** (`dStreamer` / DFlash 2 / Continuous Batching / Hybrid) | **`283.6 - 302.3 tok/s`** | **`1,508 - 1,646 tok/s`** `B=16` (**`4,274 tok/s`** Hybrid) |
| **AMD R9700 / M5 Max** | **FLUX.3 Klein 5.6B**, **Z-Image-Turbo** & **Qwen-Image-2.1-Turbo** (Default-On SageAttn + RDNA4 FP8 $PV$ + Metal 4.1 `MTL4` + DiT **`TaylorSeer`/`FBCache`** + Fused VAE) | **FLUX.3**: **`5.98 s`** (`1024px`, 16-step) / **`1.88 s`** (4-step) R9700 · **`0.53 s`–`0.91 s`** (`512px`) / **`2.06 s`–`3.06 s`** (`1024px`, **`1.84×`** MTL4) M5 Max | **Z-Image**: **`0.93 s`** / **`4.30 s`** · **Qwen-2.1**: **`1.09 s`** / **`5.09 s`** (`11.4×` vs Diffusers) |
| **R9700 / Spark / M5** | **MiniMax H3 Turbo** (3D VAE + FlashAttn v2) & **17-Shader GPU Full-Duplex Realtime Voice + Sub-5ms Decisions** | **Video**: **`0.097 s`** Spark / **`0.135 s`** R9700 / **`0.149 s`** M5 Max · **Haru-4B**: **`292 ms` (`RTF 0.129`, `1.82×`)** · **Sophon**: **`1.59 s` (`4.6×` faster warmup)** | OpenAI `/v1/realtime` full-duplex voice (`Haru-4B`, `Sophon-Realtime-v2-29B`, `Realtime1-Mini-Thinker`), `/v1/audio/*`, LRU-cached `/v1/decisions` & `/fal-ai/*` |

Full cross-engine comparisons and scaling curves: [docs/benchmarks.md](docs/benchmarks.md).

## Hardware & Format Support

- **Hardware:** Apple Silicon **M1–M6** (Metal 3 / 4.0 / 4.1 NAX + CoreML ANE), **AMD** RDNA 3/3.5/4 & CDNA 1–4 (Linux & Windows), **NVIDIA** Ampere–Blackwell (`sm_80`–`sm_121`, Linux `amd64`/`arm64` & Windows), **Tenstorrent Blackhole** (`p150a`, `p150b`, `p150c`, `p300a`, `p300c`, `p300x2` dual-ASIC TP=2 with custom Tensix BFP8/BFP4/EXL3 LLK kernels & SRAM `dStreamer`), portable multi-threaded **AVX2 / ARMv8.2 NEON CPU** backend (`--device cpu` with automatic GPU -> CPU fallback in universal binaries), plus **HAT-TP / HAT-PP** multi-device clustering and opt-in **LAN Fleet** auto-discovery & OpenAI smart routing across RAD nodes.
- **LLMs, VLMs & Decision Models:** **Qwen4-35B-A3B** (incl. `LuceQwen4`, `Swift-Qwen4`, `oQ4e-mtp`), **Muse-Glimmer-1.5-30B** (dense 30B + HF vision + 256K/8-seat SWA ring KV), **DeepSeek-V4.1-Flash-1214**, **NemoChonk-Nano-95B-A7B**, **Loyal-6GB**, **Inkling-2-Mini**, **Qwen4-VL / Qwen3-VL** (native GPU vision encoders via `--mmproj` / `RAD_MMPROJ`), and **Decision / Routing / Extraction Models** (**Clef-2**, **Laya**, **Kev-4B**, **Mirage**, **Needle 3**) via OpenAI-compatible `/v1/decisions` & Web UI.
- **Image Engines:** **FLUX.3 Klein**, **FLUX.2 Dev**, **Ideogram 4.6 Dev**, **Z-Image-Turbo**, **Qwen-Image-2.1-Turbo**, **Krea-2-Turbo**, **MiniMax-H3-Image**, **MOSS-Image-SFT**, and **SenseNova-U1.6-8B-MoT** (VAE-free pixel-space MoT), all with high-res support (>1024px) and stacked `.safetensors`/`.gguf` `--lora` (`path:scale`).
- **Video & 3D Engines:** **MiniMax H3 Turbo**, **Wan2.2-TI2V-5B** (native GPU UMT5-XXL + 3D DiT + 48ch 3D VAE, T2V & `--image` I2V), **LTX-2.5** (dual-stream 48L Audio+Video DiT + 3D VAE + 48 kHz stereo MP4 muxing), **Microsoft TRELLIS.2-4B** (O-Voxel Image-to-3D with full PBR + ComfyUI ConvRot INT8), and **Direct3D-V3** (512³ Sparse SDF + Marching Cubes, `rad 3d` / `/v1/3d/generations` + WebGL2 3D viewer in `--ui`).
- **Audio & Full-Duplex Realtime Voice:** **Haru-4B**, **Sophon-Realtime-v2-29B**, **Fish Audio Realtime1-Mini-Thinker** (full-duplex OpenAI `/v1/realtime` voice + Web UI visualizer & barge-in), **VoxCPM2** (48 kHz LocDiT + AudioVAE), **Qwen3-TTS-12Hz-1.7B**, **Fish Audio Drama-3**, **Libra-TTS**, **Kokoro-82M**, **OmniVoice**, **Chatterbox**, **VibeVoice-1.5B**, **YuE2-3B**, **MiniMax-Music3**, **Stable Audio 3 Medium**, **Magenta Realtime 2 / 3**, **ACE-Step v1.5 Turbo**, **HeartMuLa-3B**, and **DiffRhythm2**.
- **Weight Formats:** GGUF (all K-quants & I-quants incl. **`IQ1_S`/`IQ1_M`**, **`GSQ-RCO-GGUF`** non-uniform quants with auto companion `ngram/*.gguf`), **Radiance `.rad` v2** (`plain`, `affine`/`IQ8R`/`W4NL64`/`FP8`/`MXFP4`/`NVFP4`/`U2`, `trellis`/`IQ4R-V2/V3/V4/S-V4`, `m2xfp4`, embedded tokenizer/vision/DFlash2/PLE), **EXL3 & Native GPU EXL3-INT8** (`mul1`/`mcg`/`3inst` trellis + `Int8W32` + `PLE-Ngram4`), HuggingFace Safetensors (`FP16`/`BF16`/`FP8`/`INT8_q4`/`fractional_q4`/`int4_affine`/`compressed-tensors`/`W8A8-INT8`/AutoGPTQ/AWQ), **TensorFold `TFQ`**, universal **MLX** (`2–8 bit` affine, `mxfp4`, `nvfp4` across Metal/ROCm/CUDA), **JANGHT** (`JANGHT1.4`/`2.3`/`3.0`/`JANG_4M`), **QTIP** trellis (`trymirai`), **NVFP4**, **Looped-Qwen4** (`--loop`), and **LoRA** (`.radlora`, `.safetensors`, `.gguf`).
- **Inference & Console Features:** Auto-enabled **`dStreamer`** diffusion speculative decoding (O(1) sink-preserving ring KV + adaptive wide context-copy up to 128 tokens), **DFlash 2**, **UBTree**, **Native MTP (`K=3` + wide-copy)**, **Adaptive Suffix Speculator** (`--suffix`), **Tiered NVMe SSD Weight Streaming** (`--ssd-stream`), **Multi-Turn Turn-Checkpoint Prefix Cache**, **TurboQuant KV** (`--kv-cache tq4` `3.46×` / `tq3` `4.41×`), **1M context**, **Smart Unload**, OpenAI / Anthropic / Realtime / Decisions / fal.ai / ComfyUI APIs, `--yukon-golden` golden parity benchmarks, and a zero-dependency **Web UI** (`--ui`) with a **Live Execution HUD & Memory Tier Matrix**, **Built-in Live Quick Benchmark Scorecard** (Solo / Cold-Warm Prefix / 2×–8× Concurrency + `tok/s/W`), **Chat + Live Telemetry Rail** (Focus mode & collapsible reasoning/tool cards), **Request Waterfall Inspector**, **One-Click API Code Snippets**, **Light/Dark Theme**, **HuggingFace Model Hub browser & one-click downloader**, **GitHub Updater**, **WeightDojo** quantization, **LoRA Training**, **LAN Fleet** management & smart routing, and **Post-Quantum Security** (**NIST FIPS 203 ML-KEM-1024** + **FIPS 202 PBKDF2-HMAC-SHA3-512** + 256-bit API keys).

## Quickstart

**New to RAD?** See the complete [**Quickstart & Fleet Deployment Guide**](docs/quickstart.md) for copy-paste production recipes (`1M` TurboQuant KV, `dStreamer`, Qwen4-35B-A3B, Muse-Glimmer-1.5-30B, DeepSeek-V4.1 TP=2, and multimodal serving across **Blackhole p150a**, **AMD R9700**, **NVIDIA RTX 5080 / DGX Spark**, and **Apple Silicon**).

Prebuilt binaries, `.deb` packages, and Docker images (`ghcr.io/metaspartan/rad`) are on [GitHub Releases](https://github.com/metaspartan/RAD/releases).

```bash
# Build from source (Apple Silicon; see docs/building.md for ROCm & CUDA)
bash kernels/metal/build.sh && cargo build --release

# One-command download & serve (OpenAI, Anthropic, Realtime, Decisions, fal.ai & ComfyUI APIs on :6733)
./target/release/rad list
./target/release/rad serve qwen4-35b-a3b
./target/release/rad serve z-image-turbo

# Serve any local GGUF / .rad / Safetensors / TFQ / MLX / JANGHT / QTIP / NVFP4 model with dStreamer, TurboQuant KV & Web UI
./target/release/rad serve -m /path/to/model --dstreamer /path/to/drafter --kv-cache tq3 --ui --ui-port 3342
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

# Native GPU LoRA training, distillation, evals, and built-in benchmarks (including Yukon golden parity)
./target/release/rad bench -m /path/to/model
./target/release/rad bench -m /path/to/qwen4-oq4e-mtp --mtp --yukon-golden /path/to/public-local-submit.golden.json
./target/release/rad train -m /path/to/model --dataset traces.jsonl --rank 16 -o adapter.radlora
./target/release/rad eval -m /path/to/model --compare-lora adapter.radlora --suites humaneval,gsm8k
```

## Showcase Videos

- [Multi-User `tok/s` Visualizer (`744.6 agg tok/s`, Dark Studio)](assets/rad_multiuser_dark.mp4)
- [Same-Prompt Model Comparison (`FLUX.3 Klein`, `Z-Image-Turbo`, `Qwen-Image-2.1`, Dark Studio)](assets/rad_image_gen_dark.mp4)
- [RAD Chat CLI](assets/rad_chat_cli.mp4) | [RAD Chat TUI](assets/rad_chat_tui.mp4)

## Documentation

- [**Quickstart & Fleet Guide**](docs/quickstart.md) · [Benchmarks & Scaling](docs/benchmarks.md) · [Supported Models & Formats](docs/models.md) · [Building & Deployment](docs/building.md)
- [API & Configuration](docs/api.md) · [SDK (Rust / C / Python)](docs/sdk.md) · [LoRA Training & Evals](docs/training.md) · [FLUX.3 Klein](docs/flux3.md)

## License

MIT - Copyright (c) 2026 Carsen Klock. See [LICENSE](LICENSE).
