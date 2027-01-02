# RAD Quickstart & Fleet Deployment Guide

Get up and running with **RAD** in minutes using the exact battle-tested flags, models, and defaults from our production multi-architecture fleet (**Tenstorrent Blackhole p150a**, **AMD Radeon AI PRO R9700**, **NVIDIA RTX 5080 & 2× DGX Spark**, and **Apple Silicon M4 / M5 / M6**).

---

## 1. Install or Build RAD

### Option A: Prebuilt Release Binaries (Fastest)

Download the prebuilt archive for your platform from [GitHub Releases](https://github.com/metaspartan/RAD/releases) (Linux ROCm, Linux CUDA x86_64/ARM64, Linux Universal, macOS Apple Silicon, Windows CUDA/ROCm/Universal, `.deb`, or Docker `ghcr.io/metaspartan/rad`).

### Option B: Build from Source

| Platform | Kernel + Binary Build Command |
| --- | --- |
| **Tenstorrent Blackhole (`p150a` / `2× p150a`)** | `TT_METAL_HOME=/path/to/tt-metal bash kernels/tenstorrent/build.sh && RAD_BACKEND=tenstorrent cargo build --release --bin rad` |
| **AMD ROCm (`gfx1201` R9700 / RDNA 3–4 / CDNA)** | `bash kernels/rocm/build.sh && RAD_BACKEND=rocm cargo build --release --bin rad` |
| **NVIDIA CUDA (RTX 30/40/50 / DGX Spark)** | `bash kernels/cuda/build_rad_ops.sh && RAD_BACKEND=cuda cargo build --release --bin rad` |
| **Apple Silicon (M1–M6 Metal 3/4/4.1 + ANE)** | `bash kernels/metal/build.sh && cargo build --release --bin rad` |
| **CPU-Only / Portable Universal** | `RAD_CPU_PORTABLE=1 bash kernels/cpu/build_rad_ops.sh && RAD_BACKEND=universal cargo build --release --bin rad` |

For detailed toolchain prerequisites (TT-Metalium, ROCm, CUDA, Windows MSVC), see [docs/building.md](building.md).

---

## 2. Recommended Defaults & Flag Cheat Sheet

These defaults give the best balance of speed, context length, memory headroom, and multi-user throughput across all backends:

| Flag | Recommended Default | Why Use It |
| --- | --- | --- |
| `--dstreamer <PATH>` | Auto-enabled if colocated | Diffusion speculative decoding with O(1) sink-preserving ring KV (L1 SRAM resident on Blackhole p150a). Gives **2×–4×** faster decode on Qwen4 and Muse-Glimmer. |
| `--kv-cache tq4` / `tq3` | `tq4` on Blackhole p150a · `tq3` on ROCm / Metal / CUDA | TurboQuant KV compression (`3.46×` for `tq4`, `4.41×` for `tq3`) unlocks **256K–1M context** and 8 concurrent seats with exact NIAH recall. |
| `--ctx <TOKENS>` | `1048576` (1M on p150a / 2× Spark) · `524288` / `262144` (32 GB GPU) · `32768`–`65536` (16–64 GB) | Sets maximum context length per session. Pair with `--kv-cache tq4` or `tq3`. |
| `--max-seqs <N>` | `8` (multi-user serving) or `1` (solo / max VRAM for media) | Number of concurrent continuous-batching slots. |
| `--ui --ui-port 3342` | Always enable for console | Launches the zero-dependency RAD Web UI (Live Execution HUD, Built-in Quick Benchmark, Chat + Telemetry Rail, HF Model Hub, LAN Fleet). Add `--ui-no-auth` on trusted private LANs. |
| `--models-dir <DIR>` | Point to your models folder | Enables one-click model discovery, storage management, and hot-switching in the Web UI. |
| `--smart-unload --idle-unload-secs 1800` | Recommended on shared/multimodal nodes | Frees VRAM automatically when idle and reloads on demand; cleanly swaps between LLM and Image/Audio/Video models. |
| `--mflashkv-dir /tmp/rad_mflashkv --mflashkv-ram-mb 2048 --mflashkv-ssd-gb 4` | Recommended for multi-turn agent loops | Tiered 4 KiB RAM/NVMe prefix KV cache for near-instant multi-turn TTFT. |

---

## 3. Recommended Models & Downloads

### Qwen4-35B-A3B (Best All-Around Flagship MoE)

Choose the variant that fits your VRAM:

- **32 GB+ VRAM (Blackhole p150a, R9700, M4 Pro, M5 Max):**
  - Standard: `Qwen4-35B-A3B-UD-Q4_K_M` or `UD-Q4_K_XL`
  - Fast / Uncensored: `LuceQwen4-35B-Fast-UD-Q4_K_XL` or `Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL`
  - Drafter (`dStreamer`): `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (or `qwen4-35b-a3b-dflash2` dir)
- **16 GB VRAM (RTX 5080, RTX 4080, 16 GB cards):**
  - `ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF` (`Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S` + `dStreamer`)
- **16–24 GB Unified Memory (M6 Mini, base laptops):**
  - `qwen4-35b-a3b-reap-20b-12gb-iq4_xs.gguf` + `dStreamer`

### Muse-Glimmer-1.5-30B (Flagship Dense 30B + Vision)

- Weights: `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`) or `AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF`
- Drafter (`dStreamer`): `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
- Optional Vision: `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (`--mmproj`)

```bash
# Quick one-command pull & serve via built-in catalog
./target/release/rad list
./target/release/rad serve qwen4-35b-a3b --ui --ui-port 3342

# Or download specific HuggingFace weights into ~/models
huggingface-cli download unsloth/Muse-Glimmer-1.5-30B-GGUF \
  Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --local-dir ~/models/muse-glimmer-1.5-30b
```

---

## 4. Production Fleet Recipes (Copy-Paste Ready)

### Tenstorrent Blackhole p150a (32 GB GDDR6, 140 Tensix, 210 MB L1 SRAM)

Ensure `LD_LIBRARY_PATH` includes `kernels/tenstorrent` and TT-Metalium libs, and set `TT_METAL_HOME`:

#### Qwen4-35B-A3B — 1M Context TQ4 + L1 SRAM dStreamer + 8 Concurrent Seats

```bash
LD_LIBRARY_PATH="$PWD/kernels/tenstorrent:$TT_METAL_HOME/build/lib:$LD_LIBRARY_PATH" \
TT_METAL_HOME=/path/to/tt-metal \
./target/release/rad serve \
  -m ~/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --dstreamer ~/models/qwen4-35b-a3b/dflash-Qwen4-35B-A3B-Q4_K_M.gguf \
  --port 8088 --ctx 1048576 --kv-cache tq4 --max-seqs 8 \
  --ui --ui-port 3342 --ui-no-auth --models-dir ~/models
```

#### Muse-Glimmer-1.5-30B (Dense 30B) — 64K Context + Native Tensix dStreamer

```bash
LD_LIBRARY_PATH="$PWD/kernels/tenstorrent:$TT_METAL_HOME/build/lib:$LD_LIBRARY_PATH" \
TT_METAL_HOME=/path/to/tt-metal \
./target/release/rad serve \
  -m ~/models/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --dstreamer ~/models/muse-glimmer-1.5-30b/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --port 8088 --ctx 65536 --max-seqs 8 \
  --ui --ui-port 3342 --ui-no-auth --models-dir ~/models
```

#### 2× Blackhole p150a (64 GB GDDR6, 800G QSFP-DD TT-Fabric TP=2)

```bash
RAD_TT_TP=2 TT_MESH_GRAPH_DESC_PATH="$PWD/kernels/tenstorrent/config/p150a_1x2.textproto" \
LD_LIBRARY_PATH="$PWD/kernels/tenstorrent:$TT_METAL_HOME/build/lib:$LD_LIBRARY_PATH" \
./target/release/rad serve \
  -m ~/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --dstreamer ~/models/qwen4-35b-a3b/dflash-Qwen4-35B-A3B-Q4_K_M.gguf \
  --port 8088 --ctx 1048576 --kv-cache tq4 --max-seqs 8 \
  --ui --ui-port 3342 --ui-no-auth --models-dir ~/models
```

---

### AMD Radeon AI PRO R9700 (32 GB, ROCm `gfx1201`)

#### Production Multimodal Server (LuceQwen4 512K TQ3 + FLUX.3 Klein + Stable Audio 3)

```bash
LD_LIBRARY_PATH="$PWD/kernels/rocm:/opt/rocm/lib:$LD_LIBRARY_PATH" \
./target/release/rad serve \
  -m ~/models/luceqwen4-35b-fast/LuceQwen4-35B-Fast-UD-Q4_K_XL-00001-of-00002.gguf \
  --model-name qwen4-35b-a3b \
  --dstreamer ~/models/qwen4-35b-a3b-dflash2 \
  --image-model ~/models/flux3-klein \
  --audio-model ~/models/stable-audio-3-small-music \
  --mflashkv-dir /tmp/rad_mflashkv --mflashkv-ram-mb 2048 --mflashkv-ssd-gb 4 \
  --port 8088 --image-port 8092 --smart-unload --idle-unload-secs 1800 \
  --ctx 524288 --kv-cache tq3 --max-seqs 1 \
  --ui --ui-port 3342 --ui-no-auth --models-dir ~/models
```

#### High-Concurrency 8-Seat Qwen4 (256K TQ3, 840–914 agg tok/s)

```bash
LD_LIBRARY_PATH="$PWD/kernels/rocm:/opt/rocm/lib:$LD_LIBRARY_PATH" \
./target/release/rad serve \
  -m ~/models/qwen4-35b-a3b-ud-q4kxl/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --dstreamer ~/models/qwen4-35b-a3b-dflash2 \
  --port 8088 --ctx 262144 --kv-cache tq3 --max-seqs 8 \
  --ui --ui-port 3342 --ui-no-auth --models-dir ~/models
```

#### Muse-Glimmer-1.5-30B on R9700 (64K–256K TQ3 + dStreamer)

```bash
LD_LIBRARY_PATH="$PWD/kernels/rocm:/opt/rocm/lib:$LD_LIBRARY_PATH" \
./target/release/rad serve \
  -m ~/models/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --dstreamer ~/models/muse-glimmer-1.5-30b/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --port 8088 --ctx 65536 --kv-cache tq3 --max-seqs 1 \
  --ui --ui-port 3342 --ui-no-auth --models-dir ~/models
```

---

### Apple Silicon (Metal 3 / 4.0 / 4.1 NAX + ANE)

#### M5 Max (128 GB) — Flagship Multimodal + Full-Duplex Realtime Voice

```bash
./target/release/rad serve \
  -m ~/models/luceqwen4-35b-fast/LuceQwen4-35B-Fast-UD-Q4_K_XL-00001-of-00002.gguf \
  --name qwen4-35b-a3b-m5max \
  --dstreamer ~/models/qwen4-35b-a3b-dflash2 \
  --image-model ~/models/flux3-klein \
  --audio-model ~/models/sophon-realtime-v2-29b \
  --models-dir ~/models --port 8088 \
  --ui --ui-port 3342 --ui-host 0.0.0.0 --ui-no-auth
```

#### M4 Pro (64 GB) — Qwen4-35B-A3B 64K TQ3

```bash
./target/release/rad serve \
  -m ~/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --model-name qwen4-35b-a3b-m4pro \
  --dstreamer ~/models/qwen4-35b-a3b-dflash2 \
  --ctx 65536 --kv-cache tq3 --port 8088 \
  --ui --ui-port 3342 --ui-no-auth \
  --smart-unload --idle-unload-secs 1800 --models-dir ~/models
```

#### M6 Mini (24 GB) — Qwen4-REAP-20B 32K TQ3

```bash
./target/release/rad serve \
  -m ~/models/qwen4-35b-a3b-reap-20b-12gb-iq4_xs.gguf \
  --model-name qwen4-reap-20b-m6 \
  --dstreamer ~/models/dflash2-qwen4 \
  --ctx 32768 --kv-cache tq3 --port 8088 \
  --ui --ui-port 3342 --ui-no-auth \
  --smart-unload --idle-unload-secs 1800 --models-dir ~/models
```

---

### NVIDIA RTX 5080 (16 GB VRAM, Windows / Linux CUDA)

Uses `GSQ-RCO-IQ2_S` non-uniform quants + `dStreamer` to fit Qwen4-35B-A3B comfortably in 16 GB VRAM:

```powershell
.\target\release\rad.exe serve `
  --model C:\models\swift-qwen4-35b-a3b-gsq-iq2s\Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf `
  --dstreamer C:\models\qwen4-35b-a3b-dflash2 `
  --model-name swift-qwen4-35b-a3b-5080 `
  --port 8088 --ctx 32768 `
  --ui --ui-port 3342 --ui-no-auth `
  --smart-unload --idle-unload-secs 1800 --models-dir C:\models
```

---

### 2× NVIDIA DGX Spark (Blackwell GB10, TP=2 over Dual-Rail 200GbE RoCEv2)

Build the dedicated DeepSeek-V4.1 cluster binary:

```bash
RAD_CUDA_ARCH=121 bash kernels/cuda/build.sh
cargo build --release --manifest-path crates/rad-dsv41/Cargo.toml --target-dir target
```

Run **Rank 0** (head node hosting HTTP + Web UI) and **Rank 1** (worker + weights/Engram host):

```bash
# Rank 0 (Head Node)
LD_LIBRARY_PATH="$PWD/kernels/cuda:/usr/local/cuda/lib64:$LD_LIBRARY_PATH" \
./target/release/rad-dsv41 \
  --model /tmp/dsv41_janght30_cfg --engram-dir /tmp/dsv41_janght30_cfg \
  --enable-mtp --max-ctx 1048576 --expert-top-p 0.85 \
  --rank 0 --tp-addr 10.100.232.1:29500 --weights-rank 1 --engram-host-rank 1 \
  --serve --port 8888 --name DeepSeek-V4.1-Flash-1214-UNCENSORED-JANGHT3.0 \
  --ui --ui-port 3342 --ui-no-auth

# Rank 1 (Worker Node)
LD_LIBRARY_PATH="$PWD/kernels/cuda:/usr/local/cuda/lib64:$LD_LIBRARY_PATH" \
./target/release/rad-dsv41 \
  --model ~/models/dsv41-1214-janght30 --engram-dir ~/models/dsv41-1214-janght30/engram \
  --enable-mtp --max-ctx 1048576 --expert-top-p 0.85 \
  --rank 1 --tp-addr 10.100.232.1:29500 --weights-rank 1 --engram-host-rank 1 \
  --serve --port 8888
```

---

## 5. Multimodal Serving (Image, Audio, Video, 3D & Decision Models)

RAD serves every modality through OpenAI, Anthropic, Realtime, Decisions, fal.ai, and ComfyUI endpoints from the same binary:

```bash
# Image generation (FLUX.3 Klein, Z-Image-Turbo, Qwen-Image-2.1-Turbo)
./target/release/rad imagine ~/models/flux3-klein "Cinematic alpine sunrise, crisp snow" --steps 4 -o out.png
./target/release/rad serve --image-model ~/models/flux3-klein --port 8088 --ui --ui-port 3342

# Full-Duplex Realtime Voice (Sophon-Realtime-v2-29B, Haru-4B, Fish Realtime1-Mini-Thinker)
./target/release/rad serve --audio-model ~/models/sophon-realtime-v2-29b --port 8088 --ui --ui-port 3342

# Video & 3D generation
./target/release/rad video ~/models/wan2.2-ti2v-5b "Drone flight over basalt cliffs" -o clip.mp4
./target/release/rad 3d ~/models/trellis2-4b --image subject.png -o mesh.glb

# Decision / Routing / Extraction API (/v1/decisions — Clef-2, Laya, Kev-4B, Mirage, Needle-3)
curl http://127.0.0.1:8088/v1/decisions \
  -H "Content-Type: application/json" \
  -d '{"model":"clef-2","input":"Route this billing refund request","choices":["billing","support","engineering"]}'
```

---

## 6. Connecting Clients & LAN Fleet

Once `rad serve` is running, open the Web UI at `http://<host>:3342` (or `https://<host>:3343` for microphone / full-duplex voice) and click **Snippets** in the header for pre-filled copy-paste configs.

### OpenAI-Compatible Chat (`curl` / SDKs / Cursor / Cline / Cybara)

```bash
curl http://127.0.0.1:8088/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Explain TurboQuant KV compression in 3 bullets."}],
    "stream": true
  }'
```

### Anthropic Messages API (Claude Code)

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8088 ANTHROPIC_API_KEY=rad claude
```

### LAN Fleet Auto-Discovery

Any RAD nodes running `--ui` on the same private LAN automatically discover each other in the **Fleet** tab, display live VRAM/power/throughput telemetry across machines, and support OpenAI smart routing across your entire cluster.

---

## 7. Quick Verification & Built-In Benchmarking

```bash
# Health & active models
curl http://127.0.0.1:8088/health
curl http://127.0.0.1:8088/v1/models

# CLI benchmark
./target/release/rad bench -m /path/to/model.gguf --ctx 8192
```

Or open the **Bench** tab in the Web UI (`http://<host>:3342`) to run live Solo, Cold/Warm Prefix, and `2×`/`4×`/`8×` Concurrency scorecards with `tok/s/W` telemetry and one-click Markdown export.
