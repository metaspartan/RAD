# Building & Deployment

## Prerequisites

- **Rust** toolchain (`cargo`, edition 2021)
- **Apple Silicon (macOS):** Xcode Command Line Tools (`xcrun metal`, `clang++`, Metal 4.0 / 4.1 SDK for M5 NAX; works on M1-M5; auto-selects Metal 4.1 on macOS 27+ with automatic fallback to Metal 4.0 on macOS 26, override via `RAD_METAL_VERSION=4.0|4.1`)
- **AMD GPU (Linux & Windows):** ROCm / HIP SDK 6.x / 7.x / 10.x (`hipcc`, `libamdhip64`, `libhipblas`, `librocblas`); supports **RDNA 4** (`gfx1200`/`gfx1201`), **RDNA 3.5** (`gfx1150`/`gfx1151`, e.g. Radeon 8060S), **RDNA 3** (`gfx1100`/`gfx1101`/`gfx1102`, e.g. RX 7900 XTX), **CDNA 1-4** (`gfx908`, `gfx90a`, `gfx940`-`gfx942`, `gfx950`, e.g. MI100/MI250X/MI300X/MI355X), and **Vega 20** (`gfx906`, MI50/MI50X)
- **NVIDIA GPU (Linux):** CUDA 12.x / 13.x (`nvcc`), Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_100`/`sm_120`/`sm_121`); `libibverbs-dev` for ConnectX-7 RoCE v2 RDMA

## Model Weights

- **Inkling-2-Mini GGUF + Vision:** [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (`Inkling-2-Mini-UD-Q4_K_XL-v2.gguf`, `mmproj-F16.gguf`)
- **DFlash 2 Drafter (Recommended):** [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
- **LiquidAI LFM3-1.7B Tri-Hybrid:** [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) (`LFM3-1.7B-QAD-Q4_0.gguf` + `tokenizer.json`)
- **PrismML Ternary-Bonsai (`Q1_0` / `PQ1_0` / `Q2_0` / `PQ2_0` / `PTQ1_0`):** [prism-ml/Ternary-Bonsai-1.7B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-1.7B-gguf), [prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)
- **DeepSeek-V4.1-Flash-1017 EXL3:** [LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw)
- **FLUX.3 Klein 5.6B:** See [docs/flux3.md](flux3.md)

```bash
huggingface-cli download unsloth/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-UD-Q4_K_XL-v2.gguf mmproj-F16.gguf \
  --local-dir ./models/inkling2

huggingface-cli download incoai/Inkling-2-Mini-DFlash2 \
  --local-dir ./models/inkling2-dflash2
```

## Build & Run

### Apple Silicon (Metal / Metal 4 NAX + ANE)

```bash
bash kernels/metal/build.sh
cargo build --release
./target/release/rad serve -m ./models/inkling2/Inkling-2-Mini-UD-Q4_K_XL-v2.gguf --port 6733
```

### AMD ROCm / HIP (RDNA 3 / 3.5 / 4 & CDNA 1-4 / MI50 Auto-Detect & Multi-Arch)

```bash
# Auto-detect local AMD GPU architecture via amdgpu-arch / rocminfo
bash kernels/rocm/build.sh
cargo build --release
./target/release/rad serve -m ./models/inkling2/Inkling-2-Mini-UD-Q4_K_XL-v2.gguf --port 6733

# Explicit target(s) or full portable multi-arch fatbin (gfx906 through gfx1201)
RAD_ARCH=all bash kernels/rocm/build.sh
RAD_ARCH=gfx906,gfx90a,gfx942,gfx1100,gfx1151,gfx1201 bash kernels/rocm/build.sh
```

Common CLI commands:

```bash
./target/release/rad serve -m /path/to/model.gguf --gpus 0,1 --port 6733
./target/release/rad serve -m /path/to/model.gguf --ctx 131072 --max-seqs 2 --port 6733
./target/release/rad run "Write a Python quicksort." -m /path/to/model.gguf
./target/release/rad run "Describe this image." --image photo.png -m /path/to/model.gguf
./target/release/rad bench -m /path/to/model.gguf --ctx 4096 --max-seqs 16
./target/release/rad info -m /path/to/model.gguf
```

### NVIDIA CUDA (Ampere / Ada / Hopper / Blackwell Auto-Detect & Multi-Arch Fatbin)

```bash
# Auto-detect local GPU compute capability via nvidia-smi (A100 sm_80, RTX 3090 sm_86, RTX 4090 sm_89, H100/H200 sm_90, B200 sm_100, RTX 5090 sm_120, DGX Spark sm_121)
bash kernels/cuda/build_rad_ops.sh
RAD_BACKEND=cuda cargo build --release --bin rad

# Explicit single architecture or full portable multi-arch fatbin (Ampere -> Blackwell + PTX forward compatibility)
RAD_CUDA_ARCH=all bash kernels/cuda/build_rad_ops.sh
RAD_CUDA_ARCH=80,86,89,90,100,120,121 bash kernels/cuda/build_rad_ops.sh
RAD_BACKEND=cuda cargo build --release --bin rad

./target/release/rad serve --image-model /path/to/flux3-klein --port 6733
./target/release/rad serve -m /path/to/qwen3-or-llama4-or-gemma4 --port 6733
```

`rad-hip` and `rad-core` also auto-detect CUDA when `/opt/rocm` is absent and `/usr/local/cuda` is present.

### Unified Linux Binary (Auto-Detecting ROCm + CUDA)

For single-package distribution across both AMD and NVIDIA Linux machines, build with `RAD_BACKEND=universal`:

```bash
RAD_BACKEND=universal cargo build --release --bin rad
```

The resulting `rad` binary links only `libc`, `libm`, `libgcc_s`, and `libdl` (zero direct `DT_NEEDED` dependency on `libamdhip64`, `libcudart`, or `libcublas`). At first GPU call it auto-detects `/dev/nvidiactl` (CUDA) or `/dev/kfd` (ROCm), loads `$EXE_DIR/lib/{cuda,rocm}/librad_ops.so` via `dlopen`, and resolves all symbols through zero-overhead tail-jump thunks. Override with `RAD_BACKEND=cuda|rocm` or `RAD_OPS_LIB=/path/to/librad_ops.so`.

### Windows (x86_64 Native Installer, Universal Auto-Detect, CUDA & ROCm)

Download and run `rad-<ver>-windows-x86_64-setup.exe` from GitHub Releases (installs `rad.exe`, `lib\cuda\rad_ops.dll`, `lib\rocm\rad_ops.dll`, Start Menu shortcut, and optional `PATH` registration), or extract `rad-<ver>-windows-x86_64-universal.zip`.

At first GPU call, `rad.exe` probes `nvcuda.dll` (NVIDIA CUDA) or `amdhip64_7.dll` / `amdhip64.dll` (AMD ROCm HIP), loads `lib\{cuda,rocm}\rad_ops.dll` next to `rad.exe`, and dispatches through zero-overhead x64 tail-jump thunks. Override with `RAD_BACKEND=cuda|rocm` or `RAD_OPS_LIB=C:\path\to\rad_ops.dll`.

To build from source on Windows (PowerShell + Visual Studio Build Tools + CUDA 12.8 and/or AMD HIP SDK):

```powershell
pwsh -NoProfile -File kernels\cuda\build_rad_ops.ps1
pwsh -NoProfile -File kernels\rocm\build_win.ps1
$env:RAD_BACKEND = "universal"
cargo build --release --bin rad
.\target\release\rad.exe --help
```

GitHub Releases publish binaries and installers for every platform per tag:
- `rad-<ver>-windows-x86_64-setup.exe` (Windows Inno Setup installer with CUDA + ROCm + Universal auto-detect & PATH setup)
- `rad-<ver>-windows-x86_64-universal.zip` (portable Windows universal `rad.exe` + `lib\cuda\rad_ops.dll` + `lib\rocm\rad_ops.dll`)
- `rad-<ver>-windows-x86_64-cuda.zip` / `rad-<ver>-windows-x86_64-rocm.zip` (dedicated Windows CUDA / ROCm portable zips)
- `rad-<ver>-linux-x86_64-universal.tar.gz` (single auto-detecting Linux `rad` binary + both `lib/cuda/librad_ops.so` and `lib/rocm/librad_ops.so`)
- `rad-<ver>-linux-x86_64-cuda.tar.gz` (dedicated NVIDIA CUDA `x86_64` fatbin build, `sm_80` through `sm_120` + PTX)
- `rad-<ver>-linux-arm64-cuda.tar.gz` + `rad_<ver>_arm64.deb` (native NVIDIA CUDA `linux/arm64` build for DGX Spark `sm_121`, Grace Hopper `sm_90`, and Jetson Orin `sm_87`)
- `rad-<ver>-linux-x86_64-rocm.tar.gz` + `rad_<ver>_amd64.deb` (dedicated AMD ROCm multi-arch `gfx906`-`gfx1201` build)
- `rad-<ver>-macos-arm64.tar.gz` (universal Apple Silicon Metal 4.0/4.1 NAX + Apple9 + ANE build)

### 2x NVIDIA DGX Spark (`sm_121`, DeepSeek-V4.1 EXL3 + ConnectX-7 RDMA)

```bash
bash kernels/cuda/build.sh
cargo build --release --manifest-path crates/rad-dsv41/Cargo.toml

./crates/rad-dsv41/target/release/rad-dsv41 \
  --model-dir /path/to/deepseek-v4.1-flash-1017-exl3 \
  --rank 0 --world-size 2 --peer-addr 10.100.232.1:29500 \
  --rdma-dev rocep1s0f1 --port 8888

./crates/rad-dsv41/target/release/rad-dsv41 \
  --rank 1 --world-size 2 --peer-addr 10.100.232.1:29500 \
  --rdma-dev rocep1s0f1
```

### Cross-Platform Chat CLI / TUI (`rad-chat`)

```bash
cargo build --release -p rad-chat
./target/release/rad-chat --url http://127.0.0.1:6733
./target/release/rad-chat --cli --url http://127.0.0.1:6733
./target/release/rad-chat --url http://127.0.0.1:6733 --prompt "Write a fast Rust binary search."
```

Slash commands inside the TUI: `/clear`, `/model [name]`, `/url <http://...>`, `/think`, `/effort <low|medium|high>`, `/temp <f>`, `/stats`, `/exit`.

## Packaging & Docker

- **Multi-Arch Docker (`linux/amd64` + `linux/arm64`):**
  - `ghcr.io/metaspartan/rad:cuda` - Native `linux/amd64` (`sm_80`-`sm_120`) + `linux/arm64` (`sm_87`/`sm_90`/`sm_100`/`sm_120`/`sm_121` for DGX Spark, Grace Hopper, Jetson) with `libibverbs1` RDMA runtime
  - `ghcr.io/metaspartan/rad:rocm` - `linux/amd64` multi-arch ROCm (`gfx906`, `gfx90a`, `gfx942`, `gfx1100`, `gfx1151`, `gfx1201`)
  - `ghcr.io/metaspartan/rad:latest` - Multi-arch manifest (`linux/amd64` ROCm + `linux/arm64` CUDA)
  ```bash
  # NVIDIA CUDA (x86_64 or arm64 / DGX Spark / Grace Hopper / Jetson)
  RAD_MODELS_DIR=/path/to/models docker compose -f docker-compose.cuda.yml up -d

  # AMD ROCm (x86_64 multi-arch MI50 / CDNA / RDNA 3 / 3.5 / 4)
  RAD_MODELS_DIR=/path/to/models docker compose up -d
  ```
- **Debian / Ubuntu (`.deb`, `amd64` & `arm64`):**
  ```bash
  bash packaging/deb/build_deb.sh 0.35.0 rocm
  bash packaging/deb/build_deb.sh 0.35.0 cuda
  sudo dpkg -i dist/rad_0.35.0_$(dpkg --print-architecture).deb
  ```
- **Homebrew:** `brew install --build-from-source packaging/homebrew/rad.rb`
- **Flatpak:** `flatpak-builder --user --install --force-clean build-dir packaging/flatpak/io.github.metaspartan.RAD.yml`

## Repository Layout

```text
RAD/
├── kernels/
│   ├── metal/       Apple Silicon Metal 3/4 NAX + ANE shaders & ObjC++ runtime
│   ├── rocm/        AMD RDNA 3/3.5/4 & CDNA 1-4/MI50 (gfx906-gfx1201) HIP WMMA, FlashAttn, MoE, FLUX & Vision kernels
│   └── cuda/        NVIDIA Blackwell (sm_121) EXL3 Tensor Core MMA, mHC, FLUX & RDMA kernels
├── crates/
│   ├── rad-gguf/    Zero-copy mmap GGUF reader
│   ├── rad-hip/     Backend FFI (HIP / Metal / CUDA), DevBuf & CapturedGraph
│   ├── rad-core/    InklingEngine, General LLM Engine, DFlash 2, DSpark, Paged KV, Vision
│   ├── rad-image/   FLUX.3 Klein DiT, text encoder, tiled VAE (up to 4K), PNG encoder
│   ├── rad-serve/   `rad` CLI + Axum HTTP/SSE/WS server (OpenAI, Anthropic, fal.ai, ComfyUI)
│   ├── rad-http/    Shared OpenAI/Prometheus HTTP helpers, auth, CORS & cycle detection
│   ├── rad-chat/    Cross-platform CLI & ratatui TUI client
│   ├── rad-cuda/    CUDA FFI & ConnectX-7 RoCE v2 RDMA / TCP comm
│   └── rad-dsv41/   DeepSeek-V4.1-Flash-1017 EXL3 TP=2 engine
├── docs/            Detailed benchmarks, build guide, API reference, FLUX.3 guide
└── scripts/         End-to-end HTTP, SSE, long-context, parity & multi-user test suites
```
