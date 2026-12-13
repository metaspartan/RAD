# Supported Models, Architectures & Weight Formats

RAD natively supports dense, MoE, hybrid SSM/DeltaNet/ShortConv, vision-language (VLM), and diffusion image generation models across **Apple Silicon (Metal 4 NAX + Apple9 + ANE)**, **AMD ROCm/HIP (`gfx1201` RDNA 4 WMMA)**, and **NVIDIA CUDA (Blackwell Tensor Cores + cuBLAS)**.

## Model Families

| Family / Modality | Platforms | Key Capabilities |
| --- | --- | --- |
| **Inkling-2-Mini** | Metal 4 NAX + ANE, ROCm, CUDA | DFlash 2 tree speculation, DSpark, hybrid `K=128`, GPU/ANE Vision (`mmproj-F16.gguf`), 256K ctx |
| **DeepSeek-V4.1-Flash-1017** | 2x DGX Spark (`sm_121`, CUDA + RDMA) | EXL3 `mul1` Tensor Core MMA, 384-expert EP=2 MoE, Engram FP8, DSpark MTP, DSML tools |
| **FLUX.3 Klein 5.6B & FLUX.2 (`dev` 32B / `klein` 4B-9B)** | Metal 4 NAX + ANE, ROCm WMMA, CUDA Tensor Cores | Text-to-image + multi-image & pixel-locked masked editing (`--mask` / `mask` / `mask_url`) up to `4096x4096`, W8A8 INT8 NAX / WMMA / cuBLAS DiT, PTX FA2 / SageAttention2, Mistral-Small-3.2 & Qwen3 text encoders, OpenAI / fal.ai / ComfyUI APIs |
| **Z-Image-Turbo (`Tongyi-MAI/Z-Image-Turbo`, `lumina2` GGUF)** | Metal 4 NAX / Apple9, ROCm WMMA, CUDA Tensor Cores | 30-layer + 2-layer noise/context refiner single-stream S3-DiT (`3840` hidden, 30H, 3D axis-split RoPE, fused `w13` SwiGLU, Qwen3-4B TE, 16-ch AutoencoderKL), Group-256 L2-swizzled W8A8 WMMA (`31.88 dB` PSNR vs Diffusers BF16), Safetensors & GGUF (`unsloth/Z-Image-Turbo-GGUF`), OpenAI / `/fal-ai/z-image-turbo` / ComfyUI APIs |
| **Qwen-Image-2.1 & 2.1-Turbo (`Qwen/Qwen-Image-2.1*`, `qwen_image` GGUF)** | Metal 4 NAX / Apple9, ROCm WMMA, CUDA Tensor Cores | 32-layer unified DiT (`3072` hidden, 24H, `12288` fused SwiGLU, 3D MRoPE, persistent 32-layer text prefix KV cache, Qwen3-VL-8B TE with chat template & system prefix drop, 64-ch RGBA RMSNorm VAE), fully resident on 32 GB GPUs (`3.19x`-`6.75x` faster than Diffusers BF16), Safetensors & GGUF, OpenAI / `/fal-ai/qwen-image-2.1` / `/fal-ai/qwen-image-2.1-turbo` / ComfyUI APIs |
| **Krea-2 & Krea-2-Turbo (`krea/Krea-2-Turbo`, `Comfy-Org/Krea-2`, Uncensored)** | Metal 4 NAX, ROCm WMMA, CUDA Tensor Cores | 28-layer GQA DiT (`6144` hidden, 48Q/12KV, zero-centered RMSNorm, sigmoid attention gate, 4-block `Krea2TextFusion` on 12 tapped Qwen3-VL-4B layers, 16-ch AutoencoderKL), 8-step Turbo & 28-step Base, native/Diffusers/GGUF + stacked `--lora` |
| **MiniMax-H3-Image (`Comfy-Org/MiniMax-H3-Image`, `MiniMaxAI/MiniMax-H3-Image`)** | Metal 4 NAX, ROCm WMMA, CUDA Tensor Cores | 50-layer DiT (`5376` hidden, 56H, Comfy-Org rank-8 pruned `adaln_t_table` + 6-step PDD heads & full Diffusers `pdd_proj_out`) + 24-layer 2D ViT VAE, INT8/FP8 scaled safetensors & GGUF + stacked `--lora` |
| **MOSS-Image-SFT (`OpenMOSS-Team/MOSS-Image-SFT`, `Comfy-Org/MOSS-Image`)** | Metal 4 NAX, ROCm WMMA, CUDA Tensor Cores | 42-layer SiTU DiT (`3072` hidden, 24H, shared AdaLN, 2-block text refiner, `uncond_skip_layers=(22,)`, `flux2-vae_small` `[96,192,384,384]`), 50-step Base & 4/8-step distilled/uncensored LoRAs |
| **SenseNova-U1.6-8B-MoT (`sensenova/SenseNova-U1.6-8B-MoT`)** | Metal 4 NAX, ROCm WMMA, CUDA Tensor Cores | All-in-one VAE-free pixel-space Mixture-of-Transformers (42-layer Qwen3-8B text prefix KV cache + `_mot_gen` pixel flow matching + `NEOVisionEmbeddings` + PixelShuffle RGB head), Safetensors & GGUF + stacked `--lora` |
| **MiniMax H3 & H3 Turbo (Video)** | Metal 4 NAX, ROCm WMMA, CUDA Tensor Cores | 50-layer 3D DiT (`5376` hidden, 56H, 3D RoPE) + 36-layer ViT 3D VAE decoder (`rad-video`), 4/6/8-step Turbo & 28-step Base shifted flow matching, GGUF (`udero/minimax-h3-turbo-gguf`) & Safetensors, `rad video` CLI + `/v1/videos/generations` + `/fal-ai/minimax-h3` |
| **Wan2.2-TI2V-5B (`Wan-AI/Wan2.2-TI2V-5B`, GGUF, Turbo & Uncensored LoRAs)** | Metal 4 NAX, ROCm WMMA, CUDA Tensor Cores | 30-layer 3D DiT (`3072` hidden, 24H, 3D RoPE, cross-attention) + native GPU UMT5-XXL encoder + 48-ch `16x16x4` 3D Causal Conv VAE, T2V & `--image` I2V first-frame conditioning, stacked `--lora` |
| **LTX-2.5 (`Lightricks/LTX-2.5`, Dev, Distilled, GGUF & Uncensored FP8)** | Metal 4 NAX, ROCm WMMA, CUDA Tensor Cores | Dual-stream 48-layer Audio+Video DiT (Video `4096`/32H + Audio `2048`/32H + bidirectional AV cross-attention + float64 3D/1D split RoPE) + 128-ch 3D Video VAE + 48 kHz stereo PCM audio MP4 muxing, 8-step Distilled & 30-step Dev + stacked `--lora` |
| **PrismML Ternary-Bonsai-2.5-27B** | Metal 4 NAX / Apple9, ROCm WMMA, CUDA Tensor Cores | `qwen35` Hybrid Gated DeltaNet (48 GDN + 16 GQA `dh=256` gated-query) + `prism.hadamard` (`block_size=1024`) FWHT; `PQ2_0`, `PTQ1_0`, `Q2_0` |
| **PrismML Ternary-Bonsai 1 / 2** | Metal 4 NAX / Apple9, ROCm, CUDA | Native 1-bit (`Q1_0`, `PQ1_0`) and 2-bit ternary (`Q2_0`, `PQ2_0`, `PTQ1_0`) kernels |
| **LiquidAI LFM3 / LFM2 / LFM2.5** | Metal 4 NAX + ANE, ROCm, CUDA | Tri-Hybrid `ShortConv` (`L=7`, zero KV) + SWA + Partial-RoPE Full Attention + head gating; LFM2-MoE |
| **Qwen3.5 / Qwen3.6 / Qwen3.8-Flash-Next / Qwen3.8-27B / Qwen4 / LuceQwen4-Fast** | Metal 4 NAX + ANE, ROCm, CUDA | Native GPU **MTP (`--mtp`)**, DFlash 2 (`K=4` C=4), UBTree, TurboQuant (`tq4`/`tq3`), 100% GPU `qwen4exp` (4-stream HC + stacked MoE + PLE + CUDA/HIP Graph + HAT-PP), **Qwen4-VL & Qwen3-VL GPU Vision (`--mmproj mmproj-F16.gguf`, `qwen3vl_merger`, dynamic `smart_resize` + 2D Vision RoPE)**, `qwen35` & `qwen35moe` |
| **Baidu ERNIE-5.5-Flash-Preview (`ernie5_5_moe`)** | Native config/SiTU + `--engine transformers` (Day-0) | `ernie5_5_moe` architecture & `SiTU` (`x * sigmoid(beta * x)`) kernel across CUDA/ROCm/Metal + Day-0 official FP4/FP8 serving via `--engine transformers --trust-remote-code` |
| **MiniMax M3.1 / M3 / M2.5 (M4-ready)** | Metal 4 NAX + ANE, ROCm, CUDA | `minimax_m3_vl` / `minimax_m3_1` (128-expert top-4 sigmoid MoE + shared expert + leading dense layers + Gemma RMSNorm offset + partial RoPE `rotary_dim=64` + `swigluoai`), MiniMax-M2 / M2.5, plus forward-compatible `minimax_m4` config routing |
| **Day-0 HuggingFace Transformers Engine (`--engine transformers`)** | CUDA, ROCm, Apple MPS, CPU | Run any new HuggingFace Transformers architecture on Day 0 directly inside `rad serve` with official weights (chat SSE, `/v1/embeddings`, `/v1/rerank`, `--trust-remote-code`) |
| **GLM-5.3-Flash / GLM-5 / GLM-4.5** | 2x DGX Spark (`rad-dsv41`), Metal 4 NAX, ROCm, CUDA | Native `glm5_next_text` (320B-A18B EXL3-4bpw TensorFold, 45L: 34 per-channel KDA + 11 DSA MLA-NoPE, 288x8 MoE `TP=2` over RoCE v2 RDMA, `swiglu_limit=10.0`), plus dense and MoE variants |
| **General Dense, MoE & Ternary LLMs** | Metal 4 NAX + ANE, ROCm, CUDA | Llama 3.x / Llama 4 (MoE + iRoPE), Gemma 2 / 3 / 4, BitNet (1.58-bit ternary), Mistral 3 / Mixtral, DeepSeek-V3 / R1 (MLA), Phi-4, gpt-oss, Olmo 2 / 3, Cohere |
| **Optional Multi-Device Cluster (`rad-cluster`)** | Metal + ROCm + CUDA (Cross-Vendor LAN / TB4 / TB5 / RDMA) | Strictly OFF by default (`--cluster` / `RAD_CLUSTER=1`); UDP multicast/broadcast zero-config auto-discovery, HAT-TP bandwidth-proportional asymmetric sharding, Adaptive Hybrid Crossover, and `3.76x` Q8-Delta / FP16 `TCP_NODELAY` AllReduce |

## Supported Weight Formats

### GGUF

- **1-Bit & Ternary:** `Q1_0`, `PQ1_0` (Bonsai 1-bit), `Q2_0`, `PQ2_0`, `PTQ1_0` (Bonsai 2 / 2.5 Ternary), `TQ1_0`, `TQ2_0` (BitNet 1.58-bit)
- **K-Quants & I-Quants:** `Q2_K`, `Q3_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q4_0`, `Q4_K_M`, `Q4_K_XL`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`
- **Floating-Point & Microscaling:** `MXFP4`, `NVFP4`, `FP8`, `BF16`, `F16`, `F32`

### Safetensors, TensorFold (`TFQ`), MLX & EXL3

- **Safetensors:** `BF16`, `F16`, `F32`, block-scaled `FP8`, `MXFP4`, `NVFP4`, `JANGHT` (`JANGHT2.3`/`3.0`/`JANG_4M`), `QTIP` trellis (`trymirai`)
- **Universal MLX (All Platforms: Metal, ROCm, CUDA):** `2/3/4/5/6/8-bit` affine (unrolled 4-bit/8-bit fast paths), plus `mxfp4` and `nvfp4` across both 2D linears and 3D `switch_mlp` MoE experts
- **TensorFold `TFQ` (`.tffp6`, All Platforms: Metal, ROCm, CUDA):** Normative `TFP6` v6 shard parser (`XXH64` verification, pure-ALU `IH-4` SWAR 32-lane decoder across all 10 bitrates `1.5-6.0 bpw`, `FLAG_PER_ROWBLK_RATE`, 2D Sylvester `FWHT-128`, `su`/`sv` scaling, multi-threaded Q4_0 SoA GPU packing for `moe_L*.tffp6` + CPU-mmap PLE)
- **EXL3:** 2/3/4/5/6-bit `mul1` Tensor Core MMA (`sm_121`)

## Ollama-Style Model Aliases & Auto-Download (`rad pull` / `rad serve <alias>`)

RAD includes a built-in model alias registry and HuggingFace downloader (`rad list`, `rad pull`, and direct alias support across `rad serve`, `rad run`, `rad imagine`, and `rad video`). Downloaded weights are cached in `~/.cache/rad/models` (override with `RAD_MODELS_DIR`), and existing local directories or files are reused automatically with zero network calls. Set `HF_TOKEN` for gated repositories.

```bash
# List all built-in aliases and local cache status
rad list

# One-command auto-download & serve (Ollama-style)
rad serve z-image-turbo
rad serve qwen-image-2.1-turbo
rad serve flux3-klein
rad serve inkling-2-mini
rad serve lfm3-1.7b
rad serve bonsai-2.5-27b

# Pre-download by alias or any HuggingFace org/repo[:file]
rad pull z-image-turbo
rad pull Tongyi-MAI/Z-Image-Turbo
rad pull unsloth/Z-Image-Turbo-GGUF:z-image-turbo-Q4_K_M.gguf

# Generate directly by alias
rad imagine z-image-turbo "A neon sign reading Z IMAGE RAD" -o out.png
rad imagine qwen-image-2.1-turbo "A neon sign reading QWEN 2.1 RAD" -o out.png
```

## Direct HuggingFace Model Download Links

### Image Generation & Editing Models

| Model | RAD Alias | Direct HuggingFace Link | Recommended Command |
| --- | --- | --- | --- |
| **Z-Image-Turbo (6B S3-DiT, 8-step)** | `z-image-turbo` | [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | `rad serve z-image-turbo` |
| **Z-Image-Turbo GGUF (`Q4_K_M` / `Q8_0`)** | `z-image-turbo-gguf` | [unsloth/Z-Image-Turbo-GGUF](https://huggingface.co/unsloth/Z-Image-Turbo-GGUF) | `rad pull z-image-turbo-gguf` |
| **Qwen-Image-2.1-Turbo (7B, 8-step, RGBA VAE)** | `qwen-image-2.1-turbo` | [Qwen/Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) | `rad serve qwen-image-2.1-turbo` |
| **Qwen-Image-2.1 Base (7B, RGBA VAE)** | `qwen-image-2.1` | [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) | `rad serve qwen-image-2.1` |
| **FLUX.3 Image Klein (5.6B, 4K + Editing)** | `flux3-klein` | [black-forest-labs/flux-3-image-klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) | `rad serve flux3-klein` |
| **FLUX.3 Image Klein Base (5.6B)** | `flux3-klein-base` | [black-forest-labs/flux-3-image-klein-base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base) | `rad serve flux3-klein-base` |
| **FLUX.2 Klein 4B** | `flux2-klein` | [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | `rad serve flux2-klein` |
| **FLUX.2 Klein 9B** | `flux2-klein-9b` | [black-forest-labs/FLUX.2-klein-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) | `rad serve flux2-klein-9b` |
| **FLUX.2 Dev (32B)** | `flux2-dev` | [black-forest-labs/FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) | `rad serve flux2-dev` |
| **Krea-2-Turbo (8-step GQA DiT)** | `krea-2-turbo` | [krea/Krea-2-Turbo](https://huggingface.co/krea/Krea-2-Turbo) | `rad imagine krea-2-turbo "..." -o out.png` |
| **MiniMax-H3-Image (6-step PDD DiT)** | `minimax-h3-image` | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | `rad imagine minimax-h3-image "..." -o out.png` |
| **MOSS-Image-SFT (42L SiTU DiT)** | `moss-image` | [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | `rad imagine moss-image "..." -o out.png` |
| **SenseNova-U1.6-8B-MoT (VAE-Free Pixel MoT)** | `sensenova-u1.6` | [sensenova/SenseNova-U1.6-8B-MoT](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT) | `rad imagine sensenova-u1.6 "..." -o out.png` |
| **Wan2.2-TI2V-5B (T2V / I2V Video)** | `wan2.2-ti2v-5b` | [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | `rad video wan2.2-ti2v-5b "..." --image start.png -o out.mp4` |
| **LTX-2.5 (Audio+Video DiT)** | `ltx-2.5` | [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) | `rad video ltx-2.5 "..." --steps 8 -o out.mp4` |

### LLM, VLM & Speculative Drafter Models

| Model | RAD Alias | Direct HuggingFace Link | Recommended Command |
| --- | --- | --- | --- |
| **Inkling-2-Mini 26B MoE (`UD-Q4_K_XL-v2` + `mmproj`)** | `inkling-2-mini` | [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | `rad serve inkling-2-mini` |
| **Inkling-2-Mini DFlash 2 Drafter** | *(auto-pulled with `inkling-2-mini`)* | [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) | `rad pull incoai/Inkling-2-Mini-DFlash2` |
| **DeepSeek-V4.1-Flash-1017 EXL3 (`2.9 bpw`)** | *(EXL3 `rad-dsv41`)* | [LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw) | `hf download LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw` |
| **Qwen4-35B-A3B (`qwen4_moe`, GGUF & MLX `oQ4e-mtp`)** | `qwen4-35b-a3b` / `qwen4-35b-a3b-oq4e-mtp` | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) & [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) | `rad serve qwen4-35b-a3b --ctx 1048576 --kv-cache tq3` |
| **Qwen4-35B-A3B TensorFold `TFQ` (`2.00bpw` / `3.00bpw`)** | `qwen4-35b-a3b-tfq-micro` / `qwen4-35b-a3b-tfq-balanced` | [TensorFold/Qwen4-35B-A3B-TFQ-Micro-2.00bpw](https://huggingface.co/TensorFold/Qwen4-35B-A3B-TFQ-Micro-2.00bpw) | `rad serve qwen4-35b-a3b-tfq-micro --suffix --kv-cache tq3` |
| **Qwen3.8-Flash-Next (125B-A6B, `qwen4exp` GGUF)** | `qwen3.8-flash-next` | [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | `rad serve qwen3.8-flash-next` |
| **Qwen3.8-27B + UBTree / Native MTP** | `qwen3.8-27b` | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) + [inclusionAI/Qwen3.8-27B-UBTree](https://huggingface.co/inclusionAI/Qwen3.8-27B-UBTree) | `rad serve qwen3.8-27b` |
| **Qwen3.6-35B-A3B (256x8 MoE + DFlash/MTP)** | `qwen3.6-35b-a3b` | [unsloth/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) + [z-lab/Qwen3.6-35B-A3B-DFlash](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash) | `rad serve qwen3.6-35b-a3b` |
| **Baidu ERNIE-5.5-Flash-Preview** | `ernie-5.5-flash` | [baidu/ERNIE-5.5-Flash-Preview](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview) | `rad serve ernie-5.5-flash --engine transformers --trust-remote-code` |
| **FLUX.3 Klein 9B Prompt Upsampler (Qwen3.5-9B VLM)** | `flux3-klein-pup` | [black-forest-labs/flux-3-image-klein-pup](https://huggingface.co/black-forest-labs/flux-3-image-klein-pup) | `rad pull flux3-klein-pup` |
| **GLM-5.3-Flash (320B-A18B EXL3-4bpw TensorFold)** | `glm-5.3-flash` | [Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold) + [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) | `rad pull glm-5.3-flash` |
| **LiquidAI LFM3-1.7B Tri-Hybrid (`QAD-Q4_0`)** | `lfm3-1.7b` | [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) | `rad serve lfm3-1.7b` |
| **PrismML Ternary-Bonsai-1.7B (`PQ2_0`, 442 MB)** | `bonsai-1.7b` | [prism-ml/Ternary-Bonsai-1.7B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-1.7B-gguf) | `rad serve bonsai-1.7b` |
| **PrismML Ternary-Bonsai-2.5-27B (`PQ2_0` / `PTQ1_0`)** | `bonsai-2.5-27b` | [prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) | `rad serve bonsai-2.5-27b` |

### Video Generation Models

| Model | RAD Alias | Direct HuggingFace Link | Recommended Command |
| --- | --- | --- | --- |
| **MiniMax H3 Turbo (3D DiT + 3D VAE)** | `minimax-h3-turbo` | [udero/minimax-h3-turbo-gguf](https://huggingface.co/udero/minimax-h3-turbo-gguf) | `rad video minimax-h3-turbo "Drone flight over Alps" -o out.mp4` |

### Audio Generation Models (TTS, Voice Cloning, Music & SFX)

| Model | RAD Alias | Direct HuggingFace Link | Recommended Command |
| --- | --- | --- | --- |
| **OpenBMB VoxCPM2 (2B 48 kHz LocDiT + AudioVAE)** | `voxcpm2` | [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | `rad speak voxcpm2 "Hello from RAD." -o out.wav` |
| **Qwen3-TTS-12Hz-1.7B-CustomVoice (24 kHz 16-RVQ)** | `qwen3-tts` | [Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) | `rad speak qwen3-tts "Hello from RAD." --voice vivian -o out.wav` |
| **Qwen3-TTS-12Hz-1.7B-Base (Zero-Shot Cloning)** | `qwen3-tts-base` | [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | `rad speak qwen3-tts-base "Hello." --ref-audio ref.wav -o out.wav` |
| **Qwen3-TTS-12Hz-1.7B-VoiceDesign** | `qwen3-tts-voicedesign` | [Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) | `rad speak qwen3-tts-voicedesign "Hello." --instructions "Warm narrator" -o out.wav` |
| **Fish Audio Drama-3 (4B Dual-AR 44.1 kHz DAC)** | `fish-drama-3` | [fishaudio/drama-3](https://huggingface.co/fishaudio/drama-3) | `rad speak fish-drama-3 "Welcome to the show." -o out.wav` |
| **Ekam Libra-TTS (307M SVD 24 kHz 16-RVQ)** | `libra-tts` | [Ekam/Libra-TTS](https://huggingface.co/Ekam/Libra-TTS) | `rad speak libra-tts "Welcome to RAD." --voice nina -o out.wav` |
| **Hexgrad Kokoro-82M (24 kHz iSTFTNet, 54 voices)** | `kokoro-82m` | [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | `rad speak kokoro-82m "Fast local speech." --voice af_heart -o out.wav` |
| **k2-fsa OmniVoice (600+ langs NAR Diffusion)** | `omnivoice` | [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | `rad speak omnivoice "Multilingual TTS." -o out.wav` |
| **ResembleAI Chatterbox (0.5B S3Gen Flow TTS)** | `chatterbox` | [ResembleAI/chatterbox](https://huggingface.co/ResembleAI/chatterbox) | `rad speak chatterbox "Expressive speech." -o out.wav` |
| **Microsoft VibeVoice-1.5B (7.5 Hz Podcast TTS)** | `vibevoice-1.5b` | [microsoft/VibeVoice-1.5B](https://huggingface.co/microsoft/VibeVoice-1.5B) | `rad speak vibevoice-1.5b "Welcome to the podcast." -o out.wav` |
| **M-A-P YuE2-3B (44.1 kHz Stereo Full-Song)** | `yue2-3b` | [m-a-p/YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B) | `rad music yue2-3b "Indie rock ballad" --lyrics "[verse]..." -o song.wav` |
| **MiniMax-Music3 (44.1 kHz Stereo Vocal & Inst.)** | `minimax-music3` | [MiniMaxAI/MiniMax-Music3](https://huggingface.co/MiniMaxAI/MiniMax-Music3) | `rad music minimax-music3 "Upbeat synthwave" --duration 30 -o song.wav` |
| **Stable Audio 3 Medium (8-step Ping-Pong MMDiT)** | `stable-audio-3-medium` | [stabilityai/stable-audio-3-medium](https://huggingface.co/stabilityai/stable-audio-3-medium) | `rad music stable-audio-3-medium "Cinematic ambient pads" --duration 15 -o sfx.wav` |
| **Google Magenta Realtime 2 (48 kHz + MIDI)** | `magenta-realtime-2` | [google/magenta-realtime-2](https://huggingface.co/google/magenta-realtime-2) | `rad music magenta-realtime-2 "Acid house bassline" --bpm 124 -o live.wav` |
| **ACE-Step v1.5 Turbo (8-step Hybrid LM + DiT)** | `ace-step-1.5` | [ACE-Step/acestep-v15-turbo](https://huggingface.co/ACE-Step/acestep-v15-turbo) | `rad music ace-step-1.5 "Lo-fi jazz piano" --duration 20 -o lofi.wav` |
| **HeartMuLa-oss-3B (48 kHz 8-RVQ HeartCodec)** | `heartmula-3b` | [HeartMuLa/HeartMuLa-oss-3B](https://huggingface.co/HeartMuLa/HeartMuLa-oss-3B) | `rad music heartmula-3b "Acoustic folk" --lyrics "[chorus]..." -o folk.wav` |
| **ASLP-lab DiffRhythm2 (1.2B NAR 44.1 kHz)** | `diffrhythm2` | [ASLP-lab/DiffRhythm2](https://huggingface.co/ASLP-lab/DiffRhythm2) | `rad music diffrhythm2 "Dream pop chorus" --duration 30 -o pop.wav` |

## Fastest Speculative & Runtime Setup by Model & Hardware

Every supported model automatically selects or supports a dedicated lossless speculative decoding method with exact target parity:

| Model Family | Recommended Speculative Method | Recommended Flags / Notes | Apple M5 Max (`Metal 4.1 NAX`) | Apple M4 Pro (`Apple9 + ANE`) | AMD R9700 (`ROCm RDNA 4`) | NVIDIA DGX Spark (`CUDA sm_121`) |
| --- | --- | --- | --- | --- | --- | --- |
| **Inkling-2-Mini** | **DFlash 2 + Suffix Hybrid (`K=8` / `K=128`)** | `--dflash2 <DIR>` (auto-detected) | Pure NAX (`302` pk / `1,490` Hybrid / `3,608` `B=16`) | Apple9 + ANE (`412` `B=16` Hybrid) | RDNA 4 WMMA (`302` pure / `1,225` Hybrid / `4,274` `B=16`) | Blackwell TC + Graph |
| **Qwen4-35B-A3B (`UD-Q4_K_M` & `oQ4e-mtp`)** | **Native HC-MTP + Adaptive `FR-Spec` + Suffix Hybrid + 1M Context (`--kv-cache tq3`)** | Auto-loads embedded GGUF/MLX MTP + adaptive lossless `FR-Spec` (`65K` draft vocab) + parallel PLE + Chunk32 GDN + `Q6_0` LM head + 4-slot CPU prefix cache + Qwen4 XML tool calling | **`186.8`** Code / **`166.1`** Prose / **`201.2-217.3`** Rewrite / **`347.5`** `B=4` / **`547.7-551.9`** `B=8` / **`4,444`** `pp2048` | Apple9 + ANE | **`202.1`** Code / **`213.1`** Math / **`217.4`** Rewrite / **`139.0`** AR / **`341.1`** `B=4` / **`473.3`** `B=8` / **`6,097`** `pp2048` | Blackwell TC + HC-MTP |
| **Qwen3.8-27B** | **UBTree + Suffix Hybrid** (best pure gen) or **Native MTP + Suffix** (lowest VRAM) | `--ubtree <DIR> --ubtree-nodes 16` or `--mtp <PATH>` | **`155.7`** UBTree 2K / **`224.3`** MTP Rewrite | **`23.3`** Sampled / **`37.9`** MTP Rewrite | **`84.0`** Code / **`239.5`** MTP Rewrite | **`63.9`** UBTree / **`121.0`** MTP Rewrite |
| **Qwen3.6-35B-A3B** | **Native GPU MoE MTP + Suffix Hybrid** | `--mtp <PATH>` (default `K=4` / `K=6` rewrite) | **`224.4`** Sampled / **`575.9`** Rewrite | **`83.0`** Sampled / **`117.2`** Rewrite | **`258.5`** Code / **`516.8`** Rewrite | **`154.4`** Code (`1.87x`) |
| **DeepSeek-V4.1-Flash-1017** | **Multi-Block DSpark MTP + Suffix Hybrid** | 2-node EXL3 `TP=2` over RoCE v2 RDMA | - | - | - | **`83.7`** `B=1` / **`123.5`** `B=8` / **`269.5`** peak |
| **Ternary-Bonsai-2.5-27B (`PQ2_0` / `PTQ1_0`)** | **Zero-Weight `SuffixSpec`** (automatic) | On by default (`RAD_SUFFIX_SPEC=0` to disable) | **`212.3`** Rewrite (`3.49x`) / `65.4` Code | Apple9 `Q2_0_SOA` + `SuffixSpec` | ROCm WMMA + `SuffixSpec` | CUDA TC + `SuffixSpec` |
| **LiquidAI LFM3-1.7B (`ShortConv`)** | **Zero-Weight `SuffixSpec`** (automatic) | On by default (`ShortConv` state save/replay) | **`1,220.5`** Rewrite (`3.98x`) / `22.7K` `pp2048` | Apple9 + ANE (`156` AR / `2.6K` PP) | ROCm WMMA + `SuffixSpec` | CUDA + `SuffixSpec` |
| **FLUX.3 / Z-Image / Qwen-Image-2.1** | **W8A8 INT8 + Sage2 / FA2 v2 + Fused SwiGLU-I8** | Pure NAX on M5 Max; MPS+ANE on Apple9; `--q8` on R9700/Spark | **`0.53s`/`2.06s`** F3 \| **`1.22s`/`5.60s`** Z \| **`1.53s`/`7.49s`** Q2.1 | **`15.85s`/`76.13s`** Z \| **`20.01s`/`93.61s`** Q2.1 | **`0.43s`/`1.88s`** F3 \| **`0.93s`/`4.30s`** Z \| **`1.09s`/`5.09s`** Q2.1 | **`0.85s`/`3.68s`** F3 \| **`1.93s`/`8.92s`** Z \| **`2.30s`/`10.25s`** Q2.1 |
