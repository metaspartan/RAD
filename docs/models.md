# Supported Models, Architectures & Weight Formats

RAD natively supports dense, MoE, hybrid SSM/DeltaNet/ShortConv, vision-language (VLM), and diffusion image generation models across **Apple Silicon (Metal 4 NAX + Apple9 + ANE)**, **AMD ROCm/HIP (`gfx1201` RDNA 4 WMMA)**, and **NVIDIA CUDA (Blackwell Tensor Cores + cuBLAS)**.

## Model Families

| Family / Modality | Platforms | Key Capabilities |
| --- | --- | --- |
| **Inkling-2-Mini** | Metal 4 NAX + ANE, ROCm, CUDA | DFlash 2 tree speculation, DSpark, hybrid `K=128`, GPU/ANE Vision (`mmproj-F16.gguf`), 256K ctx |
| **DeepSeek-V4.1-Flash-1017** | 2x DGX Spark (`sm_121`, CUDA + RDMA) | EXL3 `mul1` Tensor Core MMA, 384-expert EP=2 MoE, Engram FP8, DSpark MTP, DSML tools |
| **FLUX.3 Klein 5.6B & FLUX.2 (`dev` 32B / `klein` 4B-9B)** | Metal 4 NAX + ANE, ROCm WMMA, CUDA Tensor Cores | Text-to-image + multi-image editing up to `4096x4096`, W8A8 INT8 NAX / WMMA / cuBLAS DiT, PTX FA2 / SageAttention2, Mistral-Small-3.2 & Qwen3 text encoders (with embedded GGUF BPE tokenizer + auto TE offload on 32 GB GPUs), OpenAI / fal.ai / ComfyUI APIs |
| **Z-Image-Turbo (`Tongyi-MAI/Z-Image-Turbo`, `lumina2` GGUF)** | Metal 4 NAX / Apple9, ROCm WMMA, CUDA Tensor Cores | 30-layer + 2-layer noise/context refiner single-stream S3-DiT (`3840` hidden, 30H, 3D axis-split RoPE, fused `w13` SwiGLU, Qwen3-4B TE, 16-ch AutoencoderKL), Group-256 L2-swizzled W8A8 WMMA (`31.88 dB` PSNR vs Diffusers BF16), Safetensors & GGUF (`unsloth/Z-Image-Turbo-GGUF`), OpenAI / `/fal-ai/z-image-turbo` / ComfyUI APIs |
| **Qwen-Image-2.1 & 2.1-Turbo (`Qwen/Qwen-Image-2.1*`, `qwen_image` GGUF)** | Metal 4 NAX / Apple9, ROCm WMMA, CUDA Tensor Cores | 32-layer unified DiT (`3072` hidden, 24H, `12288` fused SwiGLU, 3D MRoPE, persistent 32-layer text prefix KV cache, Qwen3-VL-8B TE with chat template & system prefix drop, 64-ch RGBA RMSNorm VAE), fully resident on 32 GB GPUs (`3.19x`-`6.75x` faster than Diffusers BF16), Safetensors & GGUF, OpenAI / `/fal-ai/qwen-image-2.1` / `/fal-ai/qwen-image-2.1-turbo` / ComfyUI APIs |
| **MiniMax H3 & H3 Turbo (Video)** | Metal 4 NAX, ROCm WMMA, CUDA Tensor Cores | 50-layer 3D DiT (`5376` hidden, 56H, 3D RoPE) + 36-layer ViT 3D VAE decoder (`rad-video`), 4/6/8-step Turbo & 28-step Base shifted flow matching, GGUF (`udero/minimax-h3-turbo-gguf`) & Safetensors, `rad video` CLI + `/v1/videos/generations` + `/fal-ai/minimax-h3` |
| **PrismML Ternary-Bonsai-2.5-27B** | Metal 4 NAX / Apple9, ROCm WMMA, CUDA Tensor Cores | `qwen35` Hybrid Gated DeltaNet (48 GDN + 16 GQA `dh=256` gated-query) + `prism.hadamard` (`block_size=1024`) FWHT; `PQ2_0`, `PTQ1_0`, `Q2_0` |
| **PrismML Ternary-Bonsai 1 / 2** | Metal 4 NAX / Apple9, ROCm, CUDA | Native 1-bit (`Q1_0`, `PQ1_0`) and 2-bit ternary (`Q2_0`, `PQ2_0`, `PTQ1_0`) kernels |
| **LiquidAI LFM3 / LFM2 / LFM2.5** | Metal 4 NAX + ANE, ROCm, CUDA | Tri-Hybrid `ShortConv` (`L=7`, zero KV) + SWA + Partial-RoPE Full Attention + head gating; LFM2-MoE |
| **Qwen3.5 / Qwen3.8 Next Flash / Qwen4** | Metal 4 NAX + ANE, ROCm, CUDA | `qwen4exp` (4-stream low-rank mHC + GDN + 512-expert MoE + gated shared expert + QSA + multi-shard GGUF), `qwen35` hybrid GDN, `qwen4_moe`, Qwen3, Qwen3-MoE, Qwen3-VL |
| **MiniMax M3.1 / M3 / M2.5** | Metal 4 NAX + ANE, ROCm, CUDA | `minimax_m3_vl` / `minimax_m3_1` (128-expert top-4 sigmoid MoE + shared expert + leading dense layers + Gemma RMSNorm offset + partial RoPE `rotary_dim=64` + `swigluoai`), MiniMax-M2 / M2.5 |
| **GLM-5.3-Flash / GLM-5 / GLM-4.5** | Metal 4 NAX + ANE, ROCm, CUDA | `glm5-next` (MLA + mHC + KDA + DSA), dense and MoE variants |
| **General Dense, MoE & Ternary LLMs** | Metal 4 NAX + ANE, ROCm, CUDA | Llama 3.x / Llama 4 (MoE + iRoPE), Gemma 2 / 3 / 4, BitNet (1.58-bit ternary), Mistral 3 / Mixtral, DeepSeek-V3 / R1 (MLA), Phi-4, gpt-oss, Olmo 2 / 3, Cohere |
| **Optional Multi-Device Cluster (`rad-cluster`)** | Metal + ROCm + CUDA (Cross-Vendor LAN / TB4 / TB5 / RDMA) | Strictly OFF by default (`--cluster` / `RAD_CLUSTER=1`); UDP multicast/broadcast zero-config auto-discovery, HAT-TP bandwidth-proportional asymmetric sharding, Adaptive Hybrid Crossover, and `3.76x` Q8-Delta / FP16 `TCP_NODELAY` AllReduce |

## Supported Weight Formats

### GGUF

- **1-Bit & Ternary:** `Q1_0`, `PQ1_0` (Bonsai 1-bit), `Q2_0`, `PQ2_0`, `PTQ1_0` (Bonsai 2 / 2.5 Ternary), `TQ1_0`, `TQ2_0` (BitNet 1.58-bit)
- **K-Quants & I-Quants:** `Q2_K`, `Q3_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q4_0`, `Q4_K_M`, `Q4_K_XL`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`
- **Floating-Point & Microscaling:** `MXFP4`, `NVFP4`, `FP8`, `BF16`, `F16`, `F32`

### Safetensors & EXL3

- **Safetensors:** `BF16`, `F16`, `F32`, block-scaled `FP8`, `MXFP4`, `NVFP4`, `MLX 2/3/4/5/6/8-bit`
- **EXL3:** 2/3/4/5/6-bit `mul1` Tensor Core MMA (`sm_121`)
