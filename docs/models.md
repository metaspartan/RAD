# Supported Models, Architectures & Weight Formats

RAD natively supports dense, MoE, hybrid SSM/DeltaNet/ShortConv, vision-language (VLM), and diffusion image generation models across **Apple Silicon (Metal 4 NAX + Apple9 + ANE)**, **AMD ROCm/HIP (`gfx1201` RDNA 4 WMMA)**, and **NVIDIA CUDA (Blackwell Tensor Cores + cuBLAS)**.

## Model Families

| Family / Modality | Platforms | Key Capabilities |
| --- | --- | --- |
| **Inkling-2-Mini** | Metal 4 NAX + ANE, ROCm, CUDA | DFlash 2 tree speculation, DSpark, hybrid `K=128`, GPU/ANE Vision (`mmproj-F16.gguf`), 256K ctx |
| **DeepSeek-V4.1-Flash-1017** | 2x DGX Spark (`sm_121`, CUDA + RDMA) | EXL3 `mul1` Tensor Core MMA, 384-expert EP=2 MoE, Engram FP8, DSpark MTP, DSML tools |
| **FLUX.3 Klein 5.6B (up to 4K)** | Metal 4 NAX + ANE, ROCm WMMA, CUDA Tensor Cores | W8A8 INT8 NAX / WMMA / cuBLAS DiT + tiled VAE up to `4096x4096`, OpenAI / fal.ai / ComfyUI APIs |
| **PrismML Ternary-Bonsai-2.5-27B** | Metal 4 NAX / Apple9, ROCm WMMA, CUDA Tensor Cores | `qwen35` Hybrid Gated DeltaNet (48 GDN + 16 GQA `dh=256` gated-query) + `prism.hadamard` (`block_size=1024`) FWHT; `PQ2_0`, `PTQ1_0`, `Q2_0` |
| **PrismML Ternary-Bonsai 1 / 2** | Metal 4 NAX / Apple9, ROCm, CUDA | Native 1-bit (`Q1_0`, `PQ1_0`) and 2-bit ternary (`Q2_0`, `PQ2_0`, `PTQ1_0`) kernels |
| **LiquidAI LFM3 / LFM2 / LFM2.5** | Metal 4 NAX + ANE, ROCm, CUDA | Tri-Hybrid `ShortConv` (`L=7`, zero KV) + SWA + Partial-RoPE Full Attention + head gating; LFM2-MoE |
| **Qwen3.5 / Qwen3.8 / Qwen4** | Metal 4 NAX + ANE, ROCm, CUDA | `qwen35` hybrid GDN, `qwen4_exp`, `qwen4_moe`, Qwen3, Qwen3-MoE, Qwen3-VL |
| **GLM-5.3-Flash / GLM-5 / GLM-4.5** | Metal 4 NAX + ANE, ROCm, CUDA | `glm5-next` (MLA + mHC + KDA + DSA), dense and MoE variants |
| **General Dense, MoE & Ternary LLMs** | Metal 4 NAX + ANE, ROCm, CUDA | Llama 3.x / Llama 4 (MoE + iRoPE), Gemma 2 / 3 / 4, BitNet (1.58-bit ternary), Mistral 3 / Mixtral, DeepSeek-V3 / R1 (MLA), Phi-4, gpt-oss, MiniMax-M2, Olmo 2 / 3, Cohere |

## Supported Weight Formats

### GGUF

- **1-Bit & Ternary:** `Q1_0`, `PQ1_0` (Bonsai 1-bit), `Q2_0`, `PQ2_0`, `PTQ1_0` (Bonsai 2 / 2.5 Ternary), `TQ1_0`, `TQ2_0` (BitNet 1.58-bit)
- **K-Quants & I-Quants:** `Q2_K`, `Q3_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q4_0`, `Q4_K_M`, `Q4_K_XL`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`
- **Floating-Point & Microscaling:** `MXFP4`, `NVFP4`, `FP8`, `BF16`, `F16`, `F32`

### Safetensors & EXL3

- **Safetensors:** `BF16`, `F16`, `F32`, block-scaled `FP8`, `MXFP4`, `NVFP4`, `MLX 2/3/4/5/6/8-bit`
- **EXL3:** 2/3/4/5/6-bit `mul1` Tensor Core MMA (`sm_121`)
