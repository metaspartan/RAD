# FLUX.3 Klein 5.6B Image Generation

RAD includes a native, zero-Python **FLUX.3 Klein 5.6B** image generation pipeline (`crates/rad-image`) with support for resolutions up to **4K (`3840x2160` / `4096x4096`)** across Apple Silicon Metal 4 NAX, AMD ROCm/HIP, and NVIDIA CUDA.

## Architecture & Optimizations

- **W8A8 INT8 NAX GEMM (M5 Max, up to `113.5 TOPS` measured):** On Apple10 Metal 4 NAX, DiT projections cache per-row `int8_t` weights (`g_q4_to_i8_cache`, up to 10 GB) after first dequantization (`mtl_nax_q4_0_tp_dequant_i8`), fuse LayerNorm + AdaLN modulation + per-row INT8 quantization into a single register-cached pass (`mtl_rad_flux_adaln_mod_to_i8`, skipping intermediate `f32` writes and `mtl_nax_f32_to_i8_row`), dispatch `128x128x128` 8-simdgroup INT8 NAX (`mtl_nax_gemm_i8_128x128_8sg_k128`, `102.9 TOPS` on `ff_out`, `QKV`, `O`), stage wide `ff_in` outputs through threadgroup memory with `K=128` NAX and coalesced `uint4` (`half8`) stores (`mtl_nax_gemm_i8_128x64_f16`, **`113.5 TOPS`**) into 1-pass register-cached `half4` SwiGLU -> `int8` (`mtl_rad_flux_swiglu_f16_to_i8`), and eliminate inter-step GPU sync bubbles plus CPU RoPE/TE overhead via a 16-entry LRU prompt embedding cache and GPU 4D RoPE table cache. Set `RAD_FLUX_FP16=1` to force pure FP16 NAX (`64.5 TFLOPS`).
- **`32x128` SageAttention2 (`INT8 QK^T` + `INT8 PV`):** `mtl_rad_flux_qk_norm_rope_to_sage2` fuses QK-RMSNorm + 2D RoPE + per-token INT8 quantization in registers (eliminating 4 `float32` DRAM passes per block), 2-stage 32-lane coalesced `mtl_rad_flux_v_col_scale_p1/p2` + `mtl_rad_flux_v_to_sage2` apply per-channel `V` INT8 scaling, and fast-path branch-free `klim == 128` `mtl_nax_flux_bidir_attn_sage2` executes both `QK^T` and `PV` on INT8 NAX with precomputed accumulator row maps (set `RAD_FLUX_SAGE2=0` for SageAttention1 FP16 `PV`).
- **Fused CHW W8A8 INT8 NAX + Apple Neural Engine (ANE) VAE Decoder:** On Metal 4 NAX, GroupNorm + SiLU fuses per-pixel `amax` reduction (`mtl_rad_vae_gn_apply_amax`, eliminating `mtl_rad_vae_pix_amax` before every conv), 4-row halo-reusing `char4` `mtl_rad_vae_im2col_i8_3x3` feeds single-pass fused `K=128` `mtl_nax_gemm_i8_128x128_8sg_k128_vae_chw` (for `cout >= 128`) and `mtl_nax_gemm_i8_128x64_vae_chw`, and 512-channel mid-block self-attention computes `QK^T` + softmax once across all 4 channel chunks (`mtl_nax_vae_mid_attn_f16_512`, `1.86x` faster), with lossless FP16 NAX for the final RGB `cout < 32` projection (set `RAD_VAE_FP16=1` for all-FP16 NAX). On non-NAX Apple Silicon (M1/M2/M3/M4), `rad_ane_conv2d_f32` automatically offloads 3x3/1x1 convolutions directly to the Apple Neural Engine via CoreML (also testable on NAX via `RAD_VAE_ANE=1`).
- **AMD ROCm (`gfx1201`, RDNA 4 WMMA):** `kernels/rocm/rad_flux.hip` runs W8A8 INT8 `128x128` 8-warp RDNA 4 WMMA (`rocm_gemm_w8a8_wmma128_k` with 8 GB cached `W_i8`), head-major pre-cast FP16 `64x32` WMMA bidirectional FlashAttention (`rad_flux_bidir_attn_wmma_h16_k`), single-pass register-cached `float4` AdaLN, register-only `float4` QK-Norm+RoPE (`dh=128`), `im2col_f16` + RDNA 4 WMMA `64x64` VAE Conv2d (`15.5 TFLOPS`), WMMA VAE Mid-Attention, and 2-pass `float4` GroupNorm+SiLU (`512 4s = 0.782 s`, `1K 4s = 3.509 s`, `2K 4s = 24.65 s`, `4K UHD 4s = 73.72 s`, `1.44x` vs baseline).
- **NVIDIA CUDA (`sm_121`, Blackwell Tensor Cores + cuBLAS):** `kernels/cuda/rad_flux.cu` and `rad_ops_cuda.cu` run W8A8 INT8 `cublasGemmEx` (`CUDA_R_8I`, `CUBLAS_COMPUTE_32I`, 10 GB cached `W_i8`), pure-register PTX `mma.sync.aligned.m16n8k16` FlashAttention-2 (`rad_flux_bidir_attn_fa2_k`, `Q=64, K=32`, `17.5 KB` SMEM, head-major pre-cast `half` QKV, zero `sm_q`/`sm_s`/`sm_p`/`sm_o` spills), single-pass register-cached `float4` AdaLN, register-only `float4` QK-Norm+RoPE (`dh=128`), `cublasGemmEx` Tensor Core `im2col_f16` VAE Conv2d & VAE Mid-Attention, and 2-pass `float4` GroupNorm+SiLU (`512 4s = 1.055 s`, `512 16s = 3.351 s`, `1K 4s = 4.610 s`, `1K 16s = 14.842 s`, **`1.96x-2.40x`** vs baseline).
- **4K Tiled VAE Decoder:** For outputs above `1024px`, `crates/rad-image/src/vae.rs` switches to `72`-latent (`1152px`, `4` tiles at 2K, `8` tiles at 4K) overlapping tiles with smooth cosine-ramp feathering and fast lossless PNG encoding.

## Model Directory Layout

Place the FLUX.3 Klein weights in one directory:

```text
flux3-klein/
├── flux-3-image-klein-Q4_K_M.gguf   (or transformer safetensors / Q8_0 GGUF)
├── vae/                             (diffusion_pytorch_model.safetensors + config.json)
└── text_encoder/                    (Qwen3 / text encoder safetensors + tokenizer.json)
```

## Serving

Image-only server:

```bash
./target/release/rad serve --image-model /path/to/flux3-klein --port 6733
```

Combined LLM + Image server:

```bash
./target/release/rad serve \
  -m /path/to/Inkling-2-Mini-UD-Q4_K_XL-v2.gguf \
  --image-model /path/to/flux3-klein \
  --port 6733
```

## API Examples

### OpenAI Style (`/v1/images/generations`)

```bash
curl -s http://127.0.0.1:6733/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "flux-3-klein",
    "prompt": "A dramatic alpine mountain lake at sunrise, ultra sharp photography",
    "size": "1024x1024",
    "steps": 4,
    "seed": 42,
    "response_format": "b64_json"
  }'
```

Size presets supported: `512x512`, `1024x1024`, `2k` (`2048x2048`), `4k` (`3840x2160`), `4096x4096`, or any `<W>x<H>` multiple of 16 up to `4096x4096`.

### fal.ai Style (`/fal/flux-3-klein`)

```bash
curl -s http://127.0.0.1:6733/fal/flux-3-klein \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Cyberpunk rainy alley in Tokyo at night, 35mm film",
    "image_size": "4k",
    "num_inference_steps": 4,
    "seed": 42
  }'
```

### ComfyUI Style (`/prompt` -> `/history/{id}` -> `/view`)

```bash
curl -s http://127.0.0.1:6733/prompt \
  -H "Content-Type: application/json" \
  -d '{"prompt": {"positive": "Minimalist studio product shot of a mechanical watch", "width": 1024, "height": 1024, "steps": 4, "seed": 42}}'
```
