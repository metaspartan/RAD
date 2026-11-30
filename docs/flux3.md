# FLUX.3 Klein Image Generation

RAD includes a native, zero-Python **FLUX.3 Klein** image generation pipeline (`crates/rad-image`) with support for resolutions up to **4K (`3840x2160` / `4096x4096`)** across Apple Silicon Metal 4 NAX, AMD ROCm/HIP, and NVIDIA CUDA.

## Architecture & Optimizations

- **W8A8 INT8 NAX GEMM (M5 Max, `116 TOPS`):** On Apple10 Metal 4 NAX, DiT projections (image and text streams down to `B >= 128`) dequantize `Q4_0_tp` weights on-the-fly to per-row `int8_t` (`mtl_nax_q4_0_tp_dequant_i8`), fuse `f32 -> int8` (`mtl_nax_f32_to_i8_row`) and 1-pass register-cached SwiGLU -> `int8` (`mtl_rad_flux_swiglu_to_i8`), and execute `128x64x64` 4-simdgroup INT8 NAX matmuls (`mtl_nax_gemm_i8_128x64`). Set `RAD_FLUX_FP16=1` to force pure FP16 NAX (`64.5 TFLOPS`).
- **`32x128` SageAttention (`INT8 QK^T` + `FP16 PV`):** `mtl_rad_flux_qkv_to_sage` + `mtl_nax_flux_bidir_attn_sage` run bidirectional attention `QK^T` in INT8 NAX and `PV` in FP16 NAX with fused online softmax.
- **W8A8 INT8 NAX + Apple Neural Engine (ANE) VAE Decoder:** On Metal 4 NAX, VAE 3x3 convolutions run coalesced shared-memory `im2col_i8_3x3` + `128x64x64` INT8 NAX GEMMs + coalesced `hwc_to_chw_bias_coal` inside a single async GPU command stream (set `RAD_VAE_FP16=1` for FP16 NAX). On non-NAX Apple Silicon (M1/M2/M3/M4), `rad_ane_conv2d_f32` automatically offloads 3x3/1x1 convolutions directly to the Apple Neural Engine via CoreML (also testable on NAX via `RAD_VAE_ANE=1`).
- **AMD ROCm (`gfx1201`, RDNA 4 WMMA):** `kernels/rocm/rad_flux.hip` runs RDNA 4 `16x16x16` FP16 WMMA bidirectional FlashAttention (`30.9 TFLOPS`, `1.9e-5` parity), `im2col_f16` + RDNA 4 WMMA `64x64` VAE Conv2d (`15.5 TFLOPS`), WMMA VAE Mid-Attention, 2-pass `float4` GroupNorm+SiLU, and `82.1 TFLOPS` RDNA 4 Q4_0 WMMA DiT GEMMs.
- **NVIDIA CUDA (`sm_121`, Blackwell Tensor Cores + cuBLAS):** `kernels/cuda/rad_flux.cu` and `rad_ops_cuda.cu` run `nvcuda::wmma` FP16 Tensor Core FlashAttention, `cublasGemmEx` Tensor Core `im2col_f16` VAE Conv2d & VAE Mid-Attention, cached FP16 `cublasGemmEx` DiT GEMMs (up to 8 GB cache with zero-VRAM staging fallback), and 2-pass `float4` GroupNorm+SiLU.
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
