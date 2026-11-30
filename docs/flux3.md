# FLUX.3 Klein Image Generation

RAD includes a native, zero-Python **FLUX.3 Klein** image generation pipeline (`crates/rad-image`) with support for resolutions up to **4K (`3840x2160` / `4096x4096`)** across Apple Silicon Metal 4 NAX, AMD ROCm/HIP, and NVIDIA CUDA.

## Architecture & Optimizations

- **W8A8 INT8 NAX GEMM (M5 Max, `101-116 TOPS`):** On Apple10 Metal 4 NAX, DiT projections dequantize `Q4_0_tp` weights on-the-fly to per-row `int8_t` (`mtl_nax_q4_0_tp_dequant_i8`) and cache per-token `int8_t` activations (`mtl_nax_f16_to_i8_row`) across shared Q/K/V projections, running `128x128x128` 8-simdgroup INT8 NAX matmuls (`mtl_nax_gemm_i8_128x128`). Set `RAD_FLUX_FP16=1` to force pure FP16 NAX (`64.5 TFLOPS`).
- **`32x128` SageAttention (`INT8 QK^T` + `FP16 PV`):** `mtl_rad_flux_qkv_to_sage` + `mtl_nax_flux_bidir_attn_sage` run bidirectional attention `QK^T` in INT8 NAX and `PV` in FP16 NAX with fused online softmax.
- **4K Tiled VAE Decoder:** For outputs above `1024px`, `crates/rad-image/src/vae.rs` automatically switches to overlapping latent tiles with smooth cosine-ramp feathering, keeping memory bounded while keeping tile seams below `8.2 / 255` at 4K (`3840x2160`).
- **Dynamic 2D RoPE & Strip-Tiled Im2Col:** DiT 2D rotary embeddings and VAE `im2col` FP16 NAX convolutions scale dynamically to any multiple of 16 up to `4096x4096`.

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
