# RAD Benchmarks

## Apple M5 Max (40-Core, Metal 4 NAX)

### Inkling-2-Mini (`UD-Q4_K_M` + DFlash 2, 4-Engine Comparison)

![Apple M5 Max Inkling-2-Mini 4-Engine Comparison](../assets/rad_m5max_llm.svg)

Measured on an idle Apple M5 Max (128 GB), `max_tokens=256`, `temperature=0.0`, live SSE streaming. RAD and Splash 1.7.3 use the exact same `Inkling-2-Mini-UD-Q4_K_M.gguf` and `incoai/Inkling-2-Mini-DFlash2` weights.

| Prompt | RAD (Metal 4 NAX) | Splash 1.7.3 | oMLX 0.8.2 (`oQ4e-mtp`) | `mlx-serve` (`NVFP4`) |
| --- | ---: | ---: | ---: | ---: |
| **5-Prompt Avg Decode** | **`214.9 tok/s`** | `183.5 tok/s` | `67.4 tok/s` | `36.8 tok/s` |
| Math (direct) | **`276.1 tok/s`** *(direct SWA + pipelined NAX, `23.1 ms/r`)* | `200.0 tok/s` | `69.3 tok/s` | `37.4 tok/s` |
| Math (think) | **`243.1 tok/s`** | `242.4 tok/s` | `71.6 tok/s` | `37.4 tok/s` |
| Code (think) | **`203.5 tok/s`** | `154.5 tok/s` | `55.6 tok/s` | `37.6 tok/s` |
| Code (direct) | **`239.3 tok/s`** | `158.6 tok/s` | `66.4 tok/s` | `37.6 tok/s` |
| Long 3K (think, 3.2K ctx) | **`158.9 tok/s`** | `157.8 tok/s` | `74.2 tok/s` | `34.1 tok/s` |
| **Short Prompt Cold TTFT** | **`76.0 ms`** | `82.9 ms` | `282.4 ms` | `293.0 ms` |
| **Long 3K Cold TTFT** | **`956.9 ms`** | `957.6 ms` | `1,888.2 ms` | `2,479.5 ms` |
| **Warm Prompt-Cache TTFT** | **`7.0 ms`** | `65.1 ms` | `235.0 ms` | `603.8 ms` |

### Inkling-2-Mini (`UD-Q4_K_XL-v2` + DFlash 2, RAD vs Splash 1.7.3)

| Metric | RAD (Metal 4 NAX) | Splash 1.7.3 | Delta |
| --- | ---: | ---: | ---: |
| **5-Prompt Avg Decode** | **`217.0 tok/s`** | `150.4 tok/s` | **`+44.3%`** |
| Math (direct) | **`265.7 tok/s`** *(`22.9 ms/r`)* | `181.8 tok/s` | **`+46.1%`** |
| Math (think) | **`243.5 tok/s`** | `163.7 tok/s` | `+48.7%` |
| Code (think) | **`204.0 tok/s`** | `140.5 tok/s` | `+45.2%` |
| Code (direct) | **`234.7 tok/s`** | `111.1 tok/s` | `+111.3%` |
| Long 3K (think) | **`160.6 tok/s`** | `155.0 tok/s` | **`+3.6%`** |
| **Short Cold TTFT** | **`76.0 ms`** | `86.8 ms` | **`-12.4%`** |
| **Long 3K Cold TTFT** | **`952.6 ms`** *(w/ `RAD_PREFILL_I8=1`, `958.6 ms` FP16)* | `1,053.6 ms` | **`-101.0 ms (-9.6%)`** |
| **Warm Checkpoint TTFT** | **`7.7 ms`** | `66.2 ms` | **`8.6x faster`** |

### Inkling-2-Mini Vision (`UD-Q4_K_XL-v2` + `mmproj-F16.gguf`, RAD vs Splash 1.7.3)

![Apple Silicon Vision and M4 Pro Apple9 + ANE](../assets/rad_m5max_vision.svg)

Head-to-head multimodal benchmark on the same M5 Max, same `Inkling-2-Mini-UD-Q4_K_XL-v2.gguf`, same `mmproj-F16.gguf`, and same 512x512 RGB photo (RAD uses `mtl_nax_vit_attn_f16_32x64` + `128x64` NAX ViT GEMM + single-pass `prefill_mixed_chunk_seq` + content-hash LRU embedding cache + KV prefix reuse):

| Metric | RAD (Metal 4 NAX Vision) | Splash 1.7.3 | Speedup |
| --- | ---: | ---: | ---: |
| **Cold Turn 1 TTFT (ViT + Prefill)** | **`168.3 ms`** (`25.1 ms` ViT, `20.9 ms/r`) | `331.3 ms` | **`1.97x faster`** (`-49.2%`) |
| **Multi-Turn Turn 2 TTFT (KV + Embed Cache)** | **`60.6 ms`** (`0.0 ms` ViT) | `127.5 ms` | **`2.10x faster`** (`-52.5%`) |
| **Multi-Turn Turn 2 Decode** | **`165.3 tok/s`** (`21.6 ms/r`) | `142.9 tok/s` | **`+15.7%`** |

### FLUX.3 Klein Image Generation (M5 Max, 4-bit, RAD vs `mflux 0.24.0`)

![Apple M5 Max FLUX.3 Klein 9B Image Generation Comparison](../assets/rad_m5max_flux3.svg)

Warm end-to-end wall time including Qwen3 text encoding, DiT denoising (`128x128` 8-SG `96.7 TOPS` & `128x64` W8A8 INT8 NAX + cached `Q4->I8` weights + FP16 `ff_in` SwiGLU -> INT8 + fused QK-RoPE-INT8 + fast-path `32x128` SageAttention2), and single-pass fused CHW W8A8 INT8 tiled VAE decoding vs `mflux 0.24.0` (`MLX 0.32.5`, `quantize=4`):

| Resolution | Steps | RAD (NAX INT8 + SageAttn2 + Fused CHW VAE) | `mflux 0.24.0` (`MLX 0.32.5`) | RAD FP16 Baseline | Speedup vs `mflux` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `512x512` | 4 | **`0.79 s`** | `1.01 s` | `1.58 s` | **`1.28x`** |
| `512x512` | 16 | **`2.42 s`** | `3.40 s` | `3.91 s` | **`1.40x`** |
| `1024x1024` | 4 | **`2.90 s`** | `4.68 s` | `4.80 s` | **`1.61x`** |
| `1024x1024` | 16 | **`9.85 s`** | `16.46 s` | `16.74 s` | **`1.67x`** |
| `2048x2048` (`2K`) | 4 | **`17.90 s`** | `31.86 s` | `38.63 s` | **`1.78x`** |
| `3840x2160` (`4K`) | 4 | **`52.06 s`** | `89.28 s` | `109.40 s` | **`1.72x`** |

### Apple M4 Pro (20-Core Apple9 Non-NAX + ANE), General LLMs & Native Low-Bit Kernels

| Platform | Workload | Measured | Notes |
| --- | --- | ---: | --- |
| **Apple M5 Max (Metal 4 NAX)** | Qwen3-0.6B MLX 4-bit (`StandardLlm`, NAX FlashAttention + fused F16 SwiGLU) | **`230 tok/s`** (`0.27 s` e2e HTTP) | `mtl_nax_llm_gqa_prefill` + `mtl_rad_llm_act_mul_f16` |
| **Apple M5 Max (Metal 4 NAX)** | Native Bonsai / Ternary GPU GEMV (`4096x4096, b=1`, `Q2_0` 2.25 bpw / `Q1_0` 1.125 bpw) | **`231.4 GB/s`** (`20.4 us`) | Bit-exact (`rel_err = 6.2e-7`) across Metal, ROCm, CUDA |
| **Apple M4 Pro (Apple9 + ANE)** | Inkling-2-Mini `UD-Q4_K_XL-v2` + DFlash2 (`Math` / `Code` / `1K TTFT`) | **`112.0`** / **`108.6 tok/s`** / **`2.68 s`** | `mtl_qkvrg_gemm_q4_b16_sg` + `mtl_moe_gu/dn_prefill_m32` + `mtl_attn_prefill_simd16` (`1.41x` faster prefill) |
| **Apple M4 Pro (Apple9 + ANE)** | Inkling-2-Mini Vision (`mmproj-F16.gguf`, Cold Turn 1 / Turn 2 KV) | **`1,007 ms`** / **`116.5 ms`** (`101.7 tok/s`) | `mtl_vit_attn_simd_f16` + fused CoreML ANE ViT MLP (`3.91 ms`, `4.39 TFLOPS`) |

---

## AMD Radeon AI PRO R9700 (`gfx1201`, ROCm 10.2)

### FLUX.3 Klein & General LLM RDNA 4 WMMA Kernels (`gfx1201`)

| Kernel (`kernels/rocm/rad_flux.hip` / `rad_wmma_gemm.hip`) | Shape | Latency | Effective Throughput |
| --- | --- | ---: | ---: |
| `rad_gemm_q4_0_wmma` (DiT Q4_0 Linear) | `3072 x 3072, B=1024` | **`0.24 ms`** | **`82.1 TFLOPS`** |
| `rad_flux_bidir_attn` (RDNA 4 FP16 WMMA FlashAttention) | `seq=1024, 24H, dh=128` | **`0.42 ms`** | **`30.9 TFLOPS`** (`1.9e-5` parity) |
| `rad_vae_conv2d` (Coalesced `im2col_f16` + RDNA 4 WMMA `64x64`) | `256 -> 256, 3x3, 64x64` | **`0.31 ms`** | **`15.5 TFLOPS`** |

### Single-User Decode & Prefill (RAD vs Stock `llama.cpp` & RTX PRO 6000 Blackwell)

![RAD vs Stock llama.cpp and RTX PRO 6000 Blackwell](../assets/rad_benchmark.svg)

Measured on the same AMD Radeon AI PRO R9700 (32 GB) and same `Inkling-2-Mini-UD-Q4_K_XL-v2.gguf`:

| Engine / Hardware | Decode (`tok/s`) | `pp2048` Prefill (`tok/s`) | Notes |
| --- | --- | --- | --- |
| Stock `llama.cpp` (R9700 + DSpark) | `70.5 tok/s` | `765.5 tok/s` | `-fa on -ctk q8_0 -ctv q8_0 --spec-type draft-dspark` |
| RAD (R9700, No-Spec `hipGraph`) | **`110.8 +/- 0.7 tok/s`** (`1.57x`) | **`4,435.3 +/- 3.0 tok/s`** (**`5.79x`**) | `tg128 @ d=2048 = 102.2 tok/s` |
| Unsloth RTX PRO 6000 Blackwell | `125.0 tok/s` *(claimed)* | - | 96 GB workstation GPU |
| RAD (R9700 + DSpark `K=6`) | **`148.2 tok/s`** (`2.10x`) | **`4,435.3 tok/s`** | `verify=23.7 ms`, `avg_emit=4.27` |
| RAD (R9700 + DFlash 2 `K=8`, Pure Gen) | **`302.2 tok/s`** (**`4.29x`**) | **`4,370.2 +/- 3.2 tok/s`** | `Math=271.4`, `2K Pure Gen=244.7`, `Prose=110.9` |
| RAD (Hybrid DFlash 2 + `K=128`, 2K-256K) | **`1,224.9 tok/s`** (**`17.37x`**) | **`4,228.1 tok/s`** | `>1,000 tok/s` across 2K-64K, `674.4 tok/s` @ 256K |

### Long-Context Scaling (`2K` to `256K`, Single 32 GB R9700)

![RAD Long-Context 2K to 256K Scaling on Single R9700](../assets/rad_longctx.svg)

| Context | Prompt Tokens | Prefill (`tok/s`) | Prefill Time | Decode (`tok/s`) | Avg Emit / Round |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2K | 1,984 | **4,156.1** | 0.48 s | **1,160.2** | 86.8 |
| 4K | 4,074 | **4,161.2** | 0.98 s | **1,224.9** | 104.0 |
| 8K | 8,064 | **3,977.5** | 1.84 s | **1,147.3** | 86.8 |
| 16K | 16,234 | **3,826.6** | 4.24 s | **1,088.7** | 86.8 |
| 32K | 32,764 | **3,621.3** | 9.05 s | **1,029.5** | 96.5 |
| 64K | 65,444 | **3,255.7** | 20.10 s | **1,009.2** | 104.0 |
| 128K | 130,994 | **2,717.2** | 48.21 s | **881.6** | 104.0 |
| 256K | 261,334 | **2,046.4** | 127.71 s | **674.4** | 96.5 |

### Multi-User Continuous Batching (Single R9700)

![RAD Multi-User Scaling on Single R9700](../assets/rad_multiuser.svg)

| Workload | Throughput / Latency | Notes |
| --- | --- | --- |
| Cold Load (`ctx=262144`, DFlash 2) | **1.80 s** | On-GPU `Q4_0_SOA` + `hipGraph` capture |
| Short Prompt TTFT (`24 tok`, `B=1`) | **32.7 ms** | 8-warp LDS WMMA |
| Prefix-Cached TTFT (`1,645 tok`, `1,639` cached) | **21.2 ms** | Prefix-cache hit + Split-KV FlashAttention |
| `B=4` Batched DFlash 2 / Hybrid `K=128` | **538.1** / **3,011.4 agg tok/s** | `134.5` / `752.8 tok/s/user` |
| `B=8` No-Spec / DFlash 2 / Hybrid `K=128` | **643.6** / **791.0** / **3,867.1 agg tok/s** | `80.4` / `98.9` / `483.4 tok/s/user` |
| `B=16` No-Spec / DFlash 2 / Hybrid `K=64` | **926.3** / **1,174.4** / **4,103.8 agg tok/s** | `57.9` / `73.4` / `256.5 tok/s/user` |
| `B=32` / `B=64` / `B=128` No-Spec | **1,277.8** / **1,162.2** / **1,856.0 agg tok/s** | Continuous batching + Paged KV |
| Live SSE (`B=1` edit / `B=8` concurrent `temp=0.2`) | **1,074.8** / **3,306.5 agg tok/s** | `100.00%` bit-exact parity at `temp=0.0` |

---

## 2x NVIDIA DGX Spark (`sm_121`, CUDA + ConnectX-7 RDMA)

Running **DeepSeek-V4.1-Flash-1017 EXL3** (40 layers, 384 experts, 2/3/4/5/6-bit EXL3 `mul1`, 4-stream FP32 mHC Sinkhorn-Knopp, CSA2 MQA, Engram FP8, 3-layer DSpark MTP):

| Component / Workload | Measured Performance | Notes |
| --- | --- | --- |
| EXL3 `mul1` Tensor Core GEMV (`M=1`, 4-bit) | **269.9 GB/s** (**98.9% peak**) | `mma.sync.aligned.m16n8k16`, `<2e-5` rel_err |
| EXL3 `mul1` Tensor Core Prefill (`M=16..64`) | **21.02 TFLOPS** | Fused WHT-128 + `mul1` MMA |
| ConnectX-7 RoCE v2 RDMA AllReduce | **7 us** (**134x** vs TCP) | Zero-copy `cudaHostAllocMapped` + `libibverbs` |
| TP=2 Long-Context Prefill (`2K` / `5.5K` / `12K`) | **640.4** / **609.7** / **507.0 tok/s** | **`132.5 ms`** cold TTFT (`2.0x` vs vLLM) |
| TP=2 Pure Gen (`DSpark MTP` + CUDA Graphs) | **63.3 tok/s** code (**86.6** peak) | `Math=55.0 tok/s`, `Prose=29.2 tok/s` |
| TP=2 Hybrid (`K=128` Edit / 6.4K Web / 37K Cybara) | **212.6-269.5 tok/s** | `116.1 tok/s` 4-turn web avg, `99.4 tok/s` @ 37K |
