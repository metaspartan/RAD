# RAD Benchmarks

## Apple M5 Max (40-Core, Metal 4 NAX)

### Inkling-2-Mini (`UD-Q4_K_M` + DFlash 2, 4-Engine Comparison)

Measured on an idle Apple M5 Max (128 GB), `max_tokens=256`, `temperature=0.0`, live SSE streaming. RAD and Splash 1.7.3 use the exact same `Inkling-2-Mini-UD-Q4_K_M.gguf` and `incoai/Inkling-2-Mini-DFlash2` weights.

| Prompt | RAD (Metal 4 NAX) | Splash 1.7.3 | oMLX 0.8.2 (`oQ4e-mtp`) | `mlx-serve` (`NVFP4`) |
| --- | ---: | ---: | ---: | ---: |
| **5-Prompt Avg Decode** | **`196.6 tok/s`** | `182.6 tok/s` | `67.4 tok/s` | `36.8 tok/s` |
| Math (direct) | **`231.8 tok/s`** | `198.5 tok/s` | `69.3 tok/s` | `37.4 tok/s` |
| Math (think) | `223.5 tok/s` | **`230.7 tok/s`** | `71.6 tok/s` | `37.4 tok/s` |
| Code (think) | **`169.1 tok/s`** | `160.8 tok/s` | `55.6 tok/s` | `37.6 tok/s` |
| Code (direct) | **`220.5 tok/s`** | `162.6 tok/s` | `66.4 tok/s` | `37.6 tok/s` |
| Long 3K (think, 3.2K ctx) | `137.9 tok/s` | **`160.5 tok/s`** | `74.2 tok/s` | `34.1 tok/s` |
| **Short Prompt Cold TTFT** | **`76.4 ms`** | `83.2 ms` | `282.4 ms` | `293.0 ms` |
| **Long 3K Cold TTFT** | **`938.2 ms`** | `970.8 ms` | `1,888.2 ms` | `2,479.5 ms` |
| **Warm Prompt-Cache TTFT** | **`7.3 ms`** | `65.1 ms` | `235.0 ms` | `603.8 ms` |

### Inkling-2-Mini (`UD-Q4_K_XL-v2` + DFlash 2, RAD vs Splash 1.7.3)

| Metric | RAD (Metal 4 NAX) | Splash 1.7.3 | Delta |
| --- | ---: | ---: | ---: |
| **5-Prompt Avg Decode** | **`194.6 tok/s`** | `150.4 tok/s` | **`+29.4%`** |
| Math (direct) | **`211.4 tok/s`** | `181.8 tok/s` | `+16.3%` |
| Math (think) | **`223.6 tok/s`** | `163.7 tok/s` | `+36.6%` |
| Code (think) | **`171.4 tok/s`** | `140.5 tok/s` | `+22.0%` |
| Code (direct) | **`221.0 tok/s`** | `111.1 tok/s` | `+98.9%` |
| Long 3K (think) | `145.6 tok/s` | `155.0 tok/s` | `-6.1%` |
| **Short Cold TTFT** | **`76.2 ms`** | `86.8 ms` | **`-12.2%`** |
| **Long 3K Cold TTFT** | **`940.2 ms`** | `1,053.6 ms` | **`-113.4 ms (-10.8%)`** |
| **Warm Checkpoint TTFT** | **`8.0 ms`** | `66.2 ms` | **`8.3x faster`** |

### FLUX.3 Klein Image Generation (M5 Max, `Q4_K_M`, End-to-End)

End-to-end wall time including text encoder, DiT denoising (W8A8 INT8 NAX GEMM + `32x128` SageAttention), and tiled VAE decoding:

| Resolution | Steps | RAD (FP16 NAX Baseline) | RAD (W8A8 INT8 NAX + SageAttn) | Denoise | VAE Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| `512x512` | 4 | `1.58 s` | **`1.33 s`** | `0.90 s` | `0.37 s` |
| `512x512` | 16 | `3.91 s` | **`2.99 s`** | `2.71 s` | `0.23 s` |
| `1024x1024` | 4 | `4.80 s` | **`3.62 s`** | `2.62 s` | `0.94 s` |
| `1024x1024` | 16 | `16.74 s` | **`11.80 s`** | `10.78 s` | `0.96 s` |
| `2048x2048` (`2K`) | 4 | `38.63 s` | **`27.68 s`** | `18.66 s` | `8.93 s` |
| `3840x2160` (`4K`) | 4 | `109.40 s` | **`77.86 s`** | `62.85 s` | `14.88 s` |

---

## AMD Radeon AI PRO R9700 (`gfx1201`, ROCm)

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
