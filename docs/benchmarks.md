# RAD Benchmarks

![Inkling-2-Mini + DFlash 2: RAD vs. Other Engines Across Hardware](../assets/rad_hardware_overview.svg)

## NVIDIA DGX Spark (`sm_121a` Blackwell): `v0.63.0` SparkModelBench (`Qwen4-35B-A3B`)

Full zero-env-var 7-lane [SparkModelBench](https://enntity.github.io/sparkmodelbench/?model=Qwen4-35B-A3B) run ([PR #8](https://github.com/Enntity/sparkmodelbench/pull/8)) on a single **NVIDIA DGX Spark (`GB10`, 128 GB, TP=1)** using `rad serve --model qwen4-35b-a3b-nvfp4 --dflash2 qwen4-35b-a3b-dflash2 --ctx 262144`:

- **SparkIndex `87.3`** (**#2 overall** out of 25 entries, **#1 native zero-dependency engine** ahead of SparkQwen 0.9.0 `86.6`, Atlas PR #483 `83.7`, SGLang 0.5.24 `81.2`, Basalt `69.9`, TensorFold `63.2`, and llama.cpp `54.2`).
- **Key `v0.63.0` Blackwell CUDA optimizations**:
  1. **Native Blackwell `mxf4nvf4` Tensor Core MoE (`ldmatrix.x4`)** with `WMMA_THR=80` keeping single-stream `K=8` DFlash 2 verify on exact FP32-activation grouped kernels while `C2`/`C4`/`C8`/prefill execute on hardware FP4 Tensor Cores.
  2. **BF16 Hyper-Connection `streams` Fast Path**: Halves `hc.streams` DRAM bandwidth across prefill layers `1..38` with dedicated scratch buffers (`+200 tok/s` across all depths, zero NLL drift).
  3. **Register-Only 2-Block/SM Chunk-32 GDN State WMMA**: Cuts shared memory from `71.7 KB -> 38.9 KB` (`0` spills, `128` regs) for 2 blocks/SM occupancy.
  4. **INT8 QSA + `ldmatrix.x4` Sparse Attention**: Scoped `QG=16` (`8192` union stride) to pure-dense pools while keeping 2-block/SM `QG=8 + ldmatrix.x4` for sparse `> 2K` pools.
  5. **Single-Pass Register-Only Q2U LM-Head Screening (`b=17..32`) + Exact Q8_0 Control-Token Rescoring**: Reads the `127 MB` Q2U LM head once instead of twice for `C4`/`C8` (`0` spills, `0 B` stack frame) and unconditionally rescores clustered Qwen4 control tokens in exact `Q8_0`.
  6. **Pre-Warmed Startup Barrier**: Binds HTTP `/health` only after single-stream and multi-stream UBTree/DFlash 2 CUDA graphs finish warming, eliminating cold first-request latency spikes.

| SparkModelBench Pillar / Lane | `RAD v0.63.0` (Zero-Env-Var) | Details |
| --- | ---: | --- |
| **SparkIndex Composite** | **`87.3 / 100`** | **#2 overall / #1 native engine** (beats SparkQwen `86.6`, SGLang `81.2`, Basalt `69.9`, TensorFold `63.2`, llama.cpp `54.2`) |
| **Quality & Output Gates** | **`21.3 / 25.0`** | **`10/12`** RigMark Quality (`4/4` coding incl. both Go `gofmt` tasks + `long-context-retrieval`) · `14/15` decode gates |
| **Long-Context Recall & Fidelity** | **`19.9 / 20.0`** | **`24/24`** 2-hop needles (`16K-128K`) · `short = 1.33355`, **`32K = 0.61971`** nats/tok (`0` non-finite) |
| **Interactive Decode** | **`11.1 / 12.0`** | **`155.62`** code / **`98.68`** prose / **`248.77`** structured tok/s (**`156.3` GM**, beats SparkQwen `9.3` & vLLM `10.9`) |
| **Multi-Stream Concurrency** | **`6.1 / 8.0`** | **`110.75`** C1 / **`175.69`** C2 / **`240.54`** C4 / **`312.25`** C8 agg tok/s (peak **`337.4`**) |
| **Long-Context Prefill & Replay** | **`12.0 / 15.0`** | **`4,403`** (`8K`) / **`4,477`** (`32K`) / **`4,356`** (`64K`) / **`4,192`** (`128K`) tok/s cold · **`0.04 s`** replay (**`2.90M tok/s`** @ 128K) |
| **Staggered C4** | **`16.8 / 20.0`** | **`26.94 s`** median wall · **`1.16 s`** max visible gap · `100%` complete |

---

## Cross-Platform `1M`-Context & Long-Context Multi-User Scaling (`v0.62.0` - `v0.64.0`)

### Qwen4-35B-A3B Across All 4 Hardware Platforms (`0.6K` to `1,030K` Tokens, Zero Prefix Cache)

![Qwen4-35B-A3B Fleet 1M-Context & Multi-User Scaling](../assets/rad_qwen4_1m_fleet.png)

`RAD v0.64.0` pushes **1M-context (`--ctx 1048576`)** prefill and decode speeds dramatically further across ROCm, CUDA, and Metal while adding **GSQ-RCO-GGUF (`IQ1_S`/`IQ1_M` + companion n-gram)**, **tiered NVMe SSD weight streaming (`--ssd-stream`)**, and a **portable SIMD CPU backend (`--device cpu`)**:
1. **`Q64`/`Q32` Full-Occupancy INT8 QSA Scoring (`sb_lim=128`, `sp_n=64`)**: Cuts `k_pool_cache` HBM traffic by `4x` on ROCm/CUDA (`64` queries/block) and `2x` on Metal (`32` queries/threadgroup with simdgroup-local `sm_qt` casts and zero inner threadgroup barriers), while scaling 1M-context launch occupancy from `16` blocks -> `128+` concurrent blocks across all CUs/SMs/GPU cores.
2. **2-Pass SRAM-Cached `radix_top` & Zero-Barrier Vectorized `filter_par`**: Eliminates Passes 3 & 4 of global score-buffer scans during prefill (`2x` lower `radix_top` memory bandwidth via an `8 KB` `sm_cand[2048]` SRAM cache) and removes `512` barriers/split from decode `filter_par` with coalesced `uint4`/`ushort4` loads.
3. **Metal Threadgroup Histogram Fusion (`mtl_qsa_score_i8_mma_hist`)**: Replaces `41.9M` global L2 atomics/step on `b=2..16` (DFlash 2 / MTP / batch decode at `1M`) with a per-threadgroup `16 KB` `sm_h` histogram (`+12.9%` to `+46%` 1M decode on Apple M5 Max).
4. **Cross-Platform `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` & Tiered SSD Streaming**: Bit-exact `IQ1_S` / `IQ1_M` dequantization, automatic companion `ngram/*.gguf` discovery, and Strata-style `VRAM LRU -> RAM -> NVMe` direct `pread`/`seek_read` streaming (`--ssd-stream --ssd-cache-mb 2048`, `2.19s` cold start on M4 Pro, `9.89s` on DGX Spark).
5. **Portable Multi-Threaded SIMD CPU Backend (`--device cpu`)**: Native AVX2 / ARMv8.2 NEON DotProd CPU engine bundled into universal Linux & Windows releases as an automatic GPU -> CPU fallback (`44.9` tok/s prefill / `10.6` tok/s decode on `LFM3-1.7B` ARM64).

#### Fleet `0.6K -> 1M` Single-Stream Scaling (`v0.64.0`, `UD-Q4_K_M`, Zero Prefix Cache, Verbatim NIAH Verified)

| Platform (`Backend`, `KV Mode`) | `0.6K` Decode | `18K` (`PP / Dec`) | `124K` (`PP / Dec`) | `256K` (`PP / Dec`) | `512K` (`PP / Dec`) | **`1M` (`1,030K` `PP / Dec`)** | 1M / Max NIAH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **AMD R9700 `32 GB`** (`ROCm`, `FP16 -> TQ3 1M`, `No-Spec`) | `150.7 tok/s` | `5,208` / `145.1` | **`4,589`** (`3,894` TQ3) / **`142.0`** | — | **`3,308`** / **`137.1`** | **`2,985 tok/s`** (`345s`, **`+20.6%`**) / **`131.9 tok/s`** (`-12.5%`) | **PASS** (`94.37 in`) |
| **AMD R9700 `32 GB`** (`ROCm`, `TQ3 1M`, `DFlash 2`) | `177.8` (`211.6` @ `2.2K`) | `4,558` / `188.6` | **`3,886`** / **`163.6`** (`175.0` r1) | **`3,607`** / **`171.6`** | **`3,312`** / **`137.3`** | **`2,980 tok/s`** (`346s`) / **`131.0 tok/s`** | **PASS** (`94.37 in`) |
| **NVIDIA DGX Spark `128 GB`** (`CUDA sm_121`, `FP16`, `No-Spec`) | `91.1 tok/s` | `1,148` / `87.2` | **`3,673`** / **`81.6`** | — | **`3,026`** / **`73.7`** | **`2,502 tok/s`** (`412s`) / **`71.0 tok/s`** | **PASS** (`94.37 in`) |
| **NVIDIA DGX Spark `128 GB`** (`CUDA sm_121`, `FP16`, `DFlash 2`) | **`124.9 tok/s`** | `1,139` / **`109.1`** | **`3,348`** / **`97.5`** | **`3,412`** / **`95.8`** (`106.7` r1) | **`3,014`** / **`74.2`** | **`2,503 tok/s`** (`412s`, **`3.28x`** vs `v0.62`!) / **`70.1-73.0 tok/s`** | **PASS** (`94.37 in`) |
| **Apple M5 Max `128 GB`** (`Metal 4.1 NAX`, `FP16`, `DFlash 2`) | `119.3` (`163.9` DF2) | `2,787` / `116.0` (`131.1` DF2) | **`1,958`** / **`106.7`** | **`1,844`** / **`104.7`** | **`1,593`** / **`106.5`** | **`1,342 tok/s`** (`768s`, **`+32.7%`**) / **`99.2-102.5 tok/s`** | **PASS** (`94.37 in`) |
| **Apple M4 Pro `64 GB`** (`Metal 4.0 Apple9`, `TQ3`, `DFlash 2`) | `58.2 tok/s` | `399` (`DF2`) | **`317`** / `55.5` (`30.1` DF2) | **`296`** / `52.4` (`35.2` DF2) | **`276`** / **`30.7`** (`480K`) | — | **PASS** (`81.19 in` @ 480K) |

#### Fleet Simultaneous Multi-User Decode (`No-Spec`, Live SSE Overlap, Short `0.6K/u` vs Long `32K/u`)

| Platform (`KV Mode`) | `B=4` Short (`0.6K/u`) | **`B=4` Long (`32K/u`, `128K` Active KV)** | `B=8` Short (`0.6K/u`) | **`B=8` Long (`32K/u`, `256K` Active KV)** |
| --- | ---: | ---: | ---: | ---: |
| **AMD R9700 `32 GB`** (`ROCm`, `FP16` / `TQ3`) | **`374.9 tok/s`** (`93.7/u`) | **`313.6 tok/s`** (`78.4/u`, `TQ3`) | **`517.1 tok/s`** (`64.6/u`) | **`397.8 tok/s`** (`49.7/u`, `TQ3` on `32 GB`!) |
| **Apple M5 Max `128 GB`** (`Metal 4.1 NAX`, `FP16`) | **`258.3 tok/s`** (`64.6/u`) | **`240.3 tok/s`** (`60.1/u`, **`-7.0%`**) | **`384.2 tok/s`** (`48.0/u`) | **`351.8 tok/s`** (`44.0/u`, **`-8.4%`**) |
| **NVIDIA DGX Spark `128 GB`** (`CUDA sm_121`, `FP16` / `TQ3`) | **`189.9 tok/s`** (`47.5/u`) | **`178.3 tok/s`** (`44.6/u`, **`-6.1%`**) | **`264.4 tok/s`** (`33.1/u`) | **`220.3 tok/s`** (`27.5/u`, `TQ3`) |
| **Apple M4 Pro `64 GB`** (`Metal 4.0 Apple9`, `TQ3`) | `76.2 tok/s` (`19.0/u`) | **`86.0 tok/s`** (`21.5/u`, `TQ3`) | — | — |

---

## AMD Radeon AI PRO R9700 (Single Card, 32 GB, ROCm `gfx1201`)

### `v0.77.2`: RDNA 4 WMMA 2-Bit LM Head Screen (`0.288 ms`), Fused EXL3-INT8 MoE/ShExp & Strictly Cold RAD vs Plasm

![AMD R9700 Qwen4-35B-A3B + DFlash 2: RAD v0.77.2 vs Plasm](../assets/rad_r9700_vs_plasm.svg)

Measured on a single **AMD Radeon AI PRO R9700 (`32 GiB`, ROCm `gfx1201`, Linux GPU)** with **strictly cold** serving (`RAD_PREFIX_CACHE=0`, `RAD_SUFFIX_CORPUS_TOKENS=0`, `temperature=0.0`, `F16 KV`, zero cross-request history):
- **RDNA 4 INT8 WMMA 2-Bit LM Head Screen + Spill-Free Rescore**: `rad_q2u_screen_wmma_k<1..16>` (`135.1 MB`, mixed-sign `rad_wmma_i32_16x16x16_iu8`) + shared-memory exact rescore (`0 B` scratch spill) cuts `B=8` LM head screening from `0.533 ms -> 0.288 ms` (**`1.63x` faster than Plasm's `0.47 ms` hand-written RDNA 4 assembly**), `B=7` (`top_k=-16`) to `0.297 ms`, and `B=16` from `0.982 ms -> 0.311 ms` (`3.16x`).
- **Fused EXL3-INT8 MoE & Shared Expert Kernels + WMMA Hyper-Connections**: `rad_llm_moe_exl3_i8_fused_grouped` (fuses `prep_dn` into the gate/up epilogue, eliminates 40 launches/step & intermediate F16 traffic), `rad_llm_shexp_exl3_i8` (cuts Shared Expert from 6 -> 3 launches/layer), `rocm_hc_up_fast256_q4_wmma_k<1..8>`, and spill-free `n_embd == 2048` RMSNorm bring Linux GPU `B=8` verification down to **`10.80 - 11.88 ms`** (matching Plasm's `11.4 ms` Bare-Metal UEFI verify on full Linux OpenAI serving) and GPU `all-Q8_0` DFlash 2 drafting down to **`1.21 - 1.33 ms`**.

| Benchmark / Workload (`Single R9700 32 GiB`, Strictly Cold) | RAD `UD-Q4_K_M` + DF2 | RAD Native `EXL3-INT8` + DF2 | Plasm Reference (R9700) |
| --- | ---: | ---: | ---: |
| **`rad bench` Multi-User `B=8` Aggregate** | **`802.0 tok/s`** (`100.3/u`, `10.0ms`) | **`776.2 tok/s`** (`97.0/u`, `10.3ms`) | Single-user only (`235.8` llama.cpp) |
| **`rad bench` Multi-User `B=4` Aggregate** | **`483.0 tok/s`** (`120.8/u`, `8.3ms`) | **`452.1 tok/s`** (`113.0/u`, `8.8ms`) | Single-user only (`162.5` llama.cpp) |
| **`rad bench` Code Rewrite (`Suffix+DF2`)** | **`714.9 tok/s`** | **`708.5 tok/s`** (**`732.5`** serve) | — |
| **`rad bench` `verify` (`B=8`) / `draft` (GPU `Q8_0`)** | **`10.80-11.87 ms`** / **`1.21-1.37 ms`** | **`11.06-11.88 ms`** / **`1.23-1.33 ms`** | `11.4 ms` UEFI / `1.80 ms` GPU `Q8_0` (`0.56 ms` 64C CPU) |
| **Verbatim `P3` Thread-Safe LRU (`128t`, cold)** | **`438.9 tok/s`** | **`466.7 tok/s`** | `418.8` / `430.1` Linux GPU (`505.3` UEFI+64C `<=2K`) |
| **Verbatim `P2` RPW-568 Math (`80t`, cold)** | **`442.1 tok/s`** | **`365.1 tok/s`** | `387.0` UEFI GGUF (`469.7` UEFI+64C EXL3 `<=2K`) |
| **Verbatim `P5` OrderedDict LRU (`160t`, cold)** | **`397.5 tok/s`** | **`423.0 tok/s`** | `418.8` GGUF / `430.1` EXL3 Linux (`535.5` UEFI+64C `<=2K`) |
| **Long-Ctx Code Edit (`16K` -> `128K`, cold F16)** | **`683.8` -> `669.3 tok/s`** | **`688.0` -> `672.5 tok/s`** | Unsupported (`Q4_MAX_SEQ = 2048`) |
| **Long-Ctx Code Gen (`16K` -> `128K`, cold F16)** | **`390.5` -> `330.3 tok/s`** | **`398.9` -> `350.3 tok/s`** | Unsupported (`Q4_MAX_SEQ = 2048`) |
| **Cold Prefill (`pp2048` / `128K`, F16 KV)** | **`5,740`** / **`4,268 tok/s`** (`28.5s`) | **`4,017`** / **`3,203 tok/s`** (`38.0s`) | `<=145 tok/s` B=1 serial (`<=2K` only) |
| **Greedy Parity (`AR vs UBTree`) / `tg128` AR** | `63/64` / **`148.8 tok/s`** | **`64/64 exact`** / **`125.7 tok/s`** | — |

### Qwen4-35B-A3B Context-Length Scaling (`0.6K` to `1M` Tokens, Zero Prefix Cache)

![Qwen4-35B-A3B Single-Card AMD R9700 Context-Length Scaling](../assets/rad_qwen4_r9700_scaling.png)

Measured on a single AMD Radeon AI PRO R9700 (`32 GB`), `RAD v0.62.0`, `max_tokens=192` (`0.6K-124K`) / `128` (`256K-1M`), `temperature=0.0`, zero prefix cache, `--prefill-chunk-size 2048`. Uses native **INT8 Qwen Sparse Attention (QSA)** (`n_idx_h=4, idx_dim=128, kpool=4, top_k=2048 -> 512 blocks`, `4096`-token `k_raw` ring buffer, `rad_sudot4` / `rad_wmma_i32_16x16x16_iu8`), exact `G=8` block-union WMMA sparse attention (`FP16` & `TQ3`), `sliding_window=2048` DFlash 2 prompt-capture skipping, and `384 MB` W8A8 reserve headroom. All modes pass verbatim Needle-in-a-Haystack retrieval up to `1,030,016` tokens (`94.37 inches` at 515K depth).

| Prompt Length | Prefill (`No-Spec` / `DFlash 2 FP16`) | TTFT (`No-Spec` / `TQ3`) | No-Spec (`FP16` / `TQ3`) | MTP-3 (`FP16 KV`) | DFlash 2 (`FP16 KV`) | DFlash 2 (`TQ3 KV`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.6K` (`540`) | `3,783` / `3,563 tok/s` | `0.14 s` / `0.15 s` | `150.7 tok/s` | **`218.6 tok/s`** | `181.5 tok/s` | `177.8 tok/s` |
| `1.2K` (`1,126`) | `5,145` / `4,278 tok/s` | `0.22 s` / `0.26 s` | `150.5 tok/s` | `208.9 tok/s` | **`227.6 tok/s`** | `200.1 tok/s` |
| `2.2K` (`2,080`) | `5,492` / `4,924 tok/s` | `0.38 s` / `0.43 s` | `146.7 tok/s` | `183.7 tok/s` | `186.6 tok/s` | **`211.6 tok/s`** |
| `4.4K` (`4,241`) | **`5,512`** / `5,241 tok/s` | `0.77 s` / `0.86 s` | `147.3 tok/s` | `183.4 tok/s` | `184.0 tok/s` | **`184.7 tok/s`** |
| `8.8K` (`8,693`) | `5,454` / `5,297 tok/s` | `1.59 s` / `1.80 s` | `145.0 tok/s` | **`201.1 tok/s`** | `177.9 tok/s` | `188.0 tok/s` |
| `18K` (`17,756`) | `5,208` / `5,085 tok/s` | `3.41 s` / `3.90 s` | `145.1 tok/s` | `195.2 tok/s` | **`200.4 tok/s`** | `188.6 tok/s` |
| `35K` (`35,028`) | `4,984` / `4,908 tok/s` | `7.03 s` / `8.16 s` | `144.2 tok/s` | `186.8 tok/s` | `172.8 tok/s` | **`191.1 tok/s`** |
| `71K` (`71,764`) | `4,731` / `4,687 tok/s` | `15.17 s` / `17.88 s` | `143.2 tok/s` | `174.3 tok/s` | `183.4 tok/s` | **`192.0 tok/s`** |
| **`124K` (`126,868`)** | **`4,589`** / **`4,522 tok/s`** | **`27.65 s`** / `33.10 s` | **`142.0`** (`-5.8%`) / `135.1` | **`182.2 tok/s`** | **`176.6 tok/s`** | `166.6 tok/s` (`3.83K` PP) |
| **`256K` (`264,656`)** | `3,401 tok/s` (`TQ3`) | `77.82 s` (`TQ3`) | — | — | — | **`164.4 tok/s`** (`TQ3`) |
| **`512K` (`536,536`)** | `2,962` / `2,958 tok/s` (`TQ3`) | `181.1 s` (`TQ3`) | **`132.0 tok/s`** (`TQ3`) | — | — | `129.8 tok/s` (`TQ3`) |
| **`1M` (`1,030,016`)** | **`2,475`** / **`2,474 tok/s`** (`TQ3`) | **`416.2 s`** (`TQ3`) | **`122.1 tok/s`** (`-18.9%`) | — | — | **`121.0 tok/s`** (`1M NIAH PASS`) |

### `v0.60.0`: 4-Warp WMMA128 TQ3, Zero-Atomic MoE, Multi-Token `hc_down`, INT8 WMMA SageAttention, Fused VAE & `6.9x` GPU-Resident Audio

Measured end-to-end across **AMD Radeon AI PRO R9700** (`gfx1201`, ROCm), **Apple M4 Pro** (`Apple9`, Metal 4.0), and **NVIDIA DGX Spark** (`sm_121`, CUDA) with real production weights:

| Hardware & Workload | Baseline (`v0.59.0`) | `v0.60.0` Result | Gain / Details |
| --- | ---: | ---: | --- |
| **R9700 `Qwen4-35B-A3B` Multi-User `B=4` (`TQ3 KV`)** | `292.8 agg tok/s` (`79.8/u`) | **`485.4 agg tok/s`** (`121.3/u`, `8.2 ms` ITL) | **`+65.8%`** (4-warp WMMA128 single-launch multi-user TQ3 + `hc_down_fast_q4_k<B>` + zero-atomic MoE `dn`) |
| **R9700 `Qwen4-35B-A3B` Multi-User `B=8` (`TQ3 KV`)** | `~450 agg tok/s` | **`684.1 agg tok/s`** (`85.5/u`, `11.7 ms` ITL) | **`+52%`** (single-launch 4-warp WMMA128 TQ3 + zero-atomic MoE `dn`) |
| **R9700 `Qwen4-35B-A3B` `tg128` AR / `pp2048` (`TQ3 KV`)** | `147.1` / `6,097 tok/s` | **`156.8`** / **`6,644.2 tok/s`** | **`+6.6%` AR / `+9.0%` Prefill** (`64/64` exact parity; DFlash 2 Math **`347.8`**, Rewrite **`331.3`**, Code 2K **`305.6 tok/s`**) |
| **R9700 `FLUX.3 Klein` (`1024x1024`, 16-step Diffusers-exact)** | `6.25 s` (`5,810 ms` DiT, `435 ms` VAE) | **`6.03 s`** (`5,582 ms` DiT, `410 ms` VAE) | **`-220 ms`** (INT8 WMMA `383 TOPS` QK^T SageAttention + segmented `write_q8 == 2` + fused GN/amax + 4-strip VAE, `PSNR = 33.44 dB`) |
| **Apple M4 Pro `Libra-TTS` (Native 24 kHz GPU 16-RVQ)** | `9,962 ms` (`RTF 2.224`) | **`1,481 - 1,495 ms`** (**`RTF 0.322`**) | **`6.9x` faster (`3.1x` faster than real-time)**, 100% GPU-resident Talker + CodePredictor + non-NAX FP16 GEMV + multi-threaded codec (`rms=0.15, clip=0.00%`) |
| **AMD R9700 `Libra-TTS` (Native 24 kHz GPU 16-RVQ)** | — | **`1,531 ms`** (`4.72 s` audio, **`RTF 0.321 - 0.324`**) | **`3.1x` faster than real-time** on ROCm (`0.84 s` load, `rms=0.16, clip=0.00%`) |
| **Apple M4 Pro `LFM3-1.7B` `pp512` / `pp2048` / `tg128`** | `1,114.0` / `2,600` / `156 tok/s` | **`1,748.4`** / **`2,786.8`** / **`162.8 tok/s`** | **`+57.0%` `pp512`** (`6e9`-FLOPs MPS gate keeps medium GEMMs in-encoder), **`571.8 tok/s`** Suffix Rewrite (`3.54x`, `64/64`), **`712.1`** `B=8` |

### `v0.58.0`: Adaptive Suffix Speculator, Cross-Request Corpus, TQ3 Split-KV WMMA & Multi-Turn Agentic Build

Measured across AMD Radeon AI PRO R9700 (`Qwen4-35B-A3B UD-Q4_K_M`, `--kv-cache tq3`) and Apple M4 Pro (`Inkling-2-Mini UD-Q4_K_XL`, Metal), pairing vLLM `#60339`-style variable-length suffix matching (`max_depth=64`), a worker-wide `262K`-token cross-request suffix corpus with exact-fraction voting, online Laplace-smoothed adaptive survival trimming, coalesced warp-load TQ3 Split-KV WMMA, and multi-turn turn-checkpoint prefix caching (saving snapshots right before `<|im_start|>assistant` so multi-turn conversations reuse 94%-99% of prior context even with DFlash 2 and non-greedy sampling):

| Hardware & Workload | Baseline (`--no-spec` / `v0.57.0`) | `v0.58.0` Result | Gain |
| --- | ---: | ---: | ---: |
| **R9700 `Qwen4-35B-A3B` Standalone `--suffix` (0-VRAM) Edit #1 / #2** | `154.3` / `156.0 tok/s` | **`196.1`** / **`396.2 tok/s`** | **`+27.0%` / `2.54x`** (`0 MB` extra VRAM) |
| **R9700 `Qwen4-35B-A3B` Hybrid `DFlash 2 + Suffix` Code Edit #1 / #2** | `154.3` / `156.0 tok/s` | **`394.3`** / **`394.1 tok/s`** | **`2.56x`** (`121 ms` TTFT) |
| **R9700 `Qwen4-35B-A3B` Sampled (`temp=0.6`) DFlash 2 `2K` + Turn-CP Hit** | `~115 tok/s` / `394 ms` | **`209.6 tok/s`** / **`49.8 ms` TTFT** | **`+82%` decode / `7.6x` TTFT** |
| **R9700 `Qwen4-35B-A3B` TQ3 DFlash 2 `35K` / `124K` + Turn-2 Prefix Hit** | `129.2` / `84.4 tok/s` (`40.7 s` TTFT) | **`149.8`** / **`102.9 tok/s`** (**`0.73 s`** Turn-2 TTFT) | **`+21.9%` @ 124K / `55.6x` Turn-2 TTFT** |
| **R9700 `Qwen4-35B-A3B` Multi-User `B=2` / `B=4` (`TQ3 KV`)** | `B=1` single-slot | **`195.9`** (`104.7/u`) / **`292.8 tok/s`** (`79.8/u`) | Split-KV WMMA multi-user TQ3 |
| **R9700 `Qwen4-35B-A3B` Live 7-Turn Agentic Website Build (`25.1K` ctx, `19.2K` gen)** | - | **`304.9 tok/s` avg** (**`381.3 tok/s` pk**, **`308.0`** @ `23.6K`) | **`94.1%-99.1%`** prefix hits (`80-459 ms` TTFT) |
| **Apple M4 Pro `Inkling-2-Mini` Metal `--suffix` (0-VRAM) Edit #1 / #2** | `51.8` / `51.6 tok/s` | **`86.1`** / **`90.4 tok/s`** (`89.3-90.0` DFlash2+Suffix) | **`+66.2%` / `+75.2%`** (`0 MB` extra VRAM) |

## Apple M5 Max (40-Core, Metal 4 / 4.1 NAX)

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
| **Long 3K Cold TTFT / Prefill Speed** | **`865.4 ms`** (**`3,698 tok/s`** e2e; **`5,139 tok/s`** `pp2048`) | `957.6 ms` (`3,342 tok/s`) | `1,888.2 ms` (`1,695 tok/s`) | `2,479.5 ms` (`1,291 tok/s`) |
| **Warm Prompt-Cache TTFT** | **`7.0 ms`** | `65.1 ms` | `235.0 ms` | `603.8 ms` |

### Inkling-2-Mini (`UD-Q4_K_XL-v2` + DFlash 2, RAD vs Splash 1.7.3)

| Metric | RAD (Metal 4 NAX) | Splash 1.7.3 | Delta |
| --- | ---: | ---: | ---: |
| **5-Prompt Avg Decode** | **`224.1 tok/s`** *(up to **`238.1 tok/s`** idle avg / **`302.3 tok/s`** peak)* | `150.4 tok/s` | **`+49.0%`** |
| Math (direct) | **`274.9 tok/s`** *(FP16 MoE tree slots + fused `half4` FMA MoE + hoisted `half4` rel-bias + zero-overhead empty-split exits)* | `181.8 tok/s` | **`+51.2%`** |
| Math (think) | **`302.3 tok/s`** *(peak SSE with FP16 MoE tree slots + `half4` FMA MoE)* | `163.7 tok/s` | **`+84.7%`** |
| Code (think) | **`232.1 tok/s`** | `140.5 tok/s` | **`+65.2%`** |
| Code (direct) | **`270.6 tok/s`** | `111.1 tok/s` | **`+143.6%`** |
| Long 3K (think) | **`160.6 tok/s`** *(fixed Metal graph-capture weight-cache init for all `>= 128`-token DFlash 2 prompts; `696 ms` 3.6K cold TTFT)* | `155.0 tok/s` | **`+3.6%`** |
| **Short Cold TTFT** | **`76.0 ms`** | `86.8 ms` | **`-12.4%`** |
| **Long 3K Cold TTFT / Prefill Speed** | **`864.3 ms`** (**`3,702 tok/s`** e2e; **`5,274.6 tok/s`** `pp2048`) | `1,053.6 ms` (`3,037 tok/s`) | **`1.22x faster (-189.3 ms)`** |
| **Warm Checkpoint TTFT** | **`7.7 ms`** | `66.2 ms` | **`8.6x faster`** |
| **No-Spec `tg128` (`d=0` / `d=2048`)** | **`110.8 tok/s`** *(`± 0.1`)* / **`99.6 tok/s`** *(`101.9` DFlash)* | `107.3` / `97.2` *(prev RAD)* | **`+3.3%`** via 4-SG fused MoE Gate+Up + 2-way split MoE Down + 8-SG contiguous `wo_conv_res` + 2-tile 64-row LM head |
| **No-Spec Prefill (`pp512` / `pp2048`)** | **`3,339.9`** / **`5,274.6 tok/s`** (`31.8 ms` short TTFT; `K_M`: `3,214.5` / `5,139.2`) | `2,501.5` / `3,476.8` *(prev RAD)* | **`+33.5%` / `+51.7%`** via lazy `24.5 GB` W8A8 NAX MoE + `64x128` dynamic-K `I8` dense GEMM (`116.9 TOPS`) + direct INT8 Q8KV FlashAttention |
| **Long-Context `2K` / `3.3K` / `4K` / `7.3K` (Hybrid `K=128`)** | **`1,440.1`** / **`1,490.3`** / **`1,340.6`** / **`1,048.6 tok/s`** | `885` / - / `790` / `735` *(prev RAD)* | **`+63%` / `+70%` / `+43%`** via `Q4_0_TP` `b <= 128` MoE + register-dequant LM head + fused QKVRG |
| **Multi-User `B=4` / `B=8` / `B=16` (DFlash 2 `K=8`)** | **`843.1`** / **`1,292.2`** / **`1,645.5 agg tok/s`** (`210.8` / `161.5` / `102.8/user`) | `613.2` / `1,078.7` / `1,334.8` *(prev RAD)* | **`+37.5%`** (`B=4`) / **`+19.8%`** (`B=8`) / **`+23.3%`** (`B=16`) via `b <= 128` fused MoE router + zero-Q8_1 NAX + packed multi-user prefill LM-head gather + adaptive `K=4/6/8` |
| **Multi-User `B=4` / `B=8` / `B=16` (Hybrid)** | **`2,076.8`** / **`2,985.6`** / **`3,608.4 agg tok/s`** | `1,906.5` / `2,525.6` / `2,739.7` *(prev RAD)* | **`+8.9%` / `+18.2%` / `+31.7%`** via fixed NAX multi-user Q8KV + zero-quantize SWA FlashAttn + `tree_alpha=0` (`106.9 tok/s` prose, `5,335 tok/s` 4K PP) |
| **Multi-User `B=8` / `B=16` / `B=32` (No-Spec)** | **`675.6`** / **`1,301.1`** / **`2,038.7 agg tok/s`** | `1,235.0` *(prev `B=32`)* | **`+65.1%`** on `B=32` (`15.7 ms` ITL, `63.7 tok/s/user`) |

### Apple M5 Max Multi-User Continuous Batching (All Models, Live HTTP SSE & `rad bench`)

![RAD Multi-User Continuous Batching Across Apple M5 Max, 2x DGX Spark, and AMD R9700](../assets/rad_multiuser.svg)

Continuous multi-user batching is supported across `InklingEngine` (up to 16 concurrent adaptive DFlash 2 streams / 32+ No-Spec streams, with `b <= 128` fused MoE routing, packed multi-user prefill LM-head gather, and adaptive `K=4/6/8`), `rad-dsv41` (zero-VRAM 8-slot CUDA-Graph continuous batching + 4-slot race-free RoCE v2 RDMA on 2x DGX Spark), and `StandardLlm` (GQA, ShortConv, GDN, and MLA models across Metal, ROCm, and CUDA, with lazy VRAM-aware slot allocation and zero `B=1` overhead). All streams verified 100% deterministic and coherent:

| Model (Apple M5 Max, Metal 4.1 NAX) | `B=1` | `B=4` Agg (`per-user`) | `B=8` Agg (`per-user`) | `B=16` Agg (`per-user`) | Scaling / Notes |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Inkling-2-Mini (`UD-Q4_K_XL-v2` + DFlash 2 `K=8`)** | `224.1` (`302.3` pk) | **`843.1`** (`210.8/u`) | **`1,292.2`** (`161.5/u`) | **`1,645.5 tok/s`** (`102.8/u`) | **`+19.8%`** `B=8` / **`8.34x`** vs initial |
| **Inkling-2-Mini (Live SSE, 16 Distinct Prompts, Adaptive `K`)** | **`244.6`** (`37.1 ms`) | **`280.5`** (`70.1/u`, `71.2 ms`) | **`350.0`** (`43.7/u`, **`203.1 ms`**) | **`500.3 tok/s`** (`31.3/u`, `286.8 ms`) | **`3.54x` faster `B=8` TTFT** (`+36%` vs `K=8`, `+27%` vs No-Spec) |
| **Inkling-2-Mini (`UD-Q4_K_XL-v2` Hybrid)** | `1,490.3` *(3.3K)* | **`2,076.8`** (`519.2/u`) | **`2,985.6`** (`373.2/u`) | **`3,608.4 tok/s`** (`225.5/u`) | **`+31.7%` vs prev** (NAX Q8KV + fused SWA) |
| **LFM3-1.7B (`Q4_0`, ShortConv + GQA, Live SSE)** | `306.5` | **`612.2`** (`153.1/u`) | **`1,157.8`** (`144.7/u`) | **`1,810.1 tok/s`** (`113.1/u`) | **`5.91x`** |
| **Ternary-Bonsai-1.7B (`PQ2_0`, GQA, Live SSE)** | `453.4` | **`806.9`** (`201.7/u`) | **`845.3`** (`105.7/u`) | **`1,029.8 tok/s`** (`64.4/u`) | **`2.27x`** (`b4/b8/b16_f16`) |
| **Ternary-Bonsai-2.5-27B (`PQ2_0`, GDN+GQA, Live SSE)** | `58.1` | **`108.5`** (`27.1/u`) | **`102.4`** (`12.8/u`) | **`166.1 tok/s`** (`10.4/u`) | **`2.86x`** (`b4/b8/b16_f16`) |

### Inkling-2-Mini Vision (`UD-Q4_K_XL-v2` + `mmproj-F16.gguf`, RAD vs Splash 1.7.3)

![Apple Silicon Vision and M4 Pro Apple9 + ANE](../assets/rad_m5max_vision.svg)

Head-to-head multimodal benchmark on the same M5 Max, same `Inkling-2-Mini-UD-Q4_K_XL-v2.gguf`, same `mmproj-F16.gguf`, and same 512x512 RGB image (RAD uses W8A8 INT8 `128x128_8sg` NAX ViT GEMMs with cached activation quantization + `mtl_nax_vit_attn_f16_32x64` + LUT patch preprocessing + single-pass `prefill_mixed_chunk_seq` + content-hash LRU embedding cache + KV prefix reuse):

| Metric | RAD (Metal 4 NAX Vision) | Splash 1.7.3 | Speedup |
| --- | ---: | ---: | ---: |
| **Cold Turn 1 TTFT (ViT + Prefill)** | **`152.1 ms`** (`22.1 ms/r`, W8A8 `128x128` ViT) | `331.3 ms` | **`2.18x faster`** (`-54.1%`) |
| **Turn 1 Decode** | **`194.4 tok/s`** (`22.1 ms/r`) | `142.9 tok/s` | **`+36.0%`** |
| **Multi-Turn Turn 2 TTFT (KV + Embed Cache)** | **`57.3 ms`** (`0.0 ms` ViT) | `127.5 ms` | **`2.22x faster`** (`-55.1%`) |
| **Multi-Turn Turn 2 Decode** | **`253.4 tok/s`** (`22.7 ms/r`) | `142.9 tok/s` | **`1.77x faster`** |

### FLUX.3 Klein 5.6B Image Generation (M5 Max, 4-bit, RAD vs `mflux 0.24.0`)

![Apple M5 Max FLUX.3 Klein 5.6B Image Generation Comparison](../assets/rad_m5max_flux3.svg)

End-to-end wall time including Qwen3 text encoding (cold prompt + 16-entry LRU warm prompt cache), cached GPU 4D RoPE tables, zero inter-step syncs (async `TimestepEmbedder` + precomputed zero-temb), DiT denoising (`113.5 TOPS` `K=128` TG-staged coalesced `uint4` `ff_in` -> `half4` SwiGLU-INT8 + `102.9 TOPS` `128x128x128` 8-SG INT8 NAX + fused AdaLN-to-INT8 + fused QK-RoPE-INT8 + 2-stage coalesced V-scale + `fma` fast-path `32x128` SageAttention2 + FP16-cached modulation GEMV), persistent 5-buffer scratch-pooled single-pass `K=128` `128x128_8sg` coalesced `float4` CHW W8A8 INT8 tiled VAE decoding (zero per-image GPU malloc/free churn, fused GroupNorm+amax, 4-row 3x3 im2col, single-pass 4-chunk 512ch mid-attention), and zero-copy stored-deflate PNG encoding (slice-by-4 IEEE CRC-32 + chunked Adler-32 across all platforms) vs `mflux 0.24.0` (`MLX 0.32.5`, `quantize=4`):

| Resolution | Steps | RAD (Cold Prompt TE) | `mflux 0.24.0` (`MLX 0.32.5`) | RAD FP16 Baseline | Speedup vs `mflux` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `512x512` | 4 | **`0.70 s`** *(`0.53 s` warm TE)* | `1.01 s` | `1.58 s` | **`1.44x`** *(`1.91x` warm)* |
| `512x512` | 16 | **`2.36 s`** | `3.40 s` | `3.91 s` | **`1.44x`** |
| `1024x1024` | 4 | **`2.35 s`** *(`2.06 s` warm TE, `418 ms` VAE)* | `4.68 s` | `4.80 s` | **`1.99x`** *(`2.27x` warm)* |
| `1024x1024` | 16 | **`7.57 s`** | `16.46 s` | `16.74 s` | **`2.17x`** |
| `2048x2048` (`2K`) | 4 | **`13.43 s`** *(`1.77 s` VAE)* | `31.86 s` | `38.63 s` | **`2.37x`** |
| `3840x2160` (`4K`) | 4 | **`49.54 s`** | `89.28 s` | `109.40 s` | **`1.80x`** |

### FLUX.3 Klein 5.6B Cross-Hardware Generation Timings (AMD R9700 ROCm & NVIDIA DGX Spark CUDA)

End-to-end PNG generation (same `flux-3-image-klein-Q4_K_M.gguf` + VAE + Qwen3 text encoder, zero-copy stored-deflate PNG; W8A8 INT8 WMMA/cuBLAS DiT + cached `Xi8` activation reuse across `Q/K/V/ff_in` + W8A8 INT8 `rad_vae_conv2d` on ROCm & CUDA):

| Resolution | Steps | AMD R9700 Baseline -> **v0.46 (`230 TOPS` Pipelined WMMA v5 + `89 TF` FA2 v2)** | NVIDIA DGX Spark Baseline -> **v0.46 (`cp.async` FA2 v2 + 1-Pass RMSNorm + 48GB Cache)** |
| --- | ---: | ---: | ---: |
| `512x512` | 4 | `0.864 s` -> **`0.432 s`** (`2.00x`, **`97 ms` VAE**) | `2.065 s` -> **`0.85 s`** warm (`2.43x`) |
| `512x512` | 16 | `2.755 s` -> **`2.421 s`** (`1.14x`) | `7.404 s` -> **`3.351 s`** (`2.21x`) |
| `1024x1024` | 4 | `3.896 s` -> **`1.878 s`** (`2.07x`, **sub-1.9s 1K, `2.49x` vs mflux**) | `9.776 s` -> **`3.68 s`** warm (`2.66x`, **`1.27x` vs mflux**) |
| `1024x1024` | 16 | `12.690 s` -> **`11.121 s`** (`1.14x`) | `35.608 s` -> **`14.842 s`** (`2.40x`) |
| `2048x2048` (`2K`) | 4 | `28.287 s` -> **`20.44 s`** (`1.38x`, `2.12 s` VAE) | **`42.588 s`** warm / `43.34 s` cold |
| `3840x2160` (`4K`) | 4 | `105.985 s` -> **`73.716 s`** (`1.44x`) | **`143.608 s`** |
| Cold Pipeline Load | - | **`3.46 s`** | **`4.43 s`** |

### Z-Image-Turbo & Qwen-Image-2.1-Turbo Cross-Hardware Speed & Pixel Parity (ROCm, CUDA, Metal vs HuggingFace `diffusers`)

![Image Generation Speed: RAD vs. Diffusers and mflux Across Hardware](../assets/rad_image_gen_comparison.svg)

Measured end-to-end across **AMD Radeon AI PRO R9700** (32 GB, ROCm 10.2 `gfx1201`), **NVIDIA DGX Spark** (GB10 `sm_121`, CUDA), and **Apple M4 Pro** (20-Core Apple9, Metal 4.0) against official HuggingFace `diffusers` BF16 (`ZImagePipeline` and `QwenImage21Pipeline`) with identical initial noise (`seed=42`, `RAD_FLUX_NOISE_FILE`). Accelerated in **v0.46.0** with **230 TOPS global-to-VGPR software-pipelined Group-256 WMMA v5** + software-pipelined LLM/MoE WMMA + coalesced 10-word `Q8_1` quantization + **89 TFLOPS 8-warp double-buffered `V^T` FlashAttention-2 v2** on ROCm; **`cp.async` double-buffered FA2 v2** (`50.9 TFLOPS`, `0.097 s` H3 3D VAE attention) + 1-pass `float4` register-cached RMSNorm + dynamic up-to-48 GB INT8 Tensor Core cache with streaming fallback + coalesced `Q8_1`/SwiGLU on CUDA; and **`MPSMatrixMultiplication` F16 GEMM + 14x faster tiled MPS VAE mid-attention + MPS VAE Conv2D + Q-cached `exp2` SFU FlashAttention** on Apple Silicon (`2.88x` faster on Apple M4 Pro: `221.6 s -> 76.95 s` Z-Image 1K, `95.58 s` Qwen-2.1 20B 1K):

| Model (8 Steps) | Engine / Precision | Platform | `512x512` Warm | `1024x1024` Warm (`Cold`) | Pixel Parity vs Diffusers BF16 (`1024x1024`) |
| --- | --- | --- | ---: | ---: | --- |
| **Z-Image-Turbo** | **RAD `Q8_0` (`230 TOPS` L2-Swizzled Pipelined G256 WMMA + Direct F32-I8 + Fused F16-SwiGLU-I8 + FA2 v2)** | **AMD R9700 (ROCm)** | **`0.933 s`** (**`1.68x`**, sub-0.94s) | **`4.298 s`** (**`1.56x` vs 8s / `1.74x` vs 9s**) | **`PSNR = 30.71-31.88 dB`**, `MAE = 3.14-3.38/255`, `lat_cos = 0.9922-0.9937` |
| **Z-Image-Turbo** | **RAD `Q4_0`** | **AMD R9700 (ROCm)** | **`1.45 s`** | **`6.81 s`** | `lat_cos = 0.9236` (`5.69 s` GGUF `Q4_K_M` load) |
| Z-Image-Turbo | HuggingFace `diffusers` `BF16` *(reference)* | AMD R9700 (ROCm) | `1.57 s` | `6.71 s` (`7.46 s` @ 9-step) | `1.0000` reference |
| **Z-Image-Turbo** | **RAD `Q8_0` / `Q4_0` (`cp.async` FA2 v2 + Direct F32-I8 + Fused I32-SwiGLU-I8)** | **NVIDIA DGX Spark (GB10 CUDA)** | **`1.94 s`** / **`1.93 s`** | **`8.93 s`** / **`8.92 s`** | Visual pixel clone across ROCm/CUDA/Metal |
| **Z-Image-Turbo** | **RAD `Q4_0` (Metal 4.1 NAX W8A8 + Fused `RMSNorm-to-I8` + SageAttention2 + Coalesced `float4`)** | **Apple M5 Max (Metal 4.1 NAX)** | **`1.219 s`** (`1.421 s` cold) | **`5.604 s`** (`5.705 s` cold, `548 ms` VAE) | **`1.20x` faster** than Diffusers BF16 on R9700 (`6.71 s`) & **`13.6x`** vs M4 Pro |
| **Z-Image-Turbo** | **RAD `Q8_0` (MPS GEMM/VAE + `3x3` `im2col` + Direct SwiGLU-F16 + 8-SG `64x32` `sm_q` FA)** | **Apple M4 Pro (Metal)** | **`15.85 s`** (`16.17 s` HTTP) | **`76.13 s`** cold (`2.53 s` VAE, **`-15.61 s`** vs prev cold) | **`2.91x` faster** (`221.6 s -> 76.13 s`, `1.81x` `3x3` im2col, `1.50x` FA) |
| **Qwen-Image-2.1-Turbo** | **RAD `Q8_0` (L2-Swizzled G256 WMMA + Direct AdaLN-I8 + Fused F16-SwiGLU-I8 + FA2 v2)** | **AMD R9700 (ROCm)** | **`1.090 s`** (**`11.39x`**, `-8.4%`) | **`5.088 s`** (**`5.04x`** vs Diffusers, `-202 ms`) | `lat_cos = 0.9858`, `MAE = 6.72/255` (`<=5: 84.2%` w/ ref PE; `0.9665` Q8 TE) |
| **Qwen-Image-2.1-Turbo** | **RAD `Q4_0`** | **AMD R9700 (ROCm)** | **`2.05 s`** | **`9.27 s`** | Fully resident on 32 GB (no CPU offload) |
| Qwen-Image-2.1-Turbo | HuggingFace `diffusers` `BF16` *(CPU offload req.)* | AMD R9700 (ROCm) | `12.42 s` (`43.35 s` cold) | `25.63 s` (`27.89 s` cold) | `1.0000` reference |
| **Qwen-Image-2.1-Turbo** | **RAD `Q4_0` (Metal 4.1 NAX `32x128` Sage2 Cross-Attn + W8A8 F16-SwiGLU-I8 + RGBA VAE)** | **Apple M5 Max (Metal 4.1 NAX)** | **`1.531 s`** (`2.037 s` cold, **`8.11x`**) | **`7.488 s`** (`7.515 s` warm, **`3.42x`**) | **`1.37x` faster** than DGX Spark (`10.25 s`) & **`12.5x`** vs M4 Pro (`3.66 s` load) |
| **Qwen-Image-2.1-Turbo** | **RAD `Q8_0` / `Q4_0` (48GB INT8 Cache + Direct F32-I8 + Fused I32-SwiGLU-I8 + `cp.async` FA2)** | **NVIDIA DGX Spark (GB10 CUDA)** | **`2.69 s`** / **`2.30 s`** | **`10.68 s`** / **`10.25 s`** | Visual pixel clone across ROCm/CUDA/Metal |
| **Qwen-Image-2.1-Turbo** | **RAD `Q8_0` (32GB MPS Cache + `3x3` `im2col` + Direct SwiGLU-F16 + 8-SG `64x32` FA)** | **Apple M4 Pro (Metal)** | **`20.01 s`** | **`93.61 s`** cold (`3.79 s` VAE) | Sub-94s cold 20B 1K on Apple9, 64-ch RGBA VAE |

### MiniMax H3 & H3 Turbo (`rad-video`, 3D DiT + 36-Layer `dh=64` 3D VAE)

Full native Rust + GPU pipeline for MiniMax H3 Base (20-step CFG) and H3 Turbo (4/6/8-step CFG-free): GPU-resident zero-sync `denoise_latents` loop (zero per-step H2D/D2H transfers or CPU patchify/unpatchify), `Bf16` 50-layer `adaln` (`-8.85 GB` VRAM, 2x faster GEMV), dual `cond`/`uncond` text-refiner cache, prompt embedding cache, load-time `H3Vae3D` scale buffers (eliminating 72 blocking GPU syncs per clip), cached INT8 `Q8_0` Tensor Core / NAX / WMMA GEMMs (**`92.2 TFLOPS`** on M5 Max, **`84.7 TFLOPS`** on DGX Spark, **`50.5 TFLOPS`** on R9700), fused QK-norm+RoPE-to-FP16, and native templated `dh=64` FlashAttention across Metal NAX Sage2, ROCm RDNA 4 32-KV WMMA, and CUDA Blackwell FA2:

| Hardware / Kernel (`H3Vae3D`, `32` heads, `dh=64`) | `seq=1024` | `seq=2048` | `seq=4096` (36-Layer Total) | Parity vs FP32 Reference |
| --- | ---: | ---: | ---: | ---: |
| **AMD R9700 (ROCm RDNA 4 32-KV WMMA FP16)** | **`0.29 ms/layer`** (`0.010 s`, **`2.41x`**) | **`0.87 ms/layer`** (**`39.3 TFLOPS`**, **`2.89x`**) | **`3.00 ms/layer`** (**`45.8 TFLOPS`**, **`0.108 s`**) | `cos_sim = 0.999887`, `nan = 0` (**`368x`**) |
| **NVIDIA DGX Spark (CUDA Blackwell FA2 FP16)** | **`0.37 ms/layer`** (`0.013 s`) | **`0.99 ms/layer`** (**`34.9 TFLOPS`**) | **`3.33 ms/layer`** (**`41.3 TFLOPS`**, **`0.120 s`**) | `cos_sim = 0.999887`, `nan = 0` (**`332x`**) |
| **Apple M5 Max (Metal 4.1 NAX Sage2 INT8)** | **`1.24 ms/layer`** (`0.044 s`) | **`1.68 ms/layer`** (`20.4 TFLOPS`) | **`4.15 ms/layer`** (`33.1 TFLOPS`, **`0.149 s`**) | `cos_sim = 0.999963`, `nan = 0` (**`267x`**) |
| **Baseline Scalar `dh=64` Attention** | `68.56 ms/layer` (`2.47 s`) | `274.34 ms/layer` (`9.88 s`) | `1,104.5 ms/layer` (`39.76 s`) | `1.0x` baseline |

### PrismML Ternary-Bonsai-2.5-27B (`qwen35` Hybrid GDN + Hadamard: `PQ2_0`, `PTQ1_0`, `Q2_0`)

![PrismML Ternary-Bonsai-2.5-27B RAD vs llama.cpp and MLX](../assets/rad_bonsai25_27b.svg)

Full native support for `Ternary-Bonsai-2.5-27B-GGUF` (all 3 ternary quant formats: `PQ2_0`, `PTQ1_0`, `Q2_0`) and the `Qwen3.5` / `Qwen3.8` / `Qwen4` hybrid architecture (48 Gated DeltaNet recurrent layers + 16 full GQA `dh=256` gated-query layers + `prism.hadamard` `block_size=1024` shared/grouped FWHT rotations) across Metal, CUDA, and ROCm. Accelerated on Apple Silicon with 2-row / 1-pair `half4`-accumulated exact `2.00 bpw` `T4_7B` decode + fused `post_res_rmsnorm_fwht` + fused `w_alpha+w_beta` FP16 pair GEMV + cached `W_i8` direct Metal 4 NAX (`32x128` & `128x128x128`) prefill with generation-checked `X_i8` caching + register-cached `f32_to_i8_row` + zero-copy `direct64` NAX `dh=256` FlashAttention (`3.44x` faster) + fused `act_mul_fwht` + pre-normalized 8-row GDN recurrence on Apple10 (M5 Max), 2-row / 1-pair `half2`-accumulated `Q2_0_SOA` decode + bank-conflict-free L2-swizzled `64x64x32` SIMDgroup Q2 prefill on Apple9 (M4 Pro), and on CUDA & ROCm with fused GDN `wqkv + wgate`, 1-barrier warp-shuffle 1024-point FWHT, 4-row-per-warp GDN recurrence, fused decode Conv+SiLU, vectorized `float4` `act_mul_f32`, and dequantized FP16 Tensor Core / RDNA 4 WMMA prefill:

| Platform / Engine | Quant | Short Decode (`26 tok`) | `PP512` Decode (`510 tok`) | `PP2048` Decode (`2,050 tok`) | Prefill (`PP512` / `PP2048`) | Short TTFT / Load |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Apple M4 Pro — RAD (Apple9, Plain)** | `PQ2_0` | **`26.58 tok/s`** | **`26.27 tok/s`** | **`25.83 tok/s`** | **`136.0`** / **`131.4 tok/s`** | **`291.0 ms`** / **`1.57 s`** |
| **Apple M4 Pro — RAD (Apple9, Plain)** | `PTQ1_0` | **`26.04 tok/s`** | **`25.63 tok/s`** | **`24.81 tok/s`** | **`132.9`** / **`121.8 tok/s`** | **`294.4 ms`** / `6.54 s` |
| Apple M4 Pro — PrismML `llama.cpp` *(Sept pub.)* | `PQ2_0` | `20.3 tok/s` | - | - | - / `125.9 tok/s` | - |
| Apple M4 Pro — PrismML `llama.cpp` *(`prism-b12128` Plain)* | `PQ2_0` | `22.19 tok/s` | - | - | - / `125.9 tok/s` | - |
| Apple M4 Pro — PrismML `llama.cpp` *(`prism-b12128` MTP-on)* | `PQ2_0` | `25.17 tok/s` | - | - | - | - |
| **Apple M5 Max — RAD (Metal 4.1 NAX, Plain)** | `PQ2_0` | **`61.00 tok/s`** | **`60.35 tok/s`** | **`58.97 tok/s`** | **`1,006.5`** / **`1,122.2 tok/s`** | **`100.6 ms`** warm / **`126.9 ms`** cold (`2.10x`) |
| **Apple M5 Max — RAD (Metal 4.1 NAX, Plain)** | `PTQ1_0` | **`61.30 tok/s`** | **`59.86 tok/s`** | **`57.05 tok/s`** | **`976.1`** / **`1,103.6 tok/s`** | **`102.6 ms`** warm / **`120.2 ms`** cold (`2.24x`) |
| Apple M5 Pro — PrismML `llama.cpp` *(Published)* | `PQ2_0` | `30.2 tok/s` | - | - | `416 tok/s` / - | - |
| Apple M5 Pro — MLX 2-bit *(Published)* | `2-bit` | `21.7 tok/s` | - | - | `348 tok/s` / - | - |

### LiquidAI LFM3-1.7B Tri-Hybrid (`LFM3-1.7B-QAD-Q4_0.gguf`, Metal 4 NAX & Apple9)

![LiquidAI LFM3-1.7B Tri-Hybrid and Bonsai Low-Bit Benchmarks](../assets/rad_lfm3_crossplatform.svg)

Tri-hybrid architecture (13 causal gated `ShortConv` layers with `L=7` and zero KV cache allocation + 5 `sliding_attention` SWA=256 layers + 6 `full_attention` layers with full-head-split partial RoPE + per-head sigmoid output gating + sandwich RMSNorms) accelerated with 4-in-1 register-cached `post_res_rmsnorm_q8`, fused `Q+K+V` (`rad_llm_qkv_b1`), fused `w_gate + w_up + SiLU + Q8_1` (`rad_llm_gu_act_q8_b1`), 2D parallel `ShortConv` prefill across Metal/ROCm/CUDA (`mtl_rad_llm_lfm_shortconv_par`), FP16 `half4` FMA NAX Q4 GEMV (8-SG single-dispatch + Split-K), `b >= 128` NAX `I8` prefill, coalesced `Q8_0_SOA` LM head (`mtl_gemv_q8_soa_b1`), 16-split vectorized `exp2` Split-K GQA decode, Apple7-9 `simdgroup_matrix` FlashAttention (`mtl_rad_llm_gqa_prefill_simd16`), and concurrent Metal GPU + per-channel INT8 CoreML ANE fused SwiGLU FFN prefill (`rad_ane_llm_swiglu_ffn`, accelerating all dense LLMs and the FLUX.3 Qwen3-4B text encoder on non-NAX Apple Silicon):

| Platform / Config | Short Decode (`28 tok`) | `PP512` Decode (`530 tok`) | `PP2048` Decode (`2,194 tok`) | Prefill (`PP512` / `PP2048`) | Cold Load |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Apple M5 Max (RAD Metal 4.1 + `Q8_TP` + `float4` Quad-Q8 RMSNorm + 8-SG FFN + `direct64` FA + 48GB `I8`)** | **`327.6 tok/s`** *(`319.5` Metal 4.1 CLI, **`6.4 ms`** short / **`19.7-23.0 ms`** cold TTFT)* | **`288.5 tok/s`** *(**`36.8-37.2 ms` TTFT**, `2.06x`)* | **`278.8 tok/s`** *(**`124.0 ms` TTFT**)* | **`14,252-14,415`** / **`22,704.9 tok/s`** | **`0.48 s`** |
| Apple M5 Max (RAD Pre-Optimization) | `199.5 tok/s` | `140.2 tok/s` | `78.2 tok/s` | `6,724` / `12,274 tok/s` | `0.49 s` |
| **Optimization Gain (M5 Max)** | **`+61.0%`** *(`2.1x` TTFT)* | **`2.06x`** | **`3.56x`** | **`2.14x`** / **`+85.0%`** | - |
| **Apple M4 Pro (Apple9 `simd16` FA + GPU+ANE FFN + `short4` `Q8_0_SOA`)** | **`156.2 tok/s`** *(**`25.6 ms` TTFT**, `2.62x` faster)* | **`155.4 tok/s`** *(**`213.7 ms` TTFT**, `2.20x` faster)* | **`152.1 tok/s`** *(**`843-851 ms` TTFT**, **`3.41x` faster**)* | **`2,480`** / **`2,579-2,602 tok/s`** *(`2.20x` / `3.41x`)* | `2.41 s` |

### Qwen3.8-27B (UBTree + Native MTP) & Qwen3.6-35B-A3B (Native MoE MTP) on Apple M5 Max (Metal 4.1 NAX)

Measured on Apple M5 Max (128 GB, `ctx=4096`) with native Metal 4.1 NAX `Q4_0_TP` stacked MoE kernels (`mtl_nax_llm_moe_gu_act_q4_tp`, 8-SG `mtl_nax_llm_moe_dn_q4_tp`, and grouped prefill), single-simdgroup 32-thread parallel top-k MoE routing (`mtl_llm_moe_route_topk_sg`, `7x` faster), 4-SG K-split `cdiv(n, 32)` NAX `b <= 16` verification (`mtl_nax_gemm_q4_0_tp_f16_b16`), 4-SG FP16 `mtl_gemm_f16_b16_1row` for GDN `alpha`/`beta` (`10x+` faster), and native Metal 4.1 NAX `matmul2d(32, 64, 128)` FlashAttention tree verification (`mtl_nax_llm_gqa_tree_d256`, **`2.65x`** speedup at 2K context; **`64/64`** exact greedy parity across all modes):

| Model / Workload (`ctx=4096`, Apple M5 Max Metal 4.1 NAX) | AR Baseline | Native MTP (`K=4`) / UBTree (`N=16`) | Native MTP (`K=6`) / UBTree (`N=32`) | Speedup & Details |
| --- | ---: | ---: | ---: | --- |
| **Qwen3.6-35B-A3B Prefill (`pp512` / `pp2048`)** | `3,411.7` / `4,805.3` *(prev)* | **`3,559.8`** / **`4,995.1 tok/s`** | - | **`23.4 ms`** short TTFT (`26.5 -> 23.4 ms`) |
| **Qwen3.6-35B-A3B No-Spec Decode (`tg128`)** | `96.2 tok/s` *(prev)* | **`137.5 tok/s`** | - | **`+42.9%`** via NAX `Q4_0_TP` MoE + 32-thread parallel top-k |
| **Qwen3.6-35B-A3B Code / Math / Prose (MoE MTP)** | `137.5 tok/s` | **`218.7`** / **`215.4`** / **`182.1 tok/s`** | - | **`+38.9%`** Code (verify **`17.50 -> 11.95 ms`**, **`64/64` exact**) |
| **Qwen3.6-35B-A3B Sampled (`T=1.0`) / Code Rewrite** | `137.5 tok/s` | **`224.4 tok/s`** (`K=4` Sampled) | **`575.9 tok/s`** (`K=6` Rewrite) | **`4.19x`** over AR (`+36.0%` vs prev `423.4 tok/s`) |
| **Qwen3.8-27B Native MTP (`K=4` / `K=6` Code & Rewrite)** | `31.6 tok/s` (`1,663` `pp2048`) | **`79.0`** Code / **`74.0`** Math / **`56.0`** Prose / **`83.7`** Sampled | **`80.4`** Code / **`224.3 tok/s`** Rewrite | **`7.37x`** Rewrite, verify **`52.1 -> 38.3-40.1 ms`** (**`64/64` exact**) |
| **Qwen3.8-27B UBTree + Suffix Hybrid (`N=16` / `N=32`)** | `31.6 tok/s` | **`150.3`** Code / **`155.7`** 2K / **`95.8`** Math / **`67.2`** Prose (`N=16`) | **`119.1 tok/s`** 2K Ctx (`N=32`, `+102.6%`) | **`4.93x`** at 2K ctx (**`2.65x`** vs prev `58.8`, `8.80ms` draft, `44.08ms` ver) + zero-draft-cost Suffix Hybrid on edits |
| **LFM3-1.7B Zero-Weight `SuffixSpec` (`ShortConv` + GQA)** | `306.9 tok/s` | **`1,220.5 tok/s`** Code Rewrite (`3.98x`, `emit=8.25`) | **`317.8 tok/s`** Pure Code (`1.04x`) | **`64/64` exact greedy parity**, zero extra weights, `<50 ns` miss overhead |
| **Ternary-Bonsai-2.5-27B Zero-Weight `SuffixSpec` (`PQ2_0`)** | `60.8 tok/s` | **`212.3 tok/s`** Code Rewrite (`3.49x`, `emit=7.45`) | **`65.4 tok/s`** Pure Code (`1.08x`) | **`64/64` exact parity**, **`+51.9%`** via 4-SG K-split `cdiv(n, 32)` NAX `q2_t4_f16_b16` |
| **Ternary-Bonsai-1.7B Zero-Weight `SuffixSpec` (`PQ2_0`)** | `462.6 tok/s` | **`521.1 tok/s`** Code Rewrite (`1.13x`, `emit=3.24`) | `pp2048 = 20,287 tok/s` | **`64/64` exact parity** with native tied `Q2_0` LM-head verification |

### Apple M4 Pro (20-Core Apple9 Non-NAX + ANE), General LLMs & Native Low-Bit Kernels

| Platform | Workload | Measured | Notes |
| --- | --- | ---: | --- |
| **Apple M5 Max (Metal 4 NAX)** | **PrismML Ternary-Bonsai-1.7B (`PQ2_0`, `442 MB`)** | **`513.3 tok/s`** Short (**`9.2 ms`** warm / **`42.5 ms`** cold TTFT) / **`455.2 tok/s`** @ 512 | **`16,066 tok/s`** PP512 (**`30.6 ms` TTFT**), **`0.20 s`** load, lazy `W_i8` + `T4_7B` NAX `32x64` short-prompt (`-56%` cold TTFT) + `direct64` FA |
| **Apple M5 Max (Metal 4 NAX)** | Qwen3-0.6B MLX 4-bit (`StandardLlm`, NAX FlashAttention + fused F16 SwiGLU) | **`230 tok/s`** (`0.27 s` e2e HTTP) | `mtl_nax_llm_gqa_prefill` + `mtl_rad_llm_act_mul_f16` |
| **Apple M5 Max (Metal 4 NAX)** | Native Bonsai 1-Bit `Q1_0` (`4096x4096`, `1.125 bpw`, `b=1` / `b=128`) | **`13.6 us`** (`173.9 GB/s`, **`3.54x`**) / **`116.8 us`** (**`8.36x`**, `36.8 TFLOPS`) | Branchless XOR sign-bit GEMV + NAX FP16 prefill across Metal, ROCm, CUDA (`Q1_0`/`PQ1_0`) |
| **Apple M5 Max (Metal 4 NAX)** | Native Bonsai / Ternary `Q2_0` / `PQ2_0` / `PTQ1_0` (`4096x4096`, `b=1` / `b=128`) | **`16.4 us`** (`287.0 GB/s`, `300.7 GB/s` peak) / **`119.9 us`** (**`4.93x`**, `35.8 TFLOPS`) | Lossless `PQ2_0`/`PTQ1_0`/`TQ1_0`/`TQ2_0` -> native GPU `Q2_0` + fused GU-Act & QKV across Metal, ROCm, CUDA |
| **Apple M4 Pro (Apple9 + ANE)** | Inkling-2-Mini `UD-Q4_K_XL-v2` + DFlash2 (`pp512` / `pp2048` / `B=8` / `B=16` Hybrid) | **`437.4`** / **`489.3`** `pp` / **`402.4`** / **`411.9 agg tok/s`** | 128-byte coalesced `16x8` split-K `simdgroup_half8x8` + `B=16` No-Spec `292.0 agg tok/s` + `B=1` `51.7-54.8 tok/s` |
| **Apple M4 Pro (Apple9 + ANE)** | **Qwen3.8-27B `Q4_K_M` + Native GPU MTP (`K=4`)** | **`23.3 tok/s`** Code Sampled (`1.69x`) / **`20.3`** Math / **`37.9`** Rewrite (`2.75x`) | **`64/64` exact parity**, verify **`327 -> 146.5 ms` (`2.2x` faster)** via `16x8` split-K `simdgroup_half8x8` |
| **Apple M4 Pro (Apple9 + ANE)** | **Qwen3.6-35B-A3B `UD-Q4_K_M` + Native GPU MoE MTP (`K=4`)** | **`83.0 tok/s`** Sampled (`1.59x`) / **`78.8`** Code / **`70.9`** Math / **`117.2`** Rewrite (`2.24x`) | **`64/64` exact parity** (fixed `char4` RMW race), `tg128=52.3`, `pp2048=283.9`, verify **`48.2 -> 36.5 ms`** |
| **Apple M4 Pro (Apple9 + ANE)** | Inkling-2-Mini Vision (`mmproj-F16.gguf`, Cold Turn 1 / Turn 2 KV) | **`1,008 ms`** / **`118.2 ms`** (`100.3 tok/s`) | `mtl_vit_attn_simd_f16` + fused CoreML ANE ViT MLP (`3.91 ms`, `4.39 TFLOPS`) |

---

## AMD Radeon AI PRO R9700 (`gfx1201`, ROCm 10.2) & Multi-Arch RDNA 3 / 3.5 / CDNA (`gfx906`-`gfx1201`)

RAD's ROCm kernel abstraction (`kernels/rocm/rad_rocm_arch.cuh`) targets **RDNA 4** (`gfx1200`/`gfx1201`), **RDNA 3.5** (`gfx1150`/`gfx1151`), **RDNA 3** (`gfx1100`/`gfx1101`/`gfx1102`), **CDNA 4** (`gfx950`, MI350X/MI355X), **CDNA 3** (`gfx940`-`gfx942`, MI300X/MI325X), **CDNA 2** (`gfx90a`, MI210/MI250X), **CDNA 1** (`gfx908`, MI100), and **Vega 20** (`gfx906`, MI50/MI50X/MI60). On `gfx11xx` (RDNA 3 & RDNA 3.5), `rad_wmma_f32_16x16x16_f16` and `rad_wmma_i32_16x16x16_iu8` use hardware WMMA instructions with register-level lane remapping (`max_f16_err = 2.38e-7`, `max_iu8_err = 0`).

### Windows 11 Native AMD Radeon 8060S (`gfx1151`, RDNA 3.5, ROCm 7.1)

Measured natively on Windows 11 (`RAD_BACKEND=universal` `rad.exe` + `rad_ops.dll` compiled for `gfx1151`, `LFM3-1.7B-QAD-Q4_0.gguf`, `--ctx 2048`):

| Workload | Prefill (`tok/s`) | TTFT | Decode (`tok/s`) | Notes |
| --- | ---: | ---: | ---: | --- |
| Short prompt (`20-26 tok`) | `678-806 tok/s` | **`29.5 ms`** | **`112.8-117.4 tok/s`** | Coherent end-to-end, `~1.2 GB` VRAM, `__shared__ smx` QKV/GU |
| ~500-token WMMA prefill (`492 tok`) | **`2,461.8 tok/s`** | **`199.9 ms`** | **`94.0 tok/s`** | Hardware RDNA 3.5 `gfx1151` WMMA (`+54.5%` PP, `+12.4%` dec) |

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

### Qwen4-35B-A3B (`UD-Q4_K_M`, Native `EXL3-INT8 4bpw`, & `oQ4e-mtp`: AMD R9700 vs `Plasm` & `llama.cpp`, Apple M5 Max vs `oMLX v0.8.5`, & NVIDIA DGX Spark vs `TensorFold v1.3.8`)

![Qwen4-35B-A3B: RAD v0.77.2 vs Plasm, oMLX, llama.cpp & TensorFold](../assets/rad_qwen4_35b_a3b.svg)

![AMD R9700 Qwen4-35B-A3B + DFlash 2: RAD v0.77.2 vs Plasm](../assets/rad_r9700_vs_plasm.svg)

![Qwen4-35B-A3B: RAD v0.77.2 vs TensorFold v1.3.8](../assets/rad_vs_tensorfold_qwen4.svg)

Full native support for **Qwen4-35B-A3B** across **Apple Silicon (Metal 4.1 NAX)**, **AMD ROCm (RDNA 4 `gfx1201`)**, and **NVIDIA CUDA (Grace Blackwell `sm_121`)**: 40 layers (30 GDN + 10 full GQA `dh=256`), 4-stream low-rank Hyper-Connections, parallel-prefaulted & multi-threaded RAM-resident Per-Layer Embeddings with causal dilated conv, 256x8 stacked MoE + gated shared expert, **Qwen4 DFlash 2** (`--dflash2 RadixArk/Qwen4-35B-A3B-DFlash2` with block-input HC taps, adaptive confidence eviction `evict_alpha=0.95`, zero-sync GPU `Q2_U` top-16 candidate screening, and Suffix hybrid), native embedded HC-MTP drafter (`--mtp`) with **Adaptive Lossless `FR-Spec`** `65,536`-vocab draft LM head, Qwen4 XML tool calling, and **1M (`1,048,576`) context** on 32 GB GPUs via `--kv-cache tq3` + 4-slot CPU-RAM prefix caching. Accelerated in **v0.53.0** with **Metal 4.1 NAX `matmul2d(32, 64, 128)` Split-K Tree Attention** (`mtl_nax_llm_gqa_tree_d256_splitk`, cutting 2K-context verify `16.98ms -> 12.62ms`), **CUDA `dh=256` WMMA Tensor Core FlashAttention prefill** (`cu_gqa_prefill_tc_dh256_k`), **CUDA `M=16xN=64` WMMA Grouped MoE with lock-free `slots_f16` reduction** (`+47%` DGX Spark `pp2048`), **CUDA Capture-Safe Split-K Tree Attention** (`+31%` DGX Spark 2K-context decode), **Small-`b` Zero-LDS MoE Gate+Up** on ROCm & CUDA, **zero-host-sync DFlash 2 accepted-path injection** (`d_inj_pos`/`d_inj_kv_pos`), **FP16 GDN `ssm_state` storage** (`RAD_GDN_STATE_F16=1`), and **Exact-Rescored `Q2_U` Screened LM Head** (`top_k=-16`, prewarmed for captured graphs across all 3 backends):

| Hardware & Weights | Metric / Workload (`ctx=4096`) | RAD v0.53.0 | Competitor Engine | Speedup / Notes |
| --- | --- | ---: | ---: | ---: |
| **Apple M5 Max (`UD-Q4_K_M` / `oQ4e-mtp`)** | **Short Prompt TTFT** | **`31.5-32.1 ms`** (`54.1 ms` `oQ4e-mtp`) | `80.5 ms` (`oMLX v0.8.5`) | **`2.56x faster`** *(`1.49x` `oQ4e-mtp`)* |
| **Apple M5 Max (`UD-Q4_K_M` / `oQ4e-mtp`)** | **No-Spec `pp512` / `pp2048` Prefill** | **`2,955.9`** / **`4,479.0 tok/s`** | - | Metal 4.1 NAX MoE + Chunk32 GDN (`4,442.8-4,459.8` `UD-Q4_K_M`) |
| **Apple M5 Max (`UD-Q4_K_M` / `oQ4e-mtp`)** | **No-Spec AR (`tg128`)** | **`133.9 tok/s`** (`132.3` `oQ4e-mtp`) | - | **`64/64` exact** MTP parity (`63-64/64` DFlash 2) |
| **Apple M5 Max (`UD-Q4_K_M` / `oQ4e-mtp`)** | **Single-User Code (DFlash 2 / 2K ctx)** | **`283.4`** / **`216.8 tok/s`** | `131.9 tok/s` (`oMLX`) | **`2.15x faster`** (`verify` `16.98 -> 12.62ms` @ 2K, **`303.3`** `rad run`) |
| **Apple M5 Max (`UD-Q4_K_M` / `oQ4e-mtp`)** | **Single-User Math (DFlash 2 / MTP)** | **`290.5`** / **`204.4 tok/s`** | `132.9 tok/s` (`oMLX`) | **`2.19x faster`** (`267.6` `oQ4e` DFlash 2) |
| **Apple M5 Max (`UD-Q4_K_M` / `oQ4e-mtp`)** | **Single-User Prose (DFlash 2 / MTP)** | **`186.3`** / **`188.6 tok/s`** | `132.3 tok/s` (`oMLX`) | **`1.43x faster`** (`189.6` Sampled) |
| **Apple M5 Max (`UD-Q4_K_M` / `oQ4e-mtp`)** | **Single-User Rewrite (Suffix+DFlash2 / MTP)** | **`349.3`** / **`251.9 tok/s`** | `132.2 tok/s` (`oMLX`) | **`2.64x faster`** (`+28.1 tok/s` vs v0.52) |
| **Apple M5 Max (`UD-Q4_K_M` / `oQ4e-mtp`)** | **Multi-User `B=4` Aggregate** | **`365.4 tok/s`** (`91.3/u`, `10.9ms` ITL) | `153.8 tok/s` (`38.5/u`) | **`2.38x faster`** |
| **Apple M5 Max (`UD-Q4_K_M` / `oQ4e-mtp`)** | **Multi-User `B=8` Aggregate** | **`604.6 tok/s`** (`75.6/u`, `13.2ms` ITL) | `269.7 tok/s` (`33.7/u`) | **`2.24x faster`** (FP16 GDN + pipelined NAX) |
| **AMD R9700 (`UD-Q4_K_M` & Native `EXL3-INT8`, vs `Plasm` & `llama.cpp`)** | **Short Prompt TTFT / Cold Load** | **`31.7 ms`** (`6.08s` EXL3 load) | `49.9 ms` (`llama.cpp`) | **`1.57x faster`** (`39.2 ms` EXL3, **`64/64 exact`** DFlash 2 parity) |
| **AMD R9700 (`UD-Q4_K_M` & Native `EXL3-INT8`, vs `Plasm`)** | **Cold Prefill `pp2048` / `128K` (F16 KV)** | **`5,728.5`** / **`4,293.8 tok/s`** (`4,063` / `3,207` EXL3) | `<=145 tok/s` (`Plasm` B=1 ceiling, `<=2K`) | **`36x-39.5x faster`** (`121.7K` in `28.4s`; Plasm unsupported `>2,048`) |
| **AMD R9700 (`UD-Q4_K_M` & Native `EXL3-INT8`, vs `Plasm`)** | **P3 Thread-Safe LRU / P5 OrderedDict (DFlash 2)** | **`587.7`** (`577.4` EXL3) / **`441.9 tok/s`** | `505.3` UEFI+64C / `418.8-430.1` Linux GPU (`Plasm`) | **`+16%`** vs Plasm UEFI+64C on P3, beats Plasm Linux GPU on P5 |
| **AMD R9700 (`UD-Q4_K_M` & Native `EXL3-INT8`, vs `Plasm`)** | **P1 Prose / P2 RPW-568 Math / P4 Fib Edit (DFlash 2)** | **`558.1`** / **`393.5`** / **`418.4 tok/s`** | `387.0` UEFI GGUF (`Plasm`) / `97.3-120.1` (`llama.cpp`) | Beats Plasm UEFI GGUF on P2 Math (`393.5` vs `387.0`) |
| **AMD R9700 (`UD-Q4_K_M` & Native `EXL3-INT8`, vs `llama.cpp`)** | **Code Rewrite (Suffix+DFlash2) & `128K` Sustained** | **`692.2`** (`661.1` EXL3) / **`614.9 Edit & 612.0 Gen @ 128K`** | `97.3 tok/s` (`llama.cpp`) / OOM `>2K` (`Plasm`) | **`7.11x`** vs `llama.cpp` (`637.0 tok/s` @ `32K` EXL3-INT8) |
| **AMD R9700 (`UD-Q4_K_M` & Native `EXL3-INT8`, vs `llama.cpp`)** | **Multi-User `B=4` Aggregate** | **`474.5 tok/s`** (`118.6/u`, `8.4ms` ITL) | `162.5 tok/s` (`40.6/u`) | **`2.92x faster`** (`383.3 tok/s` Native `EXL3-INT8`) |
| **AMD R9700 (`UD-Q4_K_M` & Native `EXL3-INT8`, vs `llama.cpp`)** | **Multi-User `B=8` Aggregate** | **`767.2 tok/s`** (`95.9/u`, `10.4ms` ITL) | `235.8 tok/s` (`29.5/u`) | **`3.25x faster`** (`644.9 tok/s` Native `EXL3-INT8`) |
| **AMD R9700 (Live 1M Ctx + `tq3` + Prefix Cache)** | **41.6K-Token 2-Turn Decode & Cached TTFT** | **`81.1-89.0 tok/s`** (`372 ms` cached TTFT) | `6.5 tok/s` *(prev unsplit TQ3)* | **`13.6x faster`** via 128-split GQA-shared Lazy-V TQ3 (`32.7 / 34.2 GB` VRAM w/ FLUX.3) |
| **NVIDIA DGX Spark (`UD-Q4_K_M`, vs `TensorFold`)** | **Short TTFT / `pp512` / `pp2048` Prefill** | **`57.2 ms`** / **`987.3`** / **`1,772.9 tok/s`** | `110.8-144 tok/s` *(TFQ5 #6286)* | **`+47.3%`** vs v0.52 (`dh=256` WMMA FA + `M16xN64` MoE, **`12.3x+`** vs TFQ5) |
| **NVIDIA DGX Spark (`UD-Q4_K_M`, vs `TensorFold`)** | **No-Spec AR (`tg128`)** | **`80.0 tok/s`** *(steady)* | `33.1` NVFP4 / `24.1` TFQ5 *(TF #6281/#6286)* | **`2.42x`** vs NVFP4 / **`3.32x`** vs TFQ5 (**`64/64 exact`** DFlash 2 & MTP) |
| **NVIDIA DGX Spark (`UD-Q4_K_M`, vs `TensorFold`)** | **Embedded MTP (`K=2`, Code / Math / Rewrite)** | **`131.6`** / **`138.4`** / **`171.1 tok/s`** | `58.1 tok/s` *(TensorFold #6281)* | **`2.27x-2.94x faster`** (`129.1` Sampled, `64/64` exact) |
| **NVIDIA DGX Spark (`UD-Q4_K_M`, vs `TensorFold`)** | **External DFlash 2 (Code / 2K ctx)** | **`201.2`** / **`150.7 tok/s`** | `41.4 tok/s` *(TensorFold #6281)* | **`4.86x faster`** (`+31.4%` 2K via Split-K Tree FA, **`227.1`** `rad run`) |
| **NVIDIA DGX Spark (`UD-Q4_K_M`, vs `TensorFold`)** | **External DFlash 2 (Math / Prose / Rewrite)** | **`211.2`** / **`145.0`** / **`217.1 tok/s`** | `41.4 tok/s` *(TensorFold #6281)* | **`3.50x-5.24x faster`** (also **`1.25x`** faster than TF RTX PRO 6000 `173.3`!) |
| **NVIDIA DGX Spark (`UD-Q4_K_M`, GB10 `sm_121`)** | **Multi-User `B=4` / `B=8` Aggregate** | **`223.6`** (`55.9/u`) / **`338.5 tok/s`** (`42.3/u`) | - | `17.9ms` / `23.6ms` ITL (`+8.1 tok/s` `B=4` via zero-LDS MoE) |

### Qwen3.8-27B & Qwen3.6-35B-A3B Native GPU Dense + MoE MTP (`--mtp`, AMD R9700 ROCm `gfx1201`)

Measured on **AMD Radeon AI PRO R9700** (32 GB GDDR6, `ctx=4096`) with tiled `dh=256` GQA prefill (`rad_llm_gqa_prefill_dh256_k`), unrestricted `nt8_k<2..8>` SUDOT4 GEMM across all `k` multiples of 32, vectorized `rad_zero_f32_v4_k`, W8A8 `xi8` invalidation, and shared-memory MoE activation caching (`64/64` exact greedy AR vs MTP parity on both models):

| Model / Workload (`ctx=4096`, AMD R9700 ROCm) | AR Baseline | Native MTP (`K=4`) | Native MTP (`K=6`) | Speedup & Details |
| --- | ---: | ---: | ---: | --- |
| **Qwen3.8-27B Prefill (`pp512` / `pp2048`)** | `1,258.6` / `830.0 tok/s` *(prev)* | **`1,460.2`** / **`1,689.0 tok/s`** | - | **`+103%` (`2.03x`)** `pp2048` via tiled `dh=256` GQA prefill (`52.6 ms` TTFT) |
| **Qwen3.8-27B Greedy Parity / Code** | `33.5 tok/s` (`64/64` ref) | `82.8 tok/s` (`2.48x`, `38.9ms` ver) | **`84.0 tok/s`** (`39.2ms` ver) | **`2.51x`** (`emit=4.21`, **`64/64` exact**) |
| **Qwen3.8-27B Math / Prose / Sampled (`T=1.0`)** | `33.5 tok/s` | `73.5` / **`54.4`** / **`79.8 tok/s`** | **`75.3`** / `53.2` / `57.7 tok/s` | **`2.25x`** Math / **`1.62x`** Prose / **`2.39x`** Sampled |
| **Qwen3.8-27B Code Rewrite (Suffix + MTP)** | `33.5 tok/s` | `209.5 tok/s` (`6.26x`, `emit=12.2`) | **`239.5 tok/s`** (`emit=14.25`) | **`7.16x`** over AR with 100% lossless verify |
| **Qwen3.6-35B-A3B Prefill (`pp512` / `pp2048`)** | `2,596.6` / `1,777.3 tok/s` *(prev)* | **`3,105.1`** / **`3,045.1 tok/s`** | - | **`+71%`** `pp2048` (`23.2 ms` short TTFT), `tg128` **`117.9 -> 135.9 tok/s` (`+15%`)** |
| **Qwen3.6-35B-A3B Code / Math / Prose (MoE MTP)** | `135.9 tok/s` | **`258.5`** / **`230.6`** / **`197.9 tok/s`** | - | **`1.90x`** Code (`emit=4.13`, `12.6ms` ver, **`64/64` exact**) |
| **Qwen3.6-35B-A3B Sampled (`T=1.0`) / Rewrite** | `135.9 tok/s` | **`219.8`** / **`516.8 tok/s`** | - | **`1.62x`** Sampled / **`3.80x`** Code Rewrite (`emit=12.21`) |

### Multi-User Continuous Batching (Single R9700)

![RAD Multi-User Scaling on Single R9700](../assets/rad_multiuser.svg)

| Workload | Throughput / Latency | Notes |
| --- | --- | --- |
| Cold Load (`ctx=262144`, DFlash 2) | **1.80 s** | On-GPU `Q4_0_SOA` + `hipGraph` capture |
| Short Prompt TTFT (`24 tok`, `B=1`) | **32.7 ms** | 8-warp LDS WMMA |
| Prefix-Cached TTFT (`1,645 tok`, `1,639` cached) | **21.2 ms** | Prefix-cache hit + Split-KV FlashAttention |
| `B=4` Batched DFlash 2 / Hybrid `K=128` | **618.2** / **2,901.4 agg tok/s** | `154.6` / `725.3 tok/s/user` |
| `B=8` No-Spec / DFlash 2 / Hybrid `K=128` | **620.1** / **964.7** / **3,934.2 agg tok/s** | `77.5` / `120.6` / `491.8 tok/s/user` (`+41.4%` via MoE WMMA) |
| `B=16` No-Spec / DFlash 2 / Hybrid `K=64` | **954.9** / **1,508.4** / **4,274.4 agg tok/s** | `59.7` / `94.3` / `267.1 tok/s/user` (`10.6 ms` ITL) |
| `B=32` No-Spec (MoE WMMA `b >= 32`) | **1,671.6 - 1,731.7 agg tok/s** | **`+41.6%` to `+46.7%`** vs prev `1,180.2` (`52.2-54.1 tok/s/user`, `18.5-19.1 ms` ITL) |
| Single-User Tree Verify (`RAD_TREE_B=16`, GQA-3 Shared KV) | **108.5 tok/s** Prose (`emit=2.73`) | **`+9.8%`** over chain (`98.8 tok/s`), 3x fewer KV reads per block |
| Live SSE (`B=1` / `B=4` / `B=8` Distinct Prompts, Fused Q8 SWA + 1-Kernel Reset + Adaptive `K`) | **237.7** (`148.7` code) / **265.7** / **381.2 agg tok/s** | **`40.6-43.3 ms`** / **`79.3 ms`** / **`103.0 ms`** TTFT (`+3.8%` `B=1`, `-5.2%` `B=8` TTFT) |
| Live SSE (`B=1` edit / `B=8` concurrent `temp=0.2`) | **1,074.8** / **3,306.5 agg tok/s** | `100.00%` bit-exact parity at `temp=0.0` |

---

## 2x NVIDIA DGX Spark (`sm_121`, CUDA + ConnectX-7 RDMA)

Running **DeepSeek-V4.1-Flash-1017 EXL3** (40 layers, 384 experts, 2/3/4/5/6-bit EXL3 `mul1`, 4-stream FP32 mHC Sinkhorn-Knopp, CSA2 MQA, Engram FP8, 3-layer DSpark MTP):

| Component / Workload | Measured Performance | Notes |
| --- | --- | --- |
| EXL3 `mul1` Tensor Core GEMV (`M=1`, 4-bit) | **269.9 GB/s** (**98.9% peak**) | `mma.sync.aligned.m16n8k16`, `<2e-5` rel_err |
| EXL3 `mul1` Tensor Core Prefill (`M=16..64`) | **21.02 TFLOPS** | Fused WHT-128 + `mul1` MMA (`__funnelshift_r` + warp-parallel `argmax` + `half2` add) |
| ConnectX-7 RoCE v2 RDMA AllReduce | **7 us** (**134x** vs TCP) | Zero-copy 4-slot race-free `cudaHostAllocMapped` + `libibverbs` |
| TP=2 Long-Context Prefill (`2K` / `5.5K` / `12K`) | **640.4** / **609.7** / **507.0 tok/s** | **`132.5 ms`** cold TTFT (`2.0x` vs vLLM) |
| TP=2 Pure Gen (`DSpark MTP` + CUDA Graphs) | **83.7 tok/s** warm (`63.3` code, **86.6** peak) | **`33.4-35.2 ms`** warm TTFT (`+4.5%` vs v0.40 via overlapped Q RoPE + expanded graphs) |
| TP=2 Hybrid (`K=128` Edit / 6.4K Web / 37K Cybara) | **212.6-269.5 tok/s** | `116.1 tok/s` 4-turn web avg, `99.4 tok/s` @ 37K |

### Qwen3.8-27B + inclusionAI UBTree Speculative Decoding (`Q4_K_M` + `inclusionAI/Qwen3.8-27B-UBTree`, Single NVIDIA DGX Spark `sm_121`)

Native UBTree parallel unigram proposer + CP-factorized residual bigram selector + DFS-preordered pruned supertree verification across 48 Gated DeltaNet (GDN) layers + 16 GQA (`dh=256`) layers, accelerated by bank-conflict-free pipelined `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` fused Q4_0/Q8_0 Tensor Core GEMMs, 8-warp GQA-shared tiled tree attention, DFS-preorder `need_store` GDN state compaction, single-pass register top-64 extraction, and zero-copy GPU feature gather (`64/64` exact greedy token-for-token parity vs AR baseline across all budgets):

| Workload (`ctx=4096`) | AR Baseline (`B=1`) | UBTree `N=16` | UBTree `N=24` | UBTree `N=32` | Speedup & Avg Emit |
| --- | ---: | ---: | ---: | ---: | --- |
| **Short Prompt TTFT (21 tok)** | `213.3 ms` *(prev)* -> **`100.6 ms`** | **`102.0 ms`** | **`102.1 ms`** | **`100.6 ms`** | **`2.12x` faster TTFT** via `mma.sync` Q4_0 + fused norm+Q8 |
| **Single-User Code** | `13.2 tok/s` | `58.4 tok/s` (`4.42x`, `emit=6.92`) | `61.9 tok/s` (`4.72x`, `emit=7.86`) | **`63.9 tok/s`** (`16.37ms` draft, `113.2ms` verify, `2.62ms` commit+inj) | **`4.85x`** (`emit=8.45`, `64/64` exact) |
| **Single-User Code (2K ctx)** | `13.1 tok/s` | `32.7 tok/s` (`2.48x`, `emit=6.42`) | **`50.3 tok/s`** (`20.4ms` draft, `120.6ms` verify) | `47.6 tok/s` (`3.61x`, `emit=7.25`) | **`3.83x`** (`emit=7.25`) |
| **Single-User Math** | `13.2 tok/s` | `43.7 tok/s` (`3.31x`, `emit=5.19`) | `45.1 tok/s` (`3.44x`, `emit=5.72`) | **`45.9 tok/s`** (`16.41ms` draft, `113.8ms` verify) | **`3.49x`** (`emit=6.15`) |
| **Single-User Prose** | `13.2 tok/s` | **`31.6 tok/s`** (`16.8ms` draft, `99.1ms` verify) | `30.1 tok/s` (`2.30x`, `emit=3.83`) | `30.7 tok/s` (`2.33x`, `emit=4.13`) | **`2.39x`** (`emit=3.74-4.13`) |

### Qwen3.8-27B & Qwen3.6-35B-A3B Native GPU Dense + MoE MTP (`--mtp`) + Expert-Grouped MoE + CUDA Graph Verify (NVIDIA DGX Spark `sm_121`)

Native 1-layer GPU Multi-Token Prediction (`QwenMtpDrafter`) supporting both dense (`model_mtp.safetensors`, ~240 MB `Q4_0_SOA`) and 256x8 MoE + gated shared-expert (`open_filtered` loading only `mtp.*` shards in 2 ms with on-GPU BF16->`Q4_0_SOA` expert stacking) MTP checkpoints, accelerated by **CUDA/HIP Graph verification (`rad_llm_gqa_tree_dpos`)**, **2-row/warp zero-shared-memory small-batch DP4A Q4_0/Q8_0 (`b=2..8`)**, **zero-sync GPU-chained MTP drafting**, **cooperative shared-memory Expert-Grouped Batched MoE (`b >= 8`)**, **16-lane half-warp MoE down for `n_ff <= 512`**, **zero-copy GDN verify**, **GPU-built `Q4_0_SOA` draft LM head**, **fused 1-kernel GPU Top-K/Top-P/Min-P sampler**, and **O(1) `SuffixIndex` prompt-copy hybrid**:

| Model / Workload (`ctx=4096`, Single DGX Spark) | AR Baseline | Native MTP (`K=4`) | Native MTP (`K=6`) | Speedup & Details |
| --- | ---: | ---: | ---: | --- |
| **Qwen3.8-27B Greedy Parity (AR vs MTP)** | Reference | **`64/64` exact** | **`64/64` exact** | 100% bit-exact greedy parity (`15.8s` cold load) |
| **Qwen3.8-27B Code** | `13.2 tok/s` | `38.6 tok/s` (`2.93x`, `81.2ms` ver) | **`39.7 tok/s`** (`23.7ms` draft, `82.3ms` ver) | **`3.00x`** (`emit=4.34`, verify `-13.7ms` vs eager) |
| **Qwen3.8-27B Code Sampled (`T=1.0, k=20, p=0.95`)** | `13.2 tok/s` | `29.2 tok/s` (`79.5ms` ver) | **`30.8 tok/s`** (`82.4ms` ver) | **`2.33x`** (`emit=3.45`, fused GPU sampler) |
| **Qwen3.8-27B Math** | `13.2 tok/s` | **`30.8 tok/s`** (`80.2ms` ver) | `29.9 tok/s` (`82.8ms` ver) | **`2.33x`** |
| **Qwen3.8-27B Prose** | `13.2 tok/s` | **`26.7 tok/s`** (`79.0ms` ver) | `24.6 tok/s` (`81.8ms` ver) | **`2.02x`** |
| **Qwen3.8-27B Code Rewrite (Suffix + MTP Hybrid)** | `13.3 tok/s` | `115.0 tok/s` (`8.66x`, `emit=12.2`) | **`121.0 tok/s`** (`emit=13.15`, `6.7ms` draft) | **`9.12x`** over AR with 100% lossless target verify |
| **Qwen3.6-35B-A3B Prefill (`pp512` / `pp2048`)** | `470.7 tok/s` *(prev `pp2048`)* | **`1,007.8`** / **`1,124.3 tok/s`** | - | **`2.39x`** faster prefill via `sm_x` Expert-Grouped MoE (`42.6 ms` TTFT) |
| **Qwen3.6-35B-A3B Greedy Parity (AR vs MoE MTP)** | Reference | **`64/64` exact** | **`64/64` exact** | 100% bit-exact greedy parity (`82.6 tok/s` No-Spec AR) |
| **Qwen3.6-35B-A3B Code (MoE MTP)** | `82.6 tok/s` | **`154.4 tok/s`** (`5.37ms` draft, `20.5ms` ver) | `125.0 tok/s` (`emit=4.47`) | **`1.87x`** (`emit=4.24` / `84.8%` acceptance at `K=4`) |
| **Qwen3.6-35B-A3B Code Sampled (`T=1.0, k=20, p=0.95`)** | `82.5 tok/s` | **`142.6 tok/s`** (`6.90ms` draft, `20.3ms` ver) | - | **`1.73x`** (`emit=4.10`, fused GPU sampler) |
| **Qwen3.6-35B-A3B Math / Prose (MoE MTP)** | `82.6 tok/s` | **`127.2`** / **`104.6 tok/s`** (`18.5ms` ver) | `105.4` / `83.4 tok/s` | **`1.54x`** Math / **`1.27x`** Prose |
| **Qwen3.6-35B-A3B Code Rewrite (Suffix + MoE MTP)** | `82.6 tok/s` | **`126.1 tok/s`** (`3.34ms` draft) | `107.3 tok/s` | **`1.53x`** |

### TurboQuant KV Cache Compression (`--kv-cache f16|tq4|tq3`, CUDA / ROCm / Metal)

Native randomized FWHT + Gaussian Lloyd-Max 3-bit/4-bit centroids + 1-bit QJL unbiased inner-product residual on K and rotated-space V accumulation across CUDA, ROCm, and Metal (supporting single-user decode, prefill, multi-user batching, TP/HAT, and UBTree tree verification/compaction):

| KV Cache Mode (`Qwen3.8-27B-Q4_K_M` + UBTree `N=32`, `dh=256`) | KV Memory Compression | `pp2048` Prefill | UBTree Code (`N=32`) | AR vs UBTree Parity | Generation Quality vs FP16 |
| --- | ---: | ---: | ---: | ---: | --- |
| **`f16`** *(baseline)* | `1.00x` (`1024 B/tok/head`) | `513.3 tok/s` | **`63.9 tok/s`** (`4.85x`) | **`64/64` exact** | Reference |
| **`tq4` (TurboQuant 4-bit + 1-bit QJL)** | **`3.46x`** (`296 B/tok/head`) | `440.2 tok/s` | **`60.6 tok/s`** (`4.74x`) | **`64/64` exact** | **100% character-exact match** vs FP16 |
| **`tq3` (TurboQuant 3-bit + 1-bit QJL)** | **`4.41x`** (`232 B/tok/head`, `3.62 b/el`) | **`584.0 tok/s`** (**`+13.8%`**) | **`58.1 tok/s`** (`4.54x`, `44.9` Math) | `36/64` exact | Near-identical coherent output (`47/48` chars exact) |

### DeepSeek-V4.1-Flash-1017 Zero-VRAM Multi-User Continuous Batching & 8-Slot Prefix Cache (`TP=2`, Live HTTP SSE)

Partitioning the existing `65,536`-token KV pool dynamically into `8 x 8,192` slots (`0` additional VRAM, `117 GiB / 121 GiB` used, preserving full `65K` context + DSpark MTP on `B=1`) with CUDA-Graph-captured multi-user decode (`rad_cuda_mqa_attn_sink_causal_multi_f16`, `rad_cuda_csa2_compress_pair_multi_f16`, `rad_cuda_kv_norm_rope_scatter_multi_f16`), race-free 4-slot RDMA receive buffers, stream-ordered device input buffers, trimmed `n_draft = k_ver - 1` Markov steps, and per-slot prefix caching (all 8 streams verified 100% bit-exact deterministic and coherent):

| Concurrency (Live HTTP SSE, Distinct Prompts) | Aggregate Decode (`tok/s`) | Per-User (`tok/s`) | Avg TTFT (Min) | Speedup vs Previous / Serialized Server |
| --- | ---: | ---: | ---: | ---: |
| `B=1` Warm (`DSpark MTP` + Tuned Multi-Block Conf + Fused `wq_b` WHT) | **`80.9-83.7 tok/s`** (`65.9 -> 80.9` live code, **`+22.8%`**) | `80.9-83.7` | **`33.4-38.0 ms`** | **`+22.8%`** live `B=1` code via calibrated multi-block DSpark + fused `wq_b` post-WHT (`split_k=1`) + 48-SM `wo_a` |
| `B=2` Concurrent | **`59.9-73.7 tok/s`** (`46.7 -> 59.9` mixed code+prose, **`+28.3%`**) | `30.0-36.9` | **`39.7 ms`** min (`86.0 ms` avg) | **`+28.3%`** live mixed `B=2` + **`3.0x`** faster avg TTFT (`261 -> 86 ms`) |
| `B=4` Concurrent (4 Distinct Prompts) | **`72.3-90.2 tok/s`** (`65.9 -> 77.6` mixed 4-prompt, **`+17.8%`**) | `18.1-22.5` | **`34.8 ms`** min (`112.1 ms` avg) | **`+17.8%`** live mixed `B=4` via fused `wq_b` WHT + `split_k=1` MoE (`>=128` CTAs) |
| `B=8` Cold (8 Distinct Prompts) | **`105.6-114.3 tok/s`** (`83.8 -> 105.6` mixed 8-prompt, **`+26.0%`**) | `13.2-14.3` | **`34.5 ms`** min (`140.4-192.5 ms` avg) | **`+26.0%`** cold `B=8` throughput + zero-stack fused inverse RoPE |
| `B=8` Warm (Multi-Slot Prefix Cache) | **`107.5-123.5 tok/s`** (`103.2 -> 107.5` mixed 8-prompt, **`+4.2%`**) | `13.4-15.4` | **`34.2 ms`** min (`140.4-215.8 ms` avg) | **`3.17x`** vs serialized, 100% bit-exact deterministic |
| `B=1` / `B=2` / `B=4` / `B=8` No-Spec (`--bench-multi`, L2 Swizzle + RDMA L2 Prefetch) | **`32.4`** / **`45.6`** / **`74.9`** / **`104.7 tok/s`** | `32.4` / `22.8` / `18.7` / `13.1` | - | 4-wide 2D L2 CTA swizzle + L1 no-allocate streaming prefill + overlapped RDMA `prefetch.global.L2` |

### Qwen3.8-Flash-Next (125B-A6B, `qwen4exp`, 100% GPU HC + Stacked `Q4_0` MoE + CUDA Graph, NVIDIA DGX Spark)

Full 100% GPU execution for `Qwen3.8-Flash-Next-UD-Q4_K_XL` (48 layers, 512x10 MoE, 4-stream low-rank Hyper-Connections with per-stream grouped RMSNorm and gated mean collapse, sigmoid-gated Gated DeltaNet recurrence, and contiguous stacked `Q4_0` MoE buffers) across CUDA, ROCm, and Metal, with full CUDA Graph decode capture and automatic 2-node HAT-PP pipeline sharding:

| Workload (`Qwen3.8-Flash-Next-UD-Q4_K_XL`, 125B-A6B) | Eager GPU (`B=1`) | CUDA Graph (`B=1`) | Notes |
| --- | ---: | ---: | --- |
| **Single-User Decode** | `29.9 tok/s` | **`32.0 tok/s`** (**`+7.0%`**) | 100% GPU HC + stacked 512-expert `Q4_0` MoE + sigmoid GDN |
| **Short Prompt Prefill (`28 tok`)** | `169.3 tok/s` (`165.3 ms`) | **`169.3 tok/s`** (`165.3 ms`) | Contiguous parallel-loaded stacked MoE tensors, 100% coherent EOS |

---

## Native GPU LoRA Distillation, Fine-Tuning & Built-In `rad eval` Benchmarks

Verified end-to-end live distilling **DeepSeek-V4.1-Flash-1017** (`2x NVIDIA DGX Spark`) into **Inkling-2-Mini** (`UD-Q4_K_XL-v2` on Apple M5 Max Metal 4.1 NAX) and evaluating all three models on RAD's 19-task real sandboxed execution harness (`rad eval`, covering HumanEval Python tests, Terminal-Bench bash workflows, SWE-Lite repository bugfixes, and GSM8K arithmetic):

- **Teacher Distillation (`rad distill`, `concurrency=4` against `2x DGX Spark`):** `20/20` responses generated in `71.42 s` (`14,990` chars).
- **Native GPU LoRA Training (`rad train`, Apple M5 Max Metal 4.1 NAX, `rank=16, alpha=32, epochs=15`):**
  - Total wall time: **`12.51 s`** (saved portable `13 MB` `.radlora` adapter).
  - Frozen GPU feature/logit extraction: **`745.4 tok/s`** (`2.26 s`).
  - LoRA analytic backprop + AdamW + exact active-set full-vocab CE: **`84,570.2 tok/s`** (`0.29 s`).
  - Training loss: **`1.5758 -> 0.8121`** (perplexity **`4.83 -> 2.25`**).

| Model / Adapter (`rad eval`, 19 Sandboxed Tasks) | Total Pass | HumanEval (8) | Terminal-Bench (4) | SWE-Lite (3) | GSM8K (4) | Avg Speed / TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Inkling-2-Mini Base (Apple M5 Max)** | **`18 / 19 (94.7%)`** | `8/8 (100%)` | `3/4 (75.0%)` | `3/3 (100%)` | `4/4 (100%)` | **`107.1 tok/s`** (`119.1 ms`) |
| **Inkling-2-Mini + DeepSeek-1017 LoRA (M5 Max)** | **`17 / 19 (89.5%)`** | `8/8 (100%)` | `2/4 (50.0%)` | `3/3 (100%)` | `4/4 (100%)` | **`105.0 tok/s`** (`99.7 ms`, `1.9%` overhead) |
| **DeepSeek-V4.1-Flash-1017 Teacher (2x DGX Spark)** | **`17 / 19 (89.5%)`** | `7/8 (87.5%)` | `3/4 (75.0%)` | `3/3 (100%)` | `4/4 (100%)` | **`56.9 tok/s`** (`176.2 ms`) |

---

## Optional Multi-Device HAT-TP / HAT-PP Cluster Networking (`rad-cluster`, OFF by default)

Verified live end-to-end across homogeneous 200 GbE RoCEv2 RDMA and heterogeneous cross-vendor (Apple Metal 4 + AMD ROCm RDNA 4 + NVIDIA Blackwell CUDA) fleets with zero-config UDP auto-discovery, native `libibverbs` one-sided RDMA (`IBV_WR_RDMA_WRITE_WITH_IMM`), bandwidth-proportional asymmetric sharding, overlapped microbatch HAT-PP prefill, hot-shard worker caching (`0.1 ms` warm reload), and lossless `fp32` / `fp16` / `3.55x` FP32-scale `q8-delta` wire codecs:

### Collective Latency (`dim=4096`, `60 layers`)

| Topology & Transport | Fleet | Aggregate BW | RTT | FP32 AllReduce | FP16 AllReduce | Q8-Delta AllReduce |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **2x DGX Spark (200 GbE RoCEv2 RDMA)** | 2x NVIDIA GB10 (`273 GB/s` each) | **`546 GB/s`** | **`1.90 us`** | **`5.76 us`** (`45.5 Gbps`) | **`15.06 us`** | **`18.84 us`** (`3.55x` wire) |
| **2x DGX Spark (200 GbE Kernel TCP)** | 2x NVIDIA GB10 (`273 GB/s` each) | `546 GB/s` | `140.0 us` | `411.7 us` | `749.6 us` | `997.6 us` |
| **Wired 1GbE (2-Vendor)** | AMD R9700 (`640`) + DGX Spark (`273`) | **`913 GB/s`** | `~210 us` | `545.3 us` | **`437.6 us`** | `479.3 us` |
| **Cross-OS LAN Auto-Discovery** | Apple M5 Max (`614`) + AMD R9700 (`640`) | **`1,254 GB/s`** | `3.38 ms` | `6,380 us` | `5,601 us` | **`4,283 us`** |

### Live End-to-End Multi-Device Generation Benchmarks

| Cluster & Model | Mode / Transport / Codec | Shard Split | Prompt / TTFT | Live Decode | Comm Overhead / Parity |
| --- | --- | --- | ---: | ---: | --- |
| **1x DGX Spark (`Qwen3-VL-4B-Q4_K_M`)** | **Single-Node CUDA Graph + `tile8` Q4** | `100%` | `24 tok`: **`35.2 ms`** (**12.1x** vs `426.7 ms`) | **`70.9 tok/s`** (**+15.7%** vs `61.3`) | 32-lane coalesced QKV/SwiGLU + CUDA Graph |
| **2x DGX Spark (`Qwen3-VL-4B-Q4_K_M`)** | **HAT-TP (RoCEv2 RDMA, `fp32`)** | `50% / 50%` | `24 tok`: **`29.2 ms`** (**14.6x** vs `426.7 ms`) | **`84.0-94.9 tok/s`** (**+34-46%**) | **`0.69-1.29 ms/tok`** (`9.8-18.2 us/call`), 100% exact |
| **2x DGX Spark (`Qwen3-VL-4B-Q4_K_M`)** | **HAT-PP Microbatch (RDMA, `fp16`)** | `18 / 18` layers | `545 tok`: **`293.4 ms`** (**`1,857.2 tok/s`**) | `62.4 tok/s` | Beats 1x Spark prefill via overlapped microbatches |
| **1x DGX Spark (`LFM3-1.7B-QAD-Q4_0`)** | **Single-Node CUDA Graph + `tile8` Q4** | `100%` | `26 tok`: **`15.6 ms`** (**23.7x** vs `370.1 ms`) | **`166.9 tok/s`** (**+13.2%** vs `147.5`) | Native small-`B` F32 + `tile8` Q4 + CUDA Graph |
| **2x DGX Spark (`LFM3-1.7B-QAD-Q4_0`)** | **HAT-TP (RoCEv2 RDMA, `fp32`)** | `50% / 50%` | `26 tok`: **`15.9 ms`** (**23.3x** vs `370.1 ms`) | **`171.9 tok/s`** (**4.44x vs TCP**) | **`0.87 ms/tok`** (`1.6 us` RTT), 100% char-exact |
| **1x / 2x DGX Spark (`Qwen3.8-27B-Q4_K_M`, 16 GB)** | **CUDA Graph (1x) / HAT-PP RDMA (2x)** | `100%` / `33+32` | `21 tok`: **`102.0 ms`** (`-52%` vs `213 ms`) | **`13.2 tok/s`** AR -> **`63.2 tok/s`** (**`4.80x` UBTree `N=32`**) | Exact GDN+GQA tree verify + bank-free pipelined `mma.sync.m16n8k32` Q4_0/Q8_0 (`64/64` exact greedy parity) |
| **AMD R9700 (`LFM3-1.7B` / `Qwen3-VL-4B`)** | **HIP Graph + 32-Lane Coalesced (`w32`) + Q8 Fix** | `100%` | **`10.0 ms`** / **`15.3 ms`** | **`337.3`** / **`160.3 tok/s`** | Fixed Q8 `p[8]` page fault + `gemv_q4_b1_w32_k` + HIP Graph |
| **M5 Max (Metal) + R9700 (ROCm) (`LFM3-1.7B`)** | **Auto-Discovered HAT-PP (`fp16`)** | `49.0% / 51.0%` | `27 tok`: **`49.2 ms`** (`549 tok/s`) | **`94.0 tok/s`** | Zero-config UDP discovery, 100% char-exact parity |
| **M5 Max (Metal) + R9700 (ROCm) (`Qwen3-4B`)** | **Auto-Discovered HAT-PP Microbatch (`q8`)** | `18 / 18` layers | `545 tok`: **`181.3 ms`** (**`3,005.4 tok/s`**) | **`85.0 tok/s`** | `0.2 ms` warm worker reload, coherent output |
| **3-Vendor: M5 Max + R9700 + Spark1 (`LFM3-1.7B`)** | **Asymmetric HAT-PP (`fp16`) & HAT-TP (`q8`)** | **`40.2% / 41.9% / 17.9%`** | `27 tok`: `347.5 ms` (PP) | **`57.6 tok/s`** (PP) / `3.3 tok/s` (TP) | Live Apple Metal + AMD ROCm + NVIDIA CUDA together |
