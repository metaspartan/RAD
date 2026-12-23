# Changelog

All notable changes to RAD are documented in this file.

## [v0.96.0]

### Added & Improved
- **Muse-Glimmer-1.5-30B Full Weight Format Support & HF Vision Loader** (`crates/rad-core/src/weights/`, `crates/rad-core/src/vision.rs`):
  - Added full weight loading and dequantization support for `INT8_q4` / `fractional_q4`, `int4_affine`, `int8_symmetric`, `compressed-tensors` `pack-quantized` (W4A8 / W4A16 + `GenesisRotation`), `W8A8-INT8`, AutoGPTQ/AWQ, EXL3-INT8 + `int8_w32`, NVFP4, MXFP4, MLX-4bit, GGUF, and HF Muse-Glimmer vision encoder weights (`25/25` `rad-core` weight tests passing).
- **Apple Silicon Metal 4 NAX & `dStreamer` Speculative Decoding Upgrades** (`kernels/metal/`, `crates/rad-core/src/dstreamer.rs`, `crates/rad-serve/src/bench.rs`):
  - Enabled INT8 NAX W8A8 MoE prefill by default at `pp512` on `>= 96 GB` Macs, lifting `pp512` by `+80%` and `pp2048` by `+100%`.
  - Enabled Metal `verify_graphs`, `MTLResidencySet`, zero-sync GPU `mtl_dstreamer_pack_verify_meta` & `mtl_llm_gqa_tree_splitk_dpos`, fused `hc4_slots8`, single-launch zero-barrier `mtl_nax_router_b8_f16`, looped `gu_act_grp4` / `dn_grp8` and 2D `hc_down` / `hc_up` / `gu_act` `b4` kernels up to `b <= 16`, `sorted_n64` MoE starting at `b >= 17`, direct `f16` output on chain GDN tree-roll, and macOS async token copy + prompt-suffix grafting for `df2_selector`.
- **`dStreamer` Auto-Enable, Multi-User Ring Drafting & ROCm/CUDA Speedups** (`crates/rad-core/src/dstreamer.rs`, `crates/rad-core/src/arch/`, `kernels/rocm/`, `crates/rad-serve/src/ui/`):
  - Auto-enabled `dStreamer` by default for supported models with O(1) sink-preserving ring KV, packed HIP-graph multi-user drafting, RDNA4 WMMA `dh=128` split-K tree attention, adaptive K/tree budgeting, and Studio UI auto-matching for `dStreamer` drafters.

### Fixed
- **Cross-Backend `post_res_rmsnorm` Shared-Memory WAR Race & `q8_1_blk.s` Integer Sum** (`kernels/metal/{rad_llm,rad_lowbit,rad_llm_opt,rad_moe,rad_q4hc_moe}.metal`, `kernels/rocm/rad_llm.hip`, `kernels/cuda/rad_llm.cu`, `kernels/metal/rad_metal_rt.mm`):
  - Fixed a warp-scheduling write-after-read race on `sm[0]` in `post_res_rmsnorm_q8` (`has_post != 0`, affecting `Muse-Glimmer-1.5-30B` and other post-norm architectures) across Metal, ROCm, and CUDA, plus a missing trailing barrier in `mtl_dsv41_tg_sum256`.
  - Fixed `q8_1_blk.s` writing `float` sums instead of integer `simd_sum(qi)` in `mtl_rad_llm_elem_gate_mul_q8_b1` and `mtl_b1_router_and_q8`, and added Metal command-buffer error logging. Verified `64/64 exact` greedy parity on both `Muse-Glimmer-1.5-30B` (`K=16`) and `Qwen4-35B-A3B` (`K=8`).

## [v0.89.0]

### Added & Improved
- **DeepSeek-V4.1-Flash-1214 (`rad-dsv41`, `rad-cuda`) EXL3 v3 (`mul1` Codebook), External 190 GB Engram Streaming & FP8 `sm_121` Prefill/Decode** (`crates/rad-dsv41/src/{engine,engram,mtp,multi,safetensors,sched,server,weights,main,cuda_ops}.rs`, `crates/rad-cuda/src/{comm,lib}.rs`, `kernels/cuda/{rad_exl3_mma,rad_exl3_prefill,rad_dsv41_dsa,rad_dsv41_fp8,rad_dsv41_mqa_multi,rad_dsv41_ops,rad_dsv41_router,rad_dsv41_vision,rad_rdma}.cu`):
  - Added full EXL3 v3 (`mul1` codebook, including half-bit `2.5`/`3.5`/`4.5` and `2..6`-bit weights) decode, grouped MoE, and native `sm_121` FP8 Tensor Core (`QMMA.16832`) prefill support (`exl3_pfdense_fp8_k` including 6-bit `wq_b`, `exl3_moe_mma_grouped_m64/m96_fp8_k`, and fused `RAD_FUSE_W2_ACCUM=1` prefill accumulation).
  - Added external 190 GB Engram shard streaming (`--engram-dir`, `--engram-host-rank`) with 64-thread `O_DIRECT` I/O pool, 1M-slot per-table RAM row cache, 8-thread parallel cache-hit `f16` decode, and chunk-ahead prefetching across TP=2 ranks.
  - Fixed two root causes of `M >= 128` prefill logit corruption: FP16 `inv_h2` overflow (`448.0f / s_wmax[0] > 65504`) turning sparse SwiGLU zero rows into `NaN` in rowwise FP8 quantization (`rad_exl3_mma.cu`, `rad_exl3_prefill.cu`), and a `w2` double-WHT fallback bug in `exl3_moe_mma_grouped_m64_prerot_k` (`rad_exl3_mma.cu`). Verified bit-for-bit exact `M=1` vs `M=153` and `M=273` parity on TP=2.
  - Aligned DSpark MTP drafter with DeepSeek-V4.1-1214 (`id == l` taps at layers `37, 38, 39` before attention, no Q unit-RMS norm, `pos_shift = 0`, exact 6-bit EXL3 draft `lm_head`, calibrated Spark TP=2 `chooseK` verify cost curve, and multi-user verify depths `k_ver = [6, 6, 4, 4]`), lifted adaptive OpenAI `prediction` Copy-Drafting to **`175.5 tok/s`**, and upgraded sampled speculative decoding (`T > 0`) to exact keyed Gumbel-Max coupling (`sample_from_dist` + `verify_coupled_gumbel_token`) enabling unbiased n-gram and copy-drafting at `T > 0` (`18/18` `rad-dsv41` unit tests passing including 200k-draw distribution & serial-exact coupling verification).
  - Verified live on **2× NVIDIA DGX Spark (`TP=2`, dual-rail 200GbE ConnectX-7 RoCEv2, `262K` ctx, `DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw` + external 190 GB Engram + DSpark MTP + Vision)**:
    - **Needle-in-a-Haystack (`8K / 32K / 128K`, up to `167,284` tokens @ 50% depth)**: **3/3 PASS** (`violet-harbor-7291`), plus clean post-250K (`249,029` tok) coherence (`17 * 23 = 391`) and uncensored technical generation (`58.8 tok/s`).
    - **Prefill (`2K -> 250K`, cold `O_DIRECT` Engram)**: `1,948` (`4K`), `2,060` (`8K`), `2,110` (`16K`), `2,134` (`32K`), `2,121` (`64K`), `2,064` (`128K`), `1,976 tok/s` (`249K`, `gen = 58.4–65.3 tok/s` out of long context).
    - **Decode**: Copy-Draft **`175.5 tok/s`**, Structured JSON **`91.9 tok/s`**, Code (`T=0`) **`64.8 tok/s`** (`71.7 tok/s` Rust ring), Prose `C=1..4` (`T=0.7`: `47.2 / 59.0 / 84.2 / 92.4 tok/s`, `T=0`: `45.7 / 93.7–100.5 tok/s`).
- **Cross-Platform Qwen4-35B-A3B Kernel & Speculative Engine Upgrades** (`crates/rad-core/src/{arch/{q4hc,standard,standard_multi_spec,standard_tree},suffix_spec,ubtree}.rs`, `crates/rad-serve/src/std_worker.rs`, `kernels/cuda/{rad_cuda_moe_mma,rad_cuda_mxfp8,rad_cuda_nvfp4_moe,rad_cuda_opt,rad_ops_cuda,rad_q4hc_moe,rad_qsa,rad_qsa_fp8}.cu`, `kernels/rocm/{build.sh,build_win.ps1,rad_gqa256_fast,rad_llm,rad_q2u_lm,rad_q4_prefill,rad_qsa,rad_wmma_gemm}.hip`, `kernels/rocm/rad_rocm_arch.cuh`):
  - Added Blackwell `sm_121a` MXFP8/NVFP4 MoE and FP8 QSA attention improvements, AMD RDNA3.5/RDNA4 (`gfx1151`/`gfx1201`) WMMA GEMM, GQA256, Q2U LM head, and Q4 prefill kernel optimizations, and scheduler/tree speculative decoding refinements.

## [v0.88.0]

### Added & Improved
- **AMD RDNA4 (`gfx1201`) FP8×FP8→FP32 QSA Attention Fix, EXL3-INT8 Auto-PLE Discovery & DFlash2 `Q8_0` Default** (`kernels/rocm/rad_qsa.hip`, `crates/rad-core/src/arch/ple.rs`, `crates/rad-core/src/ubtree.rs`):
  - Fixed RDNA4 FP8 QSA sparse tail loop (`tail_beg`) in `rad_qsa.hip` to quantize FP16 K tiles via `store_k8` instead of writing raw FP16 `uint4` into FP8 LDS (`sm_k`), restoring full long-context acceptance length (`emit=4.88` at 2K, `453.4 tok/s` decode and `5,381 tok/s` prefill at `32K` on AMD Radeon AI PRO R9700).
  - Added automatic sibling-directory GGUF PLE (`per_layer_token_embd.weight`) discovery in `PleState::try_load_st` (`RAD_PLE_GGUF` override preserved), enabling zero-flag coherent inference on HF `Qwen4-35B-A3B-EXL3-INT8` checkpoints (`6.0–7.0s` load, `11.30–11.71 ms` verify latency, `708.8 tok/s` code rewrite, `805.3 agg tok/s` B=8).
  - Upgraded default DFlash2 drafter precision from `Q4_0` to `Q8_0` (`RAD_UBTREE_FMT=q4` override preserved), lifting single-user decode by `+26.7%` on R9700 (`299.1 -> 378.9 tok/s` code, `12.86 ms/step` vs `ROCm/plasm` `15.10 ms/step`, `742.7 tok/s` code rewrite, `840.0 agg tok/s` B=8, `5,596 tok/s` prefill) and lifting DGX Spark decode & concurrency across workloads.
- **NVIDIA Blackwell (`sm_121a` DGX Spark) FP8/NVFP4 Prefill, Fused HC Ring & Speculative Decode Optimizations** (`kernels/cuda/{rad_cuda_mxfp8,rad_cuda_nvfp4_moe,rad_qsa_fp8,rad_qsa,rad_cuda_opt,rad_cuda_rt,rad_ops_cuda,rad_q2u_lm,rad_ubtree}.cu`, `crates/rad-core/src/arch/{standard,standard_multi,standard_multi_spec,q4hc,qsa,prefix_cache}.rs`, `crates/rad-core/src/suffix_spec.rs`):
  - Added interior-layer (`8..31`) NVFP4 prefill allowlist (`rad_llm_nvfp4_allow_w`) on GDN QKV/gate & shared MLP projections while keeping edge layers (`0..7`, `32..39`) and attention projections in exact MXFP8, plus opt-in `RAD_NVFP3_MOE` decode shadow (`rad_llm_nvfp3_allow_w`), FP8 QSA V/K shadows (`RAD_QSA_VFP8`, `RAD_QSA_KMX`), FP8 HC streams, fused HC ring transitions, and `skip_last_layer_tail` chunked prefill pruning.
  - Verified clean 7-lane **SparkModelBench (`1× DGX Spark GB10 TP=1`)** with zero manual env vars: **`82.3` SparkIndex** (`+3.9` over `v0.77.0`'s `78.4`; **20.0/20.0** fidelity with `0.6208` 32K NLL and **24/24** needles; `9,052 / 9,440 / 9,217 / 8,757 / 7,825 tok/s` cold prefill across `8K..262K`; `162.4 / 104.0 / 478.7 tok/s` decode; `16.61s` staggered C4; `10/12` quality), outperforming `vLLM + DFlash2` (`66.5`), `SGLang + DFlash2` (`66.9`), and `llama.cpp + DFlash2` (`50.5`).
- **Cross-Platform Multi-Engine Verification (`Qwen4-35B-A3B + DFlash2`, `2K–32K` Long Context)**:
  - **AMD R9700 (`ROCm`)**: RAD `4,657–5,596` prefill / `310–453` decode vs `llama.cpp` `2,770–3,322` / `57–63` and `Plasm` (`~140` prefill, hard-capped at `2048` ctx).
  - **Apple M5 Max (`Metal`)**: RAD `4,489–5,272` prefill / `210–328` decode vs `mlx-serve` `3,030–3,198` / `120–159` and `omlx` `1,522–3,010` / `137–169`.
  - **NVIDIA DGX Spark (`CUDA`)**: RAD `8,757–9,440` prefill (`8K–128K`) / `162–479` decode (`197–263` live `2K–32K` code) vs `vLLM + DFlash2` (`4,013–4,194` / `51–103`), `SGLang + DFlash2` (`3,696–3,889` / `93–264`), and `llama.cpp + DFlash2` (`40–76`).

## [v0.87.1]

### Fixed
- **DeepSeek-V4.1-Flash-1214 (`rad-dsv41`) Multi-Turn Tool-Call Loop & Empty-Think Collapse Fix** (`crates/rad-dsv41/src/server.rs`):
  - Fixed streaming SSE content filtering (`SseContentFilter`) to strip leading whitespace after `</think>` and trailing whitespace before `<｜DSML｜ calls>`, plus trimmed assistant tool-call content in `format_dsv41_prompt_with_images`, eliminating the runaway `\n\n` snowball (`2 -> 4 -> ... -> 100+` newlines) across multi-turn agent loops.
  - Stopped emitting fake empty `<｜Assistant｜><think></think>` pairs for historical assistant turns when OpenAI clients omit `reasoning_content` (now emits official DeepSeek-V4.1 `<｜Assistant｜></think>` dropped-thinking transitions while keeping `<｜Assistant｜><think>` on the active generation prompt), preventing in-context thinking collapse after 4–8 tool turns.
  - Aligned omitted default `reasoning_effort` from `25` to official DeepSeek-V4.1 default `75` (`"high"`).
  - Added cross-turn repeated tool-call loop detection (`detect_repeated_tool_loop`), prefix-cache-preserving `<｜System｜>` reminder + sampling bump (`apply_dsv41_tool_loop_guard`), and repeated-signature blocking + same-turn deduplication (`filter_dsv41_tool_calls`).
  - Added 3 regression unit tests (`rad-dsv41` **13/13 passed**) and verified live on **2× NVIDIA DGX Spark (`TP=2`, `56K–58K` context)**: poisoned 8-turn failing-command loop broke immediately with `625`-char reasoning, `0` leaked newlines, and `0` repeated blocked calls; 3-turn 56K autonomous tool workflow sustained **`99.73%` prefix cache hit** (`0.47–0.49s` TTFT) and converged cleanly.

## [v0.87.0]

### Fixed & Improved
- **DeepSeek-V4.1-Flash-1214 (`rad-dsv41`, `rad-http`, `rad-cuda`) Long-Context Cache Preservation, Multi-Slot DSA & Anti-Loop Sampling** (`crates/rad-dsv41/src/{sched,engine,multi,main,server,cuda_ops}.rs`, `crates/rad-http/src/lib.rs`, `crates/rad-cuda/src/comm.rs`, `kernels/cuda/rad_dsv41_router.cu`):
  - Fixed boolean precedence bug in `pick_slot_for_job` so solo long-context prompts (`>= 4096` tokens) stay pinned to Slot 0 and short background/tool-summary calls (`< 4096` tokens) route to LRU non-0 slots instead of evicting warm 40K+ conversation caches.
  - Enabled DSA Lightning Indexer (`use_dsa=true`) across all slots `0..7` by slicing the pre-allocated `idx_slots.k_cache` (`0` extra VRAM) with `dsa_slot_valid` promotion tracking across TP ranks and `kv_raw_base` offset in non-graph `draft_dspark`.
  - Added `rad_cuda_topk32_f16` + RDMA `all_gather_topk`, full OpenAI sampling/penalty parameters (`temperature`, `top_p`, `top_k`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed`), lossless speculative sampling (`step_speculative_sampled`), and automatic zero-overhead anti-loop guard (`detect_loop_next_token`).
  - Tightened `detect_degenerate_cycle`, stripped stray `</think>`/`<think>` tags in both streaming SSE and non-streaming responses, suppressed duplicate `think_close_id`, and added 13 unit/regression tests (`rad-http` 3/3 + `rad-dsv41` 10/10).
  - Verified live end-to-end on **2× NVIDIA DGX Spark (`TP=2`, `52K` prompt)**: cached TTFT **`0.14s`** (`99.92%` prefix hit after interleaved 3K background call, **714× faster** than ~100s prior), cold 52K TTFT **`43.61s`** at **`60.2 tok/s`** decode, deterministic sampled speculative decode at **`64.8 tok/s`**, zero loops and zero stray `</think>` tags.
- **Apple Silicon Metal 4 NAX Batched Prefill (`>10,300 tok/s`) & Faster `B=256` Decode** (`kernels/metal/{rad_llm_opt,rad_moe,rad_nax_flux2,rad_nax_gdn_chunk,rad_nax_qsa,rad_q2u_lm}.metal`, `rad_ops_{bridge,ext,flux_nax,q2u_lm,q4hc_moe}.mm`, `crates/rad-core/src/arch/{ops_ext,q4hc,standard,standard_multi_spec}.rs`):
  - Added direct-store W8A8 NAX GEMM/MoE paths, 8-row sliding-window + 4-SG block-triangular GDN chunk prep, FP16 residual/norm handoff across HC/shared MLP/slots8 inject, `ensure_slot_i8` FP16 preference, and `default_batch = 8192` on `>=90 GB` Apple Silicon while preserving the `min_free` guard for high-concurrency serving.
  - Verified on **Apple M5 Max (40 cores, 128 GB, Metal 4.1 NAX)** with `64/64` exact parity (`cjk=0`, `17*23=391`):
    - **`Qwen4-35B-A3B` batched prefill (`b64_16k`, 15,798 tok)**: **`10,647.1 tok/s` GPU** (`1,483.8 ms`) / **`10,356.7 tok/s` wall-clock** (`1,525.4 ms`).
    - **`LuceQwen4-35B-Fast` batched prefill (`b64_16k`, 15,862 tok)**: **`10,447.9 tok/s` GPU** (`1,518.2 ms`) / **`10,169.8 tok/s` wall-clock** (`1,559.7 ms`).
    - **`LuceQwen4-35B-Fast` `B=256 K=3` decode (`65,536` tok)**: **`2,922.0 tok/s`** pure decode / **`2,688.6 tok/s`** full end-to-end wall-clock (`ttft=1.95..1.99s`, up from `2,850.0` / `2,606.1 tok/s` in `v0.86.0`).

## [v0.86.0]

### Added & Improved
- **Native Pure-Rust + GPU Dec 2026 Audio Models: Stable Audio 3 (Medium / Small Music / Small SFX) & Qwen3-TTS-12Hz** (`crates/rad-audio/src/{stable_audio3,codec,tts,pipeline,config,lib}.rs`):
  - Added full native GPU-accelerated inference for **Stable Audio 3** (`stable_audio_3_medium`, `stable_audio_3_small_music`, `stable_audio_3_small_sfx`, both distilled 8-step and base CFG checkpoints) with `T5Gemma-b-b-UL2` text encoder (`28`-layer RoPE + RMSNorm + GeGLU), `D=1536` `24`-layer / `D=1024` `16`-layer DiT with QK-norm, rotary embeddings, cross-attention, and dual-scale stereo `SAME-L` / `AutoencoderOobleck` 44.1 kHz decoder.
  - Completed zero-stub native **Qwen3-TTS-12Hz** (`LibraCodecDecoder::load_qwen3` + `Qwen3TtsEngine`) speech synthesis and codec support across all RAD backends.
  - Verified live end-to-end (`rad audio` + `rad serve` `/v1/audio/generations` HTTP 200) on **Apple M5 Max** (`Stable Audio 3 Medium`, `0.80s` load, 8s stereo 44.1 kHz WAV in **`2.41s`**, **`RTF=0.302`**) and **AMD Radeon AI PRO R9700** (`Stable Audio 3 Small Music`, 8s stereo 44.1 kHz WAV in **`1.62s`**, **`RTF=0.202`**).
- **Apple Silicon Metal 4 NAX Optimizations for Qwen4-35B-A3B & LuceQwen4-35B-Fast** (`kernels/metal/{rad_nax_qsa,rad_nax_gdn_chunk,rad_q2u_lm}.metal`, `rad_ops_{q4hc_moe,q2u_lm,ubtree,qsa,bridge}.mm`, `rad_metal_rt.mm`, `crates/rad-core/src/{ubtree.rs,arch/{standard,standard_multi_spec,q4hc}.rs}`, `crates/rad-serve/src/std_worker.rs`):
  - Upgraded QSA attention (`mtl_nax_qsa_gqa8_dh256_qg8`) to sparse-as-dense `BN=64` NAX tiles with hoisted loop-invariant masks and `kpool=16` bit-shift indexing (**`-33%`** attention latency on `pp4k`, `73.9 ms → 49.7 ms`).
  - Fused `Xi8` + `sx` row quantization directly into `mtl_llm_hc4_inject_group_rmsnorm_q8_sh` and `mtl_llm_shared_gate_res_hc4_inject_group_rmsnorm_q8_sh`, eliminating 78 `[b, 8192]` `mtl_nax_f16_to_i8_row` passes per forward pass.
  - Added batched multi-user causal GQA prefill (`use_dpos=2` triangle path collapsing 2,560 serial calls into 20 dispatches), zero-init batched GDN prefill (`has_prev=-2`), single-dispatch `all256` GDN conv/SSM commit kernels (`mtl_llm_gdn_commit_conv_all256`, `mtl_llm_gdn_commit_ssm_all256_128`), vectorized `half4` `mtl_nax_gdn_chunk32_prep`, 4-SG `16x128`/`32x128` W8A8 MoE kernels, and adaptive `min_free` guard in `q4hc_get_moe_w8` to eliminate macOS VM compression under `B=256` serving.
  - Uncapped `max_batch` from `max_ctx` on `>=60 GB` Apple Silicon, tuned multi-user burst coalescing & macOS `B>128` DFlash2 draft depth (`K=3`), and fixed `ple_prev_tokens` reset in `prefill_multi_seqs`.
  - Verified on **Apple M5 Max (40 cores, 128 GB, Metal 4.1 NAX)** with `cjk=0` and exact greedy parity (`17*23=391`):
    - **`LuceQwen4-35B-Fast` `B=256 K=3`**: **`2,858.1 tok/s`** pure decode (`2,850.0 tok/s` sustained over `65,536` tokens / **`2,606.1 tok/s`** full end-to-end wall-clock including 10.6k prompt tokens).
    - **`Qwen4-35B-A3B` `B=256 K=3`**: **`2,689.9 tok/s`** pure decode (`1,816.7 tok/s` `--no-spec` baseline).
    - **`Qwen4-35B-A3B` prefill**: **`6,605.9 tok/s`** single-seq `pp4k` (`3,962` tokens in `599.8 ms`, **`+28.4%`** over `5,143.7 tok/s`), **`6,310.6 tok/s`** `pp8k`, and **`7,052 tok/s`** batched `B=256` prefill.

## [v0.85.0]

### Added & Improved
- **DeepSeek-V4.1-Flash-1214 (`rad-dsv41`) Tiled EXL3 Memory Layout & Near-Peak GB10 Bandwidth Kernels** (`crates/rad-dsv41/src/{weights,engine,main}.rs`, `crates/rad-cuda/{build.rs,src/lib.rs}`, `kernels/cuda/{rad_exl3_mma,rad_exl3_prefill,rad_dsv41_fp8,rad_dsv41_router}.cu`):
  - Reordered EXL3 `trellis` weights at load time into contiguous `[N_blks, K_tiles, 8, tile]` blocks (`tile_exl3_nbk8_into`, zero extra VRAM) across dense, MoE expert slabs, and LM head, eliminating multi-hundred-KB DRAM row strides and lifting cold-DRAM bandwidth on GB10 (`255.7 GB/s` raw ceiling) to **`266 GB/s`** (`wq_b`), **`244 GB/s`** (`wo_b`), **`237 GB/s`** (`wo_a`), **`245 GB/s`** (`head 8bpw`), and **`224–242 GB/s`** (`MoE 2.5bpw`).
  - Rewrote `exl3_mma_m16_mul1_k`, `exl3_mma_m16_sparse_nblks_k`, `exl3_batched_group_mma_m16_mul1_k`, `exl3_moe_mma_w13_grouped_m16_k`, and `exl3_moe_mma_grouped_m16_mul1_k` to use linear double-buffered `cp.async.cg.L2::256B` streaming, bank-conflict-free padded `s_x` shared-memory staging, zero-spill register bounds (`__launch_bounds__(256, 3)` on `w13`), and fused `M=1` grouped MoE dispatch (`-26%` latency at `M=1`).
  - Upgraded 2-bit Lloyd-Max `head_screen` (`int2_g64_mma_m16_f16_k` + `exl3_to_int2_g64_k`) to contiguous `[n_blk, k_stage]` tiling, paired 128-K async `cp.async` scale+weight staging, register-shuffled `LM2_H2` LUT (`__shfl_sync`), and warp-parallel `head_screen_select_nblks_k` (`520–569 us` total screen+sparse head at `202–218 GB/s`).
  - Added coalesced 16-byte `uint4` MoE router kernels (`moe_gate_logits_coal1_f16_k` + `moe_gate_logits_coal_f16_k<M_MAX>`) and 16-byte `uint4` Markov head reads (`markov_argmax_conf_i8_stage1_f16_k`, `241 GB/s`), and recalibrated the DSpark MTP verification cost model (`ver_ms_at`) to match true 384-expert MoE bandwidth scaling.
  - Fixed a CUDA graph capture invalidation bug (`cudaErrorStreamCaptureInvalidated`, `rc=901`) on prefix-cached repeats and large n-gram drafts by pre-warming both main and auxiliary cuBLAS handles/workspaces outside stream capture (`rad_cuda_exl3_cublas_warmup`, `rad_cuda_fp4_moe_init_meta`), switching graph capture to `CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL`, and keeping `m >= 128` cuBLAS paths outside graph capture.
  - Verified **100% exact greedy parity** on both TP=1 and TP=2 and live on **2× NVIDIA DGX Spark (`TP=2`, ConnectX-7 RoCE v2, `1M` ctx, OpenUncensored overlay, DSpark MTP + Vision)**: `code_edit_256` **`77.4 tok/s`** (`+9.9%` vs `v0.84.0`), `rust_lru_512` **`72.5 tok/s`** (`+22.1%`, **`84.1 tok/s`** on prefix-cache hit), `py_alg_256` **`72.3 tok/s`** (`+7.3%`), `prose_256` **`57.5 tok/s`** (`+8.3%`), and multi-user `B=4` **`153.2–158.0 agg tok/s`** (`38.3–39.5 tok/s/user`, `+8.7–12.1%`).

## [v0.84.0]

### Added & Improved
- **DeepSeek-V4.1-Flash-1214 (`rad-dsv41`) CUDA Kernel Optimizations on 2× DGX Spark (`sm_121a`)** (`kernels/cuda/rad_exl3_mma.cu`, `rad_dsv41_router.cu`, `rad_dsv41_fp8.cu`, `rad_exl3_prefill.cu`, `crates/rad-dsv41/src/{cuda_ops,engine,multi}.rs`):
  - Hoisted non-power-of-2 integer divisions out of the inner `K` loops in grouped EXL3 MoE (`exl3_moe_mma_w13_grouped_m16_k` and `exl3_moe_mma_grouped_m16_mul1_k`), precomputed `s_mrs[16]`, and split `compute_x1_wht`/`compute_x3_wht` to overlap WHT128 with `cp.async` weight loads while eliminating 40 `__syncthreads()` barriers per CTA (**2.11× faster MoE** at `M=11`: `652 us → 309 us`, full 40-layer forward `48.7 ms → 36.4 ms`, **1.34× faster**).
  - Added split-K Tensor Core `moe_gate_logits_mma_smallm_f16_k<M_TILES>` (`M_TILES=1,2,3` for `2 ≤ M ≤ 47`) reading `gate_w` once across 48 CTAs and lowered the `mhc_coeff_proj_24_8tok_k` dispatch threshold to `M ≥ 64`.
  - Fused `blk_max` reduction into `int2_g64_mma_m16_f16_k`'s epilogue (removing the separate `head_screen_blkmax_k` kernel pass), expanded 2-bit `head_screen` (`head_proj`) up to `M ≤ 32`, and wired it into `step_batch`, `step_batch_last`, `step_multi`, and `prefill_multi`.
  - Added load-time `rad_cuda_exl3_cublas_warmup()` to eliminate the ~330 ms first-prefill cuBLAS lazy cubin stall (**10.0× faster first prefill** at `M=2048`: `14,905 ms → 1,497 ms`, `1,368 tok/s`).
  - Verified live on **2× NVIDIA DGX Spark (`TP=2`, ConnectX-7 RoCE v2, `1M` ctx, OpenUncensored overlay, DSpark MTP + Vision)**: `code_edit_256` **`70.4 tok/s`**, `py_alg_256` **`67.4 tok/s`**, `rust_lru_512` **`59.4 tok/s`**, multi-user `B=4` **`140.9 agg tok/s`** (`35.2 tok/s/user`), and `B=8` **`204.6 agg tok/s`** (`25.6 tok/s/user`, **+35% vs `v0.82.0`**).
- **Universal Multi-Format `rad weightdojo` Converter (`convert` / `quantize` / `repack` / `inspect` / `verify`)** (`crates/rad-core/src/weights/weightdojo_fmt.rs`, `weightdojo.rs`, `crates/rad-serve/src/weightdojo_cmd.rs`):
  - Expanded `rad weightdojo` from EXL3-only to a universal pure-Rust converter across **18 output formats**: `exl3`, GGUF v3 (`q8_0`, `q4_0`, `q4_k`, `q4_k_m`, `q5_k`, `q5_k_m`, `q6_k`, `q2_k`, `iq4_nl`, `f16`, `bf16`, `f32`), and Safetensors (`fp8` UE8M0, `nvfp4`, `mlx4`, `mlx8`, `st_bf16`, `st_f16`).
  - Supports cross-container conversion (`HF Safetensors ↔ GGUF`, `GGUF → GGUF`, `GGUF → EXL3/FP8/NVFP4/MLX`), mixed-precision overrides (`--expert-format`, `--dense-format`, `--head-format`, `--embd-format`, `--keep-names`), full GGUF v3 metadata & tokenizer synthesis from HF `config.json`/`tokenizer.json` (or passthrough from GGUF inputs), and universal `inspect` + `verify` across all supported formats.
- **Zero-Stub Kernel Parity Across Metal & CPU + Windows CPU & CI Fixes** (`kernels/metal/rad_q4hc_moe.metal`, `rad_ops_q4hc_moe.mm`, `kernels/cpu/rad_ops_cpu_llm.cpp`, `rad_ops_cpu_stubs.cpp`, `crates/rad-hip/build.rs`, `.github/workflows/ci.yml`):
  - **Metal**: Implemented fused `mtl_llm_moe_route_and_group_256` and wired `rad_llm_moe_route_and_group` (replacing previous stub).
  - **CPU**: Implemented 21 previously stubbed kernels in `rad_ops_cpu_llm.cpp`: `rad_llm_cap_pack_f32`, `rad_llm_cap_gather_f32`, Vision ViT (`rad_vit_attn_f32`, `rad_vit_merge_2x2`), all 11 3D generation kernels (`rad_3d_gelu`, `rad_3d_layernorm_adaln`, `rad_3d_qk_rmsnorm_rope3d`, `rad_3d_rope2d`, `rad_3d_sparse_gather`, `rad_3d_sparse_conv3d`, `rad_3d_varlen_attn`, `rad_3d_conv3d_dense`, `rad_3d_channel_ln_silu`, `rad_3d_pixel_shuffle3d`, `rad_3d_strided_gated_add`), and all 6 native EXL3 int8 kernels (`rad_llm_exl3_i8_supported` now returns `1`, `rad_llm_gemm_exl3_i8`, `rad_llm_moe_exl3_i8_{gu_act,dn,fused}_grouped`, `rad_llm_shexp_exl3_i8`).
  - **Build & CI**: Fixed `crates/rad-hip/build.rs` so `RAD_BACKEND=cpu` on Windows links `kernels/cpu/rad_ops.lib` instead of `amdhip64.lib`, and set `RAD_OPS_LIB` in `.github/workflows/ci.yml` `rust-check` so universal Linux unit tests run against the freshly built CPU backend.

## [v0.83.0]

### Added & Improved
- **Cross-Hardware `DeepSeek-V4.1-Flash-1214` (`deepseek41` GGUF) Support Across CUDA, ROCm, Metal & CPU** (`crates/rad-core/src/arch/dsv41.rs`, `config.rs`, `standard.rs`, `q4hc.rs`, `ops_ext.rs`, `crates/rad-serve/src/std_worker.rs`, `kernels/{cuda,rocm,metal,cpu}`):
  - Added full native support for sharded `general.architecture = deepseek41` GGUFs (including `AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF` `IQ1_M` / `IQ2_XXS` / `Q2_K-Fast` with zero-tensor metadata shard 1 and 110+ GB `IQ4_NL` Engram shard 3).
  - Implemented all 5 DeepSeek-V4.1 native compute primitives across **CUDA, ROCm HIP, Apple Metal, and CPU**: 4-stream Sinkhorn mHC pre-mix & 20-iter doubly-stochastic stream mixing (`rad_llm_dsv41_mhc_pre_mix`, `rad_llm_dsv41_mhc_sinkhorn_mix`), fused Engram gating (`rad_llm_dsv41_engram_gate`), CSA2 gated pair compression with YaRN/inverse-RoPE (`rad_llm_dsv41_kv_prep`), and MQA + `attn_sinks` attention (`rad_llm_dsv41_mqa_attn`).
  - Added `expert_gating_func = 4` (`sqrt(softplus(x))`) MoE top-k routing, `ActKind::SwiGluClamped` (`10.0` clamp across all dense, fast-path, Q4_0 MoE, and raw IQ/K MoE kernels), grouped `attn_output_a` slicing (`load_linear_gpu_row_range`), and DeepSeek-V4.1 native chat templating.
  - Added SSD-streamed `Dsv41EngramState` (`per_layer_token_embd.weight` `IQ4_NL` direct disk + bounded RAM LRU, `0 MB` VRAM table).
- **Automatic `<= 12 GB VRAM` Hybrid VRAM + RAM + NVMe SSD MoE Streaming (`--max-vram-mb`)** (`crates/rad-core/src/weights/ssd_stream.rs`, `crates/rad-core/src/arch/{q4hc,standard}.rs`, `crates/rad-serve/src/main.rs`):
  - Added automatic hybrid streaming detection (`should_auto_ssd_stream`) whenever MoE experts + dense weights exceed available GPU VRAM or `--max-vram-mb <MB>` (`RAD_MAX_VRAM_MB`) is set, with deferred post-load VRAM budgeting (`compute_post_load_vram_budget` + `finalize_ssd_moe_layers`) bucketed proportionally per `(gate_type, up_type, down_type)` tuple so mixed-quant GSQ-RCO models waste zero VRAM.
  - Upgraded `SsdMoePool` to support **native raw GGUF IQ/K GPU streaming** (`IQ1_M`, `IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q2_K`..`Q6_K`) on CUDA with zero CPU dequant/requant (~2.9× more cached experts per GB of VRAM), while automatically falling back to universal Q4_0 SOA streaming on ROCm, Metal, and CPU.
  - Added `HostEmbedTable` for on-demand host/SSD `token_embd.weight` lookup (`0 MB` VRAM) in tight-VRAM hybrid mode.
  - Added unit tests for DeepSeek-V4.1 math parity and 4-shard hybrid `deepseek41` GGUF end-to-end execution (32/32 tests passing on both CPU and RTX 5080 Blackwell `sm_120a`), and verified live on **RTX 5080** with a 37 GB mixed-quant GSQ-RCO MoE + n-gram GGUF: auto-hybrid ran coherently at **`11,570 MiB`** peak VRAM under `--max-vram-mb 11500` (`11.3 tok/s`) and **`8,401 MiB`** peak VRAM under `--max-vram-mb 8192` (`15.9 tok/s`).

## [v0.82.0]

### Added & Improved
- **`rad weightdojo` — Native Pure-Rust EXL3 Trellis Quantizer, Repacker, Inspector & Verifier** ([weightdojo.rs](crates/rad-core/src/weights/weightdojo.rs), [weightdojo_cmd.rs](crates/rad-serve/src/weightdojo_cmd.rs)):
  - Added first-class `rad weightdojo` CLI (`quantize`, `repack`, `inspect`, `verify`, alias `rad dojo`) for streaming shard-by-shard EXL3 quantization with zero Python/PyTorch dependencies.
  - Supports BF16, FP16, F32, FP8-UE8M0 (32×32 block-scaled), and existing EXL3 inputs across `2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0 bpw` and `mcg`, `mul1`, `int8`, and `3inst` codebooks using `FWHT128` incoherence rotation (`suh`/`svh`), cyclic beam-Viterbi trellis DP, and per-chunk least-squares scale refinement.
  - Supports mixed-precision recipes (`--expert-bits`, `--dense-bits`, `--head-bits`, `--adaptive-eb`), safetensors `--overlay` / `--only-overlay` baking, automatic `model.safetensors.index.json` + `quantization_config` emission, and exact round-trip verification against `decode_exl3_matrix_f32`.
- **DeepSeek-V4.1-Flash-1214 TP=2 Tiled FP8-UE8M0 MMA (`2.3×` Faster Dense) & 2-Bit Lloyd-Max `head_screen`** ([rad_dsv41_fp8.cu](kernels/cuda/rad_dsv41_fp8.cu), [rad_exl3_prefill.cu](kernels/cuda/rad_exl3_prefill.cu), [rad_exl3_mma.cu](kernels/cuda/rad_exl3_mma.cu), [weights.rs](crates/rad-dsv41/src/weights.rs), [engine.rs](crates/rad-dsv41/src/engine.rs)):
  - Added load-time `[N/32, K/128, 32, 128]` contiguous FP8 weight tiling with 128-byte coalesced `cp.async` double-buffered `fp8_ue8m0_mma_k128_f16_k<M_TILES>` (`M≤16` and `M=17..32` single-read) and `fp8_ue8m0_group_mma_k128_f16_k`, lifting DRAM-cold `wo_b`/`wq_b` bandwidth from **`97 GB/s → 217–219 GB/s`** (`222 us → 96.7 us`, `2.3×` faster, `cos = 1.000000`).
  - Added 2-bit Lloyd-Max `g=64` shadow LM head (`93 MB` built in `8.3 ms` on GPU) + sparse exact `8bpw` `n_block` re-score (`rad_cuda_int2_g64_screen_f16` + `rad_cuda_exl3_mma_sparse_nblks_f16`, **`1.79×`** faster drafting) while keeping lossless exact `8bpw` verification.
  - Verified live on **2× NVIDIA DGX Spark (`1M` ctx, OpenUncensored overlay)**: `code_edit_256` **`84.8–85.4 tok/s`** (`2.03×` vs `v0.80.0`), `rust_code_512_warm` **`78.3 tok/s`** (`48 ms` TTFT), `uncensored_320` **`57.4 tok/s`**, multi-user `B=4` **`121.0 agg tok/s`** (`30.2 tok/s/user`, `3.49×` faster), and `B=8` **`144–152 agg tok/s`**.

## [v0.81.0]

### Improved & Fixed
- **DeepSeek-V4.1-Flash-1214 TP=2 + DSpark MTP Major Speedups (`2.5bpw mcg` + `FP8/FP4` + `INT8` Markov)** (`kernels/cuda/rad_exl3_mma.cu`, `kernels/cuda/rad_dsv41_fp8.cu`, `kernels/cuda/rad_dsv41_router.cu`, `kernels/cuda/rad_dsv41_dsa.cu`, `kernels/cuda/rad_exl3_prefill.cu`, `crates/rad-dsv41/src/{engine,multi,mtp,weights,cuda_ops}.rs`):
  - Added fused `2.5bpw mcg` MoE `w1+w3+SwiGLU+next_suh WHT128` (`exl3_moe_mma_w13_grouped_m16_k`) and 4-sub `cp.async` double-buffered `w2` (`exl3_moe_mma_grouped_m16_mul1_k`), cutting 40-layer MoE decode time by **1.46–1.49x** (`27.3 ms -> 18.7 ms` at `M=6`, `52.0 ms -> 34.8 ms` at `M=11`).
  - Replaced `141,696` individual per-expert `cudaMalloc` allocations with `387` contiguous 256B-aligned per-layer `ExpertSlab` allocations (`366x` fewer allocations, batched per-projection TP=2 weight transfer), reducing per-Spark RAM footprint at full `1M` (`1,048,576`) context from **`115 GiB` (+ `3.7 GiB` swap)** down to **`101–102 GiB` (`19 GiB` free)**.
  - Double-buffered `cp.async` FP8-UE8M0 MMA (`fp8_ue8m0_mma_m16_f16_k` and `fp8_ue8m0_group_mma_m16_f16_k`) and raised direct MMA threshold to `M <= 64`, eliminating full-matrix FP8 dequant+cuBLAS overhead on 4-block DSpark (`M=21`) and multi-user decode (`B=4..8`).
  - Added register-unrolled grouped fused `w1+w3` FP4-UE8M0 MTP MoE (`fp4_ue8m0_moe_w13_grouped_f16_k`, `238.5 GB/s` vs `79 GB/s`) and grouped `w2` reuse with warp-convergent `kb_lim` padding for non-32-multiple `K=1152`.
  - Quantized the DSpark Markov head to L2-resident row-scaled INT8 (`16.55 MB` per rank) for both single-user (`rad_cuda_markov_argmax_conf_i8_f16`, **6.26x faster** with exact argmax parity) and multi-user (`rad_cuda_markov_argmax_multi_i8_f16`), plus online throughput-optimal DSpark block stopping and opt-in `RAD_DRAFT_HEAD_Q4=1` tiled `INT4_g32` draft LM head.
  - Enabled per-layer CUDA Graph capture across all 38 non-Engram layers when Engram layers are loaded.
  - Fixed a `d_z_aux` FP16 scratch overflow on `mtp.main_proj` (`M > 16`) and per-stream `cublasHandle_t` caching across main/aux CUDA Graph streams, boosting multi-user `B=4` DSpark draft acceptance from **`4.3% -> 53.2%`** and aggregate `B=4` throughput from **`34.7 -> 111.4 tok/s` (+221%, 3.21x)**.
  - Verified live on **2x NVIDIA DGX Spark (TP=2, ConnectX-7 RoCE v2, `1M` ctx, OpenUncensored overlay)**: `py_fib_512` **`80.9 tok/s`** (was `47.3`, **+71%**), `code_edit_256` **`71.2–75.4 tok/s`** (was `42.1`, **+69–79%**), `rust_code_512` **`71.3 tok/s`** (was `52.8`, **+35%**), `uncensored_320` **`52.6 tok/s`** (was `43.3`, **+21%**), multi-user `B=4` **`111.4 agg tok/s`** (`27.8 tok/s/user`), and multi-user `B=8` **`150.8 agg tok/s`** (`18.8 tok/s/user`).

## [v0.79.1]

### Fixed & Improved
- **Long-Context Multi-Turn Prefix Reuse Across Interleaved Requests (Fixes #4)** (`crates/rad-core/src/mflashkv.rs`, `crates/rad-core/src/arch/prefix_cache.rs`, `crates/rad-core/src/qwen_mtp.rs`, `crates/rad-core/src/ubtree.rs`, `crates/rad-serve/src/mflash_hook.rs`, `crates/rad-serve/src/std_worker.rs`):
  - Removed the hardcoded `32,768`-token spill cap in `mflash_spill_in_place`; MFlashKV now spills any in-place GPU snapshot up to `max_ctx` (e.g. `100K–256K` tokens) gated on estimated snapshot byte size against the configured RAM/SSD pool budget (with an explicit warning log if a snapshot exceeds budget instead of silent eviction).
  - Refactored `MFlashKvStore` RAM tier to hold zero-copy `Arc<SnapBundle>` entries directly (`put_bundle` / `load_longer_bundle`), eliminating synchronous multi-GB serialization, byte-by-byte checksumming, and cloning on RAM spills/hits, offloading SSD encoding + fast 64-bit word checksumming (`MFLASHKV_VER = 2`) to background `SsdIoPool` worker threads, and superseding stale `>= 16K`-token turn prefixes of the same conversation so growing threads do not duplicate multi-GB snapshots or evict concurrent sessions.
  - Auto-sized the default `RAD_MFLASHKV_RAM_MB` pool to `clamp(host_ram / 4, 1024 MB, 8192 MB)` across Linux, macOS, and Windows (still honoring explicit `--mflashkv-ram-mb` / `RAD_MFLASHKV_RAM_MB` overrides), and stopped pinning multi-GB MFlashKV hits into `sys_snaps` outside MFlashKV's RAM budget while holding `Arc<SnapBundle>` guards across async H2D transfers.
  - Added smart GPU slot-0 preservation in `std_worker.rs`: when `--max-seqs >= 2` and slot 0 holds an in-place `>= 4K`-token prefix, short unrelated requests (`<= 4K` tokens) automatically route to an idle extra slot (`seq >= 1`) so slot 0's KV/QSA/MTP/DFlash2 state stays resident in VRAM with zero spill/restore overhead.
  - Added `rad_llm_qsa_kmx_invalidate` on `QwenMtpDrafter::restore_prefix_snapshot` and unit test coverage for `115K`-token zero-copy `Arc<SnapBundle>` roundtrip, exact encoded-size parity, and superseded turn cleanup.
  - Verified live with the exact 6-step sequential 100K-token repro across **AMD R9700 (`LuceQwen4-35B-Fast` + `DFlash2` + `TQ3` `256K` + `ram+nvme-4k`, `--max-seqs 4`)** (`25.15s` cold -> **`0.17s`** turn 2, **`0.13s`** after tiny `B`, **`0.32s`** after 25K `C`) and **Apple M5 Max (`Qwen4-35B-A3B-UD-Q4_K_M` + `FP16` `256K`)** in `spec=mtp+suffix --max-seqs 2` (`28.25s` cold -> **`0.20s`** / **`0.19s`** / **`0.53s`**), `spec=ubtree+suffix --max-seqs 2` (`27.99s` -> **`0.39s`** / **`0.16s`** / **`0.50s`**), and `spec=ubtree+suffix --max-seqs 1` (`32.47s` -> **`0.18s`** / **`0.48s`** / **`0.39s`**).

## [v0.79.0]

### Added
- **Complete MFlashKV 4 KiB Prefix Tiering & Live Observability** (`crates/rad-core/src/mflashkv.rs`, `crates/rad-core/src/arch/prefix_cache.rs`, `crates/rad-core/src/ubtree.rs`, `crates/rad-serve`):
  - Completed crash-consistent 4 KiB RAM + NVMe SSD prefix caching with automatic `Drop`/`flush()` persistence, `sync_data()` + atomic manifest commits only after async SSD writes land, coalesced free-span allocation & restart recovery, RAM-tier promotion on SSD hits, macOS `F_NOCACHE` unbuffered I/O, and clean Linux `NativeRdmaBridge` `dlclose` teardown.
  - Added GPU slot-0 in-place snapshot materialization (`StandardLlm::materialize_in_place_snapshot` and `UBTreeDrafter::materialize_in_place_snapshot`) so multi-turn conversation prefixes (`kv_in_place = true`) stay zero-copy during same-session turns and automatically spill into MFlashKV 4 KiB RAM/NVMe blocks before eviction on multi-session switches or model standby unloads.
  - Fixed longest-prefix promotion (`load_longer_prefix`) so MFlashKV restores longer multi-turn prefixes even when `sys_snaps` holds a shorter system prompt, raised system checkpoint cap to 16K tokens when MFlashKV is active, fixed idle-loop cache clearing, and gated lookahead prefetch on active speculation mode.
  - Exposed live MFlashKV telemetry across `/health`, Prometheus `/metrics` (`rad_mflashkv_*`), `/api/ui/snapshot`, and the Web UI **Slots** (`PREFIX CACHE & MFLASHKV`) and **Hardware** tabs.
  - Verified live on **AMD R9700 (`LuceQwen4-35B-Fast` + `DFlash2` + `TQ3`)**: `3,883 / 3,889` tokens (99.85%) restored after full GPU slot-0 spill & 5-session eviction, cutting 4.4K-token turn latency by **3.4×** (`1,431 ms -> 414 ms`) with 100% bit-exact greedy output parity.
- **3D & Video Model Load / Unload Lifecycle & 5-Way Smart VRAM Coordination** (`crates/rad-serve/src/mesh3d_api.rs`, `video_cluster.rs`, `ui_state.rs`, `ui.rs`, `main.rs`, `crates/rad-3d/src/lib.rs`):
  - Unified `mesh3d` (`TRELLIS.2` / `Direct3D-V3`) and `video` (`MiniMax-H3` / `Wan 2.2` / `LTX-2.5`) workers with the same standby, on-demand load, smart idle auto-unload, manual Load/Unload, and exclusive VRAM handoff (`vram_owner` 1–5 across LLM, Image, Audio, Video, and 3D) as LLM/Image/Audio.
  - Exposed `video` and `mesh3d` residency/controls in `/health`, `/api/ui/models`, `/api/ui/models/load`, `/api/ui/models/unload`, and Web UI **Models**, **Video**, and **3D** tabs (verified live load/unload round-trip on Apple M5 Max with `Trellis2`).
- **OpenAI `/v1/images/edits` Multipart & `/v1/responses` Streaming Reasoning** (`crates/rad-serve/src/image_api.rs`, `handlers.rs`, `std_worker.rs`):
  - Added full `multipart/form-data` (and JSON) handling for `/v1/images/edits` with `image`, `mask`, `prompt`, `negative_prompt`, `size`, `steps`, and `seed`.
  - Wired `response.reasoning_text.delta` SSE streaming and `tool_choice` (`"none"`) handling in `/v1/responses`, and honored `--prefill-chunk-size` inside `std_worker.rs`.

### Fixed & Improved
- **Cross-Backend Kernel Parity & Stub Elimination** (`kernels/{rocm,cuda,metal,cpu}`):
  - **ROCm HIP (`kernels/rocm/rad_q2u_lm.hip`)**: Implemented native GPU kernels for `rad_llm_moe_ep_mask`, `rad_llm_ple_conv_commit_multi`, `rad_llm_ple_conv_add_tree_multi`, `rad_llm_qsa_prep_k_multi`, and enabled `rad_llm_multi_dev_ptrs_supported() = 1`.
  - **CUDA (`kernels/cuda/rad_q2u_lm.cu`)**: Implemented native single-launch fused `rad_llm_moe_route_and_group`.
  - **Metal (`kernels/metal/rad_q2u_lm.metal`, `rad_ops_q2u_lm.mm`)**: Implemented native Metal GPU kernels for `rad_llm_moe_ep_mask`, `rad_llm_ple_conv_commit_multi`, `rad_llm_ple_conv_add_tree_multi`, and `rad_llm_qsa_prep_k_multi`.
  - **CPU (`kernels/cpu/rad_ops_cpu_llm.cpp`)**: Fixed silent-success bug in `rad_llm_hc_streams_bf16` (now properly returns `1` unsupported) and implemented `rad_llm_moe_route_and_group`, `rad_llm_ple_conv_commit_multi`, `rad_llm_ple_conv_add_tree_multi`, and `rad_llm_qsa_prep_k_multi`.
- **Web UI Full Dark Theme Polish** (`crates/rad-serve/assets/ui/{app.css,index.html,app.js}`):
  - Added `color-scheme: dark` and unified dark styling across all native inputs, `<select>` dropdowns with clean custom chevron, `<input type="file">` pickers, dark-emerald primary CTA buttons, toggle switches (replacing raw checkboxes on Video and 3D tabs), dark scrollbars, and drag-and-drop on the 3D reference dropzone.
  - Added Audio, Video, and 3D pipeline cards with live Resident/Standby/Loading badges and Load/Unload buttons in the **Models** tab plus inline Load/Unload buttons on **Video** and **3D** tabs, and fixed local model directory modality detection for `3d`, `video`, and `audio` checkpoints.

## [v0.78.0]

### Added
- **Native Qwen4-VL & Qwen3-VL GPU Vision (`qwen3vl_merger`, fixes #3)** (`crates/rad-core/src/vision.rs`, `crates/rad-core/src/arch/standard.rs`, `crates/rad-serve`):
  - Full GPU-accelerated `qwen3vl_merger` vision encoder across **AMD ROCm**, **Apple Metal 3/4/4.1**, and **NVIDIA CUDA** (dual temporal `patch_embd + patch_embd.1`, dynamic-resolution bicubic `smart_resize` with configurable `RAD_VISION_MAX_PIXELS`, 2×2 spatial merge-block ordering, `align_corners=true` bilinear interpolated `position_embd`, load-time split fused QKV, 2D Vision RoPE via `rad_3d_rope2d`, warp-parallel bidirectional attention via `rad_3d_varlen_attn`, `post_ln`, and `mm.0 -> GELU -> mm.2` projection).
  - Wired multimodal embed-override prefill (`StandardLlm::prefill_seq_with_embeds` / `prefill_with_embeds`) into `rad serve` and `rad run --image` for all `StandardLlm` architectures, preserving full `DFlash 2` speculative decode speed and `256K`/`1M` context after visual prefill.
  - Added `<|vision_start|><|image_pad|><|vision_end|>` marker emission and dynamic visual-token expansion for Qwen2/3/4 VL models, sibling and parent-directory `mmproj*.gguf` auto-detection, fail-loud startup validation when `--mmproj` is explicitly provided for an incompatible model, and HTTP `400` rejection when image requests arrive without an enabled vision encoder.
  - Verified live on **AMD R9700 (ROCm `gfx1201`)** and **Apple M5 Max (Metal 4.1)**: exact `8 4 7 1` digit readback (`+418` visual tokens on `1024×400` PNG), `768×768` spatial/counting accuracy, and `2610×1044` chart screenshot OCR at **`240.9 tok/s`** (`0.64s` total wall time).
- **LuceQwen4-35B-Fast Support & R9700 `C=4` Multi-Spec Tuning** (`crates/rad-serve`):
  - Added first-class model registry entries for `Lucebox/LuceQwen4-35B-Fast-GGUF`: `luceqwen4-35b-fast` (`UD-Q4_K_XL`, aliases `luceqwen4-fast`, `luceqwen4`), `luceqwen4-35b-fast-iq4nl` (`IQ4_NL`), and `luceqwen4-35b-fast-q8` (`Q8_0`) with automatic sibling `Qwen4-35B-A3B-Dflash2` companion detection.
  - Tuned default `C=4` DFlash 2 speculative verification depth from `K=6` to WMMA-aligned **`K=4`** (`16` tokens/round) with pre-warmed `(2,4)/(3,4)/(4,4)` HIP/CUDA graphs (+20% live `C=4` throughput on R9700: **`474.0 agg tok/s` / `129.9 tok/s/stream`** — **4.88× faster per stream** and **2.98× faster total 130-problem wall time** than `luce_server` on the same R9700, with single-user peaks up to **`371.4 tok/s`** DFlash 2 / **`310.3 tok/s`** embedded `blk.40` MTP / **`715.7 tok/s`** code rewrite).
- **Native 3D Generation (`crates/rad-3d`), 11 Custom GPU Kernels, ComfyUI ConvRot INT8, & WebGL2 3D UI** (`crates/rad-3d`, `kernels/{metal,rocm,cuda,cpu}`, `crates/rad-serve`):
  - Added pure-Rust Image-to-3D engines for **Microsoft `TRELLIS.2-4B`** (3-stage Sparse Structure + Shape O-Voxel + PBR Texture) and **`wushuang98/Direct3D-V3`** (512³ Sparse SDF Pixel-Attention refinement + Marching Cubes + binary `.glb` export).
  - Implemented 11 custom `rad_3d_*` GPU kernels across Metal 4.1, ROCm HIP, CUDA, and CPU stubs (including warp-parallel `rad_3d_varlen_attn`, 3D/2D QK-RMSNorm+RoPE, sparse 3×3×3 conv & gather with >65K-voxel `blockIdx.x` dispatch, dense 3D conv, pixel shuffle, and interleaved per-token adaLN).
  - Added native **ComfyUI `comfy_quant` ConvRot INT8** Kronecker regular Hadamard ($H_4^{\otimes k}$) weight loading (`0.999971` cosine similarity vs BF16) and `.scale_weight` aliasing in `rad-core`.
  - Added `rad 3d` CLI, `POST /v1/3d/generations`, direct binary GLB streaming via `GET /v1/3d/view/:id`, `/fal-ai/trellis-2`, `/fal-ai/direct3d-v3`, and new **Video** and **3D** tabs with a zero-dependency WebGL2 PBR/GLB viewer in `--ui`.
  - Verified live end-to-end across **M5 Max Metal 4.1** (`41.51s` TRELLIS.2 / `198.90s` Direct3D-V3), **R9700 ROCm** (`38.01s` TRELLIS.2 INT8 ConvRot, 3.05M faces), and **RTX 5080 Windows CUDA** (`40.58s` TRELLIS.2 INT8 ConvRot, 3.47M faces).
- **Native GPU Music, Lip-Sync & Audio Engines** (`crates/rad-audio`):
  - Added pure-Rust GPU engines for **`ACE-Music-V1-Flash`**, **`YuE2-3B`**, **`MiniMax-Music3`**, and **`MuseTalk 1.5`** lip-sync across Metal, ROCm, and CUDA.
- **Native EXL3 / EXL3-INT8 & RDNA 4 WMMA Kernels** (`crates/rad-core`, `kernels/rocm`):
  - Added native EXL3 / EXL3-INT8 weight loading, fused RDNA 4 WMMA EXL3-INT8 MoE/ShExp kernels, `0.288ms` 2-bit WMMA LM head screen, WMMA HyperConnections, and `PLE-Ngram4` loader.
- **Runtime FP32 LoRA Adapters & MiniMax-H3 3D Latent Upscaler** (`crates/rad-core`, `crates/rad-video`, `crates/rad-image`):
  - Added exact FP32 runtime low-rank LoRA adapters onto quantized `GpuLinear` weights, native `MiniMax-H3` 3D latent upscaler + Stage-3 1080p refinement, `Wan 2.2 I2V-A14B` dual-MoE + causal VAE streaming, and multi-ref `FLUX.3` CLI support.

### Changed & Improved
- **Video Pipeline Optimizations (`crates/rad-video`)**: Full Diffusers parity across `MiniMax-H3`, `LTX-2.5`, and `Wan 2.2`; fused `rad_flux_adaln_mod_q8` + `matmul_prequant` across Wan 2.2 and LTX-2.5; hoisted per-frame VAE allocations; added VRAM guards for dual-MoE residency (`>= 40 GB` or `RAD_WAN22_FORCE_DUAL=1`); frame-by-frame Wan 2.2 VAE streaming; Q4 text encoder loading to cut peak VRAM.
- **Documentation & README**: Cleaned dense benchmark charts out of `README.md` (moved to `docs/benchmarks.md`) and updated `README.md`, `docs/models.md`, and `docs/api.md` with Qwen4-VL vision, LuceQwen4-Fast, and 3D generation coverage.
- **CI Regression Test Suite**: Added regression test suite in CI covering sampling, kernels, and model loading.

### Fixed
- **Qwen4 `reasoning_effort="off"` Template Bug** (`crates/rad-serve/src/std_worker.rs`, `handlers.rs`): Explicitly passing `reasoning_effort: "off"` or `"none"` now always closes `<think></think>` and emits zero reasoning tokens.
- **ROCm Multi-Stage W8A8 Cache & GDN Parity** (`kernels/rocm/rad_flux_w8.hip`, `rad_q4_prefill.hip`): Validated `(n, k, is_q8)` on `g_rocm_q4_i8_cache` hits to prevent cross-stage pointer-reuse memory faults; fixed `s_warp_sum32` GDN parity, prefill aliasing, and `q8_1` 40-byte scratch sizing.
- **Metal 4 NAX & Video/Audio Fidelity Fixes** (`kernels/metal`, `crates/rad-video`, `crates/rad-audio`): Fixed Metal 4 NAX GQA prefill barrier race, `sage2`/GELU NaNs, runtime LoRA F16 output tagging, MiniMax-H3 NAX I8/AdaLN/LoRA corruption and VAE reflect padding, Stage-2 audio refinement (`res_multistep`), ACE-Music-V1-Flash `dh=256` attention/vocal fidelity, and removed all remaining repo stubs.

## [v0.77.2]

### Highlights
- **Fix Concurrent Temperature Sampling Garbage Output (#2) & Zero-Overhead Q2U Rescore Sampling (`crates/rad-core`, `crates/rad-serve`, `kernels/rocm`, `kernels/cuda`)**:
  - Fixed a bug where `sample_multi_logits_gpu` read from an unwritten (all-zero) `logits_multi` buffer whenever Q2U screened `lm_head` was active (`m.logits_screened == true` during `step_multi` or `prefill_multi_seqs`), causing concurrent temperature-sampled requests to emit binary control-character garbage (`token_ids 0..63`) until `max_tokens`.
  - Fixed single-request graph replay (`step_fast`) failing to restore `logits_screened = decode_graph_screened` after replaying `decode_graph`, which previously caused non-speculative sampled/grammar/repetition-penalty decode to re-sample stale logits from token 1 on step 2+.
  - Fixed `copy_logits_multi` hidden-state buffer selection after `prefill_multi_seqs` (`logits_from_proj_out`), fixed concurrent default `seed` collisions in `handlers.rs` (`REQ_SEQ.fetch_add(1)` with SplitMix mixing), and fixed per-user `seed` isolation in `verify_multi_chains`.
  - **Multi-User & Single-User Sampled Decode Speedup**: Added a Q2U rescore-only mode (`use_subset = -1`) to `rad_llm_lm_head_screen_sample` in both ROCm (`rad_q2u_lm.hip`) and CUDA (`rad_q2u_lm.cu`) plus batched `sample_multi_logits_gpu_batch` in `rad-core`/`rad-serve`. Temperature-sampled decode now rescores directly from the already-computed Q2U screening candidates (~500 KB read instead of a redundant full-vocab `lm_head` matmul) with a single stream sync per step, matching greedy decode throughput (+20.7% single-user `temp=1.0` speedup verified on Windows ROCm `gfx1151`, and single-screen mixed-temperature/multi-seed `verify_multi_chains` support).

## [v0.77.1]

### Highlights
- **Blackwell (`sm_120`) Discrete GPU MXFP8 Low-VRAM Fallback Fix (`kernels/cuda/rad_cuda_mxfp8.cu`)**:
  - Fixed silent prefill corruption on discrete Blackwell GPUs (e.g., RTX 5080 16 GB, RTX 5070 Ti 16 GB, and partial-cache RTX 5090 runs) for prompts of `>= 128` tokens.
  - Previously, `rad_cuda_elem_gate_mul_mxfp8`, `rad_cuda_gdn_norm_gate_bf16z`, and `rad_cuda_act_mul_q8_bf16` skipped writing their F32 / Q8_1 fallback buffers when `mx_enabled()` was true even when `get_lt_w` rejected weight caching due to tight VRAM headroom (`< 2 GiB` free) or cache cap, causing fallback GEMMs to read stale buffer contents.
  - Now gates `mx_alloc_x8` on discrete GPU VRAM headroom (avoiding wasted 34 MiB scratch allocation when weights cannot be cached), tracks cache saturation (`g_mx_w_full`), and ensures F32 / Q8_1 fallback outputs are always preserved whenever weight caching is not guaranteed.
- **GGUF Tokenizer Pre-Tokenizer Regex Support (`crates/rad-image/src/text_enc.rs`)**:
  - Updated `load_tokenizer_from_gguf` to read `tokenizer.ggml.pre` and configure the exact `Sequence([Split(Regex, Isolated), ByteLevel])` pre-tokenizer and `BPE::ignore_merges(true)` for Qwen2/Qwen3/Qwen4, Llama 3, and DeepSeek GGUF models, and enabled GPT-2 `use_regex = true` by default.
  - Eliminates token-ID drift (such as multi-digit numbers and code punctuation) when serving GGUF models directly without a separate `tokenizer.json`, preserving exact Qwen4 PLE n-gram hashing and long-context fidelity out of the box.

## [v0.73.0]

### Highlights
- **DeepSeek 1017 (`rad-dsv41`) Full Native 1,048,576 (1M) Context on Dual DGX Sparks, Tensor Core Multi-User MQA, Fused Inverse-RoPE, & DSpark Speculative Improvements (`crates/rad-dsv41`, `crates/rad-cuda`, `kernels/cuda`)**:
  - **16x Max-Context Unlock (`65,536 -> 1,048,576` tokens)**: Replaced full-context raw `k_cache` allocations across all 40 main layers, 3 DSpark MTP layers, and CSA2 `ratio > 1` `raw_kv`/`raw_gate` buffers with unified power-of-2 sliding-window ring buffers (`SW_SLOT_RING = 4096` per slot across up to 8 concurrent slots, single-cycle bitmask indexing `& (raw_ring - 1)`), omitted unused `raw_kv` on `ratio == 1` layers, lowered `MAX_BATCH` from `4096 -> 2048`, chunked DSA indexer score rows from `256 -> 64` (`4x` smaller `d_idx_scores`), widened `attn_graphs` mode keys from `u8 -> u16` (preventing overflow past 978K tokens), skipped host `h_ar_buf` allocation when ConnectX-7 RDMA is active, and added ring-wrap safety to prefix-cache LCP reuse in `sched.rs`. Scaled concurrent per-user `slot_ctx` up to `65,536` (`8x` increase from `8,192`) for 8 simultaneous users while keeping the full `1,048,576`-token window for solo requests.
  - **Tensor Core Multi-User Flash MQA (`kernels/cuda/rad_dsv41_mqa_multi.cu`)**: Added dedicated `mma.sync.aligned.m16n8k16` multi-user causal MQA (`mqa_flash_mma_causal_multi_f16_k<1/2>`) and DSpark block-attention (`mqa_flash_mma_dspark_multi_f16_k<1/2>`) kernels with fused inverse-RoPE and bitmask ring indexing, wired into `kernels/cuda/build.sh`.
  - **Fused Inverse-RoPE Across Solo Attention & DSpark MTP (`kernels/cuda/rad_dsv41_ops.cu`, `rad_dsv41_dsa.cu`, `rad_dsv41_router.cu`)**: Fused YaRN inverse-RoPE directly into the output epilogues of solo causal MMA, sparse DSA MMA, split-KV reduce, and DSpark MMA kernels, eliminating 43 separate kernel launches and extra DRAM passes per step, and removed dead unused legacy `markov_*` / `wo_a_*` kernels.
  - **Coalesced TP=2 Control Broadcasts & Dynamic Confidence-Gated DSpark (`crates/rad-cuda/src/comm.rs`, `crates/rad-dsv41/src/engine.rs`, `mtp.rs`)**: Added `broadcast_cmd_u32s` and `broadcast_cmd_i32_vec` to pack TP=2 control commands and payloads into a single packet per operation; updated DSpark multi-block drafting to gate up to 4 blocks (`M=6/11/16/21`) on live cumulative token confidence calibrated to measured verify latencies (`61.6 / 76.0 / 91.0 / 106.0 ms`) and capped non-edit N-gram drafts at `16` tokens to prevent low-acceptance `M=32` stalls.
  - **Verified on Dual DGX Spark TP=2 (`200GbE ConnectX-7 RoCE v2`, DeepSeek 1017 EXL3 + DSpark MTP + DSA + Vision, `--max-ctx 1048576`)**:
    - Context length: **`65,536 -> 1,048,576` (`16x`)** with **`3.9-4.0 GiB` available RAM per Spark** after load (`3.2-3.6 GiB` available after full benchmark + CUDA graph cache), and **8x larger concurrent per-user context (`8,192 -> 65,536`)**.
    - Long-context needle-in-a-haystack recall (100% exact): **`16,162` tokens (`1,187.5 tok/s`)**, **`73,662` tokens (`1,260.2 tok/s`)**, and **`131,161` tokens (`1,080.5 tok/s`)** across the 65,536 YaRN boundary.
    - Multi-user concurrency: `MULTI C4` **`74.3 -> 78.8-79.5 agg tok/s` (`+6.1%` to `+7.0%`, `19.7-19.9 tok/s/user`)**, `MULTI C8` **`109.1 -> 115.5-118.6 agg tok/s` (`+5.9%` to `+8.7%`, `14.4-14.8 tok/s/user`)**, `MULTI C2` **`63.5 agg tok/s` (`31.7 tok/s/user`)**.
    - Prefill & solo: `PREFILL 9.8K` **`1,189.7-1,209.7 tok/s`**, `POST_CONC_SOLO` **`56.9-59.3 tok/s`** (`0.07s` TTFT), `SINGLE Prose / Code / Math` **`33.8-35.9 / 38.8-40.8 / 54.1-56.3 tok/s`**.

## [v0.72.0]

### Highlights
- **Blackwell (`sm_120` / `sm_121a`) FP8 QSA Precision Fix & Spark Qwen4-35B-A3B Speedups (`kernels/cuda`, `crates/rad-core`, `crates/rad-serve`)**:
  - Fixed Blackwell `mma.sync.aligned.m16n8k32` `scale_vec::1X` query scale-factor (`sfa`) lane mapping in `kernels/cuda/rad_qsa_fp8.cu` (`tid4 == 0` for rows `0..7` and `tid4 == 1` for rows `8..15` across both `QG=8` and `QG=2` kernels), cutting `Qwen4-35B-A3B-NVFP4-Hybrid` prompt-logprob NLL drift from `+0.0190 / +0.0232` down to **`+0.0124` short / `+0.0110` 32K** (full `20.0/20` SparkModelBench Fidelity within the `0.015`-nat deadband) and restoring `64/64` exact greedy parity.
  - Cached cuBLASLt matrix layouts and matmul descriptors (`g_lt_plan_cache`) in `kernels/cuda/rad_cuda_mxfp8.cu`, eliminating repeated per-GEMM descriptor create/destroy overhead during long-context prefill.
  - Raised default `RAD_GDN_L2_TILE` from `384` to `512` in `kernels/cuda/rad_cuda_opt.cu` (27% fewer GDN sub-tile state reloads/launches per chunk).
  - Lowered fused `hc_up_collapse_i8` activation threshold from `b >= 64` to `b >= 17` across `crates/rad-core/src/arch/q4hc.rs`, `kernels/cuda/rad_ubtree.cu`, `kernels/cuda/rad_ops_cuda.cu`, and `kernels/cuda/rad_cuda_moe_mma.cu` (covering `C4` `b=24` and `C8` `b=32..64`).
  - Added `__launch_bounds__(256, 2)` to `cu_moe_dn_wmma_nvfp4_n128_k` and vectorized `cu_moe_gu_act_wmma_nvfp4_b16_k` FP4 writes to `uint2` in `kernels/cuda/rad_cuda_nvfp4_moe.cu`, and raised `RAD_MULTI_SPEC_LONG_K` default from `2` to `6` for QSA models (`indexer_top_k > 0`) in `crates/rad-serve/src/std_worker.rs`.
  - **Verified on NVIDIA DGX Spark (`GB10`, `sm_121a`, `Qwen4-35B-A3B-NVFP4-Hybrid` + `DFlash 2`, `--ctx 270336`)**:
    - Fidelity: **`short_delta_nll = +0.0124`**, **`32k_delta_nll = +0.0110`** (full `20.0/20` SparkModelBench Fidelity), `64/64` exact greedy parity.
    - Prefill: `pp512` **`1,867.4 -> 2,383.8 tok/s` (`+27.7%`)**, `8K` **`6,341-6,407 tok/s`**, `32K` **`6,127-6,205 tok/s`**, `64K` **`5,951-6,041 tok/s`**, `128K` **`5,659-5,743 tok/s`**.
    - Staggered `C4 @ 16K` (4 x 16K prompt, 400 output tokens): **`20.81s` wall, `1.08s` max gap** (faster than SparkModelBench #1 `21.68s` / `1.21s`).
    - Multi-user concurrency: `B=4 AR` **`210.8 -> 222.9 agg tok/s` (`+5.7%`)**, `C1` **`139.4 tok/s`**, `C2` **`157.5 tok/s`**, `C8` **`336.6 agg tok/s`** (`+5.0%` vs `320.5`).
- **DeepSeek 1017 (`rad-dsv41`) EXL3 Correctness Fix, Barrier-Free MoE `w2`, & Multi-User TP=2 Speedups (`kernels/cuda`, `crates/rad-dsv41`)**:
  - Fixed EXL3 `mma_fshift` / `pf_fshift` `shift >= 32` wraparound bug from `__funnelshift_r` in `kernels/cuda/rad_exl3_mma.cu` and `kernels/cuda/rad_exl3_prefill.cu`, restoring exact 4-bit EXL3 trellis decoding.
  - Added a barrier-free continuous K-streaming `!suh` (`w2`) path in `exl3_moe_mma_grouped_m16_mul1_k` (`kernels/cuda/rad_exl3_mma.cu`), raised `MMA_SLICE_CAP` to `8,388,608`, and tuned `target_ctas` (`48` for `M >= 17`, `128/192` for `M <= 16`).
  - Rewrote `markov_argmax_multi_stage1_f16_k` (`kernels/cuda/rad_dsv41_dsa.cu`) to share `markov_head` reads across up to 8 concurrent users per CTA (4x-8x less DRAM traffic at `C4`/`C8`).
  - Optimized EXL3 prefill column WHT (`r = lane + {0, 32, 64, 96}` with 8-byte aligned `s_w[128][132]`), switched `_batched` to `pf_ld_trel_u4`, added 32 MB `cublasSetWorkspace`, lowered `wo_a` cuBLAS prefill threshold to `mi >= 128`, added RDMA L2 weight prefetching in `draft_dspark` and `multi.rs`, restored full-slot `ctx_limit` / `exclusive` CUDA graphs when returning to solo slot 0 in `sched.rs`, and added `sm_120a` / `sm_121a` auto-detection to `kernels/cuda/build.sh`.
  - **Verified on Dual DGX Spark TP=2 (`200GbE ConnectX-7 RoCE v2`, DeepSeek 1017 + DSpark MTP + DSA + Vision, `--max-ctx 65536`)**:
    - `MULTI C4`: **`69.7 -> 74.3 agg tok/s` (`+6.6%`, `18.6 tok/s/user`)**.
    - `MULTI C8`: **`98.9 -> 109.1-109.6 agg tok/s` (`+10.3%` to `+10.8%`, `13.6-13.7 tok/s/user`)**.
    - `SINGLE Math`: **`56.3 -> 58.0-59.0 tok/s` (`+3.0%` to `+4.8%`)**, Prose TTFT **`0.31s -> 0.15s`** (`2.1x` faster), and post-concurrency solo recovery verified at **`56.5-57.1 tok/s`** (`0.09s` TTFT).

## [v0.71.0]

### Highlights
- **16 GB VRAM 64K TQ3 + DFlash 2 Auto-Budgeting & IQ3_XXS CUDA MoE Precision/Speedup (`crates/rad-core`, `crates/rad-serve`, `kernels/cuda`)**:
  - Added free-VRAM guards (`cudaMemGetInfo`) to CUDA FP16 weight caches (`get_q4_as_f16` in `rad_ops_cuda.cu`, `cu_f16w_get` in `rad_cuda_opt.cu`, `lt_get_f16w` in `rad_cuda_mxfp8.cu`) so tight-VRAM Windows/Linux GPUs never spill cached weight copies into WDDM Shared GPU Memory / system RAM.
  - Added tight-VRAM (`<= 18 GiB`) auto-budgeting across `StandardLlm` (`lm_head` Q4_0 alongside Q4_0 embeddings for 128+-expert GGUF MoE), `StdTreeState` (`cap = max_nodes.max(16)` instead of `64`, saving `231 MiB`), `UBTreeDrafter` KV cache (`hipMemGetInfo`-aware budget), and wired `--max-seqs` through to `RAD_STD_MAX_SEQS`.
  - Upgraded `cu_moe_gu_act_grouped_iq_same_k` to FP32 `float4` shared-memory inputs, switched `b_tok <= 16` grouped IQ down-projection to FP32 `atomicAdd`, kept `b <= 16 && n <= 1024` F32 MoE routers in exact FP32, and added missing `Q5_K` (`13`), `Q6_K` (`14`), and `IQ4_XS` (`23`) specializations to all 4 IQ MoE dispatchers.
  - **Verified on NVIDIA RTX 5080 (16 GB VRAM, `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` + DFlash 2, `--ctx 65536 --kv-cache tq3`)**:
    - VRAM dropped from `15,953 MiB` (`20 MiB` free, WDDM thrashing) to **`15,292 MiB` (`688 MiB` free at startup, `15,674 MiB` / `306 MiB` free peak at `60K`)** with zero manual env vars.
    - Eliminated `45s` WDDM paging TTFT stalls (`45.0s -> 0.24s`), lifting 64K TQ3 + DFlash 2 decode to **`117.0 tok/s`** Prose, **`142.2 tok/s`** Code (`176.7 tok/s` `rad bench`), **`194.0 tok/s`** Math, **`104.8 tok/s`** at `8K` (`762.1 tok/s` prefill), **`99.2 tok/s`** at `32K` (`709.1 tok/s` prefill), and **`104.6 tok/s`** at `60K` (`685.2 tok/s` prefill).
- **VoxCPM2 Audio Acceleration & Compatibility (`crates/rad-audio`, `crates/rad-serve`)**:
  - Precomputed CFM Euler time embeddings (`precompute_cfm_time_embs`) once per `synthesize()` call instead of every patch (~2,000 fewer GPU syncs per utterance) and reused `dit_in_buf` / `tail_buf` across patches (`RTF 0.55x` / `1.80x` faster than real-time at 48 kHz on AMD R9700).
  - Added `num_key_value_heads` GQA support to `SubTransformerJson` (`feat_encoder` / `feat_decoder`) and `reference_sample_rate` propagation through `AudioRequest` so 16kHz/24kHz reference audio is never pitch-shifted by assuming 48kHz.
- **Image Generation VRAM Reduction & CFG Fixes (`kernels/cuda/rad_flux.cu`, `crates/rad-image/src/pipeline.rs`)**:
  - Q-tiled CUDA `rad_vae_mid_attn` in `q_blk = 1024` chunks, reducing peak 1024x1024 CUDA VAE attention VRAM by `17x` (`1.61 GiB -> 96 MiB`) while keeping score tiles in L2 cache.
  - Added single-load `encode_prompt_pair` for offloaded text encoders so CFG generation loads the text encoder once instead of twice per image, and fixed Qwen-Image-2.1 CFG activation (`guidance > 1.0`).
- **DeepSeek 1017 (`rad-dsv41`) Native `--ui`, `--overlay`, EXL3 & DSA Optimizations (`crates/rad-dsv41`, `crates/rad-cuda`, `kernels/cuda`)**:
  - Native zero-Python `--overlay <PATH>` for safetensors delta overlays (e.g., abliterated weights), automatic F16/BF16-to-F32 `gate_bias` loading, and embedded RAD Web UI (`--ui --ui-port 3342 --ui-no-auth`).
  - EXL3 hardware `__funnelshift_r`, register-staged double-buffer prefetch in `exl3_moe_mma_m16_mul1_k` and `exl3_batched_group_mma_m16_mul1_k`, reduced shared-memory bank conflicts (`s_w[128][132]`), `mqa_flash_mma_f16_k<2, 1>` prefill dispatch (`M >= 32`), lowered EXL3 cuBLAS prefill threshold (`m >= 128`), fixed mixed-bit `w2.bits`/`w3.bits` dispatch, and fixed temporary capture-stream leak in `CudaCapturedGraph::capture`.

## [v0.70.0]

### Highlights
- **Blackwell (`sm_120` / `sm_121a`) 2.0x FP8 Tensor-Core QSA Prefill (`kernels/cuda/rad_qsa_fp8.cu`, `rad_qsa.cu`)**:
  - Added native Blackwell block-scaled MXFP8 (`mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0`) sparse QSA attention kernels for both `QG=8` (`cu_qsa_gqa8_fp8_dh256_k` with 16-bucket warp-pair sorted 8-token union and per-warp tile skip for `<= 16K` context / dense blocks) and `QG=2` (`cu_qsa_gqa8_fp8_qg2_dh256_k`, 128 threads, 4 blocks/SM, 4-warp parallel `P*V` for `> 16K` context up to `262K`).
  - Enabled by default on Compute Capability `>= 12.0` (`RAD_CUDA_QSA_FP8`, threshold `RAD_QSA_FP8_QG2_CTX`, default `16384`).
  - Wired into `kernels/cuda/build_rad_ops.sh` and `kernels/cuda/build_rad_ops.ps1` (also fixed whitespace trimming in `RAD_CUDA_ARCH` parsing on Windows).
- **Cross-Platform Batched-16 2-Barrier GDN Verify & Multi-User GDN Roll (CUDA, ROCm HIP, Apple Metal)**:
  - Batched Q/K normalization and softplus/decay/beta precomputation across up to 16 tokens in shared memory (`2` block barriers per 16 tokens instead of `2` per token) for single-user speculative tree verify (`cu_gdn_recur_norm_gate_tree_128_k`, `rad_llm_gdn_recur_norm_gate_tree_128_k`, `mtl_llm_gdn_recur_norm_gate_tree_128`) and multi-user rolling chain verify (`cu_gdn_recur_chain_multi_roll_128_k`, `hip_gdn_recur_chain_multi_roll_128_k`, `mtl_llm_gdn_recur_chain_multi8_roll_128`).
- **GDN Chunk32 `fast_exp` & Metal SIMD Inclusive Prefix Sum (CUDA, ROCm HIP, Apple Metal NAX & SG)**:
  - Replaced per-element `exp(G[i] - G[j])` calls with precomputed `eg[i] * inv_eg[j]` (guarded when `G_end > -40.0` to prevent overflow) across `cu_gdn_chunk32_prep_wmma_k`, `rocm_gdn_chunk32_prep_k`, `rad_nax_gdn_chunk.metal`, and `rad_sg_gdn_chunk.metal`.
  - Replaced serial 32-step prefix loops with hardware `simd_prefix_inclusive_sum` on Metal NAX and SG prefill kernels.
- **DFlash 2 Adaptive Gamma Downshift with Hysteresis (`crates/rad-core/src/ubtree.rs`)**:
  - Added `GammaDownshift` (enabled by default, `RAD_DFLASH2_ADAPTIVE_GAMMA=0` to disable) that tracks EMA accepted-token length and smoothly downshifts flat-chain speculative draft width (`8 -> 4`) on low-acceptance prose stretches while snapping back immediately on high-acceptance code/math spans, auto-resetting on sequence reset or prefix snapshot restore.
- **Multi-User `C4` Speculative Draft Width Tuning (`crates/rad-serve/src/std_worker.rs`)**:
  - Raised default `C3..C4` multi-user speculative draft depth from `4` to `6` (`b = 4 * 6 = 24 <= 32`, staying inside the fast `b <= 32` GEMM tier while lifting `C4` throughput by `+8.6%`).
- **ARMv9.2 `WFET` Zero-Spin CUDA Stream Synchronization (`kernels/cuda/rad_cuda_rt.cu`)**:
  - Added automatic `AT_HWCAP2` detection and `cuStreamWriteValue32_v2` + ARMv8.7/v9.2 `wfet` timed wait-for-event synchronization on Grace Blackwell / ARM64 CUDA hosts (`RAD_CUDA_WFET=0` to opt out), cutting CPU polling jitter during speculative decode.
- **Verified Multi-Platform Qwen4-35B-A3B + DFlash 2 Benchmarks**:
  - **DGX Spark (`GB10`, `sm_121a`, `NVFP4-Hybrid` + DFlash 2)**: `64/64` exact greedy parity; Single-User Prose `109.4 tok/s` (`+8.4%` vs `100.9`), Code `152.7-163.6 tok/s`, Math `156.1 tok/s`, Code Rewrite `328.1-337.2 tok/s`; `C4` (`K=6`) `228.2 agg tok/s` (`+8.6%`); `C8` (`K=4`) `379.2 agg tok/s` (`+18.3%` vs `320.5`); Long-context prefill `6,275 / 6,161 / 6,021 / 5,758 / 5,268 tok/s` across `8K / 32K / 64K / 128K / 240K` (`+317` to `+431 tok/s` at `64K`, `+288 tok/s` at `128K`) with 100% needle retrieval.
  - **NVIDIA RTX 5080 (`sm_120`, `IQ3_XXS` + DFlash 2, 16 GB VRAM)**: `pp512` `584.9 -> 826.8 tok/s` (`+41.4%`), `tg128` `113.4 -> 121.9 tok/s` (`+7.5%`), Single-User Prose `120.2 -> 134.0 tok/s` (`+11.5%`), Code `150.2 -> 162.1 tok/s` (`+7.9%`), Math `175.3 -> 209.6 tok/s` (`+19.6%`).
  - **AMD Radeon R9700 (`gfx1201`, `UD-Q4_K_M` + DFlash 2)**: `64/64` exact greedy parity; `pp2048` `6,425.9 tok/s`, `tg128` `142.3 tok/s`, Single-User Prose `227.1 tok/s` (`8.72ms` verify), Code `272.7 tok/s`, Math `319.3 tok/s`, Code Rewrite `343.9 tok/s`, `B=4` `456.5 agg tok/s`, `B=8` `660.7 agg tok/s`.
  - **Apple M5 Max (`Apple10`, Metal 4 NAX, `UD-Q4_K_M` + DFlash 2)**: `64/64` exact greedy parity; `pp512` `304.6 -> 657.6 tok/s` (`2.16x`), `pp2048` `4,414.7 -> 5,847.5 tok/s` (`+32.5%`), Single-User Code `226.2 -> 255.4 tok/s` (`+12.9%`), `B=4` `333.8 -> 342.3 agg tok/s`.
  - **Apple M4 Pro (`Apple9`, Metal, `UD-Q4_K_M` + DFlash 2)**: Single-User Code `55.9 -> 62.8 tok/s` (`+12.3%`), Math `52.8 -> 67.6 tok/s` (`+28.0%`), Code Rewrite `58.4 -> 63.0 tok/s`.

## [v0.69.0]

### Highlights
- **Native Zero-Python 48kHz VoxCPM2 Audio Engine (`crates/rad-audio`)**:
  - **Full Native VoxCPM2 Inference (`voxcpm2.rs`)**: Implemented the complete upstream `openbmb/VoxCPM2` architecture in pure Rust + GPU kernels with zero Python dependencies: `VoxCPM2Tokenizer` (with multichar CJK splitting and `<|audio_start|>` / `<|ref_start|>` / `<|ref_end|>` control tokens), `MiniCPM-4` `base_lm` (28 layers) + `residual_lm` (8 layers, `no_rope`) + `LocEnc` (12 layers) + `LocDiT V2` (12 layers) with cached `LongRoPE` scaling, `ScalarQuantizationLayer` (FSQ), `StopHead` automatic utterance termination, and `UnifiedCFM` Euler + sway-schedule + CFG-Zero-Star (`st_star`) solver with badcase retry.
  - **Fused Q8_0 Pre-Quantized GPU Acceleration (`voxcpm2.rs`)**: Fused QKV projections (`load_linear_gpu_concat_padded`), shared Q8_1 input quantization (`rad_quantize_q8_1` + `matmul_prequant`), fused SiLU*up Q8_1 epilogue (`rad_llm_act_mul_q8`), precomputed `LongRoPE` sin/cos caches, and zero-allocation transformer scratch buffers (with `RAD_VOXCPM_BF16=1` opt-in for raw BF16). Cuts synthesis latency by `2.5x+` on RDNA4 (`RTF = 0.55x`, ~`1.8x` faster than real time for studio 48kHz speech).
  - **Native 48kHz AudioVAE V2 Decoder & 16kHz Encoder + Pure-Rust `.pth` Loader (`voxcpm2_vae.rs`, `wav.rs`)**: Added a zero-Python PyTorch ZIP/pickle (`PthArchive`) tensor loader for `audiovae.pth` (protocol 2/4), weight-norm folding, `Snake1d` activations, sample-rate conditioning (`sr_cond_model`, 48kHz bucket), GPU `rad_gemm_f32` pointwise/transpose convolutions with multithreaded overlap-add and depthwise causal convolutions, plus the full 16kHz AudioVAE V2 encoder for zero-shot reference-audio voice cloning and continuation cloning.
  - **Voice Design, Style Control & Voice Cloning**: Supports zero-shot 48kHz speech synthesis, natural-language style/voice instructions (`instructions` / `--instructions`), reference-audio voice cloning (`reference_audio` / `--ref-audio`), and transcript-guided continuation cloning (`reference_audio` + `reference_text`) via both `rad audio` CLI and OpenAI-compatible `/v1/audio/speech` & `/v1/audio/generations` APIs.
- **3-Way Smart VRAM Swap (`--smart-unload`) Across LLM, Image & Audio (`crates/rad-serve`)**:
  - Extended `UiTelemetry` VRAM ownership arbitration (`vram_owner`: `1=llm`, `2=image`, `3=audio`) in `ui_state.rs`, `audio_api.rs`, `image_api.rs`, `std_worker.rs`, `ui.rs`, and `main.rs` so a single GPU seamlessly swaps between LLMs (e.g. `Qwen4-35B-A3B`), image diffusion models (e.g. `FLUX.3-Klein`), and 48kHz `VoxCPM2` audio on demand with automatic idle unloading (`--idle-unload-secs`) and zero OOM.
  - Added `audio` model status to `/api/ui/models` and `/api/ui/snapshot`, `"target": "audio"` support to `/api/ui/models/{load,unload}`, and `/v1/audio/{speech,generations}` routes on the UI router.
  - **Verified End-to-End on AMD Radeon R9700 (32 GB VRAM, ROCm HIP)**: Verified crystal-clear 48kHz zero-shot, style-instructed, and voice-cloned WAV generation (`RTF = 0.55x - 0.75x`) and seamless live 3-way VRAM swapping (`Qwen4-35B-A3B -> VoxCPM2 -> FLUX.3-Klein -> Qwen4-35B-A3B`) on a single 32 GB GPU.

## [v0.68.0]

### Highlights
- **Apple Silicon Metal 4 NAX (`Apple10` / M5 Max) Qwen4-35B-A3B Prefill & Multi-User Speedups**:
  - **Metal 4 NAX GQA-8 Sparse QSA Attention (`rad_nax_qsa.metal`, `rad_ops_qsa.mm`)**: Added `mtl_nax_qsa_group_union2` and `mtl_nax_qsa_gqa8_dh256_qg2` using hardware Metal 4 `matmul2d` (`16x32x128` / `16x128x32`), 128-bit `uint4` coalesced K/V loads, and first-tile rescale skipping, accelerating 32K sparse QSA attention by `3.5x`.
  - **W8A8 INT8 Metal 4 NAX MoE Prefill (`rad_nax_qsa.metal`, `rad_ops_q4hc_moe.mm`)**: Added INT8 dequant-cached MoE prefill (`mtl_nax_q4hc_moe_gather_i8`, `mtl_nax_q4hc_moe_build_tiles`, `mtl_nax_q4hc_moe_gu_w8a8_32x64`, `mtl_nax_q4hc_moe_gu_w8a8_64x64`, `mtl_nax_q4hc_moe_dn_w8a8_32x128`, `mtl_nax_q4hc_moe_dn_w8a8_64x128`) with indirect dispatch and automatic memory-budgeted caching, accelerating Qwen4 MoE prefill by `4.2x+`.
  - **INT8 NAX Non-Multiple-of-64 Prefill & Vectorized HC4 Prefill (`rad_ops_bridge.mm`, `rad_q2u_lm.metal`, `rad_ops_q4hc_moe.mm`)**: Unlocked `mtl_nax_gemm_i8_128x64` for LLM prefill projections like Qwen4 `hc_down` (`n = 260`), added vectorized `float4` `mtl_llm_hc_mean_collapse_q8_v4` and single-threadgroup `hc_mult == 4` inject-rmsnorm prefill kernels, and lowered the NAX GDN `chunk32` threshold from `256` to `32`.
  - **Multi-User `b <= 64` Fused NAX & Batched Metal Kernels (`rad_nax_gdn_chunk.metal`, `rad_nax_q2u_lm.metal`, `rad_q2u_lm.metal`, `rad_ops_q2u_lm.mm`, `rad_ops_ubtree.mm`, `rad_nax_moe_bkt.metal`)**: Added `b <= 64` Metal 4 NAX kernels (`hc_down`, `hc_up_collapse`, `gu_act`, `pair`, `qkv`, `q2u_tp_screen_b64`), batched 8-user Metal kernels (`qk_norm_rope_kv_multi8`, `gdn_conv_silu_chain_multi8_roll`, `gdn_recur_chain_multi8_roll_128`, `gdn_commit_conv_multi8`, `gdn_commit_ssm_multi8_128`), `cap_pack_f32`/`cap_gather_f32`, raised multi-user chunk limits to `64` on macOS, and unioned threadgroup memory in `mtl_nax_llm_moe_{gu_act,dn}_grouped_q4_tp` (`16.5 KB -> 8.2 KB`) for higher GPU occupancy.
  - **macOS Multi-User Stale-Slot & Stream-Safe Scratch Fixes (`standard_multi.rs`, `standard_multi_spec.rs`, `rad_ops_q2u_lm.mm`, `rad_metal_rt.mm`)**: Fixed a macOS multi-user token-0 corruption bug where `rad_llm_lm_head_screen_sample` could read a stale `xf16` shadow slot when Q8 quantization was skipped; synchronized Metal streams before scratch reallocations; expanded `MtlOp::params` to `512` bytes for profiling/capture safety.
  - **Verified Apple M5 Max (40-core GPU, 128 GB, Metal 4.1 NAX, `Qwen4-35B-A3B-UD-Q4_K_M` + DFlash2) Gains**:
    - `32K` Prefill: `2,420.6` -> **`5,187.8 tok/s`** (`2.14x`, `13.47s -> 6.29s`).
    - `8K` Prefill: `2,993.1` -> **`4,796.9 tok/s`** warm (`+60.3%`) / **`4,146.6 tok/s`** cold (`+38.5%`).
    - `C2` (2-user concurrent): `247.3` -> **`300.9 agg tok/s`** (`+21.7%`, `150.5 tok/s` per user).
    - `C4` (4-user concurrent): `354.6` -> **`406.1 agg tok/s`** (`+14.5%`, `101.5 tok/s` per user).
    - `C8` (8-user concurrent): `306.8` -> **`526.0 - 539.2 agg tok/s`** (`+71.4% to +75.7%`, `65.8 - 67.4 tok/s` per user).

## [v0.67.0]

### Highlights
- **AMD RDNA4 (`gfx1201`) ROCm HIP Qwen4-35B-A3B Prefill, Decode & Multi-User Speedups**:
  - **2-Token Group TQ3 Sparse QSA Attention (`rad_qsa_tq.hip`, `rad_qsa.hip`)**: Added `rad_qsa_gqa_tq_qg2_dh256_k` (`128` threads, `QG=2`) with `rad_qsa_group_union2_k`, coalesced wave-loads + `__shfl` for `k_tq`/`v_tq`, eliminated 32-way LDS bank conflicts on `sm_u.vt[288][16]`, and extended Split-K FP16 & TQ3 QSA up to `b <= 128`.
  - **Single-Pass Chunk-32 Q2U Screening & Fused Multi-User ROCm Kernels (`rad_q2u_lm.hip`, `rad_ubtree.hip`)**: Extended single-pass `rad_q2u_screen_topk_chunk32_k` up to `b <= 64`, added fused multi-user `rad_llm_qk_norm_rope_kv_multi`, `rad_llm_gdn_recur_chain_multi_roll`, `rad_llm_gdn_recur_chain_multi`, and `rad_llm_gdn_commit_path_multi`.
  - **Vectorized HC Collapse, Fused HC4 Prefill & Lowered RDNA4 WMMA Thresholds (`rad_q4hc_moe.hip`, `rad_q4_prefill.hip`, `rad_sudot4_gemm.hip`, `rad_flux_w8.hip`)**: Vectorized `rad_llm_hc_mean_collapse_q8_k` (`float4` + `qm_store_q8_1_quad`), added single-block `hc_mult==4` `rad_llm_hc4_inject_rmsnorm_q8_k` for prefill (`b >= 64`), padded LDS in `rocm_gdn_chunk32_prep_k` with `uint4` loads and `hipStreamIsCapturing` safety, wired `rocm_hc_down_splitk_q4_k` at `b == 1`, and lowered W8A8 WMMA thresholds from `128` to `24`.
  - **Verified R9700 (`gfx1201`, `--ctx 262144 --kv-cache tq3`, DFlash2) Gains**: Single-user code decode up to `314.5` peak / `235.1` avg pred tok/s (vs `198.1` baseline, `+19%` avg / `+59%` peak), `32K` cold prefill `4,349.5 tok/s` (`+6.0%` over `4,103.9`), `C4` aggregate `329.9-355.4 tok/s` (`+40% to +51%` over `235.8`), and `C8` aggregate `358.2-370.6 tok/s`.
- **Dual-Node DeepSeek (`rad-dsv41`) RDMA, DSA & DSpark MTP Speedups**:
  - **Adaptive DSpark Block Count (`crates/rad-dsv41/src/engine.rs`)**: Replaced hardcoded `n_blk = 3` with adaptive `self.dspark_blocks.clamp(1, 3)` during single-user MTP drafting, driving single-user decode from `25.6 tok/s` to `43.0-48.6 tok/s` (`+68% to +90%`).
  - **Stream-Scoped RDMA Synchronization & Multi-User Scheduling (`engine.rs`, `multi.rs`, `sched.rs`)**: Replaced full-device `sync_device()` barriers with `sync_stream(stream)` in branch exchanges and DSpark argmax so RoCE v2 RDMA exchanges no longer stall on `aux_stream` L2 prefetches; added n-gram pre-check to skip GPU draft + RDMA argmax when all active users match n-grams; tuned multi-user `default_k` (`m <= 4 -> 6`, `m > 4 -> 4`).
  - **DSA & MQA Attention Kernels (`rad_dsv41_dsa.cu`)**: Widened `idx_score_mma_f16_k` from `4` to `8` queries/CTA (`2x` less `k_cache` DRAM traffic, lifting `5.6K` prefill from `1,203.2` to `1,233.7 tok/s`), eliminated runtime `% slot_ctx` modulo divisions when `q0 <= slot_ctx`, and added `HB = 4` CTA dispatch when `(n_heads / 8) * M < 48` for low-CTA multi-user batches.
- **Blackwell (`sm_121a`) Coalesced INT8 Tensor Core Q2U LM-Head Screening (`rad_q2u_lm.cu`, `ubtree_multi.rs`, `standard_multi_spec.rs`)**:
  - Replaced DP4A `cu_q2u_screen_topk_chunk32_k` with 256-thread 8-warp hardware INT8 Tensor Core `cu_q2u_screen_topk_mma_k` (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` with 128-byte coalesced shared-memory `q2w` tile loads) and raised single-pass screening cap from `48` to `64` tokens.
  - **Verified DGX Spark (`GB10`, Zero Env Vars) Results**: `C8` aggregate jumped from `320.50` to `344.62` median / `372.7` peak tok/s (`+24.1 tok/s`), `C2` `178.40` tok/s, staggered `C4` improved to `21.23s` median / `21.00s` best (`0.69s` max gap), and cold prefill reached `6,450 / 6,213 / 6,069 / 5,758 / 5,212 tok/s` across `8K`-`262K` (`7.00M tok/s` warm replay at `262K`) with `24/24` 2-hop needles, `15/15` decode gates, and `20.0/20.0` fidelity.

## [v0.66.0]

### Highlights
- **MiniMax MFlashKV 4 KiB Block KV Cache Tiering (`rad-core::mflashkv`)**:
  - Full ABI-compatible `MiniMax-AI/MFlashKV` 4 KiB block engine (`MFlashIoRequest`, `MFlashIoStatus`, `MFlashRequestView`, `MFlashIoBatch`) with two-stage asynchronous `submit` / `finish` multi-queue `IoLink` workers.
  - **Zero-SSD Mode (`ram-4k`)**: Enabled by default (`--mflashkv-ram-mb`, default 1024 MB) to keep evicted multi-turn / multi-user KV + GDN + QSA + DFlash2/MTP prefix snapshots in 4 KiB-aligned host RAM pages without disk writes.
  - **Persistent NVMe SSD Mode (`ram+nvme-4k`)**: Enabled via `--mflashkv-dir <PATH>` (`--mflashkv-ssd-gb`, default 16 GB) for cross-request and cross-restart 4 KiB-aligned NVMe prefix caching with pending-queue lookahead prefetching and FNV1a-64 integrity verification across Linux, Windows, and macOS.
  - **Native RDMA/GPUNetIO Bridge (`rdma+nvme-4k`)**: Dynamic loader (`--mflashkv-lib`) for MiniMax's `libmflashkv_cuda.so` on Linux Hopper/Blackwell hosts running `mflashkv_target.ko`.
- **Blackwell (`sm_121a`) Prefill, Decode & Multi-User CUDA Kernel Speedups**:
  - **Hybrid Zero-Union `QG=1` / `QG=2` Sparse QSA Attention (`rad_q2u_lm.cu`, `rad_qsa.cu`)**: Added transposed-`m16n8k16` zero-union `cu_qsa_gqa8_mma_dh256_qg1_k` (`21 KB` SMEM, 4 blocks/SM) for `<= 32K` context and `cu_qsa_gqa8_mma_dh256_smallq_k<2>` for `> 32K` context with upfront 2048-group union preallocation, cutting sparse QSA prefill overhead across `8K` to `262K`.
  - **Single-Wave GDN Chunk32 Prefill (`rad_cuda_opt.cu`)**: Upgraded `cu_gdn_chunk32_state_wmma_k` to `dim3(4, 32)` single-wave occupancy (`3` blocks/SM) with bank-conflict-free SMEM strides, and optimized `cu_gdn_chunk32_prep_wmma_k` with in-place triangular inversion, unioned `24.8 KB` SMEM (`4` blocks/SM), vectorized `uint4` `M_out` stores, and `__half2` SIMD scaling.
  - **Blackwell NVFP4 MoE Upgrades (`rad_cuda_nvfp4_moe.cu`)**: Replaced synchronous 2-byte scale loads with 8-byte `cp.async.ca.shared.global` async double-buffering across all 4 Blackwell NVFP4 MoE WMMA kernels, replaced SMEM E2M1 LUTs with native hardware `cvt.rn.f16x2.e2m1x2`, upgraded grouped NVFP4 MoE from `cur += 2` to `cur += 4`, and set `RAD_MOE_GROUP_MIN_B = 2` default.
  - **Coalesced HC Inject-Norm & Direct MXFP8 Store (`rad_cuda_mxfp8.cu`, `rad_cuda_moe_mma.cu`)**: Rewrote `fast2048` HC inject-norm kernels for 100% coalesced stride-128 vector loads/stores, added fused `cu_elem_gate_mul_mxfp8_k`, and fused direct MXFP8 output inside `cu_hc_up_collapse_i8_k`.
  - **Multi-User `C4`/`C8` Fusions (`rad_q2u_lm.cu`, `rad_cuda_moe_mma.cu`, `rad_ops_cuda.cu`, `standard_multi_spec.rs`, `std_worker.rs`)**: Added single-pass `cu_q2u_screen_topk_chunk32_k`, Split-N warp-split-K Tensor Core `cu_gemm_f16w_f32x_m16_n32_k` for `moe.router` and fused `walpha+wbeta` (`b <= 64`), `BK=128` full-cache-line coalesced Split-K `cu_gemm_i8_scaled_smalln_k` + fused multi-target `int8` Tensor Core GEMMs (`wqkv+wgate`, `wq+wk+wv`, `shared.gate+up` at `b = 16..64`), CUDA-graph-safe multi-verify tail draining, `4096`-token startup prefill warmup, and concurrent burst coalescing.
  - **DGX Spark (`GB10`) Verified Results (Zero Env Vars)**: `91.6` SparkModelBench SparkIndex (`20.0/20.0` fidelity, `15/15` decode gates, `24/24` 2-hop needles, `21.38s` staggered C4, `6,385/6,200/6,073/5,760/5,128 tok/s` cold prefill across `8K`-`262K`, `100.9` prose / `159.6` code / `255.2` structured tok/s, and up to `348.2` median / `367.4` peak C8 aggregate tok/s).
  - **Pure `Q8_0` Dense Default + Lossless DFlash2 Tuning (`standard.rs`, `ubtree.rs`)**: Defaulted NVFP4 dense projections to pure `Q8_0` for full distribution fidelity and tuned DFlash2 `evict_alpha = 1.20` with `Q4_0` drafter weights (`n_embd <= 4096`) and `49,152`-row hot-vocab screening (`vocab_size == 248,320`) with zero environment variables.
- **Native GGUF IQ/K MoE Speedups**:
  - Template-specialized grouped GGUF IQ/K-quant MoE kernels (`rad_cuda_iq_moe.cu`) with `__half` shared memory, boosting 16 GB RTX 5080 `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS + DFlash2` throughput up to `247 tok/s`.
- **Automated Release Notes**: Updated `.github/workflows/release.yml` to automatically populate GitHub Releases from `CHANGELOG.md` (with commit-log fallback).

## [v0.65.0]

### Highlights
- **Native GPU GGUF IQ/K-Quant MoE Kernel (`rad_cuda_iq_moe.cu`)**: Direct in-VRAM fused MoE execution for all 13 GGUF 256-weight superblock types (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`) with zero requantization overhead.
- **Tight-VRAM Auto-Tuning**: Automatically packs token embeddings as `Q4_0_SOA` (`fmt == 2`) and caps default prefill batch size to `256` on <=18 GB MoE GPUs.
- **L2-Tiled GDN Prefill Fix**: Fixed `n_k_heads` sign handling (`nk_abs = abs(n_k_heads)`) in grouped-V L2-tiled GDN prefill (`rad_cuda_opt.cu`).
- **Windows CUDA Build Resilience**: Hardened `build_rad_ops.ps1` to verify `nvcc.exe` presence across `CUDA_PATH` and Toolkit installations.
- **4-Backend FFI Parity**: Matching symbols wired across CUDA, ROCm, Metal, and CPU backends.
