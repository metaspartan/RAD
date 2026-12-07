# Changelog

All notable changes to RAD are documented in this file.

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
