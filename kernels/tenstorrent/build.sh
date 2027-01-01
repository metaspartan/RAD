#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${SCRIPT_DIR}/librad_tt_ops.so"
CXX="${CXX:-g++}"

FLAGS=(-O3 -std=c++20 -fPIC -shared)
LIBS=()

TT_PREFIX=""
if [[ -n "${TT_METAL_HOME:-}" && -d "${TT_METAL_HOME}/usr/include/tt-metalium" ]]; then
    TT_PREFIX="${TT_METAL_HOME}/usr"
elif [[ -d "/opt/tenstorrent/tt-metal/usr/include/tt-metalium" ]]; then
    TT_PREFIX="/opt/tenstorrent/tt-metal/usr"
elif [[ -d "/usr/include/tt-metalium" ]]; then
    TT_PREFIX="/usr"
fi

if [[ -n "${TT_PREFIX}" ]]; then
    FLAGS+=(
        -DRAD_WITH_TT_METAL
        -DSPDLOG_FMT_EXTERNAL
        -DFMT_HEADER_ONLY=0
        -DTT_METALIUM_SUPPRESS_DEPRECATED_HEADER_WARNINGS
        -I"${TT_PREFIX}/include"
        -I"${TT_PREFIX}/include/metalium-thirdparty"
    )
    if [[ -d "${TT_PREFIX}/lib" ]]; then
        LIBS+=(-L"${TT_PREFIX}/lib" -Wl,-rpath,"${TT_PREFIX}/lib" -ltt_metal -ltt-umd -ltt_stl -lfmt)
    fi
elif [[ -n "${TT_METAL_HOME:-}" && -d "${TT_METAL_HOME}/tt_metal/api" ]]; then
    FLAGS+=(-DRAD_WITH_TT_METAL -I"${TT_METAL_HOME}/tt_metal/api" -I"${TT_METAL_HOME}/tt_metal/include")
    if [[ -d "${TT_METAL_HOME}/build/lib" ]]; then
        LIBS+=(-L"${TT_METAL_HOME}/build/lib" -Wl,-rpath,"${TT_METAL_HOME}/build/lib" -ltt_metal)
    fi
fi

KERNELS=(
    reader_dram_interleaved_bh.cpp
    writer_dram_interleaved_bh.cpp
    reader_l1_sharded_bh.cpp
    writer_l1_sharded_bh.cpp
    reader_eth_ccl_bh.cpp
    writer_eth_ccl_bh.cpp
    compute_matmul_bfp8_bh.cpp
    compute_rmsnorm_rope_bh.cpp
    compute_sdpa_bh.cpp
    compute_exl3_dequant_bh.cpp
    compute_dstreamer_attn_bh.cpp
    compute_dstreamer_gru_swiglu_bh.cpp
    compute_gdn_recur_bh.cpp
    compute_moe_route_q4_bh.cpp
    compute_tq_kv_bh.cpp
    compute_swa_softcap_bh.cpp
    ccl_p150a_tp2_bh.cpp
    compute_dit_adaln_bh.cpp
    compute_mm_dit_attn_bh.cpp
    compute_conv2d_vae_bh.cpp
    compute_conv3d_vae_bh.cpp
    compute_video_dit_3d_rope_bh.cpp
    compute_audio_conv1d_snake_bh.cpp
    compute_3d_sparse_dit_bh.cpp
    compute_decision_pool_bh.cpp
    bh_dit/reader_gemm_a_mcast.cpp
    bh_dit/reader_gemm_b_writer_c.cpp
    bh_dit/compute_gemm_bh.cpp
    bh_dit/reader_vae_im2col.cpp
    bh_dit/reader_flash_attn.cpp
    bh_dit/compute_flash_attn.cpp
    bh_dit/writer_flash_attn.cpp
    bh_dit/reader_norm_adaln.cpp
    bh_dit/compute_norm_adaln.cpp
    bh_dit/writer_norm_adaln.cpp
    bh_dit/reader_qk_norm_rope.cpp
    bh_dit/compute_qk_norm_rope.cpp
    bh_dit/writer_qk_norm_rope.cpp
    bh_dit/reader_eltwise.cpp
    bh_dit/compute_eltwise.cpp
    bh_dit/writer_eltwise.cpp
    bh_dit/kernel_vae_norm.cpp
    bh_dit/kernel_vae_spatial.cpp
    bh_ccl/bh_ccl_common.hpp
    bh_ccl/bh_ccl_init_routes.cpp
    bh_ccl/bh_ccl_allreduce_l1_reader.cpp
    bh_ccl/bh_ccl_allreduce_l1_sender.cpp
    bh_ccl/bh_ccl_allreduce_l1_compute.cpp
    bh_ccl/bh_ccl_direct_wire_dram.cpp
    bh_ccl/bh_ccl_top16_merge.cpp
    bh_qwen4/ops/reader_dram_copy.cpp
    bh_muse/bh_muse_layout.hpp
    bh_muse/ops/embed_muse.cpp
    bh_muse/ops/reader_muse_norm.cpp
    bh_muse/ops/compute_muse_norm.cpp
    bh_muse/ops/writer_muse_norm.cpp
    bh_muse/ops/reader_muse_attn.cpp
    bh_muse/ops/compute_muse_attn.cpp
    bh_muse/ops/writer_muse_attn.cpp
    bh_muse/ops/muse_commit_kv.cpp
    bh_muse/ops/muse_extract_row.cpp
    bh_muse/mm/reader_muse_mm_dec.cpp
    bh_muse/mm/compute_muse_mm_dec.cpp
    bh_muse/mm/writer_muse_mm_dec.cpp
    bh_muse/mm/reader_muse_mm_pf.cpp
    bh_muse/mm/compute_muse_mm_pf.cpp
    bh_muse/mm/writer_muse_mm_pf.cpp
    config/p150a_1x2.textproto
)

for k in "${KERNELS[@]}"; do
    if [[ ! -f "${SCRIPT_DIR}/${k}" ]]; then
        echo "Missing Tenstorrent Blackhole kernel: ${k}" >&2
        exit 1
    fi
done

"${CXX}" "${FLAGS[@]}" "${SCRIPT_DIR}/rad_tt_host.cpp" "${SCRIPT_DIR}/rad_tt_qwen4_engine.cpp" "${SCRIPT_DIR}/rad_tt_muse_engine.cpp" "${SCRIPT_DIR}/rad_tt_ops_bridge.cpp" "${LIBS[@]}" -o "${OUT}.tmp"
mv -f "${OUT}.tmp" "${OUT}"
ln -sf librad_tt_ops.so "${SCRIPT_DIR}/librad_ops.so"
echo "Built ${OUT} + librad_ops.so (${#KERNELS[@]} Blackhole kernels registered)"
