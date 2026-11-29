#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_PATH="${CUDA_PATH:-/usr/local/cuda}"
ARCH="${RAD_CUDA_ARCH:-sm_121}"
NVCC="${CUDA_PATH}/bin/nvcc"
OUT="${SCRIPT_DIR}/librad_cuda_ops.so"
OBJ_DIR="$(mktemp -d)"
trap 'rm -rf "${OBJ_DIR}"' EXIT

SRCS=(
    rad_exl3.cu
    rad_exl3_mma.cu
    rad_exl3_prefill.cu
    rad_dsv41_ops.cu
    rad_dsv41_router.cu
    rad_dsv41_dsa.cu
    rad_dsv41_vision.cu
    rad_rdma.cu
)

PIDS=()
OBJS=()
for src in "${SRCS[@]}"; do
    obj="${OBJ_DIR}/${src%.cu}.o"
    OBJS+=("${obj}")
    "${NVCC}" -O3 -arch="${ARCH}" --use_fast_math -Xcompiler -fPIC \
        -I"${SCRIPT_DIR}" -c "${SCRIPT_DIR}/${src}" -o "${obj}" &
    PIDS+=($!)
done

for pid in "${PIDS[@]}"; do
    wait "${pid}"
done

"${NVCC}" -O3 -arch="${ARCH}" --shared "${OBJS[@]}" -libverbs -lcublas -o "${OUT}"
echo "Built ${OUT} for ${ARCH}"
