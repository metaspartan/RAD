#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_PATH="${CUDA_PATH:-/usr/local/cuda}"
ARCH_SPEC="${RAD_CUDA_ARCH:-sm_121}"
NVCC="${CUDA_PATH}/bin/nvcc"
OUT="${SCRIPT_DIR}/librad_ops.so"
OBJ_DIR="$(mktemp -d)"
trap 'rm -rf "${OBJ_DIR}"' EXIT

ARCH_FLAGS=()
if [[ "${ARCH_SPEC}" == *","* || "${ARCH_SPEC}" == *";"* ]]; then
    IFS=',;' read -ra ARCH_LIST <<< "${ARCH_SPEC}"
    LAST_NUM=""
    for raw in "${ARCH_LIST[@]}"; do
        a="${raw#sm_}"
        a="${a#compute_}"
        if [[ -n "${a}" ]]; then
            ARCH_FLAGS+=(-gencode "arch=compute_${a},code=sm_${a}")
            LAST_NUM="${a}"
        fi
    done
    if [[ -n "${LAST_NUM}" ]]; then
        ARCH_FLAGS+=(-gencode "arch=compute_${LAST_NUM},code=compute_${LAST_NUM}")
    fi
else
    ARCH_FLAGS=(-arch="${ARCH_SPEC}")
fi

SRCS=(
    rad_cuda_rt.cu
    rad_ops_cuda.cu
    rad_ops_cuda_stubs.cu
    rad_llm.cu
    rad_flux.cu
)

PIDS=()
OBJS=()
for src in "${SRCS[@]}"; do
    obj="${OBJ_DIR}/${src%.cu}.o"
    OBJS+=("${obj}")
    "${NVCC}" -O3 "${ARCH_FLAGS[@]}" --use_fast_math -Xcompiler -fPIC \
        -I"${SCRIPT_DIR}" -c "${SCRIPT_DIR}/${src}" -o "${obj}" &
    PIDS+=($!)
done

for pid in "${PIDS[@]}"; do
    wait "${pid}"
done

"${NVCC}" -O3 "${ARCH_FLAGS[@]}" --shared "${OBJS[@]}" -lcublas -lcudart \
    -Xlinker -rpath,"${CUDA_PATH}/lib64" \
    -Xlinker -rpath,"${CUDA_PATH}/targets/x86_64-linux/lib" \
    -Xlinker -rpath,"${CUDA_PATH}/targets/sbsa-linux/lib" \
    -o "${OUT}"
echo "Built ${OUT} for ${ARCH_SPEC}"
