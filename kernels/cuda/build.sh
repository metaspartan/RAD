#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_PATH="${CUDA_PATH:-/usr/local/cuda}"
NVCC="${CUDA_PATH}/bin/nvcc"
OUT="${SCRIPT_DIR}/librad_cuda_ops.so"
OBJ_DIR="$(mktemp -d)"
trap 'rm -rf "${OBJ_DIR}"' EXIT

SUPPORTED_ARCHS="$("${NVCC}" --list-gpu-arch 2>/dev/null || true)"
arch_supported() {
    local num="$1"
    if [[ -z "${SUPPORTED_ARCHS}" ]]; then
        return 0
    fi
    grep -qx "compute_${num}" <<< "${SUPPORTED_ARCHS}"
}

detect_arch_spec() {
    if [[ -n "${RAD_CUDA_ARCH:-}" && "${RAD_CUDA_ARCH}" != "auto" && "${RAD_CUDA_ARCH}" != "all" ]]; then
        echo "${RAD_CUDA_ARCH}"
        return
    fi
    if [[ "${RAD_CUDA_ARCH:-auto}" != "all" ]] && command -v nvidia-smi >/dev/null 2>&1; then
        local caps
        caps="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' .' | awk '!seen[$0]++' || true)"
        local valid=()
        for c in ${caps}; do
            if [[ "${c}" =~ ^[0-9]+$ ]] && (( c >= 80 )) && arch_supported "${c}"; then
                valid+=("${c}")
            fi
        done
        if (( ${#valid[@]} > 0 )); then
            local IFS=','
            echo "${valid[*]}"
            return
        fi
    fi
    local candidates=(80 86 89 90 100 120 121)
    local out=()
    for c in "${candidates[@]}"; do
        if arch_supported "${c}"; then
            out+=("${c}")
        fi
    done
    local IFS=','
    echo "${out[*]}"
}

arch_gencode_name() {
    case "$1" in
        90|100|101|120|121) echo "${1}a" ;;
        *) echo "$1" ;;
    esac
}

ARCH_SPEC="$(detect_arch_spec)"

ARCH_FLAGS=()
if [[ "${ARCH_SPEC}" == *","* || "${ARCH_SPEC}" == *";"* ]]; then
    IFS=',;' read -ra ARCH_LIST <<< "${ARCH_SPEC}"
    LAST_NUM=""
    for raw in "${ARCH_LIST[@]}"; do
        a="${raw#sm_}"
        a="${a#compute_}"
        a="$(arch_gencode_name "${a}")"
        if [[ -n "${a}" ]]; then
            ARCH_FLAGS+=(-gencode "arch=compute_${a},code=sm_${a}")
            LAST_NUM="${a}"
        fi
    done
    if [[ -n "${LAST_NUM}" ]]; then
        ARCH_FLAGS+=(-gencode "arch=compute_${LAST_NUM},code=compute_${LAST_NUM}")
    fi
else
    a="${ARCH_SPEC#sm_}"
    a="${a#compute_}"
    a="$(arch_gencode_name "${a}")"
    ARCH_FLAGS=(-gencode "arch=compute_${a},code=sm_${a}" -gencode "arch=compute_${a},code=compute_${a}")
fi

SRCS=(
    rad_exl3.cu
    rad_exl3_mma.cu
    rad_exl3_prefill.cu
    rad_dsv41_ops.cu
    rad_dsv41_fp8.cu
    rad_dsv41_router.cu
    rad_dsv41_dsa.cu
    rad_dsv41_mqa_multi.cu
    rad_dsv41_vision.cu
    rad_dsv41_janght.cu
    rad_glm5_kda.cu
    rad_rdma.cu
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

"${NVCC}" -O3 "${ARCH_FLAGS[@]}" --shared "${OBJS[@]}" -libverbs -lcublas -lcublasLt -o "${OUT}.tmp"
mv -f "${OUT}.tmp" "${OUT}"
echo "Built ${OUT} for ${ARCH_SPEC}"
