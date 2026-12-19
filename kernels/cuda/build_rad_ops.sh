#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_PATH="${CUDA_PATH:-/usr/local/cuda}"
NVCC="${CUDA_PATH}/bin/nvcc"
OUT="${SCRIPT_DIR}/librad_ops.so"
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
    local candidates=(80 86 87 89 90 100 120 121)
    local out=()
    for c in "${candidates[@]}"; do
        if arch_supported "${c}"; then
            out+=("${c}")
        fi
    done
    local IFS=','
    echo "${out[*]}"
}

ARCH_SPEC="$(detect_arch_spec)"

arch_gencode_name() {
    local a="$1"
    if [[ "${a}" == "120" || "${a}" == "121" ]]; then
        echo "${a}a"
    else
        echo "${a}"
    fi
}

ARCH_FLAGS=()
BUILT_ARCHS=()
if [[ "${ARCH_SPEC}" == *","* || "${ARCH_SPEC}" == *";"* ]]; then
    IFS=',;' read -ra ARCH_LIST <<< "${ARCH_SPEC}"
    LAST_NUM=""
    for raw in "${ARCH_LIST[@]}"; do
        a="${raw#sm_}"
        a="${a#compute_}"
        a_base="${a%a}"
        if [[ -n "${a_base}" ]] && arch_supported "${a_base}"; then
            ga="$(arch_gencode_name "${a_base}")"
            ARCH_FLAGS+=(-gencode "arch=compute_${ga},code=sm_${ga}")
            BUILT_ARCHS+=("${ga}")
            LAST_NUM="${ga}"
        fi
    done
    if [[ -n "${LAST_NUM}" ]]; then
        ARCH_FLAGS+=(-gencode "arch=compute_${LAST_NUM},code=compute_${LAST_NUM}")
    fi
else
    a="${ARCH_SPEC#sm_}"
    a="${a#compute_}"
    a_base="${a%a}"
    if arch_supported "${a_base}"; then
        ga="$(arch_gencode_name "${a_base}")"
        ARCH_FLAGS=(-gencode "arch=compute_${ga},code=sm_${ga}" -gencode "arch=compute_${ga},code=compute_${ga}")
        BUILT_ARCHS+=("${ga}")
    fi
fi
if (( ${#ARCH_FLAGS[@]} == 0 )); then
    echo "No supported CUDA architectures found for RAD_CUDA_ARCH=${ARCH_SPEC}" >&2
    exit 1
fi
ARCH_SPEC="$(IFS=','; echo "${BUILT_ARCHS[*]}")"

SRCS=(
    rad_cuda_rt.cu
    rad_ops_cuda.cu
    rad_ops_cuda_stubs.cu
    rad_llm.cu
    rad_ubtree.cu
    rad_tq.cu
    rad_q4hc_moe.cu
    rad_q2u_lm.cu
    rad_cuda_opt.cu
    rad_cuda_moe_mma.cu
    rad_cuda_nvfp4_moe.cu
    rad_cuda_iq_moe.cu
    rad_cuda_mxfp8.cu
    rad_flux.cu
    rad_qsa.cu
    rad_qsa_fp8.cu
    rad_qsa_tq.cu
    rad_3d.cu
    rad_dstreamer.cu
    rad_janght.cu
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

"${NVCC}" -O3 "${ARCH_FLAGS[@]}" --shared "${OBJS[@]}" -lcublas -lcublasLt -lcudart \
    -Xlinker -rpath,"${CUDA_PATH}/lib64" \
    -Xlinker -rpath,"${CUDA_PATH}/targets/x86_64-linux/lib" \
    -Xlinker -rpath,"${CUDA_PATH}/targets/sbsa-linux/lib" \
    -o "${OUT}"
echo "Built ${OUT} for ${ARCH_SPEC}"
