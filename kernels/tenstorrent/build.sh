#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${SCRIPT_DIR}/librad_tt_ops.so"
CXX="${CXX:-g++}"

FLAGS=(-O3 -std=c++17 -fPIC -shared)
LIBS=()

if [[ -n "${TT_METAL_HOME:-}" && -d "${TT_METAL_HOME}/tt_metal/api" ]]; then
    FLAGS+=(-DRAD_WITH_TT_METAL -I"${TT_METAL_HOME}/tt_metal/api" -I"${TT_METAL_HOME}/tt_metal/include")
    if [[ -d "${TT_METAL_HOME}/build/lib" ]]; then
        LIBS+=(-L"${TT_METAL_HOME}/build/lib" -Wl,-rpath,"${TT_METAL_HOME}/build/lib" -ltt_metal)
    fi
fi

"${CXX}" "${FLAGS[@]}" "${SCRIPT_DIR}/rad_tt_host.cpp" "${LIBS[@]}" -o "${OUT}.tmp"
mv -f "${OUT}.tmp" "${OUT}"
echo "Built ${OUT}"
