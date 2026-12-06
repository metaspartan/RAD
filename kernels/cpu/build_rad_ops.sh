#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
CXX="${CXX:-g++}"
ARCH_FLAGS=""
case "$(uname -m)" in
  x86_64|amd64)
    if [ "${RAD_CPU_PORTABLE:-0}" = "1" ]; then
      ARCH_FLAGS="-mavx2 -mfma"
    else
      ARCH_FLAGS="-march=native"
    fi
    ;;
  arm64|aarch64)
    if [ "${RAD_CPU_PORTABLE:-0}" = "1" ]; then
      ARCH_FLAGS=""
    else
      ARCH_FLAGS="-march=native"
    fi
    ;;
esac
if [ "$(uname -s)" = "Darwin" ]; then
  OUT="$DIR/librad_ops.dylib"
  "$CXX" -O3 -std=c++17 -fPIC $ARCH_FLAGS -shared -pthread \
    "$DIR/rad_ops_cpu.cpp" "$DIR/rad_ops_cpu_llm.cpp" "$DIR/rad_ops_cpu_stubs.cpp" -o "$OUT"
else
  OUT="$DIR/librad_ops.so"
  "$CXX" -O3 -std=c++17 -fPIC $ARCH_FLAGS -shared -pthread \
    "$DIR/rad_ops_cpu.cpp" "$DIR/rad_ops_cpu_llm.cpp" "$DIR/rad_ops_cpu_stubs.cpp" -o "$OUT"
fi
echo "Built $OUT"
