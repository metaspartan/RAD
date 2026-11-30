set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCH_SPEC="${RAD_ARCH:-gfx1201}"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
JOBS="${RAD_JOBS:-$(nproc 2>/dev/null || echo 4)}"
cd "$SCRIPT_DIR"
SRCS=(
  rad_ops.hip
  rad_ops_fused.hip
  rad_batch.hip
  rad_batch_fused.hip
  rad_dspark.hip
  rad_dflash2.hip
  rad_vision.hip
  rad_sudot4_gemm.hip
  rad_sudot4_moe.hip
  rad_sudot4_b1_attn.hip
  rad_wmma_gemm.hip
  rad_wmma_attn.hip
  rad_q8kv_store.hip
  rad_q8kv_attn.hip
  rad_llm.hip
  rad_flux.hip
)
OBJDIR="$(mktemp -d)"
trap 'rm -rf "$OBJDIR"' EXIT
ARCH_FLAGS=()
HAS_GFX12=0
IFS=',;' read -ra ARCH_LIST <<< "$ARCH_SPEC"
for a in "${ARCH_LIST[@]}"; do
  if [ -n "$a" ]; then
    ARCH_FLAGS+=("--offload-arch=$a")
    case "$a" in
      gfx12*) HAS_GFX12=1 ;;
    esac
  fi
done
FLAGS=(-O3 -munsafe-fp-atomics "${ARCH_FLAGS[@]}" -fPIC)
if [ "$HAS_GFX12" -eq 1 ]; then
  FLAGS+=(-DRAD_GFX12=1)
fi
OBJS=()
PIDS=()
for src in "${SRCS[@]}"; do
  obj="$OBJDIR/${src%.hip}.o"
  OBJS+=("$obj")
  hipcc "${FLAGS[@]}" -c "$src" -o "$obj" &
  PIDS+=($!)
  if [ "${#PIDS[@]}" -ge "$JOBS" ]; then
    wait "${PIDS[0]}"
    PIDS=("${PIDS[@]:1}")
  fi
done
for pid in "${PIDS[@]}"; do
  wait "$pid"
done
hipcc "${ARCH_FLAGS[@]}" -shared "${OBJS[@]}" \
  "-Wl,-rpath,${ROCM_PATH}/lib" "-Wl,-rpath,${ROCM_PATH}/core/lib" \
  -o librad_ops.so
