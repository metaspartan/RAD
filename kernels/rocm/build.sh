set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
JOBS="${RAD_JOBS:-$(nproc 2>/dev/null || echo 4)}"
ALL_ROCM_ARCHS="gfx906,gfx908,gfx90a,gfx942,gfx950,gfx1100,gfx1101,gfx1102,gfx1103,gfx1150,gfx1151,gfx1200,gfx1201"
detect_rocm_arch() {
  local found=""
  if command -v amdgpu-arch >/dev/null 2>&1; then
    found="$(amdgpu-arch 2>/dev/null | grep -E '^gfx[0-9a-f]+$' | sort -u | paste -sd, - || true)"
  fi
  if [ -z "$found" ] && command -v rocminfo >/dev/null 2>&1; then
    found="$(rocminfo 2>/dev/null | grep -oE 'gfx[0-9]{3,4}[a-f]?' | sort -u | paste -sd, - || true)"
  fi
  if [ -n "$found" ]; then
    echo "$found"
  else
    echo "gfx1201"
  fi
}
ARCH_SPEC="${RAD_ARCH:-}"
if [ -z "$ARCH_SPEC" ] || [ "$ARCH_SPEC" = "auto" ]; then
  ARCH_SPEC="$(detect_rocm_arch)"
elif [ "$ARCH_SPEC" = "all" ]; then
  ARCH_SPEC="$ALL_ROCM_ARCHS"
fi
cd "$SCRIPT_DIR"
SRCS=(
  rad_ops.hip
  rad_ops_fused.hip
  rad_batch.hip
  rad_batch_fused.hip
  rad_dspark.hip
  rad_dflash2.hip
  rad_tree.hip
  rad_vision.hip
  rad_sudot4_gemm.hip
  rad_sudot4_moe.hip
  rad_sudot4_b1_attn.hip
  rad_wmma_gemm.hip
  rad_wmma_attn.hip
  rad_q8kv_store.hip
  rad_q8kv_attn.hip
  rad_llm.hip
  rad_ubtree.hip
  rad_tq.hip
  rad_tq_fast.hip
  rad_q4hc_moe.hip
  rad_q4_prefill.hip
  rad_q2u_lm.hip
  rad_flux.hip
  rad_flux_w8.hip
  rad_flux_sage.hip
  rad_gqa256_fast.hip
  rad_qsa.hip
  rad_qsa_tq.hip
  rad_exl3.hip
  rad_3d.hip
  rad_dstreamer.hip
  rad_janght.hip
)
OBJDIR="$(mktemp -d)"
trap 'rm -rf "$OBJDIR"' EXIT
ARCH_FLAGS=()
HAS_GFX12=0
HAS_WMMA=0
IFS=',;' read -ra ARCH_LIST <<< "$ARCH_SPEC"
for a in "${ARCH_LIST[@]}"; do
  if [ -n "$a" ]; then
    ARCH_FLAGS+=("--offload-arch=$a")
    case "$a" in
      gfx12*) HAS_GFX12=1; HAS_WMMA=1 ;;
      gfx11*) HAS_WMMA=1 ;;
    esac
  fi
done
FLAGS=(-O3 -munsafe-fp-atomics "${ARCH_FLAGS[@]}" -fPIC)
if [ "$HAS_GFX12" -eq 1 ]; then
  FLAGS+=(-DRAD_GFX12=1)
fi
if [ "$HAS_WMMA" -eq 1 ]; then
  FLAGS+=(-DRAD_HAS_WMMA=1)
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
echo "Built $SCRIPT_DIR/librad_ops.so for $ARCH_SPEC"
