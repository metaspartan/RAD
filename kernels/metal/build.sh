#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${SCRIPT_DIR}/librad_ops.dylib"
OBJ_DIR="$(mktemp -d)"
trap 'rm -rf "${OBJ_DIR}"' EXIT

python3 - "${SCRIPT_DIR}" "${OBJ_DIR}/rad_metal_shaders.h" <<'PYEOF'
import os, sys
root, out_h = sys.argv[1], sys.argv[2]
files = [
    "rad_common.metal",
    "rad_gemm.metal",
    "rad_attn.metal",
    "rad_moe.metal",
    "rad_dflash2.metal",
    "rad_vision.metal",
    "rad_llm.metal",
    "rad_llm_opt.metal",
    "rad_lowbit.metal",
    "rad_flux.metal",
    "rad_ubtree.metal",
    "rad_tq.metal",
    "rad_q4hc_moe.metal",
    "rad_q2u_lm.metal",
    "rad_sg_gdn_chunk.metal",
    "rad_qsa.metal",
    "rad_3d.metal",
    "rad_dstreamer.metal",
    "rad_janght.metal",
]
parts = []
for f in files:
    parts.append(open(os.path.join(root, f), "r", encoding="utf-8").read())
combined = "\n".join(parts)
data = combined.encode("utf-8") + b"\0"
nax_files = ["rad_nax.metal", "rad_nax_f16.metal", "rad_nax_dense.metal", "rad_nax_nvfp4.metal", "rad_nax_dflash2.metal", "rad_nax_attn.metal", "rad_nax_moe_sparse.metal", "rad_nax_moe_bkt.metal", "rad_nax_gdn_chunk.metal", "rad_nax_flux.metal", "rad_nax_flux2.metal", "rad_nax_sage.metal", "rad_nax_vision.metal", "rad_nax_llm.metal", "rad_nax_q2u_lm.metal", "rad_nax_qsa.metal"]
nax_data = "\n".join(open(os.path.join(root, f), "r", encoding="utf-8").read() for f in nax_files).encode("utf-8") + b"\0"
with open(out_h, "w", encoding="utf-8") as fp:
    fp.write("#pragma once\n")
    fp.write("static const char RAD_METAL_ALL_SHADERS[] = {\n")
    for i in range(0, len(data), 24):
        chunk = ",".join(str(b) for b in data[i:i+24])
        fp.write(chunk + ",\n")
    fp.write("};\n")
    fp.write("static const char RAD_METAL_NAX_SHADERS[] = {\n")
    for i in range(0, len(nax_data), 24):
        chunk = ",".join(str(b) for b in nax_data[i:i+24])
        fp.write(chunk + ",\n")
    fp.write("};\n")
PYEOF

SRCS=(
    rad_metal_rt.mm
    rad_ane.mm
    rad_ops_bridge.mm
    rad_ops_dflash2.mm
    rad_ops_ext.mm
    rad_ops_ubtree.mm
    rad_ops_tq.mm
    rad_ops_q4hc_moe.mm
    rad_ops_q2u_lm.mm
    rad_ops_flux_nax.mm
    rad_ops_qsa.mm
    rad_ops_3d.mm
    rad_ops_dstreamer.mm
    rad_ops_janght.mm
)

PIDS=()
OBJS=()
for src in "${SRCS[@]}"; do
    obj="${OBJ_DIR}/${src%.mm}.o"
    OBJS+=("${obj}")
    clang++ -std=c++17 -O3 -fobjc-arc -fPIC \
        -I"${SCRIPT_DIR}" -I"${OBJ_DIR}" \
        -c "${SCRIPT_DIR}/${src}" -o "${obj}" &
    PIDS+=($!)
done

for pid in "${PIDS[@]}"; do
    wait "${pid}"
done

clang++ -std=c++17 -O3 -fobjc-arc -shared "${OBJS[@]}" \
    -install_name "@rpath/librad_ops.dylib" \
    -framework Metal \
    -framework MetalPerformanceShaders \
    -framework Foundation \
    -framework CoreML \
    -framework Accelerate \
    -framework IOSurface \
    -framework IOKit \
    -o "${OUT}"

echo "Built ${OUT} (Apple Silicon Metal + ANE)"
