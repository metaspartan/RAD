set -euo pipefail
VER="${1:-0.1.0}"
BACKEND="${2:-rocm}"
ARCH="$(dpkg --print-architecture 2>/dev/null || echo amd64)"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PKG="$ROOT/dist/deb_stage"
rm -rf "$PKG"
mkdir -p "$PKG/DEBIAN" "$PKG/usr/bin" "$PKG/usr/lib/rad" "$PKG/etc/ld.so.conf.d" "$PKG/usr/share/doc/rad"
cp "$ROOT/target/release/rad" "$PKG/usr/bin/rad"
cp "$ROOT/kernels/${BACKEND}/librad_ops.so" "$PKG/usr/lib/rad/librad_ops.so"
cp "$ROOT/LICENSE" "$PKG/usr/share/doc/rad/copyright"
echo "/usr/lib/rad" > "$PKG/etc/ld.so.conf.d/rad.conf"
chmod 755 "$PKG/usr/bin/rad"
cat << EOF > "$PKG/DEBIAN/control"
Package: rad
Version: ${VER}
Section: utils
Priority: optional
Architecture: ${ARCH}
Maintainer: Carsen Klock <metaspartan@users.noreply.github.com>
Description: RAD - High-performance Rust + ROCm/CUDA multimodal LLM inference engine
 High-throughput LLM inference engine with native DFlash 2 speculative decoding,
 tensor core matrix kernels, continuous batching, and GPU vision support.
EOF
cat << 'EOF' > "$PKG/DEBIAN/postinst"
#!/bin/sh
set -e
ldconfig
EOF
cat << 'EOF' > "$PKG/DEBIAN/postrm"
#!/bin/sh
set -e
ldconfig
EOF
chmod 755 "$PKG/DEBIAN/postinst" "$PKG/DEBIAN/postrm"
mkdir -p "$ROOT/dist"
dpkg-deb --root-owner-group --build "$PKG" "$ROOT/dist/rad_${VER}_${ARCH}.deb"
rm -rf "$PKG"
