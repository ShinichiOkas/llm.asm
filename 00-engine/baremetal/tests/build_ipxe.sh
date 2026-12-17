#!/bin/bash
# Build the iPXE EFI driver used by the bare-metal network path: iPXE's
# intel (I225-V, e1000 family) and aqc1xx (Marvell AQtion, AQC113) drivers
# in one .efidrv. Pinned source commit; Debian arm64 or amd64 container with an
# x86_64 cross toolchain, so it runs on Apple silicon too.
#   usage: tests/build_ipxe.sh [OUT_DIR]   (default ~/.cache/bm-build/ipxe-out)
# Writes OUT_DIR/IPXE.EFI and OUT_DIR/build.log; prints its sha256.
set -euo pipefail
IPXE_REPO=https://github.com/ipxe/ipxe.git
IPXE_COMMIT=2a565762995e8c9267d9b883d257d79454b1adfa
OUT=${1:-$HOME/.cache/bm-build/ipxe-out}
SRC=${IPXE_SRC:-$HOME/.cache/bm-build/src/ipxe}
mkdir -p "$OUT"
[ -d "$SRC/.git" ] || git clone -q "$IPXE_REPO" "$SRC"
git -C "$SRC" cat-file -e "$IPXE_COMMIT^{commit}" 2>/dev/null || git -C "$SRC" fetch -q origin "$IPXE_COMMIT"
git -C "$SRC" checkout -q "$IPXE_COMMIT"
# The link stamps a build time; take it from the commit so rebuilds match byte for byte.
EPOCH=$(git -C "$SRC" log -1 --format=%ct)
docker run --rm -e SOURCE_DATE_EPOCH="$EPOCH" -v "$SRC":/ipxe -v "$OUT":/out -w /ipxe/src debian:bookworm bash -c '
  set -e
  apt-get update -qq >/dev/null
  apt-get install -y -qq gcc gcc-x86-64-linux-gnu binutils-x86-64-linux-gnu make perl liblzma-dev >/dev/null 2>&1
  rm -f bin-x86_64-efi/intel--aqc1xx.efidrv*
  make -j8 CROSS=x86_64-linux-gnu- bin-x86_64-efi/intel--aqc1xx.efidrv >/out/build.log 2>&1 || { tail -40 /out/build.log; exit 1; }
  cp bin-x86_64-efi/intel--aqc1xx.efidrv /out/IPXE.EFI
'
shasum -a 256 "$OUT/IPXE.EFI"
