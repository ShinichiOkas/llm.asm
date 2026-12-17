#!/usr/bin/env bash
# ============================================================================
# scripts/install_linux.sh — set up a Linux host (Debian/Ubuntu) to build
# llm.asm and run Qwen3-0.6B on the CPU and in the bare-metal OS.
#
#   1. apt packages: installs only the ones that are missing (sudo)
#   2. Qwen3-0.6B Q8_0 GGUF from Hugging Face (pinned revision, SHA-256 verified)
#   3. .asmbin export with this repo's scripts/export_gguf_qwen3.py
#   4. make inference os + the OpenAI-compatible HTTP server (SSE2=1 without AVX2)
#
# usage: scripts/install_linux.sh
# Every step is skipped when its result is already there, so reruns are cheap.
# Then: ./run_cpu.sh        (OpenAI-compatible server on this CPU)
#       scripts/run_os.sh   (in the bare-metal OS under QEMU)
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

REPO=Qwen/Qwen3-0.6B-GGUF
REV=23749fefcc72300e3a2ad315e1317431b06b590a
GGUF=models/Qwen3-0.6B-Q8_0.gguf
GGUF_SHA=9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031
ASMBIN=models/qwen3-0.6b-q8_0.asmbin

log() { printf '\033[1m[install]\033[0m %s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || {
  echo "this script is for x86-64 Linux (found $(uname -s) $(uname -m))" >&2; exit 1; }

# --- 1. packages -------------------------------------------------------------
need=()
have nasm               || need+=(nasm)
have ld && have objcopy || need+=(binutils)
have make               || need+=(make)
have curl               || need+=(curl)
have python3            || need+=(python3)
python3 -c 'import numpy' 2>/dev/null || need+=(python3-numpy)
have qemu-system-x86_64 || need+=(qemu-system-x86)
if ((${#need[@]})); then
  have apt-get || { echo "install these with your package manager: ${need[*]}" >&2; exit 1; }
  log "installing: ${need[*]} (sudo)"
  sudo apt-get update
  sudo apt-get install -y --no-install-recommends "${need[@]}"
else
  log "packages: all present"
fi

# --- 2. model download ---------------------------------------------------------
mkdir -p models
if [[ -f $GGUF ]] && echo "$GGUF_SHA  $GGUF" | sha256sum -c --status; then
  log "model: $GGUF already downloaded"
else
  log "model: downloading $REPO@${REV:0:8} (~610 MB)"
  curl -fL --retry 3 -C - -o "$GGUF.part" \
    "https://huggingface.co/$REPO/resolve/$REV/$(basename "$GGUF")"
  echo "$GGUF_SHA  $GGUF.part" | sha256sum -c --status || {
    echo "SHA-256 mismatch for $GGUF.part: delete it and rerun" >&2; exit 1; }
  mv -f "$GGUF.part" "$GGUF"
fi

# --- 3. .asmbin export -----------------------------------------------------------
if [[ -f $ASMBIN && $ASMBIN -nt $GGUF && $ASMBIN -nt scripts/export_gguf_qwen3.py ]]; then
  log "export: $ASMBIN is up to date"
else
  log "export: $GGUF -> $ASMBIN"
  python3 scripts/export_gguf_qwen3.py --gguf "$GGUF" --out "$ASMBIN.tmp"
  mv -f "$ASMBIN.tmp" "$ASMBIN"
fi

# --- 4. build ----------------------------------------------------------------
isa=()
if ! grep -qw avx2 /proc/cpuinfo; then
  log "build: no AVX2 on this CPU, using the SSE2 baseline build"
  isa=(SSE2=1)
fi
log "build: make inference os, HTTP server"
make -j"$(nproc)" "${isa[@]}" inference os
make -C 00-engine/runtime/http-server

log "done. Start Qwen3-0.6B with one of:"
echo "  ./run_cpu.sh         # OpenAI-compatible server on this CPU (http://127.0.0.1:8080/v1)"
echo "  scripts/run_os.sh    # in the bare-metal OS under QEMU (quit: Ctrl-A then X)"
