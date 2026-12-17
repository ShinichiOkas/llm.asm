#!/usr/bin/env bash
# ============================================================================
# scripts/run_os.sh — boot the bare-metal llm.asm OS with Qwen3-0.6B in QEMU.
#
# usage: scripts/run_os.sh [options]
#   -p PROMPT   answer one prompt and power off (batch mode)
#               without -p: interactive multi-turn chat on this terminal
#   -n N        max tokens per reply           (default 128)
#   -t N        guest CPUs                     (default: host CPU count)
#   -m SIZE     guest RAM                      (default 2G)
#   -M FILE     model .asmbin                  (default models/qwen3-0.6b-q8_0.asmbin)
#   -T          turn on Qwen3 thinking mode (think=1)
#   -h          this help
#
# Leave QEMU at any time with Ctrl-A then X.
# Run scripts/install_linux.sh first to fetch the model and build the kernel.
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

PROMPT= MAX_TOKENS=128 SMP=$(nproc) RAM=2G THINK=0
MODEL=models/qwen3-0.6b-q8_0.asmbin
KERNEL=build/asm-llm-os.elf

usage() { sed -n '/^# usage/,/^# Run/p' "$0" | sed 's/^# \{0,1\}//'; }
while getopts 'p:n:t:m:M:Th' opt; do
  case $opt in
    p) PROMPT=$OPTARG ;;
    n) MAX_TOKENS=$OPTARG ;;
    t) SMP=$OPTARG ;;
    m) RAM=$OPTARG ;;
    M) MODEL=$OPTARG ;;
    T) THINK=1 ;;
    h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done

[[ -f $MODEL ]] || { echo "no model at $MODEL: run scripts/install_linux.sh first" >&2; exit 1; }
command -v qemu-system-x86_64 >/dev/null || {
  echo "qemu-system-x86_64 not found: run scripts/install_linux.sh first" >&2; exit 1; }

# Rebuild the kernel only if a source changed (quiet when it is up to date).
isa=()
grep -qw avx2 /proc/cpuinfo || isa=(SSE2=1)
make -s "${isa[@]}" os >/dev/null

# KVM when this user may open /dev/kvm; otherwise software emulation (much slower).
if [[ -r /dev/kvm && -w /dev/kvm ]]; then
  accel=(-enable-kvm -cpu host)
else
  echo "warning: no access to /dev/kvm, falling back to TCG emulation (slow)." >&2
  echo "         sudo usermod -aG kvm \$USER, then log in again, to use KVM." >&2
  accel=(-accel tcg,thread=multi -cpu max)
fi

cmdline="max_tokens=$MAX_TOKENS think=$THINK"
if [[ -n $PROMPT ]]; then
  # The kernel's cmdline parser ends prompt="..." at the next double quote.
  cmdline+=" prompt=\"${PROMPT//\"/\'}\" shutdown=1"
else
  echo "interactive chat: type a message and press Enter. Quit QEMU with Ctrl-A then X."
fi

exec qemu-system-x86_64 "${accel[@]}" -m "$RAM" -smp "$SMP" \
  -kernel "$KERNEL" -initrd "$MODEL" -append "$cmdline" -nographic
