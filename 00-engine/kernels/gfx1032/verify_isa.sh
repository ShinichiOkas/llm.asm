#!/usr/bin/env bash
# Check every hand-assembled RDNA kernel against llvm-mc: the code bytes that
# follow each kernel descriptor must equal llvm-mc's encoding of the .s source.
#
# One field is exempt: src2 (bits 18-26 of the second dword) of two-source VOP3
# opcodes (v_cmp*_e64 / v_cmpx*_e64, v_mul_f32_e64, v_readlane_b32). They have no
# third operand, so the hardware ignores it, and llvm-mc has changed what it writes
# there: LLVM 23 writes 0x80 (inline 0, what rdna2.inc emits), LLVM 18/21 write 0.
# Every other bit must match exactly, whatever the llvm-mc version.
set -euo pipefail
# Also used for gfx1100 and gfx1201 (see ../gfx1100/Makefile): KDIR = the directory with the .s references and the
# target's own .inc files, INC_DIR = where the .inc of kernels it shares with gfx1032 live, MACROS = the
# ISA macro file. The defaults check gfx1032 exactly as before. Tool names can be overridden (e.g. llvm-mc-18).
# SHARED_REFS = more kernels to check. One without a .s of its own in KDIR uses INC_DIR's .s: llvm-mc accepts the
# RDNA2 mnemonics for gfx1100.
cd "${KDIR:-$(dirname "$0")}"
MCPU=${MCPU:-gfx1032}
MACROS=${MACROS:-rdna2.inc}
INC_DIR=${INC_DIR:-}
NASM=${NASM:-nasm}
LLVM_MC=${LLVM_MC:-llvm-mc}
LLVM_OBJCOPY=${LLVM_OBJCOPY:-llvm-objcopy}
LLVM_OBJDUMP=${LLVM_OBJDUMP:-llvm-objdump}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
fail=0
# stdin: llvm-objdump -d of the reference; argv: nasm hex, llvm-mc hex.
# Exit 0 if they are equal once the src2 field of each VOPC e64 is cleared.
vopc_src2_masked_equal='
import re, sys
got, ref = bytearray.fromhex(sys.argv[1]), bytearray.fromhex(sys.argv[2])
if len(got) != len(ref):
    sys.exit(1)
for line in sys.stdin:
    m = re.match(r"\s*(v_cmpx?_\w+_e64|v_mul_f32_e64|v_readlane_b32)\b.*//\s*([0-9A-Fa-f]+):", line)
    if m:
        o = int(m.group(2), 16) + 4
        for b in (got, ref):
            w = int.from_bytes(b[o:o + 4], "little") & ~(0x1FF << 18)
            b[o:o + 4] = w.to_bytes(4, "little")
sys.exit(got != ref)
'
incs=(*_kernel.inc)
if [ -n "$INC_DIR" ]; then
    for s in *_kernel.s; do [ -f "${s%.s}.inc" ] || incs+=("$INC_DIR/${s%.s}.inc"); done
    for k in ${SHARED_REFS:-}; do [ -f "$k.s" ] || incs+=("$INC_DIR/$k.inc"); done
fi
for inc in "${incs[@]}"; do
    base=$(basename "${inc%.inc}")
    ref="$base.s"
    [ -f "$ref" ] || ref="$INC_DIR/$base.s"
    [ -f "$ref" ] || { echo "[SKIP] $inc (no $base.s)"; continue; }
    printf 'bits 64\n%%include "%s"\n%%include "%s"\n' "$MACROS" "$inc" > "$tmp/w.asm"
    "$NASM" -f bin -I. -o "$tmp/w.bin" "$tmp/w.asm"
    if [ "$MCPU" = gfx1201 ]; then
        awk -f ../gfx1201/reference.awk "$ref" > "$tmp/gfx1201.s"
        ref="$tmp/gfx1201.s"
    fi
    "$LLVM_MC" -triple amdgcn-amd-amdhsa -mcpu="$MCPU" -mattr=+wavefrontsize32 \
        -filetype=obj -o "$tmp/ref.o" "$ref"
    "$LLVM_OBJCOPY" -O binary --only-section=.text "$tmp/ref.o" "$tmp/ref.bin"
    od -An -v -tx1 "$tmp/ref.bin" | tr -d ' \n' > "$tmp/ref.hex"
    n=$(( $(wc -c < "$tmp/ref.hex") / 2 ))
    if [ "$MCPU" = gfx1201 ]; then
        "$LLVM_OBJCOPY" -O binary --only-section=.rodata "$tmp/ref.o" "$tmp/kd.bin"
        # Resolve kernel_code_entry_byte_offset for our fixed layout.
        printf '\x00\x01\x00\x00\x00\x00\x00\x00' | dd of="$tmp/kd.bin" bs=1 seek=16 conv=notrunc status=none
        cmp -n 64 "$tmp/kd.bin" "$tmp/w.bin" || { echo "[FAIL] $inc descriptor"; exit 1; }
        # 256 B up to entry, then the instructions and 64 s_code_end words.
        [ "$(wc -c < "$tmp/w.bin")" -eq $((n + 512)) ] || { echo "[FAIL] $inc length"; exit 1; }
    fi
    # Read just the code. A tail | head pipeline can hit SIGPIPE on large kernels.
    got=$(od -An -v -tx1 -j 256 -N "$n" "$tmp/w.bin" | tr -d ' \n')
    if [ "$got" = "$(cat "$tmp/ref.hex")" ]; then
        echo "[PASS] $inc: $n bytes match llvm-mc -mcpu=$MCPU"
    elif "$LLVM_OBJDUMP" -d --mcpu="$MCPU" "$tmp/ref.o" \
            | python3 -c "$vopc_src2_masked_equal" "$got" "$(cat "$tmp/ref.hex")"; then
        echo "[PASS] $inc: $n bytes match llvm-mc -mcpu=$MCPU (VOPC e64 src2 ignored)"
    else
        echo "[FAIL] $inc"; echo " nasm: $got"; echo " llvm: $(cat "$tmp/ref.hex")"; fail=1
    fi
done
exit $fail
