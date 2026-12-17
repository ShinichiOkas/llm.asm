#!/usr/bin/env bash
set -euo pipefail
GGUF="$1"
OUT_ISO="$2"
EFI_BIN="${3:-build/BOOTX64_QWEN35.EFI}"
GSP_BIN="${4:-build/GSP.DAT}"
PLE_GGUF="${5:-}"

if [[ ! -f "$GGUF" ]]; then
    echo "Missing GGUF: $GGUF" >&2
    exit 1
fi
if [[ -n "$PLE_GGUF" && ! -f "$PLE_GGUF" ]]; then
    echo "Missing PLE_GGUF: $PLE_GGUF" >&2
    exit 1
fi

TMPDIR_ISO="$(mktemp -d "${TMPDIR:-/tmp}/qwen35iso.XXXXXX")"
trap 'rm -rf "$TMPDIR_ISO"' EXIT

mkdir -p "$TMPDIR_ISO/optical"
truncate -s 100M "$TMPDIR_ISO/optical/esp.img"
mkfs.fat -F 32 -n QWEN35EFI "$TMPDIR_ISO/optical/esp.img" >/dev/null
mmd -i "$TMPDIR_ISO/optical/esp.img" ::/EFI ::/EFI/BOOT
mcopy -i "$TMPDIR_ISO/optical/esp.img" "$EFI_BIN" ::/EFI/BOOT/BOOTX64.EFI
mcopy -i "$TMPDIR_ISO/optical/esp.img" "$GSP_BIN" ::/GSP.DAT

xorriso -as mkisofs -quiet -V QWEN35BM -e esp.img -no-emul-boot -o "$OUT_ISO" "$TMPDIR_ISO/optical"

SUPER_OFF=$((104 * 1024 * 1024))
CUR_SZ=$(stat -c%s "$OUT_ISO")
if (( CUR_SZ > SUPER_OFF )); then
    echo "ISO base ($CUR_SZ) exceeds 104 MiB superblock offset!" >&2
    exit 1
fi

truncate -s "$SUPER_OFF" "$OUT_ISO"
GGUF_SZ=$(stat -L -c%s "$GGUF")
GGUF_OFF=$((SUPER_OFF + 4096))
PLE_SZ=0
PLE_OFF=0
if [[ -n "$PLE_GGUF" ]]; then
    PLE_SZ=$(stat -L -c%s "$PLE_GGUF")
    PLE_OFF=$(( ((GGUF_OFF + GGUF_SZ + 4095) / 4096) * 4096 ))
fi

python3 -c "
import struct, sys
sb = struct.pack('<8sQQQQ', b'ASMLGGUF', $GGUF_SZ, $GGUF_OFF, $PLE_SZ, $PLE_OFF)
sys.stdout.buffer.write(sb + b'\x00' * (4096 - len(sb)))
" >> "$OUT_ISO"

cat "$GGUF" >> "$OUT_ISO"
if [[ -n "$PLE_GGUF" ]]; then
    truncate -s "$PLE_OFF" "$OUT_ISO"
    cat "$PLE_GGUF" >> "$OUT_ISO"
fi

# Pad to 2048-byte CD-ROM sector boundary (+64 KiB safety tail for aligned ReadBlocks)
FINAL_SZ=$(stat -c%s "$OUT_ISO")
PAD_SZ=$(( ((FINAL_SZ + 65535) / 65536) * 65536 ))
truncate -s "$PAD_SZ" "$OUT_ISO"
ls -lh "$OUT_ISO"
