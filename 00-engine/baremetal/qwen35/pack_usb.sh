#!/usr/bin/env bash
set -euo pipefail
# Pack a real-hardware bootable UEFI GPT USB/SSD disk image:
#   - Protective MBR + Primary/Backup GPT
#   - Partition 1 (1..101 MiB): FAT32 EFI System Partition (/EFI/BOOT/BOOTX64.EFI + /GSP.DAT)
#   - Partition 2 (104 MiB..end): ASMLGGUF superblock (4 KiB) + GGUF + optional PLE GGUF,
#     then any further models (--add), each a GGUF + optional PLE GGUF
#
# Superblock (little-endian), read by drivers/nvidia_ga10x/ga10x_qwen35.inc:
#   0    "ASMLGGUF", then the first model: gguf_size, gguf_off, ple_size, ple_off (u64 each)
#   64   "ASMLMENU", u32 count                       (absent on single-model media made before)
#   128  count entries of 128 bytes: gguf_size, gguf_off, ple_size, ple_off, name[96] (NUL-terminated)
# Entry 0 repeats the first model, so a loader that knows only the first 40 bytes still boots it.
#
# Write directly to a physical USB flash drive or SSD:
#   sudo dd if=llm-asm-usb.img of=/dev/sdX bs=4M status=progress conv=fsync

usage() {
    echo "Usage: $0 <model.gguf> <out.img> [BOOTX64_QWEN35.EFI] [GSP.DAT] [ple.gguf]" >&2
    echo "          [--name <menu name>] [--add <model.gguf> <ple.gguf or ''> <menu name>]..." >&2
    exit 1
}

GGUF="${1:-}"
OUT_IMG="${2:-}"
[[ -n "$GGUF" && -n "$OUT_IMG" ]] || usage
shift 2
EFI_BIN="build/BOOTX64_QWEN35.EFI"
GSP_BIN="build/GSP.DAT"
PLE_GGUF=""
pos=0
while (( $# )) && [[ "$1" != --* ]]; do
    case "$pos" in
        0) [[ -n "$1" ]] && EFI_BIN="$1" ;;
        1) [[ -n "$1" ]] && GSP_BIN="$1" ;;
        2) PLE_GGUF="$1" ;;
        *) usage ;;
    esac
    pos=$((pos + 1))
    shift
done
MAX_MODELS=9                                   # the boot menu picks with keys 1-9
M_GGUF=("$GGUF"); M_PLE=("$PLE_GGUF"); M_NAME=("$(basename "$GGUF" .gguf)")
while (( $# )); do
    case "$1" in
        --name) [[ $# -ge 2 ]] || usage; M_NAME[0]="$2"; shift 2 ;;
        --add)  [[ $# -ge 4 ]] || usage
                [[ -f "$2" ]] || { echo "Missing GGUF: $2" >&2; exit 1; }
                [[ -z "$3" || -f "$3" ]] || { echo "Missing PLE GGUF: $3" >&2; exit 1; }
                M_GGUF+=("$2"); M_PLE+=("$3"); M_NAME+=("$4"); shift 4 ;;
        *) usage ;;
    esac
done
(( ${#M_GGUF[@]} <= MAX_MODELS )) || { echo "At most $MAX_MODELS models fit the boot menu" >&2; exit 1; }
if [[ ! -f "$GGUF" ]]; then
    echo "Missing GGUF: $GGUF" >&2
    exit 1
fi
if [[ ! -f "$EFI_BIN" ]]; then
    echo "Missing EFI binary: $EFI_BIN" >&2
    exit 1
fi
if [[ ! -f "$GSP_BIN" ]]; then
    echo "Missing GSP firmware: $GSP_BIN" >&2
    exit 1
fi
if [[ -n "$PLE_GGUF" && ! -f "$PLE_GGUF" ]]; then
    echo "Missing PLE GGUF: $PLE_GGUF" >&2
    exit 1
fi

TMPDIR_USB="$(mktemp -d "${TMPDIR:-/tmp}/qwen35usb.XXXXXX")"
trap 'rm -rf "$TMPDIR_USB"' EXIT

ESP_IMG="$TMPDIR_USB/esp.img"
ESP_SIZE_MIB=100
truncate -s "${ESP_SIZE_MIB}M" "$ESP_IMG"
mkfs.fat -F 32 -n QWEN35EFI "$ESP_IMG" >/dev/null
mmd -i "$ESP_IMG" ::/EFI ::/EFI/BOOT
mcopy -i "$ESP_IMG" "$EFI_BIN" ::/EFI/BOOT/BOOTX64.EFI
mcopy -i "$ESP_IMG" "$GSP_BIN" ::/GSP.DAT

SUPER_OFF=$((104 * 1024 * 1024))
# Lay the models out back to back, every file on a 4 KiB boundary.
MANIFEST="$TMPDIR_USB/manifest"                # one line per model: gguf_size gguf_off ple_size ple_off name
DATA_END=$((SUPER_OFF + 4096))
M_GOFF=(); M_POFF=()
for i in "${!M_GGUF[@]}"; do
    g_sz=$(stat -L -c%s "${M_GGUF[i]}")
    g_off=$(( ((DATA_END + 4095) / 4096) * 4096 ))
    DATA_END=$((g_off + g_sz))
    p_sz=0; p_off=0
    if [[ -n "${M_PLE[i]}" ]]; then
        p_sz=$(stat -L -c%s "${M_PLE[i]}")
        p_off=$(( ((DATA_END + 4095) / 4096) * 4096 ))
        DATA_END=$((p_off + p_sz))
    fi
    M_GOFF+=("$g_off"); M_POFF+=("$p_off")
    m_label=${M_NAME[i]//[$'\r\n']/ }
    printf '%s %s %s %s %s\n' "$g_sz" "$g_off" "$p_sz" "$p_off" "$m_label" >> "$MANIFEST"
done

# Align data end up to 1 MiB, then add 1 MiB tail for Backup GPT
DATA_END_ALIGNED=$(( ((DATA_END + 1048575) / 1048576) * 1048576 ))
TOTAL_BYTES=$((DATA_END_ALIGNED + 1048576))

rm -f "$OUT_IMG"
truncate -s "$TOTAL_BYTES" "$OUT_IMG"

# 1. Write FAT32 ESP at 1 MiB (LBA 2048)
dd if="$ESP_IMG" of="$OUT_IMG" bs=1M seek=1 conv=notrunc status=none

# 2. Write 4 KiB ASMLGGUF superblock at 104 MiB (LBA 212992)
python3 - "$OUT_IMG" "$SUPER_OFF" "$MANIFEST" "$TOTAL_BYTES" <<'PY'
import struct, sys, uuid, zlib

out_img = sys.argv[1]
super_off = int(sys.argv[2])
models = []
for line in open(sys.argv[3], encoding="utf-8"):
    g_sz, g_off, p_sz, p_off, name = line.rstrip("\n").split(" ", 4)
    models.append((int(g_sz), int(g_off), int(p_sz), int(p_off), name))
total_bytes = int(sys.argv[4])

LBA = 512
total_lbas = total_bytes // LBA
last_usable = total_lbas - 34
esp_start = 2048                               # 1 MiB
esp_end = esp_start + (100 * 1024 * 1024 // LBA) - 1
p2_start = super_off // LBA                    # 104 MiB (212992)
p2_end = last_usable

def guid_le(s):
    return uuid.UUID(s).bytes_le

# Protective MBR (LBA 0)
mbr = bytearray(512)
mbr_lbas = min(total_lbas - 1, 0xFFFFFFFF)
struct.pack_into("<B3sB3sII", mbr, 446, 0x00, b"\x00\x02\x00", 0xEE, b"\xFF\xFF\xFF", 1, mbr_lbas)
struct.pack_into("<H", mbr, 510, 0xAA55)

# Partition entries (128 * 128B = 16 KiB)
entries = bytearray(128 * 128)
def put_part(idx, type_guid, start, end, name):
    part_guid = uuid.uuid4().bytes_le
    name_u16 = name.encode("utf-16le")[:72].ljust(72, b"\x00")
    struct.pack_into("<16s16sQQQ72s", entries, idx * 128,
                     guid_le(type_guid), part_guid, start, end, 0, name_u16)

put_part(0, "C12A7328-F81F-11D2-BA4B-00A0C93EC93B", esp_start, esp_end, "LLM_ASM_ESP")
put_part(1, "0FC63DAF-8483-4772-8E79-3D69D8477DE4", p2_start, p2_end, "LLM_ASM_GGUF")
entries_crc = zlib.crc32(entries) & 0xFFFFFFFF
disk_guid = uuid.uuid4().bytes_le

def make_gpt_hdr(my_lba, alt_lba, part_lba):
    hdr = bytearray(92)
    struct.pack_into("<8sIIIIQQQQ16sQIII", hdr, 0,
                     b"EFI PART", 0x00010000, 92, 0, 0,
                     my_lba, alt_lba, 34, last_usable,
                     disk_guid, part_lba, 128, 128, entries_crc)
    crc = zlib.crc32(hdr) & 0xFFFFFFFF
    struct.pack_into("<I", hdr, 16, crc)
    return bytes(hdr).ljust(512, b"\x00")

pri_hdr = make_gpt_hdr(1, total_lbas - 1, 2)
bak_hdr = make_gpt_hdr(total_lbas - 1, 1, total_lbas - 33)

sb = bytearray(4096)
struct.pack_into("<8sQQQQ", sb, 0, b"ASMLGGUF", *models[0][:4])
struct.pack_into("<8sI", sb, 64, b"ASMLMENU", len(models))
for i, (g_sz, g_off, p_sz, p_off, name) in enumerate(models):
    # printable ASCII only: the loader's console font has nothing else
    label = "".join(c if " " <= c <= "~" else "?" for c in name)[:95].encode()
    struct.pack_into("<QQQQ96s", sb, 128 + i * 128, g_sz, g_off, p_sz, p_off, label)

with open(out_img, "r+b") as f:
    f.seek(0)
    f.write(mbr)
    f.write(pri_hdr)
    f.write(entries)
    f.seek(super_off)
    f.write(sb)
    f.seek((total_lbas - 33) * LBA)
    f.write(entries)
    f.write(bak_hdr)
PY

# 3. Stream each GGUF (and optional PLE GGUF) into place
for i in "${!M_GGUF[@]}"; do
    dd if="${M_GGUF[i]}" of="$OUT_IMG" bs=4096 seek=$((M_GOFF[i] / 4096)) conv=notrunc status=none
    if [[ -n "${M_PLE[i]}" ]]; then
        dd if="${M_PLE[i]}" of="$OUT_IMG" bs=4096 seek=$((M_POFF[i] / 4096)) conv=notrunc status=none
    fi
done

echo "Built UEFI GPT USB image $OUT_IMG ($((TOTAL_BYTES / 1024 / 1024)) MiB): ESP(1..101 MiB) + ${#M_GGUF[@]} model(s):"
awk '{n=$5; for(i=6;i<=NF;i++) n=n" "$i; printf "  %d. %s: GGUF=%d MiB @ %s, PLE=%d MiB @ %s\n", NR, n, $1/1048576, $2, $3/1048576, $4}' "$MANIFEST"
