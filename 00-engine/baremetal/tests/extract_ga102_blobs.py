#!/usr/bin/env python3
"""Extract MIT-licensed R610 GA102 BooterLoad + GspRmBoot PROD blobs to NASM .inc."""
import pathlib
import re
import struct
import sys
import zlib


def extract_arrays(path: pathlib.Path) -> dict[str, bytes]:
    txt = path.read_text()
    out = {}
    for m in re.finditer(r"(\w+)_data\[\]\s*=\s*\{([^}]+)\};", txt):
        name = m.group(1)
        bs = bytes(int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m.group(2)))
        try:
            raw = zlib.decompress(bs, -15)
        except Exception:
            raw = bs
        out[name] = raw
    return out


def emit_bytes(f, label: str, data: bytes, align: int = 4096) -> None:
    f.write(f"align {align}, db 0\n")
    f.write(f"{label}:\n")
    for i in range(0, len(data), 16):
        chunk = data[i : i + 16]
        f.write("    db " + ",".join(f"0x{b:02x}" for b in chunk) + "\n")


def main() -> None:
    nv = pathlib.Path(sys.argv[1])
    out_path = pathlib.Path(sys.argv[2])
    chip = sys.argv[3] if len(sys.argv) > 3 else "GA102"  # bindata chip suffix: GA102 (Ampere) or AD102 (Ada)

    bl = extract_arrays(nv / f"src/nvidia/generated/g_bindata_kgspGetBinArchiveBooterLoadUcode_{chip}.c")
    rb = extract_arrays(nv / f"src/nvidia/generated/g_bindata_kgspGetBinArchiveGspRmBoot_{chip}.c")

    bl_img = next(v for k, v in bl.items() if k.endswith("BINDATA_LABEL_IMAGE_PROD"))
    bl_hdr = next(v for k, v in bl.items() if k.endswith("BINDATA_LABEL_HEADER_PROD"))
    bl_sig = next(v for k, v in bl.items() if k.endswith("BINDATA_LABEL_SIG_PROD"))
    bl_loc = struct.unpack("<I", next(v for k, v in bl.items() if k.endswith("BINDATA_LABEL_PATCH_LOC")))[0]
    bl_meta = struct.unpack("<3I", next(v for k, v in bl.items() if k.endswith("BINDATA_LABEL_PATCH_META")))
    bl_nsig = struct.unpack("<I", next(v for k, v in bl.items() if k.endswith("BINDATA_LABEL_NUM_SIGS")))[0]
    hdr = struct.unpack("<9I", bl_hdr)
    # osCodeOff, osCodeSize, osDataOff, osDataSize, numApps, appCodeOff, appCodeSize, appDataOff, appDataSize
    assert hdr[4] == 1, f"unexpected numApps={hdr[4]}"
    assert len(bl_sig) % bl_nsig == 0

    rb_img = next(v for k, v in rb.items() if k.endswith("BINDATA_LABEL_UCODE_IMAGE_PROD"))
    rb_desc = struct.unpack("<15I", next(v for k, v in rb.items() if k.endswith("BINDATA_LABEL_UCODE_DESC_PROD"))[:60])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        f.write(f"; Auto-generated from NVIDIA MIT-licensed R610 {chip} bindata\n")
        f.write(f"BOOTER_LOAD_SIZE equ {len(bl_img)}\n")
        f.write(f"BOOTER_LOAD_CODE_OFF equ {hdr[5]}\n")
        f.write(f"BOOTER_LOAD_IMEM_SIZE equ {hdr[6]}\n")
        f.write(f"BOOTER_LOAD_DATA_OFF equ {hdr[2]}\n")
        f.write(f"BOOTER_LOAD_DMEM_SIZE equ {hdr[3]}\n")
        f.write(f"BOOTER_LOAD_PATCH_LOC equ {bl_loc}\n")
        f.write(f"BOOTER_LOAD_SIG_DMEM equ {bl_loc - hdr[2]}\n")
        f.write(f"BOOTER_LOAD_ENG_MASK equ {bl_meta[1]}\n")
        f.write(f"BOOTER_LOAD_UCODE_ID equ {bl_meta[2]}\n")
        f.write(f"BOOTER_LOAD_NUM_SIGS equ {bl_nsig}\n")
        f.write(f"BOOTER_LOAD_SIG_SIZE equ {len(bl_sig) // bl_nsig}\n")
        f.write(f"GSPRM_BOOT_SIZE equ {len(rb_img)}\n")
        f.write(f"GSPRM_BOOT_APP_VER equ {rb_desc[7]}\n")
        f.write(f"GSPRM_BOOT_MANIFEST_OFF equ {rb_desc[8]}\n")
        f.write(f"GSPRM_BOOT_DATA_OFF equ {rb_desc[10]}\n")
        f.write(f"GSPRM_BOOT_CODE_OFF equ {rb_desc[12]}\n\n")
        emit_bytes(f, "ga102_booter_load_img", bl_img, 4096)
        emit_bytes(f, "ga102_booter_load_sigs", bl_sig, 16)
        emit_bytes(f, "ga102_gsp_rm_boot_img", rb_img, 4096)
    print(f"Wrote {out_path} ({chip}): BooterLoad={len(bl_img)}B, Sigs={len(bl_sig)}B, GspRmBoot={len(rb_img)}B")


if __name__ == "__main__":
    main()
