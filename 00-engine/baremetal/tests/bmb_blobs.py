#!/usr/bin/env python3
"""BM-B firmware inputs: GB202 bindata extractor, sha256 pins and boot media files.

The blobs are NVIDIA's. They are read from the user's own downloads and written
under build/ only; this repository keeps sizes, hashes and this script.

  bmb_blobs.py list OGKM_TREE
      Print every GB202 FMC/GspRmBoot array: label, element type, compression,
      size and sha256. Parses the three bindata forms seen so far: 570
      (static NvU8 name_data[]), 610 (NV_DECLARE_ALIGNED(NvU8, 8)) and 620
      (NV_DECLARE_ALIGNED(NvU64, 8), padded to 8 bytes, true length in the
      "DATA SIZE (bytes)" header).
  bmb_blobs.py pins FW OUT.inc
      Write the NASM pin table for firmware set FW (610 or 570).
  bmb_blobs.py media FW OGKM_TREE GSP_ELF OUT_DIR [RUN_FILE]
      Extract, check every pin, and write OUT_DIR/BMB/*.BIN plus GSP.ELF.
      With RUN_FILE, also check the driver .run the GSP ELF came from.
"""
import hashlib
from pathlib import Path
import re
import shutil
import struct
import sys
import zlib

FMC = "GspRmFmcGfwProdSigned_GB202"
BOOT = "GspRmBoot_GB202"

# name on the media, source (bindata file, label) or "elf", bytes, sha256.
PINS = {
    "610": {
        "run": ("NVIDIA-Linux-x86_64-610.43.02.run", 461616501,
                "3034a054bb4cdf7752ff8dc272564cb105513804bff53538945901b16ca77463"),
        "files": [
            ("GSP.ELF", "elf", 84277400, "00da3fd9b41db8afd661c9dcec2a32a31d3c14b93e6d7112d4fb3f46876525ce"),
            ("FMC.BIN", (FMC, "UCODE_IMAGE"), 287304, "17a15ce8f0e697f83d6d59ee48dc7beb9f8574ad6206d6956564c33fe5584ce0"),
            ("FMCHASH.BIN", (FMC, "UCODE_HASH"), 48, "80f2ccdfef58a6f574eb919e89d3258bafb559c50b104f61b075e1c2d791ca0b"),
            ("FMCSIG.BIN", (FMC, "UCODE_SIG"), 96, "9d66bb3cc07227fe429d034bd1fea71fadaeef7d61dc87ec645a351fb740efd8"),
            ("FMCPKEY.BIN", (FMC, "UCODE_PKEY"), 97, "af870e5dde972840588bfb94a87f94b19ad6659dae6e1343dd0d22f16074ba39"),
            ("RMBOOT.BIN", (BOOT, "UCODE_IMAGE_PROD"), 290816, "146a49168cae2b385d8ae7a79fd11c503004c070550dbca651967bddee0ed0c2"),
            ("RMDESC.BIN", (BOOT, "UCODE_DESC_PROD"), 92, "6f4ecedadb0a7da00feb59a6d8bff7cc428cdfe32ba9b455c067a9393f4c0c91"),
        ],
    },
    # Fallback: OGKM 570.144 bindata and linux-firmware gsp-570.144.bin, unpacked
    # with zstd -d from gsp-570.144.bin.zst (sha256 1aa965fb408b9c4c...b59adfa505).
    "570": {
        "run": None,
        "files": [
            ("GSP.ELF", "elf", 63571696, "a8c3ebeed280323aedb51c061f321e73379cce7a9ae643a33dd03915df027f7f"),
            ("FMC.BIN", (FMC, "UCODE_IMAGE"), 199240, "e4d176500d82d824c1a915202aca89e093c27febf8be1cf1a0705b544c2d6ddb"),
            ("FMCHASH.BIN", (FMC, "UCODE_HASH"), 48, "cb7b4c0a097bc01082b76d8459cfd6f9f96692b12239b91b9ec663c187d29a20"),
            ("FMCSIG.BIN", (FMC, "UCODE_SIG"), 96, "55e10425a843b18887833a8ed79f870276ed75657a773373d762f26a3981292d"),
            ("FMCPKEY.BIN", (FMC, "UCODE_PKEY"), 97, "af870e5dde972840588bfb94a87f94b19ad6659dae6e1343dd0d22f16074ba39"),
            ("RMBOOT.BIN", (BOOT, "UCODE_IMAGE_PROD"), 200704, "8b8cf1a1067c6f9d0cd966ca9553f9a6894a71b69607171a4c2c98e62e5ead4b"),
            ("RMDESC.BIN", (BOOT, "UCODE_DESC_PROD"), 84, "fa55703e8315490bcd72632108c9af850f58fe0c1fd87fb302948a3c6c1d834c"),
        ],
    },
}

HEADER = re.compile(r'// FUNCTION: kgspGetBinArchive(\w+)\("(\w+)"\)')
ARRAY = re.compile(r"(?:NV_DECLARE_ALIGNED\((NvU8|NvU64), 8\)|(NvU8|NvU64)) (\w+)_data\[\]\s*=\s*\{([^}]*)\};")


def arrays(path):
    """Return {LABEL: (bytes, element type, compressed)} for one bindata file."""
    text = Path(path).read_text()
    heads = list(HEADER.finditer(text))
    out = {}
    for i, head in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        block = text[head.start():end]
        array = ARRAY.search(block)
        if array is None:
            continue
        kind = array[1] or array[2]
        size = int(re.search(r"DATA SIZE \(bytes\): (\d+)", block)[1])
        compressed = re.search(r"COMPRESSION: (\w+)", block)[1] == "YES"
        values = [int(v, 16) for v in re.findall(r"0x[0-9a-fA-F]+", array[4])]
        if kind == "NvU8":
            data = bytes(values)
        else:
            data = b"".join(struct.pack("<Q", v) for v in values)
        if compressed:
            data = zlib.decompress(data, -15)
        assert len(data) >= size, (path, head[2], len(data), size)
        label = head[2].removeprefix("BINDATA_LABEL_").upper()
        out[label] = (data[:size], kind, compressed)
    return out


def bindata(tree, archive):
    return arrays(Path(tree) / "src/nvidia/generated" / f"g_bindata_kgspGetBinArchive{archive}.c")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def check(name, data_or_path, size, expected):
    if isinstance(data_or_path, bytes):
        got_size, got = len(data_or_path), hashlib.sha256(data_or_path).hexdigest()
    else:
        got_size, got = Path(data_or_path).stat().st_size, sha256_file(data_or_path)
    if size is not None and got_size != size:
        sys.exit(f"{name}: {got_size} bytes, pinned {size}")
    if expected is not None and got != expected:
        sys.exit(f"{name}: sha256 {got}, pinned {expected}")
    return got_size, got


def cmd_list(tree):
    for archive in (FMC, BOOT):
        for label, (data, kind, compressed) in bindata(tree, archive).items():
            print(f"{archive:28} {label:18} {kind:5} comp={'YES' if compressed else 'NO':3} "
                  f"{len(data):8} B sha256={hashlib.sha256(data).hexdigest()}")
            if label.startswith("UCODE_DESC"):
                print("   desc u32:", struct.unpack(f"<{len(data) // 4}I", data))


def cmd_pins(fw, out):
    lines = [f"; Generated by tests/bmb_blobs.py pins {fw}. Media files and their sha256 pins.",
             f"%define BMB_PIN_COUNT {len(PINS[fw]['files'])}"]
    for i, (name, _, size, digest) in enumerate(PINS[fw]["files"]):
        if size is None or digest is None:
            sys.exit(f"firmware set {fw} has no pin for {name}")
        lines.append(f"pin_{i}: dq {size}")
        lines.append("    db " + ",".join(f"0x{b:02x}" for b in bytes.fromhex(digest)))
        lines.append(f"    dw __utf16__(`\\\\BMB\\\\{name}`),0")
        lines.append("    align 8, db 0")
    lines.append("pin_table: dq " + ",".join(f"pin_{i}-image" for i in range(len(PINS[fw]["files"]))))
    Path(out).write_text("\n".join(lines) + "\n")


def cmd_media(fw, tree, elf, out, run=None):
    pins = PINS[fw]
    if run is not None:
        name, size, digest = pins["run"]
        check(name, run, size, digest)
        print(f"{name} {size} bytes sha256 ok")
    sources = {FMC: bindata(tree, FMC), BOOT: bindata(tree, BOOT)}
    media = Path(out) / "BMB"
    media.mkdir(parents=True, exist_ok=True)
    for name, source, size, digest in pins["files"]:
        target = media / name
        if source == "elf":
            got_size, got = check(name, elf, size, digest)
            shutil.copyfile(elf, target)
        else:
            data = sources[source[0]][source[1]][0]
            got_size, got = check(name, data, size, digest)
            target.write_bytes(data)
        print(f"{name:12} {got_size:9} bytes sha256={got}")



def build_synth_gsp_elf():
    """Minimal valid 16 KiB ELF64 with .fwimage (8 KiB @ 0x40), .fwversion, .fwsignature_gb20x (4 KiB)."""
    buf = bytearray(16384)
    fwimage_off, fwimage_sz = 0x40, 8192
    fwver_off, fwver = 0x2040, b"610.43.02\x00"
    fwsig_off, fwsig_sz = 0x2080, 4096
    shstr_off = 0x3080
    shstr = b"\x00.fwimage\x00.fwversion\x00.fwsignature_gb20x\x00.shstrtab\x00"
    buf[fwimage_off:fwimage_off + fwimage_sz] = bytes((i * 13 + 7) & 0xff for i in range(fwimage_sz))
    buf[fwver_off:fwver_off + len(fwver)] = fwver
    buf[fwsig_off:fwsig_off + fwsig_sz] = bytes((i * 29 + 3) & 0xff for i in range(fwsig_sz))
    buf[shstr_off:shstr_off + len(shstr)] = shstr
    shoff = 16384 - 5 * 64
    # ELF64 header: magic, class=2, data=1, ver=1, shoff, shentsize=64, shnum=5, shstrndx=4
    buf[0:16] = b"\x7fELF\x02\x01\x01" + b"\x00" * 9
    struct.pack_into("<Q", buf, 40, shoff)
    struct.pack_into("<HHH", buf, 58, 64, 5, 4)
    def shdr(idx, name_off, off, sz):
        struct.pack_into("<IIQQQQIIQQ", buf, shoff + idx * 64, name_off, 1, 0, 0, off, sz, 0, 0, 1, 0)
    shdr(1, shstr.index(b".fwimage"), fwimage_off, fwimage_sz)
    shdr(2, shstr.index(b".fwversion"), fwver_off, len(fwver))
    shdr(3, shstr.index(b".fwsignature_gb20x"), fwsig_off, fwsig_sz)
    shdr(4, shstr.index(b".shstrtab"), shstr_off, len(shstr))
    return bytes(buf)


def cmd_synth(out_media, out_pins):
    """Generate deterministic zero-blob synthetic 610-format firmware files + pin table for BMB_SIM CI."""
    rmdesc = bytearray(92)
    struct.pack_into("<IIII", rmdesc, 28, 0, 0x100, 0x200, 0x400)
    blobs = [
        ("GSP.ELF", build_synth_gsp_elf()),
        ("FMC.BIN", bytes((i * 5 + 1) & 0xff for i in range(4096))),
        ("FMCHASH.BIN", bytes(range(48))),
        ("FMCSIG.BIN", bytes((i * 3) & 0xff for i in range(96))),
        ("FMCPKEY.BIN", bytes((i * 7) & 0xff for i in range(97))),
        ("RMBOOT.BIN", bytes((i * 11 + 5) & 0xff for i in range(4096))),
        ("RMDESC.BIN", bytes(rmdesc)),
    ]
    media = Path(out_media) / "BMB"
    media.mkdir(parents=True, exist_ok=True)
    lines = ["; Generated by tests/bmb_blobs.py synth (BMB_SIM synthetic blobs only).",
             f"%define BMB_PIN_COUNT {len(blobs)}"]
    for i, (name, data) in enumerate(blobs):
        (media / name).write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        lines.append(f"pin_{i}: dq {len(data)}")
        lines.append("    db " + ",".join(f"0x{b:02x}" for b in bytes.fromhex(digest)))
        lines.append(f"    dw __utf16__(`\\\\BMB\\\\{name}`),0")
        lines.append("    align 8, db 0")
    lines.append("pin_table: dq " + ",".join(f"pin_{i}-image" for i in range(len(blobs))))
    Path(out_pins).parent.mkdir(parents=True, exist_ok=True)
    Path(out_pins).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["list"] and len(args) == 2:
        cmd_list(args[1])
    elif args[:1] == ["pins"] and len(args) == 3:
        cmd_pins(args[1], args[2])
    elif args[:1] == ["media"] and len(args) in (5, 6):
        cmd_media(*args[1:])
    elif args[:1] == ["synth"] and len(args) == 3:
        cmd_synth(args[1], args[2])
    else:
        sys.exit(__doc__)
