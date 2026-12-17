#!/usr/bin/env python3
"""Check the GB202 bindata extractor against known trees.

  test_bmb_blobs.py OGKM_610 [OGKM_620] [OGKM_570]

610: every pinned array matches its size and sha256, and the GspRmBoot
descriptor decodes to the offsets BM-B writes into GspFwWprMeta.
620 (NvU64 arrays): same sizes and descriptor offsets, descriptor version 7
(96 bytes), FMC public key identical to 610's.
570 (unaligned NvU8 arrays): every pinned array matches.
"""
import hashlib
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).parent))
import bmb_blobs as B


def pinned(tree, fw):
    sources = {B.FMC: B.bindata(tree, B.FMC), B.BOOT: B.bindata(tree, B.BOOT)}
    for name, source, size, digest in B.PINS[fw]["files"]:
        if source == "elf":
            continue
        data = sources[source[0]][source[1]][0]
        assert len(data) == size, (fw, name, len(data), size)
        assert hashlib.sha256(data).hexdigest() == digest, (fw, name)
        print(f"{fw} {name:12} {size:7} B sha256 ok")
    return sources


def desc(data):
    # RM_RISCV_UCODE_DESC: version@0, appVersion@28, manifestOffset@32,
    # monitorDataOffset@40, monitorCodeOffset@48 (Clang oracle, 570/610/620).
    u = struct.unpack_from("<14I", data)
    return {"version": u[0], "appVersion": u[7], "manifestOffset": u[8],
            "monitorDataOffset": u[10], "monitorCodeOffset": u[12]}


def main(args):
    s610 = pinned(args[0], "610")
    d610 = desc(s610[B.BOOT]["UCODE_DESC_PROD"][0])
    assert d610 == {"version": 6, "appVersion": 0, "manifestOffset": 0,
                    "monitorDataOffset": 2560, "monitorCodeOffset": 61952}, d610
    print("610 desc", d610)
    if len(args) > 1:
        fmc = B.bindata(args[1], B.FMC)
        boot = B.bindata(args[1], B.BOOT)
        assert {v[1] for v in fmc.values()} | {v[1] for v in boot.values()} == {"NvU64"}
        assert len(fmc["UCODE_IMAGE"][0]) == 287304 and len(boot["UCODE_IMAGE_PROD"][0]) == 290816
        assert fmc["UCODE_PKEY"][0] == s610[B.FMC]["UCODE_PKEY"][0]
        raw = boot["UCODE_DESC_PROD"][0]
        d620 = desc(raw)
        assert len(raw) == 96 and d620 == dict(d610, version=7), d620
        print("620 NvU64 arrays, sizes, pkey and desc offsets ok", d620)
    if len(args) > 2:
        s570 = pinned(args[2], "570")
        print("570 desc", desc(s570[B.BOOT]["UCODE_DESC_PROD"][0]))
    print("PASS")


if __name__ == "__main__":
    if not 1 <= len(sys.argv) - 1 <= 3:
        sys.exit(__doc__)
    main(sys.argv[1:])
