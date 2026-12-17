#!/usr/bin/env python3
"""Offline checks for the bare-metal AMD Polaris (gfx803) driver.

  isa   Disassemble the hand-encoded M2 kernel in polaris_data.inc with
        llvm-mc (-mcpu=gfx803) and compare each word with its comment.
  regs  Compare every register offset / field mask in polaris_regs.inc with
        the Linux amdgpu headers of a kernel source tree.

Usage:
  python3 tools/check_polaris.py isa  [--llvm-mc llvm-mc]
  python3 tools/check_polaris.py regs --linux /usr/src/linux
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
DRV = HERE / "baremetal" / "drivers" / "amd_polaris10"

# polaris_regs.inc name -> (header glob, Linux define). mm* names map 1:1.
FIELDS = {
    "GRBM_STATUS_GUI_ACTIVE": ("gca/gfx_8_0_sh_mask.h", "GRBM_STATUS__GUI_ACTIVE_MASK"),
    "GRBM_SOFT_RESET_RLC": ("gca/gfx_8_0_sh_mask.h", "GRBM_SOFT_RESET__SOFT_RESET_RLC_MASK"),
    "RLC_CNTL_ENABLE_F32": ("gca/gfx_8_0_sh_mask.h", "RLC_CNTL__RLC_ENABLE_F32_MASK"),
    "CP_MEC_CNTL_ME1_HALT": ("gca/gfx_8_0_sh_mask.h", "CP_MEC_CNTL__MEC_ME1_HALT_MASK"),
    "CP_MEC_CNTL_ME2_HALT": ("gca/gfx_8_0_sh_mask.h", "CP_MEC_CNTL__MEC_ME2_HALT_MASK"),
    "CP_PQ_WPTR_POLL_CNTL_EN": ("gca/gfx_8_0_sh_mask.h", "CP_PQ_WPTR_POLL_CNTL__EN_MASK"),
    "PQ_CONTROL_QUEUE_SIZE_MASK": ("gca/gfx_8_0_sh_mask.h", "CP_HQD_PQ_CONTROL__QUEUE_SIZE_MASK"),
    "PQ_CONTROL_RPTR_BLOCK_MASK": ("gca/gfx_8_0_sh_mask.h", "CP_HQD_PQ_CONTROL__RPTR_BLOCK_SIZE_MASK"),
    "PQ_CONTROL_RPTR_BLOCK_SHIFT": ("gca/gfx_8_0_sh_mask.h", "CP_HQD_PQ_CONTROL__RPTR_BLOCK_SIZE__SHIFT"),
    "PQ_CONTROL_UNORD_DISPATCH": ("gca/gfx_8_0_sh_mask.h", "CP_HQD_PQ_CONTROL__UNORD_DISPATCH_MASK"),
    "PQ_CONTROL_ROQ_PQ_IB_FLIP": ("gca/gfx_8_0_sh_mask.h", "CP_HQD_PQ_CONTROL__ROQ_PQ_IB_FLIP_MASK"),
    "PQ_CONTROL_PRIV_STATE": ("gca/gfx_8_0_sh_mask.h", "CP_HQD_PQ_CONTROL__PRIV_STATE_MASK"),
    "PQ_CONTROL_KMD_QUEUE": ("gca/gfx_8_0_sh_mask.h", "CP_HQD_PQ_CONTROL__KMD_QUEUE_MASK"),
    "EOP_CONTROL_EOP_SIZE_MASK": ("gca/gfx_8_0_sh_mask.h", "CP_HQD_EOP_CONTROL__EOP_SIZE_MASK"),
    "PERSISTENT_PRELOAD_SIZE_MASK": ("gca/gfx_8_0_sh_mask.h", "CP_HQD_PERSISTENT_STATE__PRELOAD_SIZE_MASK"),
    "PERSISTENT_PRELOAD_SIZE_SHIFT": ("gca/gfx_8_0_sh_mask.h", "CP_HQD_PERSISTENT_STATE__PRELOAD_SIZE__SHIFT"),
    "MQD_CONTROL_VMID_MASK": ("gca/gfx_8_0_sh_mask.h", "CP_MQD_CONTROL__VMID_MASK"),
    "ixCG_MULT_THERMAL_STATUS": ("smu/smu_7_1_3_d.h", "ixCG_MULT_THERMAL_STATUS"),
    "CTF_TEMP_MASK": ("smu/smu_7_1_3_sh_mask.h", "CG_MULT_THERMAL_STATUS__CTF_TEMP_MASK"),
    "CTF_TEMP_SHIFT": ("smu/smu_7_1_3_sh_mask.h", "CG_MULT_THERMAL_STATUS__CTF_TEMP__SHIFT"),
}
MM_HEADERS = ["gca/gfx_8_0_d.h", "gmc/gmc_8_1_d.h", "oss/oss_3_0_d.h",
              "bif/bif_5_0_d.h", "smu/smu_7_1_3_d.h"]
DEFINE = re.compile(r"^\s*#define\s+(\w+)\s+(0x[0-9a-fA-F]+|\d+)L?\b", re.M)


def load_defines(root, rel):
    path = root / "drivers/gpu/drm/amd/include/asic_reg" / rel
    return {m[1]: int(m[2], 0) for m in DEFINE.finditer(path.read_text(errors="replace"))}


def ours():
    out = {}
    for line in (DRV / "polaris_regs.inc").read_text().splitlines():
        m = re.match(r"%define\s+(\w+)\s+(0x[0-9a-fA-F]+|\d+)\b", line)
        if m:
            out[m[1]] = int(m[2], 0)
    return out


def cmd_regs(args):
    root = Path(args.linux)
    mine = ours()
    mm = {}
    for h in MM_HEADERS:
        mm.update(load_defines(root, h))
    cache, bad, checked = {}, 0, 0
    for name, value in sorted(mine.items()):
        if name.startswith("mm"):
            ref = mm.get(name)
            where = name
        elif name in FIELDS:
            hdr, where = FIELDS[name]
            if hdr not in cache:
                cache[hdr] = load_defines(root, hdr)
            ref = cache[hdr].get(where)
        else:
            continue
        checked += 1
        if ref is None:
            print(f"MISSING {name:34s} ({where})")
            bad += 1
        elif ref != value:
            print(f"DIFF    {name:34s} ours=0x{value:x} linux=0x{ref:x}")
            bad += 1
    print(f"{checked} values checked, {bad} problems")
    return 1 if bad else 0


def cmd_isa(args):
    tool = shutil.which(args.llvm_mc)
    if not tool:
        print(f"{args.llvm_mc} not found (apt install llvm)")
        return 2
    text = (DRV / "polaris_data.inc").read_text()
    body = text[text.index("pol_kernel:"):text.index("pol_kernel_end:")]
    rows = []
    for line in body.splitlines():
        m = re.match(r"\s*dd\s+([0-9a-fx, ]+?)\s*;\s*(.+)$", line)
        if m:
            words = [int(w, 0) for w in m[1].split(",")]
            rows.append((words, m[2].strip()))
    bad = 0
    for words, want in rows:
        blob = " ".join(f"0x{b:02x}" for w in words for b in w.to_bytes(4, "little"))
        res = subprocess.run([tool, "-arch=amdgcn", "-mcpu=gfx803", "-disassemble"],
                             input=blob, capture_output=True, text=True)
        got = " ".join(l.strip() for l in res.stdout.splitlines()
                       if l.strip() and not l.strip().startswith("."))
        norm = lambda s: re.sub(r"_e32\b", "", re.sub(r"\s+", " ", s.lower())).strip()
        ok = norm(got) == norm(want)
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {' '.join(f'{w:08x}' for w in words):18s} {got or res.stderr.strip()}")
        if not ok:
            print(f"    expected: {want}")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("isa")
    a.add_argument("--llvm-mc", default="llvm-mc")
    r = sub.add_parser("regs")
    r.add_argument("--linux", required=True, help="Linux kernel source tree")
    args = ap.parse_args()
    return cmd_isa(args) if args.cmd == "isa" else cmd_regs(args)


if __name__ == "__main__":
    sys.exit(main())
