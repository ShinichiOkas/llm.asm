"""Disassemble every instruction, then audit entries, branches and scoreboards."""
import argparse
from pathlib import Path
import re
import subprocess


def run(*args):
    result = subprocess.run(args, capture_output=True, text=True, check=True)
    if result.stderr.strip():
        raise ValueError(f"{args[0]}: {result.stderr.strip()}")
    return result.stdout


def disassemble(obj, nvdisasm):
    section = run("objdump", "-h", obj)
    if not re.search(r"\s\.sass\s+[^\n]+\s2\*\*8\s*$", section, re.M):
        raise ValueError("expected 256-byte ELF section alignment")
    binary = obj.with_suffix(".bin")
    run("objcopy", "-O", "binary", "-j", ".sass", obj, binary)
    raw = binary.read_bytes()
    assembly = run(nvdisasm, "-b", "SM86", binary)
    ops = {int(pc, 16): op.strip() for pc, op in
           re.findall(r"/\*([\da-fA-F]+)\*/\s*([^;\n]+);", assembly)}
    if set(ops) != set(range(0, len(raw), 16)):
        raise ValueError("nvdisasm failed to decode all 16-byte slots")
    entries = [(int(pc, 16), name) for pc, name in re.findall(
        r"^([\da-f]+) R (\w+)$", run("nm", "-ng", "--defined-only", obj), re.M)]
    expected = {f"{op}_{fmt}" for op in ("gemv", "gemm")
                for fmt in ("Q2_K", "Q3_K", "Q5_K", "IQ4_XS")} | {"gqa_decode", "gqa_prefill"}
    if {name for _, name in entries} != expected:
        raise ValueError(f"unexpected entries {entries}")
    return raw, ops, entries


def audit(raw, ops, start, end, name):
    if start % 256 or end % 256:
        raise ValueError(f"unaligned {name}")
    for pc in range(start, end, 16):
        op = ops[pc]
        control = int.from_bytes(raw[pc+8:pc+16], "little")
        stall, y = (control >> 41) & 15, (control >> 45) & 1
        wr, rd, wait = (control >> 46) & 7, (control >> 49) & 7, (control >> 52) & 63
        if stall >= 12 and y or 6 in (wr, rd):
            raise ValueError(f"{name}+{pc-start:#x}: illegal schedule on {op}")
        if re.search(r"\b(?:F2FP|I2FP|MUFU|SHFL|LDG)\.|\bS2R ", op) and wr != 0:
            raise ValueError(f"{pc:#x}: missing producer barrier on {op}")
        if "STG." in op and rd != 0:
            raise ValueError(f"{pc:#x}: missing store read barrier")
        if wr != 7 or rd != 7:
            # This lab's explicit immediate drains preclude intervening branches,
            # dependent reads, backedges or a second producer on the same slot.
            following = int.from_bytes(raw[pc+24:pc+32], "little")
            expected_wait = sum(1 << slot for slot in {wr, rd} if slot != 7)
            if pc+16 >= end or ops[pc+16] != "NOP" or (following >> 52) & 63 != expected_wait:
                raise ValueError(f"{pc:#x}: missing immediate drain after {op}")
        if wait and (op != "NOP" or wait != 1):
            raise ValueError(f"{pc:#x}: unexpected wait on {op}")
        if "BRA " in op:
            target = int(op.split()[-1], 16)
            if not start <= target < end or target % 16:
                raise ValueError(f"{pc:#x}: branch leaves {name}")
    body = "\n".join(ops[p] for p in range(start, end, 16))
    must = ("IDP.4A.S8.S8", "LOP3.LUT", "STG.E") if name.startswith("gemv") else (
        ("HMMA.16816.F32", "LOP3.LUT", "STG.E.64") if name.startswith("gemm") else
        ("SHFL.BFLY", "MUFU.EX2", "MUFU.RCP", "STG.E"))
    if any(op not in body for op in (*must, "EXIT")):
        raise ValueError(f"{name}: missing expected operation")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("object", type=Path)
    p.add_argument("--nvdisasm", default="nvdisasm")
    args = p.parse_args()
    raw, ops, entries = disassemble(args.object, args.nvdisasm)
    ends = [pc for pc, _ in entries[1:]] + [len(raw)]
    for (start, name), end in zip(entries, ends):
        audit(raw, ops, start, end, name)
        print(f"{name:14} {start:#07x} {(end-start)//16:5} slots")
    print(f"{len(entries)} aligned entries; {len(raw)//16} decoded slots; schedule checks passed")
    from check_tiles import run_tiles
    run_tiles(ops, entries)


if __name__ == "__main__":
    main()
