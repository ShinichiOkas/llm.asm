"""Check the linked Volta SM70 instruction stream, scoreboards, and SM70 latencies."""
import argparse
from collections import deque
from pathlib import Path
import glob
import os
import re
import shutil
import subprocess
import tempfile


def _find_nvdisasm():
    env = os.environ.get("NVDISASM")
    if env:
        return env
    found = shutil.which("nvdisasm")
    if found:
        return found
    for pat in ("/usr/local/cuda-12*/bin/nvdisasm", "/usr/local/cuda/bin/nvdisasm"):
        matches = sorted(glob.glob(pat), reverse=True)
        if matches:
            return matches[0]
    return "nvdisasm"


NVDISASM = _find_nvdisasm()


def output(*args):
    return subprocess.check_output(args, text=True)


def kernel_entries(obj):
    symbols = output("nm", "-ng", "--defined-only", obj)
    return [(int(pc, 16), name) for pc, name in
            re.findall(r"^([\da-fA-F]+) R (k_\w+)$", symbols, re.M)]


def is_exit_stub(instructions, start, end):
    """Return True if kernel at [start, end) is an EXIT-only stub (+ self-loop BRA / NOP pad)."""
    if instructions.get(start) != "EXIT":
        return False
    for pc in range(start + 16, end, 16):
        op = instructions[pc]
        if op == "NOP":
            continue
        m = re.fullmatch(r"BRA\s+(0x[\da-f]+)", op)
        if m and int(m.group(1), 16) == pc:
            continue
        return False
    return True


def check_scoreboards(instructions, raw, start, end):
    incoming = {start: 0}
    pending = deque([start])
    collisions = set()
    while pending:
        pc = pending.popleft()
        op = instructions[pc]
        high = int.from_bytes(raw[pc + 8:pc + 16], "little")
        write = (high >> 46) & 7
        wait = (high >> 52) & 63
        live = incoming[pc] & ~wait
        if write < 6:
            bit = 1 << write
            if live & bit:
                collisions.add((pc, write))
            if re.search(r"\b(?:F2I|I2FP?|F2FP?|MUFU)\.", op):
                live |= bit
        branch = re.search(r"\bBRA\s+(0x[\da-f]+)", op)
        successors = [int(branch[1], 16)] if branch else []
        if op.startswith("@") or (not branch and not op.startswith("EXIT")):
            successors.append(pc + 16)
        for target in successors:
            if start <= target < end and (target not in incoming or live & ~incoming[target]):
                incoming[target] = incoming.get(target, 0) | live
                pending.append(target)
    return sorted(collisions)


def check_hadd2_f32_latency(instructions, raw, start, end):
    """Volta SM70 HADD2.F32 has 8-cycle fixed latency (vs 6c on Ampere SM86)."""
    violations = []
    for pc in range(start, end, 16):
        op = instructions[pc]
        m = re.search(r"\bHADD2\.F32\s+(R\d+),", op)
        if not m:
            continue
        dst = m.group(1)
        high = int.from_bytes(raw[pc + 8:pc + 16], "little")
        cycles = (high >> 41) & 15
        cur = pc + 16
        while cur < end and cycles < 8:
            nop = instructions[cur]
            parts = nop.split(",", 1)
            src_str = parts[1] if len(parts) > 1 else ""
            if nop.startswith("STG") or nop.startswith("STS") or nop.startswith("@") and ("STG" in nop or "STS" in nop):
                src_str = nop
            if re.search(rf"\b{dst}\b", src_str):
                violations.append((hex(pc), op, hex(cur), nop, cycles))
                break
            if not nop.startswith("@") and re.search(rf"\b\w+\s+{dst},", nop):
                break
            if re.search(r"\b(?:BRA|EXIT)\b", nop):
                break
            chigh = int.from_bytes(raw[cur + 8:cur + 16], "little")
            cycles += (chigh >> 41) & 15
            cur += 16
    return violations


def check_iadd3_fadd_latency(instructions, raw, start, end):
    """Volta SM70 IADD3 -> FP32 has 5-cycle latency (stall=4 hits writeback bubble)."""
    violations = []
    for pc in range(start, end, 16):
        op = instructions[pc]
        m = re.search(r"\bIADD3\s+(R\d+),", op)
        if not m:
            continue
        dst = m.group(1)
        high = int.from_bytes(raw[pc + 8:pc + 16], "little")
        cycles = (high >> 41) & 15
        cur = pc + 16
        while cur < end and cycles < 5:
            nop = instructions[cur]
            parts = nop.split(",", 1)
            src_str = parts[1] if len(parts) > 1 else ""
            if re.search(r"\b(?:FADD|FMUL|FFMA|FSEL|FMNMX|FSETP)\b", nop) and re.search(rf"\b{dst}\b", src_str):
                violations.append((hex(pc), op, hex(cur), nop, cycles))
                break
            if not nop.startswith("@") and re.search(rf"\b\w+\s+{dst},", nop):
                break
            if re.search(r"\b(?:BRA|EXIT)\b", nop):
                break
            chigh = int.from_bytes(raw[cur + 8:cur + 16], "little")
            cycles += (chigh >> 41) & 15
            cur += 16
    return violations


def check_imad_wide_mem_latency(instructions, raw, start, end):
    """Volta SM70 IMAD.WIDE -> LDG/STG needs >= 4c before reading hi32 address reg."""
    violations = []
    for pc in range(start, end, 16):
        op = instructions[pc]
        m = re.search(r"\bIMAD\.WIDE\.[US]32\s+R(\d+),", op)
        if not m:
            continue
        rd = int(m.group(1))
        high = int.from_bytes(raw[pc + 8:pc + 16], "little")
        cycles = (high >> 41) & 15
        cur = pc + 16
        while cur < end and cycles < 4:
            nop = instructions[cur]
            if re.search(r"\b(?:LDG|STG)\.", nop) and re.search(rf"\[R{rd}\b", nop):
                violations.append((hex(pc), op, hex(cur), nop, cycles))
                break
            if re.search(r"\b(?:BRA|EXIT)\b", nop):
                break
            chigh = int.from_bytes(raw[cur + 8:cur + 16], "little")
            cycles += (chigh >> 41) & 15
            cur += 16
    return violations


def audit(obj, executable):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "rodata.bin"
        output("objcopy", "-O", "binary", "-j", ".rodata", obj, path)
        raw = path.read_bytes()
        assembly = output(NVDISASM, "-b", "SM70", path)
        output("objcopy", "-O", "binary", "-j", ".rodata", executable, path)
        if path.read_bytes().count(raw) != 1:
            raise ValueError("linked image does not contain the complete kernel section")
    instructions = {int(pc, 16): op.strip() for pc, op in
                    re.findall(r"/\*([0-9a-f]+)\*/\s*([^;\n]+);", assembly)}
    entries = kernel_entries(obj)
    if set(instructions) != set(range(0, len(raw), 16)) or not entries or entries[0][0]:
        missing = sorted(set(range(0, len(raw), 16)) - set(instructions))[:10]
        raise ValueError(f"incomplete SM70 disassembly ({len(instructions)}/{len(raw)//16}, first missing={list(map(hex, missing))})")
    for pc in instructions:
        op = instructions[pc]
        if "?" in op or "INVALID" in op.upper():
            raise ValueError(f"illegal SM70 opcode at {pc:#x}: {op}")
        high = int.from_bytes(raw[pc + 8:pc + 16], "little")
        if ((high >> 41) & 15) >= 12 and (high >> 45) & 1:
            raise ValueError(f"illegal stall/yield at {pc:#x}: {op}")

    by_pc = {}
    for pc, name in entries:
        by_pc.setdefault(pc, []).append(name)
    pcs = sorted(by_pc)
    ends = pcs[1:] + [len(raw)]

    real_kernels = []
    exit_stubs = []
    aliases = []
    real_slots = 0

    for start, end in zip(pcs, ends):
        names = by_pc[start]
        primary = names[0]
        for alias_name in names[1:]:
            aliases.append((start, alias_name, primary))
        if is_exit_stub(instructions, start, end):
            exit_stubs.append((start, primary))
        else:
            real_kernels.append((start, primary))
            real_slots += (end - start) // 16
        collisions = check_scoreboards(instructions, raw, start, end)
        if collisions:
            raise ValueError(f"{primary} has XU write-barrier reuses at {collisions}")
        hadd_viol = check_hadd2_f32_latency(instructions, raw, start, end)
        if hadd_viol:
            raise ValueError(f"{primary} has HADD2.F32 <8c latency hazard: {hadd_viol}")
        i2f_viol = check_iadd3_fadd_latency(instructions, raw, start, end)
        if i2f_viol:
            raise ValueError(f"{primary} has IADD3->FP32 <5c latency hazard: {i2f_viol}")
        iw_viol = check_imad_wide_mem_latency(instructions, raw, start, end)
        if iw_viol:
            raise ValueError(f"{primary} has IMAD.WIDE->LDG/STG <4c latency hazard: {iw_viol}")

    print(
        f"{executable}: {len(real_kernels)} real kernels ({real_slots} slots), "
        f"{len(exit_stubs)} EXIT-only stubs, {len(aliases)} symbol aliases "
        f"({len(entries)} exported k_* symbols, {len(instructions)} total SM70 slots, "
        f"{len(raw)} bytes), 0 illegal opcodes, 0 stall/yield errors, "
        f"0 XU barrier reuses, 0 HADD2.F32/IADD3/IMAD.WIDE latency hazards!"
    )
    if exit_stubs:
        print("  EXIT-only stubs: " + ", ".join(name for _, name in exit_stubs))
    if aliases:
        print("  Symbol aliases:  " + ", ".join(f"{alias} -> {target}" for _, alias, target in aliases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object", type=Path)
    parser.add_argument("executable", type=Path)
    args = parser.parse_args()
    audit(args.object, args.executable)
