"""Inspect linked ELF headers and decode the exact SASS payload of each object."""
from collections import defaultdict, deque
import hashlib
from pathlib import Path
import re
import tempfile

from rig import HERE, ROOT, TARGETS, run

OBJECTS = {"07": "kernels_sm86.o", "q4k": "kernels_q4k_sm86.o",
           "08": "kernels.o", "09": "kernels_sm86.o"}


def elf(module):
    exe = TARGETS[module]
    headers = run(["readelf", "-lW", exe]).stdout
    dynamic = run(["readelf", "-dW", exe]).stdout
    symbols = run(["readelf", "--dyn-syms", "--wide", exe]).stdout
    stack = re.search(r"^\s*GNU_STACK\s+.*?\s+([RWE ]+)\s+0x[0-9a-f]+\s*$", headers, re.M)
    info = dict(bytes=exe.stat().st_size, sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                interp=bool(re.search(r"^\s*INTERP\b", headers, re.M)), needed=dynamic.count("(NEEDED)"),
                dynsymbols=len(re.findall(r"^\s*[1-9]\d*:", symbols, re.M)),
                stack=stack[1].strip() if stack else "absent")
    info["exec"] = "EXEC (Executable file)" in run(["readelf", "-h", exe]).stdout
    ok = info["exec"] and info["stack"] == "RW" and not (info["interp"] or info["needed"] or info["dynsymbols"])
    return ok, info


def hybrid_profiles():
    source = (ROOT / "08-qwen35-moe/host_graph.asm").read_text()
    device = (ROOT / "08-qwen35-moe/host_device.asm").read_text()
    legacy = device.split("\nlaunch:\n")[1].split("\nlaunch_ex:")[0]

    def profile(block):
        return tuple(int(re.search(r"mov dword \[k_" + field + r"\],(\w+)", block)[1], 0)
                     for field in ("regs", "shmem"))

    result = defaultdict(set)
    for base in re.findall(r"^\w+_types: TABLE (k_\w+)", source, re.M):
        for suffix in re.findall(r"%1 %\+ (_\w+)", source.split("%endmacro", 1)[0]):
            result[base + suffix].add(profile(legacy))
    for name in re.findall(r"^\s*(?:OP|VECTOR) (k_\w+),", source, re.M):
        result[name].add(profile(legacy))
    for name, regs, shared in re.findall(r"^\s*OP_EX (k_\w+),[^,\n]+,\d+,(\w+),(\w+)", source, re.M):
        result[name].add((int(regs, 0), int(shared, 0)))
    for block in source.split("%endmacro")[-1].split("call launch_ex")[:-1]:
        # Include both symbols selected before the common attention launch.
        setup = block[block.rfind("mov dword [k_block_x]"):]
        names = re.findall(r"\bmov edi,(k_\w+)", setup)
        if not names:
            names = re.findall(r"\bmov edi,(k_\w+)", block)
        for name in names:
            result[name].add(profile(setup))
    return result


def declarations(module):
    """Read register counts and shared-memory sizes from the host's launch sites."""
    if module == "08":
        return hybrid_profiles()
    result = defaultdict(set)
    q4 = module == "q4k"
    path = ROOT / ("07-gpu-sass/q4k/test_q4k_bench.asm" if q4 else "07-gpu-sass/gpu_model.asm")
    source = re.sub(r";[^\n]*", "", path.read_text())
    call = "gpu_launch_chain" if q4 else "alloc_qmd_slot"
    lines = source.splitlines()
    for i, line in enumerate(lines):
        symbol = re.search(r"\blea\s+(?:rsi|rdi|rax|rcx),\s*\[rel\s+(k_\w+)\]", line)
        if not symbol:
            continue
        # Follow the unconditional allocation branch for the selected symbol.
        # Skip the alternate selection when a conditional jump bypasses it.
        cursor = i + 1
        setup = []
        visited = set()
        while cursor < len(lines) and cursor not in visited:
            visited.add(cursor)
            line = lines[cursor].strip()
            if line == "ret" or re.match(r"call\b", line):
                if re.fullmatch(r"call\s+" + call, line):
                    result[symbol[1]].add((immediate("\n".join(setup), "r8d"),
                                           immediate("\n".join(setup), "r9d")))
                break
            jump = re.fullmatch(r"j\w+\s+(\.\w+)", line)
            if jump:
                dest = next((j for j in range(cursor + 1, len(lines))
                             if lines[j].strip() == jump[1] + ":"), None)
                if dest is None:
                    break
                cursor = dest
                continue
            if re.match(r"lea\s+(?:rdi|rsi),\s*\[rel k_", line):
                break
            setup.append(line)
            cursor += 1
    if not q4:
        offsets = {}
        batch = source.split(".batch_shapes:", 1)[1].split(".chunk_lp:", 1)[0]
        for load in re.finditer(r"(.*?)call\s+get_kernel_va\s+mov\s+\[rsp \+ (\d+)\], rax", batch, re.S):
            offsets[int(load[2])] = re.findall(r"lea\s+(?:rdi|rax),\s*\[rel (k_\w+)\]", load[1])
        for block in source.split(".pg8_64:")[-1].split("call    patch_qmd_kernel")[:-1]:
            offset = int(re.search(r"mov\s+rsi, \[rsp \+ (\d+)\]", block)[1])
            profile = ((immediate(block, "r10d") >> 8) & 255, immediate(block, "r8d") & 0x3ffff)
            for name in offsets[offset]:
                result[name].add(profile)
    return result


def immediate(block, reg):
    values = re.findall(rf"\bmov\s+{reg},\s*(0x[0-9a-fA-F]+|\d+)\b", block)
    if not values:
        raise ValueError(f"unresolved {reg} at QMD construction")
    return int(values[-1], 0)


def control(raw, pc):
    hi = int.from_bytes(raw[pc+8:pc+16], "little")
    return ((hi >> 41) & 15, (hi >> 45) & 1, (hi >> 46) & 7, (hi >> 49) & 7, (hi >> 52) & 63)


def hazards(inst, raw, start, end):
    # May-analysis across direct branches and loop backedges. Each bit is an
    # outstanding XU producer on the corresponding scoreboard barrier.
    queue = deque([start])
    incoming = {start: 0}
    collisions = set()
    while queue:
        pc = queue.popleft()
        op = inst[pc]
        _, _, wr, _, wait = control(raw, pc)
        live = incoming[pc] & ~wait
        if wr < 6:
            bit = 1 << wr
            if live & bit:
                collisions.add((hex(pc), wr))
            if re.search(r"\b(?:F2I|I2FP?|F2FP?|MUFU)\.", op):
                live |= bit
        branch = re.search(r"\bBRA\s+(0x[\da-f]+)", op)
        successors = [int(branch[1], 16)] if branch else []
        if op.startswith("@") or (not branch and not op.startswith("EXIT")):
            successors.append(pc + 16)
        for nxt in successors:
            if start <= nxt < end and (nxt not in incoming or live & ~incoming[nxt]):
                incoming[nxt] = incoming.get(nxt, 0) | live
                queue.append(nxt)
    return sorted(collisions)


def max_register(op):
    """Account for paired addresses, MMA operand bundles and vector loads/stores."""
    op = re.sub(r"^@!?P\d+\s+", "", op)
    matches = list(re.finditer(r"\bR(\d+)(\.64)?\b", op))
    regs = [int(m[1]) + bool(m[2]) for m in matches]
    if not regs:
        return -1
    fields = op.split(None, 1)
    operands = fields[1].split(",") if len(fields) > 1 else []
    widths = []
    mnemonic = fields[0]
    if mnemonic.startswith(("HMMA.", "IMMA.")):
        widths = [4, 4, 2, 4]
    elif mnemonic.startswith("LDSM."):
        widths = [int(mnemonic.split(".")[-1])]
    elif mnemonic.startswith("IMAD.WIDE"):
        widths = [2, 1, 1, 2]
    elif mnemonic.startswith(("LD", "ST")):
        width = 4 if ".128" in mnemonic else 2 if ".64" in mnemonic else 1
        widths = [1, width] if mnemonic.startswith("ST") else [width]
    for field, width in zip(operands, widths):
        m = re.fullmatch(r"\s*R(\d+)\s*", field)
        if m:
            regs.append(int(m[1]) + width - 1)
    return max(regs)


def transpose_tile(inst, start, end):
    """Evaluate the straight-line HMMA accumulator scatter for all 128 CTA lanes."""
    first = next(pc for pc in range(start, end, 16) if inst[pc] == "STS [R12], R64")
    begin = next(pc for pc in range(first, start-1, -16) if inst[pc].startswith("BAR.SYNC")) + 16
    finish = next(pc for pc in range(first, end, 16) if inst[pc].startswith("BAR.SYNC"))
    addresses = []
    for tid in range(128):
        reg = {"RZ": 0, "SR_TID.X": tid, "SR_LANEID": tid % 32}
        def value(operand):
            return int(operand, 0) if operand.startswith("0x") else reg[operand]
        for pc in range(begin, finish, 16):
            op, tail = inst[pc].split(None, 1)
            dst, *args = tail.split(", ")
            if op == "S2R":
                if not args[0].startswith("SR_CTAID."):
                    reg[dst] = value(args[0])
            elif op == "SHF.R.U32.HI" and args[0] == "RZ":
                reg[dst] = value(args[2]) >> value(args[1])
            elif op in ("IMAD.U32", "IMAD.SHL.U32"):
                reg[dst] = (value(args[0]) * value(args[1]) + value(args[2])) & 0xffffffff
            elif op == "LOP3.LUT" and args[2] == "RZ" and args[3] in ("0xc0", "0x3c"):
                a, b = map(value, args[:2])
                reg[dst] = a & b if args[3] == "0xc0" else a ^ b
            elif op == "STS":
                addr = re.fullmatch(r"\[(R\d+)(?:\+(0x[0-9a-f]+))?\]", dst)
                if not addr:
                    raise ValueError(f"unsupported transpose address at {pc:#x}")
                addresses.append(reg[addr[1]] + int(addr[2] or "0", 0))
            else:
                raise ValueError(f"unsupported HMMA transpose instruction at {pc:#x}: {inst[pc]}")
    return dict(stores=len(addresses), unique=len(set(addresses)), start=min(addresses),
                end=max(addresses)+4, aligned=all(a % 4 == 0 for a in addresses))


def sass(module):
    obj = TARGETS[module].parent / OBJECTS[module]
    nm = run(["nm", "-ng", "--defined-only", obj]).stdout
    entries = [(int(pc, 16), sym) for pc, sym in
               re.findall(r"^([\da-fA-F]+) R (k_\w+)$", nm, re.M)]
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        binary = Path(folder) / "kernels.bin"
        run(["objcopy", "-O", "binary", "-j", ".rodata", obj, binary])
        raw = binary.read_bytes()
        decoded_run = run(["nvdisasm", "-b", "SM86", binary])
        if decoded_run.stderr.strip():
            raise ValueError(f"nvdisasm diagnostic: {decoded_run.stderr[:300]}")
        decoded = decoded_run.stdout
        # Check the bytes that shipped, including stripped executables.
        run(["objcopy", "-O", "binary", "-j", ".rodata", TARGETS[module], binary])
        rodata = binary.read_bytes()
        if rodata.count(raw) != 1:
            raise ValueError("expected one complete copy of the audited object in linked .rodata")
        sections = run(["readelf", "-SW", TARGETS[module]]).stdout
        base = int(re.search(r"\.rodata\s+PROGBITS\s+([0-9a-fA-F]+)", sections)[1], 16)
        linked_base = base + rodata.index(raw)
    inst = {int(pc, 16): op.strip() for pc, op in
            re.findall(r"/\*([0-9a-f]+)\*/\s*([^;\n]+);", decoded)}
    if not entries or entries[0][0] != 0 or set(inst) != set(range(0, len(raw), 16)):
        raise ValueError("disassembly or symbol coverage incomplete")
    decl = declarations(module)
    limits = []
    issues = []
    for i, (start, name) in enumerate(entries):
        end = entries[i+1][0] if i+1 < len(entries) else len(raw)
        high = -1
        static_extent = indexed = 0
        for pc in range(start, end, 16):
            stall, yld, wr, rd, wait = control(raw, pc)
            if stall >= 12 and yld:
                issues.append([name, hex(pc), "reserved stall/yield"])
            if 6 in (wr, rd):
                issues.append([name, hex(pc), "reserved barrier field"])
            op = inst[pc]
            high = max(high, max_register(op))
            smem = re.search(r"\b(LDSM|LDS|STS)(\.[\w.]+)?\s+[^\[]*\[([^\]]+)\]", op)
            if smem:
                address = smem[3]
                indexed += bool(re.search(r"\bR\d+", address))
                disp = re.search(r"0x([0-9a-f]+)", address)
                size = 16 if "128" in (smem[2] or "") or smem[1] == "LDSM" else (
                    8 if ".64" in op.split()[0] else 2 if ".U16" in op else 4)
                static_extent = max(static_extent, (int(disp[1], 16) if disp else 0) + size)
        if start % 256 or (linked_base + start) % 256:
            issues.append([name, hex(start), "unaligned entry"])
        for pc, bar in hazards(inst, raw, start, end):
            issues.append([name, pc, f"possible XU barrier {bar} reuse"])
        profiles = sorted(decl[name])
        for reg, shared in profiles:
            if reg <= high or shared < static_extent:
                issues.append([name, "QMD capacity", high, static_extent, reg, shared])
        resource = dict(name=name, reg_high=high, shared_immediate_end=static_extent,
                        indexed_accesses=indexed, qmd=profiles)
        if module == "08" and name in ("k_gemm_q8_0_hmma_sm86", "k_gemm_f32_hmma_sm86",
                                       "k_moe_grouped_q4k_hmma", "k_moe_grouped_q5k_hmma"):
            tile = transpose_tile(inst, start, end)
            resource["transpose"] = tile
            if (not tile["aligned"] or tile["stores"] != 4096 or tile["unique"] != 4096
                    or tile["start"] != 0 or tile["end"] != 16384
                    or not profiles or any(s < tile["end"] for _, s in profiles)):
                issues.append([name, "shared transpose", tile])
        limits.append(resource)
    groups = {}
    if module == "08":
        names = dict((name, pc) for pc, name in entries)
        decode = names["k_embed_q8_fast"]
        prefill = names["k_gemm_q8_0_hmma_sm86"]
        for label, begin, end in (("kernels.asm", 0, decode), ("kernels_decode.asm", decode, prefill),
                                   ("kernels_prefill.asm", prefill, len(raw))):
            group_names = {name for pc, name in entries if begin <= pc < end}
            groups[label] = dict(start=hex(begin), bytes=end-begin, kernels=len(group_names),
                                 xu_reuses=sum(i[0] in group_names and "XU" in str(i[2]) for i in issues))
    return not issues, dict(source_groups=groups, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
        instructions=len(inst), kernels=len(entries), linked_base=hex(linked_base),
        issues=issues, resources=limits)


def audits():
    for module in TARGETS:
        yield "elf/" + module, elf, (module,)
        yield "sass/" + module, sass, (module,)


if __name__ == "__main__":
    import json
    import sys
    failed = False
    for name, fn, args in audits():
        ok, evidence = fn(*args)
        print(json.dumps({"case": name, "ok": ok, "evidence": evidence}))
        failed |= not ok
    sys.exit(int(failed))
