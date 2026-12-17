"""Check the linked SM86 (or, with --sm120, SM120) instruction stream and its scoreboard controls."""
import argparse
from collections import deque
from pathlib import Path
import re
import subprocess
import tempfile


def output(*args):
    return subprocess.check_output(args, text=True)


def kernel_entries(obj):
    symbols = output("nm", "-ng", "--defined-only", obj)
    return [(int(pc, 16), name) for pc, name in
            re.findall(r"^([\da-fA-F]+) R (k_\w+)$", symbols, re.M)]


def successors(pc, text):
    """Control-flow successors of the instruction at pc: the target of every BRA
    form (BRA, BRA.INC, BRA.DEC, ...) and pc + 16, except that a BRA or EXIT under
    no guard or @PT never falls through and one under @!PT never runs. A BRA
    whose target is not a literal stops the audit."""
    match = re.fullmatch(r"(?:@(!?)(P[0-6]|PT)\s+)?([A-Z][A-Z0-9_.]*)(?:\s+(.*))?", text)
    family = match[3].split(".")[0] if match else None
    never = bool(match and match[2] == "PT" and match[1])
    always = bool(match and (not match[2] or match[2] == "PT" and not match[1]))
    if family == "BRA":
        target = re.fullmatch(r"0x[\da-f]+", match[4] or "")
        if not target:
            raise ValueError(f"{pc:#x}: {text}: unrecognised branch target")
        return ([] if never else [int(target[0], 16)]) + ([] if always else [pc + 16])
    return [] if family == "EXIT" and always else [pc + 16]


def check_scoreboards(instructions, raw, start, end):
    # A barrier is live if an XU producer can reach this instruction without
    # an intervening wait. Merge incoming paths, including loop backedges.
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
        for target in successors(pc, op):
            if start <= target < end and (target not in incoming or live & ~incoming[target]):
                incoming[target] = incoming.get(target, 0) | live
                pending.append(target)
    return sorted(collisions)


# SM120 decoupled instructions (memory, SHFL, MUFU, conversions, LDC, ...; Mesa NAK
# sm120_instr_latencies.rs) read their source registers when their pipe serves
# them, not at issue. NVIDIA's SM100 register tables (reg_war.csv) give "1 & sb"
# for every decoupled reader: a later write to such a register must first wait on
# the reader's read barrier, or on its write barrier, which retires after the read.
LATE_READER = re.compile(r"(?:STG|STS|ST|LDG|LDS|LDSM|LD|LDC|SHFL|ATOMG|ATOMS|ATOM|REDG|RED|REDUX|"
                         r"MUFU|F2F|F2I|I2F|FRND|POPC|FLO|BREV|MATCH)(?:\.|$)")
# The operand grammar nvdisasm -b SM120 (CUDA 12.8 to 13.5) prints for the forms these
# packs use. Anything else stops the audit, so a new form cannot be read as no
# destination or no source. A register may be negated (-R2), inverted (~R2) or
# absolute (|R2|, -|R2|), may carry .reuse and then a half or layout selector
# (R1.reuse.H0_H0, R8.reuse.COL). An address register is a pair (.64) or one
# register (.U32); see address_registers for one with neither.
GPR = r"(?:R\d+|RZ)(?:\.reuse)?(?:\.(?:H0_H0|H1_H1|ROW|COL))?"
UGPR = r"(?:UR\d+|URZ)"
TERM = r"(?:R\d+(?:\.64|\.U32)?|RZ|UR\d+|URZ|-?0x[\da-f]+)"
ADDRESS = rf"\[{TERM}(?:\+{TERM})*\]"
NUMBER = r"[+-]?(?:0x[\da-f]+|\d+(?:\.\d*)?(?:e[+-]?\d+)?|INF|QNAN|NAN)"
PREDICATE = re.compile(r"!?(?:P[0-6]|PT)")
OPERAND = re.compile(rf"!?(?:P[0-6]|PT)|-?\|(?:R\d+|RZ)\|(?:\.reuse)?|[-~]?(?:{GPR}|{UGPR})|{NUMBER}"
                     rf"|SR_\w+(?:\.[XYZ])?|SR\d+|SRZ|PR|SB[0-5]|B\d+"
                     rf"|c\[0x[\da-f]+\]{ADDRESS}|(?:desc\[{UGPR}\])?{ADDRESS}")
# Opcode families the decoder knows, by the opcode's first name: (predicate
# destinations before the register destination, whether there is a register
# destination, predicate destinations right after it). A compare writes its first
# two operands. SHFL PT, R3, ...; ATOMG PT, R85, [R76.64], R84; LOP3.LUT P0, R5,
# ...; LDG P0, R4, ... may write one before the register. IADD3 R5, P0, P1, ...
# (carry out), IMAD.WIDE.U32 R4, P0, ..., LEA R2, P0, ..., VOTE.ANY R2, P0, P1 (P0
# out, P1 in) and FMNMX.IS_A R3, P0, ... write them after it. Any other opcode
# stops the audit.
COMPARE, LEAD, REG, NONE = (2, False, 0), (1, True, 0), (0, True, 0), (0, False, 0)
FAMILIES = {
    "ISETP": COMPARE, "FSETP": COMPARE, "PLOP3": COMPARE,
    "LOP3": LEAD, "SHFL": LEAD, "ATOMG": LEAD, "ATOM": LEAD, "LDG": LEAD, "LD": LEAD,
    "IADD3": (0, True, 2), "IMAD": (0, True, 1), "LEA": (0, True, 1), "VOTE": (0, True, 1),
    "FMNMX": (0, True, 1),
    **dict.fromkeys(("STG", "ST", "STS", "REDG", "BAR", "BRA", "EXIT", "CCTL", "NOP", "MEMBAR",
                     "ERRBAR", "CGAERRBAR", "WARPSYNC", "BSSY", "BSYNC", "DEPBAR", "PREEXIT", "ACQBULK", "UMOV"), NONE),
    **dict.fromkeys(("MOV", "S2R", "CS2R", "P2R", "LDC", "LDS", "LDSM", "ATOMS", "MUFU", "F2I",
                     "I2FP", "F2FP", "I2IP", "SHF", "PRMT", "SEL", "FSEL", "FADD", "FMUL", "FFMA",
                     "HADD2", "HFMA2", "HMUL2", "HMMA", "IMMA", "IDP", "VIMNMX", "POPC",
                     "FLO", "BREV"), REG),
}
# Global and generic memory take a 64-bit address under .E: [R2.64], or [R2] in the
# forms that print no width (ATOMG.E.CAS.64.STRONG.GPU PT, R4, [R2], R4, R6 and the
# other non-desc ATOMG forms), both R2 and R3. [R2.U32+UR4] is one register.
GLOBAL = ("LDG", "LD", "STG", "ST", "ATOMG", "ATOM", "REDG")
MEMORY = GLOBAL + ("LDS", "STS", "LDSM", "ATOMS", "LDC")


def registers(text, width=1):
    found = []
    for match in re.finditer(r"(?<![U\w])R(\d+)(\.64)?", text):
        found += range(int(match[1]), int(match[1]) + (2 if match[2] else width))
    return found


def address_registers(operand, wide_address):
    """Registers an address operand reads. A bare register in a global address is a pair."""
    found = []
    for match in re.finditer(r"(?<![U\w])R(\d+)(\.64|\.U32)?", operand):
        pair = match[2] == ".64" or (match[2] is None and wide_address)
        found += range(int(match[1]), int(match[1]) + (2 if pair else 1))
    return found


def split_operands(text):
    parts, depth, current = [], 0, ""
    for char in text:
        depth += (char == "[") - (char == "]")
        if depth < 0:
            raise ValueError(f"unbalanced ']' in {text!r}")
        if char == "," and not depth:
            parts.append(current.strip())
            current = ""
        else:
            current += char
    if depth:
        raise ValueError(f"unclosed '[' in {text!r}")
    if parts or current.strip():
        parts.append(current.strip())
    return parts


def width(modifiers):
    """Registers per data operand: .64, .S64, .F64, .F32x2 are pairs, .128, .F32x4 quads."""
    bits = 32
    for modifier in modifiers:
        found = re.fullmatch(r"[USF]?(64|128)|(?:BF|F|U|S)(\d+)x(\d+)", modifier)
        if found:
            bits = max(bits, int(found[1]) if found[1] else int(found[2]) * int(found[3]))
    return bits // 32


def decode(text):
    """Return (opcode, register destinations, register sources, predicates written).

    Raises ValueError on any opcode or operand the grammar above does not cover,
    so a new form fails the audit instead of being read as no destination or no
    source."""
    match = re.fullmatch(r"(@!?(?:P[0-6]|PT)\s+)?([A-Z][A-Z0-9_.x]*)(?:\s+(.*))?", text)
    if not match:
        raise ValueError(f"unrecognised instruction {text!r}")
    op, operands = match[2], split_operands(match[3] or "")
    family, *modifiers = op.split(".")
    if family not in FAMILIES or any("INVALID" in m for m in modifiers) or "" in modifiers:
        raise ValueError(f"{op}: unsupported opcode")
    for operand in operands:
        if not OPERAND.fullmatch(operand):
            raise ValueError(f"{op}: unrecognised operand {operand!r}")
    if family == "BRA" and not (len(operands) == 1 and re.fullmatch(r"0x[\da-f]+", operands[0])):
        raise ValueError(f"{op}: unrecognised branch target {', '.join(operands)!r}")
    lead, has_dest, after = FAMILIES[family]
    first = 0
    while first < len(operands) and PREDICATE.fullmatch(operands[first]):
        first += 1
    if lead == 2:
        if first < 2:
            raise ValueError(f"{op}: expected two predicate destinations, got {operands[:2]}")
        first = 2
    elif first > lead:
        raise ValueError(f"{op}: unrecognised leading predicate operand {operands[0]!r}")
    written, rest = operands[:first], operands[first:]
    dests = []
    if has_dest:
        if not rest or not re.fullmatch(r"R\d+|RZ", rest[0]):
            raise ValueError(f"{op}: unrecognised destination {rest[0] if rest else 'none'!r}")
        dest, rest = rest[0], rest[1:]
        carry = 0
        while carry < min(len(rest), max(after, 1)) and PREDICATE.fullmatch(rest[carry]):
            carry += 1
        if carry > after:
            raise ValueError(f"{op}: unrecognised predicate {rest[after]!r} after the destination")
        written, rest = written + rest[:carry], rest[carry:]
        dests = [dest]
    if any(p.startswith("!") for p in written):
        raise ValueError(f"{op}: negated predicate destination in {written}")
    written = {p for p in written if p != "PT"}
    wide = width(modifiers)
    if family in GLOBAL:
        if "E" not in modifiers:
            raise ValueError(f"{op}: global access without .E (64-bit address)")
    elif family not in MEMORY + ("SHF",) and wide > 1:
        raise ValueError(f"{op}: unsupported width modifier")
    if family in MEMORY:
        # SM120 LDG.E...256 writes two 4-register destination groups (Rd_lo, Rd_hi) before the address.
        if family == "LDG" and "256" in modifiers:
            if not rest or not re.fullmatch(r"R\d+|RZ", rest[0]):
                raise ValueError(f"{op}: expected second destination register for .256 load, got {rest}")
            dests.append(rest[0])
            rest = rest[1:]
        # address (STG, STS, REDG, ATOM*: first after any destination), then data
        address = next((i for i, o in enumerate(rest) if o.endswith("]")), None)
        if address is None:
            raise ValueError(f"{op}: no address operand")
        if family in ("LDG", "LD", "LDS", "LDSM", "LDC"):
            data_count = 0
        elif "CAS" in modifiers:
            data_count = 2
        else:
            data_count = 1
        tail = rest[address + 1:]
        if family in ("LDG", "LD") and tail and PREDICATE.fullmatch(tail[-1]):
            tail = tail[:-1]
        if address != 0 or len(tail) != data_count:
            raise ValueError(f"{op}: expected an address and {data_count} data operands, got {rest}")
        sources = address_registers(rest[0], family in GLOBAL)
        sources += sum((registers(o, wide) for o in tail), [])
        if not dests:
            return op, [], sources, written
        dest_width = wide
        if family == "LDSM":
            dest_width = {"1": 1, "2": 2, "4": 4}.get(modifiers[-1])
            if not dest_width:
                raise ValueError(f"{op}: unrecognised LDSM count")
        if family == "LDG" and "256" in modifiers:
            return op, registers(dests[0], 4) + registers(dests[1], 4), sources, written
        return op, registers(dests[0], dest_width), sources, written
    dest, widths = 1, []
    if family == "CS2R":
        dest = 1 if "32" in modifiers else 2
    elif op.startswith(("HMMA.16816", "IMMA.16832")):
        dest = 2 if op.endswith(".F16") else 4
        widths = [4, 2, dest]
    elif op.startswith(("HMMA.1688", "IMMA.16816")):
        dest = 2 if op.endswith(".F16") else 4
        widths = [2, 1, dest]
    elif op.startswith("IMAD.WIDE"):
        dest, widths = 2, [1, 1, 2]
    elif family in ("HMMA", "IMMA"):
        raise ValueError(f"{op}: unsupported shape")
    sources = []
    for operand, w in zip(rest, widths + [1] * len(rest)):
        sources += registers(operand, w)
    return op, registers(dests[0], dest) if dests else [], sources, written


def decode_kernel(instructions, start, end):
    decoded = {}
    for pc in range(start, end, 16):
        try:
            decoded[pc] = decode(instructions[pc])
        except ValueError as error:
            raise ValueError(f"{pc:#x}: {instructions[pc]}: {error}") from None
    return decoded


def check_late_reads(instructions, raw, start, end):
    # Pending reads: (register, read barrier, write barrier, guard, reader pc).
    # Merge incoming paths, including loop backedges, as check_scoreboards does.
    # An entry still live when control returns to its own reader is a read the
    # previous iteration left pending, so reader == writer pc is checked too.
    decoded = decode_kernel(instructions, start, end)
    incoming = {start: frozenset()}
    pending = deque([start])
    races = set()
    while pending:
        pc = pending.popleft()
        text = instructions[pc]
        op, dests, sources, written = decoded[pc]
        high = int.from_bytes(raw[pc + 8:pc + 16], "little")
        write, read, wait = (high >> 46) & 7, (high >> 49) & 7, (high >> 52) & 63
        guard = re.match(r"@(!?)(P[0-6T])\s", text)
        guard = (guard[2], guard[1] == "!") if guard else None
        live = {e for e in incoming[pc]
                if not any(b < 6 and wait >> b & 1 for b in e[1:3])}
        for reg, _, _, reader_guard, reader in live:
            exclusive = reader_guard and guard and reader_guard[0] == guard[0] \
                and reader_guard[1] != guard[1]
            if reg in dests and not exclusive:
                races.add((reader, pc, reg))
        if LATE_READER.match(op):
            live |= {(reg, read, write, guard, pc) for reg in sources}
        # A predicate this instruction writes (compare outputs, carry out, ...) no
        # longer proves two guards exclusive. Its own guard was read at issue.
        if written:
            live = {(r, rd, wr, None if g and g[0] in written else g, o)
                    for r, rd, wr, g, o in live}
        for target in successors(pc, text):
            merged = incoming.get(target, frozenset()) | live
            if start <= target < end and (target not in incoming or merged != incoming[target]):
                incoming[target] = merged
                pending.append(target)
    return sorted(races)


# nvdisasm before CUDA 12.9 appends each instruction's control bits as
# annotations (S2R R0, SR_TID.X &wr=0x0 ?trans4; also &rd=, &req=,
# ?WAIT13_END_GROUP). The audit reads the controls from the raw bytes, so they
# are dropped here and every version yields the same instruction text.
ANNOTATIONS = re.compile(r"(?:\s+[&?]\S+)+$")


def parse_disassembly(assembly):
    return {int(pc, 16): ANNOTATIONS.sub("", op.strip()) for pc, op in
            re.findall(r"/\*([0-9a-f]+)\*/\s*([^;\n]+);", assembly)}


# An SM120 guard (@P, @!P) reads its predicate at issue and does not wait for a
# fixed-latency write of it: issued 11 or fewer cycles after the ISETP (12 or
# fewer for a guarded LDG), it runs under the old value. ptxas sm_120 keeps 13,
# and Mesa NAK's SM100 pred_raw.csv guard row gives 13 for every ALU and FMA
# writer (PORTING_SM120 3.9). Decoupled writers (LDG P6, SHFL, ATOMG ... P) set
# their predicate behind a scoreboard and are not checked here, nor are
# predicate source operands (SEL, FSEL, IADD3.X carry in), which 3.9 does not cover.
GUARD_CYCLES = 13


def guard_distances(instructions, raw, start, end):
    """Issue distance from each fixed-latency predicate write to each instruction
    guarded by that predicate, up to GUARD_CYCLES.

    Distance is the sum of the stall counts of the writer and of every instruction
    issued before the guarded one on that path: the minimum issue distance. A
    taken branch adds only its own stall, the yield bit nothing, so a real warp
    is never closer. Every path is walked (fallthrough, both sides of a guarded
    branch, loop back edges) until the predicate is rewritten by an unguarded
    instruction or the distance passes GUARD_CYCLES. Control that leaves the
    kernel stops the audit. Returns {(writer, predicate, reader): (cycles, path)}
    with the shortest path for each triple."""
    decoded = decode_kernel(instructions, start, end)

    def stall(pc):
        return int.from_bytes(raw[pc + 8:pc + 16], "little") >> 41 & 15

    def inside(pc):
        found = successors(pc, instructions[pc])
        for target in found:
            if not start <= target < end or target % 16:
                raise ValueError(f"{pc:#x}: {instructions[pc]}: control leaves the kernel at {target:#x}")
        return found

    sites = {}
    for writer in range(start, end, 16):
        op, _, _, written = decoded[writer]
        # A writer under @!PT never runs.
        if LATE_READER.match(op) or instructions[writer].startswith("@!PT "):
            continue
        for predicate in sorted(written):
            best, pending = {}, deque()

            def reach(target, cycles, previous):
                if cycles <= GUARD_CYCLES and (target not in best or cycles < best[target][0]):
                    best[target] = (cycles, previous)
                    pending.append(target)

            for target in inside(writer):
                reach(target, stall(writer), writer)
            while pending:
                pc = pending.popleft()
                text = instructions[pc]
                guarded = text.startswith("@") and not text.startswith("@PT ")
                if predicate in decoded[pc][3] and not guarded:
                    continue
                for target in inside(pc):
                    reach(target, best[pc][0] + stall(pc), pc)
            for pc, (cycles, _) in best.items():
                guard = re.match(r"@!?(P[0-6])\s", instructions[pc])
                if guard and guard[1] == predicate:
                    path = [pc, best[pc][1]]
                    while path[-1] != writer:
                        path.append(best[path[-1]][1])
                    sites[(writer, predicate, pc)] = (cycles, path[::-1])
    return sites


def short_guards(sites):
    """The guard_distances sites under GUARD_CYCLES, sorted by writer."""
    return sorted((site, found) for site, found in sites.items() if found[0] < GUARD_CYCLES)


def audit(obj, executable, sm120=False):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "rodata.bin"
        output("objcopy", "-O", "binary", "-j", ".rodata", obj, path)
        raw = path.read_bytes()
        assembly = output("nvdisasm", "-b", "SM120" if sm120 else "SM86", path)
        output("objcopy", "-O", "binary", "-j", ".rodata", executable, path)
        if path.read_bytes().count(raw) != 1:
            raise ValueError("linked image does not contain the complete kernel section")
    instructions = parse_disassembly(assembly)
    entries = kernel_entries(obj)
    if set(instructions) != set(range(0, len(raw), 16)) or not entries or entries[0][0]:
        raise ValueError("incomplete disassembly or kernel symbol table")
    for pc in instructions:
        high = int.from_bytes(raw[pc + 8:pc + 16], "little")
        stall = (high >> 41) & 15
        if (stall >= 12 or sm120 and stall == 0) and (high >> 45) & 1:
            raise ValueError(f"illegal stall/yield at {pc:#x}")
    ends = [pc for pc, _ in entries[1:]] + [len(raw)]
    late, early, guards = {}, {}, {}
    for (start, name), end in zip(entries, ends):
        collisions = check_scoreboards(instructions, raw, start, end)
        if collisions:
            raise ValueError(f"{name} has XU write-barrier reuses at {collisions}")
        races = check_late_reads(instructions, raw, start, end) if sm120 else []
        if races:
            late[name] = races
        sites = guard_distances(instructions, raw, start, end) if sm120 else {}
        guards.update(sites)
        short = short_guards(sites)
        if short:
            early[name] = short
    for name, races in late.items():
        print(f"{name}: {len(races)} writes of registers a decoupled read may still need "
              f"(reader pc, writer pc, register): {races}")
    for name, short in early.items():
        for (writer, predicate, reader), (cycles, path) in short:
            print(f"{name}: {reader:#x} {instructions[reader]} issues {cycles} cycles after "
                  f"{writer:#x} {instructions[writer]} writes {predicate}, path "
                  + " -> ".join(f"{pc:#x}" for pc in path))
    if late or early:
        raise ValueError(f"{len(late)} kernels, {sum(map(len, late.values()))} late register reads; "
                         f"{len(early)} kernels, {sum(map(len, early.values()))} guards under "
                         f"{GUARD_CYCLES} cycles after their predicate write")
    at_limit = sum(cycles == GUARD_CYCLES for cycles, _ in guards.values())
    closest = min((cycles for cycles, _ in guards.values()), default=None)
    print(f"{executable}: {len(entries)} kernels, {len(instructions)} "
          f"{'SM120' if sm120 else 'SM86'} slots, {len(raw)} bytes, zero illegal stall/yield "
          f"slots and zero XU write-barrier reuses"
          + (f", zero late register reads, zero guards under {GUARD_CYCLES} cycles after their "
             f"predicate write ({at_limit} at {GUARD_CYCLES}, minimum "
             f"{closest if closest is not None else f'over {GUARD_CYCLES}'})" if sm120 else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object", type=Path)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--sm120", action="store_true",
                        help="the pack was built with -DSASS_SM120")
    args = parser.parse_args()
    audit(args.object, args.executable, args.sm120)
