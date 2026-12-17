"""Check an SM120 build of a kernel pack for fixed-latency reads issued too early.

Fixed-latency results and predicates must not be read too early (PORTING_SM120.md 3.2
and 3.9): ALU and FMA results by register, predicates as guards and as operands.
audit_sass.py --sm120 covers 3.1, 3.8 and guards (3.9) too, but stops on the UMOV of
packs that set L2 policies; this check skips UMOV, which writes only a uniform register.

usage: check_sm120.py SM120.o
"""
import argparse
from pathlib import Path
import re
import sys
import tempfile

from audit_sass import GUARD_CYCLES, decode, kernel_entries, output, parse_disassembly, split_operands

ISSUE = 16                  # bytes per instruction
TENSOR_CYCLES = 7           # coupled result -> HMMA/IMMA operand
MIXED_CYCLES = 5            # any pair that touches the ALU pipe or a decoupled reader
FMA_CYCLES = 4              # FMA pipe -> FMA pipe
# Producer and consumer run under predicates that are never both true (P2: tid < 64,
# P3: 128 <= tid < 192, or tid >= 128 in the split-K, sigmoid and multi-segment tiles),
# which the disassembly alone does not show.
EXCLUSIVE_P2_P3 = {"k_gemm_imma_q8_0", "k_gemm_imma_64x128_q8_0", "k_gemm_imma_16x16_sk4_q8_0",
                   "k_gemm_imma_64x128_sk_q8_0", "k_gemm_imma_64x128_sig_q8_0",
                   "k_gemm_imma_64x128_multi_q8_0"}
FMA = re.compile(r"(FFMA|FMUL|FADD|IMAD|HFMA2|HADD2|HMUL2)\b")
TENSOR = re.compile(r"(HMMA|IMMA)\b")
ALU = re.compile(r"(IADD3|LOP3|SHF|ISETP|FSETP|PSETP|PLOP3|FMNMX|VIMNMX|IMNMX|F2FP|LEA|SEL|FSEL|"
                 r"PRMT|MOV|VOTE|BMSK|SGXT|IDP|IABS|I2FP|LEPC)\b")
SETS_PREDICATE = re.compile(r"(ISETP|FSETP|PSETP|PLOP3|VOTE)\b")


class Pack:
    def __init__(self, obj, arch):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rodata.bin"
            output("objcopy", "-O", "binary", "-j", ".rodata", obj, path)
            self.raw = path.read_bytes()
            text = output("nvdisasm", "-b", arch, path)
        self.ins = {pc: re.sub(r"\s+", " ", op) for pc, op in parse_disassembly(text).items()}
        entries = kernel_entries(obj)
        if set(self.ins) != set(range(0, len(self.raw), ISSUE)) or not entries or entries[0][0]:
            raise ValueError(f"{obj}: incomplete disassembly or kernel symbol table")
        ends = [pc for pc, _ in entries[1:]] + [len(self.raw)]
        self.kernels = {name: (start, end) for (start, name), end in zip(entries, ends)}

    def control(self, pc):
        """(stall, no-yield, write barrier, read barrier, wait mask)"""
        high = int.from_bytes(self.raw[pc + 8:pc + 16], "little")
        return ((high >> 41) & 15, (high >> 45) & 1, (high >> 46) & 7,
                (high >> 49) & 7, (high >> 52) & 63)


def split_guard(text):
    match = re.match(r"@(!?)(U?P[0-9T]) (.*)$", text)
    return (match[2], bool(match[1]), match[3]) if match else (None, False, text)


def pipe(body):
    if TENSOR.match(body):
        return "TENSOR"
    if FMA.match(body):
        return "FMA"
    if ALU.match(body):
        return "ALU"
    return "OTHER"                  # decoupled, control flow


def registers_of(body):
    """(register destinations, register sources) of an instruction without its guard."""
    if body.startswith("UMOV "):
        return [], []               # writes a uniform register, which nothing here tracks
    _, dests, sources, _ = decode(body)
    return dests, sources


def predicates(body):
    """(written, read as operands)"""
    if not SETS_PREDICATE.match(body):
        return set(), set(re.findall(r"\bP[0-6]\b", body))
    ops = split_operands(body.split(" ", 1)[1])
    first = 1 if re.match(r"R", ops[0]) else 0
    width = 1 if body.startswith("VOTE") else 2
    written, read = " ".join(ops[first:first + width]), " ".join(ops[first + width:])
    return set(re.findall(r"\bP[0-6]\b", written)), set(re.findall(r"\bP[0-6]\b", read))


def required(producer, consumer):
    if consumer == "TENSOR":
        return TENSOR_CYCLES
    # FMA -> decoupled reader: ptxas sm_120 schedules it at 4 (FMUL -> MUFU), and so does
    # the dense pack (FADD -> STG). Only an IMAD.WIDE address needs 5, see follow().
    return FMA_CYCLES if producer == "FMA" and consumer != "ALU" else MIXED_CYCLES


def check_latency(pack):
    problems = []
    for name, (start, end) in pack.kernels.items():
        decoded = {}
        for pc in range(start, end, ISSUE):
            guard, negated, body = split_guard(pack.ins[pc])
            try:
                dests, sources = registers_of(body)
            except ValueError as error:
                raise ValueError(f"{name} {pc:#x}: {pack.ins[pc]}: {error}") from None
            decoded[pc] = (guard, negated, body, pipe(body), set(dests), set(sources),
                           *predicates(body))
        for pc in range(start, end, ISSUE):
            guard, negated, body, kind, dests, _, preds, _ = decoded[pc]
            if kind not in ("FMA", "ALU"):
                continue                        # scoreboard- or tensor-tracked result
            problems += follow(pack, name, decoded, pc, kind, dests, preds, (guard, negated))
    return problems


def follow(pack, name, decoded, origin, kind, dests, preds, origin_guard):
    """Walk every path out of a producer for up to GUARD_CYCLES issue cycles."""
    found, best = {}, {}
    work = [(target, pack.control(origin)[0], frozenset(dests), frozenset(preds), 0)
            for target in successors(decoded, origin)]
    while work:
        pc, cycles, regs, live, waits = work.pop()
        if pc not in decoded or cycles >= GUARD_CYCLES or not (regs or live):
            continue
        key = (pc, regs, live, waits)
        if best.get(key, GUARD_CYCLES + 1) <= cycles:
            continue
        best[key] = cycles
        guard, negated, body, consumer, out, sources, set_preds, read_preds = decoded[pc]
        _, _, wr, rd, wait = pack.control(pc)
        # Waiting on a barrier that was set after the producer costs far more than
        # MIXED_CYCLES, so register reads behind it are safe. Guards get no such credit.
        if wait & waits:
            regs = frozenset()
        exclusive = guard and origin_guard[0] == guard and origin_guard[1] != negated \
            or name in EXCLUSIVE_P2_P3 and {guard, origin_guard[0]} == {"P2", "P3"}
        need = required(kind, consumer)
        if consumer == "OTHER" and decoded[origin][2].startswith("IMAD.WIDE"):
            need = MIXED_CYCLES
        if regs & sources and cycles < need and not exclusive:
            found[pc, "register"] = min(cycles, found.get((pc, "register"), (99,))[0]), need, \
                f"R{min(regs & sources)}"
        if guard in live and cycles < GUARD_CYCLES:
            found[pc, "guard"] = min(cycles, found.get((pc, "guard"), (99,))[0]), \
                GUARD_CYCLES, guard
        if live & read_preds and cycles < MIXED_CYCLES:
            found[pc, "predicate"] = cycles, MIXED_CYCLES, min(live & read_preds)
        if guard is None:
            regs, live = regs - out, live - set_preds
        for barrier in (wr, rd):
            if barrier < 6:
                waits |= 1 << barrier
        for target in successors(decoded, pc):
            work.append((target, cycles + pack.control(pc)[0], regs, live, waits))
    return [f"{name} {origin:#x} -> {pc:#x}: {what} {reg}: {cycles} cycles, needs {need}: "
            f"{pack.ins[origin]} -> {pack.ins[pc]}"
            for (pc, what), (cycles, need, reg) in sorted(found.items())]


def successors(decoded, pc):
    guard, _, body = decoded[pc][:3]
    branch = re.match(r"BRA (0x[\da-f]+)", body)
    out = [int(branch[1], 16)] if branch else []
    if guard or (not branch and not body.startswith("EXIT")):
        out.append(pc + ISSUE)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sm120", type=Path, help="kernel object built with -DSASS_SM120")
    pack = Pack(parser.parse_args().sm120, "SM120")
    problems = check_latency(pack)
    for line in problems:
        print(line)
    print(f"latency: {len(pack.kernels)} kernels, {len(pack.ins)} slots, {len(problems)} problem(s)")
    sys.exit(bool(problems))


if __name__ == "__main__":
    main()
