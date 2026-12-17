"""CPU operand-level interpreter restricted to the lab's nvdisasm listing.

Models FP16 fragment ownership and lane/address semantics. MUFU and HMMA use
host arithmetic; scoreboard timing and GPU numerical approximations are outside
this oracle. Unsupported instructions deliberately fail the check.
"""
import re
import numpy as np

U = np.uint32
F = np.float32
LANES = np.arange(32, dtype=U)
GROUP = LANES // 4
PAIR = (LANES % 4) * 2


def reg(token):
    return int(token[1:])


def half2(word, index):
    return (word >> (16*index)).astype(np.uint16).view(np.float16).astype(F)


def hmma(registers, args):
    d, a, b, c = map(reg, args)
    left = np.empty((16, 16), F)
    right = np.empty((16, 8), F)
    for h in (0, 1):
        for i in range(4):
            left[GROUP + 8*(i%2), PAIR + h + 8*(i//2)] = half2(registers[a+i], h)
        for i in (0, 1):
            right[PAIR + h + 8*i, GROUP] = half2(registers[b+i], h)
    product = left @ right
    for i in range(4):
        v = product[GROUP+8*(i//2), PAIR+i%2] + registers[c+i].view(F)
        registers[d+i] = v.view(U)


def prmt(a, selector, b):
    source = a.astype(np.uint64) | (b.astype(np.uint64) << 32)
    out = np.zeros(32, U)
    for i in range(4):
        nibble = (selector >> (4*i)) & 15
        byte = ((source >> (8*(nibble & 7))) & 255).astype(U)
        byte = np.where(nibble < 8, byte, (byte >> 7)*255)
        out |= byte << (8*i)
    return out


class Warp:
    def __init__(self, buffers, constants, block, warp):
        self.mem = buffers
        self.c = constants.copy()
        # Array number in the high half exercises 64-bit address pairs.
        for index in range(len(buffers)):
            self.c[0x160+8*index] = 0
            self.c[0x164+8*index] = index + 1
        self.regs = np.zeros((64, 32), U)
        self.pred = {}
        self.special = dict(zip(("SR_CTAID.X", "SR_CTAID.Y", "SR_CTAID.Z"), block))
        self.special.update({"SR_LANEID": LANES, "SR_TID.X": LANES + 32*warp})

    def word(self, s):
        if s == "RZ":
            return np.zeros(32, U)
        if s.startswith("R"):
            return self.regs[reg(s)]
        if s.startswith("c["):
            n = self.c[int(s.rsplit("[", 1)[1][:-1], 16)]
        else:
            n = int(s, 0)
        return np.full(32, n & 0xffffffff, U)

    def floating(self, s):
        if s.startswith("-R"):
            return -self.word(s[1:]).view(F)
        return self.word(s).view(F) if s.startswith("R") else F(s)

    def memory(self, op, args, active):
        storing = op.startswith("STG")
        addr, data = args if storing else reversed(args)
        m = re.fullmatch(r"\[R(\d+)\.64(?:\+(0x\w+))?\]", addr)
        base = int(m[1])
        idx = self.regs[base].astype(np.int64) + int(m[2] or "0", 0)
        tags = self.regs[base+1, active]
        if not tags.size:
            return
        if not (np.all(tags == tags[0]) and 1 <= tags[0] <= len(self.mem)):
            raise AssertionError(f"invalid address tag in {addr}")
        buf = self.mem[int(tags[0])-1]
        size = {"LDG.E.U8": 1, "LDG.E.U16": 2, "STG.E.64": 8}.get(op, 4)
        offsets = idx[active]
        if np.any(offsets % size) or np.any(offsets + size > len(buf)):
            raise AssertionError(f"misaligned or out-of-bounds {op} {addr}")
        if storing:
            if tags[0] != 1 or len(set(offsets)) != len(offsets):
                raise AssertionError("racing writes or store outside output")
            for i in range(0, size, 4):
                np.frombuffer(buf, "<u4")[(offsets+i)//4] = self.regs[reg(data)+i//4, active]
        else:
            # Slice to a multiple of element width (Q3_K block has a 110-byte stride).
            view = np.frombuffer(buf, f"<u{size}", count=len(buf)//size)
            self.regs[reg(data), active] = view[offsets//size]

    def execute(self, program, start):
        pc = start
        w, f, r = self.word, self.floating, self.regs
        for _ in range(100_000):
            pred, op, args = program[pc]
            pc += 16
            active = self.pred[pred] if pred else np.full(32, True)
            if op in ("EXIT", "BRA"):
                if active.any():
                    if not active.all():
                        raise AssertionError("unexpected divergent control flow")
                    if op == "EXIT":
                        return
                    pc = int(args[0], 16)
                continue
            if op == "NOP":
                continue
            if op.startswith(("LDG.", "STG.")):
                self.memory(op, args, active)
                continue
            if pred:
                raise ValueError(f"unsupported predicated {op}")
            dst, *s = args
            if op.startswith("ISETP."):
                rel = op.split(".")[1]
                cmp = {"GE": np.greater_equal, "EQ": np.equal, "LT": np.less}[rel]
                self.pred[dst] = cmp(w(s[1]), w(s[2]))
                continue
            if op == "SHFL.BFLY":
                r[reg(s[0])] = w(s[1])[LANES ^ int(s[2], 16)]
                continue
            if op.startswith("HMMA."):
                hmma(r, args)
                continue
            if op == "S2R":
                v = self.special[s[0]]
            elif op == "IMAD.WIDE.U32":
                base = reg(s[2])
                addr = w(s[0]).astype(np.uint64)*w(s[1]) + r[base]
                addr += r[base+1].astype(np.uint64) << 32
                r[reg(dst)+1] = addr >> 32
                v = addr.astype(U)
            elif op.startswith("IMAD."):
                v = w(s[0])*w(s[1])+w(s[2])
            elif op == "IADD3":
                v = w(s[0])+w(s[1])+w(s[2])
            elif op == "SHF.R.U32.HI" and s[0] == "RZ":
                v = w(s[2]) >> w(s[1])
            elif op == "LOP3.LUT" and s[3:] == ["0xc0", "!PT"]:
                v = w(s[0]) & w(s[1])
            elif op == "SEL":
                v = np.where(self.pred[s[2]], w(s[0]), w(s[1]))
            elif op == "PRMT":
                v = prmt(w(s[0]), w(s[1]), w(s[2]))
            elif op == "IDP.4A.S8.S8":
                a, b = (w(x).view(np.int8).reshape(32, 4).astype(np.int32) for x in s[:2])
                v = (a*b).sum(axis=1, dtype=np.int32).view(U) + w(s[2])
            elif op == "I2FP.F32.S32":
                v = w(s[0]).view(np.int32).astype(F).view(U)
            elif op == "HADD2.F32" and s[0] == "-RZ":
                src, part = s[1].split(".")
                v = half2(w(src), int(part == "H1_H1")).view(U)
            elif op == "F2FP.PACK_AB":
                hi, lo = (f(x).astype(np.float16).view(np.uint16).astype(U) for x in s)
                v = (hi << 16) | lo
            elif op == "FADD":
                v = (f(s[0]) + f(s[1])).view(U)
            elif op == "FMUL":
                v = (f(s[0]) * f(s[1])).view(U)
            elif op == "FFMA":
                v = (f(s[0]).astype(np.float64)*f(s[1])+f(s[2])).astype(F).view(U)
            elif op == "FMNMX" and s[2] == "!PT":
                v = np.maximum(f(s[0]), f(s[1])).view(U)
            elif op == "MUFU.EX2":
                v = np.exp2(f(s[0])).view(U)
            elif op == "MUFU.RCP":
                v = np.reciprocal(f(s[0])).view(U)
            else:
                raise ValueError(f"unsupported {op} {args}")
            r[reg(dst)] = v
        raise RuntimeError("warp exceeded step budget")


def parse(ops):
    prog = {}
    for pc, text in ops.items():
        pred = None
        if text.startswith("@"):
            pred, text = text[1:].split(maxsplit=1)
        parts = text.split(maxsplit=1)
        args = [] if len(parts) == 1 else parts[1].split(", ")
        prog[pc] = pred, parts[0], args
    return prog
