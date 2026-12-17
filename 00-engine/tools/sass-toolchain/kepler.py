"""Kepler GK210 (SM37, Tesla K80) instruction forms, decoder and assembler.

Kepler instructions are 64-bit words. Code is laid out in 64-byte groups: a
control word, then seven instructions. The control word holds one schedule byte
per instruction (bits 2+8k for instruction k), with bits 1:0 = 00 and bits
63:58 = 000010. nvdisasm numbers the instructions by byte address, so the
first instruction of a group is at group+8.

Every form below was derived from an instruction that ptxas 11.4 emits for
sm_37, or from nvdisasm 11.4 decoding a word built from such an instruction,
and is checked against nvdisasm -b SM37 (test_toolchain.py, NVDISASM_SM37).
Field positions agree with envytools' gk110.c (MIT); GK110 (SM35) shares the
encoding there, but only SM37 is checked. The meaning of the schedule bytes was
never published; they are kept as raw bytes (see README.md).
"""
from dataclasses import dataclass
import re
import struct

from isa import FLOAT, NUMBER, PREDICATE, REGISTER, SPECIAL

WORD = (1 << 64) - 1
GROUP = 7
CONTROL_TAG = 0b000010 << 58
CONTROL_FIXED = (0b111111 << 58) | 0b11


@dataclass(frozen=True)
class Field:
    pos: int
    width: int
    kind: str
    sign: int = 0  # bit holding the top (sign) bit of a 20-bit immediate

    @property
    def bits(self):
        return self.width + (1 if self.sign else 0)

    @property
    def mask(self):
        m = ((1 << self.width) - 1) << self.pos
        return m | (1 << self.sign if self.sign else 0)

    def insert(self, n):
        word = (n & ((1 << self.width) - 1)) << self.pos
        if self.sign:
            word |= (n >> self.width & 1) << self.sign
        return word

    def extract(self, word):
        n = word >> self.pos & ((1 << self.width) - 1)
        if self.sign:
            n |= (word >> self.sign & 1) << self.width
        return n

    def parse(self, token, pc, labels):
        upper = token.upper()
        if self.kind == "reg":
            n = 255 if upper == "RZ" else int(token[1:])
        elif self.kind == "pred":
            n = 7 if upper == "PT" else int(token[1:])
        elif self.kind == "npred":
            neg = token.startswith("!")
            body = upper.lstrip("!")
            n = (7 if body == "PT" else int(body[1:])) | (8 if neg else 0)
        elif self.kind == "special":
            n = next((i for i, name in SPECIAL.items() if name == upper), None)
            if n is None:
                raise ValueError(f"unknown special register {token}")
        elif self.kind in ("fimm", "f32"):
            n = float_bits(token)
            if self.kind == "fimm":
                if n & 0xfff:
                    raise ValueError(f"{token} needs more than the 20 bits of an FP32 immediate;"
                                     " use a 32I form or a constant")
                n >>= 12
        elif self.kind == "target" and token in labels:
            n = labels[token] - (pc + 8)
        else:
            n = int(token, 0)
            if self.kind == "target":
                n -= pc + 8
        if self.kind == "cbuf":
            if n % 4:
                raise ValueError(f"unaligned constant address {token}")
            n //= 4
        if self.kind == "target" and n % 8:
            raise ValueError(f"unaligned branch target {token}")
        if self.kind == "target" and (pc + 8 + n) % 64 == 8:
            # ptxas branches to a group's first instruction through the
            # group's address, so that the control word is fetched with it.
            raise ValueError(f"branch target {token} skips its group's control word;"
                             f" use {pc + n:#x}")
        limit = 1 << self.bits
        if self.kind in ("simm", "cbuf", "target"):
            lower, upper_bound = -(limit // 2), limit // 2
        elif self.kind in ("u32", "offset"):
            # Both spellings: -1 is 0xffffffff, and nvdisasm prints an
            # absolute address ([RZ+offset]) unsigned.
            lower, upper_bound = -(limit // 2), limit
        else:
            lower, upper_bound = 0, limit
        if not lower <= n < upper_bound:
            raise ValueError(f"{token} exceeds {self.bits}-bit {self.kind} field")
        return n % limit

    def format(self, n, pc):
        if self.kind == "reg":
            return "RZ" if n == 255 else f"R{n}"
        if self.kind == "pred":
            return "PT" if n == 7 else f"P{n}"
        if self.kind == "npred":
            body = "PT" if n & 7 == 7 else f"P{n & 7}"
            return ("!" if n & 8 else "") + body
        if self.kind == "special":
            if n not in SPECIAL:
                raise ValueError(f"unsupported S2R special register {n:#x}")
            return SPECIAL[n]
        if self.kind == "fimm":
            return hex(n << 12)  # hex FP32 bits, as the SM86 codec prints them
        if self.kind in ("simm", "cbuf", "target", "offset") and n >> (self.bits - 1):
            n -= 1 << self.bits
        if self.kind == "cbuf":
            n *= 4
        if self.kind == "target":
            n += pc + 8
        return hex(n)


def float_bits(token):
    """FP32 bits of a decimal or hexadecimal (bit pattern) operand."""
    t = token.strip()
    if re.fullmatch(r"[+-]?0x[0-9a-f]+", t, re.I):
        n = int(t, 16)
        if not 0 <= n <= 0xffffffff:
            raise ValueError(f"{token} is not a 32-bit pattern")
        return n
    nan = re.fullmatch(r"([+-]?)(Q|S)NAN", t, re.I)
    if nan:
        # nvdisasm prints every NaN as +-QNAN or +-SNAN, without its payload.
        # These canonical patterns also fit a 20-bit immediate.
        sign = 1 << 31 if nan[1] == "-" else 0
        return sign | (0x7fc00000 if nan[2].upper() == "Q" else 0x7f801000)
    n, = struct.unpack("<I", struct.pack("<f", float(t)))
    return n


FIELDS = {key: Field(*spec) for key, spec in {
    "D": (2, 8, "reg"),            # destination
    "A": (10, 8, "reg"),           # first source
    "B": (23, 8, "reg"),           # second source
    "C": (42, 8, "reg"),           # third source
    "K": (23, 14, "cbuf"),         # constant offset, stored as a word index
    "X": (37, 5, "uint"),          # constant bank
    "I": (23, 19, "simm", 59),     # 20-bit integer immediate, sign in bit 59
    "F": (23, 19, "fimm", 59),     # top 20 bits of an FP32 immediate
    "L": (23, 32, "u32"),          # 32-bit immediate (MOV32I, LOP32I)
    "N": (23, 32, "simm"),         # 32-bit signed immediate (IADD32I)
    "G": (23, 32, "f32"),          # 32-bit FP32 immediate (FMUL32I)
    "P": (5, 3, "pred"),           # predicate destination
    "Q": (2, 3, "pred"),           # second predicate destination
    "R": (42, 4, "npred"),         # predicate source, bit 45 negates
    "Z": (51, 3, "pred"),          # SHFL predicate destination
    "S": (23, 8, "special"),       # S2R source
    "T": (23, 24, "target"),       # branch offset from the next slot
    "E": (23, 32, "offset"),       # LD/ST global byte offset
    "O": (23, 24, "offset"),       # LDS/STS byte offset
    "H": (42, 5, "uint"),          # ISCADD shift
    "J": (23, 5, "uint"),          # SHFL lane immediate
    "M": (37, 13, "uint"),         # SHFL clamp/segment mask
    "W": (23, 6, "uint"),          # TEXDEPBAR count
    "Y": (23, 6, "uint"),          # SHF shift
}.items()}
GUARD = Field(18, 4, "npred")
PATTERNS = {"reg": REGISTER, "pred": PREDICATE, "npred": "!?" + PREDICATE,
            "special": r"SR_[\w.]+", "fimm": FLOAT + r"|[+-]?[QS]NAN",
            "f32": FLOAT + r"|[+-]?[QS]NAN", "target": rf"(?:{NUMBER}|[A-Za-z_]\w*)"}
TOKEN = re.compile(r"\{(\w)\}|\[([^:\]]*):(\d+)\]")
FORMS = []
BY_ROOT = {}


class Form:
    """One encoding: fixed bits, operand fields and optional flag bits.

    Templates use {K} for a field and [text:bit] for text that is present
    exactly when that bit is set (".FTZ", "-", "|", ".CC", ...)."""

    def __init__(self, name, sample, template="", guarded=True, sync=True):
        self._seen = set()
        if sync:
            name += "[.S:22]"
        self.name_template = name
        self.template = template
        self.guarded = guarded
        self.keys = [m[1] for m in TOKEN.finditer(template) if m[1]]
        self.flags = sorted({int(m[3]) for m in TOKEN.finditer(name + " " + template) if m[2] is not None})
        mask = GUARD.mask if guarded else 0
        for key in self.keys:
            mask |= FIELDS[key].mask
        for bit in self.flags:
            mask |= 1 << bit
        self.fixed = WORD ^ mask
        self.base = sample & self.fixed
        self.root = re.split(r"[.\[]", name, maxsplit=1)[0]
        pattern = self._regex(name)
        if template:
            pattern += r"\s+" + self._regex(template)
        self.pattern = re.compile(pattern, re.I)
        FORMS.append(self)
        BY_ROOT.setdefault(self.root, []).append(self)

    def _regex(self, template):
        out, pos = [], 0
        for m in TOKEN.finditer(template):
            out.append(re.escape(template[pos:m.start()]).replace(r"\ ", r"\s*"))
            if m[1]:
                kind = FIELDS[m[1]].kind
                out.append(f"(?P<{m[1]}>{PATTERNS.get(kind, NUMBER)})")
            else:
                group = f"f{m[3]}"
                text = re.escape(m[2])
                if group in self._seen:
                    out.append(f"(?({group}){text})")
                else:
                    self._seen.add(group)
                    out.append(f"(?P<{group}>{text})?")
            pos = m.end()
        out.append(re.escape(template[pos:]).replace(r"\ ", r"\s*"))
        return "".join(out)

    def render(self, template, values, word, pc):
        def sub(m):
            if m[1]:
                return FIELDS[m[1]].format(values[m[1]], pc)
            return m[2] if word >> int(m[3]) & 1 else ""
        return TOKEN.sub(sub, template)


def form(name, sample, template="", guarded=True, sync=True):
    return Form(name, sample, template, guarded, sync)


def mem(text):
    """Spell a memory operand as [Rn+offset] so one template matches every spelling."""
    def one(m):
        value = m[1].replace(" ", "")
        if not re.match(r"R(?:Z|\d+)", value, re.I):
            return "[RZ+" + value + "]"
        parts = re.fullmatch(r"(R(?:Z|\d+))([+-].+)?", value, re.I)
        if not parts:
            raise ValueError(f"invalid address [{value}]")
        offset = parts[2] or "+0x0"
        return "[" + parts[1] + "+" + offset.lstrip("+") + "]"
    return re.sub(r"\[([^\]]+)\]", one, text)


def unmem(text):
    text = text.replace("+-", "-")
    text = re.sub(r"\[RZ\+(-?0x[0-9a-f]+)\]", lambda m: "[RZ]" if m[1] == "0x0" else f"[{m[1]}]", text)
    return text.replace("+0x0]", "]")


# ---------------------------------------------------------------- forms

# Control flow. EXIT and BRA carry the always-true condition code (CC.T).
form("EXIT", 0x18000000001c003c, sync=False)
form("BRA", 0x12007ffffc1c003c, "{T}", sync=False)
form("SSY", 0x148000007c000000, "{T}", guarded=False, sync=False)
form("NOP", 0x85800000001c3c02)
form("BAR.SYNC", 0x8540dc00001c0002, "0x0", sync=False)  # bit 22 is not .S here
form("TEXDEPBAR", 0x77000000001c003e, "{W}")

# Moves.
form("MOV", 0x64c03c00089c0006, "{D}, c[{X}][{K}]")
form("MOV", 0xe4c03c00001c0026, "{D}, {B}")
form("MOV32I", 0x74000000021fc02e, "{D}, {L}")
form("S2R", 0x86400000109c001a, "{D}, {S}")
form("SEL", 0xe5002000039c1012, "{D}, {A}, {B}, {R}")
form("SEL", 0x650020002a1c000a, "{D}, {A}, c[{X}][{K}], {R}")
form("SEL", 0xc500000000000001, "{D}, {A}, {I}, {R}")

# Integer arithmetic.
form("IADD[.X:46]", 0xe0800000011c0c0a, "{D}[.CC:50], [-:52]{A}, {B}")
form("IADD[.X:46]", 0x60800000051c2426, "{D}[.CC:50], {A}, c[{X}][{K}]")
# nvdisasm spells IADD with a negated first source and a constant as ISUB.
form("ISUB[.X:46]", 0x609000002a1c080a, "{D}[.CC:50], c[{X}][{K}], {A}")
form("IADD[.X:46]", 0xc080000000000001, "{D}[.CC:50], {A}, {I}")
# nvdisasm spells IADD with a negated second source as ISUB. Negating both
# sources (bits 51 and 52) is .PO instead, so each negation is its own form.
form("ISUB[.X:46]", 0xe0880000021c0036, "{D}[.CC:50], {A}, {B}")
form("ISUB[.X:46]", 0x60880000051c2426, "{D}[.CC:50], {A}, c[{X}][{K}]")
form("IADD32I", 0x40000000009c102d, "{D}[.CC:55], {A}, {N}")
form("ISCADD", 0x60c40800281c000a, "{D}[.CC:50], {A}, c[{X}][{K}], {H}")
form("ISCADD", 0xe0c0000000000002, "{D}[.CC:50], {A}, {B}, {H}")
form("ISCADD", 0xc0c0000000000001, "{D}[.CC:50], {A}, {I}, {H}")
for sign, sbits in [("", 1 << 51 | 1 << 56), (".U32.U32", 0)]:
    for hi, hbit in [("", 0), (".HI", 1 << 57)]:
        for x, xbit in [("", 0), (".X", 1 << 52)]:
            name = f"IMAD{sign}{hi}{x}"
            extra = sbits | hbit | xbit
            # Bit 55 negates the product and bit 54 the addend; both
            # together are .PO, so the addend's negation is its own form.
            form(name, 0x50000c002a1c000a | extra, "{D}[.CC:50], [-:55]{A}, c[{X}][{K}], {C}")
            form(name, 0x90000c00289c000e | extra, "{D}[.CC:50], [-:55]{A}, {C}, c[{X}][{K}]")
            form(name, 0xd000000000000002 | extra, "{D}[.CC:50], [-:55]{A}, {B}, {C}")
            form(name, 0xa000000000000001 | extra, "{D}[.CC:50], [-:55]{A}, {I}, {C}")
            neg = extra | 1 << 54
            form(name, 0x50000c002a1c000a | neg, "{D}[.CC:50], {A}, c[{X}][{K}], -{C}")
            form(name, 0x90000c00289c000e | neg, "{D}[.CC:50], {A}, {C}, -c[{X}][{K}]")
            form(name, 0xd000000000000002 | neg, "{D}[.CC:50], {A}, {B}, -{C}")
            form(name, 0xa000000000000001 | neg, "{D}[.CC:50], {A}, {I}, -{C}")
for sign, sbits in [("", 3 << 43), (".U32.U32", 0)]:
    for hi, hbit in [("", 0), (".HI", 1 << 42)]:
        form(f"IMUL{sign}{hi}", 0xe1c0000000000002 | sbits | hbit, "{D}, {A}, {B}")
        form(f"IMUL{sign}{hi}", 0x61c0000000000002 | sbits | hbit, "{D}, {A}, c[{X}][{K}]")
        form(f"IMUL{sign}{hi}", 0xc1c0000000000001 | sbits | hbit, "{D}, {A}, {I}")
for sign, sbits in [("", 3 << 57), (".U32.U32", 0)]:
    form(f"IMUL32I{sign}[.HI:56]", 0x28000001f41c001a | sbits, "{D}[.CC:55], {A}, {L}")
for op, code in [("AND", 0), ("OR", 1), ("XOR", 2), ("PASS_B", 3)]:
    form(f"LOP.{op}", 0xe2000000001c0c0e | code << 44, "{D}, [~:42]{A}, [~:43]{B}")
    form(f"LOP.{op}", 0x6200000000000002 | code << 44, "{D}, [~:42]{A}, [~:43]c[{X}][{K}]")
    form(f"LOP.{op}", 0xc200000000000001 | code << 44, "{D}, [~:42]{A}, {I}")
    if op != "PASS_B":
        form(f"LOP32I.{op}", 0x200000000f9c001c | code << 56, "{D}, {A}, {L}")
form("SHL", 0xc2400000011c1815, "{D}, {A}, {I}")
form("SHL", 0xe240000000000002, "{D}, {A}, {B}")
for name, sign in [("SHR", 1 << 51), ("SHR.U32", 0)]:
    form(name, 0xe140000000000002 | sign, "{D}, {A}, {B}")
    form(name, 0xc140000000000001 | sign, "{D}, {A}, {I}")
form("SHF.L", 0xb7c02000011ffc21, "{D}, {A}, {Y}, {C}")
form("SHF.R", 0xc7c3fc00029c0021, "{D}, {A}, {Y}, {C}")
form("POPC", 0xc84003ffff9c0c0d, "{D}, {A}, {I}")
form("PRMT", 0xb600087ffb9ffc0d, "{D}, {A}, {I}, {C}")
# BFI D, A, B, C inserts A's low bits into C: B holds the position in bits
# 0-7 and the width in bits 8-15.
form("BFI", 0xb783fc01811c0001, "{D}[.CC:50], {A}, {I}, {C}")
for name, sign in [("IMNMX", 1 << 51), ("IMNMX.U32", 0)]:
    form(name, 0xe100000000000002 | sign, "{D}, {A}, {B}, {R}")
    form(name, 0x6100000000000002 | sign, "{D}, {A}, c[{X}][{K}], {R}")
    form(name, 0xc100000000000001 | sign, "{D}, {A}, {I}, {R}")

# Conversions.
for src, code in [("S32", 0xa800), ("U32", 0x2800), ("S16", 0x9800), ("U16", 0x1800)]:
    form(f"I2F.F32.{src}", 0xe5c0000000000002 | code, "{D}, {B}")
for sign, code in [("S8", 0x882e), ("U8", 0x080a)]:
    for byte in range(4):
        sel = f".B{byte}" if byte else ""
        form(f"I2F.F32.{sign}", 0xe5c00000011c0000 | code | byte << 44, "{D}, {B}" + sel)
# F2F.F32.F16 widens the low half (.H1: the high half). Bits 10-11 and 12-13
# hold the destination and source types, 42-43 the rounding.
form("F2F[.FTZ:47].F32.F16[.SAT:53]", 0xe5400000061c180e,
     "{D}[.CC:50], [-:48][|:52]{B}[.H1:44][|:52]")
form("F2I.S32.F32.TRUNC", 0xe5800c00039c680a, "{D}, {B}")
form("F2I.U32.F32.TRUNC", 0xe5800c0000002802, "{D}, {B}")

# FP32 arithmetic.
A_NEG_ABS = "[-:51][|:49]{A}[|:49]"
B_NEG_ABS = "[-:48][|:52]{B}[|:52]"
form("FADD[.FTZ:47]", 0xe2c00000011c0c0a, "{D}[.CC:50], " + A_NEG_ABS + ", " + B_NEG_ABS)
form("FADD[.FTZ:47]", 0x62c000002a9c1012,
     "{D}[.CC:50], " + A_NEG_ABS + ", [-:48][|:52]c[{X}][{K}][|:52]")
form("FADD[.FTZ:47]", 0xcac0020e00242425, "{D}[.CC:50], " + A_NEG_ABS + ", {F}")
form("FMUL[.FTZ:47]", 0xe3400000021c141a, "{D}[.CC:50], [-:51]{A}, {B}")
form("FMUL[.FTZ:47]", 0x634000002b9c0012, "{D}[.CC:50], [-:51]{A}, c[{X}][{K}]")
form("FMUL[.FTZ:47]", 0xc340025c001c1c11, "{D}[.CC:50], [-:51]{A}, {F}")
form("FMUL32I[.FTZ:56]", 0x201fdc551d9c0c12, "{D}, {A}, {G}")
form("FFMA[.FTZ:56]", 0xcc002000021c2c12, "{D}[.CC:50], [-:51]{A}, {B}, [-:52]{C}")
form("FFMA[.FTZ:56]", 0x4c0008002a9c1016, "{D}[.CC:50], [-:51]{A}, c[{X}][{K}], [-:52]{C}")
form("FFMA[.FTZ:56]", 0x8c001440001c1016, "{D}[.CC:50], [-:51]{A}, {C}, [-:52]c[{X}][{K}]")
form("FFMA[.FTZ:56]", 0x94001df8001c0001, "{D}[.CC:50], [-:51]{A}, {F}, [-:52]{C}")
form("FMNMX[.FTZ:47]", 0xe3003c00039c081e, "{D}[.CC:50], " + A_NEG_ABS + ", " + B_NEG_ABS + ", {R}")
form("FMNMX[.FTZ:47]", 0x6300000000000002,
     "{D}[.CC:50], " + A_NEG_ABS + ", [-:48][|:52]c[{X}][{K}][|:52], {R}")
form("FMNMX[.FTZ:47]", 0xc300000000000001, "{D}[.CC:50], " + A_NEG_ABS + ", {F}, {R}")
for code, op in enumerate(("COS", "SIN", "EX2", "LG2", "RCP", "RSQ")):
    form("MUFU." + op, 0x84000000001c1012 | code << 23, "{D}, [-:51][|:49]{A}[|:49]")
form("RRO.SINCOS", 0xe4800000019c000e, "{D}, {B}")
form("RRO.EX2", 0xe4800400021c0012, "{D}, {B}")

# Comparisons. Integer conditions are 3 bits at 52; FP32 conditions 4 bits at 51.
ICMP = ("F", "LT", "EQ", "LE", "GT", "NE", "GE", "T")
FCMP = ("F", "LT", "EQ", "LE", "GT", "NE", "GE", "NUM", "NAN",
        "LTU", "EQU", "LEU", "GTU", "NEU", "GEU", "T")
BOOL = ("AND", "OR", "XOR")
for cmp, cond in enumerate(ICMP):
    for suffix, signed in [("", 1 << 51), (".U32", 0)]:
        for bop, bool_code in enumerate(BOOL):
            name = f"ISETP.{cond}{suffix}.{bool_code}"
            bits = cmp << 52 | signed | bop << 48
            form(name, 0xdb001c007f9c003e | bits, "{P}, {Q}, {A}, {B}, {R}")
            form(name, 0x5b001c002a1c001e | bits, "{P}, {Q}, {A}, c[{X}][{K}], {R}")
            form(name, 0xb3001c00321c081d | bits, "{P}, {Q}, {A}, {I}, {R}")
# ICMP D, A, B, C: D = (C cond 0) ? A : B. ISET writes the comparison as
# 0xffffffff or 0 (1.0 or 0 with .BF).
for cmp, cond in enumerate(ICMP):
    for suffix, signed in [("", 1 << 51), (".U32", 0)]:
        bits = cmp << 52 | signed
        clear = ~(7 << 52 | 1 << 51 | 3 << 48) & WORD
        form(f"ICMP.{cond}{suffix}", 0xda181c00021c002a & clear | bits, "{D}, {A}, {B}, {C}")
        form(f"ICMP.{cond}{suffix}", 0x5a181c00021c002a & clear | bits, "{D}, {A}, c[{X}][{K}], {C}")
        form(f"ICMP.{cond}{suffix}", 0xb228000088dc1415 & clear | bits, "{D}, {A}, {I}, {C}")
        for bop, bool_code in enumerate(BOOL):
            name = f"ISET[.BF:47].{cond}{suffix}.{bool_code}"
            b = bits | bop << 48
            form(name, 0xda981c00021c002a & clear | b, "{D}, {A}, {B}, {R}")
            form(name, 0x5a981c00021c002a & clear | b, "{D}, {A}, c[{X}][{K}], {R}")
            form(name, 0xb2a8000088dc1415 & clear | b, "{D}, {A}, {I}, {R}")
FA = "[-:46][|:9]{A}[|:9]"
for cmp, cond in enumerate(FCMP):
    for bop, bool_code in enumerate(BOOL):
        name = f"FSETP.{cond}[.FTZ:50].{bool_code}"
        bits = cmp << 51 | bop << 48
        form(name, 0xdd801c00011c1c1e | bits, "{P}, {Q}, " + FA + ", [-:8][|:47]{B}[|:47], {R}")
        form(name, 0xb5801c04001c121d | bits, "{P}, {Q}, " + FA + ", {F}, {R}")
        form(name, 0x5d80000000000002 | bits,
             "{P}, {Q}, " + FA + ", [-:8][|:47]c[{X}][{K}][|:47], {R}")

# FCMP D, A, B, C: D = (C cond 0.0) ? A : B. FSET writes the comparison as
# 0xffffffff or 0 (1.0 or 0 with .BF). Its immediate form is
# shorter: bits 47 and 56 there are not |B| and -B.
# nvdisasm leaves out FCMP's default condition, GT.
for cmp, cond in enumerate(FCMP):
    clear = ~(0xf << 51) & WORD
    name = "FCMP" + ("" if cond == "GT" else "." + cond) + "[.FTZ:50]"
    form(name, 0xdd581c00021c001e & clear | cmp << 51, "{D}, {A}, {B}, {C}")
    form(name, 0x5d581c00021c001e & clear | cmp << 51, "{D}, {A}, c[{X}][{K}], {C}")
    form(name, 0xb5580000041ffc1d & clear | cmp << 51, "{D}, {A}, {F}, {C}")
    for bop, bool_code in enumerate(BOOL):
        name = f"FSET[.BF:55].{cond}[.FTZ:58].{bool_code}"
        b = cmp << 51 | bop << 48
        fa = "[-:46][|:57]{A}[|:57]"
        form(name, 0xc0101c00021c0022 & ~(0xf << 51 | 3 << 48) & WORD | b,
             "{D}, " + fa + ", [-:56][|:47]{B}[|:47], {R}")
        form(name, 0x40101c00021c0022 & ~(0xf << 51 | 3 << 48) & WORD | b,
             "{D}, " + fa + ", [-:56][|:47]c[{X}][{K}][|:47], {R}")
        form(name, 0x88081dfc001c0039 & ~(0xf << 51 | 3 << 48) & WORD | b,
             "{D}, " + fa + ", {F}, {R}")

# Memory.
SIZES = (".U8", ".S8", ".U16", ".S16", "", ".64", ".128", ".U.128")
for code, size in enumerate(SIZES):
    for cache, ccode in [("", 0), (".CG", 1), (".CS", 2), (".CV", 3)]:
        form(f"LD.E{cache}{size}", 0xc0800000001c0808 | code << 56 | ccode << 59, "{D}, [{A}+{E}]")
    form(f"LDS{size}", 0x7a400000001c141a | code << 51, "{D}, [{A}+{O}]")
    if size == ".U.128":
        continue
    for cache, ccode in [("", 0), (".CG", 1), (".CS", 2), (".WT", 3)]:
        form(f"ST.E{cache}{size}", 0xe0800000001c0800 | code << 56 | ccode << 59, "[{A}+{E}], {D}")
    form(f"STS{size}", 0x7ac00000001c1412 | code << 51, "[{A}+{O}], {D}")
    lanes = {".64": 1, ".128": 7}.get(size, 0)
    for cache, ccode in [("", 0), (".T", 1), (".P", 2)]:
        form(f"LDG.E{size}{cache}", 0x600010847f9c0801 | code << 47 | lanes << 35 | ccode << 32,
             "{D}, [{A}+0x0]")  # no offset field
for mode, code in [("IDX", 0), ("UP", 1), ("DOWN", 2), ("BFLY", 3)]:
    form("SHFL." + mode, 0x78b80001801c1c26 | code << 33, "{Z}, {D}, {A}, {J}, {M}")
    form("SHFL." + mode, 0x78b80001001c1c26 | code << 33, "{Z}, {D}, {A}, {B}, {M}")


# Decoding looks forms up by the bits every form fixes.
INDEX = WORD
for f in FORMS:
    INDEX &= f.fixed
BY_INDEX = {}
for f in FORMS:
    BY_INDEX.setdefault(f.base & INDEX, []).append(f)


@dataclass
class Instruction:
    pc: int
    form: Form
    word: int
    sched: int

    @property
    def values(self):
        return {k: FIELDS[k].extract(self.word) for k in self.form.keys}

    @property
    def guard(self):
        return GUARD.extract(self.word) if self.form.guarded else 7

    def text(self, arch="SM37"):
        values = self.values
        name = self.form.render(self.form.name_template, values, self.word, self.pc)
        operands = unmem(self.form.render(self.form.template, values, self.word, self.pc))
        guard = "" if self.guard == 7 else "@" + GUARD.format(self.guard, self.pc) + " "
        return f"{guard}{name} {operands}".rstrip() + f" | sched={self.sched:#04x}"

    def branch_target(self):
        return int(FIELDS["T"].format(self.values["T"], self.pc), 0)


def decode(word, pc, sched=0):
    matches = [f for f in BY_INDEX.get(word & INDEX, ()) if word & f.fixed == f.base]
    if len(matches) != 1:
        state = "ambiguous" if matches else "unknown"
        raise ValueError(f"{pc:#x}: {state} SM37 encoding {word:016x}")
    return Instruction(pc, matches[0], word, sched)


def control_word(scheds):
    if len(scheds) != GROUP:
        raise ValueError("a control word covers seven instructions")
    word = CONTROL_TAG
    for k, s in enumerate(scheds):
        if not 0 <= s <= 0xff:
            raise ValueError(f"schedule byte {s} outside 0..0xff")
        word |= s << (2 + 8 * k)
    return word


def schedules(word):
    if word & CONTROL_FIXED != CONTROL_TAG:
        raise ValueError(f"not a Kepler control word: {word:016x}")
    return [word >> (2 + 8 * k) & 0xff for k in range(GROUP)]


def slot_pc(index, base=0):
    """Byte address of the index-th instruction (control words included)."""
    return base + 64 * (index // GROUP) + 8 * (index % GROUP + 1)


def label_pc(index, base=0):
    """Branch address of the index-th instruction: a group's first instruction
    is reached through the group's address, as ptxas does."""
    pc = slot_pc(index, base)
    return pc - 8 if index % GROUP == 0 else pc


def instructions(data, base=0, arch="SM37"):
    if len(data) % 64:
        raise ValueError("SM37 code is made of 64-byte groups (a control word and seven instructions)")
    for g in range(0, len(data), 64):
        scheds = schedules(int.from_bytes(data[g:g+8], "little"))
        for k in range(GROUP):
            at = g + 8 * (k + 1)
            yield decode(int.from_bytes(data[at:at+8], "little"), base + at, scheds[k])


def encode(op, pc, labels, arch="SM37"):
    """Encode one instruction (without its schedule byte)."""
    m = re.fullmatch(r"(?:@(!?)(P[0-6]|PT)\s+)?([\w.]+)(?:\s+(.*))?", op.strip(), re.I)
    if not m:
        raise ValueError(f"expected instruction, got {op!r}")
    guard = 7 if not m[2] or m[2].upper() == "PT" else int(m[2][1])
    if m[1]:
        guard |= 8
    name = m[3].upper()
    operands = re.sub(r"\s*,\s*", ", ", (m[4] or "").strip())
    if name.startswith(("LD", "ST")):
        operands = mem(operands)
    text = f"{name} {operands}".rstrip()
    for f in BY_ROOT.get(re.split(r"\.", name, maxsplit=1)[0], ()):
        match = f.pattern.fullmatch(text)
        if match is None:
            continue
        if not f.guarded and guard != 7:
            raise ValueError(f"predication unsupported for {name}")
        word = f.base
        if f.guarded:
            word |= GUARD.insert(guard)
        for key, token in match.groupdict().items():
            if token is None:
                continue
            if key.startswith("f"):
                word |= 1 << int(key[1:])
            else:
                word |= FIELDS[key].insert(FIELDS[key].parse(token, pc, labels))
        return word
    raise ValueError(f"unknown SM37 instruction or operand form {op!r}")


def float_field(form):
    return next((FIELDS[k] for k in form.keys if FIELDS[k].kind in ("fimm", "f32")), None)


def is_nan(field, n):
    bits = n << 12 if field.kind == "fimm" else n
    return bits & 0x7f800000 == 0x7f800000 and bits & 0x7fffff != 0


def matches_nvidia(text, word, pc):
    """Does nvdisasm's text for an instruction encode to this word?

    nvdisasm prints any NaN immediate as +-QNAN or +-SNAN, so for those the
    payload is not compared; the sign and every other bit are."""
    derived = encode(text, pc, {})
    if derived == word:
        return True
    if not re.search(r"[QS]NAN", text, re.I):
        return False
    f = decode(word, pc).form
    field = float_field(f)
    if field is None or derived & ~field.mask != word & ~field.mask:
        return False
    a, b = field.extract(derived), field.extract(word)
    top = 1 << (field.bits - 1)
    return is_nan(field, a) and is_nan(field, b) and a & top == b & top


NOP = encode("NOP", 0, {})
PAD_SCHED = 0x00


def assemble(text, base=0, arch="SM37"):
    """Two-pass assembler. Each line is 'instruction | sched=0xNN'; the
    schedule byte is required because its meaning is not established."""
    if base % 64:
        raise ValueError("SM37 code must start on a 64-byte boundary")
    labels, lines = {}, []
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.partition("//")[0].strip()
        label = re.match(r"^([A-Za-z_]\w*):", line)
        if label:
            if label[1] in labels:
                raise ValueError(f"line {lineno}: duplicate label {label[1]}")
            labels[label[1]] = label_pc(len(lines), base)
            line = line[label.end():].strip()
        if line:
            lines.append((lineno, slot_pc(len(lines), base), line))
    words, scheds = [], []
    for lineno, pc, line in lines:
        parts = re.split(r"\s+\|\s+", line.rstrip(";"), maxsplit=1)
        try:
            sched = re.fullmatch(r"sched\s*=\s*(0x[0-9a-f]+|\d+)", parts[1].strip(), re.I) \
                if len(parts) == 2 else None
            if sched is None:
                raise ValueError("SM37 instructions need a schedule byte: '| sched=0xNN'")
            s = int(sched[1], 0)
            if not 0 <= s <= 0xff:
                raise ValueError(f"schedule byte {sched[1]} outside 0..0xff")
            words.append(encode(parts[0].rstrip("; "), pc, labels))
            scheds.append(s)
        except (ValueError, OverflowError) as e:
            raise ValueError(f"line {lineno}: {e}") from e
    while len(words) % GROUP:
        words.append(NOP)
        scheds.append(PAD_SCHED)
    code = bytearray()
    for g in range(0, len(words), GROUP):
        code += control_word(scheds[g:g+GROUP]).to_bytes(8, "little")
        for w in words[g:g+GROUP]:
            code += w.to_bytes(8, "little")
    return bytes(code)


ROW = re.compile(r"/\*([0-9a-f]+)\*/\s*([^;\n]+?)\s*;\s*/\* (0x[0-9a-f]{16}) \*/", re.I)
CONTROL_ROW = re.compile(r"^\s*/\* (0x[0-9a-f]{16}) \*/\s*$", re.I | re.M)


def differential(data, path, executable):
    """Check every control word and instruction against nvdisasm -b SM37.

    nvdisasm's text for each instruction must encode to the same word, and its
    addresses and hex must match the input."""
    import subprocess
    import tempfile
    from pathlib import Path
    if len(data) % 64:
        raise ValueError(f"{path}: SM37 code is made of 64-byte groups")
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "code.bin"
        raw.write_bytes(data)
        text = subprocess.check_output([executable, "-b", "SM37", "-hex", raw], text=True)
    rows = ROW.findall(text)
    controls = [int(w, 16) for w in CONTROL_ROW.findall(text)]
    groups = len(data) // 64
    if len(rows) != GROUP * groups or len(controls) != groups:
        raise ValueError(f"{path}: nvdisasm decoded {len(rows)} instructions and {len(controls)}"
                         f" control words for {groups} groups")
    for g, control in enumerate(controls):
        if control != int.from_bytes(data[64*g:64*g+8], "little"):
            raise ValueError(f"{path}+{64*g:#x}: nvdisasm control word mismatch")
    for i, (addr, asm, hexw) in enumerate(rows):
        pc = slot_pc(i)
        word = int.from_bytes(data[pc:pc+8], "little")
        if int(addr, 16) != pc or int(hexw, 16) != word:
            raise ValueError(f"{path}+{pc:#x}: nvdisasm address/hex mismatch")
        if not matches_nvidia(asm, word, pc):
            raise ValueError(f"{path}+{pc:#x}: cannot reproduce NVIDIA instruction {asm}")
