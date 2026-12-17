"""Functional emulator for the SM120 SASS this pack emits, driven by `nvdisasm -b SM120` text.

It runs the assembled kernel bytes (not a re-model), one CTA at a time: each warp keeps a
per-lane PC, executes the lanes at the lowest PC together (structured reconvergence), and
waits at BAR.SYNC until every live warp of the CTA arrives. Timing, scoreboards and caches
are not modelled (audit_sass.py checks those); memory ops complete at issue.

Arithmetic: FP32 ops round once from float64, HFMA2/HADD2 round once to FP16, HMMA/IMMA
accumulate exactly (float64 / int64) and round to FP32 once. MUFU uses correctly rounded
float64 results, so two kernels that issue the same MUFU sequence agree bit for bit.

    k = Kernels("build/k.dis", "build/k.syms")
    mem = Memory(); va = mem.alloc(nbytes)
    k.launch("k_name", grid=(x, y, z), block=128, params=bytes_at_0x160, mem=mem, shmem=0x3000)
"""
import re
import struct

import numpy as np

PARAM_BASE = 0x160
WARP = 32
U32 = np.uint32
MASK32 = 0xFFFFFFFF


def f32(u):
    return np.asarray(u, U32).view(np.float32)


def u32f(f):
    return np.asarray(f, np.float32).view(U32)


def f16lo(u):
    return (np.asarray(u, U32) & 0xFFFF).astype(np.uint16).view(np.float16)


def f16hi(u):
    return (np.asarray(u, U32) >> 16).astype(np.uint16).view(np.float16)


def pack16(lo, hi):
    lo = np.asarray(lo, np.float16).view(np.uint16).astype(U32)
    hi = np.asarray(hi, np.float16).view(np.uint16).astype(U32)
    return lo | (hi << 16)


def rn32(x):
    return np.asarray(x, np.float64).astype(np.float32)


class Memory:
    """Sparse 64-bit global memory in 64 KiB pages."""
    PAGE = 1 << 16

    def __init__(self):
        self.pages = {}
        self.top = 0x7F0000000000

    def alloc(self, nbytes, align=256):
        self.top = (self.top + align - 1) & ~(align - 1)
        va = self.top
        self.top += max(nbytes, 1) + 4096
        return va

    def _page(self, p):
        pg = self.pages.get(p)
        if pg is None:
            pg = self.pages[p] = bytearray(self.PAGE)
        return pg

    def write(self, va, data):
        data = bytes(data)
        i = 0
        while i < len(data):
            p, o = divmod(va + i, self.PAGE)
            n = min(len(data) - i, self.PAGE - o)
            self._page(p)[o:o + n] = data[i:i + n]
            i += n

    def read(self, va, n):
        out = bytearray()
        while n:
            p, o = divmod(va, self.PAGE)
            k = min(n, self.PAGE - o)
            pg = self.pages.get(p)
            if pg is None:
                raise MemoryError(f"read of unmapped VA {va:#x}")
            out += pg[o:o + k]
            va += k
            n -= k
        return bytes(out)

    def put(self, va, arr):
        self.write(va, np.ascontiguousarray(arr).tobytes())

    def get(self, va, dtype, count):
        dt = np.dtype(dtype)
        return np.frombuffer(self.read(va, dt.itemsize * count), dt).copy()


class Insn:
    __slots__ = ("pc", "pred", "pneg", "op", "mods", "ops", "text")


def _parse_insn(pc, text):
    ins = Insn()
    ins.pc, ins.text = pc, text
    ins.pred, ins.pneg = None, False
    pm = re.match(r"@(!?)(U?P\w+)\s+(.*)", text)
    if pm:
        ins.pneg, ins.pred, text = pm[1] == "!", pm[2], pm[3]
    head, _, rest = text.partition(" ")
    parts = head.split(".")
    ins.op, ins.mods = parts[0], parts[1:]
    ins.ops = split_ops(rest)
    return ins


def parse_dis(path):
    out = {}
    with open(path) as _fh:
        for line in _fh:
            m = re.match(r"\s*/\*([0-9a-f]+)\*/\s*(.*?)\s*;", line)
            if not m:
                continue
            out[int(m[1], 16)] = _parse_insn(int(m[1], 16), m[2])
    return out


def split_ops(s):
    parts, depth, cur = [], 0, ""
    for ch in s:
        depth += (ch == "[") - (ch == "]")
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur.strip())
    return parts


class Kernels:
    def __init__(self, dis_path=None, syms_path=None):
        self.code = parse_dis(dis_path) if dis_path else {}
        self.syms = {}
        if syms_path:
            with open(syms_path) as fh:
                for line in fh:
                    f = line.split()
                    if len(f) == 3 and f[2].startswith("k_"):
                        self.syms[f[2]] = int(f[0], 16)

    @classmethod
    def from_object(cls, obj_path, arch="SM86"):
        """Load compiled SASS kernels directly from an ELF object via tools/sass-toolchain."""
        from pathlib import Path
        import sys
        tc = str(Path(__file__).resolve().parents[4] / "tools/sass-toolchain")
        if tc not in sys.path:
            sys.path.insert(0, tc)
        from codec import instructions
        from images import read_image
        img = read_image(Path(obj_path))
        k = cls()
        k.syms = {name: off for off, name in img.entries}
        for insn in instructions(img.data, 0, arch):
            k.code[insn.pc] = _parse_insn(insn.pc, insn.text(arch).split(" | ", 1)[0])
        return k

    def launch(self, name, grid, block, params, mem, shmem=0x10000, ctas=None, regs=255):
        gx, gy, gz = (tuple(grid) + (1, 1))[:3]
        cbuf = bytearray(0x1000)
        cbuf[PARAM_BASE:PARAM_BASE + len(params)] = params
        entry = self.syms[name]
        order = ctas if ctas is not None else [(x, y, z) for z in range(gz) for y in range(gy) for x in range(gx)]
        for cta in order:
            Cta(self, entry, cta, (gx, gy, gz), block, bytes(cbuf), mem, shmem, regs).run()


def ctaid_list(grid):
    gx, gy, gz = (tuple(grid) + (1, 1))[:3]
    return [(x, y, z) for z in range(gz) for y in range(gy) for x in range(gx)]


class Warp:
    def __init__(self, wid, nthreads, regs):
        self.wid = wid
        self.r = np.zeros((regs + 1, WARP), U32)
        self.p = np.zeros((8, WARP), bool)
        self.p[7] = True
        self.pc = np.zeros(WARP, np.int64)
        self.live = np.zeros(WARP, bool)
        self.live[:nthreads] = True
        self.at_bar = np.zeros(WARP, bool)


class Cta:
    def __init__(self, k, entry, ctaid, grid, block, cbuf, mem, shmem, regs):
        self.k, self.ctaid, self.grid, self.cbuf, self.mem = k, ctaid, grid, cbuf, mem
        self.smem = bytearray(shmem)
        self.block = block
        nw = (block + WARP - 1) // WARP
        self.warps = []
        for w in range(nw):
            wp = Warp(w, min(WARP, block - w * WARP), regs)
            wp.pc[:] = entry
            self.warps.append(wp)
        self.steps = 0

    # ------------------------------------------------------------ operands
    def reg(self, w, tok):
        """Source register operand (with -, |..|, .H0_H0 etc. handled by callers)."""
        if tok == "RZ":
            return np.zeros(WARP, U32)
        m = re.fullmatch(r"R(\d+)", tok)
        return w.r[int(m[1])].copy()

    def src(self, w, tok, kind="u"):
        """u: raw 32-bit; f: float32 value (as float64 array)."""
        neg = absv = False
        t = tok
        if t.startswith("-") and not re.fullmatch(r"-?[0-9.]+(e[-+]?\d+)?|-?INF|-?QNAN", t):
            neg, t = True, t[1:]
        if t.startswith("|") and t.endswith("|"):
            absv, t = True, t[1:-1]
        if t.startswith("-"):
            pass
        if t.startswith("c[0x0][") :
            off = int(t[7:-1], 16)
            v = np.full(WARP, struct.unpack_from("<I", self.cbuf, off)[0], U32)
        elif t == "RZ":
            v = np.zeros(WARP, U32)
        elif re.fullmatch(r"R\d+", t):
            v = w.r[int(t[1:])].copy()
        elif t.startswith("0x") or t.startswith("-0x"):
            iv = int(t, 16)
            v = np.full(WARP, iv & MASK32, U32)
        else:
            # float immediate
            fv = float(t.replace("INF", "inf").replace("QNAN", "nan"))
            if kind == "f":
                v = u32f(np.full(WARP, fv, np.float32))
            else:
                v = u32f(np.full(WARP, fv, np.float32))
        if kind == "f":
            x = f32(v).astype(np.float64)
            if absv:
                x = np.abs(x)
            if neg:
                x = -x
            return x
        if neg:
            v = (-(v.astype(np.int64))).astype(np.int64) & MASK32
            v = v.astype(U32)
        return v

    def pred_src(self, w, tok):
        neg = tok.startswith("!")
        t = tok[1:] if neg else tok
        v = np.ones(WARP, bool) if t == "PT" else w.p[int(t[1:])].copy()
        return ~v if neg else v

    def setp(self, w, tok, val, mask):
        if tok == "PT":
            return
        i = int(tok[1:])
        w.p[i] = np.where(mask, val, w.p[i])

    def setr(self, w, tok, val, mask):
        if tok == "RZ":
            return
        i = int(tok[1:])
        w.r[i] = np.where(mask, np.asarray(val).astype(np.int64).astype(np.uint64).astype(U32)
                          if np.asarray(val).dtype != U32 else val, w.r[i])

    def setf(self, w, tok, x, mask):
        self.setr(w, tok, u32f(rn32(x)), mask)

    def addr(self, w, tok):
        """[R12+0x40] / [R86.64+0x800] / desc[URZ][R6.64+0x800] / [UR4] -> per-lane address."""
        t = tok
        if t.startswith("desc["):
            t = t[t.index("]") + 1:]
        inner = t[1:-1]
        base = np.zeros(WARP, np.uint64)
        off = 0
        for term in re.split(r"\+", inner.replace("-", "+-")):
            term = term.strip()
            if not term:
                continue
            if term.startswith("R") or term.startswith("-R"):
                wide = term.endswith(".64")
                rn = term.split(".")[0]
                if rn == "RZ":
                    continue
                i = int(rn[1:])
                if wide:
                    base = base + (w.r[i].astype(np.uint64) | (w.r[i + 1].astype(np.uint64) << np.uint64(32)))
                else:
                    base = base + w.r[i].astype(np.uint64)
            elif term in ("URZ",):
                continue
            else:
                off += int(term, 16)
        return (base + np.uint64(off & 0xFFFFFFFFFFFFFFFF)) & np.uint64(0xFFFFFFFFFFFFFFFF)

    # ------------------------------------------------------------ run
    def run(self):
        while True:
            progressed = False
            for w in self.warps:
                while self.step(w):
                    progressed = True
            alive = [w for w in self.warps if w.live.any()]
            if not alive:
                return
            if all((w.at_bar | ~w.live).all() for w in alive):
                for w in alive:
                    w.at_bar[:] = False
                    w.pc[w.live] += 16
                continue
            if not progressed:
                raise RuntimeError(f"CTA {self.ctaid} deadlock")

    def step(self, w):
        runnable = w.live & ~w.at_bar
        if not runnable.any():
            return False
        pc = int(w.pc[runnable].min())
        mask = runnable & (w.pc == pc)
        ins = self.k.code.get(pc)
        if ins is None:
            raise RuntimeError(f"no instruction at {pc:#x}")
        self.steps += 1
        if self.steps > 50_000_000:
            raise RuntimeError("step limit")
        g = mask.copy()
        if ins.pred is not None:
            pv = self.pred_src(w, ("!" if ins.pneg else "") + ins.pred)
            g &= pv
        nxt = pc + 16
        try:
            r = self.exec(w, ins, g, mask)
        except Exception as e:
            raise RuntimeError(f"{ins.pc:#x} {ins.text}: {e}") from e
        if r == "bar":
            w.at_bar |= g
            # lanes not taking the barrier (predicated off) move on
            w.pc[mask & ~g] = nxt
            return True
        if isinstance(r, tuple) and r[0] == "bra":
            w.pc[g] = r[1]
            w.pc[mask & ~g] = nxt
            return True
        if r == "exit":
            w.live &= ~g
            w.pc[mask & ~g] = nxt
            return True
        w.pc[mask] = nxt
        return True

    def exec(self, w, ins, g, mask):
        op, m, o = ins.op, ins.mods, ins.ops
        if op in ("NOP", "CCTL", "MEMBAR", "ERRBAR", "CGAERRBAR", "DEPBAR", "WARPSYNC", "FENCE", "PREEXIT", "ACQBULK"):
            return None
        if op == "UMOV":
            # P23: uniform registers only name L2 policy descriptors (desc[UR8] /
            # desc[UR4]), which addr() ignores; caches are not modelled.
            return None
        if op == "EXIT":
            return "exit"
        if op == "BRA":
            tgt = int(o[-1], 16)
            return ("bra", tgt)
        if op == "BAR":
            assert o[0] in ("0x0",), ins.text
            return "bar"
        if not g.any():
            return None
        fn = getattr(self, "op_" + op, None)
        if fn is None:
            raise NotImplementedError(ins.text)
        return fn(w, m, o, g, mask, ins)

    # ------------------------------------------------------------ integer
    def op_S2R(self, w, m, o, g, mask, ins):
        sr = o[1]
        lane = np.arange(WARP, dtype=U32)
        if sr == "SR_TID.X":
            v = lane + U32(w.wid * WARP)
        elif sr == "SR_LANEID":
            v = lane
        elif sr.startswith("SR_CTAID."):
            v = np.full(WARP, self.ctaid["XYZ".index(sr[-1])], U32)
        elif sr == "SR_TID.Y" or sr == "SR_TID.Z":
            v = np.zeros(WARP, U32)
        elif sr.startswith("SR_CLOCK"):
            v = np.zeros(WARP, U32)
        else:
            raise NotImplementedError(sr)
        self.setr(w, o[0], v, g)

    op_CS2R = op_S2R

    def op_LDC(self, w, m, o, g, mask, ins):
        t = o[1]
        mm = re.fullmatch(r"c\[0x0\]\[(?:(R\d+)\+?)?(0x[0-9a-f]+)?\]", t)
        off = int(mm[2], 16) if mm[2] else 0
        if mm[1]:
            offs = w.r[int(mm[1][1:])].astype(np.int64) + off
        else:
            offs = np.full(WARP, off, np.int64)
        wide = "64" in m
        vals = np.array([struct.unpack_from("<I", self.cbuf, int(a) & 0xFFC)[0] for a in offs], U32)
        self.setr(w, o[0], vals, g)
        if wide:
            vals2 = np.array([struct.unpack_from("<I", self.cbuf, (int(a) + 4) & 0xFFC)[0] for a in offs], U32)
            self.setr(w, "R%d" % (int(o[0][1:]) + 1), vals2, g)

    def op_MOV(self, w, m, o, g, mask, ins):
        self.setr(w, o[0], self.src(w, o[1]), g)

    def op_IMAD(self, w, m, o, g, mask, ins):
        if "MOV" in m:
            self.setr(w, o[0], self.src(w, o[3]), g)
            return
        a = self.src(w, o[1]).astype(np.uint64)
        b = self.src(w, o[2]).astype(np.uint64)
        if "WIDE" in m:
            assert "U32" in m, ins.text
            ct = o[3]
            ci = int(ct.lstrip("-")[1:]) if ct != "RZ" else None
            c = np.zeros(WARP, np.uint64) if ci is None else (
                w.r[ci].astype(np.uint64) | (w.r[ci + 1].astype(np.uint64) << np.uint64(32)))
            if ct.startswith("-"):
                raise NotImplementedError(ins.text)
            res = (a * b + c) & np.uint64(0xFFFFFFFFFFFFFFFF)
            d = int(o[0][1:])
            self.setr(w, o[0], (res & np.uint64(MASK32)).astype(U32), g)
            self.setr(w, "R%d" % (d + 1), (res >> np.uint64(32)).astype(U32), g)
            return
        if "HI" in m:
            raise NotImplementedError(ins.text)
        c = self.src(w, o[3]).astype(np.uint64)
        if "SHL" in m:
            res = (a * b) & np.uint64(MASK32)
        else:
            res = (a * b + c) & np.uint64(MASK32)
        self.setr(w, o[0], res.astype(U32), g)

    def op_IADD3(self, w, m, o, g, mask, ins):
        # IADD3[.X] Rd, [Pc0[, Pc1],] Ra, Rb, Rc [, Pcin0[, Pcin1]]
        i = 1
        pdsts = []
        while i < len(o) and re.fullmatch(r"!?P[T0-6]", o[i]):
            pdsts.append(o[i])
            i += 1
        srcs = o[i:i + 3]
        assert len(srcs) == 3, ins.text
        pins = o[i + 3:]
        acc = np.zeros(WARP, np.uint64)
        for t in srcs:
            acc = acc + self.src(w, t).astype(np.uint64)
        if "X" in m:
            for pt in pins:
                acc = acc + self.pred_src(w, pt).astype(np.uint64)
        self.setr(w, o[0], (acc & np.uint64(MASK32)).astype(U32), g)
        if pdsts:
            if pdsts[0] != "PT":
                self.setp(w, pdsts[0], ((acc >> np.uint64(32)) & np.uint64(1)) != 0, g)
            if len(pdsts) > 1 and pdsts[1] != "PT":
                self.setp(w, pdsts[1], ((acc >> np.uint64(33)) & np.uint64(1)) != 0, g)

    def op_IABS(self, w, m, o, g, mask, ins):
        v = self.src(w, o[1]).view(np.int32).astype(np.int64)
        self.setr(w, o[0], (np.abs(v) & MASK32).astype(U32), g)

    def op_LEA(self, w, m, o, g, mask, ins):
        raise NotImplementedError(ins.text)

    def op_LOP3(self, w, m, o, g, mask, ins):
        a, b, c = (self.src(w, t) for t in o[1:4])
        lut = int(o[4], 16)
        res = np.zeros(WARP, U32)
        for i in range(8):
            if lut >> i & 1:
                ta = a if i & 4 else ~a
                tb = b if i & 2 else ~b
                tc = c if i & 1 else ~c
                res |= ta & tb & tc
        self.setr(w, o[0], res, g)
        if len(o) > 5 and o[5] not in ("!PT", "PT"):
            raise NotImplementedError(ins.text)

    def op_I2IP(self, w, m, o, g, mask, ins):
        if m != ["S8", "S32", "SAT"] or o[3] != "RZ":
            raise NotImplementedError(ins.text)

        def byte(r):
            return np.clip(self.src(w, r).view(np.int32), -128, 127).astype(U32) & 255

        self.setr(w, o[0], byte(o[2]) | (byte(o[1]) << 8), g)

    def op_PRMT(self, w, m, o, g, mask, ins):
        a = self.src(w, o[1]).astype(np.uint64)
        sel = self.src(w, o[2]).astype(np.uint64)
        b = self.src(w, o[3]).astype(np.uint64)
        x = a | (b << np.uint64(32))
        res = np.zeros(WARP, np.uint64)
        for i in range(4):
            s = (sel >> np.uint64(4 * i)) & np.uint64(15)
            byte = (x >> ((s & np.uint64(7)) * np.uint64(8))) & np.uint64(0xFF)
            sign = (s & np.uint64(8)) != 0
            byte = np.where(sign, np.where(byte & np.uint64(0x80), np.uint64(0xFF), np.uint64(0)), byte)
            res |= byte << np.uint64(8 * i)
        self.setr(w, o[0], res.astype(U32), g)

    def op_SHF(self, w, m, o, g, mask, ins):
        # SHF.R.U32.HI Rd, RZ, sh, Ra  /  SHF.L.U32 Rd, Ra, sh, RZ  /  SHF.R.S32.HI
        lo = self.src(w, o[1]).astype(np.uint64)
        sh = self.src(w, o[2]).astype(np.uint64) & np.uint64(31 if "W" not in m else 31)
        hi = self.src(w, o[3]).astype(np.uint64)
        if "R" in m:
            if "HI" in m:
                if "S32" in m:
                    v = hi.astype(U32).view(np.int32).astype(np.int64) >> sh.astype(np.int64)
                    res = (v & MASK32).astype(U32)
                else:
                    res = ((hi >> sh) & np.uint64(MASK32)).astype(U32)
            else:
                x = lo | (hi << np.uint64(32))
                res = ((x >> sh) & np.uint64(MASK32)).astype(U32)
        else:
            if "HI" in m:
                x = lo | (hi << np.uint64(32))
                res = (((x << sh) >> np.uint64(32)) & np.uint64(MASK32)).astype(U32)
            else:
                res = ((lo << sh) & np.uint64(MASK32)).astype(U32)
        self.setr(w, o[0], res, g)

    def op_SHL(self, w, m, o, g, mask, ins):
        a = self.src(w, o[1]).astype(np.uint64)
        sh = self.src(w, o[2]).astype(np.uint64)
        self.setr(w, o[0], ((a << sh) & np.uint64(MASK32)).astype(U32), g)

    def op_SHR(self, w, m, o, g, mask, ins):
        a = self.src(w, o[1]).astype(np.uint64)
        sh = self.src(w, o[2]).astype(np.uint64)
        self.setr(w, o[0], ((a >> sh) & np.uint64(MASK32)).astype(U32), g)

    def _cmp(self, cmp, a, b):
        return {"EQ": a == b, "NE": a != b, "LT": a < b, "LE": a <= b, "GT": a > b, "GE": a >= b}[cmp]

    def op_ISETP(self, w, m, o, g, mask, ins):
        cmp = m[0]
        signed = "U32" not in m
        a = self.src(w, o[2])
        b = self.src(w, o[3])
        if signed:
            a, b = a.view(np.int32), b.view(np.int32)
        r = self._cmp(cmp, a, b)
        comb = self.pred_src(w, o[4])
        r = r & comb if "AND" in m else (r | comb if "OR" in m else r ^ comb)
        self.setp(w, o[0], r, g)
        self.setp(w, o[1], ~r & comb if "AND" in m else ~r, g) if o[1] != "PT" else None

    def op_FSETP(self, w, m, o, g, mask, ins):
        cmp = m[0]
        a = self.src(w, o[2], "f")
        b = self.src(w, o[3], "f")
        r = self._cmp(cmp, a, b)
        if cmp == "NE" or cmp.startswith("NAN") or cmp.endswith("U"):
            pass
        comb = self.pred_src(w, o[4])
        r = r & comb if "AND" in m else (r | comb if "OR" in m else r ^ comb)
        self.setp(w, o[0], r, g)
        if o[1] != "PT":
            self.setp(w, o[1], ~r, g)

    def op_SEL(self, w, m, o, g, mask, ins):
        p = self.pred_src(w, o[3])
        self.setr(w, o[0], np.where(p, self.src(w, o[1]), self.src(w, o[2])), g)

    op_FSEL = op_SEL

    def op_VIMNMX(self, w, m, o, g, mask, ins):
        signed = "U32" not in m
        a, b = self.src(w, o[1]), self.src(w, o[2])
        if signed:
            a, b = a.view(np.int32), b.view(np.int32)
        mn = self.pred_src(w, o[3])
        res = np.where(mn, np.minimum(a, b), np.maximum(a, b))
        self.setr(w, o[0], res.astype(np.int64).astype(np.uint64).astype(U32) if signed else res, g)

    op_IMNMX = op_VIMNMX

    def op_POPC(self, w, m, o, g, mask, ins):
        a = self.src(w, o[1])
        self.setr(w, o[0], np.array([bin(int(x)).count("1") for x in a], U32), g)

    def op_FLO(self, w, m, o, g, mask, ins):
        raise NotImplementedError(ins.text)

    # ------------------------------------------------------------ float
    def op_FADD(self, w, m, o, g, mask, ins):
        self.setf(w, o[0], self.src(w, o[1], "f") + self.src(w, o[2], "f"), g)

    def op_FMUL(self, w, m, o, g, mask, ins):
        self.setf(w, o[0], self.src(w, o[1], "f") * self.src(w, o[2], "f"), g)

    def op_FFMA(self, w, m, o, g, mask, ins):
        self.setf(w, o[0], self.src(w, o[1], "f") * self.src(w, o[2], "f") + self.src(w, o[3], "f"), g)

    def op_FMNMX(self, w, m, o, g, mask, ins):
        a, b = self.src(w, o[1], "f"), self.src(w, o[2], "f")
        mn = self.pred_src(w, o[3])
        self.setf(w, o[0], np.where(mn, np.fmin(a, b), np.fmax(a, b)), g)

    def op_MUFU(self, w, m, o, g, mask, ins):
        x = self.src(w, o[1], "f")
        with np.errstate(all="ignore"):
            if m[0] == "EX2":
                y = np.exp2(rn32(x).astype(np.float64))
            elif m[0] == "RCP":
                y = 1.0 / x
            elif m[0] == "RSQ":
                y = 1.0 / np.sqrt(x)
            elif m[0] == "LG2":
                y = np.log2(x)
            elif m[0] == "SQRT":
                y = np.sqrt(x)
            elif m[0] == "TANH":
                y = np.tanh(x)
            else:
                raise NotImplementedError(ins.text)
        self.setf(w, o[0], y, g)

    def op_I2FP(self, w, m, o, g, mask, ins):
        a = self.src(w, o[1])
        v = a.view(np.int32).astype(np.float64) if "S32" in m else a.astype(np.float64)
        self.setf(w, o[0], v, g)

    def op_I2F(self, w, m, o, g, mask, ins):
        self.op_I2FP(w, m, o, g, mask, ins)

    def op_F2I(self, w, m, o, g, mask, ins):
        x = self.src(w, o[1], "f")
        # The rounding mode is TRUNC, FLOOR, CEIL or none (nearest even);
        # .NTZ is not one: F2I.NTZ (S_F2I_S32_RN) rounds to nearest and
        # F2I.TRUNC.NTZ differs from it only in the rounding field.
        if "TRUNC" in m:
            v = np.trunc(x)
        elif "FLOOR" in m:
            v = np.floor(x)
        elif "CEIL" in m:
            v = np.ceil(x)
        else:
            v = np.rint(x)
        if "U32" in m:
            v = np.clip(np.nan_to_num(v), 0, MASK32)
        else:
            v = np.clip(np.nan_to_num(v), -2 ** 31, 2 ** 31 - 1)
        self.setr(w, o[0], (v.astype(np.int64) & MASK32).astype(U32), g)

    def op_F2FP(self, w, m, o, g, mask, ins):
        # F2FP.F16.F32.PACK_AB Rd, Ra, Rb: hi = Ra, lo = Rb
        assert m == ["PACK_AB"] or ("F16" in m and "PACK_AB" in m), ins.text
        a = self.src(w, o[1], "f").astype(np.float32).astype(np.float16)
        b = self.src(w, o[2], "f").astype(np.float32).astype(np.float16)
        self.setr(w, o[0], pack16(b, a), g)

    def op_F2F(self, w, m, o, g, mask, ins):
        raise NotImplementedError(ins.text)

    def h2src(self, w, tok):
        """FP16x2 operand -> (lo, hi) float64 arrays; handles -, .H0_H0, .H1_H1, .F32, imms."""
        t = tok
        neg = False
        if t.startswith("-"):
            neg, t = True, t[1:]
        swz = None
        mm = re.fullmatch(r"(R\d+|RZ)\.(H0_H0|H1_H1|F32)", t)
        if mm:
            t, swz = mm[1], mm[2]
        if re.fullmatch(r"R\d+|RZ", t):
            v = self.src(w, t)
            lo, hi = f16lo(v).astype(np.float64), f16hi(v).astype(np.float64)
        elif t.startswith("0x"):
            v = np.full(WARP, int(t, 16), U32)
            lo, hi = f16lo(v).astype(np.float64), f16hi(v).astype(np.float64)
        else:
            vals = [float(x) for x in t.split(",")] if "," in t else [float(t)] * 2
            lo, hi = np.full(WARP, vals[0]), np.full(WARP, vals[-1])
        if swz == "H0_H0":
            hi = lo
        elif swz == "H1_H1":
            lo = hi
        elif swz == "F32":
            x = f32(self.src(w, t)).astype(np.float64)
            lo = hi = x
        if neg:
            lo, hi = -lo, -hi
        return lo, hi

    def op_HADD2(self, w, m, o, g, mask, ins):
        alo, ahi = self.h2src(w, o[1])
        blo, bhi = self.h2src(w, o[2])
        if "F32" in m:
            self.setf(w, o[0], alo + blo, g)
            return
        self.setr(w, o[0], pack16((alo + blo).astype(np.float16), (ahi + bhi).astype(np.float16)), g)

    def op_HMUL2(self, w, m, o, g, mask, ins):
        alo, ahi = self.h2src(w, o[1])
        blo, bhi = self.h2src(w, o[2])
        self.setr(w, o[0], pack16((alo * blo).astype(np.float16), (ahi * bhi).astype(np.float16)), g)

    def op_HFMA2(self, w, m, o, g, mask, ins):
        alo, ahi = self.h2src(w, o[1])
        blo, bhi = self.h2src(w, o[2])
        clo, chi = self.h2src(w, o[3])
        if "MMA" in m:
            pass
        self.setr(w, o[0], pack16((alo * blo + clo).astype(np.float16), (ahi * bhi + chi).astype(np.float16)), g)

    # ------------------------------------------------------------ memory
    def _width(self, m):
        for k, n in (("128", 16), ("64", 8), ("U8", 1), ("S8", 1), ("U16", 2), ("S16", 2)):
            if k in m:
                return n, k
        return 4, ""

    def op_LDG(self, w, m, o, g, mask, ins):
        n, kind = self._width(m)
        a = self.addr(w, o[1])
        d = int(o[0][1:]) if o[0] != "RZ" else None
        for lane in np.nonzero(g)[0]:
            va = int(a[lane])
            if va % n:
                raise RuntimeError(f"misaligned LDG {va:#x}")
            raw = self.mem.read(va, n)
            self._ld_lane(w, d, lane, raw, kind, n)

    def _ld_lane(self, w, d, lane, raw, kind, n):
        if d is None:
            return
        if n >= 4:
            for i in range(n // 4):
                w.r[d + i, lane] = struct.unpack_from("<I", raw, 4 * i)[0]
        else:
            v = int.from_bytes(raw, "little", signed=kind.startswith("S"))
            w.r[d, lane] = v & MASK32

    def op_STG(self, w, m, o, g, mask, ins):
        n, kind = self._width(m)
        a = self.addr(w, o[0])
        s = int(o[1][1:]) if o[1] != "RZ" else None
        for lane in np.nonzero(g)[0]:
            va = int(a[lane])
            if va % n:
                raise RuntimeError(f"misaligned STG {va:#x}")
            self.mem.write(va, self._st_bytes(w, s, lane, n))

    def _st_bytes(self, w, s, lane, n):
        if s is None:
            return bytes(n)
        if n >= 4:
            return b"".join(struct.pack("<I", int(w.r[s + i, lane])) for i in range(n // 4))
        return int(w.r[s, lane] & ((1 << (8 * n)) - 1)).to_bytes(n, "little")

    def op_LDS(self, w, m, o, g, mask, ins):
        n, kind = self._width(m)
        a = self.addr(w, o[1])
        d = int(o[0][1:])
        for lane in np.nonzero(g)[0]:
            sa = int(a[lane]) & 0xFFFFFF
            if sa % n or sa + n > len(self.smem):
                raise RuntimeError(f"bad LDS {sa:#x}")
            self._ld_lane(w, d, lane, bytes(self.smem[sa:sa + n]), kind, n)

    def op_STS(self, w, m, o, g, mask, ins):
        n, kind = self._width(m)
        a = self.addr(w, o[0])
        s = int(o[1][1:]) if o[1] != "RZ" else None
        for lane in np.nonzero(g)[0]:
            sa = int(a[lane]) & 0xFFFFFF
            if sa % n or sa + n > len(self.smem):
                raise RuntimeError(f"bad STS {sa:#x}")
            self.smem[sa:sa + n] = self._st_bytes(w, s, lane, n)

    def op_LDSM(self, w, m, o, g, mask, ins):
        # LDSM.16.M88.{1,2,4} Rd, [addr]: lane l gives row (l & 7) of matrix l >> 3.
        # .MT88 (ldmatrix .trans): lane t gets elements [2 (t & 3)][t >> 2] (low half)
        # and [2 (t & 3) + 1][t >> 2] (high half) of each 8 x 8 matrix.
        assert g.all() or (g == w.live).all(), "LDSM needs the full warp"
        cnt = int(m[-1])
        trans = "MT88" in m
        a = self.addr(w, o[1])
        d = int(o[0][1:])
        for i in range(cnt):
            for lane in range(WARP):
                if trans:
                    r0 = 2 * (lane & 3)
                    col = lane >> 2
                    lo = struct.unpack_from("<H", self.smem, (int(a[8 * i + r0]) & 0xFFFFFF) + 2 * col)[0]
                    hi = struct.unpack_from("<H", self.smem, (int(a[8 * i + r0 + 1]) & 0xFFFFFF) + 2 * col)[0]
                    w.r[d + i, lane] = lo | (hi << 16)
                    continue
                row = lane >> 2
                sa = int(a[8 * i + row]) & 0xFFFFFF
                off = sa + 4 * (lane & 3)
                w.r[d + i, lane] = struct.unpack_from("<I", self.smem, off)[0]

    def op_ATOMG(self, w, m, o, g, mask, ins):
        # ATOMG.E.INC.STRONG.GPU PT, Rd, desc[][Ra.64], Rb  (INC: old >= b ? 0 : old + 1)
        ops = [t for t in o if t not in ("PT",)]
        d, at, b = ops[0], ops[1], self.src(w, ops[2])
        a = self.addr(w, at)
        for lane in np.nonzero(g)[0]:
            va = int(a[lane])
            old = struct.unpack("<I", self.mem.read(va, 4))[0]
            if "INC" in m:
                new = 0 if old >= int(b[lane]) else old + 1
            elif "ADD" in m:
                new = (old + int(b[lane])) & MASK32
            elif "EXCH" in m:
                new = int(b[lane])
            else:
                raise NotImplementedError(ins.text)
            self.mem.write(va, struct.pack("<I", new))
            if d != "RZ":
                w.r[int(d[1:]), lane] = old

    def op_RED(self, w, m, o, g, mask, ins):
        a = self.addr(w, o[0])
        b = self.src(w, o[1])
        for lane in np.nonzero(g)[0]:
            va = int(a[lane])
            if "F32" in m:
                old = struct.unpack("<f", self.mem.read(va, 4))[0]
                new = np.float32(np.float64(old) + np.float64(f32(b[lane])))
                self.mem.write(va, struct.pack("<f", new))
            else:
                old = struct.unpack("<I", self.mem.read(va, 4))[0]
                self.mem.write(va, struct.pack("<I", (old + int(b[lane])) & MASK32))

    def op_SHFL(self, w, m, o, g, mask, ins):
        # SHFL.BFLY PT, Rd, Ra, lanemask, clamp
        ops = [t for t in o if t != "PT"]
        d, a = ops[0], self.src(w, ops[1])
        lm = self.src(w, ops[2])
        lane = np.arange(WARP)
        if m[0] == "BFLY":
            srcl = lane ^ lm.astype(np.int64)
        elif m[0] == "IDX":
            srcl = lm.astype(np.int64) & 31
        elif m[0] == "DOWN":
            srcl = lane + lm.astype(np.int64)
            srcl = np.where(srcl > 31, lane, srcl)
        elif m[0] == "UP":
            srcl = lane - lm.astype(np.int64)
            srcl = np.where(srcl < 0, lane, srcl)
        else:
            raise NotImplementedError(ins.text)
        self.setr(w, d, a[srcl & 31], g)

    def op_VOTE(self, w, m, o, g, mask, ins):
        # VOTE.ANY Rd, Pd, Ps: Rd = ballot of Ps over the executing lanes, Pd = any.
        if m[0] != "ANY":
            raise NotImplementedError(ins.text)
        ps = self.pred_src(w, o[2]) & g
        ballot = 0
        for lane in np.nonzero(ps)[0]:
            ballot |= 1 << int(lane)
        if o[0] != "RZ":
            self.setr(w, o[0], np.full(WARP, ballot, U32), g)
        if o[1] != "PT":
            self.setp(w, o[1], np.full(WARP, ballot != 0), g)

    # ------------------------------------------------------------ tensor cores
    def op_HMMA(self, w, m, o, g, mask, ins):
        assert "16816" in m and "F32" in m, ins.text
        assert g[w.live].all(), "HMMA needs the full warp"
        d, a, b, c = (int(t.split(".")[0][1:]) if t != "RZ" else None for t in o)
        A = np.zeros((16, 16))
        B = np.zeros((16, 8))
        C = np.zeros((16, 8))
        for lane in range(WARP):
            gq, t = lane >> 2, lane & 3
            for i, (r, cc) in enumerate([(gq, 2 * t), (gq + 8, 2 * t), (gq, 2 * t + 8), (gq + 8, 2 * t + 8)]):
                v = w.r[a + i, lane]
                A[r, cc], A[r, cc + 1] = f16lo(v), f16hi(v)
            for i, k in enumerate([2 * t, 2 * t + 8]):
                v = w.r[b + i, lane]
                B[k, gq], B[k + 1, gq] = f16lo(v), f16hi(v)
            for i, (r, cc) in enumerate([(gq, 2 * t), (gq, 2 * t + 1), (gq + 8, 2 * t), (gq + 8, 2 * t + 1)]):
                C[r, cc] = f32(w.r[c + i, lane]) if c is not None else 0.0
        D = rn32(A @ B + C)
        for lane in range(WARP):
            gq, t = lane >> 2, lane & 3
            for i, (r, cc) in enumerate([(gq, 2 * t), (gq, 2 * t + 1), (gq + 8, 2 * t), (gq + 8, 2 * t + 1)]):
                w.r[d + i, lane] = u32f(D[r, cc])

    def op_IMMA(self, w, m, o, g, mask, ins):
        assert "16832" in m and "S8" in m, ins.text
        assert g[w.live].all(), "IMMA needs the full warp"
        d, a, b, c = (int(t.split(".")[0][1:]) if t != "RZ" else None for t in o)
        A = np.zeros((16, 32), np.int64)
        B = np.zeros((32, 8), np.int64)
        C = np.zeros((16, 8), np.int64)

        def bytes4(v):
            return [((int(v) >> (8 * k)) & 0xFF) - (256 if (int(v) >> (8 * k)) & 0x80 else 0) for k in range(4)]
        for lane in range(WARP):
            gq, t = lane >> 2, lane & 3
            for i, (r, cc) in enumerate([(gq, 4 * t), (gq + 8, 4 * t), (gq, 4 * t + 16), (gq + 8, 4 * t + 16)]):
                A[r, cc:cc + 4] = bytes4(w.r[a + i, lane])
            for i, k in enumerate([4 * t, 4 * t + 16]):
                B[k:k + 4, gq] = bytes4(w.r[b + i, lane])
            for i, (r, cc) in enumerate([(gq, 2 * t), (gq, 2 * t + 1), (gq + 8, 2 * t), (gq + 8, 2 * t + 1)]):
                C[r, cc] = int(w.r[c + i, lane].view(np.int32)) if c is not None else 0
        D = A @ B + C
        for lane in range(WARP):
            gq, t = lane >> 2, lane & 3
            for i, (r, cc) in enumerate([(gq, 2 * t), (gq, 2 * t + 1), (gq + 8, 2 * t), (gq + 8, 2 * t + 1)]):
                w.r[d + i, lane] = int(D[r, cc]) & MASK32
