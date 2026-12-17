"""Functional emulator for the Kepler GK210 (SM37, Tesla K80) code kepler.py decodes.

It runs a kernel's machine code on the CPU and says what each thread computes.
It is for testing kernels without a K80, not a model of the hardware's
timing:

- Every thread of the grid runs, all at once, in NumPy arrays. At each step
  the threads at the lowest program counter run one instruction. Threads that
  branch apart run their paths one after the other and join again where their
  paths meet, as code with structured control flow does on the GPU.
- SSY sets a reconvergence point. An instruction with the .S flag (bit 22)
  runs, then parks its lanes at their most recent reconvergence point:
  ptxas ends if/else arms and loop breaks this way (ICMP.EQ.S, NOP.S).
  A warp's participating lanes resume together once they arrive or exit.
- The schedule bytes in the control words are not read. Their meaning was
  never published (see README.md), so the emulator cannot find a missing
  stall or barrier. Kernels copy ptxas's schedule bytes for that reason.
- Values: integer
  arithmetic exactly, FP32 arithmetic rounded to nearest even (FFMA fused),
  NaN results as 0x7fffffff, .FTZ flushing denormal inputs and results.
  MUFU computes its function exactly and flushes denormals; the hardware's
  approximations differ in the last bits. RRO passes its operand to MUFU
  unchanged.
- BAR.SYNC holds a block's threads until every thread of the block that has
  not exited is waiting at it. Threads may skip a barrier by exiting.
- What the hardware leaves undefined stops the run with EmulatorError instead
  of picking a value: reading a register no instruction wrote, SHFL from a
  thread that is not active, threads of one block waiting at different
  barriers, unaligned or out-of-bounds memory accesses, and any instruction
  or modifier the emulator does not model.

test_kepler_emu.py checks the emulator against code ptxas 11.4 compiles from
PTX, whose meaning is documented, so a mistake in either shows up as a
difference from NumPy.
"""
from dataclasses import dataclass, field
import re
import struct

import numpy as np

from isa import SPECIAL
import kepler

WARP = 32
RZ = 255
PT = 7
MASK32 = 0xffffffff
CANONICAL_NAN = 0x7fffffff

# Constant bank 0 on Kepler, as ptxas reads it (sm37_reference.ptx and
# test_kepler_emu.py): block size, grid size, the stack top loaded into R1,
# and the kernel parameters.
CB_NTID = 0x28
CB_NCTAID = 0x34
CB_STACK = 0x44
CB_PARAMS = 0x140


class EmulatorError(Exception):
    pass


# ---------------------------------------------------------------- memory

class Memory:
    """Global memory: one buffer at a base address. The default base puts the
    first 16 KiB below a 4 GiB boundary and the rest above it, so 64-bit
    address arithmetic that drops a carry reads or writes the wrong place."""

    def __init__(self, size=1 << 24, base=0x3_ffff_c000):
        self.base = base
        self.data = np.zeros(size, np.uint8)
        self.top = 0

    def alloc(self, nbytes, align=256):
        start = -(-self.top // align) * align
        if start + nbytes > len(self.data):
            raise EmulatorError(f"out of emulated memory ({nbytes} bytes)")
        self.top = start + nbytes
        return self.base + start

    def put(self, data, align=256):
        """Allocate and fill; returns the device address."""
        raw = np.frombuffer(memoryview(np.ascontiguousarray(data)).cast("B"), np.uint8)
        addr = self.alloc(len(raw), align)
        self.data[addr - self.base:addr - self.base + len(raw)] = raw
        return addr

    def get(self, addr, dtype, count):
        dtype = np.dtype(dtype)
        start = addr - self.base
        return self.data[start:start + dtype.itemsize * count].view(dtype).copy()

    def offsets(self, addrs, size, what):
        addrs = np.asarray(addrs, np.uint64)
        if (addrs % np.uint64(size)).any():
            bad = addrs[addrs % np.uint64(size) != 0][0]
            raise EmulatorError(f"{what}: unaligned {size}-byte access at {int(bad):#x}")
        # Addresses below the base wrap to large values and fail the bound.
        off = addrs - np.uint64(self.base)
        out = (off > np.uint64(self.top)) | (off + np.uint64(size) > np.uint64(self.top))
        if out.any():
            raise EmulatorError(f"{what}: {size}-byte access at {int(addrs[out][0]):#x}"
                                " is outside allocated memory")
        return off.astype(np.int64)

    def load(self, addrs, size, what):
        off = self.offsets(addrs, size, what)
        return self.data[off[:, None] + np.arange(size)]

    def store(self, addrs, raw, what):
        off = self.offsets(addrs, raw.shape[1], what)
        self.data[off[:, None] + np.arange(raw.shape[1])] = raw


# ---------------------------------------------------------------- operands

@dataclass
class Operand:
    kind: str                 # reg, pred, const, imm, mem, special
    n: int = 0                # register, predicate, immediate or special number
    bank: int = 0
    off: int = 0              # constant or memory byte offset
    neg: bool = False
    abs: bool = False
    inv: bool = False         # ~ (LOP)
    cc: bool = False          # destination .CC
    byte: int = 0             # .B1 to .B3 (I2F)
    half: int = 0             # .H1 (F2F): the high 16 bits


REG = re.compile(r"(RZ|R\d+)(\.CC|\.B[0-3]|\.H1)?$")
PRED = re.compile(r"(!?)(PT|P[0-6])$")
CONST = re.compile(r"c\[(0x[0-9a-f]+)\]\[(-?0x[0-9a-f]+)\]$")
MEM = re.compile(r"\[(RZ|R\d+)?([+-]?0x[0-9a-f]+)?\]$")
IMM = re.compile(r"-?0x[0-9a-f]+$")


def parse_operand(text):
    t = text.strip()
    if IMM.match(t):
        return Operand("imm", int(t, 16))
    m = PRED.match(t)
    if m:
        return Operand("pred", 7 if m[2] == "PT" else int(m[2][1:]), neg=m[1] == "!")
    if t.startswith("SR_"):
        return Operand("special", next(n for n, name in SPECIAL.items() if name == t))
    m = MEM.match(t)
    if m and t.startswith("["):
        reg = RZ if m[1] in (None, "RZ") else int(m[1][1:])
        return Operand("mem", reg, off=int(m[2], 16) if m[2] else 0)
    op = Operand("reg")
    if t.startswith("-"):
        op.neg, t = True, t[1:]
    if t.startswith("~"):
        op.inv, t = True, t[1:]
    if t.startswith("|") and t.endswith("|"):
        op.abs, t = True, t[1:-1]
    m = CONST.match(t)
    if m:
        op.kind, op.bank, op.off = "const", int(m[1], 16), int(m[2], 16)
        return op
    m = REG.match(t)
    if not m:
        raise EmulatorError(f"cannot read operand {text!r}")
    op.n = RZ if m[1] == "RZ" else int(m[1][1:])
    op.cc = m[2] == ".CC"
    op.byte = int(m[2][2]) if m[2] and m[2].startswith(".B") else 0
    op.half = 1 if m[2] == ".H1" else 0
    return op


@dataclass
class Op:
    pc: int
    text: str
    name: str
    parts: list
    root: str
    guard: int
    operands: list = field(default_factory=list)
    sync: bool = False        # the .S flag

    @classmethod
    def from_instruction(cls, inst):
        text = inst.text().split(" | sched=")[0]
        body = text.split(" ", 1)[1] if text.startswith("@") else text
        name, _, rest = body.partition(" ")
        parts = name.split(".")
        sync = len(parts) > 1 and parts[-1] == "S"   # [.S:22] is always last
        if sync:
            parts = parts[:-1]
        operands = [parse_operand(t) for t in rest.split(", ")] if rest else []
        return cls(inst.pc, text, ".".join(parts), parts, parts[0], inst.guard, operands, sync)


# ---------------------------------------------------------------- FP32 helpers

def as_f32(u):
    return np.asarray(u, np.uint32).view(np.float32)


def as_u32(f):
    return np.asarray(f, np.float32).view(np.uint32)


def flush(u):
    """Denormal FP32 (as bits) to zero of the same sign."""
    u = np.asarray(u, np.uint32)
    denormal = (u & 0x7f800000 == 0) & (u & 0x7fffff != 0)
    return np.where(denormal, u & 0x80000000, u).astype(np.uint32)


def canonical(u):
    u = np.asarray(u, np.uint32)
    nan = (u & 0x7f800000 == 0x7f800000) & (u & 0x7fffff != 0)
    return np.where(nan, np.uint32(CANONICAL_NAN), u).astype(np.uint32)


def round_f32(x):
    """float64 values to FP32 bits, rounding to nearest even."""
    with np.errstate(over="ignore", invalid="ignore"):
        return as_u32(np.asarray(x, np.float64).astype(np.float32))


def fma_f32(a, b, c):
    """a * b + c for FP32 bits, rounded once. a * b is exact in float64; the sum
    is rounded to odd in float64, which then rounds to FP32 as one rounding."""
    with np.errstate(over="ignore", invalid="ignore"):
        a64, b64, c64 = (as_f32(v).astype(np.float64) for v in (a, b, c))
        p = a64 * b64
        s = p + c64
        bb = s - p
        e = (p - (s - bb)) + (c64 - bb)
        even = (s.view(np.uint64) & np.uint64(1)) == 0
        fix = np.isfinite(s) & (e != 0) & even
        s = np.where(fix, np.nextafter(s, np.where(e > 0, np.inf, -np.inf)), s)
    return round_f32(s)


# ---------------------------------------------------------------- the machine

@dataclass
class Launch:
    grid: tuple
    block: tuple
    threads: int
    per_block: int
    tid: np.ndarray
    ctaid: np.ndarray
    lane: np.ndarray
    warp_base: np.ndarray
    cta: np.ndarray


class Emulator:
    def __init__(self, memory=None, check_uninitialized=True):
        self.mem = memory or Memory()
        self.check_uninitialized = check_uninitialized
        self.stats = {}

    # ---- program

    def _op(self, pc):
        op = self.ops.get(pc)
        if op is None:
            if pc % 64 == 0 or not 0 <= pc < len(self.code):
                raise EmulatorError(f"{pc:#x}: execution left the code")
            group = pc - pc % 64
            scheds = kepler.schedules(int.from_bytes(self.code[group:group + 8], "little"))
            word = int.from_bytes(self.code[pc:pc + 8], "little")
            try:
                inst = kepler.decode(word, pc, scheds[pc % 64 // 8 - 1])
            except ValueError as e:
                raise EmulatorError(str(e)) from None
            op = self.ops[pc] = Op.from_instruction(inst)
            if op.root not in HANDLERS:
                raise EmulatorError(f"{pc:#x}: {op.text}: not modelled")
        return op

    @staticmethod
    def _next(pc):
        pc = pc + 8
        return pc + 8 if pc % 64 == 0 else pc

    # ---- registers, predicates, constants

    def reg(self, n, ix, op):
        if self.check_uninitialized and n != RZ:
            missing = ~self.defined[n, ix]
            if missing.any():
                raise EmulatorError(f"{op.pc:#x}: {op.text}: R{n} is read before it is written"
                                    f" (thread {int(ix[missing][0])})")
        return self.R[n, ix]

    def set_reg(self, n, ix, value):
        if n != RZ:
            self.R[n, ix] = np.asarray(value).astype(np.uint32)
            self.defined[n, ix] = True

    def pred(self, operand, ix):
        p = self.P[operand.n, ix]
        return ~p if operand.neg else p

    def set_pred(self, n, ix, value):
        if n != PT:
            self.P[n, ix] = value

    def const(self, bank, off, op):
        data = self.banks.get(bank)
        if data is None or not 0 <= off <= len(data) - 4 or off % 4:
            raise EmulatorError(f"{op.pc:#x}: {op.text}: c[{bank:#x}][{off:#x}] is not loaded")
        return struct.unpack_from("<I", data, off)[0]

    def value(self, operand, ix, op):
        """A source operand as 32-bit integers, before any modifier."""
        if operand.kind == "reg":
            v = self.reg(operand.n, ix, op)
        elif operand.kind == "const":
            v = np.full(len(ix), self.const(operand.bank, operand.off, op), np.uint32)
        elif operand.kind == "imm":
            v = np.full(len(ix), operand.n & MASK32, np.uint32)
        else:
            raise EmulatorError(f"{op.pc:#x}: {op.text}: unexpected operand")
        if operand.byte and operand.kind != "reg":
            raise EmulatorError(f"{op.pc:#x}: {op.text}: byte select on a non-register")
        return v

    def fvalue(self, operand, ix, op, ftz=False):
        """A source operand as FP32 bits, with -, |...| and .FTZ applied."""
        u = self.value(operand, ix, op)
        if ftz:
            u = flush(u)
        if operand.abs:
            u = u & np.uint32(0x7fffffff)
        if operand.neg:
            u = u ^ np.uint32(0x80000000)
        return u

    def ivalue(self, operand, ix, op):
        u = self.value(operand, ix, op)
        return ~u if operand.inv else u

    # ---- running

    def run(self, code, grid, block, params=b"", shared=0, banks=None, entry=0,
            max_steps=2_000_000):
        """Run one kernel. code holds whole 64-byte groups; entry is the byte
        offset of the kernel's first group. params are the kernel parameter
        bytes (constant bank 0 from 0x140); banks adds other constant banks."""
        grid = tuple(grid) + (1,) * (3 - len(grid))
        block = tuple(block) + (1,) * (3 - len(block))
        if entry % 64 or len(code) % 64:
            raise EmulatorError("code and entry must be in 64-byte groups")
        self.code, self.ops = bytes(code), {}
        cb0 = bytearray(CB_PARAMS + len(params))
        struct.pack_into("<3I", cb0, CB_NTID, *block)
        struct.pack_into("<3I", cb0, CB_NCTAID, *grid)
        struct.pack_into("<I", cb0, CB_STACK, 0)
        cb0[CB_PARAMS:] = params
        self.banks = {0: bytes(cb0), **(banks or {})}

        per_block = block[0] * block[1] * block[2]
        blocks = grid[0] * grid[1] * grid[2]
        T = per_block * blocks
        t = np.arange(T)
        cta, local = t // per_block, t % per_block
        self.launch = Launch(grid, block, T, per_block,
                             np.stack([local % block[0], local // block[0] % block[1],
                                       local // (block[0] * block[1])]).astype(np.uint32),
                             np.stack([cta % grid[0], cta // grid[0] % grid[1],
                                       cta // (grid[0] * grid[1])]).astype(np.uint32),
                             (local % WARP).astype(np.uint32), t - local % WARP, cta)
        self.R = np.zeros((256, T), np.uint32)
        self.defined = np.zeros((256, T), bool)
        self.defined[RZ] = True
        self.P = np.zeros((8, T), bool)
        self.P[PT] = True
        self.CC = np.zeros(T, bool)
        self.shared = np.zeros((blocks, shared), np.uint8)
        self.shared_size = shared
        self.pc = np.full(T, entry + 8, np.int64)
        self.live = np.ones(T, bool)
        self.waiting = np.zeros(T, bool)     # at a BAR.SYNC
        self.sync_stack = np.zeros((T, 16), np.int64)  # dynamic frame IDs
        self.sync_depth = np.zeros(T, np.int64)
        self.sync_wait = np.zeros(T, np.int64)        # frame a lane has joined, or 0
        self.sync_frames = {}                       # frame -> (target, participants)
        self.next_sync_frame = 1
        self.blocks = blocks
        self.stats = {"steps": 0, "warp_instructions": 0}

        while self.live.any():
            self.stats["steps"] += 1
            if self.stats["steps"] > max_steps:
                raise EmulatorError(f"no exit after {max_steps} steps")
            runnable = self.live & ~self.waiting & (self.sync_wait == 0)
            if not runnable.any():
                if self.sync_wait.any():
                    raise EmulatorError("barrier or warp reconvergence cannot complete")
                raise EmulatorError("every thread is waiting at a barrier that cannot complete")
            cur = int(self.pc[runnable].min())
            at = np.nonzero(runnable & (self.pc == cur))[0]
            op = self._op(cur)
            g = op.guard
            take = self.P[g & 7, at]
            ix = at[~take if g & 8 else take]
            self.stats["warp_instructions"] += len(np.unique(self.launch.warp_base[at]))
            self.stats[op.root] = self.stats.get(op.root, 0) + 1
            self.pc[at] = self._next(cur)
            if len(ix):
                HANDLERS[op.root](self, op, ix, at)
                if op.sync:
                    self._sync(op, ix)
        return self.stats

    def _begin_sync(self, op, ix, target):
        depth = self.sync_depth[ix]
        if (depth >= self.sync_stack.shape[1]).any():
            self.fail(op, "reconvergence points nested too deeply")
        warp = self.launch.warp_base[ix]
        parent = np.where(depth > 0, self.sync_stack[ix, depth - 1], 0)
        # Form a fresh frame per warp and parent frame, even when several
        # warps execute the same SSY, or the same warp revisits it in a loop.
        order = np.lexsort((parent, warp))
        warp, parent = warp[order], parent[order]
        split = (warp[1:] != warp[:-1]) | (parent[1:] != parent[:-1])
        for lanes in np.split(ix[order], np.flatnonzero(split) + 1):
            frame = self.next_sync_frame
            self.next_sync_frame += 1
            self.sync_frames[frame] = target, lanes
            self.sync_stack[lanes, self.sync_depth[lanes]] = frame
        self.sync_depth[ix] = depth + 1

    def _sync(self, op, ix):
        depth = self.sync_depth[ix]
        if (depth == 0).any():
            self.fail(op, ".S with no reconvergence point (SSY) set")
        frames = self.sync_stack[ix, depth - 1]
        self.sync_wait[ix] = frames
        self._release_sync(np.unique(frames))

    def _release_sync(self, frames):
        for frame in frames:
            target, participants = self.sync_frames[frame]
            lanes = participants[self.live[participants]]
            if (self.sync_wait[lanes] == frame).all():
                self.pc[lanes] = target
                self.sync_depth[lanes] -= 1
                self.sync_wait[lanes] = 0
                del self.sync_frames[frame]

    # ---- helpers for handlers

    def fail(self, op, why):
        raise EmulatorError(f"{op.pc:#x}: {op.text}: {why}")

    def dest(self, op, ix, value, carry=None):
        d = op.operands[0]
        self.set_reg(d.n, ix, value)
        if d.cc:
            if carry is None:
                self.fail(op, ".CC is not modelled here")
            self.CC[ix] = carry


# ---------------------------------------------------------------- handlers

HANDLERS = {}


def handler(*roots):
    def wrap(fn):
        for r in roots:
            HANDLERS[r] = fn
        return fn
    return wrap


@handler("NOP", "TEXDEPBAR")
def _nothing(emu, op, ix, at):
    pass


@handler("SSY")
def _ssy(emu, op, ix, at):
    target = op.operands[0].n
    if target % 64 == 0:
        target += 8
    emu._begin_sync(op, ix, target)


@handler("EXIT")
def _exit(emu, op, ix, at):
    emu.live[ix] = False
    stack = emu.sync_stack[ix]
    frames = stack[np.arange(stack.shape[1]) < emu.sync_depth[ix, None]]
    emu._release_sync(np.unique(frames))
    _release(emu)


def _release(emu):
    """Let blocks whose remaining threads all wait at a barrier go on."""
    L = emu.launch
    if not emu.waiting.any():
        return
    running = np.bincount(L.cta[emu.live & ~emu.waiting], minlength=emu.blocks)
    held = emu.live & emu.waiting
    ready = (running == 0)[L.cta] & held
    if not ready.any():
        return
    lo = np.full(emu.blocks, np.iinfo(np.int64).max)
    hi = np.full(emu.blocks, -1)
    np.minimum.at(lo, L.cta[ready], emu.pc[ready])
    np.maximum.at(hi, L.cta[ready], emu.pc[ready])
    split = (lo != hi) & (hi >= 0)
    if split.any():
        c = int(np.nonzero(split)[0][0])
        raise EmulatorError(f"threads of block {c} wait at different barriers"
                            f" ({int(lo[c]):#x} and {int(hi[c]):#x})")
    emu.waiting[ready] = False
    emu.pc[ready] = emu.pc[ready] + 8
    emu.pc[ready] += (emu.pc[ready] % 64 == 0) * 8


@handler("BRA")
def _bra(emu, op, ix, at):
    target = op.operands[0].n
    if target % 64 == 0:
        target += 8   # a group's address: run its first instruction
    emu.pc[ix] = target


@handler("BAR")
def _bar(emu, op, ix, at):
    if op.name != "BAR.SYNC" or op.operands[0].n != 0 or op.guard != PT:
        emu.fail(op, "only an unconditional BAR.SYNC 0x0 is modelled")
    emu.pc[ix] = op.pc          # stay here until the block is released
    emu.waiting[ix] = True
    _release(emu)


@handler("MOV", "MOV32I")
def _mov(emu, op, ix, at):
    emu.dest(op, ix, emu.value(op.operands[1], ix, op))


@handler("S2R")
def _s2r(emu, op, ix, at):
    code = op.operands[1].n
    L = emu.launch
    if code == 0:
        v = L.lane[ix]
    elif 0x21 <= code <= 0x23:
        v = L.tid[code - 0x21, ix]
    elif 0x25 <= code <= 0x27:
        v = L.ctaid[code - 0x25, ix]
    else:
        emu.fail(op, "special register not modelled")
    emu.dest(op, ix, v)


@handler("SEL")
def _sel(emu, op, ix, at):
    _, a, b, p = op.operands
    emu.dest(op, ix, np.where(emu.pred(p, ix), emu.value(a, ix, op), emu.value(b, ix, op)))


def _add(emu, op, ix, a_val, b_val, x):
    cin = emu.CC[ix].astype(np.uint64) if x else np.uint64(0)
    s = a_val.astype(np.uint64) + b_val.astype(np.uint64) + cin
    return (s & MASK32).astype(np.uint32), (s >> np.uint64(32)).astype(bool)


@handler("IADD", "ISUB", "IADD32I")
def _iadd(emu, op, ix, at):
    """D = A + B. nvdisasm spells A + -B as ISUB A, B (also ISUB c, A for
    c - A). A negated source adds its complement plus one, or plus the
    carry when extending (.X)."""
    d, a, b = op.operands
    x = "X" in op.parts[1:]
    neg_b = b.neg or op.root == "ISUB"
    if a.neg and neg_b:
        emu.fail(op, "both sources negated (.PO) is not modelled")
    av, bv = emu.value(a, ix, op), emu.value(b, ix, op)
    if a.neg:
        av = ~av
    if neg_b:
        bv = ~bv
    if x:
        cin = emu.CC[ix].astype(np.uint64)
    else:
        cin = np.uint64(1 if a.neg or neg_b else 0)
    s = av.astype(np.uint64) + bv.astype(np.uint64) + cin
    emu.dest(op, ix, (s & MASK32).astype(np.uint32), (s >> np.uint64(32)).astype(bool))


@handler("ISCADD")
def _iscadd(emu, op, ix, at):
    d, a, b, h = op.operands
    shifted = (emu.value(a, ix, op).astype(np.uint64) << np.uint64(h.n)) & np.uint64(MASK32)
    emu.dest(op, ix, *_add(emu, op, ix, shifted, emu.value(b, ix, op), False))


def _product(op, a, b, signed):
    if signed:
        return a.view(np.int32).astype(np.int64) * b.view(np.int32).astype(np.int64)
    return (a.astype(np.uint64) * b.astype(np.uint64)).view(np.int64)


def _part(p, hi):
    return ((p >> 32) if hi else p).astype(np.uint64) & np.uint64(MASK32)


@handler("IMAD")
def _imad(emu, op, ix, at):
    """D = A * B + C, the low or (.HI) high half of the product. -A negates
    the product; -C adds C's complement plus one (plus the carry with .X)."""
    d, a, b, c = op.operands
    signed, hi, x = "U32" not in op.parts, "HI" in op.parts, "X" in op.parts
    p = _product(op, emu.value(a, ix, op), emu.value(b, ix, op), signed)
    if a.neg:
        p = -p
    part = _part(p, hi)
    cv = emu.value(c, ix, op)
    if c.neg:
        cv = ~cv
        cin = emu.CC[ix].astype(np.uint64) if x else np.uint64(1)
    else:
        cin = emu.CC[ix].astype(np.uint64) if x else np.uint64(0)
    s = part + cv.astype(np.uint64) + cin
    emu.dest(op, ix, (s & MASK32).astype(np.uint32), (s >> np.uint64(32)).astype(bool))


@handler("IMUL", "IMUL32I")
def _imul(emu, op, ix, at):
    d, a, b = op.operands
    signed, hi = "U32" not in op.parts, "HI" in op.parts
    p = _part(_product(op, emu.value(a, ix, op), emu.value(b, ix, op), signed), hi)
    emu.dest(op, ix, p.astype(np.uint32))


@handler("LOP", "LOP32I")
def _lop(emu, op, ix, at):
    d, a, b = op.operands
    kind = op.parts[1]
    av, bv = emu.ivalue(a, ix, op), emu.ivalue(b, ix, op)
    v = {"AND": lambda: av & bv, "OR": lambda: av | bv, "XOR": lambda: av ^ bv,
         "PASS_B": lambda: bv}[kind]()
    emu.dest(op, ix, v)


def _shift_amount(v):
    return np.minimum(v.astype(np.uint64), np.uint64(32))


@handler("SHL")
def _shl(emu, op, ix, at):
    d, a, b = op.operands
    s = _shift_amount(emu.value(b, ix, op))
    v = (emu.value(a, ix, op).astype(np.uint64) << s) & np.uint64(MASK32)
    emu.dest(op, ix, v.astype(np.uint32))


@handler("SHR")
def _shr(emu, op, ix, at):
    d, a, b = op.operands
    s = _shift_amount(emu.value(b, ix, op))
    av = emu.value(a, ix, op)
    if "U32" in op.parts:
        v = (av.astype(np.uint64) >> s).astype(np.uint32)
    else:
        v = (av.view(np.int32).astype(np.int64) >> s.astype(np.int64)).astype(np.uint32)
    emu.dest(op, ix, v)


@handler("SHF")
def _shf(emu, op, ix, at):
    d, a, y, c = op.operands
    wide = (emu.value(c, ix, op).astype(np.uint64) << np.uint64(32)) | emu.value(a, ix, op)
    if y.n >= 32:
        emu.fail(op, "shifts of 32 or more are not modelled")   # clamp or wrap: unchecked
    s = np.uint64(y.n)
    if op.name == "SHF.L":
        v = ((wide << s) >> np.uint64(32)) & np.uint64(MASK32)
    elif op.name == "SHF.R":
        v = (wide >> s) & np.uint64(MASK32)
    else:
        emu.fail(op, "not modelled")
    emu.dest(op, ix, v.astype(np.uint32))


@handler("POPC")
def _popc(emu, op, ix, at):
    d, a, b = op.operands
    v = emu.value(a, ix, op) & emu.value(b, ix, op)
    counts = np.unpackbits(v.astype("<u4").view(np.uint8).reshape(-1, 4), axis=1).sum(axis=1)
    emu.dest(op, ix, counts.astype(np.uint32))


@handler("PRMT")
def _prmt(emu, op, ix, at):
    d, a, sel, c = op.operands
    if op.name != "PRMT":
        emu.fail(op, "PRMT modes are not modelled")
    src = (emu.value(c, ix, op).astype(np.uint64) << np.uint64(32)) | emu.value(a, ix, op)
    s = emu.value(sel, ix, op)
    out = np.zeros(len(ix), np.uint32)
    for k in range(4):
        nib = (s >> np.uint32(4 * k)) & np.uint32(0xf)
        byte = ((src >> (np.uint64(8) * (nib & np.uint32(7)).astype(np.uint64)))
                & np.uint64(0xff)).astype(np.uint32)
        byte = np.where(nib & np.uint32(8), np.where(byte & 0x80, np.uint32(0xff), np.uint32(0)), byte)
        out |= byte << np.uint32(8 * k)
    emu.dest(op, ix, out)


@handler("BFI")
def _bfi(emu, op, ix, at):
    # BFI D, A, B, C: C with A's low bits inserted; B holds the position in
    # bits 0-7 and the width in bits 8-15. Fields that reach past bit 31, and
    # other bits set in B, are not modelled.
    d, a, b, c = op.operands
    ctl = emu.value(b, ix, op)
    pos, width = ctl & np.uint32(0xff), (ctl >> np.uint32(8)) & np.uint32(0xff)
    if (ctl >> np.uint32(16)).any() or (pos + width > 32).any():
        emu.fail(op, "a field past bit 31 is not modelled")
    pos, width = pos.astype(np.uint64), width.astype(np.uint64)
    mask = ((np.uint64(1) << width) - np.uint64(1)) << pos
    v = (emu.value(c, ix, op).astype(np.uint64) & ~mask) | \
        ((emu.value(a, ix, op).astype(np.uint64) << pos) & mask)
    emu.dest(op, ix, v.astype(np.uint32))


@handler("IMNMX")
def _imnmx(emu, op, ix, at):
    d, a, b, p = op.operands
    av, bv = emu.value(a, ix, op), emu.value(b, ix, op)
    if "U32" not in op.parts:
        av, bv = av.view(np.int32), bv.view(np.int32)
    v = np.where(emu.pred(p, ix), np.minimum(av, bv), np.maximum(av, bv))
    emu.dest(op, ix, v.astype(av.dtype).view(np.uint32))


@handler("I2F")
def _i2f(emu, op, ix, at):
    d, b = op.operands
    src = op.parts[-1]
    v = emu.value(b, ix, op) >> np.uint32(8 * b.byte)
    conv = {"S32": lambda: v.view(np.int32), "U32": lambda: v,
            "S16": lambda: (v & np.uint32(0xffff)).astype(np.uint16).view(np.int16),
            "U16": lambda: v & np.uint32(0xffff),
            "S8": lambda: (v & np.uint32(0xff)).astype(np.uint8).view(np.int8),
            "U8": lambda: v & np.uint32(0xff)}.get(src)
    if conv is None or op.parts[1] != "F32":
        emu.fail(op, "conversion not modelled")
    emu.dest(op, ix, round_f32(conv().astype(np.float64)))


@handler("F2I")
def _f2i(emu, op, ix, at):
    d, b = op.operands
    if op.parts[2:] != ["F32", "TRUNC"]:
        emu.fail(op, "conversion not modelled")
    f = as_f32(emu.fvalue(b, ix, op)).astype(np.float64)
    nan = np.isnan(f)
    t = np.trunc(np.where(nan, 0, f))
    if op.parts[1] == "S32":
        v = np.clip(t, -2**31, 2**31 - 1).astype(np.int64).astype(np.uint32)
    elif op.parts[1] == "U32":
        v = np.clip(t, 0, 2**32 - 1).astype(np.uint64).astype(np.uint32)
    else:
        emu.fail(op, "conversion not modelled")
    emu.dest(op, ix, v)


@handler("F2F")
def _f2f(emu, op, ix, at):
    # Only half to float, which is exact. Rounding, .FTZ and .SAT are not
    # modelled: which half denormals .FTZ flushes is unchecked.
    d, b = op.operands
    if op.parts != ["F2F", "F32", "F16"] or d.cc:
        emu.fail(op, "conversion not modelled")
    h = (emu.value(b, ix, op) >> np.uint32(16 * b.half)) & np.uint32(0xffff)
    u = canonical(as_u32(h.astype(np.uint16).view(np.float16).astype(np.float32)))
    if b.abs:
        u = u & np.uint32(0x7fffffff)
    if b.neg:
        u = u ^ np.uint32(0x80000000)
    emu.dest(op, ix, u)


def _fresult(op, u):
    u = canonical(u)
    return flush(u) if "FTZ" in op.parts else u


def _no_cc(emu, op):
    if op.operands[0].cc:
        emu.fail(op, ".CC on FP32 results is not modelled")


@handler("FADD")
def _fadd(emu, op, ix, at):
    _no_cc(emu, op)
    d, a, b = op.operands
    ftz = "FTZ" in op.parts
    one = np.full(len(ix), 0x3f800000, np.uint32)
    emu.dest(op, ix, _fresult(op, fma_f32(emu.fvalue(a, ix, op, ftz), one, emu.fvalue(b, ix, op, ftz))))


@handler("FMUL", "FMUL32I")
def _fmul(emu, op, ix, at):
    _no_cc(emu, op)
    d, a, b = op.operands
    ftz = "FTZ" in op.parts
    av, bv = as_f32(emu.fvalue(a, ix, op, ftz)), as_f32(emu.fvalue(b, ix, op, ftz))
    with np.errstate(invalid="ignore"):
        emu.dest(op, ix, _fresult(op, round_f32(av.astype(np.float64) * bv.astype(np.float64))))


@handler("FFMA")
def _ffma(emu, op, ix, at):
    _no_cc(emu, op)
    d, a, b, c = op.operands
    ftz = "FTZ" in op.parts
    emu.dest(op, ix, _fresult(op, fma_f32(emu.fvalue(a, ix, op, ftz), emu.fvalue(b, ix, op, ftz),
                                          emu.fvalue(c, ix, op, ftz))))


@handler("FMNMX")
def _fmnmx(emu, op, ix, at):
    _no_cc(emu, op)
    d, a, b, p = op.operands
    ftz = "FTZ" in op.parts
    au, bu = emu.fvalue(a, ix, op, ftz), emu.fvalue(b, ix, op, ftz)
    af, bf = as_f32(au), as_f32(bu)
    # -0 orders below +0. A NaN operand yields the other operand.
    key_a = np.where(au & 0x80000000, -(au & 0x7fffffff).astype(np.int64), au.astype(np.int64))
    key_b = np.where(bu & 0x80000000, -(bu & 0x7fffffff).astype(np.int64), bu.astype(np.int64))
    a_less = key_a < key_b
    want_min = emu.pred(p, ix)
    pick_a = np.where(want_min, a_less, ~a_less)
    v = np.where(pick_a, au, bu)
    v = np.where(np.isnan(af), bu, np.where(np.isnan(bf), au, v))
    emu.dest(op, ix, _fresult(op, v))


@handler("MUFU")
def _mufu(emu, op, ix, at):
    d, a = op.operands
    x = as_f32(emu.fvalue(a, ix, op, ftz=True)).astype(np.float64)
    fn = op.parts[1]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        v = {"RCP": lambda: 1.0 / x,
             "RSQ": lambda: np.where(x == 0, np.copysign(np.inf, x), 1.0 / np.sqrt(x)),
             "EX2": lambda: np.exp2(x), "LG2": lambda: np.log2(x),
             "SIN": lambda: np.sin(x), "COS": lambda: np.cos(x)}[fn]()
    emu.dest(op, ix, flush(canonical(round_f32(v))))


@handler("RRO")
def _rro(emu, op, ix, at):
    d, b = op.operands
    emu.dest(op, ix, emu.fvalue(b, ix, op))


ICMP_CONDS = ("F", "LT", "EQ", "LE", "GT", "NE", "GE", "T")
FCMP_CONDS = ("F", "LT", "EQ", "LE", "GT", "NE", "GE", "NUM", "NAN",
              "LTU", "EQU", "LEU", "GTU", "NEU", "GEU", "T")
ICMP = {"LT": np.less, "EQ": np.equal, "LE": np.less_equal, "GT": np.greater,
        "NE": np.not_equal, "GE": np.greater_equal}


def _bool(kind, a, b):
    return {"AND": a & b, "OR": a | b, "XOR": a ^ b}[kind]


def _cond(op, conds, default=None):
    found = [c for c in op.parts[1:] if c in conds]
    if len(found) == 1:
        return found[0]
    if not found and default:
        return default
    raise EmulatorError(f"{op.pc:#x}: {op.text}: cannot read the condition")


def _icompare(emu, op, cond, av, bv):
    if "U32" not in op.parts:
        av, bv = av.view(np.int32), bv.view(np.int32)
    if cond == "F":
        return np.zeros(len(av), bool)
    if cond == "T":
        return np.ones(len(av), bool)
    return ICMP[cond](av, bv)


def _fcompare(cond, af, bf):
    unordered = np.isnan(af) | np.isnan(bf)
    with np.errstate(invalid="ignore"):
        if cond in ICMP:
            return ICMP[cond](af, bf) & ~unordered
        if cond.endswith("U") and cond[:-1] in ICMP:
            return ICMP[cond[:-1]](af, bf) | unordered
        return {"F": np.zeros(len(af), bool), "T": np.ones(len(af), bool),
                "NUM": ~unordered, "NAN": unordered}[cond]


@handler("ISETP")
def _isetp(emu, op, ix, at):
    p, q, a, b, r = op.operands
    t = _icompare(emu, op, _cond(op, ICMP_CONDS), emu.value(a, ix, op), emu.value(b, ix, op))
    rv = emu.pred(r, ix)
    emu.set_pred(p.n, ix, _bool(op.parts[-1], t, rv))
    emu.set_pred(q.n, ix, _bool(op.parts[-1], ~t, rv))


@handler("FSETP")
def _fsetp(emu, op, ix, at):
    p, q, a, b, r = op.operands
    ftz = "FTZ" in op.parts
    t = _fcompare(_cond(op, FCMP_CONDS), as_f32(emu.fvalue(a, ix, op, ftz)),
                  as_f32(emu.fvalue(b, ix, op, ftz)))
    rv = emu.pred(r, ix)
    emu.set_pred(p.n, ix, _bool(op.parts[-1], t, rv))
    emu.set_pred(q.n, ix, _bool(op.parts[-1], ~t, rv))


def _set_value(op, t):
    true = 0x3f800000 if "BF" in op.parts else MASK32
    return np.where(t, np.uint32(true), np.uint32(0))


@handler("ISET")
def _iset(emu, op, ix, at):
    d, a, b, r = op.operands
    if "X" in op.parts or d.cc:
        emu.fail(op, ".X and .CC are not modelled")
    t = _icompare(emu, op, _cond(op, ICMP_CONDS), emu.value(a, ix, op), emu.value(b, ix, op))
    emu.dest(op, ix, _set_value(op, _bool(op.parts[-1], t, emu.pred(r, ix))))


@handler("FSET")
def _fset(emu, op, ix, at):
    d, a, b, r = op.operands
    if d.cc:
        emu.fail(op, ".CC is not modelled")
    ftz = "FTZ" in op.parts
    t = _fcompare(_cond(op, FCMP_CONDS), as_f32(emu.fvalue(a, ix, op, ftz)),
                  as_f32(emu.fvalue(b, ix, op, ftz)))
    emu.dest(op, ix, _set_value(op, _bool(op.parts[-1], t, emu.pred(r, ix))))


@handler("ICMP")
def _icmp(emu, op, ix, at):
    """D = (C cond 0) ? A : B."""
    d, a, b, c = op.operands
    t = _icompare(emu, op, _cond(op, ICMP_CONDS), emu.value(c, ix, op), np.zeros(len(ix), np.uint32))
    emu.dest(op, ix, np.where(t, emu.value(a, ix, op), emu.value(b, ix, op)))


@handler("FCMP")
def _fcmp(emu, op, ix, at):
    """D = (C cond 0.0) ? A : B. nvdisasm leaves out the default condition, GT."""
    d, a, b, c = op.operands
    cf = as_f32(emu.fvalue(c, ix, op, "FTZ" in op.parts))
    t = _fcompare(_cond(op, FCMP_CONDS, "GT"), cf, np.zeros(len(ix), np.float32))
    emu.dest(op, ix, np.where(t, emu.value(a, ix, op), emu.value(b, ix, op)))


SIZES = {"U8": (1, False), "S8": (1, True), "U16": (2, False), "S16": (2, True),
         "64": (8, False), "128": (16, False)}


def _size(op):
    for part in op.parts[1:]:
        if part in SIZES:
            return SIZES[part]
    return 4, False


def _regs(emu, op, first, size):
    count = max(size // 4, 1)
    if first != RZ and first % count:
        emu.fail(op, f"a {size}-byte access needs a register number divisible by {count}")
    return [first + k if first != RZ else RZ for k in range(count)]


def _global_addr(emu, op, m, ix):
    if m.n == RZ:
        base = np.zeros(len(ix), np.uint64)
    else:
        if "E" not in op.parts:
            emu.fail(op, "32-bit global addresses are not modelled")
        base = emu.reg(m.n, ix, op).astype(np.uint64) | \
            (emu.reg(m.n + 1, ix, op).astype(np.uint64) << np.uint64(32))
    return base + np.uint64(m.off & ((1 << 64) - 1))


def _shared_addr(emu, op, m, ix, size):
    a = (emu.reg(m.n, ix, op).astype(np.int64) if m.n != RZ else np.zeros(len(ix), np.int64)) + m.off
    a &= MASK32
    if (a % size).any():
        emu.fail(op, f"unaligned {size}-byte shared access at {int(a[a % size != 0][0]):#x}")
    if ((a < 0) | (a + size > emu.shared_size)).any():
        emu.fail(op, f"shared access at {int(a.max()):#x} is outside the block's "
                     f"{emu.shared_size} bytes")
    return a


def _to_regs(raw, size, signed):
    """(n, size) bytes to a list of 32-bit register values."""
    if size < 4:
        v = raw[:, 0].astype(np.uint32) if size == 1 else \
            raw[:, 0].astype(np.uint32) | (raw[:, 1].astype(np.uint32) << np.uint32(8))
        if signed:
            bits = 8 * size
            v = ((v.astype(np.int64) ^ (1 << (bits - 1))) - (1 << (bits - 1))).astype(np.uint32)
        return [v]
    words = np.ascontiguousarray(raw).view("<u4")
    return [words[:, k].astype(np.uint32) for k in range(size // 4)]


def _from_regs(values, size):
    words = np.stack(values, axis=1).astype("<u4")
    raw = words.view(np.uint8).reshape(len(values[0]), -1)
    return raw[:, :size]


@handler("LD", "LDG")
def _ld(emu, op, ix, at):
    d, m = op.operands
    size, signed = _size(op)
    regs = _regs(emu, op, d.n, size)
    raw = emu.mem.load(_global_addr(emu, op, m, ix), size, f"{op.pc:#x}: {op.text}")
    for r, v in zip(regs, _to_regs(raw, size, signed)):
        emu.set_reg(r, ix, v)


@handler("ST")
def _st(emu, op, ix, at):
    m, s = op.operands
    size, _ = _size(op)
    values = [emu.reg(r, ix, op) for r in _regs(emu, op, s.n, size)]
    emu.mem.store(_global_addr(emu, op, m, ix), _from_regs(values, size), f"{op.pc:#x}: {op.text}")


@handler("LDS")
def _lds(emu, op, ix, at):
    d, m = op.operands
    size, signed = _size(op)
    regs = _regs(emu, op, d.n, size)
    a = _shared_addr(emu, op, m, ix, size)
    raw = emu.shared[emu.launch.cta[ix][:, None], a[:, None] + np.arange(size)]
    for r, v in zip(regs, _to_regs(raw, size, signed)):
        emu.set_reg(r, ix, v)


@handler("STS")
def _sts(emu, op, ix, at):
    m, s = op.operands
    size, _ = _size(op)
    values = [emu.reg(r, ix, op) for r in _regs(emu, op, s.n, size)]
    a = _shared_addr(emu, op, m, ix, size)
    emu.shared[emu.launch.cta[ix][:, None], a[:, None] + np.arange(size)] = _from_regs(values, size)


@handler("SHFL")
def _shfl(emu, op, ix, at):
    p, d, a, b, c = op.operands
    L = emu.launch
    lane = L.lane[ix].astype(np.int64)
    bval = emu.value(b, ix, op).astype(np.int64) & 31
    cval = c.n & 31
    segmask = (c.n >> 8) & 31
    max_lane = (lane & segmask) | (cval & ~segmask & 31)
    min_lane = lane & segmask
    mode = op.parts[1]
    if mode == "UP":
        j = lane - bval
        ok = j >= max_lane
    elif mode == "DOWN":
        j = lane + bval
        ok = j <= max_lane
    elif mode == "BFLY":
        j = lane ^ bval
        ok = j <= max_lane
    else:
        j = min_lane | (bval & ~segmask & 31)
        ok = j <= max_lane
    j = np.where(ok, j, lane)
    src = L.warp_base[ix] + j
    exists = (src - L.cta[ix] * L.per_block < L.per_block) & (src < L.threads)
    src = np.where(exists, src, ix)
    active = np.zeros(L.threads, bool)
    active[ix] = True
    if not (exists & active[src]).all():
        emu.fail(op, "reads a thread that is not active")
    v = emu.reg(a.n, src, op) if a.kind == "reg" else emu.value(a, src, op)
    emu.set_reg(d.n, ix, v)
    emu.set_pred(p.n, ix, ok)


# ---------------------------------------------------------------- cubins

@dataclass
class CubinKernel:
    name: str
    code: bytes
    banks: dict          # constant banks other than 0, e.g. ptxas's c[0x2]
    shared: int          # bytes of static shared memory


def load_cubin(data):
    """The kernels of an ELF64 cubin from ptxas: {name: CubinKernel}.

    ptxas can end a kernel with a 64-byte group that has no control word
    (test_toolchain.py); it follows EXIT and never runs, so it is kept and the
    emulator never decodes it."""
    shoff, = struct.unpack_from("<Q", data, 0x28)
    entsize, count, names = struct.unpack_from("<HHH", data, 0x3a)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * entsize) for i in range(count)]
    strtab = sections[names][4]
    found = {}
    for name_off, kind, _, _, offset, size, *_ in sections:
        name = data[strtab + name_off:data.index(b"\0", strtab + name_off)].decode()
        body = b"" if kind == 8 else bytes(data[offset:offset + size])   # 8: SHT_NOBITS
        found[name] = (body, size)
    kernels = {}
    for name, (body, _) in found.items():
        if not name.startswith(".text."):
            continue
        k = name[6:]
        banks = {}
        for sec, (b, _) in found.items():
            m = re.fullmatch(r"\.nv\.constant(\d+)\." + re.escape(k), sec)
            if m and m[1] != "0":
                banks[int(m[1])] = b
        shared = found.get(".nv.shared." + k, (b"", 0))[1]
        kernels[k] = CubinKernel(k, body, banks, shared)
    return kernels
