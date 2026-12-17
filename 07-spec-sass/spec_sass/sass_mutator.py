"""SM86 Binary SASS Mutator, Dependency DAG Analyzer & Fault Injector.

Operates directly on 128-bit NVIDIA Ampere SM86 (GA102) machine instructions
inside ELF64 .cubin `.text.<kernel>` sections. Integrates directly with the
SM86 control-word encoding of `00-engine/tools/sass-toolchain/codec.py`.

Supports five verified binary mutation classes:
  (M1) Per-instruction control codes: stall[3:0], yield[4], reuse[20:17]
  (M2) 6-scoreboard barrier assignment: wr[7:5], rd[10:8], wait[16:11]
  (M3) DAG-legal straight-line instruction scheduling (hoisting & interleaving)
  (M4) Bijective BB-local register-bank swizzling (R % 4 recoloring in 128-bit words)
  (M5) Controlled fault injection (stripped LDS scoreboard wait -> silent RAW race)
"""

from __future__ import annotations

import os
import re
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

# Bridge with existing 00-engine/tools/sass-toolchain when present in repo or on rig!
_TOOLCHAIN_CANDIDATES = [
    Path(__file__).resolve().parents[2] / "00-engine" / "tools" / "sass-toolchain",
    Path("/mnt/nvme/projects/asm-llm/00-engine/tools/sass-toolchain"),
    Path("/mnt/nvme/projects/asm-llm/00-engine-verify/tools/sass-toolchain"),
]
_TOOLCHAIN_DIR = next((p for p in _TOOLCHAIN_CANDIDATES if p.is_dir()), _TOOLCHAIN_CANDIDATES[0])
_HAS_ENGINE_TOOLCHAIN = False
if _TOOLCHAIN_DIR.is_dir():
    if str(_TOOLCHAIN_DIR) not in sys.path:
        sys.path.insert(0, str(_TOOLCHAIN_DIR))
    try:
        from codec import Control as EngineControl  # type: ignore
        _HAS_ENGINE_TOOLCHAIN = True
    except Exception:
        EngineControl = None  # type: ignore
else:
    EngineControl = None  # type: ignore

POTTS_MAX_N = 512
POTTS_MAX_REGS = 128
POTTS_NUM_FEATS = 24
CTRL_MASK_HI = ((1 << 21) - 1) << 41


@dataclass(frozen=True)
class ControlWord:
    """Exact 21-bit SM86 instruction control word (bits 105..125, hi bits 41..61)."""
    stall: int = 1
    yield_hint: int = 0
    wr: int = 7
    rd: int = 7
    wait: int = 0
    reuse: int = 0

    def encode_hi_bits(self) -> int:
        st = max(0, min(15, self.stall))
        yh = 1 if st >= 12 else (self.yield_hint & 1)
        noyld = 1 - yh
        return (
            (st << 41)
            | (noyld << 45)
            | ((self.wr & 7) << 46)
            | ((self.rd & 7) << 49)
            | ((self.wait & 63) << 52)
            | ((self.reuse & 15) << 58)
        )

    def encode_128_bits(self) -> int:
        return self.encode_hi_bits() << 64

    @classmethod
    def decode_hi(cls, hi: int) -> "ControlWord":
        return cls(
            stall=(hi >> 41) & 15,
            yield_hint=1 - ((hi >> 45) & 1),
            wr=(hi >> 46) & 7,
            rd=(hi >> 49) & 7,
            wait=(hi >> 52) & 63,
            reuse=(hi >> 58) & 15,
        )

    def verify_matches_engine_codec(self) -> bool:
        """Cross-check exact bit equality against 00-engine/tools/sass-toolchain/codec.py."""
        if not _HAS_ENGINE_TOOLCHAIN or EngineControl is None:
            return True
        st = max(0, min(15, self.stall))
        yh = 1 if st >= 12 else (self.yield_hint & 1)
        ec = EngineControl(st, yh, self.wr & 7, self.rd & 7, self.wait & 63, self.reuse & 15)
        return ec.word() == self.encode_128_bits()


@dataclass
class SM86Insn:
    orig_idx: int
    pc: int
    asm: str
    op: str
    lo: int
    hi: int
    reads: frozenset
    writes: frozenset
    op_class: int
    # Exact hardware 8-bit register operand bitfield locations verified against nvdisasm:
    # Each entry is (word_sel, bit_pos, reg_id) where word_sel in ("lo", "hi")
    reg_fields: List[Tuple[str, int, int]]
    # Scalar read operand slots for .reuse bit computation: slot_bit (0=A,1=B,2=C) -> reg_id
    slot_regs: Dict[int, int]
    ctrl: ControlWord
    is_var_load: int  # 1=LDG, 2=LDS, 0=fixed


@dataclass
class ScheduleState:
    """Complete discrete spin configuration for an SM86 compute basic block."""
    order: List[int]
    stalls: List[int]
    yields: List[int]
    bars: List[int]
    reg_map: List[int]  # length POTTS_MAX_REGS, orig_reg -> mapped_reg
    tag: str = ""


def classify_op(op: str) -> int:
    if op.startswith("LDG"):
        return 5
    if op.startswith("LDS"):
        return 6
    if op.startswith("FFMA"):
        return 3
    if op.startswith(("FADD", "FMUL")):
        return 2
    if op.startswith(("SHF.", "SHF")):
        return 1
    if op.startswith(("HADD2", "MUFU", "F2F", "I2F", "I2IP", "F2FP", "HFMA2", "HMUL2")):
        return 4
    if op.startswith(("IMAD.WIDE", "IMAD.X", "IADD3.X")):
        return 7
    return 0  # LOP3, IADD3, LEA, MOV, SEL, etc.


def sm86_required_pipe_latency(op_p: str, op_c: str, shared_regs: frozenset) -> int:
    """Hardware-verified NVIDIA Ampere SM86 fixed-latency producer->consumer gap (cycles).

    Derived directly from RTX 3090 (SM86) silicon measurements:
      - Same-pipe FP32 (FADD/FFMA -> FFMA/FMUL): 4-5 cycles
      - Same-pipe INT32 (LOP3/IADD3 -> LOP3/IADD3/LEA): 4 cycles
      - Cross-pipe INT32 -> FP32 (LOP3/LEA -> FADD/FFMA/FMUL): 5 cycles
      - SHF -> LOP3/ALU: 6 cycles
      - HADD2/XU/FP16 -> FP32: 8 cycles
      - Any address producer -> LDG/LDS/STG/STS: 6 cycles
      - IMAD.WIDE / IMAD.X / IADD3.X: 6 cycles
    """
    if op_p.startswith(("LDG", "LDS")):
        return 0  # Variable latency; tracked via scoreboard barriers B0..B5
    if op_c.startswith(("LDG", "LDS", "STG", "STS")):
        return 6
    if op_p.startswith(("HADD2", "MUFU", "F2F", "I2F", "I2IP", "F2FP")):
        return 8
    if op_p.startswith(("IMAD.WIDE", "IMAD.X", "IADD3.X")):
        return 6
    if op_p.startswith("SHF"):
        return 6
    if op_p.startswith(("IADD3", "IMAD")) and any(k == "P" for k, _ in shared_regs):
        return 5
    # Cross-pipe INT -> FP32 requires 5 cycles on SM86
    p_fp = op_p.startswith(("FFMA", "FADD", "FMUL"))
    c_fp = op_c.startswith(("FFMA", "FADD", "FMUL"))
    if not p_fp and c_fp:
        return 5
    if op_p.startswith("FMUL") and c_fp:
        return 5
    if op_p.startswith("LEA"):
        return 5
    return 4


def _find_text_section(cubin: bytes, kernel_name: str) -> Tuple[str, int, int]:
    e_shoff = struct.unpack_from("<Q", cubin, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", cubin, 58)
    shstr_off = struct.unpack_from("<Q", cubin, e_shoff + e_shstrndx * e_shentsize + 24)[0]
    shstr_sz = struct.unpack_from("<Q", cubin, e_shoff + e_shstrndx * e_shentsize + 32)[0]
    shstr = cubin[shstr_off : shstr_off + shstr_sz]
    target = f".text.{kernel_name}"
    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        sh_name, _sh_type, _sh_flags, _sh_addr, sh_offset, sh_size = struct.unpack_from("<IIQQQQ", cubin, off)
        end = shstr.index(b"\x00", sh_name)
        name = shstr[sh_name:end].decode("ascii", errors="replace")
        if name == target:
            return name, sh_offset, sh_size
    raise ValueError(f"ELF section {target!r} not found in CUBIN")


class SM86CubinMutator:
    """Parses, analyzes, mutates, recolors, and fault-injects an SM86 CUBIN kernel."""

    def __init__(
        self,
        cubin_path: str | Path,
        kernel_name: str = "q4k_gemm_b8",
        nvdisasm: str = "/usr/local/cuda/bin/nvdisasm",
    ) -> None:
        self.cubin_path = Path(cubin_path)
        self.kernel_name = kernel_name
        self.nvdisasm = nvdisasm if os.path.exists(nvdisasm) else "nvdisasm"
        self.orig_cubin = self.cubin_path.read_bytes()
        self.sec_name, self.text_off, self.text_sz = _find_text_section(self.orig_cubin, kernel_name)

        self.all_insns: List[Tuple[int, str, int, int]] = []
        self.bb: List[SM86Insn] = []
        self.bb_lo_idx: int = 0
        self.bb_hi_idx: int = 0
        self.preds: List[Set[int]] = []
        self.succs: List[Set[int]] = []
        self.swizzlable_regs: List[int] = []
        self.pinned_first: bool = False
        self.pre_bb_waits: Dict[int, int] = {}  # orig_idx -> pre-BB wait bitmask
        self.pre_bb_live_mask: int = 0

        self._parse_disassembly()
        self._build_dag_and_liveness()

    def _parse_disassembly(self) -> None:
        out = subprocess.check_output([self.nvdisasm, "-hex", str(self.cubin_path)], text=True)
        lines = out.splitlines()
        in_target = False
        insns: List[Tuple[int, str, int, int]] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            if ".section" in line:
                section = re.match(r'^\s*\.section\s+(?:"([^"]+)"|([^,\s]+))', line)
                if section:
                    in_target = (section.group(1) or section.group(2)) == self.sec_name
            if in_target:
                m = re.search(r"/\*([0-9a-f]+)\*/\s+(.*?);\s+/\* 0x([0-9a-f]{16}) \*/", line)
                if m and i + 1 < len(lines):
                    m2 = re.search(r"/\* 0x([0-9a-f]{16}) \*/", lines[i + 1])
                    if m2:
                        pc = int(m.group(1), 16)
                        asm = m.group(2).strip()
                        lo = int(m.group(3), 16)
                        hi = int(m2.group(1), 16)
                        off = self.text_off + pc
                        if (pc % 16 or pc + 16 > self.text_sz or off + 16 > len(self.orig_cubin)
                                or struct.unpack_from("<QQ", self.orig_cubin, off) != (lo, hi)):
                            raise RuntimeError(f"{self.sec_name}+{pc:#x}: nvdisasm does not match CUBIN")
                        insns.append((pc, asm, lo, hi))
                        i += 2
                        continue
            i += 1

        if not insns:
            raise RuntimeError(f"Failed to disassemble {self.kernel_name} from {self.cubin_path}")
        self.all_insns = insns

        # Locate the hot compute BB between the two BAR.SYNC instructions inside the K-loop!
        bars = [idx for idx, x in enumerate(insns) if "BAR.SYNC" in x[1]]
        if len(bars) < 2:
            raise RuntimeError(f"Expected >=2 BAR.SYNC instructions in {self.kernel_name}, got {len(bars)}")
        for idx in range(bars[0] + 1, bars[1] + 1):
            if insns[idx][0] != insns[idx - 1][0] + 16:
                raise RuntimeError(f"{self.sec_name}: non-contiguous instructions between barriers")

        bb_lo = bars[0] + 1
        # Skip any guard branch immediately after first BAR.SYNC
        while bb_lo < bars[1] and any(k in insns[bb_lo][1] for k in ("BRA", "BSSY", "BSYNC")):
            bb_lo += 1
        bb_hi = bars[1]
        for idx in range(bb_lo, bb_hi):
            if any(k in insns[idx][1] for k in ("BRA", "BSSY", "BSYNC", "EXIT")):
                bb_hi = idx
                break

        if bb_hi - bb_lo > POTTS_MAX_N:
            bb_hi = bb_lo + POTTS_MAX_N
        if bb_hi <= bb_lo:
            raise RuntimeError(f"{self.sec_name}: empty compute block")

        self.bb_lo_idx = bb_lo
        self.bb_hi_idx = bb_hi
        self.bb = [self._decode_insn(k - bb_lo, *insns[k]) for k in range(bb_lo, bb_hi)]

    def _decode_insn(self, orig_idx: int, pc: int, asm: str, lo: int, hi: int) -> SM86Insn:
        toks = asm.split()
        if toks[0].startswith("@"):
            pred, op, rest = toks[0], toks[1], " ".join(toks[2:])
        else:
            pred, op, rest = "", toks[0], " ".join(toks[1:])
        parts = [p.strip() for p in rest.split(",")] if rest else []

        reads: Set[Tuple[str, int]] = set()
        writes: Set[Tuple[str, int]] = set()
        if pred:
            for m in re.finditer(r"\bP(\d+)\b", pred):
                reads.add(("P", int(m.group(1))))

        is_store = op.startswith(("STG", "STS"))
        for idx_p, p in enumerate(parts):
            regs: List[Tuple[str, int]] = [("R", int(m.group(1))) for m in re.finditer(r"\bR(\d+)\b", p)]
            regs += [("P", int(m.group(1))) for m in re.finditer(r"\bP(\d+)\b", p)]
            regs += [("UR", int(m.group(1))) for m in re.finditer(r"\bUR(\d+)\b", p)]
            if ".64" in p or (op.startswith("IMAD.WIDE") and idx_p in (0, 3)) or (".64" in op and idx_p == 0):
                regs += [("R", r + 1) for kk, r in list(regs) if kk == "R"]
            if ".128" in op and idx_p == 0:
                regs += [("R", r + d) for kk, r in list(regs) if kk == "R" for d in (1, 2, 3)]
            is_dst = False
            if idx_p == 0 and not is_store:
                is_dst = True
            elif idx_p == 1 and op.startswith(("IADD3", "ISETP", "FSETP")) and re.fullmatch(r"P[0-6]", p):
                is_dst = True
            if is_dst:
                writes.update(regs)
            else:
                reads.update(regs)

        # Verify exact hardware 8-bit R-register fields inside (lo, hi)
        # SM86 fixed positions: Rd=lo[16..23], Ra=lo[24..31], Rb=lo[32..39], Rc=hi[0..7]
        reg_fields: List[Tuple[str, int, int]] = []
        slot_regs: Dict[int, int] = {}
        write_r = {r for kk, r in writes if kk == "R"}
        read_r = {r for kk, r in reads if kk == "R"}
        opcode12 = lo & 0xFFF

        rd_val = (lo >> 16) & 0xFF
        ra_val = (lo >> 24) & 0xFF
        rb_val = (lo >> 32) & 0xFF
        rc_val = hi & 0xFF

        if not is_store and rd_val in write_r and rd_val != 255:
            reg_fields.append(("lo", 16, rd_val))
        if ra_val in read_r and ra_val != 255:
            reg_fields.append(("lo", 24, ra_val))
            if op in ("FFMA", "FMUL", "FADD", "LOP3.LUT", "IADD3", "SHF.R.U32.HI", "SHF.L.U32", "HADD2.F32", "LEA.HI"):
                slot_regs[0] = ra_val
        # Rb is a register ONLY for register-form opcodes (bit 9 = 0x200, NOT imm 0x800/0x400/0x600)
        if opcode12 in (0x223, 0x220, 0x221, 0x212, 0x210, 0x219, 0x230, 0x224, 0x225, 0x207, 0x208, 0x209, 0x20B, 0x20C):
            if rb_val in read_r and rb_val != 255:
                reg_fields.append(("lo", 32, rb_val))
                slot_regs[1] = rb_val
        if rc_val in read_r and rc_val != 255 and op in (
            "FFMA", "LOP3.LUT", "IADD3", "IADD3.X", "IMAD", "IMAD.U32", "IMAD.X",
            "SHF.R.U32.HI", "SHF.L.U32", "HADD2.F32", "LEA.HI",
        ):
            reg_fields.append(("hi", 0, rc_val))
            slot_regs[2] = rc_val

        is_var = 1 if op.startswith("LDG") else (2 if op.startswith("LDS") else 0)
        return SM86Insn(
            orig_idx=orig_idx,
            pc=pc,
            asm=asm,
            op=op,
            lo=lo,
            hi=hi,
            reads=frozenset(reads),
            writes=frozenset(writes),
            op_class=classify_op(op),
            reg_fields=reg_fields,
            slot_regs=slot_regs,
            ctrl=ControlWord.decode_hi(hi),
            is_var_load=is_var,
        )

    def _build_dag_and_liveness(self) -> None:
        n = len(self.bb)
        self.preds = [set() for _ in range(n)]
        self.succs = [set() for _ in range(n)]
        last_write: Dict[Tuple[str, int], int] = {}
        last_reads: Dict[Tuple[str, int], Set[int]] = {}

        for i, ins in enumerate(self.bb):
            for r in ins.reads:
                if r in last_write:
                    p = last_write[r]
                    self.preds[i].add(p)
                    self.succs[p].add(i)
            for r in ins.writes:
                if r in last_write:
                    p = last_write[r]
                    self.preds[i].add(p)
                    self.succs[p].add(i)
                for p in last_reads.get(r, ()):
                    if p != i:
                        self.preds[i].add(p)
                        self.succs[p].add(i)
            for r in ins.reads:
                last_reads.setdefault(r, set()).add(i)
            for r in ins.writes:
                last_write[r] = i
                last_reads[r] = set()

        # Trace pre-BB live barriers (barriers set before BAR.SYNC whose first wait
        # happens inside our compute BB!) and preserve exact DAG ordering around them.
        self.pre_bb_waits = {}
        self.pre_bb_live_mask = 0
        seen_bb_bars: Set[int] = set()
        for i, ins in enumerate(self.bb):
            pre_mask = 0
            for b in range(6):
                if (ins.ctrl.wait & (1 << b)) and (b not in seen_bb_bars):
                    pre_mask |= (1 << b)
            if pre_mask:
                self.pre_bb_waits[i] = pre_mask
                self.pre_bb_live_mask |= pre_mask
                for b in range(6):
                    if pre_mask & (1 << b):
                        seen_bb_bars.add(b)
            if ins.ctrl.wr < 6:
                seen_bb_bars.add(ins.ctrl.wr)
            if ins.ctrl.rd < 6:
                seen_bb_bars.add(ins.ctrl.rd)

        # Ensure any instruction at j > w_idx that reads/writes a BB-live-in register
        # cannot be hoisted ABOVE a pre-BB barrier wait w_idx (preventing pre-BB LDG/rd races)!
        written_before: List[Set[Tuple[str, int]]] = []
        acc_w: Set[Tuple[str, int]] = set()
        for ins in self.bb:
            written_before.append(set(acc_w))
            acc_w |= set(ins.writes)

        for w_idx in sorted(self.pre_bb_waits.keys()):
            for j in range(w_idx + 1, n):
                live_in_touch = (self.bb[j].reads | self.bb[j].writes) - written_before[j]
                if live_in_touch:
                    self.preds[j].add(w_idx)
                    self.succs[w_idx].add(j)

        # Pin slot 0 only if slot 0 itself carries a pre-BB wait
        self.pinned_first = (0 in self.pre_bb_waits) if n > 0 else False

        # Determine BB-local scalar R-registers eligible for bijective register-bank swizzling (M4):
        # A register R is safe to bijectively swap across the BB iff:
        #   1. It is NEVER read before being written in the BB (not live-in!)
        #   2. It is NEVER read outside the BB after the BB (not live-out!)
        #   3. It is NEVER part of a 64-bit/128-bit pair (.64/.128/WIDE)
        #   4. Every reference to R inside the BB was matched in reg_fields!
        outside_regs: Set[int] = set()
        for idx, (_pc, asm, _lo, _hi) in enumerate(self.all_insns):
            if self.bb_lo_idx <= idx < self.bb_hi_idx:
                continue
            for m in re.finditer(r"\bR(\d+)\b", asm):
                r = int(m.group(1))
                outside_regs.add(r)
                if ".64" in asm or "WIDE" in asm:
                    outside_regs.add(r + 1)
                if ".128" in asm:
                    outside_regs.update((r + 1, r + 2, r + 3))

        pair_regs: Set[int] = set()
        live_in: Set[int] = set()
        written_so_far: Set[int] = set()
        all_bb_r: Set[int] = set()
        unmatched_r: Set[int] = set()

        for ins in self.bb:
            if ".64" in ins.asm or ".128" in ins.asm or "WIDE" in ins.op:
                for kk, r in ins.reads | ins.writes:
                    if kk == "R":
                        pair_regs.add(r)
            field_rs = {r for _, _, r in ins.reg_fields}
            for kk, r in ins.reads:
                if kk == "R":
                    all_bb_r.add(r)
                    if r not in written_so_far:
                        live_in.add(r)
                    if r not in field_rs:
                        unmatched_r.add(r)
            for kk, r in ins.writes:
                if kk == "R":
                    all_bb_r.add(r)
                    written_so_far.add(r)
                    if r not in field_rs:
                        unmatched_r.add(r)

        swizzlable = sorted(
            r for r in all_bb_r
            if r < POTTS_MAX_REGS
            and r not in outside_regs
            and r not in live_in
            and r not in pair_regs
            and r not in unmatched_r
        )
        self.swizzlable_regs = swizzlable

    def baseline_state(self) -> ScheduleState:
        """Exact original schedule extracted from the input CUBIN."""
        return ScheduleState(
            order=list(range(len(self.bb))),
            stalls=[ins.ctrl.stall for ins in self.bb],
            yields=[ins.ctrl.yield_hint for ins in self.bb],
            bars=[ins.ctrl.wr if ins.ctrl.wr < 6 else 7 for ins in self.bb],
            reg_map=list(range(POTTS_MAX_REGS)),
            tag="baseline",
        )

    def conservative_sass_state(self) -> ScheduleState:
        """Human/00-engine-style conservative unscheduled SM86 SASS baseline.

        Same exact compute instructions, same exact register count & SMEM, but using
        conservative safe stalls (4-6 cycles), sequential un-hoisted order,
        conservative 2-barrier scoreboard tracking, and zero .reuse hints.
        """
        n = len(self.bb)
        order = self.list_schedule(w_ldg=-10, w_lds=-10, w_depth=0, w_ffma=0, lds_cooldown=0, seed=0)
        stalls = [4] * n
        yields = [1 if (i % 4 == 0) else 0 for i in range(n)]
        bars = [1 if self.bb[u].is_var_load == 1 else (2 if self.bb[u].is_var_load == 2 else 7) for u in order]
        return ScheduleState(
            order=order,
            stalls=stalls,
            yields=yields,
            bars=bars,
            reg_map=list(range(POTTS_MAX_REGS)),
            tag="conservative_sass",
        )

    def list_schedule(
        self,
        w_ldg: float = 150.0,
        w_lds: float = 60.0,
        w_depth: float = 10.0,
        w_ffma: float = -5.0,
        lds_cooldown: int = 3,
        seed: Optional[int] = None,
        noise_scale: float = 0.0,
    ) -> List[int]:
        """Priority DAG topological list scheduler for generating diverse legal schedules."""
        n = len(self.bb)
        rng = np.random.default_rng(seed) if seed is not None else None
        height = [0.0] * n
        for i in range(n - 1, -1, -1):
            lat = 24.0 if self.bb[i].is_var_load == 1 else (16.0 if self.bb[i].is_var_load == 2 else 4.0)
            height[i] = lat + max((height[s] for s in self.succs[i]), default=0.0)

        indeg = [len(self.preds[i]) for i in range(n)]
        ready = [i for i in range(n) if indeg[i] == 0]
        order: List[int] = []
        last_lds = -100

        while ready:
            if self.pinned_first and 0 in ready:
                best = 0
            else:
                best = ready[0]
                best_sc = -1e30
                for u in ready:
                    ins = self.bb[u]
                    sc = w_depth * height[u]
                    if ins.is_var_load == 1:
                        sc += w_ldg
                    elif ins.is_var_load == 2:
                        sc += w_lds
                        if len(order) - last_lds < lds_cooldown:
                            sc -= 120.0
                    elif ins.op_class == 3:
                        sc += w_ffma
                    if rng is not None and noise_scale > 0.0:
                        sc += float(rng.normal(0.0, noise_scale))
                    if sc > best_sc:
                        best_sc = sc
                        best = u
            ready.remove(best)
            order.append(best)
            if self.bb[best].is_var_load == 2:
                last_lds = len(order) - 1
            for s in self.succs[best]:
                indeg[s] -= 1
                if indeg[s] == 0:
                    ready.append(s)
        assert len(order) == n
        return order

    def verify_dag_legal(self, order: Sequence[int]) -> bool:
        if len(order) != len(self.bb):
            return False
        pos = [0] * len(order)
        for k, u in enumerate(order):
            pos[u] = k
        if self.pinned_first and pos[0] != 0:
            return False
        for u, succ_set in enumerate(self.succs):
            pu = pos[u]
            for v in succ_set:
                if pu >= pos[v]:
                    return False
        return True

    def synthesize_safe_controls(
        self,
        state: ScheduleState,
        respect_state_stalls: bool = True,
        enable_reuse: bool = True,
        lds_implicit_threshold: int = 0,
    ) -> Tuple[List[ControlWord], Dict[str, int]]:
        """Synthesize 100% SM86-legal control words (barriers, verified stalls, yield, .reuse)
        for ANY DAG-legal ScheduleState.
        """
        seq = [self.bb[u] for u in state.order]
        n = len(seq)

        wr_arr = [7] * n
        rd_arr = [7] * n
        wt_arr = [0] * n
        st_arr = [max(1, min(12, int(state.stalls[k]))) if respect_state_stalls else 1 for k in range(n)]
        yh_arr = [int(state.yields[k]) & 1 for k in range(n)]
        ru_arr = [0] * n

        # Track pre-BB live barriers: lock each pre-BB barrier bit until its owning
        # instruction executes and drains it!
        locked_pre_mask = self.pre_bb_live_mask

        # Future writes suffix for exact LDG/LDS read-barrier (B0) protection
        future_writes: List[Set[Tuple[str, int]]] = [set() for _ in range(n + 1)]
        for i in range(n - 1, -1, -1):
            future_writes[i] = future_writes[i + 1] | set(seq[i].writes)

        # First consumer of each instruction in `seq`
        first_use = [n] * n
        for i in range(n):
            w = seq[i].writes
            if not w:
                continue
            for c in range(i + 1, n):
                if (w & seq[c].reads) or (w & seq[c].writes):
                    first_use[i] = c
                    break

        # Scoreboard allocation with strict LDG vs LDS channel separation:
        #   - Never mix 300-cycle LDG with 24-cycle LDS on the same barrier!
        #   - Never reuse a pre-BB live barrier until its pre_bb_waits instruction executes!
        wr_pending: List[Set[Tuple[str, int]]] = [set() for _ in range(6)]
        wr_earliest_use = [10**9] * 6
        rd_pending: List[Set[Tuple[str, int]]] = [set() for _ in range(6)]

        for i, ins in enumerate(seq):
            orig_i = state.order[i]
            # 1. Restore any pre-BB barrier wait attached to this instruction
            pre_m = self.pre_bb_waits.get(orig_i, 0)
            if pre_m:
                wt_arr[i] |= pre_m
                locked_pre_mask &= ~pre_m

            # 2. Wait on any BB-internal pending write/read barriers needed by this instruction
            need_wait = 0
            for b in range(6):
                if (wr_pending[b] & ins.reads) or (wr_pending[b] & ins.writes) or (rd_pending[b] & ins.writes):
                    need_wait |= (1 << b)
            if need_wait:
                wt_arr[i] |= need_wait
                for b in range(6):
                    if need_wait & (1 << b):
                        wr_pending[b].clear()
                        wr_earliest_use[b] = 10**9
                        rd_pending[b].clear()

            if ins.is_var_load in (1, 2):
                # Separate channel pools: LDG -> {1, 2}, LDS -> {3, 4, 5} (falling back to any unlocked non-rd bar)
                if ins.is_var_load == 1:
                    pool = [b for b in (1, 2, 3) if not (locked_pre_mask & (1 << b))]
                else:
                    pool = [b for b in (3, 4, 5, 2, 1) if not (locked_pre_mask & (1 << b))]
                if not pool:
                    pool = [b for b in range(1, 6) if not (locked_pre_mask & (1 << b))] or [5]

                pref_b = int(state.bars[i]) if i < len(state.bars) else 7
                free_bs = [x for x in pool if not wr_pending[x]]
                if pref_b in free_bs:
                    b = pref_b
                elif free_bs:
                    b = free_bs[0]
                elif pref_b in pool:
                    b = pref_b
                else:
                    b = min(pool, key=lambda x: abs(wr_earliest_use[x] - first_use[i]))

                wr_arr[i] = b
                wr_pending[b].update(ins.writes)
                wr_earliest_use[b] = min(wr_earliest_use[b], first_use[i])

                if ins.reads & future_writes[i + 1]:
                    # Pick an unlocked read barrier (prefer B0 if unlocked, else pick a free barrier != b)
                    rd_b = 0 if not (locked_pre_mask & 1) else next(
                        (x for x in range(5, -1, -1) if x != b and not (locked_pre_mask & (1 << x)) and not wr_pending[x]),
                        0,
                    )
                    if rd_b != b:
                        rd_arr[i] = rd_b
                        rd_pending[rd_b].update(ins.reads)

        # Drain any pending barriers at the end of the compute BB before BAR.SYNC
        rem_wait = 0
        for b in range(6):
            if wr_pending[b] or rd_pending[b]:
                rem_wait |= (1 << b)
        if rem_wait:
            wt_arr[n - 1] |= rem_wait

        # Enforce exact verified SM86 fixed-latency cumulative stalls across ALL consumers!
        for p in range(n):
            ins_p = seq[p]
            if ins_p.is_var_load == 1 or not ins_p.writes:
                continue
            live_w = set(ins_p.writes)
            for c in range(p + 1, min(n, p + 32)):
                ins_c = seq[c]
                shared = live_w & ins_c.reads
                if shared:
                    if ins_p.is_var_load == 2:
                        # Only need fixed-latency floor if wr_arr[p] == 7 (untracked LDS)
                        need = 28 if wr_arr[p] == 7 else 1
                    else:
                        need = sm86_required_pipe_latency(ins_p.op, ins_c.op, frozenset(shared))
                    cur = sum(st_arr[p:c])
                    if cur < need:
                        st_arr[c - 1] = min(15, st_arr[c - 1] + (need - cur))
                live_w -= set(ins_c.writes)
                if not live_w:
                    break
            if p >= n - 6:
                st_arr[p] = max(st_arr[p], 4)

        for i in range(n):
            if st_arr[i] >= 12:
                yh_arr[i] = 1

        # Recompute exact SM86 operand .reuse flags (post register-bank swizzle!)
        reg_map = state.reg_map
        if enable_reuse:
            mapped_slots = [
                {sb: (reg_map[r] if r < POTTS_MAX_REGS else r) for sb, r in ins.slot_regs.items()}
                for ins in seq
            ]
            mapped_writes = [
                {(reg_map[r] if r < POTTS_MAX_REGS else r) for kk, r in ins.writes if kk == "R"}
                for ins in seq
            ]
            for i in range(n - 1):
                ru = 0
                for sb, mr in mapped_slots[i].items():
                    if mr in mapped_writes[i]:
                        continue
                    for j in range(i + 1, min(n, i + 6)):
                        if mapped_slots[j].get(sb) == mr:
                            ru |= (1 << sb)
                            break
                        if mr in mapped_writes[j] or sb in mapped_slots[j]:
                            break
                ru_arr[i] = ru

        ctrls = [
            ControlWord(st_arr[i], yh_arr[i], wr_arr[i], rd_arr[i], wt_arr[i], ru_arr[i])
            for i in range(n)
        ]
        # Count register-bank conflicts under reg_map
        bank2_conf = 0
        bank4_conf = 0
        for ins in seq:
            rs = [reg_map[r] if r < POTTS_MAX_REGS else r for _, r in sorted(ins.slot_regs.items())]
            if len(rs) == 3:
                if len({r & 1 for r in rs}) == 1:
                    bank2_conf += 1
                if len({r & 3 for r in rs}) < 3:
                    bank4_conf += 1

        stats = {
            "sum_stall": sum(st_arr),
            "yield_count": sum(yh_arr),
            "reuse_count": sum(1 for x in ru_arr if x != 0),
            "bank2_conflicts": bank2_conf,
            "bank4_conflicts": bank4_conf,
        }
        return ctrls, stats

    def canonicalize_state(
        self,
        state: ScheduleState,
        respect_state_stalls: bool = True,
        enable_reuse: bool = True,
        lds_implicit_threshold: int = 0,
    ) -> Tuple[ScheduleState, bytes, Dict[str, int]]:
        """Synthesize legal SM86 controls, emit the CUBIN, AND return a canonical
        ScheduleState whose stalls/yields/bars match the EXACT emitted 128-bit SASS words!
        (Ensures zero feature mismatch between Potts surrogate training and GPU PT-MCMC.)
        """
        assert self.verify_dag_legal(state.order), "ScheduleState violates BB dependency DAG!"
        ctrls, stats = self.synthesize_safe_controls(
            state,
            respect_state_stalls=respect_state_stalls,
            enable_reuse=enable_reuse,
            lds_implicit_threshold=lds_implicit_threshold,
        )
        canon = ScheduleState(
            order=list(state.order),
            stalls=[c.stall for c in ctrls],
            yields=[c.yield_hint for c in ctrls],
            bars=[c.wr for c in ctrls],
            reg_map=list(state.reg_map),
            tag=state.tag,
        )
        buf = bytearray(self.orig_cubin)
        base_pc = self.bb[0].pc
        reg_map = canon.reg_map
        for slot_k, orig_i in enumerate(canon.order):
            ins = self.bb[orig_i]
            lo, hi = ins.lo, ins.hi
            for word_sel, bit_pos, orig_r in ins.reg_fields:
                if orig_r < POTTS_MAX_REGS:
                    new_r = int(reg_map[orig_r])
                    if new_r != orig_r:
                        if word_sel == "lo":
                            lo = (lo & ~(0xFF << bit_pos)) | ((new_r & 0xFF) << bit_pos)
                        else:
                            hi = (hi & ~(0xFF << bit_pos)) | ((new_r & 0xFF) << bit_pos)
            hi = (hi & ~CTRL_MASK_HI) | ctrls[slot_k].encode_hi_bits()
            struct.pack_into("<QQ", buf, self.text_off + base_pc + slot_k * 16, lo, hi)
        return canon, bytes(buf), stats

    def emit_cubin(
        self,
        state: ScheduleState,
        respect_state_stalls: bool = True,
        enable_reuse: bool = True,
        lds_implicit_threshold: int = 0,
        use_raw_baseline: bool = False,
    ) -> Tuple[bytes, Dict[str, int]]:
        """Emit a valid SM86 ELF .cubin for `state` by patching `.text.<kernel>` in memory."""
        if use_raw_baseline:
            return self.orig_cubin, {
                "sum_stall": sum(ins.ctrl.stall for ins in self.bb),
                "yield_count": sum(ins.ctrl.yield_hint for ins in self.bb),
                "reuse_count": sum(1 for ins in self.bb if ins.ctrl.reuse != 0),
                "bank2_conflicts": 0,
                "bank4_conflicts": 0,
            }

        assert self.verify_dag_legal(state.order), "ScheduleState violates BB dependency DAG!"
        ctrls, stats = self.synthesize_safe_controls(
            state,
            respect_state_stalls=respect_state_stalls,
            enable_reuse=enable_reuse,
            lds_implicit_threshold=lds_implicit_threshold,
        )

        buf = bytearray(self.orig_cubin)
        base_pc = self.bb[0].pc
        reg_map = state.reg_map

        for slot_k, orig_i in enumerate(state.order):
            ins = self.bb[orig_i]
            lo, hi = ins.lo, ins.hi
            # Apply bijective register-bank swizzle (M4) directly in 128-bit SM86 machine words!
            for word_sel, bit_pos, orig_r in ins.reg_fields:
                if orig_r < POTTS_MAX_REGS:
                    new_r = int(reg_map[orig_r])
                    if new_r != orig_r:
                        if word_sel == "lo":
                            lo = (lo & ~(0xFF << bit_pos)) | ((new_r & 0xFF) << bit_pos)
                        else:
                            hi = (hi & ~(0xFF << bit_pos)) | ((new_r & 0xFF) << bit_pos)
            hi = (hi & ~CTRL_MASK_HI) | ctrls[slot_k].encode_hi_bits()
            struct.pack_into("<QQ", buf, self.text_off + base_pc + slot_k * 16, lo, hi)

        return bytes(buf), stats

    def emit_fault_injected_cubin(
        self,
        base_state: Optional[ScheduleState] = None,
        fault_kind: str = "strip_lds_wait",
    ) -> Tuple[bytes, Dict[str, object]]:
        """Subsystem 4 Fault Injection: emit a valid, loadable SM86 CUBIN with a deliberate
        low-level SASS concurrency bug (stripped LDS scoreboard `wait` barrier), causing
        silent RAW numerical corruption with ZERO CUDA launch/execution errors!
        """
        if base_state is None:
            cubin_bytes = bytearray(self.orig_cubin)
        else:
            raw_cb, _ = self.emit_cubin(base_state)
            cubin_bytes = bytearray(raw_cb)

        base_pc = self.bb[0].pc
        patched_sites: List[Dict[str, object]] = []
        seq = self.bb if base_state is None else [self.bb[u] for u in base_state.order]

        # Identify barrier bits used EXCLUSIVELY by LDS writes (never LDG, never B0 read-bar,
        # never pre-BB live barriers) so stripping them produces a pure silent FP RAW race
        # without ever corrupting global memory address registers!
        ldg_bar_mask = 0
        lds_bar_mask = 0
        rd_bar_mask = 0
        for slot_k, ins in enumerate(seq):
            off = self.text_off + base_pc + slot_k * 16
            _lo, hi = struct.unpack_from("<QQ", cubin_bytes, off)
            ctrl = ControlWord.decode_hi(hi)
            if ctrl.wr < 6:
                if ins.is_var_load == 1:
                    ldg_bar_mask |= (1 << ctrl.wr)
                elif ins.is_var_load == 2:
                    lds_bar_mask |= (1 << ctrl.wr)
            if ctrl.rd < 6:
                rd_bar_mask |= (1 << ctrl.rd)
        lds_only_mask = lds_bar_mask & ~(ldg_bar_mask | rd_bar_mask | self.pre_bb_live_mask)
        if lds_only_mask == 0:
            lds_only_mask = 0x38 & ~(ldg_bar_mask | rd_bar_mask | self.pre_bb_live_mask)

        n_seq = len(seq)
        for slot_k, ins in enumerate(seq):
            if slot_k >= n_seq - 1:
                continue  # Keep end-of-BB drain barrier intact
            off = self.text_off + base_pc + slot_k * 16
            lo, hi = struct.unpack_from("<QQ", cubin_bytes, off)
            ctrl = ControlWord.decode_hi(hi)

            if fault_kind == "strip_lds_wait":
                # Strip ONLY LDS scoreboard wait bits on FFMA consumers (pure silent FP RAW corruption)
                # Preserve ctrl.stall & ctrl.yield_hint so fixed-latency IMAD.WIDE->LDG address
                # producers straddling this FFMA remain 100% legal (zero misaligned-address traps).
                if ins.op.startswith("FFMA") and (ctrl.wait & lds_only_mask) != 0:
                    new_wait = ctrl.wait & ~lds_only_mask
                    bad_ctrl = ControlWord(
                        stall=ctrl.stall,
                        yield_hint=ctrl.yield_hint,
                        wr=ctrl.wr,
                        rd=ctrl.rd,
                        wait=new_wait,  # <--- STRIPPED LDS SCOREBOARD WAIT ONLY! Pure silent FP RAW race!
                        reuse=ctrl.reuse,
                    )
                    new_hi = (hi & ~CTRL_MASK_HI) | bad_ctrl.encode_hi_bits()
                    struct.pack_into("<QQ", cubin_bytes, off, lo, new_hi)
                    patched_sites.append({
                        "slot": slot_k,
                        "pc": hex(base_pc + slot_k * 16),
                        "asm": ins.asm,
                        "old_wait": hex(ctrl.wait),
                        "new_wait": hex(new_wait),
                    })
            elif fault_kind == "cut_alu_stall":
                # Cut cross-pipe LOP3/SHF -> FADD stall below hardware latency (silent bit race)
                if ins.op.startswith(("LOP3", "SHF")) and ctrl.stall >= 2:
                    bad_ctrl = ControlWord(
                        stall=1,
                        yield_hint=0,
                        wr=ctrl.wr,
                        rd=ctrl.rd,
                        wait=ctrl.wait,
                        reuse=ctrl.reuse,
                    )
                    new_hi = (hi & ~CTRL_MASK_HI) | bad_ctrl.encode_hi_bits()
                    struct.pack_into("<QQ", cubin_bytes, off, lo, new_hi)
                    patched_sites.append({
                        "slot": slot_k,
                        "pc": hex(base_pc + slot_k * 16),
                        "asm": ins.asm,
                        "old_stall": ctrl.stall,
                        "new_stall": 1,
                    })

        # Fallback if baseline used implicit LDS stalls (wr=7): cut stalls on LDS->FFMA gap!
        if fault_kind == "strip_lds_wait" and len(patched_sites) == 0:
            for slot_k, ins in enumerate(seq):
                if ins.op.startswith(("LDS", "FFMA")):
                    off = self.text_off + base_pc + slot_k * 16
                    lo, hi = struct.unpack_from("<QQ", cubin_bytes, off)
                    ctrl = ControlWord.decode_hi(hi)
                    if ctrl.wait != 0 or ctrl.stall > 1:
                        bad_ctrl = ControlWord(1, 0, 7, ctrl.rd, 0, ctrl.reuse)
                        new_hi = (hi & ~CTRL_MASK_HI) | bad_ctrl.encode_hi_bits()
                        struct.pack_into("<QQ", cubin_bytes, off, lo, new_hi)
                        patched_sites.append({
                            "slot": slot_k,
                            "pc": hex(base_pc + slot_k * 16),
                            "asm": ins.asm,
                            "old_wait": hex(ctrl.wait),
                            "new_wait": "0x0",
                        })

        return bytes(cubin_bytes), {
            "fault_kind": fault_kind,
            "num_patched_sites": len(patched_sites),
            "sample_sites": patched_sites[:5],
        }

    def verify_cubin_nvdisasm(self, cubin_bytes: bytes) -> Tuple[bool, str]:
        """Verify that a mutated CUBIN disassembles cleanly with zero errors under nvdisasm."""
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
            tf.write(cubin_bytes)
            tmp_path = tf.name
        try:
            res = subprocess.run(
                [self.nvdisasm, "-hex", tmp_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            ok = (res.returncode == 0) and ("error" not in res.stderr.lower())
            return ok, res.stderr.strip()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def pack_potts_problem(self, theta: np.ndarray, bias: float = 0.0) -> bytes:
        """Pack the exact C struct `PottsProblem` matching kernels/potts_mcmc.cu."""
        n = len(self.bb)
        op_class = np.zeros(POTTS_MAX_N, dtype=np.int32)
        src_reg = np.full(POTTS_MAX_N * 3, -1, dtype=np.int32)
        dst_reg = np.full(POTTS_MAX_N, -1, dtype=np.int32)
        raw_consumer = np.full(POTTS_MAX_N, -1, dtype=np.int32)
        raw_req_lat = np.zeros(POTTS_MAX_N, dtype=np.int32)
        is_var_load = np.zeros(POTTS_MAX_N, dtype=np.int32)
        dep_succ = np.zeros(POTTS_MAX_N * 16, dtype=np.uint32)
        dep_pred = np.zeros(POTTS_MAX_N * 16, dtype=np.uint32)
        swiz = np.zeros(POTTS_MAX_REGS, dtype=np.int32)

        for i, ins in enumerate(self.bb):
            op_class[i] = ins.op_class
            is_var_load[i] = ins.is_var_load
            for sb, r in ins.slot_regs.items():
                if sb < 3 and r < POTTS_MAX_REGS:
                    src_reg[i * 3 + sb] = r
            wr_r = [r for kk, r in ins.writes if kk == "R"]
            if wr_r and wr_r[0] < POTTS_MAX_REGS:
                dst_reg[i] = wr_r[0]

            # Find first RAW consumer in original DAG
            if ins.writes:
                for c in range(i + 1, n):
                    shared = ins.writes & self.bb[c].reads
                    if shared:
                        raw_consumer[i] = c
                        raw_req_lat[i] = sm86_required_pipe_latency(ins.op, self.bb[c].op, shared)
                        break

            for s in self.succs[i]:
                dep_succ[i * 16 + (s >> 5)] |= np.uint32(1 << (s & 31))
            for p in self.preds[i]:
                dep_pred[i * 16 + (p >> 5)] |= np.uint32(1 << (p & 31))

        num_swiz = min(len(self.swizzlable_regs), POTTS_MAX_REGS)
        for j in range(num_swiz):
            swiz[j] = self.swizzlable_regs[j]

        theta_arr = np.asarray(theta, dtype=np.float32).reshape(POTTS_NUM_FEATS)

        buf = bytearray()
        buf += struct.pack("<ii", n, num_swiz)
        buf += op_class.tobytes()
        buf += src_reg.tobytes()
        buf += dst_reg.tobytes()
        buf += raw_consumer.tobytes()
        buf += raw_req_lat.tobytes()
        buf += is_var_load.tobytes()
        buf += struct.pack("<i", 1 if self.pinned_first else 0)
        buf += dep_succ.tobytes()
        buf += dep_pred.tobytes()
        buf += swiz.tobytes()
        buf += theta_arr.tobytes()
        buf += struct.pack("<f", float(bias))
        return bytes(buf)

    def state_to_gpu_arrays(self, state: ScheduleState) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.bb)
        order = np.zeros(POTTS_MAX_N, dtype=np.int16)
        inv_pos = np.zeros(POTTS_MAX_N, dtype=np.int16)
        stalls = np.ones(POTTS_MAX_N, dtype=np.uint8)
        yields = np.zeros(POTTS_MAX_N, dtype=np.uint8)
        bars = np.full(POTTS_MAX_N, 7, dtype=np.uint8)
        reg_map = np.arange(POTTS_MAX_REGS, dtype=np.uint8)

        for k in range(n):
            u = int(state.order[k])
            order[k] = u
            inv_pos[u] = k
            stalls[k] = max(1, min(12, int(state.stalls[k])))
            yields[k] = int(state.yields[k]) & 1
            bars[k] = int(state.bars[k]) & 7
        for r in range(min(len(state.reg_map), POTTS_MAX_REGS)):
            reg_map[r] = int(state.reg_map[r])
        return order, inv_pos, stalls, yields, bars, reg_map
