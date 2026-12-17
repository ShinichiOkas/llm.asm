#!/usr/bin/env python3
"""Verify msr_rd_safe and msr_wr_safe read g_msr_ok while holding g_msr_lock."""

import pathlib
import re
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent

INSN_RE = re.compile(r"^\s*([0-9a-f]+):\s+((?:[0-9a-f]{2}\s)+)\s*(.*)$")
RELOC_RE = re.compile(r"^\s*([0-9a-f]+):\s+R_X86_64_PC32\s+\.bss(?:\+0x([0-9a-f]+)|-0x([0-9a-f]+))?$")
SYM_RE = re.compile(r"^([0-9a-f]+)\s+<([^>]+)>:$")


def parse_bss_symbols(obj_path: pathlib.Path) -> dict[str, int]:
    out = subprocess.check_output(["nm", str(obj_path)], text=True)
    syms = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] in ("b", "B"):
            syms[parts[2]] = int(parts[0], 16)
    return syms


def parse_function_accesses(obj_path: pathlib.Path, fn_prefix: str, bss_by_off: dict[int, str]):
    out = subprocess.check_output(["objdump", "-dr", str(obj_path)], text=True)
    in_fn = False
    events = []  # (addr, mnemonic, target_symbol_or_None)
    last_insn = None  # (addr, next_addr, mnemonic)

    for line in out.splitlines():
        m_sym = SYM_RE.match(line)
        if m_sym:
            name = m_sym.group(2)
            in_fn = name == fn_prefix or name.startswith(fn_prefix + ".")
            last_insn = None
            continue
        if not in_fn:
            continue

        m_insn = INSN_RE.match(line)
        if m_insn:
            addr = int(m_insn.group(1), 16)
            nbytes = len(m_insn.group(2).split())
            text = m_insn.group(3).strip()
            mnemonic = text.split()[0] if text else ""
            last_insn = (addr, addr + nbytes, mnemonic)
            if mnemonic in ("rdmsr", "wrmsr"):
                events.append((addr, mnemonic, None))
            continue

        m_rel = RELOC_RE.match(line)
        if m_rel and last_insn is not None:
            rel_off = int(m_rel.group(1), 16)
            if m_rel.group(2) is not None:
                addend = int(m_rel.group(2), 16)
            elif m_rel.group(3) is not None:
                addend = -int(m_rel.group(3), 16)
            else:
                addend = 0
            addr, next_addr, mnemonic = last_insn
            bss_off = addend + (next_addr - rel_off)
            sym = bss_by_off.get(bss_off)
            if sym is not None:
                events.append((addr, mnemonic, sym))

    return events


class TestOsMsrLockOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.boot_o = pathlib.Path(cls._tmp.name) / "boot.o"
        subprocess.run(
            [
                "nasm", "-f", "elf64",
                "-DBARE_METAL", "-DFAST_Q8=1", "-DAVX1=0", "-DSSE2=0",
                "-DMAX_CHAT_SESSIONS=1", "-DTLOG=0", "-DNET=0",
                f"-I{ROOT / 'shared'}/",
                f"-I{ROOT / '02-baremetal-os'}/",
                str(ROOT / "02-baremetal-os" / "boot.asm"),
                "-o", str(cls.boot_o),
            ],
            check=True,
        )
        syms = parse_bss_symbols(cls.boot_o)
        for name in ("g_msr_probe", "g_msr_ok", "g_msr_lock"):
            assert name in syms, f"missing .bss symbol {name}"
        cls.bss_by_off = {off: name for name, off in syms.items()}

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _assert_locked_ok_read(self, fn_name: str, msr_insn: str):
        events = parse_function_accesses(self.boot_o, fn_name, self.bss_by_off)
        msr_idx = next((i for i, e in enumerate(events) if e[1] == msr_insn), None)
        self.assertIsNotNone(msr_idx, f"{fn_name} missing {msr_insn}")

        post = events[msr_idx + 1:]
        syms_after_msr = [e[2] for e in post if e[2] is not None]
        self.assertIn("g_msr_lock", syms_after_msr, f"{fn_name} never releases g_msr_lock")
        self.assertIn("g_msr_ok", syms_after_msr, f"{fn_name} never reads g_msr_ok after {msr_insn}")
        self.assertIn("g_msr_probe", syms_after_msr, f"{fn_name} never clears g_msr_probe after {msr_insn}")

        unlock_idx = syms_after_msr.index("g_msr_lock")
        after_unlock = syms_after_msr[unlock_idx + 1:]
        before_unlock = syms_after_msr[:unlock_idx]

        self.assertIn(
            "g_msr_probe", before_unlock,
            f"{fn_name}: g_msr_probe must be cleared before unlocking g_msr_lock ({syms_after_msr})",
        )
        self.assertIn(
            "g_msr_ok", before_unlock,
            f"{fn_name}: g_msr_ok must be read before unlocking g_msr_lock ({syms_after_msr})",
        )
        self.assertNotIn(
            "g_msr_ok", after_unlock,
            f"{fn_name}: g_msr_ok accessed after unlocking g_msr_lock ({syms_after_msr})",
        )
        self.assertNotIn(
            "g_msr_probe", after_unlock,
            f"{fn_name}: g_msr_probe accessed after unlocking g_msr_lock ({syms_after_msr})",
        )

    def test_msr_rd_safe_reads_ok_under_lock(self):
        self._assert_locked_ok_read("msr_rd_safe", "rdmsr")

    def test_msr_wr_safe_reads_ok_under_lock(self):
        self._assert_locked_ok_read("msr_wr_safe", "wrmsr")


if __name__ == "__main__":
    unittest.main()
