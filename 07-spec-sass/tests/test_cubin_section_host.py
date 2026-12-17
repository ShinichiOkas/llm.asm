"""Bind nvdisasm's section and instruction offsets to a CUBIN on the host."""

from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from spec_sass.sass_mutator import SM86CubinMutator


TARGET = [(0x0000791D, 0x000FE20000000000),  # BAR.SYNC
          (0x00007202, 0x000FE40000000F00),  # MOV
          (0x00007202, 0x000FE60000000F00),  # MOV
          (0x0000791D, 0x000FE20000000000)]
OTHER = [TARGET[0], TARGET[2], TARGET[2], TARGET[3]]
TEXT_OFF = 0x100


def fixture():
    names = b"\0.shstrtab\0.text.kernel\0.text.kernel_aux\0"
    blob = bytearray(0x200 + 4 * 64)
    blob[:16] = b"\x7fELF\x02\x01\x01" + bytes(9)
    struct.pack_into("<HHIQQQI6H", blob, 16, 2, 190, 1, 0, 0, 0x200, 86, 64, 0, 0, 64, 4, 1)
    blob[64:64 + len(names)] = names
    for i, (name, stype, off, size) in enumerate([
        (b".shstrtab", 3, 64, len(names)), (b".text.kernel", 1, TEXT_OFF, 64),
        (b".text.kernel_aux", 1, TEXT_OFF + 64, 64),
    ], 1):
        struct.pack_into("<IIQQQQIIQQ", blob, 0x200 + i * 64, names.index(name),
                         stype, 6 if stype == 1 else 0, 0, off, size, 0, 0, 16, 0)
    for base, words in ((TEXT_OFF, TARGET), (TEXT_OFF + 64, OTHER)):
        for i, (lo, hi) in enumerate(words):
            struct.pack_into("<QQ", blob, base + 16 * i, lo, hi)
    return bytes(blob)


def listing(section, instructions, *, bars=(0, 3), skip=()):
    out = [f'        .section {section}, "ax", @progbits']
    for i, (lo, hi) in enumerate(instructions):
        if i in skip:
            continue
        op = "BAR.SYNC 0" if i in bars else "MOV R0, R0"
        out += [f"        /*{i * 16:04x}*/ {op} ; /* 0x{lo:016x} */",
                f"                                  /* 0x{hi:016x} */"]
    return "\n".join(out)


class TestCubinSection(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cubin = Path(folder.name) / "fixture.cubin"
        self.original = fixture()
        self.cubin.write_bytes(self.original)

    def open_listing(self, rows):
        with patch("spec_sass.sass_mutator.subprocess.check_output", return_value=rows):
            return SM86CubinMutator(self.cubin, "kernel")

    def test_prefix_named_kernel_cannot_supply_the_schedule(self):
        rows = listing(".text.kernel_aux", OTHER) + "\n" + listing('".text.kernel"', TARGET)
        mutator = self.open_listing(rows)
        self.assertEqual(len(mutator.all_insns), 4)
        self.assertEqual(mutator.baseline_state().stalls, [2, 3])
        _, emitted, _ = mutator.canonicalize_state(mutator.baseline_state())
        self.assertEqual(emitted[:TEXT_OFF + 16], self.original[:TEXT_OFF + 16])
        self.assertEqual(emitted[TEXT_OFF + 48:], self.original[TEXT_OFF + 48:])
        self.assertEqual(emitted[TEXT_OFF + 16:TEXT_OFF + 48:16], b"\x02\x02")

    def test_difference_between_listing_and_cubin_refused(self):
        with self.assertRaisesRegex(RuntimeError, "does not match CUBIN"):
            self.open_listing(listing(".text.kernel", OTHER))

    def test_missing_instruction_between_barriers_refused(self):
        with self.assertRaisesRegex(RuntimeError, "non-contiguous"):
            self.open_listing(listing(".text.kernel", TARGET, skip=(1,)))

    def test_empty_block_refused_before_optimization(self):
        # A separate two-barrier section with no instructions in between.
        data = bytearray(self.original)
        struct.pack_into("<QQ", data, TEXT_OFF + 16, *TARGET[0])
        self.cubin.write_bytes(data)
        words = [TARGET[0], TARGET[0], *TARGET[2:]]
        rows = listing(".text.kernel", words, bars=(0, 1, 3))
        with self.assertRaisesRegex(RuntimeError, "empty compute block"):
            self.open_listing(rows)


if __name__ == "__main__":
    unittest.main()
