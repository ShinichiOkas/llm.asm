"""Round-trip encoding tests for SM120 L2 policy, 256-bit LDG, UMOV, and PDL macros in sass_sm86.inc."""
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
DENSE = ROOT / "kernels/sm86/dense"


def assemble_sm120(body: str, extra_defs=()):
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "t.asm"
        out = Path(d) / "t.bin"
        src.write_text('bits 64\n%include "sass_sm86.inc"\n' + body + "\n")
        subprocess.check_call(
            ["nasm", "-Werror", "-DSASS_SM120", *extra_defs, f"-I{DENSE}/", "-f", "bin", str(src), "-o", str(out)]
        )
        raw = out.read_bytes()
    assert len(raw) % 16 == 0
    return [struct.unpack_from("<QQ", raw, i) for i in range(0, len(raw), 16)]


class Sm120MacroEncodingsTest(unittest.TestCase):
    def test_pdl_preexit_and_acqbulk_words(self):
        # S_PREEXIT (0x782d) and S_ACQBULK (0x782e), Blackwell Programmatic Dependent Launch
        slots = assemble_sm120("""
            S_PREEXIT CTRL_ALU(1)
            S_ACQBULK CTRL_ALU(1)
        """)
        self.assertEqual(len(slots), 2)
        self.assertEqual(slots[0][0], 0x000000000000782d)
        self.assertEqual(slots[1][0], 0x000000000000782e)
        # Verify control word stall=1, yield=0, wr=7, rd=7
        self.assertEqual((slots[0][1] >> 41) & 0xf, 1)
        self.assertEqual((slots[1][1] >> 41) & 0xf, 1)

    def test_umov_and_init_l2_policies(self):
        slots = assemble_sm120("""
            S_INIT_L2_POLICIES
            S_UMOV_I 64, 0x12345678, CTRL_ALU(1)
            S_UMOV_I 255, 0, CTRL_ALU(1)
        """)
        self.assertEqual(len(slots), 6)
        expected_lo = [
            0x7882 | (8 << 16) | (0 << 32),
            0x7882 | (9 << 16) | (0x12f00000 << 32),
            0x7882 | (4 << 16) | (0 << 32),
            0x7882 | (5 << 16) | (0x14f00000 << 32),
            0x7882 | (64 << 16) | (0x12345678 << 32),
            0x7882 | (255 << 16) | (0 << 32),
        ]
        self.assertEqual([lo for lo, _ in slots], expected_lo)

    def test_ldg_256_efl2_and_policy_loads_stores(self):
        slots = assemble_sm120("""
            S_LDG_E_256_EFL2 8, 12, 2, 64, CTRL_WR(0, 1)
            S_LDG_E_128_L2EF_NO256 16, 2, 0x20, CTRL_WR(1, 1)
            S_LDG_E_128_L2EL 20, 2, 0x40, CTRL_WR(2, 1)
            S_LDG_E_L2EF 4, 2, 0, CTRL_WR(0, 1)
            S_LDG_E_EF256 4, 2, 0, CTRL_WR(0, 1)
            S_LDG_E_128_EF256 8, 2, 0, CTRL_WR(0, 1)
            S_LDG_E_128_STRONG_GPU_L2EL 8, 2, 0, CTRL_WR(0, 1)
            S_STG_E_128_L2EL 2, 0, 8, CTRL_RD(0, 1)
        """)
        self.assertEqual(len(slots), 8)
        # LDG.256 opcode 0x97e, Rd_lo=8 at [23:16], Rd_hi=12 at hi[7:0], imm>>5=2 at [40]
        lo0, hi0 = slots[0]
        self.assertEqual(lo0 & 0xfff, 0x97e)
        self.assertEqual((lo0 >> 16) & 0xff, 8)
        self.assertEqual(hi0 & 0xff, 12)
        self.assertEqual((lo0 >> 40) & 0xffff, 64 >> 5)
        # Descriptor register UR8 (evict_first) vs UR4 (evict_last)
        self.assertEqual((slots[1][0] >> 32) & 0xff, 8)
        self.assertEqual((slots[2][0] >> 32) & 0xff, 4)
        self.assertEqual((slots[7][0] & 0xfff), 0x986)
        self.assertEqual((slots[7][0] >> 32) & 0xff, 8)
        self.assertEqual(slots[7][1] & 0xff, 4)

    def test_optional_nvdisasm_sm120_decode(self):
        nvdisasm = os.environ.get("NVDISASM_SM120") or os.environ.get("NVDISASM") or shutil.which("nvdisasm")
        if not nvdisasm:
            self.skipTest("nvdisasm not installed")
        # Older CUDA toolkits (e.g. 12.6) support SM86/SM89 but reject -b SM120; skip unless SM120-capable.
        with tempfile.NamedTemporaryFile(suffix=".bin") as probe:
            probe.write(struct.pack("<QQ", 0x0000000000007918, 0x000fc00000000000))
            probe.flush()
            chk = subprocess.run([nvdisasm, "-b", "SM120", probe.name], capture_output=True, text=True)
            if chk.returncode != 0:
                self.skipTest(f"{nvdisasm} does not support -b SM120")
        slots = assemble_sm120("""
            S_INIT_L2_POLICIES
            S_PREEXIT CTRL_ALU(1)
            S_ACQBULK CTRL_ALU(1)
            S_LDG_E_256_EFL2 8, 12, 2, 64, CTRL_WR(0, 1)
            S_LDG_E_128_L2EF_NO256 16, 2, 0x20, CTRL_WR(1, 1)
            S_LDG_E_128_L2EL 20, 2, 0x40, CTRL_WR(2, 1)
            S_LDG_E_128_EF256 24, 2, 0, CTRL_WR(3, 1)
            S_STG_E_128_L2EL 2, 0, 8, CTRL_RD(0, 1)
        """)
        with tempfile.NamedTemporaryFile(suffix=".bin") as f:
            for lo, hi in slots:
                f.write(struct.pack("<QQ", lo, hi))
            f.flush()
            out = subprocess.check_output([nvdisasm, "-b", "SM120", f.name], text=True)
        self.assertIn("UMOV", out)
        self.assertIn("LDG.E.EF.EFL2.LTC256B.256", out)
        self.assertIn("STG.E.EL.128", out)
        self.assertNotIn("INVALID", out)


if __name__ == "__main__":
    unittest.main()
