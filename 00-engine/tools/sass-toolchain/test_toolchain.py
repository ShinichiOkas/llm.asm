"""CPU tests. Set NVDISASM to a CUDA 12+ executable for independent decode.
For the Kepler forms, set NVDISASM_SM37 and PTXAS_SM37 to CUDA 11.4's nvdisasm
and ptxas."""
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest

from codec import Control, assemble, instructions
from hazards import audit
from images import Image, read_image
from isa import FORMS, SPECIAL
import kepler
from sass import differential


def findings(source, arch="SM86"):
    return {f.code for f in audit(list(instructions(assemble(source, arch=arch), arch=arch)))}


class CodecTests(unittest.TestCase):
    def test_independent_machine_words(self):
        # Low and high words from NVIDIA's printed hex, including controls.
        for op, lo, hi in [
            ("S2R R0, SR_TID.X | wr=0 stall=4", 0x7919, 0x000e280000002100),
            ("IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160] | stall=1",
             0x00005800ff027624, 0x000fe200078e00ff),
            ("@P0 BRA 0x60 | stall=5", 0x0000005000000947, 0x000fea0003800000),
            ("BRA 0x0 | stall=0 yield=1", 0xfffffff000007947, 0x000fc0000383ffff),
            ("IDP.4A.S8.S8 R7, R0, R5, R4 | stall=1", 0x0000000500077226, 0x000fe20000000604),
            ("IMMA.16816.S8.S8 R16, R0.ROW, R8.COL, RZ | stall=4",
             0x0000000800107237, 0x000fe800004054ff),
            ("HMMA.1684.F32.TF32 R64, R0, R4, R64 | stall=2 wait=0x8",
             0x000000040040723c, 0x008fe40000085040),
            ("IMMA.16816.S8.S8 R20, R2.ROW, R9.COL, RZ | stall=4",
             0x0000000902147237, 0x000fe800004054ff),
        ]:
            with self.subTest(op=op):
                binary = lo.to_bytes(8,"little") + hi.to_bytes(8,"little")
                self.assertEqual(assemble(op), binary)
                self.assertEqual(assemble(next(instructions(binary)).text()), binary)

    def test_labels_forward_and_backward(self):
        code = assemble("head: @!P2 BRA tail\nBRA head\ntail: EXIT")
        forward, back, _ = instructions(code)
        self.assertEqual((forward.guard, forward.branch_target(), back.branch_target()), (10,32,0))
        self.assertEqual(code, assemble("\n".join(i.text() for i in instructions(code))))

    def test_float_bit_patterns(self):
        for bits in ("0x80000000", "0x7fc00123", "0xff800000"):
            s = f"FMUL R2, R3, {bits}"
            code = assemble(s)
            self.assertIn(bits, next(instructions(code)).text())
        self.assertEqual(assemble("FMUL R2, R3, -0.0"), assemble("FMUL R2, R3, 0x80000000"))

    def test_memory_offsets_and_bundles(self):
        for source in ["LDG.E.128 R8, [R2.64-0x100]", "STS.64 [R0], R10",
                       "LDS R15, [0x4]", "IMMA.16832.S8.S8 R12, R8.ROW, R2.COL, RZ"]:
            code = assemble(source)
            self.assertEqual(assemble(next(instructions(code)).text()), code)
        self.assertIn("register-bundle", findings("LDG.E.128 R1, [R2.64] | wr=1"))

    def test_ada_fp8_architecture_gate(self):
        # ptxas 12.8 sm_89 m16n8k32 FP32 accumulator.
        word = 0x004fde000000ec0c << 64 | 0x000000080404727a
        raw = word.to_bytes(16, "little")
        op, = instructions(raw, arch="SM89")
        self.assertEqual(op.form.name, "QMMA.16832.F32.E5M2.E5M2")
        self.assertEqual(assemble(op.text(), arch="SM89"), raw)
        with self.assertRaises(ValueError):
            assemble(op.text(), arch="SM86")
        with self.assertRaises(ValueError):
            list(instructions(raw, arch="SM86"))

    def test_control_roundtrip(self):
        for value in [Control(), Control(15,1,0,5,63,15), Control(0,0,7,7,0,0)]:
            self.assertEqual(Control.decode(value.word()), value)
            self.assertEqual(Control.parse(str(value)), value)

    def test_reject_bad_inputs(self):
        for source in ["NOP | stall=16", "NOP | wait=64", "NOP | wr=-1", "NOP | nope=1",
                       "NOP | yield=0 yield=1", "X: NOP\nX: EXIT", "BRA nowhere",
                       "BRA 3", "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x11]",
                       "MOV R256, R0", "LDG.E R2, [R2.64+0x800000]",
                       "FMUL R2, R7, 0x100000000", "@P2 NOP", "MAGIC R1"]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                assemble(source)
        for bad in [b"\0", bytes(16), bytes([255])*16]:
            with self.assertRaises(ValueError):
                list(instructions(bad))

    def test_cli_roundtrip(self):
        cli = Path(__file__).with_name("sass.py")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "demo.sass"
            out = Path(tmp) / "demo.bin"
            src.write_text("MOV R2, R3\nEXIT")
            subprocess.run([sys.executable, "-B", cli, "asm", src, "-o", out], check=True)
            dis = subprocess.check_output([sys.executable, "-B", cli, "dis", out], text=True)
            self.assertEqual(assemble(dis), out.read_bytes())

    def test_volta_sm70_extended_forms(self):
        # Round-trip all 40 extended SM70-only forms and verify SM86/SM89 gating.
        ops = [
            "BAR.SYNC.DEFER_BLOCKING 0x0 | stall=6",
            "LDG.E.128.CONSTANT.GPU R16, [R24+0x40] | wr=0 stall=4",
            "LDG.E.STRONG.GPU R16, [R24+0x40] | wr=0 stall=4",
            "LDG.E.128.STRONG.GPU R16, [R24+0x40] | wr=0 stall=4",
            "STG.E.STRONG.GPU [R24+0x40], R32 | stall=6",
            "STG.E.128.STRONG.SYS [R24+0x40], R32 | stall=6",
            "STG.E.EF.64.SYS [R24+0x40], R32 | stall=6",
            "STG.E.EF.128.SYS [R24+0x40], R32 | stall=6",
            "ATOMG.E.ADD.STRONG.GPU PT, R16, [R24], R32 | wr=1 stall=4",
            "MEMBAR.ALL.GPU | stall=6",
            *(f"HMMA.884.F32.F32.STEP{s} R16, R24.COL, R32.ROW, R40 | stall=1" for s in range(4)),
            *(f"HMMA.884.F16.F16.STEP{s} R16, R24.{a}, R32.{b}, R40 | stall=1"
              for s in range(2) for a, b in (("ROW", "COL"), ("ROW", "ROW"), ("COL", "ROW"))),
            "CS2R R16, SRZ | stall=1",
            "CS2R R16, SR_GLOBALTIMERLO | stall=1",
            "P2R R16, PR, R24, 0x35 | stall=1",
            "P2R.B1 R16, PR, R24, 0x35 | stall=1",
            "R2P PR, R24, 0x35 | stall=1",
            "R2P PR, R24.B1, 0x35 | stall=1",
            "IADD3 R16, P1, R24, R32, R40 | stall=1",
            "IADD3 R16, P1, R24, 0x35, R40 | stall=1",
            "IADD3 R16, R24, 0x35, -R40 | stall=1",
            "IADD3.X R16, R24, R32, R40, P2, !PT | stall=1",
            "IADD3.X R16, R24, 0x35, R40, P2, !PT | stall=1",
            "ISETP.LT.U32.AND P1, PT, R24, R32, P2 | stall=1",
            "SHFL.IDX PT, R16, R24, R32, 0x1f | wr=2 stall=2",
            "PRMT R16, R24, R32, R40 | stall=1",
            "I2F.F64.U32 R16, R32 | wr=0 stall=1",
            "DMUL R16, R24, R32 | wr=0 stall=1",
            "FRND.F64 R16, R32 | wr=0 stall=1",
            "DADD R16, R24, -R40 | wr=0 stall=1",
            "DFMA R16, R24, R32, R40 | wr=0 stall=1",
            "F2F.F32.F64 R16, R32 | wr=0 stall=1",
        ]
        self.assertEqual(len(ops), 40)
        code = assemble("\n".join(ops), arch="SM70")
        text = "\n".join(i.text("SM70") for i in instructions(code, arch="SM70"))
        self.assertEqual(assemble(text, arch="SM70"), code)
        for op in ops:
            for other in ("SM86", "SM89"):
                with self.subTest(op=op, arch=other), self.assertRaises(ValueError):
                    assemble(op, arch=other)
        with self.assertRaises(ValueError):
            assemble("@P0 BAR.SYNC.DEFER_BLOCKING 0x0", arch="SM70")

    @unittest.skipUnless(os.environ.get("NVDISASM"), "set NVDISASM for CUDA differential")
    def test_nvidia_every_form(self):
        # Encode all forms with distinct legal operands. NVIDIA must decode each
        # and its operand text must independently reproduce every instruction bit.
        values = dict(D="R16", A="R24", B="R32", C="R40", P="P1", Q="P2", S="SR_TID.Z",
                      I="0x35", F="-3.5", H="0x2104", L="0xea", N="0x4", O="0x40",
                      K="0x160", J="0x8", T="start")
        for arch in ("SM70","SM86","SM89"):
            with self.subTest(arch=arch):
                ops = [f.name + " " + f.template.format(**values)
                       for forms in FORMS.values() for f in forms if arch in f.arches]
                code = assemble("start: " + "\n".join(ops), arch=arch)
                image = Image(Path("forms.bin"), code, [(0,"forms")], True)
                differential(image, arch, os.environ["NVDISASM"])

    def test_volta_sm70_architecture_gate(self):
        # ptxas 12.9 sm_70 Volta Tensor Core HMMA.884 + NVLink strong system ops.
        src = "\n".join([
            "HMMA.884.F32.F32.STEP0 R64, R0.ROW, R16.COL, R64 | stall=1",
            "LDG.E.STRONG.SYS R9, [R4] | wr=0 stall=4",
            "STG.E.STRONG.SYS [R2], R8 | stall=6",
            "MEMBAR.ALL.SYS | stall=6",
            "ERRBAR | stall=6",
            "CCTL.IVALL | stall=6",
            "F2F.F16.F32 R28, R28 | wr=0 stall=1",
            "F2I.TRUNC.NTZ R19, R30 | wr=0 stall=1",
        ])
        code = assemble(src, arch="SM70")
        text = "\n".join(i.text("SM70") for i in instructions(code, arch="SM70"))
        self.assertEqual(assemble(text, arch="SM70"), code)
        with self.assertRaises(ValueError):
            assemble("HMMA.884.F32.F32.STEP0 R64, R0.ROW, R16.COL, R64", arch="SM86")
        with self.assertRaises(ValueError):
            assemble("F2I.TRUNC.NTZ R19, R30", arch="SM86")
        with self.assertRaises(ValueError):
            assemble("IMMA.16832.S8.S8 R16, R8.ROW, R4.COL, RZ", arch="SM70")

    def test_arch_mismatch_error_message(self):
        # Mnemonics defined only on another architecture report a targeted arch error.
        with self.assertRaisesRegex(ValueError, r"LDSM\.16\.M88\.2 is not available on SM70"):
            assemble("LDSM.16.M88.2 R0, [R2]", arch="SM70")
        with self.assertRaisesRegex(ValueError, r"IMMA\.16832\.S8\.S8 is not available on SM70"):
            assemble("IMMA.16832.S8.S8 R16, R8.ROW, R4.COL, RZ", arch="SM70")
        with self.assertRaisesRegex(ValueError, r"HMMA\.884\.F32\.F32\.STEP0 is not available on SM86"):
            assemble("HMMA.884.F32.F32.STEP0 R64, R0.ROW, R16.COL, R64", arch="SM86")
        # Completely unknown mnemonics and bad operand syntax keep the generic message.
        with self.assertRaisesRegex(ValueError, r"unknown instruction or operand form"):
            assemble("MAGIC R1", arch="SM70")
        with self.assertRaisesRegex(ValueError, r"unknown instruction or operand form"):
            assemble("IADD3 R0, R1", arch="SM70")

    def test_read_image_deduplicates_aliased_k_symbols(self):
        import shutil
        if not (shutil.which("nasm") and shutil.which("nm") and shutil.which("objcopy")):
            self.skipTest("requires nasm, nm, and objcopy")
        exit_word = assemble("EXIT", arch="SM70")
        lo = int.from_bytes(exit_word[:8], "little")
        hi = int.from_bytes(exit_word[8:], "little")
        asm = (
            "bits 64\n"
            "section .rodata\n"
            "align 16\n"
            "global sass_kernels_start, sass_kernels_end\n"
            "global k_alpha, k_alpha_alias, k_beta\n"
            "sass_kernels_start:\n"
            "k_alpha:\n"
            "k_alpha_alias:\n"
            f"    dq 0x{lo:016x}, 0x{hi:016x}\n"
            "k_beta:\n"
            f"    dq 0x{lo:016x}, 0x{hi:016x}\n"
            "sass_kernels_end:\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "alias.asm"
            obj = Path(tmp) / "alias.o"
            src.write_text(asm, encoding="utf-8")
            subprocess.run(["nasm", "-Werror", "-f", "elf64", "-o", str(obj), str(src)], check=True)
            img = read_image(obj)
            self.assertEqual([off for off, _ in img.entries], [0, 16])
            self.assertEqual(len(img.entries), 2)
            self.assertEqual(img.entries[1][1], "k_beta")


# Kernels in sm37_reference.ptx, compiled by CUDA 11.4.152 ptxas -arch=sm_37.
# Each 64-byte group is a control word followed by seven instructions.
# smoke: two groups; hello_sm37.sass assembles to these words.
PTXAS_SMOKE = [
    0x0880a010a08c10c0, 0x64c03c00089c0006, 0x86400000129c0002, 0x74000000019fc012,
    0x86400000109c000e, 0x51080c00051c0002, 0x74000000021fc00e, 0x60c40800281c000a,
    0x08000000b810a0ac, 0x91081000291c0012, 0x92100c00289c000e, 0xe4800000001c0810,
    0x18000000001c003c, 0x12007ffffc1c003c, 0x85800000001c3c02, 0x85800000001c3c02,
]

# decode_set: five groups.
PTXAS_DECODE_SET = [
    0x0880b8b0a0a08cc0, 0x64c03c00089c0006, 0x86400000109c001a, 0x86400000129c0002,
    0x51081800051c0002, 0x5b681c002a1c001e, 0x180000000000003c, 0x60c40800291c000a,
    0x08830880b8c480ac, 0x74000000021fc02e, 0x93182c00299c000e, 0x600210867f9c0811,
    0xc4800000081c0808, 0x74000000039fc00e, 0x77000000001c003e, 0x4c0008002a9c1016,
    0x088c8c809c8010a0, 0x51080c002a1c000a, 0x8c001440001c1016, 0xb3601c00321c081d,
    0x60c40800281c000a, 0xe4800400029c0012, 0xc2400000011c1815, 0x93182c00289c000e,
    0x08dcb8b8a0a0a0a0, 0x84000000011c1012, 0x84000000029c1012, 0x84000000021c1012,
    0x84000000019c1012, 0x7ae00000001c1412, 0x8540dc00001c0002, 0x7a600000021c141a,
    0x0800bc10a0dcdcdc, 0x78b803e7809c181e, 0x78b803e5811c1c1e, 0x78b803e1801c1c26,
    0xe2c8000004a01826, 0xe4800000001c0824, 0x18000000001c003c, 0x12007ffffc1c003c,
]


def code_bytes(words):
    return b"".join(w.to_bytes(8, "little") for w in words)


def cubin_text_sections(data):
    """The code of each kernel in an ELF64 cubin: {name: .text.name bytes}."""
    shoff, = struct.unpack_from("<Q", data, 0x28)
    entsize, count, names = struct.unpack_from("<HHH", data, 0x3a)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * entsize)
                for i in range(count)]
    strtab = sections[names][4]
    out = {}
    for name_off, _, _, _, offset, size, *_ in sections:
        name = data[strtab + name_off:data.index(b"\0", strtab + name_off)].decode()
        if name.startswith(".text."):
            out[name[6:]] = data[offset:offset + size]
    return out


def without_uncontrolled_tail(code):
    """ptxas can end a kernel with a 64-byte group of BRA-to-self and NOPs that
    has no control word. It follows EXIT and never runs. kepler.py rejects it."""
    while code and int.from_bytes(code[-64:-56], "little") >> 58 != 0b10:
        code = code[:-64]
    return code


def kepler_samples(seed, per_form):
    """Random encodings of every SM37 form: guards, fields and flag bits."""
    rng = random.Random(seed)
    words = []
    for f in kepler.FORMS:
        for _ in range(per_form):
            pc = kepler.slot_pc(len(words))
            w = f.base
            if f.guarded:
                w |= kepler.GUARD.insert(rng.randrange(16))
            for key in f.keys:
                field = kepler.FIELDS[key]
                if field.kind == "special":
                    v = rng.choice(list(SPECIAL))
                elif field.kind == "target":
                    v = rng.randrange(-(1 << 20), 1 << 20) * 8
                    if (pc + 8 + v) % 64 == 8:
                        v -= 8
                    v %= 1 << 24
                else:
                    v = rng.randrange(1 << field.bits)
                w |= field.insert(v)
            for bit in f.flags:
                w |= rng.randrange(2) << bit
            words.append((f, w))
    return words


def kepler_image(words, sched=0x20):
    code = bytearray()
    for g in range(0, len(words), kepler.GROUP):
        chunk = words[g:g+kepler.GROUP]
        chunk += [kepler.NOP] * (kepler.GROUP - len(chunk))
        code += kepler.control_word([sched] * kepler.GROUP).to_bytes(8, "little")
        for w in chunk:
            code += w.to_bytes(8, "little")
    return bytes(code)


class KeplerTests(unittest.TestCase):
    def test_ptxas_words(self):
        # Instructions from CUDA 11.4 ptxas for sm_37, as nvdisasm prints them.
        for text, word in [
            ("MOV R1, c[0x0][0x44]", 0x64c03c00089c0006),
            ("S2R R6, SR_TID.X", 0x86400000109c001a),
            ("IMAD R0, R0, c[0x0][0x28], R6", 0x51081800051c0002),
            ("ISETP.GE.AND P0, PT, R0, c[0x0][0x150], PT", 0x5b681c002a1c001e),
            ("@P0 EXIT", 0x180000000000003c),
            ("ISCADD R2.CC, R0, c[0x0][0x148], 0x2", 0x60c40800291c000a),
            ("IMAD.HI.X R3, R0, R11, c[0x0][0x14c]", 0x93182c00299c000e),
            ("LDG.E.P R4, [R2]", 0x600210867f9c0811),
            ("LDG.E.128.P R4, [R4]", 0x600310be7f9c1011),
            ("LD.E R2, [R2+0x10]", 0xc4800000081c0808),
            ("ST.E.CS.U16 [R8+0x8], R21", 0xf2800000041c2054),
            ("FFMA R5, R4, c[0x0][0x154], R2", 0x4c0008002a9c1016),
            ("FFMA R5, R4, R5, c[0x2][0x0]", 0x8c001440001c1016),
            ("FFMA R4, R0, 3, -R4", 0x94101202001c0011),
            ("FMUL R6, R5, R4", 0xe3400000021c141a),
            ("@!P0 FMUL R8, R8, 0.000244140625", 0xc34001cc00202021),
            ("FMUL32I R4, R3, 1.4426950216293334961", 0x201fdc551d9c0c12),
            ("@!P0 FADD R9, -R6, R9", 0xe2c8000004a01826),
            ("FADD R7, |R10|, -RZ", 0xe2c300007f9c281e),
            ("MUFU.RSQ R4, R4", 0x84000000029c1012),
            ("STS [R5], R4", 0x7ae00000001c1412),
            ("LDS.64 R4, [0x10]", 0x7a680000081ffc12),
            ("BAR.SYNC 0x0", 0x8540dc00001c0002),
            ("SHFL.DOWN PT, R3, R8, 0x10, 0x1f", 0x78b803e5881c200e),
            ("SHFL.IDX PT, R6, R5, R6, 0x1f", 0x78b803e1031c141a),
            ("ISETP.EQ.OR P0, PT, R4, 0x7, !P0", 0xb3292000039c101d),
            ("FSETP.GEU.AND P0, PT, |R4|, 1.175494350822287508e-38, PT", 0xb5f01c04001c121d),
            ("@!P0 BRA 0x40", 0x12007fff9820003c),  # at 0x108: a group's address
            ("SSY 0x118", 0x148000007c000000),       # at 0x18
            ("I2F.F32.S8 R10, R2.B1", 0xe5c01000011c882a),
            ("IADD32I R3, R2, -0x1", 0x407fffffff9c080d),
        ]:
            with self.subTest(text=text):
                pc = {"@!P0 BRA 0x40": 0x108, "SSY 0x118": 0x18}.get(text, 0x8)
                self.assertEqual(kepler.encode(text, pc, {}), word)
                op = kepler.decode(word, pc)
                self.assertEqual(kepler.encode(op.text().rsplit(" | ", 1)[0], pc, {}), word)

    def test_hello_sm37_matches_ptxas(self):
        source = Path(__file__).with_name("hello_sm37.sass").read_text()
        self.assertEqual(kepler.assemble(source), code_bytes(PTXAS_SMOKE))

    def test_ptxas_kernel_roundtrip(self):
        code = code_bytes(PTXAS_DECODE_SET)
        ops = list(kepler.instructions(code))
        self.assertEqual(len(ops), 35)
        self.assertEqual(ops[0].sched, 0x30)
        self.assertEqual([op.form.root for op in ops[-2:]], ["EXIT", "BRA"])
        self.assertEqual(kepler.assemble("\n".join(op.text() for op in ops)), code)

    def test_control_word(self):
        scheds = kepler.schedules(0x0880b8b0a0a08cc0)
        self.assertEqual(scheds, [0x30, 0x23, 0x28, 0x28, 0x2c, 0x2e, 0x20])
        self.assertEqual(kepler.control_word(scheds), 0x0880b8b0a0a08cc0)
        for bad in (0x64c03c00089c0006, 0x0880b8b0a0a08cc1):
            with self.assertRaises(ValueError):
                kepler.schedules(bad)

    def test_every_form_roundtrip(self):
        for f, w in kepler_samples(seed=37, per_form=8):
            with self.subTest(form=f.name_template, word=hex(w)):
                op = kepler.decode(w, 0x8)
                self.assertIs(op.form, f)
                self.assertEqual(kepler.encode(op.text().rsplit(" | ", 1)[0], 0x8, {}), w)

    def test_forms_never_overlap(self):
        forms = kepler.FORMS
        for i, a in enumerate(forms):
            for b in forms[i+1:]:
                if (a.base ^ b.base) & a.fixed & b.fixed == 0:
                    self.fail(f"{a.name_template} {a.template!r} and {b.name_template} {b.template!r}")

    def test_labels_groups_and_padding(self):
        source = "\n".join(["top: S2R R0, SR_TID.X | sched=0x20"] +
                            ["IADD32I R0, R0, 0x1 | sched=0x20"] * 6 +
                            ["second: @P0 BRA top | sched=0x20", "BRA second | sched=0x20",
                             "BRA third | sched=0x20", "third: EXIT | sched=0x20"])
        code = kepler.assemble(source)
        self.assertEqual(len(code), 128)
        ops = list(kepler.instructions(code))
        # A group's first instruction is reached through the group's address.
        self.assertEqual([op.branch_target() for op in ops[7:10]], [0x0, 0x40, 0x60])
        self.assertEqual(ops[11].word, kepler.NOP)
        self.assertEqual(ops[11].sched, kepler.PAD_SCHED)
        self.assertEqual(kepler.assemble("\n".join(op.text() for op in ops)), code)

    def test_float_immediates(self):
        self.assertEqual(kepler.encode("FMUL R2, R3, 0.5", 8, {}),
                         kepler.encode("FMUL R2, R3, 0x3f000000", 8, {}))
        self.assertIn("0x3f000000", kepler.decode(kepler.encode("FMUL R2, R3, 0.5", 8, {}), 8).text())
        # A 32-bit pattern goes in FMUL32I; FMUL holds only the top 20 bits.
        kepler.encode("FMUL32I R2, R3, 1.1", 8, {})
        with self.assertRaises(ValueError):
            kepler.encode("FMUL R2, R3, 1.1", 8, {})

    def test_reject_bad_inputs(self):
        for source in ["NOP", "NOP | sched=0x100", "NOP | stall=1", "MAGIC R1 | sched=0",
                       "MOV R256, R0 | sched=0", "MOV R1, c[0x0][0x42] | sched=0",
                       "LDG.E R2, [R2+0x10] | sched=0", "BRA 0x4 | sched=0",
                       "BRA 0x48 | sched=0", "SSY nowhere | sched=0", "@P0 SSY 0x0 | sched=0",
                       "x: NOP | sched=0\nx: NOP | sched=0"]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                kepler.assemble(source)
        with self.assertRaises(ValueError):
            kepler.assemble("NOP | sched=0", base=8)
        for bad in [bytes(8), bytes(64), b"\xff" * 64]:
            with self.assertRaises(ValueError):
                list(kepler.instructions(bad))

    def test_reject_missing_required_operands(self):
        for mnemonic in ("MOV", "IADD32I", "LDG.E", "STS", "BRA", "@P0 BRA"):
            source = f"{mnemonic} | sched=0x20"
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "operand form"):
                kepler.assemble(source)

    def test_operand_free_instructions_roundtrip(self):
        source = "NOP | sched=0x20\nEXIT | sched=0x20"
        code = kepler.assemble(source)
        instructions = list(kepler.instructions(code))
        self.assertEqual([op.form.root for op in instructions[:2]], ["NOP", "EXIT"])
        self.assertEqual(kepler.assemble("\n".join(op.text() for op in instructions)), code)

    def test_cli_roundtrip(self):
        cli = Path(__file__).with_name("sass.py")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "demo.sass"
            out = Path(tmp) / "demo.bin"
            src.write_text("MOV R2, R3 | sched=0x20\nEXIT | sched=0x20")
            subprocess.run([sys.executable, "-B", cli, "asm", "--arch", "SM37", src, "-o", out],
                           check=True)
            dis = subprocess.check_output([sys.executable, "-B", cli, "dis", "--arch", "SM37", out],
                                          text=True)
            self.assertEqual(kepler.assemble(dis), out.read_bytes())

    @unittest.skipUnless(os.environ.get("NVDISASM_SM37"), "set NVDISASM_SM37 to CUDA 11.4 nvdisasm")
    def test_nvidia_sm37(self):
        # NVIDIA must decode every sample of every form, and its text must
        # encode back to the same word. Also the ptxas kernel, as a whole.
        nv = os.environ["NVDISASM_SM37"]
        for seed in (1, 2, 3):
            words = [w for _, w in kepler_samples(seed, per_form=8)]
            kepler.differential(kepler_image(words), f"forms-{seed}.bin", nv)
        kepler.differential(code_bytes(PTXAS_DECODE_SET), "decode_set.bin", nv)

    @unittest.skipUnless(os.environ.get("PTXAS_SM37"), "set PTXAS_SM37 to CUDA 11.4 ptxas")
    def test_ptxas_sm37_reference(self):
        # Recompile the reference kernels: ptxas must still emit the golden
        # words above, and every kernel must decode and assemble back to its
        # own bytes. With NVDISASM_SM37 set, NVIDIA must agree on each one.
        ptx = Path(__file__).with_name("sm37_reference.ptx")
        with tempfile.TemporaryDirectory() as tmp:
            cubin = Path(tmp) / "sm37_reference.cubin"
            subprocess.run([os.environ["PTXAS_SM37"], "-arch=sm_37", ptx, "-o", cubin],
                           check=True, capture_output=True)
            kernels = cubin_text_sections(cubin.read_bytes())
        self.assertEqual(sorted(kernels), ["decode_set", "gemv_q8", "ldg", "misc", "smoke"])
        self.assertEqual(kernels["smoke"], code_bytes(PTXAS_SMOKE))
        self.assertEqual(kernels["decode_set"], code_bytes(PTXAS_DECODE_SET))
        nv = os.environ.get("NVDISASM_SM37")
        for name, code in sorted(kernels.items()):
            with self.subTest(kernel=name):
                code = without_uncontrolled_tail(code)
                ops = list(kepler.instructions(code))
                self.assertEqual(kepler.assemble("\n".join(op.text() for op in ops)), code)
                if nv:
                    kepler.differential(code, f"{name}.bin", nv)


class AuditTests(unittest.TestCase):
    def test_explicit_wait_fixes_xu_reuse(self):
        start = "MUFU.EX2 R3, R2 | wr=0 stall=2\n"
        self.assertIn("xu-barrier-reuse", findings(start + "MUFU.RCP R7, R8 | wr=0"))
        self.assertFalse(findings(start + "MUFU.RCP R7, R3 | wr=0 wait=1 stall=2\nEXIT | wait=1"))

    def test_cfg_merge_and_backedge(self):
        body = "@P0 BRA join\nMUFU.RSQ R8, R4 | wr=1\njoin: MUFU.RSQ R9, R3 | wr=1"
        self.assertIn("xu-barrier-reuse", findings(body))
        self.assertIn("xu-barrier-reuse", findings("loop: F2I.NTZ R3, R2 | wr=1\nBRA loop"))
        self.assertNotIn("xu-barrier-reuse", findings(body.replace("join: MUFU","join: NOP | wait=2\nMUFU")))

    def test_lsu_raw_war(self):
        self.assertIn("scoreboard-RAW", findings("LDG.E.128 R8, [R4.64] | wr=2\nMOV R16, R11"))
        self.assertIn("scoreboard-WAR", findings("STG.E [R4.64], R8 | rd=1\nMOV R5, RZ"))
        self.assertFalse(findings("LDG.E R8, [R4.64] | wr=2 stall=2\nMOV R10, R8 | wait=4"))

    def test_wait_right_behind_the_barrier_it_waits_on(self):
        # The barrier is set a cycle after issue: stall 1 lets the next wait pass early.
        self.assertIn("scoreboard-early-wait", findings("LDG.E R8, [R4.64] | wr=2\nMOV R10, R8 | wait=4"))
        self.assertIn("scoreboard-early-wait", findings("STG.E [R4.64], R8 | rd=1 stall=0\nMOV R5, RZ | wait=2"))
        self.assertIn("scoreboard-early-wait", findings("MUFU.EX2 R3, R2 | wr=3\nMUFU.EX2 R5, R4 | wr=3 wait=8"))
        self.assertNotIn("scoreboard-early-wait", findings("LDG.E R8, [R4.64] | wr=2\nNOP\nMOV R10, R8 | wait=4"))
        self.assertNotIn("scoreboard-early-wait", findings("LDG.E R8, [R4.64] | wr=2\nMOV R10, R9 | wait=8"))

    def test_volta_sm70_wide_lsu_and_hmma_hazards(self):
        # SM70 global loads/stores carry .SYS after .64/.128; upper bundle regs and alignment must still be checked.
        self.assertIn("scoreboard-RAW", findings("LDG.E.128.SYS R8, [R4] | wr=2\nMOV R16, R11", arch="SM70"))
        self.assertIn("scoreboard-RAW", findings("LDG.E.128.STRONG.SYS R8, [R4] | wr=2\nMOV R16, R11", arch="SM70"))
        self.assertIn("scoreboard-WAR", findings("STG.E.64.SYS [R4], R8 | rd=1\nMOV R9, RZ", arch="SM70"))
        self.assertIn("register-bundle", findings("LDG.E.128.SYS R10, [R4] | wr=2", arch="SM70"))
        self.assertIn("register-bundle", findings("STG.E.64.SYS [R4], R9 | rd=1", arch="SM70"))
        self.assertIn("tensor-latency", findings("HMMA.884.F32.F32.STEP0 R64, R0.ROW, R16.COL, R64\nMOV R8, R65", arch="SM70"))

    def test_tensor_latency_and_bank(self):
        for op in ("HMMA.16816.F32 R16, R8, R4, RZ",
                   "IMMA.16832.S8.S8 R16, R8.ROW, R4.COL, RZ"):
            self.assertIn("tensor-latency", findings(op + "\nMOV R8, R17"))
            self.assertNotIn("tensor-latency", findings(op + " | stall=12 yield=1\n"
                                                       "NOP | stall=12 yield=1\nMOV R8, R17"))
        self.assertIn("register-bank", findings("FFMA R2, R4, R6, R8"))
        self.assertNotIn("register-bank", findings("FFMA R2, R4, R5, R8"))

    def test_reserved_and_control_flow(self):
        self.assertEqual(findings("NOP | stall=12 rd=6"), {"stall-yield","barrier-index"})
        self.assertIn("branch-target", findings("BRA 0x100"))
        self.assertEqual(findings("EXIT\nMUFU.EX2 R2, R3 | wr=0\nMUFU.RCP R4, R5 | wr=0"), set())

    def test_volta_sm70_extended_hazards(self):
        # 64-bit pair widths on CS2R and FP64 forms, XU barrier reuse, ATOMG LSU tracking, HMMA.884.F16.
        self.assertIn("register-bundle", findings("CS2R R9, SRZ", arch="SM70"))
        self.assertIn("scoreboard-RAW", findings("CS2R R8, SR_GLOBALTIMERLO | wr=0\nMOV R16, R9", arch="SM70"))
        self.assertIn("register-bundle", findings("ATOMG.E.ADD.STRONG.GPU PT, R8, [R5], R10 | wr=0", arch="SM70"))
        self.assertIn("scoreboard-WAR", findings("ATOMG.E.ADD.STRONG.GPU PT, RZ, [R4], R10 | rd=1\nMOV R5, RZ", arch="SM70"))
        self.assertIn("untracked-result", findings("ATOMG.E.ADD.STRONG.GPU PT, R8, [R4], R10", arch="SM70"))
        self.assertNotIn("untracked-result", findings("ATOMG.E.ADD.STRONG.GPU PT, RZ, [R4], R10", arch="SM70"))
        self.assertIn("tensor-latency", findings("HMMA.884.F16.F16.STEP0 R64, R0.ROW, R16.COL, R64\nMOV R8, R65", arch="SM70"))
        self.assertIn("register-bundle", findings("LDG.E.128.STRONG.GPU R10, [R4] | wr=0", arch="SM70"))
        self.assertIn("scoreboard-WAR", findings("STG.E.EF.128.SYS [R4], R8 | rd=1\nMOV R11, RZ", arch="SM70"))
        for bad in ("I2F.F64.U32 R9, R2 | wr=0", "FRND.F64 R8, R3 | wr=0",
                    "F2F.F32.F64 R9, R3 | wr=0", "DMUL R8, R4, R3 | wr=0",
                    "DADD R8, R4, -R3 | wr=0", "DFMA R8, R4, R6, R3 | wr=0"):
            with self.subTest(bad=bad):
                self.assertIn("register-bundle", findings(bad, arch="SM70"))
        self.assertIn("scoreboard-RAW", findings("DMUL R8, R4, R6 | wr=0\nMOV R16, R9", arch="SM70"))
        self.assertIn("xu-barrier-reuse", findings("I2F.F64.U32 R8, R2 | wr=0\nDMUL R10, R4, R6 | wr=0", arch="SM70"))
        self.assertIn("xu-barrier-reuse", findings("FRND.F64 R8, R4 | wr=0\nDFMA R10, R4, R6, R12 | wr=0", arch="SM70"))
        self.assertIn("xu-barrier-reuse", findings("DADD R8, R4, -R6 | wr=0\nF2F.F32.F64 R10, R12 | wr=0", arch="SM70"))
        self.assertIn("scoreboard-RAW", findings("IADD3 R8, P1, R2, R4, R6 | wr=0\nIADD3.X R10, R2, R4, R6, P1, !PT", arch="SM70"))

    def test_volta_sm70_pr_mask_hazards(self):
        # P2R/P2R.B1 read and R2P (B0/B1) write the P0..P6 bits selected by the low 7 bits of the immediate mask.
        for p2r in ("P2R R10, PR, RZ, {mask}", "P2R.B1 R10, PR, RZ, {mask}"):
            with self.subTest(p2r=p2r):
                self.assertIn("scoreboard-RAW", findings(
                    f"IADD3 R8, P1, R2, R3, R4 | wr=0\n{p2r.format(mask='0x2')}", arch="SM70"))
                self.assertNotIn("scoreboard-RAW", findings(
                    f"IADD3 R8, P1, R2, R3, R4 | wr=0\n{p2r.format(mask='0x4')}", arch="SM70"))
                self.assertNotIn("scoreboard-RAW", findings(
                    f"IADD3 R8, P1, R2, R3, R4 | wr=0\n{p2r.format(mask='0x200')}", arch="SM70"))
                self.assertEqual(findings(
                    f"IADD3 R8, P1, R2, R3, R4 | wr=0 stall=2\n{p2r.format(mask='0x2')} | wait=1", arch="SM70"), set())
        for r2p in ("R2P PR, R4, {mask}", "R2P PR, R4.B1, {mask}"):
            with self.subTest(r2p=r2p):
                self.assertIn("scoreboard-RAW", findings(
                    f"{r2p.format(mask='0x2')} | wr=0\n@P1 MOV R8, R9", arch="SM70"))
                self.assertNotIn("scoreboard-RAW", findings(
                    f"{r2p.format(mask='0x4')} | wr=0\n@P1 MOV R8, R9", arch="SM70"))
                self.assertEqual(findings(
                    f"{r2p.format(mask='0x2')} | wr=0 stall=2\n@P1 MOV R8, R9 | wait=1", arch="SM70"), set())
                self.assertIn("scoreboard-WAW", findings(
                    f"IADD3 R8, P1, R2, R3, R4 | wr=0\n{r2p.format(mask='0x2')}", arch="SM70"))
                self.assertNotIn("scoreboard-WAW", findings(
                    f"IADD3 R8, P1, R2, R3, R4 | wr=0\n{r2p.format(mask='0x4')}", arch="SM70"))
        for p2r, r2p in (("P2R R10, PR, RZ, {mask}", "R2P PR, R4, {mask}"),
                         ("P2R.B1 R10, PR, RZ, {mask}", "R2P PR, R4.B1, {mask}")):
            with self.subTest(p2r=p2r, r2p=r2p):
                self.assertIn("scoreboard-WAR", findings(
                    f"{p2r.format(mask='0x2')} | rd=1\n{r2p.format(mask='0x2')}", arch="SM70"))
                self.assertNotIn("scoreboard-WAR", findings(
                    f"{p2r.format(mask='0x2')} | rd=1\n{r2p.format(mask='0x4')}", arch="SM70"))
                # Bit 7 (PT) is read-only/always-true and must not create a P7 hazard.
                self.assertEqual(findings(
                    f"{r2p.format(mask='0x80')} | wr=0\n{p2r.format(mask='0x80')}", arch="SM70"), set())
                self.assertEqual(findings(
                    f"{r2p.format(mask='0xff')} | wr=0\n{p2r.format(mask='0x80')}", arch="SM70"), set())
                raw_all = audit(list(instructions(assemble(
                    f"{r2p.format(mask='0xff')} | wr=0\n{p2r.format(mask='0xff')}", arch="SM70"), arch="SM70")))
                self.assertEqual([(f.code, f.detail) for f in raw_all],
                                 [("scoreboard-RAW", "B0: P0,P1,P2,P3,P4,P5,P6")])


if __name__ == "__main__":
    unittest.main()
