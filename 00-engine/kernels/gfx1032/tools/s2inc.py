#!/usr/bin/env python3
"""s2inc.py - turn an RDNA2 assembly reference (.s) into a NASM kernel (.inc).

Usage: tools/s2inc.py KERNEL.s > KERNEL.inc

The .s is assembled once with `llvm-mc -show-encoding`; every instruction's
encoding is split into its fields and written back as one of rdna2.inc's
macros, so the .inc builds with NASM alone. verify_isa.sh then checks that
NASM's bytes equal llvm-mc's. Opcode names are derived from the mnemonic
(v_add_f32 -> VOP2_ADD_F32); a name rdna2.inc does not define yet is reported
on stderr with its value, ready to paste.

Header directives in the .s (comment lines):
  // kd: name=gemv_q4k karg=44 lds=0 vgprs=96 [rsrc2=RSRC2_KARG_TGIDX]
  // doc: free text copied into the .inc header (repeatable)
"""
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
MCPU = "gfx1032"


def src(v):
    """9-bit source operand -> rdna2.inc spelling."""
    if v >= 256:
        return f"V({v - 256})"
    named = {106: "R_VCC_LO", 107: "R_VCC_HI", 124: "R_M0", 125: "R_NULL",
             126: "R_EXEC_LO", 255: "LIT"}
    if v in named:
        return named[v]
    if 128 <= v <= 192:
        return f"IK({v - 128})"
    return str(v)          # SGPR number, negative inline ints, float consts


def sdst(v):
    return {106: "R_VCC_LO", 107: "R_VCC_HI", 124: "R_M0", 125: "R_NULL",
            126: "R_EXEC_LO"}.get(v, str(v))


def name_of(prefix, mnem):
    m = mnem.lower()
    for suf in ("_e32", "_e64"):
        if m.endswith(suf):
            m = m[: -len(suf)]
    if prefix == "VOPC":
        m = m.replace("v_cmp_", "", 1)
    else:
        m = re.sub(r"^(v_|s_|global_|ds_)", "", m)
    return f"{prefix}_{m.upper()}"


class Tr:
    def __init__(self, defined):
        self.defined = defined
        self.missing = {}

    def op(self, prefix, mnem, value):
        n = name_of(prefix, mnem)
        if n not in self.defined:
            self.missing[n] = value
        elif self.defined[n] != value:
            sys.exit(f"s2inc: {n} is {self.defined[n]:#x} in rdna2.inc, llvm-mc says {value:#x}")
        return n

    def line(self, mnem, ops, b, label):
        d0 = int.from_bytes(b[0:4], "little")
        d1 = int.from_bytes(b[4:8], "little") if len(b) >= 8 else None
        lit = None
        top9, top7, top6 = d0 >> 23, d0 >> 25, d0 >> 26
        if top9 == 0x17F:                                   # SOPP
            op, imm = (d0 >> 16) & 0x7F, d0 & 0xFFFF
            m = mnem.lower()
            if m == "s_endpgm":
                return "S_ENDPGM", None
            if m == "s_barrier":
                return "S_BARRIER", None
            if m == "s_waitcnt":
                vm = (imm & 0xF) | (((imm >> 14) & 3) << 4)
                return f"S_WAITCNT {vm}, {(imm >> 4) & 7}, {(imm >> 8) & 0x3F}", None
            if label:
                return f"S_CBRANCH {self.op('SOPP', mnem, op)}, {label}", None
            return f"S_SOPP {self.op('SOPP', mnem, op)}, {imm:#x}", None
        if top9 == 0x17D:                                   # SOP1
            s0 = d0 & 0xFF
            r = f"S_SOP1 {self.op('SOP1', mnem, (d0 >> 8) & 0xFF)}, {sdst((d0 >> 16) & 0x7F)}, {src(s0)}"
            return r, (d1 if s0 == 255 else None)
        if top9 == 0x17E:                                   # SOPC
            s0, s1 = d0 & 0xFF, (d0 >> 8) & 0xFF
            r = f"S_SOPC {self.op('SOPC', mnem, (d0 >> 16) & 0x7F)}, {src(s0)}, {src(s1)}"
            return r, (d1 if 255 in (s0, s1) else None)
        if d0 >> 28 == 0xB:                                 # SOPK
            return (f"S_SOPK {self.op('SOPK', mnem, (d0 >> 23) & 0x1F)}, "
                    f"{sdst((d0 >> 16) & 0x7F)}, {d0 & 0xFFFF:#x}"), None
        if d0 >> 30 == 2:                                   # SOP2
            s0, s1 = d0 & 0xFF, (d0 >> 8) & 0xFF
            r = (f"S_SOP2 {self.op('SOP2', mnem, (d0 >> 23) & 0x7F)}, {sdst((d0 >> 16) & 0x7F)}, "
                 f"{src(s0)}, {src(s1)}")
            return r, (d1 if 255 in (s0, s1) else None)
        if top6 == 0x3D:                                    # SMEM
            if (d0 >> 14) & 5:
                sys.exit(f"s2inc: unsupported SMEM form: {mnem} {ops}")
            if (d1 >> 25) != 125:                           # SGPR offset
                return (f"S_LOAD_SO {self.op('SMEM', mnem, (d0 >> 18) & 0xFF)}, {(d0 >> 6) & 0x7F}, "
                        f"{(d0 & 0x3F) * 2}, {d1 >> 25}, {d1 & 0x1FFFFF:#x}"), None
            return (f"S_LOAD {self.op('SMEM', mnem, (d0 >> 18) & 0xFF)}, {(d0 >> 6) & 0x7F}, "
                    f"{(d0 & 0x3F) * 2}, {d1 & 0x1FFFFF:#x}"), None
        if top7 == 0x3F:                                    # VOP1
            s0 = d0 & 0x1FF
            r = f"V_VOP1 {self.op('VOP1', mnem, (d0 >> 9) & 0xFF)}, {(d0 >> 17) & 0xFF}, {src(s0)}"
            return r, (d1 if s0 == 255 else None)
        if top7 == 0x3E:                                    # VOPC
            s0 = d0 & 0x1FF
            r = f"V_VOPC {self.op('VOPC', mnem, (d0 >> 17) & 0xFF)}, {src(s0)}, {(d0 >> 9) & 0xFF}"
            return r, (d1 if s0 == 255 else None)
        if d0 >> 31 == 0:                                   # VOP2
            s0 = d0 & 0x1FF
            if s0 in (0xF9, 0xFA, 0xE9, 0xEA):
                sys.exit(f"s2inc: SDWA/DPP not supported: {mnem} {ops}")
            r = (f"V_VOP2 {self.op('VOP2', mnem, (d0 >> 25) & 0x3F)}, {(d0 >> 17) & 0xFF}, "
                 f"{src(s0)}, {(d0 >> 9) & 0xFF}")
            # VOP2 forms with an inline literal operand (fmamk/fmaak) carry it after
            return r, (d1 if s0 == 255 or len(b) == 8 else None)
        if top6 == 0x35:                                    # VOP3 (a/b)
            s0, s1, s2 = d1 & 0x1FF, (d1 >> 9) & 0x1FF, (d1 >> 18) & 0x1FF
            if 255 in (s0, s1, s2):
                sys.exit(f"s2inc: VOP3 literals need gfx10.3 NSA forms; use an SGPR: {mnem} {ops}")
            r = (f"V_VOP3 {self.op('VOP3', mnem, (d0 >> 16) & 0x3FF)}, {d0 & 0xFF}, {src(s0)}, "
                 f"{src(s1)}, {src(s2)}, {(d0 >> 8) & 0xFF:#x}, {d1 >> 27:#x}")
            return r, None
        if top6 == 0x36:                                    # DS
            if (d0 >> 17) & 1:
                sys.exit(f"s2inc: GDS not supported: {mnem}")
            return (f"DS_OP {self.op('DS', mnem, (d0 >> 18) & 0xFF)}, {d1 >> 24}, {d1 & 0xFF}, "
                    f"{(d1 >> 8) & 0xFF}, {(d1 >> 16) & 0xFF}, {d0 & 0xFFFF:#x}"), None
        if top6 == 0x37:                                    # FLAT / GLOBAL
            glc = (d0 >> 16) & 1
            if (d0 >> 14) & 3 != 2 or (d0 >> 17) & 1 or (d0 >> 12) & 1:
                sys.exit(f"s2inc: unsupported global_* flags: {mnem} {ops}")
            op = self.op("GLOBAL", mnem, (d0 >> 18) & 0xFF)
            off = d0 & 0xFFF
            off = off - 0x1000 if off & 0x800 else off
            saddr, addr = (d1 >> 16) & 0x7F, d1 & 0xFF
            ml = mnem.lower()
            if ml.startswith("global_atomic"):
                if not glc:
                    sys.exit(f"s2inc: global_atomic requires glc: {mnem} {ops}")
                return f"G_ATOMIC_GLC {op}, {d1 >> 24}, {addr}, {(d1 >> 8) & 0xFF}, {saddr}, {off}", None
            suf = "_GLC" if glc else ""
            if ml.startswith("global_store"):
                return f"G_STOREX{suf} {op}, {addr}, {(d1 >> 8) & 0xFF}, {saddr}, {off}", None
            return f"G_LOADX{suf} {op}, {d1 >> 24}, {addr}, {saddr}, {off}", None
        sys.exit(f"s2inc: unknown encoding {d0:#010x} for {mnem} {ops}")


def defined_names():
    out = {}
    for m in re.finditer(r"^%define\s+(\w+)\s+(0x[0-9A-Fa-f]+|\d+)\b",
                         (HERE / "rdna2.inc").read_text(), re.M):
        out[m.group(1)] = int(m.group(2), 0)
    return out


def main():
    path = Path(sys.argv[1])
    text = path.read_text()
    kd = re.search(r"^//\s*kd:\s*(.*)$", text, re.M)
    if not kd:
        sys.exit("s2inc: missing '// kd: name=... karg=... lds=... vgprs=...'")
    kv = dict(x.split("=", 1) for x in kd.group(1).split())
    name = kv["name"]
    docs = re.findall(r"^//\s*doc:\s?(.*)$", text, re.M)

    enc = subprocess.run(
        ["llvm-mc", "-triple", "amdgcn-amd-amdhsa", f"-mcpu={MCPU}",
         "-mattr=+wavefrontsize32", "-show-encoding", str(path)],
        check=True, capture_output=True, text=True).stdout

    tr = Tr(defined_names())
    body, maxv = [], -1
    for raw in enc.splitlines():
        s = raw.strip()
        if not s or s.startswith((".text", ".section", "//", ";")) and "encoding" not in s:
            continue
        m = re.match(r"^\.L(\w+):", s)
        if m:
            body.append(f".{m.group(1)}:")
            continue
        m = re.match(r"^(\S+)\s*(.*?)\s*;\s*encoding:\s*\[(.*?)\]", s)
        if not m:
            continue
        mnem, ops, bytestr = m.groups()
        label = None
        lm = re.search(r"\.L(\w+)", ops)
        if lm and "A" in bytestr:
            label = "." + lm.group(1)
        b = bytes(0 if x.strip() == "A" else int(x, 16) for x in bytestr.split(","))
        for v in re.findall(r"\bv\[?(\d+)(?::(\d+))?\]?", ops):
            maxv = max(maxv, int(v[1] or v[0]))
        macro, lit = tr.line(mnem, ops, b, label)
        if lit is None and len(b) == 8 and macro.split()[0] in ("S_SOP1", "S_SOP2", "S_SOPC", "V_VOP1", "V_VOP2", "V_VOPC"):
            lit = int.from_bytes(b[4:8], "little")
        mac, _, args = macro.partition(" ")
        body.append(f"    {mac:<11} {args:<46} ; {mnem} {ops}".rstrip())
        if lit is not None:
            body.append(f"    dd          0x{lit:08X}")

    if tr.missing:
        sys.stderr.write("s2inc: add to rdna2.inc:\n")
        for n, v in sorted(tr.missing.items()):
            sys.stderr.write(f"%define {n:<24} {v:#04x}\n")
        sys.exit(1)
    vg = int(kv["vgprs"])
    if maxv + 1 > vg:
        sys.exit(f"s2inc: kernel uses v{maxv}, but kd says vgprs={vg}")
    rsrc2 = kv.get("rsrc2", "RSRC2_KARG_TGIDX")
    up = name.upper()
    print(f"; {name}_kernel.inc - RDNA2 (gfx1032).")
    for d in docs:
        print(f";   {d}".rstrip())
    print(f"; Generated from {path.name} by tools/s2inc.py; verify_isa.sh checks the bytes.")
    print()
    print(f"AMD_KD amd_{name}_kd, amd_{name}_code, {kv['karg']}, {kv['lds']}, RSRC1_GFX10({vg}), {rsrc2}")
    print(f"amd_{name}_code:")
    print("\n".join(body))
    print(f"amd_{name}_code_end:")
    print("    S_CODE_END_PAD")
    print(f"amd_{name}_end:")
    print(f"%define AMD_{up}_SIZE (amd_{name}_end - amd_{name}_kd)")


if __name__ == "__main__":
    main()
