#!/usr/bin/env python3
"""Generate the QMD v03_00 -> v05_00 field translation table for Blackwell (SM120).

The engine authors every launch as an Ampere/Ada QMD v03_00 (256 B). On GB20x the
compute class (0xCEC0) only accepts QMD v05_00 (384 B), whose fields all moved and
some of which are now shifted (program address >>4, cbuf address >>6, shared
memory size >>7, local memory sizes >>4). nvrm.asm walks the emitted table to
translate a finished v03 QMD into a v05 shadow right before launch.

Bit positions come straight from NVIDIA's published headers:
  open-gpu-doc/classes/compute/clc6c0qmd.h  (NVC6C0_QMDV03_00_*)
  open-gpu-doc/classes/compute/clcec0qmd.h  (NVCEC0_QMDV05_00_*)

usage: gen_qmd_v5_table.py <clc6c0qmd.h> <clcec0qmd.h> > qmd_v5_table.inc
"""
import re
import sys

MW = re.compile(r"#define\s+(NV[0-9A-F]{4}_QMDV0[35]_00_\w+)(\(i\))?\s+MW\((.+)\)\s*$")


def parse(path, prefix):
    fields = {}
    for line in open(path):
        m = MW.match(line.strip())
        if not m or not m.group(1).startswith(prefix):
            continue
        name = m.group(1)[len(prefix):]
        hi_expr, lo_expr = m.group(3).split(":")
        if m.group(2):
            fields[name] = ("indexed", hi_expr, lo_expr)
        else:
            fields[name] = (int(lo_expr), int(hi_expr) - int(lo_expr) + 1)
    return fields


def arith(expr, i):
    """Evaluate a header bit expression like ((1344+(i)*64)).

    Only integers, the index i, + - * and parentheses are accepted; anything
    else raises ValueError.
    """
    toks = re.findall(r"\d+|\w+|\S", expr)
    pos = 0

    def take():
        nonlocal pos
        if pos == len(toks):
            raise ValueError(f"unexpected end of expression {expr!r}")
        pos += 1
        return toks[pos - 1]

    def atom():
        t = take()
        if t == "(":
            v = add()
            if take() != ")":
                raise ValueError(f"expected ')' in {expr!r}")
            return v
        if t == "i":
            return i
        if t.isdigit():
            return int(t)
        raise ValueError(f"unexpected {t!r} in header expression {expr!r}")

    def mul():
        v = atom()
        while pos < len(toks) and toks[pos] == "*":
            take()
            v *= atom()
        return v

    def add():
        v = mul()
        while pos < len(toks) and toks[pos] in ("+", "-"):
            v = v + mul() if take() == "+" else v - mul()
        return v

    v = add()
    if pos != len(toks):
        raise ValueError(f"unexpected {toks[pos]!r} in header expression {expr!r}")
    return v


def at(fields, name, i=None):
    f = fields[name]
    if f[0] != "indexed":
        return f
    lo = arith(f[2], i)
    hi = arith(f[1], i)
    return lo, hi - lo + 1


def joined(fields, lower, upper, i=None):
    """A LOWER/UPPER pair that sits back to back is one contiguous field."""
    lo, lw = at(fields, lower, i)
    ulo, uw = at(fields, upper, i)
    assert ulo == lo + lw, (lower, upper)
    return lo, lw + uw


def main():
    v3 = parse(sys.argv[1], "NVC6C0_QMDV03_00_")
    v5 = parse(sys.argv[2], "NVCEC0_QMDV05_00_")
    rows = []  # (src_lo, dst_lo, src_width, shift, comment)

    def copy(n3, n5=None, i=None, shift=0, narrow=False):
        n5 = n5 or n3
        (s, w), (d, dw) = at(v3, n3, i), at(v5, n5, i)
        if narrow:  # v05 field is narrower; only legal when every real value fits
            w = dw + shift
        assert w - shift <= dw, (n3, n5)
        rows.append((s, d, w, shift, f"{n3}{'' if i is None else f'({i})'} -> {n5}"))

    for n in ["QMD_GROUP_ID", "INVALIDATE_TEXTURE_HEADER_CACHE", "INVALIDATE_TEXTURE_SAMPLER_CACHE",
              "INVALIDATE_TEXTURE_DATA_CACHE", "INVALIDATE_SHADER_DATA_CACHE",
              "INVALIDATE_INSTRUCTION_CACHE", "INVALIDATE_SHADER_CONSTANT_CACHE",
              "CWD_REFERENCE_COUNT_ID", "CWD_REFERENCE_COUNT_DELTA_MINUS_ONE",
              "CWD_REFERENCE_COUNT_INCR_ENABLE", "CWD_REFERENCE_COUNT_DECR_ENABLE", "CWD_MEMBAR_TYPE",
              "API_VISIBLE_CALL_LIMIT", "SAMPLER_INDEX",
              "DEPENDENT_QMD0_POINTER", "DEPENDENT_QMD0_ENABLE", "DEPENDENT_QMD0_ACTION",
              "DEPENDENT_QMD0_PREFETCH",
              "MIN_SM_CONFIG_SHARED_MEM_SIZE", "MAX_SM_CONFIG_SHARED_MEM_SIZE",
              "TARGET_SM_CONFIG_SHARED_MEM_SIZE",
              "CTA_THREAD_DIMENSION0", "CTA_THREAD_DIMENSION1",
              "BARRIER_COUNT", "PROGRAM_PREFETCH_SIZE", "PROGRAM_PREFETCH_TYPE", "SASS_VERSION"]:
        copy(n)
    copy("CTA_THREAD_DIMENSION2", narrow=True)  # 16 -> 8 bits; block z <= 64 on all NVIDIA GPUs
    copy("CTA_RASTER_WIDTH", "GRID_WIDTH")
    copy("CTA_RASTER_HEIGHT", "GRID_HEIGHT")
    copy("CTA_RASTER_DEPTH", "GRID_DEPTH")
    copy("REGISTER_COUNT_V", "REGISTER_COUNT")
    copy("SHARED_MEMORY_SIZE", "SHARED_MEMORY_SIZE_SHIFTED7", shift=7)
    copy("SHADER_LOCAL_MEMORY_LOW_SIZE", "SHADER_LOCAL_MEMORY_LOW_SIZE_SHIFTED4", shift=4, narrow=True)  # engine uses 0
    copy("SHADER_LOCAL_MEMORY_HIGH_SIZE", "SHADER_LOCAL_MEMORY_HIGH_SIZE_SHIFTED4", shift=4, narrow=True)
    copy("PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED")
    copy("PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED")

    # RELEASEn -> RELEASE_*(n) / RELEASE_SEMAPHOREn_* (RELEASE1 carries PROFILE_QMD timestamps)
    for n in (0, 1):
        for a, b in [("ENABLE", "RELEASE_ENABLE"), ("STRUCTURE_SIZE", "RELEASE_STRUCTURE_SIZE"),
                     ("MEMBAR_TYPE", "RELEASE_MEMBAR_TYPE"),
                     ("REDUCTION_ENABLE", "RELEASE_REDUCTION_ENABLE"),
                     ("REDUCTION_OP", "RELEASE_REDUCTION_OP"),
                     ("REDUCTION_FORMAT", "RELEASE_REDUCTION_FORMAT"),
                     ("PAYLOAD64B", "RELEASE_PAYLOAD64B")]:
            a = f"RELEASE{n}_{a}"
            (s, w), (d, dw) = at(v3, a), at(v5, b, n)
            assert w <= dw
            rows.append((s, d, w, 0, f"{a} -> {b}({n})"))
        s, w = joined(v3, f"RELEASE{n}_ADDRESS_LOWER", f"RELEASE{n}_ADDRESS_UPPER")
        d, _ = joined(v5, f"RELEASE_SEMAPHORE{n}_ADDR_LOWER", f"RELEASE_SEMAPHORE{n}_ADDR_UPPER")
        rows.append((s, d, w, 0, f"RELEASE{n}_ADDRESS -> RELEASE_SEMAPHORE{n}_ADDR"))
        copy(f"RELEASE{n}_PAYLOAD_LOWER", f"RELEASE_SEMAPHORE{n}_PAYLOAD_LOWER")
        copy(f"RELEASE{n}_PAYLOAD_UPPER", f"RELEASE_SEMAPHORE{n}_PAYLOAD_UPPER")

    # Program address: v03 full byte address, v05 >> 4
    s, w = joined(v3, "PROGRAM_ADDRESS_LOWER", "PROGRAM_ADDRESS_UPPER")
    d, _ = joined(v5, "PROGRAM_ADDRESS_LOWER_SHIFTED4", "PROGRAM_ADDRESS_UPPER_SHIFTED4")
    rows.append((s, d, w, 4, "PROGRAM_ADDRESS -> PROGRAM_ADDRESS_SHIFTED4"))

    # Constant buffers 0..7: v03 full address, v05 >> 6 (64 B aligned)
    for i in range(8):
        copy("CONSTANT_BUFFER_VALID", i=i)
        copy("CONSTANT_BUFFER_INVALIDATE", i=i)
        copy("CONSTANT_BUFFER_SIZE_SHIFTED4", i=i)
        s, w = joined(v3, "CONSTANT_BUFFER_ADDR_LOWER", "CONSTANT_BUFFER_ADDR_UPPER", i)
        d, _ = joined(v5, "CONSTANT_BUFFER_ADDR_LOWER_SHIFTED6", "CONSTANT_BUFFER_ADDR_UPPER_SHIFTED6", i)
        rows.append((s, d, w, 6, f"CONSTANT_BUFFER_ADDR({i}) -> _SHIFTED6"))

    for _, _, w, _, c in rows:
        assert w <= 56, c  # nvrm.asm moves each field through one unaligned qword

    dep, depw = at(v5, "DEPENDENT_QMD0_POINTER")
    assert dep % 8 == 0 and depw == 32, "nvrm.asm adds the chain delta through one dword"
    regs, rw = at(v5, "REGISTER_COUNT")
    assert regs % 8 == 0 and rw <= 16, "nvrm.asm patches REGISTER_COUNT through one aligned word"
    major, mw = at(v5, "QMD_MAJOR_VERSION")
    qtype, tw = at(v5, "QMD_TYPE")
    print("; Generated by 00-engine/tools/qmd/gen_qmd_v5_table.py from NVIDIA open-gpu-doc")
    print("; clc6c0qmd.h (QMD v03_00) and clcec0qmd.h (QMD v05_00). Do not edit by hand.")
    print("; Row: dw src_bit, dw dst_bit, db width, db shift (dst = src >> shift)")
    print(f"%define QMD5_SIZE               384")
    print(f"%define QMD5_ROWS               {len(rows)}")
    print(f"%define QMD5_DEP0_PTR_BIT       {dep}   ; width {depw}")
    print(f"%define QMD5_MAJOR_BIT          {major}   ; width {mw}, value 5")
    print(f"%define QMD5_TYPE_BIT           {qtype}   ; width {tw}, GRID_CTA = 2")
    print(f"%define QMD5_REGS_BIT           {regs}  ; width {rw}")
    print("qmd5_rows:")
    for s, d, w, sh, c in rows:
        print(f"    dw {s:4d}, {d:4d}\n    db {w:2d}, {sh}            ; {c}")


if __name__ == "__main__":
    main()
