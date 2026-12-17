#!/usr/bin/env python3
"""ilp_rows.py - interleave the four row blocks of a gfx1100 K-quant GEMV loop (dev tool, not linked).

  tools/ilp_rows.py gemv_q4k        # rewrites gemv_q4k_kernel.s and gemv_q4k_kernel.inc in place

Why: every K-quant kernel gives one wave 4 rows. In the loop, each row ran ~90 VALU instructions on the
same few temporaries (v_cvt_f32_ubyte -> v_fmac_f32 into one partial sum), so each instruction waited
for the one before it. On gfx1100 that left the SIMDs mostly idle: removing the math entirely cut
gemv_q4k from 218 to 73 us (32768 x 4096, test_gemv_k), although the instruction count alone needs ~20 us.

What it does: the loop body after `s_waitcnt vmcnt(0)` is a shared prefix (the sums of x) and 4 row blocks
with the same instruction sequence. Each row gets its own temporaries (renamed into unused VGPRs, raising
the kernel's VGPR count if needed) and the rows are issued round-robin, so consecutive instructions of one
row are 4 apart. The prefix is spread over the stream before its first reader. The order of the
operations inside every row and inside the prefix is unchanged, so results are bit-identical.

The .s and the .inc are rewritten with the same permutation and renaming (the .inc's VOP1/VOP2/VOP3 macro
operands are renamed by position); verify_isa.sh then checks the .inc bytes against llvm-mc of the .s.
Run it once per kernel on the non-interleaved version; a second run refuses (the row blocks are gone)."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
REG = re.compile(r"(?<![\w\[:])v(\d+)\b")
ACC = {88, 89, 90, 91}


def body_bounds(lines, wait_pat, inc_pat):
    lp = next(i for i, l in enumerate(lines) if l.strip().lower() in (".lloop:", ".loop:"))
    w = next(i for i in range(lp, len(lines)) if re.search(wait_pat, lines[i]))
    e = next(i for i in range(w, len(lines)) if re.search(inc_pat, lines[i]))
    return w + 1, e


def dst(s):
    m = re.match(r"\s*v_\w+ v(\d+),", s)
    return int(m.group(1)) if m else None


def reads(s):
    p = s.split(None, 1)
    if len(p) < 2:
        return set()
    ops = p[1].split(",")
    acc_dst = p[0].startswith(("v_fmac", "v_and_or", "v_fma_", "v_mac"))
    out = set()
    for k, o in enumerate(ops):
        if k > 0 or acc_dst:
            out |= {int(x) for x in REG.findall(o)}
    return out


def plan(sbody):
    """-> (order, maps, vgprs): order = list of ('P', i) / (row, i) over the body; maps[row] = {old: new}."""
    marker = next(m for m in ("v_mov_b32 v85, 0", "v_mov_b32 v82, 0") if any(l.strip() == m for l in sbody))
    starts = [i for i, l in enumerate(sbody) if l.strip() == marker]
    if len(starts) != 4:
        sys.exit(f"ilp_rows: expected 4 row blocks starting with '{marker}', found {len(starts)} (already interleaved?)")
    rows = [list(range(starts[r], starts[r + 1] if r < 3 else len(sbody))) for r in range(4)]
    if len({len(r) for r in rows}) != 1:
        sys.exit("ilp_rows: row blocks differ in length")
    op = lambda i: sbody[i].split()[0]
    for r in range(1, 4):
        if [op(i) for i in rows[0]] != [op(i) for i in rows[r]]:
            sys.exit(f"ilp_rows: row {r} is not the same instruction sequence as row 0")
    prefix = list(range(starts[0]))
    pre_w = {dst(sbody[i]) for i in prefix} - {None}
    temps = sorted({dst(sbody[i]) for i in rows[0]} - {None} - ACC)
    for r in range(4):
        if sorted({dst(sbody[i]) for i in rows[r]} - {None} - ACC) != temps:
            sys.exit(f"ilp_rows: row {r} writes other temporaries than row 0")
    if set(temps) & pre_w:
        sys.exit("ilp_rows: a row temporary is also a prefix result")
    return prefix, rows, temps, pre_w


def main():
    name = sys.argv[1]
    sp, ip = HERE / f"{name}_kernel.s", HERE / f"{name}_kernel.inc"
    S = sp.read_text().rstrip("\n").split("\n")
    I = ip.read_text().rstrip("\n").split("\n")
    s0, s1 = body_bounds(S, r"^\s*s_waitcnt vmcnt\(0\)\s*$", r"^\s*v_add_nc_u32 v2, s\d+, v2")
    i0, i1 = body_bounds(I, r"^\s*S_WAITCNT\b.*vmcnt\(0\)", r";\s*v_add_nc_u32\w* v2, s\d+, v2")
    sbody, ibody = S[s0:s1], I[i0:i1]
    if len(sbody) != len(ibody):
        sys.exit(f"ilp_rows: .s body has {len(sbody)} lines, .inc body {len(ibody)}")
    for a, b in zip(sbody, ibody):                   # same instruction on both sides (gfx10 spellings in comments)
        ma, mb = a.split()[0], b.split(";")[-1].split()[0]
        if re.sub(r"_e(32|64)$", "", mb) != ma:
            sys.exit(f"ilp_rows: .s and .inc disagree: '{a.strip()}' vs '{b.strip()}'")
    prefix, rows, temps, pre_w = plan(sbody)
    used = set()
    for l in S:
        for a, b in re.findall(r"v\[(\d+):(\d+)\]", l):
            used |= set(range(int(a), int(b) + 1))
        used |= {int(x) for x in REG.findall(l)}
    free = [v for v in range(6, 96) if v not in used] + list(range(96, 256))
    maps = [{t: t for t in temps}] + [{t: free.pop(0) for t in temps} for _ in range(3)]
    merged = [(r, rows[r][k]) for k in range(len(rows[0])) for r in range(4)]
    ren_s = lambda l, m: REG.sub(lambda x: f"v{m.get(int(x.group(1)), int(x.group(1)))}", l)
    first = next(n for n, (r, i) in enumerate(merged) if reads(ren_s(sbody[i], maps[r])) & pre_w)
    step = max(1, first // max(1, len(prefix)))
    order, pi = [], 0
    for n, ri in enumerate(merged):
        if pi < len(prefix) and n % step == 0 and n < first:
            order.append(("P", prefix[pi])); pi += 1
        order.append(ri)
    assert pi == len(prefix)

    def ren_inc(line, m):
        code, _, com = line.partition(";")
        mm = re.match(r"(\s*)(V_VOP1|V_VOP2|V_VOP3)(\s+)(.*?)(\s*)$", code)
        if not mm:
            sys.exit(f"ilp_rows: unexpected macro in the loop body: {line.strip()}")
        ind, mac, sp_, args, trail = mm.groups()
        a = [x.strip() for x in args.split(",")]
        plain = {"V_VOP1": [1], "V_VOP2": [1, 3], "V_VOP3": [1]}[mac]
        for k in range(len(a)):
            if k in plain:
                a[k] = str(m.get(int(a[k]), int(a[k])))
            else:
                a[k] = re.sub(r"V\((\d+)\)", lambda x: f"V({m.get(int(x.group(1)), int(x.group(1)))})", a[k])
        new = f"{ind}{mac}{sp_}" + ", ".join(a)
        new = new.ljust(len(code.rstrip()) if len(code.rstrip()) > len(new) else len(new))
        return f"{new:<63}" + (f"; {ren_s(com.strip(), m)}" if com else "")

    snew = [sbody[i] if r == "P" else ren_s(sbody[i], maps[r]) for r, i in order]
    inew = [ibody[i] if r == "P" else ren_inc(ibody[i], maps[r]) for r, i in order]
    maxreg = max(max(m.values()) for m in maps)
    vg = max(96, ((maxreg + 1 + 7) // 8) * 8)
    S = S[:s0] + snew + S[s1:]
    I = I[:i0] + inew + I[i1:]
    S = [re.sub(r"vgprs=\d+", f"vgprs={vg}", l) if l.startswith("// kd:") else l for l in S]
    I = [re.sub(r"RSRC1_GFX10\(\d+\)", f"RSRC1_GFX10({vg})", l) if l.startswith("AMD_KD") else l for l in I]
    note = "rows of the loop interleaved by tools/ilp_rows.py (bit-identical results; see the tool's docstring)"
    S.insert(next(i for i, l in enumerate(S) if not l.startswith("//")), f"// doc: {note}")
    I.insert(next(i for i, l in enumerate(I) if not l.startswith(";")), f";   {note}")
    sp.write_text("\n".join(S) + "\n")
    ip.write_text("\n".join(I) + "\n")
    print(f"{name}: temporaries {temps} -> 4 sets, vgprs {vg}, prefix of {len(prefix)} spread before #{first}")


if __name__ == "__main__":
    main()
