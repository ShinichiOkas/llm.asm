#!/usr/bin/env python3
"""gen_qsasel.py - write qsasel_kernel.s: the QSA cell list for one token, nv <= 32768.

One group of 256 threads. n = pos + 1, nv = n / 4 complete blocks. nv <= ntop: list =
0..pos. Otherwise the ntop blocks with the highest scores (ties at the threshold taken in
block order), in block order, 4 cells each, then the n % 4 cells of the incomplete block.
list[0] = count, cells follow. Scores are >= 0, so their bits order as u32.
Each thread keeps s25 = ceil(nv / 1024) * 4 <= 128 contiguous blocks in v64..v(63+s25),
read once. The threshold T (the ntop-th largest) comes from a 4-pass 8-bit radix select
with wave-private LDS histograms and a uniform-bucket fast path; scans use lockstep
intra-wave LDS + 1-barrier wave-total prefix sum; emit writes dwordx4 per kept block.
kernarg +0 scores f32 [>= 32768], +8 P (u32 pos at +4), +16 list u32, +24 u32 ntop
"""
o = []
e = o.append
H, WS, WT, RES = 0, 8192, 9216, 9248
e("// kd: name=qsasel karg=32 lds=9344 vgprs=200 rsrc2=RSRC2_KARG_TGIDX")
for line in __doc__.strip().splitlines()[2:]:
    e("// doc: " + line if line else "// doc:")
e("  s_load_dwordx4 s[4:7], s[0:1], 0x0")
e("  s_load_dwordx2 s[8:9], s[0:1], 0x10")
e("  s_load_dword s10, s[0:1], 0x18")
e("  v_lshlrev_b32 v5, 2, v0")                 # 4 t
e("  v_mov_b32 v9, 0")
e("  s_waitcnt lgkmcnt(0)")
e("  s_load_dword s11, s[6:7], 0x4")
e("  s_waitcnt lgkmcnt(0)")
e("  s_add_u32 s11, s11, 1")                    # n
e("  s_lshr_b32 s12, s11, 2")                   # nv
e("  s_cmp_gt_u32 s12, s10")
e("  s_cbranch_scc1 .Lsel")
e("  s_mov_b32 s16, 0")
e(".Ldense:")
e("  v_add_nc_u32 v3, s16, v0")
e("  v_cmp_gt_u32 vcc_lo, s11, v3")
e("  s_and_saveexec_b32 s15, vcc_lo")
e("  v_lshlrev_b32 v4, 2, v3")
e("  global_store_dword v4, v3, s[8:9] offset:4")
e("  s_mov_b32 exec_lo, s15")
e("  s_add_u32 s16, s16, 0x100")
e("  s_cmp_lt_u32 s16, s11")
e("  s_cbranch_scc1 .Ldense")
e("  s_mov_b32 s18, s11")
e("  s_branch .Lcount")
e(".Lsel:")
# s25 = ceil(nv / 1024) * 4 in [4..128]: blocks per thread, multiple of 4
e("  s_add_u32 s25, s12, 1023")
e("  s_lshr_b32 s25, s25, 10")
e("  s_lshl_b32 s25, s25, 2")
e("  v_mul_u32_u24 v17, s25, v0")               # first block of this thread
e("  v_lshlrev_b32 v6, 2, v17")                 # byte offset in scores
for i in range(32):
    if i > 0:
        e(f"  s_cmp_le_u32 s25, {4 * i}")
        e("  s_cbranch_scc1 .Lloaded")
    e(f"  global_load_dwordx4 v[{64 + 4 * i}:{67 + 4 * i}], v6, s[4:5] offset:{16 * i}")
e(".Lloaded:")
e("  v_sub_nc_u32 v10, s12, v17")
e("  v_med3_i32 v10, v10, 0, s25")              # valid blocks of this thread
e("  v_mov_b32 v11, 1")
e("  v_and_b32 v19, 31, v0")                    # lane
e("  v_lshrrev_b32 v24, 5, v0")
e("  v_readfirstlane_b32 s27, v24")             # wave (0..7)
e("  s_lshl_b32 s26, s27, 10")                  # wave * 1024 (H offset)
e("  v_lshlrev_b32 v24, 2, v24")                # 4 * wave (WT offset)
e("  v_lshlrev_b32 v33, 4, v0")                 # 16 * t (for H clear)
e("  v_mov_b32 v20, 0")
e("  v_mov_b32 v21, 0")
e("  v_mov_b32 v22, 0")
e("  v_mov_b32 v23, 0")
e("  s_mov_b32 s20, 0")                         # prefix
e("  s_mov_b32 s21, 0")                         # mask
e("  s_mov_b32 s22, s10")                       # k: rank still to find among prefix matches
e("  s_waitcnt vmcnt(0)")


def scan(vin, vout, tag):
    """exclusive scan of vin over 256 threads -> vout (uses v6..v8, v25..v32, s51)"""
    e(f"  v_mov_b32 v8, {vin}")
    e(f"  ds_write_b32 v5, v8 offset:{WS}")
    e("  s_waitcnt lgkmcnt(0)")
    for off in (1, 2, 4, 8, 16):
        e(f"  v_cmp_le_u32 vcc_lo, {off}, v19")
        e("  s_and_saveexec_b32 s51, vcc_lo")
        e(f"  v_subrev_nc_u32 v6, {4 * off}, v5")
        e(f"  ds_read_b32 v7, v6 offset:{WS}")
        e("  s_waitcnt lgkmcnt(0)")
        e("  v_add_nc_u32 v8, v8, v7")
        e("  s_mov_b32 exec_lo, s51")
        e(f"  ds_write_b32 v5, v8 offset:{WS}")
        e("  s_waitcnt lgkmcnt(0)")
    e("  v_cmp_eq_u32 vcc_lo, 31, v19")
    e("  s_and_saveexec_b32 s51, vcc_lo")
    e(f"  ds_write_b32 v24, v8 offset:{WT}")
    e("  s_mov_b32 exec_lo, s51")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_barrier")
    e(f"  ds_read_b128 v[25:28], v9 offset:{WT}")
    e(f"  ds_read_b128 v[29:32], v9 offset:{WT + 16}")
    e("  s_waitcnt lgkmcnt(0)")
    e(f"  v_sub_nc_u32 {vout}, v8, {vin}")
    for w in range(7):
        e(f"  s_cmp_gt_u32 s27, {w}")
        e(f"  s_cbranch_scc0 .Lsc_{tag}")
        e(f"  v_add_nc_u32 {vout}, {vout}, v{25 + w}")
    e(f".Lsc_{tag}:")
    e("  s_barrier")


def loop(tag, body):
    e("  s_mov_b32 s40, 0")
    e(f".L{tag}:")
    e("  v_cmp_lt_u32 vcc_lo, s40, v10")        # j < valid
    e("  s_cmp_eq_u32 vcc_lo, 0")
    e(f"  s_cbranch_scc1 .L{tag}_end")
    e("  s_mov_b32 m0, s40")
    e("  v_movrels_b32 v1, v64")
    body()
    e("  s_add_u32 s40, s40, 1")
    e("  s_cmp_lt_u32 s40, s25")
    e(f"  s_cbranch_scc1 .L{tag}")
    e(f".L{tag}_end:")


for p, sh in enumerate((24, 16, 8, 0)):
    # Clear 8 KB wave-private histograms (256 threads x 32 bytes)
    e(f"  ds_write_b128 v33, v[20:23] offset:{H}")
    e(f"  ds_write_b128 v33, v[20:23] offset:{H + 4096}")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_barrier")

    def hist():
        e("  v_and_b32 v2, s21, v1")
        e("  v_cmp_eq_u32 s50, s20, v2")
        e("  s_and_b32 s50, s50, vcc_lo")
        e("  s_and_saveexec_b32 s51, s50")
        e(f"  s_cbranch_execz .Lh{p}_sk")
        e(f"  v_bfe_u32 v2, v1, {sh}, 8")
        e("  v_readfirstlane_b32 s52, v2")
        e("  v_cmp_eq_u32 s53, s52, v2")
        e("  s_cmp_eq_u32 s53, exec_lo")
        e(f"  s_cbranch_scc0 .Lh{p}_gen")
        e("  s_bcnt1_i32_b32 s54, exec_lo")
        e("  s_lshl_b32 s52, s52, 2")
        e("  s_add_u32 s52, s52, s26")
        e("  v_mov_b32 v2, s52")
        e("  v_mov_b32 v3, s54")
        e("  s_sub_u32 s55, 0, exec_lo")
        e("  s_and_b32 exec_lo, exec_lo, s55")
        e(f"  ds_add_u32 v2, v3 offset:{H}")
        e(f"  s_branch .Lh{p}_sk")
        e(f".Lh{p}_gen:")
        e("  v_lshlrev_b32 v2, 2, v2")
        e("  v_add_nc_u32 v2, s26, v2")
        e(f"  ds_add_u32 v2, v11 offset:{H}")
        e(f".Lh{p}_sk:")
        e("  s_mov_b32 exec_lo, s51")
    loop(f"h{p}", hist)
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_barrier")
    e("  v_sub_nc_u32 v6, 0x3fc, v5")           # bucket 255 - t: descending
    for w in range(8):
        e(f"  ds_read_b32 v{25 + w}, v6 offset:{H + 1024 * w}")
    e("  s_waitcnt lgkmcnt(0)")
    e("  v_add_nc_u32 v12, v25, v26")
    e("  v_add_nc_u32 v27, v27, v28")
    e("  v_add_nc_u32 v29, v29, v30")
    e("  v_add_nc_u32 v31, v31, v32")
    e("  v_add_nc_u32 v12, v12, v27")
    e("  v_add_nc_u32 v29, v29, v31")
    e("  v_add_nc_u32 v12, v12, v29")
    scan("v12", "v13", f"r{p}")                 # v13 = matches in higher buckets
    e("  v_add_nc_u32 v14, v13, v12")
    e("  v_cmp_le_u32 s50, s22, v14")           # k <= inclusive
    e("  v_cmp_gt_u32 s52, s22, v13")           # k > exclusive
    e("  s_and_b32 s50, s50, s52")
    e("  s_and_saveexec_b32 s51, s50")
    e("  v_sub_nc_u32 v15, 0xff, v0")
    e("  v_sub_nc_u32 v16, s22, v13")
    e(f"  ds_write_b32 v9, v15 offset:{RES}")
    e(f"  ds_write_b32 v9, v16 offset:{RES + 4}")
    e("  s_mov_b32 exec_lo, s51")
    e("  s_waitcnt lgkmcnt(0)")
    e("  s_barrier")
    e(f"  ds_read_b64 v[15:16], v9 offset:{RES}")
    e("  s_waitcnt lgkmcnt(0)")
    e("  v_readfirstlane_b32 s23, v15")
    e("  v_readfirstlane_b32 s22, v16")
    e(f"  s_lshl_b32 s23, s23, {sh}")
    e("  s_or_b32 s20, s20, s23")
    e(f"  s_or_b32 s21, s21, {255 << sh:#x}")
    e("  s_barrier")                             # everyone has read RES before reuse
# s20 = T, s22 = ties to take
e("  v_mov_b32 v12, 0")                          # > T
e("  v_mov_b32 v13, 0")                          # == T


def cnt():
    e("  v_cmp_lt_u32 s50, s20, v1")
    e("  s_and_b32 s50, s50, vcc_lo")
    e("  v_cndmask_b32_e64 v2, 0, 1, s50")
    e("  v_add_nc_u32 v12, v12, v2")
    e("  v_cmp_eq_u32 s50, s20, v1")
    e("  s_and_b32 s50, s50, vcc_lo")
    e("  v_cndmask_b32_e64 v2, 0, 1, s50")
    e("  v_add_nc_u32 v13, v13, v2")


loop("cnt", cnt)
scan("v13", "v14", "q")                         # ties before the thread
e("  v_sub_nc_u32 v14, s22, v14")
e("  v_max_i32 v14, 0, v14")
e("  v_min_u32 v14, v14, v13")                  # ties this thread takes
e("  v_add_nc_u32 v18, v12, v14")
scan("v18", "v15", "o")                         # first output slot
e("  v_mov_b32 v16, 0")                          # ties taken so far


def emit():
    e("  v_cmp_lt_u32 s50, s20, v1")
    e("  s_and_b32 s50, s50, vcc_lo")
    e("  v_cmp_eq_u32 s52, s20, v1")
    e("  v_cmp_lt_u32 s53, v16, v14")
    e("  s_and_b32 s52, s52, s53")
    e("  s_and_b32 s52, s52, vcc_lo")
    e("  s_or_b32 s54, s50, s52")
    e("  s_and_saveexec_b32 s51, s54")
    e("  s_cbranch_execz .Lemit_sk")
    e("  v_add_nc_u32 v2, s40, v17")
    e("  v_lshlrev_b32 v25, 2, v2")
    e("  v_add_nc_u32 v26, 1, v25")
    e("  v_add_nc_u32 v27, 2, v25")
    e("  v_add_nc_u32 v28, 3, v25")
    e("  v_lshlrev_b32 v4, 4, v15")
    e("  global_store_dwordx4 v4, v[25:28], s[8:9] offset:4")
    e("  v_add_nc_u32 v15, 1, v15")
    e("  s_mov_b32 exec_lo, s52")
    e("  v_add_nc_u32 v16, 1, v16")
    e(".Lemit_sk:")
    e("  s_mov_b32 exec_lo, s51")


loop("emit", emit)
e("  s_and_b32 s19, s11, 3")
e("  s_lshl_b32 s18, s10, 2")
e("  s_lshl_b32 s14, s12, 2")
e("  v_cmp_gt_u32 vcc_lo, s19, v0")
e("  s_and_saveexec_b32 s15, vcc_lo")
e("  v_add_nc_u32 v3, s14, v0")
e("  v_add_nc_u32 v4, s18, v0")
e("  v_lshlrev_b32 v4, 2, v4")
e("  global_store_dword v4, v3, s[8:9] offset:4")
e("  s_mov_b32 exec_lo, s15")
e("  s_add_u32 s18, s18, s19")
e(".Lcount:")
e("  v_cmp_eq_u32 vcc_lo, 0, v0")
e("  s_and_saveexec_b32 s15, vcc_lo")
e("  v_mov_b32 v3, s18")
e("  global_store_dword v9, v3, s[8:9]")
e("  s_mov_b32 exec_lo, s15")
e("  s_endpgm")
open("qsasel_kernel.s", "w").write("\n".join(o) + "\n")
