#!/usr/bin/env python3
"""gen_router_topk.py - write moe_router_topk_kernel.s (RDNA2 wave32).

Fused MoE router GEMV (f16 257x2048) + coalesced dwordx4 A_X -> m_hx copy +
top-8 selection + shared gate sigmoid in a single 65x128 dispatch (4 waves/WG).
- Workgroups 0..3 (128 threads each) copy A_X[0..2047] -> host hx[0..2047] via
  dwordx4 before the GEMV loop so PCIe writes overlap GEMV compute.
- All 65 workgroups (active rows r = wg*4 + wave < 257) compute rl[r] = W[r].x
  (4 iters x 512 cols, double-buffered f16 W loads with pipelined vmcnt) and
  store to rl[r] (glc).
- Lock-free atomic counter at rl + 1028; the 65th (last) workgroup resets it
  and runs fast 1-swizzle v_max_f32 top-8 softmax + sigmoid(rl[256]) on wave 0.

kernarg: +0 W (f16[257][2048]), +8 x (f32[2048]), +16 rl (f32[257] | u32 ctr),
         +24 ids (A_IDS; A_WTS = ids + 256), +32 hx (x | ids@+8192 | wts@+8448)
"""
o = []
e = o.append
e("// kd: name=moe_router_topk karg=40 lds=0 vgprs=48 rsrc2=RSRC2_KARG_TGIDX")
for line in __doc__.strip().splitlines()[2:]:
    e("// doc: " + line if line else "// doc:")
e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
e("  s_load_dwordx2 s[12:13], s[0:1], 0x20")
e("  v_lshrrev_b32 v1, 5, v0")
e("  v_readfirstlane_b32 s14, v1")
e("  v_and_b32 v1, 31, v0")
e("  s_lshl_b32 s15, s2, 2")
e("  s_add_u32 s14, s15, s14")
e("  s_waitcnt lgkmcnt(0)")
# Workgroups 0..3 (4 x 128 x 16B = 8192B): coalesced dwordx4 copy A_X -> m_hx
e("  s_cmp_ge_u32 s2, 4")
e("  s_cbranch_scc1 .Lnocopy")
e("  s_lshl_b32 s15, s2, 11")
e("  v_lshlrev_b32 v40, 4, v0")
e("  v_add_nc_u32 v40, s15, v40")
e("  global_load_dwordx4 v[41:44], v40, s[6:7]")
e("  s_waitcnt vmcnt(0)")
e("  global_store_dwordx4 v40, v[41:44], s[12:13]")
e(".Lnocopy:")
# Router GEMV: active rows r < 257, K = 2048 f16 (4096 B/row), 4 iters x 512 cols
e("  s_cmp_ge_u32 s14, 257")
e("  s_cbranch_scc1 .Lwg_sync")
e("  s_lshl_b32 s15, s14, 12")                  # r * 4096 B
e("  s_add_u32 s16, s4, s15")
e("  s_addc_u32 s17, s5, 0")
e("  v_lshlrev_b32 v2, 3, v1")                  # lane * 8 B (4 f16)
e("  v_lshlrev_b32 v3, 4, v1")                  # lane * 16 B (4 f32)
e("  v_mov_b32 v4, 0")
# Prefetch iter 0 W into v[8:15]
for i in range(4):
    e(f"  global_load_dwordx2 v[{8 + 2 * i}:{9 + 2 * i}], v2, s[16:17] offset:{256 * i}")
# Fully unrolled 4 iterations with double-buffered W (v[8:15] / v[16:23])
for it in range(4):
    wbase = 8 if (it % 2 == 0) else 16
    wnext = 16 if (it % 2 == 0) else 8
    if it > 0:
        e("  v_add_nc_u32 v3, 2048, v3")
    for i in range(4):
        e(f"  global_load_dwordx4 v[{24 + 4 * i}:{27 + 4 * i}], v3, s[6:7] offset:{512 * i}")
    if it < 3:
        e("  v_add_nc_u32 v2, 1024, v2")
        for i in range(4):
            e(f"  global_load_dwordx2 v[{wnext + 2 * i}:{wnext + 2 * i + 1}], v2, s[16:17] offset:{256 * i}")
        e("  s_waitcnt vmcnt(4)")
    else:
        e("  s_waitcnt vmcnt(0)")
    for i in range(4):
        w0, w1 = wbase + 2 * i, wbase + 2 * i + 1
        xb = 24 + 4 * i
        e(f"  v_cvt_f32_f16 v40, v{w0}")
        e(f"  v_lshrrev_b32 v41, 16, v{w0}")
        e(f"  v_cvt_f32_f16 v41, v41")
        e(f"  v_cvt_f32_f16 v42, v{w1}")
        e(f"  v_lshrrev_b32 v43, 16, v{w1}")
        e(f"  v_cvt_f32_f16 v43, v43")
        e(f"  v_fmac_f32 v4, v40, v{xb}")
        e(f"  v_fmac_f32 v4, v41, v{xb + 1}")
        e(f"  v_fmac_f32 v4, v42, v{xb + 2}")
        e(f"  v_fmac_f32 v4, v43, v{xb + 3}")
for m in (16, 8, 4, 2, 1):
    e(f"  ds_swizzle_b32 v5, v4 offset:swizzle(SWAP,{m})")
    e("  s_waitcnt lgkmcnt(0)")
    e("  v_add_f32 v4, v4, v5")
e("  s_mov_b32 s20, exec_lo")
e("  s_mov_b32 exec_lo, 1")
e("  s_lshl_b32 s15, s14, 2")
e("  v_mov_b32 v2, s15")
e("  global_store_dword v2, v4, s[8:9] glc")
e("  s_mov_b32 exec_lo, s20")
# Lock-free WG completion counter at rl + 1028 (65 WGs total -> last sees 64)
e(".Lwg_sync:")
e("  s_waitcnt_vscnt null, 0x0")
e("  s_barrier")
e("  v_cmp_eq_u32 vcc_lo, 0, v0")
e("  s_and_saveexec_b32 s20, vcc_lo")
e("  s_cbranch_execz .Lexit")
e("  v_mov_b32 v2, 1028")
e("  v_mov_b32 v3, 1")
e("  global_atomic_add v5, v2, v3, s[8:9] glc")
e("  s_waitcnt vmcnt(0)")
e("  v_readfirstlane_b32 s21, v5")
e("  s_cmp_eq_u32 s21, 64")
e("  s_cbranch_scc0 .Lexit")
e("  v_mov_b32 v3, 0")
e("  global_store_dword v2, v3, s[8:9] glc")
e("  s_mov_b32 exec_lo, s20")
# Last WG, wave 0 (32 lanes): fast 1-swizzle v_max_f32 top-8 over rl[0..255] + rl[256]
e("  v_lshlrev_b32 v1, 2, v0")
e("  s_mov_b32 s33, 0xff800000")
e("  v_mov_b32 v40, 0")
e("  global_load_dword v41, v40, s[8:9] offset:1024 glc")
for j in range(8):
    e(f"  global_load_dword v{3 + j}, v1, s[8:9] offset:{128 * j} glc")
for j in range(8):
    e(f"  v_add_nc_u32 v{11 + j}, {32 * j}, v0")
e("  s_waitcnt vmcnt(0)")

for k in range(8):
    # Per-lane max (v19) and its lowest index (v20)
    e("  v_mov_b32 v19, v3")
    e("  v_mov_b32 v20, v11")
    for j in range(1, 8):
        e(f"  v_cmp_gt_f32 vcc_lo, v{3 + j}, v19")
        e(f"  v_cndmask_b32 v19, v19, v{3 + j}, vcc_lo")
        e(f"  v_cndmask_b32 v20, v20, v{11 + j}, vcc_lo")
    e("  v_mov_b32 v22, v19")                    # save per-lane max
    # Wave-wide max: 1 ds_swizzle + v_max_f32 per step (5 steps)
    for m in (16, 8, 4, 2, 1):
        e(f"  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,{m})")
        e("  s_waitcnt lgkmcnt(0)")
        e("  v_max_f32 v19, v19, v21")
    # Identify winning index (tie-break: smallest index)
    e("  v_cmp_eq_f32 s30, v22, v19")
    e("  s_bcnt1_i32_b32 s31, s30")
    e("  s_cmp_eq_u32 s31, 1")
    e(f"  s_cbranch_scc0 .Ltie{k}")
    e("  s_and_saveexec_b32 s32, s30")
    e("  v_readfirstlane_b32 s31, v20")
    e("  s_mov_b32 exec_lo, s32")
    e("  v_mov_b32 v20, s31")
    e(f"  s_branch .Lgot{k}")
    e(f".Ltie{k}:")
    e("  v_cndmask_b32 v20, -1, v20, s30")
    for m in (16, 8, 4, 2, 1):
        e(f"  ds_swizzle_b32 v21, v20 offset:swizzle(SWAP,{m})")
        e("  s_waitcnt lgkmcnt(0)")
        e("  v_min_u32 v20, v20, v21")
    e(f".Lgot{k}:")
    e(f"  v_mov_b32 v{23 + k}, v19")
    e(f"  v_mov_b32 v{31 + k}, v20")
    if k < 7:
        for j in range(8):
            e(f"  v_cmp_eq_u32 vcc_lo, v20, v{11 + j}")
            e(f"  v_cndmask_b32 v{3 + j}, v{3 + j}, s33, vcc_lo")
e("  s_mov_b32 exec_lo, 1")
e("  v_mov_b32 v10, 0")
e("  v_mov_b32 v13, v23")
for k in range(8):
    e(f"  v_sub_f32 v{23 + k}, v{23 + k}, v13")
    e(f"  v_mul_f32 v{23 + k}, 0x3fb8aa3b, v{23 + k}")
    e(f"  v_exp_f32 v{23 + k}, v{23 + k}")
    e(f"  v_add_f32 v10, v10, v{23 + k}")
e("  v_rcp_f32 v10, v10")
for k in range(8):
    e(f"  v_mul_f32 v{23 + k}, v{23 + k}, v10")
e("  s_add_u32 s14, s10, 256")
e("  s_addc_u32 s15, s11, 0")
e("  s_add_u32 s16, s12, 8192")
e("  s_addc_u32 s17, s13, 0")
e("  s_add_u32 s18, s12, 8448")
e("  s_addc_u32 s19, s13, 0")
e("  v_mul_f32 v41, 0xbfb8aa3b, v41")
e("  v_exp_f32 v41, v41")
e("  v_add_f32 v41, 1.0, v41")
e("  v_rcp_f32 v41, v41")
e("  global_store_dwordx4 v40, v[31:34], s[10:11]")
e("  global_store_dwordx4 v40, v[35:38], s[10:11] offset:16")
e("  global_store_dwordx4 v40, v[23:26], s[14:15]")
e("  global_store_dwordx4 v40, v[27:30], s[14:15] offset:16")
e("  global_store_dword v40, v41, s[14:15] offset:32")
e("  global_store_dwordx4 v40, v[31:34], s[16:17]")
e("  global_store_dwordx4 v40, v[35:38], s[16:17] offset:16")
e("  global_store_dwordx4 v40, v[23:26], s[18:19]")
e("  global_store_dwordx4 v40, v[27:30], s[18:19] offset:16")
e("  global_store_dword v40, v41, s[18:19] offset:32")
e(".Lexit:")
e("  s_endpgm")
print("\n".join(o))
