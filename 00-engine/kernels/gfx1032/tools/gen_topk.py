#!/usr/bin/env python3
"""gen_topk.py - write moe_topk_kernel.s: Qwen4 MoE router selection (RDNA2 wave32).

One wave (32 work-items, no LDS, no barriers). Lane l holds experts l + 32 j.
logits[0..255] are the router outputs, logits[256] the shared-expert gate.
Picks the 8 largest logits (ties: lower expert id, as a stable sort does),
weights w_k = exp(l_k - l_max) / sum over the 8 picks (softmax over all
experts renormalized to the picks), wts[8] = sigmoid(logits[256]).
kernarg: +0 logits f32[257], +8 ids u32[8] out, +16 wts f32[9] out,
+24 ids, +32 wts: second copies (host memory, for the CPU experts)
"""
o = []
e = o.append
e("// kd: name=moe_topk karg=40 lds=0 vgprs=40 rsrc2=RSRC2_KARG_TGIDX")
for line in __doc__.strip().splitlines()[2:]:
    e("// doc: " + line if line else "// doc:")
e("  s_load_dwordx4 s[4:7], s[0:1], 0x0")
e("  s_load_dwordx2 s[8:9], s[0:1], 0x10")
e("  s_load_dwordx4 s[12:15], s[0:1], 0x18")
e("  v_lshlrev_b32 v1, 2, v0")
e("  s_mov_b32 s33, 0xff800000")
e("  s_waitcnt lgkmcnt(0)")
for j in range(8):
    e(f"  global_load_dword v{3 + j}, v1, s[4:5] offset:{128 * j}")
for j in range(8):
    e(f"  v_add_nc_u32 v{11 + j}, {32 * j}, v0")    # expert id of slot j
e("  s_waitcnt vmcnt(0)")


def better(vv, iv, vo, io):
    # (vo, io) beats (vv, iv): larger value, or equal value and lower id
    e(f"  v_cmp_gt_f32 s30, v{vo}, v{vv}")
    e(f"  v_cmp_eq_f32 s31, v{vo}, v{vv}")
    e(f"  v_cmp_lt_u32 s32, v{io}, v{iv}")
    e("  s_and_b32 s31, s31, s32")
    e("  s_or_b32 vcc_lo, s30, s31")
    e(f"  v_cndmask_b32 v{vv}, v{vv}, v{vo}, vcc_lo")
    e(f"  v_cndmask_b32 v{iv}, v{iv}, v{io}, vcc_lo")


for k in range(8):
    e("  v_mov_b32 v19, v3")
    e("  v_mov_b32 v20, v11")
    for j in range(1, 8):                        # ids rise with j: strict > keeps the lower id
        e(f"  v_cmp_gt_f32 vcc_lo, v{3 + j}, v19")
        e(f"  v_cndmask_b32 v19, v19, v{3 + j}, vcc_lo")
        e(f"  v_cndmask_b32 v20, v20, v{11 + j}, vcc_lo")
    for m in (16, 8, 4, 2, 1):
        e(f"  ds_swizzle_b32 v21, v19 offset:swizzle(SWAP,{m})")
        e(f"  ds_swizzle_b32 v22, v20 offset:swizzle(SWAP,{m})")
        e("  s_waitcnt lgkmcnt(0)")
        better(19, 20, 21, 22)
    e(f"  v_mov_b32 v{23 + k}, v19")          # picked logit (same in every lane)
    e(f"  v_mov_b32 v{31 + k}, v20")          # picked id
    if k < 7:
        for j in range(8):                    # the owner drops it
            e(f"  v_cmp_eq_u32 vcc_lo, v20, v{11 + j}")
            e(f"  v_cndmask_b32 v{3 + j}, v{3 + j}, s33, vcc_lo")
e("  s_mov_b32 exec_lo, 1")
e("  v_mov_b32 v10, 0")
e("  v_mov_b32 v13, v23")                   # l_max
for k in range(8):
    e(f"  v_sub_f32 v{23 + k}, v{23 + k}, v13")
    e(f"  v_mul_f32 v{23 + k}, 0x3fb8aa3b, v{23 + k}")
    e(f"  v_exp_f32 v{23 + k}, v{23 + k}")
    e(f"  v_add_f32 v10, v10, v{23 + k}")
e("  v_rcp_f32 v10, v10")
for k in range(8):
    e(f"  v_mul_f32 v{23 + k}, v{23 + k}, v10")
e("  v_mov_b32 v11, 0")
e("  global_load_dword v12, v11, s[4:5] offset:1024")
e("  s_waitcnt vmcnt(0)")
e("  v_mul_f32 v12, 0xbfb8aa3b, v12")
e("  v_exp_f32 v12, v12")
e("  v_add_f32 v12, 1.0, v12")
e("  v_rcp_f32 v12, v12")
e("  global_store_dwordx4 v11, v[31:34], s[6:7]")
e("  global_store_dwordx4 v11, v[35:38], s[6:7] offset:16")
e("  global_store_dwordx4 v11, v[23:26], s[8:9]")
e("  global_store_dwordx4 v11, v[27:30], s[8:9] offset:16")
e("  global_store_dword v11, v12, s[8:9] offset:32")
e("  global_store_dwordx4 v11, v[31:34], s[12:13]")
e("  global_store_dwordx4 v11, v[35:38], s[12:13] offset:16")
e("  global_store_dwordx4 v11, v[23:26], s[14:15]")
e("  global_store_dwordx4 v11, v[27:30], s[14:15] offset:16")
e("  global_store_dword v11, v12, s[14:15] offset:32")
e("  s_endpgm")
print("\n".join(o))
