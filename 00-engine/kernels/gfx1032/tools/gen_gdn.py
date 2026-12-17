#!/usr/bin/env python3
"""gen_gdn.py - write gdn_rec_kernel.s: one Gated DeltaNet decode step (RDNA2 wave32).

One 128-thread workgroup per value head h (grid 32 * 128). Thread j keeps
column j of the head's 128 x 128 state in v8..v135 (S[i][j], i over the key
dimension, stored [h][i / 4][j][4] so each wave load reads 512 contiguous bytes):

  q, k = l2norm(q[h % 16]), l2norm(k[h % 16]); q *= 1/sqrt(128)
  beta = sigmoid(b[h]); g = softplus(a[h] + dt[h]) * A[h]
  S *= exp(g); delta_j = (v_j - sum_i S[i][j] k_i) * beta
  S[i][j] += k_i delta_j; o_j = sum_i S[i][j] q_i
  out_j = o_j * rsqrt(mean(o^2) + eps) * w[j] * sigmoid(z[h][j])

kernarg: +0 co (conv output: q[16][128] | k[16][128] | v[32][128]),
         +8 ba (beta[32] | alpha[32]), +16 dt[32], +24 A[32], +32 S,
         +40 z[32][128], +48 w[128], +56 f32 eps, +60 u32 out_off (out = z + out_off)
"""
o = []
e = o.append
S0 = 8
e("// kd: name=gdn_rec karg=64 lds=1056 vgprs=208 rsrc2=RSRC2_KARG_TGIDX")
for line in __doc__.strip().splitlines()[2:]:
    e("// doc: " + line if line else "// doc:")
e("  s_load_dwordx8 s[4:11], s[0:1], 0x0")
e("  s_load_dwordx8 s[12:19], s[0:1], 0x20")
e("  s_and_b32 s20, s2, 15")
e("  s_lshl_b32 s21, s2, 2")
e("  v_lshlrev_b32 v1, 2, v0")
e("  s_waitcnt lgkmcnt(0)")
e("  s_load_dword s22, s[6:7], s21")         # beta logit
e("  s_add_u32 s23, s21, 0x80")
e("  s_load_dword s24, s[6:7], s23")         # alpha
e("  s_load_dword s25, s[8:9], s21")         # dt
e("  s_load_dword s26, s[10:11], s21")       # A
e("  s_lshl_b32 s27, s20, 9")
e("  v_add_nc_u32 v2, s27, v1")               # q offset
e("  global_load_dword v3, v2, s[4:5]")
e("  v_add_nc_u32 v2, 0x2000, v2")
e("  global_load_dword v4, v2, s[4:5]")       # k
e("  s_lshl_b32 s28, s2, 9")
e("  v_add_nc_u32 v7, s28, v1")
e("  v_add_nc_u32 v7, 0x4000, v7")
e("  global_load_dword v5, v7, s[4:5]")       # v
e("  s_lshl_b32 s29, s2, 16")
e("  s_add_u32 s12, s12, s29")
e("  s_addc_u32 s13, s13, 0")
e("  v_lshlrev_b32 v6, 4, v0")
e("  s_mov_b32 s30, s12")
e("  s_mov_b32 s31, s13")
for c in range(32):
    e(f"  global_load_dwordx4 v[{S0 + 4 * c}:{S0 + 4 * c + 3}], v6, s[30:31]")
    e("  s_add_u32 s30, s30, 0x800")
    e("  s_addc_u32 s31, s31, 0")
e("  s_waitcnt vmcnt(32)")
e("  v_mul_f32 v136, v3, v3")
e("  v_mul_f32 v137, v4, v4")
for m in (16, 8, 4, 2, 1):
    e(f"  ds_swizzle_b32 v138, v136 offset:swizzle(SWAP,{m})")
    e(f"  ds_swizzle_b32 v139, v137 offset:swizzle(SWAP,{m})")
    e("  s_waitcnt lgkmcnt(0)")
    e("  v_add_f32 v136, v136, v138")
    e("  v_add_f32 v137, v137, v139")
e("  v_lshrrev_b32 v139, 5, v0")
e("  v_lshlrev_b32 v139, 3, v139")
e("  ds_write_b32 v139, v136 offset:1024")
e("  ds_write_b32 v139, v137 offset:1028")
e("  s_waitcnt lgkmcnt(0)")
e("  s_barrier")
e("  v_mov_b32 v143, 0")
e("  ds_read_b128 v[144:147], v143 offset:1024")
e("  ds_read_b128 v[148:151], v143 offset:1040")
e("  s_waitcnt lgkmcnt(0)")
e("  v_add_f32 v144, v144, v146")
e("  v_add_f32 v144, v144, v148")
e("  v_add_f32 v144, v144, v150")             # sum q^2
e("  v_add_f32 v145, v145, v147")
e("  v_add_f32 v145, v145, v149")
e("  v_add_f32 v145, v145, v151")             # sum k^2
for r in (144, 145):
    e(f"  v_sqrt_f32 v{r}, v{r}")
    e(f"  v_max_f32 v{r}, s18, v{r}")
    e(f"  v_rcp_f32 v{r}, v{r}")
e("  v_mul_f32 v3, v3, v144")
e("  v_mul_f32 v3, 0x3db504f3, v3")           # / sqrt(128)
e("  v_mul_f32 v4, v4, v145")
e("  ds_write_b32 v1, v3")
e("  ds_write_b32 v1, v4 offset:512")
# scalars: eg = exp(softplus(alpha + dt) * A), beta = sigmoid(b)
e("  v_mov_b32 v140, s25")
e("  v_add_f32 v140, s24, v140")
e("  v_mul_f32 v141, 0x3fb8aa3b, v140")
e("  v_exp_f32 v141, v141")
e("  v_add_f32 v141, 1.0, v141")
e("  v_log_f32 v141, v141")
e("  v_mul_f32 v141, 0x3f317218, v141")
e("  v_cmp_lt_f32 vcc_lo, 0x41a00000, v140")
e("  v_cndmask_b32 v141, v141, v140, vcc_lo")
e("  v_mul_f32 v141, s26, v141")
e("  v_mul_f32 v141, 0x3fb8aa3b, v141")
e("  v_exp_f32 v141, v141")
e("  v_mov_b32 v142, s22")
e("  v_mul_f32 v142, 0xbfb8aa3b, v142")
e("  v_exp_f32 v142, v142")
e("  v_add_f32 v142, 1.0, v142")
e("  v_rcp_f32 v142, v142")
e("  s_waitcnt vmcnt(0) lgkmcnt(0)")
e("  s_barrier")
for i in range(128):
    e(f"  v_mul_f32 v{S0 + i}, v{S0 + i}, v141")
e("  v_mov_b32 v136, 0")
for g in range(4):
    for c in range(8):
        e(f"  ds_read_b128 v[{144 + 4 * c}:{147 + 4 * c}], v143 offset:{512 + 16 * (8 * g + c)}")
    e("  s_waitcnt lgkmcnt(0)")
    for i in range(32):
        e(f"  v_fmac_f32 v136, v{S0 + 32 * g + i}, v{144 + i}")
e("  v_sub_f32 v139, v5, v136")
e("  v_mul_f32 v139, v139, v142")             # delta
e("  v_mov_b32 v137, 0")
for g in range(4):
    for c in range(8):
        e(f"  ds_read_b128 v[{144 + 4 * c}:{147 + 4 * c}], v143 offset:{512 + 16 * (8 * g + c)}")
        e(f"  ds_read_b128 v[{176 + 4 * c}:{179 + 4 * c}], v143 offset:{16 * (8 * g + c)}")
    e("  s_waitcnt lgkmcnt(0)")
    for i in range(32):
        e(f"  v_fmac_f32 v{S0 + 32 * g + i}, v{144 + i}, v139")
        e(f"  v_fmac_f32 v137, v{S0 + 32 * g + i}, v{176 + i}")
# fused gated RMSNorm over the 128 elements of this head
e("  v_add_nc_u32 v2, s28, v1")               # head * 512 + j * 4
e("  global_load_dword v148, v1, s[16:17]")   # w[j]
e("  global_load_dword v149, v2, s[14:15]")   # z[head][j]
e("  v_mul_f32 v136, v137, v137")
for m in (16, 8, 4, 2, 1):
    e(f"  ds_swizzle_b32 v138, v136 offset:swizzle(SWAP,{m})")
    e("  s_waitcnt lgkmcnt(0)")
    e("  v_add_f32 v136, v136, v138")
e("  v_lshrrev_b32 v139, 5, v0")
e("  v_lshlrev_b32 v139, 2, v139")
e("  ds_write_b32 v139, v136 offset:1024")
e("  s_waitcnt lgkmcnt(0)")
e("  s_barrier")
e("  ds_read_b128 v[144:147], v143 offset:1024")
e("  s_waitcnt lgkmcnt(0)")
e("  v_add_f32 v144, v144, v145")
e("  v_add_f32 v144, v146, v144")
e("  v_add_f32 v144, v147, v144")
e("  v_mul_f32 v144, 0x3c000000, v144")       # / 128.0
e("  v_add_f32 v144, s18, v144")              # + eps
e("  v_rsq_f32 v144, v144")
e("  s_add_u32 s32, s14, s19")
e("  s_addc_u32 s33, s15, 0")                 # out = z + out_off
e("  s_waitcnt vmcnt(0)")
e("  v_mul_f32 v137, v137, v144")
e("  v_mul_f32 v137, v137, v148")
e("  v_mul_f32 v149, 0xbfb8aa3b, v149")
e("  v_exp_f32 v149, v149")
e("  v_add_f32 v149, 1.0, v149")
e("  v_rcp_f32 v149, v149")
e("  v_mul_f32 v137, v137, v149")
e("  global_store_dword v2, v137, s[32:33]")
for c in range(32):
    e(f"  global_store_dwordx4 v6, v[{S0 + 4 * c}:{S0 + 4 * c + 3}], s[12:13]")
    e("  s_add_u32 s12, s12, 0x800")
    e("  s_addc_u32 s13, s13, 0")
e("  s_endpgm")
print("\n".join(o))
