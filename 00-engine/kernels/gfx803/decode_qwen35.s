// ============================================================================
// kernels/gfx803/decode_qwen35.s - GCN3 (gfx803) Qwen3.5 decode kernels
//
// Assembled after decode_base.s (same file for llvm-mc: MKV and friends).
// Same kernarg layout and grid geometry as the SASS kernels of the same name
// in kernels/sm86/qwen35-moe/kernels_decode.asm. Where SASS uses one 32-lane
// warp, these kernels use one 32-lane half of a wave64: thread t of the
// 128-thread group is "warp" t >> 5, lane t & 31, and warp reductions are
// ds_swizzle butterflies inside the half (SWAP 16, 8, 4, 2, 1).
// Data written by an earlier dispatch is read with glc (skips the vector L1).
//
// SGPR use: s[0:1] kernarg, s2/s3 group id x/y, s[60:63] macro scratch.
// LDS bytes [0, 16) are the 4-warp partials of BSUM128.
// ============================================================================

// \v = sum of \v over the 32-lane half (every lane gets it); \t clobbered
.macro HSUM32 v, t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,16)
    s_waitcnt lgkmcnt(0)
    v_add_f32 \v, \v, \t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,8)
    s_waitcnt lgkmcnt(0)
    v_add_f32 \v, \v, \t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 \v, \v, \t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,2)
    s_waitcnt lgkmcnt(0)
    v_add_f32 \v, \v, \t
    ds_swizzle_b32 \t, \v offset:swizzle(SWAP,1)
    s_waitcnt lgkmcnt(0)
    v_add_f32 \v, \v, \t
.endm

// \v = sum of \v over the 128-thread group (all threads, full exec needed);
// \t clobbered, v[62:65] clobbered, LDS [0, 16)
.macro BSUM128 v, t
    HSUM32 \v, \t
    v_lshrrev_b32 \t, 5, v0
    v_lshlrev_b32 \t, 2, \t
    ds_write_b32 \t, \v
    s_waitcnt lgkmcnt(0)
    s_barrier
    v_mov_b32 \t, 0
    ds_read2_b32 v[62:63], \t offset1:1
    ds_read2_b32 v[64:65], \t offset0:2 offset1:3
    s_waitcnt lgkmcnt(0)
    v_add_f32 \v, v62, v63
    v_add_f32 \v, \v, v64
    v_add_f32 \v, \v, v65
    s_barrier
.endm

// \v = silu(\v) = v / (1 + exp(-v)); \t clobbered
.macro SILU v, t
    v_mul_f32 \t, 0xbfb8aa3b, \v
    v_exp_f32 \t, \t
    v_add_f32 \t, 1.0, \t
    v_rcp_f32 \t, \t
    v_mul_f32 \v, \v, \t
.endm

// \v = sigmoid(\v)
.macro SIGMOID v
    v_mul_f32 \v, 0xbfb8aa3b, \v
    v_exp_f32 \v, \v
    v_add_f32 \v, 1.0, \v
    v_rcp_f32 \v, \v
.endm

// s[\d:\d+3] = raw buffer at the 64-bit pointer s[\p:\p+1] + 32-bit \off
.macro MKVO d0, d1, d2, d3, p0, p1, off
    s_add_u32 \d0, \p0, \off
    s_addc_u32 \d1, \p1, 0
    MKV \d1, \d2, \d3
.endm

// x[8] of the current 256-column chunk -> v[18:25] (x buffer s[8:11], offset v13)
.macro Q8X
    buffer_load_dwordx4 v[18:21], v13, s[8:11], 0 offen
    buffer_load_dwordx4 v[22:25], v13, s[8:11], 0 offen offset:16
.endm

// \acc += d * dot(q[8], x[8]) for this lane's 8 quants of a Q8_0 block.
// \w = weight buffer, \qo = byte offset of the quants (any alignment),
// \do = byte offset of the f16 scale. Clobbers v14..v17, v26..v29.
.macro Q8W w, qo, do, acc
    v_and_b32 v26, -4, \qo
    buffer_load_dwordx3 v[14:16], v26, \w, 0 offen
    buffer_load_ushort v17, \do, \w, 0 offen
    v_and_b32 v27, 3, \qo
    s_waitcnt vmcnt(0)
    v_alignbyte_b32 v26, v15, v14, v27
    v_alignbyte_b32 v27, v16, v15, v27
    v_cvt_f32_f16 v17, v17
    v_bfe_i32 v28, v26, 0, 8
    v_cvt_f32_i32 v28, v28
    v_mul_f32 v29, v28, v18
    v_bfe_i32 v28, v26, 8, 8
    v_cvt_f32_i32 v28, v28
    v_mac_f32 v29, v28, v19
    v_bfe_i32 v28, v26, 16, 8
    v_cvt_f32_i32 v28, v28
    v_mac_f32 v29, v28, v20
    v_ashrrev_i32 v28, 24, v26
    v_cvt_f32_i32 v28, v28
    v_mac_f32 v29, v28, v21
    v_bfe_i32 v28, v27, 0, 8
    v_cvt_f32_i32 v28, v28
    v_mac_f32 v29, v28, v22
    v_bfe_i32 v28, v27, 8, 8
    v_cvt_f32_i32 v28, v28
    v_mac_f32 v29, v28, v23
    v_bfe_i32 v28, v27, 16, 8
    v_cvt_f32_i32 v28, v28
    v_mac_f32 v29, v28, v24
    v_ashrrev_i32 v28, 24, v27
    v_cvt_f32_i32 v28, v28
    v_mac_f32 v29, v28, v25
    v_mac_f32 \acc, v17, v29
.endm

// Per-lane Q8_0 constants: v1 lane, v6 blk*34, v7 blk*34 + 2 + sub*8, v8 lane*32
.macro Q8_LANE_SETUP
    v_and_b32 v1, 31, v0
    v_lshrrev_b32 v6, 2, v1
    v_mul_u32_u24 v6, 34, v6
    v_and_b32 v7, 3, v1
    v_lshlrev_b32 v7, 3, v7
    v_add_u32 v7, vcc, v6, v7
    v_add_u32 v7, vcc, 2, v7
    v_lshlrev_b32 v8, 5, v1
.endm

.text

// ----------------------------------------------------------------------------
// k_embed_q8_fast: out[b, col] = dequant(emb[ids[b]])[col]
// grid = (dim / 256, T, 1), block = 256
// +0 emb, +8 out, +0x10 ids (u32 per token), +0x18 u32 dim, +0x1c u32 row_stride
// @k k_embed_q8_fast vgpr=16 sgpr=48 lds=0 block=256
.p2align 8
k_embed_q8_fast:
    s_load_dwordx8 s[8:15], s[0:1], 0x0
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s20, s3, 2
    MKVO s16, s17, s18, s19, s12, s13, s20
    v_mov_b32 v1, 0
    buffer_load_dword v2, v1, s[16:19], 0 offen glc
    s_waitcnt vmcnt(0)
    v_readfirstlane_b32 s20, v2
    s_mul_i32 s20, s20, s15
    MKVO s20, s21, s22, s23, s8, s9, s20
    s_mov_b32 s24, s10
    s_mov_b32 s25, s11
    MKV s25, s26, s27
    s_lshl_b32 s28, s2, 8
    v_add_u32 v1, vcc, s28, v0                  // col
    v_cmp_gt_u32 vcc, s14, v1
    s_and_saveexec_b64 s[30:31], vcc
    s_cbranch_execz .Lemb_end
    v_lshrrev_b32 v2, 5, v1
    v_mul_u32_u24 v2, 34, v2                    // blk * 34
    v_and_b32 v3, 31, v1
    v_add_u32 v3, vcc, v2, v3
    buffer_load_ushort v4, v2, s[20:23], 0 offen
    buffer_load_sbyte v5, v3, s[20:23], 0 offen offset:2
    s_mul_i32 s28, s3, s14
    v_add_u32 v6, vcc, s28, v1
    v_lshlrev_b32 v6, 2, v6
    s_waitcnt vmcnt(0)
    v_cvt_f32_f16 v4, v4
    v_cvt_f32_i32 v5, v5
    v_mul_f32 v4, v4, v5
    buffer_store_dword v4, v6, s[24:27], 0 offen
    s_waitcnt vmcnt(0)
.Lemb_end:
    s_endpgm

// ----------------------------------------------------------------------------
// k_gemv_q8_1w: Q8_0 GEMV, one row per 32-lane half, 4 rows per group.
// grid = ((total_M + 3) / 4, batch, 1), block = 128
// +0 w0, +8 x, +0x10 y0, +0x18 u32 M0, +0x1c u32 K (multiple of 256),
// +0x20 u32 row_stride, +0x24 u32 flags (bit0 add_res, bit1 *sigmoid(scale[b]),
// bit2 multi_proj), +0x28 scale
// multi_proj (batch 1): +0x30 w1, +0x38 y1, +0x40 u32 M01, +0x44 u32 total_M,
// +0x48 w2, +0x50 y2, +0x58 u32 M012, +0x60 w3, +0x68 y3
// @k k_gemv_q8_1w vgpr=40 sgpr=80 lds=0 block=128
.p2align 8
k_gemv_q8_1w:
    s_load_dwordx8 s[24:31], s[0:1], 0x0        // w0 x y0 M0 K
    s_load_dwordx4 s[32:35], s[0:1], 0x20       // row_stride flags scale
    s_load_dwordx16 s[40:55], s[0:1], 0x30      // w1 y1 M01 total w2 y2 M012 - w3 y3
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    v_lshrrev_b32 v2, 5, v0
    s_lshl_b32 s36, s2, 2
    v_add_u32 v3, vcc, s36, v2                  // g_row
    s_mul_i32 s36, s3, s31
    s_lshl_b32 s36, s36, 2
    MKVO s8, s9, s10, s11, s26, s27, s36        // x + b*K*4
    Q8_LANE_SETUP
    s_lshr_b32 s37, s31, 8                      // K / 256
    s_bitcmp1_b32 s33, 2
    s_cbranch_scc1 .Lq1_multi
    v_cmp_gt_u32 vcc, s30, v3
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Lq1_end
    v_mov_b32 v4, 0                             // matrix
    v_mov_b32 v5, v3                            // row in the matrix
    s_mul_i32 s36, s3, s30
    v_add_u32 v9, vcc, s36, v3                  // y index = b*M0 + row
    s_branch .Lq1_rows
.Lq1_multi:
    v_cmp_gt_u32 vcc, s45, v3
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Lq1_end
    v_mov_b32 v4, 0                             // matrix = #bounds <= g_row
    v_mov_b32 v10, 0                            // its first row
    v_mov_b32 v12, s30
    v_cmp_le_u32 vcc, s30, v3
    v_cndmask_b32_e64 v11, 0, 1, vcc
    v_cndmask_b32 v10, v10, v12, vcc
    v_add_u32 v4, vcc, v4, v11
    v_mov_b32 v12, s44
    v_cmp_le_u32 vcc, s44, v3
    v_cndmask_b32_e64 v11, 0, 1, vcc
    v_cndmask_b32 v10, v10, v12, vcc
    v_add_u32 v4, vcc, v4, v11
    v_mov_b32 v12, s50
    v_cmp_le_u32 vcc, s50, v3
    v_cndmask_b32_e64 v11, 0, 1, vcc
    v_cndmask_b32 v10, v10, v12, vcc
    v_add_u32 v4, vcc, v4, v11
    v_sub_u32 v5, vcc, v3, v10
    v_mov_b32 v9, v5
.Lq1_rows:
    s_mov_b64 s[56:57], exec                    // lanes still to do
.Lq1_pass:
    v_readfirstlane_b32 s38, v4
    v_cmp_eq_u32 vcc, s38, v4
    s_and_b64 exec, s[56:57], vcc               // this pass: one matrix
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    s_cmp_eq_u32 s38, 1
    s_cbranch_scc0 .Lq1_n1
    s_mov_b32 s4, s40
    s_mov_b32 s5, s41
    s_mov_b32 s12, s42
    s_mov_b32 s13, s43
.Lq1_n1:
    s_cmp_eq_u32 s38, 2
    s_cbranch_scc0 .Lq1_n2
    s_mov_b32 s4, s46
    s_mov_b32 s5, s47
    s_mov_b32 s12, s48
    s_mov_b32 s13, s49
.Lq1_n2:
    s_cmp_eq_u32 s38, 3
    s_cbranch_scc0 .Lq1_n3
    s_mov_b32 s4, s52
    s_mov_b32 s5, s53
    s_mov_b32 s12, s54
    s_mov_b32 s13, s55
.Lq1_n3:
    MKV s5, s6, s7
    MKV s13, s14, s15
    v_mul_lo_u32 v10, v5, s32                   // row * row_stride
    v_add_u32 v11, vcc, v10, v6                 // scale offset
    v_add_u32 v12, vcc, v10, v7                 // quant offset
    v_mov_b32 v13, v8                           // x offset
    v_mov_b32 v30, 0
    s_mov_b32 s39, s37
.Lq1_k:
    Q8X
    Q8W s[4:7], v12, v11, v30
    v_add_u32 v11, vcc, 0x110, v11              // 8 blocks
    v_add_u32 v12, vcc, 0x110, v12
    v_add_u32 v13, vcc, 0x400, v13              // 256 floats
    s_add_u32 s39, s39, -1
    s_cmp_lg_u32 s39, 0
    s_cbranch_scc1 .Lq1_k
    HSUM32 v30, v31
    s_mov_b64 s[58:59], exec
    v_cmp_eq_u32 vcc, 0, v1
    s_and_b64 exec, exec, vcc
    v_lshlrev_b32 v14, 2, v9
    s_bitcmp1_b32 s33, 1
    s_cbranch_scc0 .Lq1_nosig
    s_lshl_b32 s36, s3, 2
    MKVO s16, s17, s18, s19, s34, s35, s36
    v_mov_b32 v15, 0
    buffer_load_dword v15, v15, s[16:19], 0 offen glc
    s_waitcnt vmcnt(0)
    SIGMOID v15
    v_mul_f32 v30, v30, v15
.Lq1_nosig:
    s_bitcmp1_b32 s33, 0
    s_cbranch_scc0 .Lq1_store
    buffer_load_dword v15, v14, s[12:15], 0 offen glc
    s_waitcnt vmcnt(0)
    v_add_f32 v30, v30, v15
.Lq1_store:
    buffer_store_dword v30, v14, s[12:15], 0 offen
    s_waitcnt expcnt(0)
    s_andn2_b64 s[56:57], s[56:57], s[58:59]
    s_mov_b64 exec, s[56:57]
    s_cbranch_execnz .Lq1_pass
.Lq1_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// ----------------------------------------------------------------------------
// k_gemv_q8_swiglu_1w: y[b*M + r] = silu(Wg[r] . x[b]) * (Wu[r] . x[b])
// grid = ((M + 3) / 4, batch, 1), block = 128
// +0 w_gate, +8 x, +0x10 y, +0x18 u32 M, +0x1c u32 K (multiple of 256),
// +0x20 u32 row_stride, +0x28 w_up
// @k k_gemv_q8_swiglu_1w vgpr=40 sgpr=64 lds=0 block=128
.p2align 8
k_gemv_q8_swiglu_1w:
    s_load_dwordx8 s[24:31], s[0:1], 0x0        // wg x y M K
    s_load_dwordx4 s[32:35], s[0:1], 0x20       // row_stride - wu
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    v_lshrrev_b32 v2, 5, v0
    s_lshl_b32 s36, s2, 2
    v_add_u32 v3, vcc, s36, v2                  // row
    s_mul_i32 s36, s3, s31
    s_lshl_b32 s36, s36, 2
    MKVO s8, s9, s10, s11, s26, s27, s36
    Q8_LANE_SETUP
    v_cmp_gt_u32 vcc, s30, v3
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Lsw_end
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    MKV s5, s6, s7
    s_mov_b32 s16, s34
    s_mov_b32 s17, s35
    MKV s17, s18, s19
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    MKV s13, s14, s15
    v_mul_lo_u32 v10, v3, s32
    v_add_u32 v11, vcc, v10, v6
    v_add_u32 v12, vcc, v10, v7
    v_mov_b32 v13, v8
    v_mov_b32 v30, 0
    v_mov_b32 v32, 0
    s_lshr_b32 s39, s31, 8
.Lsw_k:
    Q8X
    Q8W s[4:7], v12, v11, v30
    Q8W s[16:19], v12, v11, v32
    v_add_u32 v11, vcc, 0x110, v11
    v_add_u32 v12, vcc, 0x110, v12
    v_add_u32 v13, vcc, 0x400, v13
    s_add_u32 s39, s39, -1
    s_cmp_lg_u32 s39, 0
    s_cbranch_scc1 .Lsw_k
    HSUM32 v30, v31
    HSUM32 v32, v31
    SILU v30, v31
    v_mul_f32 v30, v30, v32
    v_cmp_eq_u32 vcc, 0, v1
    s_and_b64 exec, exec, vcc
    s_mul_i32 s36, s3, s30
    v_add_u32 v14, vcc, s36, v3
    v_lshlrev_b32 v14, 2, v14
    buffer_store_dword v30, v14, s[12:15], 0 offen
    s_waitcnt vmcnt(0)
.Lsw_end:
    s_endpgm

// ----------------------------------------------------------------------------
// k_rmsnorm_swiglu_heads: per 128-wide head, y = x * rsqrt(mean(x^2) + eps)
// * w * silu(z)
// grid = (hvalue, T, 1), block = 128
// +0 sout, +8 w (128 f32), +0x10 sz, +0x18 snorm, +0x20 u32 valuewidth, +0x24 f32 eps
// @k k_rmsnorm_swiglu_heads vgpr=72 sgpr=64 lds=16 block=128
.p2align 8
k_rmsnorm_swiglu_heads:
    s_load_dwordx8 s[24:31], s[0:1], 0x0
    s_load_dwordx2 s[32:33], s[0:1], 0x20
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    MKV s5, s6, s7
    s_mov_b32 s8, s26
    s_mov_b32 s9, s27
    MKV s9, s10, s11
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    MKV s13, s14, s15
    s_mov_b32 s16, s30
    s_mov_b32 s17, s31
    MKV s17, s18, s19
    s_mul_i32 s34, s3, s32
    s_lshl_b32 s35, s2, 7
    s_add_u32 s34, s34, s35
    v_add_u32 v1, vcc, s34, v0
    v_lshlrev_b32 v1, 2, v1                     // element byte offset
    v_lshlrev_b32 v2, 2, v0
    buffer_load_dword v4, v1, s[4:7], 0 offen glc
    buffer_load_dword v5, v2, s[8:11], 0 offen
    buffer_load_dword v6, v1, s[12:15], 0 offen glc
    s_waitcnt vmcnt(0)
    v_mul_f32 v7, v4, v4
    BSUM128 v7, v8
    v_mul_f32 v7, 0x3c000000, v7                // / 128
    v_add_f32 v7, s33, v7
    v_rsq_f32 v7, v7
    SILU v6, v8
    v_mul_f32 v4, v4, v7
    v_mul_f32 v4, v4, v5
    v_mul_f32 v4, v4, v6
    buffer_store_dword v4, v1, s[16:19], 0 offen
    s_waitcnt vmcnt(0)
    s_endpgm

// ----------------------------------------------------------------------------
// k_conv4_l2_fused: causal 4-tap depthwise conv + SiLU, L2-normalised per
// 128-wide head for the Q and K heads; chunk 0 also updates the conv history.
// grid = (convwidth / 128, ceil(T / 16), 1), block = 128
// +0 x [T, convwidth], +8 taps [convwidth, 4], +0x10 hist [convwidth, 3],
// +0x18 sq, +0x20 sk, +0x28 sv, +0x30 u32 convwidth, +0x34 u32 keywidth,
// +0x38 u32 valuewidth, +0x3c u32 hkey, +0x40 u32 T, +0x44 f32 eps
// @k k_conv4_l2_fused vgpr=72 sgpr=80 lds=16 block=128
.p2align 8
k_conv4_l2_fused:
    s_load_dwordx16 s[24:39], s[0:1], 0x0
    s_load_dwordx2 s[40:41], s[0:1], 0x40
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_lshl_b32 s42, s3, 4                       // b_start
    s_cmp_ge_u32 s42, s40
    s_cbranch_scc1 .Lc4_end
    s_add_u32 s43, s42, 16
    s_min_u32 s43, s43, s40
    s_sub_u32 s44, s43, s42                     // tokens in this chunk
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    MKV s5, s6, s7                              // x
    s_mov_b32 s8, s26
    s_mov_b32 s9, s27
    MKV s9, s10, s11                            // taps
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    MKV s13, s14, s15                           // hist
    s_lshl_b32 s45, s2, 7
    v_add_u32 v1, vcc, s45, v0                  // ch
    // output: Q head -> sq[ch], K head -> sk[ch - kw], V -> sv[ch - 2 kw]
    s_lshl_b32 s46, s39, 1                      // 2 * hkey
    s_mov_b32 s47, 0                            // do L2
    s_cmp_lt_u32 s2, s39
    s_cbranch_scc0 .Lc4_notq
    s_mov_b32 s16, s30
    s_mov_b32 s17, s31
    s_mov_b32 s48, s37                          // stride
    v_mov_b32 v2, v1
    s_mov_b32 s47, 1
    s_branch .Lc4_sel
.Lc4_notq:
    s_cmp_lt_u32 s2, s46
    s_cbranch_scc0 .Lc4_v
    s_mov_b32 s16, s32
    s_mov_b32 s17, s33
    s_mov_b32 s48, s37
    v_subrev_u32 v2, vcc, s37, v1
    s_mov_b32 s47, 1
    s_branch .Lc4_sel
.Lc4_v:
    s_mov_b32 s16, s34
    s_mov_b32 s17, s35
    s_mov_b32 s48, s38
    s_lshl_b32 s49, s37, 1
    v_subrev_u32 v2, vcc, s49, v1
.Lc4_sel:
    MKV s17, s18, s19
    s_mul_i32 s49, s42, s48
    v_add_u32 v2, vcc, s49, v2
    v_lshlrev_b32 v2, 2, v2                     // out offset at b_start
    s_lshl_b32 s48, s48, 2                      // out step
    s_lshl_b32 s50, s36, 2                      // x step
    v_lshlrev_b32 v3, 4, v1
    buffer_load_dwordx4 v[4:7], v3, s[8:11], 0 offen
    v_mul_u32_u24 v20, 12, v1                   // hist offset
    s_cmp_eq_u32 s3, 0
    s_cbranch_scc0 .Lc4_hx
    buffer_load_dword v8, v20, s[12:15], 0 offen glc
    buffer_load_dword v9, v20, s[12:15], 0 offen offset:4 glc
    buffer_load_dword v10, v20, s[12:15], 0 offen offset:8 glc
    s_branch .Lc4_hd
.Lc4_hx:
    s_sub_u32 s49, s42, 3
    s_mul_i32 s49, s49, s36
    v_add_u32 v11, vcc, s49, v1
    v_lshlrev_b32 v11, 2, v11
    buffer_load_dword v8, v11, s[4:7], 0 offen glc
    v_add_u32 v11, vcc, s50, v11
    buffer_load_dword v9, v11, s[4:7], 0 offen glc
    v_add_u32 v11, vcc, s50, v11
    buffer_load_dword v10, v11, s[4:7], 0 offen glc
.Lc4_hd:
    s_mul_i32 s49, s42, s36
    v_add_u32 v11, vcc, s49, v1
    v_lshlrev_b32 v11, 2, v11                   // x offset at b_start
    s_waitcnt vmcnt(0)
.Lc4_lp:
    buffer_load_dword v12, v11, s[4:7], 0 offen glc
    s_waitcnt vmcnt(0)
    v_mul_f32 v13, v4, v8
    v_mac_f32 v13, v5, v9
    v_mac_f32 v13, v6, v10
    v_mac_f32 v13, v7, v12
    v_mov_b32 v8, v9
    v_mov_b32 v9, v10
    v_mov_b32 v10, v12
    SILU v13, v14
    s_cmp_eq_u32 s47, 0
    s_cbranch_scc1 .Lc4_st
    v_mul_f32 v15, v13, v13
    BSUM128 v15, v14
    v_add_f32 v15, s41, v15
    v_rsq_f32 v15, v15
    v_mul_f32 v13, v13, v15
.Lc4_st:
    buffer_store_dword v13, v2, s[16:19], 0 offen
    s_waitcnt expcnt(0)
    v_add_u32 v2, vcc, s48, v2
    v_add_u32 v11, vcc, s50, v11
    s_sub_u32 s44, s44, 1
    s_cmp_lg_u32 s44, 0
    s_cbranch_scc1 .Lc4_lp
    s_cmp_eq_u32 s3, 0
    s_cbranch_scc0 .Lc4_end
    s_cmp_le_u32 s40, 16
    s_cbranch_scc1 .Lc4_save
    s_sub_u32 s49, s40, 3                       // T > 16: history = x[T-3 .. T-1]
    s_mul_i32 s49, s49, s36
    v_add_u32 v11, vcc, s49, v1
    v_lshlrev_b32 v11, 2, v11
    buffer_load_dword v8, v11, s[4:7], 0 offen glc
    v_add_u32 v11, vcc, s50, v11
    buffer_load_dword v9, v11, s[4:7], 0 offen glc
    v_add_u32 v11, vcc, s50, v11
    buffer_load_dword v10, v11, s[4:7], 0 offen glc
    s_waitcnt vmcnt(0)
.Lc4_save:
    buffer_store_dword v8, v20, s[12:15], 0 offen
    buffer_store_dword v9, v20, s[12:15], 0 offen offset:4
    buffer_store_dword v10, v20, s[12:15], 0 offen offset:8
.Lc4_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// ----------------------------------------------------------------------------
// k_delta128_fast: gated delta-rule recurrence, one value column per half
// grid = (valuewidth / 4, 1, 1), block = 128
// +0 sq, +8 sk ([T, Hk*128]), +0x10 sv ([T, v_stride]), +0x18 sa, +0x20 sb
// ([T, Hv]), +0x28 acoef [Hv], +0x30 dt [Hv], +0x38 state [Hv, 128, 128],
// +0x40 out [T, valuewidth], +0x48 u32 Hk (pow2), +0x4c u32 Hv,
// +0x50 u32 v_stride, +0x54 u32 T
// g = exp(A * softplus(a + dt)), beta = sigmoid(b),
// S = g*S + k * beta * (v - g * (S.k)), out = (S.q) / sqrt(128)
// @k k_delta128_fast vgpr=56 sgpr=80 lds=0 block=128
.p2align 8
k_delta128_fast:
    s_load_dwordx16 s[24:39], s[0:1], 0x0
    s_load_dwordx8 s[40:47], s[0:1], 0x40
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_mov_b32 s4, s24
    s_mov_b32 s5, s25
    MKV s5, s6, s7                              // q
    s_mov_b32 s8, s26
    s_mov_b32 s9, s27
    MKV s9, s10, s11                            // k
    s_mov_b32 s12, s28
    s_mov_b32 s13, s29
    MKV s13, s14, s15                           // v
    s_mov_b32 s16, s30
    s_mov_b32 s17, s31
    MKV s17, s18, s19                           // a
    s_mov_b32 s20, s32
    s_mov_b32 s21, s33
    MKV s21, s22, s23                           // b
    s_mov_b32 s48, s34
    s_mov_b32 s49, s35
    MKV s49, s50, s51                           // A
    s_mov_b32 s52, s36
    s_mov_b32 s53, s37
    MKV s53, s54, s55                           // dt
    s_mov_b32 s56, s38
    s_mov_b32 s57, s39
    MKV s57, s58, s59                           // state
    s_mov_b32 s64, s40
    s_mov_b32 s65, s41
    MKV s65, s66, s67                           // out
    v_lshrrev_b32 v2, 5, v0
    v_and_b32 v1, 31, v0
    s_lshl_b32 s68, s2, 2
    v_add_u32 v3, vcc, s68, v2                  // v_idx
    v_lshrrev_b32 v4, 7, v3                     // h
    s_sub_u32 s68, s42, 1
    v_and_b32 v5, s68, v4                       // kh
    v_lshlrev_b32 v5, 7, v5
    v_lshlrev_b32 v6, 2, v1
    v_add_u32 v5, vcc, v5, v6
    v_lshlrev_b32 v5, 2, v5                     // q/k offset
    v_lshlrev_b32 v6, 2, v3                     // v / out offset
    v_lshlrev_b32 v7, 2, v4                     // a/b/A/dt offset
    v_lshlrev_b32 v8, 7, v3
    v_lshlrev_b32 v9, 2, v1
    v_add_u32 v8, vcc, v8, v9
    v_lshlrev_b32 v8, 2, v8                     // state offset
    v_mov_b32 v9, v6                            // out offset
    buffer_load_dwordx4 v[32:35], v8, s[56:59], 0 offen glc
    buffer_load_dword v10, v7, s[48:51], 0 offen
    buffer_load_dword v11, v7, s[52:55], 0 offen
    s_lshl_b32 s68, s42, 9                      // q/k step
    s_lshl_b32 s69, s44, 2                      // v step
    s_lshl_b32 s70, s43, 2                      // a/b step
    s_lshl_b32 s71, s43, 9                      // out step
    s_mov_b32 s72, s45
    s_waitcnt vmcnt(0)
.Ld_lp:
    buffer_load_dwordx4 v[24:27], v5, s[8:11], 0 offen glc
    buffer_load_dwordx4 v[28:31], v5, s[4:7], 0 offen glc
    buffer_load_dword v36, v7, s[16:19], 0 offen glc
    buffer_load_dword v37, v7, s[20:23], 0 offen glc
    buffer_load_dword v38, v6, s[12:15], 0 offen glc
    s_waitcnt vmcnt(0)
    v_add_f32 v36, v36, v11                     // x = a + dt
    SIGMOID v37                                 // beta
    v_and_b32 v41, 0x7fffffff, v36
    v_mul_f32 v41, 0xbfb8aa3b, v41
    v_exp_f32 v41, v41                          // u = exp(-|x|)
    v_add_f32 v42, 1.0, v41
    v_add_f32 v43, -1.0, v42
    v_sub_f32 v43, v41, v43                     // lo = u - ((1+u) - 1)
    v_rcp_f32 v44, v42
    v_log_f32 v45, v42
    v_mul_f32 v43, v43, v44
    v_mac_f32 v43, 0x3f317218, v45              // ln(1+u)
    v_max_f32 v46, 0, v36
    v_add_f32 v36, v46, v43                     // softplus(x)
    v_mul_f32 v36, v36, v10
    v_mul_f32 v36, 0x3fb8aa3b, v36
    v_exp_f32 v36, v36                          // g
    v_mul_f32 v39, v24, v32
    v_mac_f32 v39, v25, v33
    v_mac_f32 v39, v26, v34
    v_mac_f32 v39, v27, v35
    HSUM32 v39, v40
    v_mul_f32 v39, v39, v36
    v_sub_f32 v39, v38, v39
    v_mul_f32 v39, v39, v37                     // delta
    v_mul_f32 v32, v32, v36
    v_mul_f32 v33, v33, v36
    v_mul_f32 v34, v34, v36
    v_mul_f32 v35, v35, v36
    v_mac_f32 v32, v24, v39
    v_mac_f32 v33, v25, v39
    v_mac_f32 v34, v26, v39
    v_mac_f32 v35, v27, v39
    v_mul_f32 v40, v28, v32
    v_mac_f32 v40, v29, v33
    v_mac_f32 v40, v30, v34
    v_mac_f32 v40, v31, v35
    HSUM32 v40, v41
    v_mul_f32 v40, 0x3db504f3, v40              // / sqrt(128)
    s_mov_b64 s[60:61], exec
    v_cmp_eq_u32 vcc, 0, v1
    s_and_b64 exec, exec, vcc
    buffer_store_dword v40, v9, s[64:67], 0 offen
    s_waitcnt expcnt(0)
    s_mov_b64 exec, s[60:61]
    v_add_u32 v5, vcc, s68, v5
    v_add_u32 v6, vcc, s69, v6
    v_add_u32 v7, vcc, s70, v7
    v_add_u32 v9, vcc, s71, v9
    s_sub_u32 s72, s72, 1
    s_cmp_lg_u32 s72, 0
    s_cbranch_scc1 .Ld_lp
    buffer_store_dwordx4 v[32:35], v8, s[56:59], 0 offen
    s_waitcnt vmcnt(0)
    s_endpgm

// ----------------------------------------------------------------------------
// k_qk_norm_rope_kv / k_qk_norm_rope_kv_half: per-head RMSNorm of Q and K,
// split-half partial RoPE, K and V stored to the cache at start_pos + b
// (f32, or f16 for _half). Q goes to sq_out in f32.
// grid = (nhead + 2 * nkv, T, 1), block = 128
// +0 sqkv ([T, 2*qwidth], per head hdim Q then hdim gate), +8 sk_in, +0x10 sv_in,
// +0x18 sq_out, +0x20 k_cache, +0x28 v_cache, +0x30 qn [hdim], +0x38 kn [hdim],
// +0x40 rope ([T, rope_dim]: cos[half] then sin[half]), +0x48 state (+4 start_pos),
// +0x50 u32 nhead, +0x54 u32 nkv, +0x58 u32 hdim (128 or 256),
// +0x5c u32 rope_dim, +0x60 f32 eps, +0x64 f32 1/hdim
.macro ST_EL off, val
    s_cmp_eq_u32 s54, 2
    s_cbranch_scc1 1f
    v_lshlrev_b32 v60, 2, \off
    buffer_store_dword \val, v60, s[8:11], 0 offen
    s_waitcnt expcnt(0)
    s_branch 2f
1:
    v_lshlrev_b32 v60, 1, \off
    v_cvt_f16_f32 v61, \val
    buffer_store_short v61, v60, s[8:11], 0 offen
    s_waitcnt expcnt(0)
2:
.endm

// \out = RoPE(element \e) from the normalised head in LDS [16 + e*4]
.macro ROPE_EL e, xn, out
    v_mov_b32 \out, \xn
    v_cmp_gt_u32 vcc, s47, \e
    s_and_saveexec_b64 s[60:61], vcc
    v_cmp_gt_u32_e64 s[62:63], s55, \e          // e < half
    v_subrev_u32 v40, vcc, s55, \e              // e - half
    v_add_u32 v41, vcc, s55, \e                 // e + half
    v_cndmask_b32_e64 v42, v40, \e, s[62:63]    // i
    v_cndmask_b32_e64 v43, v40, v41, s[62:63]   // partner
    v_cndmask_b32_e64 v44, \e, v41, s[62:63]    // half + i
    v_lshlrev_b32 v42, 2, v42
    v_lshlrev_b32 v44, 2, v44
    v_lshlrev_b32 v43, 2, v43
    buffer_load_dword v45, v42, s[16:19], 0 offen glc
    buffer_load_dword v46, v44, s[16:19], 0 offen glc
    ds_read_b32 v47, v43 offset:16
    s_waitcnt vmcnt(0) lgkmcnt(0)
    v_xor_b32 v48, 0x80000000, v46
    v_cndmask_b32_e64 v46, v46, v48, s[62:63]   // -sin for the first half
    v_mul_f32 \out, \xn, v45
    v_mac_f32 \out, v47, v46
    s_mov_b64 exec, s[60:61]
.endm

.macro QK_NORM_ROPE_KV name, es
.p2align 8
\name:
    s_load_dwordx16 s[24:39], s[0:1], 0x0
    s_load_dwordx8 s[40:47], s[0:1], 0x40
    s_load_dwordx2 s[48:49], s[0:1], 0x60
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_mov_b32 s20, s42
    s_mov_b32 s21, s43
    MKV s21, s22, s23
    v_mov_b32 v1, 4
    buffer_load_dword v1, v1, s[20:23], 0 offen glc
    s_waitcnt vmcnt(0)
    v_readfirstlane_b32 s50, v1                 // start_pos
    s_mul_i32 s51, s45, s46                     // kvwidth
    s_lshr_b32 s55, s47, 1                      // half
    s_mul_i32 s52, s3, s47
    s_lshl_b32 s52, s52, 2
    MKVO s16, s17, s18, s19, s40, s41, s52      // rope row b
    s_add_u32 s52, s44, s45                     // nhead + nkv
    s_cmp_ge_u32 s2, s52
    s_cbranch_scc1 .Lqk_v\@
    s_cmp_lt_u32 s2, s44
    s_cbranch_scc0 .Lqk_k\@
    // Q head
    s_mul_i32 s53, s44, s46                     // qwidth
    s_mul_i32 s53, s3, s53
    s_mul_i32 s56, s2, s46
    s_add_u32 s53, s53, s56                     // b*qwidth + h*hdim
    s_lshl_b32 s56, s53, 3
    MKVO s4, s5, s6, s7, s24, s25, s56          // in
    s_lshl_b32 s56, s53, 2
    MKVO s8, s9, s10, s11, s30, s31, s56        // out (f32)
    s_mov_b32 s12, s36
    s_mov_b32 s13, s37
    MKV s13, s14, s15                           // qn
    s_mov_b32 s54, 4
    s_branch .Lqk_norm\@
.Lqk_k\@:
    s_sub_u32 s53, s2, s44                      // kh
    s_mul_i32 s56, s3, s51
    s_mul_i32 s57, s53, s46
    s_add_u32 s56, s56, s57
    s_lshl_b32 s56, s56, 2
    MKVO s4, s5, s6, s7, s26, s27, s56
    s_add_u32 s56, s50, s3
    s_mul_i32 s56, s56, s51
    s_add_u32 s56, s56, s57
    s_mul_i32 s56, s56, \es
    MKVO s8, s9, s10, s11, s32, s33, s56
    s_mov_b32 s12, s38
    s_mov_b32 s13, s39
    MKV s13, s14, s15                           // kn
    s_mov_b32 s54, \es
.Lqk_norm\@:
    v_lshlrev_b32 v1, 2, v0
    v_add_u32 v2, vcc, 0x80, v0                 // e1 = tid + 128
    s_cmp_eq_u32 s46, 256
    s_cselect_b32 s57, 1, 0                     // has e1
    buffer_load_dword v4, v1, s[4:7], 0 offen glc
    buffer_load_dword v6, v1, s[12:15], 0 offen
    v_mov_b32 v5, 0
    v_mov_b32 v7, 0
    s_cmp_eq_u32 s57, 0
    s_cbranch_scc1 .Lqk_l1\@
    buffer_load_dword v5, v1, s[4:7], 0 offen offset:512 glc
    buffer_load_dword v7, v1, s[12:15], 0 offen offset:512
.Lqk_l1\@:
    s_waitcnt vmcnt(0)
    v_mul_f32 v8, v4, v4
    v_mac_f32 v8, v5, v5
    BSUM128 v8, v9
    v_mul_f32 v8, s49, v8
    v_add_f32 v8, s48, v8
    v_rsq_f32 v8, v8
    v_mul_f32 v4, v4, v8
    v_mul_f32 v4, v4, v6                        // xn0
    v_mul_f32 v5, v5, v8
    v_mul_f32 v5, v5, v7                        // xn1
    ds_write_b32 v1, v4 offset:16
    ds_write_b32 v1, v5 offset:528
    s_waitcnt lgkmcnt(0)
    s_barrier
    ROPE_EL v0, v4, v10
    ST_EL v0, v10
    s_cmp_eq_u32 s57, 0
    s_cbranch_scc1 .Lqk_end\@
    ROPE_EL v2, v5, v11
    ST_EL v2, v11
    s_branch .Lqk_end\@
.Lqk_v\@:
    s_sub_u32 s53, s2, s52                      // vh
    s_mul_i32 s56, s3, s51
    s_mul_i32 s57, s53, s46
    s_add_u32 s56, s56, s57
    s_lshl_b32 s56, s56, 2
    MKVO s4, s5, s6, s7, s28, s29, s56
    s_add_u32 s56, s50, s3
    s_mul_i32 s56, s56, s51
    s_add_u32 s56, s56, s57
    s_mul_i32 s56, s56, \es
    MKVO s8, s9, s10, s11, s34, s35, s56
    s_mov_b32 s54, \es
    v_lshlrev_b32 v1, 2, v0
    v_add_u32 v2, vcc, 0x80, v0
    buffer_load_dword v4, v1, s[4:7], 0 offen glc
    s_waitcnt vmcnt(0)
    ST_EL v0, v4
    s_cmp_eq_u32 s46, 256
    s_cbranch_scc0 .Lqk_end\@
    buffer_load_dword v5, v1, s[4:7], 0 offen offset:512 glc
    s_waitcnt vmcnt(0)
    ST_EL v2, v5
.Lqk_end\@:
    s_waitcnt vmcnt(0)
    s_endpgm
.endm

// @k k_qk_norm_rope_kv vgpr=72 sgpr=80 lds=1040 block=128
QK_NORM_ROPE_KV k_qk_norm_rope_kv, 4
// @k k_qk_norm_rope_kv_half vgpr=72 sgpr=80 lds=1040 block=128
QK_NORM_ROPE_KV k_qk_norm_rope_kv_half, 2

// ----------------------------------------------------------------------------
// k_attn_gate_{128,256}[_half]: decode attention over the K/V cache, 4 warps
// (32-lane halves) striding the tokens 0..start_pos+b with an online softmax,
// merged in LDS, times sigmoid(gate).
// grid = (nhead, T, 1), block = 128
// +0 sq [T, nhead*hdim], +8 k_cache, +0x10 v_cache ([seq, nkv*hdim], f32 or
// f16), +0x18 sqkv (gate = second hdim of each head), +0x20 out, +0x28 state
// (+4 start_pos), +0x30 u32 nhead, +0x34 u32 nkv, +0x38 u32 gqa_shift,
// +0x3c f32 scale
// 4 f16 -> 4 f32 in place: \r0/\r1 hold the packed halfs on entry
.macro H4 r0, r1, r2, r3
    v_lshrrev_b32 v59, 16, \r1
    v_cvt_f32_f16 \r3, v59
    v_cvt_f32_f16 \r2, \r1
    v_lshrrev_b32 v59, 16, \r0
    v_cvt_f32_f16 \r1, v59
    v_cvt_f32_f16 \r0, \r0
.endm

.macro ATTN_GATE name, hd, es
.p2align 8
\name:
    s_load_dwordx16 s[24:39], s[0:1], 0x0
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_mov_b32 s20, s34
    s_mov_b32 s21, s35
    MKV s21, s22, s23
    v_mov_b32 v1, 4
    buffer_load_dword v1, v1, s[20:23], 0 offen glc
    s_waitcnt vmcnt(0)
    v_readfirstlane_b32 s40, v1
    s_add_u32 s41, s40, s3                      // max_t
    s_lshr_b32 s42, s2, s38                     // kv head
    s_mul_i32 s43, s3, s36
    s_add_u32 s43, s43, s2                      // b*nhead + h
    s_mul_i32 s44, s43, \hd*4
    MKVO s4, s5, s6, s7, s24, s25, s44          // q
    MKVO s20, s21, s22, s23, s32, s33, s44      // out
    s_mul_i32 s44, s43, \hd*8
    s_add_u32 s44, s44, \hd*4
    MKVO s16, s17, s18, s19, s30, s31, s44      // gate
    s_mul_i32 s44, s42, \hd*\es
    MKVO s8, s9, s10, s11, s26, s27, s44        // k_cache head
    MKVO s12, s13, s14, s15, s28, s29, s44      // v_cache head
    s_mul_i32 s45, s37, \hd*\es                 // token stride
    s_lshl_b32 s46, s45, 2                      // 4 tokens
    v_lshrrev_b32 v2, 5, v0
    v_and_b32 v1, 31, v0
    v_lshlrev_b32 v3, 4, v1                     // lane * 16
    buffer_load_dwordx4 v[32:35], v3, s[4:7], 0 offen glc
.if \hd == 256
    buffer_load_dwordx4 v[36:39], v3, s[4:7], 0 offen offset:512 glc
.endif
    v_mov_b32 v40, 0
    v_mov_b32 v41, 0
    v_mov_b32 v42, 0
    v_mov_b32 v43, 0
    v_mov_b32 v44, 0
    v_mov_b32 v45, 0
    v_mov_b32 v46, 0
    v_mov_b32 v47, 0
    v_mov_b32 v48, 0xf149f2ca                   // m = -1e30
    v_mov_b32 v49, 0                            // l
    v_mov_b32 v50, v2                           // t = warp
    v_mul_lo_u32 v51, v2, s45
    v_mul_u32_u24 v4, \es*4, v1
    v_add_u32 v51, vcc, v51, v4                 // KV byte offset
    s_waitcnt vmcnt(0)
    s_mov_b64 s[56:57], exec
.La_lp\@:
    v_cmp_ge_u32 vcc, s41, v50
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .La_done\@
.if \es == 4
    buffer_load_dwordx4 v[16:19], v51, s[8:11], 0 offen glc
    buffer_load_dwordx4 v[24:27], v51, s[12:15], 0 offen glc
.if \hd == 256
    buffer_load_dwordx4 v[20:23], v51, s[8:11], 0 offen offset:512 glc
    buffer_load_dwordx4 v[28:31], v51, s[12:15], 0 offen offset:512 glc
.endif
    s_waitcnt vmcnt(0)
.else
    buffer_load_dwordx2 v[16:17], v51, s[8:11], 0 offen glc
    buffer_load_dwordx2 v[24:25], v51, s[12:15], 0 offen glc
.if \hd == 256
    buffer_load_dwordx2 v[20:21], v51, s[8:11], 0 offen offset:256 glc
    buffer_load_dwordx2 v[28:29], v51, s[12:15], 0 offen offset:256 glc
.endif
    s_waitcnt vmcnt(0)
    H4 v16, v17, v18, v19
    H4 v24, v25, v26, v27
.if \hd == 256
    H4 v20, v21, v22, v23
    H4 v28, v29, v30, v31
.endif
.endif
    v_mul_f32 v52, v16, v32
    v_mac_f32 v52, v17, v33
    v_mac_f32 v52, v18, v34
    v_mac_f32 v52, v19, v35
.if \hd == 256
    v_mac_f32 v52, v20, v36
    v_mac_f32 v52, v21, v37
    v_mac_f32 v52, v22, v38
    v_mac_f32 v52, v23, v39
.endif
    HSUM32 v52, v53
    v_mul_f32 v52, s39, v52                     // score
    v_max_f32 v53, v48, v52                     // new m
    v_sub_f32 v54, v48, v53
    v_mul_f32 v54, 0x3fb8aa3b, v54
    v_exp_f32 v54, v54                          // alpha
    v_sub_f32 v55, v52, v53
    v_mul_f32 v55, 0x3fb8aa3b, v55
    v_exp_f32 v55, v55                          // p
    v_mov_b32 v48, v53
    v_mul_f32 v49, v49, v54
    v_add_f32 v49, v49, v55
    v_mul_f32 v40, v40, v54
    v_mul_f32 v41, v41, v54
    v_mul_f32 v42, v42, v54
    v_mul_f32 v43, v43, v54
    v_mac_f32 v40, v24, v55
    v_mac_f32 v41, v25, v55
    v_mac_f32 v42, v26, v55
    v_mac_f32 v43, v27, v55
.if \hd == 256
    v_mul_f32 v44, v44, v54
    v_mul_f32 v45, v45, v54
    v_mul_f32 v46, v46, v54
    v_mul_f32 v47, v47, v54
    v_mac_f32 v44, v28, v55
    v_mac_f32 v45, v29, v55
    v_mac_f32 v46, v30, v55
    v_mac_f32 v47, v31, v55
.endif
    v_add_u32 v50, vcc, 4, v50
    v_add_u32 v51, vcc, s46, v51
    s_branch .La_lp\@
.La_done\@:
    s_mov_b64 exec, s[56:57]
    // publish m, l at [w*4], [16 + w*4]; O_w[e] at 0x100 + w*1024 + e*4
    v_lshlrev_b32 v4, 2, v2
    ds_write_b32 v4, v48
    ds_write_b32 v4, v49 offset:16
    v_lshlrev_b32 v5, 10, v2
    v_add_u32 v5, vcc, v5, v3
    ds_write_b128 v5, v[40:43] offset:256
.if \hd == 256
    ds_write_b128 v5, v[44:47] offset:768
.endif
    s_waitcnt lgkmcnt(0)
    s_barrier
    v_mov_b32 v4, 0
    ds_read_b128 v[16:19], v4
    ds_read_b128 v[20:23], v4 offset:16
    s_waitcnt lgkmcnt(0)
    v_max_f32 v24, v16, v17
    v_max_f32 v25, v18, v19
    v_max_f32 v24, v24, v25                     // m_max
    v_sub_f32 v28, v16, v24
    v_sub_f32 v29, v17, v24
    v_sub_f32 v30, v18, v24
    v_sub_f32 v31, v19, v24
    v_mul_f32 v28, 0x3fb8aa3b, v28
    v_mul_f32 v29, 0x3fb8aa3b, v29
    v_mul_f32 v30, 0x3fb8aa3b, v30
    v_mul_f32 v31, 0x3fb8aa3b, v31
    v_exp_f32 v28, v28
    v_exp_f32 v29, v29
    v_exp_f32 v30, v30
    v_exp_f32 v31, v31
    v_cmp_lt_f32 vcc, 0, v20
    v_cndmask_b32 v28, 0, v28, vcc
    v_cmp_lt_f32 vcc, 0, v21
    v_cndmask_b32 v29, 0, v29, vcc
    v_cmp_lt_f32 vcc, 0, v22
    v_cndmask_b32 v30, 0, v30, vcc
    v_cmp_lt_f32 vcc, 0, v23
    v_cndmask_b32 v31, 0, v31, vcc
    v_mul_f32 v25, v20, v28
    v_mac_f32 v25, v21, v29
    v_mac_f32 v25, v22, v30
    v_mac_f32 v25, v23, v31
    v_rcp_f32 v25, v25
    v_mul_f32 v28, v28, v25
    v_mul_f32 v29, v29, v25
    v_mul_f32 v30, v30, v25
    v_mul_f32 v31, v31, v25
    v_lshlrev_b32 v6, 2, v0                     // element tid
    buffer_load_dword v8, v6, s[16:19], 0 offen glc
    ds_read_b32 v10, v6 offset:256
    ds_read_b32 v11, v6 offset:1280
    ds_read_b32 v12, v6 offset:2304
    ds_read_b32 v13, v6 offset:3328
    s_waitcnt vmcnt(0) lgkmcnt(0)
    SIGMOID v8
    v_mul_f32 v14, v10, v28
    v_mac_f32 v14, v11, v29
    v_mac_f32 v14, v12, v30
    v_mac_f32 v14, v13, v31
    v_mul_f32 v14, v14, v8
    buffer_store_dword v14, v6, s[20:23], 0 offen
    s_waitcnt expcnt(0)
.if \hd == 256
    buffer_load_dword v8, v6, s[16:19], 0 offen offset:512 glc
    ds_read_b32 v10, v6 offset:768
    ds_read_b32 v11, v6 offset:1792
    ds_read_b32 v12, v6 offset:2816
    ds_read_b32 v13, v6 offset:3840
    s_waitcnt vmcnt(0) lgkmcnt(0)
    SIGMOID v8
    v_mul_f32 v14, v10, v28
    v_mac_f32 v14, v11, v29
    v_mac_f32 v14, v12, v30
    v_mac_f32 v14, v13, v31
    v_mul_f32 v14, v14, v8
    buffer_store_dword v14, v6, s[20:23], 0 offen offset:512
.endif
    s_waitcnt vmcnt(0)
    s_endpgm
.endm

// @k k_attn_gate_128 vgpr=64 sgpr=64 lds=4352 block=128
ATTN_GATE k_attn_gate_128, 128, 4
// @k k_attn_gate_256 vgpr=64 sgpr=64 lds=4352 block=128
ATTN_GATE k_attn_gate_256, 256, 4
// @k k_attn_gate_128_half vgpr=64 sgpr=64 lds=4352 block=128
ATTN_GATE k_attn_gate_128_half, 128, 2
// @k k_attn_gate_256_half vgpr=64 sgpr=64 lds=4352 block=128
ATTN_GATE k_attn_gate_256_half, 256, 2
