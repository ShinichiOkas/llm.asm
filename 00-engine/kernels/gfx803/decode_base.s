// ============================================================================
// kernels/gfx803/decode_base.s - GCN3 (gfx803, Polaris) decode base kernels
//
// Same argument blocks as the SASS kernels in kernels/sm86/qwen35-moe
// (kernarg byte N == SASS c0[0x160 + N]), so the host graph can fill `args`
// unchanged. Launch ABI (drivers/amd_polaris10/polaris_hal.inc fill_launch):
//   s[0:1] = kernarg pointer, s2/s3/s4 = workgroup id x/y/z, v0 = thread id x
// Memory is reached through raw buffer descriptors built from 64-bit
// pointers (stride 0, num_records 0xffffffff, dword3 0x27fac), never FLAT, so
// the SH_MEM apertures do not matter. 32-bit byte offsets: a single tensor
// row block must stay below 4 GiB.
//
// "// @k <name> vgpr=N sgpr=N lds=N block=N" lines are read by
// tools/build_gfx803.py to emit the launch table.
// Build: python3 tools/build_gfx803.py kernels/gfx803/decode_base.s build/
// ============================================================================

// Raw buffer descriptor in s[\b:\b+3] from a 64-bit pointer already in s[\b:\b+1]
.macro MKV hi, nr, w3
    s_and_b32 \hi, \hi, 0xffff
    s_mov_b32 \nr, -1
    s_mov_b32 \w3, 0x27fac
.endm

// One step of a workgroup LDS sum: lanes with tid < \s add slot tid + \s.
// v3 = tid*4, v_acc = own running value; s[28:29] scratch exec.
.macro LDS_SUM_STEP s, acc
    v_cmp_gt_u32 vcc, \s, v0
    s_and_saveexec_b64 s[28:29], vcc
    ds_read_b32 v30, v3 offset:(\s*4)
    s_waitcnt lgkmcnt(0)
    v_add_f32 \acc, \acc, v30
    ds_write_b32 v3, \acc
    s_waitcnt lgkmcnt(0)
    s_mov_b64 exec, s[28:29]
    s_barrier
.endm

// (best v10, id v11) <- (cand v12, id v13): larger value wins, lowest id on ties
.macro ARGMAX_TIE
    v_cmp_gt_f32 vcc, v12, v10
    v_cmp_eq_f32_e64 s[30:31], v12, v10
    v_cmp_lt_u32_e64 s[32:33], v13, v11
    s_and_b64 s[30:31], s[30:31], s[32:33]
    s_or_b64 vcc, vcc, s[30:31]
    v_cndmask_b32 v10, v10, v12, vcc
    v_cndmask_b32 v11, v11, v13, vcc
.endm

// One step of the (val, id) LDS argmax: vals at tid*4, ids at \idoff + tid*4
.macro LDS_ARGMAX_STEP s, idoff
    v_cmp_gt_u32 vcc, \s, v0
    s_and_saveexec_b64 s[28:29], vcc
    ds_read_b32 v12, v3 offset:(\s*4)
    ds_read_b32 v13, v3 offset:(\idoff + \s*4)
    s_waitcnt lgkmcnt(0)
    ARGMAX_TIE
    ds_write_b32 v3, v10
    ds_write_b32 v3, v11 offset:\idoff
    s_waitcnt lgkmcnt(0)
    s_mov_b64 exec, s[28:29]
    s_barrier
.endm

.text

// ----------------------------------------------------------------------------
// k_vec_add_128: dst[i] = a[i] + b[i]
// grid = ((n + 511) / 512, 1, 1), block = 128; 4 floats per thread
// +0 a, +8 b, +0x10 dst, +0x18 u32 n (multiple of 4)
// @k k_vec_add_128 vgpr=16 sgpr=48 lds=0 block=128
.p2align 8
k_vec_add_128:
    s_load_dwordx2 s[8:9], s[0:1], 0x0
    s_load_dwordx2 s[12:13], s[0:1], 0x8
    s_load_dwordx2 s[16:17], s[0:1], 0x10
    s_load_dword s20, s[0:1], 0x18
    s_waitcnt lgkmcnt(0)
    MKV s9, s10, s11
    MKV s13, s14, s15
    MKV s17, s18, s19
    s_lshl_b32 s21, s2, 7
    v_add_u32 v1, vcc, s21, v0
    v_lshlrev_b32 v1, 2, v1                 // first element
    v_cmp_gt_u32 vcc, s20, v1
    s_and_saveexec_b64 s[22:23], vcc
    s_cbranch_execz .Lva_end
    v_lshlrev_b32 v2, 2, v1                 // byte offset
    buffer_load_dwordx4 v[4:7], v2, s[8:11], 0 offen
    buffer_load_dwordx4 v[8:11], v2, s[12:15], 0 offen
    s_waitcnt vmcnt(0)
    v_add_f32 v4, v4, v8
    v_add_f32 v5, v5, v9
    v_add_f32 v6, v6, v10
    v_add_f32 v7, v7, v11
    buffer_store_dwordx4 v[4:7], v2, s[16:19], 0 offen
    s_waitcnt vmcnt(0)
.Lva_end:
    s_endpgm

// ----------------------------------------------------------------------------
// k_rmsnorm_256: y = x * rsqrt(sum(x^2) * inv_dim + eps) * w, one row per group
// grid = (rows, 1, 1), block = 256
// +0 x, +8 w, +0x10 y, +0x18 u32 dim (multiple of 4), +0x1c f32 eps,
// +0x20 f32 inv_dim
// @k k_rmsnorm_256 vgpr=32 sgpr=48 lds=1024 block=256
.p2align 8
k_rmsnorm_256:
    s_load_dwordx2 s[8:9], s[0:1], 0x0
    s_load_dwordx2 s[12:13], s[0:1], 0x8
    s_load_dwordx2 s[16:17], s[0:1], 0x10
    s_load_dwordx4 s[20:23], s[0:1], 0x18   // dim, eps, inv_dim, -
    s_waitcnt lgkmcnt(0)
    MKV s9, s10, s11
    MKV s13, s14, s15
    MKV s17, s18, s19
    s_mov_b32 m0, -1
    s_mul_i32 s24, s2, s20
    s_lshl_b32 s24, s24, 2                  // row byte base
    v_lshlrev_b32 v3, 2, v0                 // LDS slot
    v_lshlrev_b32 v1, 2, v0                 // element i = tid*4
    v_mov_b32 v10, 0
    s_mov_b64 s[26:27], exec
.Lrn_sq:
    v_cmp_gt_u32 vcc, s20, v1
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Lrn_sq_done
    v_lshlrev_b32 v2, 2, v1
    v_add_u32 v2, vcc, s24, v2
    buffer_load_dwordx4 v[4:7], v2, s[8:11], 0 offen
    s_waitcnt vmcnt(0)
    v_mac_f32 v10, v4, v4
    v_mac_f32 v10, v5, v5
    v_mac_f32 v10, v6, v6
    v_mac_f32 v10, v7, v7
    v_add_u32 v1, vcc, 0x400, v1            // += 256 threads * 4
    s_branch .Lrn_sq
.Lrn_sq_done:
    s_mov_b64 exec, s[26:27]
    ds_write_b32 v3, v10
    s_waitcnt lgkmcnt(0)
    s_barrier
    LDS_SUM_STEP 128, v10
    LDS_SUM_STEP 64, v10
    LDS_SUM_STEP 32, v10
    LDS_SUM_STEP 16, v10
    LDS_SUM_STEP 8, v10
    LDS_SUM_STEP 4, v10
    LDS_SUM_STEP 2, v10
    LDS_SUM_STEP 1, v10
    v_mov_b32 v12, 0
    ds_read_b32 v11, v12
    s_waitcnt lgkmcnt(0)
    v_mul_f32 v11, s22, v11
    v_add_f32 v11, s21, v11
    v_rsq_f32 v11, v11                      // scale
    v_lshlrev_b32 v1, 2, v0
.Lrn_out:
    v_cmp_gt_u32 vcc, s20, v1
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Lrn_end
    v_lshlrev_b32 v13, 2, v1                // w byte offset
    v_add_u32 v2, vcc, s24, v13             // x / y byte offset
    buffer_load_dwordx4 v[4:7], v2, s[8:11], 0 offen
    buffer_load_dwordx4 v[16:19], v13, s[12:15], 0 offen
    s_waitcnt vmcnt(0)
    v_mul_f32 v4, v4, v11
    v_mul_f32 v5, v5, v11
    v_mul_f32 v6, v6, v11
    v_mul_f32 v7, v7, v11
    v_mul_f32 v4, v4, v16
    v_mul_f32 v5, v5, v17
    v_mul_f32 v6, v6, v18
    v_mul_f32 v7, v7, v19
    buffer_store_dwordx4 v[4:7], v2, s[16:19], 0 offen
    s_waitcnt expcnt(0)                     // store data read before reuse
    v_add_u32 v1, vcc, 0x400, v1
    s_branch .Lrn_out
.Lrn_end:
    s_waitcnt vmcnt(0)
    s_endpgm

// ----------------------------------------------------------------------------
// k_gemv_f32_4w: y0[b*M0 + r] = dot(W0[r], x[b]) for r < M0; for r == M0 (the
// optional extra group) y1[b] = dot(W1, x[b]).
// grid = (M0 + has_w1, batch, 1), block = 128
// +0 w0, +8 x, +0x10 y0, +0x18 u32 M0, +0x1c u32 K (multiple of 4),
// +0x20 u32 row_stride (bytes), +0x28 w1, +0x30 y1
// @k k_gemv_f32_4w vgpr=32 sgpr=48 lds=512 block=128
.p2align 8
k_gemv_f32_4w:
    s_load_dwordx2 s[8:9], s[0:1], 0x0
    s_load_dwordx2 s[12:13], s[0:1], 0x8
    s_load_dwordx2 s[16:17], s[0:1], 0x10
    s_load_dwordx4 s[20:23], s[0:1], 0x18   // M0, K, row_stride, -
    s_load_dwordx4 s[24:27], s[0:1], 0x28   // w1, y1
    s_waitcnt lgkmcnt(0)
    s_mov_b32 m0, -1
    s_cmp_lt_u32 s2, s20
    s_cbranch_scc1 .Lg_w0
    s_mov_b32 s8, s24                       // extra row: W1, y1[b]
    s_mov_b32 s9, s25
    s_mov_b32 s16, s26
    s_mov_b32 s17, s27
    s_mov_b32 s34, s3                       // y index = b
    s_branch .Lg_ptr
.Lg_w0:
    s_mul_i32 s28, s2, s22                  // r * row_stride
    s_add_u32 s8, s8, s28
    s_addc_u32 s9, s9, 0
    s_mul_i32 s34, s3, s20
    s_add_u32 s34, s34, s2                  // y index = b*M0 + r
.Lg_ptr:
    s_mul_i32 s28, s3, s21
    s_lshl_b32 s28, s28, 2                  // b*K*4
    s_add_u32 s12, s12, s28
    s_addc_u32 s13, s13, 0
    MKV s9, s10, s11
    MKV s13, s14, s15
    MKV s17, s18, s19
    v_lshlrev_b32 v3, 2, v0
    v_lshlrev_b32 v1, 2, v0                 // k = tid*4
    v_mov_b32 v10, 0
    s_mov_b64 s[26:27], exec
.Lg_loop:
    v_cmp_gt_u32 vcc, s21, v1
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Lg_done
    v_lshlrev_b32 v2, 2, v1
    buffer_load_dwordx4 v[4:7], v2, s[8:11], 0 offen
    buffer_load_dwordx4 v[12:15], v2, s[12:15], 0 offen
    s_waitcnt vmcnt(0)
    v_mac_f32 v10, v4, v12
    v_mac_f32 v10, v5, v13
    v_mac_f32 v10, v6, v14
    v_mac_f32 v10, v7, v15
    v_add_u32 v1, vcc, 0x200, v1            // += 128 threads * 4
    s_branch .Lg_loop
.Lg_done:
    s_mov_b64 exec, s[26:27]
    ds_write_b32 v3, v10
    s_waitcnt lgkmcnt(0)
    s_barrier
    LDS_SUM_STEP 64, v10
    LDS_SUM_STEP 32, v10
    LDS_SUM_STEP 16, v10
    LDS_SUM_STEP 8, v10
    LDS_SUM_STEP 4, v10
    LDS_SUM_STEP 2, v10
    LDS_SUM_STEP 1, v10
    v_cmp_eq_u32 vcc, 0, v0
    s_and_saveexec_b64 s[28:29], vcc
    s_cbranch_execz .Lg_end
    s_lshl_b32 s34, s34, 2
    v_mov_b32 v2, s34
    buffer_store_dword v10, v2, s[16:19], 0 offen
    s_waitcnt vmcnt(0)
.Lg_end:
    s_endpgm

// ----------------------------------------------------------------------------
// k_argmax_fast_p1: per-group best (value, lowest index) over a strided scan
// grid = (128, 1, 1), block = 256; global stride 128 * 256 = 32768
// +0 logits, +8 scratch (128 x {f32 val, u32 id}), +0x10 u32 vocab
// @k k_argmax_fast_p1 vgpr=32 sgpr=48 lds=2048 block=256
.p2align 8
k_argmax_fast_p1:
    s_load_dwordx2 s[8:9], s[0:1], 0x0
    s_load_dwordx2 s[12:13], s[0:1], 0x8
    s_load_dword s16, s[0:1], 0x10
    s_waitcnt lgkmcnt(0)
    MKV s9, s10, s11
    MKV s13, s14, s15
    s_mov_b32 m0, -1
    v_lshlrev_b32 v3, 2, v0
    s_lshl_b32 s17, s2, 8
    v_add_u32 v1, vcc, s17, v0              // idx
    v_mov_b32 v10, 0xff800000               // -inf
    v_mov_b32 v11, 0x7fffffff
    s_mov_b64 s[26:27], exec
.Lam1_loop:
    v_cmp_gt_u32 vcc, s16, v1
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Lam1_done
    v_lshlrev_b32 v2, 2, v1
    buffer_load_dword v4, v2, s[8:11], 0 offen
    s_waitcnt vmcnt(0)
    v_cmp_gt_f32 vcc, v4, v10               // ascending scan: strict > keeps lowest id
    v_cndmask_b32 v10, v10, v4, vcc
    v_cndmask_b32 v11, v11, v1, vcc
    v_add_u32 v1, vcc, 0x8000, v1
    s_branch .Lam1_loop
.Lam1_done:
    s_mov_b64 exec, s[26:27]
    ds_write_b32 v3, v10
    ds_write_b32 v3, v11 offset:1024
    s_waitcnt lgkmcnt(0)
    s_barrier
    LDS_ARGMAX_STEP 128, 1024
    LDS_ARGMAX_STEP 64, 1024
    LDS_ARGMAX_STEP 32, 1024
    LDS_ARGMAX_STEP 16, 1024
    LDS_ARGMAX_STEP 8, 1024
    LDS_ARGMAX_STEP 4, 1024
    LDS_ARGMAX_STEP 2, 1024
    LDS_ARGMAX_STEP 1, 1024
    v_cmp_eq_u32 vcc, 0, v0
    s_and_saveexec_b64 s[28:29], vcc
    s_cbranch_execz .Lam1_end
    s_lshl_b32 s17, s2, 3
    v_mov_b32 v2, s17
    buffer_store_dwordx2 v[10:11], v2, s[12:15], 0 offen
    s_waitcnt vmcnt(0)
.Lam1_end:
    s_endpgm

// ----------------------------------------------------------------------------
// k_argmax_fast_p2: reduce the p1 winners and store the token id
// grid = (1, 1, 1), block = 128
// +0 scratch, +8 out_id (u32), +0x10 u32 count (<= 128)
// @k k_argmax_fast_p2 vgpr=32 sgpr=48 lds=1024 block=128
.p2align 8
k_argmax_fast_p2:
    s_load_dwordx2 s[8:9], s[0:1], 0x0
    s_load_dwordx2 s[12:13], s[0:1], 0x8
    s_load_dword s16, s[0:1], 0x10
    s_waitcnt lgkmcnt(0)
    MKV s9, s10, s11
    MKV s13, s14, s15
    s_mov_b32 m0, -1
    v_lshlrev_b32 v3, 2, v0
    v_mov_b32 v10, 0xff800000
    v_mov_b32 v11, 0x7fffffff
    v_cmp_gt_u32 vcc, s16, v0
    s_and_saveexec_b64 s[26:27], vcc
    v_lshlrev_b32 v2, 3, v0
    buffer_load_dwordx2 v[10:11], v2, s[8:11], 0 offen
    s_waitcnt vmcnt(0)
    s_mov_b64 exec, s[26:27]
    ds_write_b32 v3, v10
    ds_write_b32 v3, v11 offset:512
    s_waitcnt lgkmcnt(0)
    s_barrier
    LDS_ARGMAX_STEP 64, 512
    LDS_ARGMAX_STEP 32, 512
    LDS_ARGMAX_STEP 16, 512
    LDS_ARGMAX_STEP 8, 512
    LDS_ARGMAX_STEP 4, 512
    LDS_ARGMAX_STEP 2, 512
    LDS_ARGMAX_STEP 1, 512
    v_cmp_eq_u32 vcc, 0, v0
    s_and_saveexec_b64 s[28:29], vcc
    s_cbranch_execz .Lam2_end
    v_mov_b32 v2, 0
    buffer_store_dword v11, v2, s[12:15], 0 offen
    s_waitcnt vmcnt(0)
.Lam2_end:
    s_endpgm
