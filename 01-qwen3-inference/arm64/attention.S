/* ARMv8-A. Head and vector dimensions are multiples of 32.
 * Softmax accepts any positive length. fast_expf preserves x2-x4.
 */
    .text
    .globl compute_rope_cs, rope_apply, softmax, vec_add, argmax_f32
    .globl dot_f32, saxpy_f32

/* Build the half-head sin and cos tables for one position. */
compute_rope_cs:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x29, [sp, #32]
    str     x30, [sp, #48]
    str     d10, [sp, #56]
    mov     x19, x0                         /* cos_out */
    mov     x20, x1                         /* sin_out */
    mov     x21, x2                         /* inv_freq */
    mov     x22, x3                         /* half_dim */
    scvtf   d0, x4
    fmov    d10, d0                         /* (double)pos — callee-saved d8..d15 survive */
    mov     x23, xzr
.Lcr_lp:
    cmp     x23, x22
    b.hs    .Lcr_done
    fmov    d0, d10
    ldr     d1, [x21, x23, lsl #3]
    fmul    d0, d0, d1
    bl      fast_sincos_f64                 /* d0=sin, d1=cos */
    fcvt    s0, d0
    fcvt    s1, d1
    str     s0, [x20, x23, lsl #2]          /* sin_out[i] */
    str     s1, [x19, x23, lsl #2]          /* cos_out[i] */
    add     x23, x23, #1
    b       .Lcr_lp
.Lcr_done:
    ldr     d10, [sp, #56]
    ldr     x30, [sp, #48]
    ldp     x23, x29, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

/* ===================================================================
 * void rope_apply(vec x0, cos_b x1, sin_b x2, n_heads x3, head_dim x4)
 * =================================================================== */
rope_apply:
    lsr     x9, x4, #1
    lsl     x9, x9, #2                      /* half bytes */
    add     x10, x9, x9                     /* head bytes */

.Lra_head:
    cbz     x3, .Lra_done
    add     x11, x0, x9                     /* x2 half */
    mov     x16, xzr
.Lra_dim:
    cmp     x16, x9
    b.hs    .Lra_next
    ldr     q0, [x0, x16]                   /* orig lo */
    ldr     q1, [x11, x16]                  /* orig hi */
    ldr     q2, [x1, x16]
    ldr     q3, [x2, x16]
    fmul    v4.4s, v0.4s, v2.4s
    fmls    v4.4s, v1.4s, v3.4s
    fmul    v5.4s, v1.4s, v2.4s
    fmla    v5.4s, v0.4s, v3.4s
    str     q4, [x0, x16]
    str     q5, [x11, x16]
    add     x16, x16, #16
    b       .Lra_dim
.Lra_next:
    add     x0, x0, x10
    sub     x3, x3, #1
    b       .Lra_head
.Lra_done:
    ret

softmax:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x29, x30, [sp, #32]
    stp     q8, q9, [sp, #48]               /* max bcast / accum (full 128b) */
    str     q10, [sp, #80]
    mov     x19, x0                         /* x */
    mov     x20, x1                         /* n */
    /* pass 1: max (scalar) */
    ldr     s8, [x19]
    mov     x2, #1
.Lsm_max:
    cmp     x2, x20
    b.hs    .Lsm_max_done
    ldr     s9, [x19, x2, lsl #2]
    fmax    s8, s8, s9
    add     x2, x2, #1
    b       .Lsm_max
.Lsm_max_done:
    dup     v8.4s, v8.s[0]                  /* broadcast max */
    /* Two halves of the x86 eight-lane sum, followed by scalar tail. */
    movi    v9.2d, #0
    movi    v10.2d, #0
    mov     x2, xzr
.Lsm_exp8:
    add     x3, x2, #8
    cmp     x3, x20
    b.gt    .Lsm_tail
    add     x4, x19, x2, lsl #2
    .irp acc,9,10
    ldr     q0, [x4]
    fsub    v0.4s, v0.4s, v8.4s
    bl      fast_expf
    str     q0, [x4], #16
    fadd    v\acc\().4s, v\acc\().4s, v0.4s
    .endr
    mov     x2, x3
    b       .Lsm_exp8
.Lsm_tail:
    fadd    v9.4s, v9.4s, v10.4s
    faddp   v9.4s, v9.4s, v9.4s
    mov     s10, v9.s[1]
    fadd    s9, s9, s10
.Lsm_1:
    cmp     x2, x20
    b.hs    .Lsm_norm
    ldr     s0, [x19, x2, lsl #2]
    fsub    s0, s0, s8                      /* s8 low lane = max (broadcast view) */
    dup     v0.4s, v0.s[0]
    bl      fast_expf
    str     s0, [x19, x2, lsl #2]
    fadd    s9, s9, s0
    add     x2, x2, #1
    b       .Lsm_1
.Lsm_norm:
    fmov    s0, #1.0
    fdiv    s9, s0, s9                      /* inv_sum */
    dup     v9.4s, v9.s[0]
    mov     x2, xzr
.Lsm_n4:
    add     x3, x2, #4
    cmp     x3, x20
    b.gt    .Lsm_n1
    orr     x4, xzr, x2, lsl #2
    ldr     q0, [x19, x4]
    fmul    v0.4s, v0.4s, v9.4s
    str     q0, [x19, x4]
    mov     x2, x3
    b       .Lsm_n4
.Lsm_n1:
    cmp     x2, x20
    b.hs    .Lsm_done
    ldr     s0, [x19, x2, lsl #2]
    fmul    s0, s0, s9
    str     s0, [x19, x2, lsl #2]
    add     x2, x2, #1
    b       .Lsm_n1
.Lsm_done:
    ldr     q10, [sp, #80]
    ldp     q8, q9, [sp, #48]
    ldp     x29, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

vec_add:
    lsl     x2, x2, #2
    add     x4, x0, x2
.Lva_lp:
    cmp     x0, x4
    b.hs    .Lva_done
    ldr     q0, [x0], #16
    ldr     q1, [x1], #16
    fadd    v0.4s, v0.4s, v1.4s
    str     q0, [x0, #-16]
    b       .Lva_lp
.Lva_done:
    ret

/* ===================================================================
 * uint64 argmax_f32(const float *x x0, uint64 n x1)
 * =================================================================== */
argmax_f32:
    mov     x2, xzr
    ldr     s1, [x0]
    mov     x3, #1
.Lam_lp:
    cmp     x3, x1
    b.hs    .Lam_done
    ldr     s0, [x0, x3, lsl #2]
    fcmp    s0, s1
    b.le    .Lam_next                       /* Skip less, equal or unordered (NaN). */
    fmov    s1, s0
    mov     x2, x3
.Lam_next:
    add     x3, x3, #1
    b       .Lam_lp
.Lam_done:
    mov     x0, x2
    ret
dot_f32:
    lsl     x2, x2, #2
    add     x4, x0, x2                      /* end pointer */
    /* Match the four 8-wide accumulators of dot_f32_avx2. The loader
     * requires a multiple of 32 elements per head. */
    .irp reg,16,17,18,19,20,21,22,23
    movi    v\reg\().4s, #0
    .endr
.Ldt_lp:
    cmp     x0, x4
    b.hs    .Ldt_red
    .irp reg,16,17,18,19,20,21,22,23
    ldr     q2, [x0], #16
    ldr     q3, [x1], #16
    fmla    v\reg\().4s, v2.4s, v3.4s
    .endr
    b       .Ldt_lp
.Ldt_red:
    fadd    v16.4s, v16.4s, v18.4s
    fadd    v17.4s, v17.4s, v19.4s
    fadd    v20.4s, v20.4s, v22.4s
    fadd    v21.4s, v21.4s, v23.4s
    fadd    v16.4s, v16.4s, v20.4s
    fadd    v17.4s, v17.4s, v21.4s
    fadd    v0.4s, v16.4s, v17.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    ret

/* void saxpy_f32(dst x0, src x1, n x2, alpha s0) */
saxpy_f32:
    lsl     x2, x2, #2
    dup     v0.4s, v0.s[0]
    add     x4, x0, x2
.Lsx_lp:
    cmp     x0, x4
    b.hs    .Lsx_done
    ld1     {v1.4s, v2.4s}, [x0], #32
    ld1     {v3.4s, v4.4s}, [x1], #32
    fmla    v1.4s, v0.4s, v3.4s
    fmla    v2.4s, v0.4s, v4.4s
    stp     q1, q2, [x0, #-32]
    b       .Lsx_lp
.Lsx_done:
    ret
