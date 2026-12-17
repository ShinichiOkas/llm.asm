/* Q8_0 x Q8_0, ARMv8-A. K is a multiple of 32. Each row contains K
 * signed bytes followed by K/32 scales. Activations always use FP32.
 * The caller owns the quantized row and can share it across row ranges.
 */
    .text
    .globl quantize_x_q8_0, matmul_q8_0_range

/* quantize_x_q8_0(x, K, dst) writes K + K/8 bytes. */
quantize_x_q8_0:
    add     x3, x2, x1
    lsr     x1, x1, #5
    cbz     x1, .Lq_done
    mov     w4, #127
    scvtf   s6, w4
    fmov    s7, #1.0
    fdiv    s7, s7, s6
.Lq_block:
    mov     x4, x0
    mov     x5, #8
    movi    v0.4s, #0
.Lq_max:
    ldr     q1, [x4], #16
    fabs    v1.4s, v1.4s
    fmax    v0.4s, v0.4s, v1.4s
    subs    x5, x5, #1
    b.ne    .Lq_max
    fmaxv   s0, v0.4s
    fmul    s1, s0, s7
    str     s1, [x3], #4
    fcmp    s0, #0.0
    b.eq    .Lq_zero
    /* 127 / amax can overflow even for normal FP32 inputs. For tiny
     * blocks divide by amax first, then multiply by 127. */
    fmov    w6, s0
    mov     w7, #(6 << 23)              /* 2^-121 */
    cmp     w6, w7
    b.lo    .Lq_tiny
    fdiv    s1, s6, s0
    dup     v1.4s, v1.s[0]
    mov     w6, #0
    b       .Lq_start
.Lq_tiny:
    dup     v0.4s, v0.s[0]
    dup     v1.4s, v6.s[0]
.Lq_start:
    mov     x5, #4
.Lq_pack:
    ldp     q2, q3, [x0], #32
    cbz     w6, .Lq_scale
    fdiv    v2.4s, v2.4s, v0.4s
    fdiv    v3.4s, v3.4s, v0.4s
.Lq_scale:
    fmul    v2.4s, v2.4s, v1.4s
    fmul    v3.4s, v3.4s, v1.4s
    fcvtns  v2.4s, v2.4s
    fcvtns  v3.4s, v3.4s
    sqxtn   v4.4h, v2.4s
    sqxtn2  v4.8h, v3.4s
    sqxtn   v4.8b, v4.8h
    str     d4, [x2], #8
    subs    x5, x5, #1
    b.ne    .Lq_pack
    b       .Lq_next
.Lq_zero:
    movi    v0.4s, #0
    stp     q0, q0, [x2], #32
    add     x0, x0, #128
.Lq_next:
    subs    x1, x1, #1
    b.ne    .Lq_block
.Lq_done:
    ret

/* matmul_q8_0_range(W, quantized_x, out, K, first, end, fp16_scales)
 * Arguments in x0-x6. Clobbers x0, x2, x5, x7-x13, v0-v7, v16-v18, NZCV.
 * Writes out[first:end]. Weight scales are FP32 (v1) or FP16 (v2).
 * FCVT between half and single is part of the ARMv8-A base FP ISA.
 */
matmul_q8_0_range:
    cmp     x4, x5
    b.hs    .Lmm_done
    lsr     x7, x3, #5
    mov     x8, #2
    mov     x9, #4
    cmp     x6, #0
    csel    x8, x8, x9, ne
    madd    x8, x7, x8, x3             /* row stride */
    madd    x0, x4, x8, x0
    add     x2, x2, x4, lsl #2
    sub     x5, x5, x4
.Lmm_row:
    mov     x9, x0
    mov     x10, x1
    add     x11, x0, x3
    add     x12, x1, x3
    /* Match ROWDOT_A5 in shared/matmul.asm. Accumulate four blocks
     * in parallel and add the separate tail after the pairwise sum. */
    .ifdef DOTPROD
    /* Each lane accumulates eight signed products in 32 bits. */
    .macro q8_sdot acc
    ldp     q0, q1, [x9], #32
    ldp     q2, q3, [x10], #32
    movi    \acc, #0
    sdot    \acc, v0.16b, v2.16b
    sdot    \acc, v1.16b, v3.16b
    .endm
    .else
    .macro q8_dot
    ldp     q0, q1, [x9], #32
    ldp     q2, q3, [x10], #32
    /* Widen each product before adding. Two (-128)*(-128) products
     * already exceed a signed halfword. */
    smull   v4.8h, v0.8b, v2.8b
    smull2  v5.8h, v0.16b, v2.16b
    smull   v6.8h, v1.8b, v3.8b
    smull2  v7.8h, v1.16b, v3.16b
    saddlp  v4.4s, v4.8h
    saddlp  v5.4s, v5.8h
    sadalp  v4.4s, v6.8h
    sadalp  v5.4s, v7.8h
    add     v4.4s, v4.4s, v5.4s
    addv    s4, v4.4s
    .endm
    .endif
    lsr     x13, x7, #2
    movi    v16.4s, #0
    fmov    s17, wzr
    cbz     x13, .Lmm_tail
.Lmm_group:
    .ifdef DOTPROD
    /* Reduce four independent blocks to [dot0, dot1, dot2, dot3]
     * before applying the same scales and FP32 FMA as the base ISA. */
    .irp acc,v4.4s,v5.4s,v6.4s,v7.4s
    q8_sdot \acc
    .endr
    addp    v4.4s, v4.4s, v5.4s
    addp    v6.4s, v6.4s, v7.4s
    addp    v18.4s, v4.4s, v6.4s
    .else
    .irp lane,0,1,2,3
    q8_dot
    mov     v18.s[\lane], v4.s[0]
    .endr
    .endif
    cbnz    x6, .Lmm_group_half
    ldr     q1, [x11], #16
    b       .Lmm_group_scale
.Lmm_group_half:
    ldr     d1, [x11], #8
    fcvtl   v1.4s, v1.4h
.Lmm_group_scale:
    ldr     q2, [x12], #16
    scvtf   v18.4s, v18.4s
    fmul    v1.4s, v1.4s, v2.4s
    fmla    v16.4s, v18.4s, v1.4s
    subs    x13, x13, #1
    b.ne    .Lmm_group
.Lmm_tail:
    and     x13, x7, #3
    cbz     x13, .Lmm_store
.Lmm_block:
    .ifdef DOTPROD
    q8_sdot v4.4s
    addv    s4, v4.4s
    .else
    q8_dot
    .endif
    scvtf   s4, s4
    cbnz    x6, .Lmm_half
    ldr     s1, [x11], #4
    b       .Lmm_scale
.Lmm_half:
    ldr     h1, [x11], #2
    fcvt    s1, h1
.Lmm_scale:
    ldr     s2, [x12], #4
    fmul    s1, s1, s2
    fmadd   s17, s4, s1, s17
    subs    x13, x13, #1
    b.ne    .Lmm_block
.Lmm_store:
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s16, v16.2s
    fadd    s16, s16, s17
    str     s16, [x2], #4
    add     x0, x0, x8
    subs    x5, x5, #1
    b.ne    .Lmm_row
.Lmm_done:
    ret
