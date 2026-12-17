/* Four-position Q8_0 prefill. Reuse the scalar-token kernels:
 * a small tile of weight rows stays hot across adjacent prompt positions.
 */
    .include "constants.inc"
    .text
    .global init_lanes, project_tile

/* x0 = relocated context array. Copy shared pointers and advance private
 * scratch only. Returns no value, clobbers x0-x6 and NZCV. */
init_lanes:
    mov     x1, #PREFILL_WIDTH - 1
    ldr     x2, [x0, #CTX_LANE_STRIDE]
.Lcopy:
    add     x3, x0, #CTX_SIZE
    mov     x4, xzr
.Lword:
    ldr     x5, [x0, x4]
    str     x5, [x3, x4]
    add     x4, x4, #8
    cmp     x4, #CTX_SIZE
    b.lo    .Lword
    .irp slot,X,XB,Q,K,V,ATT_OUT,GATE,UP,XQ,COS,SIN
    ldr     x6, [x0, #CTX_BUF_\slot]
    add     x6, x6, x2
    str     x6, [x3, #CTX_BUF_\slot]
    .endr
    mov     x0, x3
    subs    x1, x1, #1
    b.ne    .Lcopy
    ret

/* x0=W, x1=input and x2=output in lane zero, x3=rows, x4=K,
 * x5=end of active contexts. Writes each active output. AAPCS64
 * caller-saved clobbers. Never split the reduction of one row.
 */
project_tile:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    .ifdef DARWIN
    adrp    x19, g_ctx@PAGE
    add     x19, x19, g_ctx@PAGEOFF
    .else
    adrp    x19, g_ctx
    add     x19, x19, :lo12:g_ctx
    .endif
    mov     x20, x0
    mov     x21, x1
    mov     x22, x2
    mov     x23, x3
    mov     x24, x4
    mov     x25, x5
    ldr     x26, [x19, #CTX_LANE_STRIDE]
    mov     x27, x19
.Lpack:
    mov     x0, x21
    mov     x1, x24
    ldr     x2, [x27, #CTX_BUF_XQ]
    bl      quantize_x_q8_0
    add     x21, x21, x26
    add     x27, x27, #CTX_SIZE
    cmp     x27, x25
    b.lo    .Lpack

    /* Target about 32 KiB of weights, or the full range for decode.
     * model_check bounds K at MODEL_MAX_K (16384), so the quotient
     * is at least two and .Lrows always advances. */
    mov     x28, #32768
    udiv    x28, x28, x24
    add     x8, x19, #CTX_SIZE
    cmp     x8, x25
    csel    x28, x23, x28, eq
    mov     x29, xzr
.Lrows:
    mov     x27, x19
    mov     x21, x22
.Llane:
    mov     x0, x20
    ldr     x1, [x27, #CTX_BUF_XQ]
    mov     x2, x21
    mov     x3, x24
    mov     x4, x29
    add     x5, x29, x28
    cmp     x5, x23
    csel    x5, x5, x23, lo
    ldr     w6, [x19, #CTX_FP16_SCALES]
    .ifdef DARWIN_THREADS
    bl      darwin_project
    .else
    bl      matmul_q8_0_range
    .endif
    add     x21, x21, x26
    add     x27, x27, #CTX_SIZE
    cmp     x27, x25
    b.lo    .Llane
    add     x29, x29, x28
    cmp     x29, x23
    b.lo    .Lrows
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret
