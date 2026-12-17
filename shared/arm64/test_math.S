/* Freestanding Linux driver for the binary protocol in scripts/test_math.py. */
    .equ SYS_read, 63
    .equ SYS_write, 64
    .equ SYS_exit, 93

    .section .bss
    .balign 16
input:
exp_in:     .skip 256
angles:     .skip 256
rms_x:      .skip 512
rms_w:      .skip 512
gate:       .skip 256
up:         .skip 256
x:          .skip 640
weights:    .skip 1440
weights16:  .skip 1360
    .equ input_size, . - input
packed:     .skip 180
    .balign 16
output:
exp_out:    .skip 256
sin_out:    .skip 256
cos_out:    .skip 256
freqs:      .skip 512
rms_out:    .skip 512
silu_out:   .skip 256
mm_out:     .skip 32
mm16_out:   .skip 32
    .equ output_size, . - output

    .text
    .globl _start

/* AAPCS64 preserves x19-x29 and the low 64 bits of v8-v15. Check after each call
 * so a later kernel cannot mask an earlier clobber. */
    .macro checked_call target
    str     x20, [sp, #-16]!            /* save the driver's loop index */
    movz    x20, #0x5a5a, lsl #48
    movk    x20, #20
    bl      \target
    bl      check_preserved
    ldr     x20, [sp], #16
    .endm

_start:
    adr     x1, input
    mov     x2, #input_size
    mov     x8, #SYS_read
    bl      transfer

    /* Distinct values catch register swaps as well as 32-bit restores. */
    movz    x9, #0x5a5a, lsl #48
    .irp reg,8,9,10,11,12,13,14,15
    movk    x9, #\reg
    fmov    d\reg, x9
    .endr
    .irp reg,19,21,22,23,24,25,26,27,28,29
    movk    x9, #\reg
    mov     x\reg, x9
    .endr
    mov     x20, #0
.Lexp:
    adr     x0, exp_in
    ldr     q0, [x0, x20]
    checked_call fast_expf
    adr     x0, exp_out
    str     q0, [x0, x20]
    add     x20, x20, #16
    cmp     x20, #256
    b.lo    .Lexp

    mov     x20, #0
.Lsc:
    adr     x0, angles
    ldr     s0, [x0, x20]
    checked_call fast_sincosf
    adr     x0, sin_out
    str     s0, [x0, x20]
    adr     x0, cos_out
    str     s1, [x0, x20]
    add     x20, x20, #4
    cmp     x20, #256
    b.lo    .Lsc

    adr     x0, freqs
    mov     x1, #128
    ldr     s0, theta
    checked_call init_rope_freqs

    /* Five ones, eps=0, weights=1. A sixth (large) value must neither
     * enter the reduction nor be overwritten by the in-place tail. */
    adr     x0, ones
    mov     x1, x0
    mov     x2, x0
    mov     x3, #5
    fmov    s0, wzr
    checked_call rmsnorm
    adr     x0, ones
    ldr     s0, [x0, #16]
    fmov    s1, #1.0
    fcmp    s0, s1
    b.ne    .Lfail
    ldr     s0, [x0, #20]
    fmov    s1, #16.0
    fcmp    s0, s1
    b.ne    .Lfail

    adr     x0, rms_out
    adr     x1, rms_x
    adr     x2, rms_w
    mov     x3, #128
    ldr     s0, eps
    checked_call rmsnorm

    /* Split at an odd length to exercise both vector and scalar paths. */
    adr     x0, gate
    adr     x1, up
    mov     x2, #61
    checked_call silu_mul
    adr     x0, gate+244
    adr     x1, up+244
    mov     x2, #3
    checked_call silu_mul
    adr     x0, gate
    adr     x1, silu_out
    mov     x2, #16
.Lcopy:
    ldr     q0, [x0], #16
    str     q0, [x1], #16
    subs    x2, x2, #1
    b.ne    .Lcopy

    adr     x0, x
    mov     x1, #160
    adr     x2, packed
    checked_call quantize_x_q8_0

    /* Two workers' disjoint ranges, including a nonzero start row. */
    .macro rows w, out, first, end, half
    adr     x0, \w
    adr     x1, packed
    adr     x2, \out
    mov     x3, #160
    mov     x4, #\first
    mov     x5, #\end
    mov     x6, #\half
    checked_call matmul_q8_0_range
    .endm
    /* An empty worker range must not write even one row. */
    adr     x9, mm_out
    mov     w10, #0xabc
    str     w10, [x9, #12]
    rows weights, mm_out, 3, 3, 0
    rows weights, mm_out, 0, 3, 0
    adr     x9, mm_out
    ldr     w10, [x9, #12]
    cmp     w10, #0xabc
    b.ne    .Lfail
    rows weights, mm_out, 3, 8, 0
    rows weights16, mm16_out, 0, 5, 1
    rows weights16, mm16_out, 5, 8, 1

    adr     x1, output
    mov     x2, #output_size
    mov     x8, #SYS_write
    bl      transfer
    mov     x0, #0
    b       .Lexit

check_preserved:
    movz    x9, #0x5a5a, lsl #48
    .irp reg,8,9,10,11,12,13,14,15
    movk    x9, #\reg
    fmov    x10, d\reg
    cmp     x10, x9
    b.ne    .Lfail
    .endr
    .irp reg,19,20,21,22,23,24,25,26,27,28,29
    movk    x9, #\reg
    cmp     x\reg, x9
    b.ne    .Lfail
    .endr
    ret

/* Complete a read or write, retrying EINTR and rejecting premature EOF. */
transfer:
    sub     x0, x8, #SYS_read          /* stdin = 0, stdout = 1 */
    svc     #0
    cmn     x0, #4
    b.eq    transfer
    cmp     x0, #0
    b.le    .Lfail
    add     x1, x1, x0
    subs    x2, x2, x0
    b.ne    transfer
    ret
.Lfail:
    mov     x0, #1
.Lexit:
    mov     x8, #SYS_exit
    svc     #0

    .data
    .balign 16
ones: .float 1, 1, 1, 1, 1, 16

    .section .rodata
    .balign 4
theta: .float 1000000.0
eps:   .float 1.0e-6
