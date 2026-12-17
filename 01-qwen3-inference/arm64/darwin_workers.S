/* Native Apple Silicon only. libSystem's dispatch_apply_f is synchronous:
 * the projection frame remains live until every row range completes. */
    .include "constants.inc"
    .bss
    .balign 8
partitions: .space 8

    .text
    .globl start_workers, darwin_project

/* x0 = validated partition count (0 for default). Returns 0. Clobbers x9. */
start_workers:
    adrp    x9, partitions@PAGE
    str     x0, [x9, partitions@PAGEOFF]
    mov     x0, xzr
    ret

/* Same arguments and clobbers as matmul_q8_0_range.
 * Partition complete rows. Keep small projections serial. */
darwin_project:
    adrp    x7, partitions@PAGE
    ldr     x7, [x7, partitions@PAGEOFF]
    cmp     x7, #1
    b.ls    Lserial
    cmp     x5, x4
    b.ls    Lserial
    sub     x8, x5, x4
    udiv    x8, x8, x7
    cmp     x8, #32
    b.lo    Lserial
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x0, x1, [sp, #16]
    stp     x2, x3, [sp, #32]
    stp     x4, x5, [sp, #48]
    stp     x6, x7, [sp, #64]
    str     x8, [sp, #80]
    mov     x0, x7
    mov     x1, xzr                     /* DISPATCH_APPLY_AUTO */
    add     x2, sp, #16
    adr     x3, Lrows
    bl      _dispatch_apply_f
    ldp     x29, x30, [sp], #96
    ret

/* libdispatch callback: x0 = immutable argument block, x1 = index.
 * Return void. The last partition takes the remainder. */
Lrows:
    ldp     x4, x5, [x0, #32]
    ldp     x6, x7, [x0, #48]
    ldr     x8, [x0, #64]
    madd    x4, x1, x8, x4
    add     x9, x4, x8
    add     x10, x1, #1
    cmp     x10, x7
    csel    x5, x9, x5, lo
    ldp     x2, x3, [x0, #16]
    ldp     x0, x1, [x0]
Lserial:
    b       matmul_q8_0_range
