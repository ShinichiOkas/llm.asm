/* Linux AArch64. One producer, one mailbox per persistent worker.
 * State 0 = idle, 1 = running, 2 = idle and possibly in FUTEX_WAIT.
 * Only the producer transitions to 1. Only the worker transitions away.
 * Each release publishes arguments or completed rows to the next acquire.
 */
    .include "constants.inc"
    .equ SYS_clone, 220
    .equ SYS_mprotect, 226
    .equ SYS_futex, 98
    .equ SYS_sched_yield, 124
    .equ FUTEX_WAIT_PRIVATE, 128
    .equ FUTEX_WAKE_PRIVATE, 129
    .equ SLOT, 128
    .equ STACK, 16384
    .equ GUARD, 65536

    .bss
    .balign 128
count:  .skip 128
slots:  .skip SLOT * (MAX_THREADS - 1)

    .text
    .global start_workers, __wrap_matmul_q8_0_range

/* x0 = total threads, 0 for default. Returns 0 or a negative syscall error.
 * Clobbers x0-x12. Failure is fatal to the request, including partial startup.
 * The CLI uses exit_group on every exit, including the test logits wrapper.
 */
start_workers:
    cmp     x0, #1
    b.ls    .Lsingle
    sub     x9, x0, #1
    adr     x10, slots
    mov     x12, x9
.Lspawn:
    /* Map a private stack per worker. GUARD is aligned for 4, 16 and
     * 64 KiB Linux pages. Only the top STACK bytes below the initial SP
     * are writable. All mappings live until exit_group, even on error. */
    mov     x0, xzr
    mov     x1, #GUARD
    add     x1, x1, #STACK
    mov     x2, xzr                     /* PROT_NONE */
    mov     x3, #MAP_PRIV_ANON
    mov     x4, #-1
    mov     x5, xzr
    mov     x8, #SYS_mmap
    svc     #0
    tbnz    x0, #63, .Lreturn
    add     x0, x0, #GUARD
    add     x11, x0, #STACK
    mov     x1, #STACK
    mov     x2, #PROT_RW
    mov     x8, #SYS_mprotect
    svc     #0
    tbnz    x0, #63, .Lreturn
    mov     x0, #0xf00
    movk    x0, #5, lsl #16                /* VM | FS | FILES | SIGHAND | THREAD | SYSVSEM */
    mov     x1, x11
    mov     x2, xzr
    mov     x3, xzr
    mov     x4, xzr
    mov     x8, #SYS_clone
    svc     #0
    cbz     x0, .Lworker
    tbnz    x0, #63, .Lreturn
    add     x10, x10, #SLOT
    subs    x12, x12, #1
    b.ne    .Lspawn
    adr     x10, count
    str     x9, [x10]
.Lsingle:
    mov     x0, xzr
.Lreturn:
    ret

.Lworker:
    mov     x19, x10
.Lidle:
    mov     w9, #4096
.Lspin:
    ldar    w10, [x19]
    cmp     w10, #1
    b.eq    .Ljob
    subs    w9, w9, #1
    b.ne    .Lspin
    /* Arm sleep only if the producer has not published a job. */
.Larm:
    ldaxr   w10, [x19]
    cmp     w10, #1
    b.eq    .Lbusy
    mov     w10, #2
    stlxr   w11, w10, [x19]
    cbnz    w11, .Larm
    mov     x0, x19
    mov     x1, #FUTEX_WAIT_PRIVATE
    mov     x2, #2
    mov     x3, xzr
    mov     x8, #SYS_futex
    svc     #0
    b       .Lidle                      /* also recheck after EAGAIN/EINTR */
.Lbusy:
    clrex
.Ljob:
    ldp     x0, x1, [x19, #8]
    ldp     x2, x3, [x19, #24]
    ldp     x4, x5, [x19, #40]
    ldr     x6, [x19, #56]
    bl      __real_matmul_q8_0_range
    stlr    wzr, [x19]
    b       .Lidle

/* Same x0-x6 inputs and output rows as matmul_q8_0_range. AAPCS64
 * caller-saved clobbers. Split [first,end) into contiguous row ranges.
 * The caller takes the remainder and joins before reusing the packed input.
 */
__wrap_matmul_q8_0_range:
    adr     x7, count
    ldr     x7, [x7]
    cbz     x7, __real_matmul_q8_0_range
    cmp     x5, x4
    b.ls    __real_matmul_q8_0_range
    sub     x9, x5, x4
    add     x10, x7, #1
    udiv    x9, x9, x10
    cmp     x9, #32                     /* avoid tiny partitions */
    b.lo    __real_matmul_q8_0_range
    stp     x19, x30, [sp, #-48]!
    stp     x0, x1, [sp, #16]
    stp     x2, x3, [sp, #32]
    adr     x19, slots
.Lpublish:
    add     x10, x4, x9
    stp     x0, x1, [x19, #8]
    stp     x2, x3, [x19, #24]
    stp     x4, x10, [x19, #40]
    str     x6, [x19, #56]
    mov     x4, x10
    mov     w10, #1
.Lexchange:
    ldaxr   w11, [x19]
    stlxr   w12, w10, [x19]
    cbnz    w12, .Lexchange
    cmp     w11, #2
    b.ne    .Lnext
    mov     x0, x19
    mov     x1, #FUTEX_WAKE_PRIVATE
    mov     x2, #1
    mov     x8, #SYS_futex
    svc     #0
    ldp     x0, x1, [sp, #16]
    ldp     x2, x3, [sp, #32]
.Lnext:
    add     x19, x19, #SLOT
    subs    x7, x7, #1
    b.ne    .Lpublish
    bl      __real_matmul_q8_0_range
    adr     x9, slots
.Ljoin:
    sub     x19, x19, #SLOT
    mov     w10, #4096
.Lpoll:
    ldar    w11, [x19]
    cmp     w11, #1
    b.ne    .Lcomplete
    subs    w10, w10, #1
    b.ne    .Lpoll
    mov     x8, #SYS_sched_yield
    svc     #0
    mov     w10, #4096
    b       .Lpoll
.Lcomplete:
    cmp     x19, x9
    b.ne    .Ljoin
    ldp     x19, x30, [sp], #48
    ret
