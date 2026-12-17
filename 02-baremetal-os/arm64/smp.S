/* One producer and one worker. Only the primary calls the linked wrapper.
 * State is 2 during startup, 1 while a job is owned by CPU1, 0 when idle.
 * Publish arguments and result rows before waking the other CPU. */
    .macro publish state
    stlr    \state, [x19]
    dsb     ishst
    sev
    .endm

    .macro wait_idle
    sevl
1:  wfe
    ldar    w9, [x19]
    cbnz    w9, 1b
    .endm

    .text
    .global start_worker, worker_main, __wrap_matmul_q8_0_range
start_worker:
    stp     x19, x30, [sp, #-16]!
    ldr     x19, =mailbox
    mov     w9, #2
    str     w9, [x19]
    dsb     sy
    ldr     w0, =0xc4000003             /* PSCI CPU_ON (64-bit) */
    mov     x1, #1                      /* MPIDR */
    ldr     x2, =secondary_entry
    mov     x3, xzr
    hvc     #0
    cbnz    w0, 2f
    /* CPU_ON only accepts the request. A worker that never reaches
     * .Lready cannot send an event, so poll for one counter second.
     * No rows have been assigned yet; a late CPU1 cannot own a job. */
    .ifdef TEST_ZERO_FREQ
    mov     x10, xzr
    .else
    mrs     x10, cntfrq_el0
    .endif
    cbz     x10, .Lno_frequency
    isb
    mrs     x11, cntvct_el0
.Lstarting:
    ldar    w9, [x19]
    cbz     w9, .Lstarted
    yield
    isb
    mrs     x12, cntvct_el0
    sub     x12, x12, x11
    cmp     x12, x10
    b.lo    .Lstarting
    b       .Ltimeout
.Lno_frequency:
    /* No usable timebase. Bound the poll count, not elapsed time. */
    mov     x10, #(1 << 24)
1:  ldar    w9, [x19]
    cbz     w9, .Lstarted
    yield
    subs    x10, x10, #1
    b.ne    1b
.Ltimeout:
    mov     w0, #1                      /* CPU unavailable */
    b       2f
.Lstarted:
    mov     w9, #1
    str     w9, [x19, #4]               /* enable row splitting */
2:  ldp     x19, x30, [sp], #16
    ret

worker_main:
    ldr     x19, =mailbox
    mov     w20, wzr
.Lready:
    publish wzr
    sevl
1:  wfe
    ldar    w9, [x19]
    cbz     w9, 1b
    ldp     x0, x1, [x19, #8]
    ldp     x2, x3, [x19, #24]
    ldp     x4, x5, [x19, #40]
    ldr     x6, [x19, #56]
    bl      __real_matmul_q8_0_range
    /* Report actual work once, before CPU0 can print the first token. */
    cbnz    w20, .Lready
    adr     x1, first_job
    bl      write_cstr
    mov     w20, #1
    b       .Lready

/* (W, quantized_x, out, K, first, end, fp16_scales).
 * Split only rows. Both cores use the same immutable packed activation. */
__wrap_matmul_q8_0_range:
    ldr     x8, =mailbox
    ldr     w9, [x8, #4]
    cbz     w9, __real_matmul_q8_0_range
    stp     x19, x30, [sp, #-16]!
    mov     x19, x8
    stp     x0, x1, [x19, #8]
    stp     x2, x3, [x19, #24]
    add     x8, x4, x5
    lsr     x8, x8, #1
    stp     x8, x5, [x19, #40]
    str     x6, [x19, #56]
    mov     x5, x8
    mov     w9, #1
    publish w9
    bl      __real_matmul_q8_0_range
    wait_idle
    ldp     x19, x30, [sp], #16
    ret

first_job: .asciz "CPU1 MATMUL\n"

    .bss
    .balign 64
mailbox:
    .space 64
