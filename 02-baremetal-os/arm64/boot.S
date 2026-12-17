/* QEMU virt enters the ELF at EL1 with the MMU off. PSCI uses HVC. */
    .section .text.boot, "ax"
    .global _start, secondary_entry, poweroff
_start:
    msr     daifset, #0xf
    ldr     x0, =boot_stack
    mov     sp, x0
    ldr     x0, =bss_start
    ldr     x1, =bss_end
1:  stp     xzr, xzr, [x0], #16
    cmp     x0, x1
    b.lo    1b

    /* 39-bit VA. L1[0] device-nGnRnE, L1[1] points to 512 RAM blocks.
     * Normal RAM uses AttrIdx 1, inner shareable. Only text executes.
     * The boot request and the entire model window are read-only. */
    ldr     x0, =l1
    ldr     x1, =0x0060000000000401
    ldr     x2, =l2
    orr     x3, x2, #3
    stp     x1, x3, [x0]
    mov     x0, #0x40000000
    ldr     x1, =model_base
    ldr     x3, =request
    ldr     x4, =0x0060000000000705     /* PXN, UXN, AF, SH, normal, block */
    ldr     x5, =0x0040000040000785     /* first RAM block: RO, EL1 execute */
    str     x5, [x2], #8
    mov     x6, #0x7fe00000            /* final 2 MiB RAM block */
1:  add     x0, x0, #0x200000
    orr     x5, x0, x4
    cmp     x0, x3
    b.eq    2f
    cmp     x0, x1
    b.lo    3f
2:  orr     x5, x5, #0x80
3:  str     x5, [x2], #8
    cmp     x0, x6
    b.lo    1b
    dsb     sy
    /* CPU0 owns these whole pages until CPU_ON. Discard stale lines
     * after the uncached stores, before the first table walk. CPU1
     * must never invalidate a live shared mailbox or page table. */
    mrs     x2, ctr_el0
    ubfx    x2, x2, #16, #4             /* DminLine in log2(words) */
    mov     x3, #4
    lsl     x3, x3, x2
    ldr     x0, =bss_start
    ldr     x1, =bss_end
1:  dc      ivac, x0
    add     x0, x0, x3
    cmp     x0, x1
    b.lo    1b
    dsb     sy
    bl      setup_el1
    b       kernel_main

secondary_entry:
    msr     daifset, #0xf
    ldr     x0, =worker_stack
    mov     sp, x0
    bl      setup_el1
    b       worker_main

setup_el1:
    ic      iallu
    dsb     sy
    isb
    adr     x0, vectors
    msr     vbar_el1, x0
    mov     x0, #(3 << 20)              /* FP/NEON on both cores, ARMv8.0-A */
    msr     cpacr_el1, x0
    mov     x0, #0xff00
    msr     mair_el1, x0
    ldr     x0, =0x803519               /* EPD1, inner-shareable WBWA, T0SZ=25 */
    msr     tcr_el1, x0
    ldr     x0, =l1
    msr     ttbr0_el1, x0
    isb
    tlbi    vmalle1
    dsb     sy
    isb
    mrs     x0, sctlr_el1
    orr     x0, x0, #1
    orr     x0, x0, #4
    orr     x0, x0, #(1 << 12)
    msr     sctlr_el1, x0
    isb
    ret

    .balign 2048
vectors:
    .rept 16
    b       fault
    .balign 128
    .endr
fault:
    mrs     x19, esr_el1
    mrs     x20, elr_el1
    adr     x1, panic
    bl      write_cstr
    mov     x0, x19
    bl      write_hex
    adr     x1, pc
    bl      write_cstr
    mov     x0, x20
    bl      write_hex
    adr     x1, newline
    bl      write_cstr
    mov     x0, #1
    b       poweroff

/* Write all 16 nibbles, including leading zeros, to PL011. */
write_hex:
    stp     x29, x30, [sp, #-32]!
    adr     x3, digits
    add     x1, sp, #16
    mov     x2, #16
1:  and     x4, x0, #15
    ldrb    w4, [x3, x4]
    lsr     x0, x0, #4
    sub     x2, x2, #1
    strb    w4, [x1, x2]
    cbnz    x2, 1b
    mov     x2, #16
    bl      sys_write_all
    ldp     x29, x30, [sp], #32
    ret

poweroff:
    cmp     x0, #0
    adr     x1, ok
    adr     x2, failed
    csel    x1, x1, x2, eq
    bl      write_cstr
    dsb     sy
    ldr     w0, =0x84000008             /* PSCI SYSTEM_OFF */
    hvc     #0
1:  wfe
    b       1b
digits: .ascii "0123456789abcdef"
newline: .asciz "\n"
panic:  .asciz "FAULT ESR=0x"
pc:     .asciz " ELR=0x"
ok:     .asciz "DONE\n"
failed: .asciz "FAILED\n"
