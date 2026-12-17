/* PL011 and the memory-backed Phase 1 interfaces on QEMU virt. */
    .text
    .global kernel_main, sys_write_all, sys_mmap_anon, sys_munmap
kernel_main:
    adr     x1, banner
    bl      write_cstr
    ldr     x19, =request
    ldr     x20, [x19]                  /* host byte count, independent of header */
    ldr     x1, =model_limit
    cmp     x20, x1
    b.hi    bad_request
    cbz     x20, bad_request
    /* Require a terminator within the first 64 KiB of the request. */
    add     x1, x19, #16
    add     x2, x19, #65536
1:  ldrb    w3, [x1], #1
    cbz     w3, 2f
    cmp     x1, x2
    b.lo    1b
    b       bad_request
2:  ldr     w0, [x19, #12]
    cmp     w0, #1
    b.eq    3f
    cmp     w0, #2
    b.ne    bad_request
    bl      start_worker
    cbnz    x0, bad_request
3:  mov     x0, x20
    add     x1, x19, #16
    ldr     w2, [x19, #8]
    b       decode

bad_request:
    adr     x1, invalid
    bl      write_cstr
    mov     x0, #1
    b       poweroff

/* A single allocation per boot. BSS and guest RAM start zeroed. */
sys_mmap_anon:
    ldr     x1, =arena_size
    cmp     x0, x1
    ldr     x0, =arena
    csinv   x0, x0, xzr, ls
    ret
sys_munmap:
    mov     x0, xzr
    ret

/* Ignore fd. The PL011 UART is the sole output device. */
sys_write_all:
    mov     x3, #0x09000000
    cbz     x2, 3f
1:  ldr     w4, [x3, #0x18]
    tbnz    w4, #5, 1b                  /* TX FIFO full */
    ldrb    w4, [x1], #1
    str     w4, [x3]
    subs    x2, x2, #1
    b.ne    1b
3:  mov     x0, xzr
    ret

banner:  .asciz "ARM64 EL1 Q8_0\n"
invalid: .asciz "error: invalid boot request or CPU unavailable\n"
