    .include "constants.inc"
    .text
    .globl write_cstr, write_u64
    .ifndef BAREMETAL
    /* Normalize Darwin's carry + positive errno to the Linux ABI used
     * throughout the model loader and the partial-write loop. */
    .macro unix_call number
    .ifdef DARWIN
    mov     x16, #\number
    svc     #0x80
    cneg    x0, x0, cs
    .else
    mov     x8, #\number
    svc     #0
    .endif
    .endm
    .globl sys_openat_ro, sys_close, sys_fstat, sys_mmap_file
    .globl sys_mmap_anon, sys_munmap, sys_write_all

/* int64 sys_openat_ro(const char *path) */
sys_openat_ro:
    .ifdef DARWIN
    mov     x1, xzr
    mov     x2, xzr
    unix_call SYS_open
    .else
    mov     x1, x0
    mov     x0, #-100
    mov     w2, wzr
    mov     w3, wzr
    unix_call SYS_openat
    .endif
    ret

sys_close:
    unix_call SYS_close
    ret

sys_fstat:
    unix_call SYS_fstat
    ret

/* void *sys_mmap_file(uint64 size, int fd) */
sys_mmap_file:
    mov     x4, x1
    mov     x1, x0
    mov     x0, xzr
    mov     w2, #PROT_READ
    mov     w3, #MAP_PRIVATE
    mov     x5, xzr
    unix_call SYS_mmap
    ret

/* void *sys_mmap_anon(uint64 size) */
sys_mmap_anon:
    mov     x1, x0
    mov     x0, xzr
    mov     w2, #PROT_RW
    mov     w3, #MAP_PRIV_ANON
    mov     x4, #-1
    mov     x5, xzr
    unix_call SYS_mmap
    ret

sys_munmap:
    unix_call SYS_munmap
    ret

/* int64 sys_write_all(int fd, const void *buf, uint64 len)
 * returns 0 ok, negative errno. Preserves x19,x20. */
sys_write_all:
    stp     x19, x20, [sp, #-32]!
    stp     x29, x30, [sp, #16]
    mov     x19, x0
    mov     x20, x1
.Lwa_loop:
    cbz     x2, .Lwa_done
    mov     x0, x19
    mov     x1, x20
    unix_call SYS_write
    cmp     x0, #-4                     /* EINTR */
    b.eq    .Lwa_loop
    cmp     x0, #0
    b.lt    .Lwa_ret
    b.eq    .Lwa_stalled
    add     x20, x20, x0
    sub     x2, x2, x0
    b       .Lwa_loop
.Lwa_stalled:
    mov     x0, #-5
    b       .Lwa_ret
.Lwa_done:
    mov     x0, xzr
.Lwa_ret:
    ldp     x29, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

    .endif

str_len:
    mov     x1, xzr
1:  ldrb    w2, [x0, x1]
    cbz     w2, 2f
    add     x1, x1, #1
    b       1b
2:  mov     x0, x1
    ret

write_cstr:
    stp     x19, x20, [sp, #-32]!
    stp     x29, x30, [sp, #16]
    mov     x19, x0
    mov     x20, x1
    mov     x0, x1
    bl      str_len
    mov     x2, x0
    mov     x0, x19
    mov     x1, x20
    ldp     x29, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    b       sys_write_all

/* void write_u64(int fd, uint64 val) */
write_u64:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x29, [sp, #16]
    stp     x30, xzr, [sp, #32]
    mov     x19, x0                     /* fd */
    mov     x0, x1                      /* val */
    .ifdef DARWIN
    adrp    x21, .Lwu_buf@PAGE
    add     x21, x21, .Lwu_buf@PAGEOFF
    .else
    adrp    x21, .Lwu_buf
    add     x21, x21, :lo12:.Lwu_buf
    .endif
    add     x21, x21, #20               /* end (exclusive) */
    mov     x20, x21                    /* cursor */
    mov     x2, #10
    cbz     x0, .Lwu_zero
.Lwu_lp:
    udiv    x1, x0, x2
    msub    x3, x1, x2, x0
    add     w3, w3, #'0'
    strb    w3, [x20, #-1]!
    mov     x0, x1
    cbnz    x0, .Lwu_lp
    b       .Lwu_emit
.Lwu_zero:
    mov     w3, #'0'
    strb    w3, [x20, #-1]!
.Lwu_emit:
    mov     x0, x19
    mov     x1, x20
    sub     x2, x21, x20
    bl      sys_write_all
    ldp     x30, xzr, [sp, #32]
    ldp     x21, x29, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

    .bss
.Lwu_buf:
    .space 20
