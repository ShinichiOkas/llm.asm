/* For the parity test only, stop at the first greedy selection and
 * write the prefill logits to stdout. Matches x86 --dump-logits. */
    .include "constants.inc"
    .text
    .globl __wrap_argmax_f32
__wrap_argmax_f32:
    lsl     x2, x1, #2
    mov     x1, x0
    mov     x0, #1
    bl      sys_write_all
    cmp     x0, #0
    cset    x0, ne
    .ifdef DARWIN
    mov     x16, #SYS_exit
    svc     #0x80
    .else
    mov     x8, #SYS_exit
    svc     #0
    .endif
