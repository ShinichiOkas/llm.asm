/* Qwen3 byte BPE over the validated .asmbin tables. Like the x86
 * default, merge the lowest rank, breaking ties at the leftmost pair.
 * Scratch is the caller's bounded output array. */
    .include "constants.inc"
    .text
    .globl text_prompt, text_write

/* x0 = context, x1 = NUL-terminated prompt, x2 = MAX_PROMPT_TOKENS
 * uint32 slots, w3 = raw. Return token count or zero on error.
 * Clobbers x0-x17 and NZCV. */
text_prompt:
    ldr     x4, [x0, #CTX_MMAP_BASE]
    ldr     x5, [x4, #HDR_OFF_TOKENIZER]
    add     x4, x4, x5
    ldr     x5, [x4, #TOKH_OFF_B2T]
    add     x5, x4, x5
    ldr     x6, [x4, #TOKH_OFF_HT]
    add     x6, x4, x6
    ldr     x0, [x0, #CTX_VOCAB_SIZE]
    mov     x7, #MAX_PROMPT_TOKENS
    cbnz    w3, .Lbpe_init
    sub     x7, x7, #12
    /* <|im_start|>user\n */
    adr     x8, Luser
    ldp     w9, w10, [x8]
    ldr     w11, [x8, #8]
    stp     w9, w10, [x2]
    str     w11, [x2, #8]
    add     x2, x2, #12
.Lbpe_init:
    mov     x4, xzr
.Lbpe_byte:
    ldrb    w8, [x1], #1
    cbz     w8, .Lbpe_ready
    cmp     x4, x7
    b.hs    .Lbpe_fail
    ldr     w9, [x5, x8, lsl #2]
    cmp     x9, x0
    b.hs    .Lbpe_fail
    str     w9, [x2, x4, lsl #2]
    add     x4, x4, #1
    b       .Lbpe_byte
.Lbpe_ready:
    cbz     x4, .Lbpe_fail
    ldr     x5, Lfib
.Lbpe_pass:
    mov     w7, #-1                     /* best rank */
    mov     x8, #1                      /* right index */
.Lbpe_scan:
    cmp     x8, x4
    b.hs    .Lbpe_apply
    add     x9, x2, x8, lsl #2
    ldur    w10, [x9, #-4]
    ldr     w11, [x9]
    orr     x10, x11, x10, lsl #32
    mul     x11, x10, x5
    lsr     x11, x11, #45
    mov     w12, #128                   /* exporter MAX_MERGE_PROBES */
.Lbpe_probe:
    add     x13, x6, x11, lsl #4
    ldr     w14, [x13, #12]
    cmn     w14, #1
    b.eq    .Lbpe_next
    ldr     x15, [x13]
    cmp     x15, x10
    b.eq    .Lbpe_hit
    add     x11, x11, #1
    and     x11, x11, #MODEL_HT_MASK
    subs    w12, w12, #1
    b.ne    .Lbpe_probe
    b       .Lbpe_next
.Lbpe_hit:
    cmp     w14, w7
    b.hs    .Lbpe_next
    mov     w7, w14
    mov     x16, x8
    ldr     w17, [x13, #8]
.Lbpe_next:
    add     x8, x8, #1
    b       .Lbpe_scan
.Lbpe_apply:
    cmn     w7, #1
    b.eq    .Lbpe_done
    cmp     x17, x0
    b.hs    .Lbpe_fail
    add     x9, x2, x16, lsl #2
    stur    w17, [x9, #-4]
    sub     x4, x4, #1
.Lbpe_shift:
    cmp     x16, x4
    b.hs    .Lbpe_pass
    ldr     w10, [x9, #4]
    str     w10, [x9], #4
    add     x16, x16, #1
    b       .Lbpe_shift
.Lbpe_done:
    mov     x0, x4
    cbnz    w3, .Lbpe_ret
    add     x2, x2, x4, lsl #2
    adr     x8, Lassistant
    mov     w9, #9
.Lbpe_tail:
    ldr     w10, [x8], #4
    str     w10, [x2], #4
    subs    w9, w9, #1
    b.ne    .Lbpe_tail
    add     x0, x0, #12
.Lbpe_ret:
    ret
.Lbpe_fail:
    mov     x0, xzr
    ret

/* x0 = context, x1 = token ID. Write the model's original bytes,
 * including partial UTF-8 sequences, to stdout. Return 0 or an error.
 * Clobbers caller-saved registers as sys_write_all does. */
text_write:
    ldr     x3, [x0, #CTX_MMAP_BASE]
    ldr     x4, [x3, #HDR_OFF_TOKENIZER]
    add     x3, x3, x4
    ldp     x4, x5, [x3, #TOKH_OFF_OFFSETS]
    add     x4, x3, x4
    add     x4, x4, x1, lsl #2
    ldp     w6, w7, [x4]
    add     x1, x3, x5
    add     x1, x1, x6
    sub     x2, x7, x6
    mov     x0, #1
    b       sys_write_all

    .balign 8
Lfib:       .quad 0x9E3779B97F4A7C15
Luser:      .long 151644, 872, 198
/* <|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n */
Lassistant: .long 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271
