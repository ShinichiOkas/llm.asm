; ============================================================================
; test_fusion.asm - SM120 decode fusions against the unfused path
;
; Runs the SM120 decode kernels that fuse work, on synthetic data, and
; compares every fused intermediate with what the unfused graph computes:
;
;   1. k_matvec_swiglu_q4_k_q8_1 writing its Q8_1 output (c0[0x198] = 1)
;      against the same matvec without it followed by k_quant_q8_1_vec.
;      Buffers follow gpu_model.asm: post-norm Q8_1 input at xq / xds (D and
;      D/4 bytes), output at xq + D / xds + D/4. Shapes include H < D, which
;      gguf_loader.asm accepts and no shipped model has. Checks: the input
;      bytes are unchanged, gate output, Q8_1 qs and {d, s} are bit-identical
;      to the unfused path, and the block counters are back at zero.
;   2. k_fused_qk_rope_gqa_f16 (QK norm) and k_fused_qk_rope_gqa_bias_f16
;      (Qwen2 QKV bias, no norm) split across 2, 4 and 8 CTAs per head against
;      one CTA per head, with gpu_forward's chunk formula. Head layouts of
;      Qwen3-0.6B, Qwen3-4B and Qwen2-0.5B (group 7); the positions give
;      empty, partial and odd-length last splits and the pos <= chunk path.
;      Checks: att_out (FP32) within ATT_TOL of one split, the Q8_1 output of
;      each run bit-identical to k_quant_q8_1_vec on its own att_out, the
;      FP16 K/V rows the kernel stores at pos bit-identical to one split's,
;      and the head counters back at zero.
;
; Usage: test_fusion [gpu_index]  (make test-fusion SASS_DEFINES=-DSASS_SM120)
; ============================================================================

bits 64
default rel

%ifndef SASS_SM120
%error "test_fusion checks the SM120 fusions: build with SASS_DEFINES=-DSASS_SM120"
%endif

%include "constants.inc"
%include "nvrm_consts.inc"

extern g_gpu
extern gpu_init
extern gpu_alloc
extern gpu_submit_compute
extern gpu_wait_u64
extern gpu_fill_qmd_base
extern gpu_qmd_to_v5
extern gpu_dma_copy
extern sys_mmap_anon
extern sys_exit_group
extern write_cstr
extern write_u64

extern sass_kernels_start
extern sass_kernels_end
extern k_quant_q8_1_vec
extern k_matvec_swiglu_q4_k_q8_1
extern k_fused_qk_rope_gqa_f16
extern k_fused_qk_rope_gqa_bias_f16

%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16

; Control sysmem (64 KiB, low VA)
%define CTRL_QMD            0x000       ; v03 QMD (256 B)
%define CTRL_CB             0x100       ; cbuf0 (768 B)
%define CTRL_QMD5           0x500       ; v05 shadow (384 B)
%define CTRL_PB             0x800
%define CTRL_SEM            0x900
%define CTRL_STATE          0xa00       ; attention state block
%define CB                  (CTRL_CB)

%define STAGE_BYTES         (32 << 20)
%define VRAM_BYTES          (128 << 20)
%define HOST_BYTES          (128 << 20)

%define Q4K_ROW_PER_BLK     160         ; device bytes per 256 weights (gguf_loader.asm)
%define ATT_MAX_SEQ         4096        ; cache rows per KV head
%define ATT_SPLIT_BYTES     0x22000     ; gpu_model.asm: counters, (m, l), o
%define ATT_SPLIT_CTAS      128         ; gpu_model.asm default

section .rodata
align 8
d_1e9:          dq 1000000000.0
d_half:         dq 0.5
d_abs_mask:     dq 0x7fffffffffffffff
d_prng_scale:   dq 0.0000000004656612873077392578125  ; 1 / 2^31
d_att_tol:      dq 0.0001                             ; ATT_TOL, |split - 1 split|

; SwiGLU shapes: D, H. H < D first (no shipped model), then Qwen3-0.6B and
; Qwen3-4B (H > D).
swiglu_shapes:
    dd 1024, 512
    dd 8192, 4096
    dd 2560, 1280
    dd 1024, 3072
    dd 2560, 9728
    dd 0, 0

; Attention head layouts: heads, kv heads, bias, qk norm, name
%define SH_HEADS    0
%define SH_KV       4
%define SH_BIAS     8
%define SH_NORM     12
%define SH_NAME     16
%define SH_SIZE     24
att_shapes:
    dd 16, 8, 0, 1
    dq nm_q06
    dd 32, 8, 0, 1
    dq nm_q4b
    dd 14, 2, 1, 0
    dq nm_q205
    dd 0, 0, 0, 0
    dq 0
nm_q06:     db "Qwen3-0.6B heads (16 / 8 KV, QK norm)", 0
nm_q4b:     db "Qwen3-4B heads (32 / 8 KV, QK norm)", 0
nm_q205:    db "Qwen2-0.5B heads (14 / 2 KV, QKV bias)", 0

att_positions:
    dd 1, 40, 100, 130, 255, 256, 300, 520, 777, 1000, 1500, 2049, 4001, 0

msg_banner:     db "=== SM120 decode fusions vs the unfused path ===", 10, 0
msg_init_fail:  db "[FAIL] gpu_init failed step=", 0
msg_alloc_fail: db "[FAIL] allocation failed", 10, 0
msg_pass:       db "[PASS] ", 0
msg_fail:       db "[FAIL] ", 0
msg_nl:         db 10, 0

section .bss
alignb 8
g_code_va:      resq 1
g_ctrl_va:      resq 1
g_stage_va:     resq 1
g_vram_base:    resq 1
g_vram_top:     resq 1
g_host_base:    resq 1
g_host_top:     resq 1
g_rng_state:    resq 1
g_pass_cnt:     resq 1
g_fail_cnt:     resq 1
g_max_att:      resq 1          ; f64, worst |split - 1 split| over all cases
g_ok:           resq 1          ; current case still passing

; SwiGLU case
sw_D:           resq 1
sw_H:           resq 1
sw_rs:          resq 1
sw_vwg:         resq 1
sw_vwu:         resq 1
sw_vx:          resq 1
sw_vg:          resq 1
sw_vgr:         resq 1
sw_vxq:         resq 1
sw_vxds:        resq 1
sw_vxqr:        resq 1
sw_vxdsr:       resq 1
sw_vctr:        resq 1
sw_hin:         resq 1          ; D + D/4 input bytes before the runs
sw_hq:          resq 1
sw_hd:          resq 1
sw_hg:          resq 1
sw_hgr:         resq 1
sw_hqr:         resq 1
sw_hdr:         resq 1
sw_hc:          resq 1

; Attention shape
at_shape:       resq 1
at_heads:       resq 1
at_kv:          resq 1
at_maxs:        resq 1          ; most splits gpu_model.asm allows (<= 8)
at_vq:          resq 1
at_vk:          resq 1
at_vv:          resq 1
at_vqn:         resq 1
at_vkn:         resq 1
at_vqb:         resq 1
at_vkb:         resq 1
at_vvb:         resq 1
at_vcos:        resq 1
at_vsin:        resq 1
at_vkc:         resq 1
at_vvc:         resq 1
at_vsplit:      resq 1
at_vout:        resq 1
at_vxq:         resq 1
at_vxds:        resq 1
at_vxqr:        resq 1
at_vxdsr:       resq 1
at_hsent:       resq 1          ; 256 B of 0xffff (FP16 NaN) for cache[pos]
at_hout1:       resq 1          ; att_out, one split
at_houts:       resq 1          ; att_out, split
at_hq:          resq 1
at_hd:          resq 1
at_hqr:         resq 1
at_hdr:         resq 1
at_hkv1:        resq 1          ; K/V rows at pos after one split
at_hkvs:        resq 1          ; after the split run
at_hc:          resq 1
at_pos:         resq 1
at_splits:      resq 1
at_chunk:       resq 1
at_q8diff:      resq 1          ; Q8_1 differences over both runs
at_kvdiff:      resq 1
at_ctrdiff:     resq 1
at_err:         resq 1          ; f64 max |split - 1 split|
at_nan:         resq 1

section .text
global _start

; ----------------------------------------------------------------------------
; Printing
; ----------------------------------------------------------------------------
%macro PR 1+
[section .rodata]
%%s: db %1, 0
__?SECT?__
    lea     rdi, [rel %%s]
    call    print_str
%endmacro

%macro PRU 1
    mov     rdi, %1
    call    print_u64
%endmacro

print_str:
    mov     rsi, rdi
    mov     edi, 1
    jmp     write_cstr

print_u64:
    mov     rsi, rdi
    mov     edi, 1
    jmp     write_u64

; print_f64(xmm0 = non-negative double), 9 decimals
print_f64:
    push    rbx
    push    r12
    sub     rsp, 24
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vaddsd  xmm0, xmm0, [rel d_half]
    vcvttsd2si rax, xmm0
    test    rax, rax
    jns     .pos
    xor     eax, eax
.pos:
    xor     edx, edx
    mov     rcx, 1000000000
    div     rcx
    mov     r12, rdx
    mov     rdi, rax
    call    print_u64
    mov     byte [rsp], '.'
    mov     rax, r12
    mov     rcx, 9
    lea     rbx, [rsp + 9]
.dlp:
    xor     edx, edx
    mov     r8d, 10
    div     r8
    add     dl, '0'
    mov     [rbx], dl
    dec     rbx
    dec     rcx
    jnz     .dlp
    mov     edi, 1
    lea     rsi, [rsp]
    mov     edx, 10
    mov     eax, SYS_write
    syscall
    add     rsp, 24
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; xorshift64* PRNG
; ----------------------------------------------------------------------------
rng_u64:
    mov     rax, [rel g_rng_state]
    mov     rdx, rax
    shr     rdx, 12
    xor     rax, rdx
    mov     rdx, rax
    shl     rdx, 25
    xor     rax, rdx
    mov     rdx, rax
    shr     rdx, 27
    xor     rax, rdx
    mov     [rel g_rng_state], rax
    mov     rdx, 0x2545F4914F6CDD1D
    imul    rax, rdx
    ret
    ; rax |= d | dmin << 16, both in [0x1400, 0x1c00)
.d_dmin:
    push    rax
    call    rng_u64
    mov     edx, eax
    and     edx, 0x07ff07ff
    add     edx, 0x14001400
    pop     rax
    or      rax, rdx
    ret

; fill_f32(rdi = ptr, rsi = count): values in about [-1.5, 1.5]
fill_f32:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
.lp:
    test    r12, r12
    jz      .done
    call    rng_u64
    movsxd  rdx, eax
    vcvtsi2sd xmm0, xmm0, rdx
    shr     rax, 32
    movsxd  rdx, eax
    vcvtsi2sd xmm1, xmm1, rdx
    vaddsd  xmm0, xmm0, xmm1
    vmulsd  xmm0, xmm0, [rel d_prng_scale]
    vcvtsd2ss xmm0, xmm0, xmm0
    vmovss  [rbx], xmm0
    add     rbx, 4
    dec     r12
    jmp     .lp
.done:
    pop     r12
    pop     rbx
    ret

; fill_f16(rdi = ptr, rsi = count): finite FP16, |v| in [0.125, 2)
fill_f16:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
.lp:
    test    r12, r12
    jz      .done
    call    rng_u64
    shr     rax, 16
    mov     edx, eax
    and     edx, 0x83ff                 ; sign, mantissa
    shr     eax, 10
    and     eax, 3
    add     eax, 12                     ; exponent field 12..15
    shl     eax, 10
    or      eax, edx
    mov     [rbx], ax
    add     rbx, 2
    dec     r12
    jmp     .lp
.done:
    pop     r12
    pop     rbx
    ret

; fill_q4k(rdi = ptr, rsi = rows, rdx = blocks per row): random Q4_K rows in
; gguf_loader.asm's device layout (pack_q4k_row): a nibble plane of 128 B per
; block, then 32 B per block of four {d, dmin, four 6-bit scale/min bytes}
; groups. d and dmin are in [2^-10, 2^-8) so rows stay finite.
fill_q4k:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     r12, rsi
    mov     r14, rdx
.row:
    test    r12, r12
    jz      .done
    mov     r13, r14
    shl     r13, 4                      ; nibble plane qwords
.qs:
    call    rng_u64
    mov     [rbx], rax
    add     rbx, 8
    dec     r13
    jnz     .qs
    mov     r13, r14
    shl     r13, 2                      ; groups
.grp:
    call    rng_u64
    mov     rdx, 0x3f3f3f3f00000000
    and     rax, rdx
    call    rng_u64.d_dmin
    mov     [rbx], rax
    add     rbx, 8
    dec     r13
    jnz     .grp
    dec     r12
    jmp     .row
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Arenas (bump allocators)
; ----------------------------------------------------------------------------
; valloc(rdi = bytes) -> rax = VRAM VA, 256 B aligned
valloc:
    mov     rax, [rel g_vram_top]
    add     rdi, 255
    and     rdi, -256
    lea     rdx, [rax + rdi]
    mov     rcx, [rel g_vram_base]
    add     rcx, VRAM_BYTES
    cmp     rdx, rcx
    ja      alloc_fail
    mov     [rel g_vram_top], rdx
    ret

; halloc(rdi = bytes) -> rax = host pointer, 64 B aligned
halloc:
    mov     rax, [rel g_host_top]
    add     rdi, 63
    and     rdi, -64
    lea     rdx, [rax + rdi]
    mov     rcx, [rel g_host_base]
    add     rcx, HOST_BYTES
    cmp     rdx, rcx
    ja      alloc_fail
    mov     [rel g_host_top], rdx
    ret

alloc_fail:
    lea     rdi, [rel msg_alloc_fail]
    call    print_str
    mov     edi, 2
    call    sys_exit_group

; ----------------------------------------------------------------------------
; DMA through the staging buffer
; ----------------------------------------------------------------------------
; upload(rdi = dst VA, rsi = src host, rdx = bytes)
upload:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     rbx, [rel g_stage_va]
.lp:
    test    r14, r14
    jz      .done
    mov     rax, r14
    cmp     rax, STAGE_BYTES
    jbe     .ok
    mov     eax, STAGE_BYTES
.ok:
    push    rax
    mov     rdi, rbx
    mov     rsi, r13
    mov     rcx, rax
    rep     movsb
    sfence
    mov     rdx, [rsp]
    mov     rdi, r12
    mov     rsi, rbx
    call    gpu_dma_copy
    pop     rax
    add     r12, rax
    add     r13, rax
    sub     r14, rax
    jmp     .lp
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; download(rdi = dst host, rsi = src VA, rdx = bytes)
download:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     rbx, [rel g_stage_va]
.lp:
    test    r14, r14
    jz      .done
    mov     rax, r14
    cmp     rax, STAGE_BYTES
    jbe     .ok
    mov     eax, STAGE_BYTES
.ok:
    push    rax
    mov     rdi, rbx
    mov     rsi, r13
    mov     rdx, rax
    call    gpu_dma_copy
    lfence
    mov     rcx, [rsp]
    mov     rdi, r12
    mov     rsi, rbx
    rep     movsb
    pop     rax
    add     r12, rax
    add     r13, rax
    sub     r14, rax
    jmp     .lp
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; vzero(rdi = dst VA, rsi = bytes, < STAGE_BYTES)
vzero:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    mov     rdi, [rel g_stage_va]
    mov     rcx, rsi
    xor     eax, eax
    rep     stosb
    sfence
    mov     rdi, r12
    mov     rsi, [rel g_stage_va]
    mov     rdx, r13
    call    gpu_dma_copy
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; launch(rdi = kernel symbol, esi = grid_x, edx = block_x, ecx = regs,
;        r8d = shmem): one QMD with the arguments already in cbuf0; waits.
; ----------------------------------------------------------------------------
launch:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, esi
    mov     r13d, edx
    mov     r14d, ecx
    mov     r15d, r8d
    lea     rcx, [rel sass_kernels_start]
    sub     rdi, rcx
    add     rdi, [rel g_code_va]
    mov     rsi, rdi
    mov     rbx, [rel g_ctrl_va]
    mov     rdi, rbx
    mov     edx, 8192
    lea     rcx, [rbx + CTRL_CB]
    mov     r8d, r14d
    mov     r9d, r15d
    call    gpu_fill_qmd_base
    mov     [rbx + 12*4], r12d
    mov     eax, r13d
    shl     eax, 16
    or      eax, 0x30
    mov     [rbx + 18*4], eax
    lea     rax, [rbx + CTRL_SEM]
    mov     qword [rax], 0
    mov     [rbx + 24*4], eax
    shr     rax, 32
    and     eax, 0xff
    or      eax, QMD_REL0_FLAGS_64B
    mov     [rbx + 25*4], eax
    mov     qword [rbx + 26*4], 1
    mov     rdi, rbx
    lea     rsi, [rbx + CTRL_QMD5]
    xor     edx, edx
    call    gpu_qmd_to_v5
    lea     r8, [rbx + CTRL_PB]
    mov     dword [r8 + 0], NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     dword [r8 + 4], NVC7C0_INV_ALL_CACHES_VAL
    mov     dword [r8 + 8], NVM_HDR(1, NVC7C0_INVALIDATE_SKED_CACHES, 1)
    mov     dword [r8 + 12], 0
    mov     dword [r8 + 16], NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    lea     rax, [rbx + CTRL_QMD5]
    shr     rax, 8
    mov     [r8 + 20], eax
    mov     dword [r8 + 24], NVM_HDR(1, NVC7C0_SEND_SIGNALING_PCAS2_B, 1)
    mov     dword [r8 + 28], NVC7C0_PCAS_PREFETCH_SCHEDULE
    sfence
    mov     rdi, r8
    mov     esi, 8
    call    gpu_submit_compute
    lea     rdi, [rbx + CTRL_SEM]
    mov     esi, 1
    call    gpu_wait_u64
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; quant(rdi = x VA, rsi = xq VA, rdx = xds VA, ecx = K): k_quant_q8_1_vec,
; launched as gpu_model.asm's BAKE_QUANT_Q8_1 does.
quant:
    mov     r8, [rel g_ctrl_va]
    mov     [r8 + CB + 0x160], rsi
    mov     [r8 + CB + 0x168], rdx
    mov     [r8 + CB + 0x170], rdi
    mov     [r8 + CB + 0x178], ecx
    lea     esi, [rcx + 255]
    shr     esi, 8
    lea     rdi, [rel k_quant_q8_1_vec]
    mov     edx, 256
    mov     ecx, 32
    mov     r8d, 0x400
    jmp     launch

; ----------------------------------------------------------------------------
; Comparisons
; ----------------------------------------------------------------------------
; cmp_f32(rdi = a, rsi = b, rdx = count) -> rax = words that differ bitwise,
; r8 = NaN words (either side), xmm0 = max |a - b| over finite pairs (f64)
cmp_f32:
    xor     eax, eax
    xor     r8d, r8d
    vxorpd  xmm2, xmm2, xmm2
    vmovsd  xmm5, [rel d_abs_mask]
    xor     ecx, ecx
.lp:
    cmp     rcx, rdx
    jae     .done
    vcvtss2sd xmm0, xmm0, [rdi + rcx*4]
    vcvtss2sd xmm1, xmm1, [rsi + rcx*4]
    vucomisd xmm0, xmm0
    jp      .nan
    vucomisd xmm1, xmm1
    jp      .nan
    mov     r9d, [rdi + rcx*4]
    cmp     r9d, [rsi + rcx*4]
    je      .next
    inc     rax
    vsubsd  xmm6, xmm0, xmm1
    vandpd  xmm6, xmm6, xmm5
    vmaxsd  xmm2, xmm2, xmm6
    jmp     .next
.nan:
    inc     rax
    inc     r8
.next:
    inc     rcx
    jmp     .lp
.done:
    vmovapd xmm0, xmm2
    ret

; cmp_bytes(rdi = a, rsi = b, rdx = count) -> rax = bytes that differ
cmp_bytes:
    xor     eax, eax
    xor     ecx, ecx
.lp:
    cmp     rcx, rdx
    jae     .done
    mov     r9b, [rdi + rcx]
    cmp     r9b, [rsi + rcx]
    je      .next
    inc     rax
.next:
    inc     rcx
    jmp     .lp
.done:
    ret

; nonzero_bytes(rdi = a, rsi = count) -> rax = bytes != 0
nonzero_bytes:
    xor     eax, eax
    xor     ecx, ecx
.lp:
    cmp     rcx, rsi
    jae     .done
    cmp     byte [rdi + rcx], 0
    je      .next
    inc     rax
.next:
    inc     rcx
    jmp     .lp
.done:
    ret

; status(edi = ok): prints [PASS] / [FAIL] and counts it
status:
    test    edi, edi
    jz      .fail
    inc     qword [rel g_pass_cnt]
    lea     rdi, [rel msg_pass]
    jmp     print_str
.fail:
    inc     qword [rel g_fail_cnt]
    lea     rdi, [rel msg_fail]
    jmp     print_str

; ----------------------------------------------------------------------------
; 1. SwiGLU Q4_K matvec with its Q8_1 output
; ----------------------------------------------------------------------------
; swiglu_case(edi = D, esi = H)
swiglu_case:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi                   ; D
    mov     r13d, esi                   ; H
    mov     [rel sw_D], r12
    mov     [rel sw_H], r13
    push    qword [rel g_vram_top]
    push    qword [rel g_host_top]

    mov     eax, r12d
    shr     eax, 8
    imul    eax, eax, Q4K_ROW_PER_BLK
    mov     [rel sw_rs], rax            ; row stride, bytes
    mov     r14, rax
    imul    r14, r13                    ; weight bytes per matrix

    ; Host data: W_gate, W_up (H rows of D/256 blocks each), x
    mov     r15, r12
    shr     r15, 8
    mov     rdi, r14
    call    halloc
    mov     rbx, rax
    mov     rdi, rax
    mov     rsi, r13
    mov     rdx, r15
    call    fill_q4k
    mov     rdi, r14
    call    valloc
    mov     [rel sw_vwg], rax
    mov     rdi, rax
    mov     rsi, rbx
    mov     rdx, r14
    call    upload
    mov     rdi, rbx
    mov     rsi, r13
    mov     rdx, r15
    call    fill_q4k
    mov     rdi, r14
    call    valloc
    mov     [rel sw_vwu], rax
    mov     rdi, rax
    mov     rsi, rbx
    mov     rdx, r14
    call    upload

    lea     rdi, [r12*4]
    call    halloc
    mov     rbx, rax
    mov     rdi, rax
    mov     rsi, r12
    call    fill_f32
    lea     rdi, [r12*4]
    call    valloc
    mov     [rel sw_vx], rax
    mov     rdi, rax
    mov     rsi, rbx
    lea     rdx, [r12*4]
    call    upload

    ; VRAM buffers
    lea     rdi, [r13*4]
    call    valloc
    mov     [rel sw_vg], rax
    lea     rdi, [r13*4]
    call    valloc
    mov     [rel sw_vgr], rax
    lea     rdi, [r12 + r13]
    call    valloc
    mov     [rel sw_vxq], rax
    lea     rdi, [r12 + r13]
    shr     rdi, 2
    call    valloc
    mov     [rel sw_vxds], rax
    mov     rdi, r13
    call    valloc
    mov     [rel sw_vxqr], rax
    mov     rdi, r13
    shr     rdi, 2
    call    valloc
    mov     [rel sw_vxdsr], rax
    mov     rdi, r13
    shr     rdi, 3
    call    valloc
    mov     [rel sw_vctr], rax

    ; Host readback buffers
    lea     r15, [r12 + r13]            ; D + H
    lea     rdi, [r12 + r12]
    call    halloc
    mov     [rel sw_hin], rax
    mov     rdi, r15
    call    halloc
    mov     [rel sw_hq], rax
    mov     rdi, r15
    call    halloc
    mov     [rel sw_hd], rax
    lea     rdi, [r13*4]
    call    halloc
    mov     [rel sw_hg], rax
    lea     rdi, [r13*4]
    call    halloc
    mov     [rel sw_hgr], rax
    mov     rdi, r13
    call    halloc
    mov     [rel sw_hqr], rax
    mov     rdi, r13
    call    halloc
    mov     [rel sw_hdr], rax
    mov     rdi, r13
    call    halloc
    mov     [rel sw_hc], rax

    ; Zero the Q8_1 buffers (input + output) and the block counters
    mov     rdi, [rel sw_vxq]
    mov     rsi, r15
    call    vzero
    mov     rdi, [rel sw_vxds]
    mov     rsi, r15
    shr     rsi, 2
    call    vzero
    mov     rdi, [rel sw_vctr]
    mov     rsi, r13
    shr     rsi, 3
    call    vzero

    ; Post-norm stand-in: x -> Q8_1 at xq / xds (D and D/4 bytes)
    mov     rdi, [rel sw_vx]
    mov     rsi, [rel sw_vxq]
    mov     rdx, [rel sw_vxds]
    mov     ecx, r12d
    call    quant
    mov     rdi, [rel sw_hin]
    mov     rsi, [rel sw_vxq]
    mov     rdx, r12
    call    download
    mov     rdi, [rel sw_hin]
    add     rdi, r12
    mov     rsi, [rel sw_vxds]
    mov     rdx, r12
    shr     rdx, 2
    call    download

    ; Unfused: SwiGLU matvec (flag 0), then k_quant_q8_1_vec on its output
    xor     edi, edi
    mov     rsi, [rel sw_vgr]
    call    swiglu_launch
    mov     rdi, [rel sw_vgr]
    mov     rsi, [rel sw_vxqr]
    mov     rdx, [rel sw_vxdsr]
    mov     ecx, r13d
    call    quant

    ; Fused: flag 1, output at xq + D, xds + D/4 (gpu_model.asm's layout)
    mov     edi, 1
    mov     rsi, [rel sw_vg]
    call    swiglu_launch

    ; Read back
    mov     rdi, [rel sw_hq]
    mov     rsi, [rel sw_vxq]
    mov     rdx, r15
    call    download
    mov     rdi, [rel sw_hd]
    mov     rsi, [rel sw_vxds]
    mov     rdx, r15
    shr     rdx, 2
    call    download
    mov     rdi, [rel sw_hg]
    mov     rsi, [rel sw_vg]
    lea     rdx, [r13*4]
    call    download
    mov     rdi, [rel sw_hgr]
    mov     rsi, [rel sw_vgr]
    lea     rdx, [r13*4]
    call    download
    mov     rdi, [rel sw_hqr]
    mov     rsi, [rel sw_vxqr]
    mov     rdx, r13
    call    download
    mov     rdi, [rel sw_hdr]
    mov     rsi, [rel sw_vxdsr]
    mov     rdx, r13
    shr     rdx, 2
    call    download
    mov     rdi, [rel sw_hc]
    mov     rsi, [rel sw_vctr]
    mov     rdx, r13
    shr     rdx, 3
    call    download

    ; Checks
    mov     qword [rel g_ok], 1
    sub     rsp, 48
    ; [rsp+0] input diffs, [rsp+8] gate diffs, [rsp+16] gate max_abs,
    ; [rsp+24] qs diffs, [rsp+32] ds diffs, [rsp+40] counters != 0
    mov     rdi, [rel sw_hq]
    mov     rsi, [rel sw_hin]
    mov     rdx, r12
    call    cmp_bytes
    mov     rbx, rax
    mov     rdi, [rel sw_hd]
    mov     rsi, [rel sw_hin]
    add     rsi, r12
    mov     rdx, r12
    shr     rdx, 2
    call    cmp_bytes
    add     rbx, rax
    mov     [rsp + 0], rbx
    mov     rdi, [rel sw_hg]
    mov     rsi, [rel sw_hgr]
    mov     rdx, r13
    call    cmp_f32
    mov     [rsp + 8], rax
    vmovsd  [rsp + 16], xmm0
    mov     rdi, [rel sw_hq]
    add     rdi, r12
    mov     rsi, [rel sw_hqr]
    mov     rdx, r13
    call    cmp_bytes
    mov     [rsp + 24], rax
    mov     rdi, [rel sw_hd]
    mov     rax, r12
    shr     rax, 2
    add     rdi, rax
    mov     rsi, [rel sw_hdr]
    mov     rdx, r13
    shr     rdx, 2
    call    cmp_bytes
    mov     [rsp + 32], rax
    mov     rdi, [rel sw_hc]
    mov     rsi, r13
    shr     rsi, 3
    call    nonzero_bytes
    mov     [rsp + 40], rax
    mov     rax, [rsp + 0]
    or      rax, [rsp + 8]
    or      rax, [rsp + 24]
    or      rax, [rsp + 32]
    or      rax, [rsp + 40]
    setz    dil
    movzx   edi, dil
    call    status
    PR      "SwiGLU D="
    PRU     r12
    PR      " H="
    PRU     r13
    cmp     r13, r12
    jae     .not_lt
    PR      " (H < D)"
.not_lt:
    PR      ": input bytes changed "
    PRU     [rsp + 0]
    PR      ", gate words differ "
    PRU     [rsp + 8]
    PR      " (max_abs "
    vmovsd  xmm0, [rsp + 16]
    call    print_f64
    PR      "), Q8_1 qs bytes differ "
    PRU     [rsp + 24]
    PR      "/"
    PRU     r13
    PR      ", {d, s} bytes differ "
    PRU     [rsp + 32]
    PR      ", counters left "
    PRU     [rsp + 40]
    PR      10
    add     rsp, 48

    pop     qword [rel g_host_top]
    pop     qword [rel g_vram_top]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; swiglu_launch(edi = quantize flag, rsi = gate output VA)
swiglu_launch:
    mov     r8, [rel g_ctrl_va]
    mov     [r8 + CB + 0x160], rsi
    mov     rax, [rel sw_vwg]
    mov     [r8 + CB + 0x168], rax
    mov     rax, [rel sw_vxq]
    mov     [r8 + CB + 0x170], rax
    mov     rax, [rel sw_H]
    mov     [r8 + CB + 0x178], eax
    mov     rax, [rel sw_D]
    mov     [r8 + CB + 0x17c], eax
    mov     rax, [rel sw_rs]
    mov     [r8 + CB + 0x180], eax
    mov     dword [r8 + CB + 0x184], 0
    mov     rax, [rel sw_vwu]
    mov     [r8 + CB + 0x188], rax
    mov     rax, [rel sw_vxds]
    mov     [r8 + CB + 0x190], rax
    mov     [r8 + CB + 0x198], edi
    mov     rcx, [rel sw_D]
    mov     rax, [rel sw_vxq]
    add     rax, rcx
    mov     [r8 + CB + 0x1a0], rax      ; xq + D
    shr     rcx, 2
    add     rcx, [rel sw_vxds]
    mov     [r8 + CB + 0x1a8], rcx      ; xds + D/4
    mov     rax, [rel sw_vctr]
    mov     [r8 + CB + 0x1b0], rax
    mov     rsi, [rel sw_H]
    add     esi, 7
    shr     esi, 3
    lea     rdi, [rel k_matvec_swiglu_q4_k_q8_1]
    mov     edx, 256
    mov     ecx, 80
    mov     r8d, 0x400
    jmp     launch

; ----------------------------------------------------------------------------
; 2. Split-KV decode attention with its Q8_1 output
; ----------------------------------------------------------------------------
; att_setup(rdi = shape): buffers and random inputs for one head layout
att_setup:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     [rel at_shape], rdi
    mov     eax, [rdi + SH_HEADS]
    mov     [rel at_heads], rax
    mov     eax, [rdi + SH_KV]
    mov     [rel at_kv], rax
    ; gpu_model_init: most splits = largest power of two <= 8 with
    ; heads * splits <= ATT_SPLIT_CTAS
    mov     ecx, 8
.ms:
    mov     rax, [rel at_heads]
    imul    eax, ecx
    cmp     eax, ATT_SPLIT_CTAS
    jbe     .ms_ok
    shr     ecx, 1
    cmp     ecx, 1
    ja      .ms
.ms_ok:
    mov     [rel at_maxs], rcx

    mov     r12, [rel at_heads]
    shl     r12, 9                      ; heads * 128 * 4
    mov     r13, [rel at_kv]
    shl     r13, 9                      ; kv * 128 * 4

    ; Inputs, each filled on the host and uploaded
%macro AT_INPUT 3                       ; dst var, bytes, f32 count
    mov     rdi, %2
    call    valloc
    mov     [rel %1], rax
    mov     rdi, %2
    call    halloc
    mov     rbx, rax
    mov     rdi, rax
    mov     rsi, %3
    call    fill_f32
    mov     rdi, [rel %1]
    mov     rsi, rbx
    mov     rdx, %2
    call    upload
%endmacro
    mov     r14, r12
    shr     r14, 2
    AT_INPUT at_vq, r12, r14
    AT_INPUT at_vqb, r12, r14
    mov     r14, r13
    shr     r14, 2
    AT_INPUT at_vk, r13, r14
    AT_INPUT at_vv, r13, r14
    AT_INPUT at_vkb, r13, r14
    AT_INPUT at_vvb, r13, r14
    AT_INPUT at_vqn, 512, 128
    AT_INPUT at_vkn, 512, 128
    AT_INPUT at_vcos, ATT_MAX_SEQ * 256, ATT_MAX_SEQ * 64
    AT_INPUT at_vsin, ATT_MAX_SEQ * 256, ATT_MAX_SEQ * 64

    ; FP16 caches: kv heads x ATT_MAX_SEQ rows of 128 halves
    mov     r14, [rel at_kv]
    imul    r14, ATT_MAX_SEQ * 256
    mov     rdi, r14
    call    halloc
    mov     rbx, rax
    mov     rdi, r14
    call    valloc
    mov     [rel at_vkc], rax
    mov     rdi, r14
    call    valloc
    mov     [rel at_vvc], rax
    mov     rdi, rbx
    mov     rsi, r14
    shr     rsi, 1
    call    fill_f16
    mov     rdi, [rel at_vkc]
    mov     rsi, rbx
    mov     rdx, r14
    call    upload
    mov     rdi, rbx
    mov     rsi, r14
    shr     rsi, 1
    call    fill_f16
    mov     rdi, [rel at_vvc]
    mov     rsi, rbx
    mov     rdx, r14
    call    upload

    ; Outputs and scratch
    mov     rdi, ATT_SPLIT_BYTES
    call    valloc
    mov     [rel at_vsplit], rax
    mov     rdi, rax
    mov     rsi, ATT_SPLIT_BYTES
    call    vzero
    mov     rdi, r12
    call    valloc
    mov     [rel at_vout], rax
    mov     r14, r12
    shr     r14, 2                      ; q_dim bytes of qs
    mov     rdi, r14
    call    valloc
    mov     [rel at_vxq], rax
    mov     rdi, r14
    call    valloc
    mov     [rel at_vxqr], rax
    mov     rdi, r14
    call    valloc
    mov     [rel at_vxds], rax
    mov     rdi, r14
    call    valloc
    mov     [rel at_vxdsr], rax

    mov     rdi, 256
    call    halloc
    mov     [rel at_hsent], rax
    mov     rdi, rax
    mov     ecx, 256
    mov     al, 0xff
    rep     stosb
    mov     rdi, r12
    call    halloc
    mov     [rel at_hout1], rax
    mov     rdi, r12
    call    halloc
    mov     [rel at_houts], rax
%macro AT_HOST 2
    mov     rdi, %2
    call    halloc
    mov     [rel %1], rax
%endmacro
    AT_HOST at_hq, r14
    AT_HOST at_hd, r14
    AT_HOST at_hqr, r14
    AT_HOST at_hdr, r14
    mov     rax, [rel at_kv]
    shl     rax, 9                      ; K and V rows: kv * 2 * 256 B
    AT_HOST at_hkv1, rax
    mov     rax, [rel at_kv]
    shl     rax, 9
    AT_HOST at_hkvs, rax
    AT_HOST at_hc, 4096
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; att_chunk(esi = pos, ecx = splits) -> eax: gpu_forward's
; 16 * max(roundup4(ceil(ceil(pos / 16) / splits)), 4)
att_chunk:
    lea     eax, [rsi + 15]
    shr     eax, 4
    lea     eax, [rax + rcx - 1]
    xor     edx, edx
    div     ecx
    add     eax, 3
    and     eax, -4
    cmp     eax, 4
    jae     .ok
    mov     eax, 4
.ok:
    shl     eax, 4
    ret

; att_run(edi = splits, rsi = host att_out, rdx = host K/V rows):
; one launch at at_pos, then k_quant_q8_1_vec on its att_out; adds the
; Q8_1 differences to at_q8diff.
att_run:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi
    mov     r13, rsi
    mov     r14, rdx

    ; cache[pos] of every KV head <- FP16 NaN, so a missing store shows
    xor     ebx, ebx
.sent:
    cmp     rbx, [rel at_kv]
    jae     .sent_done
    mov     rax, rbx
    imul    rax, ATT_MAX_SEQ * 256
    mov     rcx, [rel at_pos]
    shl     rcx, 8
    add     rax, rcx
    mov     r15, rax
    mov     rdi, [rel at_vkc]
    add     rdi, r15
    mov     rsi, [rel at_hsent]
    mov     edx, 256
    call    upload
    mov     rdi, [rel at_vvc]
    add     rdi, r15
    mov     rsi, [rel at_hsent]
    mov     edx, 256
    call    upload
    inc     rbx
    jmp     .sent
.sent_done:

    ; State block: pos, splits - 1, chunk
    mov     rbx, [rel g_ctrl_va]
    mov     rsi, [rel at_pos]
    mov     [rbx + CTRL_STATE + 4], esi
    lea     eax, [r12 - 1]
    mov     [rbx + CTRL_STATE + 12], eax
    mov     ecx, r12d
    call    att_chunk
    mov     [rbx + CTRL_STATE + 28], eax
    mov     [rel at_chunk], rax

    ; cbuf0 as gpu_model.asm bakes it
    lea     r8, [rbx + CB]
    mov     rax, [rel at_vout]
    mov     [r8 + 0x160], rax
    mov     rax, [rel at_vq]
    mov     [r8 + 0x168], rax
    mov     rax, [rel at_vk]
    mov     [r8 + 0x170], rax
    mov     rax, [rel at_vv]
    mov     [r8 + 0x178], rax
    mov     rax, [rel at_vqn]
    mov     [r8 + 0x180], rax
    mov     rax, [rel at_vkn]
    mov     [r8 + 0x188], rax
    mov     rax, [rel at_vkc]
    mov     [r8 + 0x190], rax
    mov     rax, [rel at_vvc]
    mov     [r8 + 0x198], rax
    mov     rax, [rel at_vcos]
    mov     [r8 + 0x1a0], rax
    mov     rax, [rel at_vsin]
    mov     [r8 + 0x1a8], rax
    lea     rax, [rbx + CTRL_STATE]
    mov     [r8 + 0x1b0], rax
    mov     dword [r8 + 0x1b8], ATT_MAX_SEQ * 256 ; FP16 kv_head_stride
    mov     rax, [rel at_heads]
    xor     edx, edx
    div     qword [rel at_kv]
    mov     ecx, eax                    ; group
    mov     [r8 + 0x1cc], eax
    lea     eax, [rcx + 65535]
    xor     edx, edx
    div     ecx
    mov     [r8 + 0x1bc], eax           ; ceil(65536 / group)
    mov     dword [r8 + 0x1c0], 0x3db504f3 ; 1 / sqrt(128)
    mov     dword [r8 + 0x1c4], 0x358637bd ; 1e-6
    mov     dword [r8 + 0x1c8], 0x3c000000 ; 1 / 128
    mov     rcx, [rel at_shape]
    mov     eax, [rcx + SH_NORM]
    mov     [r8 + 0x1d0], eax
    mov     dword [r8 + 0x1d4], 1       ; Q8_1 output
    mov     rax, [rel at_vqb]
    mov     [r8 + 0x1d8], rax
    mov     rax, [rel at_vkb]
    mov     [r8 + 0x1e0], rax
    mov     rax, [rel at_vvb]
    mov     [r8 + 0x1e8], rax
    mov     rax, [rel at_vxq]
    mov     [r8 + 0x1f0], rax
    mov     rax, [rel at_vxds]
    mov     [r8 + 0x1f8], rax
    mov     rax, [rel at_maxs]
    dec     eax
    mov     [r8 + 0x200], eax
    mov     rcx, [rel at_heads]
    mov     [r8 + 0x20c], ecx
    mov     eax, 65535
    add     eax, ecx
    xor     edx, edx
    div     ecx
    mov     [r8 + 0x204], eax           ; ceil(65536 / heads)
    mov     rax, [rel at_vsplit]
    lea     rcx, [rax + 0x2000]
    mov     [r8 + 0x210], rcx
    lea     rcx, [rax + 0x1000]
    mov     [r8 + 0x218], rcx
    mov     [r8 + 0x220], rax

    lea     rdi, [rel k_fused_qk_rope_gqa_f16]
    lea     rax, [rel k_fused_qk_rope_gqa_bias_f16]
    mov     rcx, [rel at_shape]
    cmp     dword [rcx + SH_BIAS], 0
    cmovne  rdi, rax
    mov     rsi, [rel at_heads]
    imul    esi, r12d
    mov     edx, 512
    mov     ecx, 96
    mov     r8d, 0x2800
    call    launch

    ; Unfused Q8_1 from this att_out
    mov     r15, [rel at_heads]
    shl     r15, 7                      ; q_dim
    mov     rdi, [rel at_vout]
    mov     rsi, [rel at_vxqr]
    mov     rdx, [rel at_vxdsr]
    mov     ecx, r15d
    call    quant

    mov     rdi, r13
    mov     rsi, [rel at_vout]
    lea     rdx, [r15*4]
    call    download
    mov     rdi, [rel at_hq]
    mov     rsi, [rel at_vxq]
    mov     rdx, r15
    call    download
    mov     rdi, [rel at_hqr]
    mov     rsi, [rel at_vxqr]
    mov     rdx, r15
    call    download
    mov     rdi, [rel at_hd]
    mov     rsi, [rel at_vxds]
    mov     rdx, r15
    shr     rdx, 2
    call    download
    mov     rdi, [rel at_hdr]
    mov     rsi, [rel at_vxdsr]
    mov     rdx, r15
    shr     rdx, 2
    call    download
    mov     rdi, [rel at_hq]
    mov     rsi, [rel at_hqr]
    mov     rdx, r15
    call    cmp_bytes
    add     [rel at_q8diff], rax
    mov     rdi, [rel at_hd]
    mov     rsi, [rel at_hdr]
    mov     rdx, r15
    shr     rdx, 2
    call    cmp_bytes
    add     [rel at_q8diff], rax

    ; K/V rows the kernel stored at pos (K rows, then V rows)
    xor     ebx, ebx
.kv:
    cmp     rbx, [rel at_kv]
    jae     .kv_done
    mov     rax, rbx
    imul    rax, ATT_MAX_SEQ * 256
    mov     rcx, [rel at_pos]
    shl     rcx, 8
    add     rax, rcx
    mov     r15, rax
    mov     rdi, rbx
    shl     rdi, 8
    add     rdi, r14
    mov     rsi, [rel at_vkc]
    add     rsi, r15
    mov     edx, 256
    call    download
    mov     rdi, rbx
    add     rdi, [rel at_kv]
    shl     rdi, 8
    add     rdi, r14
    mov     rsi, [rel at_vvc]
    add     rsi, r15
    mov     edx, 256
    call    download
    inc     rbx
    jmp     .kv
.kv_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; att_case(edi = pos, esi = splits)
att_case:
    push    rbx
    push    r12
    push    r13
    mov     [rel at_pos], rdi
    mov     [rel at_splits], rsi
    mov     qword [rel at_q8diff], 0

    mov     edi, 1
    mov     rsi, [rel at_hout1]
    mov     rdx, [rel at_hkv1]
    call    att_run
    mov     rdi, [rel at_splits]
    mov     rsi, [rel at_houts]
    mov     rdx, [rel at_hkvs]
    call    att_run

    mov     r12, [rel at_heads]
    shl     r12, 7                      ; q_dim
    mov     rdi, [rel at_houts]
    mov     rsi, [rel at_hout1]
    mov     rdx, r12
    call    cmp_f32
    mov     [rel at_nan], r8
    vmovsd  [rel at_err], xmm0
    vmaxsd  xmm0, xmm0, [rel g_max_att]
    vmovsd  [rel g_max_att], xmm0
    ; K/V rows: split run vs one split, and no NaN sentinel left
    mov     rdi, [rel at_hkvs]
    mov     rsi, [rel at_hkv1]
    mov     rdx, [rel at_kv]
    shl     rdx, 9
    call    cmp_bytes
    mov     rbx, rax
    ; Every stored half is finite, so a 0xffff half is one never stored.
    mov     rdi, [rel at_hkv1]
    mov     rcx, [rel at_kv]
    shl     rcx, 8                      ; halves in the K and V rows
.sent_chk:
    cmp     word [rdi + rcx*2 - 2], 0xffff
    jne     .sent_next
    inc     rbx
.sent_next:
    dec     rcx
    jnz     .sent_chk
    mov     [rel at_kvdiff], rbx
    ; Counters
    mov     rdi, [rel at_hc]
    mov     rsi, [rel at_vsplit]
    mov     rdx, [rel at_heads]
    shl     rdx, 2
    call    download
    mov     rdi, [rel at_hc]
    mov     rsi, [rel at_heads]
    shl     rsi, 2
    call    nonzero_bytes
    mov     [rel at_ctrdiff], rax

    mov     rax, [rel at_q8diff]
    or      rax, [rel at_kvdiff]
    or      rax, [rel at_ctrdiff]
    or      rax, [rel at_nan]
    setz    dil
    vmovsd  xmm0, [rel at_err]
    vucomisd xmm0, [rel d_att_tol]
    seta    al
    not     al
    and     dil, al
    movzx   edi, dil
    call    status
    PR      "pos="
    PRU     [rel at_pos]
    PR      " splits="
    PRU     [rel at_splits]
    PR      " chunk="
    PRU     [rel at_chunk]
    PR      ": att_out max_abs "
    vmovsd  xmm0, [rel at_err]
    call    print_f64
    PR      " (NaN "
    PRU     [rel at_nan]
    PR      "), Q8_1 bytes differ "
    PRU     [rel at_q8diff]
    PR      ", FP16 K/V rows differ "
    PRU     [rel at_kvdiff]
    PR      ", counters left "
    PRU     [rel at_ctrdiff]
    PR      10
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
_start:
    mov     rax, 0x123456789abcdef1
    mov     [rel g_rng_state], rax
    xor     ebp, ebp                    ; GPU index
    cmp     qword [rsp], 2
    jb      .idx_ready
    mov     rsi, [rsp + 16]
.parse:
    movzx   ecx, byte [rsi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .idx_ready
    imul    ebp, ebp, 10
    add     ebp, ecx
    inc     rsi
    jmp     .parse
.idx_ready:
    and     rsp, -16
    lea     rdi, [rel msg_banner]
    call    print_str

    mov     edi, ebp
    call    gpu_init
    test    rax, rax
    jns     .gpu_ok
    neg     rax
    push    rax
    push    rax
    lea     rdi, [rel msg_init_fail]
    call    print_str
    pop     rdi
    call    print_u64
    lea     rdi, [rel msg_nl]
    call    print_str
    mov     edi, 1
    call    sys_exit_group
.gpu_ok:
    lea     rax, [rel g_gpu]
    cmp     dword [rax + GPU_COMPUTE_CLASS], BLACKWELL_COMPUTE_B
    je      .is_sm120
    PR      "[FAIL] not a Blackwell (0xCEC0) GPU", 10
    mov     edi, 1
    call    sys_exit_group
.is_sm120:
    ; Kernel pack
    lea     r12, [rel sass_kernels_end]
    lea     r13, [rel sass_kernels_start]
    sub     r12, r13
    lea     rdi, [r12 + 0xffff]
    and     rdi, -0x10000
    mov     esi, GPU_ALLOC_CPU | GPU_ALLOC_WC
    call    gpu_alloc
    test    rax, rax
    jz      alloc_fail
    mov     [rel g_code_va], rax
    mov     rdi, rax
    mov     rsi, r13
    mov     rcx, r12
    rep     movsb
    sfence

    mov     edi, 0x10000
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA
    call    gpu_alloc
    test    rax, rax
    jz      alloc_fail
    mov     [rel g_ctrl_va], rax
    mov     edi, STAGE_BYTES
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU
    call    gpu_alloc
    test    rax, rax
    jz      alloc_fail
    mov     [rel g_stage_va], rax
    mov     edi, VRAM_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      alloc_fail
    mov     [rel g_vram_base], rax
    mov     [rel g_vram_top], rax
    mov     edi, HOST_BYTES
    call    sys_mmap_anon
    test    rax, rax
    js      alloc_fail
    mov     [rel g_host_base], rax
    mov     [rel g_host_top], rax

    ; 1. SwiGLU
    PR      10, "--- SwiGLU Q4_K matvec + Q8_1 output vs matvec, then k_quant_q8_1_vec ---", 10
    lea     rbx, [rel swiglu_shapes]
.sw_lp:
    mov     edi, [rbx]
    test    edi, edi
    jz      .sw_done
    mov     esi, [rbx + 4]
    call    swiglu_case
    add     rbx, 8
    jmp     .sw_lp
.sw_done:

    ; 2. Attention
    PR      10, "--- Split-KV attention vs 1 split; Q8_1 output vs k_quant_q8_1_vec ---", 10
    lea     rbx, [rel att_shapes]
.sh_lp:
    cmp     dword [rbx + SH_HEADS], 0
    je      .sh_done
    push    qword [rel g_vram_top]
    push    qword [rel g_host_top]
    mov     rdi, [rbx + SH_NAME]
    call    print_str
    PR      10
    mov     rdi, rbx
    call    att_setup
    lea     r12, [rel att_positions]
.pos_lp:
    mov     r13d, [r12]
    test    r13d, r13d
    jz      .pos_done
    mov     r14d, 2
.spl_lp:
    cmp     r14, [rel at_maxs]
    ja      .spl_done
    mov     edi, r13d
    mov     esi, r14d
    call    att_case
    add     r14d, r14d
    jmp     .spl_lp
.spl_done:
    add     r12, 4
    jmp     .pos_lp
.pos_done:
    pop     qword [rel g_host_top]
    pop     qword [rel g_vram_top]
    add     rbx, SH_SIZE
    jmp     .sh_lp
.sh_done:

    PR      10, "max att_out |split - 1 split| over all cases: "
    vmovsd  xmm0, [rel g_max_att]
    call    print_f64
    PR      " (limit "
    vmovsd  xmm0, [rel d_att_tol]
    call    print_f64
    PR      ")", 10, "=== FUSION SUMMARY: "
    PRU     [rel g_pass_cnt]
    PR      " passed, "
    PRU     [rel g_fail_cnt]
    PR      " failed ===", 10
    xor     edi, edi
    cmp     qword [rel g_fail_cnt], 0
    je      .exit
    mov     edi, 1
.exit:
    call    sys_exit_group
