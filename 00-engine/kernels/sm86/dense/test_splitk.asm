; ============================================================================
; test_splitk.asm - SM120 split-K prefill GEMMs against the unsplit kernels
;
; Runs each split-K prefill GEMM next to the kernel gpu_prefill_batch runs
; when it does not split, on the same synthetic weights, activations and
; residual, with gpu_prefill_batch's launch words (grid, block, registers,
; shared memory) and bake_bp_gemm's arguments:
;
;   Q8_0  k_gemm_imma_64x128_sk_q8_0  vs k_gemm_imma_64x128_q8_0
;   Q4_K  k_gemm_q4_k_hmma_sk         vs k_gemm_q4_k_hmma_sm86 (64x64 tile)
;   Q6_K  k_gemm_q6_k_hmma_sk         vs k_gemm_q6_k_hmma_sm86 (64x64 tile)
;
; Shapes are the split GEMMs of Qwen3-0.6B (O and down projections with the
; residual add, the Q6_K V projection writing into the QKV row at ldY = 4096)
; and Qwen3-4B (the Q6_K V projection at ldY = 6144), plus one Q4_K GEMM
; with both the residual add and ldY. Q8_0 has no ldY: its kernels write
; rows of M floats. Weights and activations use gguf_loader.asm's device
; layouts with finite FP16 scales.
;
; Every shape runs at B = 1, 63, 64, 65, 127, 128, 129, 511, 512 and 513
; tokens. A batch over MAX_PREFILL_CHUNK runs as gpu_prefill_batch runs it:
; a 512-token chunk, then the rest, one launch each, with the split partials
; and tile counters carried over. gpu_prefill_batch only picks the Q8_0
; 64x128 tile (and so its split) for chunks of more than 256 tokens at
; M = 1024; the smaller Q8_0 batches compare the two kernels outside the
; range the engine sends them. The K-quant splits run at every chunk size.
;
; Per batch it prints the largest |split - unsplit| over the output, that
; value over the largest |unsplit| of the batch, the token row and column of
; the worst element, and how many outputs differ bitwise. It passes when no
; output is NaN, the relative error is at most SK_TOL, every float outside
; the output (the ldY gap of each row, rows >= B) is unchanged and every
; tile counter is back at zero.
;
; Usage: test_splitk [gpu_index]  (make test-splitk SASS_DEFINES=-DSASS_SM120)
; ============================================================================

bits 64
default rel

%ifndef SASS_SM120
%error "test_splitk checks the SM120 split-K GEMMs: build with SASS_DEFINES=-DSASS_SM120"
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
extern k_gemm_imma_64x128_q8_0, k_gemm_imma_64x128_sk_q8_0
extern k_gemm_q4_k_hmma_sm86, k_gemm_q4_k_hmma_sk
extern k_gemm_q6_k_hmma_sm86, k_gemm_q6_k_hmma_sk

%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16

; Control sysmem (64 KiB, low VA)
%define CTRL_QMD            0x000       ; v03 QMD (256 B)
%define CTRL_CB             0x100       ; cbuf0 (768 B)
%define CTRL_QMD5           0x500       ; v05 shadow
%define CTRL_PB             0x800
%define CTRL_SEM            0x900
%define CTRL_STATE          0xa00       ; [+16] batch_B, [+20] start_pos, [+24] batch_B_pad
%define CB                  (CTRL_CB)

%define STAGE_BYTES         (32 << 20)
%define VRAM_BYTES          (128 << 20)
%define HOST_BYTES          (128 << 20)

; gpu_model.asm
%define MAX_PREFILL_CHUNK   512
%define BATCH_PREFETCH_BYTES 16384
%define SK_MAX_COLS         2048
%define SK_PART_BYTES       (2 * MAX_PREFILL_CHUNK * SK_MAX_COLS * 4)
%define SK_CTR_BYTES        0x4000

%define Y_ROWS              513         ; largest batch
%define X_ROWS              1152        ; second chunk at 512 reads up to a 128-token tile

%define QC_Q8               0
%define QC_Q4K              1
%define QC_Q6K              2

section .rodata
align 8
d_1e9:          dq 1000000000.0
d_half:         dq 0.5
d_abs_mask:     dq 0x7fffffffffffffff
d_prng_scale:   dq 0.0000000004656612873077392578125  ; 1 / 2^31
d_tiny:         dq 1.0e-30
d_sk_tol:       dq 0.00001                            ; SK_TOL, relative

; Shapes: quant class, M, K, ldY (0 = M), add_res, name
%define SH_QC       0
%define SH_M        4
%define SH_K        8
%define SH_LDY      12
%define SH_ADD      16
%define SH_NAME     24
%define SH_SIZE     32
shapes:
    dd QC_Q8,  1024, 2048, 0, 1, 0
    dq nm_q8_o
    dd QC_Q8,  1024, 3072, 0, 1, 0
    dq nm_q8_down
    dd QC_Q4K, 1024, 2048, 0, 1, 0
    dq nm_q4_o
    dd QC_Q4K, 1024, 3072, 0, 1, 0
    dq nm_q4_down
    dd QC_Q4K, 1024, 2048, 1536, 1, 0
    dq nm_q4_ldy
    dd QC_Q6K, 1024, 3072, 0, 1, 0
    dq nm_q6_down
    dd QC_Q6K, 1024, 1024, 4096, 0, 0
    dq nm_q6_v06
    dd QC_Q6K, 1024, 2560, 6144, 0, 0
    dq nm_q6_v4b
    dd 0, 0, 0, 0, 0, 0
    dq 0
nm_q8_o:    db "Q8_0 M=1024 K=2048 + residual (Qwen3-0.6B-Q8_0 O)", 0
nm_q8_down: db "Q8_0 M=1024 K=3072 + residual (Qwen3-0.6B-Q8_0 down)", 0
nm_q4_o:    db "Q4_K M=1024 K=2048 + residual (Qwen3-0.6B-Q4_K_M O)", 0
nm_q4_down: db "Q4_K M=1024 K=3072 + residual (Qwen3-0.6B-Q4_K_M down)", 0
nm_q4_ldy:  db "Q4_K M=1024 K=2048 + residual, ldY=1536", 0
nm_q6_down: db "Q6_K M=1024 K=3072 + residual (Qwen3-0.6B-Q4_K_M down)", 0
nm_q6_v06:  db "Q6_K M=1024 K=1024 ldY=4096 (Qwen3-0.6B-Q4_K_M V)", 0
nm_q6_v4b:  db "Q6_K M=1024 K=2560 ldY=6144 (Qwen3-4B-Q4_K_M V)", 0

batches:
    dd 1, 63, 64, 65, 127, 128, 129, 511, 512, 513, 0

msg_banner:     db "=== SM120 split-K prefill GEMMs vs the unsplit kernels ===", 10, 0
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
g_vp:           resq 1          ; split partials
g_vctr:         resq 1          ; tile counters
g_hctr:         resq 1
g_worst:        resq 1          ; f64, worst relative error over all batches

; Current shape
c_qc:           resq 1
c_m:            resq 1
c_k:            resq 1
c_ldy:          resq 1          ; cbuf ldY (0 = M)
c_ldye:         resq 1          ; floats per Y row
c_gap:          resq 1          ; floats before the output in each Y row
c_add:          resq 1
c_rowb:         resq 1          ; weight bytes per row
c_vw:           resq 1
c_vx:           resq 1
c_vxs:          resq 1          ; Q8_0 activation scales
c_vy:           resq 1
c_hy0:          resq 1          ; Y before the GEMM
c_hyr:          resq 1          ; after the unsplit kernel
c_hys:          resq 1          ; after the split kernel
c_b:            resq 1
c_worst:        resq 1          ; f64, worst relative error of the shape
c_worst_b:      resq 1

; compare() results
m_maxd:         resq 1          ; f64 max |split - unsplit|
m_maxref:       resq 1          ; f64 max |unsplit|
m_row:          resq 1
m_col:          resq 1
m_ndiff:        resq 1
m_nan:          resq 1
m_gap:          resq 1          ; floats outside the output that changed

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

%macro PRF 1
    vmovsd  xmm0, %1
    call    print_f64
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
; xorshift64* PRNG and fills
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

; fill_bytes(rdi = ptr, rsi = bytes, a multiple of 8): random bytes
fill_bytes:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
    shr     r12, 3
.lp:
    test    r12, r12
    jz      .done
    call    rng_u64
    mov     [rbx], rax
    add     rbx, 8
    dec     r12
    jmp     .lp
.done:
    pop     r12
    pop     rbx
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

; fill_f32e(rdi = ptr, rsi = count, edx = e): positive FP32 in [2^(e-127), 2^(e-123))
fill_f32e:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13d, edx
.lp:
    test    r12, r12
    jz      .done
    call    rng_u64
    mov     edx, eax
    and     edx, 0x7fffff               ; mantissa
    shr     rax, 32
    and     eax, 3
    add     eax, r13d                   ; exponent field e..e+3
    shl     eax, 23
    or      eax, edx
    mov     [rbx], eax
    add     rbx, 4
    dec     r12
    jmp     .lp
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; fill_f16e(rdi = ptr, rsi = count, edx = e): finite FP16 of either sign,
; |v| in [2^(e-15), 2^(e-11))
fill_f16e:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13d, edx
.lp:
    test    r12, r12
    jz      .done
    call    rng_u64
    shr     rax, 16
    mov     edx, eax
    and     edx, 0x83ff                 ; sign, mantissa
    shr     eax, 10
    and     eax, 3
    add     eax, r13d                   ; exponent field e..e+3
    shl     eax, 10
    or      eax, edx
    mov     [rbx], ax
    add     rbx, 2
    dec     r12
    jmp     .lp
.done:
    pop     r13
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

; fill_q6k(rdi = ptr, rsi = rows, rdx = blocks per row, rcx = row stride):
; random Q6_K rows in gguf_loader.asm's device layout (pack_q6k_row): ql/qh
; at 192 B per block, then signed scales at 16 B per block, then FP16 d per
; block, d in [2^-12, 2^-8); rows start every 32 B-aligned row stride.
fill_q6k:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
.row:
    test    r12, r12
    jz      .done
    mov     rdi, rbx
    imul    rsi, r13, 208
    call    fill_bytes
    imul    rdi, r13, 208
    add     rdi, rbx
    mov     rsi, r13
    mov     edx, 3
    call    fill_f16e
    add     rbx, r14
    dec     r12
    jmp     .row
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; fill_q8(rdi = ptr, rsi = rows, rdx = K): random Q8_0 rows in the device
; layout k_gemm_imma_q8_0 reads (pack_q8_row): K s8 quants, then K / 32 FP16
; scales in [2^-8, 2^-4).
fill_q8:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
.row:
    test    r12, r12
    jz      .done
    mov     rdi, rbx
    mov     rsi, r13
    call    fill_bytes
    lea     rdi, [rbx + r13]
    mov     rsi, r13
    shr     rsi, 5
    mov     edx, 7
    call    fill_f16e
    mov     rax, r13
    shr     rax, 4
    add     rax, r13
    add     rbx, rax
    dec     r12
    jmp     .row
.done:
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
; launch(rdi = kernel symbol, esi = grid_x, edx = grid_y, ecx = grid_z,
;        r8d = 0 for the Q8_0 64x128 tile, 1 for the K-quant 64x64 tile):
; one QMD with the arguments already in cbuf0, carrying the words
; gpu_prefill_batch patches in (dw17 shared memory and carveout, dw18 block,
; dw20 registers and carveout); waits for it.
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
    mov     edx, BATCH_PREFETCH_BYTES
    lea     rcx, [rbx + CTRL_CB]
    mov     r8d, 128
    mov     r9d, 0x4000
    call    gpu_fill_qmd_base
    mov     [rbx + 12*4], r12d
    mov     [rbx + 13*4], r13d
    mov     [rbx + 14*4], r14d
    mov     dword [rbx + 17*4], 0x34444000  ; .p_gemm_kq
    mov     dword [rbx + 18*4], 0x00800030
    test    r15d, r15d
    jnz     .words
    mov     dword [rbx + 17*4], 0x34447800  ; .pg8_128
    mov     dword [rbx + 18*4], 0x01000030
.words:
    mov     dword [rbx + 20*4], 0x00228001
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

; ----------------------------------------------------------------------------
; run(edi = split): the shape's GEMM over c_b tokens, MAX_PREFILL_CHUNK
; tokens per launch, with bake_bp_gemm's arguments (split: two splits)
; ----------------------------------------------------------------------------
run:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r13d, edi
    xor     r12d, r12d                  ; token offset of the chunk
    mov     r15, [rel g_ctrl_va]
.chunk:
    mov     rbx, [rel c_b]
    sub     rbx, r12
    jbe     .done
    cmp     rbx, MAX_PREFILL_CHUNK
    jbe     .bc
    mov     ebx, MAX_PREFILL_CHUNK
.bc:
    ; state: batch_B, start_pos, batch_B_pad as gpu_prefill_batch writes them
    lea     eax, [rbx + 127]
    and     eax, -128
    cmp     ebx, 64
    ja      .pad
    mov     eax, 64
    cmp     ebx, 32
    ja      .pad
    lea     eax, [rbx + 15]
    and     eax, -16
.pad:
    mov     [r15 + CTRL_STATE + 16], ebx
    mov     [r15 + CTRL_STATE + 20], r12d
    mov     [r15 + CTRL_STATE + 24], eax
    lea     rdi, [r15 + CB + 0x160]
    mov     ecx, 0x60 / 8
    xor     eax, eax
    rep     stosq
    lea     rax, [r15 + CTRL_STATE]
    mov     r14, [rel c_k]
    cmp     qword [rel c_qc], QC_Q8
    jne     .kq

    ; Q8_0: Y rows of M floats; Xq rows of K bytes; Xsc rows of K / 32 floats
    mov     [r15 + CB + 0x180], rax     ; state_va
    mov     rax, r12
    imul    rax, [rel c_m]
    shl     rax, 2
    add     rax, [rel c_vy]
    mov     [r15 + CB + 0x160], rax     ; Y
    mov     rax, [rel c_vw]
    mov     [r15 + CB + 0x168], rax     ; W
    mov     rax, r12
    imul    rax, r14
    add     rax, [rel c_vx]
    mov     [r15 + CB + 0x170], rax     ; X_q8
    mov     rax, r12
    imul    rax, r14
    shr     rax, 3                      ; off * K / 32 * 4
    add     rax, [rel c_vxs]
    mov     [r15 + CB + 0x178], rax     ; X_sc
    mov     eax, [rel c_m]
    mov     [r15 + CB + 0x188], eax
    mov     [r15 + CB + 0x18c], r14d
    mov     eax, [rel c_rowb]
    mov     [r15 + CB + 0x190], eax
    mov     eax, [rel c_add]
    mov     [r15 + CB + 0x194], eax
    lea     rdi, [rel k_gemm_imma_64x128_q8_0]
    mov     ecx, 1
    test    r13d, r13d
    jz      .q8_go
    mov     eax, r14d
    shr     eax, 7                      ; BK=64 steps per split
    mov     [r15 + CB + 0x198], eax
    mov     dword [r15 + CB + 0x19c], 1
    mov     rax, [rel g_vp]
    mov     [r15 + CB + 0x1a0], rax
    mov     rax, [rel g_vctr]
    mov     [r15 + CB + 0x1a8], rax
    lea     rdi, [rel k_gemm_imma_64x128_sk_q8_0]
    mov     ecx, 2
.q8_go:
    lea     esi, [rbx + 127]
    shr     esi, 7                      ; grid_x = 128-token tiles
    mov     edx, [rel c_m]
    shr     edx, 6
    xor     r8d, r8d
    call    launch
    jmp     .next

.kq:
    ; Q4_K / Q6_K: Y rows of ldY floats (output at + gap); X in HMMA
    ; B-fragment order, 16 tokens per K * 32 bytes
    mov     [r15 + CB + 0x178], rax     ; state_va
    mov     rax, r12
    imul    rax, [rel c_ldye]
    add     rax, [rel c_gap]
    shl     rax, 2
    add     rax, [rel c_vy]
    mov     [r15 + CB + 0x160], rax     ; Y
    mov     rax, [rel c_vw]
    mov     [r15 + CB + 0x168], rax     ; W
    mov     rax, r12
    imul    rax, r14
    add     rax, rax
    add     rax, [rel c_vx]
    mov     [r15 + CB + 0x170], rax     ; X
    mov     eax, [rel c_m]
    mov     [r15 + CB + 0x180], eax
    mov     [r15 + CB + 0x184], r14d
    mov     eax, [rel c_rowb]
    mov     [r15 + CB + 0x188], eax
    mov     eax, [rel c_add]
    mov     [r15 + CB + 0x18c], eax
    mov     eax, [rel c_ldy]
    mov     [r15 + CB + 0x190], eax
    mov     dword [r15 + CB + 0x194], 1 ; swizzle_xy
    lea     rdi, [rel k_gemm_q4_k_hmma_sm86]
    lea     rax, [rel k_gemm_q6_k_hmma_sm86]
    cmp     qword [rel c_qc], QC_Q6K
    cmove   rdi, rax
    mov     ecx, 1
    test    r13d, r13d
    jz      .kq_go
    mov     eax, r14d
    shr     eax, 9                      ; super-blocks per split
    mov     [r15 + CB + 0x198], eax
    mov     dword [r15 + CB + 0x19c], 1
    mov     rax, [rel g_vp]
    mov     [r15 + CB + 0x1a0], rax
    mov     rax, [rel g_vctr]
    mov     [r15 + CB + 0x1a8], rax
    lea     rdi, [rel k_gemm_q4_k_hmma_sk]
    lea     rax, [rel k_gemm_q6_k_hmma_sk]
    cmp     qword [rel c_qc], QC_Q6K
    cmove   rdi, rax
    mov     ecx, 2
.kq_go:
    lea     esi, [rbx + 63]
    shr     esi, 6                      ; grid_x = (B + 63) >> 6
    mov     edx, [rel c_m]
    shr     edx, 6                      ; grid_y = M / 64
    mov     r8d, 1
    call    launch
.next:
    add     r12, rbx
    jmp     .chunk
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; compare(): c_hys (split) against c_hyr (unsplit) over Y_ROWS rows of c_ldye
; floats. Floats outside the output (columns < c_gap, rows >= c_b) must still
; equal c_hy0 in both. Results in m_*.
; ----------------------------------------------------------------------------
compare:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, [rel c_hy0]
    mov     r13, [rel c_hyr]
    mov     r14, [rel c_hys]
    xor     eax, eax
    mov     [rel m_row], rax
    mov     [rel m_col], rax
    mov     [rel m_ndiff], rax
    mov     [rel m_nan], rax
    mov     [rel m_gap], rax
    vxorpd  xmm8, xmm8, xmm8            ; max |split - unsplit|
    vxorpd  xmm9, xmm9, xmm9            ; max |unsplit|
    vmovsd  xmm5, [rel d_abs_mask]
    mov     r10, [rel c_ldye]
    mov     r11, [rel c_gap]
    xor     ecx, ecx                    ; float index
    xor     r8d, r8d                    ; row
.row:
    cmp     r8, Y_ROWS
    jae     .done
    xor     r9d, r9d                    ; column
.col:
    cmp     r9, r10
    jae     .row_next
    mov     eax, [r13 + rcx*4]
    mov     ebx, [r14 + rcx*4]
    cmp     r8, [rel c_b]
    jae     .outside
    cmp     r9, r11
    jb      .outside
    vmovd   xmm0, ebx
    vcvtss2sd xmm0, xmm0, xmm0          ; split
    vmovd   xmm1, eax
    vcvtss2sd xmm1, xmm1, xmm1          ; unsplit
    vucomisd xmm0, xmm0
    jp      .nan
    vucomisd xmm1, xmm1
    jp      .nan
    vandpd  xmm2, xmm1, xmm5
    vmaxsd  xmm9, xmm9, xmm2
    cmp     eax, ebx
    je      .next
    inc     qword [rel m_ndiff]
    vsubsd  xmm2, xmm0, xmm1
    vandpd  xmm2, xmm2, xmm5
    vucomisd xmm2, xmm8
    jbe     .next
    vmovapd xmm8, xmm2
    mov     [rel m_row], r8
    mov     rax, r9
    sub     rax, r11
    mov     [rel m_col], rax
    jmp     .next
.nan:
    inc     qword [rel m_nan]
    jmp     .next
.outside:
    mov     edx, [r12 + rcx*4]
    cmp     eax, edx
    jne     .changed
    cmp     ebx, edx
    je      .next
.changed:
    inc     qword [rel m_gap]
.next:
    inc     rcx
    inc     r9
    jmp     .col
.row_next:
    inc     r8
    jmp     .row
.done:
    vmovsd  [rel m_maxd], xmm8
    vmovsd  [rel m_maxref], xmm9
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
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

; ----------------------------------------------------------------------------
; shape_case(rdi = shape entry)
; ----------------------------------------------------------------------------
shape_case:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    push    qword [rel g_vram_top]
    push    qword [rel g_host_top]
    mov     eax, [rbx + SH_QC]
    mov     [rel c_qc], rax
    mov     eax, [rbx + SH_M]
    mov     [rel c_m], rax
    mov     eax, [rbx + SH_K]
    mov     [rel c_k], rax
    mov     eax, [rbx + SH_ADD]
    mov     [rel c_add], rax
    mov     eax, [rbx + SH_LDY]
    mov     [rel c_ldy], rax
    mov     rcx, [rel c_m]
    test    rax, rax
    cmovz   rax, rcx
    mov     [rel c_ldye], rax
    sub     rax, rcx
    mov     [rel c_gap], rax
    xor     eax, eax
    mov     [rel c_worst], rax
    mov     [rel c_worst_b], rax
    mov     rdi, [rbx + SH_NAME]
    call    print_str
    PR      10

    ; Weights
    mov     r12, [rel c_k]
    mov     rax, r12
    shr     rax, 4
    add     rax, r12                    ; Q8_0: K + K / 16
    cmp     qword [rel c_qc], QC_Q8
    je      .rowb
    mov     rax, r12
    shr     rax, 8
    imul    rax, rax, 160               ; Q4_K: 160 B per block
    cmp     qword [rel c_qc], QC_Q4K
    je      .rowb
    mov     rax, r12
    shr     rax, 8
    imul    rax, rax, 210               ; Q6_K, rows 32 B aligned (gguf_loader.asm)
    add     rax, 31
    and     rax, -32
.rowb:
    mov     [rel c_rowb], rax
    imul    r13, rax, 1
    imul    r13, [rel c_m]              ; weight bytes
    lea     rdi, [r13 + 8]
    call    halloc
    mov     r14, rax
    mov     rdi, r14
    mov     rsi, [rel c_m]
    cmp     qword [rel c_qc], QC_Q8
    jne     .w_kq
    mov     rdx, r12
    call    fill_q8
    jmp     .w_up
.w_kq:
    mov     rdx, r12
    shr     rdx, 8
    cmp     qword [rel c_qc], QC_Q4K
    jne     .w_q6
    call    fill_q4k
    jmp     .w_up
.w_q6:
    mov     rcx, [rel c_rowb]
    call    fill_q6k
.w_up:
    mov     rdi, r13
    call    valloc
    mov     [rel c_vw], rax
    mov     rdi, rax
    mov     rsi, r14
    mov     rdx, r13
    call    upload

    ; Activations for X_ROWS tokens
    cmp     qword [rel c_qc], QC_Q8
    jne     .x_kq
    imul    r13, r12, X_ROWS            ; X_q8 bytes
    mov     rdi, r13
    call    halloc
    mov     r14, rax
    mov     rdi, r14
    mov     rsi, r13
    call    fill_bytes
    mov     rdi, r13
    call    valloc
    mov     [rel c_vx], rax
    mov     rdi, rax
    mov     rsi, r14
    mov     rdx, r13
    call    upload
    shr     r13, 3                      ; X_sc bytes: X_ROWS * K / 32 * 4
    mov     rdi, r13
    call    halloc
    mov     r14, rax
    mov     rdi, r14
    mov     rsi, r13
    shr     rsi, 2
    mov     edx, 119                    ; [2^-8, 2^-4)
    call    fill_f32e
    mov     rdi, r13
    call    valloc
    mov     [rel c_vxs], rax
    mov     rdi, rax
    mov     rsi, r14
    mov     rdx, r13
    call    upload
    jmp     .y
.x_kq:
    imul    r13, r12, X_ROWS * 2        ; FP16 fragments
    mov     rdi, r13
    call    halloc
    mov     r14, rax
    mov     rdi, r14
    mov     rsi, r13
    shr     rsi, 1
    mov     edx, 12                     ; |x| in [2^-3, 2)
    call    fill_f16e
    mov     rdi, r13
    call    valloc
    mov     [rel c_vx], rax
    mov     rdi, rax
    mov     rsi, r14
    mov     rdx, r13
    call    upload

.y:
    ; Y: Y_ROWS rows of ldY floats, the residual / prior contents
    imul    r13, [rel c_ldye], Y_ROWS * 4
    mov     rdi, r13
    call    valloc
    mov     [rel c_vy], rax
    mov     rdi, r13
    call    halloc
    mov     [rel c_hy0], rax
    mov     rdi, r13
    call    halloc
    mov     [rel c_hyr], rax
    mov     rdi, r13
    call    halloc
    mov     [rel c_hys], rax
    mov     rdi, [rel c_hy0]
    mov     rsi, r13
    shr     rsi, 2
    call    fill_f32

    lea     r15, [rel batches]
.b_lp:
    mov     eax, [r15]
    test    eax, eax
    jz      .b_done
    mov     [rel c_b], rax

    mov     rdi, [rel c_vy]
    mov     rsi, [rel c_hy0]
    mov     rdx, r13
    call    upload
    xor     edi, edi
    call    run
    mov     rdi, [rel c_hyr]
    mov     rsi, [rel c_vy]
    mov     rdx, r13
    call    download

    mov     rdi, [rel c_vy]
    mov     rsi, [rel c_hy0]
    mov     rdx, r13
    call    upload
    mov     edi, 1
    call    run
    mov     rdi, [rel c_hys]
    mov     rsi, [rel c_vy]
    mov     rdx, r13
    call    download

    mov     rdi, [rel g_hctr]
    mov     rsi, [rel g_vctr]
    mov     edx, SK_CTR_BYTES
    call    download
    mov     rdi, [rel g_hctr]
    mov     esi, SK_CTR_BYTES
    call    nonzero_bytes
    mov     r14, rax                    ; counter bytes not back at zero

    call    compare
    vmovsd  xmm0, [rel m_maxd]
    vmovsd  xmm1, [rel m_maxref]
    vmaxsd  xmm1, xmm1, [rel d_tiny]
    vdivsd  xmm6, xmm0, xmm1            ; relative error
    vmovsd  xmm2, [rel c_worst]
    vucomisd xmm6, xmm2
    jbe     .w_kept
    vmovsd  [rel c_worst], xmm6
    mov     rax, [rel c_b]
    mov     [rel c_worst_b], rax
.w_kept:
    vmaxsd  xmm2, xmm6, [rel g_worst]
    vmovsd  [rel g_worst], xmm2
    sub     rsp, 16
    vmovsd  [rsp], xmm6

    xor     edi, edi
    cmp     qword [rel m_nan], 0
    jne     .st
    cmp     qword [rel m_gap], 0
    jne     .st
    test    r14, r14
    jnz     .st
    vucomisd xmm6, [rel d_sk_tol]
    ja      .st
    mov     edi, 1
.st:
    call    status
    PR      "B="
    PRU     [rel c_b]
    PR      " chunks="
    mov     rax, [rel c_b]
    add     rax, MAX_PREFILL_CHUNK - 1
    shr     rax, 9
    PRU     rax
    PR      ": max |split - unsplit| "
    PRF     [rel m_maxd]
    PR      ", / max |unsplit| "
    PRF     [rel m_maxref]
    PR      " = "
    PRF     [rsp]
    PR      ", worst token "
    PRU     [rel m_row]
    PR      " col "
    PRU     [rel m_col]
    PR      ", "
    PRU     [rel m_ndiff]
    PR      " of "
    mov     rax, [rel c_b]
    imul    rax, [rel c_m]
    PRU     rax
    PR      " differ"
    cmp     qword [rel m_nan], 0
    je      .p_gap
    PR      ", NaN "
    PRU     [rel m_nan]
.p_gap:
    PR      ", outside changed "
    PRU     [rel m_gap]
    PR      ", counter bytes != 0 "
    PRU     r14
    PR      10
    add     rsp, 16
    add     r15, 4
    jmp     .b_lp
.b_done:
    PR      "  worst over this shape: "
    PRF     [rel c_worst]
    PR      " at B="
    PRU     [rel c_worst_b]
    PR      10
    pop     qword [rel g_host_top]
    pop     qword [rel g_vram_top]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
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

    ; Split scratch as splitk_scratch lays it out; the counters are zeroed
    ; once, here, and every split launch must leave them at zero.
    mov     edi, SK_PART_BYTES + SK_CTR_BYTES
    call    valloc
    mov     [rel g_vp], rax
    add     rax, SK_PART_BYTES
    mov     [rel g_vctr], rax
    mov     rdi, rax
    mov     esi, SK_CTR_BYTES
    call    vzero
    mov     edi, SK_CTR_BYTES
    call    halloc
    mov     [rel g_hctr], rax

    lea     rbx, [rel shapes]
.sh_lp:
    cmp     dword [rbx + SH_M], 0
    je      .sh_done
    PR      10
    mov     rdi, rbx
    call    shape_case
    add     rbx, SH_SIZE
    jmp     .sh_lp
.sh_done:

    PR      10, "worst |split - unsplit| / max |unsplit| over all batches: "
    PRF     [rel g_worst]
    PR      " (limit "
    PRF     [rel d_sk_tol]
    PR      ")", 10, "=== SPLIT-K SUMMARY: "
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
