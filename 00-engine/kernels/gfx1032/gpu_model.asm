; ============================================================================
; gpu_model.asm - dense Qwen3 decode on AMD RDNA2 (gfx1032) over /dev/kfd
;
; Drop-in backend for kernels/sm86/dense/main.asm: same entry points
; (gpu_model_init, gpu_forward, gpu_prefill_batch) and the same GGUF loader
; and tokenizer. Weights are repacked at upload into Q8_0-SoA (see
; gemv_q8_kernel.inc) and live in VRAM with the activations and the FP32 KV
; cache. One decode step is a pre-baked chain of ~9 * n_layers + 5
; barrier-ordered AQL packets submitted with one doorbell write; the host
; only writes {token, pos, cos, sin} to a GTT parameter page per step.
;
; VRAM budget: min(KFD AVAILABLE_MEMORY, card size - device-wide used), of
; which VRAM_RESERVE is never touched (the desktop compositor may share the
; card). A model that does not fit is refused.
;
; Supported: Qwen3 dense GGUF, matrices Q8_0 / Q4_K / Q5_K / Q6_K / IQ4_XS
; (mixed per tensor, as in Q4_K_M / Q5_K_M / IQ4_XS files), F32 norms, head_dim 128,
; dim / q_dim / ffn multiples of 1024, vocab multiple of 32, greedy decode.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "gguf_consts.inc"
%include "kfd_consts.inc"
%include "rdna_target.inc"

extern g_kfd, kfd_init, kfd_alloc, kfd_enqueue, kfd_submit, kfd_wait
extern kfd_dispatch, kfd_eputs, kfd_eputu, kfd_avail_vram
extern parse_u64
extern kq_mat_bytes, kq_repack_q4k, kq_repack_q5k, kq_repack_q6k, kq_repack_iq4xs, kq_dequant_row
%define GGML_Q5_K 13
%define GGML_IQ4_XS 23
extern gg_parse, gg_emb, gg_fn, gg_out, gg_tied_embeddings, gg_layer_tensors
extern gg_has_norm, gg_has_bias
extern sys_openat_ro, sys_fstat, sys_mmap_file, sys_close, sys_mmap_anon
extern init_rope_freqs, compute_rope_cs
extern sample_temp

global g_ctx, g_gmod, g_gpu, kv_fp16, pp_serial
global gpu_model_init, gpu_forward, gpu_prefill_batch, gpu_dma_copy

%define DEFAULT_SEQ     4096
%define MAX_SEQ_LDS     8192            ; attention keeps all scores in LDS
%define STAGE_BYTES     (32 << 20)
%define STAGE_HALF      (STAGE_BYTES / 2)
%define MAX_PKTS        (13 * GG_MAX_LAYERS + 8) ; up to 3 + 1 + 2 + 1 GEMV segments per layer
%define PK_SIZE         32              ; kd, karg, grid | wg << 32, lds
%define KA_SLOT         64
%define ARGMAX_GROUPS   64

; step-parameter page (GTT, host-written each step)
%define P_TOK           0
%define P_POS           4
%define P_N             8
%define P_COS           64
%define P_SIN           320
%define P_RES_V         1024
%define P_RES_I         1088
%define P_KARG_UPLOAD   2048            ; kernarg of upload copies

%define SEG_VA          0               ; GPU weight segment: base VA
%define SEG_TYPE        8               ;   GGML type
%define SEG_N           12              ;   rows
%define SEG_K           16              ;   columns
%define SEG_YOFF        20              ;   first output row
%define SEG_SIZE        24
%define LIN_SEGS        3
%define LIN_SIZE        (LIN_SEGS * SEG_SIZE)

%define GMOD_NUM_PKTS   236             ; main.asm prints this as the graph size
%define VRAM_RESERVE    (1024 << 20)    ; always left free: the desktop compositor may share this GPU

section .rodata progbits alloc noexec nowrite align=256
align 256
rk_start:
%include "gemv_q8_kernel.inc"
%include "gemv_q4k_kernel.inc"
%include "gemv_q5k_kernel.inc"
%include "gemv_iq4xs_kernel.inc"
%include "gemv_q6k_kernel.inc"
%include "rmsnorm_kernel.inc"
%include "qkrope_kernel.inc"
%include "attn_kernel.inc"
%include "swiglu_kernel.inc"
%include "argmax_kernel.inc"
%include "copy_kernel.inc"
rk_end:

msg_rdna2:   db RDNA_TAG, 0
msg_seq:     db "max_seq ", 0
msg_wmb:     db " | weights in VRAM MiB ", 0
msg_kvmb:    db " | KV cache MiB ", 0
msg_layers:  db " | layers GPU ", 0
msg_nofit:   db RDNA_TAG, "model does not fit in free VRAM (1 GiB kept free)", 10, 0
msg_clamp:   db RDNA_TAG, "--gpu-layers capped to what fits in free VRAM (1 GiB kept free)", 10, 0
msg_free:    db RDNA_TAG, "free VRAM MiB ", 0
path_used_a: db "/sys/class/drm/renderD", 0
path_used_b: db "/device/mem_info_vram_used", 0
msg_cpu:     db " CPU ", 0
msg_hyq8:    db RDNA_TAG, "CPU layers need Q8_0 weights for now; this model must fit in VRAM", 10, 0
msg_nl:      db 10, 0
msg_timeout: db RDNA_TAG, "GPU step timed out", 10, 0
align 4
f_scale128:  dd 0x3DB504F3              ; 1/sqrt(128)

section .data
align 8

section .bss
alignb 64
g_ctx:      resb CTX_SIZE
alignb 64
g_gmod:     resb 4096
g_gpu:      resb 128
kv_fp16:    resd 1
pp_serial:  resd 1
alignb 8
m_code:     resq 1
m_stage:    resq 1
m_P:        resq 1
m_karg:     resq 1
m_norms:    resq 1
m_act:      resq 1
m_kv:       resq 1
m_kv_head:  resq 1                      ; bytes of one layer's K (or V) block
m_wbytes:   resq 1
a_x:        resq 1
a_xn:       resq 1
a_qkv:      resq 1
a_att:      resq 1
a_gu:       resq 1
a_h:        resq 1
a_logits:   resq 1
a_pv:       resq 1
a_pi:       resq 1
; A linear layer is up to LIN_SEGS segments: tensors whose outputs are
; concatenated (q|k|v, gate|up) share one allocation while their quant types
; match, and get their own GEMV when they do not (Q4_K_M mixes Q4_K and Q6_K).
m_lin:      resb GG_MAX_LAYERS * 4 * LIN_SIZE ; per layer: qkv, o, gate|up, down
m_headlin:  resb LIN_SIZE
m_npk:      resq 1                      ; packets with the LM head + argmax
m_npk_body: resq 1                      ; packets without them
m_invf:     resq 64
m_gshift:   resq 1                      ; log2(n_heads / n_kv_heads)
m_ncpu:     resq 1                      ; layers [0, m_ncpu) run on the CPU
m_xfer:     resq 1                      ; GTT page: CPU x -> GPU
alignb 32
c_cs:       resd 128                    ; cos[64] | sin[64] for this step
m_pkts:     resb MAX_PKTS * PK_SIZE

section .text

; ---------------------------------------------------------------- helpers ---
%macro KD 2                             ; reg, kernel name -> descriptor VA
    mov     %1, [m_code]
    add     %1, amd_%2_kd - rk_start
%endmacro

; gpu_dma_copy is referenced by gg_upload (NVIDIA path only).
gpu_dma_copy:
    mov     rax, -1
    ret

%include "rdna2_common.inc"

; mat_ok(rdi = gt) -> ZF set when the view is a matrix the GEMV kernels read:
; rank 2, Q8_0 / Q4_K / Q6_K, K-quants with rows % 128 == 0 (copy granularity)
mat_ok:
    cmp     dword [rdi + gt.rank], 2
    jne     .r
    cmp     dword [rdi + gt.type], GGML_Q8_0
    je      .r
    cmp     dword [rdi + gt.type], GGML_Q4_K
    je      .k
    cmp     dword [rdi + gt.type], GGML_Q5_K
    je      .k
    cmp     dword [rdi + gt.type], GGML_IQ4_XS
    je      .k
    cmp     dword [rdi + gt.type], GGML_Q6_K
    jne     .r
.k: test    qword [rdi + gt.rows], 127
.r: ret

; gt_bytes(rdi = gt) -> rax = GPU bytes of the matrix
gt_bytes:
    mov     rsi, [rdi + gt.rows]
    mov     rdx, [rdi + gt.cols]
    mov     edi, [rdi + gt.type]
    jmp     kq_mat_bytes

; layer_bytes(rdi = layer) -> rax = GPU bytes of its matrices
layer_bytes:
    push    rbx
    push    r12
    push    r13
    imul    rbx, rdi, GG_LAYER_SLOTS * gt_size
    lea     rax, [gg_layer_tensors]
    add     rbx, rax
    xor     r12d, r12d
    mov     r13d, GG_Q
.l: imul    rdi, r13, gt_size
    add     rdi, rbx
    call    gt_bytes
    add     r12, rax
    inc     r13d
    cmp     r13d, GG_DOWN
    jbe     .l
    mov     rax, r12
    pop     r13
    pop     r12
    pop     rbx
    ret

; up_linear(rdi = linear (LIN_SIZE), rsi = 0-terminated list of gt pointers)
; -> rax = 0 | negative. Consecutive tensors of one type share an allocation.
up_linear:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     rbx, rdi                        ; segment out
    mov     rbp, rsi                        ; gt list
    xor     r15d, r15d                      ; output row offset
.group:
    mov     rax, [rbp]
    test    rax, rax
    jz      .ok
    mov     r12d, [rax + gt.type]
    ; rows of the run of same-type tensors
    xor     r13d, r13d
    mov     rcx, rbp
.run:
    mov     rax, [rcx]
    test    rax, rax
    jz      .run_end
    cmp     [rax + gt.type], r12d
    jne     .run_end
    add     r13, [rax + gt.rows]
    add     rcx, 8
    jmp     .run
.run_end:
    mov     [rsp + 0], rcx                  ; end of the run
    mov     rax, [rbp]
    mov     rdx, [rax + gt.cols]
    mov     [rsp + 8], rdx                  ; K
    mov     edi, r12d
    mov     rsi, r13
    call    kq_mat_bytes
    add     [m_wbytes], rax
    mov     rdi, rax
    mov     esi, KA_VRAM
    call    valloc
    js      .fail
    mov     r14, rax
    mov     [rbx + SEG_VA], rax
    mov     [rbx + SEG_TYPE], r12d
    mov     [rbx + SEG_N], r13d
    mov     rdx, [rsp + 8]
    mov     [rbx + SEG_K], edx
    mov     [rbx + SEG_YOFF], r15d
    xor     eax, eax
    mov     [rsp + 16], rax                 ; row inside the allocation
.up:
    cmp     rbp, [rsp + 0]
    jae     .next
    mov     rdi, r14
    mov     rsi, r13
    mov     rdx, [rsp + 16]
    mov     rcx, [rbp]
    call    upload_mat
    test    rax, rax
    js      .fail
    mov     rcx, [rbp]
    mov     rax, [rcx + gt.rows]
    add     [rsp + 16], rax
    add     rbp, 8
    jmp     .up
.next:
    add     r15, r13
    add     rbx, SEG_SIZE
    jmp     .group
.ok:
    xor     eax, eax
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.fail:
    mov     rax, -1
    jmp     .ret

; emb_row(edi = token, rsi = f32 out): dequantize the token's embedding row on the CPU
emb_row:
    mov     eax, edi
    imul    rax, [gg_emb + gt.src_stride]
    add     rax, [gg_emb + gt.src]
    mov     rdx, rsi
    mov     rsi, rax
    mov     edi, [gg_emb + gt.type]
    mov     rcx, [gg_emb + gt.cols]
    jmp     kq_dequant_row

; pk_linear(rdi = linear, rsi = x, rdx = y, ecx = acc): one GEMV per segment
pk_linear:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14d, ecx
    mov     r15d, LIN_SEGS
.seg:
    cmp     qword [rbx + SEG_VA], 0
    je      .done
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    mov     ecx, r14d
    call    pk_gemv_seg
    add     rbx, SEG_SIZE
    dec     r15d
    jnz     .seg
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; pk_gemv_seg(rdi = segment, rsi = x, rdx = y of the whole linear, ecx = acc)
pk_gemv_seg:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     r12, rsi
    mov     eax, [rbx + SEG_YOFF]
    lea     r13, [rdx + rax * 4]
    mov     r14d, ecx
    mov     esi, [rbx + SEG_N]
    shl     esi, 3                          ; 8 work-items per row
    KD      rdi, gemv_q8
    cmp     dword [rbx + SEG_TYPE], GGML_Q4_K
    jne     .not4
    KD      rdi, gemv_q4k
.not4:
    cmp     dword [rbx + SEG_TYPE], GGML_Q6_K
    jne     .not6
    KD      rdi, gemv_q6k
.not6:
    cmp     dword [rbx + SEG_TYPE], GGML_Q5_K
    jne     .not5
    KD      rdi, gemv_q5k
.not5:
    cmp     dword [rbx + SEG_TYPE], GGML_IQ4_XS
    jne     .noti
    KD      rdi, gemv_iq4xs
.noti:
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    mov     [rax + 16], r12
    mov     [rax + 24], r13
    mov     ecx, [rbx + SEG_K]
    mov     [rax + 36], ecx
    shr     ecx, 10
    mov     [rax + 32], ecx
    mov     [rax + 40], r14d
    mov     r8, [rbx + SEG_VA]
    mov     [rax + 0], r8                   ; q / Q / QL
    mov     r9d, [rbx + SEG_N]
    mov     ecx, [rbx + SEG_K]
    imul    r9, rcx                         ; N*K
    cmp     dword [rbx + SEG_TYPE], GGML_Q8_0
    jne     .k
    add     r8, r9
    mov     [rax + 8], r8                   ; Q8_0: scales after the quants
    jmp     .out
.k:
    mov     r10, r9
    shr     r10, 1
    add     r8, r10                         ; region 2 = base + N*K/2
    mov     [rax + 8], r8
    cmp     dword [rbx + SEG_TYPE], GGML_IQ4_XS
    jne     .notiq
    mov     r10, r9
    shr     r10, 5
    add     r8, r10
    mov     [rax + 48], r8                  ; IQ4_XS D = SC + N*K/32
    jmp     .out
.notiq:
    cmp     dword [rbx + SEG_TYPE], GGML_Q4_K
    jne     .q56
    mov     r10, r9
    shr     r10, 4
    add     r8, r10
    mov     [rax + 48], r8                  ; Q4_K D = S + N*K/16
    jmp     .out
.q56:
    cmp     dword [rbx + SEG_TYPE], GGML_Q5_K
    jne     .q6
    mov     r10, r9
    shr     r10, 3
    add     r8, r10
    mov     [rax + 48], r8                  ; Q5_K S = QH + N*K/8
    mov     r10, r9
    shr     r10, 4
    add     r8, r10
    mov     [rax + 56], r8                  ; D = S + N*K/16
    jmp     .out
.q6:
    mov     r10, r9
    shr     r10, 2
    add     r8, r10
    mov     [rax + 48], r8                  ; SC = QH + N*K/4
    mov     r10, r9
    shr     r10, 4
    add     r8, r10
    mov     [rax + 56], r8                  ; D = SC + N*K/16
.out:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; pk_rmsnorm(rdi = x, rsi = w, rdx = out)
pk_rmsnorm:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    KD      rdi, rmsnorm
    mov     esi, 256
    mov     edx, 256
    mov     ecx, 32
    call    pk_add
    mov     [rax + 0], rbx
    mov     [rax + 8], r12
    mov     [rax + 16], r13
    mov     rcx, [g_ctx + CTX_DIM]
    mov     [rax + 24], ecx
    mov     ecx, [g_ctx + CTX_RMS_EPS]
    mov     [rax + 28], ecx
    pop     r13
    pop     r12
    pop     rbx
    ret

; ------------------------------------------------------------- model init ---
; gpu_model_init(rdi = path, rsi = max_seq override (0 = default), edx = gpu index)
; -> rax = 0, or -step
gpu_model_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 184                        ; struct stat + locals
    mov     [rsp + 144], rsi
    mov     [rsp + 152], rdx
    lea     rbx, [g_ctx]
    mov     eax, -20
    cmp     dword [sample_temp], 0          ; GPU top-k sampling is not ported yet
    jne     .fail

    call    sys_openat_ro
    mov     r12, rax
    mov     eax, -21
    test    r12, r12
    js      .fail
    mov     rdi, r12
    mov     rsi, rsp
    call    sys_fstat
    mov     r13, [rsp + STAT_ST_SIZE]
    mov     rdi, r13
    mov     rsi, r12
    call    sys_mmap_file
    mov     r14, rax
    mov     rdi, r12
    call    sys_close
    mov     eax, -22
    test    r14, r14
    js      .fail
    mov     [rbx + CTX_MMAP_BASE], r14
    mov     [rbx + CTX_MMAP_SIZE], r13
    mov     eax, -23
    cmp     dword [r14], GGUF_MAGIC
    jne     .fail
    mov     rdi, r14
    mov     rsi, r13
    call    gg_parse
    test    eax, eax
    mov     eax, -24
    jnz     .fail

    ; ---- shape checks for the kernels in this pack
    mov     eax, -25
    cmp     qword [rbx + CTX_HEAD_DIM], 128
    jne     .fail
    test    qword [rbx + CTX_DIM], 1023
    jnz     .fail
    test    qword [rbx + CTX_Q_DIM], 1023
    jnz     .fail
    test    qword [rbx + CTX_HIDDEN_DIM], 1023
    jnz     .fail
    test    qword [rbx + CTX_VOCAB_SIZE], 31
    jnz     .fail
    cmp     byte [gg_has_norm], 0
    je      .fail
    cmp     byte [gg_has_bias], 0
    jne     .fail
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     ecx, eax                        ; group size, must be a power of two
    lea     edx, [rcx - 1]
    test    ecx, edx
    mov     eax, -25
    jnz     .fail
    tzcnt   ecx, ecx
    mov     [rsp + 160], rcx                ; log2(group)
    mov     [m_gshift], rcx
    mov     eax, -26
    lea     rdi, [gg_emb]
    call    mat_ok
    jne     .fail
    cmp     dword [gg_tied_embeddings], 0
    jne     .tied_ok
    lea     rdi, [gg_out]
    call    mat_ok
    jne     .fail
.tied_ok:
    cmp     dword [gg_fn + gt.type], GGML_F32
    jne     .fail
    xor     r12d, r12d
.chk_layer:
    cmp     r12, [rbx + CTX_N_LAYERS]
    jae     .chk_done
    imul    r13, r12, GG_LAYER_SLOTS * gt_size
    lea     rax, [gg_layer_tensors]
    add     r13, rax
    mov     r14d, GG_Q
.chk_mat:
    imul    rdi, r14, gt_size
    add     rdi, r13
    call    mat_ok
    mov     eax, -26
    jne     .fail
    inc     r14d
    cmp     r14d, GG_DOWN
    jbe     .chk_mat
    mov     r14d, GG_IN
.chk_vec:
    imul    rdi, r14, gt_size
    add     rdi, r13
    cmp     dword [rdi + gt.type], GGML_F32
    jne     .fail
    inc     r14d
    cmp     r14d, GG_POST
    jbe     .chk_vec
    inc     r12
    jmp     .chk_layer
.chk_done:

    ; ---- context length: override, else DEFAULT_SEQ; capped by the file and LDS
    mov     rax, [rsp + 144]
    test    rax, rax
    jnz     .seq_set
    mov     eax, DEFAULT_SEQ
.seq_set:
    cmp     rax, [rbx + CTX_MAX_SEQ]
    cmova   rax, [rbx + CTX_MAX_SEQ]
    mov     ecx, MAX_SEQ_LDS
    cmp     rax, rcx
    cmova   rax, rcx
    and     rax, -8
    mov     ecx, 8
    cmp     rax, rcx
    cmovb   rax, rcx
    mov     [rbx + CTX_MAX_SEQ], rax

    ; ---- prompt / generation arrays (as the NVIDIA backend lays them out)
    mov     rdi, [rbx + CTX_MAX_SEQ]
    lea     rdi, [rdi * 8 + 4096]
    mov     [rbx + CTX_ARENA_SIZE], rdi
    call    sys_mmap_anon
    test    rax, rax
    mov     ecx, -27
    js      .fail_ecx
    mov     [rbx + CTX_ARENA_BASE], rax
    mov     [rbx + CTX_BUF_PROMPT], rax
    mov     rcx, [rbx + CTX_MAX_SEQ]
    lea     rax, [rax + rcx * 4]
    mov     [rbx + CTX_BUF_GEN], rax
    mov     dword [rbx + CTX_FP16_SCALES], 1
    mov     dword [rbx + CTX_SCALE_SHIFT], 4

    ; ---- GPU
    mov     rdi, [rsp + 152]
    call    kfd_init
    test    rax, rax
    js      .fail_kfd
    mov     edi, rk_end - rk_start
    mov     esi, KA_HOST | KA_EXEC
    call    valloc
    mov     ecx, -30
    js      .fail_ecx
    mov     [m_code], rax
    mov     rdi, rax
    lea     rsi, [rk_start]
    mov     ecx, rk_end - rk_start
    rep     movsb
    mov     edi, STAGE_BYTES
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -31
    js      .fail_ecx
    mov     [m_stage], rax
    mov     edi, 4096
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -32
    js      .fail_ecx
    mov     [m_P], rax
    lea     rdi, [rk_start]                 ; run the kernels from VRAM
    mov     esi, rk_end - rk_start
    mov     edx, KA_EXEC
    call    to_vram
    mov     ecx, -30
    test    rax, rax
    js      .fail_ecx
    mov     [m_code], rax
    mov     edi, MAX_PKTS * KA_SLOT
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -33
    js      .fail_ecx
    mov     [m_karg], rax

    ; GTT page for x: the CPU writes the embedding (or the CPU layers' output)
    ; here and the chain's first packet copies it into VRAM
    mov     rdi, [rbx + CTX_DIM]
    shl     rdi, 2
    add     rdi, 4095
    and     rdi, -4096
    mov     esi, KA_HOST
    call    valloc
    mov     ecx, -40
    js      .fail_ecx
    mov     [m_xfer], rax

    ; ---- placement: how many trailing layers live on the GPU
    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 10
    mov     [rsp + 168], rax                ; K + V bytes of one GPU layer
    lea     rdi, [gg_out]
    cmp     dword [gg_tied_embeddings], 0
    je      .head_sz
    lea     rdi, [gg_emb]
.head_sz:
    call    gt_bytes
    mov     r13, rax                        ; LM head
    mov     rax, [rbx + CTX_VOCAB_SIZE]
    lea     r13, [r13 + rax * 4 + (8 << 20)] ; + logits + activations, norms, code
    call    free_vram                       ; min(KFD available, device total - device used)
    mov     [rsp + 176], rax
    sub     rax, VRAM_RESERVE
    jbe     .fit_zero
    sub     rax, r13
    jbe     .fit_zero
    mov     r13, rax                        ; budget for layers
    mov     r12, [rbx + CTX_N_LAYERS]       ; first GPU layer so far
.fit_lp:                                    ; take layers from the last one down
    test    r12, r12
    jz      .fit_done
    lea     rdi, [r12 - 1]
    call    layer_bytes
    add     rax, [rsp + 168]
    cmp     rax, r13
    ja      .fit_done
    sub     r13, rax
    dec     r12
    jmp     .fit_lp
.fit_done:
    mov     rax, [rbx + CTX_N_LAYERS]
    sub     rax, r12
    jmp     .fit_have
.fit_zero:
    xor     eax, eax
.fit_have:
    push    rax
    lea     rdi, [msg_free]
    call    kfd_eputs
    mov     rdi, [rsp + 176 + 8]
    shr     rdi, 20
    call    kfd_eputu
    lea     rdi, [msg_nl]
    call    kfd_eputs
    pop     rax
    mov     rcx, [rbx + CTX_N_LAYERS]
    cmp     rax, rcx
    cmova   rax, rcx
    sub     rcx, rax
    mov     [m_ncpu], rcx
    test    rcx, rcx
    jz      .cpu_setup_done
.no_fit:
    lea     rdi, [msg_nofit]
    call    kfd_eputs
    mov     ecx, -41
    jmp     .fail_ecx
.cpu_setup_done:

    ; ---- LM head: the tied embedding table or output.weight (the CPU embeds)
    lea     rax, [gg_out]
    cmp     dword [gg_tied_embeddings], 0
    je      .head_gt
    lea     rax, [gg_emb]
.head_gt:
    mov     [rsp + 0], rax
    mov     qword [rsp + 8], 0
    lea     rdi, [m_headlin]
    mov     rsi, rsp
    call    up_linear
    mov     ecx, -35
    test    rax, rax
    js      .fail_ecx

    ; ---- per-layer matrices: q|k|v, o, gate|up, down
    mov     r12, [m_ncpu]
.layer:
    cmp     r12, [rbx + CTX_N_LAYERS]
    jae     .layers_done
    imul    r13, r12, GG_LAYER_SLOTS * gt_size
    lea     rax, [gg_layer_tensors]
    add     r13, rax
    imul    r14, r12, 4 * LIN_SIZE
    lea     rax, [m_lin]
    add     r14, rax
%macro UPLIN 4                          ; linear index, slot, slot|0, slot|0
    lea     rax, [r13 + %2 * gt_size]
    mov     [rsp + 0], rax
%if %3 >= 0
    lea     rax, [r13 + %3 * gt_size]
    mov     [rsp + 8], rax
%else
    mov     qword [rsp + 8], 0
%endif
%if %4 >= 0
    lea     rax, [r13 + %4 * gt_size]
    mov     [rsp + 16], rax
%else
    mov     qword [rsp + 16], 0
%endif
    mov     qword [rsp + 24], 0
    lea     rdi, [r14 + %1 * LIN_SIZE]
    mov     rsi, rsp
    call    up_linear
    test    rax, rax
    js      .fail_up
%endmacro
    UPLIN   0, GG_Q, GG_K, GG_V
    UPLIN   1, GG_O, -1, -1
    UPLIN   2, GG_GATE, GG_UP, -1
    UPLIN   3, GG_DOWN, -1, -1
    inc     r12
    jmp     .layer
.layers_done:

    ; ---- norms: per layer [in dim | post dim | qn 128 | kn 128], then final dim
    mov     r14, [rbx + CTX_DIM]
    lea     r14, [r14 * 8 + 1024]           ; layer stride bytes
    mov     [rsp + 168], r14
    mov     rax, r14
    imul    rax, [rbx + CTX_N_LAYERS]
    mov     rcx, [rbx + CTX_DIM]
    lea     rax, [rax + rcx * 4 + 1023]
    and     rax, -1024
    mov     [rsp + 176], rax                ; total, 1 KiB-granular
    mov     ecx, -37
    cmp     rax, STAGE_HALF
    ja      .fail_ecx
    mov     rdi, rax
    mov     esi, KA_VRAM
    call    valloc
    mov     ecx, -37
    js      .fail_ecx
    mov     [m_norms], rax
    xor     r12d, r12d
    mov     r15, [m_stage]
.norm_layer:
    cmp     r12, [rbx + CTX_N_LAYERS]
    jae     .norm_final
    imul    r13, r12, GG_LAYER_SLOTS * gt_size
    lea     rax, [gg_layer_tensors]
    add     r13, rax
    mov     rdi, r15
    mov     rsi, [r13 + GG_IN * gt_size + gt.src]
    mov     rcx, [rbx + CTX_DIM]
    rep     movsd
    mov     rsi, [r13 + GG_POST * gt_size + gt.src]
    mov     rcx, [rbx + CTX_DIM]
    rep     movsd
    mov     rsi, [r13 + GG_QN * gt_size + gt.src]
    mov     ecx, 128
    rep     movsd
    mov     rsi, [r13 + GG_KN * gt_size + gt.src]
    mov     ecx, 128
    rep     movsd
    add     r15, [rsp + 168]
    inc     r12
    jmp     .norm_layer
.norm_final:
    mov     rdi, r15
    mov     rsi, [gg_fn + gt.src]
    mov     rcx, [rbx + CTX_DIM]
    rep     movsd
    sfence
    mov     rdi, [m_norms]
    xor     esi, esi
    mov     rdx, [rsp + 176]
    call    stage_copy
    mov     ecx, -37
    test    rax, rax
    js      .fail_ecx

    ; ---- activations
    xor     r14d, r14d
%macro ACT 2                            ; slot, bytes expression in rax
    mov     [%1], r14
    add     r14, rax
    add     r14, 255
    and     r14, -256
%endmacro
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    ACT     a_x, 0
    ACT     a_xn, 0
    mov     rax, [rbx + CTX_Q_DIM]
    mov     rcx, [rbx + CTX_KV_DIM]
    lea     rax, [rax + rcx * 2]
    shl     rax, 2
    ACT     a_qkv, 0
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    ACT     a_att, 0
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 3
    ACT     a_gu, 0
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 2
    ACT     a_h, 0
    mov     rax, [rbx + CTX_VOCAB_SIZE]
    shl     rax, 2
    ACT     a_logits, 0
    mov     eax, ARGMAX_GROUPS * 4
    ACT     a_pv, 0
    ACT     a_pi, 0
    mov     rdi, r14
    mov     esi, KA_VRAM
    call    valloc
    mov     ecx, -38
    js      .fail_ecx
    mov     [m_act], rax
    lea     rcx, [a_x]
    lea     rdx, [a_pi + 8]
.act_rebase:
    add     [rcx], rax
    add     rcx, 8
    cmp     rcx, rdx
    jb      .act_rebase

    ; ---- KV cache: per layer K block then V block, [kvh][max_seq][128] f32
    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 9
    mov     [m_kv_head], rax
    add     rax, rax
    mov     rcx, [rbx + CTX_N_LAYERS]
    sub     rcx, [m_ncpu]
    imul    rax, rcx
    mov     ecx, 4096
    cmp     rax, rcx
    cmovb   rax, rcx                        ; no GPU layers: keep a stub block
    mov     rdi, rax
    mov     esi, KA_VRAM
    call    valloc
    mov     ecx, -39
    js      .fail_ecx
    mov     [m_kv], rax

    ; ---- RoPE inverse frequencies
    lea     rdi, [m_invf]
    mov     esi, 128
    vmovss  xmm0, [rbx + CTX_ROPE_THETA]
    call    init_rope_freqs

    ; ---- bake the decode chain: x arrives through the GTT transfer page
    mov     qword [m_npk], 0
    KD      rdi, copy
    mov     rsi, [rbx + CTX_DIM]
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    mov     rcx, [m_xfer]
    mov     [rax + 0], rcx
    mov     rcx, [a_x]
    mov     [rax + 8], rcx
    mov     r12, [m_ncpu]
.bake_layer:
    cmp     r12, [rbx + CTX_N_LAYERS]
    jae     .bake_tail
    mov     r13, [rsp + 168]
    imul    r13, r12
    add     r13, [m_norms]                  ; this layer's norms
    mov     r14, [m_kv_head]
    lea     r14, [r14 * 2]
    mov     rax, r12
    sub     rax, [m_ncpu]
    imul    r14, rax
    add     r14, [m_kv]                     ; this layer's K block (V follows)
    imul    r15, r12, 4 * LIN_SIZE
    lea     rax, [m_lin]
    add     r15, rax                        ; this layer's linears
    ; attn rmsnorm
    mov     rdi, [a_x]
    mov     rsi, r13
    mov     rdx, [a_xn]
    call    pk_rmsnorm
    ; qkv projection
    mov     rdi, r15
    mov     rsi, [a_xn]
    mov     rdx, [a_qkv]
    xor     ecx, ecx
    call    pk_linear
    ; qk norm + rope + kv append
    KD      rdi, qkrope
    mov     rsi, [rbx + CTX_N_HEADS]
    mov     rax, [rbx + CTX_N_KV_HEADS]
    lea     rsi, [rsi + rax * 2]
    shl     esi, 7
    mov     edx, 128
    mov     ecx, 528
    call    pk_add
    mov     rcx, [a_qkv]
    mov     [rax + 0], rcx
    mov     rcx, [rbx + CTX_DIM]
    lea     rcx, [r13 + rcx * 8]
    mov     [rax + 8], rcx                  ; q norm
    add     rcx, 512
    mov     [rax + 16], rcx                 ; k norm
    mov     rcx, [m_P]
    mov     [rax + 24], rcx
    mov     [rax + 32], r14
    mov     rcx, r14
    add     rcx, [m_kv_head]
    mov     [rax + 40], rcx
    mov     rcx, [rbx + CTX_N_HEADS]
    mov     [rax + 48], ecx
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    mov     [rax + 52], ecx
    mov     ecx, [rbx + CTX_RMS_EPS]
    mov     [rax + 56], ecx
    mov     rcx, [rbx + CTX_MAX_SEQ]
    mov     [rax + 60], ecx
    ; attention
    KD      rdi, attn
    mov     rsi, [rbx + CTX_N_HEADS]
    shl     esi, 8
    mov     edx, 256
    mov     rcx, [rbx + CTX_MAX_SEQ]
    lea     rcx, [rcx * 4 + 576]
    call    pk_add
    mov     rcx, [a_qkv]
    mov     [rax + 0], rcx
    mov     [rax + 8], r14
    mov     rcx, r14
    add     rcx, [m_kv_head]
    mov     [rax + 16], rcx
    mov     rcx, [a_att]
    mov     [rax + 24], rcx
    mov     rcx, [m_P]
    mov     [rax + 32], rcx
    mov     rcx, [rbx + CTX_MAX_SEQ]
    mov     [rax + 40], ecx
    mov     rcx, [rsp + 160]
    mov     [rax + 44], ecx
    mov     ecx, [f_scale128]
    mov     [rax + 48], ecx
    ; o projection, residual add into x
    lea     rdi, [r15 + LIN_SIZE]
    mov     rsi, [a_att]
    mov     rdx, [a_x]
    mov     ecx, 1
    call    pk_linear
    ; ffn rmsnorm
    mov     rdi, [a_x]
    mov     rsi, [rbx + CTX_DIM]
    lea     rsi, [r13 + rsi * 4]
    mov     rdx, [a_xn]
    call    pk_rmsnorm
    ; gate|up
    lea     rdi, [r15 + 2 * LIN_SIZE]
    mov     rsi, [a_xn]
    mov     rdx, [a_gu]
    xor     ecx, ecx
    call    pk_linear
    ; swiglu
    KD      rdi, swiglu
    mov     rsi, [rbx + CTX_HIDDEN_DIM]
    mov     edx, 256
    xor     ecx, ecx
    call    pk_add
    mov     rcx, [a_gu]
    mov     [rax + 0], rcx
    mov     rcx, [a_h]
    mov     [rax + 8], rcx
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    mov     [rax + 16], ecx
    ; down, residual add into x
    lea     rdi, [r15 + 3 * LIN_SIZE]
    mov     rsi, [a_h]
    mov     rdx, [a_x]
    mov     ecx, 1
    call    pk_linear
    inc     r12
    jmp     .bake_layer

.bake_tail:
    mov     rax, [m_npk]
    mov     [m_npk_body], rax
    ; final norm (stored after the last layer's block)
    mov     rsi, [rsp + 168]
    imul    rsi, [rbx + CTX_N_LAYERS]
    add     rsi, [m_norms]
    mov     rdi, [a_x]
    mov     rdx, [a_xn]
    call    pk_rmsnorm
    ; LM head
    lea     rdi, [m_headlin]
    mov     rsi, [a_xn]
    mov     rdx, [a_logits]
    xor     ecx, ecx
    call    pk_linear
    ; argmax: logits -> ARGMAX_GROUPS partials -> P
    KD      rdi, argmax
    mov     esi, ARGMAX_GROUPS * 256
    mov     edx, 256
    mov     ecx, 64
    call    pk_add
    mov     rcx, [a_logits]
    mov     [rax + 0], rcx
    mov     rcx, [a_pv]
    mov     [rax + 16], rcx
    mov     rcx, [a_pi]
    mov     [rax + 24], rcx
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     [rax + 32], ecx
    mov     dword [rax + 36], ARGMAX_GROUPS * 256
    KD      rdi, argmax
    mov     esi, 256
    mov     edx, 256
    mov     ecx, 64
    call    pk_add
    mov     rcx, [a_pv]
    mov     [rax + 0], rcx
    mov     rcx, [a_pi]
    mov     [rax + 8], rcx
    mov     rcx, [m_P]
    lea     rdx, [rcx + P_RES_V]
    mov     [rax + 16], rdx
    lea     rdx, [rcx + P_RES_I]
    mov     [rax + 24], rdx
    mov     dword [rax + 32], ARGMAX_GROUPS
    mov     dword [rax + 36], 256
    mov     rax, [m_npk]
    mov     [g_gmod + GMOD_NUM_PKTS], eax
    call    kargs_to_vram
    mov     ecx, -33
    test    rax, rax
    js      .fail_ecx

    ; ---- report
    lea     rdi, [msg_rdna2]
    call    kfd_eputs
    lea     rdi, [msg_seq]
    call    kfd_eputs
    mov     rdi, [rbx + CTX_MAX_SEQ]
    call    kfd_eputu
    lea     rdi, [msg_wmb]
    call    kfd_eputs
    mov     rdi, [m_wbytes]
    shr     rdi, 20
    call    kfd_eputu
    lea     rdi, [msg_kvmb]
    call    kfd_eputs
    mov     rdi, [m_kv_head]
    mov     rax, [rbx + CTX_N_LAYERS]
    sub     rax, [m_ncpu]
    imul    rdi, rax
    shr     rdi, 19
    call    kfd_eputu
    lea     rdi, [msg_layers]
    call    kfd_eputs
    mov     rdi, [rbx + CTX_N_LAYERS]
    sub     rdi, [m_ncpu]
    call    kfd_eputu
    lea     rdi, [msg_cpu]
    call    kfd_eputs
    mov     rdi, [m_ncpu]
    call    kfd_eputu
    lea     rdi, [msg_nl]
    call    kfd_eputs
    xor     eax, eax
    jmp     .ret

.fail_up:
    mov     ecx, -35
.fail_ecx:
    mov     eax, ecx
    jmp     .fail
.fail_kfd:
    mov     [g_gpu + 84], eax               ; main prints this as the driver code
    neg     dword [g_gpu + 84]
    mov     eax, -28
.fail:
    movsxd  rax, eax
.ret:
    add     rsp, 184
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ------------------------------------------------------------ decode step ---
; gpu_forward(edi = token, rsi = pos, edx = compute_logits) -> eax = argmax token
gpu_forward:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edx
    mov     rbx, [m_P]
    mov     [rbx + P_TOK], edi
    mov     [rbx + P_POS], esi
    lea     eax, [rsi + 1]
    mov     [rbx + P_N], eax
    lea     rdi, [c_cs]
    lea     rsi, [c_cs + 256]
    lea     rdx, [m_invf]
    mov     ecx, 64
    mov     r8d, [rbx + P_POS]
    call    compute_rope_cs
    lea     rsi, [c_cs]
    lea     rdi, [rbx + P_COS]
    mov     ecx, 128
    rep     movsd                           ; cos | sin are adjacent in P too
    cmp     qword [m_ncpu], 0
    jne     .cpu_part
    mov     edi, [rbx + P_TOK]
    mov     rsi, [m_xfer]
    call    emb_row                         ; x = embedding row, dequantized on the CPU
.cpu_part:
.gpu_only:
    mov     r13, [m_npk_body]
    test    r12d, r12d
    jz      .count
    mov     r13, [m_npk]
.count:
    lea     r14, [m_pkts]
    xor     r15d, r15d
.pk:
    mov     r9d, 0
    test    r15, r15
    jnz     .notfirst
    mov     r9d, KQ_SYSTEM
.notfirst:
    lea     rax, [r15 + 1]
    cmp     rax, r13
    jne     .send
    or      r9d, KQ_SIGNAL | KQ_SYSTEM
.send:
    mov     rdi, [r14 + 0]
    mov     rsi, [r14 + 8]
    mov     edx, [r14 + 16]
    mov     ecx, [r14 + 20]
    mov     r8, [r14 + 24]
    call    kfd_enqueue
    test    rax, rax
    js      .timeout
    add     r14, PK_SIZE
    inc     r15
    cmp     r15, r13
    jb      .pk
    call    kfd_submit
    mov     edi, 10000
    call    kfd_wait
    test    rax, rax
    js      .timeout
    xor     eax, eax
    test    r12d, r12d
    jz      .out
    mov     eax, [rbx + P_RES_I]
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.timeout:
    lea     rdi, [msg_timeout]
    call    kfd_eputs
    mov     eax, SYS_exit_group
    mov     edi, 3
    syscall

; gpu_prefill_batch(rdi = token ids, rsi = n, rdx = first pos, ecx = compute_logits)
; Serial: one decode step per prompt token; logits only for the last one.
gpu_prefill_batch:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14d, ecx
    xor     r15d, r15d
    xor     eax, eax
.tok:
    cmp     r15, r12
    jae     .done
    mov     edi, [rbx + r15 * 4]
    lea     rsi, [r13 + r15]
    xor     edx, edx
    lea     rax, [r15 + 1]
    cmp     rax, r12
    cmove   edx, r14d
    call    gpu_forward
    inc     r15
    jmp     .tok
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

