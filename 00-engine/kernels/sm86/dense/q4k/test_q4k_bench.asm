; ============================================================================
; test_q4k_bench.asm - Pure x86-64 NASM Verification & Benchmark Harness for
;                      Hand-Assembled Ampere SM86 SASS Q4_K / Q6_K Kernels
;
; Zero libc. Zero libcuda.so. Zero nvcc. Zero ptxas.
; Reuses ../nvrm.asm, ../../shared/syscalls.asm, ../../shared/math.asm.
;
; CLI:
;   test_q4k_bench [--gpu N] [--gguf /path/to/model.gguf] [--test-only] [--bench-only]
; Default GPU index: 1.
;
; Features:
;   1. Exact FP64/FP32 CPU reference matching GGML dequantize_row_q4_K & q6_K
;   2. Full parity suite across ALL 11 kernels (embed, GEMV 1w/4w, SwiGLU,
;      indexed MoE, and HMMA.16816 Tensor Core prefill B=16,32,73,128,512)
;   3. Real GGUF v3 tensor parity test (parses GGUF header directly in NASM,
;      loads real Q4_K and Q6_K tensors verbatim to GPU VRAM)
;   4. Chained DEPENDENT_QMD0 throughput benchmarks on RTX 3090:
;      - Decode GEMV GB/s on Qwen3-8B / 14B / 32B shapes
;      - Batched Tensor Core prefill TFLOP/s at B=32, 128, 512
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "nvrm_consts.inc"

extern g_gpu
extern gpu_init
extern gpu_alloc
extern gpu_submit_compute
extern gpu_wait_u64
extern gpu_fill_qmd_base
%ifdef SASS_SM120
extern gpu_qmd_to_v5
%endif
extern gpu_dma_copy
extern sys_print_hex64

extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_mmap_file
extern sys_mmap_anon
extern sys_munmap
extern sys_clock_ns
extern sys_exit_group
extern str_eq
extern parse_u64
extern write_cstr
extern write_u64
extern write_f64_2dp
extern exp_f64

extern sass_q4k_kernels_start
extern sass_q4k_kernels_end
extern k_embed_q4_k
extern k_embed_q6_k
extern k_matvec_q4_k
extern k_matvec_q4_k_4w
extern k_matvec_swiglu_q4_k
extern k_matvec_q6_k
extern k_matvec_q6_k_4w
extern k_matvec_q4_k_indexed
extern k_matvec_q6_k_indexed
extern k_gemm_q4_k_hmma_sm86
extern k_gemm_q6_k_hmma_sm86
extern k_gemm_q4_k_imma_sm86, k_gemm_q6_k_imma_sm86
extern k_gemm_q4_k_hmma_64x128, k_gemm_q6_k_hmma_64x128

%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_CONTIG    4
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16

%define Q4K_BLK_BYTES       144
%define Q6K_BLK_BYTES       210

; Control sysmem buffer layout (256 KiB at g_ctrl_va):
;   +0x00000: state_va (256B: [+0]=tok_id, [+16]=batch_B)
;   +0x00100: sem_va (64B)
;   +0x00200: pushbuf_va (256B)
;   +0x00400: cbuf0_va (1024B)
;   +0x00800: qmd_chain_va (up to 64 QMDs * 256B = 16 KiB)
;   +0x05000: expert_ids_va (256B)
;   +0x05100: expert_weights_va (256B)
%define CTRL_STATE_OFF      0x00000
%define CTRL_SEM_OFF        0x00100
%define CTRL_PB_OFF         0x00200
%define CTRL_CBUF0_OFF      0x00400
%define CTRL_CHAIN_OFF      0x00800
%define CTRL_EIDS_OFF       0x05000
%define CTRL_EWTS_OFF       0x05100
%define CTRL_CHAIN5_OFF     0x10000     ; SM120: v05 shadows of the chain (64 x 512 B)

; VRAM workspace sizes:
;   g_vram_w1:   256 MiB (weights 1, covers 25600x5120 Q6_K = 107.5 MB + headroom)
;   g_vram_w2:   128 MiB (weights 2, for SwiGLU w_up)
;   g_vram_x:     64 MiB (activations X[512, 25600] f32 = 52.4 MB)
;   g_vram_y:     64 MiB (outputs Y[512, 25600] f32 = 52.4 MB)
;   g_stage_va:   32 MiB (sysmem staging for DMA upload/readback)
%define VRAM_W1_BYTES       (256 << 20)
%define VRAM_W2_BYTES       (128 << 20)
%define VRAM_X_BYTES        (64 << 20)
%define VRAM_Y_BYTES        (64 << 20)
%define STAGE_BYTES         (32 << 20)

; CPU host scratch sizes:
%define HOST_W_BYTES        (32 << 20)
%define HOST_X_BYTES        (8 << 20)
%define HOST_Y_BYTES        (8 << 20)
%define HOST_REF_BYTES      (8 << 20)
%define HOST_DEQ_BYTES      (1 << 20)

section .rodata
align 8
d_zero:         dq 0.0
d_one:          dq 1.0
d_1e6:          dq 1000000.0
d_1e9:          dq 1000000000.0
d_1e12:         dq 1000000000000.0
d_half:         dq 0.5
d_eps_rel:      dq 0.0001
d_tol_exact:    dq 0.00001
d_tol_gemv:     dq 0.001
d_tol_hmma:     dq 0.005
d_abs_mask:     dq 0x7fffffffffffffff
d_prng_scale:   dq 0.0000000004656612873077392578125  ; 1.0 / 2^31
d_f16_d_scale:  dq 0.015
d_f16_dm_scale: dq 0.010

arg_gpu:        db "--gpu", 0
arg_gguf:       db "--gguf", 0
arg_test_only:  db "--test-only", 0
arg_bench_only: db "--bench-only", 0

msg_banner:     db "=== Pure NASM + Hand-Assembled SM86 SASS Q4_K / Q6_K Kernel Suite ===", 10, 0
msg_gpu_init:   db "[..] Initializing GPU ", 0
%ifdef SASS_SM120
msg_init_ok:    db " -> OK (NVRM/UVM + Compute 0xCEC0 + Copy 0xCAB5, SM120 SASS code ", 0
%else
msg_init_ok:    db " -> OK (NVRM/UVM + Compute 0xC7C0 + Copy 0xC7B5, SASS code ", 0
%endif
msg_bytes_nl:   db " bytes)", 10, 0
msg_init_fail:  db "[FAIL] gpu_init failed step=", 0
msg_rmstat:     db " rmStatus=", 0
msg_alloc_fail: db "[FAIL] GPU/host memory allocation failed", 10, 0
msg_nl:         db 10, 0

msg_sec_syn:    db 10, "--- [1] Synthetic Numerical Parity Tests (All 11 Kernels vs GGML FP64 Ref) ---", 10, 0
msg_sec_gguf:   db 10, "--- [2] Real GGUF Tensor Parity Tests ---", 10, 0
msg_sec_dec:    db 10, "--- [3] RTX 3090 Decode GEMV Bandwidth Benchmarks (GB/s) ---", 10, 0
msg_sec_pref:   db 10, "--- [4] RTX 3090 Tensor Core HMMA Prefill Benchmarks (TFLOP/s) ---", 10, 0

msg_pass:       db "[PASS] ", 0
msg_fail:       db "[FAIL] ", 0
msg_err_abs:    db " | max_abs=", 0
msg_err_rel:    db " rel_l2=", 0
msg_summary:    db 10, "=== PARITY SUMMARY: ", 0
msg_passed_of:  db " passed, ", 0
msg_failed_nl:  db " failed ===", 10, 0

msg_gguf_open:  db "[..] Loading GGUF: ", 0
msg_gguf_err:   db "[WARN] Failed to open/parse GGUF file", 10, 0
msg_gguf_q4:    db "[OK] Found real Q4_K tensor: K=", 0
msg_gguf_q6:    db "[OK] Found real Q6_K tensor: K=", 0
msg_gguf_m:     db " M=", 0
msg_gguf_off:   db " file_off=", 0

; Test names
t_emb_q4:       db "k_embed_q4_k            (dim=1024, tok=7)            ", 0
t_emb_q6:       db "k_embed_q6_k            (dim=768,  tok=5, 210B odd)  ", 0
t_mv_q4_0:      db "k_matvec_q4_k           (M=131, K=1024, res=0)       ", 0
t_mv_q4_1:      db "k_matvec_q4_k           (M=131, K=1024, res=1)       ", 0
t_mv_q4_4w_s:   db "k_matvec_q4_k_4w        (M=128, K=768,  nblk=3<4)    ", 0
t_mv_q4_4w_l:   db "k_matvec_q4_k_4w        (M=128, K=1536, res=1)       ", 0
t_swiglu_q4:    db "k_matvec_swiglu_q4_k    (M=128, K=1024)              ", 0
t_mv_q6_0:      db "k_matvec_q6_k           (M=131, K=768,  res=0, odd)  ", 0
t_mv_q6_1:      db "k_matvec_q6_k           (M=131, K=768,  res=1, odd)  ", 0
t_mv_q6_4w_s:   db "k_matvec_q6_k_4w        (M=128, K=768,  nblk=3<4)    ", 0
t_mv_q6_4w_l:   db "k_matvec_q6_k_4w        (M=128, K=1536, res=1)       ", 0
t_idx_q4:       db "k_matvec_q4_k_indexed   (E=8,id=5,M=128,K=1024,w+r)  ", 0
t_idx_q6:       db "k_matvec_q6_k_indexed   (E=8,id=6,M=128,K=768, w+r)  ", 0
t_imma4: db "k_gemm_q4_k_imma_sm86    (B=73,  M=192, K=768, res=1) ", 0
t_imma6: db "k_gemm_q6_k_imma_sm86    (B=73,  M=192, K=768, res=1) ", 0
t_gemm_q4_16:   db "k_gemm_q4_k_hmma_sm86   (B=16,  M=192, K=768, res=0) ", 0
t_gemm_q4_32:   db "k_gemm_q4_k_hmma_sm86   (B=32,  M=192, K=768, res=0) ", 0
t_gemm_q4_73:   db "k_gemm_q4_k_hmma_64x128   (B=73,  M=192, K=768, res=1) ", 0
t_gemm_q4_128:  db "k_gemm_q4_k_hmma_64x128   (B=128, M=192, K=768, res=0) ", 0
t_gemm_q4_512:  db "k_gemm_q4_k_hmma_64x128   (B=512, M=192, K=768, res=0) ", 0
t_gemm_q6_16:   db "k_gemm_q6_k_hmma_sm86   (B=16,  M=192, K=768, res=0) ", 0
t_gemm_q6_32:   db "k_gemm_q6_k_hmma_sm86   (B=32,  M=192, K=768, res=0) ", 0
t_gemm_q6_73:   db "k_gemm_q6_k_hmma_64x128   (B=73,  M=192, K=768, res=1) ", 0
t_gemm_q6_128:  db "k_gemm_q6_k_hmma_64x128   (B=128, M=192, K=768, res=0) ", 0
t_gemm_q6_512:  db "k_gemm_q6_k_hmma_64x128   (B=512, M=192, K=768, res=0) ", 0

t_real_emb_q4:  db "GGUF real k_embed_q4_k                               ", 0
t_real_mv_q4:   db "GGUF real k_matvec_q4_k     (M=128)                  ", 0
t_real_mv4_q4:  db "GGUF real k_matvec_q4_k_4w  (M=128)                  ", 0
t_real_gm_q4:   db "GGUF real k_gemm_q4_k_hmma  (B=32, M=128)            ", 0
t_real_emb_q6:  db "GGUF real k_embed_q6_k                               ", 0
t_real_mv_q6:   db "GGUF real k_matvec_q6_k     (M=128)                  ", 0
t_real_mv4_q6:  db "GGUF real k_matvec_q6_k_4w  (M=128)                  ", 0
t_real_gm_q6:   db "GGUF real k_gemm_q6_k_hmma  (B=32, M=128)            ", 0

; Benchmark labels
msg_hdr_dec:    db "Kernel                | Shape (M x K)    | Time (us) | Eff BW (GB/s)", 10
                db "----------------------+------------------+-----------+--------------", 10, 0
msg_hdr_pref:   db "Kernel                | Shape (B x M x K)      | Time (ms) | Eff TFLOP/s", 10
                db "----------------------+------------------------+-----------+------------", 10, 0
lbl_q4_1w:      db "k_matvec_q4_k         | ", 0
lbl_q4_4w:      db "k_matvec_q4_k_4w      | ", 0
lbl_q4_sw:      db "k_matvec_swiglu_q4_k  | ", 0
lbl_q6_1w:      db "k_matvec_q6_k         | ", 0
lbl_q6_4w:      db "k_matvec_q6_k_4w      | ", 0
lbl_wide4:      db "k_gemm_q4_k_hmma_64x128 | ", 0
lbl_wide6:      db "k_gemm_q6_k_hmma_64x128 | ", 0
lbl_imma4:      db "k_gemm_q4_k_imma_sm86 | ", 0
lbl_imma6:      db "k_gemm_q6_k_imma_sm86 | ", 0
lbl_gm_q4:      db "k_gemm_q4_k_hmma_sm86 | ", 0
lbl_gm_q6:      db "k_gemm_q6_k_hmma_sm86 | ", 0
msg_x:          db "x", 0
msg_pipe_sp:    db " | ", 0
msg_tab_sp:     db "  ", 0
msg_us_sep:     db " us | ", 0
msg_ms_sep:     db " ms | ", 0
msg_gbs:        db " GB/s", 10, 0
msg_tflops:     db " TFLOP/s", 10, 0

; Benchmark shape table: pairs of (M, K) for Qwen3-8B / 14B / 32B
align 8
bench_shapes:
    dq 4096,  4096      ; Qwen3-8B  Q/O
    dq 12288, 4096      ; Qwen3-8B  Gate/Up
    dq 4096,  12288     ; Qwen3-8B  Down
    dq 5120,  5120      ; Qwen3-14B/32B Q/O
    dq 17408, 5120      ; Qwen3-14B Gate/Up
    dq 5120,  17408     ; Qwen3-14B Down
    dq 25600, 5120      ; Qwen3-32B Gate/Up
    dq 5120,  25600     ; Qwen3-32B Down
%define NUM_BENCH_SHAPES 8

bench_batches:
    dq 32, 128, 512
%define NUM_BENCH_BATCHES 3

; GGUF scalar type byte sizes (indices 0..12)
gguf_val_sizes:
    dq 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8

section .bss
alignb 64
g_gpu_idx:      resq 1
g_gguf_path:    resq 1
g_run_tests:    resq 1
g_run_bench:    resq 1
g_pass_cnt:     resq 1
g_fail_cnt:     resq 1
g_rng_state:    resq 1

; GPU VAs
g_code_va:      resq 1
g_ctrl_va:      resq 1
g_stage_va:     resq 1
g_vram_w1:      resq 1
g_vram_w2:      resq 1
g_vram_x:       resq 1
g_vram_y:       resq 1

; Host mmap scratch
g_host_w1:      resq 1
g_host_w2:      resq 1
g_host_x:       resq 1
g_host_y:       resq 1
g_host_y_init:  resq 1
g_host_ref:     resq 1
g_host_deq:     resq 1

; Error stats output
g_max_abs:      resq 1      ; f64
g_rel_l2:       resq 1      ; f64

; GGUF discovered tensors
g_gguf_base:    resq 1
g_gguf_size:    resq 1
g_gguf_q4_ptr:  resq 1
g_gguf_q4_k:    resq 1
g_gguf_q4_m:    resq 1
g_gguf_q6_ptr:  resq 1
g_gguf_q6_k:    resq 1
g_gguf_q6_m:    resq 1
g_stat_buf:     resb STAT_SIZE

section .text
global _start

; ============================================================================
; Formatting helpers
; ============================================================================

; print_str(rdi = cstr)
print_str:
    mov     rsi, rdi
    mov     edi, 1
    jmp     write_cstr

; print_u64(rdi = val)
print_u64:
    mov     rsi, rdi
    mov     edi, 1
    jmp     write_u64

; print_f64_2dp(xmm0 = val)
print_f64_2dp:
    mov     edi, 1
    jmp     write_f64_2dp

; print_f64_6dp(xmm0 = non-negative double) -> prints "0.000000"
print_f64_6dp:
    push    rbx
    push    r12
    sub     rsp, 24
    vmulsd  xmm0, xmm0, [rel d_1e6]
    vaddsd  xmm0, xmm0, [rel d_half]
    vcvttsd2si rax, xmm0
    test    rax, rax
    jns     .pos
    xor     eax, eax
.pos:
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx                         ; rax = int, rdx = frac (0..999999)
    mov     r12, rdx
    mov     rdi, rax
    call    print_u64
    mov     byte [rsp], '.'
    mov     rax, r12
    mov     rcx, 6
    lea     rbx, [rsp + 6]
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
    mov     edx, 7
    mov     eax, SYS_write
    syscall
    add     rsp, 24
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Deterministic xorshift64* PRNG
; ============================================================================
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

; rng_f32_sym() -> xmm0 in roughly [-1.5, +1.5] (sum of 3 uniforms)
rng_f32_sym:
    sub     rsp, 24
    call    rng_u64
    movsxd  rdx, eax                    ; signed int32 in [-2^31, 2^31-1]
    vcvtsi2sd xmm0, xmm0, rdx
    shr     rax, 32
    movsxd  rdx, eax
    vcvtsi2sd xmm1, xmm1, rdx
    vaddsd  xmm0, xmm0, xmm1
    vmulsd  xmm0, xmm0, [rel d_prng_scale]
    vcvtsd2ss xmm0, xmm0, xmm0
    add     rsp, 24
    ret

; ============================================================================
; Exact IEEE-754 FP16 <-> FP32 Scalar Conversions (zero F16C assumption)
; ============================================================================

; f16_to_f32(edi = uint16 h) -> xmm0 (float32)
f16_to_f32:
    mov     eax, edi
    and     eax, 0x8000
    shl     eax, 16                     ; sign bit in bit 31
    mov     ecx, edi
    shr     ecx, 10
    and     ecx, 0x1f                   ; exp (0..31)
    mov     edx, edi
    and     edx, 0x3ff                  ; mant (0..1023)
    test    ecx, ecx
    jz      .zero_or_sub
    cmp     ecx, 31
    je      .inf_nan
    ; Normal: f32_exp = ecx + (127 - 15) = ecx + 112
    add     ecx, 112
    shl     ecx, 23
    shl     edx, 13
    or      eax, ecx
    or      eax, edx
    vmovd   xmm0, eax
    ret
.zero_or_sub:
    test    edx, edx
    jz      .ret_bits                   ; +-0.0
    ; Subnormal: normalize edx until bit 10 is set
    mov     ecx, 113                    ; 127 - 14
.norm_lp:
    test    edx, 0x400
    jnz     .norm_done
    shl     edx, 1
    dec     ecx
    jmp     .norm_lp
.norm_done:
    and     edx, 0x3ff
    shl     ecx, 23
    shl     edx, 13
    or      eax, ecx
    or      eax, edx
    vmovd   xmm0, eax
    ret
.inf_nan:
    or      eax, 0x7f800000
    shl     edx, 13
    or      eax, edx
.ret_bits:
    vmovd   xmm0, eax
    ret

; f32_to_f16_simple(xmm0 = positive normal float32) -> ax (uint16)
; Used only for generating synthetic d/dmin in [0.001, 0.05]
f32_to_f16_simple:
    vmovd   eax, xmm0
    mov     edx, eax
    and     edx, 0x80000000
    shr     edx, 16                     ; sign bit
    mov     ecx, eax
    shr     ecx, 23
    and     ecx, 0xff                   ; f32 exp
    sub     ecx, 112
    cmp     ecx, 1
    jl      .under
    cmp     ecx, 30
    jg      .over
    shl     ecx, 10
    shr     eax, 13
    and     eax, 0x3ff
    or      eax, ecx
    or      eax, edx
    ret
.under:
    mov     eax, edx
    ret
.over:
    mov     eax, edx
    or      eax, 0x7bff
    ret

; ============================================================================
; Exact GGML CPU Reference Dequantizers (Bit-Exact Match to ggml-quants.c!)
; ============================================================================

; cpu_dequant_row_q4_k(rdi = const block_q4_K *src, rsi = float *dst, rdx = K)
cpu_dequant_row_q4_k:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    mov     r12, rdi                    ; cur block ptr
    mov     r13, rsi                    ; dst float ptr
    mov     r14, rdx
    shr     r14, 8                      ; nb = K / 256
.blk_lp:
    test    r14, r14
    jz      .done
    ; d = f16_to_f32(blk->d), dmin = f16_to_f32(blk->dmin)
    movzx   edi, word [r12 + 0]
    call    f16_to_f32
    vmovss  [rsp + 0], xmm0             ; d
    movzx   edi, word [r12 + 2]
    call    f16_to_f32
    vmovss  [rsp + 4], xmm0             ; dmin

    lea     r15, [r12 + 4]              ; scales[12]
    lea     rbx, [r12 + 16]             ; qs[128]
    xor     ebp, ebp                    ; is = 0, 2, 4, 6
.chunk_lp:
    cmp     ebp, 8
    jae     .blk_next

    ; Extract (sc1, m1) for j = is + 0
    mov     eax, ebp
    call    .get_sc_m                   ; eax = sc, edx = m
    vcvtsi2ss xmm0, xmm0, eax
    vmulss  xmm0, xmm0, [rsp + 0]       ; d1 = d * sc1
    vmovss  [rsp + 8], xmm0
    vcvtsi2ss xmm0, xmm0, edx
    vmulss  xmm0, xmm0, [rsp + 4]       ; m1 = dmin * m1
    vmovss  [rsp + 12], xmm0

    ; Extract (sc2, m2) for j = is + 1
    lea     eax, [ebp + 1]
    call    .get_sc_m
    vcvtsi2ss xmm0, xmm0, eax
    vmulss  xmm0, xmm0, [rsp + 0]       ; d2 = d * sc2
    vmovss  [rsp + 16], xmm0
    vcvtsi2ss xmm0, xmm0, edx
    vmulss  xmm0, xmm0, [rsp + 4]       ; m2 = dmin * m2
    vmovss  [rsp + 20], xmm0

    ; Low nibbles: 32 weights
    vmovss  xmm2, [rsp + 8]             ; d1
    vmovss  xmm3, [rsp + 12]            ; m1
    xor     ecx, ecx
.lo_lp:
    movzx   eax, byte [rbx + rcx]
    and     eax, 0x0f
    vcvtsi2ss xmm0, xmm0, eax
    vmulss  xmm0, xmm0, xmm2
    vsubss  xmm0, xmm0, xmm3
    vmovss  [r13 + rcx*4], xmm0
    inc     ecx
    cmp     ecx, 32
    jb      .lo_lp

    ; High nibbles: 32 weights
    vmovss  xmm2, [rsp + 16]            ; d2
    vmovss  xmm3, [rsp + 20]            ; m2
    xor     ecx, ecx
.hi_lp:
    movzx   eax, byte [rbx + rcx]
    shr     eax, 4
    vcvtsi2ss xmm0, xmm0, eax
    vmulss  xmm0, xmm0, xmm2
    vsubss  xmm0, xmm0, xmm3
    vmovss  [r13 + rcx*4 + 128], xmm0
    inc     ecx
    cmp     ecx, 32
    jb      .hi_lp

    add     r13, 256                    ; 64 floats
    add     rbx, 32                     ; next qs chunk
    add     ebp, 2
    jmp     .chunk_lp

.blk_next:
    add     r12, Q4K_BLK_BYTES
    dec     r14
    jmp     .blk_lp

.done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Helper: eax = j (0..7), r15 = scales[12] -> eax = sc, edx = m
.get_sc_m:
    cmp     eax, 4
    jae     .j_ge4
    movzx   edx, byte [r15 + rax + 4]
    and     edx, 63
    movzx   eax, byte [r15 + rax]
    and     eax, 63
    ret
.j_ge4:
    movzx   ecx, byte [r15 + rax + 4]   ; q[j+4]
    movzx   r8d, byte [r15 + rax - 4]   ; q[j-4]
    movzx   r9d, byte [r15 + rax]       ; q[j]
    mov     eax, ecx
    and     eax, 0x0f
    shr     r8d, 6
    shl     r8d, 4
    or      eax, r8d                    ; sc
    mov     edx, ecx
    shr     edx, 4
    shr     r9d, 6
    shl     r9d, 4
    or      edx, r9d                    ; m
    ret

; cpu_dequant_row_q6_k(rdi = const block_q6_K *src, rsi = float *dst, rdx = K)
cpu_dequant_row_q6_k:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r12, rdi                    ; cur block
    mov     r13, rsi                    ; dst
    mov     r14, rdx
    shr     r14, 8                      ; nb = K / 256
.blk_lp:
    test    r14, r14
    jz      .done
    movzx   edi, word [r12 + 208]       ; d
    call    f16_to_f32
    vmovss  [rsp + 0], xmm0             ; d

    lea     rbx, [r12 + 0]              ; ql
    lea     rbp, [r12 + 128]            ; qh
    lea     r15, [r12 + 192]            ; sc
    mov     dword [rsp + 8], 2          ; 2 halves of 128
.half_lp:
    xor     ecx, ecx                    ; l = 0..31
.l_lp:
    mov     r8d, ecx
    shr     r8d, 4                      ; is = l / 16 (0..1)
    movzx   r9d, byte [rbx + rcx]       ; ql[l]
    movzx   r10d, byte [rbx + rcx + 32] ; ql[l+32]
    movzx   r11d, byte [rbp + rcx]      ; qh[l]
    vmovss  xmm4, [rsp + 0]             ; d

    ; q1 -> y[l + 0]
    mov     eax, r9d
    and     eax, 0x0f
    mov     edx, r11d
    and     edx, 3
    shl     edx, 4
    or      eax, edx
    sub     eax, 32
    vcvtsi2ss xmm0, xmm0, eax
    movsx   eax, byte [r15 + r8 + 0]
    vcvtsi2ss xmm1, xmm1, eax
    vmulss  xmm1, xmm1, xmm4
    vmulss  xmm0, xmm0, xmm1
    vmovss  [r13 + rcx*4 + 0], xmm0

    ; q2 -> y[l + 32]
    mov     eax, r10d
    and     eax, 0x0f
    mov     edx, r11d
    shr     edx, 2
    and     edx, 3
    shl     edx, 4
    or      eax, edx
    sub     eax, 32
    vcvtsi2ss xmm0, xmm0, eax
    movsx   eax, byte [r15 + r8 + 2]
    vcvtsi2ss xmm1, xmm1, eax
    vmulss  xmm1, xmm1, xmm4
    vmulss  xmm0, xmm0, xmm1
    vmovss  [r13 + rcx*4 + 128], xmm0

    ; q3 -> y[l + 64]
    mov     eax, r9d
    shr     eax, 4
    mov     edx, r11d
    shr     edx, 4
    and     edx, 3
    shl     edx, 4
    or      eax, edx
    sub     eax, 32
    vcvtsi2ss xmm0, xmm0, eax
    movsx   eax, byte [r15 + r8 + 4]
    vcvtsi2ss xmm1, xmm1, eax
    vmulss  xmm1, xmm1, xmm4
    vmulss  xmm0, xmm0, xmm1
    vmovss  [r13 + rcx*4 + 256], xmm0

    ; q4 -> y[l + 96]
    mov     eax, r10d
    shr     eax, 4
    mov     edx, r11d
    shr     edx, 6
    and     edx, 3
    shl     edx, 4
    or      eax, edx
    sub     eax, 32
    vcvtsi2ss xmm0, xmm0, eax
    movsx   eax, byte [r15 + r8 + 6]
    vcvtsi2ss xmm1, xmm1, eax
    vmulss  xmm1, xmm1, xmm4
    vmulss  xmm0, xmm0, xmm1
    vmovss  [r13 + rcx*4 + 384], xmm0

    inc     ecx
    cmp     ecx, 32
    jb      .l_lp

    add     r13, 512                    ; 128 floats
    add     rbx, 64
    add     rbp, 32
    add     r15, 8
    dec     dword [rsp + 8]
    jnz     .half_lp

    add     r12, Q6K_BLK_BYTES
    dec     r14
    jmp     .blk_lp

.done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Synthetic Weight & Activation Generators
; ============================================================================

; gen_q4k_matrix(rdi = dst, rsi = n_blocks)
; Populates realistic Q4_K blocks exercising all scale bits (0..63), d, dmin, all nibbles!
gen_q4k_matrix:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
.lp:
    test    r13, r13
    jz      .done
    ; d in [0.0001, 0.0151]
    call    rng_u64
    and     eax, 0xffff
    vcvtsi2sd xmm0, xmm0, eax
    mov     ecx, 65536
    vcvtsi2sd xmm1, xmm1, ecx
    vdivsd  xmm0, xmm0, xmm1
    vmulsd  xmm0, xmm0, [rel d_f16_d_scale]
    vaddsd  xmm0, xmm0, [rel d_eps_rel]
    vcvtsd2ss xmm0, xmm0, xmm0
    call    f32_to_f16_simple
    mov     [r12 + 0], ax

    ; dmin in [0.0001, 0.0101]
    call    rng_u64
    and     eax, 0xffff
    vcvtsi2sd xmm0, xmm0, eax
    mov     ecx, 65536
    vcvtsi2sd xmm1, xmm1, ecx
    vdivsd  xmm0, xmm0, xmm1
    vmulsd  xmm0, xmm0, [rel d_f16_dm_scale]
    vaddsd  xmm0, xmm0, [rel d_eps_rel]
    vcvtsd2ss xmm0, xmm0, xmm0
    call    f32_to_f16_simple
    mov     [r12 + 2], ax

    ; Fill scales[12] + qs[128] = 140 bytes with full-entropy random bytes!
    ; (35 dwords at offsets +4..+143)
    lea     rbx, [r12 + 4]
    mov     ecx, 35
.fill_lp:
    push    rcx
    call    rng_u64
    pop     rcx
    mov     [rbx], eax
    add     rbx, 4
    dec     ecx
    jnz     .fill_lp

    add     r12, Q4K_BLK_BYTES
    dec     r13
    jmp     .lp
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; gen_q6k_matrix(rdi = dst, rsi = n_blocks)
gen_q6k_matrix:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
.lp:
    test    r13, r13
    jz      .done
    ; Fill ql[128] + qh[64] + scales[16] = 208 bytes = 26 qwords!
    mov     rbx, r12
    mov     ecx, 26
.fill_lp:
    push    rcx
    call    rng_u64
    pop     rcx
    mov     [rbx], rax
    add     rbx, 8
    dec     ecx
    jnz     .fill_lp

    ; Keep int8 scales in [-32, +31] realistic range (actually full int8 [-127..127] works too,
    ; clamp -128 -> -127 just in case, or keep full signed int8 - both are valid!)
    ; d in [0.0001, 0.0151]
    call    rng_u64
    and     eax, 0xffff
    vcvtsi2sd xmm0, xmm0, eax
    mov     ecx, 65536
    vcvtsi2sd xmm1, xmm1, ecx
    vdivsd  xmm0, xmm0, xmm1
    vmulsd  xmm0, xmm0, [rel d_f16_d_scale]
    vaddsd  xmm0, xmm0, [rel d_eps_rel]
    vcvtsd2ss xmm0, xmm0, xmm0
    call    f32_to_f16_simple
    mov     [r12 + 208], ax

    add     r12, Q6K_BLK_BYTES
    dec     r13
    jmp     .lp
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; gen_f32_array(rdi = dst, rsi = count)
gen_f32_array:
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
.lp:
    test    r13, r13
    jz      .done
    call    rng_f32_sym
    vmovss  [r12], xmm0
    add     r12, 4
    dec     r13
    jmp     .lp
.done:
    pop     r13
    pop     r12
    ret

; ============================================================================
; GPU Upload / Download & Launch Helpers
; ============================================================================

; gpu_upload(rdi = dst_vram_va, rsi = src_cpu_ptr, rdx = bytes)
gpu_upload:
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
    mov     rax, STAGE_BYTES
.ok:
    push    rax
    mov     rdi, rbx
    mov     rsi, r13
    mov     rcx, rax
    shr     rcx, 3
    rep     movsq
    mov     rcx, rax
    and     rcx, 7
    rep     movsb
    sfence
    pop     rdx
    push    rdx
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

; gpu_download(rdi = dst_cpu_ptr, rsi = src_vram_va, rdx = bytes)
gpu_download:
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
    mov     rax, STAGE_BYTES
.ok:
    push    rax
    mov     rdi, rbx
    mov     rsi, r13
    mov     rdx, rax
    call    gpu_dma_copy
    lfence
    pop     rax
    push    rax
    mov     rdi, r12
    mov     rsi, rbx
    mov     rcx, rax
    shr     rcx, 3
    rep     movsq
    mov     rcx, rax
    and     rcx, 7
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

; get_k_va(rdi = kernel_cpu_sym) -> rax = vram_code_va
get_k_va:
    lea     rcx, [rel sass_q4k_kernels_start]
    sub     rdi, rcx
    add     rdi, [rel g_code_va]
    mov     rax, rdi
    ret

; gpu_launch_chain(rdi = kernel_sym, esi = grid_x, edx = grid_y, ecx = block_x,
;                  r8d = regs, r9d = shmem_bytes, [rsp+8] = smem_cfg (9 or 17),
;                  [rsp+16] = n_chain (1..64)) -> rax = elapsed_ns
; Caller fills cbuf0 at g_ctrl_va + CTRL_CBUF0_OFF + 0x160.. before calling!
gpu_launch_chain:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    ; Stack args are now at [rsp + 56 + 48 + 8] = [rsp + 112] (smem_cfg) and [rsp + 120] (n_chain)
    mov     [rsp + 0], esi              ; grid_x
    mov     [rsp + 4], edx              ; grid_y
    mov     [rsp + 8], ecx              ; block_x
    mov     [rsp + 12], r8d             ; regs
    mov     [rsp + 16], r9d             ; shmem

    call    get_k_va
    mov     r12, rax                    ; prog_va
    mov     r13, [rel g_ctrl_va]
    lea     r14, [r13 + CTRL_CHAIN_OFF] ; QMD 0 VA
    lea     r15, [r13 + CTRL_CBUF0_OFF] ; cbuf0 VA

    ; Build QMD 0 template
    mov     rdi, r14
    mov     rsi, r12
    mov     rdx, 0x2000                 ; prefetch up to 8KB
    mov     rcx, r15
    mov     r8d, [rsp + 12]             ; regs
    mov     r9d, [rsp + 16]             ; shmem
    call    gpu_fill_qmd_base

    ; Set grid_x, grid_y, block_x
    mov     eax, [rsp + 0]
    mov     [r14 + 12*4], eax
    mov     eax, [rsp + 4]
    mov     [r14 + 13*4], eax
    mov     eax, [rsp + 8]
    shl     eax, 16
    or      eax, 0x30
    mov     [r14 + 18*4], eax

    ; Apply smem_cfg (9 = 32KB SMEM/96KB L1, 17 = 64KB SMEM/64KB L1)
    mov     eax, [rsp + 112]
    mov     ecx, [r14 + 17*4]
    and     ecx, ~(0x3f << 18)
    mov     edx, eax
    shl     edx, 18
    or      ecx, edx
    mov     [r14 + 17*4], ecx
    mov     ecx, [r14 + 20*4]
    and     ecx, ~(0x3f << 17)
    shl     eax, 17
    or      ecx, eax
    mov     [r14 + 20*4], ecx

    ; Duplicate QMD 0 -> QMD 1..(n_chain-1) and link DEPENDENT_QMD0
    mov     ebx, [rsp + 120]            ; n_chain
    mov     rbp, r14                    ; cur_qmd
    mov     edx, 1
.dup_lp:
    cmp     edx, ebx
    jae     .dup_done
    lea     rdi, [rbp + QMD_SIZE]
    mov     rsi, r14
    mov     ecx, 32
    rep     movsq
    ; Link cur_qmd -> next_qmd
    lea     rax, [rbp + QMD_SIZE]
    shr     rax, 8
    mov     [rbp + QMD_DEP0_PTR_OFF], eax
    and     dword [rbp + QMD_DEP0_CTRL_OFF], ~QMD_DEP0_MASK
    or      dword [rbp + QMD_DEP0_CTRL_OFF], QMD_DEP0_LINK
    add     rbp, QMD_SIZE
    inc     edx
    jmp     .dup_lp

.dup_done:
    ; Tail QMD (rbp): clear DEP0, set RELEASE0 -> sem_va = 1
    and     dword [rbp + QMD_DEP0_CTRL_OFF], ~QMD_DEP0_MASK
    lea     r8, [r13 + CTRL_SEM_OFF]
    mov     qword [r8], 0
    mov     [rbp + 24*4], r8d
    mov     rax, r8
    shr     rax, 32
    and     eax, 0xff
    or      eax, QMD_REL0_FLAGS_64B
    mov     [rbp + 25*4], eax
    mov     qword [rbp + 26*4], 1

%ifdef SASS_SM120
    ; Blackwell (0xCEC0) only takes QMD v05_00: launch v05 shadows of the chain,
    ; 512 B apart, whose dependent pointers follow the v03 links.
    push    r8
    mov     ebx, [rsp + 128]            ; n_chain
    mov     rbp, r14                    ; v03 QMD i
    lea     r15, [r13 + CTRL_CHAIN5_OFF]; v05 shadow i
.v5_lp:
    mov     rdi, rbp
    mov     rsi, r15
    lea     rdx, [r15 + QMD_SIZE]       ; child shadow - child v03 = dst + 512 - (src + 256)
    sub     rdx, rbp
    call    gpu_qmd_to_v5
    add     rbp, QMD_SIZE
    add     r15, 2*QMD_SIZE
    dec     ebx
    jnz     .v5_lp
    pop     r8
    lea     r14, [r13 + CTRL_CHAIN5_OFF]
%endif

    ; Build 8-dword pushbuffer (INV_ALL_CACHES + INV_SKED + PCAS_A + PCAS2_B)
    lea     r9, [r13 + CTRL_PB_OFF]
    xor     ecx, ecx
    mov     dword [r9 + rcx*4], NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r9 + rcx*4], NVC7C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r9 + rcx*4], NVM_HDR(1, NVC7C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r9 + rcx*4], 0
    inc     ecx
    mov     dword [r9 + rcx*4], NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     rax, r14
    shr     rax, 8
    mov     [r9 + rcx*4], eax
    inc     ecx
    mov     dword [r9 + rcx*4], NVM_HDR(1, NVC7C0_SEND_SIGNALING_PCAS2_B, 1)
    inc     ecx
    mov     dword [r9 + rcx*4], NVC7C0_PCAS_PREFETCH_SCHEDULE
    inc     ecx
    sfence

    push    rcx
    push    r8
    push    r9
    call    sys_clock_ns
    mov     [rsp + 48], rax             ; t0
    pop     rdi                         ; pb_va (r9)
    pop     r15                         ; sem_va (r8)
    pop     rsi                         ; dwords (rcx)
    call    gpu_submit_compute
    mov     rdi, r15
    mov     esi, 1
    call    gpu_wait_u64
    call    sys_clock_ns
    sub     rax, [rsp + 24]             ; elapsed_ns

    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Error Checking & Reporting
; ============================================================================

; check_parity(rdi = got_f32, rsi = ref_f32, rdx = count, rcx = test_name, xmm0 = rel_tol)
; Computes max_abs_err and rel_l2 = sqrt(sum(diff^2)) / max(sqrt(sum(ref^2)), 1e-6)
check_parity:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 32
    vmovsd  [rsp + 0], xmm0             ; rel_tol
    mov     r12, rcx                    ; test_name

    vxorpd  xmm2, xmm2, xmm2            ; max_abs = 0
    vxorpd  xmm3, xmm3, xmm3            ; sum_diff_sq = 0
    vxorpd  xmm4, xmm4, xmm4            ; sum_ref_sq = 0
    vmovsd  xmm5, [rel d_abs_mask]
    xor     ecx, ecx
.lp:
    cmp     rcx, rdx
    jae     .done_lp
    vcvtss2sd xmm0, xmm0, [rdi + rcx*4]
    vcvtss2sd xmm1, xmm1, [rsi + rcx*4]
    vsubsd  xmm6, xmm0, xmm1            ; diff
    vandpd  xmm7, xmm6, xmm5            ; |diff|
    vmaxsd  xmm2, xmm2, xmm7            ; max_abs
    vmulsd  xmm6, xmm6, xmm6
    vaddsd  xmm3, xmm3, xmm6            ; sum_diff_sq
    vmulsd  xmm1, xmm1, xmm1
    vaddsd  xmm4, xmm4, xmm1            ; sum_ref_sq
    inc     rcx
    jmp     .lp

.done_lp:
    vsqrtsd xmm3, xmm3, xmm3            ; l2_diff
    vsqrtsd xmm4, xmm4, xmm4            ; l2_ref
    vmaxsd  xmm4, xmm4, [rel d_tol_exact]
    vdivsd  xmm3, xmm3, xmm4            ; rel_l2
    vmovsd  [rel g_max_abs], xmm2
    vmovsd  [rel g_rel_l2], xmm3

    ; Pass if rel_l2 <= rel_tol (also guard NaN: ucomisd sets PF=1 on NaN!)
    vmovsd  xmm0, [rsp + 0]
    vucomisd xmm3, xmm0
    jp      .fail
    ja      .fail
    inc     qword [rel g_pass_cnt]
    lea     rdi, [rel msg_pass]
    jmp     .pr
.fail:
    inc     qword [rel g_fail_cnt]
    lea     rdi, [rel msg_fail]
.pr:
    call    print_str
    mov     rdi, r12
    call    print_str
    lea     rdi, [rel msg_err_abs]
    call    print_str
    vmovsd  xmm0, [rel g_max_abs]
    call    print_f64_6dp
    lea     rdi, [rel msg_err_rel]
    call    print_str
    vmovsd  xmm0, [rel g_rel_l2]
    call    print_f64_6dp
    lea     rdi, [rel msg_nl]
    call    print_str

    add     rsp, 32
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; CPU Reference MatVec & GEMM (Exact FP64 Accumulation!)
; ============================================================================

; cpu_ref_matvec(rdi = W_quant, rsi = X_f32, rdx = Y_ref_out, rcx = Y_init_or_0,
;                r8 = M, r9 = K, [rsp+8] = is_q6k, [rsp+16] = scale_f32_bits_or_0)
cpu_ref_matvec:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    ; Stack args: [rsp+40+48+8] = [rsp+96] (is_q6k), [rsp+104] (scale_f32_bits)
    mov     r12, rdi                    ; W_quant
    mov     r13, rsi                    ; X_f32
    mov     r14, rdx                    ; Y_ref_out
    mov     r15, rcx                    ; Y_init_or_0
    mov     [rsp + 0], r8               ; M
    mov     [rsp + 8], r9               ; K
    mov     rax, r9
    shr     rax, 8
    mov     ecx, Q4K_BLK_BYTES
    cmp     qword [rsp + 96], 0
    je      .st_ok
    mov     ecx, Q6K_BLK_BYTES
.st_ok:
    imul    rax, rcx
    mov     [rsp + 16], rax             ; row_stride

    xor     ebx, ebx                    ; row = 0..M-1
.row_lp:
    cmp     rbx, [rsp + 0]
    jae     .done
    mov     rax, rbx
    imul    rax, [rsp + 16]
    lea     rdi, [r12 + rax]
    mov     rsi, [rel g_host_deq]
    mov     rdx, [rsp + 8]
    cmp     qword [rsp + 96], 0
    jne     .do_q6
    call    cpu_dequant_row_q4_k
    jmp     .do_dot
.do_q6:
    call    cpu_dequant_row_q6_k
.do_dot:
    mov     rbp, [rel g_host_deq]
    vxorpd  xmm0, xmm0, xmm0            ; acc_f64
    xor     ecx, ecx
    mov     rdx, [rsp + 8]
.dot_lp:
    vcvtss2sd xmm1, xmm1, [rbp + rcx*4]
    vcvtss2sd xmm2, xmm2, [r13 + rcx*4]
    vfmadd231sd xmm0, xmm1, xmm2
    inc     rcx
    cmp     rcx, rdx
    jb      .dot_lp

    ; Optional expert weight scale
    mov     eax, [rsp + 104]
    test    eax, eax
    jz      .no_sc
    vmovd   xmm1, eax
    vcvtss2sd xmm1, xmm1, xmm1
    vmulsd  xmm0, xmm0, xmm1
.no_sc:
    ; Optional residual add
    test    r15, r15
    jz      .no_res
    vcvtss2sd xmm1, xmm1, [r15 + rbx*4]
    vaddsd  xmm0, xmm0, xmm1
.no_res:
    vcvtsd2ss xmm0, xmm0, xmm0
    vmovss  [r14 + rbx*4], xmm0
    inc     rbx
    jmp     .row_lp
.done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cpu_ref_gemm(rdi = W_quant, rsi = X_f32 [B,K], rdx = Y_ref [B,M], rcx = Y_init_or_0,
;              r8 = B, r9 = M, [rsp+8] = K, [rsp+16] = is_q6k)
cpu_ref_gemm:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    ; Stack args: [rsp+56+48+8] = [rsp+112] (K), [rsp+120] (is_q6k)
    mov     r12, rdi                    ; W_quant
    mov     r13, rsi                    ; X
    mov     r14, rdx                    ; Y_ref
    mov     r15, rcx                    ; Y_init_or_0
    mov     [rsp + 0], r8               ; B
    mov     [rsp + 8], r9               ; M
    mov     rax, [rsp + 112]
    mov     [rsp + 16], rax             ; K
    shr     rax, 8
    mov     ecx, Q4K_BLK_BYTES
    cmp     qword [rsp + 120], 0
    je      .st_ok
    mov     ecx, Q6K_BLK_BYTES
.st_ok:
    imul    rax, rcx
    mov     [rsp + 24], rax             ; row_stride

    xor     ebx, ebx                    ; m = 0..M-1
.m_lp:
    cmp     rbx, [rsp + 8]
    jae     .done
    mov     rax, rbx
    imul    rax, [rsp + 24]
    lea     rdi, [r12 + rax]
    mov     rsi, [rel g_host_deq]
    mov     rdx, [rsp + 16]
    cmp     qword [rsp + 120], 0
    jne     .q6
    call    cpu_dequant_row_q4_k
    jmp     .b_loop_init
.q6:
    call    cpu_dequant_row_q6_k

.b_loop_init:
    mov     rbp, [rel g_host_deq]       ; w_row[0..K-1]
    xor     r8d, r8d                    ; b = 0..B-1
.b_lp:
    cmp     r8, [rsp + 0]
    jae     .m_next
    mov     rax, r8
    imul    rax, [rsp + 16]
    lea     r9, [r13 + rax*4]           ; &X[b, 0]

    vxorpd  xmm0, xmm0, xmm0
    xor     ecx, ecx
    mov     rdx, [rsp + 16]
.k_lp:
    vcvtss2sd xmm1, xmm1, [rbp + rcx*4]
    vcvtss2sd xmm2, xmm2, [r9 + rcx*4]
    vfmadd231sd xmm0, xmm1, xmm2
    inc     rcx
    cmp     rcx, rdx
    jb      .k_lp

    mov     rax, r8
    imul    rax, [rsp + 8]
    add     rax, rbx                    ; b * M + m
    test    r15, r15
    jz      .st
    vcvtss2sd xmm1, xmm1, [r15 + rax*4]
    vaddsd  xmm0, xmm0, xmm1
.st:
    vcvtsd2ss xmm0, xmm0, xmm0
    vmovss  [r14 + rax*4], xmm0
    inc     r8
    jmp     .b_lp

.m_next:
    inc     rbx
    jmp     .m_lp
.done:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Test Suite 1: All 11 Kernels Synthetic Parity
; ============================================================================
run_synthetic_parity:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    lea     rdi, [rel msg_sec_syn]
    call    print_str

    mov     rbp, [rel g_ctrl_va]        ; rbp = ctrl_va

    ; --- 1. k_embed_q4_k (dim=1024, vocab=16, tok=7) ---
    mov     rdi, [rel g_host_w1]
    mov     rsi, 16 * 4                 ; 16 rows * 4 blocks
    call    gen_q4k_matrix
    mov     rdi, [rel g_vram_w1]
    mov     rsi, [rel g_host_w1]
    mov     rdx, 16 * 4 * Q4K_BLK_BYTES
    call    gpu_upload

    mov     dword [rbp + CTRL_STATE_OFF + 0], 7
    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     rax, [rel g_vram_w1]
    mov     [rdx + 0x160], rax
    mov     rax, [rel g_vram_y]
    mov     [rdx + 0x168], rax
    lea     rax, [rbp + CTRL_STATE_OFF]
    mov     [rdx + 0x170], rax
    mov     dword [rdx + 0x178], 1024
    mov     dword [rdx + 0x17c], 4 * Q4K_BLK_BYTES

    push    1                           ; n_chain
    push    9                           ; smem_cfg
    lea     rdi, [rel k_embed_q4_k]
    mov     esi, 4                      ; grid_x = 1024/256
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, 1024 * 4
    call    gpu_download

    mov     rdi, [rel g_host_w1]
    add     rdi, 7 * 4 * Q4K_BLK_BYTES
    mov     rsi, [rel g_host_ref]
    mov     rdx, 1024
    call    cpu_dequant_row_q4_k

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, 1024
    lea     rcx, [rel t_emb_q4]
    vmovsd  xmm0, [rel d_tol_exact]
    call    check_parity

    ; --- 2. k_embed_q6_k (dim=768, vocab=16, tok=5 -> odd 210B*3=630B row stride!) ---
    mov     rdi, [rel g_host_w1]
    mov     rsi, 16 * 3
    call    gen_q6k_matrix
    mov     rdi, [rel g_vram_w1]
    mov     rsi, [rel g_host_w1]
    mov     rdx, 16 * 3 * Q6K_BLK_BYTES
    call    gpu_upload

    mov     dword [rbp + CTRL_STATE_OFF + 0], 5
    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     rax, [rel g_vram_w1]
    mov     [rdx + 0x160], rax
    mov     rax, [rel g_vram_y]
    mov     [rdx + 0x168], rax
    lea     rax, [rbp + CTRL_STATE_OFF]
    mov     [rdx + 0x170], rax
    mov     dword [rdx + 0x178], 768
    mov     dword [rdx + 0x17c], 3 * Q6K_BLK_BYTES

    push    1
    push    9
    lea     rdi, [rel k_embed_q6_k]
    mov     esi, 3
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, 768 * 4
    call    gpu_download

    mov     rdi, [rel g_host_w1]
    add     rdi, 5 * 3 * Q6K_BLK_BYTES
    mov     rsi, [rel g_host_ref]
    mov     rdx, 768
    call    cpu_dequant_row_q6_k

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, 768
    lea     rcx, [rel t_emb_q6]
    vmovsd  xmm0, [rel d_tol_exact]
    call    check_parity

    ; --- 3 & 4. k_matvec_q4_k (M=131, K=1024, add_res=0 and add_res=1) ---
    mov     rdi, [rel g_host_w1]
    mov     rsi, 131 * 4
    call    gen_q4k_matrix
    mov     rdi, [rel g_host_x]
    mov     rsi, 1024
    call    gen_f32_array
    mov     rdi, [rel g_host_y_init]
    mov     rsi, 131
    call    gen_f32_array

    mov     rdi, [rel g_vram_w1]
    mov     rsi, [rel g_host_w1]
    mov     rdx, 131 * 4 * Q4K_BLK_BYTES
    call    gpu_upload
    mov     rdi, [rel g_vram_x]
    mov     rsi, [rel g_host_x]
    mov     rdx, 1024 * 4
    call    gpu_upload

    ; add_res = 0
    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     rax, [rel g_vram_y]
    mov     [rdx + 0x160], rax
    mov     rax, [rel g_vram_w1]
    mov     [rdx + 0x168], rax
    mov     rax, [rel g_vram_x]
    mov     [rdx + 0x170], rax
    mov     dword [rdx + 0x178], 131
    mov     dword [rdx + 0x17c], 1024
    mov     dword [rdx + 0x180], 4 * Q4K_BLK_BYTES
    mov     dword [rdx + 0x184], 0

    push    1
    push    9
    lea     rdi, [rel k_matvec_q4_k]
    mov     esi, (131 + 3) / 4
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, 131 * 4
    call    gpu_download

    push    0                           ; no scale
    push    0                           ; q4_k
    mov     rdi, [rel g_host_w1]
    mov     rsi, [rel g_host_x]
    mov     rdx, [rel g_host_ref]
    xor     ecx, ecx
    mov     r8d, 131
    mov     r9d, 1024
    call    cpu_ref_matvec
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, 131
    lea     rcx, [rel t_mv_q4_0]
    vmovsd  xmm0, [rel d_tol_gemv]
    call    check_parity

    ; add_res = 1
    mov     rdi, [rel g_vram_y]
    mov     rsi, [rel g_host_y_init]
    mov     rdx, 131 * 4
    call    gpu_upload
    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     dword [rdx + 0x184], 1
    push    1
    push    9
    lea     rdi, [rel k_matvec_q4_k]
    mov     esi, (131 + 3) / 4
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, 131 * 4
    call    gpu_download

    push    0
    push    0
    mov     rdi, [rel g_host_w1]
    mov     rsi, [rel g_host_x]
    mov     rdx, [rel g_host_ref]
    mov     rcx, [rel g_host_y_init]
    mov     r8d, 131
    mov     r9d, 1024
    call    cpu_ref_matvec
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, 131
    lea     rcx, [rel t_mv_q4_1]
    vmovsd  xmm0, [rel d_tol_gemv]
    call    check_parity

    ; --- 5 & 6. k_matvec_q4_k_4w (M=128, K=768 [n_blks=3<4] AND K=1536 [res=1]) ---
    mov     rdi, [rel g_host_w1]
    mov     rsi, 128 * 3
    call    gen_q4k_matrix
    mov     rdi, [rel g_host_x]
    mov     rsi, 768
    call    gen_f32_array
    mov     rdi, [rel g_vram_w1]
    mov     rsi, [rel g_host_w1]
    mov     rdx, 128 * 3 * Q4K_BLK_BYTES
    call    gpu_upload
    mov     rdi, [rel g_vram_x]
    mov     rsi, [rel g_host_x]
    mov     rdx, 768 * 4
    call    gpu_upload

    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     dword [rdx + 0x178], 128
    mov     dword [rdx + 0x17c], 768
    mov     dword [rdx + 0x180], 3 * Q4K_BLK_BYTES
    mov     dword [rdx + 0x184], 0
    push    1
    push    9
    lea     rdi, [rel k_matvec_q4_k_4w]
    mov     esi, 128
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, 128 * 4
    call    gpu_download

    push    0
    push    0
    mov     rdi, [rel g_host_w1]
    mov     rsi, [rel g_host_x]
    mov     rdx, [rel g_host_ref]
    xor     ecx, ecx
    mov     r8d, 128
    mov     r9d, 768
    call    cpu_ref_matvec
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, 128
    lea     rcx, [rel t_mv_q4_4w_s]
    vmovsd  xmm0, [rel d_tol_gemv]
    call    check_parity

    ; K=1536, res=1
    mov     rdi, [rel g_host_w1]
    mov     rsi, 128 * 6
    call    gen_q4k_matrix
    mov     rdi, [rel g_host_x]
    mov     rsi, 1536
    call    gen_f32_array
    mov     rdi, [rel g_vram_w1]
    mov     rsi, [rel g_host_w1]
    mov     rdx, 128 * 6 * Q4K_BLK_BYTES
    call    gpu_upload
    mov     rdi, [rel g_vram_x]
    mov     rsi, [rel g_host_x]
    mov     rdx, 1536 * 4
    call    gpu_upload
    mov     rdi, [rel g_vram_y]
    mov     rsi, [rel g_host_y_init]
    mov     rdx, 128 * 4
    call    gpu_upload

    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     dword [rdx + 0x178], 128
    mov     dword [rdx + 0x17c], 1536
    mov     dword [rdx + 0x180], 6 * Q4K_BLK_BYTES
    mov     dword [rdx + 0x184], 1
    push    1
    push    9
    lea     rdi, [rel k_matvec_q4_k_4w]
    mov     esi, 128
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, 128 * 4
    call    gpu_download

    push    0
    push    0
    mov     rdi, [rel g_host_w1]
    mov     rsi, [rel g_host_x]
    mov     rdx, [rel g_host_ref]
    mov     rcx, [rel g_host_y_init]
    mov     r8d, 128
    mov     r9d, 1536
    call    cpu_ref_matvec
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, 128
    lea     rcx, [rel t_mv_q4_4w_l]
    vmovsd  xmm0, [rel d_tol_gemv]
    call    check_parity

    ; --- 7. k_matvec_swiglu_q4_k (M=128, K=1024) ---
    mov     rdi, [rel g_host_w1]
    mov     rsi, 128 * 4
    call    gen_q4k_matrix
    mov     rdi, [rel g_host_w2]
    mov     rsi, 128 * 4
    call    gen_q4k_matrix
    mov     rdi, [rel g_host_x]
    mov     rsi, 1024
    call    gen_f32_array

    mov     rdi, [rel g_vram_w1]
    mov     rsi, [rel g_host_w1]
    mov     rdx, 128 * 4 * Q4K_BLK_BYTES
    call    gpu_upload
    mov     rdi, [rel g_vram_w2]
    mov     rsi, [rel g_host_w2]
    mov     rdx, 128 * 4 * Q4K_BLK_BYTES
    call    gpu_upload
    mov     rdi, [rel g_vram_x]
    mov     rsi, [rel g_host_x]
    mov     rdx, 1024 * 4
    call    gpu_upload

    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     rax, [rel g_vram_y]
    mov     [rdx + 0x160], rax
    mov     rax, [rel g_vram_w1]
    mov     [rdx + 0x168], rax
    mov     rax, [rel g_vram_x]
    mov     [rdx + 0x170], rax
    mov     dword [rdx + 0x178], 128
    mov     dword [rdx + 0x17c], 1024
    mov     dword [rdx + 0x180], 4 * Q4K_BLK_BYTES
    mov     dword [rdx + 0x184], 0
    mov     rax, [rel g_vram_w2]
    mov     [rdx + 0x188], rax

    push    1
    push    9
    lea     rdi, [rel k_matvec_swiglu_q4_k]
    mov     esi, 128 / 4
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 64
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, 128 * 4
    call    gpu_download

    ; CPU ref: gate -> g_host_ref, up -> g_host_y_init, then ref[i] = silu(g) * u
    push    0
    push    0
    mov     rdi, [rel g_host_w1]
    mov     rsi, [rel g_host_x]
    mov     rdx, [rel g_host_ref]
    xor     ecx, ecx
    mov     r8d, 128
    mov     r9d, 1024
    call    cpu_ref_matvec
    add     rsp, 16

    push    0
    push    0
    mov     rdi, [rel g_host_w2]
    mov     rsi, [rel g_host_x]
    mov     rdx, [rel g_host_y_init]
    xor     ecx, ecx
    mov     r8d, 128
    mov     r9d, 1024
    call    cpu_ref_matvec
    add     rsp, 16

    xor     ebx, ebx
    mov     r12, [rel g_host_ref]
    mov     r13, [rel g_host_y_init]
.sw_ref_lp:
    cmp     ebx, 128
    jae     .sw_ref_done
    vcvtss2sd xmm0, xmm0, [r12 + rbx*4] ; g
    vmovsd  [rsp + 0], xmm0
    vxorpd  xmm1, xmm1, xmm1
    vsubsd  xmm0, xmm1, xmm0            ; -g
    call    exp_f64                     ; exp(-g)
    vaddsd  xmm0, xmm0, [rel d_one]     ; 1 + exp(-g)
    vmovsd  xmm1, [rsp + 0]             ; g
    vdivsd  xmm1, xmm1, xmm0            ; silu(g)
    vcvtss2sd xmm2, xmm2, [r13 + rbx*4] ; u
    vmulsd  xmm1, xmm1, xmm2
    vcvtsd2ss xmm1, xmm1, xmm1
    vmovss  [r12 + rbx*4], xmm1
    inc     ebx
    jmp     .sw_ref_lp
.sw_ref_done:
    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, 128
    lea     rcx, [rel t_swiglu_q4]
    vmovsd  xmm0, [rel d_tol_gemv]
    call    check_parity

    ; --- 8 & 9. k_matvec_q6_k (M=131, K=768 [odd 630B stride!], res=0 and res=1) ---
    mov     rdi, [rel g_host_w1]
    mov     rsi, 131 * 3
    call    gen_q6k_matrix
    mov     rdi, [rel g_host_x]
    mov     rsi, 768
    call    gen_f32_array
    mov     rdi, [rel g_host_y_init]
    mov     rsi, 131
    call    gen_f32_array

    mov     rdi, [rel g_vram_w1]
    mov     rsi, [rel g_host_w1]
    mov     rdx, 131 * 3 * Q6K_BLK_BYTES
    call    gpu_upload
    mov     rdi, [rel g_vram_x]
    mov     rsi, [rel g_host_x]
    mov     rdx, 768 * 4
    call    gpu_upload

    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     rax, [rel g_vram_y]
    mov     [rdx + 0x160], rax
    mov     rax, [rel g_vram_w1]
    mov     [rdx + 0x168], rax
    mov     rax, [rel g_vram_x]
    mov     [rdx + 0x170], rax
    mov     dword [rdx + 0x178], 131
    mov     dword [rdx + 0x17c], 768
    mov     dword [rdx + 0x180], 3 * Q6K_BLK_BYTES
    mov     dword [rdx + 0x184], 0

    push    1
    push    9
    lea     rdi, [rel k_matvec_q6_k]
    mov     esi, (131 + 3) / 4
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, 131 * 4
    call    gpu_download

    push    0
    push    1                           ; q6_k
    mov     rdi, [rel g_host_w1]
    mov     rsi, [rel g_host_x]
    mov     rdx, [rel g_host_ref]
    xor     ecx, ecx
    mov     r8d, 131
    mov     r9d, 768
    call    cpu_ref_matvec
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, 131
    lea     rcx, [rel t_mv_q6_0]
    vmovsd  xmm0, [rel d_tol_gemv]
    call    check_parity

    ; res=1
    mov     rdi, [rel g_vram_y]
    mov     rsi, [rel g_host_y_init]
    mov     rdx, 131 * 4
    call    gpu_upload
    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     dword [rdx + 0x184], 1
    push    1
    push    9
    lea     rdi, [rel k_matvec_q6_k]
    mov     esi, (131 + 3) / 4
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, 131 * 4
    call    gpu_download

    push    0
    push    1
    mov     rdi, [rel g_host_w1]
    mov     rsi, [rel g_host_x]
    mov     rdx, [rel g_host_ref]
    mov     rcx, [rel g_host_y_init]
    mov     r8d, 131
    mov     r9d, 768
    call    cpu_ref_matvec
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, 131
    lea     rcx, [rel t_mv_q6_1]
    vmovsd  xmm0, [rel d_tol_gemv]
    call    check_parity

    ; --- 10 & 11. k_matvec_q6_k_4w (M=128, K=768 & K=1536 res=1) ---
    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     dword [rdx + 0x178], 128
    mov     dword [rdx + 0x17c], 768
    mov     dword [rdx + 0x180], 3 * Q6K_BLK_BYTES
    mov     dword [rdx + 0x184], 0
    push    1
    push    9
    lea     rdi, [rel k_matvec_q6_k_4w]
    mov     esi, 128
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, 128 * 4
    call    gpu_download

    push    0
    push    1
    mov     rdi, [rel g_host_w1]
    mov     rsi, [rel g_host_x]
    mov     rdx, [rel g_host_ref]
    xor     ecx, ecx
    mov     r8d, 128
    mov     r9d, 768
    call    cpu_ref_matvec
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, 128
    lea     rcx, [rel t_mv_q6_4w_s]
    vmovsd  xmm0, [rel d_tol_gemv]
    call    check_parity

    ; K=1536, res=1
    mov     rdi, [rel g_host_w1]
    mov     rsi, 128 * 6
    call    gen_q6k_matrix
    mov     rdi, [rel g_host_x]
    mov     rsi, 1536
    call    gen_f32_array
    mov     rdi, [rel g_vram_w1]
    mov     rsi, [rel g_host_w1]
    mov     rdx, 128 * 6 * Q6K_BLK_BYTES
    call    gpu_upload
    mov     rdi, [rel g_vram_x]
    mov     rsi, [rel g_host_x]
    mov     rdx, 1536 * 4
    call    gpu_upload
    mov     rdi, [rel g_vram_y]
    mov     rsi, [rel g_host_y_init]
    mov     rdx, 128 * 4
    call    gpu_upload

    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     dword [rdx + 0x178], 128
    mov     dword [rdx + 0x17c], 1536
    mov     dword [rdx + 0x180], 6 * Q6K_BLK_BYTES
    mov     dword [rdx + 0x184], 1
    push    1
    push    9
    lea     rdi, [rel k_matvec_q6_k_4w]
    mov     esi, 128
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, 128 * 4
    call    gpu_download

    push    0
    push    1
    mov     rdi, [rel g_host_w1]
    mov     rsi, [rel g_host_x]
    mov     rdx, [rel g_host_ref]
    mov     rcx, [rel g_host_y_init]
    mov     r8d, 128
    mov     r9d, 1536
    call    cpu_ref_matvec
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, 128
    lea     rcx, [rel t_mv_q6_4w_l]
    vmovsd  xmm0, [rel d_tol_gemv]
    call    check_parity

    ; --- 12. k_matvec_q4_k_indexed (8 experts, slot 2 -> expert 5, weight=0.375, add_res=1) ---
    mov     rdi, [rel g_host_w1]
    mov     rsi, 8 * 128 * 4
    call    gen_q4k_matrix
    mov     rdi, [rel g_host_x]
    mov     rsi, 1024
    call    gen_f32_array
    mov     rdi, [rel g_vram_w1]
    mov     rsi, [rel g_host_w1]
    mov     rdx, 8 * 128 * 4 * Q4K_BLK_BYTES
    call    gpu_upload
    mov     rdi, [rel g_vram_x]
    mov     rsi, [rel g_host_x]
    mov     rdx, 1024 * 4
    call    gpu_upload
    mov     rdi, [rel g_vram_y]
    mov     rsi, [rel g_host_y_init]
    mov     rdx, 128 * 4
    call    gpu_upload

    mov     dword [rbp + CTRL_EIDS_OFF + 8], 5          ; expert_ids[2] = 5
    mov     dword [rbp + CTRL_EWTS_OFF + 8], 0x3ec00000 ; 0.375f

    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     rax, [rel g_vram_y]
    mov     [rdx + 0x160], rax
    mov     rax, [rel g_vram_w1]
    mov     [rdx + 0x168], rax
    mov     rax, [rel g_vram_x]
    mov     [rdx + 0x170], rax
    mov     dword [rdx + 0x178], 128
    mov     dword [rdx + 0x17c], 1024
    mov     dword [rdx + 0x180], 4 * Q4K_BLK_BYTES
    mov     dword [rdx + 0x184], 3                      ; add_res | apply_weight
    lea     rax, [rbp + CTRL_EIDS_OFF]
    mov     [rdx + 0x188], rax
    lea     rax, [rbp + CTRL_EWTS_OFF]
    mov     [rdx + 0x190], rax
    mov     dword [rdx + 0x198], 2                      ; slot_idx = 2
    mov     dword [rdx + 0x19c], 128 * 4 * Q4K_BLK_BYTES

    push    1
    push    9
    lea     rdi, [rel k_matvec_q4_k_indexed]
    mov     esi, 128
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, 128 * 4
    call    gpu_download

    push    0x3ec00000                  ; weight 0.375f
    push    0                           ; q4_k
    mov     rdi, [rel g_host_w1]
    add     rdi, 5 * 128 * 4 * Q4K_BLK_BYTES
    mov     rsi, [rel g_host_x]
    mov     rdx, [rel g_host_ref]
    mov     rcx, [rel g_host_y_init]
    mov     r8d, 128
    mov     r9d, 1024
    call    cpu_ref_matvec
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, 128
    lea     rcx, [rel t_idx_q4]
    vmovsd  xmm0, [rel d_tol_gemv]
    call    check_parity

    ; --- 13. k_matvec_q6_k_indexed (8 experts, slot 1 -> expert 6, weight=0.625, add_res=1) ---
    mov     rdi, [rel g_host_w1]
    mov     rsi, 8 * 128 * 3
    call    gen_q6k_matrix
    mov     rdi, [rel g_host_x]
    mov     rsi, 768
    call    gen_f32_array
    mov     rdi, [rel g_vram_w1]
    mov     rsi, [rel g_host_w1]
    mov     rdx, 8 * 128 * 3 * Q6K_BLK_BYTES
    call    gpu_upload
    mov     rdi, [rel g_vram_x]
    mov     rsi, [rel g_host_x]
    mov     rdx, 768 * 4
    call    gpu_upload
    mov     rdi, [rel g_vram_y]
    mov     rsi, [rel g_host_y_init]
    mov     rdx, 128 * 4
    call    gpu_upload

    mov     dword [rbp + CTRL_EIDS_OFF + 4], 6          ; expert_ids[1] = 6
    mov     dword [rbp + CTRL_EWTS_OFF + 4], 0x3f200000 ; 0.625f

    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     dword [rdx + 0x178], 128
    mov     dword [rdx + 0x17c], 768
    mov     dword [rdx + 0x180], 3 * Q6K_BLK_BYTES
    mov     dword [rdx + 0x184], 3
    mov     dword [rdx + 0x198], 1                      ; slot_idx = 1
    mov     dword [rdx + 0x19c], 128 * 3 * Q6K_BLK_BYTES

    push    1
    push    9
    lea     rdi, [rel k_matvec_q6_k_indexed]
    mov     esi, 128
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, 128 * 4
    call    gpu_download

    push    0x3f200000                  ; weight 0.625f
    push    1                           ; q6_k
    mov     rdi, [rel g_host_w1]
    add     rdi, 6 * 128 * 3 * Q6K_BLK_BYTES
    mov     rsi, [rel g_host_x]
    mov     rdx, [rel g_host_ref]
    mov     rcx, [rel g_host_y_init]
    mov     r8d, 128
    mov     r9d, 768
    call    cpu_ref_matvec
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, 128
    lea     rcx, [rel t_idx_q6]
    vmovsd  xmm0, [rel d_tol_gemv]
    call    check_parity

    ; --- 14..18. k_gemm_q4_k_hmma_sm86 (M=192, K=768, B=16, 32, 73[res=1], 128, 512) ---
    mov     rdi, [rel g_host_w1]
    mov     rsi, 192 * 3
    call    gen_q4k_matrix
    mov     rdi, [rel g_host_x]
    mov     rsi, 512 * 768
    call    gen_f32_array
    ; Use exactly representable Q8_1 inputs with varying positive scales.
    ; Both the FP64 oracle and HMMA tests consume the reconstructed FP32 X.
    mov     rdi, [rel g_host_w2]
    mov     rsi, [rel g_host_x]
    lea     rdx, [rdi + 512*768]
    xor     ecx, ecx
.pack_group:
    mov     eax, ecx
    and     eax, 7
    inc     eax
    vcvtsi2ss xmm1, xmm1, eax
    mov     eax, 0x3c000000
    vmovd   xmm2, eax
    vmulss  xmm1, xmm1, xmm2
    vmovss  [rdx], xmm1
    vxorps  xmm3, xmm3, xmm3
    mov     eax, 0x427c0000
    vmovd   xmm4, eax
    mov     eax, 32
.pack_value:
    vmulss  xmm0, xmm4, [rsi]
    vcvtss2si r8d, xmm0
    mov     [rdi], r8b
    vcvtsi2ss xmm0, xmm0, r8d
    vmulss  xmm0, xmm0, xmm1
    vmovss  [rsi], xmm0
    vaddss  xmm3, xmm3, xmm0
    add     rsi, 4
    inc     rdi
    dec     eax
    jnz     .pack_value
    vmovss  [rdx+4], xmm3
    add     rdx, 8
    inc     ecx
    cmp     ecx, 512*768/32
    jb      .pack_group
    mov     rdi, [rel g_vram_w2]
    mov     rsi, [rel g_host_w2]
    mov     edx, 512*768
    call    gpu_upload
    mov     rdi, [rel g_vram_w2]
    add     rdi, 16 << 20
    mov     rsi, [rel g_host_w2]
    add     rsi, 512*768
    mov     edx, 512*768/4
    call    gpu_upload
    mov     rdi, [rel g_host_y_init]
    mov     rsi, 73 * 192
    call    gen_f32_array

    mov     rdi, [rel g_vram_w1]
    mov     rsi, [rel g_host_w1]
    mov     rdx, 192 * 3 * Q4K_BLK_BYTES
    call    gpu_upload
    mov     rdi, [rel g_vram_x]
    mov     rsi, [rel g_host_x]
    mov     rdx, 512 * 768 * 4
    call    gpu_upload

    mov     rdi, 16
    mov     rsi, 0
    lea     rdx, [rel t_gemm_q4_16]
    xor     ecx, ecx                    ; q4_k
    call    .test_gemm_case

    mov     rdi, 32
    mov     rsi, 0
    lea     rdx, [rel t_gemm_q4_32]
    xor     ecx, ecx
    call    .test_gemm_case

    mov     rdi, 73
    mov     rsi, 1
    lea     rdx, [rel t_gemm_q4_73]
    xor     ecx, ecx
    call    .test_gemm_case

    mov     rdi, 128
    mov     rsi, 0
    lea     rdx, [rel t_gemm_q4_128]
    xor     ecx, ecx
    call    .test_gemm_case

    mov     rdi, 512
    mov     rsi, 0
    lea     rdx, [rel t_gemm_q4_512]
    xor     ecx, ecx
    call    .test_gemm_case
    mov     edi, 73
    mov     esi, 1
    lea     rdx, [rel t_imma4]
    mov     ecx, 0
    call    .test_gemm_case

    ; --- 19..23. k_gemm_q6_k_hmma_sm86 (M=192, K=768, B=16, 32, 73[res=1], 128, 512) ---
    mov     rdi, [rel g_host_w1]
    mov     rsi, 192 * 3
    call    gen_q6k_matrix
    mov     rdi, [rel g_vram_w1]
    mov     rsi, [rel g_host_w1]
    mov     rdx, 192 * 3 * Q6K_BLK_BYTES
    call    gpu_upload

    mov     rdi, 16
    mov     rsi, 0
    lea     rdx, [rel t_gemm_q6_16]
    mov     ecx, 1                      ; q6_k
    call    .test_gemm_case

    mov     rdi, 32
    mov     rsi, 0
    lea     rdx, [rel t_gemm_q6_32]
    mov     ecx, 1
    call    .test_gemm_case

    mov     rdi, 73
    mov     rsi, 1
    lea     rdx, [rel t_gemm_q6_73]
    mov     ecx, 1
    call    .test_gemm_case

    mov     rdi, 128
    mov     rsi, 0
    lea     rdx, [rel t_gemm_q6_128]
    mov     ecx, 1
    call    .test_gemm_case

    mov     rdi, 512
    mov     rsi, 0
    lea     rdx, [rel t_gemm_q6_512]
    mov     ecx, 1
    call    .test_gemm_case
    mov     edi, 73
    mov     esi, 1
    lea     rdx, [rel t_imma6]
    mov     ecx, 1
    call    .test_gemm_case

    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Sub-helper: rdi = B, rsi = add_res, rdx = label, ecx = is_q6k (M=192, K=768)
.test_gemm_case:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; B
    mov     r13, rsi                    ; add_res
    mov     r14, rdx                    ; label
    mov     r15d, ecx                   ; is_q6k
    mov     rbx, [rel g_ctrl_va]

    test    r13, r13
    jz      .tg_no_init
    mov     rdi, [rel g_vram_y]
    mov     rsi, [rel g_host_y_init]
    mov     rdx, r12
    imul    rdx, 192 * 4
    call    gpu_upload
.tg_no_init:
    mov     [rbx + CTRL_STATE_OFF + 16], r12d
    lea     rdx, [rbx + CTRL_CBUF0_OFF]
    mov     rax, [rel g_vram_y]
    mov     [rdx + 0x160], rax
    mov     rax, [rel g_vram_w1]
    mov     [rdx + 0x168], rax
    mov     rax, [rel g_vram_x]
    mov     [rdx + 0x170], rax
    lea     rax, [rbx + CTRL_STATE_OFF]
    mov     [rdx + 0x178], rax
    mov     dword [rdx + 0x180], 192
    mov     dword [rdx + 0x184], 768
    mov     eax, 3 * Q4K_BLK_BYTES
    test    r15d, r15d
    jz      .tg_st
    mov     eax, 3 * Q6K_BLK_BYTES
.tg_st:
    mov     [rdx + 0x188], eax
    mov     [rdx + 0x18c], r13d
    mov     dword [rdx + 0x190], 0
    mov     dword [rdx + 0x194], 0

    lea     rax, [r12 + 63]
    shr     rax, 6                      ; grid_y = ceil(B / 64)
    push    1                           ; n_chain
    push    17                          ; smem_cfg = 17 (64KB SMEM)
    lea     rdi, [rel k_gemm_q4_k_hmma_sm86]
    test    r15d, r15d
    jz      .tg_go
    lea     rdi, [rel k_gemm_q6_k_hmma_sm86]
.tg_go:
    mov     esi, 192 / 64               ; grid_x = 3
    mov     edx, eax                    ; grid_y
    mov     ecx, 128                    ; block_x
    mov     r8d, 128                    ; regs
    mov     r9d, 0x4000                 ; shmem = 16KB
    cmp     r12d, 64
    jbe     .tg_launch
    lea     rdi, [rel k_gemm_q4_k_hmma_64x128]
    lea     rax, [rel k_gemm_q6_k_hmma_64x128]
    test    r15d, r15d
    cmovnz  rdi, rax
    inc     edx
    shr     edx, 1
    mov     ecx, 256
    mov     r9d, 0x8000
.tg_launch:
    lea     rax, [rel t_imma4]
    cmp     r14, rax
    je      .tg_imma
    lea     rax, [rel t_imma6]
    cmp     r14, rax
    jne     .tg_submit
.tg_imma:
    lea     rdi, [rel k_gemm_q4_k_imma_sm86]
    lea     rax, [rel k_gemm_q6_k_imma_sm86]
    test    r15d, r15d
    cmovnz  rdi, rax
    mov     rax, [rel g_vram_w2]
    mov     [rbx + CTRL_CBUF0_OFF + 0x170], rax
    add     rax, 16 << 20
    mov     [rbx + CTRL_CBUF0_OFF + 0x198], rax
    lea     edx, [r12+7]
    shr     edx, 3
    mov     ecx, 128
    mov     r8d, 128
    mov     r9d, 0x400
.tg_submit:
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, r12
    imul    rdx, 192 * 4
    call    gpu_download

    push    r15                         ; is_q6k
    push    768                         ; K
    mov     rdi, [rel g_host_w1]
    mov     rsi, [rel g_host_x]
    mov     rdx, [rel g_host_ref]
    xor     ecx, ecx
    test    r13, r13
    jz      .tg_ref
    mov     rcx, [rel g_host_y_init]
.tg_ref:
    mov     r8, r12                     ; B
    mov     r9d, 192                    ; M
    call    cpu_ref_gemm
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, r12
    imul    rdx, 192
    mov     rcx, r14
    vmovsd  xmm0, [rel d_tol_hmma]
    call    check_parity

    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Test Suite 2: Pure-NASM GGUF v3 Parser + Real Q4_K / Q6_K Tensor Parity
; ============================================================================

; skip_gguf_val(rdi = ptr, esi = type) -> rax = new_ptr
skip_gguf_val:
    push    rbx
    push    r12
    cmp     esi, 8                      ; string
    je      .str
    cmp     esi, 9                      ; array
    je      .arr
    cmp     esi, 12
    ja      .bad
    lea     rcx, [rel gguf_val_sizes]
    add     rdi, [rcx + rsi*8]
    mov     rax, rdi
    pop     r12
    pop     rbx
    ret
.str:
    mov     rax, [rdi]
    lea     rax, [rdi + rax + 8]
    pop     r12
    pop     rbx
    ret
.arr:
    mov     ebx, [rdi]                  ; elem_type
    mov     r12, [rdi + 4]              ; count
    add     rdi, 12
    cmp     ebx, 8
    je      .arr_lp
    cmp     ebx, 9
    je      .arr_lp
    cmp     ebx, 12
    ja      .bad
    lea     rcx, [rel gguf_val_sizes]
    mov     rax, [rcx + rbx*8]
    imul    rax, r12
    add     rax, rdi
    pop     r12
    pop     rbx
    ret
.arr_lp:
    test    r12, r12
    jz      .arr_done
    mov     esi, ebx
    call    skip_gguf_val
    mov     rdi, rax
    dec     r12
    jmp     .arr_lp
.arr_done:
    mov     rax, rdi
    pop     r12
    pop     rbx
    ret
.bad:
    xor     eax, eax
    pop     r12
    pop     rbx
    ret

run_real_gguf_parity:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     rdi, [rel g_gguf_path]
    test    rdi, rdi
    jz      .done

    lea     rdi, [rel msg_sec_gguf]
    call    print_str
    lea     rdi, [rel msg_gguf_open]
    call    print_str
    mov     rdi, [rel g_gguf_path]
    call    print_str
    lea     rdi, [rel msg_nl]
    call    print_str

    mov     rdi, [rel g_gguf_path]
    call    sys_openat_ro
    test    rax, rax
    js      .err_open
    mov     r12, rax                    ; fd

    mov     rdi, r12
    lea     rsi, [rel g_stat_buf]
    call    sys_fstat
    test    rax, rax
    js      .err_close
    mov     r13, [rel g_stat_buf + STAT_ST_SIZE]
    mov     [rel g_gguf_size], r13

    mov     rdi, r13
    mov     rsi, r12
    call    sys_mmap_file
    mov     rdi, r12
    push    rax
    call    sys_close
    pop     rax
    cmp     rax, -4096
    ja      .err_open
    mov     [rel g_gguf_base], rax
    mov     r14, rax                    ; base

    ; Validate GGUF magic "GGUF" = 0x46554747
    cmp     dword [r14], 0x46554747
    jne     .err_unmap
    mov     r12, [r14 + 8]              ; n_tensors
    mov     r13, [r14 + 16]             ; n_kv
    lea     rbx, [r14 + 24]             ; cursor

    ; Skip all n_kv metadata entries
.kv_lp:
    test    r13, r13
    jz      .kv_done
    mov     rax, [rbx]                  ; key len
    lea     rbx, [rbx + rax + 8]
    mov     esi, [rbx]                  ; val type
    lea     rdi, [rbx + 4]
    call    skip_gguf_val
    test    rax, rax
    jz      .err_unmap
    mov     rbx, rax
    dec     r13
    jmp     .kv_lp

.kv_done:
    ; Scan n_tensors to find first Q4_K (type=12) and first Q6_K (type=14) with 2D dims, K%256==0, M>=128
    mov     qword [rel g_gguf_q4_ptr], 0
    mov     qword [rel g_gguf_q6_ptr], 0
    mov     r15, r12                    ; remaining tensors
.t_lp:
    test    r15, r15
    jz      .t_done
    mov     rax, [rbx]                  ; name len
    lea     rbx, [rbx + rax + 8]
    mov     ecx, [rbx]                  ; n_dims
    add     rbx, 4
    mov     r8, [rbx]                   ; dim0 = K (ne[0])
    xor     r9d, r9d
    cmp     ecx, 2
    jb      .t_skip_dims
    mov     r9, [rbx + 8]               ; dim1 = M (ne[1])
.t_skip_dims:
    lea     rbx, [rbx + rcx*8]
    mov     edx, [rbx]                  ; ggml_type
    mov     r10, [rbx + 4]              ; rel data offset
    add     rbx, 12

    cmp     ecx, 2
    jne     .t_next
    test    r8, 255
    jnz     .t_next
    cmp     r8, 256
    jb      .t_next
    cmp     r9, 128
    jb      .t_next

    cmp     edx, 12
    jne     .chk_q6
    cmp     qword [rel g_gguf_q4_ptr], 0
    jne     .t_next
    mov     [rel g_gguf_q4_ptr], r10    ; temporarily store relative offset
    mov     [rel g_gguf_q4_k], r8
    mov     [rel g_gguf_q4_m], r9
    jmp     .t_next

.chk_q6:
    cmp     edx, 14
    jne     .t_next
    cmp     qword [rel g_gguf_q6_ptr], 0
    jne     .t_next
    mov     [rel g_gguf_q6_ptr], r10
    mov     [rel g_gguf_q6_k], r8
    mov     [rel g_gguf_q6_m], r9

.t_next:
    dec     r15
    jmp     .t_lp

.t_done:
    ; Compute data_off = align32(rbx - r14)
    sub     rbx, r14
    add     rbx, 31
    and     rbx, -32
    add     rbx, r14                    ; data_base = base + data_off

    ; --- Test real Q4_K tensor if found ---
    cmp     qword [rel g_gguf_q4_k], 0
    je      .do_real_q6
    mov     r12, [rel g_gguf_q4_ptr]    ; rel off
    add     r12, rbx                    ; real pointer in mmap'd GGUF!
    mov     r13, [rel g_gguf_q4_k]      ; K

    lea     rdi, [rel msg_gguf_q4]
    call    print_str
    mov     rdi, r13
    call    print_u64
    lea     rdi, [rel msg_gguf_m]
    call    print_str
    mov     rdi, [rel g_gguf_q4_m]
    call    print_u64
    lea     rdi, [rel msg_gguf_off]
    call    print_str
    mov     rdi, r12
    sub     rdi, r14
    call    print_u64
    lea     rdi, [rel msg_nl]
    call    print_str

    ; Upload 128 real rows verbatim to GPU VRAM!
    mov     rax, r13
    shr     rax, 8
    imul    rax, Q4K_BLK_BYTES
    mov     r15, rax                    ; row_stride
    imul    rax, 128                    ; total bytes for 128 rows
    mov     rdi, [rel g_vram_w1]
    mov     rsi, r12
    mov     rdx, rax
    call    gpu_upload

    mov     rdi, [rel g_host_x]
    mov     rsi, r13
    imul    rsi, 32
    call    gen_f32_array
    mov     rdi, [rel g_vram_x]
    mov     rsi, [rel g_host_x]
    mov     rdx, r13
    imul    rdx, 32 * 4
    call    gpu_upload

    mov     rbp, [rel g_ctrl_va]
    ; Real Q4_K embed (row 17)
    mov     dword [rbp + CTRL_STATE_OFF + 0], 17
    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     rax, [rel g_vram_w1]
    mov     [rdx + 0x160], rax
    mov     rax, [rel g_vram_y]
    mov     [rdx + 0x168], rax
    lea     rax, [rbp + CTRL_STATE_OFF]
    mov     [rdx + 0x170], rax
    mov     [rdx + 0x178], r13d
    mov     [rdx + 0x17c], r15d
    mov     rax, r13
    shr     rax, 8
    push    1
    push    9
    lea     rdi, [rel k_embed_q4_k]
    mov     esi, eax
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, r13
    shl     rdx, 2
    call    gpu_download

    mov     rax, r15
    imul    rax, 17
    lea     rdi, [r12 + rax]
    mov     rsi, [rel g_host_ref]
    mov     rdx, r13
    call    cpu_dequant_row_q4_k

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, r13
    lea     rcx, [rel t_real_emb_q4]
    vmovsd  xmm0, [rel d_tol_exact]
    call    check_parity

    ; Real Q4_K matvec (1w & 4w, M=128)
    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     rax, [rel g_vram_y]
    mov     [rdx + 0x160], rax
    mov     rax, [rel g_vram_w1]
    mov     [rdx + 0x168], rax
    mov     rax, [rel g_vram_x]
    mov     [rdx + 0x170], rax
    mov     dword [rdx + 0x178], 128
    mov     [rdx + 0x17c], r13d
    mov     [rdx + 0x180], r15d
    mov     dword [rdx + 0x184], 0

    push    1
    push    9
    lea     rdi, [rel k_matvec_q4_k]
    mov     esi, 128 / 4
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, 128 * 4
    call    gpu_download

    push    0
    push    0
    mov     rdi, r12
    mov     rsi, [rel g_host_x]
    mov     rdx, [rel g_host_ref]
    xor     ecx, ecx
    mov     r8d, 128
    mov     r9, r13
    call    cpu_ref_matvec
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, 128
    lea     rcx, [rel t_real_mv_q4]
    vmovsd  xmm0, [rel d_tol_gemv]
    call    check_parity

    ; 4w
    push    1
    push    9
    lea     rdi, [rel k_matvec_q4_k_4w]
    mov     esi, 128
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16
    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, 128 * 4
    call    gpu_download
    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, 128
    lea     rcx, [rel t_real_mv4_q4]
    vmovsd  xmm0, [rel d_tol_gemv]
    call    check_parity

    ; Real Q4_K HMMA GEMM (B=32, M=128)
    mov     dword [rbp + CTRL_STATE_OFF + 16], 32
    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     rax, [rel g_vram_y]
    mov     [rdx + 0x160], rax
    mov     rax, [rel g_vram_w1]
    mov     [rdx + 0x168], rax
    mov     rax, [rel g_vram_x]
    mov     [rdx + 0x170], rax
    lea     rax, [rbp + CTRL_STATE_OFF]
    mov     [rdx + 0x178], rax
    mov     dword [rdx + 0x180], 128
    mov     [rdx + 0x184], r13d
    mov     [rdx + 0x188], r15d
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 0
    mov     dword [rdx + 0x194], 0

    push    1
    push    17
    lea     rdi, [rel k_gemm_q4_k_hmma_sm86]
    mov     esi, 2
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 128
    mov     r9d, 0x4000
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, 32 * 128 * 4
    call    gpu_download

    push    0
    push    r13
    mov     rdi, r12
    mov     rsi, [rel g_host_x]
    mov     rdx, [rel g_host_ref]
    xor     ecx, ecx
    mov     r8d, 32
    mov     r9d, 128
    call    cpu_ref_gemm
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, 32 * 128
    lea     rcx, [rel t_real_gm_q4]
    vmovsd  xmm0, [rel d_tol_hmma]
    call    check_parity

.do_real_q6:
    cmp     qword [rel g_gguf_q6_k], 0
    je      .unmap_ok
    mov     r12, [rel g_gguf_q6_ptr]
    add     r12, rbx                    ; real Q6_K tensor pointer
    mov     r13, [rel g_gguf_q6_k]      ; K

    lea     rdi, [rel msg_gguf_q6]
    call    print_str
    mov     rdi, r13
    call    print_u64
    lea     rdi, [rel msg_gguf_m]
    call    print_str
    mov     rdi, [rel g_gguf_q6_m]
    call    print_u64
    lea     rdi, [rel msg_gguf_off]
    call    print_str
    mov     rdi, r12
    sub     rdi, r14
    call    print_u64
    lea     rdi, [rel msg_nl]
    call    print_str

    mov     rax, r13
    shr     rax, 8
    imul    rax, Q6K_BLK_BYTES
    mov     r15, rax                    ; row_stride
    imul    rax, 128
    mov     rdi, [rel g_vram_w1]
    mov     rsi, r12
    mov     rdx, rax
    call    gpu_upload

    mov     rdi, [rel g_host_x]
    mov     rsi, r13
    imul    rsi, 32
    call    gen_f32_array
    mov     rdi, [rel g_vram_x]
    mov     rsi, [rel g_host_x]
    mov     rdx, r13
    imul    rdx, 32 * 4
    call    gpu_upload

    mov     rbp, [rel g_ctrl_va]
    ; Real Q6_K embed (row 13)
    mov     dword [rbp + CTRL_STATE_OFF + 0], 13
    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     rax, [rel g_vram_w1]
    mov     [rdx + 0x160], rax
    mov     rax, [rel g_vram_y]
    mov     [rdx + 0x168], rax
    lea     rax, [rbp + CTRL_STATE_OFF]
    mov     [rdx + 0x170], rax
    mov     [rdx + 0x178], r13d
    mov     [rdx + 0x17c], r15d
    mov     rax, r13
    shr     rax, 8
    push    1
    push    9
    lea     rdi, [rel k_embed_q6_k]
    mov     esi, eax
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, r13
    shl     rdx, 2
    call    gpu_download

    mov     rax, r15
    imul    rax, 13
    lea     rdi, [r12 + rax]
    mov     rsi, [rel g_host_ref]
    mov     rdx, r13
    call    cpu_dequant_row_q6_k

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, r13
    lea     rcx, [rel t_real_emb_q6]
    vmovsd  xmm0, [rel d_tol_exact]
    call    check_parity

    ; Real Q6_K matvec (1w & 4w, M=128)
    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     rax, [rel g_vram_y]
    mov     [rdx + 0x160], rax
    mov     rax, [rel g_vram_w1]
    mov     [rdx + 0x168], rax
    mov     rax, [rel g_vram_x]
    mov     [rdx + 0x170], rax
    mov     dword [rdx + 0x178], 128
    mov     [rdx + 0x17c], r13d
    mov     [rdx + 0x180], r15d
    mov     dword [rdx + 0x184], 0

    push    1
    push    9
    lea     rdi, [rel k_matvec_q6_k]
    mov     esi, 128 / 4
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, 128 * 4
    call    gpu_download

    push    0
    push    1                           ; q6_k
    mov     rdi, r12
    mov     rsi, [rel g_host_x]
    mov     rdx, [rel g_host_ref]
    xor     ecx, ecx
    mov     r8d, 128
    mov     r9, r13
    call    cpu_ref_matvec
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, 128
    lea     rcx, [rel t_real_mv_q6]
    vmovsd  xmm0, [rel d_tol_gemv]
    call    check_parity

    push    1
    push    9
    lea     rdi, [rel k_matvec_q6_k_4w]
    mov     esi, 128
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16
    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, 128 * 4
    call    gpu_download
    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, 128
    lea     rcx, [rel t_real_mv4_q6]
    vmovsd  xmm0, [rel d_tol_gemv]
    call    check_parity

    ; Real Q6_K HMMA GEMM (B=32, M=128)
    mov     dword [rbp + CTRL_STATE_OFF + 16], 32
    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     rax, [rel g_vram_y]
    mov     [rdx + 0x160], rax
    mov     rax, [rel g_vram_w1]
    mov     [rdx + 0x168], rax
    mov     rax, [rel g_vram_x]
    mov     [rdx + 0x170], rax
    lea     rax, [rbp + CTRL_STATE_OFF]
    mov     [rdx + 0x178], rax
    mov     dword [rdx + 0x180], 128
    mov     [rdx + 0x184], r13d
    mov     [rdx + 0x188], r15d
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 0
    mov     dword [rdx + 0x194], 0

    push    1
    push    17
    lea     rdi, [rel k_gemm_q6_k_hmma_sm86]
    mov     esi, 2
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 128
    mov     r9d, 0x4000
    call    gpu_launch_chain
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_vram_y]
    mov     rdx, 32 * 128 * 4
    call    gpu_download

    push    1
    push    r13
    mov     rdi, r12
    mov     rsi, [rel g_host_x]
    mov     rdx, [rel g_host_ref]
    xor     ecx, ecx
    mov     r8d, 32
    mov     r9d, 128
    call    cpu_ref_gemm
    add     rsp, 16

    mov     rdi, [rel g_host_y]
    mov     rsi, [rel g_host_ref]
    mov     rdx, 32 * 128
    lea     rcx, [rel t_real_gm_q6]
    vmovsd  xmm0, [rel d_tol_hmma]
    call    check_parity

.unmap_ok:
    mov     rdi, [rel g_gguf_base]
    mov     rsi, [rel g_gguf_size]
    call    sys_munmap
    jmp     .done

.err_close:
    mov     rdi, r12
    call    sys_close
.err_open:
    lea     rdi, [rel msg_gguf_err]
    call    print_str
    jmp     .done
.err_unmap:
    mov     rdi, [rel g_gguf_base]
    mov     rsi, [rel g_gguf_size]
    call    sys_munmap
    lea     rdi, [rel msg_gguf_err]
    call    print_str
.done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Suite 3 & 4: RTX 3090 Throughput Benchmarks (Chained DEPENDENT_QMD0!)
; ============================================================================

; print_dec_row(rdi = lbl, rsi = M, rdx = K, rcx = total_bytes, r8 = avg_ns)
print_dec_row:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 24
    mov     r12, rsi                    ; M
    mov     r13, rdx                    ; K
    mov     r14, rcx                    ; bytes
    mov     [rsp + 0], r8               ; avg_ns

    call    print_str
    mov     rdi, r12
    call    print_u64
    lea     rdi, [rel msg_x]
    call    print_str
    mov     rdi, r13
    call    print_u64
    lea     rdi, [rel msg_pipe_sp]
    call    print_str

    ; time_us = avg_ns / 1000.0
    vcvtsi2sd xmm0, xmm0, qword [rsp + 0]
    mov     eax, 1000
    vcvtsi2sd xmm1, xmm1, eax
    vdivsd  xmm0, xmm0, xmm1
    call    print_f64_2dp
    lea     rdi, [rel msg_us_sep]
    call    print_str

    ; GB/s = bytes / avg_ns (exact: bytes / (ns * 1e-9) / 1e9 = bytes / ns!)
    vcvtsi2sd xmm0, xmm0, r14
    vcvtsi2sd xmm1, xmm1, qword [rsp + 0]
    vdivsd  xmm0, xmm0, xmm1
    call    print_f64_2dp
    lea     rdi, [rel msg_gbs]
    call    print_str

    add     rsp, 24
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; print_pref_row(rdi = lbl, rsi = B, rdx = M, rcx = K, r8 = avg_ns)
print_pref_row:
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r12, rsi                    ; B
    mov     r13, rdx                    ; M
    mov     r14, rcx                    ; K
    mov     r15, r8                     ; avg_ns

    call    print_str
    mov     rdi, r12
    call    print_u64
    lea     rdi, [rel msg_x]
    call    print_str
    mov     rdi, r13
    call    print_u64
    lea     rdi, [rel msg_x]
    call    print_str
    mov     rdi, r14
    call    print_u64
    lea     rdi, [rel msg_pipe_sp]
    call    print_str

    ; time_ms = avg_ns / 1e6
    vcvtsi2sd xmm0, xmm0, r15
    vdivsd  xmm0, xmm0, [rel d_1e6]
    call    print_f64_2dp
    lea     rdi, [rel msg_ms_sep]
    call    print_str

    ; TFLOP/s = (2 * B * M * K) / (avg_ns * 1000.0)
    ; (since 2*B*M*K FLOPs / (avg_ns * 1e-9 s) / 1e12 = 2*B*M*K / (avg_ns * 1e3))
    vcvtsi2sd xmm0, xmm0, r12
    vcvtsi2sd xmm1, xmm1, r13
    vmulsd  xmm0, xmm0, xmm1
    vcvtsi2sd xmm1, xmm1, r14
    vmulsd  xmm0, xmm0, xmm1
    vaddsd  xmm0, xmm0, xmm0            ; 2 * B * M * K
    vcvtsi2sd xmm1, xmm1, r15
    mov     eax, 1000
    vcvtsi2sd xmm2, xmm2, eax
    vmulsd  xmm1, xmm1, xmm2
    vdivsd  xmm0, xmm0, xmm1
    call    print_f64_2dp
    lea     rdi, [rel msg_tflops]
    call    print_str

    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

run_benchmarks:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     rbp, [rel g_ctrl_va]

    ; Fill VRAM buffers cleanly with valid finite weights & activations (zero NaN/subnormal traps!)
    ; Tile size = 8,064,000 bytes = lcm(144, 210) * 1600 = 56,000 Q4_K blocks = 38,400 Q6_K blocks!
    ; Every Q4_K (d, dmin) AND every Q6_K (d) across all 129 MB is 100% aligned and normal FP16!
    mov     rdi, [rel g_host_w1]
    mov     rsi, 56000                  ; 56,000 * 144 = 8,064,000 bytes
    call    gen_q4k_matrix
    ; Clamp every Q6_K d field at (k*210 + 208) to normal FP16 0x2000 (~0.00195)
    mov     rdi, [rel g_host_w1]
    xor     ecx, ecx
.fix_q6_d:
    cmp     ecx, 38400
    jae     .fix_q6_done
    mov     rax, rcx
    imul    rax, Q6K_BLK_BYTES
    mov     word [rdi + rax + 208], 0x2000
    inc     ecx
    jmp     .fix_q6_d
.fix_q6_done:
    ; Tile 8,064,000-byte aligned chunks x 16 = 129,024,000 bytes into g_vram_w1 and g_vram_w2
    xor     ebx, ebx
.tile_w_lp:
    cmp     ebx, 16
    jae     .tile_w_done
    mov     rax, rbx
    imul    rax, 8064000
    mov     rdi, [rel g_vram_w1]
    add     rdi, rax
    mov     rsi, [rel g_host_w1]
    mov     rdx, 8064000
    call    gpu_upload
    mov     rax, rbx
    imul    rax, 8064000
    mov     rdi, [rel g_vram_w2]
    add     rdi, rax
    mov     rsi, [rel g_host_w1]
    mov     rdx, 8064000
    call    gpu_upload
    inc     ebx
    jmp     .tile_w_lp
.tile_w_done:
    ; Tile 4 MiB valid FP32 activations across 64 MiB of g_vram_x
    mov     rdi, [rel g_host_x]
    mov     rsi, (1 << 20)              ; 1M floats = 4 MiB
    call    gen_f32_array
    xor     ebx, ebx
.tile_x_lp:
    cmp     ebx, 16
    jae     .tile_x_done
    mov     rax, rbx
    shl     rax, 22                     ; * 4 MiB
    mov     rdi, [rel g_vram_x]
    add     rdi, rax
    mov     rsi, [rel g_host_x]
    mov     rdx, (4 << 20)
    call    gpu_upload
    inc     ebx
    jmp     .tile_x_lp
.tile_x_done:

    ; --- [3] Decode GEMV Bandwidth Benchmarks ---
    lea     rdi, [rel msg_sec_dec]
    call    print_str
    lea     rdi, [rel msg_hdr_dec]
    call    print_str

    xor     ebx, ebx                    ; shape_idx = 0..NUM_BENCH_SHAPES-1
.dec_lp:
    cmp     ebx, NUM_BENCH_SHAPES
    jae     .dec_done
    lea     rax, [rel bench_shapes]
    mov     rcx, rbx
    shl     rcx, 4
    mov     r12, [rax + rcx]            ; M
    mov     r13, [rax + rcx + 8]        ; K

    ; Q4_K row_stride = (K / 256) * 144 -> r14
    mov     r14, r13
    shr     r14, 8
    imul    r14, Q4K_BLK_BYTES

    ; Setup common cbuf0 for Q4_K GEMV
    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     rax, [rel g_vram_y]
    mov     [rdx + 0x160], rax
    mov     rax, [rel g_vram_w1]
    mov     [rdx + 0x168], rax
    mov     rax, [rel g_vram_x]
    mov     [rdx + 0x170], rax
    mov     [rdx + 0x178], r12d
    mov     [rdx + 0x17c], r13d
    mov     [rdx + 0x180], r14d
    mov     dword [rdx + 0x184], 0
    mov     rax, [rel g_vram_w2]
    mov     [rdx + 0x188], rax

    ; 1) k_matvec_q4_k (warmup 8, measure 40 chained!)
    mov     r15, r12
    shr     r15, 2                      ; grid_x = M / 4
    push    8
    push    9
    lea     rdi, [rel k_matvec_q4_k]
    mov     esi, r15d
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    push    40
    push    9
    lea     rdi, [rel k_matvec_q4_k]
    mov     esi, r15d
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16
    xor     edx, edx
    mov     rcx, 40
    div     rcx                         ; avg_ns
    mov     r8, rax
    mov     rcx, r12
    imul    rcx, r14
    lea     rax, [r12 + r13]
    shl     rax, 2
    add     rcx, rax                    ; total bytes
    lea     rdi, [rel lbl_q4_1w]
    mov     rsi, r12
    mov     rdx, r13
    call    print_dec_row

    ; 2) k_matvec_q4_k_4w (grid_x = M)
    push    8
    push    9
    lea     rdi, [rel k_matvec_q4_k_4w]
    mov     esi, r12d
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    push    40
    push    9
    lea     rdi, [rel k_matvec_q4_k_4w]
    mov     esi, r12d
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16
    xor     edx, edx
    mov     rcx, 40
    div     rcx
    mov     r8, rax
    mov     rcx, r12
    imul    rcx, r14
    lea     rax, [r12 + r13]
    shl     rax, 2
    add     rcx, rax
    lea     rdi, [rel lbl_q4_4w]
    mov     rsi, r12
    mov     rdx, r13
    call    print_dec_row

    ; 3) k_matvec_swiglu_q4_k (on Gate/Up shapes where M > K)
    cmp     r12, r13
    jbe     .skip_sw
    push    8
    push    9
    lea     rdi, [rel k_matvec_swiglu_q4_k]
    mov     esi, r15d
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 64
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    push    32
    push    9
    lea     rdi, [rel k_matvec_swiglu_q4_k]
    mov     esi, r15d
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 64
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16
    xor     edx, edx
    mov     rcx, 32
    div     rcx
    mov     r8, rax
    mov     rcx, r12
    imul    rcx, r14
    shl     rcx, 1                      ; 2 weight matrices (gate + up)
    lea     rax, [r12 + r13]
    shl     rax, 2
    add     rcx, rax
    lea     rdi, [rel lbl_q4_sw]
    mov     rsi, r12
    mov     rdx, r13
    call    print_dec_row
.skip_sw:

    ; 4) Q6_K row_stride = (K / 256) * 210 -> r14
    mov     r14, r13
    shr     r14, 8
    imul    r14, Q6K_BLK_BYTES
    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     [rdx + 0x180], r14d

    ; k_matvec_q6_k
    push    8
    push    9
    lea     rdi, [rel k_matvec_q6_k]
    mov     esi, r15d
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    push    40
    push    9
    lea     rdi, [rel k_matvec_q6_k]
    mov     esi, r15d
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16
    xor     edx, edx
    mov     rcx, 40
    div     rcx
    mov     r8, rax
    mov     rcx, r12
    imul    rcx, r14
    lea     rax, [r12 + r13]
    shl     rax, 2
    add     rcx, rax
    lea     rdi, [rel lbl_q6_1w]
    mov     rsi, r12
    mov     rdx, r13
    call    print_dec_row

    ; k_matvec_q6_k_4w
    push    8
    push    9
    lea     rdi, [rel k_matvec_q6_k_4w]
    mov     esi, r12d
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16

    push    40
    push    9
    lea     rdi, [rel k_matvec_q6_k_4w]
    mov     esi, r12d
    mov     edx, 1
    mov     ecx, 128
    mov     r8d, 48
    mov     r9d, 0x400
    call    gpu_launch_chain
    add     rsp, 16
    xor     edx, edx
    mov     rcx, 40
    div     rcx
    mov     r8, rax
    mov     rcx, r12
    imul    rcx, r14
    lea     rax, [r12 + r13]
    shl     rax, 2
    add     rcx, rax
    lea     rdi, [rel lbl_q6_4w]
    mov     rsi, r12
    mov     rdx, r13
    call    print_dec_row

    inc     ebx
    jmp     .dec_lp

.dec_done:
    ; --- [4] Batched Tensor Core Prefill GEMM Benchmarks (TFLOP/s) ---
    lea     rdi, [rel msg_sec_pref]
    call    print_str
    lea     rdi, [rel msg_hdr_pref]
    call    print_str

    ; Benchmark shapes: 0(4096x4096), 1(12288x4096), 2(4096x12288), 3(5120x5120), 6(25600x5120), 7(5120x25600)
    xor     ebx, ebx
.pref_sh_lp:
    cmp     ebx, NUM_BENCH_SHAPES
    jae     .pref_done
    ; Skip 14B intermediates? Actually run ALL 8 shapes - takes only ~3 seconds total!
    lea     rax, [rel bench_shapes]
    mov     rcx, rbx
    shl     rcx, 4
    mov     r12, [rax + rcx]            ; M
    mov     r13, [rax + rcx + 8]        ; K

    xor     r14d, r14d                  ; batch_idx = 0..2 (32, 128, 512)
.pref_b_lp:
    cmp     r14d, NUM_BENCH_BATCHES
    jae     .pref_sh_next
    lea     rax, [rel bench_batches]
    mov     r15, [rax + r14*8]          ; B

    mov     [rbp + CTRL_STATE_OFF + 16], r15d
    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     rax, [rel g_vram_y]
    mov     [rdx + 0x160], rax
    mov     rax, [rel g_vram_w1]
    mov     [rdx + 0x168], rax
    mov     rax, [rel g_vram_x]
    mov     [rdx + 0x170], rax
    lea     rax, [rbp + CTRL_STATE_OFF]
    mov     [rdx + 0x178], rax
    mov     [rdx + 0x180], r12d         ; M
    mov     [rdx + 0x184], r13d         ; K
    mov     dword [rdx + 0x18c], 0      ; add_res = 0
    mov     dword [rdx + 0x190], 0      ; ldY = 0 -> M
    mov     dword [rdx + 0x194], 0      ; swizzle_xy = 0

    ; grid_x = M / 64, grid_y = ceil(B / 64)
    mov     rax, r12
    shr     rax, 6
    mov     [rsp + 0], rax              ; gx
    lea     rax, [r15 + 63]
    shr     rax, 6
    mov     [rsp + 8], rax              ; gy

    ; Q4_K HMMA GEMM
    mov     rax, r13
    shr     rax, 8
    imul    rax, Q4K_BLK_BYTES
    mov     [rdx + 0x188], eax

    push    4
    push    17
    lea     rdi, [rel k_gemm_q4_k_hmma_sm86]
    mov     esi, [rsp + 16]
    mov     edx, [rsp + 24]
    mov     ecx, 128
    mov     r8d, 128
    mov     r9d, 0x4000
    call    gpu_launch_chain
    add     rsp, 16

    push    16
    push    17
    lea     rdi, [rel k_gemm_q4_k_hmma_sm86]
    mov     esi, [rsp + 16]
    mov     edx, [rsp + 24]
    mov     ecx, 128
    mov     r8d, 128
    mov     r9d, 0x4000
    call    gpu_launch_chain
    add     rsp, 16
    xor     edx, edx
    mov     rcx, 16
    div     rcx
    mov     r8, rax
    lea     rdi, [rel lbl_gm_q4]
    mov     rsi, r15
    mov     rdx, r12
    mov     rcx, r13
    call    print_pref_row

    ; Q6_K HMMA GEMM
    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     rax, r13
    shr     rax, 8
    imul    rax, Q6K_BLK_BYTES
    mov     [rdx + 0x188], eax

    push    4
    push    17
    lea     rdi, [rel k_gemm_q6_k_hmma_sm86]
    mov     esi, [rsp + 16]
    mov     edx, [rsp + 24]
    mov     ecx, 128
    mov     r8d, 128
    mov     r9d, 0x4000
    call    gpu_launch_chain
    add     rsp, 16

    push    16
    push    17
    lea     rdi, [rel k_gemm_q6_k_hmma_sm86]
    mov     esi, [rsp + 16]
    mov     edx, [rsp + 24]
    mov     ecx, 128
    mov     r8d, 128
    mov     r9d, 0x4000
    call    gpu_launch_chain
    add     rsp, 16
    xor     edx, edx
    mov     rcx, 16
    div     rcx
    mov     r8, rax
    lea     rdi, [rel lbl_gm_q6]
    mov     rsi, r15
    mov     rdx, r12
    mov     rcx, r13
    call    print_pref_row

; Compare both arithmetic paths on the 14B and 32B FFN gate shapes.
    cmp     r12d, 17408
    je      .compare_batch
    cmp     r12d, 25600
    jne     .compare_done
.compare_batch:
    cmp     r15d, 128
    jb      .compare_done
%macro TIME_KQUANT_TILE 4
    lea     rdx, [rbp + CTRL_CBUF0_OFF]
    mov     rax, r13
    shr     rax, 8
    imul    rax, %3
    mov     [rdx + 0x188], eax
%if %4 == 8
    mov     rax, [rel g_vram_w2]
    mov     [rdx + 0x170], rax
    add     rax, 16 << 20
    mov     [rdx + 0x198], rax
%else
    mov     rax, [rel g_vram_x]
    mov     [rdx + 0x170], rax
%endif
    %assign _launch 0
    %rep 2
%if _launch == 0
    push    1
%else
    push    4
%endif
    push    17
    lea     rdi, [rel %1]
    mov     esi, r12d
    shr     esi, 6
    lea     edx, [r15 + %4 - 1]
%if %4 == 8
    shr     edx, 3
    mov     ecx, 128
    mov     r9d, 0x400
%else
    shr     edx, 7
    mov     ecx, 256
    mov     r9d, 0x8000
%endif
    mov     r8d, 128
    call    gpu_launch_chain
    add     rsp, 16
    %assign _launch _launch+1
    %endrep
    shr     rax, 2
    mov     r8, rax
    lea     rdi, [rel %2]
    mov     rsi, r15
    mov     rdx, r12
    mov     rcx, r13
    call    print_pref_row
%endmacro
    TIME_KQUANT_TILE k_gemm_q4_k_hmma_64x128, lbl_wide4, 144, 128
    TIME_KQUANT_TILE k_gemm_q6_k_hmma_64x128, lbl_wide6, 210, 128
    TIME_KQUANT_TILE k_gemm_q4_k_imma_sm86, lbl_imma4, 144, 8
    TIME_KQUANT_TILE k_gemm_q6_k_imma_sm86, lbl_imma6, 210, 8
.compare_done:
    inc     r14d
    jmp     .pref_b_lp

.pref_sh_next:
    inc     ebx
    jmp     .pref_sh_lp

.pref_done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Entry Point: _start
; ============================================================================
_start:
    ; Defaults: GPU 1, run both tests & benchmarks, PRNG seed
    mov     qword [rel g_gpu_idx], 1
    mov     qword [rel g_gguf_path], 0
    mov     qword [rel g_run_tests], 1
    mov     qword [rel g_run_bench], 1
    mov     qword [rel g_pass_cnt], 0
    mov     qword [rel g_fail_cnt], 0
    mov     rax, 0x123456789abcdef1
    mov     [rel g_rng_state], rax

    ; Parse CLI args: [rsp] = argc, [rsp+8] = argv[0], ...
    mov     r12, [rsp]                  ; argc
    lea     r13, [rsp + 8]              ; argv
    mov     r14, 1                      ; i = 1
    and     rsp, -16                    ; align stack 16B

.arg_lp:
    cmp     r14, r12
    jae     .args_done
    mov     rbx, [r13 + r14*8]

    mov     rdi, rbx
    lea     rsi, [rel arg_gpu]
    call    str_eq
    test    eax, eax
    jz      .chk_gguf
    inc     r14
    cmp     r14, r12
    jae     .args_done
    mov     rdi, [r13 + r14*8]
    call    parse_u64
    mov     [rel g_gpu_idx], rax
    jmp     .arg_next

.chk_gguf:
    mov     rdi, rbx
    lea     rsi, [rel arg_gguf]
    call    str_eq
    test    eax, eax
    jz      .chk_to
    inc     r14
    cmp     r14, r12
    jae     .args_done
    mov     rax, [r13 + r14*8]
    mov     [rel g_gguf_path], rax
    jmp     .arg_next

.chk_to:
    mov     rdi, rbx
    lea     rsi, [rel arg_test_only]
    call    str_eq
    test    eax, eax
    jz      .chk_bo
    mov     qword [rel g_run_bench], 0
    jmp     .arg_next

.chk_bo:
    mov     rdi, rbx
    lea     rsi, [rel arg_bench_only]
    call    str_eq
    test    eax, eax
    jz      .arg_next
    mov     qword [rel g_run_tests], 0

.arg_next:
    inc     r14
    jmp     .arg_lp

.args_done:
    lea     rdi, [rel msg_banner]
    call    print_str
    lea     rdi, [rel msg_gpu_init]
    call    print_str
    mov     rdi, [rel g_gpu_idx]
    call    print_u64

    ; 1. Initialize selected GPU via raw NVRM/UVM
    mov     rdi, [rel g_gpu_idx]
    call    gpu_init
    test    rax, rax
    jns     .gpu_ok
    neg     rax
    push    rax
    lea     rdi, [rel msg_nl]
    call    print_str
    lea     rdi, [rel msg_init_fail]
    call    print_str
    pop     rdi
    call    print_u64
    lea     rdi, [rel msg_rmstat]
    call    print_str
    lea     rax, [rel g_gpu]
    mov     edi, [rax + 84]
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    print_str
    mov     edi, 1
    call    sys_exit_group

.gpu_ok:
    ; 2. Upload all hand-assembled SM86 SASS kernels to VRAM
    lea     r12, [rel sass_q4k_kernels_end]
    lea     r13, [rel sass_q4k_kernels_start]
    sub     r12, r13                    ; code size
    lea     rdi, [r12 + 0xffff]
    and     rdi, -0x10000               ; 64KB aligned
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_err
    mov     [rel g_code_va], rax
    mov     rdi, rax
    mov     rsi, r13
    mov     rcx, r12
    rep     movsb
    sfence

    lea     rdi, [rel msg_init_ok]
    call    print_str
    mov     rdi, r12
    call    print_u64
    lea     rdi, [rel msg_bytes_nl]
    call    print_str

    ; 3. Allocate control sysmem, staging sysmem, and VRAM buffers
    mov     rdi, 0x40000                ; 256 KiB low-VA sysmem
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_err
    mov     [rel g_ctrl_va], rax

    mov     rdi, STAGE_BYTES
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU)
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_err
    mov     [rel g_stage_va], rax

    mov     rdi, VRAM_W1_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_err
    mov     [rel g_vram_w1], rax

    mov     rdi, VRAM_W2_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_err
    mov     [rel g_vram_w2], rax

    mov     rdi, VRAM_X_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_err
    mov     [rel g_vram_x], rax

    mov     rdi, VRAM_Y_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .alloc_err
    mov     [rel g_vram_y], rax

    ; 4. Allocate host scratch via anonymous mmap
    mov     rdi, HOST_W_BYTES
    call    sys_mmap_anon
    mov     [rel g_host_w1], rax
    mov     rdi, HOST_W_BYTES
    call    sys_mmap_anon
    mov     [rel g_host_w2], rax
    mov     rdi, HOST_X_BYTES
    call    sys_mmap_anon
    mov     [rel g_host_x], rax
    mov     rdi, HOST_Y_BYTES
    call    sys_mmap_anon
    mov     [rel g_host_y], rax
    mov     rdi, HOST_Y_BYTES
    call    sys_mmap_anon
    mov     [rel g_host_y_init], rax
    mov     rdi, HOST_REF_BYTES
    call    sys_mmap_anon
    mov     [rel g_host_ref], rax
    mov     rdi, HOST_DEQ_BYTES
    call    sys_mmap_anon
    mov     [rel g_host_deq], rax

    ; 5. Run Parity Suite
    cmp     qword [rel g_run_tests], 0
    je      .do_bench
    call    run_synthetic_parity
    call    run_real_gguf_parity

    lea     rdi, [rel msg_summary]
    call    print_str
    mov     rdi, [rel g_pass_cnt]
    call    print_u64
    lea     rdi, [rel msg_passed_of]
    call    print_str
    mov     rdi, [rel g_fail_cnt]
    call    print_u64
    lea     rdi, [rel msg_failed_nl]
    call    print_str

.do_bench:
    cmp     qword [rel g_run_bench], 0
    je      .finish
    call    run_benchmarks

.finish:
    xor     edi, edi
    cmp     qword [rel g_fail_cnt], 0
    je      .exit_now
    mov     edi, 1
.exit_now:
    call    sys_exit_group

.alloc_err:
    lea     rdi, [rel msg_alloc_fail]
    call    print_str
    mov     edi, 2
    call    sys_exit_group
