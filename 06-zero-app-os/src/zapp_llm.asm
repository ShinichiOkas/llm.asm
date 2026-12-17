; ============================================================================
; src/zapp_llm.asm — Pure x86-64 NASM AVX2 + FMA + F16C MiniCPM5-2B Engine
;   - Supports ZAPP_DTYPE_Q8_0 (3) + ZAPP_DTYPE_F32 (0)
;   - 100% System V x86-64 ABI compatible with src/zapp_llm.h
;   - Decode:  Q8_0 x ActQ8_0 AVX2 integer GEMV (vpsignb/vpmaddubsw/vpmaddwd/vfmadd231ps)
;              + L3 T0/NTA prefetch + Split-K online FlashAttention
;   - Prefill: PREFILL_B=96, Contiguous 24-wide L1d-optimal X_pack, AVX2 8x8
;              transpose pack, 4x24/4x16/4x8 FMA micro-kernels, fused QKV,
;              fused Gate+Up+SwiGLU -> direct X_pack
;   - Prefix KV-Cache (LCP): exact prefix reuse across calls + zapp_llm_last_kv_hits()
;   - Zero libc, zero libm, zero external dependencies!
; ============================================================================

bits 64
default rel

; ----------------------------------------------------------------------------
; Architectural & Model Constants
; ----------------------------------------------------------------------------
%define ZAPP_MAX_SEQ        3584
%define PREFILL_B           96
%define MAX_THREADS         32
%define L3_RES_LAYERS       7
%define ATTN_TILE_T         64

%define ZAPP_DTYPE_F32      0
%define ZAPP_DTYPE_Q4K      1
%define ZAPP_DTYPE_Q6K      2
%define ZAPP_DTYPE_Q8_0     3

%define BLOCK_Q8_0_SIZE     34
%define ACT_Q8_0_SIZE       64
%define BLOCK_Q8K_SIZE      320
%define ATTN_SLOT_SIZE      4160        ; m[8] (32) + l[8] (32) + o[8][128] (4096)
%define ARGMAX_SLOT_SIZE    64

; ZappMHeader (148 bytes packed)
%define HDR_MAGIC           0x00
%define HDR_DIM             0x08
%define HDR_N_LAYERS        0x0C
%define HDR_FFN_DIM         0x10
%define HDR_N_HEADS         0x14
%define HDR_N_KV_HEADS      0x18
%define HDR_HEAD_DIM        0x1C
%define HDR_VOCAB_SIZE      0x20
%define HDR_N_TENSORS       0x24
%define HDR_RMS_EPS         0x28
%define HDR_ROPE_THETA      0x2C
%define HDR_BOS_ID          0x30
%define HDR_EOS_ID          0x34
%define HDR_IM_START_ID     0x38
%define HDR_IM_END_ID       0x3C
%define HDR_THINK_START_ID  0x40
%define HDR_THINK_END_ID    0x44
%define HDR_NL_NL_ID        0x48
%define HDR_MERGE_HT_CAP    0x4C
%define HDR_TDESC_OFF       0x50
%define HDR_B2T_OFF         0x58
%define HDR_VOFFS_OFF       0x60
%define HDR_VLENS_OFF       0x68
%define HDR_VPOOL_OFF       0x70
%define HDR_VPOOL_SIZE      0x78
%define HDR_MERGE_HT_OFF    0x80
%define HDR_TOTAL_USED      0x88
%define HDR_FLAGS           0x90

; ZappMTensorDesc (16 bytes packed)
%define TD_OFFSET           0x00
%define TD_DTYPE            0x08
%define TD_NBYTES           0x0C

; ZappMMergeSlot (16 bytes packed)
%define MS_LEFT_ID          0x00
%define MS_RIGHT_ID         0x04
%define MS_MERGED_ID        0x08
%define MS_RANK             0x0C

; ZappLlmState (304 bytes — exact match to src/zapp_llm.h)
%define ST_MODEL_BASE       0x000
%define ST_HDR              0x008
%define ST_TDESCS           0x010
%define ST_BYTE_TO_TOK      0x018
%define ST_VOCAB_OFFS       0x020
%define ST_VOCAB_LENS       0x028
%define ST_VOCAB_POOL       0x030
%define ST_MERGE_HT         0x038
%define ST_K_CACHE          0x040
%define ST_V_CACHE          0x048
%define ST_ROPE_COS         0x050
%define ST_ROPE_SIN         0x058
%define ST_X                0x060
%define ST_XB               0x068
%define ST_XB2              0x070
%define ST_Q                0x078
%define ST_K                0x080
%define ST_V                0x088
%define ST_HB               0x090
%define ST_HB2              0x098
%define ST_ATT              0x0A0
%define ST_LOGITS           0x0A8
%define ST_BX               0x0B0
%define ST_BXB              0x0B8
%define ST_BXB2             0x0C0
%define ST_BQ               0x0C8
%define ST_BK               0x0D0
%define ST_BV               0x0D8
%define ST_BHB              0x0E0
%define ST_BHB2             0x0E8
%define ST_X_PACK           0x0F0
%define ST_Q8_BUF           0x0F8
%define ST_Q8_0_BUF         0x100
%define ST_ATTN_SCRATCH     0x108
%define ST_BEST_TOKEN       0x110
%define ST_DISPATCH         0x118
%define ST_READY            0x120
%define ST_ARENA_USED       0x128
%define ST_SIZE             304

; ----------------------------------------------------------------------------
; Public Exports
; ----------------------------------------------------------------------------
global zapp_llm_init
global zapp_llm_quant_name
global zapp_llm_tokenize_raw
global zapp_llm_decode_piece
global zapp_llm_generate_raw
global zapp_llm_last_kv_hits
global zapp_llm_reset_kv

; ============================================================================
; Read-Only Data: Strings, Scalar Double & AVX2 SIMD Constants
; ============================================================================
section .rodata
align 32

; SIMD float32 constants (8x replicated)
c_abs_mask_ps:  times 8 dd 0x7FFFFFFF
c_neg_zero_ps:  times 8 dd 0x80000000
c_one_ps:       times 8 dd 1.0
c_min127_ps:    times 8 dd -127.0
c_max127_ps:    times 8 dd 127.0
c_exp_lo_ps:    times 8 dd -88.0
c_exp_hi_ps:    times 8 dd 88.0
c_inv_ln2_ps:   times 8 dd 1.4426950408889634
c_ln2_hi_ps:    times 8 dd 0.693359375
c_ln2_lo_ps:    times 8 dd -2.12194440e-4
c_exp_c6_ps:    times 8 dd 1.9875691500e-4
c_exp_c5_ps:    times 8 dd 1.3981999507e-3
c_exp_c4_ps:    times 8 dd 8.3334519073e-3
c_exp_c3_ps:    times 8 dd 4.1665795894e-2
c_exp_c2_ps:    times 8 dd 1.6666665459e-1
c_exp_c1_ps:    times 8 dd 5.0000001201e-1
c_127_epi32:    times 8 dd 127
c_one_epi16:    times 16 dw 1

align 8
; Scalar float32 constants
c_f32_zero:     dd 0.0
c_f32_one:      dd 1.0
c_f32_127:      dd 127.0
c_f32_neg88:    dd -88.0
c_f32_pos88:    dd 88.0
c_f32_neg1e30:  dd -1.0e30

; Scalar float64 constants (exact match to zapp_llm.c)
c_f64_zero:     dq 0.0
c_f64_half:     dq 0.5
c_f64_nhalf:    dq -0.5
c_f64_one:      dq 1.0
c_f64_none:     dq -1.0
c_f64_two:      dq 2.0
c_f64_inv_ln2:  dq 1.4426950408889634
c_f64_ln2:      dq 0.6931471805599453
c_f64_two_pi:   dq 6.28318530717958647692
c_f64_pi:       dq 3.14159265358979323846
c_f64_npi:      dq -3.14159265358979323846
c_f64_half_pi:  dq 1.57079632679489661923
c_f64_nhalf_pi: dq -1.57079632679489661923

; Polynomial coefficients (double)
c_f64_inv3:     dq 0.33333333333333333333
c_f64_inv5:     dq 0.2
c_f64_inv6:     dq 0.16666666666666666667
c_f64_inv7:     dq 0.14285714285714285714
c_f64_inv9:     dq 0.11111111111111111111
c_f64_inv11:    dq 0.09090909090909090909
c_f64_inv24:    dq 0.04166666666666666667
c_f64_inv120:   dq 0.00833333333333333333
c_f64_inv720:   dq 0.00138888888888888889
c_f64_inv5040:  dq 0.00019841269841269841
c_f64_inv40320: dq 0.00002480158730158730
c_f64_inv362880:  dq 0.00000275573192239859
c_f64_inv3628800: dq 0.000000275573192239859

; Strings
str_q8_0:       db "Q8_0", 0
str_q4_k_m:     db "Q4_K_M", 0
str_q6_k:       db "Q6_K", 0
str_f32:        db "F32", 0
str_none:       db "NONE", 0
str_think:      db "<think>", 0

; ============================================================================
; BSS: Prompt Token Buffer & Prefix KV-Cache State (outside ZappLlmState!)
; ============================================================================
section .bss
align 64
g_prompt_ids_buf:   resd ZAPP_MAX_SEQ
align 64
g_cached_tokens:    resd ZAPP_MAX_SEQ
g_cached_len:       resd 1
g_last_kv_hits:     resd 1

; ============================================================================
; Code Section
; ============================================================================
section .text

; ----------------------------------------------------------------------------
; Internal freestanding helpers (zero libc dependency)
; ----------------------------------------------------------------------------
; void llm_memset(rdi=dst, esi=val, rdx=n)
llm_memset:
    mov rax, rsi
    mov rcx, rdx
    rep stosb
    ret

; void llm_memcpy(rdi=dst, rsi=src, rdx=n)
llm_memcpy:
    mov rcx, rdx
    rep movsb
    ret

; size_t llm_strlen(rdi=s) -> rax
llm_strlen:
    xor rax, rax
.lp:
    cmp byte [rdi + rax], 0
    je .done
    inc rax
    jmp .lp
.done:
    ret

; int llm_strncmp(rdi=a, rsi=b, rdx=n) -> eax (0 if equal)
llm_strncmp:
    test rdx, rdx
    jz .eq
.lp:
    movzx eax, byte [rdi]
    movzx ecx, byte [rsi]
    cmp eax, ecx
    jne .diff
    test eax, eax
    jz .eq
    inc rdi
    inc rsi
    dec rdx
    jnz .lp
.eq:
    xor eax, eax
    ret
.diff:
    sub eax, ecx
    ret

; ----------------------------------------------------------------------------
; Scalar Double Math for RoPE Table Init: hv_log_d, hv_pow_d, hv_sincos_d
; ----------------------------------------------------------------------------
; double hv_log_d(xmm0=x) -> xmm0
hv_log_d:
    vmovq rax, xmm0
    mov rcx, rax
    shr rcx, 52
    and rcx, 0x7FF
    sub rcx, 1023                       ; e = exponent
    mov rdx, 0x000FFFFFFFFFFFFF
    and rax, rdx
    mov rdx, 0x3FF0000000000000         ; 1023ULL << 52
    or rax, rdx
    vmovq xmm0, rax                     ; m in [1, 2)

    vmovsd xmm1, [rel c_f64_one]
    vsubsd xmm2, xmm0, xmm1             ; m - 1
    vaddsd xmm3, xmm0, xmm1             ; m + 1
    vdivsd xmm0, xmm2, xmm3             ; y = (m-1)/(m+1)
    vmulsd xmm2, xmm0, xmm0             ; y2 = y*y

    vmovsd xmm3, [rel c_f64_inv11]
    vfmadd213sd xmm3, xmm2, [rel c_f64_inv9]
    vfmadd213sd xmm3, xmm2, [rel c_f64_inv7]
    vfmadd213sd xmm3, xmm2, [rel c_f64_inv5]
    vfmadd213sd xmm3, xmm2, [rel c_f64_inv3]
    vfmadd213sd xmm3, xmm2, xmm1        ; 1 + y2*(...)
    vmulsd xmm3, xmm3, xmm0
    vaddsd xmm3, xmm3, xmm3             ; ln_m = 2*y*(...)

    vcvtsi2sd xmm4, xmm4, rcx
    vfmadd231sd xmm3, xmm4, [rel c_f64_ln2]
    vmovapd xmm0, xmm3
    ret

; double hv_pow_d(xmm0=base, xmm1=exp_val) -> xmm0
hv_pow_d:
    sub rsp, 24
    vmovsd [rsp], xmm1
    call hv_log_d                       ; xmm0 = log(base)
    vmulsd xmm0, xmm0, [rsp]            ; lx = exp_val * log(base)
    add rsp, 24

    vmulsd xmm1, xmm0, [rel c_f64_inv_ln2]
    vcomisd xmm0, [rel c_f64_zero]
    jae .pos
    vaddsd xmm1, xmm1, [rel c_f64_nhalf]
    jmp .round
.pos:
    vaddsd xmm1, xmm1, [rel c_f64_half]
.round:
    vcvttsd2si eax, xmm1                ; k = (int)(...)
    vcvtsi2sd xmm2, xmm2, eax
    vfnmadd231sd xmm0, xmm2, [rel c_f64_ln2]  ; r = lx - k*ln2

    vmovsd xmm3, [rel c_f64_inv720]
    vfmadd213sd xmm3, xmm0, [rel c_f64_inv120]
    vfmadd213sd xmm3, xmm0, [rel c_f64_inv24]
    vfmadd213sd xmm3, xmm0, [rel c_f64_inv6]
    vfmadd213sd xmm3, xmm0, [rel c_f64_half]
    vfmadd213sd xmm3, xmm0, [rel c_f64_one]
    vfmadd213sd xmm3, xmm0, [rel c_f64_one]   ; p

    movsxd rax, eax
    add rax, 1023
    shl rax, 52
    vmovq xmm4, rax
    vmulsd xmm0, xmm3, xmm4
    ret

; void hv_sincos_d(xmm0=x) -> xmm0=sin(f32), xmm1=cos(f32)
hv_sincos_d:
    vmovsd xmm5, [rel c_f64_two_pi]
    vdivsd xmm1, xmm0, xmm5
    vcomisd xmm0, [rel c_f64_zero]
    jae .sc_pos
    vaddsd xmm1, xmm1, [rel c_f64_nhalf]
    jmp .sc_q
.sc_pos:
    vaddsd xmm1, xmm1, [rel c_f64_half]
.sc_q:
    vcvttsd2si rax, xmm1
    vcvtsi2sd xmm2, xmm2, rax
    vfnmadd231sd xmm0, xmm2, xmm5       ; x -= q * two_pi

    vcomisd xmm0, [rel c_f64_pi]
    jbe .chk_npi
    vsubsd xmm0, xmm0, xmm5
.chk_npi:
    vcomisd xmm0, [rel c_f64_npi]
    jae .chk_hp
    vaddsd xmm0, xmm0, xmm5
.chk_hp:
    vmovsd xmm4, [rel c_f64_one]        ; sign_c = 1.0
    vcomisd xmm0, [rel c_f64_half_pi]
    jbe .chk_nhp
    vmovsd xmm1, [rel c_f64_pi]
    vsubsd xmm0, xmm1, xmm0             ; x = pi - x
    vmovsd xmm4, [rel c_f64_none]       ; sign_c = -1.0
    jmp .poly
.chk_nhp:
    vcomisd xmm0, [rel c_f64_nhalf_pi]
    jae .poly
    vmovsd xmm1, [rel c_f64_npi]
    vsubsd xmm0, xmm1, xmm0             ; x = -pi - x
    vmovsd xmm4, [rel c_f64_none]       ; sign_c = -1.0
.poly:
    vmulsd xmm2, xmm0, xmm0             ; x2 = x*x

    ; s = x * (1 - x2*(1/6 - x2*(1/120 - x2*(1/5040 - x2*(1/362880)))))
    vmovsd xmm3, [rel c_f64_inv362880]
    vfnmadd213sd xmm3, xmm2, [rel c_f64_inv5040]
    vfnmadd213sd xmm3, xmm2, [rel c_f64_inv120]
    vfnmadd213sd xmm3, xmm2, [rel c_f64_inv6]
    vfnmadd213sd xmm3, xmm2, [rel c_f64_one]
    vmulsd xmm3, xmm3, xmm0             ; sin(x) double

    ; c = 1 - x2*(0.5 - x2*(1/24 - x2*(1/720 - x2*(1/40320 - x2*(1/3628800)))))
    vmovsd xmm5, [rel c_f64_inv3628800]
    vfnmadd213sd xmm5, xmm2, [rel c_f64_inv40320]
    vfnmadd213sd xmm5, xmm2, [rel c_f64_inv720]
    vfnmadd213sd xmm5, xmm2, [rel c_f64_inv24]
    vfnmadd213sd xmm5, xmm2, [rel c_f64_half]
    vfnmadd213sd xmm5, xmm2, [rel c_f64_one]
    vmulsd xmm5, xmm5, xmm4             ; cos(x) * sign_c double

    vcvtsd2ss xmm0, xmm0, xmm3          ; (float)s
    vcvtsd2ss xmm1, xmm1, xmm5          ; (float)(c * sign_c)
    ret

; ----------------------------------------------------------------------------
; Public: int zapp_llm_last_kv_hits(void)
; ----------------------------------------------------------------------------
zapp_llm_last_kv_hits:
    mov eax, [rel g_last_kv_hits]
    ret

; ----------------------------------------------------------------------------
; Public: void zapp_llm_reset_kv(void)
; ----------------------------------------------------------------------------
zapp_llm_reset_kv:
    mov dword [rel g_cached_len], 0
    mov dword [rel g_last_kv_hits], 0
    ret

; ----------------------------------------------------------------------------
; Public: const char *zapp_llm_quant_name(const ZappLlmState *st)
; ----------------------------------------------------------------------------
zapp_llm_quant_name:
    test rdi, rdi
    jz .ret_none
    cmp byte [rdi + ST_READY], 0
    je .ret_none
    mov rax, [rdi + ST_TDESCS]
    test rax, rax
    jz .ret_none
    mov rcx, [rdi + ST_HDR]
    test rcx, rcx
    jz .ret_none

    mov edx, [rcx + HDR_N_TENSORS]
    cmp edx, 4
    jbe .use_t0
    mov eax, [rax + 4 * 16 + TD_DTYPE]
    jmp .check_dt
.use_t0:
    mov eax, [rax + TD_DTYPE]
.check_dt:
    cmp eax, ZAPP_DTYPE_Q8_0
    je .ret_q8
    cmp eax, ZAPP_DTYPE_Q4K
    je .ret_q4k
    cmp eax, ZAPP_DTYPE_Q6K
    je .ret_q6k
    lea rax, [rel str_f32]
    ret
.ret_q8:
    lea rax, [rel str_q8_0]
    ret
.ret_q4k:
    lea rax, [rel str_q4_k_m]
    ret
.ret_q6k:
    lea rax, [rel str_q6_k]
    ret
.ret_none:
    lea rax, [rel str_none]
    ret

; ----------------------------------------------------------------------------
; Public: bool zapp_llm_init(rdi=st, rsi=model_base, rdx=arena_512mb, rcx=dispatch)
; ----------------------------------------------------------------------------
; Helper macro for 64-byte aligned arena bump allocation:
;   ARENA_ALLOC st_reg, field_off, ptr_reg, size_reg
%macro ARENA_ALLOC 4
    add %3, 63
    and %3, -64
    mov [%1 + %2], %3
    add %3, %4
%endmacro

zapp_llm_init:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 552                        ; inv_freqs[64] (512B) + locals + 16B align

    mov r12, rdi                        ; st
    mov r13, rsi                        ; model_base
    mov r14, rdx                        ; arena_512mb
    mov r15, rcx                        ; dispatch

    ; Zero *st (304 bytes) and reset Prefix KV-Cache
    mov rdi, r12
    xor esi, esi
    mov edx, ST_SIZE
    call llm_memset
    mov dword [rel g_cached_len], 0
    mov dword [rel g_last_kv_hits], 0

    ; Validate magic == "ZAPP5M01"
    mov rax, 0x31304D355050415A         ; "ZAPP5M01" little-endian
    cmp [r13 + HDR_MAGIC], rax
    jne .init_fail

    ; Populate header & table pointers
    mov [r12 + ST_MODEL_BASE], r13
    mov [r12 + ST_HDR], r13
    mov rax, [r13 + HDR_TDESC_OFF]
    add rax, r13
    mov [r12 + ST_TDESCS], rax
    mov rax, [r13 + HDR_B2T_OFF]
    add rax, r13
    mov [r12 + ST_BYTE_TO_TOK], rax
    mov rax, [r13 + HDR_VOFFS_OFF]
    add rax, r13
    mov [r12 + ST_VOCAB_OFFS], rax
    mov rax, [r13 + HDR_VLENS_OFF]
    add rax, r13
    mov [r12 + ST_VOCAB_LENS], rax
    mov rax, [r13 + HDR_VPOOL_OFF]
    add rax, r13
    mov [r12 + ST_VOCAB_POOL], rax
    mov rax, [r13 + HDR_MERGE_HT_OFF]
    add rax, r13
    mov [r12 + ST_MERGE_HT], rax
    mov [r12 + ST_DISPATCH], r15

    ; Arena bump allocator (rbx = ptr)
    mov rbx, r14

    ; kv_dim = n_kv_heads * head_dim
    mov eax, [r13 + HDR_N_KV_HEADS]
    imul eax, [r13 + HDR_HEAD_DIM]
    mov r8d, eax                        ; r8 = kv_dim

    ; k_cache & v_cache: n_layers * ZAPP_MAX_SEQ * kv_dim * 2
    mov eax, [r13 + HDR_N_LAYERS]
    imul rax, ZAPP_MAX_SEQ
    imul rax, r8
    shl rax, 1
    ARENA_ALLOC r12, ST_K_CACHE, rbx, rax
    ARENA_ALLOC r12, ST_V_CACHE, rbx, rax

    ; rope_cos & rope_sin: ZAPP_MAX_SEQ * head_dim * 4
    mov eax, [r13 + HDR_HEAD_DIM]
    imul rax, ZAPP_MAX_SEQ
    shl rax, 2
    ARENA_ALLOC r12, ST_ROPE_COS, rbx, rax
    ARENA_ALLOC r12, ST_ROPE_SIN, rbx, rax

    ; x, xb, xb2, q: dim * 4
    mov eax, [r13 + HDR_DIM]
    shl rax, 2
    mov r9, rax                         ; r9 = dim * 4
    ARENA_ALLOC r12, ST_X, rbx, r9
    ARENA_ALLOC r12, ST_XB, rbx, r9
    ARENA_ALLOC r12, ST_XB2, rbx, r9
    ARENA_ALLOC r12, ST_Q, rbx, r9

    ; k, v: kv_dim * 4
    mov rax, r8
    shl rax, 2
    mov r10, rax                        ; r10 = kv_dim * 4
    ARENA_ALLOC r12, ST_K, rbx, r10
    ARENA_ALLOC r12, ST_V, rbx, r10

    ; hb: ffn_dim * 4
    mov eax, [r13 + HDR_FFN_DIM]
    shl rax, 2
    mov r11, rax                        ; r11 = ffn_dim * 4
    ARENA_ALLOC r12, ST_HB, rbx, r11

    ; hb2, att, logits: 16 * 4 = 64
    mov rax, 64
    ARENA_ALLOC r12, ST_HB2, rbx, rax
    ARENA_ALLOC r12, ST_ATT, rbx, rax
    ARENA_ALLOC r12, ST_LOGITS, rbx, rax

    ; bx, bxb: PREFILL_B * dim * 4
    mov rax, r9
    imul rax, PREFILL_B
    mov [rsp + 512], rax                ; save PREFILL_B * dim * 4
    ARENA_ALLOC r12, ST_BX, rbx, rax
    ARENA_ALLOC r12, ST_BXB, rbx, rax

    ; bxb2: 64
    mov rax, 64
    ARENA_ALLOC r12, ST_BXB2, rbx, rax

    ; bq: PREFILL_B * dim * 4
    mov rax, [rsp + 512]
    ARENA_ALLOC r12, ST_BQ, rbx, rax

    ; bk, bv: PREFILL_B * kv_dim * 4
    mov rax, r10
    imul rax, PREFILL_B
    ARENA_ALLOC r12, ST_BK, rbx, rax
    ARENA_ALLOC r12, ST_BV, rbx, rax

    ; bhb: PREFILL_B * ffn_dim * 4
    mov rax, r11
    imul rax, PREFILL_B
    ARENA_ALLOC r12, ST_BHB, rbx, rax

    ; bhb2: 64
    mov rax, 64
    ARENA_ALLOC r12, ST_BHB2, rbx, rax

    ; x_pack: PREFILL_B * dim * 4
    mov rax, [rsp + 512]
    ARENA_ALLOC r12, ST_X_PACK, rbx, rax

    ; q8_buf: ((ffn_dim >> 8) + 1) * 320
    mov eax, [r13 + HDR_FFN_DIM]
    shr eax, 8
    inc eax
    imul rax, BLOCK_Q8K_SIZE
    ARENA_ALLOC r12, ST_Q8_BUF, rbx, rax

    ; q8_0_buf: ((ffn_dim >> 5) + 1) * 64
    mov eax, [r13 + HDR_FFN_DIM]
    shr eax, 5
    inc eax
    shl rax, 6
    ARENA_ALLOC r12, ST_Q8_0_BUF, rbx, rax

    ; attn_scratch: MAX_THREADS * ATTN_SLOT_SIZE
    mov rax, MAX_THREADS * ATTN_SLOT_SIZE
    ARENA_ALLOC r12, ST_ATTN_SCRATCH, rbx, rax

    ; Store arena_used_bytes
    sub rbx, r14
    mov [r12 + ST_ARENA_USED], rbx

    ; Precompute inv_freqs[0..half-1] at [rsp + 0..511]
    mov r14d, [r13 + HDR_HEAD_DIM]      ; hd
    mov r15d, r14d
    shr r15d, 1                         ; half = hd / 2
    xor ebx, ebx                        ; i = 0
.inv_freq_loop:
    cmp ebx, r15d
    jge .inv_freq_done
    vcvtss2sd xmm0, xmm0, [r13 + HDR_ROPE_THETA]
    lea eax, [ebx + ebx]
    vcvtsi2sd xmm1, xmm1, eax
    vcvtsi2sd xmm2, xmm2, r14d
    vdivsd xmm1, xmm1, xmm2
    call hv_pow_d                       ; xmm0 = pow(rope_theta, 2*i/hd)
    vmovsd xmm1, [rel c_f64_one]
    vdivsd xmm0, xmm1, xmm0
    vmovsd [rsp + rbx * 8], xmm0
    inc ebx
    jmp .inv_freq_loop
.inv_freq_done:

    ; Fill rope_cos and rope_sin tables for pos = 0..ZAPP_MAX_SEQ-1
    xor ebx, ebx                        ; pos = 0
.rope_pos_loop:
    cmp ebx, ZAPP_MAX_SEQ
    jge .rope_done
    mov rax, rbx
    imul rax, r14                       ; pos * hd
    shl rax, 2                          ; byte offset
    mov r8, [r12 + ST_ROPE_COS]
    add r8, rax                         ; cd
    mov r9, [r12 + ST_ROPE_SIN]
    add r9, rax                         ; sd
    mov [rsp + 512], r8
    mov [rsp + 520], r9

    xor r10d, r10d                      ; i = 0
.rope_i_loop:
    cmp r10d, r15d
    jge .rope_pos_next
    vcvtsi2sd xmm0, xmm0, ebx
    vmulsd xmm0, xmm0, [rsp + r10 * 8]
    mov [rsp + 528], r10
    call hv_sincos_d                    ; xmm0 = s (f32), xmm1 = c (f32)
    mov r10, [rsp + 528]
    mov r8, [rsp + 512]
    mov r9, [rsp + 520]
    vmovss [r8 + r10 * 8 + 0], xmm1
    vmovss [r8 + r10 * 8 + 4], xmm1
    vxorps xmm2, xmm0, [rel c_neg_zero_ps]
    vmovss [r9 + r10 * 8 + 0], xmm2     ; -s
    vmovss [r9 + r10 * 8 + 4], xmm0     ; +s
    inc r10d
    jmp .rope_i_loop
.rope_pos_next:
    inc ebx
    jmp .rope_pos_loop
.rope_done:

    mov byte [r12 + ST_READY], 1
    vzeroupper
    mov eax, 1
    jmp .init_ret

.init_fail:
    vzeroupper
    xor eax, eax
.init_ret:
    add rsp, 552
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
; ============================================================================
; Part 2: AVX2 + FMA + F16C Math, RMSNorm, RoPE, Quantize, Q8_0 Kernels
; ============================================================================

; ----------------------------------------------------------------------------
; Macros: FAST_EXP8_PS (ymm0 -> ymm0; clobbers ymm1..ymm3)
;         HSUM256_PS   (ymm0 -> xmm0; clobbers xmm1)
;         HMAX256_PS   (ymm0 -> xmm0; clobbers xmm1)
; ----------------------------------------------------------------------------
%macro FAST_EXP8_PS 0
    vmaxps      ymm0, ymm0, [rel c_exp_lo_ps]
    vminps      ymm0, ymm0, [rel c_exp_hi_ps]
    vmulps      ymm1, ymm0, [rel c_inv_ln2_ps]
    vroundps    ymm1, ymm1, 0x08
    vfnmadd231ps ymm0, ymm1, [rel c_ln2_hi_ps]
    vfnmadd231ps ymm0, ymm1, [rel c_ln2_lo_ps]
    vmovaps     ymm2, [rel c_exp_c6_ps]
    vfmadd213ps ymm2, ymm0, [rel c_exp_c5_ps]
    vfmadd213ps ymm2, ymm0, [rel c_exp_c4_ps]
    vfmadd213ps ymm2, ymm0, [rel c_exp_c3_ps]
    vfmadd213ps ymm2, ymm0, [rel c_exp_c2_ps]
    vfmadd213ps ymm2, ymm0, [rel c_exp_c1_ps]
    vmulps      ymm3, ymm0, ymm0
    vaddps      ymm0, ymm0, [rel c_one_ps]
    vfmadd213ps ymm2, ymm3, ymm0
    vcvtps2dq   ymm1, ymm1
    vpaddd      ymm1, ymm1, [rel c_127_epi32]
    vpslld      ymm1, ymm1, 23
    vmulps      ymm0, ymm2, ymm1
%endmacro

%macro HSUM256_PS 0
    vextractf128 xmm1, ymm0, 1
    vaddps       xmm0, xmm0, xmm1
    vmovshdup    xmm1, xmm0
    vaddps       xmm0, xmm0, xmm1
    vmovhlps     xmm1, xmm1, xmm0
    vaddss       xmm0, xmm0, xmm1
%endmacro

%macro HMAX256_PS 0
    vextractf128 xmm1, ymm0, 1
    vmaxps       xmm0, xmm0, xmm1
    vmovshdup    xmm1, xmm0
    vmaxps       xmm0, xmm0, xmm1
    vmovhlps     xmm1, xmm1, xmm0
    vmaxss       xmm0, xmm0, xmm1
%endmacro

; ----------------------------------------------------------------------------
; float hv_expf(xmm0=x) -> xmm0 (exact double-precision polynomial match to C)
; Clobbers: rax, xmm0..xmm4
; ----------------------------------------------------------------------------
hv_expf:
    vcomiss xmm0, [rel c_f32_neg88]
    jae .not_under
    vxorps xmm0, xmm0, xmm0
    ret
.not_under:
    vminss xmm0, xmm0, [rel c_f32_pos88]
    vcvtss2sd xmm0, xmm0, xmm0          ; (double)x
    vmulsd xmm1, xmm0, [rel c_f64_inv_ln2]
    vcomisd xmm0, [rel c_f64_zero]
    jae .pos
    vaddsd xmm1, xmm1, [rel c_f64_nhalf]
    jmp .rnd
.pos:
    vaddsd xmm1, xmm1, [rel c_f64_half]
.rnd:
    vcvttsd2si eax, xmm1                ; k
    vcvtsi2sd xmm2, xmm2, eax
    vfnmadd231sd xmm0, xmm2, [rel c_f64_ln2]  ; r = x - k*ln2

    vmovsd xmm3, [rel c_f64_inv720]
    vfmadd213sd xmm3, xmm0, [rel c_f64_inv120]
    vfmadd213sd xmm3, xmm0, [rel c_f64_inv24]
    vfmadd213sd xmm3, xmm0, [rel c_f64_inv6]
    vfmadd213sd xmm3, xmm0, [rel c_f64_half]
    vfmadd213sd xmm3, xmm0, [rel c_f64_one]
    vfmadd213sd xmm3, xmm0, [rel c_f64_one]

    movsxd rax, eax
    add rax, 1023
    shl rax, 52
    vmovq xmm4, rax
    vmulsd xmm3, xmm3, xmm4
    vcvtsd2ss xmm0, xmm0, xmm3
    ret

; ----------------------------------------------------------------------------
; void rmsnorm(rdi=out, rsi=x, rdx=w, ecx=n, xmm0=eps)
; Requires n % 32 == 0 (MiniCPM5-2B dim=2048).
; ----------------------------------------------------------------------------
rmsnorm:
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
    vxorps ymm4, ymm4, ymm4

    mov eax, ecx
    shl rax, 2                          ; byte length = n * 4
    xor r8, r8
.sum_lp:
    vmovups ymm5, [rsi + r8 +  0]
    vmovups ymm6, [rsi + r8 + 32]
    vmovups ymm7, [rsi + r8 + 64]
    vmovups ymm8, [rsi + r8 + 96]
    vfmadd231ps ymm1, ymm5, ymm5
    vfmadd231ps ymm2, ymm6, ymm6
    vfmadd231ps ymm3, ymm7, ymm7
    vfmadd231ps ymm4, ymm8, ymm8
    add r8, 128
    cmp r8, rax
    jb .sum_lp

    vaddps ymm1, ymm1, ymm2
    vaddps ymm3, ymm3, ymm4
    vaddps ymm5, ymm1, ymm3             ; preserve xmm0=eps!
    vextractf128 xmm6, ymm5, 1
    vaddps xmm5, xmm5, xmm6
    vmovshdup xmm6, xmm5
    vaddps xmm5, xmm5, xmm6
    vmovhlps xmm6, xmm6, xmm5
    vaddss xmm5, xmm5, xmm6             ; sum(x^2)

    vcvtsi2ss xmm6, xmm6, ecx
    vdivss xmm5, xmm5, xmm6
    vaddss xmm5, xmm5, xmm0             ; ss = mean(x^2) + eps
    vsqrtss xmm5, xmm5, xmm5
    vmovss xmm6, [rel c_f32_one]
    vdivss xmm5, xmm6, xmm5             ; inv = 1 / sqrt(ss)
    vbroadcastss ymm5, xmm5

    xor r8, r8
.scale_lp:
    vmovups ymm1, [rsi + r8 +  0]
    vmovups ymm2, [rsi + r8 + 32]
    vmovups ymm3, [rsi + r8 + 64]
    vmovups ymm4, [rsi + r8 + 96]
    vmulps ymm1, ymm1, ymm5
    vmulps ymm2, ymm2, ymm5
    vmulps ymm3, ymm3, ymm5
    vmulps ymm4, ymm4, ymm5
    vmulps ymm1, ymm1, [rdx + r8 +  0]
    vmulps ymm2, ymm2, [rdx + r8 + 32]
    vmulps ymm3, ymm3, [rdx + r8 + 64]
    vmulps ymm4, ymm4, [rdx + r8 + 96]
    vmovups [rdi + r8 +  0], ymm1
    vmovups [rdi + r8 + 32], ymm2
    vmovups [rdi + r8 + 64], ymm3
    vmovups [rdi + r8 + 96], ymm4
    add r8, 128
    cmp r8, rax
    jb .scale_lp
    ret

; ----------------------------------------------------------------------------
; void apply_rope_head_avx2(rdi=vec, rsi=cos2, rdx=sin2, ecx=hd)
; ----------------------------------------------------------------------------
apply_rope_head_avx2:
    mov eax, ecx
    shl rax, 2
    xor r8, r8
.lp:
    vmovups ymm0, [rdi + r8]
    vpermilps ymm1, ymm0, 0xB1
    vmulps ymm1, ymm1, [rdx + r8]
    vfmadd231ps ymm1, ymm0, [rsi + r8]
    vmovups [rdi + r8], ymm1
    add r8, 32
    cmp r8, rax
    jb .lp
    ret

; ----------------------------------------------------------------------------
; void store_f32_as_f16(rdi=uint16_t *dst, rsi=const float *src, edx=n)
; ----------------------------------------------------------------------------
store_f32_as_f16:
    xor r8, r8
    mov ecx, edx
    shr ecx, 3                          ; n / 8
.lp:
    vmovups ymm0, [rsi + r8 * 2]
    vcvtps2ph xmm0, ymm0, 0x00
    vmovdqu [rdi + r8], xmm0
    add r8, 16
    dec ecx
    jnz .lp
    ret

; ----------------------------------------------------------------------------
; void quantize_row_q8_0(rdi=const float *x, rsi=ActQ8_0 *y, edx=cols)
; ----------------------------------------------------------------------------
quantize_row_q8_0:
    shr edx, 5                          ; nb32 = cols >> 5
    vmovaps ymm10, [rel c_abs_mask_ps]
    vmovaps ymm11, [rel c_min127_ps]
    vmovaps ymm12, [rel c_max127_ps]
    vmovss  xmm13, [rel c_f32_127]
    vxorps  ymm14, ymm14, ymm14
.blk_lp:
    vandps ymm0, ymm10, [rdi +  0]
    vandps ymm1, ymm10, [rdi + 32]
    vandps ymm2, ymm10, [rdi + 64]
    vandps ymm3, ymm10, [rdi + 96]
    vmaxps ymm0, ymm0, ymm1
    vmaxps ymm2, ymm2, ymm3
    vmaxps ymm0, ymm0, ymm2
    HMAX256_PS                          ; xmm0 = amax

    vucomiss xmm0, xmm14
    je .is_zero

    vdivss xmm2, xmm13, xmm0            ; iscale = 127.0f / amax
    vdivss xmm3, xmm0, xmm13            ; d      = amax / 127.0f
    vmovss [rsi + 32], xmm3
    vbroadcastss ymm2, xmm2             ; vis

    vmulps ymm4, ymm2, [rdi +  0]
    vmulps ymm5, ymm2, [rdi + 32]
    vmulps ymm6, ymm2, [rdi + 64]
    vmulps ymm7, ymm2, [rdi + 96]

    vminps ymm4, ymm4, ymm12
    vminps ymm5, ymm5, ymm12
    vminps ymm6, ymm6, ymm12
    vminps ymm7, ymm7, ymm12
    vmaxps ymm4, ymm4, ymm11
    vmaxps ymm5, ymm5, ymm11
    vmaxps ymm6, ymm6, ymm11
    vmaxps ymm7, ymm7, ymm11

    vcvtps2dq ymm4, ymm4
    vcvtps2dq ymm5, ymm5
    vcvtps2dq ymm6, ymm6
    vcvtps2dq ymm7, ymm7

    vpackssdw ymm4, ymm4, ymm5
    vpermq    ymm4, ymm4, 0xD8
    vpackssdw ymm6, ymm6, ymm7
    vpermq    ymm6, ymm6, 0xD8
    vpacksswb ymm4, ymm4, ymm6
    vpermq    ymm4, ymm4, 0xD8
    vmovdqa   [rsi], ymm4
    jmp .next_blk

.is_zero:
    vmovss  [rsi + 32], xmm14
    vmovdqa [rsi], ymm14
.next_blk:
    add rdi, 128
    add rsi, ACT_Q8_0_SIZE
    dec edx
    jnz .blk_lp
    ret

; ----------------------------------------------------------------------------
; float dot_q8_0_q8_0(rdi=const BlockQ8_0 *row, rsi=const ActQ8_0 *y,
;                     edx=nb32, ecx=use_nta) -> xmm0
; Unrolled 2 blocks/iter with dual FMA accumulators & branch-free prefetch.
; ----------------------------------------------------------------------------
dot_q8_0_q8_0:
    vmovdqa ymm15, [rel c_one_epi16]
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    test ecx, ecx
    jnz .loop_nta

align 16
.loop_t0:
    prefetcht0 [rdi + 512]
    prefetcht0 [rdi + 576]

    movzx eax, word [rdi]
    vmovd xmm4, eax
    vcvtph2ps xmm4, xmm4
    vmulss xmm4, xmm4, dword [rsi + 32]
    vbroadcastss ymm4, xmm4
    vmovdqu ymm2, [rdi + 2]
    vmovdqa ymm3, [rsi]
    vpsignb ymm5, ymm2, ymm2
    vpsignb ymm6, ymm3, ymm2
    vpmaddubsw ymm5, ymm5, ymm6
    vpmaddwd ymm5, ymm5, ymm15
    vcvtdq2ps ymm5, ymm5
    vfmadd231ps ymm0, ymm4, ymm5

    movzx eax, word [rdi + 34]
    vmovd xmm7, eax
    vcvtph2ps xmm7, xmm7
    vmulss xmm7, xmm7, dword [rsi + 96]
    vbroadcastss ymm7, xmm7
    vmovdqu ymm8, [rdi + 36]
    vmovdqa ymm9, [rsi + 64]
    vpsignb ymm10, ymm8, ymm8
    vpsignb ymm11, ymm9, ymm8
    vpmaddubsw ymm10, ymm10, ymm11
    vpmaddwd ymm10, ymm10, ymm15
    vcvtdq2ps ymm10, ymm10
    vfmadd231ps ymm1, ymm7, ymm10

    add rdi, 68
    add rsi, 128
    sub edx, 2
    jnz .loop_t0
    jmp .reduce

align 16
.loop_nta:
    prefetchnta [rdi + 512]
    prefetchnta [rdi + 576]

    movzx eax, word [rdi]
    vmovd xmm4, eax
    vcvtph2ps xmm4, xmm4
    vmulss xmm4, xmm4, dword [rsi + 32]
    vbroadcastss ymm4, xmm4
    vmovdqu ymm2, [rdi + 2]
    vmovdqa ymm3, [rsi]
    vpsignb ymm5, ymm2, ymm2
    vpsignb ymm6, ymm3, ymm2
    vpmaddubsw ymm5, ymm5, ymm6
    vpmaddwd ymm5, ymm5, ymm15
    vcvtdq2ps ymm5, ymm5
    vfmadd231ps ymm0, ymm4, ymm5

    movzx eax, word [rdi + 34]
    vmovd xmm7, eax
    vcvtph2ps xmm7, xmm7
    vmulss xmm7, xmm7, dword [rsi + 96]
    vbroadcastss ymm7, xmm7
    vmovdqu ymm8, [rdi + 36]
    vmovdqa ymm9, [rsi + 64]
    vpsignb ymm10, ymm8, ymm8
    vpsignb ymm11, ymm9, ymm8
    vpmaddubsw ymm10, ymm10, ymm11
    vpmaddwd ymm10, ymm10, ymm15
    vcvtdq2ps ymm10, ymm10
    vfmadd231ps ymm1, ymm7, ymm10

    add rdi, 68
    add rsi, 128
    sub edx, 2
    jnz .loop_nta

.reduce:
    vaddps ymm0, ymm0, ymm1
    HSUM256_PS
    ret

; ----------------------------------------------------------------------------
; Dual-row Q8_0 decode dot product (shares ActQ8_0 loads across 2 weight rows!)
; (rdi=row0, rsi=row1, rdx=y, ecx=nb32, r8d=use_nta) -> xmm0=dot0, xmm1=dot1
; Bit-for-bit identical per-row accumulation order to dot_q8_0_q8_0!
; ----------------------------------------------------------------------------
dot_q8_0_q8_0_x2:
    vmovdqa ymm15, [rel c_one_epi16]
    vxorps  ymm0, ymm0, ymm0            ; row0 acc0
    vxorps  ymm1, ymm1, ymm1            ; row0 acc1
    vxorps  ymm2, ymm2, ymm2            ; row1 acc0
    vxorps  ymm3, ymm3, ymm3            ; row1 acc1
    test r8d, r8d
    jnz .x2_nta

align 16
.x2_t0:
    prefetcht0 [rdi + 512]
    prefetcht0 [rdi + 576]
    prefetcht0 [rsi + 512]
    prefetcht0 [rsi + 576]

    ; Block 0 (even)
    vmovdqa ymm4, [rdx]                 ; qx0
    vmovss  xmm5, dword [rdx + 32]      ; dx0

    movzx eax, word [rdi]
    vmovd xmm6, eax
    vcvtph2ps xmm6, xmm6
    vmulss xmm6, xmm6, xmm5
    vbroadcastss ymm6, xmm6
    vmovdqu ymm7, [rdi + 2]
    vpsignb ymm8, ymm7, ymm7
    vpsignb ymm9, ymm4, ymm7
    vpmaddubsw ymm8, ymm8, ymm9
    vpmaddwd ymm8, ymm8, ymm15
    vcvtdq2ps ymm8, ymm8
    vfmadd231ps ymm0, ymm6, ymm8

    movzx eax, word [rsi]
    vmovd xmm6, eax
    vcvtph2ps xmm6, xmm6
    vmulss xmm6, xmm6, xmm5
    vbroadcastss ymm6, xmm6
    vmovdqu ymm7, [rsi + 2]
    vpsignb ymm8, ymm7, ymm7
    vpsignb ymm9, ymm4, ymm7
    vpmaddubsw ymm8, ymm8, ymm9
    vpmaddwd ymm8, ymm8, ymm15
    vcvtdq2ps ymm8, ymm8
    vfmadd231ps ymm2, ymm6, ymm8

    ; Block 1 (odd)
    vmovdqa ymm4, [rdx + 64]            ; qx1
    vmovss  xmm5, dword [rdx + 96]      ; dx1

    movzx eax, word [rdi + 34]
    vmovd xmm6, eax
    vcvtph2ps xmm6, xmm6
    vmulss xmm6, xmm6, xmm5
    vbroadcastss ymm6, xmm6
    vmovdqu ymm7, [rdi + 36]
    vpsignb ymm8, ymm7, ymm7
    vpsignb ymm9, ymm4, ymm7
    vpmaddubsw ymm8, ymm8, ymm9
    vpmaddwd ymm8, ymm8, ymm15
    vcvtdq2ps ymm8, ymm8
    vfmadd231ps ymm1, ymm6, ymm8

    movzx eax, word [rsi + 34]
    vmovd xmm6, eax
    vcvtph2ps xmm6, xmm6
    vmulss xmm6, xmm6, xmm5
    vbroadcastss ymm6, xmm6
    vmovdqu ymm7, [rsi + 36]
    vpsignb ymm8, ymm7, ymm7
    vpsignb ymm9, ymm4, ymm7
    vpmaddubsw ymm8, ymm8, ymm9
    vpmaddwd ymm8, ymm8, ymm15
    vcvtdq2ps ymm8, ymm8
    vfmadd231ps ymm3, ymm6, ymm8

    add rdi, 68
    add rsi, 68
    add rdx, 128
    sub ecx, 2
    jnz .x2_t0
    jmp .x2_reduce

align 16
.x2_nta:
    prefetchnta [rdi + 512]
    prefetchnta [rdi + 576]
    prefetchnta [rsi + 512]
    prefetchnta [rsi + 576]

    ; Block 0 (even)
    vmovdqa ymm4, [rdx]
    vmovss  xmm5, dword [rdx + 32]

    movzx eax, word [rdi]
    vmovd xmm6, eax
    vcvtph2ps xmm6, xmm6
    vmulss xmm6, xmm6, xmm5
    vbroadcastss ymm6, xmm6
    vmovdqu ymm7, [rdi + 2]
    vpsignb ymm8, ymm7, ymm7
    vpsignb ymm9, ymm4, ymm7
    vpmaddubsw ymm8, ymm8, ymm9
    vpmaddwd ymm8, ymm8, ymm15
    vcvtdq2ps ymm8, ymm8
    vfmadd231ps ymm0, ymm6, ymm8

    movzx eax, word [rsi]
    vmovd xmm6, eax
    vcvtph2ps xmm6, xmm6
    vmulss xmm6, xmm6, xmm5
    vbroadcastss ymm6, xmm6
    vmovdqu ymm7, [rsi + 2]
    vpsignb ymm8, ymm7, ymm7
    vpsignb ymm9, ymm4, ymm7
    vpmaddubsw ymm8, ymm8, ymm9
    vpmaddwd ymm8, ymm8, ymm15
    vcvtdq2ps ymm8, ymm8
    vfmadd231ps ymm2, ymm6, ymm8

    ; Block 1 (odd)
    vmovdqa ymm4, [rdx + 64]
    vmovss  xmm5, dword [rdx + 96]

    movzx eax, word [rdi + 34]
    vmovd xmm6, eax
    vcvtph2ps xmm6, xmm6
    vmulss xmm6, xmm6, xmm5
    vbroadcastss ymm6, xmm6
    vmovdqu ymm7, [rdi + 36]
    vpsignb ymm8, ymm7, ymm7
    vpsignb ymm9, ymm4, ymm7
    vpmaddubsw ymm8, ymm8, ymm9
    vpmaddwd ymm8, ymm8, ymm15
    vcvtdq2ps ymm8, ymm8
    vfmadd231ps ymm1, ymm6, ymm8

    movzx eax, word [rsi + 34]
    vmovd xmm6, eax
    vcvtph2ps xmm6, xmm6
    vmulss xmm6, xmm6, xmm5
    vbroadcastss ymm6, xmm6
    vmovdqu ymm7, [rsi + 36]
    vpsignb ymm8, ymm7, ymm7
    vpsignb ymm9, ymm4, ymm7
    vpmaddubsw ymm8, ymm8, ymm9
    vpmaddwd ymm8, ymm8, ymm15
    vcvtdq2ps ymm8, ymm8
    vfmadd231ps ymm3, ymm6, ymm8

    add rdi, 68
    add rsi, 68
    add rdx, 128
    sub ecx, 2
    jnz .x2_nta

.x2_reduce:
    vaddps ymm0, ymm0, ymm1
    vaddps ymm2, ymm2, ymm3
    ; hsum ymm0 -> xmm0
    vextractf128 xmm4, ymm0, 1
    vaddps xmm0, xmm0, xmm4
    vmovshdup xmm4, xmm0
    vaddps xmm0, xmm0, xmm4
    vmovhlps xmm4, xmm4, xmm0
    vaddss xmm0, xmm0, xmm4
    ; hsum ymm2 -> xmm1
    vextractf128 xmm4, ymm2, 1
    vaddps xmm1, xmm2, xmm4
    vmovshdup xmm4, xmm1
    vaddps xmm1, xmm1, xmm4
    vmovhlps xmm4, xmm4, xmm1
    vaddss xmm1, xmm1, xmm4
    ret

; ----------------------------------------------------------------------------
; void dequant_8blocks_q8_0_avx2(rdi=const BlockQ8_0 *blk8, rsi=float *dst)
; Dequantizes 8 Q8_0 blocks (256 weights) into 32B-aligned dst[0..255].
; Clobbers: rax, rcx, rdi, rsi, ymm0..ymm4
; ----------------------------------------------------------------------------
dequant_8blocks_q8_0_avx2:
    mov ecx, 8
.sb_lp:
    movzx eax, word [rdi]
    vmovd xmm0, eax
    vcvtph2ps xmm0, xmm0
    vbroadcastss ymm0, xmm0

    vpmovsxbd ymm1, qword [rdi + 2]
    vpmovsxbd ymm2, qword [rdi + 10]
    vpmovsxbd ymm3, qword [rdi + 18]
    vpmovsxbd ymm4, qword [rdi + 26]
    vcvtdq2ps ymm1, ymm1
    vcvtdq2ps ymm2, ymm2
    vcvtdq2ps ymm3, ymm3
    vcvtdq2ps ymm4, ymm4
    vmulps ymm1, ymm1, ymm0
    vmulps ymm2, ymm2, ymm0
    vmulps ymm3, ymm3, ymm0
    vmulps ymm4, ymm4, ymm0
    vmovaps [rsi +  0], ymm1
    vmovaps [rsi + 32], ymm2
    vmovaps [rsi + 64], ymm3
    vmovaps [rsi + 96], ymm4

    add rdi, BLOCK_Q8_0_SIZE
    add rsi, 128
    dec ecx
    jnz .sb_lp
    ret

; ----------------------------------------------------------------------------
; void dequant_emb_row(rdi=const ZappLlmState *st, esi=token, rdx=dst, ecx=dim)
; Supports ZAPP_DTYPE_Q8_0 (3) and ZAPP_DTYPE_F32 (0).
; ----------------------------------------------------------------------------
dequant_emb_row:
    push rbx
    push r12
    push r13

    mov r8, [rdi + ST_TDESCS]           ; &tdescs[0]
    mov r9, [rdi + ST_MODEL_BASE]
    add r9, [r8 + TD_OFFSET]            ; base
    mov eax, [r8 + TD_DTYPE]
    cmp eax, ZAPP_DTYPE_F32
    je .emb_f32

    ; Q8_0: row_ptr = base + (size_t)token * (dim >> 5) * 34
    mov eax, ecx
    shr eax, 5                          ; nb32 = dim >> 5
    mov r10d, esi                       ; zero-extend token
    imul r10, rax
    imul r10, BLOCK_Q8_0_SIZE
    lea r12, [r9 + r10]                 ; blk ptr
    mov r13, rdx                        ; dst ptr
    mov ebx, ecx
    shr ebx, 8                          ; nb256 = dim >> 8
.emb_q8_lp:
    mov rdi, r12
    mov rsi, r13
    call dequant_8blocks_q8_0_avx2
    add r12, 8 * BLOCK_Q8_0_SIZE
    add r13, 1024
    dec ebx
    jnz .emb_q8_lp
    pop r13
    pop r12
    pop rbx
    ret

.emb_f32:
    mov r10d, esi
    mov eax, ecx
    imul r10, rax
    shl r10, 2
    lea rsi, [r9 + r10]
    mov rdi, rdx
    mov rdx, rax
    shl rdx, 2
    call llm_memcpy
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; void transpose8x8_store_strided(ymm0..ymm7 = 8 rows, rdi=dst, rsi=stride_bytes)
; Clobbers: ymm0..ymm15, rax
; ----------------------------------------------------------------------------
transpose8x8_store_strided:
    vunpcklps ymm8,  ymm0, ymm1         ; t0
    vunpckhps ymm9,  ymm0, ymm1         ; t1
    vunpcklps ymm10, ymm2, ymm3         ; t2
    vunpckhps ymm11, ymm2, ymm3         ; t3
    vunpcklps ymm12, ymm4, ymm5         ; t4
    vunpckhps ymm13, ymm4, ymm5         ; t5
    vunpcklps ymm14, ymm6, ymm7         ; t6
    vunpckhps ymm15, ymm6, ymm7         ; t7

    vshufps ymm0, ymm8,  ymm10, 0x44    ; s0
    vshufps ymm1, ymm8,  ymm10, 0xEE    ; s1
    vshufps ymm2, ymm9,  ymm11, 0x44    ; s2
    vshufps ymm3, ymm9,  ymm11, 0xEE    ; s3
    vshufps ymm4, ymm12, ymm14, 0x44    ; s4
    vshufps ymm5, ymm12, ymm14, 0xEE    ; s5
    vshufps ymm6, ymm13, ymm15, 0x44    ; s6
    vshufps ymm7, ymm13, ymm15, 0xEE    ; s7

    vperm2f128 ymm8,  ymm0, ymm4, 0x20
    vperm2f128 ymm9,  ymm1, ymm5, 0x20
    vperm2f128 ymm10, ymm2, ymm6, 0x20
    vperm2f128 ymm11, ymm3, ymm7, 0x20
    vperm2f128 ymm12, ymm0, ymm4, 0x31
    vperm2f128 ymm13, ymm1, ymm5, 0x31
    vperm2f128 ymm14, ymm2, ymm6, 0x31
    vperm2f128 ymm15, ymm3, ymm7, 0x31

    mov rax, rdi
    vmovaps [rax], ymm8
    add rax, rsi
    vmovaps [rax], ymm9
    add rax, rsi
    vmovaps [rax], ymm10
    add rax, rsi
    vmovaps [rax], ymm11
    add rax, rsi
    vmovaps [rax], ymm12
    add rax, rsi
    vmovaps [rax], ymm13
    add rax, rsi
    vmovaps [rax], ymm14
    add rax, rsi
    vmovaps [rax], ymm15
    ret
; ============================================================================
; Part 3: Byte-Level BPE Tokenizer, Vocab Decoder & Fence Detector
; ============================================================================

; ----------------------------------------------------------------------------
; Internal: bpe_lookup_merge(rdi=st, esi=lid, edx=rid)
; Returns: eax=1 if found (ecx=merged_id, r8d=rank), eax=0 if not found.
; Clobbers: rax, rcx, r8, r9, r10, r11
; ----------------------------------------------------------------------------
bpe_lookup_merge:
    mov r9, [rdi + ST_HDR]
    mov r10d, [r9 + HDR_MERGE_HT_CAP]
    dec r10d                            ; mask = cap - 1
    mov r11, [rdi + ST_MERGE_HT]

    mov eax, esi
    imul eax, eax, 2654435761
    mov ecx, edx
    imul ecx, ecx, 2246822519
    xor eax, ecx
    and eax, r10d                       ; idx

.probe:
    mov ecx, eax
    shl rcx, 4                          ; idx * 16
    mov r8d, [r11 + rcx + MS_RANK]
    cmp r8d, 0xFFFFFFFF
    je .not_found
    cmp [r11 + rcx + MS_LEFT_ID], esi
    jne .next
    cmp [r11 + rcx + MS_RIGHT_ID], edx
    jne .next
    mov ecx, [r11 + rcx + MS_MERGED_ID]
    mov eax, 1
    ret
.next:
    inc eax
    and eax, r10d
    jmp .probe
.not_found:
    xor eax, eax
    ret

; ----------------------------------------------------------------------------
; Internal: int bpe_encode_chunk(rdi=st, rsi=bytes, edx=len, rcx=out, r8d=max_out)
; ----------------------------------------------------------------------------
bpe_encode_chunk:
    test edx, edx
    jle .ret_zero

    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 536                        ; buf[128] (512B) + locals + 16B align

    mov r12, rdi                        ; st
    mov r13, rcx                        ; out
    mov r14d, r8d                       ; max_out

    ; Load initial byte tokens into buf[0..n-1]
    mov r9, [r12 + ST_BYTE_TO_TOK]
    mov ebx, edx
    cmp ebx, 128
    jle .cap_ok
    mov ebx, 128
.cap_ok:
    xor eax, eax                        ; i = 0
.init_lp:
    cmp eax, ebx
    jge .merge_outer
    movzx ecx, byte [rsi + rax]
    mov ecx, [r9 + rcx * 4]
    mov [rsp + rax * 4], ecx
    inc eax
    jmp .init_lp

    ; Greedy BPE merge loop (ebx = n)
.merge_outer:
    cmp ebx, 2
    jl .emit
    mov r15d, 0xFFFFFFFF                ; best_rank
    mov dword [rsp + 512], 0            ; best_merged
    mov dword [rsp + 516], -1           ; best_pos

    lea ecx, [ebx - 1]
    mov [rsp + 520], ecx                ; limit = n - 1
    xor esi, esi                        ; i = 0
    mov [rsp + 524], esi
.scan_lp:
    mov eax, [rsp + 524]
    cmp eax, [rsp + 520]
    jge .apply_merge

    mov rdi, r12
    mov esi, [rsp + rax * 4]
    mov edx, [rsp + rax * 4 + 4]
    call bpe_lookup_merge
    test eax, eax
    jz .scan_next
    cmp r8d, r15d
    jae .scan_next
    mov r15d, r8d                       ; best_rank = rk
    mov [rsp + 512], ecx                ; best_merged = mid
    mov eax, [rsp + 524]
    mov [rsp + 516], eax                ; best_pos = i
.scan_next:
    inc dword [rsp + 524]
    jmp .scan_lp

.apply_merge:
    mov eax, [rsp + 516]                ; best_pos
    test eax, eax
    js .emit                            ; best_pos < 0 -> done
    mov ecx, [rsp + 512]                ; best_merged
    mov [rsp + rax * 4], ecx

    ; Shift buf[best_pos+1 .. n-2] left by 1
    lea ecx, [eax + 1]
    lea edx, [ebx - 1]
.shift_lp:
    cmp ecx, edx
    jge .shift_done
    mov esi, [rsp + rcx * 4 + 4]
    mov [rsp + rcx * 4], esi
    inc ecx
    jmp .shift_lp
.shift_done:
    dec ebx
    jmp .merge_outer

.emit:
    ; emitted = min(n, max_out)
    mov eax, ebx
    cmp eax, r14d
    jle .emit_cnt_ok
    mov eax, r14d
.emit_cnt_ok:
    test eax, eax
    jle .done_zero
    xor ecx, ecx
.emit_lp:
    cmp ecx, eax
    jge .done
    mov edx, [rsp + rcx * 4]
    mov [r13 + rcx * 4], edx
    inc ecx
    jmp .emit_lp

.done_zero:
    xor eax, eax
.done:
    add rsp, 536
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

.ret_zero:
    xor eax, eax
    ret

; ----------------------------------------------------------------------------
; Internal byte classifiers (al = byte -> eax = 0/1; preserves all other regs)
; ----------------------------------------------------------------------------
z_is_letter_al:
    cmp al, 0x80
    jae .yes
    cmp al, 'A'
    jb .no
    cmp al, 'Z'
    jbe .yes
    cmp al, 'a'
    jb .no
    cmp al, 'z'
    jbe .yes
.no:
    xor eax, eax
    ret
.yes:
    mov eax, 1
    ret

z_is_space_al:
    cmp al, ' '
    je .yes
    cmp al, 9                           ; '\t'
    je .yes
    cmp al, 13                          ; '\r'
    je .yes
    cmp al, 10                          ; '\n'
    je .yes
    xor eax, eax
    ret
.yes:
    mov eax, 1
    ret

z_tolower_al:
    cmp al, 'A'
    jb .done
    cmp al, 'Z'
    ja .done
    add al, 32
.done:
    ret

; ----------------------------------------------------------------------------
; Internal: int bpe_encode_nondigit_span(rdi=st, rsi=s, edx=len, rcx=out, r8d=max_out)
; ----------------------------------------------------------------------------
bpe_encode_nondigit_span:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24                         ; [rsp+0]=len, [rsp+4]=max_out, [rsp+8]=total

    mov r12, rdi                        ; st
    mov r13, rsi                        ; s
    mov [rsp + 0], edx                  ; len
    mov r14, rcx                        ; out
    mov [rsp + 4], r8d                  ; max_out
    mov dword [rsp + 8], 0              ; total = 0
    xor ebx, ebx                        ; i = 0

.span_lp:
    cmp ebx, [rsp + 0]
    jge .span_done
    mov eax, [rsp + 8]
    cmp eax, [rsp + 4]
    jge .span_done

    mov r15d, ebx                       ; start = i
    movzx eax, byte [r13 + rbx]

    ; 1. Apostrophe contractions ('s, 't, 'm, 'd, 're, 've, 'll)
    cmp al, "'"
    jne .chk_letter
    lea ecx, [ebx + 1]
    cmp ecx, [rsp + 0]
    jge .chk_letter
    movzx eax, byte [r13 + rcx]
    call z_tolower_al
    mov dl, al                          ; c1
    xor r8d, r8d                        ; c2 = 0
    lea ecx, [ebx + 2]
    cmp ecx, [rsp + 0]
    jge .apos_c2_done
    movzx eax, byte [r13 + rcx]
    call z_tolower_al
    mov r8b, al
.apos_c2_done:
    cmp dl, 's'
    je .apos_2
    cmp dl, 't'
    je .apos_2
    cmp dl, 'm'
    je .apos_2
    cmp dl, 'd'
    je .apos_2
    cmp dl, 'r'
    jne .apos_chk_v
    cmp r8b, 'e'
    je .apos_3
.apos_chk_v:
    cmp dl, 'v'
    jne .apos_chk_l
    cmp r8b, 'e'
    je .apos_3
.apos_chk_l:
    cmp dl, 'l'
    jne .chk_letter
    cmp r8b, 'l'
    jne .chk_letter
.apos_3:
    add ebx, 3
    jmp .emit_chunk
.apos_2:
    add ebx, 2
    jmp .emit_chunk

    ; 2. Letter run (up to 60 bytes)
.chk_letter:
    movzx eax, byte [r13 + rbx]
    call z_is_letter_al
    test eax, eax
    jz .chk_pre_letter
.let_lp:
    cmp ebx, [rsp + 0]
    jge .emit_chunk
    mov eax, ebx
    sub eax, r15d
    cmp eax, 60
    jge .emit_chunk
    movzx eax, byte [r13 + rbx]
    call z_is_letter_al
    test eax, eax
    jz .emit_chunk
    inc ebx
    jmp .let_lp

    ; 3. Non-\r/non-\n followed by letter
.chk_pre_letter:
    movzx eax, byte [r13 + rbx]
    cmp al, 13
    je .chk_punct
    cmp al, 10
    je .chk_punct
    lea ecx, [ebx + 1]
    cmp ecx, [rsp + 0]
    jge .chk_punct
    movzx eax, byte [r13 + rcx]
    call z_is_letter_al
    test eax, eax
    jz .chk_punct
    inc ebx
    jmp .let_lp

    ; 4. Punctuation / symbol run (optional leading ' ', non-space non-letter up to 56, trailing \r/\n up to 60)
.chk_punct:
    movzx eax, byte [r13 + rbx]
    cmp al, ' '
    jne .chk_punct_nosp
    lea ecx, [ebx + 1]
    cmp ecx, [rsp + 0]
    jge .chk_space
    movzx eax, byte [r13 + rcx]
    call z_is_space_al
    test eax, eax
    jnz .chk_space
    movzx eax, byte [r13 + rcx]
    call z_is_letter_al
    test eax, eax
    jnz .chk_space
    inc ebx
    jmp .punct_body

.chk_punct_nosp:
    call z_is_space_al
    test eax, eax
    jnz .chk_space
    movzx eax, byte [r13 + rbx]
    call z_is_letter_al
    test eax, eax
    jnz .chk_space

.punct_body:
    cmp ebx, [rsp + 0]
    jge .punct_nl
    mov eax, ebx
    sub eax, r15d
    cmp eax, 56
    jge .punct_nl
    movzx eax, byte [r13 + rbx]
    call z_is_space_al
    test eax, eax
    jnz .punct_nl
    movzx eax, byte [r13 + rbx]
    call z_is_letter_al
    test eax, eax
    jnz .punct_nl
    inc ebx
    jmp .punct_body
.punct_nl:
    cmp ebx, [rsp + 0]
    jge .emit_chunk
    mov eax, ebx
    sub eax, r15d
    cmp eax, 60
    jge .emit_chunk
    movzx eax, byte [r13 + rbx]
    cmp al, 13
    je .punct_nl_inc
    cmp al, 10
    jne .emit_chunk
.punct_nl_inc:
    inc ebx
    jmp .punct_nl

    ; 5. Space run (newline split or keep trailing space for next token)
.chk_space:
    movzx eax, byte [r13 + rbx]
    call z_is_space_al
    test eax, eax
    jz .fallback_one

    mov ecx, ebx                        ; j = i
    mov edx, -1                         ; last_nl = -1
.sp_scan:
    cmp ecx, [rsp + 0]
    jge .sp_decide
    mov eax, ecx
    sub eax, r15d
    cmp eax, 60
    jge .sp_decide
    movzx eax, byte [r13 + rcx]
    call z_is_space_al
    test eax, eax
    jz .sp_decide
    movzx eax, byte [r13 + rcx]
    cmp al, 13
    je .sp_set_nl
    cmp al, 10
    jne .sp_next
.sp_set_nl:
    mov edx, ecx
.sp_next:
    inc ecx
    jmp .sp_scan

.sp_decide:
    test edx, edx
    js .sp_no_nl
    lea ebx, [edx + 1]
    jmp .emit_chunk
.sp_no_nl:
    cmp ecx, [rsp + 0]
    jge .sp_all
    mov eax, ecx
    sub eax, r15d
    cmp eax, 1
    jle .sp_all
    lea ebx, [ecx - 1]
    jmp .emit_chunk
.sp_all:
    mov ebx, ecx
    jmp .emit_chunk

.fallback_one:
    inc ebx

.emit_chunk:
    mov rdi, r12
    lea rsi, [r13 + r15]
    mov edx, ebx
    sub edx, r15d                       ; i - start
    mov eax, [rsp + 8]                  ; total
    lea rcx, [r14 + rax * 4]
    mov r8d, [rsp + 4]
    sub r8d, eax                        ; max_out - total
    call bpe_encode_chunk
    add [rsp + 8], eax
    jmp .span_lp

.span_done:
    mov eax, [rsp + 8]
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ----------------------------------------------------------------------------
; Internal: int bpe_encode_text(rdi=st, rsi=text, rdx=out, ecx=max_out)
; ----------------------------------------------------------------------------
bpe_encode_text:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24                         ; [rsp+0]=len, [rsp+4]=max_out, [rsp+8]=total

    mov r12, rdi                        ; st
    mov r13, rsi                        ; s
    mov r14, rdx                        ; out
    mov [rsp + 4], ecx                  ; max_out
    mov dword [rsp + 8], 0              ; total = 0

    mov rdi, r13
    call llm_strlen
    mov [rsp + 0], eax                  ; len
    xor ebx, ebx                        ; i = 0

.txt_lp:
    cmp ebx, [rsp + 0]
    jge .txt_done
    mov eax, [rsp + 8]
    cmp eax, [rsp + 4]
    jge .txt_done

    ; Check "<think>" special token
    lea eax, [ebx + 7]
    cmp eax, [rsp + 0]
    jg .chk_digit
    lea rdi, [r13 + rbx]
    lea rsi, [rel str_think]
    mov edx, 7
    call llm_strncmp
    test eax, eax
    jnz .chk_digit
    mov rax, [r12 + ST_HDR]
    mov ecx, [rax + HDR_THINK_START_ID]
    mov edx, [rsp + 8]
    mov [r14 + rdx * 4], ecx
    inc dword [rsp + 8]
    add ebx, 7
    jmp .txt_lp

.chk_digit:
    movzx eax, byte [r13 + rbx]
    cmp al, '0'
    jb .nondigit
    cmp al, '9'
    ja .nondigit

    ; Digit chunk (up to 3 digits)
    mov r15d, ebx
.dig_lp:
    cmp ebx, [rsp + 0]
    jge .dig_emit
    mov eax, ebx
    sub eax, r15d
    cmp eax, 3
    jge .dig_emit
    movzx eax, byte [r13 + rbx]
    cmp al, '0'
    jb .dig_emit
    cmp al, '9'
    ja .dig_emit
    inc ebx
    jmp .dig_lp
.dig_emit:
    mov rdi, r12
    lea rsi, [r13 + r15]
    mov edx, ebx
    sub edx, r15d
    mov eax, [rsp + 8]
    lea rcx, [r14 + rax * 4]
    mov r8d, [rsp + 4]
    sub r8d, eax
    call bpe_encode_chunk
    add [rsp + 8], eax
    jmp .txt_lp

.nondigit:
    mov r15d, ebx
.nd_lp:
    cmp ebx, [rsp + 0]
    jge .nd_emit
    movzx eax, byte [r13 + rbx]
    cmp al, '0'
    jb .nd_chk_think
    cmp al, '9'
    jbe .nd_emit
.nd_chk_think:
    lea eax, [ebx + 7]
    cmp eax, [rsp + 0]
    jg .nd_inc
    lea rdi, [r13 + rbx]
    lea rsi, [rel str_think]
    mov edx, 7
    call llm_strncmp
    test eax, eax
    jz .nd_emit
.nd_inc:
    inc ebx
    jmp .nd_lp
.nd_emit:
    mov rdi, r12
    lea rsi, [r13 + r15]
    mov edx, ebx
    sub edx, r15d
    mov eax, [rsp + 8]
    lea rcx, [r14 + rax * 4]
    mov r8d, [rsp + 4]
    sub r8d, eax
    call bpe_encode_nondigit_span
    add [rsp + 8], eax
    jmp .txt_lp

.txt_done:
    mov eax, [rsp + 8]
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ----------------------------------------------------------------------------
; Public: int zapp_llm_tokenize_raw(rdi=st, rsi=raw_prompt, rdx=out_ids, ecx=max_ids)
; ----------------------------------------------------------------------------
zapp_llm_tokenize_raw:
    cmp byte [rdi + ST_READY], 0
    je .ret0
    test ecx, ecx
    jle .ret0

    push rbx
    mov rax, [rdi + ST_HDR]
    mov r8d, [rax + HDR_BOS_ID]
    mov [rdx], r8d
    add rdx, 4
    dec ecx
    call bpe_encode_text
    inc eax
    pop rbx
    ret
.ret0:
    xor eax, eax
    ret

; ----------------------------------------------------------------------------
; Public: int zapp_llm_decode_piece(rdi=st, esi=tok_id, rdx=out, ecx=max_len)
; ----------------------------------------------------------------------------
zapp_llm_decode_piece:
    mov rax, [rdi + ST_HDR]
    cmp esi, [rax + HDR_VOCAB_SIZE]
    jae .dec0
    cmp ecx, 1
    jle .dec0

    mov r8, [rdi + ST_VOCAB_OFFS]
    mov r9, [rdi + ST_VOCAB_LENS]
    mov r10d, esi
    mov eax, [r8 + r10 * 4]             ; off
    movzx r11d, word [r9 + r10 * 2]     ; len
    dec ecx                             ; max_len - 1
    cmp r11d, ecx
    jle .len_ok
    mov r11d, ecx
.len_ok:
    mov rsi, [rdi + ST_VOCAB_POOL]
    add rsi, rax                        ; src = vocab_pool + off
    mov rdi, rdx                        ; dst = out
    mov rdx, r11                        ; copy
    mov eax, r11d                       ; return value = copy
    call llm_memcpy
    mov byte [rdi], 0                   ; rdi advanced by copy!
    ret
.dec0:
    xor eax, eax
    ret

; ----------------------------------------------------------------------------
; Internal: bool has_closing_fence(rdi=buf, esi=len) -> eax (0/1)
; ----------------------------------------------------------------------------
has_closing_fence:
    cmp esi, 12
    jl .no_fence
    xor eax, eax
    cmp esi, 32
    jle .lp
    lea eax, [esi - 32]
.lp:
    lea ecx, [eax + 2]
    cmp ecx, esi
    jge .no_fence
    cmp byte [rdi + rax + 0], '`'
    jne .next
    cmp byte [rdi + rax + 1], '`'
    jne .next
    cmp byte [rdi + rax + 2], '`'
    jne .next
    mov eax, 1
    ret
.next:
    inc eax
    jmp .lp
.no_fence:
    xor eax, eax
    ret
; ============================================================================
; Part 4: Decode Parallel Workers, FlashAttention, Split-K Attn, PackX & BatchRMS
; ============================================================================

; Internal job struct offsets
%define DQKV_WQ             0x00
%define DQKV_WK             0x08
%define DQKV_WV             0x10
%define DQKV_QX0            0x18
%define DQKV_Q_OUT          0x20
%define DQKV_K_OUT          0x28
%define DQKV_V_OUT          0x30
%define DQKV_DIM            0x38
%define DQKV_KV_DIM         0x3C
%define DQKV_NB32           0x40
%define DQKV_NTA            0x44
%define DQKV_SIZE           0x48

%define DMV_W               0x00
%define DMV_QX0             0x08
%define DMV_OUT             0x10
%define DMV_ROWS            0x18
%define DMV_NB32            0x1C
%define DMV_ADD_RES         0x20
%define DMV_NTA             0x24
%define DMV_SIZE            0x28

%define DGU_WGATE           0x00
%define DGU_WUP             0x08
%define DGU_QX0             0x10
%define DGU_HB              0x18
%define DGU_FFN_DIM         0x20
%define DGU_NB32            0x24
%define DGU_NTA             0x28
%define DGU_SIZE            0x30

%define DLM_W               0x00
%define DLM_QX0             0x08
%define DLM_VOCAB           0x10
%define DLM_NB32            0x14
%define DLM_SLOTS           0x40
%define DLM_SIZE            0x840

%define DATT_Q              0x00
%define DATT_K_LAYER        0x08
%define DATT_V_LAYER        0x10
%define DATT_OUT            0x18
%define DATT_SCRATCH        0x20
%define DATT_T              0x28
%define DATT_INV_SQRT       0x2C
%define DATT_N_SUB          0x30
%define DATT_ACTUAL_NT      0x34
%define DATT_SIZE           0x38

%define PKX_X               0x00
%define PKX_X_PACK          0x08
%define PKX_B               0x10
%define PKX_B_PAD           0x14
%define PKX_COLS            0x18
%define PKX_SIZE            0x20

%define BRMS_IN             0x00
%define BRMS_W              0x08
%define BRMS_OUT            0x10
%define BRMS_B              0x18
%define BRMS_DIM            0x1C
%define BRMS_EPS            0x20
%define BRMS_SIZE           0x28

; ----------------------------------------------------------------------------
; Helper: compute_range(eax=total, edi=tid, esi=nthreads) -> eax=r0, edx=r1
; Clobbers: rax, rcx, rdx, r8, r9
; ----------------------------------------------------------------------------
%macro COMPUTE_RANGE 0
    mov r8d, eax
    mov eax, r8d
    imul eax, edi
    cdq
    idiv esi
    mov r9d, eax                        ; r0
    lea eax, [edi + 1]
    imul eax, r8d
    cdq
    idiv esi
    mov edx, eax                        ; r1
    mov eax, r9d                        ; r0
%endmacro

; ----------------------------------------------------------------------------
; Helper: matvec_q8_0_slice(rdi=w_base, rsi=qx0, rdx=out, ecx=r0, r8d=r1,
;                           r9d=nb32, [rsp+8]=add_res, [rsp+16]=nta)
; Computes out[r] (= or +=) dot_q8_0_q8_0(row[r], qx0) for r in [r0, r1).
; ----------------------------------------------------------------------------
matvec_q8_0_slice:
    cmp ecx, r8d
    jge .empty

    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12, rdi                        ; w_base
    mov r13, rsi                        ; qx0
    mov r14, rdx                        ; out
    mov ebx, ecx                        ; r = r0
    mov r15d, r8d                       ; r1
    ; Save nb32, row_stride, add_res, nta in stack/regs
    sub rsp, 40                         ; [rsp+0]=nb32, [rsp+8]=row_stride, [rsp+16]=add_res, [rsp+24]=nta
    mov [rsp + 0], r9d
    mov eax, r9d
    imul rax, BLOCK_Q8_0_SIZE
    mov [rsp + 8], rax                  ; row_stride bytes
    mov eax, [rbp + 16]                 ; add_res
    mov [rsp + 16], eax
    mov eax, [rbp + 24]                 ; nta
    mov [rsp + 24], eax

    ; Advance w_ptr to row r0
    movsxd rax, ebx
    imul rax, [rsp + 8]
    add r12, rax

.pair_lp:
    lea eax, [ebx + 1]
    cmp eax, r15d
    jge .tail
    mov rdi, r12
    mov rsi, r12
    add rsi, [rsp + 8]
    mov rdx, r13
    mov ecx, [rsp + 0]
    mov r8d, [rsp + 24]
    call dot_q8_0_q8_0_x2
    cmp dword [rsp + 16], 0
    jnz .pair_add
    vmovss [r14 + rbx * 4 + 0], xmm0
    vmovss [r14 + rbx * 4 + 4], xmm1
    jmp .pair_next
.pair_add:
    vaddss xmm0, xmm0, [r14 + rbx * 4 + 0]
    vaddss xmm1, xmm1, [r14 + rbx * 4 + 4]
    vmovss [r14 + rbx * 4 + 0], xmm0
    vmovss [r14 + rbx * 4 + 4], xmm1
.pair_next:
    mov rax, [rsp + 8]
    lea r12, [r12 + rax * 2]
    add ebx, 2
    jmp .pair_lp

.tail:
    cmp ebx, r15d
    jge .done
    mov rdi, r12
    mov rsi, r13
    mov edx, [rsp + 0]
    mov ecx, [rsp + 24]
    call dot_q8_0_q8_0
    cmp dword [rsp + 16], 0
    jnz .tail_add
    vmovss [r14 + rbx * 4], xmm0
    jmp .done
.tail_add:
    vaddss xmm0, xmm0, [r14 + rbx * 4]
    vmovss [r14 + rbx * 4], xmm0

.done:
    add rsp, 40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
.empty:
    ret

; ----------------------------------------------------------------------------
; Worker: decode_qkv_worker(edi=tid, esi=nthreads, rdx=DecodeQkvJob *j)
; ----------------------------------------------------------------------------
decode_qkv_worker:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 40                         ; [rsp+0]=add_res arg, [rsp+8]=nta arg, [rsp+16..]=locals

    mov r12, rdx                        ; j
    mov r13d, [r12 + DQKV_DIM]
    mov r14d, [r12 + DQKV_KV_DIM]
    lea eax, [r13d + r14d * 2]          ; total = dim + 2*kv_dim
    COMPUTE_RANGE                       ; eax=r0, edx=r1
    mov ebx, eax                        ; r0
    mov r15d, edx                       ; r1

    mov eax, [r12 + DQKV_NTA]
    mov dword [rsp + 0], 0              ; add_res = 0
    mov [rsp + 8], eax                  ; nta

    ; Q slice: [r0, min(r1, dim))
    cmp ebx, r13d
    jge .do_k
    mov r8d, r15d
    cmp r8d, r13d
    jle .q_hi_ok
    mov r8d, r13d
.q_hi_ok:
    mov rdi, [r12 + DQKV_WQ]
    mov rsi, [r12 + DQKV_QX0]
    mov rdx, [r12 + DQKV_Q_OUT]
    mov ecx, ebx
    mov r9d, [r12 + DQKV_NB32]
    call matvec_q8_0_slice

.do_k:
    lea eax, [r13d + r14d]              ; dim + kv_dim
    cmp r15d, r13d
    jle .do_v
    cmp ebx, eax
    jge .do_v
    mov ecx, ebx
    cmp ecx, r13d
    jge .k_lo_ok
    mov ecx, r13d
.k_lo_ok:
    sub ecx, r13d                       ; kr0
    mov r8d, r15d
    cmp r8d, eax
    jle .k_hi_ok
    mov r8d, eax
.k_hi_ok:
    sub r8d, r13d                       ; kr1
    mov rdi, [r12 + DQKV_WK]
    mov rsi, [r12 + DQKV_QX0]
    mov rdx, [r12 + DQKV_K_OUT]
    mov r9d, [r12 + DQKV_NB32]
    call matvec_q8_0_slice

.do_v:
    lea eax, [r13d + r14d]              ; dim + kv_dim
    cmp r15d, eax
    jle .qkv_done
    mov ecx, ebx
    cmp ecx, eax
    jge .v_lo_ok
    mov ecx, eax
.v_lo_ok:
    sub ecx, eax                        ; vr0
    mov r8d, r15d
    sub r8d, eax                        ; vr1
    mov rdi, [r12 + DQKV_WV]
    mov rsi, [r12 + DQKV_QX0]
    mov rdx, [r12 + DQKV_V_OUT]
    mov r9d, [r12 + DQKV_NB32]
    call matvec_q8_0_slice

.qkv_done:
    vzeroupper
    add rsp, 40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ----------------------------------------------------------------------------
; Worker: decode_matvec_worker(edi=tid, esi=nthreads, rdx=DecodeMatvecJob *j)
; ----------------------------------------------------------------------------
decode_matvec_worker:
    push rbp
    mov rbp, rsp
    push rbx
    sub rsp, 24

    mov rbx, rdx
    mov eax, [rbx + DMV_ROWS]
    COMPUTE_RANGE                       ; eax=r0, edx=r1
    mov ecx, eax
    mov r8d, edx
    mov eax, [rbx + DMV_ADD_RES]
    mov [rsp + 0], eax
    mov eax, [rbx + DMV_NTA]
    mov [rsp + 8], eax
    mov rdi, [rbx + DMV_W]
    mov rsi, [rbx + DMV_QX0]
    mov rdx, [rbx + DMV_OUT]
    mov r9d, [rbx + DMV_NB32]
    call matvec_q8_0_slice

    vzeroupper
    add rsp, 24
    pop rbx
    pop rbp
    ret

; ----------------------------------------------------------------------------
; Worker: decode_gate_up_worker(edi=tid, esi=nthreads, rdx=DecodeGateUpJob *j)
; ----------------------------------------------------------------------------
decode_gate_up_worker:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    and rsp, -32
    sub rsp, 128                        ; [rsp+0]=g[8], [rsp+32]=u[8], [rsp+64..]=locals

    mov r12, rdx                        ; j
    mov eax, [r12 + DGU_FFN_DIM]
    shr eax, 3                          ; n8
    COMPUTE_RANGE                       ; eax=g0, edx=g1
    shl eax, 3
    shl edx, 3
    mov ebx, eax                        ; r = r0
    mov r15d, edx                       ; r1

    mov eax, [r12 + DGU_NB32]
    mov [rsp + 64], eax                 ; nb32
    imul rax, BLOCK_Q8_0_SIZE
    mov [rsp + 72], rax                 ; row_stride
    mov eax, [r12 + DGU_NTA]
    mov [rsp + 80], eax                 ; nta

    movsxd rcx, ebx
    imul rcx, [rsp + 72]
    mov r13, [r12 + DGU_WGATE]
    add r13, rcx                        ; w_gate + r0*stride
    mov r14, [r12 + DGU_WUP]
    add r14, rcx                        ; w_up   + r0*stride

.gu_lp:
    cmp ebx, r15d
    jge .gu_done

    ; Compute 8 gate rows (4 pairs)
    mov rax, [rsp + 72]
    mov rdi, r13
    lea rsi, [r13 + rax]
    mov rdx, [r12 + DGU_QX0]
    mov ecx, [rsp + 64]
    mov r8d, [rsp + 80]
    call dot_q8_0_q8_0_x2
    vmovss [rsp +  0], xmm0
    vmovss [rsp +  4], xmm1

    mov rax, [rsp + 72]
    lea rdi, [r13 + rax * 2]
    lea rsi, [rdi + rax]
    mov rdx, [r12 + DGU_QX0]
    mov ecx, [rsp + 64]
    mov r8d, [rsp + 80]
    call dot_q8_0_q8_0_x2
    vmovss [rsp +  8], xmm0
    vmovss [rsp + 12], xmm1

    mov rax, [rsp + 72]
    lea rdi, [r13 + rax * 4]
    lea rsi, [rdi + rax]
    mov rdx, [r12 + DGU_QX0]
    mov ecx, [rsp + 64]
    mov r8d, [rsp + 80]
    call dot_q8_0_q8_0_x2
    vmovss [rsp + 16], xmm0
    vmovss [rsp + 20], xmm1

    mov rax, [rsp + 72]
    imul rcx, rax, 6
    lea rdi, [r13 + rcx]
    lea rsi, [rdi + rax]
    mov rdx, [r12 + DGU_QX0]
    mov ecx, [rsp + 64]
    mov r8d, [rsp + 80]
    call dot_q8_0_q8_0_x2
    vmovss [rsp + 24], xmm0
    vmovss [rsp + 28], xmm1

    ; Compute 8 up rows (4 pairs)
    mov rax, [rsp + 72]
    mov rdi, r14
    lea rsi, [r14 + rax]
    mov rdx, [r12 + DGU_QX0]
    mov ecx, [rsp + 64]
    mov r8d, [rsp + 80]
    call dot_q8_0_q8_0_x2
    vmovss [rsp + 32], xmm0
    vmovss [rsp + 36], xmm1

    mov rax, [rsp + 72]
    lea rdi, [r14 + rax * 2]
    lea rsi, [rdi + rax]
    mov rdx, [r12 + DGU_QX0]
    mov ecx, [rsp + 64]
    mov r8d, [rsp + 80]
    call dot_q8_0_q8_0_x2
    vmovss [rsp + 40], xmm0
    vmovss [rsp + 44], xmm1

    mov rax, [rsp + 72]
    lea rdi, [r14 + rax * 4]
    lea rsi, [rdi + rax]
    mov rdx, [r12 + DGU_QX0]
    mov ecx, [rsp + 64]
    mov r8d, [rsp + 80]
    call dot_q8_0_q8_0_x2
    vmovss [rsp + 48], xmm0
    vmovss [rsp + 52], xmm1

    mov rax, [rsp + 72]
    imul rcx, rax, 6
    lea rdi, [r14 + rcx]
    lea rsi, [rdi + rax]
    mov rdx, [r12 + DGU_QX0]
    mov ecx, [rsp + 64]
    mov r8d, [rsp + 80]
    call dot_q8_0_q8_0_x2
    vmovss [rsp + 56], xmm0
    vmovss [rsp + 60], xmm1

    ; SwiGLU(g, u) = (g / (1 + exp(-g))) * u
    vmovaps ymm4, [rsp + 0]
    vxorps  ymm0, ymm4, [rel c_neg_zero_ps]
    FAST_EXP8_PS
    vaddps  ymm0, ymm0, [rel c_one_ps]
    vdivps  ymm0, ymm4, ymm0
    vmulps  ymm0, ymm0, [rsp + 32]
    mov rax, [r12 + DGU_HB]
    vmovups [rax + rbx * 4], ymm0

    mov rax, [rsp + 72]
    shl rax, 3
    add r13, rax
    add r14, rax
    add ebx, 8
    jmp .gu_lp

.gu_done:
    vzeroupper
    lea rsp, [rbp - 40]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ----------------------------------------------------------------------------
; Worker: decode_lmhead_worker(edi=tid, esi=nthreads, rdx=DecodeLmHeadJob *j)
; ----------------------------------------------------------------------------
decode_lmhead_worker:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 40                         ; [rsp+0]=tid, [rsp+4]=best_v, [rsp+8]=best_i, [rsp+16]=row_stride, [rsp+24]=nb32

    mov [rsp + 0], edi                  ; tid
    mov r12, rdx                        ; j
    mov eax, [r12 + DLM_VOCAB]
    COMPUTE_RANGE                       ; eax=r0, edx=r1
    mov ebx, eax                        ; r = r0
    mov r15d, edx                       ; r1

    vmovss xmm0, [rel c_f32_neg1e30]
    vmovss [rsp + 4], xmm0              ; best_v = -1e30f
    mov [rsp + 8], ebx                  ; best_i = r0

    mov eax, [r12 + DLM_NB32]
    mov [rsp + 24], eax
    imul rax, BLOCK_Q8_0_SIZE
    mov [rsp + 16], rax                 ; row_stride

    movsxd rcx, ebx
    imul rcx, rax
    mov r13, [r12 + DLM_W]
    add r13, rcx                        ; w_ptr
    mov r14, [r12 + DLM_QX0]

.lm_pair:
    lea eax, [ebx + 1]
    cmp eax, r15d
    jge .lm_tail
    mov rdi, r13
    mov rsi, r13
    add rsi, [rsp + 16]
    mov rdx, r14
    mov ecx, [rsp + 24]
    mov r8d, 1                          ; use_nta = 1
    call dot_q8_0_q8_0_x2

    vcomiss xmm0, [rsp + 4]
    jbe .chk_r1
    vmovss [rsp + 4], xmm0
    mov [rsp + 8], ebx
.chk_r1:
    vcomiss xmm1, [rsp + 4]
    jbe .lm_next
    vmovss [rsp + 4], xmm1
    lea eax, [ebx + 1]
    mov [rsp + 8], eax
.lm_next:
    mov rax, [rsp + 16]
    lea r13, [r13 + rax * 2]
    add ebx, 2
    jmp .lm_pair

.lm_tail:
    cmp ebx, r15d
    jge .lm_store
    mov rdi, r13
    mov rsi, r14
    mov edx, [rsp + 24]
    mov ecx, 1
    call dot_q8_0_q8_0
    vcomiss xmm0, [rsp + 4]
    jbe .lm_store
    vmovss [rsp + 4], xmm0
    mov [rsp + 8], ebx

.lm_store:
    mov eax, [rsp + 0]                  ; tid
    shl rax, 6                          ; tid * 64
    lea rcx, [r12 + DLM_SLOTS + rax]
    mov eax, [rsp + 4]
    mov [rcx + 0], eax
    mov eax, [rsp + 8]
    mov [rcx + 4], eax

    vzeroupper
    add rsp, 40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ----------------------------------------------------------------------------
; Internal: flash_attn_8heads_range(
;   rdi=q_group, rsi=k_base, rdx=v_base, ecx=t0, r8d=t1,
;   r9=AttnPartialSlot *slot, xmm0=inv_sqrt_hd)
; Stack: 32B-aligned sc_buf[8][64] (2048B) + tmax[8] (32B) + locals (96B)
; ----------------------------------------------------------------------------
flash_attn_8heads_range:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    and rsp, -32
    sub rsp, 2240
    ; Stack layout:
    ;   [rsp +    0 .. 2047] = sc_buf[8][64]
    ;   [rsp + 2048 .. 2079] = tmax[8]
    ;   [rsp + 2080] = q_group
    ;   [rsp + 2088] = k_base
    ;   [rsp + 2096] = v_base
    ;   [rsp + 2104] = slot
    ;   [rsp + 2112] = t1
    ;   [rsp + 2116] = inv_sqrt_hd
    ;   [rsp + 2120] = tb
    ;   [rsp + 2124] = nt
    ;   [rsp + 2128] = j

    mov [rsp + 2080], rdi
    mov [rsp + 2088], rsi
    mov [rsp + 2096], rdx
    mov [rsp + 2104], r9
    mov [rsp + 2112], r8d
    vmovss [rsp + 2116], xmm0

    ; Initialize slot->m[0..7] = -1e30f, slot->l[0..7] = 0, slot->o[0..7][0..127] = 0
    vbroadcastss ymm0, [rel c_f32_neg1e30]
    vxorps ymm1, ymm1, ymm1
    vmovups [r9 +  0], ymm0             ; m[0..7]
    vmovups [r9 + 32], ymm1             ; l[0..7]
    lea rax, [r9 + 64]
    mov r10d, 128                       ; 8*128 / 8 = 128 YMM stores
.zero_o:
    vmovups [rax], ymm1
    add rax, 32
    dec r10d
    jnz .zero_o

    cmp ecx, r8d
    jge .fa_ret
    mov [rsp + 2120], ecx               ; tb = t0

.tile_lp:
    mov eax, [rsp + 2120]               ; tb
    cmp eax, [rsp + 2112]               ; t1
    jge .fa_ret
    mov edx, [rsp + 2112]
    sub edx, eax
    cmp edx, ATTN_TILE_T
    jle .nt_ok
    mov edx, ATTN_TILE_T
.nt_ok:
    mov [rsp + 2124], edx               ; nt

    ; tmax[0..7] = -1e30f
    vbroadcastss ymm0, [rel c_f32_neg1e30]
    vmovaps [rsp + 2048], ymm0

    ; --- Phase 1: Q·K dot products for j = 0..nt-1 across all 8 heads ---
    xor r12d, r12d                      ; j = 0
    mov r13, [rsp + 2080]               ; q_group
    mov eax, [rsp + 2120]               ; tb
    shl rax, 8                          ; tb * 128 * 2 bytes
    mov r14, [rsp + 2088]
    add r14, rax                        ; kh = k_base + tb*256B

.qk_j_lp:
    cmp r12d, [rsp + 2124]
    jge .softmax_phase

    lea eax, [r12d + 2]
    cmp eax, [rsp + 2124]
    jge .no_pf_k
    prefetcht0 [r14 + 512]
    prefetcht0 [r14 + 576]
    prefetcht0 [r14 + 640]
    prefetcht0 [r14 + 704]
.no_pf_k:
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
    vxorps ymm4, ymm4, ymm4
    vxorps ymm5, ymm5, ymm5
    vxorps ymm6, ymm6, ymm6
    vxorps ymm7, ymm7, ymm7

    xor rbx, rbx                        ; i_f32_bytes = 0..512 step 128 (i_f16_bytes = rbx>>1)
.qk_i_lp:
    mov rcx, rbx
    shr rcx, 1                          ; kh byte offset (0, 64, 128, 192)
    vcvtph2ps ymm8,  [r14 + rcx +  0]
    vcvtph2ps ymm9,  [r14 + rcx + 16]
    vcvtph2ps ymm10, [r14 + rcx + 32]
    vcvtph2ps ymm11, [r14 + rcx + 48]

    lea r15, [r13 + rbx]                ; q0 + i
    vfmadd231ps ymm0, ymm8,  [r15 +  0]
    vfmadd231ps ymm0, ymm9,  [r15 + 32]
    vfmadd231ps ymm0, ymm10, [r15 + 64]
    vfmadd231ps ymm0, ymm11, [r15 + 96]

    vfmadd231ps ymm1, ymm8,  [r15 + 512 +  0]
    vfmadd231ps ymm1, ymm9,  [r15 + 512 + 32]
    vfmadd231ps ymm1, ymm10, [r15 + 512 + 64]
    vfmadd231ps ymm1, ymm11, [r15 + 512 + 96]

    vfmadd231ps ymm2, ymm8,  [r15 + 1024 +  0]
    vfmadd231ps ymm2, ymm9,  [r15 + 1024 + 32]
    vfmadd231ps ymm2, ymm10, [r15 + 1024 + 64]
    vfmadd231ps ymm2, ymm11, [r15 + 1024 + 96]

    vfmadd231ps ymm3, ymm8,  [r15 + 1536 +  0]
    vfmadd231ps ymm3, ymm9,  [r15 + 1536 + 32]
    vfmadd231ps ymm3, ymm10, [r15 + 1536 + 64]
    vfmadd231ps ymm3, ymm11, [r15 + 1536 + 96]

    add r15, 2048
    vfmadd231ps ymm4, ymm8,  [r15 +  0]
    vfmadd231ps ymm4, ymm9,  [r15 + 32]
    vfmadd231ps ymm4, ymm10, [r15 + 64]
    vfmadd231ps ymm4, ymm11, [r15 + 96]

    vfmadd231ps ymm5, ymm8,  [r15 + 512 +  0]
    vfmadd231ps ymm5, ymm9,  [r15 + 512 + 32]
    vfmadd231ps ymm5, ymm10, [r15 + 512 + 64]
    vfmadd231ps ymm5, ymm11, [r15 + 512 + 96]

    vfmadd231ps ymm6, ymm8,  [r15 + 1024 +  0]
    vfmadd231ps ymm6, ymm9,  [r15 + 1024 + 32]
    vfmadd231ps ymm6, ymm10, [r15 + 1024 + 64]
    vfmadd231ps ymm6, ymm11, [r15 + 1024 + 96]

    vfmadd231ps ymm7, ymm8,  [r15 + 1536 +  0]
    vfmadd231ps ymm7, ymm9,  [r15 + 1536 + 32]
    vfmadd231ps ymm7, ymm10, [r15 + 1536 + 64]
    vfmadd231ps ymm7, ymm11, [r15 + 1536 + 96]

    add rbx, 128
    cmp rbx, 512
    jb .qk_i_lp

    ; Reduce a0..a7 -> sc_buf[h][j] and update tmax[h]
    vmovss xmm12, [rsp + 2116]          ; inv_sqrt_hd
%macro STORE_HEAD_SCORE 2
    vextractf128 xmm13, ymm%1, 1
    vaddps       xmm14, xmm%1, xmm13
    vmovshdup    xmm13, xmm14
    vaddps       xmm14, xmm14, xmm13
    vmovhlps     xmm13, xmm13, xmm14
    vaddss       xmm14, xmm14, xmm13
    vmulss       xmm14, xmm14, xmm12
    vmovss       [rsp + %2 * 256 + r12 * 4], xmm14
    vmaxss       xmm13, xmm14, [rsp + 2048 + %2 * 4]
    vmovss       [rsp + 2048 + %2 * 4], xmm13
%endmacro
    STORE_HEAD_SCORE 0, 0
    STORE_HEAD_SCORE 1, 1
    STORE_HEAD_SCORE 2, 2
    STORE_HEAD_SCORE 3, 3
    STORE_HEAD_SCORE 4, 4
    STORE_HEAD_SCORE 5, 5
    STORE_HEAD_SCORE 6, 6
    STORE_HEAD_SCORE 7, 7

    add r14, 256
    inc r12d
    jmp .qk_j_lp

    ; --- Phase 2: Online Softmax Rescale & Exp across 8 heads ---
.softmax_phase:
    mov r13, [rsp + 2104]               ; slot
    xor ebx, ebx                        ; h = 0
.sm_h_lp:
    vmovss xmm5, [r13 + rbx * 4]        ; prev_m
    vmovss xmm6, [rsp + 2048 + rbx * 4] ; tmax[h]
    vmaxss xmm6, xmm6, xmm5             ; new_m

    vmovss xmm7, [r13 + 32 + rbx * 4]   ; l_out[h]
    vxorps xmm8, xmm8, xmm8
    vucomiss xmm7, xmm8
    jbe .sm_no_rescale
    vucomiss xmm6, xmm5
    jbe .sm_no_rescale

    vsubss xmm0, xmm5, xmm6             ; prev_m - new_m
    vmovss [rsp + 2132], xmm6           ; save new_m across hv_expf
    call hv_expf                        ; xmm0 = alpha
    vmovss xmm6, [rsp + 2132]
    vmulss xmm7, xmm0, [r13 + 32 + rbx * 4]
    vmovss [r13 + 32 + rbx * 4], xmm7

    vbroadcastss ymm9, xmm0
    mov rax, rbx
    shl rax, 9                          ; h * 512 bytes
    lea rcx, [r13 + 64 + rax]
    xor rdx, rdx
.rescale_o:
    vmulps ymm10, ymm9, [rcx + rdx]
    vmovups [rcx + rdx], ymm10
    add rdx, 32
    cmp rdx, 512
    jb .rescale_o

.sm_no_rescale:
    vmovss [r13 + rbx * 4], xmm6        ; m_out[h] = new_m
    vmovss [rsp + 2132], xmm6
    vbroadcastss ymm14, xmm6            ; vm
    vxorps ymm15, ymm15, ymm15          ; vsum

    mov r14, rbx
    shl r14, 8                          ; h * 256 bytes (sc_buf[h])
    lea r14, [rsp + r14]
    xor r12d, r12d                      ; j = 0
    mov r15d, [rsp + 2124]              ; nt
.sm_v_lp:
    lea eax, [r12d + 8]
    cmp eax, r15d
    jg .sm_v_done
    vmovaps ymm0, [r14 + r12 * 4]
    vsubps ymm0, ymm0, ymm14
    FAST_EXP8_PS
    vmovaps [r14 + r12 * 4], ymm0
    vaddps ymm15, ymm15, ymm0
    add r12d, 8
    jmp .sm_v_lp
.sm_v_done:
    vmovaps ymm0, ymm15
    HSUM256_PS
    vmovss [rsp + 2136], xmm0           ; tsum
.sm_tail_lp:
    cmp r12d, r15d
    jge .sm_tail_done
    vmovss xmm0, [r14 + r12 * 4]
    vsubss xmm0, xmm0, [rsp + 2132]
    call hv_expf
    vmovss [r14 + r12 * 4], xmm0
    vaddss xmm0, xmm0, [rsp + 2136]
    vmovss [rsp + 2136], xmm0
    inc r12d
    jmp .sm_tail_lp
.sm_tail_done:
    vmovss xmm0, [rsp + 2136]
    vaddss xmm0, xmm0, [r13 + 32 + rbx * 4]
    vmovss [r13 + 32 + rbx * 4], xmm0

    inc ebx
    cmp ebx, 8
    jl .sm_h_lp

    ; --- Phase 3: P·V accumulation into slot->o[0..7][0..127] ---
    xor r12d, r12d                      ; j = 0
    mov eax, [rsp + 2120]               ; tb
    shl rax, 8                          ; tb * 256B
    mov r14, [rsp + 2096]
    add r14, rax                        ; vh = v_base + tb*256B
    lea r13, [r13 + 64]                 ; &slot->o[0][0]

.pv_j_lp:
    cmp r12d, [rsp + 2124]
    jge .tile_next

    lea eax, [r12d + 2]
    cmp eax, [rsp + 2124]
    jge .no_pf_v
    prefetcht0 [r14 + 512]
    prefetcht0 [r14 + 576]
    prefetcht0 [r14 + 640]
    prefetcht0 [r14 + 704]
.no_pf_v:
    vbroadcastss ymm0, [rsp +    0 + r12 * 4]
    vbroadcastss ymm1, [rsp +  256 + r12 * 4]
    vbroadcastss ymm2, [rsp +  512 + r12 * 4]
    vbroadcastss ymm3, [rsp +  768 + r12 * 4]
    vbroadcastss ymm4, [rsp + 1024 + r12 * 4]
    vbroadcastss ymm5, [rsp + 1280 + r12 * 4]
    vbroadcastss ymm6, [rsp + 1536 + r12 * 4]
    vbroadcastss ymm7, [rsp + 1792 + r12 * 4]

    xor rbx, rbx                        ; i_f32_bytes = 0..512 step 64
.pv_i_lp:
    mov rcx, rbx
    shr rcx, 1                          ; vh byte offset (0, 32, 64, ...)
    vcvtph2ps ymm8, [r14 + rcx +  0]
    vcvtph2ps ymm9, [r14 + rcx + 16]

    lea r15, [r13 + rbx]
%macro PV_ACC_PAIR 2
    vmovups ymm10, [r15 + %2 +  0]
    vmovups ymm11, [r15 + %2 + 32]
    vfmadd231ps ymm10, ymm%1, ymm8
    vfmadd231ps ymm11, ymm%1, ymm9
    vmovups [r15 + %2 +  0], ymm10
    vmovups [r15 + %2 + 32], ymm11
%endmacro
    PV_ACC_PAIR 0, 0
    PV_ACC_PAIR 1, 512
    PV_ACC_PAIR 2, 1024
    PV_ACC_PAIR 3, 1536
    add r15, 2048
    PV_ACC_PAIR 4, 0
    PV_ACC_PAIR 5, 512
    PV_ACC_PAIR 6, 1024
    PV_ACC_PAIR 7, 1536

    add rbx, 64
    cmp rbx, 512
    jb .pv_i_lp

    add r14, 256
    inc r12d
    jmp .pv_j_lp

.tile_next:
    add dword [rsp + 2120], ATTN_TILE_T
    jmp .tile_lp

.fa_ret:
    lea rsp, [rbp - 40]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ----------------------------------------------------------------------------
; Helper: normalize_slot_to_out(rdi=AttnPartialSlot *slot, rsi=float *dst_8heads)
; Writes dst[h][0..127] = slot->o[h][0..127] / slot->l[h] for h = 0..7.
; ----------------------------------------------------------------------------
normalize_slot_to_out:
    vmovss xmm2, [rel c_f32_one]
    xor ecx, ecx
.nh_lp:
    vdivss xmm0, xmm2, [rdi + 32 + rcx * 4]
    vbroadcastss ymm0, xmm0
    mov rax, rcx
    shl rax, 9                          ; h * 512
    lea r8, [rdi + 64 + rax]
    lea r9, [rsi + rax]
    xor rdx, rdx
.ni_lp:
    vmulps ymm1, ymm0, [r8 + rdx]
    vmovups [r9 + rdx], ymm1
    add rdx, 32
    cmp rdx, 512
    jb .ni_lp
    inc ecx
    cmp ecx, 8
    jl .nh_lp
    ret

; ----------------------------------------------------------------------------
; Worker: decode_attn_splitk_worker(edi=tid, esi=nthreads, rdx=DecodeAttnJob *j)
; ----------------------------------------------------------------------------
decode_attn_splitk_worker:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    and rsp, -32
    sub rsp, ATTN_SLOT_SIZE + 64        ; local AttnPartialSlot (4160B) for direct mode

    mov r12, rdx                        ; j
    mov r13d, edi                       ; tid
    mov r14d, esi                       ; nthreads
    test r13d, r13d
    jnz .not_t0_nt
    mov [r12 + DATT_ACTUAL_NT], r14d
.not_t0_nt:

    cmp r14d, 1
    jne .multi_thread

    ; Single-thread path: both kvh = 0, 1 directly
    xor ebx, ebx
.st_kvh:
    mov rax, rbx
    imul rax, ZAPP_MAX_SEQ * 128 * 2
    mov rdi, [r12 + DATT_Q]
    mov rcx, rbx
    shl rcx, 12                         ; kvh * 8 * 128 * 4 = 4096
    add rdi, rcx
    mov rsi, [r12 + DATT_K_LAYER]
    add rsi, rax
    mov rdx, [r12 + DATT_V_LAYER]
    add rdx, rax
    xor ecx, ecx                        ; t0 = 0
    mov r8d, [r12 + DATT_T]             ; t1 = T
    mov r9, rsp                         ; local slot
    vmovss xmm0, [r12 + DATT_INV_SQRT]
    call flash_attn_8heads_range

    mov rdi, rsp
    mov rsi, [r12 + DATT_OUT]
    mov rcx, rbx
    shl rcx, 12
    add rsi, rcx
    call normalize_slot_to_out

    inc ebx
    cmp ebx, 2
    jl .st_kvh
    jmp .da_ret

.multi_thread:
    mov eax, r14d
    shr eax, 1                          ; max_sub = nthreads >> 1
    mov ecx, [r12 + DATT_T]
    mov edx, 1
    cmp ecx, 96
    jle .sub_cmp
    mov edx, 2
    cmp ecx, 256
    jle .sub_cmp
    mov edx, 4
    cmp ecx, 512
    jle .sub_cmp
    mov edx, eax
.sub_cmp:
    cmp edx, eax
    jle .sub_ok
    mov edx, eax
.sub_ok:
    mov ebx, edx                        ; sub_n
    test r13d, r13d
    jnz .not_t0_sub
    mov [r12 + DATT_N_SUB], ebx
.not_t0_sub:
    lea eax, [ebx + ebx]
    cmp r13d, eax
    jge .da_ret

    ; kvh = (tid < sub_n) ? 0 : 1; sub_id = tid - kvh * sub_n
    xor r15d, r15d                      ; kvh = 0
    mov ecx, r13d                       ; sub_id = tid
    cmp r13d, ebx
    jl .kvh_ready
    mov r15d, 1
    sub ecx, ebx
.kvh_ready:
    ; t0 = (T * sub_id) / sub_n, t1 = (T * (sub_id + 1)) / sub_n
    mov eax, [r12 + DATT_T]
    imul eax, ecx
    cdq
    idiv ebx
    mov [rsp + ATTN_SLOT_SIZE + 0], eax ; t0
    lea eax, [ecx + 1]
    imul eax, [r12 + DATT_T]
    cdq
    idiv ebx
    mov [rsp + ATTN_SLOT_SIZE + 4], eax ; t1

    mov rax, r15
    imul rax, ZAPP_MAX_SEQ * 128 * 2
    mov rdi, [r12 + DATT_Q]
    mov rcx, r15
    shl rcx, 12
    add rdi, rcx
    mov rsi, [r12 + DATT_K_LAYER]
    add rsi, rax
    mov rdx, [r12 + DATT_V_LAYER]
    add rdx, rax
    mov ecx, [rsp + ATTN_SLOT_SIZE + 0]
    mov r8d, [rsp + ATTN_SLOT_SIZE + 4]
    vmovss xmm0, [r12 + DATT_INV_SQRT]

    cmp ebx, 1
    jne .splitk_slot

    ; Direct write (sub_n == 1)
    mov r9, rsp
    call flash_attn_8heads_range
    mov rdi, rsp
    mov rsi, [r12 + DATT_OUT]
    mov rcx, r15
    shl rcx, 12
    add rsi, rcx
    call normalize_slot_to_out
    jmp .da_ret

.splitk_slot:
    mov r9, r13
    imul r9, ATTN_SLOT_SIZE
    add r9, [r12 + DATT_SCRATCH]
    call flash_attn_8heads_range

.da_ret:
    vzeroupper
    lea rsp, [rbp - 40]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ----------------------------------------------------------------------------
; Internal: decode_attn_run(rdi=st, esi=layer, edx=pos, xmm0=inv_sqrt_hd)
; ----------------------------------------------------------------------------
decode_attn_run:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 216                        ; job (56B) + scales[32] (128B) + locals + align

    mov r12, rdi                        ; st
    mov r8, [r12 + ST_HDR]
    mov eax, [r8 + HDR_N_KV_HEADS]
    imul eax, [r8 + HDR_HEAD_DIM]
    imul rax, ZAPP_MAX_SEQ
    movsxd rcx, esi                     ; layer
    imul rax, rcx
    shl rax, 1                          ; layer_off * 2 bytes

    mov rcx, [r12 + ST_Q]
    mov [rsp + DATT_Q], rcx
    mov rcx, [r12 + ST_K_CACHE]
    add rcx, rax
    mov [rsp + DATT_K_LAYER], rcx
    mov rcx, [r12 + ST_V_CACHE]
    add rcx, rax
    mov [rsp + DATT_V_LAYER], rcx
    mov rcx, [r12 + ST_XB]
    mov [rsp + DATT_OUT], rcx
    mov rcx, [r12 + ST_ATTN_SCRATCH]
    mov [rsp + DATT_SCRATCH], rcx
    lea eax, [edx + 1]
    mov [rsp + DATT_T], eax
    vmovss [rsp + DATT_INV_SQRT], xmm0
    mov dword [rsp + DATT_N_SUB], 1
    mov dword [rsp + DATT_ACTUAL_NT], 1

    mov rax, [r12 + ST_DISPATCH]
    test rax, rax
    jz .run_direct
    lea rdi, [rel decode_attn_splitk_worker]
    mov rsi, rsp
    vzeroupper
    call rax
    jmp .after_disp
.run_direct:
    xor edi, edi
    mov esi, 1
    mov rdx, rsp
    call decode_attn_splitk_worker
.after_disp:
    cmp dword [rsp + DATT_ACTUAL_NT], 1
    jle .done
    mov r13d, [rsp + DATT_N_SUB]        ; sub_n
    cmp r13d, 1
    jle .done

    ; Register-blocked Split-K merge into st->xb
    mov r14, [rsp + DATT_SCRATCH]       ; sc
    xor ebx, ebx                        ; kvh = 0..1
.m_kvh_lp:
    mov eax, ebx
    imul eax, r13d                      ; s0 = kvh * sub_n
    mov [rsp + 192], eax                ; s0
    add eax, r13d
    mov [rsp + 196], eax                ; s1

    xor r15d, r15d                      ; h = 0..7
.m_h_lp:
    ; Find gmax across s in [s0, s1)
    vmovss xmm5, [rel c_f32_neg1e30]    ; gmax
    vxorps xmm6, xmm6, xmm6             ; 0.0f
    mov ecx, [rsp + 192]                ; s = s0
.m_max_lp:
    cmp ecx, [rsp + 196]
    jge .m_sum_init
    mov rax, rcx
    imul rax, ATTN_SLOT_SIZE
    add rax, r14
    vmovss xmm7, [rax + r15 * 4 + 32]
    vucomiss xmm7, xmm6
    jbe .m_max_next
    vmaxss xmm5, xmm5, [rax + r15 * 4]
.m_max_next:
    inc ecx
    jmp .m_max_lp

.m_sum_init:
    vmovss [rsp + 200], xmm5            ; gmax
    vxorps xmm6, xmm6, xmm6
    vmovss [rsp + 204], xmm6            ; gsum = 0
    mov ecx, [rsp + 192]                ; s = s0
.m_sum_lp:
    cmp ecx, [rsp + 196]
    jge .m_merge_o
    mov rax, rcx
    imul rax, ATTN_SLOT_SIZE
    add rax, r14
    vmovss xmm7, [rax + r15 * 4 + 32]
    vxorps xmm8, xmm8, xmm8
    vucomiss xmm7, xmm8
    jbe .m_zero_sc
    vmovss xmm0, [rax + r15 * 4]
    vsubss xmm0, xmm0, [rsp + 200]      ; m - gmax
    mov [rsp + 208], ecx
    call hv_expf
    mov ecx, [rsp + 208]
    vmovss [rsp + 64 + rcx * 4], xmm0   ; scales[s] = w
    mov rax, rcx
    imul rax, ATTN_SLOT_SIZE
    add rax, r14
    vmovss xmm1, [rsp + 204]
    vfmadd231ss xmm1, xmm0, [rax + r15 * 4 + 32]
    vmovss [rsp + 204], xmm1
    jmp .m_sum_next
.m_zero_sc:
    mov dword [rsp + 64 + rcx * 4], 0
.m_sum_next:
    inc ecx
    jmp .m_sum_lp

.m_merge_o:
    vmovss xmm0, [rel c_f32_one]
    vdivss xmm0, xmm0, [rsp + 204]      ; 1 / gsum
    vbroadcastss ymm10, xmm0            ; vinv

    mov eax, ebx
    shl eax, 3
    add eax, r15d
    shl rax, 9                          ; (kvh*8 + h) * 512B
    mov r8, [r12 + ST_XB]
    add r8, rax                         ; dst

    mov r9, r15
    shl r9, 9
    add r9, 64                          ; offset of o[h][0] inside AttnPartialSlot

    xor rdx, rdx                        ; i_bytes = 0..512 step 128
.m_i_lp:
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3

    mov ecx, [rsp + 192]                ; s = s0
    mov rax, rcx
    imul rax, ATTN_SLOT_SIZE
    lea r10, [r14 + rax]
    add r10, r9
    add r10, rdx                        ; &sc[s].o[h][i]
.m_s_lp:
    cmp ecx, [rsp + 196]
    jge .m_store_i
    vmovss xmm4, [rsp + 64 + rcx * 4]
    vxorps xmm5, xmm5, xmm5
    vucomiss xmm4, xmm5
    je .m_s_next
    vbroadcastss ymm4, xmm4
    vfmadd231ps ymm0, ymm4, [r10 +  0]
    vfmadd231ps ymm1, ymm4, [r10 + 32]
    vfmadd231ps ymm2, ymm4, [r10 + 64]
    vfmadd231ps ymm3, ymm4, [r10 + 96]
.m_s_next:
    add r10, ATTN_SLOT_SIZE
    inc ecx
    jmp .m_s_lp

.m_store_i:
    vmulps ymm0, ymm0, ymm10
    vmulps ymm1, ymm1, ymm10
    vmulps ymm2, ymm2, ymm10
    vmulps ymm3, ymm3, ymm10
    vmovups [r8 + rdx +  0], ymm0
    vmovups [r8 + rdx + 32], ymm1
    vmovups [r8 + rdx + 64], ymm2
    vmovups [r8 + rdx + 96], ymm3

    add rdx, 128
    cmp rdx, 512
    jb .m_i_lp

    inc r15d
    cmp r15d, 8
    jl .m_h_lp

    inc ebx
    cmp ebx, 2
    jl .m_kvh_lp

.done:
    add rsp, 216
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ----------------------------------------------------------------------------
; Worker: batch_rmsnorm_worker(edi=tid, esi=nthreads, rdx=BatchRmsNormJob *j)
; ----------------------------------------------------------------------------
batch_rmsnorm_worker:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 8

    mov r12, rdx                        ; j
    mov eax, [r12 + BRMS_B]
    COMPUTE_RANGE                       ; eax=b0, edx=b1
    mov ebx, eax
    mov r15d, edx
    mov r13d, [r12 + BRMS_DIM]
    mov r14, r13
    shl r14, 2                          ; dim * 4 bytes

.br_lp:
    cmp ebx, r15d
    jge .br_done
    movsxd rax, ebx
    imul rax, r14
    mov rdi, [r12 + BRMS_OUT]
    add rdi, rax
    mov rsi, [r12 + BRMS_IN]
    add rsi, rax
    mov rdx, [r12 + BRMS_W]
    mov ecx, r13d
    vmovss xmm0, [r12 + BRMS_EPS]
    call rmsnorm
    inc ebx
    jmp .br_lp

.br_done:
    vzeroupper
    add rsp, 8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ----------------------------------------------------------------------------
; Worker: pack_x_worker(edi=tid, esi=nthreads, rdx=PackXJob *j)
; Contiguous 24-wide L1d-optimal X_pack via AVX2 8x8 transpose!
; ----------------------------------------------------------------------------
pack_x_worker:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 40                         ; locals

    mov r12, rdx                        ; j
    mov eax, [r12 + PKX_COLS]
    shr eax, 3                          ; n_k8
    COMPUTE_RANGE                       ; eax=k8_0, edx=k8_1
    mov ebx, eax                        ; k8
    mov [rsp + 0], edx                  ; k8_1

    mov eax, [r12 + PKX_COLS]
    shl rax, 2
    mov [rsp + 8], rax                  ; cols_bytes = cols * 4
    mov eax, [r12 + PKX_B_PAD]
    shl rax, 10                         ; 256 * B_pad * 4 bytes
    mov [rsp + 16], rax                 ; blk_stride_bytes

.k8_lp:
    cmp ebx, [rsp + 0]
    jge .pk_done

    mov eax, ebx
    shl eax, 3                          ; k_abs
    mov r13d, eax
    shr r13d, 8                         ; blk
    and eax, 255                        ; kin
    mov [rsp + 24], eax                 ; kin

    mov rax, r13
    imul rax, [rsp + 16]
    add rax, [r12 + PKX_X_PACK]         ; blk_base
    mov [rsp + 32], rax

    xor r14d, r14d                      ; b0 = 0
.b0_lp:
    mov eax, [r12 + PKX_B_PAD]
    cmp r14d, eax
    jge .k8_next
    sub eax, r14d                       ; rem = B_pad - b0
    cmp eax, 24
    jle .nr_ok
    mov eax, 24
.nr_ok:
    mov r15d, eax                       ; nr

    ; tile_base = blk_base + (b0*256 + kin*nr)*4
    mov rcx, r14
    shl rcx, 8
    mov eax, [rsp + 24]                 ; kin
    imul eax, r15d
    add rcx, rax
    shl rcx, 2
    add rcx, [rsp + 32]                 ; tile_base

    xor r13d, r13d                      ; g = 0
.g_lp:
    cmp r13d, r15d
    jge .b0_next

    lea eax, [r14d + r13d]              ; bs = b0 + g
    mov rdx, [rsp + 8]                  ; cols_bytes
    mov r8, rax
    imul r8, rdx
    mov r9d, ebx
    shl r9d, 5                          ; k_abs * 4
    add r8, r9
    add r8, [r12 + PKX_X]               ; &X[bs * cols + k_abs]

    lea r10d, [eax + 7]
    cmp r10d, [r12 + PKX_B]
    jge .partial_8

    vmovups ymm0, [r8]
    add r8, rdx
    vmovups ymm1, [r8]
    add r8, rdx
    vmovups ymm2, [r8]
    add r8, rdx
    vmovups ymm3, [r8]
    add r8, rdx
    vmovups ymm4, [r8]
    add r8, rdx
    vmovups ymm5, [r8]
    add r8, rdx
    vmovups ymm6, [r8]
    add r8, rdx
    vmovups ymm7, [r8]
    jmp .do_transpose

.partial_8:
    mov r11d, [r12 + PKX_B]
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
    vxorps ymm4, ymm4, ymm4
    vxorps ymm5, ymm5, ymm5
    vxorps ymm6, ymm6, ymm6
    vxorps ymm7, ymm7, ymm7
    cmp eax, r11d
    jge .do_transpose
    vmovups ymm0, [r8]
    add r8, rdx
    inc eax
    cmp eax, r11d
    jge .do_transpose
    vmovups ymm1, [r8]
    add r8, rdx
    inc eax
    cmp eax, r11d
    jge .do_transpose
    vmovups ymm2, [r8]
    add r8, rdx
    inc eax
    cmp eax, r11d
    jge .do_transpose
    vmovups ymm3, [r8]
    add r8, rdx
    inc eax
    cmp eax, r11d
    jge .do_transpose
    vmovups ymm4, [r8]
    add r8, rdx
    inc eax
    cmp eax, r11d
    jge .do_transpose
    vmovups ymm5, [r8]
    add r8, rdx
    inc eax
    cmp eax, r11d
    jge .do_transpose
    vmovups ymm6, [r8]

.do_transpose:
    lea rdi, [rcx + r13 * 4]            ; tile_base + g
    mov esi, r15d
    shl esi, 2                          ; nr * 4 bytes
    call transpose8x8_store_strided

    add r13d, 8
    jmp .g_lp

.b0_next:
    add r14d, r15d
    jmp .b0_lp

.k8_next:
    inc ebx
    jmp .k8_lp

.pk_done:
    vzeroupper
    add rsp, 40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
; ============================================================================
; Part 5A: Prefill GEMM Micro-Kernels (4x24/4x16/4x8) & Prefill Parallel Workers
; ============================================================================

section .rodata
align 32
c_iota_0_7: dd 0, 1, 2, 3, 4, 5, 6, 7

section .text

; Prefill Job Struct Offsets
%define PQKV_WQ             0x00
%define PQKV_WK             0x08
%define PQKV_WV             0x10
%define PQKV_X_PACK         0x18
%define PQKV_BQ             0x20
%define PQKV_BK             0x28
%define PQKV_BV             0x30
%define PQKV_B              0x38
%define PQKV_B_PAD          0x3C
%define PQKV_DIM            0x40
%define PQKV_KV_DIM         0x44
%define PQKV_NB             0x48
%define PQKV_SIZE           0x50

%define PMM_W               0x00
%define PMM_X_PACK          0x08
%define PMM_OUT             0x10
%define PMM_B               0x18
%define PMM_B_PAD           0x1C
%define PMM_ROWS            0x20
%define PMM_NB              0x24
%define PMM_ADD_RES         0x28
%define PMM_SIZE            0x30

%define PGU_WGATE           0x00
%define PGU_WUP             0x08
%define PGU_X_PACK_IN       0x10
%define PGU_X_PACK_OUT      0x18
%define PGU_B               0x20
%define PGU_B_PAD           0x24
%define PGU_FFN_DIM         0x28
%define PGU_NB              0x2C
%define PGU_SIZE            0x30

%define PATT_BQ             0x00
%define PATT_BXB            0x08
%define PATT_ROPE_COS       0x10
%define PATT_ROPE_SIN       0x18
%define PATT_K_LAYER        0x20
%define PATT_V_LAYER        0x28
%define PATT_P0             0x30
%define PATT_B              0x34
%define PATT_DIM            0x38
%define PATT_INV_SQRT       0x3C
%define PATT_SIZE           0x40

%define CBUF_ROW_BYTES      (PREFILL_B * 4)     ; 384 bytes

; ----------------------------------------------------------------------------
; Micro-kernel: micro_4x24(rdi=wbuf[4][256], rsi=xp, rdx=&cbuf[r_off][b0])
; 12 YMM accumulators (ymm0..11) + 3 X loads (ymm12..14) + 1 W broadcast (ymm15)
; Unrolled x2 over k=0..255! Zero stack spills!
; ----------------------------------------------------------------------------
micro_4x24:
    vmovaps ymm0,  [rdx + 0 * CBUF_ROW_BYTES +  0]
    vmovaps ymm1,  [rdx + 0 * CBUF_ROW_BYTES + 32]
    vmovaps ymm2,  [rdx + 0 * CBUF_ROW_BYTES + 64]
    vmovaps ymm3,  [rdx + 1 * CBUF_ROW_BYTES +  0]
    vmovaps ymm4,  [rdx + 1 * CBUF_ROW_BYTES + 32]
    vmovaps ymm5,  [rdx + 1 * CBUF_ROW_BYTES + 64]
    vmovaps ymm6,  [rdx + 2 * CBUF_ROW_BYTES +  0]
    vmovaps ymm7,  [rdx + 2 * CBUF_ROW_BYTES + 32]
    vmovaps ymm8,  [rdx + 2 * CBUF_ROW_BYTES + 64]
    vmovaps ymm9,  [rdx + 3 * CBUF_ROW_BYTES +  0]
    vmovaps ymm10, [rdx + 3 * CBUF_ROW_BYTES + 32]
    vmovaps ymm11, [rdx + 3 * CBUF_ROW_BYTES + 64]

    xor eax, eax
align 16
.k_lp:
    ; k + 0
    vmovaps ymm12, [rsi +  0]
    vmovaps ymm13, [rsi + 32]
    vmovaps ymm14, [rsi + 64]

    vbroadcastss ymm15, [rdi + rax +    0]
    vfmadd231ps ymm0,  ymm15, ymm12
    vfmadd231ps ymm1,  ymm15, ymm13
    vfmadd231ps ymm2,  ymm15, ymm14
    vbroadcastss ymm15, [rdi + rax + 1024]
    vfmadd231ps ymm3,  ymm15, ymm12
    vfmadd231ps ymm4,  ymm15, ymm13
    vfmadd231ps ymm5,  ymm15, ymm14
    vbroadcastss ymm15, [rdi + rax + 2048]
    vfmadd231ps ymm6,  ymm15, ymm12
    vfmadd231ps ymm7,  ymm15, ymm13
    vfmadd231ps ymm8,  ymm15, ymm14
    vbroadcastss ymm15, [rdi + rax + 3072]
    vfmadd231ps ymm9,  ymm15, ymm12
    vfmadd231ps ymm10, ymm15, ymm13
    vfmadd231ps ymm11, ymm15, ymm14

    ; k + 1
    vmovaps ymm12, [rsi +  96]
    vmovaps ymm13, [rsi + 128]
    vmovaps ymm14, [rsi + 160]

    vbroadcastss ymm15, [rdi + rax +    4]
    vfmadd231ps ymm0,  ymm15, ymm12
    vfmadd231ps ymm1,  ymm15, ymm13
    vfmadd231ps ymm2,  ymm15, ymm14
    vbroadcastss ymm15, [rdi + rax + 1028]
    vfmadd231ps ymm3,  ymm15, ymm12
    vfmadd231ps ymm4,  ymm15, ymm13
    vfmadd231ps ymm5,  ymm15, ymm14
    vbroadcastss ymm15, [rdi + rax + 2052]
    vfmadd231ps ymm6,  ymm15, ymm12
    vfmadd231ps ymm7,  ymm15, ymm13
    vfmadd231ps ymm8,  ymm15, ymm14
    vbroadcastss ymm15, [rdi + rax + 3076]
    vfmadd231ps ymm9,  ymm15, ymm12
    vfmadd231ps ymm10, ymm15, ymm13
    vfmadd231ps ymm11, ymm15, ymm14

    add rsi, 192
    add eax, 8
    cmp eax, 1024
    jb .k_lp

    vmovaps [rdx + 0 * CBUF_ROW_BYTES +  0], ymm0
    vmovaps [rdx + 0 * CBUF_ROW_BYTES + 32], ymm1
    vmovaps [rdx + 0 * CBUF_ROW_BYTES + 64], ymm2
    vmovaps [rdx + 1 * CBUF_ROW_BYTES +  0], ymm3
    vmovaps [rdx + 1 * CBUF_ROW_BYTES + 32], ymm4
    vmovaps [rdx + 1 * CBUF_ROW_BYTES + 64], ymm5
    vmovaps [rdx + 2 * CBUF_ROW_BYTES +  0], ymm6
    vmovaps [rdx + 2 * CBUF_ROW_BYTES + 32], ymm7
    vmovaps [rdx + 2 * CBUF_ROW_BYTES + 64], ymm8
    vmovaps [rdx + 3 * CBUF_ROW_BYTES +  0], ymm9
    vmovaps [rdx + 3 * CBUF_ROW_BYTES + 32], ymm10
    vmovaps [rdx + 3 * CBUF_ROW_BYTES + 64], ymm11
    ret

; ----------------------------------------------------------------------------
; Micro-kernel: micro_4x16(rdi=wbuf[4][256], rsi=xp, rdx=&cbuf[r_off][b0])
; ----------------------------------------------------------------------------
micro_4x16:
    vmovaps ymm0, [rdx + 0 * CBUF_ROW_BYTES +  0]
    vmovaps ymm1, [rdx + 0 * CBUF_ROW_BYTES + 32]
    vmovaps ymm2, [rdx + 1 * CBUF_ROW_BYTES +  0]
    vmovaps ymm3, [rdx + 1 * CBUF_ROW_BYTES + 32]
    vmovaps ymm4, [rdx + 2 * CBUF_ROW_BYTES +  0]
    vmovaps ymm5, [rdx + 2 * CBUF_ROW_BYTES + 32]
    vmovaps ymm6, [rdx + 3 * CBUF_ROW_BYTES +  0]
    vmovaps ymm7, [rdx + 3 * CBUF_ROW_BYTES + 32]

    xor eax, eax
align 16
.k_lp:
    vmovaps ymm8, [rsi +  0]
    vmovaps ymm9, [rsi + 32]
    vbroadcastss ymm15, [rdi + rax +    0]
    vfmadd231ps ymm0, ymm15, ymm8
    vfmadd231ps ymm1, ymm15, ymm9
    vbroadcastss ymm15, [rdi + rax + 1024]
    vfmadd231ps ymm2, ymm15, ymm8
    vfmadd231ps ymm3, ymm15, ymm9
    vbroadcastss ymm15, [rdi + rax + 2048]
    vfmadd231ps ymm4, ymm15, ymm8
    vfmadd231ps ymm5, ymm15, ymm9
    vbroadcastss ymm15, [rdi + rax + 3072]
    vfmadd231ps ymm6, ymm15, ymm8
    vfmadd231ps ymm7, ymm15, ymm9

    add rsi, 64
    add eax, 4
    cmp eax, 1024
    jb .k_lp

    vmovaps [rdx + 0 * CBUF_ROW_BYTES +  0], ymm0
    vmovaps [rdx + 0 * CBUF_ROW_BYTES + 32], ymm1
    vmovaps [rdx + 1 * CBUF_ROW_BYTES +  0], ymm2
    vmovaps [rdx + 1 * CBUF_ROW_BYTES + 32], ymm3
    vmovaps [rdx + 2 * CBUF_ROW_BYTES +  0], ymm4
    vmovaps [rdx + 2 * CBUF_ROW_BYTES + 32], ymm5
    vmovaps [rdx + 3 * CBUF_ROW_BYTES +  0], ymm6
    vmovaps [rdx + 3 * CBUF_ROW_BYTES + 32], ymm7
    ret

; ----------------------------------------------------------------------------
; Micro-kernel: micro_4x8(rdi=wbuf[4][256], rsi=xp, rdx=&cbuf[r_off][b0])
; ----------------------------------------------------------------------------
micro_4x8:
    vmovaps ymm0, [rdx + 0 * CBUF_ROW_BYTES]
    vmovaps ymm1, [rdx + 1 * CBUF_ROW_BYTES]
    vmovaps ymm2, [rdx + 2 * CBUF_ROW_BYTES]
    vmovaps ymm3, [rdx + 3 * CBUF_ROW_BYTES]

    xor eax, eax
align 16
.k_lp:
    vmovaps ymm4, [rsi]
    vbroadcastss ymm15, [rdi + rax +    0]
    vfmadd231ps ymm0, ymm15, ymm4
    vbroadcastss ymm15, [rdi + rax + 1024]
    vfmadd231ps ymm1, ymm15, ymm4
    vbroadcastss ymm15, [rdi + rax + 2048]
    vfmadd231ps ymm2, ymm15, ymm4
    vbroadcastss ymm15, [rdi + rax + 3072]
    vfmadd231ps ymm3, ymm15, ymm4

    add rsi, 32
    add eax, 4
    cmp eax, 1024
    jb .k_lp

    vmovaps [rdx + 0 * CBUF_ROW_BYTES], ymm0
    vmovaps [rdx + 1 * CBUF_ROW_BYTES], ymm1
    vmovaps [rdx + 2 * CBUF_ROW_BYTES], ymm2
    vmovaps [rdx + 3 * CBUF_ROW_BYTES], ymm3
    ret

; ----------------------------------------------------------------------------
; Internal: gemm_4rows_blk(rdi=blk_ptr_row0, rsi=row_stride_bytes,
;                          rdx=blk_xpack, ecx=B_pad, r8=wbuf, r9=cbuf_r_off)
; ----------------------------------------------------------------------------
gemm_4rows_blk:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12, rdi                        ; blk_ptr
    mov r13, rsi                        ; row_stride_bytes
    mov r14, rdx                        ; blk_xpack
    mov r15d, ecx                       ; B_pad
    mov rbx, r8                         ; wbuf
    ; Save cbuf_r_off in r10? No, dequant_8blocks_q8_0_avx2 doesn't clobber r9/r10,
    ; but let's save r9 across calls on stack!
    sub rsp, 16                         ; 5 pushes + 16 = 56 -> wait: 5 pushes = 40 (rsp%16=0) + 16 -> rsp%16=0!
    mov [rsp + 0], r9                   ; cbuf_r_off

    ; Dequantize 4 weight rows (each 8 Q8_0 blocks -> 256 floats)
    mov rdi, r12
    mov rsi, rbx
    call dequant_8blocks_q8_0_avx2

    lea rdi, [r12 + r13]
    lea rsi, [rbx + 1024]
    call dequant_8blocks_q8_0_avx2

    lea rdi, [r12 + r13 * 2]
    lea rsi, [rbx + 2048]
    call dequant_8blocks_q8_0_avx2

    lea rdi, [r12 + r13 * 2]
    add rdi, r13
    lea rsi, [rbx + 3072]
    call dequant_8blocks_q8_0_avx2

    ; Loop b0 across B_pad in 24/16/8 tiles
    xor r12d, r12d                      ; b0 = 0
    mov r13, [rsp + 0]                  ; cbuf_r_off
.b_lp:
    cmp r12d, r15d
    jge .done
    mov eax, r15d
    sub eax, r12d                       ; rem = B_pad - b0

    mov rsi, r12
    shl rsi, 10                         ; b0 * 256 * 4
    add rsi, r14                        ; xp = blk_xpack + b0*1024
    lea rdx, [r13 + r12 * 4]            ; &cbuf[r_off][b0]
    mov rdi, rbx                        ; wbuf

    cmp eax, 24
    jl .chk_16
    call micro_4x24
    add r12d, 24
    jmp .b_lp
.chk_16:
    cmp eax, 16
    jne .do_8
    call micro_4x16
    add r12d, 16
    jmp .b_lp
.do_8:
    call micro_4x8
    add r12d, 8
    jmp .b_lp

.done:
    add rsp, 16
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Worker: prefill_qkv_worker(edi=tid, esi=nthreads, rdx=PrefillQkvJob *j)
; Stack: wbuf[4][256] (4096B) + cbuf[8][96] (3072B) + locals (64B) = 7232B
; ----------------------------------------------------------------------------
prefill_qkv_worker:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    and rsp, -32
    sub rsp, 7232
    ; [rsp +    0 .. 4095] = wbuf[4][256]
    ; [rsp + 4096 .. 7167] = cbuf[8][96]
    ; [rsp + 7168] = g1
    ; [rsp + 7176] = row_stride_bytes (nb * 8 * 34)
    ; [rsp + 7184] = xpack_blk_stride (256 * B_pad * 4)
    ; [rsp + 7192] = out_base
    ; [rsp + 7200] = out_stride_bytes
    ; [rsp + 7208] = r_local

    mov r12, rdx                        ; j
    mov eax, [r12 + PQKV_DIM]
    mov ecx, [r12 + PQKV_KV_DIM]
    lea eax, [eax + ecx * 2]
    shr eax, 3                          ; total_g8
    COMPUTE_RANGE
    mov ebx, eax                        ; g = g0
    mov [rsp + 7168], edx               ; g1

    mov eax, [r12 + PQKV_NB]
    imul rax, 8 * BLOCK_Q8_0_SIZE
    mov [rsp + 7176], rax               ; row_stride_bytes
    mov eax, [r12 + PQKV_B_PAD]
    shl rax, 10
    mov [rsp + 7184], rax               ; xpack_blk_stride

.g_lp:
    cmp ebx, [rsp + 7168]
    jge .pq_done

    mov eax, ebx
    shl eax, 3                          ; gr = g << 3
    mov ecx, [r12 + PQKV_DIM]
    mov edx, [r12 + PQKV_KV_DIM]
    cmp eax, ecx
    jge .chk_k
    mov r13, [r12 + PQKV_WQ]
    mov r8, [r12 + PQKV_BQ]
    mov r9d, ecx
    mov r10d, eax
    jmp .sel_ok
.chk_k:
    lea r11d, [ecx + edx]
    cmp eax, r11d
    jge .sel_v
    mov r13, [r12 + PQKV_WK]
    mov r8, [r12 + PQKV_BK]
    mov r9d, edx
    mov r10d, eax
    sub r10d, ecx
    jmp .sel_ok
.sel_v:
    mov r13, [r12 + PQKV_WV]
    mov r8, [r12 + PQKV_BV]
    mov r9d, edx
    mov r10d, eax
    sub r10d, r11d
.sel_ok:
    mov [rsp + 7192], r8                ; out_base
    shl r9, 2
    mov [rsp + 7200], r9                ; out_stride_bytes
    mov [rsp + 7208], r10d              ; r_local

    ; Zero cbuf[0..7][0..B_pad-1]
    vxorps ymm0, ymm0, ymm0
    mov ecx, [r12 + PQKV_B_PAD]
    shl ecx, 2                          ; B_pad * 4
    lea rdi, [rsp + 4096]
    mov edx, 8
.zc_dr:
    xor eax, eax
.zc_b:
    vmovaps [rdi + rax], ymm0
    add eax, 32
    cmp eax, ecx
    jb .zc_b
    add rdi, CBUF_ROW_BYTES
    dec edx
    jnz .zc_dr

    ; Advance r13 = w_base + r_local * row_stride_bytes
    mov eax, [rsp + 7208]
    imul rax, [rsp + 7176]
    add r13, rax

    ; Loop blk = 0..nb-1
    xor r14d, r14d                      ; blk
    mov r15, [r12 + PQKV_X_PACK]        ; blk_xp
.blk_lp:
    cmp r14d, [r12 + PQKV_NB]
    jge .store_out

    mov rdi, r13                        ; row 0..3 at blk
    mov rsi, [rsp + 7176]
    mov rdx, r15
    mov ecx, [r12 + PQKV_B_PAD]
    mov r8, rsp                         ; wbuf
    lea r9, [rsp + 4096]                ; cbuf[0]
    call gemm_4rows_blk

    mov rax, [rsp + 7176]
    lea rdi, [r13 + rax * 4]            ; row 4..7 at blk
    mov rsi, rax
    mov rdx, r15
    mov ecx, [r12 + PQKV_B_PAD]
    mov r8, rsp
    lea r9, [rsp + 4096 + 4 * CBUF_ROW_BYTES]
    call gemm_4rows_blk

    add r13, 8 * BLOCK_Q8_0_SIZE
    add r15, [rsp + 7184]
    inc r14d
    jmp .blk_lp

.store_out:
    ; Scatter cbuf[0..7][b] to out_base[b * out_stride + r_local + 0..7]
    mov rdi, [rsp + 7192]
    mov eax, [rsp + 7208]
    lea rdi, [rdi + rax * 4]            ; &out[0][r_local]
    mov rsi, [rsp + 7200]               ; out_stride_bytes
    xor ecx, ecx                        ; b = 0
    mov edx, [r12 + PQKV_B]
.st_b:
    cmp ecx, edx
    jge .g_next
    mov eax, [rsp + 4096 + 0 * CBUF_ROW_BYTES + rcx * 4]
    mov [rdi +  0], eax
    mov eax, [rsp + 4096 + 1 * CBUF_ROW_BYTES + rcx * 4]
    mov [rdi +  4], eax
    mov eax, [rsp + 4096 + 2 * CBUF_ROW_BYTES + rcx * 4]
    mov [rdi +  8], eax
    mov eax, [rsp + 4096 + 3 * CBUF_ROW_BYTES + rcx * 4]
    mov [rdi + 12], eax
    mov eax, [rsp + 4096 + 4 * CBUF_ROW_BYTES + rcx * 4]
    mov [rdi + 16], eax
    mov eax, [rsp + 4096 + 5 * CBUF_ROW_BYTES + rcx * 4]
    mov [rdi + 20], eax
    mov eax, [rsp + 4096 + 6 * CBUF_ROW_BYTES + rcx * 4]
    mov [rdi + 24], eax
    mov eax, [rsp + 4096 + 7 * CBUF_ROW_BYTES + rcx * 4]
    mov [rdi + 28], eax
    add rdi, rsi
    inc ecx
    jmp .st_b

.g_next:
    inc ebx
    jmp .g_lp

.pq_done:
    vzeroupper
    lea rsp, [rbp - 40]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ----------------------------------------------------------------------------
; Worker: prefill_matmul_worker(edi=tid, esi=nthreads, rdx=PrefillMatmulJob *j)
; ----------------------------------------------------------------------------
prefill_matmul_worker:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    and rsp, -32
    sub rsp, 7232

    mov r12, rdx                        ; j
    mov eax, [r12 + PMM_ROWS]
    shr eax, 3
    COMPUTE_RANGE
    mov ebx, eax                        ; g = g0
    mov [rsp + 7168], edx               ; g1

    mov eax, [r12 + PMM_NB]
    imul rax, 8 * BLOCK_Q8_0_SIZE
    mov [rsp + 7176], rax               ; row_stride_bytes
    mov eax, [r12 + PMM_B_PAD]
    shl rax, 10
    mov [rsp + 7184], rax               ; xpack_blk_stride
    mov eax, [r12 + PMM_ROWS]
    shl rax, 2
    mov [rsp + 7192], rax               ; out_stride_bytes

.pm_g_lp:
    cmp ebx, [rsp + 7168]
    jge .pm_done

    ; Zero cbuf
    vxorps ymm0, ymm0, ymm0
    mov ecx, [r12 + PMM_B_PAD]
    shl ecx, 2
    lea rdi, [rsp + 4096]
    mov edx, 8
.pm_zc_dr:
    xor eax, eax
.pm_zc_b:
    vmovaps [rdi + rax], ymm0
    add eax, 32
    cmp eax, ecx
    jb .pm_zc_b
    add rdi, CBUF_ROW_BYTES
    dec edx
    jnz .pm_zc_dr

    mov eax, ebx
    shl eax, 3                          ; r = g << 3
    imul rax, [rsp + 7176]
    mov r13, [r12 + PMM_W]
    add r13, rax

    xor r14d, r14d                      ; blk
    mov r15, [r12 + PMM_X_PACK]
.pm_blk:
    cmp r14d, [r12 + PMM_NB]
    jge .pm_store

    mov rdi, r13
    mov rsi, [rsp + 7176]
    mov rdx, r15
    mov ecx, [r12 + PMM_B_PAD]
    mov r8, rsp
    lea r9, [rsp + 4096]
    call gemm_4rows_blk

    mov rax, [rsp + 7176]
    lea rdi, [r13 + rax * 4]
    mov rsi, rax
    mov rdx, r15
    mov ecx, [r12 + PMM_B_PAD]
    mov r8, rsp
    lea r9, [rsp + 4096 + 4 * CBUF_ROW_BYTES]
    call gemm_4rows_blk

    add r13, 8 * BLOCK_Q8_0_SIZE
    add r15, [rsp + 7184]
    inc r14d
    jmp .pm_blk

.pm_store:
    mov eax, ebx
    shl eax, 5                          ; r * 4 bytes
    mov rdi, [r12 + PMM_OUT]
    add rdi, rax
    mov rsi, [rsp + 7192]               ; out_stride_bytes
    xor ecx, ecx
    mov edx, [r12 + PMM_B]
    cmp dword [r12 + PMM_ADD_RES], 0
    jnz .pm_st_add

.pm_st_set:
    cmp ecx, edx
    jge .pm_g_next
    mov eax, [rsp + 4096 + 0 * CBUF_ROW_BYTES + rcx * 4]
    mov [rdi +  0], eax
    mov eax, [rsp + 4096 + 1 * CBUF_ROW_BYTES + rcx * 4]
    mov [rdi +  4], eax
    mov eax, [rsp + 4096 + 2 * CBUF_ROW_BYTES + rcx * 4]
    mov [rdi +  8], eax
    mov eax, [rsp + 4096 + 3 * CBUF_ROW_BYTES + rcx * 4]
    mov [rdi + 12], eax
    mov eax, [rsp + 4096 + 4 * CBUF_ROW_BYTES + rcx * 4]
    mov [rdi + 16], eax
    mov eax, [rsp + 4096 + 5 * CBUF_ROW_BYTES + rcx * 4]
    mov [rdi + 20], eax
    mov eax, [rsp + 4096 + 6 * CBUF_ROW_BYTES + rcx * 4]
    mov [rdi + 24], eax
    mov eax, [rsp + 4096 + 7 * CBUF_ROW_BYTES + rcx * 4]
    mov [rdi + 28], eax
    add rdi, rsi
    inc ecx
    jmp .pm_st_set

.pm_st_add:
    cmp ecx, edx
    jge .pm_g_next
    vmovss xmm0, [rdi +  0]
    vaddss xmm0, xmm0, [rsp + 4096 + 0 * CBUF_ROW_BYTES + rcx * 4]
    vmovss [rdi +  0], xmm0
    vmovss xmm0, [rdi +  4]
    vaddss xmm0, xmm0, [rsp + 4096 + 1 * CBUF_ROW_BYTES + rcx * 4]
    vmovss [rdi +  4], xmm0
    vmovss xmm0, [rdi +  8]
    vaddss xmm0, xmm0, [rsp + 4096 + 2 * CBUF_ROW_BYTES + rcx * 4]
    vmovss [rdi +  8], xmm0
    vmovss xmm0, [rdi + 12]
    vaddss xmm0, xmm0, [rsp + 4096 + 3 * CBUF_ROW_BYTES + rcx * 4]
    vmovss [rdi + 12], xmm0
    vmovss xmm0, [rdi + 16]
    vaddss xmm0, xmm0, [rsp + 4096 + 4 * CBUF_ROW_BYTES + rcx * 4]
    vmovss [rdi + 16], xmm0
    vmovss xmm0, [rdi + 20]
    vaddss xmm0, xmm0, [rsp + 4096 + 5 * CBUF_ROW_BYTES + rcx * 4]
    vmovss [rdi + 20], xmm0
    vmovss xmm0, [rdi + 24]
    vaddss xmm0, xmm0, [rsp + 4096 + 6 * CBUF_ROW_BYTES + rcx * 4]
    vmovss [rdi + 24], xmm0
    vmovss xmm0, [rdi + 28]
    vaddss xmm0, xmm0, [rsp + 4096 + 7 * CBUF_ROW_BYTES + rcx * 4]
    vmovss [rdi + 28], xmm0
    add rdi, rsi
    inc ecx
    jmp .pm_st_add

.pm_g_next:
    inc ebx
    jmp .pm_g_lp

.pm_done:
    vzeroupper
    lea rsp, [rbp - 40]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ----------------------------------------------------------------------------
; Worker: prefill_gate_up_pack_worker(edi=tid, esi=nthreads, rdx=PrefillGateUpPackJob *j)
; Fused Gate + Up + AVX2 SwiGLU writing directly into contiguous X_pack_out!
; Stack: wbuf (4096B) + cbuf_g (3072B) + cbuf_u (3072B) + locals (64B) = 10304B
; ----------------------------------------------------------------------------
prefill_gate_up_pack_worker:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    and rsp, -32
    sub rsp, 10304
    ; [rsp +     0 ..  4095] = wbuf[4][256]
    ; [rsp +  4096 ..  7167] = cbuf_g[8][96]
    ; [rsp +  7168 .. 10239] = cbuf_u[8][96]
    ; [rsp + 10240] = g1
    ; [rsp + 10248] = row_stride_bytes
    ; [rsp + 10256] = xpack_blk_stride
    ; [rsp + 10264] = wg_ptr
    ; [rsp + 10272] = wu_ptr

    mov r12, rdx                        ; j
    mov eax, [r12 + PGU_FFN_DIM]
    shr eax, 3
    COMPUTE_RANGE
    mov ebx, eax                        ; g = g0
    mov [rsp + 10240], edx              ; g1

    mov eax, [r12 + PGU_NB]
    imul rax, 8 * BLOCK_Q8_0_SIZE
    mov [rsp + 10248], rax              ; row_stride_bytes
    mov eax, [r12 + PGU_B_PAD]
    shl rax, 10
    mov [rsp + 10256], rax              ; xpack_blk_stride

.pgu_g_lp:
    cmp ebx, [rsp + 10240]
    jge .pgu_done

    ; Zero cbuf_g and cbuf_u
    vxorps ymm0, ymm0, ymm0
    mov ecx, [r12 + PGU_B_PAD]
    shl ecx, 2
    lea rdi, [rsp + 4096]
    lea rsi, [rsp + 7168]
    mov edx, 8
.pgu_zc_dr:
    xor eax, eax
.pgu_zc_b:
    vmovaps [rdi + rax], ymm0
    vmovaps [rsi + rax], ymm0
    add eax, 32
    cmp eax, ecx
    jb .pgu_zc_b
    add rdi, CBUF_ROW_BYTES
    add rsi, CBUF_ROW_BYTES
    dec edx
    jnz .pgu_zc_dr

    mov eax, ebx
    shl eax, 3
    imul rax, [rsp + 10248]
    mov rcx, [r12 + PGU_WGATE]
    add rcx, rax
    mov [rsp + 10264], rcx
    mov rcx, [r12 + PGU_WUP]
    add rcx, rax
    mov [rsp + 10272], rcx

    xor r14d, r14d                      ; blk
    mov r15, [r12 + PGU_X_PACK_IN]
.pgu_blk:
    cmp r14d, [r12 + PGU_NB]
    jge .pgu_swiglu

    ; Gate rows 0..3 & 4..7
    mov rdi, [rsp + 10264]
    mov rsi, [rsp + 10248]
    mov rdx, r15
    mov ecx, [r12 + PGU_B_PAD]
    mov r8, rsp
    lea r9, [rsp + 4096]
    call gemm_4rows_blk

    mov rax, [rsp + 10248]
    mov rdi, [rsp + 10264]
    lea rdi, [rdi + rax * 4]
    mov rsi, rax
    mov rdx, r15
    mov ecx, [r12 + PGU_B_PAD]
    mov r8, rsp
    lea r9, [rsp + 4096 + 4 * CBUF_ROW_BYTES]
    call gemm_4rows_blk

    ; Up rows 0..3 & 4..7
    mov rdi, [rsp + 10272]
    mov rsi, [rsp + 10248]
    mov rdx, r15
    mov ecx, [r12 + PGU_B_PAD]
    mov r8, rsp
    lea r9, [rsp + 7168]
    call gemm_4rows_blk

    mov rax, [rsp + 10248]
    mov rdi, [rsp + 10272]
    lea rdi, [rdi + rax * 4]
    mov rsi, rax
    mov rdx, r15
    mov ecx, [r12 + PGU_B_PAD]
    mov r8, rsp
    lea r9, [rsp + 7168 + 4 * CBUF_ROW_BYTES]
    call gemm_4rows_blk

    add qword [rsp + 10264], 8 * BLOCK_Q8_0_SIZE
    add qword [rsp + 10272], 8 * BLOCK_Q8_0_SIZE
    add r15, [rsp + 10256]
    inc r14d
    jmp .pgu_blk

.pgu_swiglu:
    ; out_blk = r >> 8, kin_base = r & 255
    mov eax, ebx
    shl eax, 3                          ; r
    mov ecx, eax
    shr ecx, 8                          ; out_blk
    and eax, 255                        ; kin_base
    mov r13d, eax                       ; kin_base
    mov rax, rcx
    imul rax, [rsp + 10256]
    add rax, [r12 + PGU_X_PACK_OUT]     ; out_blk_base
    mov r14, rax

    xor r15d, r15d                      ; b0 = 0
.sw_b0:
    mov eax, [r12 + PGU_B_PAD]
    cmp r15d, eax
    jge .pgu_g_next
    sub eax, r15d
    cmp eax, 24
    jle .sw_nr_ok
    mov eax, 24
.sw_nr_ok:
    mov r8d, eax                        ; nr

    ; tile_dst = out_blk_base + (b0*256 + kin_base*nr)*4
    mov rcx, r15
    shl rcx, 8
    mov eax, r13d
    imul eax, r8d
    add rcx, rax
    lea r9, [r14 + rcx * 4]             ; tile_dst

    xor r10d, r10d                      ; dr = 0..7
.sw_dr:
    mov eax, r10d
    imul eax, r8d
    lea rdi, [r9 + rax * 4]             ; row_dst = tile_dst + dr*nr*4
    mov eax, r10d
    imul eax, CBUF_ROW_BYTES
    lea rdx, [rsp + 4096 + rax]         ; &cbuf_g[dr][0]
    lea rsi, [rsp + 7168 + rax]         ; &cbuf_u[dr][0]

    xor ecx, ecx                        ; off = 0..nr step 8
.sw_off:
    lea eax, [r15d + ecx]               ; b_cur = b0 + off
    vmovaps ymm4, [rdx + rax * 4]       ; vg
    vmovaps ymm5, [rsi + rax * 4]       ; vu
    vxorps  ymm0, ymm4, [rel c_neg_zero_ps]
    FAST_EXP8_PS
    vaddps  ymm0, ymm0, [rel c_one_ps]
    vdivps  ymm0, ymm4, ymm0
    vmulps  ymm0, ymm0, ymm5            ; res = silu(vg) * vu

    ; Zero padded lanes if b_cur + 8 > B
    lea r11d, [eax + 8]
    cmp r11d, [r12 + PGU_B]
    jle .sw_store
    mov r11d, [r12 + PGU_B]
    sub r11d, eax                       ; valid count = B - b_cur
    vmovd xmm1, r11d
    vpbroadcastd ymm1, xmm1
    vpcmpgtd ymm1, ymm1, [rel c_iota_0_7]
    vandps ymm0, ymm0, ymm1
.sw_store:
    vmovaps [rdi + rcx * 4], ymm0
    add ecx, 8
    cmp ecx, r8d
    jl .sw_off

    inc r10d
    cmp r10d, 8
    jl .sw_dr

    add r15d, r8d
    jmp .sw_b0

.pgu_g_next:
    inc ebx
    jmp .pgu_g_lp

.pgu_done:
    vzeroupper
    lea rsp, [rbp - 40]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ----------------------------------------------------------------------------
; Worker: prefill_attn_worker(edi=tid, esi=nthreads, rdx=PrefillAttnJob *j)
; Stack: local AttnPartialSlot (4160B) + locals (64B)
; ----------------------------------------------------------------------------
prefill_attn_worker:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    and rsp, -32
    sub rsp, ATTN_SLOT_SIZE + 64

    mov r12, rdx                        ; j
    mov ebx, edi                        ; idx = tid
    mov r13d, esi                       ; nthreads
    mov r14d, [r12 + PATT_B]
    shl r14d, 1                         ; total = B * 2

.pa_lp:
    cmp ebx, r14d
    jge .pa_done

    mov eax, ebx
    shr eax, 1                          ; b = idx >> 1
    mov r15d, ebx
    and r15d, 1                         ; kvh = idx & 1
    mov ecx, [r12 + PATT_P0]
    add ecx, eax                        ; pos = p0 + b
    mov [rsp + ATTN_SLOT_SIZE + 0], ecx ; save pos
    mov [rsp + ATTN_SLOT_SIZE + 4], eax ; save b

    ; q_group = bq + (b * dim + kvh * 1024) * 4
    imul eax, [r12 + PATT_DIM]
    mov edx, r15d
    shl edx, 10
    add eax, edx
    shl rax, 2
    add rax, [r12 + PATT_BQ]
    mov [rsp + ATTN_SLOT_SIZE + 8], rax ; save q_group

    ; rcos/rsin = rope_{cos,sin} + pos * 128 * 4
    mov rdx, rcx
    shl rdx, 9                          ; pos * 512 bytes
    mov r8, [r12 + PATT_ROPE_COS]
    add r8, rdx
    mov r9, [r12 + PATT_ROPE_SIN]
    add r9, rdx
    mov [rsp + ATTN_SLOT_SIZE + 16], r8
    mov [rsp + ATTN_SLOT_SIZE + 24], r9

    ; Apply RoPE to 8 Q heads
    xor ecx, ecx                        ; h = 0..7
.pa_rope:
    mov rdi, [rsp + ATTN_SLOT_SIZE + 8]
    mov rax, rcx
    shl rax, 9
    add rdi, rax
    mov rsi, [rsp + ATTN_SLOT_SIZE + 16]
    mov rdx, [rsp + ATTN_SLOT_SIZE + 24]
    mov [rsp + ATTN_SLOT_SIZE + 32], ecx
    mov ecx, 128
    call apply_rope_head_avx2
    mov ecx, [rsp + ATTN_SLOT_SIZE + 32]
    inc ecx
    cmp ecx, 8
    jl .pa_rope

    ; Causal FlashAttention [0 .. pos+1)
    mov rax, r15
    imul rax, ZAPP_MAX_SEQ * 128 * 2    ; koff bytes
    mov rdi, [rsp + ATTN_SLOT_SIZE + 8] ; q_group
    mov rsi, [r12 + PATT_K_LAYER]
    add rsi, rax
    mov rdx, [r12 + PATT_V_LAYER]
    add rdx, rax
    xor ecx, ecx                        ; t0 = 0
    mov r8d, [rsp + ATTN_SLOT_SIZE + 0]
    inc r8d                             ; t1 = pos + 1
    mov r9, rsp                         ; local AttnPartialSlot
    vmovss xmm0, [r12 + PATT_INV_SQRT]
    call flash_attn_8heads_range

    ; Normalize into bxb + (b * dim + kvh * 1024) * 4
    mov eax, [rsp + ATTN_SLOT_SIZE + 4] ; b
    imul eax, [r12 + PATT_DIM]
    mov edx, r15d
    shl edx, 10
    add eax, edx
    shl rax, 2
    mov rsi, [r12 + PATT_BXB]
    add rsi, rax
    mov rdi, rsp
    call normalize_slot_to_out

    add ebx, r13d
    jmp .pa_lp

.pa_done:
    vzeroupper
    lea rsp, [rbp - 40]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
; ============================================================================
; Part 5B: Dispatch, LM-Head Argmax, Decode Forward & Generate with LCP KV-Cache
; ============================================================================

; ----------------------------------------------------------------------------
; Internal: dispatch_run(rdi=st, rsi=fn, rdx=ctx)
; ----------------------------------------------------------------------------
dispatch_run:
    mov rax, [rdi + ST_DISPATCH]
    test rax, rax
    jz .direct
    mov rdi, rsi
    mov rsi, rdx
    vzeroupper
    jmp rax
.direct:
    xor edi, edi
    mov ecx, 1
    mov r8, rsi
    mov esi, ecx
    jmp r8

; ----------------------------------------------------------------------------
; Internal: pack_x_run(rdi=st, rsi=X, edx=B, ecx=B_pad, r8d=cols)
; ----------------------------------------------------------------------------
pack_x_run:
    sub rsp, 40                         ; PackXJob (32B) + 8B align (entry rsp%16==8 -> rsp%16==0)
    mov [rsp + PKX_X], rsi
    mov rax, [rdi + ST_X_PACK]
    mov [rsp + PKX_X_PACK], rax
    mov [rsp + PKX_B], edx
    mov [rsp + PKX_B_PAD], ecx
    mov [rsp + PKX_COLS], r8d
    lea rsi, [rel pack_x_worker]
    mov rdx, rsp
    call dispatch_run
    add rsp, 40
    ret

; ----------------------------------------------------------------------------
; Internal: int compute_b_pad(edi=B) -> eax
; ----------------------------------------------------------------------------
compute_b_pad:
    mov eax, edi
    xor edx, edx
    mov ecx, 24
    div ecx                             ; eax = full24, edx = rem
    imul eax, 24
    test edx, edx
    jz .done
    cmp edx, 8
    jle .add8
    cmp edx, 16
    jle .add16
    add eax, 24
    ret
.add8:
    add eax, 8
    ret
.add16:
    add eax, 16
.done:
    ret

; ----------------------------------------------------------------------------
; Internal: compute_lmhead_best(rdi=st, rsi=x_final)
; ----------------------------------------------------------------------------
compute_lmhead_best:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    and rsp, -64
    sub rsp, DLM_SIZE                   ; 2112B (multiple of 64)

    mov r12, rdi                        ; st
    mov rbx, [r12 + ST_HDR]             ; h

    ; rmsnorm(st->xb, x_final, out_norm, dim, eps)
    mov r8, [r12 + ST_TDESCS]
    mov rdx, [r12 + ST_MODEL_BASE]
    add rdx, [r8 + 1 * 16 + TD_OFFSET]  ; out_norm (tensor 1)
    mov rdi, [r12 + ST_XB]
    ; rsi = x_final already
    mov ecx, [rbx + HDR_DIM]
    vmovss xmm0, [rbx + HDR_RMS_EPS]
    call rmsnorm

    ; quantize_row_q8_0(st->xb, st->q8_0_buf, dim)
    mov rdi, [r12 + ST_XB]
    mov rsi, [r12 + ST_Q8_0_BUF]
    mov edx, [rbx + HDR_DIM]
    call quantize_row_q8_0

    ; Build DecodeLmHeadJob at [rsp]
    mov r8, [r12 + ST_TDESCS]
    mov rax, [r12 + ST_MODEL_BASE]
    add rax, [r8 + 2 * 16 + TD_OFFSET]  ; lm_head (tensor 2)
    mov [rsp + DLM_W], rax
    mov rax, [r12 + ST_Q8_0_BUF]
    mov [rsp + DLM_QX0], rax
    mov eax, [rbx + HDR_VOCAB_SIZE]
    mov [rsp + DLM_VOCAB], eax
    mov eax, [rbx + HDR_DIM]
    shr eax, 5                          ; nb32
    mov [rsp + DLM_NB32], eax

    ; Init slots[0..31] to (-1e30f, 0)
    mov eax, [rel c_f32_neg1e30]
    xor ecx, ecx
.init_sl:
    mov rdx, rcx
    shl rdx, 6
    mov [rsp + DLM_SLOTS + rdx + 0], eax
    mov dword [rsp + DLM_SLOTS + rdx + 4], 0
    inc ecx
    cmp ecx, MAX_THREADS
    jl .init_sl

    mov rdi, r12
    lea rsi, [rel decode_lmhead_worker]
    mov rdx, rsp
    call dispatch_run

    ; Argmax across MAX_THREADS slots
    vmovss xmm0, [rel c_f32_neg1e30]    ; best_v
    xor edx, edx                        ; best_id
    xor ecx, ecx
.red_sl:
    mov rax, rcx
    shl rax, 6
    vmovss xmm1, [rsp + DLM_SLOTS + rax + 0]
    vcomiss xmm1, xmm0
    jbe .red_next
    vmovss xmm0, xmm1
    mov edx, [rsp + DLM_SLOTS + rax + 4]
.red_next:
    inc ecx
    cmp ecx, MAX_THREADS
    jl .red_sl

    mov [r12 + ST_BEST_TOKEN], edx

    lea rsp, [rbp - 16]
    pop r12
    pop rbx
    pop rbp
    ret

; ----------------------------------------------------------------------------
; Internal: transformer_forward(rdi=st, esi=token, edx=pos, ecx=compute_logits)
; Single-token decode forward pass (Q8_0 integer GEMV + Split-K FlashAttention).
; ----------------------------------------------------------------------------
transformer_forward:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 168                        ; job union (80B) + locals (88B); 6 pushes+168 -> rsp%16==0!
    ; Stack locals:
    ;   [rsp +   0 .. 79] = job struct scratch
    ;   [rsp +  80] = pos (i32)
    ;   [rsp +  84] = compute_logits (i32)
    ;   [rsp +  88] = inv_sqrt_hd (f32)
    ;   [rsp +  92] = kv_dim (i32)
    ;   [rsp +  96] = rcos (ptr)
    ;   [rsp + 104] = rsin (ptr)
    ;   [rsp + 112] = layer l (i32)
    ;   [rsp + 116] = use_nta (i32)
    ;   [rsp + 120] = tdescs + base_t*16 (ptr)
    ;   [rsp + 128] = dim (i32)
    ;   [rsp + 132] = ffn_dim (i32)
    ;   [rsp + 136] = hd (i32)
    ;   [rsp + 140] = n_heads (i32)
    ;   [rsp + 144] = n_kv (i32)

    mov r12, rdi                        ; st
    mov r13, [r12 + ST_HDR]             ; h
    mov [rsp + 80], edx                 ; pos
    mov [rsp + 84], ecx                 ; compute_logits

    mov eax, [r13 + HDR_DIM]
    mov [rsp + 128], eax
    mov eax, [r13 + HDR_FFN_DIM]
    mov [rsp + 132], eax
    mov eax, [r13 + HDR_HEAD_DIM]
    mov [rsp + 136], eax
    mov ecx, [r13 + HDR_N_HEADS]
    mov [rsp + 140], ecx
    mov r8d, [r13 + HDR_N_KV_HEADS]
    mov [rsp + 144], r8d
    imul r8d, eax
    mov [rsp + 92], r8d                 ; kv_dim

    ; inv_sqrt_hd = 1.0f / sqrt((float)hd)
    vcvtsi2ss xmm0, xmm0, eax
    vsqrtss xmm0, xmm0, xmm0
    vmovss xmm1, [rel c_f32_one]
    vdivss xmm0, xmm1, xmm0
    vmovss [rsp + 88], xmm0

    ; rcos, rsin for pos
    movsxd rcx, edx                     ; pos
    imul rcx, rax                       ; pos * hd
    shl rcx, 2
    mov rax, [r12 + ST_ROPE_COS]
    add rax, rcx
    mov [rsp + 96], rax
    mov rax, [r12 + ST_ROPE_SIN]
    add rax, rcx
    mov [rsp + 104], rax

    ; dequant_emb_row(st, token, st->x, dim)
    mov rdi, r12
    ; esi = token already
    mov rdx, [r12 + ST_X]
    mov ecx, [rsp + 128]
    call dequant_emb_row

    mov dword [rsp + 112], 0            ; l = 0
.layer_lp:
    mov ebx, [rsp + 112]
    cmp ebx, [r13 + HDR_N_LAYERS]
    jge .layers_done

    ; use_nta = (l >= L3_RES_LAYERS) ? 1 : 0
    xor eax, eax
    cmp ebx, L3_RES_LAYERS
    setge al
    mov [rsp + 116], eax

    ; base_t = 3 + l * 9 -> ptr = tdescs + base_t * 16
    imul eax, ebx, 9
    add eax, 3
    shl rax, 4
    add rax, [r12 + ST_TDESCS]
    mov [rsp + 120], rax
    mov r14, rax                        ; td_base
    mov r15, [r12 + ST_MODEL_BASE]      ; model_base

    ; 1. Attn RMSNorm + Q8_0 act quant
    mov rdi, [r12 + ST_XB]
    mov rsi, [r12 + ST_X]
    mov rdx, r15
    add rdx, [r14 + 0 * 16 + TD_OFFSET]
    mov ecx, [rsp + 128]
    vmovss xmm0, [r13 + HDR_RMS_EPS]
    call rmsnorm

    mov rdi, [r12 + ST_XB]
    mov rsi, [r12 + ST_Q8_0_BUF]
    mov edx, [rsp + 128]
    call quantize_row_q8_0

    ; 2. Fused QKV GEMV
    mov rax, r15
    add rax, [r14 + 1 * 16 + TD_OFFSET]
    mov [rsp + DQKV_WQ], rax
    mov rax, r15
    add rax, [r14 + 2 * 16 + TD_OFFSET]
    mov [rsp + DQKV_WK], rax
    mov rax, r15
    add rax, [r14 + 3 * 16 + TD_OFFSET]
    mov [rsp + DQKV_WV], rax
    mov rax, [r12 + ST_Q8_0_BUF]
    mov [rsp + DQKV_QX0], rax
    mov rax, [r12 + ST_Q]
    mov [rsp + DQKV_Q_OUT], rax
    mov rax, [r12 + ST_K]
    mov [rsp + DQKV_K_OUT], rax
    mov rax, [r12 + ST_V]
    mov [rsp + DQKV_V_OUT], rax
    mov eax, [rsp + 128]
    mov [rsp + DQKV_DIM], eax
    shr eax, 5
    mov [rsp + DQKV_NB32], eax
    mov eax, [rsp + 92]
    mov [rsp + DQKV_KV_DIM], eax
    mov eax, [rsp + 116]
    mov [rsp + DQKV_NTA], eax

    mov rdi, r12
    lea rsi, [rel decode_qkv_worker]
    mov rdx, rsp
    call dispatch_run

    ; 3. RoPE on Q heads
    xor ebx, ebx
.rq_lp:
    cmp ebx, [rsp + 140]
    jge .rk_init
    mov eax, ebx
    imul eax, [rsp + 136]
    shl rax, 2
    mov rdi, [r12 + ST_Q]
    add rdi, rax
    mov rsi, [rsp + 96]
    mov rdx, [rsp + 104]
    mov ecx, [rsp + 136]
    call apply_rope_head_avx2
    inc ebx
    jmp .rq_lp

    ; 4. RoPE on K heads + FP16 KV Cache Store
.rk_init:
    xor ebx, ebx                        ; kvh = 0
.rk_lp:
    cmp ebx, [rsp + 144]
    jge .do_attn
    mov eax, ebx
    imul eax, [rsp + 136]
    shl rax, 2
    mov rdi, [r12 + ST_K]
    add rdi, rax
    mov rsi, [rsp + 96]
    mov rdx, [rsp + 104]
    mov ecx, [rsp + 136]
    call apply_rope_head_avx2

    ; off_elems = ((l * n_kv + kvh) * ZAPP_MAX_SEQ + pos) * hd
    mov eax, [rsp + 112]
    imul eax, [rsp + 144]
    add eax, ebx
    imul rax, ZAPP_MAX_SEQ
    movsxd rcx, dword [rsp + 80]
    add rax, rcx
    mov edx, [rsp + 136]
    imul rax, rdx
    shl rax, 1                          ; * sizeof(uint16_t)
    mov [rsp + 152], rax                ; save kv byte offset

    mov rdi, [r12 + ST_K_CACHE]
    add rdi, rax
    mov eax, ebx
    imul eax, [rsp + 136]
    shl rax, 2
    mov rsi, [r12 + ST_K]
    add rsi, rax
    mov edx, [rsp + 136]
    call store_f32_as_f16

    mov rdi, [r12 + ST_V_CACHE]
    add rdi, [rsp + 152]
    mov eax, ebx
    imul eax, [rsp + 136]
    shl rax, 2
    mov rsi, [r12 + ST_V]
    add rsi, rax
    mov edx, [rsp + 136]
    call store_f32_as_f16

    inc ebx
    jmp .rk_lp

    ; 5. Split-K FlashAttention
.do_attn:
    mov rdi, r12
    mov esi, [rsp + 112]
    mov edx, [rsp + 80]
    vmovss xmm0, [rsp + 88]
    call decode_attn_run

    ; 6. Wo GEMV + residual add into st->x
    mov rdi, [r12 + ST_XB]
    mov rsi, [r12 + ST_Q8_0_BUF]
    mov edx, [rsp + 128]
    call quantize_row_q8_0

    mov rax, r15
    add rax, [r14 + 4 * 16 + TD_OFFSET]
    mov [rsp + DMV_W], rax
    mov rax, [r12 + ST_Q8_0_BUF]
    mov [rsp + DMV_QX0], rax
    mov rax, [r12 + ST_X]
    mov [rsp + DMV_OUT], rax
    mov eax, [rsp + 128]
    mov [rsp + DMV_ROWS], eax
    shr eax, 5
    mov [rsp + DMV_NB32], eax
    mov dword [rsp + DMV_ADD_RES], 1
    mov eax, [rsp + 116]
    mov [rsp + DMV_NTA], eax

    mov rdi, r12
    lea rsi, [rel decode_matvec_worker]
    mov rdx, rsp
    call dispatch_run

    ; 7. FFN RMSNorm + Q8_0 act quant
    mov rdi, [r12 + ST_XB]
    mov rsi, [r12 + ST_X]
    mov rdx, r15
    add rdx, [r14 + 5 * 16 + TD_OFFSET]
    mov ecx, [rsp + 128]
    vmovss xmm0, [r13 + HDR_RMS_EPS]
    call rmsnorm

    mov rdi, [r12 + ST_XB]
    mov rsi, [r12 + ST_Q8_0_BUF]
    mov edx, [rsp + 128]
    call quantize_row_q8_0

    ; 8. Fused Gate + Up + SwiGLU
    mov rax, r15
    add rax, [r14 + 6 * 16 + TD_OFFSET]
    mov [rsp + DGU_WGATE], rax
    mov rax, r15
    add rax, [r14 + 7 * 16 + TD_OFFSET]
    mov [rsp + DGU_WUP], rax
    mov rax, [r12 + ST_Q8_0_BUF]
    mov [rsp + DGU_QX0], rax
    mov rax, [r12 + ST_HB]
    mov [rsp + DGU_HB], rax
    mov eax, [rsp + 132]
    mov [rsp + DGU_FFN_DIM], eax
    mov eax, [rsp + 128]
    shr eax, 5
    mov [rsp + DGU_NB32], eax
    mov eax, [rsp + 116]
    mov [rsp + DGU_NTA], eax

    mov rdi, r12
    lea rsi, [rel decode_gate_up_worker]
    mov rdx, rsp
    call dispatch_run

    ; 9. W_down GEMV + residual add into st->x
    mov rdi, [r12 + ST_HB]
    mov rsi, [r12 + ST_Q8_0_BUF]
    mov edx, [rsp + 132]
    call quantize_row_q8_0

    mov rax, r15
    add rax, [r14 + 8 * 16 + TD_OFFSET]
    mov [rsp + DMV_W], rax
    mov rax, [r12 + ST_Q8_0_BUF]
    mov [rsp + DMV_QX0], rax
    mov rax, [r12 + ST_X]
    mov [rsp + DMV_OUT], rax
    mov eax, [rsp + 128]
    mov [rsp + DMV_ROWS], eax
    mov eax, [rsp + 132]
    shr eax, 5
    mov [rsp + DMV_NB32], eax
    mov dword [rsp + DMV_ADD_RES], 1
    mov eax, [rsp + 116]
    mov [rsp + DMV_NTA], eax

    mov rdi, r12
    lea rsi, [rel decode_matvec_worker]
    mov rdx, rsp
    call dispatch_run

    inc dword [rsp + 112]
    jmp .layer_lp

.layers_done:
    cmp dword [rsp + 84], 0
    je .tf_ret
    mov rdi, r12
    mov rsi, [r12 + ST_X]
    call compute_lmhead_best

.tf_ret:
    add rsp, 168
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ----------------------------------------------------------------------------
; Public: int zapp_llm_generate_raw(
;   rdi=st, rsi=raw_prompt, rdx=out_text, ecx=max_out_bytes, r8d=max_new_tokens,
;   r9d=stop_on_fence, [rbp+16]=prompt_toks_out, [rbp+24]=gen_toks_out,
;   [rbp+32]=cb, [rbp+40]=prefill_cb, [rbp+48]=cb_ctx)
;
; Includes Honest Prefix KV-Cache (LCP) reuse with exact ESC abort clamping!
; ----------------------------------------------------------------------------
zapp_llm_generate_raw:
    push rbp
    mov rbp, rsp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 264                        ; job (80B) + piece[64] + locals (120B); rsp%16==0!
    ; Stack layout:
    ;   [rsp +   0 ..  79] = job struct scratch
    ;   [rsp +  80 .. 143] = char piece[64]
    ;   [rsp + 144] = out_text (ptr)
    ;   [rsp + 152] = max_out_bytes (i32)
    ;   [rsp + 156] = max_new_tokens (i32)
    ;   [rsp + 160] = stop_on_fence (i32)
    ;   [rsp + 164] = n_prompt (i32)
    ;   [rsp + 168] = p0 (i32)
    ;   [rsp + 172] = B (i32)
    ;   [rsp + 176] = B_pad (i32)
    ;   [rsp + 180] = layer l (i32)
    ;   [rsp + 184] = dim (i32)
    ;   [rsp + 188] = ffn_dim (i32)
    ;   [rsp + 192] = hd (i32)
    ;   [rsp + 196] = n_kv (i32)
    ;   [rsp + 200] = kv_dim (i32)
    ;   [rsp + 204] = nb_dim (i32)
    ;   [rsp + 208] = nb_ffn (i32)
    ;   [rsp + 212] = inv_sqrt_hd (f32)
    ;   [rsp + 216] = out_pos (i32)
    ;   [rsp + 220] = gen_cnt (i32)
    ;   [rsp + 224] = cur_pos (i32)
    ;   [rsp + 228] = step (i32)
    ;   [rsp + 232] = layer_off_bytes (u64)
    ;   [rsp + 240] = td_base (ptr)
    ;   [rsp + 248] = best_id (u32)

    mov r12, rdi                        ; st
    mov [rsp + 144], rdx                ; out_text
    mov [rsp + 152], ecx                ; max_out_bytes
    mov [rsp + 156], r8d                ; max_new_tokens
    movzx eax, r9b
    mov [rsp + 160], eax                ; stop_on_fence

    cmp byte [r12 + ST_READY], 0
    je .ret_err

    ; 1. Tokenize prompt into g_prompt_ids_buf
    mov rdi, r12
    ; rsi = raw_prompt already
    lea rdx, [rel g_prompt_ids_buf]
    mov ecx, ZAPP_MAX_SEQ - 64
    call zapp_llm_tokenize_raw
    test eax, eax
    jle .ret_err
    mov [rsp + 164], eax                ; n_prompt

    ; Clamp max_new_tokens to ZAPP_MAX_SEQ - n_prompt
    mov ecx, [rsp + 156]
    lea edx, [eax + ecx]
    cmp edx, ZAPP_MAX_SEQ
    jle .max_tok_ok
    mov ecx, ZAPP_MAX_SEQ
    sub ecx, eax
    cmp ecx, 32
    jl .ret_err
    mov [rsp + 156], ecx
.max_tok_ok:

    ; Store *prompt_toks_out if non-NULL
    mov rdx, [rbp + 16]
    test rdx, rdx
    jz .no_ptok_out
    mov [rdx], eax
.no_ptok_out:

    ; 2. Prefix KV-Cache (LCP): compare g_prompt_ids_buf vs g_cached_tokens
    mov ecx, [rel g_cached_len]
    cmp ecx, eax
    jle .lcp_lim_ok
    mov ecx, eax                        ; limit = min(n_prompt, cached_len)
.lcp_lim_ok:
    xor ebx, ebx                        ; lcp = 0
    lea r8, [rel g_prompt_ids_buf]
    lea r9, [rel g_cached_tokens]
.lcp_lp:
    cmp ebx, ecx
    jge .lcp_done
    mov edx, [r8 + rbx * 4]
    cmp edx, [r9 + rbx * 4]
    jne .lcp_done
    inc ebx
    jmp .lcp_lp
.lcp_done:
    ; start_pos = min(lcp, n_prompt - 1) so we always compute at least 1 token
    lea edx, [eax - 1]
    cmp ebx, edx
    jle .sp_ok
    mov ebx, edx
.sp_ok:
    mov [rel g_last_kv_hits], ebx       ; exportable KV hit count
    mov [rsp + 168], ebx                ; p0 = start_pos

    ; Notify prefill_cb(start_pos, n_prompt, cb_ctx)
    mov r10, [rbp + 40]                 ; prefill_cb
    test r10, r10
    jz .no_init_pcb
    mov edi, ebx
    mov esi, eax
    mov rdx, [rbp + 48]                 ; cb_ctx
    vzeroupper
    call r10
    test eax, eax
    jz .no_init_pcb
    mov eax, [rsp + 168]
    mov [rel g_cached_len], eax         ; clean clamp on abort
    jmp .ret_abort
.no_init_pcb:

    ; Overwriting KV at >= start_pos invalidates any stale tail beyond start_pos
    mov eax, [rsp + 168]
    mov [rel g_cached_len], eax

    ; Cache model dimensions from st->hdr
    mov r13, [r12 + ST_HDR]
    mov eax, [r13 + HDR_DIM]
    mov [rsp + 184], eax
    shr eax, 8
    mov [rsp + 204], eax                ; nb_dim
    mov eax, [r13 + HDR_FFN_DIM]
    mov [rsp + 188], eax
    shr eax, 8
    mov [rsp + 208], eax                ; nb_ffn
    mov eax, [r13 + HDR_HEAD_DIM]
    mov [rsp + 192], eax
    mov ecx, [r13 + HDR_N_KV_HEADS]
    mov [rsp + 196], ecx
    imul ecx, eax
    mov [rsp + 200], ecx                ; kv_dim

    vcvtsi2ss xmm0, xmm0, eax
    vsqrtss xmm0, xmm0, xmm0
    vmovss xmm1, [rel c_f32_one]
    vdivss xmm0, xmm1, xmm0
    vmovss [rsp + 212], xmm0            ; inv_sqrt_hd

    ; 3. Batched Prefill Loop: p0 = start_pos .. n_prompt step PREFILL_B
    ;    Always runs batched FP32 GEMM (even for B=1 -> B_pad=8) so warm
    ;    KV-cache hits are 100% BIT-EXACT with cold prefill!
.pf_batch_lp:
    mov eax, [rsp + 168]                ; p0
    cmp eax, [rsp + 164]                ; n_prompt
    jge .decode_init

    mov ecx, [rsp + 164]
    sub ecx, eax                        ; n_prompt - p0
    cmp ecx, PREFILL_B
    jle .b_ok
    mov ecx, PREFILL_B
.b_ok:
    mov [rsp + 172], ecx                ; B
    mov edi, ecx
    call compute_b_pad
    mov [rsp + 176], eax                ; B_pad

    ; Dequantize B token embeddings into st->bx
    xor ebx, ebx                        ; b = 0
.pf_emb_lp:
    cmp ebx, [rsp + 172]
    jge .pf_layers_init
    mov eax, [rsp + 168]
    add eax, ebx
    lea r8, [rel g_prompt_ids_buf]
    mov esi, [r8 + rax * 4]             ; token
    mov eax, ebx
    imul eax, [rsp + 184]
    shl rax, 2
    mov rdx, [r12 + ST_BX]
    add rdx, rax
    mov rdi, r12
    mov ecx, [rsp + 184]
    call dequant_emb_row
    inc ebx
    jmp .pf_emb_lp

.pf_layers_init:
    mov dword [rsp + 180], 0            ; l = 0
.pf_layer_lp:
    mov ebx, [rsp + 180]
    cmp ebx, [r13 + HDR_N_LAYERS]
    jge .pf_layers_done

    imul eax, ebx, 9
    add eax, 3
    shl rax, 4
    add rax, [r12 + ST_TDESCS]
    mov [rsp + 240], rax                ; td_base
    mov r14, rax
    mov r15, [r12 + ST_MODEL_BASE]

    ; (1) Parallel Attn RMSNorm + AVX2 8x8 Pack
    mov rax, [r12 + ST_BX]
    mov [rsp + BRMS_IN], rax
    mov rax, r15
    add rax, [r14 + 0 * 16 + TD_OFFSET]
    mov [rsp + BRMS_W], rax
    mov rax, [r12 + ST_BXB]
    mov [rsp + BRMS_OUT], rax
    mov eax, [rsp + 172]
    mov [rsp + BRMS_B], eax
    mov eax, [rsp + 184]
    mov [rsp + BRMS_DIM], eax
    mov eax, [r13 + HDR_RMS_EPS]
    mov [rsp + BRMS_EPS], eax
    mov rdi, r12
    lea rsi, [rel batch_rmsnorm_worker]
    mov rdx, rsp
    call dispatch_run

    mov rdi, r12
    mov rsi, [r12 + ST_BXB]
    mov edx, [rsp + 172]
    mov ecx, [rsp + 176]
    mov r8d, [rsp + 184]
    call pack_x_run

    ; (2) Fused Q+K+V Prefill GEMM
    mov rax, r15
    add rax, [r14 + 1 * 16 + TD_OFFSET]
    mov [rsp + PQKV_WQ], rax
    mov rax, r15
    add rax, [r14 + 2 * 16 + TD_OFFSET]
    mov [rsp + PQKV_WK], rax
    mov rax, r15
    add rax, [r14 + 3 * 16 + TD_OFFSET]
    mov [rsp + PQKV_WV], rax
    mov rax, [r12 + ST_X_PACK]
    mov [rsp + PQKV_X_PACK], rax
    mov rax, [r12 + ST_BQ]
    mov [rsp + PQKV_BQ], rax
    mov rax, [r12 + ST_BK]
    mov [rsp + PQKV_BK], rax
    mov rax, [r12 + ST_BV]
    mov [rsp + PQKV_BV], rax
    mov eax, [rsp + 172]
    mov [rsp + PQKV_B], eax
    mov eax, [rsp + 176]
    mov [rsp + PQKV_B_PAD], eax
    mov eax, [rsp + 184]
    mov [rsp + PQKV_DIM], eax
    mov eax, [rsp + 200]
    mov [rsp + PQKV_KV_DIM], eax
    mov eax, [rsp + 204]
    mov [rsp + PQKV_NB], eax
    mov rdi, r12
    lea rsi, [rel prefill_qkv_worker]
    mov rdx, rsp
    call dispatch_run

    ; (3) RoPE on K + FP16 KV Cache Store for b = 0..B-1
    mov eax, [rsp + 180]                ; l
    imul eax, [rsp + 200]               ; l * kv_dim
    imul rax, ZAPP_MAX_SEQ
    shl rax, 1                          ; layer_off_bytes
    mov [rsp + 232], rax

    xor ebx, ebx                        ; b = 0
.pf_kv_b:
    cmp ebx, [rsp + 172]
    jge .pf_attn
    mov ecx, [rsp + 168]
    add ecx, ebx                        ; pos = p0 + b
    mov [rsp + 228], ecx                ; temp save pos

    xor r14d, r14d                      ; kvh = 0
.pf_kv_h:
    cmp r14d, [rsp + 196]
    jge .pf_kv_b_next

    ; Apply RoPE to bk[b * kv_dim + kvh * hd]
    mov eax, ebx
    imul eax, [rsp + 200]
    mov edx, r14d
    imul edx, [rsp + 192]
    add eax, edx
    shl rax, 2
    mov rdi, [r12 + ST_BK]
    add rdi, rax
    mov [rsp + 248], rax                ; temp save bk/bv byte offset (low 32 OK, <= 96*256*4=98KB)

    mov eax, [rsp + 228]                ; pos
    imul eax, [rsp + 192]
    shl rax, 2
    mov rsi, [r12 + ST_ROPE_COS]
    add rsi, rax
    mov rdx, [r12 + ST_ROPE_SIN]
    add rdx, rax
    mov ecx, [rsp + 192]
    call apply_rope_head_avx2

    ; off_bytes = layer_off_bytes + (kvh * ZAPP_MAX_SEQ + pos) * hd * 2
    mov rax, r14
    imul rax, ZAPP_MAX_SEQ
    mov ecx, [rsp + 228]
    add rax, rcx
    mov edx, [rsp + 192]
    imul rax, rdx
    shl rax, 1
    add rax, [rsp + 232]
    mov r15, rax                        ; cache byte offset

    mov rdi, [r12 + ST_K_CACHE]
    add rdi, r15
    mov eax, [rsp + 248]
    mov rsi, [r12 + ST_BK]
    add rsi, rax
    mov edx, [rsp + 192]
    call store_f32_as_f16

    mov rdi, [r12 + ST_V_CACHE]
    add rdi, r15
    mov eax, [rsp + 248]
    mov rsi, [r12 + ST_BV]
    add rsi, rax
    mov edx, [rsp + 192]
    call store_f32_as_f16

    inc r14d
    jmp .pf_kv_h
.pf_kv_b_next:
    inc ebx
    jmp .pf_kv_b

    ; (4) Parallel Causal FlashAttention
.pf_attn:
    mov r14, [rsp + 240]                ; restore td_base
    mov r15, [r12 + ST_MODEL_BASE]      ; restore model_base

    mov rax, [r12 + ST_BQ]
    mov [rsp + PATT_BQ], rax
    mov rax, [r12 + ST_BXB]
    mov [rsp + PATT_BXB], rax
    mov rax, [r12 + ST_ROPE_COS]
    mov [rsp + PATT_ROPE_COS], rax
    mov rax, [r12 + ST_ROPE_SIN]
    mov [rsp + PATT_ROPE_SIN], rax
    mov rax, [r12 + ST_K_CACHE]
    add rax, [rsp + 232]
    mov [rsp + PATT_K_LAYER], rax
    mov rax, [r12 + ST_V_CACHE]
    add rax, [rsp + 232]
    mov [rsp + PATT_V_LAYER], rax
    mov eax, [rsp + 168]
    mov [rsp + PATT_P0], eax
    mov eax, [rsp + 172]
    mov [rsp + PATT_B], eax
    mov eax, [rsp + 184]
    mov [rsp + PATT_DIM], eax
    mov eax, [rsp + 212]
    mov [rsp + PATT_INV_SQRT], eax
    mov rdi, r12
    lea rsi, [rel prefill_attn_worker]
    mov rdx, rsp
    call dispatch_run

    ; (5) Pack + Wo GEMM + Residual
    mov rdi, r12
    mov rsi, [r12 + ST_BXB]
    mov edx, [rsp + 172]
    mov ecx, [rsp + 176]
    mov r8d, [rsp + 184]
    call pack_x_run

    mov rax, r15
    add rax, [r14 + 4 * 16 + TD_OFFSET]
    mov [rsp + PMM_W], rax
    mov rax, [r12 + ST_X_PACK]
    mov [rsp + PMM_X_PACK], rax
    mov rax, [r12 + ST_BX]
    mov [rsp + PMM_OUT], rax
    mov eax, [rsp + 172]
    mov [rsp + PMM_B], eax
    mov eax, [rsp + 176]
    mov [rsp + PMM_B_PAD], eax
    mov eax, [rsp + 184]
    mov [rsp + PMM_ROWS], eax
    mov eax, [rsp + 204]
    mov [rsp + PMM_NB], eax
    mov dword [rsp + PMM_ADD_RES], 1
    mov rdi, r12
    lea rsi, [rel prefill_matmul_worker]
    mov rdx, rsp
    call dispatch_run

    ; (6) Parallel FFN RMSNorm + Pack
    mov rax, [r12 + ST_BX]
    mov [rsp + BRMS_IN], rax
    mov rax, r15
    add rax, [r14 + 5 * 16 + TD_OFFSET]
    mov [rsp + BRMS_W], rax
    mov rax, [r12 + ST_BXB]
    mov [rsp + BRMS_OUT], rax
    mov eax, [rsp + 172]
    mov [rsp + BRMS_B], eax
    mov eax, [rsp + 184]
    mov [rsp + BRMS_DIM], eax
    mov eax, [r13 + HDR_RMS_EPS]
    mov [rsp + BRMS_EPS], eax
    mov rdi, r12
    lea rsi, [rel batch_rmsnorm_worker]
    mov rdx, rsp
    call dispatch_run

    mov rdi, r12
    mov rsi, [r12 + ST_BXB]
    mov edx, [rsp + 172]
    mov ecx, [rsp + 176]
    mov r8d, [rsp + 184]
    call pack_x_run

    ; (7) Fused Gate + Up + SwiGLU -> directly into st->bhb
    mov rax, r15
    add rax, [r14 + 6 * 16 + TD_OFFSET]
    mov [rsp + PGU_WGATE], rax
    mov rax, r15
    add rax, [r14 + 7 * 16 + TD_OFFSET]
    mov [rsp + PGU_WUP], rax
    mov rax, [r12 + ST_X_PACK]
    mov [rsp + PGU_X_PACK_IN], rax
    mov rax, [r12 + ST_BHB]
    mov [rsp + PGU_X_PACK_OUT], rax
    mov eax, [rsp + 172]
    mov [rsp + PGU_B], eax
    mov eax, [rsp + 176]
    mov [rsp + PGU_B_PAD], eax
    mov eax, [rsp + 188]
    mov [rsp + PGU_FFN_DIM], eax
    mov eax, [rsp + 204]
    mov [rsp + PGU_NB], eax
    mov rdi, r12
    lea rsi, [rel prefill_gate_up_pack_worker]
    mov rdx, rsp
    call dispatch_run

    ; (8) W_down GEMM reading st->bhb + Residual into st->bx
    mov rax, r15
    add rax, [r14 + 8 * 16 + TD_OFFSET]
    mov [rsp + PMM_W], rax
    mov rax, [r12 + ST_BHB]
    mov [rsp + PMM_X_PACK], rax
    mov rax, [r12 + ST_BX]
    mov [rsp + PMM_OUT], rax
    mov eax, [rsp + 172]
    mov [rsp + PMM_B], eax
    mov eax, [rsp + 176]
    mov [rsp + PMM_B_PAD], eax
    mov eax, [rsp + 184]
    mov [rsp + PMM_ROWS], eax
    mov eax, [rsp + 208]
    mov [rsp + PMM_NB], eax
    mov dword [rsp + PMM_ADD_RES], 1
    mov rdi, r12
    lea rsi, [rel prefill_matmul_worker]
    mov rdx, rsp
    call dispatch_run

    inc dword [rsp + 180]
    jmp .pf_layer_lp

.pf_layers_done:
    ; Commit completed prompt tokens [p0 .. p0 + B - 1] into Prefix KV-Cache!
    mov eax, [rsp + 168]                ; p0
    mov ecx, [rsp + 172]                ; B
    lea rdi, [rel g_cached_tokens]
    lea rdi, [rdi + rax * 4]
    lea rsi, [rel g_prompt_ids_buf]
    lea rsi, [rsi + rax * 4]
    mov edx, ecx
    shl rdx, 2
    call llm_memcpy

    mov eax, [rsp + 168]
    add eax, [rsp + 172]                ; done_toks = p0 + B
    mov [rel g_cached_len], eax

    ; Notify prefill_cb(p0 + B, n_prompt, cb_ctx)
    mov r10, [rbp + 40]
    test r10, r10
    jz .pf_chk_last
    mov edi, eax
    mov esi, [rsp + 164]
    mov rdx, [rbp + 48]
    vzeroupper
    call r10
    test eax, eax
    jnz .ret_abort

.pf_chk_last:
    mov eax, [rsp + 168]
    add eax, [rsp + 172]
    cmp eax, [rsp + 164]
    jne .pf_next_batch

    ; Compute argmax lm_head for last prompt token bx[B - 1]
    mov eax, [rsp + 172]
    dec eax
    imul eax, [rsp + 184]
    shl rax, 2
    mov rsi, [r12 + ST_BX]
    add rsi, rax
    mov rdi, r12
    call compute_lmhead_best

.pf_next_batch:
    add dword [rsp + 168], PREFILL_B
    jmp .pf_batch_lp

    ; 4. Autoregressive Decode Loop
.decode_init:
    mov dword [rsp + 216], 0            ; out_pos = 0
    mov dword [rsp + 220], 0            ; gen_cnt = 0
    mov eax, [rsp + 164]
    mov [rsp + 224], eax                ; cur_pos = n_prompt
    mov dword [rsp + 228], 0            ; step = 0

.dec_lp:
    mov eax, [rsp + 228]                ; step
    cmp eax, [rsp + 156]                ; max_new_tokens
    jge .dec_done
    mov ecx, [rsp + 224]                ; cur_pos
    cmp ecx, ZAPP_MAX_SEQ
    jge .dec_done

    mov ebx, [r12 + ST_BEST_TOKEN]
    mov [rsp + 248], ebx                ; best_id
    cmp ebx, [r13 + HDR_EOS_ID]
    je .dec_done
    cmp ebx, [r13 + HDR_IM_END_ID]
    je .dec_done

    ; Decode piece into [rsp + 80] (64 bytes)
    mov rdi, r12
    mov esi, ebx
    lea rdx, [rsp + 80]
    mov ecx, 64
    call zapp_llm_decode_piece
    mov r14d, eax                       ; plen

    test r14d, r14d
    jle .after_copy
    mov eax, [rsp + 216]                ; out_pos
    add eax, r14d
    cmp eax, [rsp + 152]                ; max_out_bytes
    jge .after_copy
    mov rdi, [rsp + 144]                ; out_text
    mov ecx, [rsp + 216]
    add rdi, rcx
    lea rsi, [rsp + 80]
    mov rdx, r14
    call llm_memcpy
    add [rsp + 216], r14d
    mov rdi, [rsp + 144]
    mov ecx, [rsp + 216]
    mov byte [rdi + rcx], 0
.after_copy:
    inc dword [rsp + 220]               ; gen_cnt++

    ; Streaming callback cb(piece, plen, step, cb_ctx)
    mov r10, [rbp + 32]
    test r10, r10
    jz .after_cb
    lea rdi, [rsp + 80]
    mov esi, r14d
    mov edx, [rsp + 228]
    mov rcx, [rbp + 48]
    vzeroupper
    call r10
    test eax, eax
    jz .after_cb
    ; ESC abort: write *gen_toks_out and return -2 (g_cached_len is cleanly cur_pos!)
    mov rdx, [rbp + 24]
    test rdx, rdx
    jz .ret_abort
    mov eax, [rsp + 220]
    mov [rdx], eax
    jmp .ret_abort

.after_cb:
    cmp dword [rsp + 160], 0            ; stop_on_fence
    je .do_fwd
    mov rdi, [rsp + 144]
    mov esi, [rsp + 216]
    call has_closing_fence
    test eax, eax
    jnz .dec_done

.do_fwd:
    mov rdi, r12
    mov esi, [rsp + 248]                ; best_id
    mov edx, [rsp + 224]                ; cur_pos
    mov ecx, 1                          ; compute_logits = true
    call transformer_forward

    ; Record forwarded token into Prefix KV-Cache!
    mov eax, [rsp + 224]                ; cur_pos
    mov ecx, [rsp + 248]                ; best_id
    lea r8, [rel g_cached_tokens]
    mov [r8 + rax * 4], ecx
    inc eax
    mov [rsp + 224], eax
    mov [rel g_cached_len], eax

    inc dword [rsp + 228]
    jmp .dec_lp

.dec_done:
    mov eax, [rsp + 216]                ; out_pos
    cmp eax, [rsp + 152]
    jge .no_nul
    mov rdi, [rsp + 144]
    mov byte [rdi + rax], 0
.no_nul:
    mov rdx, [rbp + 24]                 ; gen_toks_out
    test rdx, rdx
    jz .ret_ok
    mov ecx, [rsp + 220]
    mov [rdx], ecx
.ret_ok:
    vzeroupper
    add rsp, 264
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

.ret_err:
    vzeroupper
    mov eax, -1
    add rsp, 264
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

.ret_abort:
    vzeroupper
    mov eax, -2
    add rsp, 264
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret
