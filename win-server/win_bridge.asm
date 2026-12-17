; ============================================================================
; win_bridge.asm — Win64 x64 ABI <-> System V AMD64 ABI bridge for llm.asm
;
; Allows linking unmodified shared/{math,matmul,tokenizer,transformer,pretok}.asm
; (assembled with: nasm -f win64 -DBARE_METAL -DFAST_Q8=1) directly into a
; native Windows x64 PE executable with zero runtime overhead.
; Assemble this file with the same defines: constants.inc picks the g_ctx
; layout from them.
; -DQWEN35=1 (build.ps1 -Arch qwen35): the Qwen3.5 hybrid engine (.asmbin v3,
; Gated DeltaNet + gated attention). It adds the tp_deltanet callback (the
; bare-metal build runs the DeltaNet heads through the thread pool) and the
; header-driven chat-template token ids in asm_ctx_get_info.
; ============================================================================

bits 64
default rel

%include "constants.inc"

; --- Symbols from shared/*.asm (System V AMD64 ABI) ---
extern g_ctx
extern model_init
extern model_free
extern transformer_forward
extern transformer_prefill
extern kv_reserve
extern kv_trim
extern tok_encode_bpe
extern pretok_next
extern argmax_f32
extern sample_top_p
extern quantize_x_q8_0
extern matmul_q8_0_range_any
extern gqa_attn_range
%ifdef QWEN35
extern deltanet_heads_range
%endif

; --- Symbols from server.c (Win64 x64 ABI) ---
extern win_alloc_anon
extern win_free_anon
extern win_tp_matmul_q8_0
extern win_tp_gqa_attn
%ifdef QWEN35
extern win_tp_deltanet
%endif

; --- Exports for server.c (Win64 x64 ABI) ---
global asm_model_init
global asm_model_free
global asm_transformer_forward
global asm_transformer_prefill
global asm_kv_reserve
global asm_kv_trim
global asm_tok_encode_bpe
global asm_pretok_next
global asm_tok_get_piece
global asm_ctx_get_info
global asm_argmax_f32
global asm_sample_top_p
global asm_quantize_x_q8_0
global asm_matmul_q8_0_range_any
global asm_gqa_attn_range
%ifdef QWEN35
global asm_deltanet_heads_range
%endif

; --- Exports for shared/*.asm (System V AMD64 ABI) ---
global sys_mmap_anon
global sys_munmap
global sys_write_all
global str_len
global tp_matmul_q8_0
global tp_gqa_attn
%ifdef QWEN35
global tp_deltanet
%endif

; ----------------------------------------------------------------------------
; Macros for Win64 -> SysV calls
; At entry: rsp % 16 == 8.
; Push rdi, rsi (16B) + sub rsp, 168 (160B for xmm6..15 + 8B align) -> rsp % 16 == 0.
; Original Win64 stack args: 5th = [rsp + 224], 6th = [rsp + 232].
; ----------------------------------------------------------------------------
%macro ENTER_SYSV 0
    push    rdi
    push    rsi
    sub     rsp, 168
    vmovdqa [rsp +   0], xmm6
    vmovdqa [rsp +  16], xmm7
    vmovdqa [rsp +  32], xmm8
    vmovdqa [rsp +  48], xmm9
    vmovdqa [rsp +  64], xmm10
    vmovdqa [rsp +  80], xmm11
    vmovdqa [rsp +  96], xmm12
    vmovdqa [rsp + 112], xmm13
    vmovdqa [rsp + 128], xmm14
    vmovdqa [rsp + 144], xmm15
%endmacro

%macro LEAVE_SYSV 0
    vmovdqa xmm6,  [rsp +   0]
    vmovdqa xmm7,  [rsp +  16]
    vmovdqa xmm8,  [rsp +  32]
    vmovdqa xmm9,  [rsp +  48]
    vmovdqa xmm10, [rsp +  64]
    vmovdqa xmm11, [rsp +  80]
    vmovdqa xmm12, [rsp +  96]
    vmovdqa xmm13, [rsp + 112]
    vmovdqa xmm14, [rsp + 128]
    vmovdqa xmm15, [rsp + 144]
    vzeroupper
    add     rsp, 168
    pop     rsi
    pop     rdi
    ret
%endmacro

section .text

; ============================================================================
; Win64 -> SysV wrappers
; ============================================================================

; int64_t asm_model_init(const void *base, uint64_t size, uint64_t max_seq)
asm_model_init:
    ENTER_SYSV
    mov     rdi, rcx
    mov     rsi, rdx
    mov     rdx, r8
    call    model_init
    LEAVE_SYSV

; void asm_model_free(void)
asm_model_free:
    ENTER_SYSV
    call    model_free
    LEAVE_SYSV

; void asm_transformer_forward(uint32_t tok, uint64_t pos, int compute_logits)
asm_transformer_forward:
    ENTER_SYSV
    mov     edi, ecx
    mov     rsi, rdx
    mov     edx, r8d
    call    transformer_forward
    LEAVE_SYSV

; void asm_transformer_prefill(const uint32_t *tokens, uint64_t n, uint64_t pos0)
; Batched prefill (chunks of g_prefill_batch tokens) with logits of the last token.
asm_transformer_prefill:
    ENTER_SYSV
    mov     rdi, rcx
    mov     rsi, rdx
    mov     rdx, r8
    call    transformer_prefill
    LEAVE_SYSV

; int64_t asm_kv_reserve(uint64_t n_tokens)  -> 0 ok, -1 out of memory
; Bare-metal paged KV cache: positions [0, n_tokens) must be backed before a
; forward pass writes them.
asm_kv_reserve:
    ENTER_SYSV
    mov     rdi, rcx
    call    kv_reserve
    LEAVE_SYSV

; void asm_kv_trim(uint64_t n_tokens)
asm_kv_trim:
    ENTER_SYSV
    mov     rdi, rcx
    call    kv_trim
    LEAVE_SYSV

; int64_t asm_tok_encode_bpe(const uint8_t *text, uint64_t len, uint32_t *out, uint64_t max_toks)
; Returns the token count, or TOK_TOO_LONG (-1). BARE_METAL build: give
; max_toks >= len, or the scan path drops the bytes past max_toks.
asm_tok_encode_bpe:
    ENTER_SYSV
    mov     rdi, rcx
    mov     rsi, rdx
    mov     rdx, r8
    mov     rcx, r9
    call    tok_encode_bpe
    LEAVE_SYSV

; uint64_t asm_pretok_next(const uint8_t *text, uint64_t len)  (len > 0)
; Bytes of the first piece of the Qwen regex pre-tokenizer.
asm_pretok_next:
    ENTER_SYSV
    mov     rdi, rcx
    mov     rsi, rdx
    call    pretok_next
    LEAVE_SYSV

; int asm_tok_get_piece(uint32_t tok_id, const uint8_t **out_ptr, uint64_t *out_len)
; Pure Win64 leaf helper reading g_ctx directly.
asm_tok_get_piece:
    lea     rax, [rel g_ctx]
    mov     r9d, ecx                    ; zero-extend tok_id into r9
    cmp     r9, [rax + CTX_VOCAB_SIZE]
    jae     .bad
    mov     r10, [rax + CTX_TOK_OFFS_PTR]
    mov     r11d, [r10 + r9*4]          ; start
    mov     ecx, [r10 + r9*4 + 4]       ; end
    sub     ecx, r11d                   ; len
    mov     r10, [rax + CTX_TOK_BYTES_PTR]
    add     r10, r11
    mov     [rdx], r10
    mov     [r8], rcx
    mov     eax, 1
    ret
.bad:
    xor     eax, eax
    mov     qword [rdx], 0
    mov     qword [r8], 0
    ret

; struct AsmCtxInfo {
;   uint64_t vocab_size;  // 0
;   uint64_t max_seq;     // 8
;   uint64_t eos_1;       // 16
;   uint64_t eos_2;       // 24
;   float   *logits;      // 32
;   float   *probs;       // 40
;   uint64_t dim;         // 48
;   uint64_t n_layers;    // 56
;   uint64_t sample_n;    // 64  argmax / sampling limit (Qwen3: vocab_size)
;   uint64_t tok_im_start, tok_im_end, tok_think_start, tok_think_end,
;            tok_user, tok_assistant, tok_nl, tok_nl2;   // 72..128
;            (Qwen3.5: from the .asmbin v3 header; Qwen3: constants.inc)
; };
; void asm_ctx_get_info(AsmCtxInfo *out)
asm_ctx_get_info:
    lea     rax, [rel g_ctx]
    mov     rdx, [rax + CTX_VOCAB_SIZE]
    mov     [rcx + 0], rdx
%ifdef QWEN35
    mov     rdx, [rax + CTX_SAMPLE_N]
%endif
    mov     [rcx + 64], rdx
    mov     rdx, [rax + CTX_MAX_SEQ]
    mov     [rcx + 8], rdx
    mov     rdx, [rax + CTX_EOS_1]
    mov     [rcx + 16], rdx
    mov     rdx, [rax + CTX_EOS_2]
    mov     [rcx + 24], rdx
    mov     rdx, [rax + CTX_BUF_LOGITS]
    mov     [rcx + 32], rdx
    mov     rdx, [rax + CTX_BUF_PROBS]
    mov     [rcx + 40], rdx
    mov     rdx, [rax + CTX_DIM]
    mov     [rcx + 48], rdx
    mov     rdx, [rax + CTX_N_LAYERS]
    mov     [rcx + 56], rdx
%ifdef QWEN35
%define CTX_INFO_TOK(slot) mov rdx, [rax + slot]
%else
%define CTX_INFO_TOK(slot) mov edx, slot
%define CTX_TOK_IM_START    TOK_IM_START
%define CTX_TOK_IM_END      TOK_IM_END
%define CTX_TOK_THINK_START TOK_THINK_START
%define CTX_TOK_THINK_END   TOK_THINK_END
%define CTX_TOK_USER        TOK_USER
%define CTX_TOK_ASSISTANT   TOK_ASSISTANT
%define CTX_TOK_NL          TOK_NL
%define CTX_TOK_NL2         TOK_NL2
%endif
    CTX_INFO_TOK(CTX_TOK_IM_START)
    mov     [rcx + 72], rdx
    CTX_INFO_TOK(CTX_TOK_IM_END)
    mov     [rcx + 80], rdx
    CTX_INFO_TOK(CTX_TOK_THINK_START)
    mov     [rcx + 88], rdx
    CTX_INFO_TOK(CTX_TOK_THINK_END)
    mov     [rcx + 96], rdx
    CTX_INFO_TOK(CTX_TOK_USER)
    mov     [rcx + 104], rdx
    CTX_INFO_TOK(CTX_TOK_ASSISTANT)
    mov     [rcx + 112], rdx
    CTX_INFO_TOK(CTX_TOK_NL)
    mov     [rcx + 120], rdx
    CTX_INFO_TOK(CTX_TOK_NL2)
    mov     [rcx + 128], rdx
    ret

; uint64_t asm_argmax_f32(const float *arr, uint64_t n)
asm_argmax_f32:
    ENTER_SYSV
    mov     rdi, rcx
    mov     rsi, rdx
    call    argmax_f32
    LEAVE_SYSV

; uint64_t asm_sample_top_p(float *logits, float *probs, uint64_t vocab,
;                           float temp, float topp, uint64_t *rng, uint64_t top_k)
; top_k: 0 (or >= vocab) disables top-k.
asm_sample_top_p:
    ENTER_SYSV
    vmovss  xmm0, xmm3, xmm3            ; temp (Win64 4th arg)
    vmovss  xmm1, [rsp + 224]           ; topp (Win64 5th arg)
    mov     rdi, rcx                    ; logits
    mov     rsi, rdx                    ; probs
    mov     rdx, r8                     ; vocab
    mov     rcx, [rsp + 232]            ; &rng (Win64 6th arg)
    mov     r9,  [rsp + 240]            ; top_k (Win64 7th arg)
    call    sample_top_p
    LEAVE_SYSV

; void asm_quantize_x_q8_0(const float *x, uint64_t K)
asm_quantize_x_q8_0:
    ENTER_SYSV
    mov     rdi, rcx
    mov     rsi, rdx
    call    quantize_x_q8_0
    LEAVE_SYSV

; void asm_matmul_q8_0_range_any(const void *W, const float *x, float *out,
;                                uint64_t K, uint64_t r0, uint64_t r1)
; Thread-pool entry: the batched kernel while q8b_n != 0 (batched prefill,
; activations already quantized), else the 1-token kernel.
asm_matmul_q8_0_range_any:
    ENTER_SYSV
    mov     rdi, rcx                    ; W
    mov     rsi, rdx                    ; x
    mov     rdx, r8                     ; out
    mov     rcx, r9                     ; K
    mov     r8,  [rsp + 224]            ; r0
    mov     r9,  [rsp + 232]            ; r1
    call    matmul_q8_0_range_any
    LEAVE_SYSV

; void asm_gqa_attn_range(uint64_t layer_off, uint64_t pos,
;                         uint64_t scale_gqa_packed, uint64_t h0, uint64_t h1)
; layer_off = byte offset of the layer inside a paged KV block.
asm_gqa_attn_range:
    ENTER_SYSV
    mov     rdi, rcx                    ; layer_off
    mov     rsi, rdx                    ; pos
    mov     rdx, r8                     ; scale_gqa_packed
    mov     rcx, r9                     ; h0
    mov     r8,  [rsp + 224]            ; h1
    call    gqa_attn_range
    LEAVE_SYSV

%ifdef QWEN35
; void asm_deltanet_heads_range(uint64_t h0, uint64_t h1)
; Thread-pool entry for the Gated DeltaNet value heads [h0, h1) of the
; current layer (job parameters in transformer.asm g_dn_job).
asm_deltanet_heads_range:
    ENTER_SYSV
    mov     rdi, rcx                    ; h0
    mov     rsi, rdx                    ; h1
    call    deltanet_heads_range
    LEAVE_SYSV
%endif

; ============================================================================
; SysV -> Win64 callbacks (called from shared/transformer.asm & tokenizer.asm)
; At entry: rsp % 16 == 8. sub rsp, 56 -> rsp % 16 == 0, 32B shadow + 16B args.
; ============================================================================

; void *sys_mmap_anon(uint64_t size)
sys_mmap_anon:
    sub     rsp, 40
    mov     rcx, rdi
    vzeroupper
    call    win_alloc_anon
    add     rsp, 40
    ret

; int64_t sys_munmap(void *ptr, uint64_t size)
sys_munmap:
    sub     rsp, 40
    mov     rcx, rdi
    mov     rdx, rsi
    vzeroupper
    call    win_free_anon
    add     rsp, 40
    ret

; void tp_matmul_q8_0(const void *W, const float *x, float *out, uint64_t M, uint64_t K)
tp_matmul_q8_0:
    sub     rsp, 56
    mov     [rsp + 32], r8              ; 5th arg: K
    mov     r9, rcx                     ; 4th arg: M
    mov     r8, rdx                     ; 3rd arg: out
    mov     rdx, rsi                    ; 2nd arg: x
    mov     rcx, rdi                    ; 1st arg: W
    vzeroupper
    call    win_tp_matmul_q8_0
    add     rsp, 56
    ret

; void tp_gqa_attn(uint64_t layer_off, uint64_t pos,
;                  uint64_t scale_gqa_packed, uint64_t n_heads)
tp_gqa_attn:
    sub     rsp, 40
    mov     r9, rcx                     ; n_heads
    mov     r8, rdx                     ; scale_gqa_packed
    mov     rdx, rsi                    ; pos
    mov     rcx, rdi                    ; layer_off
    vzeroupper
    call    win_tp_gqa_attn
    add     rsp, 40
    ret

%ifdef QWEN35
; void tp_deltanet(uint64_t n_heads)   (02-baremetal-os/smp.asm has the bare-metal one)
tp_deltanet:
    sub     rsp, 40
    mov     rcx, rdi                    ; n_heads
    vzeroupper
    call    win_tp_deltanet
    add     rsp, 40
    ret
%endif

; Unused at runtime by server, kept to satisfy tokenizer.asm extern symbols
sys_write_all:
    mov     rax, rdx
    ret

str_len:
    xor     rax, rax
.lp:
    cmp     byte [rdi + rax], 0
    je      .done
    inc     rax
    jmp     .lp
.done:
    ret
