; ============================================================================
; serve_abi.inc - Engine ABI v1 resident loop for 00-engine/dense (asm-llm-gpu)
;   Reads 16-byte framed commands on stdin, runs SM86 GPU prefill/decode with
;   exact KV-cache prefix reuse, writes framed token pieces on stdout.
; ============================================================================

%include "engine_abi.inc"
%include "engine_abi_io.inc"

%ifdef QWEN4
extern gpu_reset_state
%define ABI_CACHE_CAP   131072
%define ABI_PROMPT_CAP  1048576
%else
%define ABI_CACHE_CAP   32768
%define ABI_PROMPT_CAP  ABI_MAX_PROMPT
%endif

section .bss
alignb 8
abi_rx_buf:         resb 8 + ABI_PROMPT_CAP + 8
abi_prev_ids:       resd ABI_CACHE_CAP
abi_prev_len:       resq 1
abi_kv_pos:         resq 1
abi_remaining:      resq 1
abi_req_id:         resq 1
abi_pending_tok:    resd 1
abi_prev_tok:       resd 1
abi_active:         resd 1
abi_need_step:      resd 1

section .text
serve_abi_loop:
    mov     qword [rel abi_prev_len], 0
    mov     qword [rel abi_kv_pos], 0
    mov     dword [rel abi_active], 0
    mov     dword [rel abi_need_step], 0
.cmd_lp:
    lea     rdi, [rel abi_hdr_rx]
    mov     esi, ABI_HEADER
    call    abi_read_exact
    test    rax, rax
    jz      .exit_clean                 ; clean EOF on stdin -> shutdown
    js      .exit_err                   ; truncated header

    mov     eax, [rel abi_hdr_rx + 0]   ; kind
    mov     r12d, [rel abi_hdr_rx + 4]  ; payload len
    mov     r13, [rel abi_hdr_rx + 8]   ; req_id
    mov     [rel abi_req_id], r13

    cmp     eax, ABI_BEGIN
    je      .do_begin
    cmp     eax, ABI_NEXT
    je      .do_next
    cmp     eax, ABI_CANCEL
    je      .do_cancel

    ; Unknown command: drain payload if small, then send ERROR
    cmp     r12d, 8 + ABI_PROMPT_CAP
    ja      .exit_err
    test    r12d, r12d
    jz      .send_err
    lea     rdi, [rel abi_rx_buf]
    mov     esi, r12d
    call    abi_read_exact
    cmp     rax, 1
    jne     .exit_err
    jmp     .send_err

.do_cancel:
    test    r12d, r12d
    jnz     .exit_err
    mov     dword [rel abi_active], 0
    mov     dword [rel abi_need_step], 0
    mov     edi, ABI_ACK
    xor     esi, esi
    xor     edx, edx
    mov     rcx, r13
    call    abi_send_frame
    test    rax, rax
    js      .exit_err
    jmp     .cmd_lp

.do_begin:
    mov     dword [rel abi_active], 0
    mov     dword [rel abi_need_step], 0
    cmp     r12d, 8
    jb      .exit_err
    cmp     r12d, 8 + ABI_PROMPT_CAP
    ja      .exit_err
    lea     rdi, [rel abi_rx_buf]
    mov     esi, r12d
    call    abi_read_exact
    cmp     rax, 1
    jne     .exit_err

    ; NUL-terminate prompt bytes and scrub embedded NULs to spaces for C-string tokenizer
    lea     rdi, [rel abi_rx_buf + 8]
    mov     ecx, r12d
    sub     ecx, 8
    xor     edx, edx
.scrub_lp:
    cmp     edx, ecx
    jae     .scrub_done
    cmp     byte [rdi + rdx], 0
    jne     .scrub_ok
    mov     byte [rdi + rdx], ' '
.scrub_ok:
    inc     edx
    jmp     .scrub_lp
.scrub_done:
    mov     byte [rdi + rcx], 0

    ; Tokenize raw prompt into [g_ctx + CTX_BUF_PROMPT]
    lea     rbx, [rel g_ctx]
    mov     rsi, [rbx + CTX_BUF_PROMPT]
    mov     rdx, [rbx + CTX_MAX_SEQ]
    mov     ecx, 1                      ; raw = 1 (http-server already applied template)
    xor     r8d, r8d                    ; think = 0
    cmp     qword [rel gg_arch], 0
    jne     .enc_gguf
    call    tok_build_chat_prompt
    jmp     .enc_done
.enc_gguf:
    xor     r9d, r9d                    ; add_bos = 0 (template includes literal BOS when needed)
    call    gg_encode_prompt
.enc_done:
    test    rax, rax
    jle     .send_err
    cmp     rax, [rbx + CTX_MAX_SEQ]
    ja      .send_err
    mov     r14, rax                    ; r14 = n_prompt_tokens

    ; Compute common prefix length against abi_prev_ids for KV-cache reuse
    mov     r15, [rel abi_prev_len]
    cmp     r15, r14
    cmova   r15, r14                    ; r15 = min(prev_len, n_prompt)
    mov     rax, ABI_CACHE_CAP
    cmp     r15, rax
    cmova   r15, rax
    mov     rbp, [rbx + CTX_BUF_PROMPT]
    lea     rsi, [rel abi_prev_ids]
    xor     ecx, ecx
.pfx_lp:
    cmp     rcx, r15
    jae     .pfx_done
    mov     eax, [rbp + rcx*4]
    cmp     eax, [rsi + rcx*4]
    jne     .pfx_done
    inc     rcx
    jmp     .pfx_lp
.pfx_done:
%ifdef QWEN4
    ; Hybrid GDN recurrent layers cannot rewind mid-sequence:
    ; reuse prefix only when the new prompt strictly extends abi_kv_pos.
    ; Otherwise reset GDN/PLE state and run a clean prefill from pos 0.
    cmp     qword [rel abi_kv_pos], 0
    je      .q4_pfx_zero
    cmp     rcx, [rel abi_kv_pos]
    jne     .q4_reset
    cmp     rcx, r14
    jb      .pfx_ok
.q4_reset:
    mov     qword [rel abi_kv_pos], 0
    mov     qword [rel abi_prev_len], 0
    push    rcx
    push    rbp
    call    gpu_reset_state
    pop     rbp
    pop     rcx
    test    rax, rax
    js      .send_err
.q4_pfx_zero:
    xor     ecx, ecx
    jmp     .pfx_ok
%endif
    ; Always keep at least 1 uncached token so logits are computed on the last prompt token
    cmp     rcx, r14
    jb      .pfx_ok
    dec     rcx
.pfx_ok:
    mov     r15, rcx                    ; r15 = cached_tokens

    ; Save prompt IDs into abi_prev_ids for next request's prefix match
    mov     rcx, r14
    mov     rax, ABI_CACHE_CAP
    cmp     rcx, rax
    cmova   rcx, rax
    mov     [rel abi_prev_len], rcx
    lea     rdi, [rel abi_prev_ids]
    mov     rsi, rbp
    rep     movsd

    ; Reset sampler history if sampling is enabled
    cmp     dword [rel sample_temp], 0
    je      .do_prefill
    call    sample_clear
    mov     rcx, r14
    sub     rcx, 64
    jnc     .rem_lp
    xor     ecx, ecx
.rem_lp:
    cmp     rcx, r14
    jae     .do_prefill
    mov     edi, [rbp + rcx*4]
    push    rcx
    call    sample_remember
    pop     rcx
    inc     rcx
    jmp     .rem_lp

.do_prefill:
    mov     r12, r14
    sub     r12, r15                    ; r12 = delta_tokens >= 1
    cmp     qword [rel cfg_pp_serial], 0
    jne     .pp_serial
    cmp     r12, 2
    jb      .pp_serial
    lea     rdi, [rbp + r15*4]          ; prompt_ids + cached
    mov     rsi, r12                    ; n_tokens
    mov     rdx, r15                    ; start_pos = cached
    mov     ecx, 1                      ; compute_logits = 1
    call    gpu_prefill_batch
    jmp     .pp_done

.pp_serial:
    mov     rcx, r15                    ; pos = cached
.pp_ser_lp:
    cmp     rcx, r14
    jae     .pp_done
    mov     edi, [rbp + rcx*4]
    mov     rsi, rcx
    xor     edx, edx
    lea     r8, [rcx + 1]
    cmp     r8, r14
    jne     .pp_ser_go
    mov     edx, 1
.pp_ser_go:
    push    rcx
    call    gpu_forward
    pop     rcx
    inc     rcx
    jmp     .pp_ser_lp

.pp_done:
    cmp     dword [rel sample_temp], 0
    je      .pp_tok_ok
    call    sample_next
.pp_tok_ok:
    mov     [rel abi_pending_tok], eax
    mov     [rel abi_kv_pos], r14
    mov     eax, [rel abi_rx_buf + 0]   ; max_tokens
    mov     [rel abi_remaining], rax
    mov     dword [rel abi_need_step], 0
    mov     dword [rel abi_active], 1

    ; Send ABI_READY (prompt_tokens, cached_tokens)
    mov     [rel abi_ready_pay + 0], r14d
    mov     [rel abi_ready_pay + 4], r15d
    mov     edi, ABI_READY
    lea     rsi, [rel abi_ready_pay]
    mov     edx, 8
    mov     rcx, [rel abi_req_id]
    call    abi_send_frame
    test    rax, rax
    js      .exit_err
    jmp     .cmd_lp

.do_next:
    test    r12d, r12d
    jnz     .exit_err
    cmp     dword [rel abi_active], 0
    je      .send_err
    cmp     qword [rel abi_remaining], 0
    je      .send_end

    lea     rbx, [rel g_ctx]
    cmp     dword [rel abi_need_step], 0
    je      .have_tok

    mov     rsi, [rel abi_kv_pos]
    cmp     rsi, [rbx + CTX_MAX_SEQ]
    jae     .send_end

    ; Record abi_prev_tok into prefix cache at abi_kv_pos before forwarding
    mov     edi, [rel abi_prev_tok]
    cmp     rsi, ABI_CACHE_CAP
    jae     .no_cache_rec
    lea     rax, [rel abi_prev_ids]
    mov     [rax + rsi*4], edi
    lea     rax, [rsi + 1]
    mov     [rel abi_prev_len], rax
.no_cache_rec:
    mov     edx, 1                      ; compute_logits = 1
    call    gpu_forward
    cmp     dword [rel sample_temp], 0
    je      .step_tok_ok
    call    sample_next
.step_tok_ok:
    mov     [rel abi_pending_tok], eax
    inc     qword [rel abi_kv_pos]
    mov     dword [rel abi_need_step], 0

.have_tok:
    mov     r15d, [rel abi_pending_tok]
    ; Check EOS
    cmp     qword [rel gg_arch], 0
    je      .chk_model_eos
    cmp     r15d, [rel gg_im_end]
    je      .send_end
.chk_model_eos:
    mov     eax, r15d
    cmp     rax, [rbx + CTX_EOS_1]
    je      .send_end
    cmp     rax, [rbx + CTX_EOS_2]
    je      .send_end

    cmp     dword [rel sample_temp], 0
    je      .no_rem
    mov     edi, r15d
    call    sample_remember
.no_rem:
    ; Resolve raw token piece bytes from g_ctx
    mov     eax, r15d
    cmp     rax, [rbx + CTX_VOCAB_SIZE]
    jae     .send_err
    mov     rcx, [rbx + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rax*4]
    mov     r8d, [rcx + rax*4 + 4]
    sub     r8, rdx
    cmp     r8, ABI_MAX_PIECE
    jbe     .len_ok
    mov     r8, ABI_MAX_PIECE
.len_ok:
    mov     rsi, [rbx + CTX_TOK_BYTES_PTR]
    add     rsi, rdx
    mov     edi, ABI_TOKEN
    mov     edx, r8d
    mov     rcx, [rel abi_req_id]
    call    abi_send_frame
    test    rax, rax
    js      .exit_err

    mov     [rel abi_prev_tok], r15d
    mov     dword [rel abi_need_step], 1
    dec     qword [rel abi_remaining]
    jmp     .cmd_lp

.send_end:
    mov     dword [rel abi_active], 0
    mov     dword [rel abi_need_step], 0
    mov     edi, ABI_END
    xor     esi, esi
    xor     edx, edx
    mov     rcx, [rel abi_req_id]
    call    abi_send_frame
    test    rax, rax
    js      .exit_err
    jmp     .cmd_lp

.send_err:
    mov     dword [rel abi_active], 0
    mov     dword [rel abi_need_step], 0
    mov     edi, ABI_ERROR
    xor     esi, esi
    xor     edx, edx
    mov     rcx, [rel abi_req_id]
    call    abi_send_frame
    test    rax, rax
    js      .exit_err
    jmp     .cmd_lp

.exit_clean:
    xor     edi, edi
    call    sys_exit_group
.exit_err:
    mov     edi, 1
    call    sys_exit_group
