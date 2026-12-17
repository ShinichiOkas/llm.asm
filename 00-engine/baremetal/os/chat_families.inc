; ============================================================================
; os/chat_families.inc - Model-Agnostic ChatML & Tool-Call Family Adapters
;
; Table-driven, 100% PIC-safe family descriptors so Qwen3/3.5/3.6, Llama3,
; Gemma, and DeepSeek models plug into the exact same agent harness without
; duplicating prompt framing or tool-loop code.
; ============================================================================

; Family descriptor layout (48 bytes, all string offsets relative to chat_fam_table):
%define CF_ID               0       ; dd family_id
%define CF_FLAGS            4       ; dd bit0=use_special_im_toks, bit1=supports_think_skip
%define CF_NAME_OFF         8       ; dd family name zstr
%define CF_SYS_PRE_OFF      12      ; dd system header text
%define CF_USR_PRE_OFF      16      ; dd user header text
%define CF_AST_PRE_OFF      20      ; dd assistant header text
%define CF_TURN_END_OFF     24      ; dd post-end-token separator
%define CF_TC_OPEN_OFF      28      ; dd tool call open delimiter
%define CF_TC_CLOSE_OFF     32      ; dd tool call close delimiter
%define CF_TR_OPEN_OFF      36      ; dd tool response open delimiter
%define CF_TR_CLOSE_OFF     40      ; dd tool response close delimiter
%define CF_THINK_SKIP_OFF   44      ; dd text between <think> and </think> when no_think=1
%define CF_ENTRY_SIZE       48

%define CF_FLAG_IM_TOKS     1
%define CF_FLAG_THINK       2
; Qwen4's template (tokenizer.chat_template in its GGUF) is not Qwen3.5's: nothing
; follows <think> (thinking off: <think></think>), and a tool result is its own
; "tool" turn with no <tool_response> wrapper. Sent the Qwen3.5 form, Qwen4 ignores
; the system prompt.
%define CF_FLAG_QWEN4       4

%define CHAT_ROLE_SYSTEM    0
%define CHAT_ROLE_USER      1
%define CHAT_ROLE_ASSISTANT 2

; ----------------------------------------------------------------------------
; chat_fam_str(rdi=fam_desc, esi=field_off) -> rax = zstr ptr
; ----------------------------------------------------------------------------
chat_fam_str:
    lea rax,[chat_fam_table]
    mov edx,[rdi+rsi]
    add rax,rdx
    ret

; ----------------------------------------------------------------------------
; chat_fam_contains_ci(rdi=hay_zstr, rsi=needle_zstr) -> eax = 1 found / 0 no
; Case-insensitive ASCII substring check.
; ----------------------------------------------------------------------------
chat_fam_contains_ci:
    test rdi,rdi
    jz .no
    test rsi,rsi
    jz .no
    push rbx
    push r12
    mov r12,rdi
.outer:
    mov al,[r12]
    test al,al
    jz .not_found
    xor ecx,ecx
.inner:
    mov bl,[rsi+rcx]
    test bl,bl
    jz .found
    mov al,[r12+rcx]
    test al,al
    jz .not_found
    cmp al,'A'
    jb .a_ok
    cmp al,'Z'
    ja .a_ok
    or al,32
.a_ok:
    cmp bl,'A'
    jb .b_ok
    cmp bl,'Z'
    ja .b_ok
    or bl,32
.b_ok:
    cmp al,bl
    jne .next
    inc ecx
    jmp .inner
.next:
    inc r12
    jmp .outer
.found:
    mov eax,1
    pop r12
    pop rbx
    ret
.not_found:
    pop r12
    pop rbx
.no:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; chat_fam_by_id(edi=family_id) -> rax = fam_desc_ptr (defaults to Qwen ChatML)
; ----------------------------------------------------------------------------
chat_fam_by_id:
    lea rax,[chat_fam_table]
    cmp edi,FAM_QWEN4
    ja .def
    imul rcx,rdi,CF_ENTRY_SIZE
    add rax,rcx
.def:
    ret

; ----------------------------------------------------------------------------
; chat_fam_select(rdi=arch_zstr, rsi=name_zstr, edx=hint_id) -> rax = fam_desc_ptr
; Auto-detects prompt/tool adapter from GGUF general.architecture & general.name.
; ----------------------------------------------------------------------------
chat_fam_select:
    push rbx
    push r12
    push r13
    mov r12,rdi                         ; arch
    mov r13,rsi                         ; name
    mov ebx,edx                         ; hint_id

    ; Check llama3
    mov rdi,r12
    lea rsi,[k_cf_match_llama]
    call chat_fam_contains_ci
    test eax,eax
    jnz .sel_llama
    mov rdi,r13
    lea rsi,[k_cf_match_llama]
    call chat_fam_contains_ci
    test eax,eax
    jnz .sel_llama

    ; Check gemma
    mov rdi,r12
    lea rsi,[k_cf_match_gemma]
    call chat_fam_contains_ci
    test eax,eax
    jnz .sel_gemma
    mov rdi,r13
    lea rsi,[k_cf_match_gemma]
    call chat_fam_contains_ci
    test eax,eax
    jnz .sel_gemma

    ; Check deepseek
    mov rdi,r12
    lea rsi,[k_cf_match_ds]
    call chat_fam_contains_ci
    test eax,eax
    jnz .sel_ds
    mov rdi,r13
    lea rsi,[k_cf_match_ds]
    call chat_fam_contains_ci
    test eax,eax
    jnz .sel_ds

    ; Check qwen4 before the generic qwen match
    mov rdi,r12
    lea rsi,[k_cf_match_qwen4]
    call chat_fam_contains_ci
    test eax,eax
    jnz .sel_qwen4
    mov rdi,r13
    lea rsi,[k_cf_match_qwen4]
    call chat_fam_contains_ci
    test eax,eax
    jnz .sel_qwen4

    ; Check qwen (covers Qwen2.5, Qwen3, Qwen3.5, Qwen3.6)
    mov rdi,r12
    lea rsi,[k_cf_match_qwen]
    call chat_fam_contains_ci
    test eax,eax
    jnz .sel_qwen
    mov rdi,r13
    lea rsi,[k_cf_match_qwen]
    call chat_fam_contains_ci
    test eax,eax
    jnz .sel_qwen

    ; Fallback to engine hint_id (defaults to FAM_QWEN_CHATML)
    mov edi,ebx
    call chat_fam_by_id
    jmp .out
.sel_qwen:
    mov edi,FAM_QWEN_CHATML
    call chat_fam_by_id
    jmp .out
.sel_qwen4:
    mov edi,FAM_QWEN4
    call chat_fam_by_id
    jmp .out
.sel_llama:
    mov edi,FAM_LLAMA3
    call chat_fam_by_id
    jmp .out
.sel_gemma:
    mov edi,FAM_GEMMA
    call chat_fam_by_id
    jmp .out
.sel_ds:
    mov edi,FAM_DEEPSEEK
    call chat_fam_by_id
.out:
    pop r13
    pop r12
    pop rbx
    ret

; Internal helper: append zstr encoded via llm_hal_encode into out_ids
; rdi=zstr, rsi=out_ids_cur, rdx=rem_cap -> rax=new_out_ids_cur, rdx=new_rem_cap
chat_enc_zstr:
    push rbx
    push r12
    push r13
    mov r12,rsi                         ; out_cur
    mov r13,rdx                         ; rem_cap
    test r13,r13
    jz .done
    ; strlen(rdi)
    xor ecx,ecx
.sl:
    cmp byte [rdi+rcx],0
    je .sl_done
    inc rcx
    jmp .sl
.sl_done:
    test rcx,rcx
    jz .done
    mov rsi,rcx                         ; text_len
    mov rdx,r12                         ; out_ids
    mov rcx,r13                         ; max_ids
    call llm_hal_encode
    sub r13,rax
    shl rax,2
    add r12,rax
.done:
    mov rax,r12
    mov rdx,r13
    pop r13
    pop r12
    pop rbx
    ret

; Internal helper: push 1 special token ID if rem_cap > 0
; edi=tok_id, rsi=out_cur, rdx=rem_cap -> rax=new_out_cur, rdx=new_rem_cap
chat_push_tok:
    test rdx,rdx
    jz .skip
    mov [rsi],edi
    add rsi,4
    dec rdx
.skip:
    mov rax,rsi
    ret

; ----------------------------------------------------------------------------
; chat_fam_emit_turn(rdi=fam_desc, esi=role, rdx=text_ptr, rcx=text_len,
;                    r8=out_ids, r9=max_ids) -> rax = tokens_written
; Encodes one complete message turn (system/user/assistant) using family format.
; ----------------------------------------------------------------------------
chat_fam_emit_turn:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                         ; fam_desc
    mov ebx,esi                         ; role
    mov r13,rdx                         ; text_ptr
    mov r14,rcx                         ; text_len
    mov rbp,r8                          ; orig out_ids
    mov rsi,r8                          ; cur out_ids
    mov rdx,r9                          ; rem_cap

    ; 1. Start-of-turn special token if CF_FLAG_IM_TOKS
    test dword [r12+CF_FLAGS],CF_FLAG_IM_TOKS
    jz .role_hdr
    mov edi,[llm_info_cur+LLM_INFO_TOK_IM_START]
    call chat_push_tok
    mov rsi,rax

.role_hdr:
    ; 2. Role header string
    mov rdi,r12
    mov eax,CF_USR_PRE_OFF
    cmp ebx,CHAT_ROLE_SYSTEM
    jne .chk_ast
    mov eax,CF_SYS_PRE_OFF
    jmp .get_rh
.chk_ast:
    cmp ebx,CHAT_ROLE_ASSISTANT
    jne .get_rh
    mov eax,CF_AST_PRE_OFF
.get_rh:
    push rsi
    push rdx
    mov esi,eax
    call chat_fam_str
    mov rdi,rax
    pop rdx
    pop rsi
    call chat_enc_zstr
    mov rsi,rax

    ; 3. Message body bytes (encoded via llm_hal_encode)
    test r14,r14
    jz .end_turn
    test rdx,rdx
    jz .end_turn
    push rdx
    push rsi
    mov rdi,r13                         ; text_ptr
    mov rsi,r14                         ; text_len
    mov rdx,[rsp]                       ; out_cur
    mov rcx,[rsp+8]                     ; rem_cap
    call llm_hal_encode
    pop rsi
    pop rdx
    sub rdx,rax
    shl rax,2
    add rsi,rax

.end_turn:
    ; 4. End-of-turn special token + trailing separator
    test dword [r12+CF_FLAGS],CF_FLAG_IM_TOKS
    jz .turn_sep
    mov edi,[llm_info_cur+LLM_INFO_TOK_IM_END]
    call chat_push_tok
    mov rsi,rax

.turn_sep:
    push rsi
    push rdx
    mov rdi,r12
    mov esi,CF_TURN_END_OFF
    call chat_fam_str
    mov rdi,rax
    pop rdx
    pop rsi
    call chat_enc_zstr

    sub rax,rbp
    shr rax,2                           ; tokens_written
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; chat_fam_emit_asst_open(rdi=fam_desc, esi=no_think, rdx=out_ids, rcx=max_ids)
; -> rax = tokens_written
; Opens an assistant generation turn (including optional <think>\n\n</think>\n\n).
; ----------------------------------------------------------------------------
chat_fam_emit_asst_open:
    push rbx
    push rbp
    push r12
    mov r12,rdi                         ; fam_desc
    mov ebx,esi                         ; no_think
    mov rbp,rdx                         ; orig out_ids
    mov rsi,rdx                         ; cur
    mov rdx,rcx                         ; rem

    test dword [r12+CF_FLAGS],CF_FLAG_IM_TOKS
    jz .ast_hdr
    mov edi,[llm_info_cur+LLM_INFO_TOK_IM_START]
    call chat_push_tok
    mov rsi,rax

.ast_hdr:
    push rsi
    push rdx
    mov rdi,r12
    mov esi,CF_AST_PRE_OFF
    call chat_fam_str
    mov rdi,rax
    pop rdx
    pop rsi
    call chat_enc_zstr
    mov rsi,rax

    ; Optional Qwen3/3.5/3.6 <think> framing
    test dword [r12+CF_FLAGS],CF_FLAG_THINK
    jz .done
    mov edi,[llm_info_cur+LLM_INFO_TOK_THINK_S]
    test edi,edi
    jz .done
    call chat_push_tok
    mov rsi,rax

    test ebx,ebx
    jz .do_think
    ; no_think == 1: emit "\n\n" + </think> + "\n\n"
    push rsi
    push rdx
    mov rdi,r12
    mov esi,CF_THINK_SKIP_OFF
    call chat_fam_str
    mov rdi,rax
    pop rdx
    pop rsi
    call chat_enc_zstr
    mov rsi,rax

    mov edi,[llm_info_cur+LLM_INFO_TOK_THINK_E]
    call chat_push_tok
    mov rsi,rax

    push rsi
    push rdx
    mov rdi,r12
    mov esi,CF_THINK_SKIP_OFF
    call chat_fam_str
    mov rdi,rax
    pop rdx
    pop rsi
    call chat_enc_zstr
    mov rsi,rax
    jmp .done

.do_think:
    test dword [r12+CF_FLAGS],CF_FLAG_QWEN4
    jnz .done                           ; Qwen4: nothing after <think>
    lea rdi,[k_cf_nl]
    call chat_enc_zstr
    mov rsi,rax

.done:
    mov rax,rsi
    sub rax,rbp
    shr rax,2
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; chat_fam_emit_turn_close(rdi=fam_desc, rsi=out_ids, rdx=max_ids) -> rax=toks
; Closes a previously generated assistant turn (<|im_end|>\n) before next turn.
; ----------------------------------------------------------------------------
chat_fam_emit_turn_close:
    push rbp
    push r12
    mov r12,rdi
    mov rbp,rsi
    test dword [r12+CF_FLAGS],CF_FLAG_IM_TOKS
    jz .sep
    mov edi,[llm_info_cur+LLM_INFO_TOK_IM_END]
    call chat_push_tok
    mov rsi,rax
.sep:
    push rsi
    push rdx
    mov rdi,r12
    mov esi,CF_TURN_END_OFF
    call chat_fam_str
    mov rdi,rax
    pop rdx
    pop rsi
    call chat_enc_zstr
    sub rax,rbp
    shr rax,2
    pop r12
    pop rbp
    ret

; ----------------------------------------------------------------------------
; chat_fam_emit_tool_resp(rdi=fam_desc, rsi=resp_ptr, rdx=resp_len,
;                         rcx=out_ids, r8=max_ids, r9d=no_think) -> rax=toks
; Closes the assistant tool-call turn, injects user <tool_response>...</tool_response>,
; and re-opens the assistant turn to continue generation in the SAME KV cache!
; ----------------------------------------------------------------------------
chat_fam_emit_tool_resp:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                         ; fam_desc
    mov r13,rsi                         ; resp_ptr
    mov r14,rdx                         ; resp_len
    mov rbp,rcx                         ; orig out_ids
    mov r15,r8                          ; rem_cap
    mov ebx,r9d                         ; no_think
    mov rsi,rcx                         ; cur out_ids

    ; 1. Close previous assistant turn (<|im_end|>\n)
    push rsi
    mov rdi,r12
    mov rdx,r15
    call chat_fam_emit_turn_close
    pop rsi
    sub r15,rax
    shl rax,2
    add rsi,rax

    ; 2. Start user turn carrying <tool_response>...</tool_response>
    test dword [r12+CF_FLAGS],CF_FLAG_IM_TOKS
    jz .u_hdr
    mov edi,[llm_info_cur+LLM_INFO_TOK_IM_START]
    mov rdx,r15
    call chat_push_tok
    mov rsi,rax
    mov r15,rdx
.u_hdr:
    test dword [r12+CF_FLAGS],CF_FLAG_QWEN4
    jz .u_hdr_usr
    lea rdi,[k_cf_qwen4_tool]           ; Qwen4: "tool\n" + body + "\n"
    mov rdx,r15
    call chat_enc_zstr
    mov rsi,rax
    mov r15,rdx
    jmp .tr_body
.u_hdr_usr:
    push rsi
    mov rdi,r12
    mov esi,CF_USR_PRE_OFF
    call chat_fam_str
    mov rdi,rax
    pop rsi
    mov rdx,r15
    call chat_enc_zstr
    mov rsi,rax
    mov r15,rdx

    ; <tool_response>\n (use native special token ID when present in vocab!)
    mov edi,[llm_info_cur+LLM_INFO_TOK_TR_OPEN]
    test edi,edi
    jz .tr_open_txt
    mov rdx,r15
    call chat_push_tok
    mov rsi,rax
    mov r15,rdx
    lea rdi,[k_cf_nl]
    mov rdx,r15
    call chat_enc_zstr
    mov rsi,rax
    mov r15,rdx
    jmp .tr_body
.tr_open_txt:
    push rsi
    mov rdi,r12
    mov esi,CF_TR_OPEN_OFF
    call chat_fam_str
    mov rdi,rax
    pop rsi
    mov rdx,r15
    call chat_enc_zstr
    mov rsi,rax
    mov r15,rdx

.tr_body:
    ; Response JSON body
    test r14,r14
    jz .tr_close
    test r15,r15
    jz .tr_close
    push rsi
    mov rdi,r13
    mov rsi,r14
    mov rdx,[rsp]
    mov rcx,r15
    call llm_hal_encode
    pop rsi
    sub r15,rax
    shl rax,2
    add rsi,rax

.tr_close:
    test dword [r12+CF_FLAGS],CF_FLAG_QWEN4
    jz .tr_close_q35
    lea rdi,[k_cf_nl]
    mov rdx,r15
    call chat_enc_zstr
    mov rsi,rax
    mov r15,rdx
    jmp .tr_end
.tr_close_q35:
    ; \n</tool_response> (use native special token ID when present in vocab!)
    mov edi,[llm_info_cur+LLM_INFO_TOK_TR_CLOSE]
    test edi,edi
    jz .tr_close_txt
    lea rdi,[k_cf_nl]
    mov rdx,r15
    call chat_enc_zstr
    mov rsi,rax
    mov r15,rdx
    mov edi,[llm_info_cur+LLM_INFO_TOK_TR_CLOSE]
    mov rdx,r15
    call chat_push_tok
    mov rsi,rax
    mov r15,rdx
    jmp .tr_end
.tr_close_txt:
    push rsi
    mov rdi,r12
    mov esi,CF_TR_CLOSE_OFF
    call chat_fam_str
    mov rdi,rax
    pop rsi
    mov rdx,r15
    call chat_enc_zstr
    mov rsi,rax
    mov r15,rdx
.tr_end:

    ; Close user turn (<|im_end|>\n)
    push rsi
    mov rdi,r12
    mov rdx,r15
    call chat_fam_emit_turn_close
    pop rsi
    sub r15,rax
    shl rax,2
    add rsi,rax

    ; Re-open assistant turn (continuing KV!)
    push rsi
    mov rdi,r12
    mov rdx,rsi
    mov esi,ebx
    mov rcx,r15
    call chat_fam_emit_asst_open
    pop rsi
    shl rax,2
    add rsi,rax

    mov rax,rsi
    sub rax,rbp
    shr rax,2
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
