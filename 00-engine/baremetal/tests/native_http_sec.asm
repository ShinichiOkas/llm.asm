; Run the firmware HTTP handler against stdin. TCP writes go to stdout.
bits 64
default rel
global _start
%define QWEN35_ENGINE
%define LLM_INFO_NAME_PTR 0
%define LLM_OPS_SET_JSON 80
%define TH_YOU_FG 0
%macro say 1
%endmacro
%include "net/tcp_layout.inc"

section .text
%define HTTP_HAS_FB 1
%include "net/http_openai.inc"

_start:
    cmp qword [rsp],1
    je .with_token
    mov rsi,[rsp+16]
    cmp byte [rsi],'t'                  ; tools, entropy, or no-token
    je test_tools
    cmp byte [rsi],'e'
    je test_entropy
    cmp byte [rsi],'m'
    je .with_model
    cmp byte [rsi],'b'
    je .with_overflow
    cmp byte [rsi],'s'
    jne .not_s
    cmp byte [rsi+1],'a'                ; "sampling" vs "s0"/"s1"/"s2" screenshot
    je test_sampling
    jmp .with_fb
.not_s:
    cmp byte [rsi],'w'
    je .with_words
    cmp byte [rsi],'r'
    je .with_role
    lea rdi,[fixture_generate_uni]
    cmp byte [rsi],'u'
    je .with_fn
    lea rdi,[fixture_generate_stop_ov]
    cmp byte [rsi],'o'
    je .with_fn
    cmp byte [rsi],'q'
    je .with_echo
    cmp byte [rsi],'j'
    je .with_json_echo
    lea rdi,[fixture_generate_msgs]
    cmp byte [rsi],'x'
    je .with_fn
    lea rdi,[fixture_generate_call]
    cmp byte [rsi],'c'
    je .with_fn
    lea rdi,[fixture_generate_tabs]
    cmp byte [rsi],'z'
    je .with_fn
    jmp .slot
.with_fb:
    ; argv[1] = "s0" (RGBX), "s1" (BGRX), or "s2" (BitMask RGB565-in-32bit),
    ; 2x2 framebuffer with stride=3 so row padding is also exercised.
    mov dword [width],2
    mov dword [height],2
    mov dword [stride],3
    mov qword [fb_size],24
    movzx eax,byte [rsi+1]
    sub eax,'0'
    mov [pixel_format],eax
    cmp eax,0
    je .fb_rgbx
    cmp eax,1
    je .fb_bgrx
    lea rax,[fixture_fb_mask]
    mov [fb],rax
    mov dword [masks],0x0000f800
    mov dword [masks+4],0x000007e0
    mov dword [masks+8],0x0000001f
    jmp .with_token
.fb_rgbx:
    lea rax,[fixture_fb_rgbx]
    mov [fb],rax
    jmp .with_token
.fb_bgrx:
    lea rax,[fixture_fb_bgrx]
    mov [fb],rax
    jmp .with_token
.with_fn:                               ; rdi = the engine stub
    push rdi
    lea rsi,[fixture_token]
    lea rdi,[http_token]
    mov ecx,32
    rep movsb
    pop rdi
    call http_register_engine
    jmp .slot_conn
.with_words:
    lea rsi,[fixture_token]
    lea rdi,[http_token]
    mov ecx,32
    rep movsb
    lea rdi,[fixture_generate_words]
    call http_register_engine
    jmp .slot_conn
.with_role:
    lea rsi,[fixture_token]
    lea rdi,[http_token]
    mov ecx,32
    rep movsb
    lea rdi,[fixture_generate_role]
    call http_register_engine
    jmp .slot_conn
.with_json_echo:
    lea rsi,[fixture_token]
    lea rdi,[http_token]
    mov ecx,32
    rep movsb
    lea rax,[fixture_set_json_stub]
    mov [llm_ops_table+LLM_OPS_SET_JSON],rax
    lea rdi,[fixture_generate_json_flag]
    call http_register_engine
    jmp .slot_conn
.with_model:
    lea rdi,[fixture_model]
    call http_set_model_name
    jmp .with_token
.with_token:
    lea rsi,[fixture_token]
    lea rdi,[http_token]
    mov ecx,32
    rep movsb
.with_overflow:
    lea rsi,[fixture_token]
    lea rdi,[http_token]
    mov ecx,32
    rep movsb
    lea rdi,[fixture_generate_overflow]
    call http_register_engine
    jmp .slot_conn
.with_echo:
    lea rsi,[fixture_token]
    lea rdi,[http_token]
    mov ecx,32
    rep movsb
    lea rdi,[fixture_generate_echo]
    call http_register_engine
    jmp .slot_conn
.slot:
    lea rdi,[fixture_generate]
    call http_register_engine
.slot_conn:
    lea rbx,[net_tcp_conns]
    mov byte [rbx+TCB_STATE],TCP_ESTABLISHED
    lea r12,[rx]
    mov [rbx+TCB_RX_PTR],r12
    xor ebp,ebp
.read:
    xor eax,eax
    xor edi,edi
    lea rsi,[r12+rbp]
    mov edx,TCP_RX_BUF_CAP
    sub edx,ebp
    syscall
    test eax,eax
    js fail
    jz .dispatch
    add ebp,eax
    jmp .read
.dispatch:
    mov [rbx+TCB_RX_LEN],ebp
    mov rdi,rbx
    call http_try_handle
    xor edi,edi
    cmp byte [rx+TCP_RX_BUF_CAP],0xa5
    je exit_process
fail:
    mov edi,1
exit_process:
    mov eax,60
    syscall

test_tools:
    ; Check the production permission gate, including the BSS boot default.
    mov byte [agent_tools_on],1
    xor edi,edi
    call http_tools_allowed
    test eax,eax
    jnz fail
    mov byte [agent_http_tools],1
    call http_tools_allowed
    cmp eax,1
    jne fail
    mov byte [http_req_json],1
    call http_tools_allowed
    test eax,eax
    jnz fail
    mov byte [http_req_json],0
    mov byte [http_req_tc_none],1
    call http_tools_allowed
    test eax,eax
    jnz fail
    mov byte [http_req_tc_none],0
    inc edi
    call http_tools_allowed
    test eax,eax
    jnz fail
    xor edi,edi
    mov byte [agent_tools_on],0
    call http_tools_allowed
    test eax,eax
    jnz fail
    xor edi,edi
    jmp exit_process

; http_apply_sampling / http_restore_sampling against a recording llm_hal_set_sampling.
%macro SAMPLING_REQ 4                   ; temperature milli, top_p milli, top_k, seed given
    mov dword [samp_req+HREQ_TEMP_MILLI],%1
    mov dword [samp_req+HREQ_TOP_P_MILLI],%2
    mov dword [samp_req+HREQ_TOP_K],%3
    mov dword [samp_req+HREQ_SEED_SET],%4
    mov qword [samp_calls],0
    lea rdi,[samp_req]
    call http_apply_sampling
%endmacro
%macro SAMPLING_GOT 3                   ; temperature bits, top_p bits, top_k
    cmp qword [samp_calls],1
    jne fail
    cmp dword [samp_t],%1
    jne fail
    cmp dword [samp_p],%2
    jne fail
    cmp dword [samp_k],%3
    jne fail
%endmacro
test_sampling:
    mov dword [agent_temp_milli],600    ; the console's /temp
    SAMPLING_REQ -1,-1,0,0              ; nothing given: the engine is not touched
    cmp qword [samp_calls],0
    jne fail
    cmp byte [agent_http_sampled],0
    jne fail
    SAMPLING_REQ 700,-1,0,0             ; temperature only: defaults for the rest
    SAMPLING_GOT __?float32?__(0.7),0,0
    cmp qword [samp_seed],0
    jne fail
    cmp byte [agent_http_sampled],1
    jne fail
    SAMPLING_REQ -1,900,40,0            ; no temperature: the console's is kept
    SAMPLING_GOT __?float32?__(0.6),__?float32?__(0.9),40
    SAMPLING_REQ 0,-1,0,0               ; temperature 0 = greedy
    SAMPLING_GOT 0,0,0
    mov byte [http_req_json],1          ; JSON mode: greedy becomes the sampler with top-k 1
    SAMPLING_REQ 0,-1,0,0
    SAMPLING_GOT __?float32?__(1.0),0,1
    SAMPLING_REQ 1500,0,5,0
    SAMPLING_GOT __?float32?__(1.0),0,1
    mov dword [agent_temp_milli],0      ; ... also when greedy is the console's setting
    SAMPLING_REQ -1,-1,0,0
    SAMPLING_GOT __?float32?__(1.0),0,1
    mov dword [agent_temp_milli],600
    SAMPLING_REQ -1,-1,0,0              ; otherwise the sampler is set up as usual
    SAMPLING_GOT __?float32?__(0.6),0,0
    SAMPLING_REQ 700,900,40,0
    SAMPLING_GOT __?float32?__(0.7),__?float32?__(0.9),40
    mov byte [http_req_json],0
    SAMPLING_REQ 1500,0,0,0             ; top_p 0 = greedy whatever the temperature
    SAMPLING_GOT 0,0,0
    mov qword [samp_req+HREQ_SEED],0
    SAMPLING_REQ -1,-1,0,1              ; seed 0 still seeds (nonzero RNG state)
    cmp qword [samp_seed],0
    je fail
    mov r12,[samp_seed]
    mov qword [samp_req+HREQ_SEED],1
    SAMPLING_REQ -1,-1,0,1              ; a different seed, a different state
    cmp qword [samp_seed],0
    je fail
    cmp r12,[samp_seed]
    je fail
    mov qword [samp_calls],0            ; afterwards: console temperature, engine defaults
    call http_restore_sampling
    SAMPLING_GOT __?float32?__(0.6),0,0
    cmp qword [samp_seed],0
    jne fail
    cmp byte [agent_http_sampled],0
    jne fail
    mov qword [samp_calls],0            ; and only once
    call http_restore_sampling
    cmp qword [samp_calls],0
    jne fail
    xor edi,edi
    jmp exit_process

llm_hal_set_sampling:
    inc qword [samp_calls]
    mov [samp_t],edi
    mov [samp_p],esi
    mov [samp_k],edx
    mov [samp_seed],rcx
    ret

; An engine that answers with the sampling fields it was handed:
; "t=<milli> p=<milli> k=<n> s=<0/1> seed=<n>" (4294967295 = not given).
fixture_set_json_stub:
    ret

fixture_generate_json_flag:
    push r12
    push r14
    mov r12,rdi
    mov qword [rsi+HSTAT_PROMPT_TOKS],1
    mov qword [rsi+HSTAT_COMP_TOKS],1
    mov qword [rsi+HSTAT_TPS10],0
    mov qword [rsi+HSTAT_FINISH],0
    lea rdi,[echo_buf]
    lea r14,[rdi+32]
    lea rsi,[k_echo_json]
    call http_buf_puts
    movzx eax,byte [http_req_json]
    call http_buf_u64
    lea rsi,[echo_buf]
    sub rdi,rsi
    mov rdx,[r12+HREQ_CB_CTX]
    xchg rdi,rsi
    call [r12+HREQ_STREAM_CB]
    mov eax,1
    pop r14
    pop r12
    ret

fixture_generate_echo:
    push rbx
    push r12
    push r14
    mov r12,rdi
    mov qword [rsi+HSTAT_PROMPT_TOKS],1
    mov qword [rsi+HSTAT_COMP_TOKS],1
    mov qword [rsi+HSTAT_TPS10],0
    mov qword [rsi+HSTAT_FINISH],0
    lea rdi,[echo_buf]
    lea r14,[rdi+120]
    lea rsi,[k_echo_t]
    call http_buf_puts
    mov eax,[r12+HREQ_TEMP_MILLI]
    call http_buf_u64
    lea rsi,[k_echo_p]
    call http_buf_puts
    mov eax,[r12+HREQ_TOP_P_MILLI]
    call http_buf_u64
    lea rsi,[k_echo_k]
    call http_buf_puts
    mov eax,[r12+HREQ_TOP_K]
    call http_buf_u64
    lea rsi,[k_echo_s]
    call http_buf_puts
    mov eax,[r12+HREQ_SEED_SET]
    call http_buf_u64
    lea rsi,[k_echo_seed]
    call http_buf_puts
    mov rax,[r12+HREQ_SEED]
    call http_buf_u64
    lea rsi,[echo_buf]
    sub rdi,rsi
    mov rdx,[r12+HREQ_CB_CTX]
    xchg rdi,rsi
    call [r12+HREQ_STREAM_CB]
    mov eax,1
    pop r14
    pop r12
    pop rbx
    ret

test_entropy:
    call http_init_token
    cmp byte [http_token],0
    jne .check
    mov edi,77                          ; no hardware RNG available
    jmp exit_process
.check:
    lea rsi,[http_token]
    mov ecx,32
.hex:
    lodsb
    cmp al,'0'
    jb fail
    cmp al,'9'
    jbe .next
    cmp al,'a'
    jb fail
    cmp al,'f'
    ja fail
.next:
    loop .hex
    cmp byte [rsi],0
    jne fail
    ; A second network initialization must preserve the boot token.
    mov r12,[http_token]
    call http_init_token
    cmp r12,[http_token]
    jne fail
    xor edi,edi
    jmp exit_process

fixture_generate:
    mov eax,1
    ret

; Emits 8191 four-byte tokens (32764 B), then a 5-byte token that exceeds HTTP_GEN_BUF_CAP (32768 B).
; Verifies http_buf_token_cb returns 0 on overflow and http_handle_chat emits finish_reason="length".
fixture_generate_overflow:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi                         ; req
    mov r14,rsi                         ; stats
    mov qword [r14+HSTAT_PROMPT_TOKS],1
    mov qword [r14+HSTAT_COMP_TOKS],0
    mov qword [r14+HSTAT_TPS10],0
    mov qword [r14+HSTAT_FINISH],0
    mov ebx,8191
.ov_lp:
    lea rdi,[fixture_tok4]
    mov esi,4
    mov rdx,[r12+HREQ_CB_CTX]
    call [r12+HREQ_STREAM_CB]
    test eax,eax
    jz .ov_stop
    inc qword [r14+HSTAT_COMP_TOKS]
    dec ebx
    jnz .ov_lp
    ; Append 3 bytes ('ab' + 0xE2, lone lead byte of U+20AC) -> len=32767 (fits!)
    lea rdi,[fixture_tok_split]
    mov esi,3
    mov rdx,[r12+HREQ_CB_CTX]
    call [r12+HREQ_STREAM_CB]
    test eax,eax
    jz .ov_stop
    inc qword [r14+HSTAT_COMP_TOKS]
    ; Next 3-byte continuation piece (0x82 0xAC '.') overflows 32768 -> must return 0,
    ; NOT be counted, and trim the incomplete trailing 0xE2 so output is valid UTF-8 (len=32766).
    lea rdi,[fixture_tok_cont]
    mov esi,3
    mov rdx,[r12+HREQ_CB_CTX]
    call [r12+HREQ_STREAM_CB]
    test eax,eax
    jz .ov_stop
    inc qword [r14+HSTAT_COMP_TOKS]
.ov_stop:
    xor eax,eax
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

section .rodata
fixture_tok4:      db 'abcd'
fixture_tok_split: db 'ab', 0xe2
fixture_tok_cont:  db 0x82, 0xac, '.'
section .text

; An engine that answers with the messages as the model would be given them:
; "<role>|<text>\x1e" for each, then "tools=<0/1>".
fixture_generate_msgs:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    mov qword [rsi+HSTAT_PROMPT_TOKS],1
    mov qword [rsi+HSTAT_COMP_TOKS],1
    mov qword [rsi+HSTAT_TPS10],0
    mov qword [rsi+HSTAT_FINISH],0
    mov rbx,[r12+HREQ_MSGS_PTR]
    mov r13,[r12+HREQ_MSG_COUNT]
.m_lp:
    test r13,r13
    jz .m_done
    lea rdi,[echo_buf]
    lea r14,[rdi+120]
    mov rax,[rbx]
    call http_buf_u64
    mov byte [rdi],'|'
    inc rdi
    call .m_send
    mov rdi,[rbx+8]
    mov rsi,[rbx+16]
    mov rdx,[r12+HREQ_CB_CTX]
    call [r12+HREQ_STREAM_CB]
    lea rdi,[echo_buf]
    mov byte [rdi],0x1e
    inc rdi
    call .m_send
    add rbx,24
    dec r13
    jmp .m_lp
.m_done:
    lea rdi,[echo_buf]
    lea r14,[rdi+120]
    lea rsi,[k_echo_tools]
    call http_buf_puts
    movzx eax,byte [http_req_tools]
    call http_buf_u64
    call .m_send
    mov eax,1
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.m_send:                                ; echo_buf up to rdi
    lea rsi,[echo_buf]
    sub rdi,rsi
    xchg rdi,rsi
    mov rdx,[r12+HREQ_CB_CTX]
    jmp [r12+HREQ_STREAM_CB]

; An engine that says "Checking. " and then, when the request carried tools, calls one:
; the call's text is the last message's content. Without tools it stops after the text.
fixture_generate_call:
    push r12
    push r14
    mov r12,rdi
    mov r14,rsi
    mov qword [r14+HSTAT_PROMPT_TOKS],1
    mov qword [r14+HSTAT_COMP_TOKS],1
    mov qword [r14+HSTAT_TPS10],0
    mov qword [r14+HSTAT_FINISH],0
    lea rdi,[k_checking]
    mov esi,10
    mov rdx,[r12+HREQ_CB_CTX]
    call [r12+HREQ_STREAM_CB]
    cmp byte [http_req_tools],0
    je .c_done
    mov rax,[r12+HREQ_MSG_COUNT]
    dec rax
    imul rax,rax,24
    add rax,[r12+HREQ_MSGS_PTR]
    mov rcx,[rax+8]
    mov [http_tc_ptr],rcx
    mov rcx,[rax+16]
    mov [http_tc_len],rcx
    mov qword [r14+HSTAT_FINISH],4
.c_done:
    mov eax,1
    pop r14
    pop r12
    ret

; Emits 32600 tabs + "END" when max_tokens <= 1024 (fits 64 KiB response as "stop"),
; or 32760 tabs when max_tokens > 1024 (exceeds escaped budget -> valid JSON, "length").
fixture_generate_tabs:
    push rbx
    push r12
    push r14
    mov r12,rdi
    mov r14,rsi
    mov qword [r14+HSTAT_PROMPT_TOKS],1
    mov qword [r14+HSTAT_COMP_TOKS],1
    mov qword [r14+HSTAT_TPS10],0
    mov qword [r14+HSTAT_FINISH],0
    mov ebx,8150                        ; 8150 * 4 = 32600 tabs -> 65200 escaped B
    cmp qword [r12+HREQ_MAX_TOKENS],1024
    jbe .t_lp
    mov ebx,8190                        ; 8190 * 4 = 32760 tabs -> 65520 escaped B (overflow)
.t_lp:
    lea rdi,[fixture_4tabs]
    mov esi,4
    mov rdx,[r12+HREQ_CB_CTX]
    call [r12+HREQ_STREAM_CB]
    cmp eax,1
    jne .t_done
    dec ebx
    jnz .t_lp
    cmp qword [r12+HREQ_MAX_TOKENS],1024
    ja .t_done
    lea rdi,[fixture_end3]
    mov esi,3
    mov rdx,[r12+HREQ_CB_CTX]
    call [r12+HREQ_STREAM_CB]
.t_done:
    mov eax,1
    pop r14
    pop r12
    pop rbx
    ret

fixture_generate_words:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r14,rsi
    mov qword [r14+HSTAT_PROMPT_TOKS],3
    mov qword [r14+HSTAT_COMP_TOKS],0
    mov qword [r14+HSTAT_TPS10],0
    mov qword [r14+HSTAT_FINISH],0
    lea rbx,[fixture_words]
.w_lp:
    movzx r13d,byte [rbx]
    test r13d,r13d
    jz .w_done
    lea rdi,[rbx+1]
    mov esi,r13d
    mov rdx,[r12+HREQ_CB_CTX]
    call [r12+HREQ_STREAM_CB]
    lea rbx,[rbx+r13+1]
    test eax,eax
    jz .w_abort
    inc qword [r14+HSTAT_COMP_TOKS]
    cmp eax,1
    je .w_lp
    jmp .w_done
.w_abort:
    mov qword [r14+HSTAT_FINISH],2
.w_done:
    mov eax,1
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

fixture_generate_uni:
    push r12
    push r14
    mov r12,rdi
    mov r14,rsi
    mov qword [r14+HSTAT_PROMPT_TOKS],1
    mov qword [r14+HSTAT_COMP_TOKS],0
    mov qword [r14+HSTAT_TPS10],0
    mov qword [r14+HSTAT_FINISH],0
    lea rdi,[fixture_uni_text]
    mov esi,FIXTURE_UNI_LEN
    mov rdx,[r12+HREQ_CB_CTX]
    call [r12+HREQ_STREAM_CB]
    test eax,eax
    jz .u_done
    inc qword [r14+HSTAT_COMP_TOKS]
.u_done:
    mov eax,1
    pop r14
    pop r12
    ret

; Emits 32767 'x' bytes then "yzA" with stop="ABC": collector rejects "yz" (only 1 byte
; left), so "A" held by the stop filter MUST be discarded and never appended.
fixture_generate_stop_ov:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r14,rsi
    mov qword [r14+HSTAT_PROMPT_TOKS],1
    mov qword [r14+HSTAT_COMP_TOKS],0
    mov qword [r14+HSTAT_TPS10],0
    mov qword [r14+HSTAT_FINISH],0
    mov ebx,8191
.so_lp:
    lea rdi,[fixture_xxxx]
    mov esi,4
    mov rdx,[r12+HREQ_CB_CTX]
    call [r12+HREQ_STREAM_CB]
    cmp eax,1
    jne .so_done
    inc qword [r14+HSTAT_COMP_TOKS]
    dec ebx
    jnz .so_lp
    lea rdi,[fixture_xxxx]
    mov esi,3
    mov rdx,[r12+HREQ_CB_CTX]
    call [r12+HREQ_STREAM_CB]
    cmp eax,1
    jne .so_done
    inc qword [r14+HSTAT_COMP_TOKS]
    lea rdi,[fixture_yza]
    mov esi,3
    mov rdx,[r12+HREQ_CB_CTX]
    call [r12+HREQ_STREAM_CB]
    test eax,eax
    jz .so_done
    inc qword [r14+HSTAT_COMP_TOKS]
.so_done:
    mov eax,1
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

fixture_generate_role:
    push r12
    push r14
    mov r12,rdi
    mov r14,rsi
    mov qword [r14+HSTAT_PROMPT_TOKS],1
    mov qword [r14+HSTAT_COMP_TOKS],1
    mov qword [r14+HSTAT_TPS10],0
    mov qword [r14+HSTAT_FINISH],0
    lea rdi,[role_buf]
    lea r14,[rdi+32]
    lea rsi,[k_role_pfx]
    call http_buf_puts
    mov rax,[r12+HREQ_MSGS_PTR]
    mov rax,[rax]
    call http_buf_u64
    lea rsi,[role_buf]
    sub rdi,rsi
    mov rdx,[r12+HREQ_CB_CTX]
    mov r14,rsi
    mov esi,edi
    mov rdi,r14
    call [r12+HREQ_STREAM_CB]
    mov eax,1
    pop r14
    pop r12
    ret

tcp_send:
    mov eax,1
    mov edi,1
    syscall
    cmp rax,rdx
    jne fail
    mov eax,1
    ret

net_fmt_ip:
    mov rax,'10.0.0.1'
    mov [rdi],rax
    lea rax,[rdi+8]
    mov byte [rax],0
    ret

app_fs_find_web:
    lea rax,[fixture_app]
    mov edx,2
    ret

net_poll_rx_only:
tcp_flush_and_close:
nl:
ui_set_fg:
puts:
print_dec:
emit:
    ret

section .rodata
%include "net/net_data.inc"
%include "net/web_ui.inc"
fixture_token: db '0123456789abcdef0123456789abcdef'
fixture_app: db 'ok'
fixture_model: db 'bmnet-snp-mock',0
fixture_fb_bgrx: dd 0x00112233, 0x00445566, 0xdeadbeef
                 dd 0x00778899, 0x00aabbcc, 0xdeadbeef
fixture_fb_rgbx: dd 0xaa332211, 0xbb665544, 0xdeadbeef
                 dd 0xcc998877, 0xddccbbaa, 0xdeadbeef
fixture_fb_mask: dd 0x0000f800, 0x000007e0, 0xdeadbeef
                 dd 0x0000001f, 0x0000ffff, 0xdeadbeef
k_role_pfx:    db 'r=',0
k_echo_tools:  db 'tools=',0
k_checking:    db 'Checking. '
%macro PIECE 1
    db %%e - %%s
%%s: db %1
%%e:
%endmacro
fixture_words:                          ; "Hello world! STOP and more END tail"
    PIECE 'Hello '
    PIECE 'wor'
    PIECE 'ld! ST'
    PIECE 'OP and'
    PIECE ' more END'
    PIECE ' tail'
    db 0
fixture_uni_text: db 'Hi ',0xf0,0x9f,0x98,0x80,' there'
FIXTURE_UNI_LEN equ $ - fixture_uni_text
fixture_xxxx: db 'xxxx'
fixture_yza:  db 'yzA'
k_echo_t:    db 't=',0
k_echo_p:    db ' p=',0
k_echo_k:    db ' k=',0
k_echo_s:    db ' s=',0
k_echo_seed: db ' seed=',0
k_echo_json: db 'json=',0
fixture_4tabs: db 9,9,9,9
fixture_end3:  db 'END'

section .data
rx: times TCP_RX_BUF_CAP db 0
    db 0xa5

section .bss
role_buf:   resb 64
samp_req:   resq 8
samp_calls: resq 1
samp_seed:  resq 1
samp_t:     resd 1
samp_p:     resd 1
samp_k:     resd 1
echo_buf:   resb 128
%imacro reserve_align 1
    resb (-($-$$)) & (%1-1)
%endmacro
%include "state.inc"
