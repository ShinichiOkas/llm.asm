; tests/fuzz/http_shim.asm -- host fuzz shim for the bare-metal HTTP :8080 handler.
; Assembles the REAL net/http_openai.inc (same include pattern as tests/native_http_sec.asm
; from PR #157) and stubs the NIC / TCP transmit / console so http_try_handle() can be driven
; from libFuzzer. No code is copied out of the engine: the parser under test is the shipped one.
bits 64
default rel
global http_fuzz_init, http_fuzz_run
global http_req_msg_count, http_req_max_tokens, http_msg_text_cur, http_msg_text_buf
%define QWEN35_ENGINE
%define LLM_INFO_NAME_PTR  0      ; offsets mirror hal/llm_ops.inc (LLM_INFO_SIZE=128)
%define LLM_OPS_SET_JSON   80
%define LLM_INFO_ARCH_PTR  8
%define LLM_INFO_CTX_POS   16
%define LLM_INFO_CTX_MAX   24
%define LLM_INFO_N_LAYERS  32
%define LLM_INFO_SHORT_PTR 72
%define TH_YOU_FG 0
%macro say 1
%endmacro
%include "net/tcp_layout.inc"

section .text
%define HTTP_HAS_FB 1
%include "net/http_openai.inc"

; void http_fuzz_init(void) -- preset a fixed bearer token and register the fixture engine.
; Call once before the first http_fuzz_run.
http_fuzz_init:
    lea rsi,[fixture_token]
    lea rdi,[http_token]
    mov ecx,32
    rep movsb
    lea rdi,[fixture_generate]
    call http_register_engine
    ; Populate llm_info_cur the way model-load does on the real appliance, so the
    ; response builders have non-null name/arch/short strings and sane context sizes.
    lea rax,[fixture_name]
    mov [llm_info_cur+LLM_INFO_NAME_PTR],rax
    lea rax,[fixture_arch]
    mov [llm_info_cur+LLM_INFO_ARCH_PTR],rax
    lea rax,[fixture_short]
    mov [llm_info_cur+LLM_INFO_SHORT_PTR],rax
    mov qword [llm_info_cur+LLM_INFO_CTX_POS],0
    mov qword [llm_info_cur+LLM_INFO_CTX_MAX],4096
    mov qword [llm_info_cur+LLM_INFO_N_LAYERS],1
    ret

; void http_fuzz_run(const void* buf /rdi/, unsigned long len /rsi/)
; buf points at a caller-owned guarded region: len input bytes, zero-filled to
; TCP_RX_BUF_CAP, with a PROT_NONE guard page immediately after TCP_RX_BUF_CAP.
http_fuzz_run:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r14, rdi                        ; buf
    mov r15, rsi                        ; len
    ; reset the chat-parser output state so each input is checked independently
    mov qword [http_req_max_tokens],1024
    mov qword [http_req_msg_count],0
    lea rax,[http_msg_text_buf]
    mov [http_msg_text_cur],rax
    ; zero TCB slot 0, then arm it as an established connection with the input as RX data
    lea rbx,[net_tcp_conns]
    mov rdi, rbx
    xor eax,eax
    mov ecx, TCP_TCB_SIZE
    rep stosb
    mov byte [rbx+TCB_STATE], TCP_ESTABLISHED
    mov [rbx+TCB_RX_PTR], r14
    mov dword [rbx+TCB_RX_LEN], r15d
    mov rdi, rbx
    call http_try_handle
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ---- stubs: no console / NIC / real TCP transmit during fuzzing ----
tcp_send:
    mov eax,1
    ret
fixture_generate:
    mov eax,1
    ret
net_fmt_ip:
    mov rax,'10.0.0.1'
    mov [rdi],rax
    lea rax,[rdi+8]                     ; return end-of-string ptr (caller appends ":8080")
    mov byte [rax],0
    ret
app_fs_find_web:
    lea rax,[fixture_app]
    mov edx,2
    ret
llm_hal_set_sampling:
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
fixture_name:  db 'fuzz-model',0
fixture_arch:  db 'qwen3',0
fixture_short: db 'Fuzz',0
fixture_app:   db 'ok'

section .bss
%imacro reserve_align 1
    resb (-($-$$)) & (%1-1)
%endmacro
%include "state.inc"
