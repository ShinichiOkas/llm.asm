section .bss
alignb 8
prompt: resb ABI_MAX_PROMPT
prompt_len: resq 1
max_tokens: resd 1
temperature: resd 1
streaming: resd 1
include_usage: resd 1
stop_count: resq 1
stops: resq 4
chat: resd 1
alignb 8
last_query: resq 1
reason_ptr: resq 1
reason_len: resq 1
section .rodata
k_prompt: db 'prompt',0
k_messages: db 'messages',0
k_role: db 'role',0
k_content: db 'content',0
k_reasoning: db 'reasoning_content',0
k_model: db 'model',0
k_max: db 'max_tokens',0
k_temperature: db 'temperature',0
k_stream: db 'stream',0
k_options: db 'stream_options',0
k_usage: db 'include_usage',0
k_stop: db 'stop',0
r_system: db 'system',0
r_user: db 'user',0
r_assistant: db 'assistant',0
ten: dq 10.0
two: dq 2.0
section .text
schedule_request:
    cmp qword [active], 0
    jne .ret
    cmp dword [engine_busy], 0
    jne .ret
    mov edi, clients
    mov rdx, -1
    xor ebx, ebx
.find:
    cmp dword [rdi+Client.state], QUEUED
    jne .next
    mov rcx, [rdi+Client.ticket]
    cmp rcx, rdx
    cmovb rbx, rdi
    cmovb rdx, rcx
.next:
    add rdi, Client_size
    cmp rdi, clients_end
    jb .find
    test rbx, rbx
    jz .ret
    mov [active], rbx
    mov dword [rbx+Client.state], INFERRING
    cmp qword [rbx+Client.route], 4
    sete al
    movzx eax, al
    mov [chat], eax
    mov rdi, [rbx+Client.header]
    lea rdi, [rbx+Client.input+rdi]
    mov rsi, [rbx+Client.body]
    call json_parse
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '{'
    jne .bad
    call parameters
    test eax, eax
    jnz .error
    jmp begin_inference
.bad:
    mov eax, 400
.error:
    call http_error
    jmp schedule_request
.ret:
    ret

%macro getkey 2
    mov rdi, %1
    mov esi, %2
    call field
%endmacro
parameters:
    mov dword [max_tokens], 64
    mov dword [temperature], 0x3f800000
    mov dword [streaming], 0
    mov dword [include_usage], 0
    mov qword [stop_count], 0
    getkey nodes,k_model
    test rax, rax
    jz .max
    cmp byte [rax+J_TYPE], '"'
    jne .bad
    mov rcx, [model_len]
    cmp rcx, [rax+J_LEN]
    jne .model_error
    mov rdi, [rax+J_DATA]
    mov rsi, [model]
    repe cmpsb
    jne .model_error
.max:
    getkey nodes,k_max
    test rax, rax
    jz .temp
    cmp byte [rax+J_TYPE], '#'
    jne .bad
    mov rdi, [rax+J_DATA]
    mov rsi, [rax+J_LEN]
    call unsigned
    test rax, rax
    jz .bad
    cmp rax, MAX_GEN
    ja .bad
    mov [max_tokens], eax
.temp:
    getkey nodes,k_temperature
    test rax, rax
    jz .stream
    cmp byte [rax+J_TYPE], '#'
    jne .bad
    call read_temperature
    jc .bad
    movss [temperature], xmm0
.stream:
    getkey nodes,k_stream
    test rax, rax
    jz .options
    call json_bool
    jc .bad
    mov [streaming], eax
.options:
    getkey nodes,k_options
    test rax, rax
    jz .stop
    cmp byte [rax+J_TYPE], 'n'
    je .stop
    cmp byte [rax+J_TYPE], '{'
    jne .bad
    getkey rax,k_usage
    test rax, rax
    jz .stop
    call json_bool
    jc .bad
    mov [include_usage], eax
.stop:
    getkey nodes,k_stop
    test rax, rax
    jz .input
    cmp byte [rax+J_TYPE], 'n'
    je .input
    cmp byte [rax+J_TYPE], '['
    jne .single_stop
    mov rbp, [rax+J_NEXT]
    lea r12, [rax+J_SIZE]
.stops:
    cmp r12, rbp
    jae .input
    mov rax, r12
    call register_stop
    jc .bad
    mov r12, [r12+J_NEXT]
    jmp .stops
.single_stop:
    call register_stop
    jc .bad
.input:
    cmp dword [chat], 0
    jne .chat
    getkey nodes,k_prompt
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '"'
    jne .bad
    mov rsi, [rax+J_DATA]
    mov rcx, [rax+J_LEN]
    mov edi, prompt
    rep movsb
    jmp .rendered
.chat:
    getkey nodes,k_messages
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '['
    jne .bad
    mov rbp, [rax+J_NEXT]
    lea r12, [rax+J_SIZE]
    cmp r12, rbp
    jae .bad
    cmp dword [template_id], 1
    jne .render
    mov qword [last_query], -1
    mov r13, r12
.query:
    cmp byte [r13+J_TYPE], '{'
    jne .bad
    getkey r13,k_role
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '"'
    jne .bad
    mov rsi, [rax+J_DATA]
    cmp qword [rax+J_LEN], 4
    jne .next_query
    cmp dword [rsi], 'user'
    jne .next_query
    mov [last_query], r13
.next_query:
    mov r13, [r13+J_NEXT]
    cmp r13, rbp
    jb .query
.render:
    mov edi, prompt
    cmp dword [template_id], 2
    jne .message
    put '<|begin_of_text|>'
.message:
    mov r13, rdi
    cmp byte [r12+J_TYPE], '{'
    jne .bad
    getkey r12,k_role
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '"'
    jne .bad
    mov r14, rax
%macro role 1
    mov rsi, [r14+J_DATA]
    mov rcx, [r14+J_LEN]
    mov edi, %1
    call equal_bytes
    je .role_ok
%endmacro
    role r_system
    role r_user
    role r_assistant
    jmp .bad
.role_ok:
    getkey r12,k_content
    test rax, rax
    jz .bad
    cmp byte [rax+J_TYPE], '"'
    jne .bad
    mov r15, rax
    mov rdi, r13
    add rdi, [rax+J_LEN]
    add rdi, 160                      ; role + punctuation + assistant suffix
    cmp rdi, prompt+ABI_MAX_PROMPT
    ja .large
    mov rdi, r13
    cmp dword [template_id], 2
    je .llama
    put '<|im_start|>'
    call copy_role
    mov al, 10
    stosb
    mov rsi, [r15+J_DATA]
    mov rcx, [r15+J_LEN]
    cmp dword [template_id], 1
    jne .chatml_body
    cmp qword [r14+J_LEN], 9          ; only "assistant" has length nine
    jne .chatml_body
    call qwen_assistant
    jc .large
.chatml_body:
    rep movsb
    put '<|im_end|>',10
    jmp .next
.llama:
    put '<|start_header_id|>'
    call copy_role
    put '<|end_header_id|>',10,10
    mov rsi, [r15+J_DATA]
    mov rcx, [r15+J_LEN]
.left:
    test rcx, rcx
    jz .copied
    call template_space
    test eax, eax
    jz .right
    add rsi, rax
    sub rcx, rax
    jmp .left
.right:
    test rcx, rcx
    jz .copied
    mov r10, rsi
    lea rsi, [rsi+rcx-1]
.lead:
    mov al, [rsi]
    and al, 0xc0
    cmp al, 0x80
    jne .last_char
    dec rsi
    jmp .lead
.last_char:
    call template_space
    mov rsi, r10
    test eax, eax
    jz .copy
    sub rcx, rax
    jmp .right
.copy:
    rep movsb
.copied:
    put '<|eot_id|>'
.next:
    mov r12, [r12+J_NEXT]
    cmp r12, rbp
    jb .message
    cmp dword [template_id], 2
    je .llama_suffix
    put '<|im_start|>assistant',10
    cmp dword [template_id], 1
    jne .rendered
    put '<think>',10,10,'</think>',10,10
    jmp .rendered
.llama_suffix:
    put '<|start_header_id|>assistant<|end_header_id|>',10,10
.rendered:
    sub rdi, prompt
    mov [prompt_len], rdi
    xor eax, eax
    ret
.bad:
    mov eax, 400
    ret
.large:
    mov eax, 413
    ret
.model_error:
    mov eax, 1004                      ; model_not_found (HTTP 404)
    ret
copy_role:
    mov rsi, [r14+J_DATA]
    mov rcx, [r14+J_LEN]
    rep movsb
    ret
template_space:
    ; Width of Unicode whitespace at a validated scalar boundary, including
    ; the ASCII separators stripped by the Llama template's Jinja trim filter.
    movzx edx, byte [rsi]
    mov eax, 1
    cmp edx, 32
    ja .utf8
    cmp edx, 28
    jae .ret
    sub edx, 9
    cmp edx, 4
    jbe .ret
    jmp .no
.utf8:
    cmp edx, 0xc2
    jne .three
    mov eax, 2
    cmp byte [rsi+1], 0x85
    je .ret
    cmp byte [rsi+1], 0xa0
    je .ret
    jmp .no
.three:
    mov eax, 3
    cmp edx, 0xe1
    jne .general
    cmp word [rsi+1], 0x809a          ; U+1680
    je .ret
    jmp .no
.general:
    cmp edx, 0xe3
    jne .punct
    cmp word [rsi+1], 0x8080          ; U+3000
    je .ret
    jmp .no
.punct:
    cmp edx, 0xe2
    jne .no
    cmp word [rsi+1], 0x9f81          ; U+205F
    je .ret
    cmp byte [rsi+1], 0x80
    jne .no
    movzx edx, byte [rsi+2]
    cmp edx, 0x8a                     ; U+2000..U+200A
    jbe .ret
    cmp edx, 0xa8
    je .ret
    cmp edx, 0xa9
    je .ret
    cmp edx, 0xaf
    je .ret
.no:
    xor eax, eax
.ret:
    ret

; Text-only Qwen3 template. Drop reasoning from previous turns and preserve
; it for assistant messages following the latest user query. The public
; OpenAI fields and the inline <think> form use the same rendering path.
qwen_assistant:
    push rdi
    getkey r12,k_reasoning
    pop rdi
    mov rsi, [r15+J_DATA]
    mov rcx, [r15+J_LEN]
    mov qword [reason_len], 0
    test rax, rax
    jz .inline
    cmp byte [rax+J_TYPE], '"'
    jne .inline
    mov rdx, [rax+J_DATA]
    mov [reason_ptr], rdx
    mov rdx, [rax+J_LEN]
    mov [reason_len], rdx
    jmp .format
.inline:
    mov r8, rsi
    lea r9, [rsi+rcx]
    xor r10d, r10d
    mov r11, '</think>'
.scan_close:
    lea rax, [r8+8]
    cmp rax, r9
    ja .scanned
    cmp [r8], r11
    jne .next_close
    test r10, r10
    cmovz r10, r8                     ; reasoning ends at first closing tag
    mov rsi, rax                      ; content begins after the last one
.next_close:
    inc r8
    jmp .scan_close
.scanned:
    test r10, r10
    jz .format
    mov r8, [r15+J_DATA]
    mov [reason_ptr], r8
.scan_open:
    lea rax, [r8+7]
    cmp rax, r10
    ja .reason
    cmp dword [r8], '<thi'
    jne .next_open
    cmp word [r8+4], 'nk'
    jne .next_open
    cmp byte [r8+6], '>'
    jne .next_open
    mov [reason_ptr], rax
.next_open:
    inc r8
    jmp .scan_open
.reason:
    mov rcx, r9
    sub rcx, rsi
    sub r10, [reason_ptr]
    mov [reason_len], r10
    call .strip_content
.format:
    cmp r12, [last_query]
    jbe .ok
    mov rax, [r12+J_NEXT]
    cmp rax, rbp
    je .wrap
    cmp qword [reason_len], 0
    je .ok
.wrap:
    mov rax, [reason_len]
    add rax, rdi
    add rax, rcx
    add rax, 128
    cmp rax, prompt+ABI_MAX_PROMPT
    ja .large
    call .strip_content
    push rsi
    push rcx
    put '<think>',10
    mov rsi, [reason_ptr]
    mov rcx, [reason_len]
    call .strip_content
.rstrip:
    test rcx, rcx
    jz .wrapped
    cmp byte [rsi+rcx-1], 10
    jne .wrapped
    dec rcx
    jmp .rstrip
.wrapped:
    rep movsb
    put 10,'</think>',10,10
    pop rcx
    pop rsi
.ok:
    clc
    ret
.large:
    stc
    ret
.strip_content:
    test rcx, rcx
    jz .ret
    cmp byte [rsi], 10
    jne .ret
    inc rsi
    dec rcx
    jmp .strip_content
.ret:
    ret
json_bool:
    mov dl, [rax+J_TYPE]
    cmp dl, 't'
    je .yes
    cmp dl, 'f'
    jne .bad
    xor eax, eax
    ret
.yes:
    mov eax, 1
    clc
    ret
.bad:
    stc
    ret
register_stop:
    cmp byte [rax+J_TYPE], '"'
    jne json_bool.bad
    cmp qword [rax+J_LEN], 0
    je json_bool.bad
    cmp qword [rax+J_LEN], 256
    ja json_bool.bad
    mov rcx, [stop_count]
    cmp ecx, 4
    jae json_bool.bad
    mov [stops+rcx*8], rax
    inc qword [stop_count]
    clc
    ret

; JSON grammar is already validated. Retain 16 significant digits and track
; decimal shifts separately so long mantissas/exponents cannot overflow.
read_temperature:
    mov rsi, [rax+J_DATA]
    mov rcx, [rax+J_LEN]
    lea rdi, [rsi+rcx]
    xor r8d, r8d                      ; decimal power
    xor r9d, r9d                      ; significant digits retained
    xor r10d, r10d                    ; in fraction
    xor edx, edx                      ; significand
    xor r11d, r11d                    ; negative
    cmp byte [rsi], '-'
    jne .digits
    inc rsi
    inc r11d
.digits:
    cmp rsi, rdi
    jae .convert
    lodsb
    cmp al, '.'
    je .dot
    or al, 32
    cmp al, 'e'
    je .power
    sub al, '0'
    movzx eax, al
    cmp r9d, 16
    jae .extra
    imul rdx, 10
    add rdx, rax
    test rdx, rdx
    jz .shift
    inc r9d
.shift:
    sub r8d, r10d
    jmp .digits
.extra:
    inc r8d
    jmp .shift
.dot:
    mov r10d, 1
    jmp .digits
.power:
    xor ecx, ecx
    mov r10d, 1
    cmp byte [rsi], '-'
    jne .plus
    neg r10d
    inc rsi
    jmp .ex
.plus:
    cmp byte [rsi], '+'
    jne .ex
    inc rsi
.ex:
    cmp rsi, rdi
    jae .apply
    lodsb
    sub al, '0'
    movzx eax, al
    cmp ecx, 1000000
    jae .ex
    imul ecx, 10
    add ecx, eax
    jmp .ex
.apply:
    imul ecx, r10d
    add r8d, ecx
.convert:
    pxor xmm0, xmm0
    test rdx, rdx
    jz .ok
    test r11d, r11d
    jnz .bad
    cmp r8d, -64
    jl .ok
    cmp r8d, 1
    jg .bad
    cvtsi2sd xmm0, rdx
    test r8d, r8d
    js .div
    jz .range
    mulsd xmm0, [ten]
    jmp .range
.div:
    divsd xmm0, [ten]
    inc r8d
    jnz .div
.range:
    ucomisd xmm0, [two]
    ja .bad
.ok:
    cvtsd2ss xmm0, xmm0
    clc
    ret
.bad:
    stc
    ret
