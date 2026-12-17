section .rodata
h_host: db 'host',0
h_length: db 'content-length',0
h_transfer: db 'transfer-encoding',0
h_expect: db 'expect',0
h_connection: db 'connection',0
v_close: db 'close',0
v_chunked: db 'chunked',0
v_continue: db '100-continue',0
continue_line: db 'HTTP/1.1 100 Continue',13,10,13,10
continue_end:
get_method: db 'GET',0
post_method: db 'POST',0
p_health: db '/health',0
p_models: db '/v1/models',0
p_metrics: db '/metrics',0
p_chat: db '/v1/chat/completions',0
p_text: db '/v1/completions',0
http_version: db 'HTTP/1.1',0
routes: dq p_health,p_models,p_metrics,p_chat,p_text
section .text
; rsi span, rcx length, rdi constant. Predicates return ZF for equality.
equal_bytes:
    test rcx, rcx
    jz .end
    lodsb
    cmp byte [rdi], 0
    je .no
    scasb
    jne .ret
    dec rcx
    jmp equal_bytes
.end:
    cmp byte [rdi], 0
.ret:
    ret
.no:
    or eax, 1
    ret
equal_header:
    test rcx, rcx
    jz .end
    lodsb
    cmp al, 'A'
    jb .cmp
    cmp al, 'Z'
    ja .cmp
    add al, 32
.cmp:
    cmp byte [rdi], 0
    je equal_bytes.no
    scasb
    jne .ret
    dec rcx
    jmp equal_header
.end:
    cmp byte [rdi], 0
.ret:
    ret

read_request:
    mov rdx, INPUT_MAX
    mov rsi, [rbx+Client.received]
    sub rdx, rsi
    jz too_large
    lea rsi, [rbx+Client.input+rsi]
    mov edi, [rbx+Client.fd]
    xor eax, eax
    syscall
    cmp rax, EAGAIN
    je .ret
    cmp rax, EINTR
    je read_request
    test rax, rax
    js close_client
    jnz .read
    cmp qword [rbx+Client.received], 0
    jne bad_request
    jmp close_client
.read:
    add [rbx+Client.received], rax
    mov rax, [now]
    mov [rbx+Client.touched], rax
.buffered:
    cmp qword [rbx+Client.header], 0
    jne .body
    mov rcx, [rbx+Client.scan]
    mov rdx, [rbx+Client.received]
    sub rdx, 3
    js .ret
.scan:
    cmp rcx, HEADER_MAX-4
    ja too_large
    cmp rcx, rdx
    jae .save
    cmp dword [rbx+Client.input+rcx], 0x0a0d0a0d
    je .headers
    inc rcx
    jmp .scan
.save:
    mov [rbx+Client.scan], rcx
.ret:
    ret
.headers:
    add rcx, 4
    mov [rbx+Client.header], rcx
    call parse_headers
    test eax, eax
    jnz http_error
.body:
    cmp dword [rbx+Client.chunk_state], 0
    je .length
    call decode_chunks
    test eax, eax
    js bad_request
    jz .incomplete
    jmp .complete
.length:
    mov rcx, [rbx+Client.received]
    sub rcx, [rbx+Client.header]
    cmp rcx, [rbx+Client.body]
    jb .incomplete
.complete:
    inc qword [requests]
    mov eax, [rbx+Client.route]
    cmp eax, 4
    jae .queue
    jmp get_response
.incomplete:
    cmp dword [rbx+Client.expect], 0
    je .ret
    mov dword [rbx+Client.expect], 0
    mov esi, continue_line
    mov edi, continue_end
    mov eax, SEND_CONTINUE
    jmp queue_bytes
.queue:
    inc qword [ticket]
    mov rax, [ticket]
    mov [rbx+Client.ticket], rax
    mov dword [rbx+Client.state], QUEUED
    jmp rearm

; r12 cursor, r13 header end. Delimiters must occur in the counted range.
parse_headers:
    mov qword [rbx+Client.route], 0
    lea r12, [rbx+Client.input]
    mov r13, [rbx+Client.header]
    add r13, r12
    mov rsi, r12
.method:
    cmp r12, r13
    jae .bad
    mov al, [r12]
    inc r12
    cmp al, ' '
    je .method_end
    cmp al, 'A'
    jb .bad
    cmp al, 'Z'
    ja .bad
    jmp .method
.method_end:
    mov r14, rsi
    mov rcx, r12
    sub rcx, rsi
    dec rcx
    jz .bad
    mov rbp, rcx
    mov edi, get_method
    call equal_bytes
    mov r15d, 1
    je .path
    mov rsi, r14
    mov rcx, rbp
    mov edi, post_method
    call equal_bytes
    mov r15d, 2
    jne .method_error
.path:
    mov r14, r12
    cmp byte [r12], '/'
    jne .bad
.path_loop:
    cmp r12, r13
    jae .bad
    mov al, [r12]
    inc r12
    cmp al, ' '
    je .path_end
    cmp al, 33
    jb .bad
    cmp al, 127
    jae .bad
    jmp .path_loop
.path_end:
    mov rbp, r12
    sub rbp, r14
    dec rbp
    xor r10d, r10d
.match:
    mov rsi, r14
    mov rcx, rbp
    mov rdi, [routes+r10*8]
    inc r10d
    call equal_bytes
    je .matched
    cmp r10d, 5
    jb .match
    mov eax, 404
    ret
.matched:
    mov [rbx+Client.route], r10
    cmp r10d, 4
    setae al
    movzx eax, al
    inc eax
    cmp eax, r15d
    jne .method_error
    mov rsi, r12
    call crlf
    jc .bad
    mov rcx, rax
    sub rcx, r12
    lea r12, [rax+2]
    mov edi, http_version
    call equal_bytes
    jne .bad
    mov qword [rbx+Client.body], 0
    mov dword [rbx+Client.chunk_state], 0
    mov dword [rbx+Client.expect], 0
    mov dword [rbx+Client.keep], 1
    xor r15d, r15d                    ; seen Host, Length, Transfer
.header:
    cmp word [r12], 0x0a0d
    je .done
    mov r14, r12
.name:
    cmp r12, r13
    jae .bad
    mov al, [r12]
    cmp al, ':'
    je .colon
    call token_char
    jc .bad
    inc r12
    jmp .name
.colon:
    mov rbp, r12
    sub rbp, r14
    jz .bad
    lea rsi, [r12+1]
    call crlf
    jc .bad
    lea r12, [rax+2]
.trim_l:
    cmp rsi, rax
    jae .trimmed
    cmp byte [rsi], ' '
    je .left
    cmp byte [rsi], 9
    jne .trim_r
.left:
    inc rsi
    jmp .trim_l
.trim_r:
    cmp rax, rsi
    jbe .trimmed
    cmp byte [rax-1], ' '
    je .right
    cmp byte [rax-1], 9
    jne .trimmed
.right:
    dec rax
    jmp .trim_r
.trimmed:
    mov r8, rsi
    mov r9, rax
    sub r9, rsi
%macro header_is 2
    mov rcx, rbp
    mov rsi, r14
    mov edi, %1
    call equal_header
    je %2
%endmacro
    header_is h_host,.host
    header_is h_length,.length
    header_is h_transfer,.chunked
    header_is h_expect,.expect
    header_is h_connection,.connection
    jmp .header
.connection:
    lea r10, [r8+r9]
.conn_token:
    cmp r8, r10
    jae .header
    cmp byte [r8], ','
    je .separator
    cmp byte [r8], ' '
    je .separator
    cmp byte [r8], 9
    jne .conn_word
.separator:
    inc r8
    jmp .conn_token
.conn_word:
    mov rsi, r8
.conn_scan:
    cmp r8, r10
    jae .conn_match
    mov al, [r8]
    call token_char
    jc .conn_end
    inc r8
    jmp .conn_scan
.conn_end:
    cmp r8, rsi
    je .bad
.conn_match:
    mov rcx, r8
    sub rcx, rsi
    mov edi, v_close
    call equal_header
    jne .conn_token
    mov dword [rbx+Client.keep], 0
    jmp .conn_token
.host:
    bts r15d, 0
    jc .bad
    test r9, r9
    jz .bad
    jmp .header
.length:
    test r15d, 6
    jnz .bad
    or r15d, 2
    mov rdi, r8
    mov rsi, r9
    call unsigned
    test rax, rax
    js .bad
    cmp rax, BODY_MAX
    ja .large
    mov [rbx+Client.body], rax
    jmp .header
.chunked:
    test r15d, 6
    jnz .bad
    or r15d, 4
    mov rcx, r9
    mov rsi, r8
    mov edi, v_chunked
    call equal_header
    jne .bad
    mov dword [rbx+Client.chunk_state], 1
    mov rax, [rbx+Client.header]
    mov [rbx+Client.chunk_src], rax
    mov [rbx+Client.chunk_dst], rax
    jmp .header
.expect:
    mov rcx, r9
    mov rsi, r8
    mov edi, v_continue
    call equal_header
    jne .expect_error
    mov dword [rbx+Client.expect], 1
    jmp .header
.done:
    test r15d, 1
    jz .bad
    cmp qword [rbx+Client.route], 4
    jb .ok
    test r15d, 6
    jz .missing
.ok:
    xor eax, eax
    ret
.bad:
    mov eax, 400
    ret
.method_error:
    mov eax, 405
    ret
.large:
    mov eax, 413
    ret
.missing:
    mov eax, 411
    ret
.expect_error:
    mov eax, 417
    ret

; Find CRLF without accepting control bytes in the preceding header value.
crlf:
    mov rax, rsi
.scan:
    lea rcx, [rax+1]
    cmp rcx, r13
    jae .bad
    mov dl, [rax]
    cmp dl, 13
    je .end
    cmp dl, 9
    je .next
    cmp dl, 32
    jb .bad
    cmp dl, 127
    je .bad
.next:
    inc rax
    jmp .scan
.end:
    cmp byte [rcx], 10
    jne .bad
    clc
    ret
.bad:
    stc
    ret
token_char:
    cmp al, '0'
    jb .punct
    cmp al, '9'
    jbe .yes
    mov dl, al
    or dl, 32
    cmp dl, 'a'
    jb .punct
    cmp dl, 'z'
    jbe .yes
.punct:
    mov edx, token_punct
.find:
    cmp byte [rdx], 0
    je .no
    cmp al, [rdx]
    je .yes
    inc rdx
    jmp .find
.yes:
    clc
    ret
.no:
    stc
    ret
section .rodata
token_punct: db "!#$%&'*+-.^_","~",124,96,0
section .text
; Compact chunk data in place as it arrives, dropping processed framing to
; leave input space even for a body made entirely of tiny chunks.
decode_chunks:
    lea rbp, [rbx+Client.input]
    mov r12, [rbx+Client.chunk_src]
    add r12, rbp
    mov rdi, [rbx+Client.chunk_dst]
    add rdi, rbp
    mov r13, [rbx+Client.received]
    add r13, rbp
.loop:
    cmp dword [rbx+Client.chunk_state], 2
    je .data
    cmp dword [rbx+Client.chunk_state], 3
    je .delimiter
    mov rsi, r12
    call crlf
    jc .need_line
    mov r14, rax
    mov rsi, r12
    lea r12, [rax+2]
    cmp dword [rbx+Client.chunk_state], 4
    je .trailer
    xor r8d, r8d
    cmp rsi, r14
    je .bad
    cmp byte [rsi], ';'
    je .bad
.hex:
    cmp rsi, r14
    jae .size
    lodsb
    cmp al, ';'
    je .size
    movzx eax, al
    sub eax, '0'
    cmp eax, 9
    jbe .digit
    or eax, 32
    sub eax, 'a'-'0'
    cmp eax, 5
    ja .bad
    add eax, 10
.digit:
    shl r8, 4
    add r8, rax
    cmp r8, BODY_MAX
    ja .bad
    jmp .hex
.size:
    mov [rbx+Client.chunk_left], r8
    test r8, r8
    jz .trailers
    lea rax, [rdi+r8]
    sub rax, rbp
    sub rax, [rbx+Client.header]
    cmp rax, BODY_MAX
    ja .bad
    mov dword [rbx+Client.chunk_state], 2
.data:
    mov rcx, r13
    sub rcx, r12
    cmp rcx, [rbx+Client.chunk_left]
    cmova rcx, [rbx+Client.chunk_left]
    sub [rbx+Client.chunk_left], rcx
    mov rsi, r12
    rep movsb
    mov r12, rsi
    cmp qword [rbx+Client.chunk_left], 0
    jne .need
    mov dword [rbx+Client.chunk_state], 3
.delimiter:
    lea rax, [r12+2]
    cmp rax, r13
    ja .need
    cmp word [r12], 0x0a0d
    jne .bad
    mov r12, rax
    mov dword [rbx+Client.chunk_state], 1
    jmp .loop
.trailers:
    mov dword [rbx+Client.chunk_state], 4
    jmp .loop
.trailer:
    cmp rsi, r14
    je .done
    cmp byte [rsi], ':'
    je .bad
.trailer_name:
    cmp rsi, r14
    jae .bad
    lodsb
    cmp al, ':'
    je .loop
    call token_char
    jc .bad
    jmp .trailer_name
.done:
    mov rax, rdi
    sub rax, rbp
    sub rax, [rbx+Client.header]
    mov [rbx+Client.body], rax
    mov rsi, r12
    mov rcx, r13
    sub rcx, rsi
    rep movsb                          ; preserve following pipelined request
    sub rdi, rbp
    mov [rbx+Client.received], rdi
    mov eax, 1
    ret
.need_line:
    mov rcx, r13
    sub rcx, r12
    cmp rcx, HEADER_MAX
    ja .bad
    ; A complete invalid line cannot become valid by appending more bytes.
    mov rsi, r12
.validate:
    cmp rsi, r13
    jae .need
    lodsb
    cmp al, 13
    jne .other
    cmp rsi, r13
    jne .bad
    jmp .need
.other:
    cmp al, 9
    je .validate
    cmp al, 32
    jb .bad
    cmp al, 127
    je .bad
    jmp .validate
.need:
    mov rax, rdi
    sub rax, rbp
    mov [rbx+Client.chunk_src], rax
    mov [rbx+Client.chunk_dst], rax
    mov rsi, r12
    mov rcx, r13
    sub rcx, rsi
    rep movsb
    sub rdi, rbp
    mov [rbx+Client.received], rdi
    xor eax, eax
    ret
.bad:
    mov eax, -1
    ret
