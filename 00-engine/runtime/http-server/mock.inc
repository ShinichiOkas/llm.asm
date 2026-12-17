; The CPU mock uses the external adapter's real stdin/stdout byte protocol.
; One byte is one mock token. It echoes exactly the rendered prompt, making
; template choice, escaping, partial UTF-8 and cache accounting observable.
section .bss
mock_previous: resb ABI_MAX_PROMPT
mock_prev_len: resq 1
mock_pos: resq 1
mock_id: resq 1
section .text
mock_worker:
    mov esi, ipc_tx
    mov edx, ABI_HEADER
    call mock_read_all
    mov ecx, [ipc_tx+4]
    cmp ecx, ABI_MAX_PROMPT+8
    ja mock_fail
    mov edx, ecx
    mov esi, ipc_tx+ABI_HEADER
    call mock_read_all
    mov eax, [ipc_tx]
    mov r8, [ipc_tx+8]
    mov [ipc_rx+8], r8
    cmp eax, ABI_BEGIN
    je .begin
    cmp r8, [mock_id]
    jne mock_fail
    cmp dword [ipc_tx+4], 0
    jne mock_fail
    cmp eax, ABI_CANCEL
    je .cancel
    cmp eax, ABI_NEXT
    jne mock_fail
    mov rcx, [mock_pos]
    cmp rcx, [mock_prev_len]
    jae .eos
    mov al, [mock_previous+rcx]
    inc qword [mock_pos]
    mov [ipc_rx+ABI_HEADER], al
    mov edx, 1
    mov eax, ABI_TOKEN
    jmp .reply
.cancel:
    mov eax, ABI_ACK
    jmp .closed
.eos:
    mov eax, ABI_END
.closed:
    mov qword [mock_id], 0
    xor edx, edx
    jmp .reply
.begin:
    mov [mock_id], r8
    mov ecx, [ipc_tx+4]
    sub ecx, 8
    jc mock_fail
    mov [ipc_rx+ABI_HEADER], ecx
    mov r10, rcx
    cmp rcx, [mock_prev_len]
    cmova rcx, [mock_prev_len]
    mov edi, mock_previous
    mov esi, ipc_tx+ABI_HEADER+8
    xor eax, eax
.common:
    cmp rax, rcx
    jae .prefix
    mov dl, [rdi+rax]
    cmp dl, [rsi+rax]
    jne .prefix
    inc rax
    jmp .common
.prefix:
    mov [ipc_rx+ABI_HEADER+4], eax
    mov rcx, r10
    mov [mock_prev_len], rcx
    rep movsb
    mov qword [mock_pos], 0
    mov edx, 8
    mov eax, ABI_READY
.reply:
    mov [ipc_rx], eax
    mov [ipc_rx+4], edx
    add edx, ABI_HEADER
    mov esi, ipc_rx
.send:
    mov edi, 1
    mov eax, 1
    syscall
    cmp eax, EINTR
    je .send
    test eax, eax
    jle mock_fail
    add rsi, rax
    sub rdx, rax
    jnz .send
    jmp mock_worker
mock_read_all:
    test edx, edx
    jz .done
.read:
    xor eax, eax
    xor edi, edi
    syscall
    cmp eax, EINTR
    je .read
    test eax, eax
    js mock_fail
    jz .eof
    add rsi, rax
    sub rdx, rax
    jnz .read
.done:
    ret
.eof:
    xor edi, edi
    jmp exit
mock_fail:
    mov edi, 1
    jmp exit
