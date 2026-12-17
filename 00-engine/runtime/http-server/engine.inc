; Parent side of the pull protocol. Only one frame is in flight. stdin/stdout
; pipes have independent epoll registrations, and no GPU or engine code runs
; in the HTTP event loop. A disconnected request is drained before CANCEL.
section .bss
alignb 8
to_engine: resd 2
from_engine: resd 2
child_pid: resq 1
parent_pid: resq 1
child_argv: resq 20
engine_extra_args: resq 16
engine_extra_count: resq 1
child_env: resq 1
engine_busy: resd 1
outstanding: resd 1
sse_started: resd 1
write_armed: resd 1
current_id: resq 1
rx_count: resq 1
tx_offset: resq 1
tx_size: resq 1
ipc_tx: resb ABI_HEADER+8+ABI_MAX_PROMPT
ipc_rx: resb ABI_HEADER+ABI_MAX_PIECE
section .rodata
shutdown_action: dq shutdown_signal,0x04000000,sigreturn,0
reap_delay: dq 0,20000000
section .text
engine_start:
    mov eax, 39
    syscall
    mov [parent_pid], rax
    mov eax, 293                       ; pipe2(O_CLOEXEC)
    mov edi, to_engine
    mov esi, 0x80000
    syscall
    test eax, eax
    js fatal
    mov eax, 293
    mov edi, from_engine
    syscall
    test eax, eax
    js fatal
    mov eax, 57
    syscall
    test eax, eax
    js fatal
    jz engine_child
    mov [child_pid], rax
    mov eax, 3
    mov edi, [to_engine]
    syscall
    mov eax, 3
    mov edi, [from_engine+4]
    syscall
    mov edi, [to_engine+4]
    call nonblock_pipe
    mov edi, [from_engine]
    call nonblock_pipe
    mov esi, 1
    mov edx, [from_engine]
    mov ecx, EPOLLIN
    mov r8d, 1
    call epoll_change
    mov esi, 1
    mov edx, [to_engine+4]
    xor ecx, ecx
    mov r8d, 2
    call epoll_change
    mov eax, 13
    mov edi, 15
    mov esi, shutdown_action
    xor edx, edx
    mov r10d, 8
    syscall
    mov eax, 13
    mov edi, 2
    syscall
    ret
nonblock_pipe:
    mov eax, 72
    mov esi, 4                        ; F_SETFL
    mov edx, 0x800
    syscall
    test eax, eax
    js fatal
    ret
engine_child:
    mov eax, 157                      ; PR_SET_PDEATHSIG, also covers SIGKILL
    mov edi, 1
    mov esi, 9
    syscall
    mov eax, 110
    syscall
    cmp rax, [parent_pid]
    jne .fail
    mov eax, 33
    mov edi, [to_engine]
    xor esi, esi
    syscall
    test eax, eax
    js .fail
    mov eax, 33
    mov edi, [from_engine+4]
    mov esi, 1
    syscall
    test eax, eax
    js .fail
%macro close_fd 1
    mov edi, [%1]
    cmp edi, 2
    jbe %%done
    mov eax, 3
    syscall
%%done:
%endmacro
    close_fd to_engine
    close_fd to_engine+4
    close_fd from_engine
    close_fd from_engine+4
    close_fd listener
    close_fd epfd
    cmp dword [is_mock], 0
    jne mock_worker
    mov rdi, [engine_path]
    mov [child_argv], rdi
    mov qword [child_argv+8], opt_model
    mov rax, [model]
    mov [child_argv+16], rax
    xor ecx, ecx
    mov r8, [engine_extra_count]
.extra_lp:
    cmp rcx, r8
    jae .extra_done
    mov rax, [engine_extra_args+rcx*8]
    mov [child_argv+24+rcx*8], rax
    inc rcx
    jmp .extra_lp
.extra_done:
    mov qword [child_argv+24+rcx*8], 0
    mov esi, child_argv
    mov rdx, [child_env]
    mov eax, 59
    syscall
.fail:
    mov edi, 1
    jmp exit
sigreturn:
    mov eax, 15
    syscall
shutdown_signal:
    xor edi, edi
    jmp exit
stop_child:
    cmp qword [child_pid], 0
    jz .ret
    ; Let adapters observe EOF and release resident resources. A wedged peer
    ; still has a finite shutdown deadline.
    mov eax, 3
    mov edi, [to_engine+4]
    syscall
    mov eax, 3
    mov edi, [from_engine]
    syscall
    mov ebp, 50
.grace:
    mov eax, 61
    mov rdi, [child_pid]
    xor esi, esi
    mov edx, 1                         ; WNOHANG
    xor r10d, r10d
    syscall
    cmp eax, EINTR
    je .grace
    test rax, rax
    jnz .ret
    mov eax, 35
    mov edi, reap_delay
    xor esi, esi
    syscall
    dec ebp
    jnz .grace
    mov rdi, [child_pid]
    mov eax, 62
    mov esi, 9
    syscall
.wait:
    mov eax, 61
    xor esi, esi
    xor edx, edx
    xor r10d, r10d
    syscall
    cmp eax, EINTR
    je .wait
.ret:
    ret

begin_inference:
    mov eax, 201                       ; Unix time in the OpenAI envelope
    xor edi, edi
    syscall
    mov [created], rax
    mov rax, [rbx+Client.ticket]
    mov [current_id], rax
    mov dword [engine_busy], 1
    mov dword [finished], 0
    mov dword [sse_started], 0
    mov qword [raw_len], 0
    mov qword [emitted], 0
    mov qword [completion_tokens], 0
    mov eax, [max_tokens]
    mov [ipc_tx+ABI_HEADER], eax
    mov eax, [temperature]
    mov [ipc_tx+ABI_HEADER+4], eax
    mov edi, ipc_tx+ABI_HEADER+8
    mov esi, prompt
    mov rcx, [prompt_len]
    lea edx, [rcx+8]
    rep movsb
    mov eax, ABI_BEGIN
    jmp engine_command
ask_token:
    mov eax, ABI_NEXT
    xor edx, edx
    jmp engine_command
cancel_if_idle:
    cmp dword [engine_busy], 0
    je .ret
    cmp dword [outstanding], 0
    jne .ret
    mov eax, ABI_CANCEL
    xor edx, edx
    jmp engine_command
.ret:
    ret
engine_command:
    mov [ipc_tx], eax
    mov [outstanding], eax
    mov [ipc_tx+4], edx
    mov rax, [current_id]
    mov [ipc_tx+8], rax
    add edx, ABI_HEADER
    mov [tx_size], rdx
    mov qword [tx_offset], 0
engine_write:
    mov rsi, [tx_offset]
    mov rdx, [tx_size]
    sub rdx, rsi
    jz .off
    add rsi, ipc_tx
    mov edi, [to_engine+4]
    mov eax, 1
    syscall
    cmp eax, EINTR
    je engine_write
    cmp eax, EAGAIN
    je .blocked
    test rax, rax
    jle fatal
    add [tx_offset], rax
    jmp engine_write
.blocked:
    mov ecx, EPOLLOUT
    jmp .arm
.off:
    xor ecx, ecx
.arm:
    cmp ecx, [write_armed]
    je .ret
    mov [write_armed], ecx
    mov edx, [to_engine+4]
    mov esi, 3
    mov r8d, 2
    jmp epoll_change
.ret:
    ret

engine_read:
    mov rsi, [rx_count]
    mov edx, ABI_HEADER
    cmp rsi, rdx
    jb .read
    mov eax, [ipc_rx+4]
    cmp eax, ABI_MAX_PIECE
    ja fatal
    add rdx, rax
    cmp rdx, rsi
    je .reply
.read:
    sub rdx, rsi
    add rsi, ipc_rx
    mov edi, [from_engine]
    xor eax, eax
    syscall
    cmp eax, EAGAIN
    je .ret
    cmp eax, EINTR
    je engine_read
    test rax, rax
    jle fatal
    add [rx_count], rax
    jmp engine_read
.reply:
    mov qword [rx_count], 0
    mov rax, [current_id]
    cmp rax, [ipc_rx+8]
    jne fatal
    xor eax, eax
    xchg eax, [outstanding]
    test eax, eax
    jz fatal
    mov rbx, [active]
    test rbx, rbx
    jz .dispatch
    mov rdx, [now]
    mov [rbx+Client.touched], rdx
.dispatch:
    mov edx, [ipc_rx]
    mov ecx, [ipc_rx+4]
    cmp edx, ABI_ERROR
    je .error
    cmp eax, ABI_CANCEL
    je .ack
    cmp eax, ABI_BEGIN
    je .ready
    cmp edx, ABI_END
    je .end
    cmp edx, ABI_TOKEN
    jne fatal
    test rbx, rbx
    jz cancel_if_idle
    jmp token_received
.ready:
    cmp edx, ABI_READY
    jne fatal
    cmp ecx, 8
    jne fatal
    mov eax, [ipc_rx+ABI_HEADER]
    mov [prompt_tokens], rax
    mov ecx, [ipc_rx+ABI_HEADER+4]
    cmp ecx, eax
    ja fatal
    mov [cached_tokens], rcx
    add [cache_hits], rcx
    test rbx, rbx
    jz cancel_if_idle
    mov eax, [streaming]
    mov [sse_started], eax
    jmp start_response
.end:
    test ecx, ecx
    jnz fatal
    mov dword [engine_busy], 0
    test rbx, rbx
    jz .ret
    jmp finish_stop
.ack:
    cmp edx, ABI_ACK
    jne fatal
    test ecx, ecx
    jnz fatal
    mov dword [engine_busy], 0
.ret:
    ret
.error:
    test ecx, ecx
    jnz fatal
    mov dword [engine_busy], 0
    test rbx, rbx
    jz .ret
    cmp dword [finished], 0
    jne .ret
    cmp dword [sse_started], 0
    je .bad_gateway
    mov edi, wire
    call open_chunk
    put 'data: {"error":{"message":"Inference backend failed","type":"server_error"}}',10,10,'data: [DONE]',10,10
    call last_chunk
    mov esi, wire
    mov eax, SEND_FINAL
    jmp queue_bytes
.bad_gateway:
    mov eax, 502
    jmp http_error
