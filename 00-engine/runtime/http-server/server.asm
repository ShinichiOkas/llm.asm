bits 64
default rel
%include "engine_abi.inc"

%define CLIENTS 48
%define BODY_MAX 65536
%define HEADER_MAX 8192
%define INPUT_MAX (BODY_MAX+2*HEADER_MAX+4) ; room for terminal chunk/trailers
%define MAX_GEN 2048
%define EPOLLIN 1
%define EPOLLOUT 4
%define EPOLLERR 8
%define EPOLLHUP 16
%define EPOLLRDHUP 0x2000
%define EAGAIN -11
%define EINTR -4
%define READ_REQUEST 1
%define QUEUED 2
%define INFERRING 3
%define SEND_FINAL 4
%define SEND_NEXT 5
%define SEND_CONTINUE 6
%define REJECT_SLOTS 8
%define SEND_BUSY 7
%define DRAIN_BUSY 8
struc Client
 .state: resd 1
 .fd: resd 1
 .received: resq 1
 .header: resq 1
 .body: resq 1
 .chunk_src: resq 1
 .chunk_dst: resq 1
 .chunk_left: resq 1
 .chunk_state: resd 1
 .expect: resd 1
 .keep: resd 1
 .pad2: resd 1
 .length_field: resq 1
 .chunk_field: resq 1
 .scan: resq 1
 .route: resq 1
 .ticket: resq 1
 .tx: resq 1
 .left: resq 1
 .touched: resq 1
 .half: resd 1
 .pad: resd 1
 .small: resb 3072
 .input: resb INPUT_MAX
endstruc

; Append a compile-time byte span to the output cursor rdi.
%macro put 1+
    [section .rodata]
    %%bytes: db %1
    %%len equ $-%%bytes
    __?SECT?__
    mov esi, %%bytes
    mov ecx, %%len
    rep movsb
%endmacro

section .rodata
usage: db 'Usage: asm-llm-server (--mock | --engine PATH) [--model ID] [--template chatml|llama3|qwen3] [--host IPv4] [--port 0..65535]',10
usage_len equ $-usage
fail_text: db 'asm-llm-server: socket or engine failure',10
fail_len equ $-fail_text
default_model: db 'mock',0
opt_mock: db '--mock',0
opt_engine: db '--engine',0
opt_engine_arg: db '--engine-arg',0
opt_model: db '--model',0
opt_template: db '--template',0
opt_host: db '--host',0
opt_port: db '--port',0
tmpl_chatml: db 'chatml',0
tmpl_qwen3: db 'qwen3',0
tmpl_llama: db 'llama3',0
busy_response:
    db 'HTTP/1.1 503 Service Unavailable',13,10
    db 'Retry-After: 1',13,10,'Connection: close',13,10
    db 'Content-Type: application/json',13,10,'Content-Length: 68',13,10,13,10
    db '{"error":{"message":"Server busy","type":"server_error","code":503}}'
busy_len equ $-busy_response
one: dd 1
ignore_signal: dq 1,0,0,0

section .data
address: dw 2, 0x901f                  ; 127.0.0.1:8080
         db 127,0,0,1
         dq 0
addr_len: dd 16
model: dq default_model
model_len: dq 4

section .bss
listener: resd 1
epfd: resd 1
event: resb 12                         ; packed Linux epoll_event
interest: resb 12
alignb 8
engine_path: resq 1
is_mock: resd 1
template_id: resd 1                    ; 0 ChatML, 1 Qwen3, 2 Llama3
clients: resb Client_size*CLIENTS
clients_end:
    resb Client_size*REJECT_SLOTS
slots_end:
accept_paused: resd 1
alignb 8
active: resq 1
ticket: resq 1
now: resq 1
monotonic: resq 2
requests: resq 1
cache_hits: resq 1
generated: resq 1
aborted: resq 1
ready_line: resb 64

section .text
global _start
_start:
    mov r12, [rsp]
    lea rax, [rsp+16+r12*8]
    mov [child_env], rax
    lea r13, [rsp+16]
    dec r12
.args:
    test r12, r12
    jz .parsed
    mov rdi, [r13]
    mov esi, opt_mock
    call streq
    jz .mock
    cmp r12, 2
    jb bad_cli
    mov rbp, [r13+8]
%macro option 2
    mov rdi, [r13]
    mov esi, %1
    call streq
    jz %2
%endmacro
    option opt_engine,.engine
    option opt_engine_arg,.engine_arg
    option opt_model,.model
    option opt_template,.template
    option opt_host,.host
    option opt_port,.port
    jmp bad_cli
.mock:
    mov dword [is_mock], 1
    add r13, 8
    dec r12
    jmp .args
.engine:
    mov [engine_path], rbp
    jmp .pair
.engine_arg:
    mov rax, [engine_extra_count]
    cmp rax, 16
    jae bad_cli
    mov [engine_extra_args+rax*8], rbp
    inc qword [engine_extra_count]
    jmp .pair
.model:
    mov rdi, rbp
    call strlen
    test eax, eax
    jz bad_cli
    cmp eax, 255
    ja bad_cli
    mov [model_len], rax
    mov [model], rbp
    jmp .pair
.template:
    mov rdi, rbp
    mov esi, tmpl_chatml
    call streq
    mov eax, 0
    jz .set_template
    mov rdi, rbp
    mov esi, tmpl_qwen3
    call streq
    mov eax, 1
    jz .set_template
    mov rdi, rbp
    mov esi, tmpl_llama
    call streq
    jnz bad_cli
    mov eax, 2
.set_template:
    mov [template_id], eax
    jmp .pair
.host:
    mov rdi, rbp
    call ipv4
    jc bad_cli
    jmp .pair
.port:
    mov rdi, rbp
    call strlen
    mov rsi, rax
    call unsigned
    cmp rax, 65535
    ja bad_cli
    xchg al, ah
    mov [address+2], ax
.pair:
    sub r12, 2
    add r13, 16
    jmp .args
.parsed:
    cmp qword [engine_path], 0
    setne al
    xor al, [is_mock]
    jz bad_cli
    ; Suppress SIGPIPE on the child pipe. TCP sends also use MSG_NOSIGNAL.
    mov eax, 13
    mov edi, 13
    mov esi, ignore_signal
    xor edx, edx
    mov r10d, 8
    syscall
    mov eax, 41
    mov edi, 2
    mov esi, 0x80801                  ; SOCK_STREAM | NONBLOCK | CLOEXEC
    xor edx, edx
    syscall
    test eax, eax
    js fatal
    mov [listener], eax
    mov edi, eax
    mov eax, 54
    mov esi, 1
    mov edx, 2                        ; SO_REUSEADDR
    mov r10d, one
    mov r8d, 4
    syscall
    mov eax, 49
    mov edi, [listener]
    mov esi, address
    mov edx, 16
    syscall
    test eax, eax
    js fatal
    mov eax, 50
    mov esi, CLIENTS
    syscall
    test eax, eax
    js fatal
    mov eax, 291
    mov edi, 0x80000
    syscall
    test eax, eax
    js fatal
    mov [epfd], eax
    mov esi, 1
    mov ecx, EPOLLIN
    call arm_listener
    call engine_start
    mov eax, 51                        ; report actual port when --port 0
    mov edi, [listener]
    mov esi, address
    mov edx, addr_len
    syscall
    mov edi, ready_line
    put 'Listening on port '
    movzx eax, word [address+2]
    xchg al, ah
    call decimal
    mov al, 10
    stosb
    mov rdx, rdi
    sub rdx, ready_line
    mov eax, 1
    mov edi, 2
    mov esi, ready_line
    syscall
.loop:
    mov eax, 232
    mov edi, [epfd]
    mov esi, event
    mov edx, 1
    mov r10d, 1000
    syscall
    cmp eax, EINTR
    je .loop
    test eax, eax
    js fatal
    mov ebp, eax
    mov eax, 228                       ; CLOCK_MONOTONIC for client deadlines
    mov edi, 1
    mov esi, monotonic
    syscall
    mov rax, [monotonic]
    cmp rax, [now]
    mov [now], rax
    je .dispatch
    call expire_clients
.dispatch:
    test ebp, ebp
    jz .schedule
    mov rbx, [event+4]
    test rbx, rbx
    jz .accept
    cmp rbx, 1
    je .engine_rx
    cmp rbx, 2
    je .engine_tx
    cmp dword [rbx+Client.state], 0
    je .schedule
    cmp dword [rbx+Client.state], DRAIN_BUSY
    je .drain                         ; EPOLLHUP can accompany unread data
    test dword [event], EPOLLERR|EPOLLHUP
    jnz .drop
    test dword [event], EPOLLRDHUP
    jz .io
    mov dword [rbx+Client.half], 1
    call rearm
.io:
    cmp dword [rbx+Client.state], READ_REQUEST
    jne .write
    call read_request
    jmp .schedule
.write:
    test dword [event], EPOLLOUT
    jz .schedule
    call flush_client
    jmp .schedule
.drain:
    call drain_busy
    jmp .schedule
.drop:
    call close_client
    jmp .schedule
.accept:
    call accept_client
    jmp .schedule
.engine_rx:
    call engine_read
    jmp .schedule
.engine_tx:
    call engine_write
.schedule:
    call schedule_request
    jmp .loop

bad_cli:
    mov esi, usage
    mov edx, usage_len
    jmp die
fatal:
    mov esi, fail_text
    mov edx, fail_len
die:
    mov edi, 2
    mov eax, 1
    syscall
    mov edi, 1
exit:
    push rdi
    call stop_child
    pop rdi
    mov eax, 231
    syscall
    ud2

; helpers. streq returns ZF on equality. unsigned parses a bounded u31.
streq:
    mov al, [rdi]
    cmp al, [rsi]
    jne .ret
    inc rdi
    inc rsi
    test al, al
    jnz streq
.ret:
    ret
strlen:
    xor eax, eax
.loop:
    cmp byte [rdi+rax], 0
    je .ret
    inc rax
    jmp .loop
.ret:
    ret
unsigned:
    xor eax, eax
    test rsi, rsi
    jz .bad
.loop:
    movzx ecx, byte [rdi]
    sub ecx, '0'
    cmp ecx, 9
    ja .bad
    imul rax, 10
    add rax, rcx
    cmp rax, 0x7fffffff
    ja .bad
    inc rdi
    dec rsi
    jnz .loop
    ret
.bad:
    mov rax, -1
    ret
ipv4:
    xor r8d, r8d
.octet:
    mov rdx, rdi
.scan:
    mov al, [rdx]
    cmp al, '.'
    je .parse
    test al, al
    jz .parse
    inc rdx
    jmp .scan
.parse:
    mov rsi, rdx
    sub rsi, rdi
    call unsigned
    cmp rax, 255
    ja .fail
    mov [address+4+r8], al
    inc r8d
    cmp r8d, 4
    je .end
    cmp byte [rdx], '.'
    jne .fail
    lea rdi, [rdx+1]
    jmp .octet
.end:
    cmp byte [rdx], 1
    cmc                              ; CF set if terminator was nonzero
    ret
.fail:
    stc
    ret
decimal:
    mov rsi, rsp
    sub rsp, 32
    mov r8, rsi
    mov ecx, 10
.digit:
    xor edx, edx
    div rcx
    add dl, '0'
    dec rsi
    mov [rsi], dl
    test rax, rax
    jnz .digit
    mov rcx, r8
    sub rcx, rsi
    rep movsb
    add rsp, 32
    ret

; esi=operation, edx=fd, ecx=event mask, r8=cookie
epoll_change:
    mov [interest], ecx
    mov [interest+4], r8
    mov r10d, interest
    mov edi, [epfd]
    mov eax, 233
    syscall
    test eax, eax
    js fatal
    ret
rearm:
    mov esi, 3
    jmp arm
arm:
    mov ecx, EPOLLRDHUP
    cmp dword [rbx+Client.half], 0
    je .state
    xor ecx, ecx
.state:
    cmp dword [rbx+Client.state], DRAIN_BUSY
    je .read
    cmp dword [rbx+Client.state], READ_REQUEST
    jne .check_tx
.read:
    or ecx, EPOLLIN
    jmp .set
.check_tx:
    cmp dword [rbx+Client.state], SEND_FINAL
    jb .set
    or ecx, EPOLLOUT
.set:
    mov edx, [rbx+Client.fd]
    mov r8, rbx
    jmp epoll_change
rearm_listener:
    mov esi, 3
arm_listener:
    mov edx, [listener]
    xor r8d, r8d                       ; cookie 0 = listener
    jmp epoll_change

accept_client:
    mov ebx, clients
.find:
    cmp dword [rbx+Client.state], 0
    je .found
    add rbx, Client_size
    cmp rbx, slots_end
    jb .find
    mov dword [accept_paused], 1
    xor ecx, ecx
    jmp rearm_listener
.found:
    mov eax, 288
    mov edi, [listener]
    xor esi, esi
    xor edx, edx
    mov r10d, 0x80800
    syscall
    test eax, eax
    js .ret
    mov [rbx+Client.fd], eax
    mov dword [rbx+Client.half], 0
    mov rax, [now]
    mov [rbx+Client.touched], rax
    mov esi, 1
    cmp rbx, clients_end
    jae .busy
    mov dword [rbx+Client.state], READ_REQUEST
    mov qword [rbx+Client.received], 0
    mov qword [rbx+Client.header], 0
    mov qword [rbx+Client.scan], 0
    mov dword [rbx+Client.keep], 0
    jmp arm
.busy:
    mov dword [rbx+Client.state], SEND_BUSY
    mov qword [rbx+Client.tx], busy_response
    mov qword [rbx+Client.left], busy_len
    jmp arm
.ret:
    ret

expire_clients:
    push rbx
    mov ebx, clients
.loop:
    cmp dword [rbx+Client.state], 0
    je .next
    mov rax, [now]
    sub rax, [rbx+Client.touched]
    mov ecx, 60
    cmp rbx, clients_end
    jb .check
    mov ecx, 1
.check:
    cmp rax, rcx
    jbe .next
    call close_client
.next:
    add rbx, Client_size
    cmp rbx, slots_end
    jb .loop
    pop rbx
    ret
close_client:
    cmp dword [accept_paused], 0
    je .close
    mov dword [accept_paused], 0
    mov ecx, EPOLLIN
    call rearm_listener
.close:
    mov eax, 3
    mov edi, [rbx+Client.fd]
    syscall
    mov dword [rbx+Client.state], 0
    cmp rbx, [active]
    jne .ret
    mov qword [active], 0
    cmp dword [engine_busy], 0
    je .ret
    cmp dword [finished], 0
    jne .ret
    inc qword [aborted]
    jmp cancel_if_idle
.ret:
    ret

; rdi points past last response byte, rsi to start, eax=post-write state.
queue_bytes:
    mov [rbx+Client.state], eax
    sub rdi, rsi
    mov [rbx+Client.left], rdi
    mov [rbx+Client.tx], rsi
    call rearm
flush_client:
    mov eax, 44
    mov edi, [rbx+Client.fd]
    mov rsi, [rbx+Client.tx]
    mov rdx, [rbx+Client.left]
    mov r10d, 0x4000                  ; MSG_NOSIGNAL
    xor r8d, r8d
    xor r9d, r9d
    syscall
    cmp rax, EAGAIN
    je .ret
    cmp rax, EINTR
    je flush_client
    test rax, rax
    jle close_client
    mov rcx, [now]
    mov [rbx+Client.touched], rcx
    add [rbx+Client.tx], rax
    sub [rbx+Client.left], rax
    jnz .ret
    cmp dword [rbx+Client.state], SEND_FINAL
    je complete_http
    cmp dword [rbx+Client.state], SEND_BUSY
    je finish_busy
    cmp dword [rbx+Client.state], SEND_CONTINUE
    jne .next
    mov dword [rbx+Client.state], READ_REQUEST
    call rearm
    jmp read_request
.next:
    mov dword [rbx+Client.state], INFERRING
    call rearm
    jmp ask_token
.ret:
    ret

; Closing with unread TCP data can reset the connection. Send FIN first
; and discard up to one input buffer without extending the deadline.
finish_busy:
    mov eax, 48                       ; shutdown(fd, SHUT_WR)
    mov edi, [rbx+Client.fd]
    mov esi, 1
    syscall
    test eax, eax
    js close_client
    mov dword [rbx+Client.state], DRAIN_BUSY
    mov qword [rbx+Client.left], INPUT_MAX
    call rearm

drain_busy:
    xor eax, eax
    mov edi, [rbx+Client.fd]
    lea rsi, [rbx+Client.input]
    mov rdx, [rbx+Client.left]
    syscall
    cmp rax, EAGAIN
    je .ret
    cmp rax, EINTR
    je .ret
    test rax, rax
    jle close_client
    sub [rbx+Client.left], rax
    jz close_client
.ret:
    ret

; The request owns input and response storage until the last write drains.
; Preserve any pipelined bytes and parse them before waiting for another edge.
complete_http:
    cmp dword [rbx+Client.keep], 0
    je close_client
    cmp rbx, [active]
    jne .advance
    mov qword [active], 0
.advance:
    mov rcx, [rbx+Client.received]
    mov rax, [rbx+Client.header]
    add rax, [rbx+Client.body]
    sub rcx, rax
    mov [rbx+Client.received], rcx
    lea rdi, [rbx+Client.input]
    lea rsi, [rdi+rax]
    rep movsb
    mov qword [rbx+Client.header], 0
    mov qword [rbx+Client.scan], 0
    mov dword [rbx+Client.keep], 0
    mov dword [rbx+Client.state], READ_REQUEST
    call rearm
    cmp qword [rbx+Client.received], 0
    jne read_request.buffered
    ret

%include "http.inc"
%include "json.inc"
%include "request.inc"
%include "response.inc"
%include "engine.inc"
%include "mock.inc"
section .note.GNU-stack noalloc noexec nowrite progbits
