; Interactive prototype: editable line + role-formatted transcript replay.
; A packet pipe preserves one write per decoded token from the native engines.
%define LINE_CAP 4096
%define HISTORY_CAP (120*1024)
%define TCGETS 0x5401
%define TCSETS 0x5402
section .rodata
welcome: db 27,'[1mllm-asm chat',27,'[0m    /reset  /temp  /sys  /quit',10,0
prompt_ansi: db 13,27,'[2K',27,'[36m> ',27,'[0m',0
quit_word: db '/quit',0
reset_word: db '/reset',0
sys_word: db '/sys',0
temp_word: db '/temp',0
reset_msg: db 'Conversation reset.',10,0
sys_msg: db 'System prompt: ',0
temp_msg: db 'Temperature: ',0
bad_temp: db 'Use /temp with a nonnegative decimal number.',10,0
greedy_msg: db 'This native backend supports temperature 0. Select a sampling backend with --backend for other temperatures.',10,0
bad_cmd: db 'Commands: /reset, /temp NUMBER, /sys TEXT, /quit',10,0
history_full: db 'Conversation exceeds the replay limit. Use /reset or shorten the message.',10,0
backend_failed: db 'Backend exited with status ',0
no_child: db 'Cannot start or read the backend process',10,0
speed_msg: db ' tok/s  ',0
overlay_start: db 27,'7',27,'[?7l',27,'[2m  [',0
overlay_end: db ']',27,'[0m',27,'[?7h',27,'8',0
overlay_clear: db 27,'[0m',27,'[?7h',27,'[K',0
speed_na: db 'tok/s unavailable (fewer than two token writes)',10,0
sparks: db '▁▂▃▄▅▆▇█'
chat_roles: dq q_sys,q_user,q_assistant,q_end
llama_roles: dq l_sys,l_user,l_assistant,l_end
q_sys: db '<|im_start|>system',10,0
q_user: db '<|im_start|>user',10,0
q_assistant: db '<|im_start|>assistant',10,0
q_end: db '<|im_end|>',10,0
l_sys: db '<|start_header_id|>system<|end_header_id|>',10,10,0
l_user: db '<|start_header_id|>user<|end_header_id|>',10,10,0
l_assistant: db '<|start_header_id|>assistant<|end_header_id|>',10,10,0
l_end: db '<|eot_id|>',0
dev_null: db '/dev/null',0
align 8
signal_action: dq tui_signal,0x04000000,signal_return,0
suspend_action: dq tui_suspend,0x04000000,signal_return,0
section .bss
tty_saved: resb 36
tty_edit: resb 36
tty_out: resb 36
tty_size: resb 8
tty_active: resb 1
tui_mode: resb 1
input_byte: resb 1
temperature: resb 32
system_prompt: resb LINE_CAP+1
line_text: resb LINE_CAP+1
transcript: resb HISTORY_CAP+1
history_len: resq 1
checkpoint: resq 1
role_table: resq 1
over_limit: resb 1
child_pid: resd 1
child_status: resd 1
pipefd: resd 2
packet: resb 4096
packet_count: resq 1
first_ns: resq 1
last_ns: resq 1
previous_ns: resq 1
last_is_lf: resb 1
turn_series: resq 9                 ; count followed by eight rates
stream_series: resq 9
next_meter_ns: resq 1
overlay_active: resb 1
pollfd: resd 2
section .text
terminal_probe:
    mov eax,16
    xor edi,edi
    mov esi,TCGETS
    mov edx,tty_saved
    syscall
    test eax,eax
    jnz .no
    mov eax,16
    mov edi,1
    mov esi,TCGETS
    mov edx,tty_out
    syscall
    test eax,eax
    sete al
    movzx eax,al
    ret
.no:
    xor eax,eax
    ret
restore_tty:
    cmp byte [tty_active],0
    je .done
    mov eax,16
    xor edi,edi
    mov esi,TCSETS
    mov edx,tty_saved
    syscall
    cmp eax,-4
    je restore_tty
    mov byte [tty_active],0
.done:
    ret
tui_signal:
    push rdi
    call restore_tty
    call clear_overlay
    mov edi,[child_pid]
    test edi,edi
    jz .exit
    mov esi,[rsp]
    mov eax,62
    syscall
.exit:
    pop rdi
    add edi,128
    jmp exit_code
signal_return:
    mov eax,15
    syscall
tui_suspend:
    movzx eax,byte [tty_active]
    push rax
    call restore_tty
    mov eax,39                     ; getpid
    syscall
    mov edi,eax
    mov esi,19                     ; SIGSTOP after restoring foreground tty
    mov eax,62
    syscall
    pop rax                        ; execution continues after SIGCONT
    test eax,eax
    jz .done
    call raw_tty
.done:
    ret
interactive:
    mov byte [tui_mode],1
    mov eax,chat_roles
    mov edx,llama_roles
    cmp byte [is_llama],0
    cmovne rax,rdx
    mov [role_table],rax
    mov esi,tty_saved
    mov edi,tty_edit
    mov ecx,9
    rep movsd
    and dword [tty_edit],~(1|2|8|32|64|128|256|1024)
    and dword [tty_edit+4],~1
    and dword [tty_edit+8],~(0x30|0x100)
    or dword [tty_edit+8],0x30
    and dword [tty_edit+12],~(1|2|8|64|0x8000)
    mov byte [tty_edit+17+5],0     ; VTIME
    mov byte [tty_edit+17+6],1     ; VMIN
%macro HANDLE_SIGNAL 1-2 signal_action
        mov edi,%1
        mov esi,%2
        xor edx,edx
        mov r10d,8
        mov eax,13
        syscall
        test eax,eax
        js io_failure
%endmacro
    HANDLE_SIGNAL 1                 ; SIGHUP, SIGINT, SIGQUIT, SIGTERM
    HANDLE_SIGNAL 2
    HANDLE_SIGNAL 3
    HANDLE_SIGNAL 15
    HANDLE_SIGNAL 20,suspend_action
    mov esi,welcome
    call ui_string
.prompt:
    call edit_line
    cmp eax,1
    jne .end
    cmp byte [line_text],0
    je .prompt
    cmp byte [line_text],'/'
    jne .turn
    mov edi,line_text
    mov esi,quit_word
    call str_eq
    test eax,eax
    jnz success
    mov edi,line_text
    mov esi,reset_word
    call str_eq
    test eax,eax
    jz .sys
    call reset_dialog
    mov esi,reset_msg
    jmp .msg
.sys:
    cmp dword [line_text],'/sys'
    jne .temp
    mov al,[line_text+4]
    test al,al
    jz .show_sys
    cmp al,' '
    jne .unknown
    mov esi,line_text+5
    mov edi,system_prompt
    call copy_z
    call reset_dialog
.show_sys:
    mov esi,sys_msg
    call ui_string
    mov esi,system_prompt
    call ui_string
    jmp .newline
.temp:
    cmp dword [line_text],'/tem'
    jne .unknown
    cmp byte [line_text+4],'p'
    jne .unknown
    mov al,[line_text+5]
    test al,al
    jz .show_temp
    cmp al,' '
    jne .unknown
    mov esi,line_text+6
    xor ecx,ecx                    ; digits, dot seen, any nonzero
    xor edx,edx
    xor ebx,ebx
.digits:
    lodsb
    test al,al
    jz .temp_end
    cmp al,'.'
    jne .digit
    inc edx
    cmp edx,1
    ja .invalid
    jmp .digits
.digit:
    sub al,'0'
    cmp al,9
    ja .invalid
    or bl,al
    inc ecx
    cmp ecx,30
    ja .invalid
    jmp .digits
.temp_end:
    test ecx,ecx
    jz .invalid
    test ebx,ebx
    jnz .sampling
    mov byte [temperature],0
    cmp byte [custom_backend],0
    je .show_temp
    mov word [temperature],'0'     ; override a sampling option in the original argv
    jmp .show_temp
.sampling:
    cmp byte [custom_backend],0
    jne .set
    mov esi,greedy_msg
    jmp .msg
.set:
    mov esi,line_text+6
    mov edi,temperature
    call copy_z
.show_temp:
    mov esi,temp_msg
    call ui_string
    mov esi,temperature
    mov eax,num0
    cmp byte [temperature],0
    cmove rsi,rax
    call ui_string
.newline:
    mov esi,lf
    jmp .msg
.invalid:
    mov esi,bad_temp
    jmp .msg
.unknown:
    mov esi,bad_cmd
.msg:
    call ui_string
    jmp .prompt
.turn:
    call chat_turn
    jmp .prompt
.end:
    mov edi,eax
    jmp exit_code
reset_dialog:
    mov qword [history_len],0
    mov qword [turn_series],0
    ret
ui_string:
    mov edi,1
    jmp write_cstr

; Editing uses UTF-8 byte boundaries. A horizontal viewport keeps long
; lines from wrapping as the cursor moves; redraw twice to position it
; without assuming a character's display-cell width.
edit_line:
    xor r12d,r12d                  ; byte length
    xor r13d,r13d                  ; cursor
    mov eax,16
    xor edi,edi
    mov esi,0x5413                 ; TIOCGWINSZ
    mov edx,tty_size
    syscall
    movzx r15d,word [tty_size+2]
    cmp r15d,8
    jae .width
    mov r15d,80
.width:
    sub r15d,4
    call raw_tty
.draw:
    xor r14d,r14d
    cmp r13,r15
    jbe .viewport
    mov r14,r13
    sub r14,r15
.boundary:
    mov al,[line_text+r14]
    and al,0xc0
    cmp al,0x80
    jne .viewport
    inc r14
    jmp .boundary
.viewport:
    mov esi,prompt_ansi
    call ui_string
    mov rdx,r12
    sub rdx,r14
    cmp rdx,r15
    cmova rdx,r15
    lea rsi,[line_text+r14]
    mov edi,1
    call sys_write_all
    cmp r12,r13
    je .key
    ; Return to the same row without clearing its already-rendered suffix.
    mov edi,1
    push 13
    mov rsi,rsp
    mov edx,1
    call sys_write_all
    add rsp,8
    mov esi,prompt_ansi+5
    call ui_string
    mov rdx,r13
    sub rdx,r14
    lea rsi,[line_text+r14]
    mov edi,1
    call sys_write_all
.key:
    call key_byte
    cmp eax,-1
    je .eof
    cmp al,3
    je .interrupt
    cmp al,4
    je .eof
    cmp al,13
    je .enter
    cmp al,10
    je .enter
    cmp al,21
    je .kill
    cmp al,26
    je .suspend
    cmp al,1
    je .home
    cmp al,5
    je .end
    cmp al,27
    je .escape
    cmp al,127
    je .backspace
    cmp al,8
    je .backspace
    cmp al,32
    jb .key
    cmp r12,LINE_CAP
    jae .key
    mov rcx,r12
    sub rcx,r13
    lea rsi,[line_text+r12-1]
    lea rdi,[rsi+1]
    std
    rep movsb
    cld
    mov [line_text+r13],al
    inc r13
    inc r12
    jmp .draw
.escape:
    call escape_byte
    cmp al,'['
    jne .key
    call escape_byte
    cmp al,'D'
    je .left
    cmp al,'C'
    je .right
    cmp al,'H'
    je .home
    cmp al,'F'
    je .end
    cmp al,'3'
    jne .key
    call escape_byte
    cmp al,'~'
    jne .key
    cmp r13,r12
    jae .key
    mov rbx,r13
    call cursor_right
    jmp .erase
.right:
    call cursor_right
    jmp .draw
.left:
    call cursor_left
    jmp .draw
.backspace:
    test r13,r13
    jz .key
    mov rbx,r13
    call cursor_left
    xchg rbx,r13
.erase:
    mov rcx,r12
    sub rcx,r13
    lea rsi,[line_text+r13]
    lea rdi,[line_text+rbx]
    rep movsb
    sub r12,r13
    add r12,rbx
    mov r13,rbx
    jmp .draw
.kill:
    xor r12d,r12d
.home:
    xor r13d,r13d
    jmp .draw
.end:
    mov r13,r12
    jmp .draw
.suspend:
    call tui_suspend
    jmp .draw
.enter:
    mov byte [line_text+r12],0
    mov ebx,1
    jmp .leave
.interrupt:
    mov ebx,130
    jmp .leave
.eof:
    xor ebx,ebx
.leave:
    call restore_tty
    mov esi,lf
    call ui_string
    mov eax,ebx
    ret
raw_tty:
    mov byte [tty_active],1
    mov eax,16
    xor edi,edi
    mov esi,TCSETS
    mov edx,tty_edit
    syscall
    test eax,eax
    js io_failure
    ret
cursor_left:
    test r13,r13
    jz .done
    dec r13
    mov al,[line_text+r13]
    and al,0xc0
    cmp al,0x80
    je cursor_left
.done:
    ret
cursor_right:
    cmp r13,r12
    jae .done
    inc r13
    cmp r13,r12
    jae .done
    mov al,[line_text+r13]
    and al,0xc0
    cmp al,0x80
    je cursor_right
.done:
    ret
escape_byte:
    mov dword [pollfd],0
    mov dword [pollfd+4],1
    mov eax,7
    mov edi,pollfd
    mov esi,1
    mov edx,50
    syscall
    cmp eax,1
    jne .none
key_byte:
    xor eax,eax
    xor edi,edi
    mov esi,input_byte
    mov edx,1
    syscall
    cmp eax,-4
    je key_byte
    cmp eax,1
    jne .none
    movzx eax,byte [input_byte]
    ret
.none:
    mov eax,-1
    ret
escape_byte.none:
    mov eax,-1
    ret

; Transactional transcript. A failed backend or oversized reply leaves the
; previous complete conversation available for the next turn.
append_text:
    mov rdi,rsi
    call str_len
    mov rdx,rax
append_bytes:
    mov rax,[history_len]
    lea rcx,[rax+rdx]
    cmp rcx,HISTORY_CAP
    ja .full
    mov [history_len],rcx
    lea rdi,[transcript+rax]
    mov rcx,rdx
    rep movsb
    mov byte [rdi],0
    ret
.full:
    mov byte [over_limit],1
    ret
chat_turn:
    mov rax,[history_len]
    mov [checkpoint],rax
    mov byte [over_limit],0
    mov r14,[role_table]
    test rax,rax
    jnz .user
    cmp byte [system_prompt],0
    je .user
    mov rsi,[r14]
    call append_text
    mov esi,system_prompt
    call append_text
    mov rsi,[r14+24]
    call append_text
.user:
    mov rsi,[r14+8]
    call append_text
    mov esi,line_text
    call append_text
    mov rsi,[r14+24]
    call append_text
    mov rsi,[r14+16]
    call append_text
    cmp byte [over_limit],0
    jne .full
    call build_argv
    mov eax,293                     ; pipe2(O_DIRECT | O_CLOEXEC)
    mov edi,pipefd
    mov esi,0x84000
    syscall
    test eax,eax
    js io_failure
    mov eax,57                      ; fork
    syscall
    test eax,eax
    js io_failure
    jz .child
    mov [child_pid],eax
    mov edi,[pipefd+4]
    call sys_close
    mov qword [packet_count],0
    mov qword [stream_series],0
    mov byte [last_is_lf],0
.read:
    xor eax,eax
    mov edi,[pipefd]
    mov esi,packet
    mov edx,4096                    ; PIPE_BUF, a complete packet
    syscall
    cmp eax,-4
    je .read
    test rax,rax
    js io_failure
    jz .wait
    mov rbx,rax
    mov byte [last_is_lf],0
    cmp rbx,1
    jne .time
    cmp byte [packet],10
    sete byte [last_is_lf]
.time:
    call sys_clock_ns
    mov rcx,[last_ns]
    mov [previous_ns],rcx
    mov [last_ns],rax
    cmp qword [packet_count],0
    jne .count
    mov [first_ns],rax
    add rax,200000000
    mov [next_meter_ns],rax
.count:
    inc qword [packet_count]
    ; Keep the displayed and replayed text identical. Embedded NUL cannot
    ; appear in an execve argument; ESC and other controls cannot drive the TUI.
    mov ecx,ebx
.sanitize:
    dec ecx
    mov al,[packet+rcx]
    cmp al,10
    je .safe
    cmp al,9
    je .safe
    cmp al,32
    jb .replace
    cmp al,127
    jne .safe
.replace:
    mov byte [packet+rcx],'?'
.safe:
    test ecx,ecx
    jnz .sanitize
    mov esi,packet
    mov rdx,rbx
    call append_bytes
    call clear_overlay
    mov edi,1
    mov esi,packet
    mov rdx,rbx
    call sys_write_all
    call live_meter
    jmp .read
.wait:
    call clear_overlay
    mov edi,[pipefd]
    call sys_close
.reap:
    mov eax,61
    mov edi,[child_pid]
    mov esi,child_status
    xor edx,edx
    xor r10d,r10d
    syscall
    cmp eax,-4
    je .reap
    test eax,eax
    js io_failure
    mov dword [child_pid],0
    mov esi,lf
    call ui_string
    mov ebx,[child_status]
    test ebx,ebx
    jnz .failed
    cmp byte [over_limit],0
    jne .full
    cmp byte [hybrid],0
    je .finish
    cmp byte [last_is_lf],0
    je .finish
    ; Phase 08 writes a separate final presentation newline after all tokens.
    dec qword [packet_count]
    dec qword [history_len]
    mov rax,[previous_ns]
    mov [last_ns],rax
.finish:
    mov rsi,[r14+24]
    call append_text
    cmp byte [over_limit],0
    jne .full
    jmp telemetry
.failed:
    mov esi,backend_failed
    call ui_string
    mov eax,ebx
    and ebx,127
    shr eax,8
    lea esi,[rbx+128]
    test ebx,ebx
    cmovz esi,eax
    mov edi,1
    call write_u64
    mov esi,lf
    jmp .rollback
.full:
    mov esi,history_full
.rollback:
    mov rax,[checkpoint]
    mov [history_len],rax
    mov byte [transcript+rax],0
    jmp ui_string
.child:
    mov eax,33                       ; dup2(pipe writer, STDOUT_FILENO)
    mov edi,[pipefd+4]
    mov esi,1
    syscall
    test eax,eax
    js io_failure
    mov edi,dev_null
    call sys_openat_ro
    test eax,eax
    js io_failure
    mov edi,eax
    mov eax,33
    xor esi,esi
    syscall
    test eax,eax
    js io_failure
    call sys_close                   ; edi still original /dev/null fd
    jmp exec_backend
io_failure:
    call restore_tty
    mov esi,no_child
    jmp invalid

; Decode throughput excludes startup and time to first token. The sparkline
; scales to the largest of the most recent eight completed turns.
telemetry:
    call token_rate
    jc .na
    mov edi,turn_series
    call draw_rate
    mov esi,lf
    jmp ui_string
.na:
    mov esi,speed_na
    jmp ui_string

; During streaming, briefly paint the current rate just beyond the text.
; Save/restore cursor and disable wrapping while painting so subsequent token
; writes replace the overlay without reflowing or escaping their output row.
live_meter:
    mov rax,[last_ns]
    cmp rax,[next_meter_ns]
    jb .done
    add rax,200000000               ; at most five UI samples per second
    mov [next_meter_ns],rax
    call token_rate
    jc .done
    push rax
    mov byte [overlay_active],1
    mov esi,overlay_start
    call ui_string
    pop rax
    mov edi,stream_series
    call draw_rate
    mov esi,overlay_end
    jmp ui_string
.done:
    ret
clear_overlay:
    cmp byte [overlay_active],0
    je .done
    mov byte [overlay_active],0
    mov esi,overlay_clear
    jmp ui_string
.done:
    ret

token_rate:
    mov rax,[packet_count]
    cmp rax,2
    jb .na
    dec rax
    mov ecx,1000000000
    mul rcx
    mov rcx,[last_ns]
    sub rcx,[first_ns]
    jbe .na
    div rcx
    clc
    ret
.na:
    stc
    ret

; rdi points to a series, rax is a rate. Preserve the chat loop's registers.
draw_rate:
    push rbx
    push rbp
    push r12
    push r13
    mov rbp,rdi
    mov rbx,rax
    mov rcx,[rbp]
    cmp rcx,8
    jb .store
    lea rsi,[rbp+16]
    lea rdi,[rbp+8]
    mov ecx,7
    rep movsq
    mov ecx,7
.store:
    mov [rbp+rcx*8+8],rbx
    inc ecx
    mov [rbp],rcx
    mov r13d,1
.maximum:
    mov rax,[rbp+rcx*8]
    cmp rax,r13
    cmova r13,rax
    dec ecx
    jnz .maximum
    mov edi,1
    mov rsi,rbx
    call write_u64
    mov esi,speed_msg
    call ui_string
    xor r12d,r12d
.draw:
    mov rax,[rbp+r12*8+8]
    mov ecx,7
    mul rcx
    div r13
    lea rsi,[rax+rax*2+sparks]
    mov edi,1
    mov edx,3
    call sys_write_all
    inc r12
    cmp r12,[rbp]
    jb .draw
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
