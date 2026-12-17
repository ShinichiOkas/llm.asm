; ============================================================================
; tests/native_tiny_c.asm - Pure x86-64 NASM Linux Test Harness for os/tiny_c.inc
;
; Usage:
;   build/test_tiny_c <src.c> [keys_spec] [ticks]
;     keys_spec: comma-separated ASCII chars or 0xHH hex codes (e.g. "1,2,+,5,=" or "0x84")
;     ticks:     decimal number of on_tick() invocations before on_draw()
;
; Zero C compiler, zero libc: directly includes os/tiny_c.inc + tiny_c_state.inc!
; ============================================================================

bits 64
default rel

global _start

section .text
%include "os/tiny_c.inc"

_start:
    mov r12,[rsp]                       ; argc
    cmp r12,2
    jb .usage
    mov rdi,[rsp+16]                    ; argv[1] = path
    xor esi,esi                         ; O_RDONLY
    xor edx,edx
    mov eax,2                           ; sys_open
    syscall
    test rax,rax
    js .open_err
    mov r13,rax                         ; fd

    ; Read up to 65535 bytes into src_buf
    xor ebx,ebx
.rd_lp:
    mov edi,r13d
    lea rsi,[src_buf+rbx]
    mov edx,65535
    sub edx,ebx
    jle .rd_done
    xor eax,eax                         ; sys_read
    syscall
    test rax,rax
    jle .rd_done
    add ebx,eax
    jmp .rd_lp
.rd_done:
    mov byte [src_buf+rbx],0
    mov edi,r13d
    mov eax,3                           ; sys_close
    syscall

    ; Compile with pure-NASM tiny_c_compile!
    lea rdi,[src_buf]
    mov esi,ebx
    lea rdx,[code_buf]
    lea rcx,[data_buf]
    lea r8,[meta_buf]
    lea r9,[err_buf]
    call tiny_c_compile
    test eax,eax
    jnz .comp_ok

    lea rdi,[k_comp_err]
    call out_z
    lea rdi,[err_buf]
    call out_z
    call out_nl
    mov edi,2
    jmp .exit

.comp_ok:
    lea rdi,[k_comp_ok]
    call out_z
    mov eax,[meta_buf+TC_META_CODE_LEN]
    call out_s64
    call out_nl

    ; 1. Run main() if present
    mov ecx,[meta_buf+TC_META_PC_MAIN]
    cmp ecx,0
    jl .chk_init
    lea rdi,[code_buf]
    lea rsi,[data_buf]
    lea rdx,[meta_buf]
    xor r8d,r8d
    xor r9d,r9d
    call tiny_c_exec
    test edx,edx
    jnz .run_fault
    push rax
    lea rdi,[k_main_ret]
    call out_z
    pop rax
    call out_s64
    call out_nl

.chk_init:
    ; 2. Run on_init() if present
    mov ecx,[meta_buf+TC_META_PC_INIT]
    cmp ecx,0
    jl .chk_keys
    lea rdi,[code_buf]
    lea rsi,[data_buf]
    lea rdx,[meta_buf]
    xor r8d,r8d
    xor r9d,r9d
    call tiny_c_exec
    test edx,edx
    jnz .run_fault

.chk_keys:
    ; 3. Dispatch comma-separated keys from argv[2] to on_key(k)
    cmp r12,3
    jb .chk_ticks
    mov ecx,[meta_buf+TC_META_PC_KEY]
    cmp ecx,0
    jl .chk_ticks
    mov r14,[rsp+24]                    ; argv[2]
.key_lp:
    mov al,[r14]
    test al,al
    jz .chk_ticks
    cmp al,','
    jne .key_tok
    inc r14
    jmp .key_lp
.key_tok:
    ; Check "0xHH" hex keycode
    cmp al,'0'
    jne .key_ch
    cmp byte [r14+1],'x'
    jne .key_ch
    add r14,2
    xor r8d,r8d
.khlp:
    movzx eax,byte [r14]
    cmp al,'0'
    jb .khdone
    cmp al,'9'
    jbe .khd
    or al,32
    cmp al,'a'
    jb .khdone
    cmp al,'f'
    ja .khdone
    sub al,'a'-10
    jmp .kha
.khd:
    sub al,'0'
.kha:
    shl r8d,4
    or r8d,eax
    inc r14
    jmp .khlp
.khdone:
    jmp .key_fire
.key_ch:
    movzx r8d,byte [r14]
    inc r14
.key_fire:
    lea rdi,[code_buf]
    lea rsi,[data_buf]
    lea rdx,[meta_buf]
    mov ecx,[meta_buf+TC_META_PC_KEY]
    mov r9d,1                           ; has_arg0 = 1
    call tiny_c_exec
    test edx,edx
    jnz .run_fault
    jmp .key_lp

.chk_ticks:
    ; 4. Run on_tick() N times from argv[3]
    cmp r12,4
    jb .chk_draw
    mov ecx,[meta_buf+TC_META_PC_TICK]
    cmp ecx,0
    jl .chk_draw
    mov rsi,[rsp+32]
    xor r14d,r14d
.tlp_parse:
    movzx eax,byte [rsi]
    sub eax,'0'
    cmp eax,9
    ja .tlp_run
    imul r14d,10
    add r14d,eax
    inc rsi
    jmp .tlp_parse
.tlp_run:
    test r14d,r14d
    jz .chk_draw
    lea rdi,[code_buf]
    lea rsi,[data_buf]
    lea rdx,[meta_buf]
    mov ecx,[meta_buf+TC_META_PC_TICK]
    xor r8d,r8d
    xor r9d,r9d
    call tiny_c_exec
    test edx,edx
    jnz .run_fault
    dec r14d
    jmp .tlp_run

.chk_draw:
    ; 5. Run on_draw() if present
    mov ecx,[meta_buf+TC_META_PC_DRAW]
    cmp ecx,0
    jl .ok_exit
    lea rdi,[code_buf]
    lea rsi,[data_buf]
    lea rdx,[meta_buf]
    xor r8d,r8d
    xor r9d,r9d
    call tiny_c_exec
    test edx,edx
    jnz .run_fault

.ok_exit:
    xor edi,edi
    jmp .exit

.run_fault:
    push rdx
    lea rdi,[k_fault]
    call out_z
    pop rax
    call out_s64
    lea rdi,[k_colon]
    call out_z
    lea rdi,[tc_vm_err]
    call out_z
    call out_nl
    mov edi,3
    jmp .exit

.open_err:
    lea rdi,[k_open_err]
    call out_z
    mov edi,1
    jmp .exit

.usage:
    lea rdi,[k_usage]
    call out_z
    mov edi,1
.exit:
    mov eax,60                          ; sys_exit
    syscall

; ----------------------------------------------------------------------------
; Host OS mock callback: tc_os_call(edi=fn_id, rsi=args_u64, edx=nargs, rcx=data_base)
; Logs draw calls cleanly to stdout & returns deterministic hardware metrics.
; ----------------------------------------------------------------------------
tc_os_call:
    push rbx
    push r12
    push r13
    mov ebx,edi                         ; fn_id
    mov r12,rsi                         ; args
    mov r13,rcx                         ; data_base

    cmp ebx,SYS_WIN_W
    je .win_w
    cmp ebx,SYS_WIN_H
    je .win_h
    cmp ebx,SYS_TIME_MS
    je .time_ms
    cmp ebx,SYS_GPU_TEMP
    je .gpu_temp
    cmp ebx,SYS_VRAM_USED
    je .vram_u
    cmp ebx,SYS_VRAM_TOTAL
    je .vram_t
    cmp ebx,SYS_LAST_TPS
    je .tps

    cmp ebx,SYS_CLEAR
    je .d_clear
    cmp ebx,SYS_RECT
    je .d_rect
    cmp ebx,SYS_BOX
    je .d_box
    cmp ebx,SYS_TEXT
    je .d_text
    cmp ebx,SYS_TEXT2
    je .d_text2
    cmp ebx,SYS_NUM
    je .d_num
    cmp ebx,SYS_NUM2
    je .d_num2
    xor eax,eax
    jmp .ret

.win_w: mov eax,464
    jmp .ret
.win_h: mov eax,664
    jmp .ret
.time_ms:
    add qword [mock_ms],50
    mov rax,[mock_ms]
    jmp .ret
.gpu_temp: mov eax,48
    jmp .ret
.vram_u: mov eax,22500
    jmp .ret
.vram_t: mov eax,24576
    jmp .ret
.tps: mov eax,215
    jmp .ret

.d_clear:
    lea rdi,[k_d_clear]
    call out_z
    mov rax,[r12+0]
    call out_hex6
    call out_rp_nl
    xor eax,eax
    jmp .ret

.d_rect:
    lea rdi,[k_d_rect]
    call out_z
    mov rax,[r12+0]
    call out_s64
    call out_comma
    mov rax,[r12+8]
    call out_s64
    call out_comma
    mov rax,[r12+16]
    call out_s64
    call out_comma
    mov rax,[r12+24]
    call out_s64
    call out_comma
    mov rax,[r12+32]
    call out_hex6
    call out_rp_nl
    xor eax,eax
    jmp .ret

.d_box:
    lea rdi,[k_d_box]
    call out_z
    mov rax,[r12+0]
    call out_s64
    call out_comma
    mov rax,[r12+8]
    call out_s64
    call out_comma
    mov rax,[r12+16]
    call out_s64
    call out_comma
    mov rax,[r12+24]
    call out_s64
    call out_comma
    mov rax,[r12+32]
    call out_hex6
    call out_comma
    mov rax,[r12+40]
    call out_hex6
    call out_rp_nl
    xor eax,eax
    jmp .ret

.d_text:
    lea rdi,[k_d_text]
    jmp .d_t_common
.d_text2:
    lea rdi,[k_d_text2]
.d_t_common:
    call out_z
    mov rax,[r12+0]
    call out_s64
    call out_comma
    mov rax,[r12+8]
    call out_s64
    lea rdi,[k_cq]
    call out_z
    mov rax,[r12+16]                    ; data_buf string offset
    cmp rax,TC_DATA_GUARD
    jb .bad_s
    cmp rax,TC_DATA_TOTAL
    jae .bad_s
    lea rdi,[r13+rax]
    call out_z
.bad_s:
    lea rdi,[k_qc]
    call out_z
    mov rax,[r12+24]
    call out_hex6
    call out_rp_nl
    xor eax,eax
    jmp .ret

.d_num:
    lea rdi,[k_d_num]
    jmp .d_n_common
.d_num2:
    lea rdi,[k_d_num2]
.d_n_common:
    call out_z
    mov rax,[r12+0]
    call out_s64
    call out_comma
    mov rax,[r12+8]
    call out_s64
    call out_comma
    mov rax,[r12+16]
    call out_s64
    call out_comma
    mov rax,[r12+24]
    call out_hex6
    call out_rp_nl
    xor eax,eax

.ret:
    pop r13
    pop r12
    pop rbx
    ret

; Minimal stdout helpers
out_n:
    ; rsi=buf, rdx=len
    push rax
    push rcx
    push rdi
    push r11
    mov eax,1
    mov edi,1
    syscall
    pop r11
    pop rdi
    pop rcx
    pop rax
    ret

out_z:
    push rsi
    push rdx
    mov rsi,rdi
    xor edx,edx
.lp:
    cmp byte [rsi+rdx],0
    je .go
    inc edx
    jmp .lp
.go:
    call out_n
    pop rdx
    pop rsi
    ret

out_nl:
    lea rsi,[k_nl]
    mov edx,1
    jmp out_n

out_comma:
    lea rsi,[k_comma]
    mov edx,1
    jmp out_n

out_rp_nl:
    lea rsi,[k_rp_nl]
    mov edx,2
    jmp out_n

out_s64:
    push rbx
    push rcx
    push rdx
    sub rsp,32
    mov rbx,rax
    xor r8d,r8d
    test rbx,rbx
    jns .pos
    mov r8d,1
    neg rbx
.pos:
    lea rcx,[rsp+31]
    mov byte [rcx],0
    mov rax,rbx
    test rax,rax
    jnz .div
    dec rcx
    mov byte [rcx],'0'
    jmp .sgn
.div:
    test rax,rax
    jz .sgn
    xor edx,edx
    mov r9,10
    div r9
    add dl,'0'
    dec rcx
    mov [rcx],dl
    jmp .div
.sgn:
    test r8d,r8d
    jz .pr
    dec rcx
    mov byte [rcx],'-'
.pr:
    mov rdi,rcx
    call out_z
    add rsp,32
    pop rdx
    pop rcx
    pop rbx
    ret

out_hex6:
    push rbx
    push rcx
    sub rsp,16
    mov rbx,rax
    mov word [rsp],'0x'
    mov ecx,6
.hlp:
    mov rax,rbx
    rol eax,12                          ; top 24 bits? Better shift explicitly:
    jmp .h2
.h2:
    mov ecx,6
    lea rdi,[rsp+2]
.h3:
    mov edx,ecx
    dec edx
    shl edx,2
    mov rax,rbx
    push rcx
    mov ecx,edx
    shr rax,cl
    pop rcx
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .hs
    add al,39
.hs:
    mov [rdi],al
    inc rdi
    dec ecx
    jnz .h3
    mov byte [rdi],0
    mov rdi,rsp
    call out_z
    add rsp,16
    pop rcx
    pop rbx
    ret

section .rodata
k_usage:    db 'Usage: test_tiny_c <file.c> [keys] [ticks]',10,0
k_open_err: db 'ERR: cannot open source file',10,0
k_comp_err: db 'COMPILE_ERR: ',0
k_comp_ok:  db 'COMPILE_OK ops=',0
k_main_ret: db 'MAIN_RET=',0
k_fault:    db 'VM_FAULT=',0
k_colon:    db ': ',0
k_d_clear:  db 'DRAW clear(',0
k_d_rect:   db 'DRAW rect(',0
k_d_box:    db 'DRAW box(',0
k_d_text:   db 'DRAW text(',0
k_d_text2:  db 'DRAW text2(',0
k_d_num:    db 'DRAW num(',0
k_d_num2:   db 'DRAW num2(',0
k_cq:       db ',"',0
k_qc:       db '",',0
k_comma:    db ','
k_nl:       db 10
k_rp_nl:    db ')',10

section .bss
mock_ms:    resq 1
src_buf:    resb 65536
code_buf:   resb 32768
data_buf:   resb 32768
meta_buf:   resb 64
err_buf:    resb 128
%include "os/tiny_c_state.inc"
