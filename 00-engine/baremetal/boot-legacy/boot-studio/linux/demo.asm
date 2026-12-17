bits 64
default rel
%include "fb_abi.inc"
extern fb_validate, fbdev_view, dumb_create, dumb_release, demo_draw
global _start
section .text
_start:
    cld
    cmp qword [rsp], 2
    jb .usage
    mov rdi, [rsp+16]
    lea rsi, [opt_raw]
    call equals
    je .raw
    mov rdi, [rsp+16]
    lea rsi, [opt_fb]
    call equals
    je .fb
    mov rdi, [rsp+16]
    lea rsi, [opt_drm]
    call equals
    jne .usage
    cmp qword [rsp], 3
    jne .usage
    mov rdi, [rsp+24]
    call open_rw
    js .fail
    mov ebx, eax
    mov esi, ebx
    lea rdi, [surface]
    mov edx, 1024
    mov ecx, 768
    lea r8, [handle]
    call dumb_create
    test rax, rax
    js .fail
    call last_frame
    lea rdi, [surface]
    mov esi, ebx
    mov edx, [handle]
    call dumb_release
    test rax, rax
    js .fail
    jmp .ok
.raw:
    cmp qword [rsp], 2
    jne .usage
    lea rdi, [surface]
    lea rax, [raw_pixels]
    mov [rdi+Surface.pixels], rax
    call fb_validate
    test eax, eax
    jnz .fail
    call last_frame
    lea rsi, [raw_pixels]
    mov edx, 1024*768*4
.write:
    mov eax, 1
    mov edi, 1
    syscall
    cmp rax, -4
    je .write
    test rax, rax
    jle .fail
    add rsi, rax
    sub rdx, rax
    jnz .write
    jmp .ok
.fb:
    cmp qword [rsp], 2
    jne .usage
    lea rdi, [fb_path]
    call open_rw
    js .fail
    mov ebx, eax
    mov edi, eax
    mov esi, 0x4602                 ; FBIOGET_FSCREENINFO
    lea rdx, [fix]
    mov eax, 16
    syscall
    test rax, rax
    js .fail
    mov esi, 0x4600                 ; FBIOGET_VSCREENINFO
    lea rdx, [var]
    mov eax, 16
    syscall
    test rax, rax
    js .fail
    xor edi, edi
    mov esi, [fix+24]               ; smem_len
    mov edx, 3
    mov r10d, 1
    mov r8d, ebx
    xor r9d, r9d
    mov eax, 9
    syscall
    cmp rax, -4095
    jae .fail
    mov rsi, rax
    mov edx, [fix+24]
    lea rdi, [surface]
    lea rcx, [fix]
    lea r8, [var]
    call fbdev_view
    test eax, eax
    jnz .fail
    xor ebp, ebp
.loop:
    lea rdi, [surface]
    mov esi, ebp
    mov edx, MODE_LINUX
    call demo_draw
    lea rdi, [delay]
    xor esi, esi
    mov eax, 35
    syscall
    inc ebp
    cmp ebp, DEMO_LAST
    jbe .loop
.ok:
    xor edi, edi
    jmp .exit
.usage:
    lea rsi, [usage]
    mov edx, usage_len
    jmp .error
.fail:
    lea rsi, [failure]
    mov edx, failure_len
.error:
    mov eax, 1
    mov edi, 2
    syscall
    mov edi, 1
.exit:
    mov eax, 60
    syscall
last_frame:
    lea rdi, [surface]
    mov esi, DEMO_LAST
    mov edx, MODE_LINUX
    jmp demo_draw
equals:
    mov al, [rdi]
    cmp al, [rsi]
    jne .end
    inc rdi
    inc rsi
    test al, al
    jnz equals
.end:
    ret
open_rw:
    mov eax, 2
    mov esi, 2
    xor edx, edx
    syscall
    test rax, rax
    ret
section .rodata
opt_raw: db '--raw',0
opt_fb: db '--fb0',0
opt_drm: db '--drm',0
fb_path: db '/dev/fb0',0
usage: db 'Usage: boot_ui_demo --raw | --fb0 | --drm /dev/dri/cardN',10
usage_len equ $-usage
failure: db 'Unable to map, render, or write framebuffer.',10
failure_len equ $-failure
delay: dq 0,16666667
section .data
surface: dq 0,1024*768*4
         dd 1024,768,4096,FB_BGRX
section .bss align=8
handle: resd 1
fix: resb 80
var: resb 160
raw_pixels: resb 1024*768*4
section .note.GNU-stack noalloc noexec nowrite progbits
