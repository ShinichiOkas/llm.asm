bits 64
default rel
%include "fb_abi.inc"
extern demo_draw
global guest_run
section .text
; Start at frame 0. The capture driver takes ownership by replying 'S'.
; Without a driver, advance using the emulated PC interval timer.
guest_run:
    push r12
    push r13
    push r14
    mov r12, rdi
    mov r13d, esi
    xor r14d, r14d
    mov dx, 0x3fb
    mov al, 0x80
    out dx, al
    mov dx, 0x3f8
    mov al, 1
    out dx, al
    inc dx
    xor al, al
    out dx, al
    mov dx, 0x3fb
    mov al, 3
    out dx, al
    call draw
    lea rsi, [hello]
.greet:
    lodsb
    test al, al
    jz .handshake
    call serial_put
    jmp .greet
.handshake:
    mov ecx, 120
.wait:
    call serial_get
    cmp al, 'S'
    je .ack
    call tick
    loop .wait
.auto:
    call tick
    inc r14d
    call draw
    cmp r14d, DEMO_LAST
    jb .auto
    jmp .rest
.ack:
    mov al, 'F'
    call serial_put
    mov eax, r14d
    call serial_put
    cmp r14d, DEMO_LAST
    je .rest
.command:
    pause
    call serial_get
    cmp al, 'N'
    jne .command
    inc r14d
    call draw
    jmp .ack
.rest:
    hlt
    jmp .rest
draw:
    mov rdi, r12
    mov esi, r14d
    mov edx, r13d
    jmp demo_draw
serial_put:
    mov ah, al
    mov dx, 0x3fd
.wait:
    in al, dx
    test al, 0x20
    jz .wait
    mov dx, 0x3f8
    mov al, ah
    out dx, al
    ret
serial_get:
    mov dx, 0x3fd
    in al, dx
    and al, 1
    jz .end
    mov dx, 0x3f8
    in al, dx
.end:
    ret
; Channel 2, mode 0 one-shot, 1193182 / 60 counts, speaker disabled.
tick:
    in al, 0x61
    and al, 0xfc
    out 0x61, al
    mov al, 0xb0
    out 0x43, al
    mov al, 19886 & 255
    out 0x42, al
    mov al, 19886 >> 8
    out 0x42, al
    in al, 0x61
    or al, 1
    out 0x61, al
.wait:
    pause
    in al, 0x61
    test al, 0x20
    jz .wait
    ret
section .rodata
hello: db 'BOOT-STUDIO/1',10,0
%ifidn __OUTPUT_FORMAT__,elf64
section .note.GNU-stack noalloc noexec nowrite progbits
%endif
