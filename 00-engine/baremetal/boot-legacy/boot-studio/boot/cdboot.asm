; El Torito no-emulation entry. xorriso patches bytes 8..63.
bits 16
org 0x7c00
    jmp 0:start
    times 8-($-$$) db 0
    dd 0
image_lba: dd 0
image_bytes: dd 0
    times 64-($-$$) db 0
start:
    cli
    xor ax, ax
    mov ds, ax
    mov ss, ax
    mov sp, 0x7c00
    sti
    mov eax, [image_lba]
    inc eax
    mov [dap_lba], eax
    mov eax, [image_bytes]
    sub eax, 2048
    jbe fail
    add eax, 2047
    shr eax, 11
    cmp eax, 32                 ; transfer stays in one 64 KiB segment
    ja fail
    mov [dap_count], ax
    mov si, dap
    mov ah, 0x42
    int 0x13                    ; DL retains the BIOS boot drive
    jc fail
    jmp 0x1000:0
fail:
    mov ax, 0x0e45
    int 0x10
    cli
    hlt
    jmp fail
align 4
dap: db 16, 0
dap_count: dw 0
    dw 0, 0x1000
dap_lba: dq 0
times 510-($-$$) db 0
dw 0xaa55
times 2048-($-$$) db 0
