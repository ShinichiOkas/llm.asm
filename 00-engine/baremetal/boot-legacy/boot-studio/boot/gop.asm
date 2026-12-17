bits 64
default rel
%include "fb_abi.inc"
extern fb_validate, guest_run
global efi_main

section .text
; UEFI x64 entry and firmware calls use the Microsoft ABI with shadow space.
efi_main:
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    sub rsp, 64
    cld
    mov r12, [rdx+96]               ; EFI_SYSTEM_TABLE.BootServices
    xor ecx, ecx
    xor edx, edx
    xor r8d, r8d
    xor r9d, r9d
    call [r12+256]                  ; SetWatchdogTimer(0,...)
    lea rcx, [gop_guid]
    xor edx, edx
    lea r8, [rsp+32]
    call [r12+320]                  ; LocateProtocol
    test rax, rax
    js .return
    mov rbx, [rsp+32]
    xor r13d, r13d
.query:
    mov rax, [rbx+24]               ; GOP.Mode
    cmp r13d, [rax]                 ; MaxMode
    jae .unsupported
    mov rcx, rbx
    mov edx, r13d
    lea r8, [rsp+40]                ; SizeOfInfo
    lea r9, [rsp+48]                ; Info
    call [rbx]                      ; QueryMode
    test rax, rax
    js .next
    mov rcx, [rsp+48]
    xor esi, esi
    cmp qword [rsp+40], 36
    jb .free
    cmp dword [rcx+4], WIDTH
    jne .free
    cmp dword [rcx+8], HEIGHT
    jne .free
    cmp dword [rcx+12], 1           ; RGB reserved or BGR reserved
    ja .free
    inc esi
.free:
    call [r12+72]                   ; FreePool
    test esi, esi
    jnz .select
.next:
    inc r13d
    jmp .query
.select:
    mov rcx, rbx
    mov edx, r13d
    call [rbx+8]                    ; SetMode
    test rax, rax
    js .return
    mov rdx, [rbx+24]
    lea rdi, [surface]
    mov rcx, [rdx+24]               ; FrameBufferBase
    mov [rdi+Surface.pixels], rcx
    mov rcx, [rdx+32]
    mov [rdi+Surface.bytes], rcx
    mov rdx, [rdx+8]                ; current Info
    mov eax, [rdx+32]               ; PixelsPerScanLine
    cmp eax, 0x3fffffff
    ja .unsupported
    shl eax, 2
    mov [rdi+Surface.pitch], eax
    mov eax, [rdx+12]
    xor eax, 1
    mov [rdi+Surface.format], eax
    call fb_validate
    test eax, eax
    jnz .unsupported
    lea rdi, [surface]
    mov esi, MODE_GOP
    ; The demo now owns the emulated UART. OVMF's periodic console-input
    ; poll otherwise races our frame commands. No further firmware calls.
    cli
    call guest_run
.unsupported:
    mov rax, 0x8000000000000003
.return:
    add rsp, 64
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    ret

section .data
align 8
surface: dq 0,0
         dd WIDTH,HEIGHT,0,0
; Keep a base relocation for PE/COFF loaders rebasing the application.
image_anchor: dq efi_main
gop_guid: dd 0x9042a9de
          dw 0x23dc,0x4a38
          db 0x96,0xfb,0x7a,0xde,0xd0,0x80,0x51,0x6a
