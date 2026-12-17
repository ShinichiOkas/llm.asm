; QEMU standard VGA, only the emulated 1234:1111 device on PCI bus 0.
%include "fb_abi.inc"
section .entry progbits alloc exec nowrite
bits 16
global bios_entry
extern fb_validate, guest_run
bios_entry:
    cli
    cld
    mov ax, cs
    mov ds, ax
    in al, 0x92
    or al, 2
    out 0x92, al
    lgdt [gdtr-bios_entry]
    mov eax, cr0
    or eax, 1
    mov cr0, eax
    jmp dword 0x08:protected_mode
align 8
gdt:
    dq 0, 0x00cf9a000000ffff, 0x00cf92000000ffff, 0x00af9a000000ffff
gdtr: dw gdtr-gdt-1
      dd gdt

bits 32
protected_mode:
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov esp, 0x90000
    mov ebx, 0x80000000
.slot:
    mov dx, 0xcf8
    mov eax, ebx
    out dx, eax
    mov dx, 0xcfc
    in eax, dx
    cmp eax, 0x11111234
    je .found
    add ebx, 1 << 11
    cmp ebx, 0x80010000
    jb .slot
.halt:
    hlt
    jmp .halt
.found:
    mov dx, 0xcf8
    lea eax, [ebx+0x10]
    out dx, eax
    mov dx, 0xcfc
    in eax, dx
    and eax, 0xfffffff0
    mov [surface+Surface.pixels], eax

%macro DISPI 2
    mov dx, 0x1ce
    mov ax, %1
    out dx, ax
    inc dx
    mov ax, %2
    out dx, ax
%endmacro
    DISPI 4, 0
    DISPI 1, WIDTH
    DISPI 2, HEIGHT
    DISPI 3, 32
    DISPI 6, WIDTH
    DISPI 4, 0x41
    ; PML4 0x2000, PDPT 0x3000, four 2 MiB page directories from 0x4000.
    xor eax, eax
    mov edi, 0x2000
    mov ecx, 0x6000/4
    rep stosd
    mov dword [0x2000], 0x3003
    mov edi, 0x3000
    mov eax, 0x4003
    mov ecx, 4
.pdpt:
    stosd
    add edi, 4
    add eax, 4096
    loop .pdpt
    mov edi, 0x4000
    mov eax, 0x83
    mov ecx, 2048
.pd:
    stosd
    add edi, 4
    add eax, 0x200000
    loop .pd
    mov eax, cr4
    or eax, 1 << 5
    mov cr4, eax
    mov eax, 0x2000
    mov cr3, eax
    mov ecx, 0xc0000080
    rdmsr
    or eax, 1 << 8
    wrmsr
    mov eax, cr0
    or eax, 1 << 31
    mov cr0, eax
    jmp 0x18:long_mode

bits 64
default rel
long_mode:
    lea rdi, [surface]
    call fb_validate
    test eax, eax
    jnz .halt
    lea rdi, [surface]
    mov esi, MODE_VGA
    call guest_run
.halt:
    hlt
    jmp .halt
section .data
align 8
surface: dq 0, WIDTH*HEIGHT*4
         dd WIDTH, HEIGHT, WIDTH*4, FB_BGRX
section .note.GNU-stack noalloc noexec nowrite progbits
