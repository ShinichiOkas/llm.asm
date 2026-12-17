; ============================================================================
; pci.asm - PCI configuration space, bus scan, BARs and capabilities
;
; For any driver of a PCI or PCIe device: a network card, a USB controller, a disk. It
; knows nothing about what the device is, needs nothing from the kernel (no page tables,
; no timer) and keeps one dword of state. PCIe devices appear in the same configuration
; space; the first 256 bytes are reached through ports 0xCF8 / 0xCFC (mechanism 1), which
; holds every register used here. The extended space (offset 256 and up) is not reachable
; this way and not supported.
;
; A "cfg address" names one function: bus<<16 | dev<<11 | fn<<8.
;
;   Configuration registers
;     eax = pci_cfg_rd(edi = cfg, esi = offset)       a dword; clobbers ecx, edx
;           pci_cfg_wr(edi = cfg, esi = offset, r8d = value)   clobbers eax, ecx, edx
;           pci_enable(edi = cfg, esi = bits)         adds bits to the command register, keeps
;                                                     the rest (1 I/O, 2 memory, 4 bus master)
;     eax = pci_class(edi = cfg)                      class << 16 | subclass << 8 | prog-if
;                                                     (0x0C0330 = xHCI, 0x020000 = Ethernet)
;   Finding a device
;           pci_scan_start()                          begin at bus 0 device 0
;     eax = pci_scan_next()                           the next present function: eax = its cfg
;                                                     address, edx = vendor | device << 16;
;                                                     eax = -1 when done. Clobbers ecx, edx, esi,
;                                                     edi. Functions 1-7 are visited only on a
;                                                     multifunction device. One scan at a time;
;                                                     the other calls may be used in between.
;   BARs
;     rax = pci_bar(edi = cfg, esi = index 0..5)      physical base of a memory BAR (a 64-bit one
;                                                     takes two slots), 0 if it is an I/O BAR or
;                                                     empty. Clobbers rcx, rdx, rsi.
;     eax = pci_bar_io(edi = cfg, esi = index 0..5)   port of an I/O BAR, 0 if it is not one
;   Capabilities
;     eax = pci_cap_find(edi = cfg, esi = id)         config offset of the first capability with
;                                                     that id (0x05 MSI, 0x10 PCIe, 0x11 MSI-X,
;                                                     0x09 vendor-specific), 0 if none. Follow
;                                                     the chain with pci_cap_next.
;     eax = pci_cap_next(edi = cfg, esi = offset, edx = id)   the next one after offset, 0 = none
; ============================================================================
global pci_cfg_rd
global pci_cfg_wr
global pci_enable
global pci_class
global pci_scan_start
global pci_scan_next
global pci_bar
global pci_bar_io
global pci_cap_find
global pci_cap_next

section .text

pci_cfg_rd:
    mov     eax, edi
    or      eax, 0x80000000
    mov     ecx, esi
    and     ecx, 0xFC
    or      eax, ecx
    mov     dx, 0xCF8
    out     dx, eax
    mov     dx, 0xCFC
    in      eax, dx
    ret

pci_cfg_wr:
    mov     eax, edi
    or      eax, 0x80000000
    mov     ecx, esi
    and     ecx, 0xFC
    or      eax, ecx
    mov     dx, 0xCF8
    out     dx, eax
    mov     eax, r8d
    mov     dx, 0xCFC
    out     dx, eax
    ret

pci_class:
    mov     esi, 8
    call    pci_cfg_rd
    shr     eax, 8
    ret

; ---------------------------------------------------------------------------
; capability list: byte 0x34 holds the first offset; each has id, next. The chain is
; bounded (48 entries fit in 256 bytes) so a looped list ends.
; ---------------------------------------------------------------------------
pci_cap_find:
    mov     edx, esi                    ; id wanted
    mov     esi, 6                      ; status: bit 4 = has a capability list
    push    rdx
    call    pci_cfg_rd
    pop     rdx
    test    eax, 0x00100000
    jz      .none
    mov     esi, 0x34
    push    rdx
    call    pci_cfg_rd
    pop     rdx
    movzx   esi, al
    and     esi, 0xFC
    jmp     pci_cap_walk
.none:
    xor     eax, eax
    ret

pci_cap_next:
    push    rdx
    call    pci_cfg_rd                  ; the dword at the current capability
    pop     rdx
    movzx   esi, ah                     ; its next pointer
    and     esi, 0xFC
    ; falls into the walk

; esi = offset to look at (0 = end), edx = id
pci_cap_walk:
    push    rbx
    mov     ebx, 48
.l: test    esi, esi
    jz      .no
    dec     ebx
    jz      .no
    push    rsi
    push    rdx
    call    pci_cfg_rd
    pop     rdx
    pop     rsi
    cmp     al, dl
    je      .yes
    movzx   esi, ah
    and     esi, 0xFC
    jmp     .l
.yes:
    mov     eax, esi
    pop     rbx
    ret
.no:
    xor     eax, eax
    pop     rbx
    ret

; command register: keep what is set, add esi
pci_enable:
    push    rbx
    mov     ebx, esi
    mov     esi, 4
    call    pci_cfg_rd
    movzx   r8d, ax                     ; the status half is write-1-to-clear: leave it out
    or      r8d, ebx
    mov     esi, 4
    call    pci_cfg_wr
    pop     rbx
    ret

; ---------------------------------------------------------------------------
; the scan counter is bus<<8 | dev<<3 | fn, so pos << 8 is the cfg address
; ---------------------------------------------------------------------------
pci_scan_start:
    mov     dword [rel scan_pos], 0
    ret

pci_scan_next:
.again:
    mov     eax, [rel scan_pos]
    cmp     eax, 0x10000
    jae     .end
    lea     edx, [rax + 1]
    mov     [rel scan_pos], edx
    shl     eax, 8
    mov     edi, eax                    ; cfg address
    xor     esi, esi
    call    pci_cfg_rd
    cmp     ax, 0xFFFF
    jne     .present
    test    edi, 0x700                  ; nothing at function 0: skip the other seven
    jnz     .again
    or      dword [rel scan_pos], 7
    inc     dword [rel scan_pos]
    jmp     .again
.present:
    mov     edx, eax                    ; id
    test    edi, 0x700
    jnz     .ret
    mov     esi, 0x0C
    push    rdx
    call    pci_cfg_rd
    pop     rdx
    test    eax, 0x00800000             ; multifunction?
    jnz     .ret
    or      dword [rel scan_pos], 7     ; no: the next call starts at the next device
    inc     dword [rel scan_pos]
.ret:
    mov     eax, edi
    ret
.end:
    mov     eax, -1
    ret

; ---------------------------------------------------------------------------
pci_bar:
    lea     esi, [rsi*4 + 0x10]
    push    rbx
    mov     ebx, esi
    call    pci_cfg_rd
    test    eax, 1
    jnz     .none
    mov     edx, eax
    and     eax, ~0xF
    and     edx, 6
    cmp     edx, 4                      ; 64-bit: the upper half is in the next BAR
    jne     .done
    push    rax
    lea     esi, [rbx + 4]
    call    pci_cfg_rd
    shl     rax, 32
    pop     rdx
    or      rax, rdx
.done:
    pop     rbx
    ret
.none:
    xor     eax, eax
    pop     rbx
    ret

pci_bar_io:
    lea     esi, [rsi*4 + 0x10]
    call    pci_cfg_rd
    test    eax, 1
    jz      .none
    and     eax, 0xFFFC
    ret
.none:
    xor     eax, eax
    ret

section .bss
scan_pos:       resd 1
