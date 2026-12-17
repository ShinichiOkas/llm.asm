; ============================================================================
; e1000.asm - Intel e1000 (8254x) Ethernet driver, polled, raw frames
;
; A minimal network card driver for the bare-metal kernels: no interrupts, no
; protocol stack. It hands the caller whole Ethernet frames and takes whole
; Ethernet frames; ARP / IP / UDP live in whatever sits on top.
;
; API (System V, callee-saved rbx rbp r12-r15 preserved)
;   int e1000_init(uint32 tsc_mhz /*edi, 0 = unknown*/)
;                                 eax = 0 ok, -1 no supported NIC / BAR unusable
;   int e1000_link(void)          eax = 1 if the link is up (frames may still be lost
;                                 for a moment after link-up: retry)
;   int e1000_send(void *frame /*rdi*/, uint32 len /*esi*/)
;                                 eax = 0 queued, -1 ring full / bad length.
;                                 len 1..1514 (no FCS); short frames are padded
;   int e1000_recv(void *buf /*rdi*/, uint32 max /*esi*/)
;                                 eax = frame length copied (FCS stripped), 0 = none
;   e1000_mac                     6 bytes: the card's MAC address (after init)
;
; PCI access, the register window and delays come from shared/pci/pci.asm and nicutil.asm (see their headers).
;
; Assumptions: kernel image virtual address == physical address and below
; 4 GiB (the rings and buffers in .bss are used for DMA).
;
; Devices: the 8254x parts that pci.ids (the PCI ID database) lists as 82540,
; 82541, 82543GC, 82545, 82546 and 82547 gigabit controllers (copper / LOM or
; unlabelled; the fiber, 82542 and 82544 ones are left out), and the 82574L. They
; share the 82540EM register layout. 82540EM (0x100E, QEMU's `-device e1000`) is the only one that has
; run; the 82574L (0x10D3) also works on QEMU's e1000e model, but real 82574 silicon
; may need extra bits that are not set here.
;
; The reset, link, MAC, ring and RCTL / TCTL / TIPG sequence follows this repo's
; 00-engine/baremetal/drivers/net_e1000 driver (same init order, same register
; values) and Intel's 8254x Software Developer's Manual. This file differs in the
; API (raw frames, polled), bus mastering after the reset, and bounded waits.
; Not supported: the PCH-integrated e1000e parts (82579, I217, I218, I219) with
; their PHY semaphore / ULP handling, and 82571/72/73; MSI/MSI-X; jumbo frames; offloads.
; ============================================================================

global e1000_init
global e1000_link
global e1000_send
global e1000_recv
global e1000_mac
extern pci_scan_start, pci_scan_next, pci_enable, pci_bar, nic_map, nic_udelay

; register offsets
%define R_CTRL      0x0000
%define R_STATUS    0x0008
%define R_EERD      0x0014
%define R_ICR       0x00C0
%define R_IMC       0x00D8
%define R_RCTL      0x0100
%define R_TCTL      0x0400
%define R_TIPG      0x0410
%define R_RDBAL     0x2800
%define R_RDBAH     0x2804
%define R_RDLEN     0x2808
%define R_RDH       0x2810
%define R_RDT       0x2818
%define R_TDBAL     0x3800
%define R_TDBAH     0x3804
%define R_TDLEN     0x3808
%define R_TDH       0x3810
%define R_TDT       0x3818
%define R_MTA       0x5200
%define R_RAL0      0x5400
%define R_RAH0      0x5404

%define NRX         32                  ; power of two
%define NTX         16                  ; power of two
%define BUFSZ       2048

section .text

; ---------------------------------------------------------------------------
; e1000_init
; ---------------------------------------------------------------------------
e1000_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    cld
    mov     qword [rel g_base], 0
    call    pci_scan_start
.scan:
    call    pci_scan_next
    cmp     eax, -1
    je      .fail
    mov     r15d, eax                   ; cfg address
    cmp     dx, 0x8086
    jne     .scan
    shr     edx, 16                     ; device id
    lea     rax, [rel e1000_ids]
.id:
    movzx   ecx, word [rax]
    test    ecx, ecx
    jz      .scan
    cmp     ecx, edx
    je      .found
    add     rax, 2
    jmp     .id

.found:
    mov     edi, r15d                   ; memory space only: bus master comes after the reset
    mov     esi, 0x02
    call    pci_enable
    mov     edi, r15d                   ; BAR0 (an I/O BAR is not what we want)
    xor     esi, esi
    call    pci_bar
    test    rax, rax
    jz      .fail
    mov     rdi, rax
    call    nic_map
    test    rax, rax
    jz      .fail
    mov     rbx, rax                    ; rbx = register base
    mov     [rel g_base], rbx

    ; reset
    mov     dword [rbx + R_IMC], 0xFFFFFFFF
    mov     dword [rbx + R_RCTL], 0
    mov     dword [rbx + R_TCTL], 0
    mov     eax, [rbx + R_CTRL]
    or      eax, 1 << 26                ; RST
    mov     [rbx + R_CTRL], eax
    mov     ecx, 20000                  ; 20 ms
    call    nic_udelay
    mov     r12d, 100                   ; wait for RST to self-clear (<= 100 ms)
.rst:
    test    dword [rbx + R_CTRL], 1 << 26
    jz      .rstdone
    mov     ecx, 1000
    call    nic_udelay
    dec     r12d
    jnz     .rst
    jmp     .fail                       ; RST never cleared: not a card we can drive
.rstdone:
    mov     edi, r15d                   ; the device is idle now: let it master the bus
    mov     esi, 0x04
    call    pci_enable
    mov     dword [rbx + R_IMC], 0xFFFFFFFF
    mov     eax, [rbx + R_ICR]          ; read-to-clear pending causes

    ; link: set link up + auto speed detect, leave the PHY / VLAN bits off
    mov     eax, [rbx + R_CTRL]
    or      eax, (1 << 6) | (1 << 5)    ; SLU, ASDE
    and     eax, ~((1 << 3) | (1 << 7) | (1 << 30) | (1 << 31))  ; LRST ILOS VME PHY_RST
    mov     [rbx + R_CTRL], eax

    ; MAC: receive address 0 if the hardware loaded it, else the EEPROM
    mov     eax, [rbx + R_RAH0]
    test    eax, 0x80000000             ; AV
    jz      .eeprom
    mov     ecx, [rbx + R_RAL0]
    lea     rdx, [rel e1000_mac]
    mov     [rdx], ecx
    mov     [rdx + 4], ax
    jmp     .mac_ok
.eeprom:
    lea     r13, [rel e1000_mac]
    xor     r12d, r12d
.ew:
    mov     eax, r12d
    shl     eax, 8
    or      eax, 1                      ; START | address
    mov     [rbx + R_EERD], eax
    mov     r14d, 1000
.ep:
    mov     eax, [rbx + R_EERD]
    test    eax, 0x10                   ; DONE
    jnz     .edone
    mov     ecx, 10
    call    nic_udelay
    dec     r14d
    jnz     .ep
    jmp     .fail                       ; no MAC: give up
.edone:
    shr     eax, 16
    mov     [r13 + r12*2], ax
    inc     r12d
    cmp     r12d, 3
    jb      .ew
    mov     eax, [r13]
    mov     [rbx + R_RAL0], eax
    movzx   eax, word [r13 + 4]
    or      eax, 0x80000000
    mov     [rbx + R_RAH0], eax
.mac_ok:
    ; clear the multicast table
    xor     eax, eax
.mta:
    mov     dword [rbx + R_MTA + rax*4], 0
    inc     eax
    cmp     eax, 128
    jb      .mta

    ; RX ring: every descriptor owns one 2 KiB buffer
    lea     rsi, [rel rx_desc]
    lea     rdi, [rel rx_buf]
    xor     ecx, ecx
.rx:
    mov     [rsi], rdi
    mov     qword [rsi + 8], 0
    add     rsi, 16
    add     rdi, BUFSZ
    inc     ecx
    cmp     ecx, NRX
    jb      .rx
    lea     rax, [rel rx_desc]
    mov     [rbx + R_RDBAL], eax
    shr     rax, 32
    mov     [rbx + R_RDBAH], eax
    mov     dword [rbx + R_RDLEN], NRX * 16
    mov     dword [rbx + R_RDH], 0
    mov     dword [rbx + R_RDT], NRX - 1
    mov     dword [rel g_rx_next], 0
    ; EN | BAM | SECRC, 2048-byte buffers, unicast to RA0 only
    mov     dword [rbx + R_RCTL], (1 << 1) | (1 << 15) | (1 << 26)

    ; TX ring: descriptors start "done" so the first send finds them free
    lea     rsi, [rel tx_desc]
    lea     rdi, [rel tx_buf]
    xor     ecx, ecx
.tx:
    mov     [rsi], rdi
    mov     qword [rsi + 8], 0
    mov     byte [rsi + 12], 1          ; DD
    add     rsi, 16
    add     rdi, BUFSZ
    inc     ecx
    cmp     ecx, NTX
    jb      .tx
    lea     rax, [rel tx_desc]
    mov     [rbx + R_TDBAL], eax
    shr     rax, 32
    mov     [rbx + R_TDBAH], eax
    mov     dword [rbx + R_TDLEN], NTX * 16
    mov     dword [rbx + R_TDH], 0
    mov     dword [rbx + R_TDT], 0
    mov     dword [rel g_tx_next], 0
    mov     dword [rbx + R_TIPG], 0x0060200A
    ; EN | PSP | CT=0x10 | COLD=0x40
    mov     dword [rbx + R_TCTL], (1 << 1) | (1 << 3) | (0x10 << 4) | (0x40 << 12)

    xor     eax, eax
    jmp     .ret
.fail:
    mov     qword [rel g_base], 0
    mov     eax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ---------------------------------------------------------------------------
; e1000_link -> eax = 1 if STATUS.LU. LU can precede a usable link: QEMU's
; emulated PHY takes ~1.5 s after init before frames flow, and real hardware
; may drop the first frames after link-up too. Callers should retry.
; ---------------------------------------------------------------------------
e1000_link:
    mov     rax, [rel g_base]
    test    rax, rax
    jz      .no
    mov     eax, [rax + R_STATUS]
    shr     eax, 1
    and     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; ---------------------------------------------------------------------------
; e1000_send: rdi = frame, esi = length (1..1514) -> eax 0 / -1
; ---------------------------------------------------------------------------
e1000_send:
    lea     eax, [rsi - 1]
    cmp     eax, 1514                   ; len 1..1514 (unsigned compare also rejects 0)
    jae     .bad
    cmp     qword [rel g_base], 0
    je      .bad
    mov     r11d, [rel g_tx_next]
    mov     edx, r11d
    shl     edx, 4
    lea     r8, [rel tx_desc]
    add     r8, rdx
    test    byte [r8 + 12], 1           ; DD: the NIC finished with this slot
    jz      .bad
    mov     edx, r11d
    imul    edx, BUFSZ
    lea     r9, [rel tx_buf]
    add     r9, rdx
    mov     r10d, esi
    mov     rsi, rdi
    mov     rdi, r9
    mov     ecx, r10d
    cld
    rep     movsb
    cmp     r10d, 60                    ; pad to the 60-byte minimum
    jae     .padded
    mov     ecx, 60
    sub     ecx, r10d
    xor     eax, eax
    rep     stosb
    mov     r10d, 60
.padded:
    mov     [r8 + 8], r10w              ; length
    mov     byte [r8 + 11], 0x0B        ; EOP | IFCS | RS
    mov     byte [r8 + 12], 0           ; clear DD
    inc     r11d
    and     r11d, NTX - 1
    mov     [rel g_tx_next], r11d
    mfence
    mov     rax, [rel g_base]
    mov     [rax + R_TDT], r11d
    xor     eax, eax
    ret
.bad:
    mov     eax, -1
    ret

; ---------------------------------------------------------------------------
; e1000_recv: rdi = buffer, esi = size -> eax = length copied, 0 = none
; ---------------------------------------------------------------------------
e1000_recv:
    cmp     qword [rel g_base], 0
    je      .none
    mov     r11d, esi
    cld
.again:
    mov     r9d, [rel g_rx_next]
    mov     edx, r9d
    shl     edx, 4
    lea     r8, [rel rx_desc]
    add     r8, rdx
    test    byte [r8 + 12], 1           ; DD
    jz      .none
    movzx   r10d, word [r8 + 8]
    cmp     byte [r8 + 13], 0           ; any receive error: drop
    jne     .release
    test    byte [r8 + 12], 2           ; EOP: a frame split over buffers is not ours
    jz      .release
    cmp     r10d, r11d
    cmova   r10d, r11d
    mov     edx, r9d
    imul    edx, BUFSZ
    lea     rsi, [rel rx_buf]
    add     rsi, rdx
    mov     ecx, r10d
    rep     movsb
    call    .release_slot
    mov     eax, r10d
    ret
.release:
    call    .release_slot
    jmp     .again
.release_slot:                          ; hand slot r9d back to the NIC, advance
    mov     byte [r8 + 12], 0
    mfence
    mov     rax, [rel g_base]
    mov     [rax + R_RDT], r9d
    inc     r9d
    and     r9d, NRX - 1
    mov     [rel g_rx_next], r9d
    ret
.none:
    xor     eax, eax
    ret

section .rodata
align 2
; supported devices (0 terminates)
e1000_ids:
    dw 0x1004, 0x100A, 0x100E, 0x100F, 0x1010, 0x1013, 0x1014, 0x1015
    dw 0x1016, 0x1017, 0x1018, 0x1019, 0x101A, 0x101D, 0x101E, 0x1026
    dw 0x1027, 0x1028, 0x105B, 0x1075, 0x1076, 0x1077, 0x1078, 0x1079
    dw 0x107A, 0x107B, 0x107C, 0x108A, 0x1099, 0x10B5
    dw 0x10D3, 0x10F6                   ; 82574L (PCIe): QEMU's e1000e model only
    dw 0

section .bss
alignb 4096
alignb 128
rx_desc:        resb NRX * 16
tx_desc:        resb NTX * 16
alignb 16
rx_buf:         resb NRX * BUFSZ
tx_buf:         resb NTX * BUFSZ
e1000_mac:      resb 8
g_base:         resq 1
g_rx_next:      resd 1
g_tx_next:      resd 1
