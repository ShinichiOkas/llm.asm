; ============================================================================
; r8169.asm - Realtek RTL8168 / RTL8111 PCIe Gigabit Ethernet driver, polled,
;             raw frames, MMIO registers
;
; Same API shape as e1000.asm. Written from two sources only:
;   - Realtek's public "RTL8111B / RTL8168B Registers Datasheet" Rev. 1.0
;     (register map, bit fields, descriptor formats, the MII registers of the
;     built-in PHY, and the C+ Command -> Command -> other registers order);
;   - the Redox OS driver `rtl8168d` (MIT license, Copyright (c) 2017 Redox OS)
;     for the register values a working configuration uses (RMS, TCR, RCR, the
;     unlock / enable order).
; The PHY is restarted through its standard IEEE 802.3 clause 22 registers
; (BMCR, ANAR, GBCR), which the datasheet also lists. No code, table or ID list
; from Linux or from a BSD driver is used.
;
; API (System V, callee-saved rbx rbp r12-r15 preserved)
;   int r8169_init(uint32 tsc_mhz /*edi, 0 = unknown*/)
;                                 eax = 0 ok, -1 no card / BAR unusable / reset
;                                 never finished, -3 the MAC address is not valid
;   int r8169_link(void)          eax = 1 if the link is up
;   int r8169_send(void *frame /*rdi*/, uint32 len /*esi*/)
;                                 eax = 0 queued, -1 ring full / bad length.
;                                 len 1..1514 (no FCS); short frames are padded
;   int r8169_recv(void *buf /*rdi*/, uint32 max /*esi*/)
;                                 eax = frame length copied (FCS stripped), 0 = none
;   r8169_mac                     6 bytes: the card's MAC address (after init)
;   r8169_info                    8 dwords for `make nettest`: step reached,
;                                 TxConfig >> 20 (chip revision bits), frames sent,
;                                 received, receive errors, BMSR, PHY status, ANAR
;
; Devices: PCI 10ec:8168 only. Only an RTL8168G has run this code (see
; shared/net/README.md); other 8168 / 8111 revisions may need start-up steps
; that these two sources do not give. No jumbo frames, no offloads, no VLAN
; handling, no multicast, no wake-on-LAN, no power management.
;
; Assumption: the rings and buffers in .bss are plain memory below the PCI
; address limit of the card (descriptors carry 64-bit addresses, so there is no
; 4 GiB limit).
; ============================================================================

global r8169_init
global r8169_link
global r8169_send
global r8169_recv
global r8169_mac
global r8169_info
extern pci_scan_start, pci_scan_next, pci_enable, pci_bar, nic_map, nic_udelay

; registers (datasheet, section 2)
%define R_IDR0      0x00                ; MAC address, 6 bytes
%define R_MAR0      0x08                ; multicast hash, 8 bytes
%define R_TNPDS_LO  0x20                ; transmit normal-priority ring, 64-bit
%define R_TNPDS_HI  0x24
%define R_CR        0x37                ; command: RST 4, RE 3, TE 2
%define R_TPPOLL    0x38                ; NPQ = bit 6
%define R_IMR       0x3C
%define R_ISR       0x3E
%define R_TCR       0x40
%define R_RCR       0x44
%define R_9346CR    0x50                ; 0xC0 = config registers writable
%define R_PHYAR     0x60                ; MII access: flag 31, register 20:16, data 15:0
%define R_PHYSTS    0x6C                ; LinkSts = bit 1
%define R_RMS       0xDA                ; receive maximum size
%define R_CPCR      0xE0                ; C+ command (word)
%define R_RDSAR_LO  0xE4
%define R_RDSAR_HI  0xE8
%define R_MTPS      0xEC                ; maximum transmit packet size, 128-byte units

; descriptor control dword
%define D_OWN       0x80000000
%define D_EOR       0x40000000
%define D_FS        0x20000000
%define D_LS        0x10000000
%define D_RES       0x00200000          ; receive error summary (valid with LS)

%define NRX         32                  ; power of two
%define NTX         16                  ; power of two
%define BUFSZ       2048

section .text

; ---------------------------------------------------------------------------
; mii_write(edi = register 0..31, esi = value) - writes a PHY register, waits for
;   the flag to clear (bounded). Clobbers eax ecx r8 r9 edi.
; ---------------------------------------------------------------------------
mii_write:
    mov     r8, [rel g_base]
    shl     edi, 16
    movzx   esi, si
    or      edi, esi
    or      edi, 0x80000000
    mov     [r8 + R_PHYAR], edi
    mov     r9d, 200
.poll:
    test    dword [r8 + R_PHYAR], 0x80000000
    jz      .done
    mov     ecx, 10
    call    nic_udelay
    dec     r9d
    jnz     .poll
.done:
    ret

; ---------------------------------------------------------------------------
; mii_read(edi = register) -> eax = value (0xFFFF if the PHY never answered).
;   Clobbers ecx r8 r9 edi.
; ---------------------------------------------------------------------------
mii_read:
    mov     r8, [rel g_base]
    shl     edi, 16
    mov     [r8 + R_PHYAR], edi
    mov     r9d, 200
.poll:
    mov     eax, [r8 + R_PHYAR]
    test    eax, 0x80000000
    jnz     .got
    mov     ecx, 10
    call    nic_udelay
    dec     r9d
    jnz     .poll
    mov     eax, 0xFFFF
    ret
.got:
    movzx   eax, ax
    ret

; ---------------------------------------------------------------------------
; r8169_init
; ---------------------------------------------------------------------------
r8169_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    cld
    mov     qword [rel g_base], 0
    lea     rdi, [rel r8169_info]       ; clear the info block
    xor     eax, eax
    mov     ecx, 8
    rep     stosd
    call    pci_scan_start
.scan:
    call    pci_scan_next
    cmp     eax, -1
    je      .fail
    mov     r15d, eax                   ; cfg address
    cmp     edx, 0x816810EC             ; device 8168, vendor Realtek
    jne     .scan

    mov     dword [rel r8169_info], 1   ; step 1: found
    mov     edi, r15d                   ; memory space only: bus master comes after the reset
    mov     esi, 0x02
    call    pci_enable
    xor     r12d, r12d                  ; first memory BAR (an I/O BAR gives 0)
.bar:
    mov     edi, r15d
    mov     esi, r12d
    call    pci_bar
    test    rax, rax
    jnz     .mapbar
    inc     r12d
    cmp     r12d, 3
    jb      .bar
    jmp     .fail
.mapbar:
    mov     rdi, rax
    call    nic_map
    test    rax, rax
    jz      .fail
    mov     rbx, rax                    ; rbx = register base
    mov     [rel g_base], rbx
    mov     dword [rel r8169_info], 2   ; step 2: registers mapped

    ; reset: interrupts off, then Command.RST until it clears
    mov     word [rbx + R_IMR], 0
    mov     byte [rbx + R_CR], 0x10
    mov     r12d, 100                   ; <= 100 ms
.rst:
    test    byte [rbx + R_CR], 0x10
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
    mov     eax, [rbx + R_TCR]
    and     eax, 0x7C800000             ; the hardware-version bits only (not the IFG bits)
    shr     eax, 20
    mov     [rel r8169_info + 4], eax   ; for nettest
    mov     dword [rel r8169_info], 3   ; step 3: reset done

    ; MAC address from IDR0..5
    mov     eax, [rbx + R_IDR0]
    movzx   edx, word [rbx + R_IDR0 + 4]
    lea     rcx, [rel r8169_mac]
    mov     [rcx], eax
    mov     [rcx + 4], dx
    test    al, 1                       ; multicast bit: not a station address
    jnz     .badmac
    or      eax, edx
    jz      .badmac                     ; all zero
    cmp     dword [rcx], 0xFFFFFFFF
    jne     .macok
    cmp     dx, 0xFFFF
    jne     .macok
.badmac:
    mov     eax, -3
    jmp     .ret
.macok:

    ; RX ring: every descriptor owns one 2 KiB buffer, the last one ends the ring
    lea     rsi, [rel rx_desc]
    lea     rdi, [rel rx_buf]
    xor     ecx, ecx
.rx:
    mov     eax, D_OWN | BUFSZ
    cmp     ecx, NRX - 1
    jne     .rx_eor
    or      eax, D_EOR
.rx_eor:
    mov     [rsi], eax
    mov     dword [rsi + 4], 0
    mov     [rsi + 8], rdi              ; address low and high
    add     rsi, 16
    add     rdi, BUFSZ
    inc     ecx
    cmp     ecx, NRX
    jb      .rx
    mov     dword [rel g_rx_next], 0

    ; TX ring: descriptors owned by the host
    lea     rsi, [rel tx_desc]
    lea     rdi, [rel tx_buf]
    xor     ecx, ecx
.tx:
    xor     eax, eax
    cmp     ecx, NTX - 1
    jne     .tx_eor
    mov     eax, D_EOR
.tx_eor:
    mov     [rsi], eax
    mov     dword [rsi + 4], 0
    mov     [rsi + 8], rdi
    add     rsi, 16
    add     rdi, BUFSZ
    inc     ecx
    cmp     ecx, NTX
    jb      .tx
    mov     dword [rel g_tx_next], 0
    mfence
    mov     dword [rel r8169_info], 4   ; step 4: rings built

    ; registers: C+ Command first (datasheet 7.A-1), then Command, then the rest
    mov     word [rbx + R_CPCR], 0      ; no checksum offload, no VLAN de-tagging
    mov     byte [rbx + R_9346CR], 0xC0 ; config registers writable
    mov     byte [rbx + R_CR], 0x0C     ; RE | TE
    mov     word [rbx + R_RMS], 1600    ; largest frame accepted (buffers are 2 KiB)
    mov     byte [rbx + R_MTPS], 16     ; 2048 bytes, above the 1518-byte maximum
    lea     rax, [rel tx_desc]
    mov     [rbx + R_TNPDS_LO], eax
    shr     rax, 32
    mov     [rbx + R_TNPDS_HI], eax
    lea     rax, [rel rx_desc]
    mov     [rbx + R_RDSAR_LO], eax
    shr     rax, 32
    mov     [rbx + R_RDSAR_HI], eax
    mov     word [rbx + R_IMR], 0       ; polled: no interrupts
    mov     ax, [rbx + R_ISR]
    mov     [rbx + R_ISR], ax           ; clear whatever is pending
    mov     dword [rbx + R_TCR], 0x03000700     ; standard IFG, unlimited DMA burst
    mov     dword [rbx + R_RCR], 0xE70E ; no FIFO threshold, unlimited burst,
                                        ; physical match + multicast hash + broadcast
    mov     dword [rbx + R_MAR0], 0     ; empty multicast hash
    mov     dword [rbx + R_MAR0 + 4], 0
    mov     byte [rbx + R_9346CR], 0    ; lock the config registers
    mov     dword [rel r8169_info], 5   ; step 5: MAC started

    ; PHY: advertise 10/100/1000 and restart auto-negotiation (IEEE 802.3 cl. 22)
    mov     edi, 4                      ; ANAR: 10 HD/FD, 100 HD/FD, selector 00001
    mov     esi, 0x01E1
    call    mii_write
    mov     dword [rel r8169_info + 28], 0x01E1
    mov     edi, 9                      ; GBCR: 1000 FD and HD
    mov     esi, 0x0300
    call    mii_write
    mov     edi, 0                      ; BMCR: auto-negotiation enable | restart
    mov     esi, 0x1200
    call    mii_write
    mov     dword [rel r8169_info], 6   ; step 6: PHY restarted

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
; r8169_link -> eax = 1 if PHYStatus.LinkSts
; ---------------------------------------------------------------------------
r8169_link:
    mov     rax, [rel g_base]
    test    rax, rax
    jz      .no
    movzx   r10d, byte [rax + R_PHYSTS]
    mov     [rel r8169_info + 24], r10d
    mov     edi, 1                      ; BMSR, for nettest
    call    mii_read
    mov     [rel r8169_info + 20], eax
    mov     eax, r10d
    shr     eax, 1
    and     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; ---------------------------------------------------------------------------
; r8169_send: rdi = frame, esi = length (1..1514) -> eax 0 / -1
; ---------------------------------------------------------------------------
r8169_send:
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
    test    dword [r8], D_OWN           ; the NIC still has this slot
    jnz     .bad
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
    mov     eax, r10d                   ; control: OWN | [EOR] | FS | LS | length
    or      eax, D_OWN | D_FS | D_LS
    cmp     r11d, NTX - 1
    jne     .noeor
    or      eax, D_EOR
.noeor:
    mfence                              ; frame bytes before the descriptor
    mov     [r8], eax
    inc     r11d
    and     r11d, NTX - 1
    mov     [rel g_tx_next], r11d
    mfence
    mov     rax, [rel g_base]
    mov     byte [rax + R_TPPOLL], 0x40 ; NPQ: poll the normal-priority ring
    inc     dword [rel r8169_info + 8]
    xor     eax, eax
    ret
.bad:
    mov     eax, -1
    ret

; ---------------------------------------------------------------------------
; r8169_recv: rdi = buffer, esi = size -> eax = length copied, 0 = none
; ---------------------------------------------------------------------------
r8169_recv:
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
    mov     eax, [r8]
    test    eax, D_OWN                  ; still the NIC's: nothing received
    jnz     .none
    mov     r10d, eax
    and     r10d, 0x3FFF                ; length including the 4-byte FCS
    and     eax, D_FS | D_LS | D_RES    ; whole frame in one buffer, no error
    cmp     eax, D_FS | D_LS
    jne     .drop
    sub     r10d, 4                     ; strip the FCS
    jbe     .drop
    cmp     r10d, r11d
    cmova   r10d, r11d
    cmp     r10d, BUFSZ                 ; a bogus length must not read past the slot
    jbe     .len_ok
    mov     r10d, BUFSZ
.len_ok:
    mov     edx, r9d
    imul    edx, BUFSZ
    lea     rsi, [rel rx_buf]
    add     rsi, rdx
    mov     ecx, r10d
    rep     movsb
    call    .release_slot
    inc     dword [rel r8169_info + 12]
    mov     eax, r10d
    ret
.drop:
    inc     dword [rel r8169_info + 16]
    call    .release_slot
    jmp     .again
.release_slot:                          ; hand slot r9d back to the NIC, advance
    mov     eax, D_OWN | BUFSZ
    cmp     r9d, NRX - 1
    jne     .rel_eor
    or      eax, D_EOR
.rel_eor:
    mfence
    mov     [r8], eax
    inc     r9d
    and     r9d, NRX - 1
    mov     [rel g_rx_next], r9d
    ret
.none:
    xor     eax, eax
    ret

section .bss
alignb 4096
alignb 256
rx_desc:        resb NRX * 16
tx_desc:        resb NTX * 16
alignb 16
rx_buf:         resb NRX * BUFSZ
tx_buf:         resb NTX * BUFSZ
r8169_mac:      resb 8
r8169_info:     resd 8
g_base:         resq 1
g_rx_next:      resd 1
g_tx_next:      resd 1
