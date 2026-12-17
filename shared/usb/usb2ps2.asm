; ============================================================================
; usb2ps2.asm - USB keyboard/mouse presented as PS/2 bytes (HID boot protocol)
;
; Why: in UEFI mode the firmware's SMM USB->PS/2 emulation is usually off
; (and dies at ExitBootServices anyway), so a USB keyboard is dead for any
; bare-metal kernel that only reads i8042 ports 0x60/0x64. This module is the
; HID class driver on top of xhci.asm: it claims devices with a boot-protocol
; keyboard or mouse interface and turns their reports into the byte streams an
; i8042 would deliver:
;   keyboard -> scancode set 1 (make/break, E0 prefixes)
;   mouse    -> standard 3-byte PS/2 packets
; The consumer's PS/2 decode path stays untouched: it just takes bytes from
; usb2ps2_kbd_byte / usb2ps2_mouse_byte when the i8042 has none.
;
; API (System V, callee-saved rbx rbp r12-r15 preserved)
;   int usb2ps2_init(uint32 tsc_mhz /*edi, 0 = unknown*/)
;                                 brings up xHCI (xhci_start); eax = HID devices found
;   void usb2ps2_poll(void)       drain xHCI events; safe from timer ISR
;   int usb2ps2_kbd_byte(void)    eax = set-1 byte or -1
;   int usb2ps2_mouse_byte(void)  eax = PS/2 packet byte or -1
; Link it with xhci.asm and xhci_drivers_hid.asm (the driver table); see xhci.asm
; for what the consumer must export. One boot keyboard and one boot mouse
; interface per device are used.
; ============================================================================

bits 64
default rel

%include "xhci.inc"

global usb2ps2_init
global usb2ps2_poll
global usb2ps2_kbd_byte
global usb2ps2_mouse_byte
global hid_probe
global hid_start
extern xhci_start
extern xhci_poll
extern xhci_cfgdesc
extern xhci_ctrl
extern xhci_configure
extern xhci_submit

; HID driver state inside the device's private area
%define H_KEPI          (D_PRIV + 0x00)         ; keyboard endpoint index, -1 none
%define H_MEPI          (D_PRIV + 0x04)
%define H_KLEN          (D_PRIV + 0x08)         ; report length
%define H_MLEN          (D_PRIV + 0x0C)
%define H_KIF           (D_PRIV + 0x10)         ; interface numbers
%define H_MIF           (D_PRIV + 0x14)
%define D_KPREV         (D_PRIV + 0x18)         ; previous keyboard report (8 bytes)
%define DV_KRPT         (DV_RPT + 0x00)
%define DV_MRPT         (DV_RPT + 0x40)

section .text

usb2ps2_init:
    mov     dword [rel g_kbd_head], 0
    mov     dword [rel g_kbd_tail], 0
    mov     dword [rel g_ms_head], 0
    mov     dword [rel g_ms_tail], 0
    call    xhci_start                  ; g_hid_count is not reset: another driver's init may
    mov     eax, [rel g_hid_count]      ; have run xhci_start, and hid_probe, already
    ret

usb2ps2_poll:
    jmp     xhci_poll

; ---------------------------------------------------------------------------
; hid_probe: rdi = dev -> 0 claimed, 1 not a boot HID device, -1 setup failed
; locals: +0 kbd addr, +4 kbd mps, +8 kbd interval, +0xC kbd iface,
;         +0x10 mouse addr, +0x14 mps, +0x18 interval, +0x1C iface,
;         +0x20 endpoint table (2 * 8 bytes), +0x30 cfgval
; ---------------------------------------------------------------------------
hid_probe:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 0x40
    mov     r14, rdi
    xor     eax, eax
    mov     [rsp], rax
    mov     [rsp + 8], rax
    mov     [rsp + 16], rax
    mov     [rsp + 24], rax
    mov     [rsp + 0x30], rax
    call    xhci_cfgdesc                ; rax = descriptors, edx = length
    mov     rsi, rax
    mov     ecx, edx
    lea     r9, [rsi + rcx]
    xor     r10d, r10d                  ; 0 none, 1 kbd, 2 mouse
    xor     r11d, r11d                  ; interface number
.pl:
    lea     rax, [rsi + 2]
    cmp     rax, r9
    ja      .pd
    movzx   eax, byte [rsi]             ; bLength: the whole descriptor must be inside
    cmp     eax, 2
    jb      .pd
    lea     rdx, [rsi + rax]
    cmp     rdx, r9
    ja      .pd
    movzx   edx, byte [rsi + 1]
    cmp     edx, 2
    jne     .n2
    cmp     eax, 9
    jb      .pn
    movzx   ecx, byte [rsi + 5]
    mov     [rsp + 0x30], ecx           ; bConfigurationValue
    jmp     .pn
.n2:
    cmp     edx, 4
    jne     .n4
    xor     r10d, r10d
    cmp     eax, 9
    jb      .pn
    cmp     byte [rsi + 5], 3           ; HID class
    jne     .pn
    cmp     byte [rsi + 6], 1           ; boot subclass
    jne     .pn
    movzx   r11d, byte [rsi + 2]
    cmp     byte [rsi + 7], 1
    jne     .m2
    mov     r10d, 1
    jmp     .pn
.m2:
    cmp     byte [rsi + 7], 2
    jne     .pn
    mov     r10d, 2
    jmp     .pn
.n4:
    cmp     edx, 5
    jne     .pn
    test    r10d, r10d
    jz      .pn
    cmp     eax, 7
    jb      .pn
    movzx   ecx, byte [rsi + 3]
    and     ecx, 3
    cmp     ecx, 3                      ; interrupt
    jne     .pn
    test    byte [rsi + 2], 0x80        ; IN
    jz      .pn
    movzx   ecx, byte [rsi + 2]         ; endpoint address
    test    ecx, 15                     ; 0 is the control endpoint
    jz      .pn
    movzx   edx, word [rsi + 4]
    and     edx, 0x7FF
    jz      .pn
    cmp     edx, 64
    jbe     .mp
    mov     edx, 64
.mp:
    movzx   r8d, byte [rsi + 6]         ; bInterval
    cmp     r10d, 1
    jne     .ms
    cmp     dword [rsp], 0
    jne     .cl
    mov     [rsp], ecx
    mov     [rsp + 4], edx
    mov     [rsp + 8], r8d
    mov     [rsp + 12], r11d
    jmp     .cl
.ms:
    cmp     dword [rsp + 0x10], 0
    jne     .cl
    mov     [rsp + 0x10], ecx
    mov     [rsp + 0x14], edx
    mov     [rsp + 0x18], r8d
    mov     [rsp + 0x1C], r11d
.cl:
    xor     r10d, r10d
.pn:
    movzx   eax, byte [rsi]
    add     rsi, rax
    jmp     .pl
.pd:
    mov     eax, [rsp]
    or      eax, [rsp + 0x10]
    jz      .nothid
    ; endpoint table: keyboard first, then mouse; remember the indexes
    mov     dword [r14 + H_KEPI], -1
    mov     dword [r14 + H_MEPI], -1
    xor     ebp, ebp                    ; entries
    cmp     dword [rsp], 0
    je      .nk
    mov     eax, [rsp]
    mov     [rsp + 0x20 + 0], al        ; EPT_ADDR
    mov     byte [rsp + 0x20 + 1], 3    ; interrupt
    mov     eax, [rsp + 4]
    mov     [rsp + 0x20 + 2], ax
    mov     eax, [rsp + 8]
    mov     [rsp + 0x20 + 4], al
    mov     [r14 + H_KEPI], ebp
    mov     eax, [rsp + 4]
    mov     [r14 + H_KLEN], eax
    mov     eax, [rsp + 12]
    mov     [r14 + H_KIF], eax
    inc     ebp
.nk:
    cmp     dword [rsp + 0x10], 0
    je      .nm
    lea     rdx, [rsp + 0x20]
    lea     rdx, [rdx + rbp*8]
    mov     eax, [rsp + 0x10]
    mov     [rdx + 0], al
    mov     byte [rdx + 1], 3
    mov     eax, [rsp + 0x14]
    mov     [rdx + 2], ax
    mov     eax, [rsp + 0x18]
    mov     [rdx + 4], al
    mov     [r14 + H_MEPI], ebp
    mov     eax, [rsp + 0x14]
    mov     [r14 + H_MLEN], eax
    mov     eax, [rsp + 0x1C]
    mov     [r14 + H_MIF], eax
    inc     ebp
.nm:
    mov     rdi, r14
    lea     rsi, [rsp + 0x20]
    mov     edx, ebp
    mov     ecx, [rsp + 0x30]
    call    xhci_configure
    test    eax, eax
    jnz     .fail
    ; SET_PROTOCOL(boot) per interface (failure is tolerated)
    cmp     dword [r14 + H_KEPI], -1
    je      .sp2
    mov     rdi, r14
    mov     esi, [r14 + H_KIF]
    and     esi, 0xFF
    shl     rsi, 32
    or      rsi, 0x0B21
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    xhci_ctrl
.sp2:
    cmp     dword [r14 + H_MEPI], -1
    je      .reg
    mov     rdi, r14
    mov     esi, [r14 + H_MIF]
    and     esi, 0xFF
    shl     rsi, 32
    or      rsi, 0x0B21
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    xhci_ctrl
.reg:
    lea     rax, [rel hid_cb]
    mov     [r14 + D_CB], rax
    inc     dword [rel g_hid_count]
    xor     eax, eax
    jmp     .out
.nothid:
    mov     eax, 1
    jmp     .out
.fail:
    mov     eax, -1
.out:
    add     rsp, 0x40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; hid_start: rdi = dev. Queue the first interrupt-IN transfer of each endpoint.
hid_start:
    push    rbx
    mov     rbx, rdi
    mov     esi, [rbx + H_KEPI]
    cmp     esi, -1
    je      .m
    mov     rdx, [rbx + D_DMA]
    add     rdx, DV_KRPT
    mov     ecx, [rbx + H_KLEN]
    mov     rdi, rbx
    call    xhci_submit
.m: mov     esi, [rbx + H_MEPI]
    cmp     esi, -1
    je      .r
    mov     rdx, [rbx + D_DMA]
    add     rdx, DV_MRPT
    mov     ecx, [rbx + H_MLEN]
    mov     rdi, rbx
    call    xhci_submit
.r: pop     rbx
    ret

; hid_cb: completion callback. rdi = dev, esi = endpoint index, edx = completion
; code, ecx = bytes transferred
hid_cb:
    push    rbx
    push    r12
    push    r14
    mov     r14, rdi
    mov     r12d, esi
    cmp     edx, 1
    je      .ok
    cmp     edx, 13
    jne     .rearm                      ; error: no report, just queue the next transfer
.ok:
    cmp     r12d, [r14 + H_KEPI]
    jne     .tm
    cmp     ecx, 8                      ; short report: the buffer tail is stale
    jb      .rearm
    mov     rsi, [r14 + D_DMA]
    add     rsi, DV_KRPT
    call    kbd_report
    jmp     .rearm
.tm:
    cmp     r12d, [r14 + H_MEPI]
    jne     .out
    cmp     ecx, 3                      ; buttons, dx, dy
    jb      .rearm
    mov     rsi, [r14 + D_DMA]
    add     rsi, DV_MRPT
    call    mouse_report
.rearm:
    mov     rdi, r14
    mov     esi, r12d
    mov     rdx, [r14 + D_DMA]
    cmp     r12d, [r14 + H_KEPI]
    jne     .rm
    add     rdx, DV_KRPT
    mov     ecx, [r14 + H_KLEN]
    jmp     .go
.rm:
    add     rdx, DV_MRPT
    mov     ecx, [r14 + H_MLEN]
.go:
    call    xhci_submit
.out:
    pop     r14
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------------------
; keyboard: HID boot report (8 bytes) -> set-1 bytes
; ---------------------------------------------------------------------------
kbd_put:                                ; al = byte; preserves all but r11
    push    rcx
    push    rdx
    mov     ecx, [rel g_kbd_head]
    mov     edx, ecx
    inc     edx
    and     edx, 127
    cmp     edx, [rel g_kbd_tail]
    je      .full
    lea     r11, [rel g_kbd_buf]
    mov     [r11 + rcx], al
    mov     [rel g_kbd_head], edx
.full:
    pop     rdx
    pop     rcx
    ret

kbd_emit:                               ; r10d: bit8 = E0 prefix, low byte = code
    push    rax
    test    r10d, 0x100
    jz      .n
    mov     al, 0xE0
    call    kbd_put
.n:
    mov     al, r10b
    call    kbd_put
    pop     rax
    ret

hid_to_set1:                            ; eax = usage -> eax = code | E0<<8, 0 = none
    cmp     eax, 0x66
    jae     .none
    lea     rdx, [rel hid_tbl]
    movzx   eax, byte [rdx + rax]
    test    al, 0x80
    jz      .r
    and     eax, 0x7F
    or      eax, 0x100
.r: ret
.none:
    xor     eax, eax
    ret

kbd_report:                             ; rsi = 8-byte report, r14 = dev state
    movzx   eax, byte [rsi]
    movzx   ecx, byte [r14 + D_KPREV]
    mov     edx, eax
    xor     edx, ecx                    ; changed modifier bits
    xor     r8d, r8d
.mb:
    bt      edx, r8d
    jnc     .mn
    lea     r9, [rel mod_tbl]
    movzx   r10d, word [r9 + r8*2]
    bt      eax, r8d
    jc      .mk
    or      r10d, 0x80                  ; break
.mk:
    call    kbd_emit
.mn:
    inc     r8d
    cmp     r8d, 8
    jb      .mb
    mov     r8d, 2                      ; keys released
.bk:
    movzx   eax, byte [r14 + r8 + D_KPREV]
    cmp     eax, 4
    jb      .bkn
    lea     rdi, [rsi + 2]
    mov     ecx, 6
    repne   scasb
    je      .bkn
    movzx   eax, byte [r14 + r8 + D_KPREV]
    call    hid_to_set1
    test    eax, eax
    jz      .bkn
    or      eax, 0x80
    mov     r10d, eax
    call    kbd_emit
.bkn:
    inc     r8d
    cmp     r8d, 8
    jb      .bk
    mov     r8d, 2                      ; keys pressed
.ml:
    movzx   eax, byte [rsi + r8]
    cmp     eax, 4
    jb      .mln
    lea     rdi, [r14 + D_KPREV + 2]
    mov     ecx, 6
    repne   scasb
    je      .mln
    movzx   eax, byte [rsi + r8]
    call    hid_to_set1
    test    eax, eax
    jz      .mln
    mov     r10d, eax
    call    kbd_emit
.mln:
    inc     r8d
    cmp     r8d, 8
    jb      .ml
    mov     rax, [rsi]
    mov     [r14 + D_KPREV], rax
    ret

; ---------------------------------------------------------------------------
; mouse: HID boot report (buttons, dx, dy) -> 3-byte PS/2 packet
; ---------------------------------------------------------------------------
mouse_report:                           ; rsi = report
    movsx   eax, byte [rsi + 1]         ; dx
    movsx   ecx, byte [rsi + 2]
    neg     ecx                         ; PS/2 Y is up-positive
    cmp     ecx, 127
    jle     .y
    mov     ecx, 127
.y:
    movzx   edx, byte [rsi]
    and     edx, 7
    or      edx, 8
    test    eax, eax
    jns     .xp
    or      edx, 0x10
.xp:
    test    ecx, ecx
    jns     .yp
    or      edx, 0x20
.yp:
    mov     r8d, [rel g_ms_head]
    mov     r9d, [rel g_ms_tail]
    mov     r10d, r9d
    sub     r10d, r8d
    dec     r10d
    and     r10d, 63
    cmp     r10d, 3
    jb      .drop
    lea     r11, [rel g_ms_buf]
    mov     [r11 + r8], dl
    inc     r8d
    and     r8d, 63
    mov     [r11 + r8], al
    inc     r8d
    and     r8d, 63
    mov     [r11 + r8], cl
    inc     r8d
    and     r8d, 63
    mov     [rel g_ms_head], r8d
.drop:
    ret

; ---------------------------------------------------------------------------
; consumer readers (interrupt-safe against nested use)
; ---------------------------------------------------------------------------
usb2ps2_kbd_byte:
    pushfq
    cli
    mov     ecx, [rel g_kbd_tail]
    cmp     ecx, [rel g_kbd_head]
    je      .none
    lea     rdx, [rel g_kbd_buf]
    movzx   eax, byte [rdx + rcx]
    inc     ecx
    and     ecx, 127
    mov     [rel g_kbd_tail], ecx
    popfq
    ret
.none:
    popfq
    mov     eax, -1
    ret

usb2ps2_mouse_byte:
    pushfq
    cli
    mov     ecx, [rel g_ms_tail]
    cmp     ecx, [rel g_ms_head]
    je      .none
    lea     rdx, [rel g_ms_buf]
    movzx   eax, byte [rdx + rcx]
    inc     ecx
    and     ecx, 63
    mov     [rel g_ms_tail], ecx
    popfq
    ret
.none:
    popfq
    mov     eax, -1
    ret

section .rodata
align 4
; HID usage (0x00..0x65) -> set-1 code, bit 7 = E0 prefix, 0 = unmapped
hid_tbl:
    db 0x00,0x00,0x00,0x00,0x1E,0x30,0x2E,0x20,0x12,0x21,0x22,0x23,0x17,0x24,0x25,0x26 ; 00-0F
    db 0x32,0x31,0x18,0x19,0x10,0x13,0x1F,0x14,0x16,0x2F,0x11,0x2D,0x15,0x2C,0x02,0x03 ; 10-1F
    db 0x04,0x05,0x06,0x07,0x08,0x09,0x0A,0x0B,0x1C,0x01,0x0E,0x0F,0x39,0x0C,0x0D,0x1A ; 20-2F
    db 0x1B,0x2B,0x2B,0x27,0x28,0x29,0x33,0x34,0x35,0x3A,0x3B,0x3C,0x3D,0x3E,0x3F,0x40 ; 30-3F
    db 0x41,0x42,0x43,0x44,0x57,0x58,0x00,0x46,0x00,0xD2,0xC7,0xC9,0xD3,0xCF,0xD1,0xCD ; 40-4F
    db 0xCB,0xD0,0xC8,0x45,0xB5,0x37,0x4A,0x4E,0x9C,0x4F,0x50,0x51,0x4B,0x4C,0x4D,0x47 ; 50-5F
    db 0x48,0x49,0x52,0x53,0x56,0xDD                                                    ; 60-65
align 2
; modifier bit -> code | (E0 << 8): LCtrl LShift LAlt LGui RCtrl RShift RAlt RGui
mod_tbl:
    dw 0x1D, 0x2A, 0x38, 0x15B, 0x11D, 0x36, 0x138, 0x15C


section .bss
alignb 4
g_hid_count:    resd 1
g_kbd_head:     resd 1
g_kbd_tail:     resd 1
g_ms_head:      resd 1
g_ms_tail:      resd 1
g_kbd_buf:      resb 128
g_ms_buf:       resb 64
