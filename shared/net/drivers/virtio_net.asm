; ============================================================================
; virtio_net.asm - virtio-net (KVM / QEMU / libvirt / Proxmox / many clouds),
;                  polled, raw frames. Legacy and modern interfaces.
;
;   PCI 1af4:1000  transitional device: the legacy (I/O-port) interface is used
;   PCI 1af4:1041  modern device: PCI capabilities + memory-mapped registers
; (A transitional device that has legacy turned off shows up as 1041.)
;
; Same API shape as the other NIC drivers.
;   int vnet_init(uint32 tsc_mhz /*edi, 0 = unknown*/)
;                       eax = 0 ok, -1 no device / setup failed
;   int vnet_link(void)                     eax = 1 if link up
;   int vnet_send(void *frame, uint32 len)  eax = 0 queued, -1 queue full / bad length
;   int vnet_recv(void *buf, uint32 max)    eax = frame length copied, 0 = none
;   vnet_mac                                6 bytes
;
; Features negotiated: MAC and STATUS only (no checksum offload, no merged
; buffers, no multiqueue), plus VERSION_1 on the modern interface. Interrupts are
; off (avail flags = NO_INTERRUPT); both queues are polled.
; PCI access, the register window (modern interface) and delays come from shared/pci/pci.asm
; and nicutil.asm (see their headers). The image must sit below 4 GiB (queues and buffers are in .bss).
; Only QEMU's virtio-net models have run this code, not a real cloud host.
; ============================================================================

global vnet_init
global vnet_link
global vnet_send
global vnet_recv
global vnet_mac
extern pci_scan_start, pci_scan_next, pci_enable, pci_cfg_rd, pci_cfg_wr, pci_bar, pci_bar_io, nic_map, nic_udelay

%define BUFSZ       2048
%define RXK         16                  ; receive buffers posted (power of two)
%define TXK         8                   ; transmit buffers (power of two)
%define QMEM        32768               ; per queue; enough for queue size <= 1024

; legacy I/O register offsets
%define L_DEVFEAT   0x00
%define L_GUESTFEAT 0x04
%define L_QPFN      0x08
%define L_QSIZE     0x0C
%define L_QSEL      0x0E
%define L_QNOTIFY   0x10
%define L_STATUS    0x12
%define L_CONFIG    0x14

section .text

; ---------------------------------------------------------------------------
; queue memory: edi = queue (0 rx, 1 tx), esi = queue size N (power of two, <= 1024)
; lays out descriptors / avail / used the way the legacy interface (and the
; modern one, which is told the three addresses) expects, and zeroes it.
; ---------------------------------------------------------------------------
vn_qlayout:
    push    rbx
    mov     dword [rel tx_busy], 0      ; (the transmit queue's bookkeeping starts again with the queues)
    mov     dword [rel tx_lused], 0
    mov     ebx, edi
    lea     r11, [rel q_n]
    mov     [r11 + rbx*4], esi
    imul    eax, ebx, QMEM
    lea     rdx, [rel q0_mem]
    add     rdx, rax                    ; base
    mov     rdi, rdx
    mov     ecx, QMEM / 4
    xor     eax, eax
    cld
    rep     stosd
    lea     r11, [rel q_desc]
    mov     [r11 + rbx*8], rdx
    mov     eax, esi
    shl     eax, 4
    lea     rcx, [rdx + rax]            ; avail = desc + 16N
    lea     r11, [rel q_avail]
    mov     [r11 + rbx*8], rcx
    mov     word [rcx], 1               ; VRING_AVAIL_F_NO_INTERRUPT
    lea     eax, [rsi*2 + 6 + rax]      ; 16N + 2N + 6
    add     eax, 4095
    and     eax, ~4095
    lea     rcx, [rdx + rax]
    lea     r11, [rel q_used]
    mov     [r11 + rbx*8], rcx
    lea     r11, [rel q_aidx]
    mov     dword [r11 + rbx*4], 0
    lea     r11, [rel q_lused]
    mov     dword [r11 + rbx*4], 0
    pop     rbx
    ret

; ---------------------------------------------------------------------------
; notify: edi = queue
; ---------------------------------------------------------------------------
vn_notify:
    cmp     byte [rel g_modern], 0
    jne     .m
    mov     dx, [rel g_io]
    add     dx, L_QNOTIFY
    mov     ax, di
    out     dx, ax
    ret
.m: lea     rax, [rel q_notify]
    mov     rax, [rax + rdi*8]
    mov     [rax], di
    ret

; ---------------------------------------------------------------------------
; vnet_init
; ---------------------------------------------------------------------------
vnet_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    cld
    mov     byte [rel g_ready], 0
    mov     byte [rel g_modern], 0
    call    pci_scan_start
.scan:
    call    pci_scan_next
    cmp     eax, -1
    je      .fail
    mov     r15d, eax                   ; cfg address
    cmp     edx, 0x10001AF4             ; virtio-net, transitional (legacy interface)
    je      .legacy
    cmp     edx, 0x10411AF4             ; virtio-net, modern
    je      .modern
    jmp     .scan

; ===== legacy interface ======================================================
.legacy:
    mov     edi, r15d
    mov     esi, 0x05
    call    pci_enable
    mov     edi, r15d                   ; BAR0 must be I/O
    xor     esi, esi
    call    pci_bar_io
    test    eax, eax
    jz      .fail
    mov     [rel g_io], ax
    mov     dx, ax
    add     dx, L_STATUS
    xor     eax, eax
    out     dx, al                      ; reset
    mov     al, 1                       ; ACKNOWLEDGE
    out     dx, al
    mov     al, 3                       ; | DRIVER
    out     dx, al
    mov     dx, [rel g_io]
    add     dx, L_DEVFEAT
    in      eax, dx
    and     eax, (1 << 5) | (1 << 16)   ; MAC, STATUS
    mov     [rel g_feat], eax
    mov     dx, [rel g_io]
    add     dx, L_GUESTFEAT
    out     dx, eax
    xor     ebx, ebx                    ; queue
.lq:
    mov     dx, [rel g_io]
    add     dx, L_QSEL
    mov     ax, bx
    out     dx, ax
    mov     dx, [rel g_io]
    add     dx, L_QSIZE
    in      ax, dx
    movzx   esi, ax
    test    esi, esi
    jz      .fail
    cmp     esi, 1024
    ja      .fail
    lea     eax, [rsi - 1]
    test    eax, esi                    ; power of two?
    jnz     .fail
    mov     eax, RXK                    ; and at least as many entries as buffers posted
    mov     ecx, TXK
    test    ebx, ebx
    cmovnz  eax, ecx
    cmp     esi, eax
    jb      .fail
    mov     edi, ebx
    call    vn_qlayout
    lea     rax, [rel q_desc]
    mov     rax, [rax + rbx*8]
    shr     rax, 12                     ; page frame number
    mov     dx, [rel g_io]
    add     dx, L_QPFN
    out     dx, eax
    inc     ebx
    cmp     ebx, 2
    jb      .lq
    lea     rsi, [rel vnet_mac]
    xor     ebx, ebx
.lmac:
    mov     dx, [rel g_io]
    add     dx, L_CONFIG
    add     dx, bx
    in      al, dx
    mov     [rsi + rbx], al
    inc     ebx
    cmp     ebx, 6
    jb      .lmac
    mov     dword [rel g_hdr], 10       ; virtio_net_hdr without num_buffers
    call    post_rx
    mov     dx, [rel g_io]
    add     dx, L_STATUS
    mov     al, 7                       ; | DRIVER_OK
    out     dx, al
    mov     edi, 0
    call    vn_notify
    jmp     .ok

; ===== modern interface =====================================================
.modern:
    mov     byte [rel g_modern], 1
    mov     edi, r15d
    mov     esi, 0x06
    call    pci_enable
    mov     edi, r15d                   ; walk the capability list
    mov     esi, 0x34
    call    pci_cfg_rd
    and     eax, 0xFC
    mov     r12d, eax
    mov     qword [rel g_cc], 0
    mov     qword [rel g_nt], 0
    mov     qword [rel g_dev], 0
    mov     ebp, 32                     ; loop guard
.cap:
    test    r12d, r12d
    jz      .capdone
    dec     ebp
    jz      .capdone
    mov     edi, r15d
    mov     esi, r12d
    call    pci_cfg_rd
    mov     r13d, eax                   ; id | next << 8 | len << 16 | type << 24
    cmp     al, 9                       ; vendor-specific capability
    jne     .nextcap
    mov     r14d, eax
    shr     r14d, 24                    ; cfg_type
    cmp     r14d, 1
    je      .usecap
    cmp     r14d, 2
    je      .usecap
    cmp     r14d, 4
    jne     .nextcap
.usecap:
    lea     esi, [r12 + 4]
    mov     edi, r15d
    call    pci_cfg_rd
    movzx   ebx, al                     ; BAR index
    lea     esi, [r12 + 8]
    mov     edi, r15d
    call    pci_cfg_rd
    push    rax                         ; offset within the BAR
    mov     edi, r15d
    mov     esi, ebx
    call    pci_bar
    pop     rdx
    test    rax, rax
    jz      .nextcap
    mov     ecx, edx
    mov     rdi, rax
    add     rdi, rcx                    ; physical address of the region (64 bits)
    push    rdi
    lea     esi, [r12 + 12]             ; length of the region
    mov     edi, r15d
    call    pci_cfg_rd
    mov     [rel g_caplen], eax
    pop     rdi
    mov     ecx, edi
    and     ecx, 0x1FFFFF
    add     ecx, eax
    jc      .nextcap
    cmp     ecx, 0x200000               ; nic_map maps one 2 MiB page: the region must lie in it
    ja      .nextcap
    call    nic_map
    test    rax, rax
    jz      .nextcap
    cmp     r14d, 1
    jne     .c2
    mov     [rel g_cc], rax
    jmp     .nextcap
.c2:cmp     r14d, 2
    jne     .c4
    mov     [rel g_nt], rax
    mov     eax, [rel g_caplen]
    mov     [rel g_ntlen], eax
    lea     esi, [r12 + 16]             ; notify_off_multiplier
    mov     edi, r15d
    call    pci_cfg_rd
    mov     [rel g_ntmul], eax
    jmp     .nextcap
.c4:mov     [rel g_dev], rax
.nextcap:
    mov     eax, r13d
    shr     eax, 8
    movzx   r12d, al                    ; next capability pointer
    jmp     .cap
.capdone:
    cmp     qword [rel g_cc], 0
    je      .fail
    cmp     qword [rel g_nt], 0
    je      .fail
    cmp     qword [rel g_dev], 0
    je      .fail
    mov     rbx, [rel g_cc]
    mov     byte [rbx + 0x14], 0        ; reset
    mov     r12d, 100
.mrst:
    cmp     byte [rbx + 0x14], 0
    je      .mrst_ok
    mov     ecx, 1000
    call    nic_udelay
    dec     r12d
    jnz     .mrst
    jmp     .fail
.mrst_ok:
    mov     byte [rbx + 0x14], 1        ; ACKNOWLEDGE
    mov     byte [rbx + 0x14], 3        ; | DRIVER
    mov     dword [rbx + 0x00], 0       ; device features, word 0
    mov     eax, [rbx + 0x04]
    and     eax, (1 << 5) | (1 << 16)
    mov     [rel g_feat], eax
    mov     dword [rbx + 0x00], 1       ; word 1: bit 32 = VERSION_1
    test    dword [rbx + 0x04], 1
    jz      .fail                       ; modern interface needs VERSION_1
    mov     dword [rbx + 0x08], 0       ; driver features, word 0
    mov     eax, [rel g_feat]
    mov     [rbx + 0x0C], eax
    mov     dword [rbx + 0x08], 1
    mov     dword [rbx + 0x0C], 1       ; VERSION_1
    mov     byte [rbx + 0x14], 0x0B     ; | FEATURES_OK
    test    byte [rbx + 0x14], 8
    jz      .fail
    xor     r13d, r13d                  ; queue
.mq:
    mov     [rbx + 0x16], r13w          ; queue_select
    movzx   esi, word [rbx + 0x18]      ; queue_size
    test    esi, esi
    jz      .fail
    cmp     esi, 1024
    ja      .fail
    lea     eax, [rsi - 1]
    test    eax, esi
    jnz     .fail
    mov     eax, RXK                    ; and at least as many entries as buffers posted
    mov     ecx, TXK
    test    r13d, r13d
    cmovnz  eax, ecx
    cmp     esi, eax
    jb      .fail
    mov     edi, r13d
    call    vn_qlayout
    lea     rax, [rel q_desc]
    mov     rax, [rax + r13*8]
    mov     [rbx + 0x20], rax           ; queue_desc
    lea     rax, [rel q_avail]
    mov     rax, [rax + r13*8]
    mov     [rbx + 0x28], rax           ; queue_driver
    lea     rax, [rel q_used]
    mov     rax, [rax + r13*8]
    mov     [rbx + 0x30], rax           ; queue_device
    movzx   eax, word [rbx + 0x1E]      ; queue_notify_off
    mov     ecx, [rel g_ntmul]
    imul    rax, rcx                    ; 64-bit: offset * multiplier
    lea     rcx, [rax + 2]
    mov     edx, [rel g_ntlen]
    cmp     rcx, rdx                    ; the 2-byte notify register must be inside the region
    ja      .fail
    mov     rdx, [rel g_nt]
    add     rdx, rax
    lea     r11, [rel q_notify]
    mov     [r11 + r13*8], rdx
    mov     word [rbx + 0x1C], 1        ; queue_enable
    inc     r13d
    cmp     r13d, 2
    jb      .mq
    mov     rsi, [rel g_dev]            ; device config: MAC
    mov     eax, [rsi]
    mov     [rel vnet_mac], eax
    movzx   eax, word [rsi + 4]
    mov     [rel vnet_mac + 4], ax
    mov     dword [rel g_hdr], 12       ; virtio_net_hdr with num_buffers
    call    post_rx
    mov     byte [rbx + 0x14], 0x0F     ; | DRIVER_OK
    xor     edi, edi
    call    vn_notify
.ok:
    mov     byte [rel g_ready], 1
    xor     eax, eax
    jmp     .ret
.fail:
    mov     byte [rel g_ready], 0
    mov     eax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; post RXK receive buffers on queue 0 (device-writable descriptors)
post_rx:
    mov     rdx, [rel q_desc]
    mov     rcx, [rel q_avail]
    lea     rsi, [rel rx_buf]
    xor     eax, eax
.l: mov     r8d, eax
    shl     r8d, 4
    mov     [rdx + r8], rsi             ; addr
    mov     dword [rdx + r8 + 8], BUFSZ ; len
    mov     word [rdx + r8 + 12], 2     ; VRING_DESC_F_WRITE
    mov     word [rdx + r8 + 14], 0
    mov     [rcx + 4 + rax*2], ax       ; avail.ring[i] = i
    add     rsi, BUFSZ
    inc     eax
    cmp     eax, RXK
    jb      .l
    mfence
    mov     [rcx + 2], ax               ; avail.idx = RXK
    mov     [rel q_aidx], eax
    ret

; ---------------------------------------------------------------------------
vnet_link:
    cmp     byte [rel g_ready], 0
    je      .no
    test    dword [rel g_feat], 1 << 16 ; STATUS feature: read the link bit, else assume up
    jz      .yes
    cmp     byte [rel g_modern], 0
    jne     .m
    mov     dx, [rel g_io]
    add     dx, L_CONFIG + 6
    in      ax, dx
    jmp     .t
.m: mov     rax, [rel g_dev]
    movzx   eax, word [rax + 6]
.t: test    al, 1
    jz      .no
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; ---------------------------------------------------------------------------
; vnet_send: rdi = frame, esi = len (1..1514) -> eax 0 / -1
; ---------------------------------------------------------------------------
vnet_send:
    lea     eax, [rsi - 1]
    cmp     eax, 1514
    jae     .bad
    cmp     byte [rel g_ready], 0
    je      .bad
    mov     r10d, esi
    mov     r9, [rel q_used + 8]
    movzx   eax, word [r9 + 2]          ; used.idx
.reclaim:                               ; free the buffers the device says it is done with
    mov     ecx, [rel tx_lused]
    cmp     ecx, eax
    je      .reclaimed
    mov     edx, [rel q_n + 4]
    dec     edx
    and     edx, ecx                    ; used.ring slot
    mov     edx, [r9 + 4 + rdx*8]       ; id of the completed descriptor
    and     edx, TXK - 1
    btr     dword [rel tx_busy], edx
    inc     ecx
    and     ecx, 0xFFFF
    mov     [rel tx_lused], ecx
    jmp     .reclaim
.reclaimed:
    mov     ecx, [rel tx_busy]
    not     ecx
    bsf     r11d, ecx                   ; a free descriptor / buffer id
    jz      .bad
    cmp     r11d, TXK
    jae     .bad
    bts     dword [rel tx_busy], r11d
    mov     eax, r11d
    imul    eax, BUFSZ
    lea     r8, [rel tx_buf]
    add     r8, rax                     ; buffer
    push    rdi
    mov     rdi, r8                     ; zero header
    mov     ecx, [rel g_hdr]
    xor     eax, eax
    cld
    rep     stosb
    pop     rsi                         ; frame
    mov     ecx, r10d
    rep     movsb                       ; rdi is just past the header
    cmp     r10d, 60
    jae     .padded
    mov     ecx, 60
    sub     ecx, r10d
    xor     eax, eax
    rep     stosb
    mov     r10d, 60
.padded:
    mov     rdx, [rel q_desc + 8]
    mov     eax, r11d
    shl     eax, 4
    mov     [rdx + rax], r8             ; addr
    mov     ecx, [rel g_hdr]
    add     ecx, r10d
    mov     [rdx + rax + 8], ecx        ; len
    mov     word [rdx + rax + 12], 0    ; device reads
    mov     word [rdx + rax + 14], 0
    mov     rcx, [rel q_avail + 8]
    mov     eax, [rel q_aidx + 4]
    mov     r9d, [rel q_n + 4]
    dec     r9d
    mov     edx, eax
    and     edx, r9d                    ; avail.ring slot = idx % N
    mov     [rcx + 4 + rdx*2], r11w
    mfence
    inc     eax
    mov     [rel q_aidx + 4], eax
    mov     [rcx + 2], ax               ; avail.idx
    mfence
    mov     edi, 1
    call    vn_notify
    xor     eax, eax
    ret
.bad:
    mov     eax, -1
    ret

; ---------------------------------------------------------------------------
; vnet_recv: rdi = buffer, esi = size -> eax = length copied, 0 = none
; ---------------------------------------------------------------------------
vnet_recv:
    cmp     byte [rel g_ready], 0
    je      .none
    mov     r11d, esi
    cld
.again:
    mov     r9, [rel q_used]
    movzx   eax, word [r9 + 2]          ; used.idx
    mov     ecx, [rel q_lused]
    cmp     ax, cx
    je      .none
    mov     edx, [rel q_n]
    dec     edx
    and     edx, ecx                    ; used.ring slot = last_used % N
    mov     r8d, [r9 + 4 + rdx*8]       ; descriptor id
    mov     r10d, [r9 + 4 + rdx*8 + 4]  ; bytes written by the device
    inc     ecx
    mov     [rel q_lused], ecx
    mov     eax, [rel g_hdr]
    sub     r10d, eax                   ; frame length
    jbe     .repost
    cmp     r8d, RXK
    jae     .repost
    mov     edx, r8d
    imul    edx, BUFSZ
    lea     rsi, [rel rx_buf]
    add     rsi, rdx
    add     rsi, rax                    ; skip the virtio header
    cmp     r10d, r11d
    cmova   r10d, r11d
    push    r10
    push    r8
    mov     ecx, r10d
    rep     movsb
    pop     r8
    pop     r10
    call    .post
    mov     eax, r10d
    ret
.repost:
    call    .post
    jmp     .again
.post:                                  ; hand descriptor r8d back to the device
    mov     rcx, [rel q_avail]
    mov     eax, [rel q_aidx]
    mov     edx, [rel q_n]
    dec     edx
    and     edx, eax
    mov     [rcx + 4 + rdx*2], r8w
    mfence
    inc     eax
    mov     [rel q_aidx], eax
    mov     [rcx + 2], ax
    mfence
    push    rdi                         ; keep the caller's buffer pointer
    xor     edi, edi
    call    vn_notify
    pop     rdi
    ret
.none:
    xor     eax, eax
    ret

section .bss
alignb 4096
q0_mem:         resb QMEM
q1_mem:         resb QMEM
alignb 16
rx_buf:         resb RXK * BUFSZ
tx_buf:         resb TXK * BUFSZ
vnet_mac:       resb 8
q_desc:         resq 2
q_avail:        resq 2
q_used:         resq 2
q_notify:       resq 2
q_n:            resd 2
q_aidx:         resd 2
q_lused:        resd 2
tx_busy:        resd 1                  ; bit i set: transmit buffer i is with the device
tx_lused:       resd 1                  ; transmit used.idx already reclaimed
g_cc:           resq 1
g_nt:           resq 1
g_dev:          resq 1
g_ntmul:        resd 1
g_ntlen:        resd 1
g_caplen:       resd 1
g_feat:         resd 1
g_hdr:          resd 1
g_io:           resw 1
g_ready:        resb 1
g_modern:       resb 1
