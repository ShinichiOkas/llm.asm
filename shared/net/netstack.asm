; ============================================================================
; netstack.asm - minimal IPv4 over nic.asm: ARP, ICMP echo, UDP (polled)
;
; The address is set by the caller (static, or from a DHCP client). One bound UDP port, one queued datagram,
; no fragmentation, no IP options, no UDP receive checksum check (the
; Ethernet CRC already covers the frame), UDP send checksum = 0 (legal in
; IPv4). Enough to answer ping and to run a stop-and-wait protocol over UDP.
;
; All IPv4 addresses are passed and returned as a dword holding the four
; address bytes in packet order (10.0.2.15 = bytes 0A 00 02 0F, little-endian
; dword 0x0F02000A). Ports are host order.
;
; API (System V, callee-saved rbx rbp r12-r15 preserved)
;   void net_init(uint32 ip /*edi*/, uint32 gateway /*esi*/, uint32 mask /*edx*/,
;                 uint32 tsc_mhz /*ecx, 0 = assume 2000*/)
;                 call nic_init first. The same card must stay the only user.
;                 ip 0 = not configured yet: nothing is answered, and UDP to any
;                 destination address is accepted (for DHCP)
;   void net_announce(void)
;                 broadcast a gratuitous ARP for the configured address
;   void net_udp_bind(uint32 port /*edi*/)
;                 the one local port whose datagrams net_udp_recv returns
;   void net_poll(void)
;                 service the card: answer ARP and ping, queue one UDP datagram
;   int  net_udp_send(uint32 dst_ip /*edi*/, uint32 ports /*esi: dport | sport<<16*/,
;                     void *data /*rdx*/, uint32 len /*ecx, <= 1472*/)
;                 eax = 0 sent, -1 failed (no ARP answer, bad length, ring full).
;                 dst_ip 255.255.255.255 goes to the Ethernet broadcast address.
;                 Off-link destinations go through the gateway (-1 if there is none).
;   int  net_udp_recv(void *buf /*rdi*/, uint32 max /*esi*/)
;                 eax = payload length copied, -1 if no datagram is waiting.
;                 Source in net_rx_src_ip / net_rx_src_port.
; Counters in net_stat (dwords): [0] ARP replies sent, [1] ICMP echo replies sent,
; [2] UDP datagrams queued, [3] frames received, [4] of them ARP, [5] IPv4, [6] other.
;   uint64 net_deadline(uint32 ms /*edi*/)   TSC value ms from now
;   int    net_expired(uint64 deadline /*rdi*/)  1 once the TSC has reached it
; ============================================================================

global net_init
global net_announce
global net_udp_bind
global net_poll
global net_udp_send
global net_udp_recv
global net_deadline
global net_expired
global net_rx_src_ip
global net_rx_src_port
global net_stat
global net_last
extern nic_send
extern nic_recv
extern nic_mac

%define ARPN        16
%define SLOTSZ      1500

section .text

; ---------------------------------------------------------------------------
; time
; ---------------------------------------------------------------------------
net_deadline:                           ; edi = ms -> rax
    mov     edi, edi
    mov     eax, [rel g_tscmhz]
    imul    rax, rdi
    imul    rax, rax, 1000
    mov     r8, rax
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    add     rax, r8
    ret

net_expired:                            ; rdi = deadline -> eax
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    xor     ecx, ecx
    cmp     rax, rdi
    setae   cl
    mov     eax, ecx
    ret

; ---------------------------------------------------------------------------
; setup
; ---------------------------------------------------------------------------
net_init:
    mov     [rel g_ip], edi
    mov     [rel g_gw], esi
    mov     [rel g_mask], edx
    test    ecx, ecx
    jnz     .t
    mov     ecx, 2000
.t: mov     [rel g_tscmhz], ecx
    lea     rdi, [rel arp_cache]
    xor     eax, eax
    mov     ecx, ARPN * 12 / 4
    cld
    rep     stosd
    mov     dword [rel g_arp_rr], 0
    mov     dword [rel g_slot_len], -1
    mov     word [rel g_port_be], 0
    mov     word [rel g_ipid], 1
    ret

net_udp_bind:
    mov     eax, edi
    xchg    al, ah
    mov     [rel g_port_be], ax
    ret

; ---------------------------------------------------------------------------
; net_csum: rsi = data, ecx = len -> eax = 16-bit one's-complement checksum,
; already in the byte order to store straight into the packet
; ---------------------------------------------------------------------------
net_csum:
    xor     eax, eax
    mov     edx, ecx
    shr     ecx, 1
    jz      .odd
.l: movzx   r8d, word [rsi]
    add     eax, r8d
    add     rsi, 2
    dec     ecx
    jnz     .l
.odd:
    test    dl, 1
    jz      .f
    movzx   r8d, byte [rsi]
    add     eax, r8d
.f: mov     r8d, eax
    shr     r8d, 16
    movzx   eax, ax
    add     eax, r8d
    mov     r8d, eax
    shr     r8d, 16
    add     eax, r8d
    not     eax
    movzx   eax, ax
    ret

; ---------------------------------------------------------------------------
; ARP cache: ARPN entries of { ip(4), mac(6), pad(2) }
; ---------------------------------------------------------------------------
arp_lookup:                             ; edi = ip -> rax = &mac or 0
    test    edi, edi
    jz      .no
    lea     rax, [rel arp_cache]
    mov     ecx, ARPN
.l: cmp     [rax], edi
    jne     .n
    add     rax, 4
    ret
.n: add     rax, 12
    dec     ecx
    jnz     .l
.no:
    xor     eax, eax
    ret

arp_learn:                              ; edi = ip, rsi = &mac, edx = 1 may add an entry, 0 only refreshes one
    test    edi, edi
    jz      .r
    cmp     edi, -1
    je      .r
    test    byte [rsi], 1               ; a group address is never a sender
    jnz     .r
    lea     rax, [rel arp_cache]
    mov     ecx, ARPN
.l: cmp     [rax], edi
    je      .set
    add     rax, 12
    dec     ecx
    jnz     .l
    test    edx, edx
    jz      .r                          ; not meant for us: no new entry
    mov     ecx, [rel g_arp_rr]
    lea     edx, [rcx + 1]
    and     edx, ARPN - 1
    mov     [rel g_arp_rr], edx
    imul    ecx, ecx, 12
    lea     rax, [rel arp_cache]
    add     rax, rcx
.set:
    mov     [rax], edi
    mov     edx, [rsi]
    mov     [rax + 4], edx
    movzx   edx, word [rsi + 4]
    mov     [rax + 8], dx
.r: ret

; ---------------------------------------------------------------------------
; ARP request / reply builders (frame in g_tx)
; ---------------------------------------------------------------------------
arp_frame:                              ; rdi = dst mac ptr, esi = target ip, edx = op (BE-in-LE: 0x0100 / 0x0200)
    lea     r8, [rel g_tx]
    mov     eax, [rdi]
    mov     [r8], eax
    movzx   eax, word [rdi + 4]
    mov     [r8 + 4], ax
    mov     eax, [rel nic_mac]
    mov     [r8 + 6], eax
    movzx   eax, word [rel nic_mac + 4]
    mov     [r8 + 10], ax
    mov     word [r8 + 12], 0x0608
    mov     word [r8 + 14], 0x0100
    mov     word [r8 + 16], 0x0008
    mov     byte [r8 + 18], 6
    mov     byte [r8 + 19], 4
    mov     [r8 + 20], dx
    mov     eax, [rel nic_mac]
    mov     [r8 + 22], eax
    movzx   eax, word [rel nic_mac + 4]
    mov     [r8 + 26], ax
    mov     eax, [rel g_ip]
    mov     [r8 + 28], eax
    mov     eax, [rdi]                  ; target hardware address = dst mac (or ff.. / 0 for a request)
    mov     [r8 + 32], eax
    movzx   eax, word [rdi + 4]
    mov     [r8 + 36], ax
    mov     [r8 + 38], esi
    mov     rdi, r8
    mov     esi, 42
    jmp     nic_send                  ; tail call

net_announce:                           ; gratuitous ARP: a request for our own address
    mov     edi, [rel g_ip]
    test    edi, edi
    jnz     arp_request
    ret

arp_request:                            ; edi = target ip
    mov     esi, edi
    lea     rdi, [rel bcast_mac]
    mov     edx, 0x0100
    jmp     arp_frame

; ---------------------------------------------------------------------------
; net_poll: drain up to 16 frames
; ---------------------------------------------------------------------------
net_poll:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12d, 16
.next:
    lea     rdi, [rel g_rx]
    mov     esi, 1600
    call    nic_recv
    test    eax, eax
    jz      .done
    mov     r13d, eax                   ; frame length
    inc     dword [rel net_stat + 12]   ; frames received
    lea     rbx, [rel g_rx]
    movzx   eax, word [rbx + 12]        ; remember the last frame: ethertype, length, source MAC
    xchg    al, ah
    mov     [rel net_last], eax
    mov     [rel net_last + 4], r13d
    mov     eax, [rbx + 6]
    mov     [rel net_last + 8], eax
    movzx   eax, word [rbx + 10]
    mov     [rel net_last + 12], ax
    cmp     r13d, 42
    jb      .cont
    test    byte [rbx + 6], 1           ; a group source address is forged: never
    jnz     .cont                       ; answer it (replies would go to everyone)
    movzx   eax, word [rbx + 12]
    cmp     ax, 0x0608
    je      .arp
    cmp     ax, 0x0008
    je      .ip
    inc     dword [rel net_stat + 24]   ; other ethertype
.cont:
    dec     r12d
    jnz     .next
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---- ARP -------------------------------------------------------------------
.arp:
    inc     dword [rel net_stat + 16]   ; ARP frames
    cmp     word [rbx + 14], 0x0100     ; Ethernet
    jne     .cont
    cmp     word [rbx + 16], 0x0008
    jne     .cont
    cmp     word [rbx + 18], 0x0406     ; hlen 6, plen 4
    jne     .cont
    mov     edi, [rbx + 28]             ; sender ip
    lea     rsi, [rbx + 22]             ; sender mac
    xor     edx, edx                    ; only ARP addressed to us adds an entry: the other
    mov     eax, [rbx + 38]             ; hosts' requests would push the entries we need out
    test    eax, eax                    ; of the 16 on a busy LAN
    jz      .arp_lrn
    cmp     eax, [rel g_ip]
    jne     .arp_lrn
    inc     edx
.arp_lrn:
    call    arp_learn
    cmp     word [rbx + 20], 0x0100     ; request?
    jne     .cont
    mov     eax, [rbx + 38]
    cmp     eax, [rel g_ip]
    jne     .cont
    test    eax, eax                    ; no address yet: answer nothing
    jz      .cont
    lea     rdi, [rbx + 22]             ; reply to the sender's mac / ip
    mov     esi, [rbx + 28]
    mov     edx, 0x0200
    call    arp_frame
    inc     dword [rel net_stat]
    jmp     .cont

; ---- IPv4 ------------------------------------------------------------------
.ip:
    inc     dword [rel net_stat + 20]   ; IPv4 frames
    movzx   eax, byte [rbx + 14]
    mov     ecx, eax
    shr     ecx, 4
    cmp     ecx, 4
    jne     .cont
    and     eax, 0xF
    shl     eax, 2
    cmp     eax, 20
    jb      .cont
    mov     r14d, eax                   ; header length
    movzx   eax, word [rbx + 20]        ; flags / fragment offset
    test    eax, 0xFF3F                 ; MF or offset (bytes: 3F mask on the first byte)
    jnz     .cont
    movzx   edx, word [rbx + 16]        ; total length (big endian)
    xchg    dl, dh
    lea     eax, [r14 + 8]
    cmp     edx, eax
    jb      .cont
    lea     eax, [rdx + 14]
    cmp     eax, r13d
    ja      .cont                       ; truncated
    push    rdx                         ; header checksum (net_csum clobbers edx)
    lea     rsi, [rbx + 14]
    mov     ecx, r14d
    call    net_csum
    pop     rdx
    test    eax, eax
    jnz     .cont
    cmp     dword [rel g_ip], 0         ; not configured: let a DHCP reply in
    je      .for_us
    mov     eax, [rbx + 30]             ; destination
    cmp     eax, [rel g_ip]
    je      .for_us
    cmp     eax, -1
    je      .for_us
    mov     ecx, [rel g_mask]           ; this subnet's broadcast address
    not     ecx
    or      ecx, [rel g_ip]
    cmp     eax, ecx
    jne     .cont
.for_us:
    cmp     byte [rbx + 23], 17
    je      .udp
    cmp     byte [rbx + 23], 1
    je      .icmp
    jmp     .cont

; ---- ICMP echo request -----------------------------------------------------
.icmp:
    mov     eax, [rbx + 30]
    cmp     eax, [rel g_ip]             ; unicast only
    jne     .cont
    test    eax, eax
    jz      .cont
    lea     rsi, [rbx + 14]
    add     rsi, r14
    cmp     byte [rsi], 8
    jne     .cont
    push    rdx                         ; do not echo a corrupted request
    mov     ecx, edx
    sub     ecx, r14d
    call    net_csum
    pop     rdx
    test    eax, eax
    jnz     .cont
    mov     r13d, edx                   ; ip total length
    lea     ecx, [r13 + 14]
    lea     rsi, [rbx]
    lea     rdi, [rel g_tx]
    cld
    rep     movsb
    lea     rdi, [rel g_tx]
    mov     eax, [rbx + 6]              ; eth dst = old src
    mov     [rdi], eax
    movzx   eax, word [rbx + 10]
    mov     [rdi + 4], ax
    mov     eax, [rel nic_mac]
    mov     [rdi + 6], eax
    movzx   eax, word [rel nic_mac + 4]
    mov     [rdi + 10], ax
    mov     eax, [rbx + 26]             ; ip dst = old src, src = us
    mov     [rdi + 30], eax
    mov     eax, [rel g_ip]
    mov     [rdi + 26], eax
    mov     byte [rdi + 22], 64
    mov     word [rdi + 24], 0
    lea     rsi, [rdi + 14]
    mov     ecx, r14d
    call    net_csum
    lea     rdi, [rel g_tx]
    mov     [rdi + 24], ax
    lea     rsi, [rdi + 14]
    add     rsi, r14
    mov     byte [rsi], 0               ; echo reply
    mov     word [rsi + 2], 0
    mov     ecx, r13d
    sub     ecx, r14d
    call    net_csum
    lea     rdi, [rel g_tx]
    lea     rsi, [rdi + 14]
    add     rsi, r14
    mov     [rsi + 2], ax
    lea     esi, [r13 + 14]
    call    nic_send
    inc     dword [rel net_stat + 4]
    jmp     .cont

; ---- UDP -------------------------------------------------------------------
.udp:
    cmp     dword [rel g_slot_len], -1
    jne     .cont                       ; slot busy: drop
    movzx   eax, word [rel g_port_be]
    test    eax, eax
    jz      .cont
    lea     rsi, [rbx + 14]
    add     rsi, r14                    ; -> UDP header
    cmp     [rsi + 2], ax
    jne     .cont
    movzx   ecx, word [rsi + 4]
    xchg    cl, ch                      ; udp length
    sub     ecx, 8
    jb      .cont
    lea     eax, [rcx + 8]
    add     eax, r14d
    cmp     eax, edx                    ; must fit inside the ip total length
    ja      .cont
    cmp     ecx, SLOTSZ
    ja      .cont
    movzx   eax, word [rsi]
    xchg    al, ah
    mov     [rel net_rx_src_port], eax
    mov     eax, [rbx + 26]
    mov     [rel net_rx_src_ip], eax
    add     rsi, 8
    lea     rdi, [rel g_slot]
    mov     [rel g_slot_len], ecx
    cld
    rep     movsb
    inc     dword [rel net_stat + 8]
    jmp     .cont

; ---------------------------------------------------------------------------
; net_udp_recv
; ---------------------------------------------------------------------------
net_udp_recv:
    push    rdi
    push    rsi
    call    net_poll
    pop     rsi
    pop     rdi
    mov     eax, [rel g_slot_len]
    cmp     eax, -1
    je      .r
    cmp     eax, esi
    cmova   eax, esi
    mov     ecx, eax
    lea     rsi, [rel g_slot]
    cld
    rep     movsb
    mov     dword [rel g_slot_len], -1
.r: ret

; ---------------------------------------------------------------------------
; net_udp_send
; ---------------------------------------------------------------------------
net_udp_send:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    cmp     ecx, 1472
    ja      .fail
    mov     r12d, edi                   ; destination ip
    mov     r13d, esi                   ; dport | sport << 16
    mov     r14, rdx                    ; data
    mov     r15d, ecx                   ; length
    cmp     r12d, -1
    jne     .unicast
    lea     rbx, [rel bcast_mac]
    jmp     .build
.unicast:
    mov     ebp, r12d                   ; next hop
    mov     eax, r12d
    xor     eax, [rel g_ip]
    and     eax, [rel g_mask]
    jz      .onlink
    mov     ebp, [rel g_gw]
    test    ebp, ebp
    jz      .fail                       ; off-link and no gateway
.onlink:
    mov     r8d, 8                      ; attempts: ~2 s, a NIC can need that after link-up
.try:
    mov     edi, ebp
    call    arp_lookup
    test    rax, rax
    jnz     .have
    push    r8
    mov     edi, ebp
    call    arp_request
    test    eax, eax
    jnz     .fail_pop                   ; cannot even transmit
    mov     edi, 250
    call    net_deadline
    mov     rbx, rax
.wait:
    call    net_poll
    mov     edi, ebp
    call    arp_lookup
    test    rax, rax
    jnz     .got
    mov     rdi, rbx
    call    net_expired
    test    eax, eax
    jz      .wait
    pop     r8
    dec     r8d
    jnz     .try
    jmp     .fail
.fail_pop:
    pop     r8
    jmp     .fail
.got:
    pop     r8
.have:
    mov     rbx, rax
.build:
    lea     rdi, [rel g_tx]
    mov     eax, [rbx]
    mov     [rdi], eax
    movzx   eax, word [rbx + 4]
    mov     [rdi + 4], ax
    mov     eax, [rel nic_mac]
    mov     [rdi + 6], eax
    movzx   eax, word [rel nic_mac + 4]
    mov     [rdi + 10], ax
    mov     word [rdi + 12], 0x0008
    mov     word [rdi + 14], 0x0045     ; version/ihl, tos
    lea     eax, [r15 + 28]
    xchg    al, ah
    mov     [rdi + 16], ax              ; total length
    movzx   eax, word [rel g_ipid]
    inc     word [rel g_ipid]
    mov     [rdi + 18], ax
    mov     word [rdi + 20], 0x0040     ; DF
    mov     byte [rdi + 22], 64
    mov     byte [rdi + 23], 17
    mov     word [rdi + 24], 0
    mov     eax, [rel g_ip]
    mov     [rdi + 26], eax
    mov     [rdi + 30], r12d
    lea     rsi, [rdi + 14]
    mov     ecx, 20
    call    net_csum
    lea     rdi, [rel g_tx]
    mov     [rdi + 24], ax
    mov     eax, r13d
    shr     eax, 16
    xchg    al, ah
    mov     [rdi + 34], ax              ; sport
    mov     eax, r13d
    xchg    al, ah
    mov     [rdi + 36], ax              ; dport
    lea     eax, [r15 + 8]
    xchg    al, ah
    mov     [rdi + 38], ax              ; udp length
    mov     word [rdi + 40], 0          ; checksum unused
    lea     rdi, [rel g_tx + 42]
    mov     rsi, r14
    mov     ecx, r15d
    cld
    rep     movsb
    lea     rdi, [rel g_tx]
    lea     esi, [r15 + 42]
    call    nic_send
    jmp     .out
.fail:
    mov     eax, -1
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
bcast_mac:  db 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0

section .bss
alignb 16
arp_cache:      resb ARPN * 12
g_tx:           resb 1600
g_rx:           resb 1600
g_slot:         resb SLOTSZ + 4
g_slot_len:     resd 1
net_rx_src_ip:  resd 1
net_rx_src_port: resd 1
net_last:       resd 4          ; last frame received: ethertype, length, source MAC (6)
net_stat:       resd 8          ; arp replies sent, echo replies sent, udp datagrams queued,
                                ; frames received, ARP, IPv4, other ethertype (4 bytes each)
g_ip:           resd 1
g_gw:           resd 1
g_mask:         resd 1
g_tscmhz:       resd 1
g_arp_rr:       resd 1
g_port_be:      resw 1
g_ipid:         resw 1
