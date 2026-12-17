; ============================================================================
; dhcp.asm - DHCPv4 client on netstack.asm (polled, no allocation)
;
; The message layout, the retry timing and the alternating broadcast flag are
; adapted from 00-engine/baremetal/net/udp_dhcp.inc. Differences: a NAK restarts
; the exchange, the lease time is kept and renewed, an ACK must come from the
; server that was asked, and there is no built-in fallback address.
;
; Nothing runs in the background: the owner calls dhcp_refresh before it uses
; the network, and that is when a lease is renewed.
;
; API (System V, callee-saved rbx rbp r12-r15 preserved). nic_init first.
; These calls own netstack while they run: they rebind its UDP port, and they
; call net_init again, so bind your own port afterwards.
;   int  dhcp_acquire(uint32 tsc_mhz /*edi*/)
;            eax = 0 bound (netstack is configured and the address announced),
;            -1 no lease within about 10 s (netstack is left unconfigured)
;   int  dhcp_refresh(void)
;            call only after a successful dhcp_acquire. Past half the lease it
;            asks to extend it; once the lease has ended it acquires again.
;            eax = 0 the address is usable, -1 the lease is lost
;   dhcp_ip, dhcp_gw, dhcp_mask   dwords, packet byte order (gw 0 = none)
;   dhcp_lease                    lease time in seconds, -1 = unlimited
; ============================================================================

global dhcp_acquire
global dhcp_refresh
global dhcp_ip
global dhcp_gw
global dhcp_mask
global dhcp_lease
extern nic_mac
extern net_init
extern net_announce
extern net_udp_bind
extern net_udp_send
extern net_udp_recv
extern net_deadline
extern net_expired
extern net_rx_src_port
extern net_rx_src_ip

%define PORTS       (67 | (68 << 16))   ; to the server's 67, from our 68
%define COOKIE      0x63538263
%define MSGLEN      300
%define RXMAX       1500
%define TOTAL_MS    10000
%define DISC_MS     1800
%define REQ_MS      900
%define REQ_TRIES   4
%define RENEW_MS    1000
%define MAX_LEASE   4000000             ; seconds; keeps the ms count in 32 bits

%define DISCOVER    1
%define OFFER       2
%define REQUEST     3
%define ACK         5
%define NAK         6

section .text

; ---------------------------------------------------------------------------
; send_msg: edi = DISCOVER or REQUEST. In the renewing state (g_renew) the
; REQUEST carries ciaddr and goes to the server; otherwise it is broadcast.
; ---------------------------------------------------------------------------
send_msg:
    push    rbx
    mov     ebx, edi
    lea     rdi, [rel g_tx]
    xor     eax, eax
    mov     ecx, MSGLEN / 4
    cld
    rep     stosd
    lea     rdx, [rel g_tx]
    mov     dword [rdx], 0x00060101     ; BOOTREQUEST, Ethernet, hlen 6
    mov     eax, [rel g_xid]
    mov     [rdx + 4], eax
    cmp     byte [rel g_renew], 0
    je      .flag
    mov     eax, [rel dhcp_ip]
    mov     [rdx + 12], eax             ; ciaddr
    jmp     .hw
.flag:
    cmp     byte [rel g_bcast], 0
    je      .hw
    mov     word [rdx + 10], 0x0080     ; ask for a broadcast reply
.hw:
    mov     eax, [rel nic_mac]
    mov     [rdx + 28], eax
    mov     ax, [rel nic_mac + 4]
    mov     [rdx + 32], ax
    mov     dword [rdx + 236], COOKIE
    lea     rdi, [rdx + 240]
    mov     word [rdi], 53 | (1 << 8)   ; message type
    mov     [rdi + 2], bl
    add     rdi, 3
    cmp     ebx, REQUEST
    jne     .common
    cmp     byte [rel g_renew], 0
    jne     .common                     ; renewing: no requested-ip, no server-id
    mov     word [rdi], 50 | (4 << 8)
    mov     eax, [rel g_offer]
    mov     [rdi + 2], eax
    add     rdi, 6
    mov     eax, [rel g_server]
    test    eax, eax
    jz      .common
    mov     word [rdi], 54 | (4 << 8)
    mov     [rdi + 2], eax
    add     rdi, 6
.common:
    mov     word [rdi], 61 | (7 << 8)   ; client id: type 1 + MAC
    mov     byte [rdi + 2], 1
    mov     eax, [rel nic_mac]
    mov     [rdi + 3], eax
    mov     ax, [rel nic_mac + 4]
    mov     [rdi + 7], ax
    add     rdi, 9
    mov     word [rdi], 12 | (7 << 8)   ; host name
    mov     dword [rdi + 2], 'llm-'
    mov     dword [rdi + 6], 'asm'      ; its NUL is overwritten by the next option
    add     rdi, 9
    mov     dword [rdi], 55 | (3 << 8) | (1 << 16) | (3 << 24) ; want mask, router,
    mov     byte [rdi + 4], 51                                 ; lease time
    mov     byte [rdi + 5], 255
    mov     edi, -1
    cmp     byte [rel g_renew], 0
    je      .send
    mov     edi, [rel g_server]
    test    edi, edi
    jnz     .send
    mov     edi, -1
.send:
    mov     esi, PORTS
    mov     ecx, MSGLEN
    call    net_udp_send                ; a failure is covered by the retries
    pop     rbx
    ret

; ---------------------------------------------------------------------------
; recv_msg: take one reply to our transaction, if there is one
; eax = message type (0 = nothing usable); fills r_ip r_mask r_gw r_server r_lease
; ---------------------------------------------------------------------------
recv_msg:
    push    rbx
    lea     rdi, [rel g_rx]
    mov     esi, RXMAX
    call    net_udp_recv
    cmp     eax, 240
    jl      .none                       ; also -1: nothing waiting
    cmp     dword [rel net_rx_src_port], 67
    jne     .none
    lea     rbx, [rel g_rx]
    mov     edx, eax                    ; length
    cmp     byte [rbx], 2               ; BOOTREPLY
    jne     .none
    mov     eax, [rel g_xid]
    cmp     [rbx + 4], eax
    jne     .none
    mov     eax, [rel nic_mac]
    cmp     [rbx + 28], eax
    jne     .none
    mov     ax, [rel nic_mac + 4]
    cmp     [rbx + 32], ax
    jne     .none
    cmp     dword [rbx + 236], COOKIE
    jne     .none
    mov     eax, [rbx + 16]             ; yiaddr
    mov     [rel r_ip], eax
    xor     eax, eax
    mov     [rel r_mask], eax
    mov     [rel r_gw], eax
    mov     [rel r_server], eax
    mov     [rel r_lease], eax
    xor     r8d, r8d                    ; message type
    mov     ecx, 240                    ; option cursor
.opt:
    cmp     ecx, edx
    jae     .done
    movzx   eax, byte [rbx + rcx]
    test    al, al                      ; pad
    jnz     .notpad
    inc     ecx
    jmp     .opt
.notpad:
    cmp     al, 255
    je      .done
    lea     r9d, [rcx + 2]
    cmp     r9d, edx
    ja      .done
    movzx   r10d, byte [rbx + rcx + 1]  ; option length
    add     r9d, r10d                   ; next option
    cmp     r9d, edx
    ja      .done
    cmp     al, 53
    jne     .o4
    cmp     r10d, 1
    jb      .next
    movzx   r8d, byte [rbx + rcx + 2]
    jmp     .next
.o4:
    cmp     r10d, 4                     ; the rest are 4-byte values
    jb      .next
    mov     r11d, [rbx + rcx + 2]
    cmp     al, 1
    jne     .o3
    mov     [rel r_mask], r11d
    jmp     .next
.o3:
    cmp     al, 3
    jne     .o54
    mov     [rel r_gw], r11d            ; the first router listed
    jmp     .next
.o54:
    cmp     al, 54
    jne     .o51
    mov     [rel r_server], r11d
    jmp     .next
.o51:
    cmp     al, 51
    jne     .next
    bswap   r11d
    mov     [rel r_lease], r11d
.next:
    mov     ecx, r9d
    jmp     .opt
.done:
    mov     eax, r8d
    cmp     eax, OFFER
    je      .sane
    cmp     eax, ACK
    jne     .ret
.sane:                                  ; an offer or an ACK must carry values we can use
    mov     ecx, [rel r_ip]
    call    addr_ok
    test    eax, eax
    jz      .none
    mov     edx, [rel r_mask]
    test    edx, edx
    jz      .gw                         ; none given: the default mask is used
    mov     eax, edx
    bswap   eax
    not     eax                         ; host bits: must be 2^k - 1, at least 2 of them
    cmp     eax, 3
    jb      .none
    lea     ecx, [rax + 1]
    test    ecx, eax
    jnz     .none                       ; ones that are not contiguous
.gw:
    mov     ecx, [rel r_gw]
    test    ecx, ecx
    jz      .okmsg
    call    addr_ok
    test    eax, eax
    jz      .nogw
    mov     edx, [rel r_mask]
    test    edx, edx
    jnz     .m
    mov     edx, 0x00FFFFFF             ; the default mask, as in bind_lease
.m: mov     eax, [rel r_gw]
    xor     eax, [rel r_ip]
    test    eax, edx                    ; the gateway must be on our network
    jnz     .nogw
    mov     eax, [rel r_gw]
    cmp     eax, [rel r_ip]
    jne     .okmsg
.nogw:
    mov     dword [rel r_gw], 0         ; an unusable gateway is the same as none
.okmsg:
    mov     eax, r8d
.ret:
    pop     rbx
    ret
.none:
    xor     eax, eax
    pop     rbx
    ret

; addr_ok: ecx = address as in the packet (first octet in the low byte) -> eax = 1 if it can
; be a host address: not 0, not broadcast, not loopback, not multicast or above
addr_ok:
    xor     eax, eax
    test    ecx, ecx
    jz      .no
    cmp     ecx, -1
    je      .no
    cmp     cl, 127
    je      .no
    cmp     cl, 224
    jae     .no
    mov     eax, 1
.no:
    ret

; ---------------------------------------------------------------------------
; bind_lease: adopt the ACK in r_* and set the renewal and expiry times
; ---------------------------------------------------------------------------
bind_lease:
    push    rbx
    mov     eax, [rel r_ip]
    mov     [rel dhcp_ip], eax
    mov     eax, [rel r_mask]
    test    eax, eax
    jnz     .m
    mov     eax, 0x00FFFFFF
.m: mov     [rel dhcp_mask], eax
    mov     eax, [rel r_gw]
    mov     [rel dhcp_gw], eax
    mov     eax, [rel r_server]
    test    eax, eax
    jz      .l
    mov     [rel g_server], eax
.l: mov     eax, [rel r_lease]
    test    eax, eax                    ; no lease time: treat as unlimited
    jnz     .have
    mov     eax, -1
.have:
    mov     [rel dhcp_lease], eax
    cmp     eax, -1
    je      .apply
    mov     ebx, MAX_LEASE
    cmp     eax, ebx
    cmova   eax, ebx
    mov     ebx, eax                    ; seconds
    imul    edi, ebx, 500               ; renew at half
    call    net_deadline
    mov     [rel g_t1], rax
    imul    edi, ebx, 1000
    call    net_deadline
    mov     [rel g_end], rax
.apply:
    pop     rbx
    ; fall through
configure:                              ; netstack takes the lease (clears ARP and the port)
    mov     edi, [rel dhcp_ip]
    mov     esi, [rel dhcp_gw]
    mov     edx, [rel dhcp_mask]
    mov     ecx, [rel g_mhz]
    jmp     net_init

; ---------------------------------------------------------------------------
dhcp_acquire:
    push    rbx
    push    r12
    push    r13
    mov     [rel g_mhz], edi
    mov     byte [rel g_renew], 0
    xor     edi, edi                    ; unconfigured while we ask
    xor     esi, esi
    xor     edx, edx
    mov     ecx, [rel g_mhz]
    call    net_init
    mov     edi, 68
    call    net_udp_bind
    rdtsc
    xor     eax, [rel nic_mac + 2]
    mov     [rel g_xid], eax
    mov     byte [rel g_bcast], 0
    mov     edi, TOTAL_MS
    call    net_deadline
    mov     r12, rax                    ; give up at
.discover:
    mov     rdi, r12
    call    net_expired
    test    eax, eax
    jnz     .fail
    mov     edi, DISCOVER
    call    send_msg
    xor     byte [rel g_bcast], 1       ; alternate the broadcast flag on retries
    mov     edi, DISC_MS
    call    net_deadline
    mov     r13, rax
.w_offer:
    call    recv_msg
    cmp     eax, OFFER
    jne     .no_offer
    mov     eax, [rel r_ip]
    test    eax, eax
    jz      .no_offer
    cmp     eax, -1
    je      .no_offer
    mov     [rel g_offer], eax
    mov     eax, [rel r_server]
    test    eax, eax                    ; no server id option: the sender is the server
    jnz     .have_srv
    mov     eax, [rel net_rx_src_ip]
.have_srv:
    mov     [rel g_server], eax
    jmp     .request
.no_offer:
    mov     rdi, r13
    call    net_expired
    test    eax, eax
    jz      .w_offer
    jmp     .discover

.request:
    mov     ebx, REQ_TRIES
.rq:
    mov     rdi, r12
    call    net_expired
    test    eax, eax
    jnz     .fail
    mov     edi, REQUEST
    call    send_msg
    mov     edi, REQ_MS
    call    net_deadline
    mov     r13, rax
.w_ack:
    call    recv_msg
    cmp     eax, ACK
    je      .ack
    cmp     eax, NAK
    je      .nak
.no_ack:
    mov     rdi, r13
    call    net_expired
    test    eax, eax
    jz      .w_ack
    xor     byte [rel g_bcast], 1
    dec     ebx
    jnz     .rq
    jmp     .discover                   ; the offer is stale
.nak:
    mov     eax, [rel r_server]         ; only the server we asked can refuse
    cmp     eax, [rel g_server]
    jne     .no_ack
    mov     edi, DISC_MS / 4            ; pause, so a server that always refuses is not flooded
    call    net_deadline
    mov     r13, rax
.pause:
    mov     rdi, r13
    call    net_expired
    test    eax, eax
    jz      .pause
    jmp     .discover
.ack:
    call    ack_from_server             ; option 54, or the sender if the option is missing
    test    eax, eax
    jz      .no_ack
    mov     eax, [rel r_ip]             ; same test as for the offer
    test    eax, eax
    jz      .no_ack
    cmp     eax, -1
    je      .no_ack
    call    bind_lease
    call    net_announce
    xor     eax, eax
    jmp     .out
.fail:
    mov     eax, -1
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------------------
dhcp_refresh:
    cmp     dword [rel dhcp_lease], -1
    je      .ok
    mov     rdi, [rel g_t1]
    call    net_expired
    test    eax, eax
    jz      .ok                         ; first half of the lease
    mov     rdi, [rel g_end]
    call    net_expired
    test    eax, eax
    jz      renew
    mov     edi, [rel g_mhz]            ; the lease has ended: start over
    jmp     dhcp_acquire
.ok:
    xor     eax, eax
    ret

; ack_from_server: eax = 1 if the reply just parsed comes from the server we asked: its
; option 54 names it, or, with no such option, it was sent from its address
ack_from_server:
    mov     eax, [rel r_server]
    test    eax, eax
    jnz     .id
    mov     eax, [rel net_rx_src_ip]
.id:
    cmp     eax, [rel g_server]
    sete    al
    movzx   eax, al
    ret

; renew: one REQUEST to the server. No answer keeps the address until the lease
; ends; a NAK gives it up and acquires again. eax as dhcp_refresh
renew:
    push    r12
    mov     byte [rel g_renew], 1
    mov     edi, 68
    call    net_udp_bind
    rdtsc
    xor     eax, [rel nic_mac + 2]
    mov     [rel g_xid], eax
    mov     edi, REQUEST
    call    send_msg
    mov     edi, RENEW_MS
    call    net_deadline
    mov     r12, rax
.w: call    recv_msg
    cmp     eax, NAK
    je      .nak
    cmp     eax, ACK
    jne     .t
    call    ack_from_server
    test    eax, eax
    jz      .t
    mov     eax, [rel r_ip]
    cmp     eax, [rel dhcp_ip]
    jne     .t
    mov     byte [rel g_renew], 0
    call    bind_lease
    jmp     .ok
.t: mov     rdi, r12
    call    net_expired
    test    eax, eax
    jz      .w
    mov     byte [rel g_renew], 0
    mov     rdi, [rel g_end]            ; no answer: the address is kept only while the lease lasts
    call    net_expired
    test    eax, eax
    jz      .ok
    mov     edi, [rel g_mhz]
    pop     r12
    jmp     dhcp_acquire
.ok:
    xor     eax, eax
    pop     r12
    ret
.nak:
    mov     eax, [rel r_server]         ; only the leasing server can take it back
    cmp     eax, [rel g_server]
    jne     .t
    mov     byte [rel g_renew], 0
    mov     edi, [rel g_mhz]
    pop     r12
    jmp     dhcp_acquire

section .bss
alignb 8
g_t1:       resq 1
g_end:      resq 1
dhcp_ip:    resd 1
dhcp_gw:    resd 1
dhcp_mask:  resd 1
dhcp_lease: resd 1
g_server:   resd 1
g_offer:    resd 1
g_xid:      resd 1
g_mhz:      resd 1
r_ip:       resd 1
r_mask:     resd 1
r_gw:       resd 1
r_server:   resd 1
r_lease:    resd 1
g_renew:    resb 1
g_bcast:    resb 1
alignb 8
g_tx:       resb MSGLEN
g_rx:       resb RXMAX
