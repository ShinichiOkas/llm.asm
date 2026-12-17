; ============================================================================
; net/ipv4_icmp.inc - Pure x86-64 NASM IPv4 + RFC 1071 Checksum + ICMP Echo
; ============================================================================

%define IP_PROTO_ICMP       1
%define IP_PROTO_TCP        6
%define IP_PROTO_UDP        17

; ----------------------------------------------------------------------------
; net_cksum_add(eax=acc32, rdi=buf, esi=len) -> eax = updated 32-bit sum
; Preserves rbx, rbp, r12-r15.
; ----------------------------------------------------------------------------
net_cksum_add:
    push rcx
    push rdx
    push rdi
    mov ecx,esi
    shr ecx,1
    jz .tail
.lp:
    movzx edx,word [rdi]
    add eax,edx
    add rdi,2
    dec ecx
    jnz .lp
.tail:
    test esi,1
    jz .done
    movzx edx,byte [rdi]
    add eax,edx
.done:
    pop rdi
    pop rdx
    pop rcx
    ret

; ----------------------------------------------------------------------------
; net_cksum_finish(eax=acc32) -> ax = 16-bit 1's-complement checksum (wire NBO)
; ----------------------------------------------------------------------------
net_cksum_finish:
    push rdx
    mov edx,eax
    shr edx,16
    and eax,0xffff
    add eax,edx
    mov edx,eax
    shr edx,16
    add eax,edx
    not ax
    and eax,0xffff
    pop rdx
    ret

; ----------------------------------------------------------------------------
; net_cksum(rdi=buf, esi=len) -> ax = checksum (wire NBO)
; ----------------------------------------------------------------------------
net_cksum:
    xor eax,eax
    call net_cksum_add
    jmp net_cksum_finish

; ----------------------------------------------------------------------------
; net_pseudo_cksum(edi=src_ip_nbo, esi=dst_ip_nbo, dl=proto,
;                  rcx=seg_ptr, r8d=seg_len) -> ax = checksum (wire NBO)
; ----------------------------------------------------------------------------
net_pseudo_cksum:
    sub rsp,16
    mov [rsp+0],edi                     ; src IP (NBO)
    mov [rsp+4],esi                     ; dst IP (NBO)
    mov byte [rsp+8],0                  ; zero
    mov [rsp+9],dl                      ; protocol
    mov eax,r8d
    rol ax,8
    mov [rsp+10],ax                     ; segment length (BE)

    xor eax,eax
    mov rdi,rsp
    mov esi,12
    call net_cksum_add
    mov rdi,rcx
    mov esi,r8d
    call net_cksum_add
    call net_cksum_finish
    add rsp,16
    ret

; ----------------------------------------------------------------------------
; net_ipv4_rx(rdi=eth_hdr, rsi=ip_pkt, edx=len)
; Strictly validates IPv4 header, updates ARP table, dispatches ICMP/UDP/TCP.
; ----------------------------------------------------------------------------
net_ipv4_rx:
    cmp edx,20
    jb .ret
    movzx eax,byte [rsi+0]
    mov ecx,eax
    shr ecx,4
    cmp ecx,4                           ; IPv4 version == 4?
    jne .ret
    and eax,0x0f
    shl eax,2                           ; ihl_bytes
    cmp eax,20
    jb .ret
    cmp eax,edx
    ja .ret

    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12,rdi                         ; eth_hdr
    mov r13,rsi                         ; ip_pkt
    mov r14d,eax                        ; ihl_bytes

    ; Validate total_len
    movzx r15d,word [r13+2]
    rol r15w,8                          ; total_len (HBO)
    cmp r15d,r14d
    jb .done
    cmp r15d,edx
    ja .done

    ; Reject fragmented IPv4 packets (MF=0x2000 or frag_off!=0)
    movzx eax,word [r13+6]
    rol ax,8
    test eax,0x3fff
    jnz .done

    ; Verify IPv4 header checksum == 0
    mov rdi,r13
    mov esi,r14d
    call net_cksum
    test ax,ax
    jnz .done

    ; Check destination IP acceptance
    mov ebx,[r13+16]                    ; dst_ip (NBO)
    movzx ecx,byte [r13+9]              ; proto
    xor r8d,r8d                         ; r8d = 1 if unicast match to [net_ip]
    mov eax,[net_ip]
    test eax,eax
    jz .no_ip_yet
    cmp ebx,eax
    jne .chk_bcast
    mov r8d,1
    jmp .addr_ok
.chk_bcast:
    ; Allow limited broadcast / directed broadcast for UDP only
    cmp ecx,IP_PROTO_UDP
    jne .done
    cmp ebx,0xffffffff
    je .addr_ok
    mov eax,[net_mask]
    not eax
    or eax,[net_ip]
    cmp ebx,eax
    jne .done
    jmp .addr_ok
.no_ip_yet:
    ; Before DHCP binds our IP, accept UDP only (for DHCP OFFER/ACK!)
    cmp ecx,IP_PROTO_UDP
    jne .done

.addr_ok:
    ; Learn sender MAC into ARP cache (local subnet -> src_ip, else -> gateway)
    mov eax,[net_ip]
    test eax,eax
    jz .dispatch
    mov edi,[r13+12]                    ; src_ip
    xor eax,edi
    test eax,[net_mask]
    jnz .learn_gw
    lea rsi,[r12+6]                     ; eth src MAC
    call net_arp_update
    jmp .dispatch
.learn_gw:
    mov edi,[net_gw]
    test edi,edi
    jz .dispatch
    lea rsi,[r12+6]
    call net_arp_update

.dispatch:
    movzx ecx,byte [r13+9]
    mov edi,[r13+12]                    ; src_ip (NBO)
    lea rsi,[r13+r14]                   ; payload ptr
    mov edx,r15d
    sub edx,r14d                        ; payload len

    cmp ecx,IP_PROTO_ICMP
    je .do_icmp
    cmp ecx,IP_PROTO_UDP
    je .do_udp
    cmp ecx,IP_PROTO_TCP
    je .do_tcp
    jmp .done

.do_icmp:
    test r8d,r8d                        ; only reply to unicast pings to our IP
    jz .done
    call net_icmp_rx
    jmp .done

.do_udp:
    ; net_udp_rx(edi=src_ip, esi=dst_ip, rdx=udp_pkt, ecx=udp_len)
    mov ecx,edx
    mov rdx,rsi
    mov esi,ebx
    call net_udp_rx
    jmp .done

.do_tcp:
    test r8d,r8d                        ; TCP strictly unicast to our IP
    jz .done
    call net_tcp_rx

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
.ret:
    ret

; ----------------------------------------------------------------------------
; net_ipv4_send(edi=dst_ip_nbo, esi=proto, rdx=payload, ecx=len,
;               r8=override_dst_mac_or_0) -> eax = 1 ok / 0 fail
; ----------------------------------------------------------------------------
net_ipv4_send:
    cmp ecx,1480
    ja .fail
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,16                          ; [rsp+0..5] = resolved dst_mac

    mov r12d,edi                        ; dst_ip
    mov r13d,esi                        ; proto
    mov r14,rdx                         ; payload
    mov r15d,ecx                        ; payload_len

    ; Resolve destination Ethernet MAC
    test r8,r8
    jnz .use_ovr
    cmp r12d,0xffffffff
    jne .route
    lea r8,[k_eth_bcast]
.use_ovr:
    mov eax,[r8+0]
    mov [rsp+0],eax
    mov ax,[r8+4]
    mov [rsp+4],ax
    jmp .build_hdr

.route:
    mov edi,r12d                        ; next_hop = dst_ip
    mov eax,[net_ip]
    xor eax,r12d
    test eax,[net_mask]
    jz .resolve
    mov edi,[net_gw]                    ; off-subnet -> send via default gateway
    test edi,edi
    jz .fail_pop
.resolve:
    mov rsi,rsp
    call net_arp_resolve
    test eax,eax
    jz .fail_pop

.build_hdr:
    lea rbx,[net_ip_tx_buf]
    mov byte [rbx+0],0x45               ; IPv4, IHL=5 (20B)
    mov byte [rbx+1],0                  ; DSCP/ECN
    lea eax,[r15d+20]
    rol ax,8
    mov [rbx+2],ax                      ; Total Length (BE)
    mov ax,[net_ip_id]
    inc word [net_ip_id]
    rol ax,8
    mov [rbx+4],ax                      ; Identification (BE)
    mov word [rbx+6],0x0040             ; Flags=DF (0x4000 BE -> wire 40 00)
    mov byte [rbx+8],64                 ; TTL
    mov [rbx+9],r13b                    ; Protocol
    mov word [rbx+10],0                 ; Checksum = 0 before compute
    mov eax,[net_ip]
    mov [rbx+12],eax                    ; Src IP
    mov [rbx+16],r12d                   ; Dst IP

    mov rdi,rbx
    mov esi,20
    call net_cksum
    mov [rbx+10],ax

    ; Copy payload after 20B header
    lea rdi,[rbx+20]
    mov rsi,r14
    mov ecx,r15d
    rep movsb

    ; Send Ethernet II frame
    mov rdi,rsp                         ; dst_mac
    mov esi,ETH_TYPE_IPV4
    mov rdx,rbx
    lea ecx,[r15d+20]
    call net_eth_send
    jmp .out

.fail_pop:
    xor eax,eax
.out:
    add rsp,16
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.fail:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; net_icmp_rx(edi=src_ip_nbo, rsi=icmp_pkt, edx=len)
; Responds to ICMP Echo Request (type 8, code 0) with Echo Reply (type 0).
; ----------------------------------------------------------------------------
net_icmp_rx:
    cmp edx,8
    jb .ret
    cmp edx,1480
    ja .ret
    cmp byte [rsi+0],8                  ; Echo Request?
    jne .ret
    cmp byte [rsi+1],0                  ; Code 0?
    jne .ret

    push rbx
    push r12
    push r13
    mov r12d,edi                        ; src_ip
    mov r13d,edx                        ; len

    ; Verify incoming ICMP checksum
    mov rdi,rsi
    mov esi,edx
    call net_cksum
    test ax,ax
    jnz .done

    ; Copy packet to net_icmp_buf and turn into Echo Reply
    mov rsi,rdi                         ; restore icmp_pkt
    lea rbx,[net_icmp_buf]
    mov rdi,rbx
    mov ecx,r13d
    rep movsb

    mov byte [rbx+0],0                  ; Echo Reply
    mov byte [rbx+1],0
    mov word [rbx+2],0
    mov rdi,rbx
    mov esi,r13d
    call net_cksum
    mov [rbx+2],ax

    mov edi,r12d
    mov esi,IP_PROTO_ICMP
    mov rdx,rbx
    mov ecx,r13d
    xor r8d,r8d
    call net_ipv4_send

.done:
    pop r13
    pop r12
    pop rbx
.ret:
    ret
