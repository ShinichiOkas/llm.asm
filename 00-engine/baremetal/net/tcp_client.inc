; ============================================================================
; net/tcp_client.inc - One active-open TCP connection on the upstream stack.
;
; For bulk downloads into memory. The window stays TCPC_WND (default 65535,
; no scaling: 45 full segments, under the 63 usable RX descriptors of iPXE's
; AQC113 ring). In-order payload goes to the consumer callback; a segment
; ahead of the next expected byte goes to the place callback at its stream
; offset (the consumer writes it straight to its final position), its range
; is remembered, and a duplicate ACK goes out at once. When the gap fills,
; the remembered ranges are skipped over (skip callback) and one cumulative
; ACK covers them. Stream offsets are 64-bit, so the 32-bit sequence space
; may wrap any number of times.
;
; net_tcp_rx hands this code every segment from the connected peer (IP and
; port) when NET_TCP_CLIENT is defined; the upstream server never sees them.
;
; tcpc_connect(edi = peer ip NBO, esi = peer port, rdx = consumer)
;     -> eax = 1 established / 0 failed. consumer(rdi = data, esi = len)
;        -> eax = 1 keep going / 0 abort (the connection is reset).
;     [tcpc_place](rdi = stream offset, rsi = data, edx = len) -> eax = 1
;        stored / 0 not stored (dropped; the sender retransmits it).
;     [tcpc_skip](rdi = bytes): that many bytes, placed earlier, are now in
;        order. Set both before connecting.
; tcpc_send(rdi = data, esi = len <= 1460) -> eax = 1 acknowledged / 0 failed
; tcpc_pump() -> drains RX once, sends a due ACK; eax = [tcpc_state]
; tcpc_close() -> FIN (or RST if the peer has not finished), state closed.
; ============================================================================

%define TCPC_CLOSED      0
%define TCPC_SYN_SENT    1
%define TCPC_EST         2
%define TCPC_PEER_FIN    3
%define TCPC_RESET       4
%define TCPC_ABORTED     5
%ifndef TCPC_WND
%define TCPC_WND         65535
%endif
%define TCPC_RANGES      64             ; remembered out-of-order ranges
%define TCPC_AHEAD_MAX   (1 << 20)      ; furthest accepted offset past rcv_nxt
%define TCPC_ACK_EVERY   (8 * 1460)     ; ACK from the RX path after this many bytes
%define TCPC_SYN_TRIES   6

; net_tcp_rx hook: rsi = segment, edi = source IP (NBO), edx = length >= 20.
; Jumps to tcpc_rx for the connected peer, otherwise falls through.
%macro TCPC_HOOK 0
    cmp byte [tcpc_state],TCPC_CLOSED
    je %%no
    cmp edi,[tcpc_rip]
    jne %%no
    movzx eax,word [rsi]
    rol ax,8
    cmp ax,[tcpc_rport]
    je tcpc_rx
%%no:
%endmacro

tcpc_connect:
    push rbx
    push r12
    mov [tcpc_rip],edi
    mov [tcpc_rport],si
    mov [tcpc_consumer],rdx
    rdtsc
    mov ecx,eax
    and ecx,0x3fff
    movzx edx,word [tcpc_lport]
    test edx,edx
    jnz .next_port
    lea edx,[ecx+49152]
    jmp .port
.next_port:
    inc edx
    cmp edx,65535
    jbe .port
    mov edx,49152
.port:
    mov [tcpc_lport],dx
    mov eax,eax
    imul eax,eax,0x9e3779b1
    mov [tcpc_snd_nxt],eax              ; ISS
    mov qword [tcpc_delivered],0
    mov dword [tcpc_nranges],0
    mov dword [tcpc_unacked],0
    mov byte [tcpc_ack_due],0
    mov byte [tcpc_state],TCPC_SYN_SENT
    xor ebx,ebx                         ; tries
.syn:
    mov edi,TCP_SYN
    xor esi,esi
    xor edx,edx
    call tcpc_send_seg
    call net_now_ms
    mov r12,rax
    mov ecx,ebx
    mov eax,1000
    shl eax,cl                          ; 1, 2, 4 ... s
    add r12,rax
.wait:
    call net_poll_rx_only
    cmp byte [tcpc_state],TCPC_EST
    je .est
    cmp byte [tcpc_state],TCPC_SYN_SENT
    jne .fail
    call net_now_ms
    cmp rax,r12
    jb .wait
    inc ebx
    cmp ebx,TCPC_SYN_TRIES
    jb .syn
.fail:
    mov byte [tcpc_state],TCPC_CLOSED
    xor eax,eax
    pop r12
    pop rbx
    ret
.est:
    inc dword [tcpc_snd_nxt]            ; the SYN took one sequence number
    call tcpc_send_ack
    mov eax,1
    pop r12
    pop rbx
    ret

; tcpc_send: one data segment, retransmitted until it is acknowledged.
tcpc_send:
    push rbx
    push r12
    push r13
    push r14
    mov r13,rdi
    mov r14d,esi
    xor ebx,ebx
.again:
    mov edi,TCP_ACK | TCP_PSH
    mov rsi,r13
    mov edx,r14d
    call tcpc_send_seg
    call net_now_ms
    lea r12,[rax+500]
.wait:
    call net_poll_rx_only
    mov eax,[tcpc_snd_una]
    sub eax,[tcpc_snd_nxt]
    sub eax,r14d
    jns .acked                          ; snd_una >= snd_nxt + len
    cmp byte [tcpc_state],TCPC_EST
    jb .fail
    cmp byte [tcpc_state],TCPC_PEER_FIN
    ja .fail
    call net_now_ms
    cmp rax,r12
    jb .wait
    inc ebx
    cmp ebx,8
    jb .again
.fail:
    xor eax,eax
    jmp .ret
.acked:
    add [tcpc_snd_nxt],r14d
    mov eax,1
.ret:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

tcpc_pump:
    call net_poll_rx_only
    cmp byte [tcpc_ack_due],0
    je .ret
    call tcpc_send_ack
.ret:
    movzx eax,byte [tcpc_state]
    ret

tcpc_close:
    cmp byte [tcpc_state],TCPC_EST
    jb .closed
    cmp byte [tcpc_state],TCPC_PEER_FIN
    ja .closed
    mov edi,TCP_FIN | TCP_ACK
    je .send
    mov edi,TCP_RST | TCP_ACK
.send:
    xor esi,esi
    xor edx,edx
    call tcpc_send_seg
.closed:
    mov byte [tcpc_state],TCPC_CLOSED
    ret

tcpc_send_ack:
    mov byte [tcpc_ack_due],0
    mov dword [tcpc_unacked],0
    mov edi,TCP_ACK
    xor esi,esi
    xor edx,edx
    ; fall through

; tcpc_send_seg(edi = flags, rsi = payload, edx = len): seq = snd_nxt,
; ack = rcv_nxt (when ACK is set), window 65535, MSS option on SYN.
tcpc_send_seg:
    push rbx
    push r12
    push r13
    push r14
    lea rbx,[tcpc_seg_buf]
    mov r12d,edx
    mov r13d,20
    mov ax,[tcpc_lport]
    rol ax,8
    mov [rbx],ax
    mov ax,[tcpc_rport]
    rol ax,8
    mov [rbx+2],ax
    mov eax,[tcpc_snd_nxt]
    bswap eax
    mov [rbx+4],eax
    xor eax,eax
    test edi,TCP_ACK
    jz .ack
    mov eax,[tcpc_rcv_nxt]
    bswap eax
.ack:
    mov [rbx+8],eax
    mov byte [rbx+12],0x50
    test edi,TCP_SYN
    jz .opts
    mov r13d,24
    mov byte [rbx+12],0x60
    mov dword [rbx+20],0xb4050402       ; kind 2 len 4 MSS 1460
.opts:
    mov [rbx+13],dil
    mov word [rbx+14],((TCPC_WND & 0xff) << 8) | (TCPC_WND >> 8)
    mov dword [rbx+16],0                ; checksum, urgent pointer
    test r12d,r12d
    jz .sum
    lea rdi,[rbx+r13]
    mov ecx,r12d
    rep movsb
.sum:
    lea r8d,[r13d+r12d]
    mov r14d,r8d
    mov edi,[net_ip]
    mov esi,[tcpc_rip]
    mov dl,IP_PROTO_TCP
    mov rcx,rbx
    call net_pseudo_cksum
    mov [rbx+16],ax
    mov edi,[tcpc_rip]
    mov esi,IP_PROTO_TCP
    mov rdx,rbx
    mov ecx,r14d
    xor r8d,r8d
    call net_ipv4_send
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; tcpc_rx(edi = source IP NBO, rsi = segment, edx = length): from TCPC_HOOK,
; with the caller's registers. Returns to net_tcp_rx's caller.
tcpc_rx:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rsi
    mov r13d,edx
    movzx eax,word [r12+2]
    rol ax,8
    cmp ax,[tcpc_lport]
    jne .done
    movzx r14d,byte [r12+12]
    shr r14d,4
    shl r14d,2                          ; header length
    cmp r14d,20
    jb .done
    cmp r14d,r13d
    ja .done
    mov esi,[net_ip]
    mov dl,IP_PROTO_TCP
    mov rcx,r12
    mov r8d,r13d
    call net_pseudo_cksum               ; edi = source IP still
    test ax,ax
    jnz .done
    movzx ebx,byte [r12+13]             ; flags
    mov r15d,[r12+4]
    bswap r15d                          ; seq
    test ebx,TCP_RST
    jnz .reset
    cmp byte [tcpc_state],TCPC_SYN_SENT
    jne .est
    mov eax,ebx
    and eax,TCP_SYN | TCP_ACK
    cmp eax,TCP_SYN | TCP_ACK
    jne .done
    mov eax,[r12+8]
    bswap eax
    mov ecx,[tcpc_snd_nxt]
    inc ecx
    cmp eax,ecx
    jne .done
    mov [tcpc_snd_una],eax
    inc r15d
    mov [tcpc_rcv_nxt],r15d
    mov byte [tcpc_state],TCPC_EST
    jmp .done
.est:
    test ebx,TCP_ACK
    jz .data
    mov eax,[r12+8]
    bswap eax
    mov ecx,eax
    sub ecx,[tcpc_snd_una]
    test ecx,ecx
    jle .data                           ; not newer than snd_una
    mov [tcpc_snd_una],eax
.data:
    mov ecx,r13d
    sub ecx,r14d                        ; payload length
    jz .fin
    cmp byte [tcpc_state],TCPC_EST
    jne .done
    lea rdi,[r12+r14]                   ; payload
    mov eax,r15d
    sub eax,[tcpc_rcv_nxt]              ; distance from rcv_nxt (signed)
    jz .in_order
    js .old
    cmp eax,TCPC_AHEAD_MAX
    jae .out_of_order
    push rcx
    mov rsi,rdi
    mov edx,ecx
    mov rdi,[tcpc_delivered]
    add rdi,rax                         ; stream offset
    push rdi
    call [tcpc_place]
    pop rdi
    pop rcx
    test eax,eax
    jz .out_of_order
    mov eax,[tcpc_nranges]
    cmp eax,TCPC_RANGES
    jae .out_of_order                   ; stored, not tracked: resent later
    shl eax,4
    lea rdx,[tcpc_ranges]
    mov [rdx+rax],rdi
    add rdi,rcx
    mov [rdx+rax+8],rdi
    inc dword [tcpc_nranges]
    jmp .out_of_order
.old:
    neg eax                             ; bytes already delivered
    cmp eax,ecx
    jae .out_of_order                   ; pure duplicate
    add rdi,rax
    sub ecx,eax
    add r15d,eax                        ; now seq == rcv_nxt
.in_order:
    push rcx
    mov esi,ecx
    call [tcpc_consumer]
    pop rcx
    test eax,eax
    jz .abort
    add [tcpc_rcv_nxt],ecx
    add r15d,ecx
    add [tcpc_delivered],rcx
    add [tcpc_unacked],ecx
    mov byte [tcpc_ack_due],1
    test ebx,TCP_FIN
    jnz .fin
    call tcpc_merge
    cmp dword [tcpc_unacked],TCPC_ACK_EVERY
    jb .done
    call tcpc_send_ack
    jmp .done
.fin:
    test ebx,TCP_FIN
    jz .done
    cmp r15d,[tcpc_rcv_nxt]
    jne .done
    inc dword [tcpc_rcv_nxt]
    mov byte [tcpc_state],TCPC_PEER_FIN
    mov byte [tcpc_ack_due],1
    jmp .done
.out_of_order:
    inc qword [tcpc_ooo]
    call tcpc_send_ack                  ; duplicate ACK, now
    jmp .done
.abort:
    mov edi,TCP_RST | TCP_ACK
    xor esi,esi
    xor edx,edx
    call tcpc_send_seg
    mov byte [tcpc_state],TCPC_ABORTED
    jmp .done
.reset:
    mov byte [tcpc_state],TCPC_RESET
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; tcpc_merge: advance rcv_nxt over remembered ranges that now touch it.
tcpc_merge:
    push rbx
    push r12
.again:
    xor r12d,r12d                       ; advanced this pass
    xor ebx,ebx
.scan:
    cmp ebx,[tcpc_nranges]
    jae .pass_done
    mov eax,ebx
    shl eax,4
    lea rdx,[tcpc_ranges]
    add rdx,rax
    mov rax,[tcpc_delivered]
    cmp [rdx+8],rax
    jbe .drop                           ; wholly delivered
    cmp [rdx],rax
    ja .keep                            ; still beyond a gap
    mov rdi,[rdx+8]
    sub rdi,rax                         ; newly in order
    add [tcpc_delivered],rdi
    add [tcpc_rcv_nxt],edi
    add [tcpc_unacked],edi
    mov r12d,1
    push rdx
    call [tcpc_skip]
    pop rdx
.drop:
    dec dword [tcpc_nranges]            ; move the last range into this slot
    mov eax,[tcpc_nranges]
    shl eax,4
    lea rcx,[tcpc_ranges]
    mov rdi,[rcx+rax]
    mov [rdx],rdi
    mov rdi,[rcx+rax+8]
    mov [rdx+8],rdi
    jmp .scan
.keep:
    inc ebx
    jmp .scan
.pass_done:
    test r12d,r12d
    jnz .again
    pop r12
    pop rbx
    ret
