; ============================================================================
; net/tcp.inc - Pure x86-64 NASM Bare-Metal TCPv4 Server (Port 8080)
;
; 8 concurrent connection slots, 24 KiB per-slot RX reassembly buffer,
; 16 KiB per-slot sliding-window TX retransmit buffer (no Delayed-ACK stalls!),
; MSS 1460 option on SYN-ACK, reliable retransmit on timeout, 30s idle eviction,
; clean FIN/ACK half-close & RST handling.
; ============================================================================

%include "net/tcp_layout.inc"

; ----------------------------------------------------------------------------
; net_tcp_init() - Clears all 8 TCB slots and binds per-slot RX & TX buffers
; ----------------------------------------------------------------------------
net_tcp_init:
    push rbx
    push rcx
    push r12
    push r13
    lea rdi,[net_tcp_conns]
    xor eax,eax
    mov ecx,(TCP_MAX_CONNS * TCP_TCB_SIZE) / 8
    rep stosq

    lea rbx,[net_tcp_conns]
    lea r12,[net_tcp_rx_bufs]
    lea r13,[net_tcp_tx_bufs]
    xor ecx,ecx
.lp:
    mov [rbx+TCB_RX_PTR],r12
    mov [rbx+TCB_TX_PTR],r13
    add rbx,TCP_TCB_SIZE
    add r12,TCP_RX_BUF_CAP
    add r13,TCP_TX_BUF_CAP
    inc ecx
    cmp ecx,TCP_MAX_CONNS
    jb .lp

    pop r13
    pop r12
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tcp_send_raw(edi=dst_ip_nbo, esi=dst_port_hbo, edx=seq_hbo, ecx=ack_hbo,
;              r8b=tcp_flags, r9d=wnd_hbo, [rsp+8]=payload_ptr, [rsp+16]=payload_len)
; Builds TCP header (+4B MSS=1460 option if SYN), computes pseudo-header cksum,
; sends via IPv4!
; ----------------------------------------------------------------------------
tcp_send_raw:
    push rbp
    mov rbp,rsp
    push rbx
    push r12
    push r13
    push r14
    push r15

    ; Stack args from caller: [rbp+16]=payload_ptr, [rbp+24]=payload_len
    mov r12d,edi                        ; dst_ip
    mov r13,[rbp+16]                    ; payload_ptr
    mov r14d,[rbp+24]                   ; payload_len
    cmp r14d,1460
    ja .fail

    lea rbx,[net_tcp_seg_buf]
    ; Src port = 8080 (BE)
    mov eax,TCP_LISTEN_PORT
    rol ax,8
    mov [rbx+0],ax
    ; Dst port (BE)
    mov eax,esi
    rol ax,8
    mov [rbx+2],ax
    ; Seq (BE)
    mov eax,edx
    bswap eax
    mov [rbx+4],eax
    ; Ack (BE)
    mov eax,ecx
    bswap eax
    mov [rbx+8],eax

    ; Header length = 24 if SYN set (MSS option), else 20
    mov r15d,20
    mov byte [rbx+12],0x50              ; doff = 5 (20B)
    test r8b,TCP_SYN
    jz .no_syn
    mov r15d,24
    mov byte [rbx+12],0x60              ; doff = 6 (24B)
    mov byte [rbx+20],2                 ; Option Kind = MSS
    mov byte [rbx+21],4                 ; Option Len = 4
    mov byte [rbx+22],0x05              ; MSS hi = 0x05
    mov byte [rbx+23],0xB4              ; MSS lo = 0xB4 (1460)
.no_syn:
    mov [rbx+13],r8b                    ; flags
    mov eax,r9d
    cmp eax,65535
    jbe .w_ok
    mov eax,65535
.w_ok:
    rol ax,8
    mov [rbx+14],ax                     ; window (BE)
    mov word [rbx+16],0                 ; checksum = 0 before compute
    mov word [rbx+18],0                 ; urgent ptr = 0

    ; Copy payload if any
    test r14d,r14d
    jz .cksum
    lea rdi,[rbx+r15]
    mov rsi,r13
    mov ecx,r14d
    rep movsb

.cksum:
    lea r8d,[r15d+r14d]                 ; total TCP segment bytes
    mov edi,[net_ip]
    mov esi,r12d
    mov dl,IP_PROTO_TCP
    mov rcx,rbx
    call net_pseudo_cksum
    mov [rbx+16],ax

    mov edi,r12d
    mov esi,IP_PROTO_TCP
    mov rdx,rbx
    lea ecx,[r15d+r14d]
    xor r8d,r8d
    call net_ipv4_send
    jmp .done

.fail:
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; ----------------------------------------------------------------------------
; tcp_tcb_wnd(rdi=tcb) -> eax = advertised RX window (bytes free in RX buf)
; ----------------------------------------------------------------------------
tcp_tcb_wnd:
    mov eax,TCP_RX_BUF_CAP
    sub eax,[rdi+TCB_RX_LEN]
    jns .ok
    xor eax,eax
.ok:
    ret

; ----------------------------------------------------------------------------
; tcp_send_ctrl(rdi=tcb, esi=flags, edx=seq_hbo)
; Sends header-only control segment (SYN-ACK, ACK, FIN-ACK, RST).
; ----------------------------------------------------------------------------
tcp_send_ctrl:
    push rbx
    mov rbx,rdi
    call tcp_tcb_wnd
    mov r9d,eax                         ; window
    mov r8d,esi                         ; flags
    mov edi,[rbx+TCB_RIP]
    movzx esi,word [rbx+TCB_RPORT]
    ; edx already has seq_hbo
    mov ecx,[rbx+TCB_RCV_NXT]
    push qword 0                        ; payload_len = 0
    push qword 0                        ; payload_ptr = NULL
    call tcp_send_raw
    add rsp,16
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tcp_find_conn(edi=rip_nbo, esi=rport_hbo) -> rax = tcb ptr or 0
; ----------------------------------------------------------------------------
tcp_find_conn:
    lea rax,[net_tcp_conns]
    mov ecx,TCP_MAX_CONNS
.lp:
    cmp byte [rax+TCB_STATE],TCP_CLOSED
    je .nxt
    cmp [rax+TCB_RIP],edi
    jne .nxt
    cmp [rax+TCB_RPORT],si
    je .hit
.nxt:
    add rax,TCP_TCB_SIZE
    dec ecx
    jnz .lp
    xor eax,eax
.hit:
    ret

; ----------------------------------------------------------------------------
; tcp_alloc_conn() -> rax = free TCB slot (smart 4-tier eviction), or 0
;   Tier 1: TCP_CLOSED slot
;   Tier 2: Oldest closing slot (CLOSE_WAIT / FIN_WAIT_1 / FIN_WAIT_2 / LAST_ACK)
;   Tier 3: Oldest empty idle ESTABLISHED slot (RX_LEN==0 && TX_UNACKED==0,
;           e.g. browser speculative preconnect) -> polite RST & reuse!
;   Tier 4: Oldest stale SYN_RCVD slot (>= 2s old)
; ----------------------------------------------------------------------------
tcp_alloc_conn:
    push rbx
    push r12
    push r13
    push r14

    ; Tier 1: any CLOSED slot
    lea rax,[net_tcp_conns]
    mov ecx,TCP_MAX_CONNS
.lp1:
    cmp byte [rax+TCB_STATE],TCP_CLOSED
    je .ret_ok
    add rax,TCP_TCB_SIZE
    dec ecx
    jnz .lp1

    call net_now_ms
    mov r12d,eax                        ; now_ms

    ; Tier 2: oldest closing slot (>= TCP_CLOSE_WAIT)
    lea rbx,[net_tcp_conns]
    mov ecx,TCP_MAX_CONNS
    xor r13,r13                         ; best ptr
    xor r14d,r14d                       ; best age
.lp2:
    cmp byte [rbx+TCB_STATE],TCP_CLOSE_WAIT
    jb .nxt2
    mov eax,r12d
    sub eax,[rbx+TCB_LAST_MS]
    test r13,r13
    jz .take2
    cmp eax,r14d
    jbe .nxt2
.take2:
    mov r13,rbx
    mov r14d,eax
.nxt2:
    add rbx,TCP_TCB_SIZE
    dec ecx
    jnz .lp2
    test r13,r13
    jz .tier3
    mov rdi,r13
    call tcp_close_slot
    mov rax,r13
    jmp .ret_ok

.tier3:
    ; Tier 3: oldest empty idle ESTABLISHED slot (browser speculative preconnects!)
    lea rbx,[net_tcp_conns]
    mov ecx,TCP_MAX_CONNS
    xor r13,r13
    xor r14d,r14d
.lp3:
    cmp byte [rbx+TCB_STATE],TCP_ESTABLISHED
    jne .nxt3
    cmp dword [rbx+TCB_RX_LEN],0
    jne .nxt3
    cmp dword [rbx+TCB_TX_UNACKED],0
    jne .nxt3
    mov eax,r12d
    sub eax,[rbx+TCB_LAST_MS]
    test r13,r13
    jz .take3
    cmp eax,r14d
    jbe .nxt3
.take3:
    mov r13,rbx
    mov r14d,eax
.nxt3:
    add rbx,TCP_TCB_SIZE
    dec ecx
    jnz .lp3
    test r13,r13
    jz .tier4
    mov rdi,r13
    mov esi,TCP_RST
    mov edx,[r13+TCB_SND_NXT]
    call tcp_send_ctrl
    mov rdi,r13
    call tcp_close_slot
    mov rax,r13
    jmp .ret_ok

.tier4:
    ; Tier 4: oldest stale SYN_RCVD (>= 2000ms)
    lea rbx,[net_tcp_conns]
    mov ecx,TCP_MAX_CONNS
    xor r13,r13
    xor r14d,r14d
.lp4:
    cmp byte [rbx+TCB_STATE],TCP_SYN_RCVD
    jne .nxt4
    mov eax,r12d
    sub eax,[rbx+TCB_LAST_MS]
    cmp eax,2000
    jb .nxt4
    test r13,r13
    jz .take4
    cmp eax,r14d
    jbe .nxt4
.take4:
    mov r13,rbx
    mov r14d,eax
.nxt4:
    add rbx,TCP_TCB_SIZE
    dec ecx
    jnz .lp4
    test r13,r13
    jz .none
    mov rdi,r13
    call tcp_close_slot
    mov rax,r13
    jmp .ret_ok

.none:
    xor eax,eax
.ret_ok:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tcp_close_slot(rdi=tcb)
; ----------------------------------------------------------------------------
tcp_close_slot:
    mov byte [rdi+TCB_STATE],TCP_CLOSED
    mov byte [rdi+TCB_FLAGS],0
    mov dword [rdi+TCB_RX_LEN],0
    mov dword [rdi+TCB_TX_UNACKED],0
    mov dword [rdi+TCB_RTX_CNT],0
    ret

; ----------------------------------------------------------------------------
; tcp_retransmit_head(rdi=tcb) - Retransmits up to TCP_MSS unacked bytes at snd_una
; ----------------------------------------------------------------------------
tcp_retransmit_head:
    push rbx
    mov rbx,rdi
    mov eax,[rbx+TCB_TX_UNACKED]
    test eax,eax
    jz .done
    cmp eax,TCP_MSS
    jbe .len_ok
    mov eax,TCP_MSS
.len_ok:
    push rax                            ; save chunk_len
    mov rdi,rbx
    call tcp_tcb_wnd
    mov r9d,eax
    pop rax
    mov edi,[rbx+TCB_RIP]
    movzx esi,word [rbx+TCB_RPORT]
    mov edx,[rbx+TCB_SND_UNA]
    mov ecx,[rbx+TCB_RCV_NXT]
    mov r8d,(TCP_ACK | TCP_PSH)
    push rax                            ; payload_len
    push qword [rbx+TCB_TX_PTR]         ; payload_ptr (starts at snd_una!)
    call tcp_send_raw
    add rsp,16
.done:
    pop rbx
    ret

; ----------------------------------------------------------------------------
; net_tcp_rx(edi=src_ip_nbo, rsi=tcp_pkt, edx=len)
; Handles SYN, ACK, PSH, FIN, RST for TCP port 8080.
; ----------------------------------------------------------------------------
net_tcp_rx:
    cmp edx,20
    jb .ret
%ifdef NET_TCP_CLIENT
    TCPC_HOOK                           ; net/tcp_client.inc: the client's peer
%endif
    ; Verify TCP pseudo-header checksum == 0
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    ; [rsp+0]  = src_ip (u32)
    ; [rsp+4]  = src_port (u32)
    ; [rsp+8]  = seq (u32)
    ; [rsp+12] = ack (u32)
    ; [rsp+16] = tcp_flags (u32)
    ; [rsp+20] = peer_wnd (u32)
    ; [rsp+24] = payload_len (u32)

    mov [rsp+0],edi
    mov r12,rsi                         ; tcp_pkt
    mov r13d,edx                        ; total tcp_len

    ; Only accept dst_port == 8080
    movzx eax,word [r12+2]
    rol ax,8
    cmp eax,TCP_LISTEN_PORT
    jne .done

    ; Validate data offset
    movzx r14d,byte [r12+12]
    shr r14d,4
    shl r14d,2                          ; hdr_len
    cmp r14d,20
    jb .done
    cmp r14d,r13d
    ja .done

    ; Verify TCP checksum
    mov edi,[rsp+0]                     ; src_ip
    mov esi,[net_ip]                    ; dst_ip
    mov dl,IP_PROTO_TCP
    mov rcx,r12
    mov r8d,r13d
    call net_pseudo_cksum
    test ax,ax
    jnz .done

    ; Unpack header fields to host byte order
    movzx eax,word [r12+0]
    rol ax,8
    mov [rsp+4],eax                     ; src_port
    mov eax,[r12+4]
    bswap eax
    mov [rsp+8],eax                     ; seq
    mov eax,[r12+8]
    bswap eax
    mov [rsp+12],eax                    ; ack
    movzx eax,byte [r12+13]
    mov [rsp+16],eax                    ; flags
    movzx eax,word [r12+14]
    rol ax,8
    mov [rsp+20],eax                    ; peer_wnd
    mov eax,r13d
    sub eax,r14d
    mov [rsp+24],eax                    ; payload_len
    lea r15,[r12+r14]                   ; payload_ptr

    ; Look up existing TCB
    mov edi,[rsp+0]
    mov esi,[rsp+4]
    call tcp_find_conn
    mov rbx,rax

    ; Handle incoming RST
    test dword [rsp+16],TCP_RST
    jz .not_rst
    test rbx,rbx
    jz .done
    mov rdi,rbx
    call tcp_close_slot
    jmp .done

.not_rst:
    ; Handle incoming SYN (without ACK)
    mov eax,[rsp+16]
    and eax,(TCP_SYN | TCP_ACK)
    cmp eax,TCP_SYN
    jne .not_syn

    ; If existing slot already in SYN_RCVD, re-send SYN-ACK (retransmitted SYN!)
    test rbx,rbx
    jz .new_syn
    cmp byte [rbx+TCB_STATE],TCP_SYN_RCVD
    jne .reset_reuse
    mov rdi,rbx
    mov esi,(TCP_SYN | TCP_ACK)
    mov edx,[rbx+TCB_SND_UNA]
    call tcp_send_ctrl
    jmp .done
.reset_reuse:
    ; Peer reused tuple for a brand-new connection
    mov rdi,rbx
    call tcp_close_slot
    jmp .init_syn
.new_syn:
    call tcp_alloc_conn
    test rax,rax
    jz .done
    mov rbx,rax
.init_syn:
    call net_now_ms
    mov r8d,eax                         ; now_ms
    rdtsc
    xor eax,r8d
    mov ecx,[rsp+4]
    shl ecx,16
    xor eax,ecx
    xor eax,0x51a7e001                  ; unique ISN

    mov byte [rbx+TCB_STATE],TCP_SYN_RCVD
    mov byte [rbx+TCB_FLAGS],0
    mov ecx,[rsp+4]
    mov [rbx+TCB_RPORT],cx
    mov ecx,[rsp+0]
    mov [rbx+TCB_RIP],ecx
    mov [rbx+TCB_SND_UNA],eax
    lea ecx,[eax+1]
    mov [rbx+TCB_SND_NXT],ecx
    mov ecx,[rsp+8]
    inc ecx
    mov [rbx+TCB_RCV_NXT],ecx
    mov ecx,[rsp+20]
    cmp ecx,1460
    jae .sw_ok
    mov ecx,1460
.sw_ok:
    mov [rbx+TCB_SND_WND],ecx
    mov dword [rbx+TCB_RX_LEN],0
    mov [rbx+TCB_LAST_MS],r8d
    mov [rbx+TCB_RTX_MS],r8d
    mov dword [rbx+TCB_TX_UNACKED],0
    mov dword [rbx+TCB_RTX_CNT],0

    ; Send SYN|ACK with MSS=1460
    mov rdi,rbx
    mov esi,(TCP_SYN | TCP_ACK)
    mov edx,[rbx+TCB_SND_UNA]
    call tcp_send_ctrl
    jmp .done

.not_syn:
    ; Non-SYN packet with no matching TCB -> send RST if ACK set so peer recovers fast
    test rbx,rbx
    jnz .have_tcb
    test dword [rsp+16],TCP_ACK
    jz .done
    mov edi,[rsp+0]
    mov esi,[rsp+4]
    mov edx,[rsp+12]                    ; seq = incoming ack
    xor ecx,ecx                         ; ack = 0
    mov r8d,TCP_RST
    xor r9d,r9d
    push qword 0
    push qword 0
    call tcp_send_raw
    add rsp,16
    jmp .done

.have_tcb:
    call net_now_ms
    mov [rbx+TCB_LAST_MS],eax
    mov ecx,[rsp+20]
    mov [rbx+TCB_SND_WND],ecx

    ; Must have ACK flag for established/handshake states
    test dword [rsp+16],TCP_ACK
    jz .done

    ; --- 1. Handle SYN_RCVD -> ESTABLISHED ---
    cmp byte [rbx+TCB_STATE],TCP_SYN_RCVD
    jne .chk_ack_data
    mov eax,[rsp+12]
    cmp eax,[rbx+TCB_SND_NXT]
    jne .done
    mov [rbx+TCB_SND_UNA],eax
    mov byte [rbx+TCB_STATE],TCP_ESTABLISHED
    jmp .chk_rx_data

.chk_ack_data:
    ; --- 2. Advance snd_una & slide TX retransmit window ---
    mov eax,[rsp+12]                    ; incoming ack
    sub eax,[rbx+TCB_SND_UNA]           ; acked_bytes (signed 32-bit delta)
    jle .chk_fin_ack

    mov ecx,[rbx+TCB_TX_UNACKED]
    test ecx,ecx
    jz .chk_fin_ack
    ; Clamp acked data bytes to tx_unacked (FIN may add +1 past data)
    mov edx,eax
    cmp edx,ecx
    jbe .slide
    mov edx,ecx
.slide:
    ; Shift tx_buf[edx .. tx_unacked) down to tx_buf[0]
    mov r8d,ecx
    sub r8d,edx                         ; rem = tx_unacked - edx
    test r8d,r8d
    jz .slide_empty
    mov rdi,[rbx+TCB_TX_PTR]
    lea rsi,[rdi+rdx]
    mov ecx,r8d
    rep movsb
.slide_empty:
    mov [rbx+TCB_TX_UNACKED],r8d
    add [rbx+TCB_SND_UNA],edx
    mov eax,[rbx+TCB_LAST_MS]
    mov [rbx+TCB_RTX_MS],eax
    mov dword [rbx+TCB_RTX_CNT],0

.chk_fin_ack:
    ; Check if peer ACKed our FIN (in FIN_WAIT_1 or LAST_ACK)
    movzx eax,byte [rbx+TCB_STATE]
    cmp eax,TCP_FIN_WAIT_1
    je .fw1
    cmp eax,TCP_LAST_ACK
    jne .chk_rx_data
    mov eax,[rsp+12]
    cmp eax,[rbx+TCB_SND_NXT]
    jne .done
    mov rdi,rbx
    call tcp_close_slot
    jmp .done
.fw1:
    mov eax,[rsp+12]
    cmp eax,[rbx+TCB_SND_NXT]
    jne .chk_rx_data
    mov [rbx+TCB_SND_UNA],eax
    mov byte [rbx+TCB_STATE],TCP_FIN_WAIT_2

.chk_rx_data:
    ; --- 3. Process incoming payload bytes (in-order reassembly) ---
    mov ecx,[rsp+24]                    ; payload_len
    test ecx,ecx
    jz .chk_peer_fin

    mov eax,[rsp+8]                     ; incoming seq
    sub eax,[rbx+TCB_RCV_NXT]           ; delta = seq - rcv_nxt
    jz .in_order
    jg .send_dup_ack                    ; future out-of-order segment -> dup ACK
    ; Overlapping retransmit (seq < rcv_nxt): skip already-received prefix
    neg eax                             ; overlap bytes
    cmp eax,ecx
    jae .send_dup_ack                   ; completely duplicate segment -> dup ACK
    add r15,rax
    sub ecx,eax

.in_order:
    ; Copy min(ecx, TCP_RX_BUF_CAP - rx_len) bytes into per-slot RX buffer
    mov edx,[rbx+TCB_RX_LEN]
    mov eax,TCP_RX_BUF_CAP
    sub eax,edx
    jbe .send_dup_ack
    cmp ecx,eax
    cmova ecx,eax
    mov rdi,[rbx+TCB_RX_PTR]
    add rdi,rdx
    mov rsi,r15
    mov r8d,ecx
    rep movsb
    add [rbx+TCB_RX_LEN],r8d
    add [rbx+TCB_RCV_NXT],r8d

    ; If peer did NOT also set FIN on this same segment, ACK right away
    test dword [rsp+16],TCP_FIN
    jnz .chk_peer_fin
    mov rdi,rbx
    mov esi,TCP_ACK
    mov edx,[rbx+TCB_SND_NXT]
    call tcp_send_ctrl
    jmp .done

.send_dup_ack:
    mov rdi,rbx
    mov esi,TCP_ACK
    mov edx,[rbx+TCB_SND_NXT]
    call tcp_send_ctrl
    jmp .done

.chk_peer_fin:
    test dword [rsp+16],TCP_FIN
    jz .done
    ; Only accept FIN whose sequence equals rcv_nxt (after payload advance)
    mov eax,[rsp+8]
    add eax,[rsp+24]
    cmp eax,[rbx+TCB_RCV_NXT]
    jne .send_dup_ack
    inc dword [rbx+TCB_RCV_NXT]
    mov rdi,rbx
    mov esi,TCP_ACK
    mov edx,[rbx+TCB_SND_NXT]
    call tcp_send_ctrl

    movzx eax,byte [rbx+TCB_STATE]
    cmp eax,TCP_FIN_WAIT_2
    je .close_now
    cmp eax,TCP_FIN_WAIT_1
    je .close_now
    cmp eax,TCP_ESTABLISHED
    jne .done
    mov byte [rbx+TCB_STATE],TCP_CLOSE_WAIT
    jmp .done
.close_now:
    mov rdi,rbx
    call tcp_close_slot

.done:
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
.ret:
    ret

; ----------------------------------------------------------------------------
; tcp_send(rdi=tcb, rsi=data_ptr, edx=len) -> eax = 1 ok / 0 conn closed/timeout
; Reliable sliding-window TCP TX (<= 1400B/segment, up to 16 KiB in flight).
; Does NOT stall on peer Delayed-ACK; automatically retransmits on loss!
; ----------------------------------------------------------------------------
tcp_send:
    test edx,edx
    jz .ret_ok
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov rbx,rdi                         ; tcb
    mov r12,rsi                         ; cur data ptr
    mov r13d,edx                        ; rem bytes

.lp:
    test r13d,r13d
    jz .drain_ack
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .fail

    ; Compute available sliding-window room: min(TCP_TX_BUF_CAP - unacked, snd_wnd - unacked)
    mov r14d,[rbx+TCB_TX_UNACKED]
    mov eax,TCP_TX_BUF_CAP
    sub eax,r14d
    mov ecx,[rbx+TCB_SND_WND]
    cmp ecx,r14d
    jbe .wait_room
    sub ecx,r14d
    cmp eax,ecx
    cmova eax,ecx
    test eax,eax
    jz .wait_room

    ; chunk = min(rem, room, TCP_MSS)
    mov r15d,r13d
    cmp r15d,eax
    cmova r15d,eax
    cmp r15d,TCP_MSS
    jbe .ch_ok
    mov r15d,TCP_MSS
.ch_ok:
    ; Append chunk to linear unacked buffer at tx_buf[tx_unacked]
    mov rdi,[rbx+TCB_TX_PTR]
    add rdi,r14
    mov rsi,r12
    mov ecx,r15d
    rep movsb

    ; If unacked was 0, start retransmit timer
    test r14d,r14d
    jnz .send_seg
    call net_now_ms
    mov [rbx+TCB_RTX_MS],eax
    mov dword [rbx+TCB_RTX_CNT],0

.send_seg:
    mov rdi,rbx
    call tcp_tcb_wnd
    mov r9d,eax
    mov edi,[rbx+TCB_RIP]
    movzx esi,word [rbx+TCB_RPORT]
    mov edx,[rbx+TCB_SND_NXT]
    mov ecx,[rbx+TCB_RCV_NXT]
    mov r8d,(TCP_ACK | TCP_PSH)
    push r15                            ; payload_len
    push r12                            ; payload_ptr
    call tcp_send_raw
    add rsp,16

    add [rbx+TCB_SND_NXT],r15d
    add [rbx+TCB_TX_UNACKED],r15d
    add r12,r15
    sub r13d,r15d

    ; Non-blocking poll to harvest ACKs promptly without blocking on Delayed-ACK
    call net_poll_rx_only
    jmp .lp

.wait_room:
    ; Window or TX buffer full -> poll for ACKs and retransmit if timed out!
    call net_poll_rx_only
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .fail
    call net_now_ms
    mov ecx,eax
    sub ecx,[rbx+TCB_RTX_MS]
    cmp ecx,250
    jb .pause_w
    mov [rbx+TCB_RTX_MS],eax
    inc dword [rbx+TCB_RTX_CNT]
    cmp dword [rbx+TCB_RTX_CNT],14
    ja .abort
    mov rdi,rbx
    call tcp_retransmit_head
.pause_w:
    mov ecx,200
.pw_lp:
    pause
    dec ecx
    jnz .pw_lp
    jmp .lp

.drain_ack:
    call net_poll_rx_only
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
.ret_ok:
    mov eax,1
    ret

.abort:
    mov rdi,rbx
    call tcp_close_slot
.fail:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; tcp_flush_and_close(rdi=tcb)
; Waits until all in-flight bytes are ACKed (with retransmit), then sends FIN!
; ----------------------------------------------------------------------------
tcp_flush_and_close:
    push rbx
    push r12
    mov rbx,rdi

    ; Wait for tx_unacked == 0
.wait_ack:
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .done
    cmp dword [rbx+TCB_TX_UNACKED],0
    je .send_fin
    call net_poll_rx_only
    call net_now_ms
    mov ecx,eax
    sub ecx,[rbx+TCB_RTX_MS]
    cmp ecx,250
    jb .spin_a
    mov [rbx+TCB_RTX_MS],eax
    inc dword [rbx+TCB_RTX_CNT]
    cmp dword [rbx+TCB_RTX_CNT],6
    ja .force_close
    mov rdi,rbx
    call tcp_retransmit_head
.spin_a:
    mov ecx,200
.sa_lp:
    pause
    dec ecx
    jnz .sa_lp
    jmp .wait_ack

.send_fin:
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .done
    mov rdi,rbx
    mov esi,(TCP_FIN | TCP_ACK)
    mov edx,[rbx+TCB_SND_NXT]
    call tcp_send_ctrl
    inc dword [rbx+TCB_SND_NXT]
    or byte [rbx+TCB_FLAGS],TCB_F_FIN_SENT
    call net_now_ms
    mov [rbx+TCB_FIN_MS],eax
    mov [rbx+TCB_LAST_MS],eax
    cmp byte [rbx+TCB_STATE],TCP_CLOSE_WAIT
    je .to_last
    mov byte [rbx+TCB_STATE],TCP_FIN_WAIT_1
    jmp .brief_poll
.to_last:
    mov byte [rbx+TCB_STATE],TCP_LAST_ACK

.brief_poll:
    ; Give peer ~20 ms to complete clean FIN-ACK handshake right away
    call net_now_ms
    mov r12,rax
.fin_lp:
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .done
    call net_poll_rx_only
    call net_now_ms
    sub rax,r12
    cmp rax,20
    jb .fin_lp
    jmp .done

.force_close:
    mov rdi,rbx
    call tcp_close_slot
.done:
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; net_tcp_tick() - Periodic retransmit & stale connection eviction (30s idle)
; ----------------------------------------------------------------------------
net_tcp_tick:
    push rbx
    push r12
    push r13
    call net_now_ms
    mov r12d,eax                        ; now_ms
    lea rbx,[net_tcp_conns]
    xor r13d,r13d
.lp:
    movzx eax,byte [rbx+TCB_STATE]
    cmp eax,TCP_CLOSED
    je .nxt

    ; Retransmit unacked TX data if stuck >250ms
    cmp dword [rbx+TCB_TX_UNACKED],0
    je .chk_to
    mov ecx,r12d
    sub ecx,[rbx+TCB_RTX_MS]
    cmp ecx,250
    jb .chk_to
    mov [rbx+TCB_RTX_MS],r12d
    inc dword [rbx+TCB_RTX_CNT]
    cmp dword [rbx+TCB_RTX_CNT],14
    ja .evict
    mov rdi,rbx
    call tcp_retransmit_head

.chk_to:
    mov ecx,r12d
    sub ecx,[rbx+TCB_LAST_MS]
    movzx eax,byte [rbx+TCB_STATE]
    cmp eax,TCP_SYN_RCVD
    jne .chk_closing
    cmp ecx,5000                        ; 5s handshake timeout
    jae .evict
    jmp .nxt
.chk_closing:
    cmp eax,TCP_FIN_WAIT_1
    jb .chk_idle
    cmp ecx,3000                        ; 3s closing timeout
    jae .evict
    jmp .nxt
.chk_idle:
    ; Evict empty idle ESTABLISHED sockets (browser speculative preconnects) after 10s
    cmp dword [rbx+TCB_RX_LEN],0
    jne .chk_idle30
    cmp dword [rbx+TCB_TX_UNACKED],0
    jne .chk_idle30
    cmp ecx,10000                       ; 10s empty preconnect eviction
    jb .nxt
    jmp .rst_evict
.chk_idle30:
    cmp ecx,30000                       ; 30s active idle slot eviction
    jb .nxt
.rst_evict:
    ; Polite RST before freeing stale slot
    mov rdi,rbx
    mov esi,TCP_RST
    mov edx,[rbx+TCB_SND_NXT]
    call tcp_send_ctrl
.evict:
    mov rdi,rbx
    call tcp_close_slot
.nxt:
    add rbx,TCP_TCB_SIZE
    inc r13d
    cmp r13d,TCP_MAX_CONNS
    jb .lp

    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; net_tcp_dispatch_http() - Finds ESTABLISHED/CLOSE_WAIT slots with RX data
; and hands them to http_try_handle(rdi=tcb). Never called while net_in_infer!=0!
; ----------------------------------------------------------------------------
net_tcp_dispatch_http:
    push rbx
    push r12
    lea rbx,[net_tcp_conns]
    xor r12d,r12d
.lp:
    movzx eax,byte [rbx+TCB_STATE]
    cmp eax,TCP_ESTABLISHED
    je .chk_rx
    cmp eax,TCP_CLOSE_WAIT
    jne .nxt
.chk_rx:
    test byte [rbx+TCB_FLAGS],TCB_F_HTTP_DONE
    jnz .nxt
    cmp dword [rbx+TCB_RX_LEN],0
    je .nxt
    mov rdi,rbx
    call http_try_handle
    ; If this slot was handled & closed, break so caller gets a turn
    test eax,eax
    jnz .done
.nxt:
    add rbx,TCP_TCB_SIZE
    inc r12d
    cmp r12d,TCP_MAX_CONNS
    jb .lp
.done:
    pop r12
    pop rbx
    ret
