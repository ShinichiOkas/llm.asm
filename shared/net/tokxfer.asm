; ============================================================================
; tokxfer.asm - fetch / store a small blob (a token log) over UDP, stop-and-wait
;
; The guest is always the client; the host runs tools/tokhost.py, which keeps
; one file per 32-bit key. Chunks are 1024 bytes, each request is retried, so
; a lossy link only slows the transfer down.
;
; Wire format, little-endian, in the UDP payload (24-byte header + data):
;   0  "TKXF"        magic
;   4  u8 type       1 GET  2 PUT  3 DATA  4 NONE  5 ACK
;   5  u24 id        names one transfer: new for every tok_fetch / tok_store call and
;                    echoed in every reply, so a late reply to an earlier transfer
;                    (same key and offset) is not taken for an answer to this one, and
;                    the host keeps the uploads of two clients apart
;   8  u32 key       names the blob (e.g. a model hash)
;  12  u32 offset    first byte of this chunk
;  16  u32 total     whole blob size (PUT: what the client will send; DATA: what the host has)
;  20  u32 len       payload bytes (GET: bytes wanted)
;  GET(key, off)         -> DATA(key, off, total, bytes) or NONE
;  PUT(key, off, total, bytes) -> ACK(key, off)     (off 0 creates; a PUT is stored
;                                                    only under its own id and replaces
;                                                    the blob when its last chunk is in)
;
; API (System V, callee-saved rbx rbp r12-r15 preserved); needs netstack.asm
;   void tokxfer_init(uint32 host_ip /*edi*/, uint32 host_port /*esi*/)
;                 binds the client port 5556. host_ip -1 = Ethernet broadcast
;                 (any host answering on host_port serves the blob)
;   Replies are taken only from host_ip:host_port (any address in broadcast
;   mode). That keeps out stray and careless senders, not one that forges the
;   source: there is no authentication and nothing is encrypted.
;   int  tok_fetch(void *dst /*rdi*/, uint32 cap /*esi*/, uint32 key /*edx*/)
;                 eax = bytes loaded; 0 = host has no such blob; -1 = no host
;                 answered, blob larger than cap, or the host went inconsistent
;   int  tok_store(void *src /*rdi*/, uint32 len /*esi*/, uint32 key /*edx*/)
;                 eax = 0 stored, -1 = not acknowledged
;   A request is tried 250 ms apart: 8 times until a host has answered once
;   (the NIC can drop frames for ~2 s after link-up), 3 times afterwards. So
;   "no server" costs about 2 s the first time. With a unicast host whose ARP
;   goes unanswered it costs the ARP wait (about 2 s) and gives up at once.
; ============================================================================

global tokxfer_init
global tok_fetch
global tok_store
extern net_udp_bind
extern net_udp_send
extern net_udp_recv
extern net_deadline
extern net_expired
extern net_rx_src_ip
extern net_rx_src_port

%define CLIENT_PORT 5556
%define CHUNK       1024
%define HDR         24

%define T_GET   1
%define T_PUT   2
%define T_DATA  3
%define T_NONE  4
%define T_ACK   5

section .text

tokxfer_init:
    mov     [rel g_host], edi
    mov     eax, CLIENT_PORT
    shl     eax, 16
    and     esi, 0xFFFF
    or      eax, esi
    mov     [rel g_ports], eax
    mov     edi, CLIENT_PORT
    jmp     net_udp_bind

; ---------------------------------------------------------------------------
; rpc: send g_txp (ecx bytes), wait for a reply of type edi or esi that echoes
; g_key and g_off -> eax = type, -1 after 3 tries. Reply is left in g_rxp.
; ---------------------------------------------------------------------------
rpc:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi
    mov     r13d, esi
    mov     r14d, ecx
    mov     r15d, 8                     ; until a host has answered once, be patient:
    cmp     byte [rel g_alive], 0       ; the NIC may drop frames for ~2 s after link-up
    je      .send
    mov     r15d, 3
.send:
    mov     edi, [rel g_host]
    mov     esi, [rel g_ports]
    lea     rdx, [rel g_txp]
    mov     ecx, r14d
    call    net_udp_send
    test    eax, eax
    jnz     .nosend                     ; no ARP answer / cannot transmit: do not wait again
    mov     edi, 250
    call    net_deadline
    mov     rbx, rax
.w:
    lea     rdi, [rel g_rxp]
    mov     esi, 1500
    call    net_udp_recv
    cmp     eax, -1
    je      .t
    cmp     eax, HDR
    jb      .t
    mov     [rel g_rxlen], eax
    cmp     dword [rel g_rxp], 'TKXF'
    jne     .t
    mov     eax, [rel net_rx_src_port]  ; only the host we asked may answer
    cmp     ax, [rel g_ports]
    jne     .t
    cmp     dword [rel g_host], -1      ; broadcast mode: any address
    je      .from_ok
    mov     eax, [rel net_rx_src_ip]
    cmp     eax, [rel g_host]
    jne     .t
.from_ok:
    mov     eax, [rel g_rxp + 4]        ; this transfer's id (the type byte is the low one)
    shr     eax, 8
    cmp     eax, [rel g_tid]
    jne     .t
    mov     eax, [rel g_rxp + 8]
    cmp     eax, [rel g_key]
    jne     .t
    mov     eax, [rel g_rxp + 12]
    cmp     eax, [rel g_off]
    jne     .t
    movzx   eax, byte [rel g_rxp + 4]
    cmp     eax, r12d
    je      .got
    cmp     eax, r13d
    je      .got
.t: mov     rdi, rbx
    call    net_expired
    test    eax, eax
    jz      .w
    dec     r15d
    jnz     .send
    mov     eax, -1
    jmp     .out
.got:
    mov     byte [rel g_alive], 1
    jmp     .out
.nosend:
    mov     eax, -1
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; build the common header in g_txp: edi = type, esi = offset, edx = total, ecx = len
hdr:
    lea     rax, [rel g_txp]
    mov     dword [rax], 'TKXF'
    mov     r8d, [rel g_tid]
    shl     r8d, 8
    or      edi, r8d                    ; type | id << 8
    mov     [rax + 4], edi
    mov     edi, [rel g_key]
    mov     [rax + 8], edi
    mov     [rax + 12], esi
    mov     [rax + 16], edx
    mov     [rax + 20], ecx
    ret

; a fresh 24-bit transfer id, never the one before (the time stamp counter is the entropy)
new_tid:
    rdtsc
    xor     eax, edx
    mov     edx, eax
    shr     edx, 24
    add     eax, edx                    ; the top byte of the mix still counts
    and     eax, 0xFFFFFF
    cmp     eax, [rel g_tid]
    jne     .ok
    inc     eax
    and     eax, 0xFFFFFF
.ok:
    mov     [rel g_tid], eax
    ret

; ---------------------------------------------------------------------------
tok_fetch:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; destination
    mov     r13d, esi                   ; capacity
    mov     [rel g_key], edx
    call    new_tid
    xor     r14d, r14d                  ; offset
    xor     r15d, r15d                  ; total (from the first reply)
.next:
    mov     [rel g_off], r14d
    mov     edi, T_GET
    mov     esi, r14d
    xor     edx, edx
    mov     ecx, CHUNK
    call    hdr
    mov     edi, T_DATA
    mov     esi, T_NONE
    mov     ecx, HDR
    call    rpc
    cmp     eax, T_NONE
    je      .none
    cmp     eax, T_DATA
    jne     .fail
    mov     ecx, [rel g_rxp + 20]       ; chunk length
    mov     eax, [rel g_rxp + 16]       ; total
    test    r14d, r14d
    jnz     .chk
    mov     r15d, eax
    cmp     eax, r13d
    ja      .fail                       ; does not fit
.chk:
    cmp     eax, r15d
    jne     .fail                       ; host changed its mind mid-transfer
    cmp     ecx, CHUNK
    ja      .fail
    lea     edx, [rcx + HDR]
    cmp     edx, [rel g_rxlen]
    ja      .fail                       ; payload shorter than it claims
    lea     edx, [r14 + rcx]
    cmp     edx, r15d
    ja      .fail
    mov     ebx, ecx                    ; chunk length survives the copy
    lea     rsi, [rel g_rxp + HDR]
    lea     rdi, [r12 + r14]
    cld
    rep     movsb
    mov     r14d, edx
    cmp     r14d, r15d
    jae     .done
    test    ebx, ebx
    jnz     .next
    jmp     .fail                       ; empty chunk before the end
.done:
    mov     eax, r15d
    jmp     .out
.none:
    xor     eax, eax
    jmp     .out
.fail:
    mov     eax, -1
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------------------
tok_store:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; source
    mov     r13d, esi                   ; length
    mov     [rel g_key], edx
    call    new_tid
    xor     r14d, r14d                  ; offset
.next:
    mov     [rel g_off], r14d
    mov     r15d, r13d
    sub     r15d, r14d
    cmp     r15d, CHUNK
    jbe     .n
    mov     r15d, CHUNK
.n: mov     edi, T_PUT
    mov     esi, r14d
    mov     edx, r13d
    mov     ecx, r15d
    call    hdr
    lea     rdi, [rel g_txp + HDR]
    lea     rsi, [r12 + r14]
    mov     ecx, r15d
    cld
    rep     movsb
    lea     ecx, [r15 + HDR]
    mov     edi, T_ACK
    mov     esi, T_ACK
    call    rpc
    cmp     eax, T_ACK
    jne     .fail
    add     r14d, r15d
    cmp     r14d, r13d
    jb      .next
    xor     eax, eax
    jmp     .out
.fail:
    mov     eax, -1
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .bss
alignb 16
g_txp:          resb HDR + CHUNK
g_rxp:          resb 1504
g_alive:        resb 1
g_rxlen:        resd 1
g_key:          resd 1
g_tid:          resd 1
g_off:          resd 1
g_host:         resd 1
g_ports:        resd 1
