; ============================================================================
; tlognet.asm - `/tlog send` and `/tlog load`: move a session's token log over the network
;
; Only built with TLOG=1 NET=1. The network itself (card, address, start / stop) is netcmd.asm;
; this module only says where the log goes and does the transfer, with the shared
; tokxfer / netstack modules underneath. /tlog send and /tlog load use a network that
; `/net start` has already brought up and say so if it is not (a card or address
; problem is reported by /net start, never mixed into a token-log transfer). Nothing
; starts at boot, so a NET=1 kernel boots exactly as fast as a plain one.
;
; Where the log goes: no default host (the log is the conversation, so it never goes anywhere
; unless told to), UDP port 5555 unless changed; tools/tokhost.py listens there:
;   /tlog host=a.b.c.d port=N     set either or both while running
;   tlog_host=a.b.c.d tlog_port=N the same as boot options (defaults)
; /tlog shows the receiver next to the token log's own numbers.
;
; What /tlog send transfers (tokxfer key 0x544C0000 | ring):
;   16-byte header   "TLG1", ring, tokens kept, tokens recorded (low 32 bits)
;   then the kept tokens as u32 ids, oldest first
; Decoding them back to text needs the model's vocabulary (host side).
;
; API (System V, callee-saved rbx rbp r12-r15 preserved)
;   int  tlognet_opt(const char *key /*rdi*/, const char *val /*rsi*/)
;            a boot option: tlog_host / tlog_port. eax = 1 taken, 2 ours but the value
;            was bad, 0 not ours
;   int  tlognet_cfg(char *line /*rdi*/)
;            "/tlog host=a.b.c.d port=N": eax = 1 if the line is that (handled, it
;            writes into the line), 0 if not
;   void tlognet_show(void)     prints "Receiver: a.b.c.d:port"
;   void tlognet_send(uint32 ring /*edi*/)   prints what happened
;   void tlognet_load(uint32 ring /*edi*/)   fetches that blob back and appends
;            its tokens to the ring (the KV cache is not rebuilt)
; ============================================================================

global tlognet_opt
global tlognet_cfg
global tlognet_show
global tlognet_send
global tlognet_load
extern str_eq
extern parse_u64
extern write_cstr
extern write_u64
extern sys_mmap_anon
extern tlog_info
extern tlog_put
extern tok_fetch
extern tlog_export
extern tok_store
extern tokxfer_init
extern nic_link
extern netcmd_check
extern net_parse_ip
extern net_print
extern net_print_u
extern net_print_ip

%define puts net_print
%define putu net_print_u
%define pip net_print_ip

; the largest blob (the 16-byte TLG1 header and the tokens): a full tlog=16384 ring is 16 MiB of ids
%define LOAD_CAP ((16 << 20) + 16)

section .text

; ---------------------------------------------------------------------------
; the two settings
; ---------------------------------------------------------------------------
set_host:                               ; rsi = "a.b.c.d" -> eax 1 / 2 (bad, unchanged)
    sub     rsp, 8                      ; keep the stack 16-byte aligned at calls
    call    net_parse_ip
    test    eax, eax
    jz      .bad
    mov     [rel g_host], eax
    mov     eax, 1
    add     rsp, 8
    ret
.bad:
    mov     eax, 2
    add     rsp, 8
    ret

set_port:                               ; rsi = "N" -> eax 1 / 2
    sub     rsp, 8                      ; keep the stack 16-byte aligned at calls
    xor     ecx, ecx                    ; 1 to 5 digits and nothing else (parse_u64 wraps
.dg:                                    ; around and stops silently at the first other byte)
    movzx   eax, byte [rsi + rcx]
    test    eax, eax
    jz      .dgend
    sub     eax, '0'
    cmp     eax, 9
    ja      .bad
    inc     ecx
    cmp     ecx, 5
    jbe     .dg
    jmp     .bad
.dgend:
    test    ecx, ecx
    jz      .bad
    mov     rdi, rsi
    call    parse_u64
    test    rax, rax
    jz      .bad
    cmp     rax, 65535
    ja      .bad
    mov     [rel g_port], eax
    mov     eax, 1
    add     rsp, 8
    ret
.bad:
    mov     eax, 2
    add     rsp, 8
    ret

; ---------------------------------------------------------------------------
tlognet_opt:
    push    rbx
    push    r12
    sub     rsp, 8                      ; keep the stack 16-byte aligned at calls
    mov     rbx, rdi
    mov     r12, rsi
    lea     rsi, [rel key_thost]
    call    str_eq
    test    eax, eax
    jz      .p
    mov     rsi, r12
    call    set_host
    jmp     .r
.p: mov     rdi, rbx
    lea     rsi, [rel key_tport]
    call    str_eq
    test    eax, eax
    jz      .net
    mov     rsi, r12
    call    set_port
    jmp     .r
.net:
    xor     eax, eax                    ; not a receiver setting
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------------------
; /tlog host=a.b.c.d port=N
; ---------------------------------------------------------------------------
tlognet_cfg:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8                      ; keep the stack 16-byte aligned at calls
    mov     rbx, rdi
    cmp     dword [rbx], '/tlo'
    jne     .no
    cmp     word [rbx + 4], 'g '
    jne     .no
    lea     r12, [rbx + 6]
.sk:cmp     byte [r12], ' '             ; the first word must be key=value, or the line is
    jne     .f0                         ; something else (/tlog <other> belongs to the kernel)
    inc     r12
    jmp     .sk
.f0:mov     r13, r12
.f1:mov     al, [r13]
    test    al, al
    jz      .no
    cmp     al, ' '
    je      .no
    cmp     al, '='
    je      .tok
    inc     r13
    jmp     .f1
.tok:
    cmp     byte [r12], ' '
    jne     .a
    inc     r12
    jmp     .tok
.a: cmp     byte [r12], 0
    je      .show
    mov     r13, r12                    ; key
.f: mov     al, [r12]
    test    al, al
    jz      .noeq
    cmp     al, ' '
    je      .noeq
    cmp     al, '='
    je      .eq
    inc     r12
    jmp     .f
.noeq:                                  ; a word without '=' after the first one
    movzx   r14d, byte [r12]            ; the delimiter; puts clobbers eax
    mov     byte [r12], 0
    lea     rsi, [rel s_c_unknown]
    call    puts
    mov     rsi, r13
    call    puts
    lea     rsi, [rel s_nl]
    call    puts
    test    r14b, r14b
    jz      .show
    inc     r12
    jmp     .tok
.eq:
    mov     byte [r12], 0
    inc     r12
    mov     r14, r12                    ; value
.v: mov     al, [r12]
    test    al, al
    jz      .vend
    cmp     al, ' '
    je      .vend
    inc     r12
    jmp     .v
.vend:
    test    al, al
    jz      .call
    mov     byte [r12], 0
    inc     r12
.call:
    mov     rdi, r13
    lea     rsi, [rel key_host]
    call    str_eq
    test    eax, eax
    jz      .p
    mov     rsi, r14
    call    set_host
    jmp     .res
.p: mov     rdi, r13
    lea     rsi, [rel key_port]
    call    str_eq
    test    eax, eax
    jz      .unk
    mov     rsi, r14
    call    set_port
.res:
    cmp     eax, 1
    je      .tok
    lea     rsi, [rel s_c_bad]
    call    puts
    mov     rsi, r13
    call    puts
    lea     rsi, [rel s_nl]
    call    puts
    jmp     .tok
.unk:
    lea     rsi, [rel s_c_unknown]
    call    puts
    mov     rsi, r13
    call    puts
    lea     rsi, [rel s_nl]
    call    puts
    jmp     .tok
.show:
    call    tlognet_show
    mov     eax, 1
    jmp     .out
.no:
    xor     eax, eax
.out:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; tlognet_show: "Receiver: a.b.c.d:port"
tlognet_show:
    sub     rsp, 8                      ; keep the stack 16-byte aligned at calls
    lea     rsi, [rel s_recv]
    call    puts
    call    receiver
    test    edi, edi
    jnz     .p
    lea     rsi, [rel s_unset]          ; no host: the port alone says nothing
    call    puts
    lea     rsi, [rel s_nl]
    add     rsp, 8
    jmp     puts
.p: call    pip
    lea     rsi, [rel s_colon]
    call    puts
    mov     esi, [rel g_port]
    call    putu
    lea     rsi, [rel s_nl]
    add     rsp, 8
    jmp     puts

; receiver: edi = where the log goes (host=; 0 = not set)
receiver:
    sub     rsp, 8                      ; keep the stack 16-byte aligned at calls
    mov     edi, [rel g_host]
    add     rsp, 8
    ret

; phost: print "a.b.c.d" of the receiver
phost:
    sub     rsp, 8                      ; keep the stack 16-byte aligned at calls
    call    receiver
    add     rsp, 8
    jmp     pip

; tl_ready: eax 0 = the network is started and tokxfer points at the receiver, -1 = not
; (netcmd_check said so)
tl_ready:
    sub     rsp, 8                      ; keep the stack 16-byte aligned at calls
    call    netcmd_check
    test    eax, eax
    jnz     .r
    call    receiver
    test    edi, edi
    jnz     .host
    lea     rsi, [rel s_nohost]
    call    puts
    mov     eax, -1
    jmp     .r
.host:
    mov     esi, [rel g_port]
    call    tokxfer_init
    xor     eax, eax
.r: add     rsp, 8
    ret

; no answer: say so and report the link
nolink:
    sub     rsp, 8                      ; keep the stack 16-byte aligned at calls
    lea     rsi, [rel s_fail]
    call    puts
    call    nic_link
    lea     rsi, [rel s_linkup]
    test    eax, eax
    jnz     .lk
    lea     rsi, [rel s_linkdown]
.lk: add     rsp, 8
    jmp     puts

; ---------------------------------------------------------------------------
; tl_buf: rax = the buffer /tlog send and /tlog load share, 0 if there is no memory. It is
; LOAD_CAP bytes, taken on first use and then kept: the boot arena is never given back, so a
; buffer per call (or one that grows with the log) would use it up.
tl_buf:
    sub     rsp, 8                      ; keep the stack 16-byte aligned at calls
    mov     rax, [rel g_buf]
    test    rax, rax
    jnz     .r
    mov     edi, LOAD_CAP
    call    sys_mmap_anon
    cmp     rax, -1
    jne     .m
    xor     eax, eax
    jmp     .r
.m: mov     [rel g_buf], rax
.r: add     rsp, 8
    ret

; ---------------------------------------------------------------------------
tlognet_send:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; keep the stack 16-byte aligned at calls
    mov     r12d, edi                   ; ring
    call    tlog_info
    mov     r13, rax                    ; kept
    mov     r14, rdx                    ; recorded
    test    r13, r13
    jnz     .have
    lea     rsi, [rel s_empty]
    call    puts
    jmp     .out
.have:
    call    tl_ready                    ; no point exporting the ring if the network is not up
    test    eax, eax
    jnz     .out
    ; header + tokens go through the one transfer buffer
    lea     r15, [r13*4 + 16]
    cmp     r15, LOAD_CAP
    jbe     .fits
    lea     rsi, [rel s_big]
    call    puts
    jmp     .out
.fits:
    call    tl_buf
    test    rax, rax
    jnz     .buf
    lea     rsi, [rel s_oom]
    call    puts
    jmp     .out
.buf:
    mov     rbx, rax
    mov     dword [rbx], 'TLG1'
    mov     [rbx + 4], r12d
    mov     [rbx + 8], r13d
    mov     [rbx + 12], r14d
    mov     edi, r12d
    lea     rsi, [rbx + 16]
    mov     rdx, r13
    call    tlog_export
    cmp     rax, r13
    je      .exported
    lea     rsi, [rel s_short]
    call    puts
    jmp     .out
.exported:
    lea     rsi, [rel s_send1]
    call    puts
    mov     rsi, r13
    call    putu
    lea     rsi, [rel s_send2]
    call    puts
    call    phost
    lea     rsi, [rel s_colon]
    call    puts
    mov     esi, [rel g_port]
    call    putu
    lea     rsi, [rel s_send3]
    call    puts
    mov     rdi, rbx
    mov     esi, r15d                   ; header + tokens, in bytes
    mov     edx, r12d
    or      edx, 0x544C0000             ; key
    call    tok_store
    test    eax, eax
    jnz     .failed
    lea     rsi, [rel s_ok]
    call    puts
    jmp     .out
.failed:
    call    nolink
.out:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ---------------------------------------------------------------------------
tlognet_load:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi                   ; ring
    call    tl_ready
    test    eax, eax
    jnz     .out
    call    tl_buf
    test    rax, rax
    jnz     .have
    lea     rsi, [rel s_oom]
    call    puts
    jmp     .out
.have:
    mov     rbx, rax
    lea     rsi, [rel s_load1]
    call    puts
    call    phost
    lea     rsi, [rel s_colon]
    call    puts
    mov     esi, [rel g_port]
    call    putu
    lea     rsi, [rel s_send3]
    call    puts
    mov     rdi, rbx
    mov     esi, LOAD_CAP
    mov     edx, r12d
    or      edx, 0x544C0000
    call    tok_fetch
    test    eax, eax
    jg      .got
    jz      .none
    call    nolink
    jmp     .out
.none:
    lea     rsi, [rel s_none]
    call    puts
    jmp     .out
.got:
    mov     r13d, eax                   ; blob bytes
    sub     eax, 16
    jb      .bad
    test    al, 3
    jnz     .bad
    cmp     dword [rbx], 'TLG1'
    jne     .bad
    shr     eax, 2                      ; tokens in the blob
    cmp     eax, [rbx + 8]
    jne     .bad
    mov     r13d, eax                   ; tokens loaded
    mov     edi, r12d
    lea     rsi, [rbx + 16]
    mov     edx, eax
    mov     ecx, 1                      ; wrap: a too small ring keeps the newest
    xor     r8d, r8d
    call    tlog_put
    mov     edi, r12d
    call    tlog_info
    test    rax, rax
    jnz     .kept
    lea     rsi, [rel s_off]
    call    puts
    jmp     .out
.kept:
    cmp     rax, r13
    jae     .done
    mov     rbx, rax                    ; ring smaller than the dump
    lea     rsi, [rel s_part1]
    call    puts
    mov     rsi, rbx
    call    putu
    lea     rsi, [rel s_part2]
    call    puts
    mov     esi, r13d
    call    putu
    lea     rsi, [rel s_part3]
    call    puts
    jmp     .out
.done:
    lea     rsi, [rel s_ok]
    call    puts
    jmp     .out
.bad:
    lea     rsi, [rel s_bad]
    call    puts
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
key_host:   db "host", 0
key_port:   db "port", 0
key_thost:  db "tlog_host", 0
key_tport:  db "tlog_port", 0
s_colon:    db ":", 0
s_nl:       db 10, 0
s_recv:     db "Receiver: ", 0
s_unset:    db "not set", 0
s_nohost:   db "No receiver: /tlog host=a.b.c.d (the machine running tools/tokhost.py), or tlog_host= as a boot option.", 10, 0
s_c_unknown: db "Unknown option: ", 0
s_c_bad:    db "Bad value for: ", 0
s_empty:    db "Token log: nothing to send (empty or off).", 10, 0
s_oom:      db "Token log: no memory for the transfer buffer.", 10, 0
s_big:      db "Token log: too large to send (the limit is 16 MiB of tokens, tlog=16384).", 10, 0
s_short:    db "Token log: could not export the ring.", 10, 0
s_send1:    db "Sending ", 0
s_send2:    db " tokens to ", 0
s_send3:    db " ... ", 0
s_ok:       db "done.", 10, 0
s_load1:    db "Loading the token log from ", 0
s_none:     db "the host has no log for this session.", 10, 0
s_bad:      db "the host's blob is not a token log.", 10, 0
s_part1:   db "done, but the ring is too small: kept the newest ", 0
s_part2:   db " of ", 0
s_part3:   db " tokens.", 10, 0
s_off:      db "Token log is off: boot with tlog=<KiB> first.", 10, 0
s_fail:     db "failed: no answer (is tools/tokhost.py running there?). ", 0
s_linkup:   db "Link is up.", 10, 0
s_linkdown: db "Link is down: check the cable.", 10, 0

section .data
align 4
g_port:     dd 5555

section .bss
align 8
g_buf:      resq 1
g_host:     resd 1
