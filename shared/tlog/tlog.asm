; ============================================================================
; tlog.asm - token log: one ring of u32 token ids per chat session
;
; Every prefilled prompt token and every generated token is appended, so the
; ring is the history while the KV-cache holds only the context. The rings are
; carved from one heap block; each holds <kib> KiB. A full ring either stops
; recording (the rest is counted as dropped) or, with wrap on, overwrites its
; oldest tokens. The caller owns the options, the command parsing and the
; notices; this module only keeps the rings and prints /tlog and /tlog dump.
;
; API (System V, callee-saved rbx rbp r12-r15 preserved)
;   int  tlog_setup(uint64 kib /*rdi*/, uint32 n_rings /*esi, 1..4*/)
;            kib 0 = off. Size is clamped to 1 GiB per ring. eax 0 = ok (or
;            off), -1 = no memory (the log stays off)
;   int  tlog_put(uint32 ring /*edi*/, const uint32 *toks /*rsi*/,
;                 uint64 count /*rdx*/, uint32 wrap /*ecx*/, uint64 headroom /*r8*/)
;            eax = notices raised by this call, each at most once per ring:
;              1 TLOG_NOTE_STOP  full, wrap off: new tokens are not recorded
;              2 TLOG_NOTE_OVER  full, wrap on: overwriting the oldest
;              4 TLOG_NOTE_NEAR  wrap off and less room left than headroom
;                                (headroom is capped at half the ring)
;   void tlog_print_stat(uint32 ring /*edi*/, uint32 wrap /*esi*/)  to stdout
;   void tlog_print_dump(uint32 ring /*edi*/)   kept tokens, oldest first,
;                 one comma separated line
;   uint64 tlog_clear(uint32 ring /*edi*/)
;            empties the ring: kept, recorded and dropped counts and the notices go
;            back to zero (the buffer and its size stay). rax = tokens that were
;            kept and are now gone; 0 when the log is off
;   NET=1 builds only:
;   uint64 tlog_info(uint32 ring /*edi*/)
;            rax = tokens kept, rdx = tokens recorded in all, rcx = tokens not
;            recorded (ring full); all 0 when the log is off
;   uint64 tlog_export(uint32 ring /*edi*/, uint32 *dst /*rsi*/, uint64 cap /*rdx*/)
;            copies the kept tokens, oldest first, into dst (at most cap of
;            them); rax = tokens copied
; ============================================================================

global tlog_setup
global tlog_put
global tlog_print_stat
global tlog_print_dump
global tlog_clear
%ifndef NET
%define NET 0
%endif
%if NET
global tlog_info
global tlog_export
%endif
extern sys_mmap_anon
extern sys_write_all
extern write_cstr
extern write_u64

%define TLOG_MAX_RINGS 4
%define TLOG_NOTE_STOP 1
%define TLOG_NOTE_OVER 2
%define TLOG_NOTE_NEAR 4

; ring record (TL_SIZE bytes): buf, head (next slot), total (recorded, incl.
; overwritten), dropped (not recorded, ring full), warned (bit0 stop, bit1
; overwrite, bit2 nearly-full notice already returned)
%define TL_BUF   0
%define TL_HEAD  8
%define TL_TOTAL 16
%define TL_DROP  24
%define TL_WARN  32
%define TL_SIZE  40

section .text

tlog_setup:
    push    rbx
    mov     qword [rel g_tlog_cap], 0
    test    rdi, rdi
    jz      .ok
    cmp     rdi, 1048576                ; at most 1 GiB per ring
    jbe     .size_ok
    mov     edi, 1048576
.size_ok:
    cmp     esi, TLOG_MAX_RINGS
    jbe     .n_hi
    mov     esi, TLOG_MAX_RINGS
.n_hi:
    test    esi, esi
    jnz     .n_ok
    mov     esi, 1
.n_ok:
    mov     ebx, esi                    ; rings
    mov     [rel g_tlog_nrings], esi
    shl     rdi, 10
    mov     rdx, rdi                    ; bytes per ring
    imul    rdi, rbx
    push    rdx
    sub     rsp, 8                      ; keep rsp 16-byte aligned at the call
    call    sys_mmap_anon
    add     rsp, 8
    pop     rdx
    cmp     rax, -1
    je      .oom
    lea     rcx, [rel g_tlog_rings]
    xor     esi, esi
.ring:
    mov     [rcx + TL_BUF], rax
    mov     qword [rcx + TL_HEAD], 0
    mov     qword [rcx + TL_TOTAL], 0
    mov     qword [rcx + TL_DROP], 0
    mov     qword [rcx + TL_WARN], 0
    add     rax, rdx
    add     rcx, TL_SIZE
    inc     esi
    cmp     esi, ebx
    jb      .ring
    shr     rdx, 2
    mov     [rel g_tlog_cap], rdx
.ok:
    xor     eax, eax
    pop     rbx
    ret
.oom:
    mov     eax, -1
    pop     rbx
    ret

; rax = ring record of ring edi, 0 if tlog_setup did not allocate that ring
; (clobbers rcx; call only while the log is on, g_tlog_cap != 0)
ring_ptr:
    xor     eax, eax
    cmp     edi, [rel g_tlog_nrings]
    jae     .bad
    mov     edi, edi
    lea     rax, [rdi + rdi*4]
    shl     rax, 3                      ; * TL_SIZE (40)
    lea     rcx, [rel g_tlog_rings]
    add     rax, rcx
.bad:
    ret

tlog_put:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    xor     ebp, ebp                    ; notices raised
    cmp     qword [rel g_tlog_cap], 0
    je      .done
    mov     r12, rsi
    mov     r13, rdx
    mov     r15d, ecx
    mov     rbx, r8
    call    ring_ptr
    test    rax, rax
    jz      .done
    mov     r14, rax
.lp:
    test    r13, r13
    jz      .chk
    mov     rax, [r14 + TL_TOTAL]
    cmp     rax, [rel g_tlog_cap]
    jb      .put
    test    r15d, r15d
    jnz     .over
    add     [r14 + TL_DROP], r13        ; stop mode: keep what we have, count the rest
    test    byte [r14 + TL_WARN], 1
    jnz     .done
    or      byte [r14 + TL_WARN], 1
    or      ebp, TLOG_NOTE_STOP
    jmp     .done
.over:
    test    byte [r14 + TL_WARN], 2
    jnz     .put
    or      byte [r14 + TL_WARN], 2
    or      ebp, TLOG_NOTE_OVER
.put:
    mov     rcx, [rel g_tlog_cap]
    mov     r8, [r14 + TL_BUF]
    mov     r9, [r14 + TL_HEAD]
    mov     eax, [r12]
    mov     [r8 + r9*4], eax
    add     r12, 4
    inc     r9
    cmp     r9, rcx
    jb      .nw
    xor     r9d, r9d
.nw:
    mov     [r14 + TL_HEAD], r9
    inc     qword [r14 + TL_TOTAL]
    dec     r13
    jmp     .lp
.chk:                                   ; early notice, wrap off only
    test    r15d, r15d
    jnz     .done
    test    byte [r14 + TL_WARN], 4
    jnz     .done
    mov     rax, [rel g_tlog_cap]
    mov     rcx, [r14 + TL_TOTAL]
    cmp     rcx, rax
    jae     .done                       ; already full: the stop notice covers it
    sub     rax, rcx                    ; room left
    mov     rdx, [rel g_tlog_cap]
    shr     rdx, 1
    cmp     rbx, rdx
    cmova   rbx, rdx                    ; headroom <= half the ring
    cmp     rax, rbx
    jae     .done
    or      byte [r14 + TL_WARN], 4
    or      ebp, TLOG_NOTE_NEAR
.done:
    mov     eax, ebp
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; tlog_clear: edi = ring -> rax = tokens that were kept
; ----------------------------------------------------------------------------
tlog_clear:
    mov     r8, [rel g_tlog_cap]
    test    r8, r8
    jz      .off
    sub     rsp, 8
    call    ring_ptr                    ; clobbers rcx
    add     rsp, 8
    test    rax, rax
    jz      .off
    mov     rdx, [rax + TL_TOTAL]
    cmp     rdx, r8
    cmova   rdx, r8                     ; kept = min(total, capacity)
    mov     qword [rax + TL_HEAD], 0
    mov     qword [rax + TL_TOTAL], 0
    mov     qword [rax + TL_DROP], 0
    mov     qword [rax + TL_WARN], 0
    mov     rax, rdx
    ret
.off:
    xor     eax, eax
    ret

; ---------------------------------------------------------------------------
tlog_print_stat:
    push    rbx
    push    r12
    push    r13
    mov     r13d, esi
    mov     rbx, [rel g_tlog_cap]
    test    rbx, rbx
    jnz     .on
.none:
    mov     edi, 1
    lea     rsi, [rel msg_off]
    call    write_cstr
    jmp     .ret
.on:
    call    ring_ptr
    test    rax, rax
    jz      .none
    mov     r12, rax
    mov     edi, 1
    lea     rsi, [rel msg_a]
    call    write_cstr
    mov     rsi, [r12 + TL_TOTAL]
    cmp     rsi, rbx
    cmova   rsi, rbx                    ; kept = min(total, capacity)
    mov     edi, 1
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_b]
    call    write_cstr
    mov     edi, 1
    mov     rsi, rbx
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_c]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [r12 + TL_TOTAL]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_d]
    call    write_cstr
    mov     edi, 1
    mov     rsi, [r12 + TL_DROP]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_e]
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel msg_on]
    test    r13d, r13d
    jnz     .wr
    lea     rsi, [rel msg_noff]
.wr:
    call    write_cstr
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

tlog_print_dump:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbp, [rel g_tlog_cap]
    test    rbp, rbp
    jz      .nl
    call    ring_ptr
    test    rax, rax
    jz      .nl
    mov     r15, rax
    mov     r12, [r15 + TL_TOTAL]
    xor     ebx, ebx                    ; start of the oldest kept token
    cmp     r12, rbp
    jb      .kept
    mov     rbx, [r15 + TL_HEAD]        ; full: the oldest sits at head
    mov     r12, rbp
.kept:
    mov     r13, r12                    ; count
    xor     r14d, r14d                  ; i
.lp:
    cmp     r14, r13
    jae     .nl
    test    r14, r14
    jz      .num
    mov     edi, 1
    lea     rsi, [rel msg_comma]
    mov     edx, 1
    call    sys_write_all
.num:
    mov     rax, [r15 + TL_BUF]
    mov     esi, [rax + rbx*4]
    mov     edi, 1
    call    write_u64
    inc     rbx
    cmp     rbx, rbp
    jb      .nowrap
    xor     ebx, ebx
.nowrap:
    inc     r14
    jmp     .lp
.nl:
    mov     edi, 1
    lea     rsi, [rel msg_nl]
    call    write_cstr
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if NET                                 ; accessors for the network dump (02 NET=1)
; ---------------------------------------------------------------------------
tlog_info:
    sub     rsp, 8                      ; keep the stack 16-byte aligned at calls
    xor     ecx, ecx
    xor     edx, edx
    mov     r8, [rel g_tlog_cap]
    test    r8, r8
    jz      .off
    call    ring_ptr                    ; clobbers rcx
    test    rax, rax
    jz      .off                        ; no ring for this session
    mov     rdx, [rax + TL_TOTAL]
    mov     rcx, [rax + TL_DROP]
    mov     rax, rdx
    cmp     rax, r8
    cmova   rax, r8                     ; kept = min(total, capacity)
    add     rsp, 8
    ret
.off:
    xor     eax, eax
    add     rsp, 8
    ret

tlog_export:
    push    rbx
    mov     r9, [rel g_tlog_cap]
    test    r9, r9
    jz      .none
    call    ring_ptr                    ; rax = ring, clobbers rcx
    test    rax, rax
    jz      .none
    mov     r8, rax
    mov     rax, [r8 + TL_TOTAL]
    xor     ebx, ebx                    ; index of the oldest kept token
    cmp     rax, r9
    jb      .kept
    mov     rbx, [r8 + TL_HEAD]         ; full: the oldest sits at head
    mov     rax, r9
.kept:
    cmp     rax, rdx
    cmova   rax, rdx                    ; at most what the caller has room for
    mov     r11, rax                    ; result
    mov     rcx, rax
    mov     r10, [r8 + TL_BUF]
    test    rcx, rcx
    jz      .ret
.cp:
    mov     eax, [r10 + rbx*4]
    mov     [rsi], eax
    add     rsi, 4
    inc     rbx
    cmp     rbx, r9
    jb      .nw
    xor     ebx, ebx
.nw:
    dec     rcx
    jnz     .cp
.ret:
    mov     rax, r11
    pop     rbx
    ret
.none:
    xor     eax, eax
    pop     rbx
    ret
%endif

section .rodata
msg_off:   db "Token log: off (boot option tlog=<KiB>, now 0 or no memory)", 10, 0
msg_on:    db "on", 10, 0
msg_noff:  db "off", 10, 0
msg_a:     db "Token log: ", 0
msg_b:     db " of ", 0
msg_c:     db " tokens kept, ", 0
msg_d:     db " recorded, ", 0
msg_e:     db " not recorded, overwrite ", 0
msg_comma: db ","
msg_nl:    db 10, 0

section .bss
alignb 8
g_tlog_cap:   resq 1                    ; ring size in tokens (0 = off)
g_tlog_nrings: resd 1                   ; rings allocated by tlog_setup
alignb 8
g_tlog_rings: resb TL_SIZE * TLOG_MAX_RINGS
