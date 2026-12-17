; ============================================================================
; tlogcmd.asm - the token log in the 02 kernel: options, boot setup, recording, /tlog
;
; Built with TLOG=1. The ring is shared/tlog/tlog.asm; this is 02's side of it, everything that used to sit in
; kernel.asm: the boot options (tlog=KiB, tlog_wrap), the ring setup before the model takes
; its memory, recording each turn's tokens with the notices the user sees, and all the
; /tlog commands. The kernel keeps one hook for each of those and nothing else. /clear leaves
; the log alone: it is the history, not the context.
;
; /tlog                       what the current session's log holds (and, in NET builds, where
;                             /tlog send goes)
; /tlog dump                  the kept tokens, oldest first, one comma separated line
; /tlog wrap, /tlog nowrap    overwrite the oldest when full, or stop recording (all sessions)
; /tlog clear                 shows what it holds and asks for /tlog clear yes, which empties
;                             the current session's log
; With NET=1 as well, in tlognet.asm: /tlog send, /tlog load, /tlog host=a.b.c.d port=N
;
; A new log feature goes in its own file next to this one with an entry point like tlognet_cfg
; (line in, 1 out if it handled it) and one more check in tlogcmd below.
;
; API (System V, callee-saved rbx rbp r12-r15 preserved)
;   void tlogcmd_init(uint64 headroom /*rdi*/)
;            boot setup, after the options are parsed and before the model sizes its arena.
;            headroom = tokens one more turn can add (2 * max_tokens + ctx), for the
;            "nearly full" notice
;   int  tlogcmd_opt(const char *key /*rdi*/, const char *val /*rsi*/)
;            a boot option: tlog, tlog_wrap; with NET=1 also tlog_host / tlog_port.
;            eax = 1 taken, 2 bad value, 0 not ours
;   void tlog_append(const uint32 *toks /*rdi*/, uint64 count /*rsi*/)
;            records into the current session's ring and prints what tlog_put reports
;   int  tlogcmd(char *line /*rdi*/)
;            eax = 1 if the line was a /tlog command (handled), 0 if not
; ============================================================================

%include "os_constants.inc"

%ifndef NET
%define NET 0
%endif
%ifndef MAX_CHAT_SESSIONS
%define MAX_CHAT_SESSIONS 1
%endif

%define TLOG_NOTE_STOP 1
%define TLOG_NOTE_OVER 2
%define TLOG_NOTE_NEAR 4

global tlogcmd_init
global tlogcmd_opt
global tlog_append
global tlogcmd
extern str_eq
extern parse_u64
extern write_cstr
extern write_u64
extern vga_set_color
extern tlog_setup
extern tlog_put
extern tlog_clear
extern tlog_print_stat
extern tlog_print_dump
%if MAX_CHAT_SESSIONS > 1
extern current_session
%endif
%if NET
extern tlognet_opt
extern tlognet_send
extern tlognet_load
extern tlognet_cfg
extern tlognet_show
%endif

section .text

; ---------------------------------------------------------------------------
; boot
; ---------------------------------------------------------------------------
tlogcmd_init:
    sub     rsp, 8                      ; keep rsp 16-byte aligned at calls
    mov     [rel g_headroom], rdi
    mov     rdi, [rel opt_tlog_kib]
    mov     esi, MAX_CHAT_SESSIONS
    call    tlog_setup
    test    eax, eax
    jns     .ret
    mov     edi, 1
    lea     rsi, [rel msg_tlog_oom]
    call    write_cstr
.ret:
    add     rsp, 8
    ret

tlogcmd_opt:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    lea     rsi, [rel key_tlog]
    call    str_eq
    test    eax, eax
    jz      .w
    mov     rdi, r12
    call    parse_u64
    mov     [rel opt_tlog_kib], rax
    jmp     .yes
.w: mov     rdi, rbx
    lea     rsi, [rel key_tlog_wrap]
    call    str_eq
    test    eax, eax
    jz      .other
    mov     rdi, r12
    call    parse_u64
    test    rax, rax
    setnz   al
    movzx   eax, al
    mov     [rel opt_tlog_wrap], eax
.yes:
    mov     eax, 1
    jmp     .r
.other:
%if NET
    mov     rdi, rbx
    mov     rsi, r12
    call    tlognet_opt                 ; tlog_host, tlog_port
%else
    xor     eax, eax
%endif
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ---------------------------------------------------------------------------
; recording
; ---------------------------------------------------------------------------
tlog_cur:                               ; edi = ring of the current session
%if MAX_CHAT_SESSIONS > 1
    mov     rdi, [rel current_session]
%else
    xor     edi, edi
%endif
    ret

tlog_append:
    push    rbx
    mov     rdx, rsi
    mov     rsi, rdi
    call    tlog_cur
    mov     ecx, [rel opt_tlog_wrap]
    mov     r8, [rel g_headroom]        ; one more turn
    call    tlog_put
    mov     ebx, eax
    test    bl, TLOG_NOTE_STOP
    jz      .n1
    lea     rsi, [rel msg_tlog_stop]
    call    tlog_warn
.n1:
    test    bl, TLOG_NOTE_OVER
    jz      .n2
    lea     rsi, [rel msg_tlog_over]
    call    tlog_warn
.n2:
    test    bl, TLOG_NOTE_NEAR
    jz      .ret
    lea     rsi, [rel msg_tlog_near]
    call    tlog_warn
.ret:
    pop     rbx
    ret

tlog_warn:                              ; rsi = message
    push    rbx
    mov     rbx, rsi
    mov     dil, VGA_ATTR_YELLOW
    call    vga_set_color
    mov     edi, 1
    mov     rsi, rbx
    call    write_cstr
    pop     rbx
    ret

tlog_stat:                              ; what the current session's log holds
    sub     rsp, 8
    call    tlog_cur
    add     rsp, 8
    mov     esi, [rel opt_tlog_wrap]
    jmp     tlog_print_stat

; ---------------------------------------------------------------------------
; /tlog ...
; ---------------------------------------------------------------------------
tlogcmd:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    cmp     dword [rbx], '/tlo'
    jne     .no
    cmp     byte [rbx + 4], 'g'
    jne     .no
    mov     rdi, rbx
    lea     rsi, [rel cmd_dump]
    call    str_eq
    test    eax, eax
    jz      .c1
    call    tlog_cur
    call    tlog_print_dump
    jmp     .yes
.c1:
    mov     rdi, rbx
    lea     rsi, [rel cmd_wrap]
    call    str_eq
    test    eax, eax
    jz      .c2
    mov     dword [rel opt_tlog_wrap], 1
    call    tlog_stat
    jmp     .yes
.c2:
    mov     rdi, rbx
    lea     rsi, [rel cmd_nowrap]
    call    str_eq
    test    eax, eax
    jz      .c3
    mov     dword [rel opt_tlog_wrap], 0
    call    tlog_stat
    jmp     .yes
.c3:                                    ; /tlog clear asks first, /tlog clear yes does it
    mov     rdi, rbx
    lea     rsi, [rel cmd_clear]
    call    str_eq
    test    eax, eax
    jz      .c4
    call    tlog_stat                   ; what it holds right now
    mov     edi, 1
    lea     rsi, [rel msg_tlog_clear_ask]
    call    write_cstr
    jmp     .yes
.c4:
    mov     rdi, rbx
    lea     rsi, [rel cmd_clear_yes]
    call    str_eq
    test    eax, eax
    jz      .c5
    call    tlog_cur
    call    tlog_clear
    mov     r12, rax
    mov     edi, 1
    lea     rsi, [rel msg_tlog_cleared1]
    call    write_cstr
    mov     edi, 1
    mov     rsi, r12
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_tlog_cleared2]
    call    write_cstr
    jmp     .yes
.c5:
    mov     rdi, rbx
    lea     rsi, [rel cmd_tlog]
    call    str_eq
    test    eax, eax
    jz      .c6
    mov     edi, 1                      ; bare /tlog: usage, then the state (as /net does)
    lea     rsi, [rel msg_tlog_usage]
    call    write_cstr
    call    tlog_stat
%if NET
    call    tlognet_show                ; and where /tlog send goes
%endif
    jmp     .yes
.c6:
%if NET
    mov     rdi, rbx
    lea     rsi, [rel cmd_send]
    call    str_eq
    test    eax, eax
    jz      .c7
    call    tlog_cur
    call    tlognet_send
    jmp     .yes
.c7:
    mov     rdi, rbx
    lea     rsi, [rel cmd_load]
    call    str_eq
    test    eax, eax
    jz      .c8
    call    tlog_cur
    call    tlognet_load
    jmp     .yes
.c8:
    mov     rdi, rbx                    ; /tlog host=a.b.c.d port=N
    call    tlognet_cfg
    test    eax, eax
    jnz     .yes
%endif
    cmp     byte [rbx + 5], 0           ; any other "/tlog ..." is a mistake, not chat
    je      .usage
    cmp     byte [rbx + 5], ' '
    jne     .no                         ; "/tlogx" is not this command
.usage:
    mov     edi, 1
    lea     rsi, [rel msg_tlog_usage]
    call    write_cstr
    jmp     .yes
.no:
    xor     eax, eax
    jmp     .out
.yes:
    mov     eax, 1
.out:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

section .rodata
key_tlog:       db "tlog", 0
key_tlog_wrap:  db "tlog_wrap", 0
cmd_tlog:       db "/tlog", 0
cmd_dump:       db "/tlog dump", 0
cmd_wrap:       db "/tlog wrap", 0
cmd_nowrap:     db "/tlog nowrap", 0
cmd_clear:      db "/tlog clear", 0
cmd_clear_yes:  db "/tlog clear yes", 0
%if NET
cmd_send:       db "/tlog send", 0
cmd_load:       db "/tlog load", 0
%endif
msg_tlog_stop:  db "[tlog] token log full: new tokens are not recorded. /tlog wrap overwrites the oldest instead, or raise tlog=KiB", 10, 0
msg_tlog_near:  db "[tlog] token log nearly full: less than one more turn fits. /tlog dump saves it, /tlog wrap overwrites the oldest, or raise tlog=KiB", 10, 0
msg_tlog_over:  db "[tlog] token log full: overwriting the oldest tokens", 10, 0
msg_tlog_oom:   db "Token log: not enough memory, disabled", 10, 0
%if NET
msg_tlog_clear_ask: db "This empties the current session's token log; what it holds is lost unless /tlog send or /tlog dump saved it. Type /tlog clear yes to do it.", 10, 0
%else
msg_tlog_clear_ask: db "This empties the current session's token log; what it holds is lost unless /tlog dump saved it. Type /tlog clear yes to do it.", 10, 0
%endif
%if NET
msg_tlog_usage: db "Usage: /tlog [dump|wrap|nowrap|clear|send|load] or /tlog [host=a.b.c.d] [port=N]", 10, 0
%else
msg_tlog_usage: db "Usage: /tlog [dump|wrap|nowrap|clear]", 10, 0
%endif
msg_tlog_cleared1: db "Token log cleared (", 0
msg_tlog_cleared2: db " tokens dropped).", 10, 0

section .data
align 8
opt_tlog_kib:   dq 1024
opt_tlog_wrap:  dd 0

section .bss
align 8
g_headroom:     resq 1
