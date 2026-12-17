; BM-B RAM log (BMB_LOG: the plain S7 image). Option A after the S7 probe
; (2026-12-06): GSP-RM binds BAR1 during B8 state load, so the 5090 GOP console
; shows nothing new from then until GSP is unloaded; after the unload the S7
; probe's exit screen was readable again (15-bmb-s6r3-host-hang, ledger S7probe).
;
; Where the console dies: during B8, before GSP_INIT_DONE. S6r3 showed the B7
; lines and the first B8 events, then a frozen frame with no INIT_DONE line,
; and the S6 probe then read INIT_DONE 0 for the same boot. So the log starts
; at the B8 marker, the same point where the probes go silent.
;
; From the marker, puts/status/cls/hold are silent (bmb_probe.inc): text goes
; to probe_buf, cls adds a form feed (a page break for the replay), holds
; return at once. probe_append keeps the head and counts what it drops in
; pb_drop; until B10 it stops LOG_TAIL_RESERVE bytes short of the end, so the
; B10-B12 lines always fit.
;
; Every way out of B8 (INIT_DONE 0, INIT_DONE nonzero, no INIT_DONE in 10 s,
; OS_ERROR_LOG, refused sequencer) runs B10 unload (RPC, MAILBOX0 suspended
; poll, RISC-V halted poll), B11 reads if B10 passed, and B12 bus master off
; (run). Then x1 calls log_exit:
;   1. watchdog to fire LOG_HANG_S after the coded reset time;
;   2. console on; the buffer replayed page by page (LOG_ROWS rows of text per
;      page, a form feed starts a new page). A page stays until a key or for
;      its share of the time left (at most BMB_HOLD_S);
;   3. the final screen: outcome, the buffer from B10 on (unload reply,
;      MAILBOX0, CPUCTL, WPR2, FSP scratch, queue pointers, PCI command), the
;      buffer summary with the dropped byte count; it stays until the coded
;      time or a key;
;   4. back in x1: ResetSystem(EfiResetCold).
; The reset time is the fallback channel when the console stays dark: it lands
; LOG_BASE_S + PROBE_STEP_S * PC_* seconds after the marker line, counted from
; Stall turns (poll turns and replay waits), so it can only be late (ConOut time
; is not counted). Read the largest code at or below R + 5 s.
;   300 PC_NONZERO     320 PC_TIMEOUT     340 PC_OTHER (in B8)
;   360 PC_UNLOAD_OK   380 PC_UNLOAD_NZ   400 PC_UNLOAD_TO   420 PC_POST_OTHER
;   180                watchdog: stuck before the replay (armed at the marker)
;   code + 160         watchdog: stuck in the replay or final screen (460-580)
; When B8 failed, the code is the B8 outcome; the unload result is on screen.
; Sim seams: BMB_LOG_BASE_S=n (shorter codes), PROBE_BUF=n (small buffer),
; BMB_FAULT=21 stops in log_exit after the watchdog re-arm.

%ifndef BMB_LOG_BASE_S
%define BMB_LOG_BASE_S 260
%endif
%define LOG_BASE_S BMB_LOG_BASE_S       ; code s = LOG_BASE_S + PROBE_STEP_S * PC_*
%define LOG_HANG_S 160                  ; replay watchdog: code s + this
%define LOG_WD_B8_S 180                 ; watchdog armed at the marker
%define LOG_TAIL_RESERVE 4096           ; buffer bytes kept for B10-B12
%define LOG_ROWS 21                     ; text rows per replay page (status, header, 21, footer)
%define LOG_TICK_MS 100                 ; replay wait granularity

; log_key: the code key, on the B0 screen and again before B7.
log_key:
    say k_lg_key
    ret

; log_b8_start: watchdog 180 s, B8 and marker lines (the last ConOut before
; the replay), then the RAM log.
log_b8_start:
    mov edi,LOG_WD_B8_S
    mov esi,0x10018
    call probe_watchdog
    say k_b8
    say k_lg_mark
    mov byte [probe_code],PC_OTHER
    xor eax,eax
    mov [pb_turns],eax
    mov [pb_len],eax
    mov [pb_drop],eax
    mov [lg_b10],eax
    mov dword [lg_limit],PROBE_BUF-1-LOG_TAIL_RESERVE
    mov byte [pb_trunc],0
    mov dword [pb_hb_n],PROBE_HB_TURNS
    mov byte [pb_hb],LED_B8
    mov edi,LED_B8
    call led_set
    mov byte [quiet],1
    ret

; log_b10_start: B10 may use the reserve; mark a cut; the final screen starts here.
log_b10_start:
    mov dword [lg_limit],PROBE_BUF-1
    cmp byte [pb_trunc],0
    je .mark
    say k_lg_cut
    mov eax,[pb_drop]
    call print_dec
    say k_lg_cut_b
.mark:
    mov eax,[pb_len]
    mov [lg_b10],eax
    ret

; log_page(esi = offset) -> esi = page start (form feeds skipped), edi = page
; end: up to a form feed, the end of the buffer, or the last line that fits in
; LOG_ROWS rows (a line of n characters takes n / 80 + 1 rows; the first line
; always goes in).
log_page:
    lea r8,[probe_buf]
    mov ecx,[pb_len]
.skip:
    cmp esi,ecx
    jae .empty
    cmp byte [r8+rsi],12
    jne .go
    inc esi
    jmp .skip
.empty:
    mov edi,esi
    ret
.go:
    mov edi,esi
    xor r11d,r11d                       ; rows used
.line:
    cmp edi,ecx
    jae .out
    cmp byte [r8+rdi],12
    je .out
    mov eax,edi
.ch:
    cmp eax,ecx
    jae .eol
    cmp byte [r8+rax],10
    je .lf
    cmp byte [r8+rax],12
    je .eol
    inc eax
    jmp .ch
.lf:
    lea r9d,[rax+1]
    jmp .rows
.eol:
    mov r9d,eax
.rows:
    sub eax,edi
    xor edx,edx
    mov r10d,80
    div r10d
    inc eax
    test r11d,r11d
    jz .take
    lea r10d,[r11+rax]
    cmp r10d,LOG_ROWS
    ja .out
.take:
    add r11d,eax
    mov edi,r9d
    jmp .line
.out:
    ret

; log_wait(edi = ms): Stall in LOG_TICK_MS steps, counting each into lg_rem,
; until a key (eax = 1) or edi ms (eax = 0).
log_wait:
    push rbx
    mov ebx,edi
.tick:
    test ebx,ebx
    jz .none
    mov rdi,[con_in]
    lea rsi,[key]
    mov rax,[rdi+CON_IN_READ_KEY]
    call efi_call
    test rax,rax
    jns .key
    mov edi,LOG_TICK_MS
    cmp ebx,edi
    jae .step
    mov edi,ebx
.step:
    sub ebx,edi
    sub [lg_rem],edi
    call stall_ms
    jmp .tick
.none:
    xor eax,eax
    pop rbx
    ret
.key:
    mov eax,1
    pop rbx
    ret

; log_print(esi = start, edi = end): buffer bytes [start, end) through puts,
; then a newline if they do not end with one.
log_print:
    push rbx
    push r12
    lea rbx,[probe_buf]
    mov r12d,edi
    mov al,[rbx+r12]
    mov [lg_saved],al
    mov byte [rbx+r12],0
    lea rdi,[rbx+rsi]
    push rsi
    call puts
    pop rsi
    mov al,[lg_saved]
    mov [rbx+r12],al
    cmp r12d,esi
    je .out
    cmp byte [rbx+r12-1],10
    je .out
    say k_nl
.out:
    pop r12
    pop rbx
    ret

; log_exit: from x1 while silent, after B10-B12. Returns to x1 at the coded
; reset time (or at once on a key on the final screen).
log_exit:
    push rbx
    push r12
    push r13
    push r14
    movzx eax,byte [probe_code]
    imul eax,eax,PROBE_STEP_S
    add eax,LOG_BASE_S
    mov [lg_code_s],eax
    ; Watchdog: fires code + LOG_HANG_S s after the marker.
    mov eax,[pb_turns]
    xor edx,edx
    mov ecx,1000
    div ecx
    mov edi,[lg_code_s]
    add edi,LOG_HANG_S
    sub edi,eax
    mov esi,0x10019
    call probe_watchdog
    ; Time left to the coded reset, less the counted B8-B12 wait.
    mov eax,[lg_code_s]
    imul eax,eax,1000
    sub eax,[pb_turns]
    jae .rem
    xor eax,eax
.rem:
    mov [lg_rem],eax
    movzx edi,byte [probe_code]
    call led_set
%ifdef BMB_SIM
%if BMB_FAULT == 21
.stuck:
    mov edi,1000
    call stall_ms
    jmp .stuck
%endif
%endif
    ; Console on. Lines in the buffer, then the number of pages.
    mov byte [quiet],0
    lea rbx,[probe_buf]
    xor r12d,r12d
    xor ecx,ecx
.lines:
    cmp ecx,[pb_len]
    jae .counted
    cmp byte [rbx+rcx],10
    jne .next
    inc r12d
.next:
    inc ecx
    jmp .lines
.counted:
    mov [lg_lines],r12d
    xor r12d,r12d                       ; pages
    xor esi,esi
.count:
    call log_page
    cmp esi,[pb_len]
    jae .paged
    inc r12d
    mov esi,edi
    jmp .count
.paged:
    mov [lg_pages],r12d
%if BMB_STEP >= 9
    ; S9c: a marker 3 s before the first page (counted into lg_rem).
    say k_lg_rstart
    mov eax,[lg_pages]
    call print_dec
    say k_lg_rstart_b
    mov eax,[lg_code_s]
    call print_dec
    say k_lg_s_nl
    mov edi,3000
    call log_wait
%endif
    ; Replay: page r14 of lg_pages from offset r13.
    xor r13d,r13d
    xor r14d,r14d
.page:
    mov esi,r13d
    call log_page
    cmp esi,[pb_len]
    jae .final
    inc r14d
    mov r13d,edi
    push rsi
    push rdi
    call cls
    say k_lg_page
    mov eax,r14d
    call print_dec
    say k_slash
    mov eax,[lg_pages]
    call print_dec
    say k_lg_reset_at
    mov eax,[lg_code_s]
    call print_dec
    say k_lg_s_nl
    pop rdi
    pop rsi
    call log_print
    ; This page's share of the time left: pages to go plus the final screen.
    mov ecx,[lg_pages]
    sub ecx,r14d
    add ecx,2
    mov eax,[lg_rem]
    xor edx,edx
    div ecx
    cmp eax,BMB_HOLD_S*1000
    jbe .share
    mov eax,BMB_HOLD_S*1000
.share:
    mov r12d,eax
    say k_lg_next
    mov eax,r12d
    xor edx,edx
    mov ecx,1000
    div ecx
    call print_dec
    say k_lg_s_dot
    mov edi,r12d
    call log_wait
    jmp .page
.final:
    ; The final screen: outcome, B10-B12 from the buffer, summary.
    call cls
    say k_lg_exit
    lea rdi,[k_lg_nonzero]
    cmp byte [probe_code],PC_NONZERO
    je .name
    lea rdi,[k_lg_timeout]
    cmp byte [probe_code],PC_TIMEOUT
    je .name
    lea rdi,[k_lg_unload_ok]
    cmp byte [probe_code],PC_UNLOAD_OK
    je .name
    lea rdi,[k_lg_unload_nz]
    cmp byte [probe_code],PC_UNLOAD_NZ
    je .name
    lea rdi,[k_lg_unload_to]
    cmp byte [probe_code],PC_UNLOAD_TO
    je .name
    lea rdi,[k_lg_post_other]
    cmp byte [probe_code],PC_POST_OTHER
    je .name
%if BMB_STEP >= 8
    lea rdi,[k_lg_m_fail]
    cmp byte [probe_code],PC_M_FAIL
    je .name
%endif
    lea rdi,[k_lg_other]
.name:
    call puts
    say k_lg_wait
    mov eax,[pb_turns]
    call print_dec
    say k_lg_at
    mov eax,[lg_code_s]
    call print_dec
    say k_lg_s_nl
    mov esi,[lg_b10]
    mov edi,[pb_len]
    call log_print
%ifdef BMB_SIM
    call sim_trace_report
%endif
    say k_lg_buf
    mov eax,[pb_len]
    call print_dec
    say k_lg_bytes
    mov eax,[lg_lines]
    call print_dec
    say k_lg_lines
    mov eax,[lg_pages]
    call print_dec
    say k_lg_pages
    mov eax,[pb_drop]
    call print_dec
    say k_lg_dropped
    ; Drop keys pressed during the replay, then wait for the coded time.
    mov ebx,64
.drain:
    mov rdi,[con_in]
    lea rsi,[key]
    mov rax,[rdi+CON_IN_READ_KEY]
    call efi_call
    test rax,rax
    js .drained
    dec ebx
    jnz .drain
.drained:
    say k_lg_reset_in
    mov eax,[lg_rem]
    xor edx,edx
    mov ecx,1000
    div ecx
    call print_dec
    say k_lg_reset_key
    mov edi,[lg_rem]
    call log_wait
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

%assign LC_NZ LOG_BASE_S+PROBE_STEP_S*PC_NONZERO
%assign LC_TO LOG_BASE_S+PROBE_STEP_S*PC_TIMEOUT
%assign LC_OT LOG_BASE_S+PROBE_STEP_S*PC_OTHER
%assign LC_OK LOG_BASE_S+PROBE_STEP_S*PC_UNLOAD_OK
%assign LC_UNZ LOG_BASE_S+PROBE_STEP_S*PC_UNLOAD_NZ
%assign LC_UTO LOG_BASE_S+PROBE_STEP_S*PC_UNLOAD_TO
%assign LC_PO LOG_BASE_S+PROBE_STEP_S*PC_POST_OTHER
%assign LC_HLO LC_NZ+LOG_HANG_S
%if BMB_STEP >= 8
%assign LC_MF LOG_BASE_S+PROBE_STEP_S*PC_M_FAIL
%defstr LS_MF LC_MF
%assign LC_HHI LC_MF+LOG_HANG_S
%else
%assign LC_HHI LC_PO+LOG_HANG_S
%endif
%defstr LS_NZ LC_NZ
%defstr LS_TO LC_TO
%defstr LS_OT LC_OT
%defstr LS_OK LC_OK
%defstr LS_UNZ LC_UNZ
%defstr LS_UTO LC_UTO
%defstr LS_PO LC_PO
%defstr LS_HLO LC_HLO
%defstr LS_HHI LC_HHI
%defstr LS_WD LOG_WD_B8_S

%macro BMB_LOG_DATA 0
k_lg_key:
%if BMB_STEP >= 8
    db 'S',BMB_STEP_STR,' RAM log: from'
%else
    db 'S7 RAM log: from'
%endif
    db ' the B8 LOG line to the GSP unload the console is not used;',10
    db 'then the log replays page by page and a cold reset follows at B8 + T s.',10
    db 'T, if the console stays dark (picture frozen, then POST):',10
    db '  ',LS_NZ,' GSP_INIT_DONE result nonzero   ',LS_TO,' no GSP_INIT_DONE in 10 s',10
    db '  ',LS_OT,' other failure in B8            ',LS_OK,' unload ok, GSP halted, BM off',10
    db '  ',LS_UNZ,' unload reply result nonzero    ',LS_UTO,' no unload reply in 10 s',10
    db '  ',LS_PO,' other failure after INIT_DONE  ',LS_WD,' watchdog: stuck before replay',10
%if BMB_STEP >= 9
    db '  ',LS_MF,' M1 or M2 failed (unload ok; M2 PASS shows as ',LS_OK,')',10
%elif BMB_STEP >= 8
    db '  ',LS_MF,' M1 RM objects failed (unload ok; M1 PASS shows as ',LS_OK,')',10
%endif
    db '  ',LS_HLO,'-',LS_HHI,' watchdog: stuck in the replay (T + 160). Codes 20 s apart:',10
    db '  take the largest code at or below R + 5 s.',10,0
k_lg_mark: db 'B8 LOG: console unused from here until GSP is unloaded. Time this line.',10,0
k_lg_ff: db 12,0
k_lg_cut: db 10,'RAM log full before B10: ',0
k_lg_cut_b: db ' B dropped.',10,0
k_lg_page: db 'RAM log from B8, page ',0
%if BMB_STEP >= 9
k_lg_rstart: db 'REPLAY START: RAM log from B8, ',0
k_lg_rstart_b: db ' pages; reset at B8+',0
%endif
k_lg_reset_at: db '; reset at B8+',0
k_lg_s_nl: db ' s',10,0
k_lg_next: db 'Any key: next page; else in ',0
k_lg_s_dot: db ' s.',0
k_lg_exit: db 'LOG exit: ',0
k_lg_nonzero: db 'GSP_INIT_DONE result nonzero',0
k_lg_timeout: db 'no GSP_INIT_DONE in 10 s',0
k_lg_other: db 'other failure in B8',0
k_lg_unload_ok: db 'unload ok, GSP halted, bus master off',0
k_lg_unload_nz: db 'unload reply result nonzero',0
k_lg_unload_to: db 'no unload reply in 10 s',0
k_lg_post_other: db 'other failure after GSP_INIT_DONE 0',0
%if BMB_STEP >= 9
k_lg_m_fail: db 'M1 or M2 failed; unload ok, GSP halted, bus master off',0
%elif BMB_STEP >= 8
k_lg_m_fail: db 'M1 failed; unload ok, GSP halted, bus master off',0
%endif
k_lg_wait: db '; wait ',0
k_lg_at: db ' ms; reset B8+',0
k_lg_buf: db 'RAM log ',0
k_lg_bytes: db ' B, ',0
k_lg_lines: db ' lines, ',0
k_lg_pages: db ' pages, ',0
k_lg_dropped: db ' B dropped.',10,0
k_lg_reset_in: db 'Cold reset in ',0
k_lg_reset_key: db ' s; any key resets now.',0
%endmacro

%macro BMB_LOG_BSS 0
lg_init_ok: resb 1
lg_code: resb 1
lg_saved: resb 1
alignb 4
lg_limit: resd 1
lg_b10: resd 1
lg_code_s: resd 1
lg_rem: resd 1
lg_lines: resd 1
lg_pages: resd 1
%endmacro
