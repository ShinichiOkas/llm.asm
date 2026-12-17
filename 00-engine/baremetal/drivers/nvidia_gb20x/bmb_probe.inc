; BM-B probe (BMB_PROBE=1, S6 or S7): the B8 outcome (S6) or the whole outcome
; from B8 on (S7) as the time of the cold reset, readable without the 5090
; console (15-bmb-s6r3-host-hang section 5). Hardware 2026-12-06: the S6 probe
; reset at 20 s twice (GSP_INIT_DONE 0), and the console is dead after it.
;
; From the B8 marker line on, puts, puts16, status, cls and hold check `quiet`:
; text goes to probe_buf (host memory, PROBE_BUF bytes, the rest counted as
; dropped) and holds return at once. B8 then runs as in S6 with an LED
; heartbeat (led_set only: SimpleTextInputEx, not ConOut). There is no BAR0
; access after the marker: run skips B9 and init_fail_report skips
; dump_gsp_state. Every way out of B8 reaches x1, which calls probe_exit:
;   1. re-arm the watchdog to fire PROBE_HANG_S after the outcome time;
;   2. the one exit screen: clear, outcome line, the first PROBE_SHOW buffer
;      lines, a summary line (the only ConOut after the marker);
;   3. Stall until PROBE_STEP_S * code seconds after the marker, counted from
;      the B8 poll turns (one Stall(1000) each, so a lower bound on the time);
;   4. back in x1: ResetSystem(EfiResetCold), the same call site as X1.
; Bus master stays on, as on every X1 path: the GPU may still DMA into D8/D10.
;
; Reset after the marker line, in seconds:
;   20 PC_PASS     GSP_INIT_DONE, result 0
;   40 PC_NONZERO  GSP_INIT_DONE, result nonzero
;   60 PC_TIMEOUT  no GSP_INIT_DONE in 10 s
;   80 PC_OTHER    any other way out after the marker (OS_ERROR_LOG, refused
;                  sequencer)
;   code + 100     watchdog: stuck in the exit screen (120/140/160/180)
;   240            watchdog: stuck before B8 exit (armed at the marker)
;
; S7 (BMB_STEP=7): after GSP_INIT_DONE 0 the plain S7 path runs on silently:
; B9 report, B10 unload (no 120 s watchdog re-arm; its three polls count turns
; and keep the heartbeat), B11 reads, B12 bus master off, free_all. These are
; the plain S7 BAR0 reads and writes, no more (bmb_audit.py --probe). A silent
; X2 goes to x1 for the reset instead of returning to firmware. The exit screen
; shows the last PROBE_SHOW buffer lines (the B10-B12 lines), not the first.
; Reset after the marker line, in seconds, every code a multiple of 20:
;   40 PC_NONZERO      60 PC_TIMEOUT      80 PC_OTHER (in B8)
;  100 PC_UNLOAD_OK    unload reply 0, MAILBOX0 suspended, RISC-V halted, bus
;                      master off again (the X2 path)
;  120 PC_UNLOAD_NZ    unload reply rpc_result nonzero (whatever followed)
;  140 PC_UNLOAD_TO    no unload reply in 10 s (whatever followed)
;  160 PC_POST_OTHER   any other way out after INIT_DONE 0: unload not sent,
;                      fatal event, not suspended or not halted after reply 0,
;                      bus master still on
;  180                 watchdog: stuck before the exit (armed at the marker)
;  code + 160          watchdog: stuck in the exit screen (200 to 320)
; Why 20 s apart: screenshots come about every 5 s, so the marker and the reset
; are each known to about 5 s, and the reset can only be late (Stall is a lower
; bound, the exit screen is not counted). Read the code as the largest one at
; or below R + 5. Sim seam BMB_FAULT=23 stops in the first unload poll turn.
; Sim seams: BMB_FAULT=21 stops in probe_exit after the watchdog re-arm, before
; the exit screen; BMB_FAULT=22 stops in the first B8 poll turn. Both Stall
; forever, which stands in for a firmware call that never returns.
;
; The plain S7 image (BMB_LOG, bmb_log.inc) shares the silent part of this
; file: quiet, probe_buf and probe_append, the turn count and heartbeat
; (probe_turn, probe_chk, probe_tick), probe_watchdog and the PC_* codes.
; probe_key, probe_b8_start, probe_exit and the probe strings are BMB_PROBE
; only. In a log image probe_append stops at lg_limit instead of PROBE_BUF-1.

%ifdef PROBE_BUF
%ifndef BMB_SIM
%error "PROBE_BUF is a QEMU test seam and needs BMB_SIM"
%endif
%else
%define PROBE_BUF 65536                 ; silent text buffer, bytes
%endif
%define PROBE_SHOW 18                   ; buffer lines on the exit screen
%define PROBE_STEP_S 20                 ; reset at PROBE_STEP_S * code s
%if BMB_STEP == 6
%define PROBE_HANG_S 100                ; exit-screen watchdog: code s + this
%define PROBE_WD_B8_S 240               ; watchdog armed at the marker
%else
%define PROBE_HANG_S 160                ; above the last outcome (160) + 20
%define PROBE_WD_B8_S 180               ; between outcomes and exit-screen codes
%endif
%define PROBE_HB_TURNS 250              ; poll turns per Scroll Lock toggle

; probe_turn: count one 1 ms poll turn; toggle Scroll Lock every PROBE_HB_TURNS.
%macro probe_turn 0
    inc dword [pb_turns]
    dec dword [pb_hb_n]
    jnz %%out
    mov dword [pb_hb_n],PROBE_HB_TURNS
    xor byte [pb_hb],4                  ; bit 2 = Scroll Lock
    movzx edi,byte [pb_hb]
    call led_set
%%out:
%endmacro

%ifdef BMB_PROBE
; probe_key: the code key, on the B0 screen and again before B7 (the last
; console text before the marker, so it stays on a frozen frame).
probe_key:
    say k_pb_key
    ret
%endif

; probe_watchdog(edi = seconds, esi = code): SetWatchdogTimer.
probe_watchdog:
    xor edx,edx
    xor ecx,ecx
    boot_call BS_SET_WATCHDOG_TIMER
    ret

%ifdef BMB_PROBE
; probe_b8_start: watchdog 240 s, B8 and marker lines (the last ConOut before
; the exit screen), then silent.
probe_b8_start:
    mov edi,PROBE_WD_B8_S
    mov esi,0x10018
    call probe_watchdog
    say k_b8
    say k_pb_mark
    mov byte [probe_code],PC_OTHER
    xor eax,eax
    mov [pb_turns],eax
    mov [pb_len],eax
    mov [pb_drop],eax
    mov byte [pb_trunc],0
    mov dword [pb_hb_n],PROBE_HB_TURNS
    mov byte [pb_hb],LED_B8
    mov edi,LED_B8
    call led_set
    mov byte [quiet],1
    ret
%endif

; probe_chk: poll_until checker for B8 (and the S7 unload reply). Counts the
; turn, toggles Scroll Lock every PROBE_HB_TURNS turns, then chk_statq. Keeps
; r12-r15.
probe_chk:
%ifdef BMB_SIM
%if BMB_FAULT == 22
.stuck:
    mov edi,1000
    call stall_ms
    jmp .stuck
%endif
%if BMB_FAULT == 23
    cmp byte [phase],10
    jne .live
.stuck23:
    mov edi,1000
    call stall_ms
    jmp .stuck23
.live:
%endif
%endif
    probe_turn
    jmp chk_statq

%if BMB_STEP >= 7
; probe_tick: probe_turn for chk_unloaded and chk_halted (S7 B10 polls).
probe_tick:
    probe_turn
    ret
%endif

; probe_append(rdi = NUL-terminated text): puts while silent. Keeps rbx, rsi,
; rdi like puts. Past PROBE_BUF-1 bytes (log image: lg_limit), text is
; counted in pb_drop.
probe_append:
    push rsi
    push rdi
    mov ecx,[pb_len]
    lea rsi,[probe_buf]
.char:
    movzx eax,byte [rdi]
    test eax,eax
    jz .done
    inc rdi
%ifdef BMB_LOG
    cmp ecx,[lg_limit]
%else
    cmp ecx,PROBE_BUF-1
%endif
    jae .full
    mov [rsi+rcx],al
    inc ecx
    jmp .char
.full:
    mov byte [pb_trunc],1
    inc dword [pb_drop]
    jmp .char
.done:
    mov [pb_len],ecx
    pop rdi
    pop rsi
    ret

%ifdef BMB_PROBE
; probe_exit: from x1 while silent. Returns to x1 at the reset time.
probe_exit:
    push rbx
    push r12
    movzx eax,byte [probe_code]
    imul eax,eax,PROBE_STEP_S
    mov [pb_code_s],eax
    ; Watchdog: fires code + PROBE_HANG_S s after the marker.
    mov eax,[pb_turns]
    xor edx,edx
    mov ecx,1000
    div ecx
    mov edi,[pb_code_s]
    add edi,PROBE_HANG_S
    sub edi,eax
    mov esi,0x10019
    call probe_watchdog
    ; Delay to the reset: code s after the marker, less the counted B8 wait.
    mov eax,[pb_code_s]
    imul eax,eax,1000
    sub eax,[pb_turns]
    jae .delay
    xor eax,eax
.delay:
    mov [pb_delay],eax
    mov edi,7
    call led_set
%ifdef BMB_SIM
%if BMB_FAULT == 21
.stuck:
    mov edi,1000
    call stall_ms
    jmp .stuck
%endif
%endif
    ; The exit screen: the only console output after the marker.
    mov byte [quiet],0
    call cls
    say k_pb_exit
    lea rdi,[k_pc_pass]
    cmp byte [probe_code],PC_PASS
    je .name
    lea rdi,[k_pc_nonzero]
    cmp byte [probe_code],PC_NONZERO
    je .name
    lea rdi,[k_pc_timeout]
    cmp byte [probe_code],PC_TIMEOUT
    je .name
%if BMB_STEP >= 7
    lea rdi,[k_pc_unload_ok]
    cmp byte [probe_code],PC_UNLOAD_OK
    je .name
    lea rdi,[k_pc_unload_nz]
    cmp byte [probe_code],PC_UNLOAD_NZ
    je .name
    lea rdi,[k_pc_unload_to]
    cmp byte [probe_code],PC_UNLOAD_TO
    je .name
    lea rdi,[k_pc_post_other]
    cmp byte [probe_code],PC_POST_OTHER
    je .name
%endif
    lea rdi,[k_pc_other]
.name:
    call puts
    say k_pb_wait
    mov eax,[pb_turns]
    call print_dec
    say k_pb_at
    mov eax,[pb_code_s]
    call print_dec
    say k_pb_s
%ifdef BMB_SIM
    say k_sim_pb_io
    mov eax,[sim_quiet_io]
    call print_dec
    say k_nl
%if BMB_STEP >= 7
    call sim_trace_report
%endif
%endif
%if BMB_STEP >= 7
    ; Lines in the buffer, then the last PROBE_SHOW of them (from pb_cut on).
    lea rbx,[probe_buf]
    mov ecx,[pb_len]
    mov byte [rbx+rcx],0
    xor r12d,r12d
    xor ecx,ecx
.count7:
    cmp ecx,[pb_len]
    jae .counted7
    cmp byte [rbx+rcx],10
    jne .next7
    inc r12d
.next7:
    inc ecx
    jmp .count7
.counted7:
    mov [pb_lines],r12d
    xor edx,edx                         ; newlines to skip before the tail
    cmp r12d,PROBE_SHOW
    jbe .skip7
    lea edx,[r12-PROBE_SHOW]
.skip7:
    xor ecx,ecx
.find7:
    test edx,edx
    jz .found7
    cmp byte [rbx+rcx],10
    jne .on7
    dec edx
.on7:
    inc ecx
    jmp .find7
.found7:
    mov [pb_cut],ecx
    lea rdi,[rbx+rcx]
    call puts
    mov ecx,[pb_len]
    cmp ecx,[pb_cut]
    je .summary
    cmp byte [rbx+rcx-1],10
    je .summary
    say k_nl
%else
    ; Lines in the buffer, and where the first PROBE_SHOW of them end.
    lea rbx,[probe_buf]
    mov ecx,[pb_len]
    mov byte [rbx+rcx],0
    mov [pb_cut],ecx
    xor r12d,r12d
    xor ecx,ecx
.scan:
    cmp ecx,[pb_len]
    jae .counted
    cmp byte [rbx+rcx],10
    jne .next
    inc r12d
    cmp r12d,PROBE_SHOW
    jne .next
    lea eax,[rcx+1]
    mov [pb_cut],eax
.next:
    inc ecx
    jmp .scan
.counted:
    mov [pb_lines],r12d
    mov ecx,[pb_cut]
    mov al,[rbx+rcx]
    mov [pb_saved],al
    mov byte [rbx+rcx],0
    mov rdi,rbx
    call puts
    mov ecx,[pb_cut]
    mov al,[pb_saved]
    mov [rbx+rcx],al
    test ecx,ecx
    jz .summary
    cmp byte [rbx+rcx-1],10
    je .summary
    say k_nl
%endif
.summary:
    say k_pb_buf
    mov eax,[pb_len]
    call print_dec
    say k_pb_bytes
    mov eax,[pb_lines]
    call print_dec
    say k_pb_lines
    mov eax,[pb_lines]
    cmp eax,PROBE_SHOW
    jbe .shown
    mov eax,PROBE_SHOW
.shown:
    call print_dec
    say k_pb_shown
    cmp byte [pb_trunc],0
    je .reset_in
    say k_pb_comma
    mov eax,[pb_drop]
    call print_dec
    say k_pb_dropped
.reset_in:
    say k_pb_reset
    mov eax,[pb_delay]
    call print_dec
    say k_pb_ms
    ; Silent again; LEDs show the outcome code while waiting.
    mov byte [quiet],1
    movzx edi,byte [probe_code]
    call led_set
    mov ebx,[pb_delay]
.wait:
    cmp ebx,1000
    jb .tail
    mov edi,1000
    call stall_ms
    sub ebx,1000
    jmp .wait
.tail:
    test ebx,ebx
    jz .out
    mov edi,ebx
    call stall_ms
.out:
    pop r12
    pop rbx
    ret
%endif

%macro BMB_PROBE_DATA 0
%if BMB_STEP == 6
k_pb_key:
    db 'PROBE image: no console output from the B8 PROBE line to the cold reset.',10
    db 'Seconds from the B8 PROBE line to the reset (picture lost, then POST):',10
    db '   20 GSP_INIT_DONE result 0         40 GSP_INIT_DONE result nonzero',10
    db '   60 no GSP_INIT_DONE in 10 s       80 other failure after B8 start',10
    db '  120/140/160/180 watchdog: CPU stuck in the exit screen (outcome + 100)',10
    db '  240 watchdog: CPU stuck before B8 exit (no console, no GPU access)',10,0
%else
k_pb_key:
    db 'PROBE image: no console output from the B8 PROBE line to the cold reset.',10
    db 'S7 seconds from the B8 PROBE line to the reset (picture lost, then POST):',10
    db '   40 GSP_INIT_DONE result nonzero    60 no GSP_INIT_DONE in 10 s',10
    db '   80 other failure in B8            100 unload ok, GSP halted, BM off',10
    db '  120 unload reply result nonzero    140 no unload reply in 10 s',10
    db '  160 other failure after INIT_DONE  180 watchdog: CPU stuck before exit',10
    db '  200-320 watchdog: CPU stuck in the exit screen (outcome + 160)',10
    db '  Codes are 20 s apart; take the largest code at or below R + 5 s.',10,0
%endif
k_pb_mark: db 'B8 PROBE: console silent from here to the cold reset. Time this line.',10,0
k_pb_exit: db 'PROBE exit: ',0
k_pc_pass: db 'GSP_INIT_DONE result 0',0
k_pc_nonzero: db 'GSP_INIT_DONE result nonzero',0
k_pc_timeout: db 'no GSP_INIT_DONE in 10 s',0
%if BMB_STEP == 6
k_pc_other: db 'other failure after B8 start',0
k_pb_wait: db '; B8 wait ',0
%else
k_pc_other: db 'other failure in B8',0
k_pc_unload_ok: db 'unload ok, GSP halted, bus master off',0
k_pc_unload_nz: db 'unload reply result nonzero',0
k_pc_unload_to: db 'no unload reply in 10 s',0
k_pc_post_other: db 'other failure after GSP_INIT_DONE 0',0
k_pb_wait: db '; B8-B10 wait ',0
%endif
k_pb_at: db ' ms; reset at B8+',0
k_pb_s: db ' s',10,0
k_pb_buf: db 'PROBE buffer ',0
k_pb_bytes: db ' B, ',0
k_pb_lines: db ' lines, ',0
%if BMB_STEP == 6
k_pb_shown: db ' shown',0
%else
k_pb_shown: db ' shown (the last)',0
%endif
k_pb_comma: db ', ',0
k_pb_dropped: db ' B dropped',0
k_pb_reset: db '; reset in ',0
k_pb_ms: db ' ms.',10,0
%ifdef BMB_SIM
k_sim_pb_io: db 'SIM: BAR0 reads and writes while silent: ',0
%endif
%endmacro

%macro BMB_PROBE_BSS 0
quiet: resb 1
probe_code: resb 1
pb_trunc: resb 1
pb_hb: resb 1
pb_saved: resb 1
alignb 4
pb_turns: resd 1
pb_len: resd 1
pb_drop: resd 1
pb_hb_n: resd 1
pb_code_s: resd 1
pb_delay: resd 1
pb_cut: resd 1
pb_lines: resd 1
probe_buf: resb PROBE_BUF
%endmacro
