; ============================================================================
; src/frame160.asm — Stage 2.2 160x120 Scaled Mode ("1 Call = 1 Frame")
;                    + Blazing-Fast Deterministic Tape Evaluator (`eval160`)
; Pure x86-64 NASM Assembly
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern g_user_code_buf
extern g_fb160_buf
extern g_abi_page
extern g_esc_pressed
extern g_split_mode
extern g_uasm_err_line
extern g_uasm_err_msg
extern g_uasm_n_insns

extern uasm_assemble
extern uasm_lookup_line
extern sandbox_reset_160
extern sandbox_run_frame160
extern fb_clear_app
extern fb_blit_160x120_6x
extern fb_draw_hud_bar
extern ps2_sample_input5
extern ps2_flush_keys
extern timer_ns
extern pit_delay_us
extern serial_putc
extern serial_write_cstr
extern serial_write_hex64
extern serial_write_dec
extern console_readline

global run160_program
global eval160_command

section .text

; ============================================================================
; Helper: uint64 fb160_hash_and_stats(uint32 *out_nonbg in rdi,
;                                     uint32 *out_colors in rsi) -> rax = FNV-1a 64
; Scans all 19,200 pixels of g_fb160_buf.
; ============================================================================
fb160_hash_and_stats:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r12, rdi                    ; &out_nonbg
    mov     r13, rsi                    ; &out_colors
    lea     r14, [rel g_fb160_buf]
    mov     rax, 0xCBF29CE484222325     ; FNV-1a 64 offset basis
    mov     r15, 0x00000100000001B3     ; FNV-1a 64 prime
    xor     ebx, ebx                    ; nonbg count
    xor     r8d, r8d                    ; unique color count (max 64)
    lea     r9,  [rel uniq_colors]

    xor     ecx, ecx
.px_lp:
    cmp     ecx, FB160_WIDTH * FB160_HEIGHT
    jae     .done
    mov     edx, [r14 + rcx*4]
    and     edx, 0x00FFFFFF             ; ignore alpha byte

    ; FNV-1a mix 3 bytes (R, G, B) — fast dword xor+mul
    xor     rax, rdx
    imul    rax, r15

    test    edx, edx
    jz      .next_px
    inc     ebx

    ; Track up to 64 unique non-zero colors
    cmp     r8d, 64
    jae     .next_px
    xor     r10d, r10d
.u_lp:
    cmp     r10d, r8d
    jae     .u_add
    cmp     [r9 + r10*4], edx
    je      .next_px
    inc     r10d
    jmp     .u_lp
.u_add:
    mov     [r9 + r8*4], edx
    inc     r8d

.next_px:
    inc     ecx
    jmp     .px_lp

.done:
    mov     [r12], ebx
    mov     [r13], r8d
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Helper: uint32 fb160_diff_and_copy_prev(void) -> eax = pixel count differing from g_fb160_prev
; Also copies g_fb160_buf -> g_fb160_prev!
fb160_diff_and_copy_prev:
    lea     rsi, [rel g_fb160_buf]
    lea     rdi, [rel g_fb160_prev]
    xor     eax, eax                    ; diff count
    xor     ecx, ecx
.lp:
    cmp     ecx, FB160_WIDTH * FB160_HEIGHT
    jae     .done
    mov     edx, [rsi + rcx*4]
    and     edx, 0x00FFFFFF
    mov     r8d, [rdi + rcx*4]
    cmp     edx, r8d
    je      .same
    inc     eax
    mov     [rdi + rcx*4], edx
.same:
    inc     ecx
    jmp     .lp
.done:
    ret

; Copy g_fb160_buf -> g_fb160_prev (masking alpha)
fb160_save_prev:
    lea     rsi, [rel g_fb160_buf]
    lea     rdi, [rel g_fb160_prev]
    xor     ecx, ecx
.lp:
    cmp     ecx, FB160_WIDTH * FB160_HEIGHT
    jae     .done
    mov     edx, [rsi + rcx*4]
    and     edx, 0x00FFFFFF
    mov     [rdi + rcx*4], edx
    inc     ecx
    jmp     .lp
.done:
    ret

; ============================================================================
; Interactive 60 Hz 160x120 Scaled Mode Runner:
; void run160_program(src in rdi, len in rsi, max_frames in rdx (0=inf), name in rcx)
; ============================================================================
run160_program:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r12, rdx                    ; max_frames (0 = unlimited)
    mov     r13, rcx                    ; app name

    ; Assemble into g_user_code_buf
    lea     rdx, [rel g_user_code_buf]
    mov     rcx, USER_CODE_MAX
    call    uasm_assemble
    cmp     rax, 0
    jl      .asm_err
    mov     r14, rax                    ; code_len

    ; Log assembly line over serial
    lea     rdi, [rel msg_u160_ok]
    call    serial_write_cstr
    mov     rdi, r13
    call    serial_write_cstr
    lea     rdi, [rel msg_col_sp]
    call    serial_write_cstr
    mov     rdi, r14
    call    serial_write_dec
    lea     rdi, [rel msg_b_ins]
    call    serial_write_cstr
    mov     edi, [rel g_uasm_n_insns]
    call    serial_write_dec
    lea     rdi, [rel msg_ins_nl]
    call    serial_write_cstr

    ; Clear outer 1024x736 area only when NOT in split-screen mode
    cmp     dword [rel g_split_mode], 0
    jne     .skip_clr_app
    mov     edi, 0x000A0E14
    call    fb_clear_app
.skip_clr_app:
    call    sandbox_reset_160

    ; Blue HUD bar
    mov     edi, 0x00142848
    mov     esi, 0x0066CCFF
    lea     rdx, [rel hud_run160]
    call    fb_draw_hud_bar

    xor     ebx, ebx                    ; frame counter = 0
.frame_lp:
    test    r12, r12
    jz      .no_cap
    cmp     rbx, r12
    jae     .done_ok
.no_cap:
    ; Sample live 5-bit PS/2 input & check ESC / 'q'
    call    ps2_sample_input5
    mov     ebp, eax                    ; input_bits
    cmp     byte [rel g_esc_pressed], 0
    jne     .done_abort
    lea     rax, [rel g_abi_page + 0x40]
    cmp     byte [rax + INP_KEYS + 0x10], 0 ; 'q' scancode = 0x10
    jne     .done_abort

    ; ticks_ms = floor(frame * 1000 / 60)
    mov     eax, ebx
    imul    eax, eax, 1000
    xor     edx, edx
    mov     ecx, 60
    div     ecx
    mov     edi, eax                    ; ticks_ms
    mov     esi, ebp                    ; input_bits
    mov     edx, 150                    ; 150 ms per-frame APIC watchdog
    lea     rcx, [rel f160_res]
    call    sandbox_run_frame160

    mov     rax, [rel f160_res + SBR_REASON]
    cmp     rax, SB_REASON_FAULT
    je      .got_fault
    cmp     rax, SB_REASON_TIMEOUT
    je      .got_timeout
    cmp     rax, SB_REASON_ABORT
    je      .done_abort

    ; Clean frame exit: check RAX (0 = present frame, 1 = clean game-over/exit)
    mov     rax, [rel f160_res + SBR_RAX]
    cmp     rax, 1
    je      .done_app_exit
    cmp     rax, 0
    jne     .done_abi_err

    ; Present 160x120 -> 960x720 (6x integer scale!) on hardware LFB
    lea     rdi, [rel g_fb160_buf]
    call    fb_blit_160x120_6x

    ; Pace at ~60 Hz (16 ms)
    mov     rdi, 16000
    call    pit_delay_us

    inc     rbx
    jmp     .frame_lp

.done_app_exit:
    lea     rdi, [rel g_fb160_buf]
    call    fb_blit_160x120_6x
.done_ok:
    call    ps2_flush_keys
    mov     edi, 0x00123828
    mov     esi, 0x0055FFAA
    lea     rdx, [rel hud_ok160]
    call    fb_draw_hud_bar
    lea     rdi, [rel msg_r160_ok]
    call    serial_write_cstr
    mov     rdi, rbx
    call    serial_write_dec
    mov     al, 10
    call    serial_putc
    jmp     .ret

.done_abort:
    call    ps2_flush_keys
    mov     edi, 0x00222A3A
    mov     esi, 0x00AADDFF
    lea     rdx, [rel hud_abort160]
    call    fb_draw_hud_bar
    lea     rdi, [rel msg_r160_ab]
    call    serial_write_cstr
    mov     rdi, rbx
    call    serial_write_dec
    mov     al, 10
    call    serial_putc
    jmp     .ret

.done_abi_err:
    call    ps2_flush_keys
    mov     edi, 0x00663300
    mov     esi, 0x00FFCC55
    lea     rdx, [rel hud_abi160]
    call    fb_draw_hud_bar
    jmp     .ret

.got_fault:
    call    ps2_flush_keys
    ; Preserve last good frame on screen, flash red HUD + log exact fault!
    mov     edi, 0x008A1118
    mov     esi, 0x00FFFFFF
    lea     rdx, [rel hud_flt160]
    call    fb_draw_hud_bar
    lea     rdi, [rel f160_res]
    mov     rsi, rbx
    call    print_eval_fault
    jmp     .ret

.got_timeout:
    call    ps2_flush_keys
    mov     edi, 0x00553B00
    mov     esi, 0x00FFDD44
    lea     rdx, [rel hud_to160]
    call    fb_draw_hud_bar
    lea     rdi, [rel f160_res]
    mov     rsi, rbx
    call    print_eval_timeout
    jmp     .ret

.asm_err:
    lea     rdi, [rel msg_eval_asm]
    call    serial_write_cstr
    mov     edi, [rel g_uasm_err_line]
    call    serial_write_dec
    lea     rdi, [rel msg_eval_msg]
    call    serial_write_cstr
    mov     rdi, [rel g_uasm_err_msg]
    call    serial_write_cstr
    mov     al, 10
    call    serial_putc
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Fast Deterministic Tape Evaluator:
;   eval160 <n_frames> <blit01> <tape_hex>
;   <uasm source lines...>
;   END
; Executes up to 256 frames back-to-back at full KVM speed (no sleep!), checks
; faults/timeouts/ABI, computes FNV-1a hashes + nonbg + colors + frame diffs.
; ============================================================================
eval160_command:
    ; rdi = pointer right after "eval160 " in line_buf
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    ; Parse n_frames (1..256, default 60)
    call    skip_sp
    call    parse_dec_adv
    test    rax, rax
    jnz     .nf_ok
    mov     rax, 60
.nf_ok:
    cmp     rax, EVAL160_MAX_FRAMES
    jbe     .nf_cap
    mov     rax, EVAL160_MAX_FRAMES
.nf_cap:
    mov     [rel ev_n_frames], eax

    ; Parse blit flag (0 or 1)
    call    skip_sp
    call    parse_dec_adv
    mov     [rel ev_blit], eax

    ; Parse hex tape bytes (2 hex chars per frame -> ev_tape[0..255], default 0)
    call    skip_sp
    mov     rsi, rdi
    lea     rdi, [rel ev_tape]
    xor     eax, eax
    mov     ecx, EVAL160_MAX_FRAMES / 4
    rep     stosd

    lea     rdi, [rel ev_tape]
    xor     ecx, ecx
.tape_lp:
    cmp     ecx, EVAL160_MAX_FRAMES
    jae     .tape_done
    movzx   eax, byte [rsi]
    call    hex_val
    cmp     eax, -1
    je      .tape_done
    shl     eax, 4
    mov     edx, eax
    movzx   eax, byte [rsi + 1]
    call    hex_val
    cmp     eax, -1
    je      .tape_done
    or      eax, edx
    mov     [rdi + rcx], al
    add     rsi, 2
    inc     ecx
    jmp     .tape_lp
.tape_done:

    ; Signal ready for uasm lines & read until "END"
    lea     rdi, [rel msg_ev_ready]
    call    serial_write_cstr

    lea     r12, [rel ev_src_buf]
    xor     ebx, ebx
.rd_lp:
    lea     rdi, [rel ev_line_buf]
    mov     esi, 512
    call    read_serial_line_quiet
    cmp     rax, -1
    je      .rd_done
    ; Check "END"
    cmp     byte [rel ev_line_buf + 0], 'E'
    jne     .not_end
    cmp     byte [rel ev_line_buf + 1], 'N'
    jne     .not_end
    cmp     byte [rel ev_line_buf + 2], 'D'
    jne     .not_end
    cmp     byte [rel ev_line_buf + 3], 0
    je      .rd_done
.not_end:
    lea     rsi, [rel ev_line_buf]
.cpy_ch:
    mov     al, [rsi]
    test    al, al
    jz      .add_nl
    cmp     rbx, ASM_SRC_MAX - 2
    jae     .rd_lp
    mov     [r12 + rbx], al
    inc     rbx
    inc     rsi
    jmp     .cpy_ch
.add_nl:
    cmp     rbx, ASM_SRC_MAX - 2
    jae     .rd_lp
    mov     byte [r12 + rbx], 10
    inc     rbx
    jmp     .rd_lp
.rd_done:
    mov     byte [r12 + rbx], 0

    ; Assemble with uasm
    mov     rdi, r12
    mov     rsi, rbx
    lea     rdx, [rel g_user_code_buf]
    mov     rcx, USER_CODE_MAX
    call    uasm_assemble
    cmp     rax, 0
    jl      .ev_asm_err
    mov     [rel ev_code_bytes], eax

    ; Reset Arena & 160x120 FB cleanly
    call    sandbox_reset_160
    mov     qword [rel ev_h0], 0
    mov     qword [rel ev_h15], 0
    mov     qword [rel ev_h30], 0
    mov     qword [rel ev_hlast], 0
    mov     dword [rel ev_nonbg0], 0
    mov     dword [rel ev_nonbg_last], 0
    mov     dword [rel ev_colors], 0
    mov     dword [rel ev_diff015], 0
    mov     dword [rel ev_diff1530], 0
    mov     dword [rel ev_diff30last], 0
    mov     dword [rel ev_exit_flag], 0

    call    timer_ns
    mov     [rel ev_t0_ns], rax

    xor     ebx, ebx                    ; frame f = 0..n_frames-1
.ev_loop:
    cmp     ebx, [rel ev_n_frames]
    jae     .ev_finish

    ; ticks_ms = floor(f * 1000 / 60)
    mov     eax, ebx
    imul    eax, eax, 1000
    xor     edx, edx
    mov     ecx, 60
    div     ecx
    mov     edi, eax                    ; ticks_ms
    lea     r8,  [rel ev_tape]
    movzx   esi, byte [r8 + rbx]        ; input_bits from tape
    mov     edx, 100                    ; 100 ms per-frame APIC watchdog
    lea     rcx, [rel f160_res]
    call    sandbox_run_frame160

    mov     rax, [rel f160_res + SBR_REASON]
    cmp     rax, SB_REASON_FAULT
    je      .ev_fault
    cmp     rax, SB_REASON_TIMEOUT
    je      .ev_timeout

    ; Check RAX return code (0=present, 1=clean game exit, other=ABI err)
    mov     rax, [rel f160_res + SBR_RAX]
    cmp     rax, 1
    ja      .ev_abi_err
    mov     r14d, eax                   ; 0 or 1

    ; Snapshot checkpoints: frame 0, frame 15, frame 30
    test    ebx, ebx
    jnz     .chk_f15
    lea     rdi, [rel ev_nonbg0]
    lea     rsi, [rel ev_colors]
    call    fb160_hash_and_stats
    mov     [rel ev_h0], rax
    call    fb160_save_prev
    jmp     .after_snap

.chk_f15:
    cmp     ebx, 15
    jne     .chk_f30
    lea     rdi, [rel ev_tmp_nonbg]
    lea     rsi, [rel ev_tmp_cols]
    call    fb160_hash_and_stats
    mov     [rel ev_h15], rax
    call    fb160_diff_and_copy_prev
    mov     [rel ev_diff015], eax
    jmp     .after_snap

.chk_f30:
    cmp     ebx, 30
    jne     .after_snap
    lea     rdi, [rel ev_tmp_nonbg]
    lea     rsi, [rel ev_tmp_cols]
    call    fb160_hash_and_stats
    mov     [rel ev_h30], rax
    call    fb160_diff_and_copy_prev
    mov     [rel ev_diff1530], eax

.after_snap:
    inc     ebx
    cmp     r14d, 1
    jne     .ev_loop
    mov     dword [rel ev_exit_flag], 1

.ev_finish:
    ; Final frame stats & diff from last checkpoint
    lea     rdi, [rel ev_nonbg_last]
    lea     rsi, [rel ev_colors]
    call    fb160_hash_and_stats
    mov     [rel ev_hlast], rax
    call    fb160_diff_and_copy_prev
    mov     [rel ev_diff30last], eax

    ; Optional 6x blit to LFB for screenshot capture!
    cmp     dword [rel ev_blit], 0
    je      .no_blit
    mov     edi, 0x000A0E14
    call    fb_clear_app
    lea     rdi, [rel g_fb160_buf]
    call    fb_blit_160x120_6x
.no_blit:
    call    timer_ns
    sub     rax, [rel ev_t0_ns]
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx
    mov     r15, rax                    ; elapsed_ms

    ; Emit single machine-readable EVAL_OK line
    lea     rdi, [rel s_ev_ok]
    call    serial_write_cstr
    mov     edi, [rel g_uasm_n_insns]
    call    serial_write_dec
    lea     rdi, [rel s_ev_bytes]
    call    serial_write_cstr
    mov     edi, [rel ev_code_bytes]
    call    serial_write_dec
    lea     rdi, [rel s_ev_frames]
    call    serial_write_cstr
    mov     rdi, rbx
    call    serial_write_dec
    lea     rdi, [rel s_ev_exit]
    call    serial_write_cstr
    mov     edi, [rel ev_exit_flag]
    call    serial_write_dec
    lea     rdi, [rel s_ev_h0]
    call    serial_write_cstr
    mov     rdi, [rel ev_h0]
    call    serial_write_hex64
    lea     rdi, [rel s_ev_h15]
    call    serial_write_cstr
    mov     rdi, [rel ev_h15]
    call    serial_write_hex64
    lea     rdi, [rel s_ev_h30]
    call    serial_write_cstr
    mov     rdi, [rel ev_h30]
    call    serial_write_hex64
    lea     rdi, [rel s_ev_hlast]
    call    serial_write_cstr
    mov     rdi, [rel ev_hlast]
    call    serial_write_hex64
    lea     rdi, [rel s_ev_nb0]
    call    serial_write_cstr
    mov     edi, [rel ev_nonbg0]
    call    serial_write_dec
    lea     rdi, [rel s_ev_nbl]
    call    serial_write_cstr
    mov     edi, [rel ev_nonbg_last]
    call    serial_write_dec
    lea     rdi, [rel s_ev_cols]
    call    serial_write_cstr
    mov     edi, [rel ev_colors]
    call    serial_write_dec
    lea     rdi, [rel s_ev_d1]
    call    serial_write_cstr
    mov     edi, [rel ev_diff015]
    call    serial_write_dec
    lea     rdi, [rel s_ev_d2]
    call    serial_write_cstr
    mov     edi, [rel ev_diff1530]
    call    serial_write_dec
    lea     rdi, [rel s_ev_d3]
    call    serial_write_cstr
    mov     edi, [rel ev_diff30last]
    call    serial_write_dec
    lea     rdi, [rel s_ev_ms]
    call    serial_write_cstr
    mov     rdi, r15
    call    serial_write_dec
    mov     al, 10
    call    serial_putc
    jmp     .ev_ret

.ev_asm_err:
    lea     rdi, [rel msg_eval_asm]
    call    serial_write_cstr
    mov     edi, [rel g_uasm_err_line]
    call    serial_write_dec
    lea     rdi, [rel msg_eval_msg]
    call    serial_write_cstr
    mov     rdi, [rel g_uasm_err_msg]
    call    serial_write_cstr
    mov     al, 10
    call    serial_putc
    jmp     .ev_ret

.ev_fault:
    lea     rdi, [rel f160_res]
    mov     rsi, rbx
    call    print_eval_fault
    jmp     .ev_ret

.ev_timeout:
    lea     rdi, [rel f160_res]
    mov     rsi, rbx
    call    print_eval_timeout
    jmp     .ev_ret

.ev_abi_err:
    lea     rdi, [rel s_ev_abi]
    call    serial_write_cstr
    mov     rdi, [rel f160_res + SBR_RAX]
    call    serial_write_dec
    lea     rdi, [rel s_ev_frm]
    call    serial_write_cstr
    mov     rdi, rbx
    call    serial_write_dec
    mov     al, 10
    call    serial_putc

.ev_ret:
    call    ps2_flush_keys
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Structured Fault / Timeout Serial Printers + Fast Quiet Serial Line Reader
; ============================================================================
print_eval_fault:
    ; rdi = SandboxResult*, rsi = frame_idx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    lea     rdi, [rel s_ev_flt]
    call    serial_write_cstr
    mov     rdi, [r12 + SBR_VEC]
    call    serial_write_dec
    lea     rdi, [rel s_ev_rip]
    call    serial_write_cstr
    mov     rdi, [r12 + SBR_RIP]
    call    serial_write_hex64
    lea     rdi, [rel s_ev_ln]
    call    serial_write_cstr
    mov     rax, [r12 + SBR_RIP]
    sub     rax, USER_CODE_VA
    cmp     rax, USER_CODE_MAX
    jae     .ln0
    mov     rdi, rax
    call    uasm_lookup_line
    jmp     .pr_ln
.ln0:
    xor     eax, eax
.pr_ln:
    mov     edi, eax
    call    serial_write_dec
    lea     rdi, [rel s_ev_cr2]
    call    serial_write_cstr
    mov     rdi, [r12 + SBR_CR2]
    call    serial_write_hex64
    lea     rdi, [rel s_ev_err]
    call    serial_write_cstr
    mov     rdi, [r12 + SBR_ERR]
    call    serial_write_hex64
    lea     rdi, [rel s_ev_frm]
    call    serial_write_cstr
    mov     rdi, r13
    call    serial_write_dec
    mov     al, 10
    call    serial_putc
    pop     r13
    pop     r12
    ret

print_eval_timeout:
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    lea     rdi, [rel s_ev_to]
    call    serial_write_cstr
    mov     rdi, [r12 + SBR_RIP]
    call    serial_write_hex64
    lea     rdi, [rel s_ev_ln]
    call    serial_write_cstr
    mov     rax, [r12 + SBR_RIP]
    sub     rax, USER_CODE_VA
    cmp     rax, USER_CODE_MAX
    jae     .ln0
    mov     rdi, rax
    call    uasm_lookup_line
    jmp     .pr_ln
.ln0:
    xor     eax, eax
.pr_ln:
    mov     edi, eax
    call    serial_write_dec
    lea     rdi, [rel s_ev_frm]
    call    serial_write_cstr
    mov     rdi, r13
    call    serial_write_dec
    lea     rdi, [rel s_ev_ms]
    call    serial_write_cstr
    mov     rdi, [r12 + SBR_TICKS_MS]
    call    serial_write_dec
    mov     al, 10
    call    serial_putc
    pop     r13
    pop     r12
    ret

; Fast no-echo COM1 line reader (100x faster than FB-echoing console_readline!)
read_serial_line_quiet:
    ; rdi = buf, rsi = max_len -> rax = len
    push    rbx
    mov     r8, rdi
    lea     r9, [rsi - 1]
    xor     ebx, ebx
.poll:
    mov     dx, COM1_LSR
    in      al, dx
    test    al, 0x01
    jz      .poll
    mov     dx, COM1_PORT
    xor     eax, eax
    in      al, dx
    cmp     al, 13
    je      .poll                       ; skip CR
    cmp     al, 10
    je      .done
    cmp     rbx, r9
    jae     .poll
    mov     [r8 + rbx], al
    inc     rbx
    jmp     .poll
.done:
    mov     byte [r8 + rbx], 0
    mov     rax, rbx
    pop     rbx
    ret

skip_sp:
.lp:
    cmp     byte [rdi], ' '
    jne     .done
    inc     rdi
    jmp     .lp
.done:
    ret

parse_dec_adv:
    xor     eax, eax
.lp:
    movzx   edx, byte [rdi]
    cmp     dl, '0'
    jb      .done
    cmp     dl, '9'
    ja      .done
    imul    rax, rax, 10
    sub     edx, '0'
    add     rax, rdx
    inc     rdi
    jmp     .lp
.done:
    ret

hex_val:
    cmp     al, '0'
    jb      .bad
    cmp     al, '9'
    jbe     .d
    cmp     al, 'a'
    jb      .up
    cmp     al, 'f'
    jbe     .lo
    jmp     .bad
.up:
    cmp     al, 'A'
    jb      .bad
    cmp     al, 'F'
    ja      .bad
    sub     eax, 'A' - 10
    ret
.lo:
    sub     eax, 'a' - 10
    ret
.d:
    sub     eax, '0'
    ret
.bad:
    mov     eax, -1
    ret

; ============================================================================
; Strings & Buffers
; ============================================================================
section .rodata
msg_u160_ok:    db "[uasm160] assembled ", 0
msg_col_sp:     db ": ", 0
msg_b_ins:      db " bytes, ", 0
msg_ins_nl:     db " insns", 10, 0
msg_r160_ok:    db "[run160] OK frames=", 0
msg_r160_ab:    db "[run160] ABORT frames=", 0
msg_ev_ready:   db "EVAL_READY", 10, 0
msg_eval_asm:   db "EVAL_ERR asm line=", 0
msg_eval_msg:   db " msg=", 0
s_ev_abi:       db "EVAL_ERR abi_exit=", 0
s_ev_flt:       db "EVAL_FAULT vec=", 0
s_ev_to:        db "EVAL_TIMEOUT rip=0x", 0
s_ev_rip:       db " rip=0x", 0
s_ev_ln:        db " line=", 0
s_ev_cr2:       db " cr2=0x", 0
s_ev_err:       db " err=0x", 0
s_ev_frm:       db " frame=", 0
s_ev_ok:        db "EVAL_OK insns=", 0
s_ev_bytes:     db " bytes=", 0
s_ev_frames:    db " frames=", 0
s_ev_exit:      db " exit=", 0
s_ev_h0:        db " h0=", 0
s_ev_h15:       db " h15=", 0
s_ev_h30:       db " h30=", 0
s_ev_hlast:     db " hlast=", 0
s_ev_nb0:       db " nonbg0=", 0
s_ev_nbl:       db " nonbg_last=", 0
s_ev_cols:      db " colors=", 0
s_ev_d1:        db " diff015=", 0
s_ev_d2:        db " diff1530=", 0
s_ev_d3:        db " diff30last=", 0
s_ev_ms:        db " ms=", 0

hud_run160:     db "RUNNING [Ring 3 | 160x120 -> 6x 960x720] | 5-primitive bare ABI | ESC/Q = abort", 0
hud_ok160:      db "FRAME160 EXIT OK -> kernel alive, shell ready", 0
hud_abort160:   db "FRAME160 ABORT (ESC/Q) -> kernel alive, shell ready", 0
hud_abi160:     db "FRAME160 ABI ERR (eax not 0 or 1) -> caught, kernel alive", 0
hud_flt160:     db "FRAME160 FAULT (#PF/#UD/#DE) -> last good frame preserved, see serial!", 0
hud_to160:      db "FRAME160 TIMEOUT (>150 ms/frame) -> preempted by APIC timer, kernel alive!", 0

section .bss
alignb 8
f160_res:       resb SBR_SIZE
ev_t0_ns:       resq 1
ev_h0:          resq 1
ev_h15:         resq 1
ev_h30:         resq 1
ev_hlast:       resq 1
ev_n_frames:    resd 1
ev_blit:        resd 1
ev_code_bytes:  resd 1
ev_nonbg0:      resd 1
ev_nonbg_last:  resd 1
ev_colors:      resd 1
ev_diff015:     resd 1
ev_diff1530:    resd 1
ev_diff30last:  resd 1
ev_exit_flag:   resd 1
ev_tmp_nonbg:   resd 1
ev_tmp_cols:    resd 1
uniq_colors:    resd 64
ev_tape:        resb EVAL160_MAX_FRAMES
ev_line_buf:    resb 512
ev_src_buf:     resb ASM_SRC_MAX
alignb 16
g_fb160_prev:   resb FB160_BYTES
