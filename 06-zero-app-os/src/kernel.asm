; ============================================================================
; src/kernel.asm — Zero-App Ephemeral OS Kernel Shell, HUD Diagnostics & Tests
; Pure x86-64 NASM Assembly (Stage 1)
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern g_mb_magic
extern g_mb_info
extern g_lfb_phys
extern g_apic_base
extern g_tsc_mhz
extern g_user_code_buf
extern g_abi_page

extern serial_init
extern serial_putc
extern serial_write_cstr
extern serial_write_hex64
extern serial_write_dec
extern fb_init
extern fb_clear_app
extern fb_draw_hud_bar
extern fb_console_clear
extern fb_console_set_fg
extern console_putc
extern console_write_cstr
extern console_write_hex64
extern console_write_dec
extern console_readline
extern console_readline_checked
extern pic_remap_and_mask
extern timer_init
extern timer_ns
extern apic_timer_init
extern ps2_init
extern ps2_flush_keys
extern qemu_shutdown

extern sandbox_init
extern sandbox_run

extern uasm_assemble
extern uasm_lookup_line
extern g_uasm_err_line
extern g_uasm_err_msg
extern g_uasm_n_labels
extern g_uasm_n_insns

extern demo_mouse_src
extern demo_mouse_len
extern demo_mouse_frame_src
extern demo_mouse_frame_len
extern demo_pf_src
extern demo_pf_len
extern demo_hang_src
extern demo_hang_len
extern demo_ud_src
extern demo_ud_len
extern demo_de_src
extern demo_de_len
extern demo_ro_abi_src
extern demo_ro_abi_len
extern demo_sand_src
extern demo_sand_len
extern demo_snake_src
extern demo_snake_len
extern demo_arkanoid_src
extern demo_arkanoid_len
extern demo_mandelbrot_src
extern demo_mandelbrot_len
extern demo160_sand_src
extern demo160_sand_len
extern demo160_snake_src
extern demo160_snake_len
extern demo160_arkanoid_src
extern demo160_arkanoid_len
extern demo160_mandelbrot_src
extern demo160_mandelbrot_len
extern run160_program
extern eval160_command
extern zapp_ai_init
extern zapp_ai_handle_line
extern zapp_ai_cmd_repairtest
extern zapp_ai_cmd_gentest

global kernel_main

section .text

; ============================================================================
; Kernel Entry
; ============================================================================
kernel_main:
    ; 1. Serial COM1 first for immediate boot telemetry
    call    serial_init

    ; 2. Remap & mask legacy 8259 PIC (so no stray vectors hit 0..31)
    call    pic_remap_and_mask

    ; 3. Initialize 1024x768x32bpp Bochs VGA Linear Framebuffer
    call    fb_init

    ; 4. Calibrate RDTSC + PIT Ch2 and arm 1000 Hz Local APIC Timer
    call    timer_init
    call    apic_timer_init

    ; 5. Initialize PS/2 Keyboard & Auxiliary Mouse
    call    ps2_init

    ; 6. Build 4 KiB Ring 3 Sandbox Page Tables & ABI page
    call    sandbox_init

    ; 7. Draw initial green HUD bar
    mov     edi, 0x00123828             ; dark emerald bg
    mov     esi, 0x0055FFAA             ; neon mint fg
    lea     rdx, [rel hud_ready_msg]
    call    fb_draw_hud_bar

    ; 8. Print boot banner to COM1 + FB console
    call    fb_console_clear
    mov     edi, 0x0055FFAA
    call    fb_console_set_fg
    lea     rdi, [rel msg_banner]
    call    console_write_cstr

    mov     edi, 0x00D8E2F0
    call    fb_console_set_fg
    lea     rdi, [rel msg_lfb]
    call    console_write_cstr
    mov     rdi, [rel g_lfb_phys]
    call    console_write_hex64
    lea     rdi, [rel msg_apic]
    call    console_write_cstr
    mov     rdi, [rel g_apic_base]
    call    console_write_hex64
    lea     rdi, [rel msg_tsc]
    call    console_write_cstr
    mov     rdi, [rel g_tsc_mhz]
    call    console_write_dec
    lea     rdi, [rel msg_mhz_nl]
    call    console_write_cstr

    ; Initialize Stage 3 Bare-Metal MiniCPM5-2B + SMP AVX2 worker pool (if model attached)
    call    zapp_ai_init

    ; Check Multiboot cmdline for autorun=selftest / mouse / repairtest / gentest / shutdown=1
    call    parse_mb_cmdline

    cmp     dword [rel g_autorun_mode], 1
    jne     .chk_autorun_mouse
    call    cmd_selftest
    cmp     dword [rel g_auto_shutdown], 0
    jne     .do_shutdown
    jmp     .shell_loop

.chk_autorun_repair:
    cmp     dword [rel g_autorun_mode], 3
    jne     .chk_autorun_gen
    call    zapp_ai_cmd_repairtest
    cmp     dword [rel g_auto_shutdown], 0
    jne     .do_shutdown
    jmp     .shell_loop

.chk_autorun_gen:
    cmp     dword [rel g_autorun_mode], 4
    jne     .chk_autorun_mouse
    xor     edi, edi
    call    zapp_ai_cmd_gentest
    cmp     dword [rel g_auto_shutdown], 0
    jne     .do_shutdown
    jmp     .shell_loop

.chk_autorun_mouse:
    cmp     dword [rel g_autorun_mode], 2
    jne     .shell_loop
    lea     rdi, [rel demo_mouse_src]
    mov     rsi, demo_mouse_len
    mov     rdx, [rel g_autorun_timeout]
    lea     rcx, [rel name_mouse]
    call    assemble_and_run
    cmp     dword [rel g_auto_shutdown], 0
    jne     .do_shutdown

; ============================================================================
; Interactive Shell (`zero-app>`)
; ============================================================================
.shell_loop:
    mov     edi, 0x0066CCFF
    call    fb_console_set_fg
    lea     rdi, [rel msg_prompt]
    call    console_write_cstr
    mov     edi, 0x00E8EEF8
    call    fb_console_set_fg

    lea     rdi, [rel line_buf]
    mov     esi, SHELL_LINE_BUF_SIZE
    call    console_readline_checked
    cmp     rax, -1
    je      .do_shutdown
    cmp     rax, CONSOLE_LINE_TOO_LONG
    je      .line_too_long
    test    rax, rax
    jz      .shell_loop

    ; Dispatch command
    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_help]
    call    str_eq
    test    eax, eax
    jnz     .do_help

    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_selftest]
    call    str_eq
    test    eax, eax
    jnz     .do_selftest

    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_halt]
    call    str_eq
    test    eax, eax
    jnz     .do_shutdown

    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_clear]
    call    str_eq
    test    eax, eax
    jnz     .do_clear

    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_asm]
    call    str_eq
    test    eax, eax
    jnz     .do_asm_mode

    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_mouse]
    call    str_command
    test    eax, eax
    jnz     .do_run_mouse

    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_pf]
    call    str_eq
    test    eax, eax
    jnz     .do_run_pf

    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_hang]
    call    str_command
    test    eax, eax
    jnz     .do_run_hang

    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_ud]
    call    str_eq
    test    eax, eax
    jnz     .do_run_ud

    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_de]
    call    str_eq
    test    eax, eax
    jnz     .do_run_de

    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_ro]
    call    str_eq
    test    eax, eax
    jnz     .do_run_ro

    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_sand]
    call    str_command
    test    eax, eax
    jnz     .do_run_sand

    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_snake]
    call    str_command
    test    eax, eax
    jnz     .do_run_snake

    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_arkanoid]
    call    str_command
    test    eax, eax
    jnz     .do_run_arkanoid

    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_mandelbrot]
    call    str_command
    test    eax, eax
    jnz     .do_run_mandelbrot

    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_eval160]
    call    str_command
    test    eax, eax
    jnz     .do_eval160

    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_r160_sand]
    call    str_command
    test    eax, eax
    jnz     .do_r160_sand

    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_r160_snake]
    call    str_command
    test    eax, eax
    jnz     .do_r160_snake

    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_r160_ark]
    call    str_command
    test    eax, eax
    jnz     .do_r160_ark

    lea     rdi, [rel line_buf]
    lea     rsi, [rel cmd_str_r160_mand]
    call    str_command
    test    eax, eax
    jnz     .do_r160_mand

    lea     rdi, [rel line_buf]
    call    zapp_ai_handle_line
    test    eax, eax
    jnz     .shell_loop

    lea     rdi, [rel msg_unknown_cmd]
    call    console_write_cstr
    jmp     .shell_loop

.do_help:
    lea     rdi, [rel msg_help]
    call    console_write_cstr
    jmp     .shell_loop

.do_clear:
    call    fb_console_clear
    jmp     .shell_loop

.do_selftest:
    call    cmd_selftest
    jmp     .shell_loop

.do_run_mouse:
    ; Optional timeout in ms after "run mouse "
    lea     rdi, [rel line_buf + 9]
    call    parse_opt_u64               ; returns 0 if none (unlimited until ESC/q)
    mov     rdx, rax
    lea     rdi, [rel demo_mouse_src]
    mov     rsi, demo_mouse_len
    lea     rcx, [rel name_mouse]
    call    assemble_and_run
    jmp     .shell_loop

.do_run_pf:
    lea     rdi, [rel demo_pf_src]
    mov     rsi, demo_pf_len
    mov     rdx, 2000
    lea     rcx, [rel name_pf]
    call    assemble_and_run
    jmp     .shell_loop

.do_run_hang:
    lea     rdi, [rel line_buf + 8]
    call    parse_opt_u64
    test    rax, rax
    jnz     .hang_got_to
    mov     rax, 500                    ; default 500 ms timeout
.hang_got_to:
    mov     rdx, rax
    lea     rdi, [rel demo_hang_src]
    mov     rsi, demo_hang_len
    lea     rcx, [rel name_hang]
    call    assemble_and_run
    jmp     .shell_loop

.do_run_ud:
    lea     rdi, [rel demo_ud_src]
    mov     rsi, demo_ud_len
    mov     rdx, 2000
    lea     rcx, [rel name_ud]
    call    assemble_and_run
    jmp     .shell_loop

.do_run_de:
    lea     rdi, [rel demo_de_src]
    mov     rsi, demo_de_len
    mov     rdx, 2000
    lea     rcx, [rel name_de]
    call    assemble_and_run
    jmp     .shell_loop

.do_run_ro:
    lea     rdi, [rel demo_ro_abi_src]
    mov     rsi, demo_ro_abi_len
    mov     rdx, 2000
    lea     rcx, [rel name_ro]
    call    assemble_and_run
    jmp     .shell_loop

.do_run_sand:
    lea     rdi, [rel line_buf + 8]
    call    parse_opt_u64
    mov     rdx, rax
    lea     rdi, [rel demo_sand_src]
    mov     rsi, demo_sand_len
    lea     rcx, [rel name_sand]
    call    assemble_and_run
    jmp     .shell_loop

.do_run_snake:
    lea     rdi, [rel line_buf + 9]
    call    parse_opt_u64
    mov     rdx, rax
    lea     rdi, [rel demo_snake_src]
    mov     rsi, demo_snake_len
    lea     rcx, [rel name_snake]
    call    assemble_and_run
    jmp     .shell_loop

.do_run_arkanoid:
    lea     rdi, [rel line_buf + 12]
    call    parse_opt_u64
    mov     rdx, rax
    lea     rdi, [rel demo_arkanoid_src]
    mov     rsi, demo_arkanoid_len
    lea     rcx, [rel name_arkanoid]
    call    assemble_and_run
    jmp     .shell_loop

.do_run_mandelbrot:
    lea     rdi, [rel line_buf + 14]
    call    parse_opt_u64
    mov     rdx, rax
    lea     rdi, [rel demo_mandelbrot_src]
    mov     rsi, demo_mandelbrot_len
    lea     rcx, [rel name_mandelbrot]
    call    assemble_and_run
    jmp     .shell_loop

.do_eval160:
    lea     rdi, [rel line_buf + 7]
    call    eval160_command
    jmp     .shell_loop

.do_r160_sand:
    lea     rdi, [rel line_buf + 11]
    call    parse_opt_u64
    mov     rdx, rax
    lea     rdi, [rel demo160_sand_src]
    mov     rsi, demo160_sand_len
    lea     rcx, [rel name_sand]
    call    run160_program
    jmp     .shell_loop

.do_r160_snake:
    lea     rdi, [rel line_buf + 12]
    call    parse_opt_u64
    mov     rdx, rax
    lea     rdi, [rel demo160_snake_src]
    mov     rsi, demo160_snake_len
    lea     rcx, [rel name_snake]
    call    run160_program
    jmp     .shell_loop

.do_r160_ark:
    lea     rdi, [rel line_buf + 15]
    call    parse_opt_u64
    mov     rdx, rax
    lea     rdi, [rel demo160_arkanoid_src]
    mov     rsi, demo160_arkanoid_len
    lea     rcx, [rel name_arkanoid]
    call    run160_program
    jmp     .shell_loop

.do_r160_mand:
    lea     rdi, [rel line_buf + 17]
    call    parse_opt_u64
    mov     rdx, rax
    lea     rdi, [rel demo160_mandelbrot_src]
    mov     rsi, demo160_mandelbrot_len
    lea     rcx, [rel name_mandelbrot]
    call    run160_program
    jmp     .shell_loop

.do_asm_mode:
    call    cmd_live_asm
    jmp     .shell_loop

.line_too_long:
    lea     rdi, [rel msg_line_too_long]
    call    console_write_cstr
    jmp     .shell_loop

.do_shutdown:
    lea     rdi, [rel msg_shutdown]
    call    console_write_cstr
    call    qemu_shutdown
    ret

; ============================================================================
; Live Micro-ASM Input Mode (`asm` ... `END`)
; ============================================================================
cmd_live_asm:
    push    rbx
    push    r12
    lea     rdi, [rel msg_asm_enter]
    call    console_write_cstr

    lea     r12, [rel asm_src_buf]
    xor     ebx, ebx                    ; total len
.rd_lp:
    lea     rdi, [rel line_buf]
    mov     esi, LINE_BUF_SIZE
    call    console_readline
    cmp     rax, -1
    je      .run_now
    ; Check "END" or "end"
    lea     rdi, [rel line_buf]
    lea     rsi, [rel kw_END_up]
    call    str_eq
    test    eax, eax
    jnz     .run_now
    lea     rdi, [rel line_buf]
    lea     rsi, [rel kw_END_lo]
    call    str_eq
    test    eax, eax
    jnz     .run_now

    ; Append line_buf + '\n' to asm_src_buf
    lea     rsi, [rel line_buf]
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

.run_now:
    mov     byte [r12 + rbx], 0
    mov     rdi, r12
    mov     rsi, rbx
    mov     rdx, 3000                   ; 3s safety timeout
    lea     rcx, [rel name_custom]
    call    assemble_and_run
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Built-in Automated Selftest (verifies uasm + #PF + RO-ABI #PF + #UD + #DE +
; APIC timer timeout preemption + mouse_box Ring 3 framebuffer rendering!)
; ============================================================================
cmd_selftest:
    push    rbx
    xor     ebx, ebx                    ; pass count

    lea     rdi, [rel msg_st_hdr]
    call    console_write_cstr

    ; Test 1: #PF on unmapped/supervisor 0xDEADBEEF
    lea     rdi, [rel demo_pf_src]
    mov     rsi, demo_pf_len
    mov     rdx, 1000
    lea     rcx, [rel name_pf]
    call    assemble_and_run
    cmp     qword [rel g_last_res + SBR_REASON], SB_REASON_FAULT
    jne     .t1_fail
    cmp     qword [rel g_last_res + SBR_VEC], 14
    jne     .t1_fail
    mov     rax, 0xDEADBEEF
    cmp     [rel g_last_res + SBR_CR2], rax
    jne     .t1_fail
    inc     ebx
    lea     rdi, [rel msg_st_t1_ok]
    call    console_write_cstr
    jmp     .t2
.t1_fail:
    lea     rdi, [rel msg_st_t1_fail]
    call    console_write_cstr

.t2:
    ; Test 2: #PF Write-Protection on Read-Only ABI Page (0x10000000)
    lea     rdi, [rel demo_ro_abi_src]
    mov     rsi, demo_ro_abi_len
    mov     rdx, 1000
    lea     rcx, [rel name_ro]
    call    assemble_and_run
    cmp     qword [rel g_last_res + SBR_REASON], SB_REASON_FAULT
    jne     .t2_fail
    cmp     qword [rel g_last_res + SBR_VEC], 14
    jne     .t2_fail
    mov     rax, USER_ABI_VA
    cmp     [rel g_last_res + SBR_CR2], rax
    jne     .t2_fail
    inc     ebx
    lea     rdi, [rel msg_st_t2_ok]
    call    console_write_cstr
    jmp     .t3
.t2_fail:
    lea     rdi, [rel msg_st_t2_fail]
    call    console_write_cstr

.t3:
    ; Test 3: #UD (Invalid Opcode)
    lea     rdi, [rel demo_ud_src]
    mov     rsi, demo_ud_len
    mov     rdx, 1000
    lea     rcx, [rel name_ud]
    call    assemble_and_run
    cmp     qword [rel g_last_res + SBR_REASON], SB_REASON_FAULT
    jne     .t3_fail
    cmp     qword [rel g_last_res + SBR_VEC], 6
    jne     .t3_fail
    inc     ebx
    lea     rdi, [rel msg_st_t3_ok]
    call    console_write_cstr
    jmp     .t4
.t3_fail:
    lea     rdi, [rel msg_st_t3_fail]
    call    console_write_cstr

.t4:
    ; Test 4: #DE (Divide by Zero)
    lea     rdi, [rel demo_de_src]
    mov     rsi, demo_de_len
    mov     rdx, 1000
    lea     rcx, [rel name_de]
    call    assemble_and_run
    cmp     qword [rel g_last_res + SBR_REASON], SB_REASON_FAULT
    jne     .t4_fail
    cmp     qword [rel g_last_res + SBR_VEC], 0
    jne     .t4_fail
    inc     ebx
    lea     rdi, [rel msg_st_t4_ok]
    call    console_write_cstr
    jmp     .t5
.t4_fail:
    lea     rdi, [rel msg_st_t4_fail]
    call    console_write_cstr

.t5:
    ; Test 5: APIC Timer Preemption on Infinite Loop (150 ms)
    lea     rdi, [rel demo_hang_src]
    mov     rsi, demo_hang_len
    mov     rdx, 150
    lea     rcx, [rel name_hang]
    call    assemble_and_run
    cmp     qword [rel g_last_res + SBR_REASON], SB_REASON_TIMEOUT
    jne     .t5_fail
    inc     ebx
    lea     rdi, [rel msg_st_t5_ok]
    call    console_write_cstr
    jmp     .t6
.t5_fail:
    lea     rdi, [rel msg_st_t5_fail]
    call    console_write_cstr

.t6:
    ; Test 6: Draw a complete mouse frame before checking the white center dot.
    lea     rdi, [rel demo_mouse_frame_src]
    mov     rsi, demo_mouse_frame_len
    mov     rdx, 2000
    lea     rcx, [rel name_mouse]
    call    assemble_and_run
    cmp     qword [rel g_last_res + SBR_REASON], SB_REASON_EXIT
    jne     .t6_fail
    cmp     qword [rel g_last_res + SBR_EXIT_CODE], 0
    jne     .t6_fail
    ; Verify pixel at (512, 368) on app canvas (screen row 32+368=400, col 512) is 0x00FFFFFF!
    mov     rax, [rel g_lfb_phys]
    mov     ecx, (HUD_ROWS + 368) * FB_STRIDE + 512 * 4
    mov     edx, [rax + rcx]
    cmp     edx, 0x00FFFFFF
    jne     .t6_fail
    inc     ebx
    lea     rdi, [rel msg_st_t6_ok]
    call    console_write_cstr
    jmp     .st_summary
.t6_fail:
    lea     rdi, [rel msg_st_t6_fail]
    call    console_write_cstr

.st_summary:
    lea     rdi, [rel msg_st_done]
    call    console_write_cstr
    mov     rdi, rbx
    call    console_write_dec
    lea     rdi, [rel msg_st_of6]
    call    console_write_cstr
    pop     rbx
    ret

; ============================================================================
; Assemble source with uasm, run in Ring 3 sandbox, render HUD & serial report
; void assemble_and_run(src in rdi, len in rsi, timeout_ms in rdx, name in rcx)
; ============================================================================
assemble_and_run:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdx                    ; timeout_ms
    mov     r13, rcx                    ; app name

    ; Assemble into g_user_code_buf
    lea     rdx, [rel g_user_code_buf]
    mov     rcx, USER_CODE_MAX
    call    uasm_assemble
    cmp     rax, 0
    jl      .asm_err
    mov     r14, rax                    ; code_len

    ; Log assembly success
    lea     rdi, [rel msg_uasm_ok]
    call    serial_write_cstr
    mov     rdi, r13
    call    serial_write_cstr
    lea     rdi, [rel msg_bytes]
    call    serial_write_cstr
    mov     rdi, r14
    call    serial_write_dec
    lea     rdi, [rel msg_insns]
    call    serial_write_cstr
    mov     edi, [rel g_uasm_n_insns]
    call    serial_write_dec
    lea     rdi, [rel msg_nl]
    call    serial_write_cstr

    ; Update HUD bar to RUNNING (blue)
    lea     rdi, [rel hud_buf]
    lea     rsi, [rel hud_run_pfx]
    call    buf_cpy
    mov     rsi, r13
    call    buf_cpy
    lea     rsi, [rel hud_run_sfx]
    call    buf_cpy
    mov     byte [rdi], 0
    mov     edi, 0x00142848
    mov     esi, 0x0066CCFF
    lea     rdx, [rel hud_buf]
    call    fb_draw_hud_bar

    ; Execute in Ring 3 hardware sandbox!
    mov     rdi, r14
    mov     rsi, r12
    lea     rdx, [rel g_last_res]
    call    sandbox_run
    call    ps2_flush_keys

    ; Render diagnostic result to HUD bar AND COM1 serial
    call    report_sandbox_result
    jmp     .ret

.asm_err:
    ; Build orange HUD banner: ASM ERR line N: <msg>
    lea     rdi, [rel hud_buf]
    lea     rsi, [rel msg_asm_err_hud]
    call    buf_cpy
    mov     esi, [rel g_uasm_err_line]
    call    buf_u64_dec
    lea     rsi, [rel msg_colon_sp]
    call    buf_cpy
    mov     rsi, [rel g_uasm_err_msg]
    call    buf_cpy
    mov     byte [rdi], 0

    mov     edi, 0x00663300
    mov     esi, 0x00FFCC55
    lea     rdx, [rel hud_buf]
    call    fb_draw_hud_bar

    lea     rdi, [rel hud_buf]
    call    console_write_cstr
    mov     edi, 10
    call    console_putc
.ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Format & Render SandboxResult to Supervisor HUD Bar + COM1 Serial
; ============================================================================
report_sandbox_result:
    push    rbx
    push    r12
    lea     r12, [rel g_last_res]
    mov     rax, [r12 + SBR_REASON]

    cmp     rax, SB_REASON_FAULT
    je      .is_fault
    cmp     rax, SB_REASON_TIMEOUT
    je      .is_timeout
    cmp     rax, SB_REASON_ABORT
    je      .is_abort

    ; --- Clean EXIT ---
    lea     rdi, [rel hud_buf]
    lea     rsi, [rel msg_exit_hud]
    call    buf_cpy
    mov     rsi, [r12 + SBR_EXIT_CODE]
    call    buf_u64_dec
    lea     rsi, [rel msg_ticks_hud]
    call    buf_cpy
    mov     rsi, [r12 + SBR_TICKS_MS]
    call    buf_u64_dec
    lea     rsi, [rel msg_ms_ok]
    call    buf_cpy
    mov     byte [rdi], 0

    mov     edi, 0x00123828
    mov     esi, 0x0055FFAA
    lea     rdx, [rel hud_buf]
    call    fb_draw_hud_bar
    jmp     .log_serial

.is_timeout:
    ; --- APIC Timer Preemption ---
    lea     rdi, [rel hud_buf]
    lea     rsi, [rel msg_to_hud]
    call    buf_cpy
    mov     rsi, [r12 + SBR_TICKS_MS]
    call    buf_u64_dec
    lea     rsi, [rel msg_at_rip]
    call    buf_cpy
    mov     rsi, [r12 + SBR_RIP]
    call    buf_u64_hex
    mov     byte [rdi], 0
    mov     rbx, rdi                    ; save hud cursor
    ; Lookup source line
    mov     rdi, [r12 + SBR_RIP]
    sub     rdi, USER_CODE_VA
    call    uasm_lookup_line
    mov     rdi, rbx
    test    eax, eax
    jz      .to_no_ln
    push    rax
    lea     rsi, [rel msg_line_pfx]
    call    buf_cpy
    pop     rsi
    call    buf_u64_dec
    mov     byte [rdi], ')'
    inc     rdi
.to_no_ln:
    lea     rsi, [rel msg_to_tail]
    call    buf_cpy
    mov     byte [rdi], 0

    mov     edi, 0x00553B00
    mov     esi, 0x00FFDD44
    lea     rdx, [rel hud_buf]
    call    fb_draw_hud_bar
    jmp     .log_serial

.is_abort:
    lea     rdi, [rel hud_buf]
    lea     rsi, [rel msg_abort_hud]
    call    buf_cpy
    mov     rsi, [r12 + SBR_TICKS_MS]
    call    buf_u64_dec
    lea     rsi, [rel msg_ms_ok]
    call    buf_cpy
    mov     byte [rdi], 0

    mov     edi, 0x00222A3A
    mov     esi, 0x00AADDFF
    lea     rdx, [rel hud_buf]
    call    fb_draw_hud_bar
    jmp     .log_serial

.is_fault:
    ; --- Hardware CPU Exception Caught (#PF / #UD / #DE / #GP / ...) ---
    lea     rdi, [rel hud_buf]
    mov     rax, [r12 + SBR_VEC]
    cmp     rax, 14
    je      .v_pf
    cmp     rax, 6
    je      .v_ud
    cmp     rax, 0
    je      .v_de
    cmp     rax, 13
    je      .v_gp
    lea     rsi, [rel msg_exc_gen]
    call    buf_cpy
    mov     rsi, rax
    call    buf_u64_dec
    jmp     .v_after_name
.v_pf:
    lea     rsi, [rel msg_v_pf]
    call    buf_cpy
    jmp     .v_after_name
.v_ud:
    lea     rsi, [rel msg_v_ud]
    call    buf_cpy
    jmp     .v_after_name
.v_de:
    lea     rsi, [rel msg_v_de]
    call    buf_cpy
    jmp     .v_after_name
.v_gp:
    lea     rsi, [rel msg_v_gp]
    call    buf_cpy

.v_after_name:
    lea     rsi, [rel msg_at_0x]
    call    buf_cpy
    mov     rsi, [r12 + SBR_RIP]
    call    buf_u64_hex

    ; Resolve source line number if RIP in user code range
    mov     rbx, rdi                    ; save hud cursor
    mov     rax, [r12 + SBR_RIP]
    cmp     rax, USER_CODE_VA
    jb      .no_ln
    sub     rax, USER_CODE_VA
    cmp     rax, USER_CODE_MAX
    jae     .no_ln
    mov     rdi, rax
    call    uasm_lookup_line
    mov     rdi, rbx
    test    eax, eax
    jz      .no_ln
    push    rax
    lea     rsi, [rel msg_line_pfx]
    call    buf_cpy
    pop     rsi
    call    buf_u64_dec
    mov     byte [rdi], ')'
    inc     rdi
.no_ln:
    ; If #PF, print CR2 and ERR
    cmp     qword [r12 + SBR_VEC], 14
    jne     .fault_tail
    lea     rsi, [rel msg_cr2_pfx]
    call    buf_cpy
    mov     rsi, [r12 + SBR_CR2]
    call    buf_u64_hex
    lea     rsi, [rel msg_err_pfx]
    call    buf_cpy
    mov     rsi, [r12 + SBR_ERR]
    call    buf_u64_hex

.fault_tail:
    lea     rsi, [rel msg_caught_tail]
    call    buf_cpy
    mov     byte [rdi], 0

    ; Red alert HUD banner!
    mov     edi, 0x008A1118
    mov     esi, 0x00FFFFFF
    lea     rdx, [rel hud_buf]
    call    fb_draw_hud_bar

.log_serial:
    lea     rdi, [rel msg_sb_tag]
    call    serial_write_cstr
    lea     rdi, [rel hud_buf]
    call    serial_write_cstr
    mov     al, 10
    call    serial_putc

    pop     r12
    pop     rbx
    ret

; ============================================================================
; String & Formatting Helpers
; ============================================================================
buf_cpy:
    ; rdi = dst, rsi = src -> returns advanced rdi
.lp:
    mov     al, [rsi]
    test    al, al
    jz      .done
    mov     [rdi], al
    inc     rdi
    inc     rsi
    jmp     .lp
.done:
    ret

buf_end:
.lp:
    cmp     byte [rdi], 0
    je      .done
    inc     rdi
    jmp     .lp
.done:
    ret

buf_u64_dec:
    ; rdi = dst, rsi = val -> returns advanced rdi
    push    rbx
    sub     rsp, 32
    mov     rax, rsi
    lea     rbx, [rsp + 31]
    mov     byte [rbx], 0
    test    rax, rax
    jnz     .lp
    dec     rbx
    mov     byte [rbx], '0'
    jmp     .cpy
.lp:
    test    rax, rax
    jz      .cpy
    xor     edx, edx
    mov     rcx, 10
    div     rcx
    add     dl, '0'
    dec     rbx
    mov     [rbx], dl
    jmp     .lp
.cpy:
    mov     rsi, rbx
    call    buf_cpy
    add     rsp, 32
    pop     rbx
    ret

buf_u64_hex:
    ; rdi = dst, rsi = val -> compact hex (min 8 digits if <=32-bit, else 16)
    push    rbx
    mov     rax, rsi
    mov     ecx, 28
    mov     rdx, rax
    shr     rdx, 32
    test    rdx, rdx
    jz      .lp
    mov     ecx, 60
.lp:
    mov     rdx, rax
    shr     rdx, cl
    and     edx, 0x0F
    lea     rbx, [rel hex_tbl]
    mov     dl, [rbx + rdx]
    mov     [rdi], dl
    inc     rdi
    sub     ecx, 4
    jns     .lp
    pop     rbx
    ret

str_eq:
.lp:
    mov     al, [rdi]
    mov     dl, [rsi]
    cmp     al, dl
    jne     .no
    test    al, al
    jz      .yes
    inc     rdi
    inc     rsi
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

str_startswith:
.lp:
    mov     dl, [rsi]
    test    dl, dl
    jz      .yes
    cmp     [rdi], dl
    jne     .no
    inc     rdi
    inc     rsi
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret


; A shell command with optional arguments ends at NUL or a space.
; Keep str_startswith for boot options that include an argument prefix.
str_command:
    call    str_startswith
    test    eax, eax
    jz      .done
    cmp     byte [rdi], 0
    je      .done
    cmp     byte [rdi], ' '
    je      .done
    xor     eax, eax
.done:
    ret

; uint64 parse_opt_u64(const char *s in rdi) -> 0 if none/empty
parse_opt_u64:
    xor     eax, eax
.skip:
    movzx   edx, byte [rdi]
    cmp     dl, ' '
    jne     .dig
    inc     rdi
    jmp     .skip
.dig:
    movzx   edx, byte [rdi]
    cmp     dl, '0'
    jb      .done
    cmp     dl, '9'
    ja      .done
    imul    rax, rax, 10
    sub     edx, '0'
    add     rax, rdx
    inc     rdi
    jmp     .dig
.done:
    ret

; Parse Multiboot 1 cmdline for autorun=selftest | autorun=mouse | timeout=N | shutdown=1
parse_mb_cmdline:
    mov     dword [rel g_autorun_mode], 0
    mov     dword [rel g_auto_shutdown], 0
    mov     qword [rel g_autorun_timeout], 0

    cmp     dword [rel g_mb_magic], MB_BOOTLOADER_MAGIC
    jne     .done
    mov     eax, [rel g_mb_info]
    test    eax, eax
    jz      .done
    mov     edx, [rax + MBI_FLAGS]
    test    edx, 0x04                   ; bit 2 = cmdline present
    jz      .done
    mov     esi, [rax + MBI_CMDLINE]
    test    esi, esi
    jz      .done

    ; Scan tokens in cmdline (rsi = 32-bit physical addr)
    mov     r8d, esi
.scan:
    movzx   eax, byte [r8]
    test    al, al
    jz      .done
    cmp     al, ' '
    je      .next

    mov     rdi, r8
    lea     rsi, [rel opt_ar_self]
    call    str_startswith
    test    eax, eax
    jz      .chk_m
    mov     dword [rel g_autorun_mode], 1
    jmp     .skip_tok

.chk_m:
    mov     rdi, r8
    lea     rsi, [rel opt_ar_mouse]
    call    str_startswith
    test    eax, eax
    jz      .chk_rep_ar
    mov     dword [rel g_autorun_mode], 2
    jmp     .skip_tok

.chk_rep_ar:
    mov     rdi, r8
    lea     rsi, [rel opt_ar_repair]
    call    str_startswith
    test    eax, eax
    jz      .chk_gen_ar
    mov     dword [rel g_autorun_mode], 3
    jmp     .skip_tok

.chk_gen_ar:
    mov     rdi, r8
    lea     rsi, [rel opt_ar_gen]
    call    str_startswith
    test    eax, eax
    jz      .chk_to
    mov     dword [rel g_autorun_mode], 4
    jmp     .skip_tok

.chk_to:
    mov     rdi, r8
    lea     rsi, [rel opt_timeout]
    call    str_startswith
    test    eax, eax
    jz      .chk_sd
    lea     rdi, [r8 + 8]
    call    parse_opt_u64
    mov     [rel g_autorun_timeout], rax
    jmp     .skip_tok

.chk_sd:
    mov     rdi, r8
    lea     rsi, [rel opt_shutdown]
    call    str_startswith
    test    eax, eax
    jz      .skip_tok
    mov     dword [rel g_auto_shutdown], 1

.skip_tok:
    movzx   eax, byte [r8]
    test    al, al
    jz      .done
    cmp     al, ' '
    je      .next
    inc     r8
    jmp     .skip_tok
.next:
    inc     r8
    jmp     .scan
.done:
    ret

; ============================================================================
; Read-only Strings
; ============================================================================
section .rodata
hex_tbl:            db "0123456789ABCDEF"
hud_ready_msg:      db "ZERO-APP OS [Stage 1] | Ring 3 Sandbox + APIC 1kHz + uasm | 1024x768x32 | READY", 0
hud_run_pfx:        db "RUNNING [Ring 3]: ", 0
hud_run_sfx:        db "  |  ESC = abort  |  5-primitive bare ABI (0 widgets)", 0

msg_banner:
    db "======================================================================", 10
    db "  ZERO-APP EPHEMERAL OS (Stage 3) - Bare-Metal MiniCPM5-2B + Ring 3 Sandbox", 10
    db "  ABI: fb_ptr | stride | input_state (PS/2 kbd+mouse) | ticks_ms | exit", 10
    db "======================================================================", 10, 0
msg_lfb:            db "[boot] LFB=0x", 0
msg_apic:           db " (1024x768x32)  APIC=0x", 0
msg_tsc:            db " (1kHz)  TSC=", 0
msg_mhz_nl:         db " MHz", 10, "[boot] Type 'help' or 'selftest'.", 10, 0

msg_prompt:         db "zero-app> ", 0
msg_line_too_long:  db "Command line too long.", 10, 0
msg_unknown_cmd:    db "Unknown command. Type 'help'.", 10, 0
msg_help:
    db "Commands:", 10
    db "  run mouse [ms]  - assemble & run mouse-controlled pixel square (Ring 3)", 10
    db "  run pf          - assemble & run #PF crash test (CR2=0xDEADBEEF)", 10
    db "  run ro          - assemble & run RO ABI page write fault (#PF WP)", 10
    db "  run hang [ms]   - assemble & run infinite loop (APIC timer preempt)", 10
    db "  run ud          - assemble & run #UD invalid opcode test", 10
    db "  run de          - assemble & run #DE divide-by-zero test", 10
    db "  asm             - enter custom micro-asm lines until 'END', assemble & run", 10
    db "  selftest        - run all 6 hardware sandbox & uasm verification checks", 10
    db "  clear | halt    - clear console / ACPI shutdown", 10, 0

msg_asm_enter:      db "[uasm] Enter micro-asm lines, finish with 'END':", 10, 0
msg_shutdown:       db "[boot] ACPI poweroff...", 10, 0
msg_uasm_ok:        db "[uasm] assembled ", 0
msg_bytes:          db ": ", 0
msg_insns:          db " bytes, ", 0
msg_nl:             db " insns", 10, 0
msg_sb_tag:         db "[sandbox] ", 0
msg_asm_err_hud:    db "UASM ERR line ", 0
msg_colon_sp:       db ": ", 0

msg_exit_hud:       db "EXIT code=", 0
msg_ticks_hud:      db " (", 0
msg_ms_ok:          db " ms) -> kernel alive, shell ready", 0
msg_to_hud:         db "TIMEOUT (", 0
msg_at_rip:         db " ms) at 0x", 0
msg_to_tail:        db " -> preempted by APIC timer, kernel alive!", 0
msg_abort_hud:      db "ABORT (ESC, ", 0

msg_v_pf:           db "#PF", 0
msg_v_ud:           db "#UD", 0
msg_v_de:           db "#DE", 0
msg_v_gp:           db "#GP", 0
msg_exc_gen:        db "#EXC-", 0
msg_at_0x:          db " at 0x", 0
msg_line_pfx:       db " (line ", 0
msg_cr2_pfx:        db " CR2=0x", 0
msg_err_pfx:        db " ERR=0x", 0
msg_caught_tail:    db " -> caught, kernel alive!", 0

msg_st_hdr:         db "[selftest] Running 6 Ring-3 sandbox + uasm verification tests...", 10, 0
msg_st_t1_ok:       db "  [PASS] 1/6 #PF unmapped write (CR2=0xDEADBEEF) caught", 10, 0
msg_st_t1_fail:     db "  [FAIL] 1/6 #PF unmapped write", 10, 0
msg_st_t2_ok:       db "  [PASS] 2/6 #PF read-only ABI page write-protect caught", 10, 0
msg_st_t2_fail:     db "  [FAIL] 2/6 #PF read-only ABI page", 10, 0
msg_st_t3_ok:       db "  [PASS] 3/6 #UD invalid opcode caught", 10, 0
msg_st_t3_fail:     db "  [FAIL] 3/6 #UD invalid opcode", 10, 0
msg_st_t4_ok:       db "  [PASS] 4/6 #DE divide-by-zero caught", 10, 0
msg_st_t4_fail:     db "  [FAIL] 4/6 #DE divide-by-zero", 10, 0
msg_st_t5_ok:       db "  [PASS] 5/6 APIC timer preempted infinite loop", 10, 0
msg_st_t5_fail:     db "  [FAIL] 5/6 APIC timer preemption", 10, 0
msg_st_t6_ok:       db "  [PASS] 6/6 mouse_box assembled & rendered pixels in Ring 3", 10, 0
msg_st_t6_fail:     db "  [FAIL] 6/6 mouse_box Ring 3 render", 10, 0
msg_st_done:        db "[selftest] RESULT: ", 0
msg_st_of6:         db "/6 PASSED", 10, 0

cmd_str_help:       db "help", 0
cmd_str_selftest:   db "selftest", 0
cmd_str_halt:       db "halt", 0
cmd_str_clear:      db "clear", 0
cmd_str_asm:        db "asm", 0
cmd_str_mouse:      db "run mouse", 0
cmd_str_pf:         db "run pf", 0
cmd_str_hang:       db "run hang", 0
cmd_str_ud:         db "run ud", 0
cmd_str_de:         db "run de", 0
cmd_str_ro:         db "run ro", 0
cmd_str_sand:       db "run sand", 0
cmd_str_snake:      db "run snake", 0
cmd_str_arkanoid:   db "run arkanoid", 0
cmd_str_mandelbrot: db "run mandelbrot", 0
cmd_str_eval160:    db "eval160", 0
cmd_str_r160_sand:  db "run160 sand", 0
cmd_str_r160_snake: db "run160 snake", 0
cmd_str_r160_ark:   db "run160 arkanoid", 0
cmd_str_r160_mand:  db "run160 mandelbrot", 0
kw_END_up:          db "END", 0
kw_END_lo:          db "end", 0

name_mouse:         db "mouse_box", 0
name_pf:            db "pf_crash", 0
name_hang:          db "hang_loop", 0
name_ud:            db "ud_crash", 0
name_de:            db "de_crash", 0
name_ro:            db "ro_abi_pf", 0
name_custom:        db "custom_asm", 0
name_sand:          db "falling_sand", 0
name_snake:         db "snake", 0
name_arkanoid:      db "arkanoid", 0
name_mandelbrot:    db "mandelbrot", 0

opt_ar_self:        db "autorun=selftest", 0
opt_ar_mouse:       db "autorun=mouse", 0
opt_ar_repair:      db "autorun=repairtest", 0
opt_ar_gen:         db "autorun=gentest", 0
opt_timeout:        db "timeout=", 0
opt_shutdown:       db "shutdown=1", 0

; ============================================================================
; Kernel Buffers (.bss)
; ============================================================================
section .bss
alignb 8
g_last_res:         resb SBR_SIZE
g_autorun_timeout:  resq 1
g_autorun_mode:     resd 1
g_auto_shutdown:    resd 1
line_buf:           resb SHELL_LINE_BUF_SIZE
hud_buf:            resb 256
asm_src_buf:        resb ASM_SRC_MAX
