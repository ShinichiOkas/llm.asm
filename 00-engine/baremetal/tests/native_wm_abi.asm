; Host ABI test for os/wm_split.inc: verifies callee-saved register preservation
; across wm_draw_focus_borders and wm_render_right_pane (.show_web_info).
bits 64
default rel
global _start

%define QWEN35_ENGINE
%define HM_CUR_TPS10        0
%define HM_CTX_POS          8
%define HM_CTX_MAX          16
%define HM_INFERRING        24
%include "net/tcp_layout.inc"
%include "hal/llm_ops.inc"
%include "os/chat_families.inc"

section .text
%include "os/theme.inc"
%include "os/tiny_c.inc"
%include "os/app_fs.inc"
%include "os/wm_split.inc"

; Stubs for display/network/engine helpers not linked in this host test
fb_border_thick:
fb_box:
fb_glyph1x:
fb_rect:
fb_text1x:
fb_text1x_clip:
fb_text2x:
glyph:
chat_font_cell:
emit:
emit_serial_only:
gpu_restore_bar1_fb:
tui_draw_hud_cards:
tui_hud_refresh:
tui_hud_refresh_cards:
tui_probe_hw_info:
http_buf_fixed1:
http_buf_u64:
tui_fmt_s64:
tui_fmt_u64:
    ret

http_buf_puts:
.lp:
    cmp rdi,r14
    jae .done
    mov al,[rsi]
    test al,al
    jz .done
    mov [rdi],al
    inc rdi
    inc rsi
    jmp .lp
.done:
    ret

net_fmt_ip:
    mov byte [rdi],'0'
    mov byte [rdi+1],0
    ret

net_now_ms:
read_key_dual:
try_read_key_dual:
http_slice_eq:
    xor eax,eax
    ret

%define SENTINEL_RBX 0x1111222233334444
%define SENTINEL_RBP 0x2222333344445555
%define SENTINEL_R12 0x3333444455556666
%define SENTINEL_R13 0x4444555566667777
%define SENTINEL_R14 0x5555666677778888
%define SENTINEL_R15 0x6666777788889999

load_sentinels:
    mov rbx,SENTINEL_RBX
    mov rbp,SENTINEL_RBP
    mov r12,SENTINEL_R12
    mov r13,SENTINEL_R13
    mov r14,SENTINEL_R14
    mov r15,SENTINEL_R15
    ret

check_sentinels:
    mov rax,SENTINEL_RBX
    cmp rbx,rax
    jne .bad
    mov rax,SENTINEL_RBP
    cmp rbp,rax
    jne .bad
    mov rax,SENTINEL_R12
    cmp r12,rax
    jne .bad
    mov rax,SENTINEL_R13
    cmp r13,rax
    jne .bad
    mov rax,SENTINEL_R14
    cmp r14,rax
    jne .bad
    mov rax,SENTINEL_R15
    cmp r15,rax
    jne .bad
    xor eax,eax
    ret
.bad:
    mov eax,1
    ret

_start:
    mov dword [width],1280
    mov dword [height],800

    ; 1. wm_draw_focus_borders must preserve all callee-saved registers (incl. r14)
    call load_sentinels
    call wm_draw_focus_borders
    call check_sentinels
    test eax,eax
    jnz .fail1

    ; 2. wm_render_right_pane (.show_web_info) must preserve all callee-saved registers (incl. r14)
    mov byte [wm_right_mode],WM_MODE_APP
    mov dword [wm_active_app],0
    lea rax,[app_meta]
    mov dword [rax+AM_NAME],'w'|('e'<<8)|('b'<<16)
    mov dword [rax+AM_LANG],APP_LANG_WEB
    mov dword [rax+AM_STATUS],APP_ST_READY
    call load_sentinels
    call wm_render_right_pane
    call check_sentinels
    test eax,eax
    jnz .fail2

    xor edi,edi
    jmp .exit
.fail1:
    mov edi,1
    jmp .exit
.fail2:
    mov edi,2
.exit:
    mov eax,60
    syscall

section .rodata
k_tui_brand:        db 'llm.asm',0
k_st_online:        db 'ONLINE',0
k_st_prefill:       db 'PREFILL',0
k_st_decode:        db 'DECODE',0
k_web_ui_html:      db '<html></html>',0
K_WEB_UI_HTML_LEN   equ $ - k_web_ui_html - 1
%include "os/os_data.inc"

section .bss
%imacro reserve_align 1
    resb (-($-$$)) & (%1-1)
%endmacro
%include "state.inc"
