; Host test for the mouse: mouse.inc (pointer, cursor), the window manager's
; wm_mouse_event (pane focus, launcher rows, wheel) and the app API (mouse_x(),
; mouse_y(), mouse_b(), on_mouse(b)) with a real tiny-C app, drawing into a RAM
; framebuffer. The xHCI driver is not here: the test writes xhci_mouse_* as the
; driver would. Exit code 0 = pass, else the number of the failed check.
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
%include "mouse.inc"
%include "os/theme.inc"
%include "os/tiny_c.inc"
%include "os/app_fs.inc"
%include "os/wm_split.inc"

; Stubs for display/network/engine helpers not linked in this host test
fb_border_thick:
fb_box:
fb_glyph1x:
fb_text1x:
fb_text1x_clip:
fb_text2x:
glyph:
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


chat_font_cell:                         ; small font: 8 px cells, 10 px lines
    mov eax,8
    mov edx,10
    ret

; fb_rect(edi=x, esi=y, edx=w, ecx=h, r8d=color): real, so the app's drawing can be checked
fb_rect:
    test edx,edx
    jle .ret
    test ecx,ecx
    jle .ret
    push rbx
    mov r9d,esi
.row:
    mov eax,r9d
    imul eax,1280
    add eax,edi
    lea rbx,[fbmem]
    lea rbx,[rbx+rax*4]
    mov r10d,edx
.px:
    mov [rbx],r8d
    add rbx,4
    dec r10d
    jnz .px
    inc r9d
    dec ecx
    jnz .row
    pop rbx
.ret:
    ret

; eax = pixel (edi, esi)
pixel:
    imul esi,esi,1280
    add esi,edi
    lea rax,[fbmem]
    mov eax,[rax+rsi*4]
    ret

; Move the pointer to (edi, esi) the way the driver does: as a delta
move_to:
    sub edi,[mouse_x]
    sub esi,[mouse_y]
    mov [xhci_mouse_dx],edi
    mov [xhci_mouse_dy],esi
    ret

%macro FAIL_UNLESS 2                    ; condition code, check number
    mov edi,%2
    j%+1 %%ok
    jmp exit
%%ok:
%endmacro

; One poll: mouse_tick, and wm_mouse_event if it reports an event. eax = what mouse_tick returned.
poll:
    call mouse_tick
    cmp eax,KEY_MOUSE
    jne .ret
    push rax
    call wm_mouse_event
    pop rax
.ret:
    ret

; Left click (press, then release) at (edi, esi)
click:
    call move_to
    mov byte [xhci_mouse_btn],1
    mov byte [xhci_mouse_press],1
    call poll
    mov byte [xhci_mouse_btn],0
    jmp poll

APP_PX equ 50                           ; where the test clicks on the app canvas
APP_PY equ 100                          ; also inside launcher row 1 (rows are 34 px from +56)

_start:
    lea rax,[fbmem]
    mov [fb],rax
    mov dword [stride],1280
    mov dword [width],1280
    mov dword [height],800
    mov byte [draw_enabled],1
    mov byte [xhci_mouse],1
    call app_fs_init
    lea rdi,[k_app_name]
    mov esi,K_APP_NAME_LEN
    lea rdx,[k_app_src]
    mov ecx,K_APP_SRC_LEN
    mov r8d,APP_LANG_C
    xor r9d,r9d
    call app_fs_write
    mov r15d,eax                        ; r15d = the app's slot
    cmp eax,1                           ; slot 0 is the built-in app
    FAIL_UNLESS e,1

    ; 2-4. First tick: pointer starts mid-screen, moves by the delta, arrow drawn, no event
    mov dword [xhci_mouse_dx],10
    mov dword [xhci_mouse_dy],-5
    call poll
    test eax,eax
    FAIL_UNLESS z,2
    cmp dword [mouse_x],650
    FAIL_UNLESS e,3
    cmp dword [mouse_y],395
    FAIL_UNLESS e,3
    mov edi,650
    mov esi,395
    call pixel
    cmp eax,MOUSE_C_EDGE
    FAIL_UNLESS e,4

    ; 5. The pointer stops at the screen edges
    mov dword [xhci_mouse_dx],100000
    mov dword [xhci_mouse_dy],-100000
    call poll
    cmp dword [mouse_x],1279
    FAIL_UNLESS e,5
    cmp dword [mouse_y],0
    FAIL_UNLESS e,5

    ; 6-7. Launcher: a left click on the test app's row (row 1, after the built-in app)
    ;      runs it and focuses the right pane
    mov byte [wm_right_mode],WM_MODE_APPS
    mov byte [wm_focus],WM_FOCUS_CHAT
    mov dword [wm_active_app],-1
    mov edi,APP_CANVAS_X+APP_PX
    mov esi,APP_CANVAS_Y+APP_PY
    call move_to
    mov byte [xhci_mouse_btn],1
    mov byte [xhci_mouse_press],1
    call poll
    cmp eax,KEY_MOUSE
    FAIL_UNLESS e,6
    cmp [wm_active_app],r15d
    FAIL_UNLESS e,7
    cmp byte [wm_right_mode],WM_MODE_APP
    FAIL_UNLESS e,7
    cmp byte [wm_focus],WM_FOCUS_RIGHT
    FAIL_UNLESS e,7

    ; 8. That click chose the app: neither it nor its release reaches on_mouse (n stays 0)
    mov byte [xhci_mouse_btn],0
    call poll
    cmp eax,KEY_MOUSE
    FAIL_UNLESS e,8
    mov edi,APP_CANVAS_X+1
    mov esi,APP_CANVAS_Y+1
    call pixel
    cmp eax,0x00a00000                  ; rect(0,0,..) coloured n=0, b=0
    FAIL_UNLESS e,8

    ; 9. A press on the canvas: on_mouse(1) with mouse_x()/mouse_y() in canvas pixels
    mov byte [xhci_mouse_btn],1
    mov byte [xhci_mouse_press],1
    call poll
    mov edi,APP_CANVAS_X+APP_PX+1
    mov esi,APP_CANVAS_Y+APP_PY+1
    call pixel
    cmp eax,0x00a00101                  ; n=1, b=1, drawn at the pointer
    FAIL_UNLESS e,9

    ; 10. Dragged off the canvas and released: the app still gets on_mouse(0),
    ;     and mouse_x()/mouse_y() are -1 there
    mov edi,300
    mov esi,400
    call move_to
    mov byte [xhci_mouse_btn],0
    call poll
    mov edi,APP_CANVAS_X+1
    mov esi,APP_CANVAS_Y+1
    call pixel
    cmp eax,0x00a00200                  ; n=2, b=0, rect(-1,-1,..) clipped to the corner
    FAIL_UNLESS e,10

    ; 11. A left click on the chat pane focuses it and is not sent to the app
    mov byte [xhci_mouse_btn],1
    mov byte [xhci_mouse_press],1
    call poll
    mov byte [xhci_mouse_btn],0
    call poll
    cmp byte [wm_focus],WM_FOCUS_CHAT
    FAIL_UNLESS e,11
    mov edi,APP_CANVAS_X+1
    mov esi,APP_CANVAS_Y+1
    call pixel
    cmp eax,0x00a00200
    FAIL_UNLESS e,11

    ; 12. Pressed and released between two polls on the canvas: on_mouse(1) then on_mouse(0)
    mov edi,APP_CANVAS_X+APP_PX
    mov esi,APP_CANVAS_Y+APP_PY
    call move_to
    call poll
    mov byte [xhci_mouse_press],1
    call poll
    mov edi,APP_CANVAS_X+APP_PX+1
    mov esi,APP_CANVAS_Y+APP_PY+1
    call pixel
    cmp eax,0x00a00400                  ; n=4, b=0
    FAIL_UNLESS e,12
    cmp byte [wm_focus],WM_FOCUS_RIGHT
    FAIL_UNLESS e,12

    ; 13. The wheel is an event too (over the chat: scrollback; empty log here)
    mov edi,300
    mov esi,400
    call move_to
    mov dword [xhci_mouse_wheel],1
    call poll
    cmp eax,KEY_MOUSE
    FAIL_UNLESS e,13
    cmp dword [xhci_mouse_wheel],0
    FAIL_UNLESS e,13

    ; 14. Top-bar tabs: F1:HUD (also returns focus to the chat), F2:APPS, F3:<app>;
    ;     a click on the bar outside the tabs changes nothing
    mov byte [wm_focus],WM_FOCUS_RIGHT
    mov edi,700
    mov esi,20
    call click
    cmp byte [wm_right_mode],WM_MODE_HUD
    FAIL_UNLESS e,14
    cmp byte [wm_focus],WM_FOCUS_CHAT
    FAIL_UNLESS e,14
    mov edi,800
    mov esi,20
    call click
    cmp byte [wm_right_mode],WM_MODE_APPS
    FAIL_UNLESS e,14
    mov edi,900
    mov esi,20
    call click
    cmp byte [wm_right_mode],WM_MODE_APP
    FAIL_UNLESS e,14
    mov edi,400
    mov esi,20
    call click
    cmp byte [wm_right_mode],WM_MODE_APP
    FAIL_UNLESS e,14

    ; 15. Footer hints: TAB toggles focus, F1/F2/F3 switch the right pane, ESC focuses
    ;     the chat; the gap between two hints does nothing
    mov byte [wm_focus],WM_FOCUS_CHAT
    mov edi,40                          ; TAB:Switch Focus
    mov esi,785
    call click
    cmp byte [wm_focus],WM_FOCUS_RIGHT
    FAIL_UNLESS e,15
    mov edi,360+8                       ; ESC:Chat
    mov esi,785
    call click
    cmp byte [wm_focus],WM_FOCUS_CHAT
    FAIL_UNLESS e,15
    mov edi,160+8                       ; F1:HUD
    mov esi,785
    call click
    cmp byte [wm_right_mode],WM_MODE_HUD
    FAIL_UNLESS e,15
    mov edi,224+8                       ; F2:Apps
    mov esi,785
    call click
    cmp byte [wm_right_mode],WM_MODE_APPS
    FAIL_UNLESS e,15
    mov edi,296+8                       ; F3:App
    mov esi,785
    call click
    cmp byte [wm_right_mode],WM_MODE_APP
    FAIL_UNLESS e,15
    mov edi,212                         ; between F1:HUD and F2:Apps
    mov esi,785
    call click
    cmp byte [wm_right_mode],WM_MODE_APP
    FAIL_UNLESS e,15
    cmp byte [wm_focus],WM_FOCUS_CHAT
    FAIL_UNLESS e,15

    ; 16. Mode switch while holding a button clears the grab on release:
    ;     a later click outside the canvas must not deliver a stale release to the app
    mov edi,APP_CANVAS_X+APP_PX
    mov esi,APP_CANVAS_Y+APP_PY
    call move_to
    mov byte [xhci_mouse_btn],1
    mov byte [xhci_mouse_press],1
    call poll                           ; n=5, grabbed by app
    mov byte [wm_right_mode],WM_MODE_HUD
    mov byte [xhci_mouse_btn],0
    call poll                           ; released while in HUD -> clears grab
    mov byte [wm_right_mode],WM_MODE_APP
    mov edi,300
    mov esi,400
    call click                          ; click+release on chat pane: n must stay 5
    call wm_render_right_pane
    mov edi,APP_CANVAS_X+APP_PX+1
    mov esi,APP_CANVAS_Y+APP_PY+1
    call pixel
    cmp eax,0x00a00501                  ; still n=5, b=1 (no spurious release)
    FAIL_UNLESS e,16

    ; 17. Hiding the arrow leaves none of it behind, whatever was drawn over it meanwhile
    call mouse_hide
    lea rsi,[fbmem]
    mov ecx,1280*800
.scan:
    mov eax,[rsi]
    cmp eax,MOUSE_C_EDGE
    je .left
    cmp eax,MOUSE_C_FILL
    je .left
    add rsi,4
    dec ecx
    jnz .scan
    xor edi,edi
    jmp exit
.left:
    mov edi,17
exit:
    mov eax,60
    syscall

section .rodata
k_tui_brand:        db 'llm.asm',0
k_st_online:        db 'ONLINE',0
k_st_prefill:       db 'PREFILL',0
k_st_decode:        db 'DECODE',0
k_web_ui_html:      db '<html></html>',0
K_WEB_UI_HTML_LEN   equ $ - k_web_ui_html - 1
k_app_name:         db 'mt'
K_APP_NAME_LEN      equ $ - k_app_name
k_app_src:          db '#include <os.h>',10
                    db 'int n=0; int px=0; int py=0; int pb=0; int bad=0;',10
                    db 'void on_mouse(int b){ n=n+1; pb=b; px=mouse_x(); py=mouse_y();',10
                    db '  if(mouse_b()!=b) bad=bad+1;',10
                    db '  if(px<0 && (mouse_x()>=0 || mouse_x()!=-1)) bad=bad+1;',10
                    db '  if(py<0 && (mouse_y()>=0 || mouse_y()!=-1)) bad=bad+1; }',10
                    db 'void on_draw(){ clear(0x00102030); rect(px,py,4,4,0x00a00000+bad*65536+n*256+pb); }',10
K_APP_SRC_LEN       equ $ - k_app_src
%include "os/os_data.inc"

section .bss
%imacro reserve_align 1
    resb (-($-$$)) & (%1-1)
%endmacro
%include "state.inc"
fbmem: resd 1280*800
