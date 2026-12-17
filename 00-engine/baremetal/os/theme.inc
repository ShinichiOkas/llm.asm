; ============================================================================
; os/theme.inc - Live RAM Color Palette & Presets for Self-Evolving Bare-Metal OS
;
; All TUI, HUD, Top Bar, Split-Pane WM, and Chat colors are read live from
; `os_theme` in RAM (24 dwords = 96 bytes). Calling `set_theme` updates
; `os_theme` and triggers `wm_redraw_all()` to repaint 1280x800 in <2 ms!
; ============================================================================

%define TH_BG_CANVAS        0
%define TH_BG_PANEL         4
%define TH_BG_CHAT          8
%define TH_BG_BAR           12
%define TH_BG_PLOT          16
%define TH_BG_TRACK         20
%define TH_BORDER           24
%define TH_BORDER_FOCUS     28
%define TH_GRID             32
%define TH_ACCENT           36
%define TH_TEAL             40
%define TH_GREEN            44
%define TH_LIME             48
%define TH_AMBER            52
%define TH_RED              56
%define TH_VIOLET           60
%define TH_TEXT             64
%define TH_MUTED            68
%define TH_DIM              72
%define TH_YOU_FG           76
%define TH_AI_FG            80
%define TH_PILL_BG          84
%define TH_SPARK_BODY       88
%define TH_TPS_BODY         92
%define TH_STRUCT_SIZE      96

; Chat log semantic color tags (resolved dynamically through os_theme on redraw!)
%define CTAG_TEXT           0
%define CTAG_YOU            1
%define CTAG_AI             2
%define CTAG_AMBER          3
%define CTAG_TEAL           4
%define CTAG_MUTED          5
%define CTAG_LIME           6
%define CTAG_RED            7
%define CTAG_ACCENT         8
%define CTAG_VIOLET         9

; Right-Pane display modes (shared across tui_hud.inc, app_fs.inc, wm_split.inc, agent_harness.inc)
%define WM_MODE_HUD         0
%define WM_MODE_APPS        1
%define WM_MODE_APP         2

; ----------------------------------------------------------------------------
; os_theme_init() - Loads default dark palette into os_theme RAM table
; ----------------------------------------------------------------------------
os_theme_init:
    lea rsi,[k_th_preset_default]
    lea rdi,[os_theme]
    mov ecx,TH_STRUCT_SIZE / 4
    rep movsd
    ret

; ----------------------------------------------------------------------------
; os_theme_tag_color(edi=ctag) -> eax = 0x00RRGGBB from live os_theme
; ----------------------------------------------------------------------------
os_theme_tag_color:
    lea rcx,[os_theme]
    cmp edi,CTAG_YOU
    je .you
    cmp edi,CTAG_AI
    je .ai
    cmp edi,CTAG_AMBER
    je .amb
    cmp edi,CTAG_TEAL
    je .teal
    cmp edi,CTAG_MUTED
    je .mut
    cmp edi,CTAG_LIME
    je .lime
    cmp edi,CTAG_RED
    je .red
    cmp edi,CTAG_ACCENT
    je .acc
    cmp edi,CTAG_VIOLET
    je .vio
    mov eax,[rcx+TH_TEXT]
    ret
.you:  mov eax,[rcx+TH_YOU_FG]
    ret
.ai:   mov eax,[rcx+TH_AI_FG]
    ret
.amb:  mov eax,[rcx+TH_AMBER]
    ret
.teal: mov eax,[rcx+TH_TEAL]
    ret
.mut:  mov eax,[rcx+TH_MUTED]
    ret
.lime: mov eax,[rcx+TH_LIME]
    ret
.red:  mov eax,[rcx+TH_RED]
    ret
.acc:  mov eax,[rcx+TH_ACCENT]
    ret
.vio:  mov eax,[rcx+TH_VIOLET]
    ret

; Case-insensitive bounded slice vs zstr equality:
; th_slice_ieq(rdi=slice, esi=len, rdx=zstr) -> eax=1 / 0
th_slice_ieq:
    push rdi
    push rdx
    xor ecx,ecx
.lp:
    mov al,[rdx+rcx]
    test al,al
    jz .end_z
    cmp ecx,esi
    jae .no
    mov r8b,[rdi+rcx]
    cmp r8b,'A'
    jb .a1
    cmp r8b,'Z'
    ja .a1
    or r8b,32
.a1:
    cmp al,'A'
    jb .a2
    cmp al,'Z'
    ja .a2
    or al,32
.a2:
    cmp r8b,al
    jne .no
    inc ecx
    jmp .lp
.end_z:
    cmp ecx,esi
    jne .no
    mov eax,1
    pop rdx
    pop rdi
    ret
.no:
    xor eax,eax
    pop rdx
    pop rdi
    ret

; ----------------------------------------------------------------------------
; os_theme_apply_preset(rdi=name_ptr, esi=name_len) -> eax = 1 ok / 0 unknown
; ----------------------------------------------------------------------------
os_theme_apply_preset:
    push rbx
    push r12
    mov rbx,rdi
    mov r12d,esi

    lea rdx,[k_th_n_default]
    call th_slice_ieq
    test eax,eax
    jnz .p_def

    mov rdi,rbx
    mov esi,r12d
    lea rdx,[k_th_n_matrix]
    call th_slice_ieq
    test eax,eax
    jnz .p_mat

    mov rdi,rbx
    mov esi,r12d
    lea rdx,[k_th_n_doom]
    call th_slice_ieq
    test eax,eax
    jnz .p_doom

    mov rdi,rbx
    mov esi,r12d
    lea rdx,[k_th_n_cyber]
    call th_slice_ieq
    test eax,eax
    jnz .p_cyber

    mov rdi,rbx
    mov esi,r12d
    lea rdx,[k_th_n_amber]
    call th_slice_ieq
    test eax,eax
    jnz .p_amb

    mov rdi,rbx
    mov esi,r12d
    lea rdx,[k_th_n_solar]
    call th_slice_ieq
    test eax,eax
    jnz .p_sol

    xor eax,eax
    pop r12
    pop rbx
    ret

.p_def:   lea rsi,[k_th_preset_default]
    jmp .copy
.p_mat:   lea rsi,[k_th_preset_matrix]
    jmp .copy
.p_doom:  lea rsi,[k_th_preset_doom]
    jmp .copy
.p_cyber: lea rsi,[k_th_preset_cyberpunk]
    jmp .copy
.p_amb:   lea rsi,[k_th_preset_amber]
    jmp .copy
.p_sol:   lea rsi,[k_th_preset_solar]
.copy:
    lea rdi,[os_theme]
    mov ecx,TH_STRUCT_SIZE / 4
    rep movsd
    mov eax,1
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; os_theme_parse_color(rdi=val_ptr, esi=val_len) -> eax=0x00RRGGBB, edx=1 ok / 0 err
; Accepts #RRGGBB, 0xRRGGBB, RRGGBB, #RGB, and friendly color names!
; ----------------------------------------------------------------------------
os_theme_parse_color:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov r12d,esi

    ; Trim leading/trailing spaces
.tl:
    test r12d,r12d
    jz .fail
    cmp byte [rbx],' '
    jne .tr
    inc rbx
    dec r12d
    jmp .tl
.tr:
    mov eax,r12d
    dec eax
    cmp byte [rbx+rax],' '
    jne .chk_pre
    dec r12d
    jnz .tr
    jmp .fail

.chk_pre:
    mov r13,rbx                         ; save trimmed start
    mov ecx,r12d                        ; save trimmed len
    ; Skip '#' or '0x'/'0X'
    cmp byte [rbx],'#'
    jne .chk_0x
    inc rbx
    dec r12d
    jmp .try_hex
.chk_0x:
    cmp r12d,2
    jb .try_hex
    cmp byte [rbx],'0'
    jne .try_hex
    mov al,[rbx+1]
    or al,32
    cmp al,'x'
    jne .try_hex
    add rbx,2
    sub r12d,2

.try_hex:
    cmp r12d,6
    je .hex6
    cmp r12d,3
    je .hex3
    jmp .try_names

.hex6:
    xor eax,eax
    xor ecx,ecx
.h6_lp:
    cmp ecx,6
    jae .ok_hex
    movzx edx,byte [rbx+rcx]
    cmp dl,'0'
    jb .try_names
    cmp dl,'9'
    jbe .h6_d
    or dl,32
    cmp dl,'a'
    jb .try_names
    cmp dl,'f'
    ja .try_names
    sub dl,'a'-10
    jmp .h6_a
.h6_d:
    sub dl,'0'
.h6_a:
    shl eax,4
    or eax,edx
    inc ecx
    jmp .h6_lp

.hex3:
    xor eax,eax
    xor ecx,ecx
.h3_lp:
    cmp ecx,3
    jae .ok_hex
    movzx edx,byte [rbx+rcx]
    cmp dl,'0'
    jb .try_names
    cmp dl,'9'
    jbe .h3_d
    or dl,32
    cmp dl,'a'
    jb .try_names
    cmp dl,'f'
    ja .try_names
    sub dl,'a'-10
    jmp .h3_a
.h3_d:
    sub dl,'0'
.h3_a:
    shl eax,8
    mov r8d,edx
    shl r8d,4
    or r8d,edx
    or eax,r8d
    inc ecx
    jmp .h3_lp

.ok_hex:
    and eax,0x00ffffff
    mov edx,1
    pop r13
    pop r12
    pop rbx
    ret

.try_names:
    ; Fallback named colors (case-insensitive)
    lea rbx,[k_th_named_colors]
.nm_lp:
    cmp dword [rbx],-1
    je .fail
    mov rdi,r13
    mov esi,ecx
    lea rdx,[k_th_named_colors]
    mov r8d,[rbx+4]
    add rdx,r8
    push rcx
    call th_slice_ieq
    pop rcx
    test eax,eax
    jnz .nm_hit
    add rbx,8
    jmp .nm_lp
.nm_hit:
    mov eax,[rbx+0]
    mov edx,1
    pop r13
    pop r12
    pop rbx
    ret

.fail:
    xor eax,eax
    xor edx,edx
    pop r13
    pop r12
    pop rbx
    ret

; Helper: clamp-add rgb channels (edi=rgb, esi=dr_dg_db_packed_u8 each) -> eax
th_tint_add:
    ; r = min(255, r + ((esi>>16)&255)), g = min(255, g + ((esi>>8)&255)), b = min(255, b + (esi&255))
    mov eax,edi
    shr eax,16
    and eax,255
    mov ecx,esi
    shr ecx,16
    and ecx,255
    add eax,ecx
    cmp eax,255
    jbe .r_ok
    mov eax,255
.r_ok:
    shl eax,16
    mov r8d,eax

    mov eax,edi
    shr eax,8
    and eax,255
    mov ecx,esi
    shr ecx,8
    and ecx,255
    add eax,ecx
    cmp eax,255
    jbe .g_ok
    mov eax,255
.g_ok:
    shl eax,8
    or r8d,eax

    mov eax,edi
    and eax,255
    mov ecx,esi
    and ecx,255
    add eax,ecx
    cmp eax,255
    jbe .b_ok
    mov eax,255
.b_ok:
    or eax,r8d
    ret

; Helper: halve RGB brightness (edi=rgb) -> eax = (rgb >> 1) & 0x7f7f7f
th_dim_half:
    mov eax,edi
    shr eax,1
    and eax,0x007f7f7f
    ret

; ----------------------------------------------------------------------------
; os_theme_set_key(rdi=key_ptr, esi=key_len, rdx=val_ptr, ecx=val_len) -> eax=1/0
; Supports presets ("preset"/"theme"), semantic groups ("accent", "background"),
; and every individual palette slot!
; ----------------------------------------------------------------------------
os_theme_set_key:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r12,rdi                         ; key_ptr
    mov r13d,esi                        ; key_len
    mov r14,rdx                         ; val_ptr
    mov ebp,ecx                         ; val_len

    ; 1. "preset" or "theme" -> apply named preset!
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_th_k_preset]
    call th_slice_ieq
    test eax,eax
    jnz .do_preset
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_th_k_theme]
    call th_slice_ieq
    test eax,eax
    jz .chk_accent
.do_preset:
    mov rdi,r14
    mov esi,ebp
    call os_theme_apply_preset
    jmp .done

.chk_accent:
    ; 2. "accent" / "primary" / "cyan" -> updates accent, focus border, AI fg, teal, spark
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_th_k_accent]
    call th_slice_ieq
    test eax,eax
    jnz .do_accent
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_th_k_primary]
    call th_slice_ieq
    test eax,eax
    jnz .do_accent
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_th_k_cyan]
    call th_slice_ieq
    test eax,eax
    jz .chk_bg
.do_accent:
    mov rdi,r14
    mov esi,ebp
    call os_theme_parse_color
    test edx,edx
    jz .fail
    mov [os_theme+TH_ACCENT],eax
    mov [os_theme+TH_BORDER_FOCUS],eax
    mov [os_theme+TH_AI_FG],eax
    mov [os_theme+TH_TEAL],eax
    mov edi,eax
    call th_dim_half
    mov [os_theme+TH_SPARK_BODY],eax
    mov eax,1
    jmp .done

.chk_bg:
    ; 3. "background" / "bg" -> harmonious background update across canvas/chat/panel/bar!
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_th_k_background]
    call th_slice_ieq
    test eax,eax
    jnz .do_bg
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_th_k_bg]
    call th_slice_ieq
    test eax,eax
    jz .chk_exact
.do_bg:
    ; Check if value is a preset name first (e.g. "matrix")
    mov rdi,r14
    mov esi,ebp
    lea rdx,[k_th_n_matrix]
    call th_slice_ieq
    test eax,eax
    jnz .bg_matrix
    mov rdi,r14
    mov esi,ebp
    lea rdx,[k_th_n_matrix_dark]
    call th_slice_ieq
    test eax,eax
    jz .bg_rgb
.bg_matrix:
    mov dword [os_theme+TH_BG_CANVAS],0x00020a04
    mov dword [os_theme+TH_BG_CHAT],  0x00041207
    mov dword [os_theme+TH_BG_PANEL], 0x00061a0b
    mov dword [os_theme+TH_BG_BAR],   0x0007200e
    mov dword [os_theme+TH_BG_PLOT],  0x00030e06
    mov dword [os_theme+TH_BG_TRACK], 0x000a2812
    mov dword [os_theme+TH_BORDER],   0x00134e26
    mov dword [os_theme+TH_GRID],     0x000c3018
    mov dword [os_theme+TH_PILL_BG],  0x000a2c15
    mov eax,1
    jmp .done
.bg_rgb:
    mov rdi,r14
    mov esi,ebp
    call os_theme_parse_color
    test edx,edx
    jz .fail
    mov ebx,eax
    mov [os_theme+TH_BG_CANVAS],ebx
    mov edi,ebx
    mov esi,0x00040404
    call th_tint_add
    mov [os_theme+TH_BG_CHAT],eax
    mov [os_theme+TH_BG_PLOT],eax
    mov edi,ebx
    mov esi,0x00080a0c
    call th_tint_add
    mov [os_theme+TH_BG_PANEL],eax
    mov edi,ebx
    mov esi,0x000c0e12
    call th_tint_add
    mov [os_theme+TH_BG_BAR],eax
    mov [os_theme+TH_PILL_BG],eax
    mov edi,ebx
    mov esi,0x00101418
    call th_tint_add
    mov [os_theme+TH_BG_TRACK],eax
    mov eax,1
    jmp .done

.chk_exact:
    ; 4. Exact palette key lookup table
    mov rdi,r14
    mov esi,ebp
    call os_theme_parse_color
    test edx,edx
    jz .fail
    mov ebx,eax                         ; parsed RGB
    lea rbp,[k_th_key_map]
.km_lp:
    cmp dword [rbp],-1
    je .fail
    mov rdi,r12
    mov esi,r13d
    lea rdx,[k_th_key_map]
    mov r8d,[rbp+4]
    add rdx,r8
    call th_slice_ieq
    test eax,eax
    jnz .km_hit
    add rbp,8
    jmp .km_lp
.km_hit:
    mov eax,[rbp+0]                     ; offset in os_theme
    lea rcx,[os_theme]
    mov [rcx+rax],ebx
    ; If user edited bg_canvas, also gently update bg_chat if they look identical?
    ; Keep exact key semantics clean; border_focus/accent stay independent!
    mov eax,1
    jmp .done

.fail:
    xor eax,eax
.done:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; os_theme_fmt_hex(rdi=dst8, eax=0x00RRGGBB) -> writes "#rrggbb\0"
; ----------------------------------------------------------------------------
os_theme_fmt_hex:
    push rbx
    push rcx
    mov byte [rdi],'#'
    inc rdi
    mov ebx,eax
    mov ecx,6
.lp:
    mov edx,ecx
    dec edx
    shl edx,2
    mov eax,ebx
    push rcx
    mov ecx,edx
    shr eax,cl
    pop rcx
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .st
    add al,39                           ; lowercase a-f
.st:
    mov [rdi],al
    inc rdi
    dec ecx
    jnz .lp
    mov byte [rdi],0
    pop rcx
    pop rbx
    ret
