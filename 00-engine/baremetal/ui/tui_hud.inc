; ============================================================================
; ui/tui_hud.inc - Theme-Driven Pure x86-64 NASM GOP Primitives & nvtop GPU HUD
;
; Zero Linux, Zero C, Zero ncurses: direct 32-bit ARGB GOP framebuffer drawing
; + live GA102 BAR0 hardware telemetry (Die Temp 0x020460, PGRAPH 0x400700,
; PCIe LinkSta ECAM, GDDR6X VRAM accounting, R610 GSP-RM P-state 0x20802068).
; All colors are read live from `os_theme` in RAM (os/theme.inc)!
; ============================================================================

; GA102 BAR0 & R610 GSP-RM live telemetry constants
%define NV_THERM_TSENSOR    0x00020460
%define NV_PGRAPH_STATUS    0x00400700
%define M2_CTRL_PERF_PSTATE 0x20802068
%define M2_CTRL_THERM_EXEC2 0x20808513
%define THERM_OP_READ_SENS  0x00001500

; Right-Pane HUD Card Geometry (inside Right Pane inner canvas 796..1259 x 92..755)
%define HUD_X               798
%define HUD_W               460
%define HUD_IN_X            810
%define HUD_IN_W            436

; Shared metrics struct offsets (populated by active model engine)
%define HM_CTX_POS          0
%define HM_CTX_MAX          8
%define HM_CUR_TPS10        16
%define HM_PEAK_TPS10       24
%define HM_TOTAL_GEN        32
%define HM_TURNS            40
%define HM_LAYERS           48
%define HM_EXPERTS          56
%define HM_WTS_MB           64
%define HM_KV_MB            72
%define HM_INFERRING        80
%define HM_THINK_ON         84
%define HM_IS_35B           88

; ----------------------------------------------------------------------------
; fb_rect(edi=x, esi=y, edx=w, ecx=h, r8d=color) - screen-clamped filled rect
; ----------------------------------------------------------------------------
fb_rect:
    push rbx
    push r10
    push r11
    test edx,edx
    jle .done
    test ecx,ecx
    jle .done
    ; Clamp x/y >= 0 and within [width, height]
    cmp edi,0
    jge .x0_ok
    add edx,edi
    xor edi,edi
    test edx,edx
    jle .done
.x0_ok:
    cmp esi,0
    jge .y0_ok
    add ecx,esi
    xor esi,esi
    test ecx,ecx
    jle .done
.y0_ok:
    mov eax,[width]
    cmp edi,eax
    jge .done
    sub eax,edi
    cmp edx,eax
    jle .w_ok
    mov edx,eax
.w_ok:
    mov eax,[height]
    cmp esi,eax
    jge .done
    sub eax,esi
    cmp ecx,eax
    jle .h_ok
    mov ecx,eax
.h_ok:
    mov r10d,[stride]
    mov eax,esi
    imul rax,r10
    mov ebx,edi
    add rax,rbx
    mov r11,[fb]
    lea r11,[r11+rax*4]
    shl r10,2
    mov eax,r8d
.row:
    mov rdi,r11
    mov ebx,ecx
    mov ecx,edx
    rep stosd
    mov ecx,ebx
    add r11,r10
    dec ecx
    jnz .row
.done:
    pop r11
    pop r10
    pop rbx
    ret

; ----------------------------------------------------------------------------
; fb_box(edi=x, esi=y, edx=w, ecx=h, r8d=fill_col, r9d=border_col)
; ----------------------------------------------------------------------------
fb_box:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi
    mov r13d,esi
    mov r14d,edx
    mov r15d,ecx
    mov ebx,r9d
    call fb_rect
    ; Top border
    mov edi,r12d
    mov esi,r13d
    mov edx,r14d
    mov ecx,1
    mov r8d,ebx
    call fb_rect
    ; Bottom border
    mov edi,r12d
    lea esi,[r13d+r15d-1]
    mov edx,r14d
    mov ecx,1
    mov r8d,ebx
    call fb_rect
    ; Left border
    mov edi,r12d
    mov esi,r13d
    mov edx,1
    mov ecx,r15d
    mov r8d,ebx
    call fb_rect
    ; Right border
    lea edi,[r12d+r14d-1]
    mov esi,r13d
    mov edx,1
    mov ecx,r15d
    mov r8d,ebx
    call fb_rect
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; fb_border_thick(edi=x, esi=y, edx=w, ecx=h, r8d=col, r9d=thickness)
; Draws an unfilled border of thickness 1 or 2 without touching interior!
; ----------------------------------------------------------------------------
fb_border_thick:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi
    mov r13d,esi
    mov r14d,edx
    mov r15d,ecx
    mov ebx,r9d
    push r8
    ; Top
    mov edi,r12d
    mov esi,r13d
    mov edx,r14d
    mov ecx,ebx
    mov r8d,[rsp]
    call fb_rect
    ; Bottom
    mov edi,r12d
    mov esi,r13d
    add esi,r15d
    sub esi,ebx
    mov edx,r14d
    mov ecx,ebx
    mov r8d,[rsp]
    call fb_rect
    ; Left
    mov edi,r12d
    mov esi,r13d
    mov edx,ebx
    mov ecx,r15d
    mov r8d,[rsp]
    call fb_rect
    ; Right
    mov edi,r12d
    add edi,r14d
    sub edi,ebx
    mov esi,r13d
    mov edx,ebx
    mov ecx,r15d
    mov r8d,[rsp]
    call fb_rect
    pop r8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; fb_glyph1x(edi=x, esi=y, al=ch, ecx=fg, r8d=bg)
; If r8d == 0xFF000000 (transparent bg sentinel), skips background pixels!
; ----------------------------------------------------------------------------
fb_glyph1x:
    push rbx
    push rdx
    push r9
    push r10
    push r11
    cmp al,32
    jb .done
    cmp al,126
    ja .done
    cmp edi,0
    jl .done
    cmp esi,0
    jl .done
    mov edx,[width]
    sub edx,8
    cmp edi,edx
    jg .done
    mov edx,[height]
    sub edx,8
    cmp esi,edx
    jg .done
    movzx ebx,al
    sub ebx,32
    lea r11,[font]
    lea r11,[r11+rbx*8]
    mov eax,esi
    mov r9d,[stride]
    imul rax,r9
    mov edx,edi
    add rax,rdx
    mov r10,[fb]
    lea r10,[r10+rax*4]
    shl r9,2
    mov edx,8
.row:
    mov bl,[r11]
    inc r11
    mov rax,r10
    push rdx
    mov edx,8
.px:
    shr bl,1
    jnc .bg
    mov [rax],ecx
    jmp .nxt_px
.bg:
    cmp r8d,0xff000000
    je .nxt_px
    mov [rax],r8d
.nxt_px:
    add rax,4
    dec edx
    jnz .px
    pop rdx
    add r10,r9
    dec edx
    jnz .row
.done:
    pop r11
    pop r10
    pop r9
    pop rdx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; fb_text1x(edi=x, esi=y, rdx=zstr, ecx=fg, r8d=bg) -> eax=end_x
; ----------------------------------------------------------------------------
fb_text1x:
    push rbx
    push r12
    mov r12,rdx
    mov ebx,edi
.lp:
    mov al,[r12]
    inc r12
    test al,al
    jz .done
    mov edi,ebx
    call fb_glyph1x
    add ebx,8
    jmp .lp
.done:
    mov eax,ebx
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; fb_text1x_clip(edi=x, esi=y, rdx=zstr, ecx=fg, r8d=bg, r9d=max_x) -> eax=end_x
; Draws 1x text stopping cleanly before max_x (zero horizontal overflow!).
; ----------------------------------------------------------------------------
fb_text1x_clip:
    push rbx
    push r12
    push r13
    mov r12,rdx
    mov ebx,edi
    mov r13d,r9d
.lp:
    mov al,[r12]
    inc r12
    test al,al
    jz .done
    lea edx,[ebx+8]
    cmp edx,r13d
    jg .done
    mov edi,ebx
    call fb_glyph1x
    add ebx,8
    jmp .lp
.done:
    mov eax,ebx
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; fb_text2x(edi=x, esi=y, rdx=zstr, ecx=fg, r8d=bg) -> eax=end_x
; Supports r8d == 0xFF000000 for transparent background.
; ----------------------------------------------------------------------------
fb_text2x:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdx
    mov r13d,edi
    mov r14d,esi
    mov r15d,[stride]
    shl r15,2
.ch:
    movzx eax,byte [r12]
    inc r12
    test al,al
    jz .done
    cmp al,32
    jb .next
    cmp al,126
    ja .next
    cmp r13d,0
    jl .next
    cmp r14d,0
    jl .done
    mov edx,[width]
    sub edx,16
    cmp r13d,edx
    jg .done
    mov edx,[height]
    sub edx,16
    cmp r14d,edx
    jg .done
    sub eax,32
    lea rbx,[font]
    lea rbx,[rbx+rax*8]
    mov eax,r14d
    mov edx,[stride]
    imul rax,rdx
    mov edx,r13d
    add rax,rdx
    mov rdi,[fb]
    lea rdi,[rdi+rax*4]
    mov edx,8
.row:
    mov al,[rbx]
    inc rbx
    mov rsi,rdi
    lea r9,[rdi+r15]
    push rdx
    mov edx,8
.px:
    shr al,1
    jnc .bg
    mov [rsi],ecx
    mov [rsi+4],ecx
    mov [r9],ecx
    mov [r9+4],ecx
    jmp .np
.bg:
    cmp r8d,0xff000000
    je .np
    mov [rsi],r8d
    mov [rsi+4],r8d
    mov [r9],r8d
    mov [r9+4],r8d
.np:
    add rsi,8
    add r9,8
    dec edx
    jnz .px
    pop rdx
    lea rdi,[rdi+r15*2]
    dec edx
    jnz .row
.next:
    add r13d,16
    jmp .ch
.done:
    mov eax,r13d
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Formatting helpers (tui_fmt_u64, tui_fmt_s64, tui_fmt_hex16, tui_fmt_fixed1)
; ----------------------------------------------------------------------------
tui_fmt_u64:
    push rbx
    push r12
    push r13
    sub rsp,32
    mov r12,rdi
    mov r13d,edx
    movzx ebx,cl
    lea r8,[rsp+31]
    mov byte [r8],0
    mov rax,rsi
    xor r9d,r9d
    test rax,rax
    jnz .div
    dec r8
    mov byte [r8],'0'
    inc r9d
    jmp .pad
.div:
    test rax,rax
    jz .pad
    xor edx,edx
    mov rcx,10
    div rcx
    add dl,'0'
    dec r8
    mov [r8],dl
    inc r9d
    jmp .div
.pad:
    mov rdi,r12
    cmp r9d,r13d
    jae .cp
    mov ecx,r13d
    sub ecx,r9d
    mov al,bl
    rep stosb
.cp:
    mov rsi,r8
    mov ecx,r9d
    inc ecx
    rep movsb
    mov rax,r12
    add rsp,32
    pop r13
    pop r12
    pop rbx
    ret

tui_fmt_s64:
    ; rdi=buf, rsi=signed_i64 -> rax=buf
    test rsi,rsi
    jns .pos
    mov byte [rdi],'-'
    inc rdi
    neg rsi
    xor edx,edx
    mov cl,' '
    call tui_fmt_u64
    dec rax
    ret
.pos:
    xor edx,edx
    mov cl,' '
    jmp tui_fmt_u64

tui_fmt_hex16:
    push rcx
    push rdx
    mov ecx,4
.lp:
    rol ax,4
    mov dl,al
    and dl,0x0f
    add dl,'0'
    cmp dl,'9'
    jbe .st
    add dl,7
.st:
    mov [rdi],dl
    inc rdi
    dec ecx
    jnz .lp
    pop rdx
    pop rcx
    ret

tui_fmt_fixed1:
    push rbx
    push r12
    mov r12,rdi
    mov rax,rsi
    xor edx,edx
    mov rcx,10
    div rcx
    mov rbx,rdx
    mov rdi,r12
    mov rsi,rax
    xor edx,edx
    mov cl,' '
    call tui_fmt_u64
    mov rdi,r12
.z:
    cmp byte [rdi],0
    je .dot
    inc rdi
    jmp .z
.dot:
    mov byte [rdi],'.'
    add bl,'0'
    mov [rdi+1],bl
    mov byte [rdi+2],0
    mov rax,r12
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tui_draw_seg_bar(edi=x, esi=y, edx=w, ecx=h, r8d=pct_0_100, r9d=fill_col)
; ----------------------------------------------------------------------------
tui_draw_seg_bar:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi
    mov r13d,esi
    mov r14d,edx
    mov r15d,ecx
    push r8
    push r9
    mov r8d,[os_theme+TH_BG_TRACK]
    mov r9d,[os_theme+TH_BORDER]
    call fb_box
    pop r9
    pop r8
    cmp r8d,100
    jbe .pct_ok
    mov r8d,100
.pct_ok:
    lea eax,[r14d-4]
    imul eax,r8d
    xor edx,edx
    mov ecx,100
    div ecx
    mov ebx,eax
    xor ecx,ecx
    lea r14d,[r14d-4]
.seg:
    lea eax,[ecx+4]
    cmp eax,r14d
    ja .done
    push rcx
    push r9
    lea edi,[r12d+2]
    add edi,ecx
    lea esi,[r13d+2]
    mov edx,4
    lea eax,[r15d-4]
    cmp ecx,ebx
    jb .lit
    mov r8d,[os_theme+TH_GRID]
    jmp .draw
.lit:
    mov r8d,r9d
.draw:
    mov ecx,eax
    call fb_rect
    pop r9
    pop rcx
    add ecx,6
    jmp .seg
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tui_draw_spark(edi=x, esi=y, edx=w, ecx=h, r8=hist_ptr, r9d=count,
;                r10d=bar_col, r11d=cap_col)
; ----------------------------------------------------------------------------
tui_draw_spark:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40
    mov [rsp+0],edi
    mov [rsp+4],esi
    mov [rsp+8],edx
    mov [rsp+12],ecx
    mov [rsp+16],r8
    mov [rsp+24],r9d
    mov [rsp+28],r10d
    mov [rsp+32],r11d

    mov r8d,[os_theme+TH_BG_PLOT]
    mov r9d,[os_theme+TH_BORDER]
    call fb_box

    mov ebx,1
.grid:
    mov eax,[rsp+12]
    sub eax,4
    imul eax,ebx
    shr eax,2
    add eax,[rsp+4]
    add eax,2
    mov edi,[rsp+0]
    add edi,2
    mov esi,eax
    mov edx,[rsp+8]
    sub edx,4
    mov ecx,1
    mov r8d,[os_theme+TH_GRID]
    call fb_rect
    inc ebx
    cmp ebx,4
    jb .grid

    mov eax,[rsp+8]
    sub eax,34
    xor edx,edx
    mov ecx,[rsp+24]
    div ecx
    cmp eax,2
    jae .step_ok
    mov eax,2
.step_ok:
    mov r14d,eax
    lea r15d,[eax-1]
    cmp r15d,1
    jae .bw_ok
    mov r15d,1
.bw_ok:
    mov edi,[rsp+0]
    add edi,4
    mov esi,[rsp+4]
    add esi,4
    lea rdx,[k_ax_100]
    cmp dword [rsp+24],32
    jne .ax_hi
    lea rdx,[k_ax_250]
.ax_hi:
    mov ecx,[os_theme+TH_DIM]
    mov r8d,[os_theme+TH_BG_PLOT]
    call fb_text1x

    mov edi,[rsp+0]
    add edi,4
    mov esi,[rsp+12]
    shr esi,1
    add esi,[rsp+4]
    sub esi,4
    lea rdx,[k_ax_50]
    cmp dword [rsp+24],32
    jne .ax_mid
    lea rdx,[k_ax_125]
.ax_mid:
    mov ecx,[os_theme+TH_DIM]
    mov r8d,[os_theme+TH_BG_PLOT]
    call fb_text1x

    mov edi,[rsp+0]
    add edi,4
    mov esi,[rsp+4]
    add esi,[rsp+12]
    sub esi,11
    lea rdx,[k_ax_0]
    mov ecx,[os_theme+TH_DIM]
    mov r8d,[os_theme+TH_BG_PLOT]
    call fb_text1x

    xor r12d,r12d
    mov r13d,[rsp+0]
    add r13d,30
.bar:
    cmp r12d,[rsp+24]
    jae .done
    mov rax,[rsp+16]
    movzx eax,byte [rax+r12]
    cmp eax,100
    jbe .v_ok
    mov eax,100
.v_ok:
    test eax,eax
    jz .next_bar
    mov ecx,[rsp+12]
    sub ecx,6
    imul eax,ecx
    xor edx,edx
    mov ebx,100
    div ebx
    test eax,eax
    jnz .bh_ok
    mov eax,1
.bh_ok:
    mov ebx,eax
    mov esi,[rsp+4]
    add esi,[rsp+12]
    sub esi,3
    sub esi,ebx
    mov edi,r13d
    mov edx,r15d
    mov ecx,ebx
    mov r8d,[rsp+28]
    call fb_rect
    mov edi,r13d
    mov edx,r15d
    mov ecx,2
    cmp ebx,2
    cmovb ecx,ebx
    mov r8d,[rsp+32]
    call fb_rect
.next_bar:
    add r13d,r14d
    inc r12d
    jmp .bar
.done:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Hardware Telemetry Probing & Sampling (GA102 BAR0 + R610 GSP-RM)
; ----------------------------------------------------------------------------
tui_probe_hw_info:
    push rbx
    push rcx
    mov dword [hud_pcie_gen],3
    mov dword [hud_pcie_width],16
    mov dword [hud_pstate_num],0
    mov rbx,[gpu_ecam]
    test rbx,rbx
    jz .no_ecam
    movzx ecx,byte [rbx+0x34]
    and ecx,0xfc
.cap_lp:
    test ecx,ecx
    jz .no_ecam
    cmp byte [rbx+rcx],0x10
    je .cap_found
    movzx ecx,byte [rbx+rcx+1]
    and ecx,0xfc
    jmp .cap_lp
.cap_found:
    movzx eax,word [rbx+rcx+0x12]
    mov edx,eax
    and edx,0x0f
    test edx,edx
    jz .no_ecam
    mov [hud_pcie_gen],edx
    shr eax,4
    and eax,0x3f
    test eax,eax
    jz .no_ecam
    mov [hud_pcie_width],eax
.no_ecam:
    mov dx,[timer_port]
    test dx,dx
    jz .no_tmr
    in eax,dx
    and eax,0xffffff
    mov [hud_pm_last],eax
    mov [hud_idle_pm],eax
.no_tmr:
    mov qword [hud_uptime_ticks],0
    mov qword [hud_wait_busy],0
    mov qword [hud_wait_tot],0
    mov byte [hud_cur_gpu_pct],0
    lea rdi,[hud_gpu_hist]
    xor eax,eax
    mov ecx,40
    rep stosb
    lea rdi,[hud_tps_hist]
    mov ecx,32
    rep stosb
    call tui_query_pstate
    call tui_query_temp
    pop rcx
    pop rbx
    ret

tui_query_temp:
    push rbx
    push rdi
    push rcx
    lea rdi,[m2_params]
    mov ecx,1432
    call m2_zero
    mov dword [m2_params+0],1
    mov dword [m2_params+4],0
    mov dword [m2_params+8],44
    mov dword [m2_params+12],0
    mov dword [m2_params+16],0
    mov dword [m2_params+20],1
    mov dword [m2_params+24+8],THERM_OP_READ_SENS
    mov dword [m2_params+24+12],0
    mov bl,[draw_enabled]
    mov byte [draw_enabled],0
    mov edi,[m2_static_sum+24]
    mov esi,[m2_static_sum+40]
    mov edx,M2_CTRL_THERM_EXEC2
    lea rcx,[m2_params]
    mov r8d,1432
    call m2_rm_control
    mov [draw_enabled],bl
    test eax,eax
    jz .done
    cmp dword [m2_params+24+4],0
    je .done
    cmp dword [m2_params+24+0],0
    jne .done
    mov eax,[m2_params+24+16]
    test eax,eax
    jle .done
    cmp eax,200
    jbe .got_c
    shr eax,8
.got_c:
    mov [hud_temp_c],eax
.done:
    pop rcx
    pop rdi
    pop rbx
    ret

tui_query_pstate:
    push rbx
    mov bl,[draw_enabled]
    mov byte [draw_enabled],0
    mov dword [m2_params],0
    mov edi,M2_H_CLIENT
    mov esi,M2_H_SUBDEV
    mov edx,M2_CTRL_PERF_PSTATE
    lea rcx,[m2_params]
    mov r8d,4
    call m2_rm_control
    mov [draw_enabled],bl
    test eax,eax
    jz .done
    mov eax,[m2_params]
    test eax,eax
    jz .done
    bsr ecx,eax
    mov [hud_pstate_num],ecx
.done:
    pop rbx
    ret

tui_tick_uptime:
    push rdx
    mov dx,[timer_port]
    test dx,dx
    jz .done
    in eax,dx
    and eax,0xffffff
    mov edx,eax
    sub edx,[hud_pm_last]
    and edx,0xffffff
    add [hud_uptime_ticks],rdx
    mov [hud_pm_last],eax
.done:
    pop rdx
    ret

tui_push_gpu_sample:
    push rbx
    push rcx
    push rdx
    push rdi
    push rsi
    mov rbx,[gpu_bar0]
    test rbx,rbx
    jz .no_t
    mov eax,[rbx+NV_THERM_TSENSOR]
    test eax,0x20000000
    jz .no_t
    and eax,0x0001fff8
    shr eax,8
    mov [hud_temp_c],eax
.no_t:
    mov rcx,[hud_wait_tot]
    test rcx,rcx
    jz .idle_sample
    mov rax,[hud_wait_busy]
    mov qword [hud_wait_tot],0
    mov qword [hud_wait_busy],0
    imul rax,100
    xor edx,edx
    div rcx
    cmp eax,100
    jbe .got_pct
    mov eax,100
    jmp .got_pct
.idle_sample:
    xor eax,eax
    test rbx,rbx
    jz .got_pct
    test dword [rbx+NV_PGRAPH_STATUS],1
    jz .got_pct
    mov eax,100
.got_pct:
    mov [hud_cur_gpu_pct],al
    lea rdi,[hud_gpu_hist]
    lea rsi,[hud_gpu_hist+1]
    mov ecx,39
    rep movsb
    mov [hud_gpu_hist+39],al
    pop rsi
    pop rdi
    pop rdx
    pop rcx
    pop rbx
    ret

tui_push_tps_sample:
    push rcx
    push rdx
    push rdi
    push rsi
    mov eax,edi
    imul eax,100
    xor edx,edx
    mov ecx,2500
    div ecx
    cmp eax,100
    jbe .ok
    mov eax,100
.ok:
    push rax
    lea rdi,[hud_tps_hist]
    lea rsi,[hud_tps_hist+1]
    mov ecx,31
    rep movsb
    pop rax
    mov [hud_tps_hist+31],al
    pop rsi
    pop rdi
    pop rdx
    pop rcx
    ret

; ----------------------------------------------------------------------------
; tui_draw_hud_cards() - Draws the 5 static nvtop card frames inside Right Pane
; Called by wm_render_right_pane when wm_right_mode == WM_MODE_HUD!
; ----------------------------------------------------------------------------
tui_draw_hud_cards:
    push rbx
    push r12
    ; Clear Right Pane inner canvas
    mov edi,796
    mov esi,92
    mov edx,464
    mov ecx,664
    mov r8d,[os_theme+TH_BG_CANVAS]
    call fb_rect

    ; Card 1: GPU HARDWARE (y=98..197, h=100)
    mov edi,HUD_X
    mov esi,98
    mov edx,HUD_W
    mov ecx,100
    mov r8d,[os_theme+TH_BG_PANEL]
    mov r9d,[os_theme+TH_BORDER]
    call fb_box
    mov edi,812
    mov esi,94
    mov rdx,[gpu_name_ptr]
    test rdx,rdx
    jnz .c1_nm
    lea rdx,[k_hud_c1]
.c1_nm:
    mov ecx,[os_theme+TH_ACCENT]
    mov r8d,[os_theme+TH_BG_CANVAS]
    call fb_text1x

    ; Card 1 static hardware lines
    mov edi,HUD_IN_X
    mov esi,112
    lea rdx,[k_hud_pcie]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov esi,[hud_pcie_gen]
    xor edx,edx
    mov cl,' '
    call tui_fmt_u64
    mov edi,898
    mov esi,112
    lea rdx,[hud_str_buf]
    mov ecx,[os_theme+TH_TEXT]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    mov edi,906
    mov esi,112
    lea rdx,[k_hud_x]
    mov ecx,[os_theme+TH_TEXT]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov esi,[hud_pcie_width]
    xor edx,edx
    mov cl,' '
    call tui_fmt_u64
    mov edi,922
    mov esi,112
    lea rdx,[hud_str_buf]
    mov ecx,[os_theme+TH_TEXT]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov dword [hud_str_buf+0],'ID: '
    mov eax,[gpu_pci_id]
    lea rdi,[hud_str_buf+4]
    call tui_fmt_hex16
    mov byte [hud_str_buf+8],':'
    mov eax,[gpu_pci_id]
    shr eax,16
    lea rdi,[hud_str_buf+9]
    call tui_fmt_hex16
    mov byte [hud_str_buf+13],0
    mov edi,964
    mov esi,112
    lea rdx,[hud_str_buf]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov edi,HUD_IN_X
    mov esi,128
    mov rdx,[gpu_arch_ptr]
    test rdx,rdx
    jnz .c1_ar
    lea rdx,[k_hud_arch]
.c1_ar:
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    ; Card 2: GPU COMPUTE UTIL (y=205..364, h=160)
    mov edi,HUD_X
    mov esi,205
    mov edx,HUD_W
    mov ecx,160
    mov r8d,[os_theme+TH_BG_PANEL]
    mov r9d,[os_theme+TH_BORDER]
    call fb_box
    mov edi,812
    mov esi,201
    lea rdx,[k_hud_c2]
    mov ecx,[os_theme+TH_LIME]
    mov r8d,[os_theme+TH_BG_CANVAS]
    call fb_text1x

    ; Card 3: GDDR6X MEMORY (y=372..487, h=116)
    mov edi,HUD_X
    mov esi,372
    mov edx,HUD_W
    mov ecx,116
    mov r8d,[os_theme+TH_BG_PANEL]
    mov r9d,[os_theme+TH_BORDER]
    call fb_box
    mov edi,812
    mov esi,368
    lea rdx,[k_hud_c3]
    mov ecx,[os_theme+TH_VIOLET]
    mov r8d,[os_theme+TH_BG_CANVAS]
    call fb_text1x

    ; Card 4: INFERENCE & CONTEXT (y=495..652, h=158)
    mov edi,HUD_X
    mov esi,495
    mov edx,HUD_W
    mov ecx,158
    mov r8d,[os_theme+TH_BG_PANEL]
    mov r9d,[os_theme+TH_BORDER]
    call fb_box
    mov edi,812
    mov esi,491
    lea rdx,[k_hud_c4]
    mov ecx,[os_theme+TH_AMBER]
    mov r8d,[os_theme+TH_BG_CANVAS]
    call fb_text1x

    ; Card 5: RING-0 RUNTIME (y=660..751, h=92)
    mov edi,HUD_X
    mov esi,660
    mov edx,HUD_W
    mov ecx,92
    mov r8d,[os_theme+TH_BG_PANEL]
    mov r9d,[os_theme+TH_BORDER]
    call fb_box
    mov edi,812
    mov esi,656
    lea rdx,[k_hud_c5]
    mov ecx,[os_theme+TH_TEAL]
    mov r8d,[os_theme+TH_BG_CANVAS]
    call fb_text1x

    mov edi,HUD_IN_X
    mov esi,674
    lea rdx,[k_hud_host]
    mov ecx,[os_theme+TH_TEXT]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    mov edi,HUD_IN_X
    mov esi,704
    lea rdx,[k_hud_kvarch]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    mov edi,HUD_IN_X
    mov esi,719
    lea rdx,[k_hud_io]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tui_hud_refresh_cards() - Redraws dynamic metrics inside Right-Pane HUD cards
; (Only called when wm_right_mode == WM_MODE_HUD!)
; ----------------------------------------------------------------------------
tui_hud_refresh_cards:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    ; === Card 1: P-State & Die Temp ===
    mov edi,HUD_IN_X
    mov esi,146
    lea rdx,[k_hud_pstat]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov esi,[hud_pstate_num]
    xor edx,edx
    mov cl,' '
    call tui_fmt_u64
    mov edi,874
    mov esi,146
    lea rdx,[hud_str_buf]
    mov ecx,[os_theme+TH_LIME]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    mov edi,898
    mov esi,146
    mov rdx,[gpu_tdp_ptr]
    test rdx,rdx
    jnz .c1_tdp
    lea rdx,[k_hud_boost]
.c1_tdp:
    mov ecx,[os_theme+TH_ACCENT]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov edi,HUD_IN_X
    mov esi,168
    lea rdx,[k_hud_temp]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov eax,[hud_temp_c]
    mov ebx,[os_theme+TH_GREEN]
    cmp eax,58
    jb .tc_ok
    mov ebx,[os_theme+TH_AMBER]
    cmp eax,75
    jb .tc_ok
    mov ebx,[os_theme+TH_RED]
.tc_ok:
    lea rdi,[hud_str_buf]
    mov esi,eax
    mov edx,2
    mov cl,' '
    call tui_fmt_u64
    mov edi,866
    mov esi,168
    lea rdx,[hud_str_buf]
    mov ecx,ebx
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    mov edi,886
    mov esi,168
    lea rdx,[k_hud_degc]
    mov ecx,ebx
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov eax,[hud_temp_c]
    imul eax,100
    xor edx,edx
    mov ecx,95
    div ecx
    mov r8d,eax
    mov edi,914
    mov esi,166
    mov edx,296
    mov ecx,12
    mov r9d,ebx
    call tui_draw_seg_bar
    mov edi,1216
    mov esi,168
    lea rdx,[k_hud_95c]
    mov ecx,[os_theme+TH_DIM]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    ; === Card 2: GPU Core Util + 40-Sample Sparkline ===
    mov edi,HUD_IN_X
    mov esi,221
    lea rdx,[k_hud_core]
    mov ecx,[os_theme+TH_TEXT]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    movzx eax,byte [hud_cur_gpu_pct]
    mov ebx,[os_theme+TH_GREEN]
    cmp eax,50
    jb .gc_ok
    mov ebx,[os_theme+TH_ACCENT]
    cmp eax,85
    jb .gc_ok
    mov ebx,[os_theme+TH_AMBER]
.gc_ok:
    mov edi,856
    mov esi,219
    mov edx,342
    mov ecx,13
    mov r8d,eax
    mov r9d,ebx
    call tui_draw_seg_bar

    lea rdi,[hud_str_buf]
    movzx esi,byte [hud_cur_gpu_pct]
    mov edx,3
    mov cl,' '
    call tui_fmt_u64
    mov edi,1204
    mov esi,221
    lea rdx,[hud_str_buf]
    mov ecx,ebx
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    mov edi,1230
    mov esi,221
    lea rdx,[k_hud_pct]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov edi,HUD_IN_X
    mov esi,239
    mov edx,HUD_IN_W
    mov ecx,100
    lea r8,[hud_gpu_hist]
    mov r9d,40
    mov r10d,[os_theme+TH_SPARK_BODY]
    mov r11d,[os_theme+TH_ACCENT]
    call tui_draw_spark

    mov edi,HUD_IN_X
    mov esi,346
    lea rdx,[k_hud_gr_idle]
    mov ecx,[os_theme+TH_MUTED]
    cmp dword [q35_hud_metrics+HM_INFERRING],0
    je .gr_ft
    lea rdx,[k_hud_gr_busy]
    mov ecx,[os_theme+TH_LIME]
.gr_ft:
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    ; === Card 3: GDDR6X VRAM ===
    mov r13,[m1_usable_fb]
    shr r13,20
    test r13,r13
    jnz .vr_nz
    mov r13,24576
.vr_nz:
    mov r14,[m2_vram_limit]
    sub r14,[m2_vram_cur]
    shr r14,20
    mov r15,r13
    sub r15,r14
    jns .vr_ok
    xor r15d,r15d
.vr_ok:
    mov rax,r15
    imul rax,100
    xor edx,edx
    div r13
    mov ebx,eax

    mov edi,HUD_IN_X
    mov esi,386
    lea rdx,[k_hud_vram]
    mov ecx,[os_theme+TH_TEXT]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov r9d,[os_theme+TH_VIOLET]
    cmp ebx,92
    jb .vc_ok
    mov r9d,[os_theme+TH_AMBER]
.vc_ok:
    push r9
    mov edi,856
    mov esi,384
    mov edx,342
    mov ecx,13
    mov r8d,ebx
    call tui_draw_seg_bar
    pop r9

    lea rdi,[hud_str_buf]
    mov esi,ebx
    mov edx,3
    mov cl,' '
    call tui_fmt_u64
    mov edi,1204
    mov esi,386
    lea rdx,[hud_str_buf]
    mov ecx,r9d
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    mov edi,1230
    mov esi,386
    lea rdx,[k_hud_pct]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov edi,HUD_IN_X
    mov esi,406
    lea rdx,[k_hud_used]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov rsi,r15
    mov edx,5
    mov cl,' '
    call tui_fmt_u64
    mov edi,866
    mov esi,406
    lea rdx,[hud_str_buf]
    mov ecx,[os_theme+TH_TEXT]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    mov edi,910
    mov esi,406
    lea rdx,[k_hud_slash]
    mov ecx,[os_theme+TH_DIM]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov rsi,r13
    mov edx,5
    mov cl,' '
    call tui_fmt_u64
    mov edi,926
    mov esi,406
    lea rdx,[hud_str_buf]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    mov edi,974
    mov esi,406
    lea rdx,[k_hud_mib]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov edi,HUD_IN_X
    mov esi,422
    lea rdx,[k_hud_free]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov rsi,r14
    mov edx,5
    mov cl,' '
    call tui_fmt_u64
    mov edi,866
    mov esi,422
    lea rdx,[hud_str_buf]
    mov ecx,[os_theme+TH_LIME]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    mov edi,914
    mov esi,422
    lea rdx,[k_hud_huge]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    ; Stacked VRAM composition bar (w=436, inner=434)
    mov edi,HUD_IN_X
    mov esi,438
    mov edx,HUD_IN_W
    mov ecx,10
    mov r8d,[os_theme+TH_BG_TRACK]
    mov r9d,[os_theme+TH_BORDER]
    call fb_box

    mov ebp,HUD_IN_X+1
    mov rax,[q35_hud_metrics+HM_WTS_MB]
    imul rax,434
    xor edx,edx
    div r13
    mov r14d,eax
    mov edi,ebp
    mov esi,439
    mov edx,r14d
    mov ecx,8
    mov r8d,[os_theme+TH_ACCENT]
    call fb_rect
    add ebp,r14d

    mov rax,[q35_hud_metrics+HM_KV_MB]
    imul rax,434
    xor edx,edx
    div r13
    mov r14d,eax
    mov edi,ebp
    mov esi,439
    mov edx,r14d
    mov ecx,8
    mov r8d,[os_theme+TH_AMBER]
    call fb_rect
    add ebp,r14d

    mov rax,r15
    imul rax,434
    xor edx,edx
    div r13
    add eax,HUD_IN_X+1
    sub eax,ebp
    jle .leg
    mov edi,ebp
    mov esi,439
    mov edx,eax
    mov ecx,8
    mov r8d,[os_theme+TH_VIOLET]
    call fb_rect
.leg:
    mov edi,810
    mov esi,459
    mov edx,6
    mov ecx,6
    mov r8d,[os_theme+TH_ACCENT]
    call fb_rect
    mov edi,820
    mov esi,458
    lea rdx,[k_leg_wts]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov edi,920
    mov esi,459
    mov edx,6
    mov ecx,6
    mov r8d,[os_theme+TH_AMBER]
    call fb_rect
    mov edi,930
    mov esi,458
    lea rdx,[k_leg_kv]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov edi,1030
    mov esi,459
    mov edx,6
    mov ecx,6
    mov r8d,[os_theme+TH_VIOLET]
    call fb_rect
    mov edi,1040
    mov esi,458
    lea rdx,[k_leg_imma]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    ; === Card 4: BIG 2x tok/s + Sparkline + 64K Context ===
    mov edi,HUD_IN_X
    mov esi,505
    mov edx,HUD_IN_W
    mov ecx,24
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_rect

    lea rdi,[hud_str_buf]
    mov rsi,[q35_hud_metrics+HM_CUR_TPS10]
    call tui_fmt_fixed1
    mov edi,812
    mov esi,507
    lea rdx,[hud_str_buf]
    mov ecx,[os_theme+TH_LIME]
    cmp qword [q35_hud_metrics+HM_CUR_TPS10],0
    jne .sp_col
    mov ecx,[os_theme+TH_MUTED]
.sp_col:
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text2x
    add eax,4
    mov edi,eax
    mov esi,515
    lea rdx,[k_hud_tps]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov edi,1112
    mov esi,515
    lea rdx,[k_hud_peak]
    mov ecx,[os_theme+TH_DIM]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov rsi,[q35_hud_metrics+HM_PEAK_TPS10]
    call tui_fmt_fixed1
    mov edi,1160
    mov esi,515
    lea rdx,[hud_str_buf]
    mov ecx,[os_theme+TH_AMBER]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov edi,HUD_IN_X
    mov esi,534
    mov edx,HUD_IN_W
    mov ecx,46
    lea r8,[hud_tps_hist]
    mov r9d,32
    mov r10d,[os_theme+TH_TPS_BODY]
    mov r11d,[os_theme+TH_AMBER]
    call tui_draw_spark

    mov rax,[q35_hud_metrics+HM_CTX_POS]
    mov rcx,[q35_hud_metrics+HM_CTX_MAX]
    test rcx,rcx
    jnz .ctx_nz
    mov ecx,65536
.ctx_nz:
    imul rax,100
    xor edx,edx
    div rcx
    mov ebx,eax

    mov edi,HUD_IN_X
    mov esi,590
    lea rdx,[k_hud_ctx]
    mov ecx,[os_theme+TH_TEXT]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov edi,856
    mov esi,588
    mov edx,342
    mov ecx,13
    mov r8d,ebx
    mov r9d,[os_theme+TH_TEAL]
    call tui_draw_seg_bar

    lea rdi,[hud_str_buf]
    mov esi,ebx
    mov edx,3
    mov cl,' '
    call tui_fmt_u64
    mov edi,1204
    mov esi,590
    lea rdx,[hud_str_buf]
    mov ecx,[os_theme+TH_TEAL]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    mov edi,1230
    mov esi,590
    lea rdx,[k_hud_pct]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov edi,HUD_IN_X
    mov esi,610
    lea rdx,[k_hud_toks]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov rsi,[q35_hud_metrics+HM_CTX_POS]
    mov edx,5
    mov cl,' '
    call tui_fmt_u64
    mov edi,866
    mov esi,610
    lea rdx,[hud_str_buf]
    mov ecx,[os_theme+TH_TEXT]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    mov edi,910
    mov esi,610
    lea rdx,[k_hud_slash]
    mov ecx,[os_theme+TH_DIM]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov rsi,[q35_hud_metrics+HM_CTX_MAX]
    mov edx,5
    mov cl,' '
    call tui_fmt_u64
    mov edi,926
    mov esi,610
    lea rdx,[hud_str_buf]
    mov ecx,[os_theme+TH_TEAL]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    mov edi,974
    mov esi,610
    lea rdx,[k_hud_fp16]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov edi,HUD_IN_X
    mov esi,628
    lea rdx,[k_hud_gen]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov rsi,[q35_hud_metrics+HM_TOTAL_GEN]
    mov edx,5
    mov cl,' '
    call tui_fmt_u64
    mov edi,866
    mov esi,628
    lea rdx,[hud_str_buf]
    mov ecx,[os_theme+TH_TEXT]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    mov edi,914
    mov esi,628
    lea rdx,[k_hud_turns]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    lea rdi,[hud_str_buf]
    mov rsi,[q35_hud_metrics+HM_TURNS]
    mov edx,3
    mov cl,' '
    call tui_fmt_u64
    mov edi,1026
    mov esi,628
    lea rdx,[hud_str_buf]
    mov ecx,[os_theme+TH_TEXT]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    ; === Card 5: Ring-0 Uptime & LAN Endpoint ===
    mov edi,HUD_IN_X
    mov esi,689
    lea rdx,[k_hud_uptm]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov rax,[hud_uptime_ticks]
    xor edx,edx
    mov rcx,3579545
    div rcx
    xor edx,edx
    mov rcx,3600
    div rcx
    mov r13,rax
    mov rax,rdx
    xor edx,edx
    mov rcx,60
    div rcx
    mov r14,rax
    mov r15,rdx

    lea rdi,[hud_str_buf]
    mov rsi,r13
    mov edx,2
    mov cl,'0'
    call tui_fmt_u64
    mov byte [hud_str_buf+2],':'
    lea rdi,[hud_str_buf+3]
    mov rsi,r14
    mov edx,2
    mov cl,'0'
    call tui_fmt_u64
    mov byte [hud_str_buf+5],':'
    lea rdi,[hud_str_buf+6]
    mov rsi,r15
    mov edx,2
    mov cl,'0'
    call tui_fmt_u64
    mov edi,866
    mov esi,689
    lea rdx,[hud_str_buf]
    mov ecx,[os_theme+TH_TEXT]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov edi,946
    mov esi,689
    lea rdx,[k_hud_64k]
    mov ecx,[os_theme+TH_TEAL]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    mov edi,HUD_IN_X
    mov esi,734
    mov edx,HUD_IN_W
    mov ecx,10
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_rect

    mov edi,HUD_IN_X
    mov esi,734
    lea rdx,[k_hud_net_lbl]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x

    cmp byte [net_up],0
    je .net_off
    lea rdi,[net_fmt_buf]
    mov esi,[net_ip]
    call net_fmt_ip
    mov rdi,rax
    lea r14,[net_fmt_buf+60]
    lea rsi,[k_hud_net_p8080]
    call http_buf_puts
    mov rsi,[net_name_ptr]
    call http_buf_puts
    lea rsi,[k_hud_net_rb]
    call http_buf_puts
    mov byte [rdi],0
    mov edi,866
    mov esi,734
    lea rdx,[net_fmt_buf]
    mov ecx,[os_theme+TH_ACCENT]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
    jmp .done
.net_off:
    mov edi,866
    mov esi,734
    lea rdx,[k_hud_net_off]
    mov ecx,[os_theme+TH_MUTED]
    mov r8d,[os_theme+TH_BG_PANEL]
    call fb_text1x
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tui_hud_refresh(edi=flags: bit0=query_pstate+temp, bit1=push_tps_hist)
; Always updates compact Top Bar telemetry; updates Right-Pane HUD cards ONLY
; when wm_right_mode == WM_MODE_HUD (never overwrites open C apps!).
; ----------------------------------------------------------------------------
tui_hud_refresh:
    push rbx
    mov ebx,edi
    cmp byte [tui_active],0
    je .ret
    cmp byte [draw_enabled],0
    je .ret

    call tui_tick_uptime
    call tui_push_gpu_sample
    test ebx,1
    jz .no_ps
    call tui_query_pstate
    call tui_query_temp
.no_ps:
    test ebx,2
    jz .no_tps
    mov edi,[q35_hud_metrics+HM_CUR_TPS10]
    call tui_push_tps_sample
.no_tps:
    ; Always update Top Bar live hardware strip + status pill + chat mode chip!
    call wm_draw_topbar
    call wm_draw_chat_mode_chip
    ; Only redraw nvtop cards if Right Pane is currently showing HUD!
    cmp byte [wm_right_mode],WM_MODE_HUD
    jne .ret
    call tui_hud_refresh_cards
.ret:
    pop rbx
    ret

; Compatibility entry points bridged to Split-Pane WM (os/wm_split.inc)
tui_draw_chrome:
    jmp wm_redraw_all

tui_clear_chat:
    jmp wm_clear_chat

tui_hud_idle_tick:
    jmp wm_idle_tick
