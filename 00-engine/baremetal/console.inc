serial_init:
    ; Probe 16550 UART scratch register (0x3ff) so real motherboards without
    ; COM1 do not spin on LSR or flood phantom 0xFF RX bytes.
    mov byte [serial_present],0
    mov dx,0x3ff
    mov al,0xa5
    out dx,al
    in al,dx
    cmp al,0xa5
    jne .no_uart
    mov al,0x5a
    out dx,al
    in al,dx
    cmp al,0x5a
    jne .no_uart
    mov byte [serial_present],1
    mov dx,0x3f9
    xor al,al
    out dx,al
    mov dx,0x3fb
    mov al,0x80
    out dx,al
    mov dx,0x3f8
    mov al,1
    out dx,al
    inc dx
    xor al,al
    out dx,al
    mov dx,0x3fb
    mov al,3
    out dx,al
    mov dx,0x3fa
    mov al,0xc7
    out dx,al
    mov dx,0x3fc
    mov al,0x0b
    out dx,al
.no_uart:
    ret
; Emit preserves all integer registers. The exception path uses UART alone.
emit_serial_only:
    cmp byte [serial_present],0
    je .done
    push rcx
    push rdx
    push rax
    mov ecx,65536
    mov dx,0x3fd
.wait:
    in al,dx
    test al,32
    jnz .send
    dec ecx
    jnz .wait
    jmp .out
.send:
    mov rax,[rsp]
    mov dx,0x3f8
    out dx,al
.out:
    pop rax
    pop rdx
    pop rcx
.done:
    ret

; Pre-ExitBootServices UEFI ConOut character output (preserves all GPRs).
emit_efi_conout:
    push rax
    push rcx
    push rdx
    push rdi
    push rsi
    push r8
    push r9
    push r10
    push r11
    sub rsp,16
    movzx edx,al
    mov [rsp],dx
    mov word [rsp+2],0
    mov rax,[system_table]
    test rax,rax
    jz .ce_done
    mov rdi,[rax+64]                    ; SystemTable->ConOut
    test rdi,rdi
    jz .ce_done
    mov rsi,rsp
    mov rax,[rdi+8]                     ; ConOut->OutputString
    call efi_call
.ce_done:
    add rsp,16
    pop r11
    pop r10
    pop r9
    pop r8
    pop rsi
    pop rdi
    pop rdx
    pop rcx
    pop rax
    ret

emit:
    call emit_serial_only
    cmp byte [efi_conout_en],0
    je .chk_draw
    call emit_efi_conout
    ret
.chk_draw:
    cmp byte [draw_enabled],0
    je .ret
    push rax
    push rcx
    push rdx
    push rdi
    push rsi
    push r8
    push r9
    push r10
    push r11
    call glyph
    pop r11
    pop r10
    pop r9
    pop r8
    pop rsi
    pop rdi
    pop rdx
    pop rcx
    pop rax
.ret:
    ret

; Scroll framebuffer region [scroll_top .. height) up by edx pixels, fill bottom with [background]
; When [tui_active] != 0, clips strictly to left chat viewport [vp_x0-4 .. vp_x1+8] x [scroll_top .. vp_y1]!
scroll_up_px:
    call mouse_hide                     ; or the scroll copies the arrow along; mouse_tick redraws it
    push rbx
%ifdef QWEN35_ENGINE
    cmp byte [tui_active],0
    jne .vp_scroll
%endif
    mov eax,[height]
    sub eax,[scroll_top]
    sub eax,edx
    jbe .done
    mov ecx,[stride]
    mov r10d,ecx
    shl r10,2                           ; pitch_bytes = stride * 4
    mov r11d,[scroll_top]
    imul r11,r10
    add r11,[fb]                        ; dst = fb + scroll_top * pitch_bytes
    mov ebx,edx
    imul rbx,r10
    lea rsi,[r11+rbx]                   ; src = dst + edx * pitch_bytes
    mov rdi,r11
    imul rax,r10                        ; copy_bytes = (height - scroll_top - edx) * pitch_bytes
    mov rcx,rax
    shr rcx,3
    rep movsq
    ; Fill bottom edx rows with [background]
    mov eax,[background]
    mov ecx,edx
    imul rcx,r10
    shr rcx,2
    rep stosd
    jmp .done
%ifdef QWEN35_ENGINE
.vp_scroll:
    push r12
    push r13
    push r14
    mov eax,[vp_y1]
    sub eax,[scroll_top]
    sub eax,edx
    jbe .vp_done
    mov r12d,eax                        ; copy_rows
    mov r13d,edx                        ; fill_rows
    mov r10d,[stride]
    shl r10,2                           ; pitch_bytes
    mov r14d,[vp_x1]
    sub r14d,[vp_x0]
    add r14d,16                         ; copy_width_px = (vp_x1 - vp_x0) + 16
    mov eax,[scroll_top]
    imul rax,r10
    mov ecx,[vp_x0]
    sub ecx,4
    shl rcx,2
    add rax,rcx
    add rax,[fb]                        ; dst_row = fb + scroll_top*pitch + (vp_x0-4)*4
    mov ebx,edx
    imul rbx,r10
    lea r11,[rax+rbx]                   ; src_row = dst_row + edx*pitch
.vp_cp:
    mov rdi,rax
    mov rsi,r11
    mov ecx,r14d
    rep movsd
    add rax,r10
    add r11,r10
    dec r12d
    jnz .vp_cp
    mov ebx,[background]
.vp_fl:
    mov rdi,rax
    mov eax,ebx
    mov ecx,r14d
    rep stosd
    mov rax,rdi
    mov ecx,r14d
    shl rcx,2
    sub rax,rcx
    add rax,r10
    dec r13d
    jnz .vp_fl
.vp_done:
    pop r14
    pop r13
    pop r12
%endif
.done:
    pop rbx
    ret

glyph:
    cmp byte [font_scale],2
    je .glyph_2x
    cmp al,13
    je .cr
    cmp al,10
    je .lf
    cmp al,32
    jb .done
    cmp al,126
    ja .done
    movzx esi,al
    sub esi,32
    lea rax,[font]
    lea rsi,[rax+rsi*8]
    mov eax,[cursor_y]
    mov edi,[stride]
    imul rax,rdi
    mov edx,[cursor_x]
    add rax,rdx
    mov rdi,[fb]
    lea rdi,[rdi+rax*4]
    mov r9d,[stride]
    shl r9,2
    mov edx,8
.row:
    lodsb
    mov ecx,8
    mov r8,rdi
.pixel:
    shr al,1
    mov r10d,[background]
    mov [r8],r10d
    jnc .black
    mov r10d,[foreground]
    mov [r8],r10d
.black:
    add r8,4
    dec ecx
    jnz .pixel
    add rdi,r9
    dec edx
    jnz .row
    add dword [cursor_x],8
    mov eax,[width]
    sub eax,8
    cmp [cursor_x],eax
    jbe .done
    mov dword [cursor_x],0
.lf:
    add dword [cursor_y],8
    mov eax,[height]
    sub eax,8
    cmp [cursor_y],eax
    jbe .done
    mov edx,8
    call scroll_up_px
    sub dword [cursor_y],8
    ret
.cr:
    mov dword [cursor_x],0
.done:
    ret

CHAT_FONT_SMALL  equ 0                 ; 8x8 cell, 10 px lines (default)
CHAT_FONT_MEDIUM equ 1                 ; 8x16 cell, 18 px lines
CHAT_FONT_LARGE  equ 2                 ; 16x16 cell, 18 px lines (the old chat font)

; Chat font (font_scale = 2): the 8x8 font drawn at the size chosen by
; [chat_font] (CHAT_FONT_*; /font small|medium|large). chat_font_tab holds
; per size: x scale, y scale, cell width, line pitch. Left margin 16 px.
.glyph_2x:
    cmp al,13
    je .cr2
    cmp al,10
    je .lf2
    cmp al,8
    je .bs2
    cmp al,32
    jb .done
    cmp al,126
    ja .done
    push rbx
    push r12
    movzx esi,al
    sub esi,32
    lea rax,[font]
    lea rsi,[rax+rsi*8]
    call chat_font_metrics              ; ebx = x scale, r12d = y scale
    mov eax,[cursor_y]
    mov edi,[stride]
    imul rax,rdi
    mov edx,[cursor_x]
    add rax,rdx
    mov rdi,[fb]
    lea rdi,[rdi+rax*4]
    mov r9d,[stride]
    shl r9,2                            ; pitch_bytes
    mov edx,8
.row2:
    lodsb
    mov ah,al                           ; keep the row bits for each repeated scanline
    mov r11d,r12d
.scan2:
    mov al,ah
    mov ecx,8
    mov r8,rdi
.pix2:
    shr al,1
    mov r10d,[background]
    jnc .put2
    mov r10d,[foreground]
.put2:
    mov [r8],r10d
    cmp ebx,1
    je .px1
    mov [r8+4],r10d
.px1:
    lea r8,[r8+rbx*4]
    dec ecx
    jnz .pix2
    add rdi,r9
    dec r11d
    jnz .scan2
    dec edx
    jnz .row2
    pop r12
    pop rbx
    call chat_font_cell                 ; eax = cell width, edx = line pitch
    add [cursor_x],eax
%ifdef QWEN35_ENGINE
    cmp byte [tui_active],0
    je .def_w2
    mov ecx,[vp_x1]
    sub ecx,eax
    cmp [cursor_x],ecx
    jbe .done
    mov eax,[vp_x0]
    mov [cursor_x],eax
    jmp .lf2
.def_w2:
%endif
    mov ecx,[width]
    sub ecx,16
    sub ecx,eax
    cmp [cursor_x],ecx
    jbe .done
    mov dword [cursor_x],16
.lf2:
    call chat_font_cell                 ; edx = line pitch
    add [cursor_y],edx
%ifdef QWEN35_ENGINE
    cmp byte [tui_active],0
    je .def_h2
    mov eax,[vp_y1]
    sub eax,edx
    cmp [cursor_y],eax
    jbe .done
    push rdx
    call scroll_up_px
    pop rdx
    sub [cursor_y],edx
    ret
.def_h2:
%endif
    mov eax,[height]
    sub eax,edx
    sub eax,6
    cmp [cursor_y],eax
    jbe .done
    push rdx
    call scroll_up_px
    pop rdx
    sub [cursor_y],edx
    ret
.cr2:
%ifdef QWEN35_ENGINE
    cmp byte [tui_active],0
    je .def_cr2
    mov eax,[vp_x0]
    mov [cursor_x],eax
    ret
.def_cr2:
%endif
    mov dword [cursor_x],16
    ret
.bs2:
    call chat_font_cell                 ; eax = cell width, edx = line pitch
    mov ecx,eax
    mov eax,[cursor_x]
%ifdef QWEN35_ENGINE
    cmp byte [tui_active],0
    je .def_bs2
    mov edx,[vp_x0]
    add edx,ecx
    cmp eax,edx
    jb .done
    jmp .do_bs2
.def_bs2:
%endif
    lea edx,[ecx+16]
    cmp eax,edx
    jb .done
.do_bs2:
    sub eax,ecx
    mov [cursor_x],eax
    ; Erase one cell (cell width x glyph height) with [background]
    push rbx
    push r12
    push rcx
    call chat_font_metrics              ; r12d = y scale
    pop rcx
    mov eax,[cursor_y]
    mov edi,[stride]
    imul rax,rdi
    mov edx,[cursor_x]
    add rax,rdx
    mov rdi,[fb]
    lea rdi,[rdi+rax*4]
    mov r9d,[stride]
    shl r9,2
    mov r10d,[background]
    lea edx,[r12d*8]                    ; glyph height = 8 * y scale
.bs_row:
    mov r8,rdi
    mov r11d,ecx
.bs_px:
    mov [r8],r10d
    add r8,4
    dec r11d
    jnz .bs_px
    add rdi,r9
    dec edx
    jnz .bs_row
    pop r12
    pop rbx
    ret

; chat_font_metrics -> ebx = x scale, r12d = y scale (for [chat_font])
chat_font_metrics:
    push rax
    call chat_font_entry
    movzx ebx,byte [rax+0]
    movzx r12d,byte [rax+1]
    pop rax
    ret
; chat_font_cell -> eax = cell width (px), edx = line pitch (px)
chat_font_cell:
    call chat_font_entry
    movzx edx,byte [rax+3]
    movzx eax,byte [rax+2]
    ret
; chat_font_entry -> rax = &chat_font_tab[min(chat_font, CHAT_FONT_LARGE)]
; Legacy (non-QWEN35_ENGINE) builds have no /font selector and stay on CHAT_FONT_LARGE.
chat_font_entry:
    push rcx
%ifdef QWEN35_ENGINE
    movzx ecx,byte [chat_font]
    cmp ecx,CHAT_FONT_LARGE
    jbe .ok
    mov ecx,CHAT_FONT_LARGE
.ok:
%else
    mov ecx,CHAT_FONT_LARGE
%endif
    lea rax,[chat_font_tab]
    lea rax,[rax+rcx*4]
    pop rcx
    ret

; print_dec(rax = unsigned u64) -> emits decimal ASCII
print_dec:
    push rbx
    push rcx
    push rdx
    sub rsp,32
    lea rbx,[rsp+31]
    mov byte [rbx],0
    test rax,rax
    jnz .div_lp
    dec rbx
    mov byte [rbx],'0'
    jmp .emit_str
.div_lp:
    test rax,rax
    jz .emit_str
    xor edx,edx
    mov rcx,10
    div rcx
    add dl,'0'
    dec rbx
    mov [rbx],dl
    jmp .div_lp
.emit_str:
    mov rdi,rbx
    call puts
    add rsp,32
    pop rdx
    pop rcx
    pop rbx
    ret

; ui_set_fg(edi = 0x00RRGGBB)
ui_set_fg:
    mov [foreground],edi
    ret

; ui_enter_chat() -> default header; ui_enter_chat_hdr(rdi = hdr_zstr)
ui_enter_chat:
    lea rdi,[k_ui_hdr]
ui_enter_chat_hdr:
    push rbx
    push r12
    push rdi                            ; save hdr_zstr
    mov dword [background],0x000d1117
    mov dword [foreground],0x00e6edf3
    mov byte [font_scale],2
    ; Fill full framebuffer with #0d1117
    mov rdi,[fb]
    mov rcx,[fb_size]
    shr rcx,2
    mov eax,0x000d1117
    rep stosd
    ; Draw 38px dark-slate header bar (#161b22)
    mov r12d,[stride]
    mov rdi,[fb]
    mov ecx,38
    imul rcx,r12
    mov eax,0x00161b22
    rep stosd
    ; Draw 2px electric-cyan accent stripe (#38bdf8) at y=38..39
    mov ecx,2
    imul rcx,r12
    mov eax,0x0038bdf8
    rep stosd
    ; Draw header title text in 1x font centered vertically (y=15) inside header bar
    mov byte [font_scale],1
    mov dword [background],0x00161b22
    mov dword [foreground],0x0038bdf8
    mov dword [cursor_x],16
    mov dword [cursor_y],15
    ; Draw header directly to GOP (avoid duplicating banner spam over serial on /clear)
    pop rbx                             ; rbx = hdr_zstr
.hdr_lp:
    mov al,[rbx]
    inc rbx
    test al,al
    jz .hdr_done
    call glyph
    jmp .hdr_lp
.hdr_done:
    ; Configure 2x scrolling chat viewport below header bar
    mov byte [font_scale],2
    mov dword [background],0x000d1117
    mov dword [foreground],0x00e6edf3
    mov dword [scroll_top],48
    mov dword [cursor_x],16
    mov dword [cursor_y],48
    pop r12
    pop rbx
    ret

; Helper: wait up to 15 ms for next COM1 UART RX byte (non-starving RDTSC wait)
; Returns al = byte, cf = 1 if received / cf = 0 on timeout
com1_read_timeout:
    push rbx
    push rdx
    call net_now_ms
    mov rbx,rax
.lp:
    mov dx,0x3fd
    in al,dx
    test al,1
    jnz .got
    mov ecx,400
.p:
    pause
    dec ecx
    jnz .p
    call net_now_ms
    sub rax,rbx
    cmp rax,15
    jb .lp
    clc
    pop rdx
    pop rbx
    ret
.got:
    mov dx,0x3f8
    in al,dx
    stc
    pop rdx
    pop rbx
    ret

; read_key_dual() -> polls COM1 serial (incl. VT100 ESC sequences) AND PS/2
; keyboard (scancode set 1 + 0xE0 arrows + F1-F3 + Tab + Esc + Ctrl+W).
; Returns ASCII or virtual keycode (0x81..0x84 arrows, 0x91..0x93 F1..F3) in al.
try_read_key_dual:
    mov byte [key_nonblock],1
    jmp read_key_dual.entry

read_key_dual:
    mov byte [key_nonblock],0
.entry:
    push rbx
    push rdx
    push r12
.poll:
    ; 1. Check COM1 UART RX ready (only when UART hardware was detected)
    cmp byte [serial_present],0
    je .chk_ps2
    mov dx,0x3fd
    in al,dx
    cmp al,0xff
    je .chk_ps2
    test al,1
    jz .chk_ps2
    mov dx,0x3f8
    in al,dx
    cmp al,27                           ; ESC or VT100 escape sequence?
    jne .done
    ; Peek for VT100 sequence within 15 ms
    call com1_read_timeout
    jnc .ret_esc
    cmp al,'['
    je .vt_csi
    cmp al,'O'
    je .vt_ss3
    jmp .ret_esc
.vt_ss3:
    call com1_read_timeout
    jnc .ret_esc
    cmp al,'H'
    je .ret_home
    cmp al,'F'
    je .ret_end
    cmp al,'P'
    je .ret_f1
    cmp al,'Q'
    je .ret_f2
    cmp al,'R'
    je .ret_f3
    jmp .ret_esc
.vt_csi:
    call com1_read_timeout
    jnc .ret_esc
    cmp al,'A'
    je .ret_up
    cmp al,'B'
    je .ret_dn
    cmp al,'C'
    je .ret_rt
    cmp al,'D'
    je .ret_lt
    cmp al,'H'
    je .ret_home
    cmp al,'F'
    je .ret_end
    cmp al,'5'                          ; \x1b[5~ Page Up
    je .vt_tilde_pgup
    cmp al,'6'                          ; \x1b[6~ Page Down
    je .vt_tilde_pgdn
    cmp al,'4'                          ; \x1b[4~ End
    je .vt_tilde_end
    cmp al,'1'
    jne .poll
    ; \x1b[1~ (Home), \x1b[11~ (F1), \x1b[12~ (F2), \x1b[13~ (F3)
    call com1_read_timeout
    jnc .ret_esc
    cmp al,'~'
    je .ret_home
    mov bl,al
    call com1_read_timeout              ; consume trailing '~'
    cmp bl,'1'
    je .ret_f1
    cmp bl,'2'
    je .ret_f2
    cmp bl,'3'
    je .ret_f3
    jmp .poll

.chk_ps2:
    ; 2. Check PS/2 keyboard output buffer full (skip 0xFF floating bus on USB-only boards)
    in al,0x64
    cmp al,0xff
    je .chk_usb
    test al,1
    jz .chk_usb
    test al,0x20
    jnz .drain_aux
    in al,0x60
    cmp al,0xe0
    je .set_e0
    cmp byte [ps2_e0],0
    jne .handle_e0
    cmp al,0x2a                         ; Left Shift press
    je .sh_on
    cmp al,0x36                         ; Right Shift press
    je .sh_on
    cmp al,0xaa                         ; Left Shift release
    je .sh_off
    cmp al,0xb6                         ; Right Shift release
    je .sh_off
    cmp al,0x1d                         ; Ctrl press
    je .ct_on
    cmp al,0x9d                         ; Ctrl release
    je .ct_off
    test al,0x80                        ; Ignore other key releases
    jnz .poll
    cmp al,0x01                         ; Esc
    je .ret_esc
    cmp al,0x0f                         ; Tab
    je .ret_tab
    cmp al,0x3b                         ; F1
    je .ret_f1
    cmp al,0x3c                         ; F2
    je .ret_f2
    cmp al,0x3d                         ; F3
    je .ret_f3
    cmp byte [ps2_ctrl],0
    je .ps2_norm
    cmp al,0x11                         ; Ctrl+W
    je .ret_ctrl_w
.ps2_norm:
    cmp al,0x3a
    jae .poll
    movzx ebx,al
    lea rdx,[ps2_map_lo]
    cmp byte [ps2_shift],0
    je .lookup
    lea rdx,[ps2_map_hi]
.lookup:
    mov al,[rdx+rbx]
    test al,al
    jz .poll
    jmp .done
.set_e0:
    mov byte [ps2_e0],1
    jmp .poll
.handle_e0:
    mov byte [ps2_e0],0
    test al,0x80
    jnz .poll
    cmp al,0x48
    je .ret_up
    cmp al,0x50
    je .ret_dn
    cmp al,0x4b
    je .ret_lt
    cmp al,0x4d
    je .ret_rt
    cmp al,0x49                         ; Page Up
    je .ret_pgup
    cmp al,0x51                         ; Page Down
    je .ret_pgdn
    cmp al,0x47                         ; Home
    je .ret_home
    cmp al,0x4f                         ; End
    je .ret_end
    jmp .poll
.sh_on:
    mov byte [ps2_shift],1
    jmp .poll
.sh_off:
    mov byte [ps2_shift],0
    jmp .poll
.chk_usb:
    ; 3. Poll USB xHCI HID Boot Keyboard (real hardware without PS/2 / COM1)
    call xhci_kbd_poll
    test al,al
    jnz .done
    call mouse_tick                     ; moves the cursor; KEY_MOUSE on a button or wheel event
    test al,al
    jnz .done
    jmp .idle
.ct_on:
    mov byte [ps2_ctrl],1
    jmp .poll
.ct_off:
    mov byte [ps2_ctrl],0
    jmp .poll
.drain_aux:
    in al,0x60
    jmp .poll
.ret_esc:
    mov al,27
    jmp .done
.ret_tab:
    mov al,9
    jmp .done
.ret_ctrl_w:
    mov al,23
    jmp .done
.ret_up:
    mov al,0x81
    jmp .done
.ret_dn:
    mov al,0x82
    jmp .done
.ret_lt:
    mov al,0x83
    jmp .done
.ret_rt:
    mov al,0x84
    jmp .done
.vt_tilde_pgup:
    call com1_read_timeout              ; consume '~'
.ret_pgup:
    mov al,0x85
    jmp .done
.vt_tilde_pgdn:
    call com1_read_timeout
.ret_pgdn:
    mov al,0x86
    jmp .done
.ret_home:
    mov al,0x87
    jmp .done
.vt_tilde_end:
    call com1_read_timeout
.ret_end:
    mov al,0x88
    jmp .done
.ret_f1:
    mov al,0x91
    jmp .done
.ret_f2:
    mov al,0x92
    jmp .done
.ret_f3:
    mov al,0x93
    jmp .done
.idle:
    cmp byte [key_nonblock],0
    je .idle_block
    xor eax,eax
    jmp .done
.idle_block:
    ; Poll bare-metal NIC in guest RAM (0 VMEXITs!) for ~4 ms before touching
    ; COM1/PS2 I/O ports so QEMU's main I/O thread (tap/e1000) never starves!
    call net_now_ms
    mov r12,rax
.idle_net:
    call net_poll
    mov ecx,500
.idle_p:
    pause
    dec ecx
    jnz .idle_p
    call net_now_ms
    sub rax,r12
    cmp rax,4
    jb .idle_net
%ifdef QWEN35_ENGINE
    call tui_hud_idle_tick
%endif
    jmp .poll
.done:
    pop r12
    pop rdx
    pop rbx
    ret

; read_line_dual(rdi=buf, esi=max_len) -> rax=len (NUL-terminated)
read_line_dual:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13d,esi
    xor ebx,ebx
.rd:
    call read_key_dual
    cmp al,13
    je .enter
    cmp al,10
    je .enter
    cmp al,8
    je .back
    cmp al,127
    je .back
    cmp al,32
    jb .rd
    cmp al,126
    ja .rd
    cmp ebx,r13d
    jae .rd
    mov [r12+rbx],al
    inc ebx
    call emit
    jmp .rd
.back:
    test ebx,ebx
    jz .rd
    dec ebx
    ; Erase on COM1 ("\b \b") and on GOP (single backspace glyph)
    mov al,8
    call emit_serial_only
    mov al,' '
    call emit_serial_only
    mov al,8
    call emit_serial_only
    cmp byte [draw_enabled],0
    je .rd
    mov al,8
    push rbx
    call glyph
    pop rbx
    jmp .rd
.enter:
    mov byte [r12+rbx],0
    call nl
    mov rax,rbx
    pop r13
    pop r12
    pop rbx
    ret
puts:
    push rdi
.loop:
    mov al,[rdi]
    inc rdi
    test al,al
    jz .done
    call emit
    jmp .loop
.done:
    pop rdi
    ret
nl:
    call gpu_restore_bar1_fb
    mov al,13
    call emit
    mov al,10
    jmp emit

; Restore physical BAR1 -> VRAM 0..256 MiB mapping if GSP-RM rebound BAR1_BLOCK
; on a single-GPU bare-metal system whose UEFI GOP framebuffer lives in BAR1.
gpu_restore_bar1_fb:
    cmp byte [bar1_watch_en],0
    je .ret
    push rax
    push rcx
    push rdx
    mov rax,[gpu_bar0]
    test rax,rax
    jz .done
    mov edx,[bar1_saved_vreg]
    cmp [rax+0x00b80f40],edx
    jne .rebind
    mov ecx,[bar1_saved_pbus]
    cmp [rax+0x00001704],ecx
    je .done
.rebind:
    ; GSP-RM changed BAR1_BLOCK -> force PHYSICAL|VID_MEM|PTR=0
    mov dword [rax+0x00b80f40],0
    mov dword [rax+0x00001704],0
    mfence
    mov ecx,1000000
.wait_bind:
    test dword [rax+0x00b80f50],3
    jz .bind_ok
    pause
    dec ecx
    jnz .wait_bind
.bind_ok:
    mov dword [bar1_saved_vreg],0
    mov dword [bar1_saved_pbus],0
    inc dword [bar1_restore_cnt]
.done:
    pop rdx
    pop rcx
    pop rax
.ret:
    ret
hex:
    push rbx
    push rcx
    mov rbx,rax
    mov ecx,16
.digit:
    rol rbx,4
    mov eax,ebx
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .emit
    add al,7
.emit:
    call emit
    loop .digit
    pop rcx
    pop rbx
    ret
report_gop:
    field k_fb,[fb]
    field k_bytes,[fb_size]
    say k_width
    mov eax,[width]
    call hex
    say k_height
    mov eax,[height]
    call hex
    say k_stride
    mov eax,[stride]
    call hex
    say k_format
    mov eax,[pixel_format]
    call hex
    field k_owner,[gop_owner]
    jmp nl
report_payload:
%ifdef GPU_TARGET_POLARIS
    ret                         ; microcode is linked in; no ESP payloads
%endif
    lea r12,[payloads]
    mov r13d,2
.loop:
    field k_payload,[r12]
    field k_bytes,[r12+8]
    mov rsi,[r12]
    mov rcx,[r12+8]
    call crc32
    push rax
    say k_crc
    pop rax
    call hex
    call nl
    add r12,16
    dec r13d
    jnz .loop
    ret
report_mem:
    field k_descriptor,[desc_size]
    say k_version
    mov eax,[desc_version]
    call hex
    call nl
    mov r12,[map_ptr]
    mov r13,[map_len]
.desc:
    say k_type
    mov eax,[r12]
    call hex
    field k_pa,[r12+8]
    field k_pages,[r12+24]
    call nl
    add r12,[desc_size]
    sub r13,[desc_size]
    jnz .desc
    ret
report_pat:
    say k_pat
    mov ecx,0x277
    rdmsr
    shl rdx,32
    or rax,rdx
    call hex
    say k_cr3
    mov rax,cr3
    call hex
    say k_xcr
%ifdef GPU_TARGET_POLARIS
    xor eax,eax
    mov rdx,cr4
    bt edx,18                   ; xgetbv #UDs without CR4.OSXSAVE
    jnc .no_xsave
%endif
    xor ecx,ecx
    xgetbv
%ifdef GPU_TARGET_POLARIS
.no_xsave:
%endif
    call hex
    mov eax,1
    cpuid
    bt edx,12
    jnc .tsc
    say k_mtrr
    mov ecx,0x2ff
    rdmsr
    call hex
.tsc:
    say k_tsc
    rdtsc
    shl rdx,32
    or rax,rdx
    call hex
    jmp nl

guest_test:
    mov dx,[timer_port]
    test dx,dx
    jz .no_timer
    in eax,dx
    mov esi,eax
    mov ecx,10000
.timer:
    in eax,dx
    sub eax,esi
    and eax,0xffffff
    jnz .advanced
    loop .timer
    jmp .bad
.advanced:
    push rax
    say k_timer
    pop rax
    call hex
    call nl
.no_timer:
    mov rdi,HIGH_TEST+0x7ffffffff
    call translate_cpu
    cmp rax,rdi
    jne .bad
    mov eax,edx
    and eax,0x109b
    cmp eax,0x9b
    jne .bad
    push rdx
    say k_high
    pop rax
    call hex
    call nl
    mov rdi,[high_assigned]
    test rdi,rdi
    jz .fb
    call translate_cpu
    cmp rax,rdi
    jne .bad
    push rdx
    say k_bar_map
    pop rax
    call hex
    call nl
.fb:
    mov r12,[fb]
    mov dword [r12+4],0x5588aa
    sfence
    mov r13d,[cursor_x]
    mov r14d,[cursor_y]
    mov dword [cursor_x],0
    mov dword [cursor_y],0
    mov rax,r12
    and eax,4095
    mov rdi,HIGH_FB
    add rdi,rax
    mov [fb],rdi
    ; The high alias covers the same physical scan lines with the same PAT.
    mov al,'M'
    call glyph
    sfence
    mov [fb],r12
    mov [cursor_x],r13d
    mov [cursor_y],r14d
    ; Glyph M pixel (1,0) is white in the project font.
    mov rax,[fb]
    mov ecx,[rax+4]
    cmp ecx,[foreground]
    jne .bad
    say k_glyph
    mov rax,[probe_frame]
    test rax,rax
    jnz .probe
    call frame_alloc
    test rax,rax
    jz .bad
    mov [probe_frame],rax
.probe:
    mov qword [rax],0x610
    cmp qword [rax],0x610
    jne .bad
    push rax
    say k_frame
    pop rax
    call hex
    call nl
    int3
%ifndef GPU_TARGET_POLARIS
    call firmware_radix_test
    test eax,eax
    jz .bad
%endif
    call shared_selftest
    test eax,eax
    jnz .bad
    say pass_msg
    ret
.bad:
    say fail_test
    ret
shell:
    call gpu_restore_bar1_fb
    say prompt
    xor ebx,ebx
.read:
    cmp byte [serial_present],0
    je .chk_usb_sh
    mov dx,0x3fd
    in al,dx
    cmp al,0xff
    je .chk_usb_sh
    test al,1
    jz .chk_usb_sh
    mov dx,0x3f8
    in al,dx
    jmp .ready
.chk_usb_sh:
    call xhci_kbd_poll
    test al,al
    jnz .ready
    call mouse_tick                     ; cursor only: the shell has no use for clicks
    push r12
    call net_now_ms
    mov r12,rax
.sh_net:
    call net_poll
    mov ecx,500
.sh_p:
    pause
    dec ecx
    jnz .sh_p
    call net_now_ms
    sub rax,r12
    cmp rax,4
    jb .sh_net
    pop r12
    jmp .read
.ready:
    cmp al,13
    je .line
    cmp al,10
    je .line
    cmp al,8
    je .back
    cmp al,127
    je .back
    cmp al,32
    jb .read
    cmp ebx,63
    jae .read
    lea rdi,[cmdline]
    mov [rdi+rbx],al
    inc ebx
    call emit
    jmp .read
.back:
    test ebx,ebx
    jz .read
    dec ebx
    jmp .read
.line:
    lea rdi,[cmdline]
    mov byte [rdi+rbx],0
    call nl
    test ebx,ebx
    jz shell
%macro command 2
    lea rsi,[%1]
    lea rdi,[cmdline]
%%cmp:
    lodsb
    scasb
    jne %%next
    test al,al
    jnz %%cmp
    call %2
    jmp shell
%%next:
%endmacro
    command c_help,show_help
    command c_memmap,report_mem
    command c_pci,report_pci
    command c_acpi,report_acpi
    command c_payload,report_payload
    command c_pat,report_pat
    command c_selftest,guest_test
    command c_gpu,gpu_probe
    command c_net,net_print_status
    command c_shutdown,poweroff
    command c_reboot,reboot
    say unknown
    jmp shell
clear_screen:
    call gpu_restore_bar1_fb
    mov rdi,[fb]
    mov rcx,[fb_size]
    shr rcx,2
    mov eax,0x000a0f18
    rep stosd
    mov dword [cursor_x],0
    mov dword [cursor_y],0
    ret
show_help:
    say help_msg
    ret
reboot:
    mov dx,0x64
.wait:
    in al,dx
    test al,2
    jnz .wait
    mov al,0xfe
    out dx,al
    jmp halt
poweroff:
    cmp byte [have_s5],1
    jne .unsupported
    mov dx,[pm1a]
    test dx,dx
    jz .unsupported
    say k_s5
    mov cl,[slp_b]
    mov dx,[pm1b]
    test dx,dx
    jz .a
    call .sleep
.a:
    mov cl,[slp_a]
    mov dx,[pm1a]
    call .sleep
    jmp halt
.sleep:
    in ax,dx
    and ax,0xc3ff
    shl cx,10
    and cx,0x1c00
    or ax,cx
    or ax,0x2000
    out dx,ax
    ret
.unsupported:
    say no_s5
    ret

; Software-only DMA rehearsal using actual preloaded image bytes. Allocate
; conventional frames once, copy, publish raw addresses and walk back every byte.
firmware_radix_test:
    mov r12,[payloads+16]
    add r12,[fw_ranges]
    cmp qword [fw_ranges+8],20563*4096
    jne .bad
    lea r13,[fw_frames]
    mov ebx,[fw_frame_count]
    cmp ebx,20563
    je .build
.copy:
    call frame_alloc
    test rax,rax
    jz .bad
    mov [r13+rbx*8],rax
    mov rdi,rax
    mov rsi,rbx
    shl rsi,12
    add rsi,r12
    mov ecx,512
    rep movsq
    inc ebx
    mov [fw_frame_count],ebx
    cmp ebx,20563
    jb .copy
.build:
    lea rdi,[fw_tables]
    mov esi,43*4096
    mov rdx,rdi
    mov rcx,r13
    mov r8d,20563
    call radix3_build
    cmp eax,43*4096
    jne .bad
    xor ebx,ebx
    mov rsi,r12
    lea r14,[fw_tables]
.walk:
    mov ecx,ebx
    shr ecx,18
    mov rdi,[r14+rcx*8]
    mov ecx,ebx
    shr ecx,9
    and ecx,511
    mov rdi,[rdi+rcx*8]
    mov ecx,ebx
    and ecx,511
    mov rdi,[rdi+rcx*8]
    cmp rdi,[r13+rbx*8]
    jne .bad
    mov ecx,512
    repe cmpsq
    jne .bad
    inc ebx
    cmp ebx,20563
    jb .walk
    say k_radix
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret
