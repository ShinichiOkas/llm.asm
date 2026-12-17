; ============================================================================
; mouse.inc - pointer, software cursor and button/wheel events for a USB mouse
;
; The xHCI driver (drivers/usb_xhci/xhci_kbd.inc) adds HID boot mouse reports
; up in xhci_mouse_dx/dy/wheel/btn/press. mouse_tick, called from the key
; polling loop, turns them into a pointer position, draws the cursor into the
; framebuffer and reports button and wheel events as the key KEY_MOUSE.
;
; Nothing else in the OS knows about the cursor, so it is kept honest here:
;   - mouse_show saves the pixels under the arrow before drawing it;
;   - mouse_hide puts a saved pixel back only where the arrow is still on
;     screen, so anything drawn over it since stays;
;   - scroll_up_px hides it first (a scroll would copy the arrow along);
;   - an idle pointer is repainted a few times a second, on top of whatever
;     was drawn over it.
; Every routine preserves all registers (mouse_tick returns in eax).
; ============================================================================

%ifndef KEY_MOUSE
%define KEY_MOUSE       0xA0            ; read_key_dual: a mouse event is in mouse_ev_*
%endif
MOUSE_CUR_W  equ 12
MOUSE_CUR_H  equ 19
MOUSE_C_EDGE equ 0x00010101             ; not pure black/white: mouse_hide tells the
MOUSE_C_FILL equ 0x00fefefe             ; arrow from what was drawn over it by colour

; Arrow rows, bit n = column n: outline, then fill
mouse_edge: dw 0x001, 0x003, 0x005, 0x009, 0x011, 0x021, 0x041, 0x081, 0x101, 0x201, 0x401, 0xf81, 0x091, 0x099, 0x125, 0x123, 0x241, 0x240, 0x180
mouse_fill: dw 0x000, 0x000, 0x002, 0x006, 0x00e, 0x01e, 0x03e, 0x07e, 0x0fe, 0x1fe, 0x3fe, 0x07e, 0x06e, 0x066, 0x0c2, 0x0c0, 0x180, 0x180, 0x000

; mouse_tick() -> eax = KEY_MOUSE when a button changed or the wheel turned
; (mouse_ev_press = buttons that went down, mouse_ev_prev = buttons before,
; mouse_btn = buttons now, mouse_ev_wheel = wheel steps), else 0.
mouse_tick:
    cmp byte [xhci_mouse],0
    je .none
    cmp byte [draw_enabled],0
    je .none
    cmp qword [fb],0
    je .none
    cmp dword [width],0
    jle .none
    cmp dword [height],0
    jle .none
    push rcx
    push rdx
    cmp byte [mouse_ready],0
    jne .pos
    mov eax,[width]                     ; start in the middle of the screen
    shr eax,1
    mov [mouse_x],eax
    mov eax,[height]
    shr eax,1
    mov [mouse_y],eax
    mov byte [mouse_ready],1
.pos:
    xor ecx,ecx
    xchg ecx,[xhci_mouse_dx]
    xor edx,edx
    xchg edx,[xhci_mouse_dy]
    mov eax,ecx
    or eax,edx
    jnz .move
    cmp byte [mouse_drawn],0
    je .move
    inc byte [mouse_idle]               ; idle: repaint every 32nd tick
    test byte [mouse_idle],31
    jnz .events
.move:
    call mouse_hide
    movsxd rcx,ecx
    mov eax,[mouse_x]
    add rcx,rax
    jns .x_lo
    xor ecx,ecx
.x_lo:
    mov eax,[width]
    dec eax
    cmp rcx,rax
    cmovg rcx,rax
    mov [mouse_x],ecx
    movsxd rdx,edx
    mov eax,[mouse_y]
    add rdx,rax
    jns .y_lo
    xor edx,edx
.y_lo:
    mov eax,[height]
    dec eax
    cmp rdx,rax
    cmovg rdx,rax
    mov [mouse_y],edx
    call mouse_show
.events:
    xor eax,eax
    xchg al,[xhci_mouse_press]
    mov dl,[xhci_mouse_btn]
    xor ecx,ecx
    xchg ecx,[xhci_mouse_wheel]
    test al,al
    jnz .event
    test ecx,ecx
    jnz .event
    cmp dl,[mouse_btn]
    je .quiet
.event:
    mov [mouse_ev_press],al
    mov al,[mouse_btn]
    mov [mouse_ev_prev],al
    mov [mouse_btn],dl
    mov [mouse_ev_wheel],ecx
    mov eax,KEY_MOUSE
    jmp .out
.quiet:
    xor eax,eax
.out:
    pop rdx
    pop rcx
    ret
.none:
    xor eax,eax
    ret

; mouse_show(): save what is under the arrow at (mouse_x, mouse_y), draw it
mouse_show:
    cmp byte [mouse_drawn],0
    jne .ret
    cmp qword [fb],0
    je .ret
    cmp dword [width],0
    jle .ret
    cmp dword [height],0
    jle .ret
    push rbx
    mov bl,1
    call mouse_walk
    mov byte [mouse_drawn],1
    pop rbx
.ret:
    ret

; mouse_hide(): take the arrow off the screen
mouse_hide:
    cmp byte [mouse_drawn],0
    je .ret
    push rbx
    xor ebx,ebx
    call mouse_walk
    mov byte [mouse_drawn],0
    pop rbx
.ret:
    ret

; bl = 1 draw (saving every pixel under the arrow's box) / 0 restore
mouse_walk:
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    cmp qword [fb],0
    je .done
    xor r8d,r8d                         ; row
.row:
    mov eax,[mouse_y]
    add eax,r8d
    cmp eax,[height]
    jae .done
    mov ecx,[stride]
    imul rax,rcx
    mov ecx,[mouse_x]
    add rax,rcx
    mov rdi,[fb]
    lea rdi,[rdi+rax*4]                 ; pixel (mouse_x, mouse_y + row)
    imul eax,r8d,MOUSE_CUR_W*4
    lea rsi,[mouse_save]
    add rsi,rax
    lea rax,[mouse_edge]
    movzx r9d,word [rax+r8*2]
    lea rax,[mouse_fill]
    movzx r10d,word [rax+r8*2]
    xor ecx,ecx                         ; column
.col:
    mov eax,[mouse_x]
    add eax,ecx
    cmp eax,[width]
    jae .next_row
    mov edx,MOUSE_C_EDGE
    bt r9d,ecx
    jc .arrow
    mov edx,MOUSE_C_FILL
    bt r10d,ecx
    jc .arrow
    test bl,bl                          ; outside the arrow: just remember it
    jz .next_col
    mov eax,[rdi+rcx*4]
    mov [rsi+rcx*4],eax
    jmp .next_col
.arrow:
    test bl,bl
    jz .restore
    mov eax,[rdi+rcx*4]
    mov [rsi+rcx*4],eax
    mov [rdi+rcx*4],edx
    jmp .next_col
.restore:
    cmp [rdi+rcx*4],edx                 ; drawn over since: leave the new pixel
    jne .next_col
    mov eax,[rsi+rcx*4]
    mov [rdi+rcx*4],eax
.next_col:
    inc ecx
    cmp ecx,MOUSE_CUR_W
    jb .col
.next_row:
    inc r8d
    cmp r8d,MOUSE_CUR_H
    jb .row
.done:
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    ret
