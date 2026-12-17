; ============================================================================
; json_gate.inc -- a byte-at-a-time JSON checker for JSON mode
; ----------------------------------------------------------------------------
; Says whether text is still the beginning of one JSON object. The sampler asks
; it about each candidate token (response_format {"type":"json_object"}), so the
; model can only write an object and can only stop once it is closed.
;
;   jg_reset(rdi=state)
;   jg_feed(rdi=state, rsi=bytes, rdx=len) -> eax = 1 still valid, 0 not JSON
;       (after 0 the state is spent; check a candidate on a copy)
;   [state+JG_MODE] == JG_M_DONE once the object is closed
;
; The top-level value must be an object. Strings are checked for JSON syntax
; (escapes, no raw control bytes), not for UTF-8. Nesting is limited to
; JG_MAX_DEPTH. No dependencies, position independent.
; ============================================================================
%define JG_MODE       0
%define JG_DEPTH      1
%define JG_AUX        2                 ; hex digits left in \uXXXX / place in a literal
%define JG_KEY        3                 ; the string being read is an object key
%define JG_LIT        4                 ; which literal: offset into jg_lits
%define JG_STACK      8                 ; '{' or '[' per open container
%define JG_MAX_DEPTH  64
%define JG_SIZE       (JG_STACK + JG_MAX_DEPTH)

%define JG_M_START     0                ; before the opening '{'
%define JG_M_OBJ_FIRST 1                ; after '{': a key or '}'
%define JG_M_OBJ_KEY   2                ; after ',' in an object: a key
%define JG_M_COLON     3
%define JG_M_VALUE     4
%define JG_M_ARR_FIRST 5                ; after '[': a value or ']'
%define JG_M_AFTER     6                ; after a value: ',' or the closing bracket
%define JG_M_STR       7
%define JG_M_ESC       8
%define JG_M_HEX       9
%define JG_M_MINUS     10
%define JG_M_ZERO      11
%define JG_M_INT       12
%define JG_M_DOT       13
%define JG_M_FRAC      14
%define JG_M_E         15
%define JG_M_ESIGN     16
%define JG_M_EXP       17
%define JG_M_LIT       18
%define JG_M_DONE      19

jg_reset:
    mov qword [rdi],0
    ret

jg_feed:
    push rbx
    lea rcx,[rsi+rdx]                   ; end
.next:
    cmp rsi,rcx
    jae .ok
    movzx eax,byte [rsi]
    inc rsi
.again:                                 ; (a number ends at a byte that is then read afresh)
    movzx edx,byte [rdi+JG_MODE]
    lea rbx,[rel .tab]
    movsxd rdx,dword [rbx+rdx*4]
    add rdx,rbx
    jmp rdx
.ok:
    mov eax,1
    pop rbx
    ret
.bad:
    xor eax,eax
    pop rbx
    ret

%macro JG_WS 0                          ; whitespace between tokens is skipped
    cmp al,' '
    je .next
    cmp al,10
    je .next
    cmp al,13
    je .next
    cmp al,9
    je .next
%endmacro
%macro JG_GO 1
    mov byte [rdi+JG_MODE],%1
    jmp .next
%endmacro
%macro JG_DIGIT 1                       ; jump to %1 unless al is 0..9
    cmp al,'0'
    jb %1
    cmp al,'9'
    ja %1
%endmacro

.m_start:
    JG_WS
    cmp al,'{'
    jne .bad
.open_obj:
    mov bl,JG_M_OBJ_FIRST
.open:
    movzx edx,byte [rdi+JG_DEPTH]
    cmp edx,JG_MAX_DEPTH
    jae .bad
    mov [rdi+JG_STACK+rdx],al
    inc byte [rdi+JG_DEPTH]
    mov [rdi+JG_MODE],bl
    jmp .next
.m_obj_first:
    cmp al,'}'
    je .close
.m_obj_key:
    JG_WS
    cmp al,'"'
    jne .bad
    mov byte [rdi+JG_KEY],1
    JG_GO JG_M_STR
.m_colon:
    JG_WS
    cmp al,':'
    jne .bad
    JG_GO JG_M_VALUE
.m_arr_first:
    cmp al,']'
    je .close
.m_value:
    JG_WS
    cmp al,'"'
    jne .v_obj
    mov byte [rdi+JG_KEY],0
    JG_GO JG_M_STR
.v_obj:
    cmp al,'{'
    je .open_obj
    mov bl,JG_M_ARR_FIRST
    cmp al,'['
    je .open
    cmp al,'-'
    jne .v_zero
    JG_GO JG_M_MINUS
.v_zero:
    cmp al,'0'
    jne .v_int
    JG_GO JG_M_ZERO
.v_int:
    JG_DIGIT .v_lit
    JG_GO JG_M_INT
.v_lit:
    xor edx,edx                         ; "true"
    cmp al,'t'
    je .lit
    mov dl,5                            ; "false"
    cmp al,'f'
    je .lit
    mov dl,11                           ; "null"
    cmp al,'n'
    jne .bad
.lit:
    mov [rdi+JG_LIT],dl
    mov byte [rdi+JG_AUX],1
    JG_GO JG_M_LIT
.m_lit:
    movzx edx,byte [rdi+JG_LIT]
    movzx ebx,byte [rdi+JG_AUX]
    add edx,ebx
    lea rbx,[rel jg_lits]
    cmp al,[rbx+rdx]
    jne .bad
    inc byte [rdi+JG_AUX]
    cmp byte [rbx+rdx+1],0
    jne .next
    JG_GO JG_M_AFTER
.m_after:
    JG_WS
    movzx edx,byte [rdi+JG_DEPTH]
    mov bl,[rdi+JG_STACK+rdx-1]         ; the open container
    cmp al,','
    jne .closer
    cmp bl,'{'
    jne .elem
    JG_GO JG_M_OBJ_KEY
.elem:
    JG_GO JG_M_VALUE
.closer:
    add bl,2                            ; '{' + 2 = '}', '[' + 2 = ']'
    cmp al,bl
    jne .bad
.close:                                 ; (after '{' or '[' the bracket on top is the right one)
    dec byte [rdi+JG_DEPTH]
    jnz .closed
    JG_GO JG_M_DONE
.closed:
    JG_GO JG_M_AFTER
.m_str:
    cmp al,'"'
    jne .s_esc
    cmp byte [rdi+JG_KEY],0
    je .closed
    JG_GO JG_M_COLON
.s_esc:
    cmp al,'\'
    jne .s_ctl
    JG_GO JG_M_ESC
.s_ctl:
    cmp al,0x20
    jb .bad
    jmp .next
.m_esc:
    cmp al,'u'
    jne .e_one
    mov byte [rdi+JG_AUX],4
    JG_GO JG_M_HEX
.e_one:
    lea rbx,[rel jg_escapes]
.e_lp:
    cmp byte [rbx],0
    je .bad
    cmp al,[rbx]
    je .e_ok
    inc rbx
    jmp .e_lp
.e_ok:
    JG_GO JG_M_STR
.m_hex:
    cmp al,'0'
    jb .bad
    cmp al,'9'
    jbe .h_ok
    or al,0x20                          ; fold A-F to a-f (after digit check so 0x10..0x19 stay rejected)
    cmp al,'a'
    jb .bad
    cmp al,'f'
    ja .bad
.h_ok:
    dec byte [rdi+JG_AUX]
    jnz .next
    JG_GO JG_M_STR
.m_minus:
    cmp al,'0'
    jne .mi_int
    JG_GO JG_M_ZERO
.mi_int:
    JG_DIGIT .bad
    JG_GO JG_M_INT
.m_int:
    JG_DIGIT .m_zero
    jmp .next
.m_zero:
    cmp al,'.'
    jne .n_e
    JG_GO JG_M_DOT
.m_frac:
    JG_DIGIT .n_e
    jmp .next
.n_e:
    cmp al,'e'
    je .n_exp
    cmp al,'E'
    jne .n_end
.n_exp:
    JG_GO JG_M_E
.m_dot:
    JG_DIGIT .bad
    JG_GO JG_M_FRAC
.m_e:
    cmp al,'+'
    je .e_sign
    cmp al,'-'
    jne .m_esign
.e_sign:
    JG_GO JG_M_ESIGN
.m_esign:
    JG_DIGIT .bad
    JG_GO JG_M_EXP
.m_exp:
    JG_DIGIT .n_end
    jmp .next
.n_end:                                 ; the number is over; this byte follows a value
    mov byte [rdi+JG_MODE],JG_M_AFTER
    jmp .again
.m_done:
    JG_WS
    jmp .bad

align 4
.tab:
    dd .m_start-.tab, .m_obj_first-.tab, .m_obj_key-.tab, .m_colon-.tab, .m_value-.tab
    dd .m_arr_first-.tab, .m_after-.tab, .m_str-.tab, .m_esc-.tab, .m_hex-.tab
    dd .m_minus-.tab, .m_zero-.tab, .m_int-.tab, .m_dot-.tab, .m_frac-.tab
    dd .m_e-.tab, .m_esign-.tab, .m_exp-.tab, .m_lit-.tab, .m_done-.tab
jg_lits:    db 'true',0,'false',0,'null',0
jg_escapes: db '"\/bfnrt',0
