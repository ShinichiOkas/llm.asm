; ============================================================================
; src/uasm.asm — Built-in 1-to-1 x86-64 Mnemonic Micro-Assembler
; Zero-App Ephemeral OS (Stage 1) — 100% Pure x86-64 NASM
;
; Single-pass direct emitter with fixed rel32 branches, forward-reference
; label fixups, and source-line debug map for #PF line-number reporting.
; ============================================================================

bits 64
default rel

%include "constants.inc"

section .text

global uasm_assemble
global uasm_lookup_line
global g_uasm_err_line
global g_uasm_err_msg
global g_uasm_n_labels
global g_uasm_n_insns

; Operand kinds
%define OP_NONE     0
%define OP_REG      1
%define OP_IMM      2
%define OP_MEM      3
%define OP_LBL      4

; Operand struct offsets (32 bytes)
%define O_KIND      0       ; uint8
%define O_SIZE      1       ; uint8 (0=unspec, 8, 32, 64)
%define O_REG       2       ; int8  (0..15 or -1)
%define O_INDEX     3       ; int8  (0..15 or -1)
%define O_SCALE     4       ; uint8 (1, 2, 4, 8)
%define O_IMM       8       ; int64 (immediate or disp32)
%define O_LBL_PTR   16      ; uint64
%define O_LBL_LEN   24      ; uint64

; Table limits
%define MAX_LABELS  256
%define MAX_FIXUPS  512
%define MAX_LINEMAP 2048
%define LBL_ENTRY   32      ; char name[24] (NUL-term) + uint32 offset + uint32 pad
%define FIX_ENTRY   32      ; char name[24] (NUL-term) + uint32 patch_off + uint32 line_num

; ============================================================================
; int64 uasm_assemble(const char *src in rdi, uint64 len in rsi,
;                     uint8 *out in rdx, uint64 out_max in rcx)
; Returns emitted byte count >= 0 on success, or -1 on error.
; ============================================================================
uasm_assemble:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     [rel u_src_ptr], rdi
    add     rsi, rdi
    mov     [rel u_src_end], rsi
    mov     [rel u_out_ptr], rdx
    mov     [rel u_out_max], rcx
    mov     qword [rel u_out_pos], 0
    mov     dword [rel u_line_num], 0
    mov     dword [rel g_uasm_n_labels], 0
    mov     dword [rel u_n_fixups], 0
    mov     dword [rel u_n_linemap], 0
    mov     dword [rel g_uasm_n_insns], 0
    mov     dword [rel g_uasm_err_line], 0
    mov     qword [rel g_uasm_err_msg], 0

    mov     r12, rdi                    ; cur cursor in source
    mov     r13, [rel u_src_end]        ; end of source

.line_lp:
    cmp     r12, r13
    jae     .resolve_fixups

    inc     dword [rel u_line_num]
    ; Find end of current line
    mov     r14, r12                    ; line start
.find_eol:
    cmp     r12, r13
    jae     .got_eol
    movzx   eax, byte [r12]
    cmp     al, 10
    je      .eol_lf
    cmp     al, 13
    je      .eol_cr
    inc     r12
    jmp     .find_eol
.eol_cr:
    mov     r15, r12                    ; line end
    inc     r12
    cmp     r12, r13
    jae     .parse_line
    cmp     byte [r12], 10
    jne     .parse_line
    inc     r12
    jmp     .parse_line
.eol_lf:
    mov     r15, r12
    inc     r12
    jmp     .parse_line
.got_eol:
    mov     r15, r12

.parse_line:
    ; Strip comment starting at ';'
    mov     rax, r14
.strip_cmt:
    cmp     rax, r15
    jae     .cmt_done
    cmp     byte [rax], ';'
    je      .found_cmt
    inc     rax
    jmp     .strip_cmt
.found_cmt:
    mov     r15, rax
.cmt_done:
    ; Parse [r14 .. r15)
    mov     [rel u_cur], r14
    mov     [rel u_eol], r15

.after_label:
    call    skip_ws
    mov     rax, [rel u_cur]
    cmp     rax, [rel u_eol]
    jae     .line_lp                    ; blank/comment line

    ; Read first identifier token (could be label: or mnemonic)
    lea     rdi, [rel tok_mnem]
    mov     esi, 24
    call    read_ident
    test    eax, eax
    jle     .err_syntax

    ; Check if immediately followed by ':' -> label definition!
    mov     rcx, [rel u_cur]
    cmp     rcx, [rel u_eol]
    jae     .is_mnemonic
    cmp     byte [rcx], ':'
    jne     .is_mnemonic

    ; Define label at current u_out_pos!
    inc     qword [rel u_cur]           ; consume ':'
    lea     rdi, [rel tok_mnem]
    call    add_label
    test    eax, eax
    js      .fail
    jmp     .after_label                ; allow instruction on same line after label!

.is_mnemonic:
    ; Record line_map entry (offset, line_num) before emitting instruction
    mov     eax, [rel u_n_linemap]
    cmp     eax, MAX_LINEMAP
    jae     .skip_lm
    lea     rcx, [rel u_linemap]
    mov     edx, [rel u_out_pos]
    mov     [rcx + rax*4 + 0], dx
    mov     edx, [rel u_line_num]
    mov     [rcx + rax*4 + 2], dx
    inc     eax
    mov     [rel u_n_linemap], eax
.skip_lm:
    inc     dword [rel g_uasm_n_insns]

    ; Parse up to 3 comma-separated operands into op1, op2, op3
    lea     rdi, [rel op1]
    call    clear_op
    lea     rdi, [rel op2]
    call    clear_op
    lea     rdi, [rel op3]
    call    clear_op

    call    skip_ws
    mov     rax, [rel u_cur]
    cmp     rax, [rel u_eol]
    jae     .dispatch_mnem

    lea     rdi, [rel op1]
    call    parse_operand
    test    eax, eax
    js      .fail

    call    skip_ws
    mov     rax, [rel u_cur]
    cmp     rax, [rel u_eol]
    jae     .dispatch_mnem
    cmp     byte [rax], ','
    jne     .err_syntax
    inc     qword [rel u_cur]

    lea     rdi, [rel op2]
    call    parse_operand
    test    eax, eax
    js      .fail

    call    skip_ws
    mov     rax, [rel u_cur]
    cmp     rax, [rel u_eol]
    jae     .dispatch_mnem
    cmp     byte [rax], ','
    jne     .err_syntax
    inc     qword [rel u_cur]

    lea     rdi, [rel op3]
    call    parse_operand
    test    eax, eax
    js      .fail

.dispatch_mnem:
    call    skip_ws
    mov     rax, [rel u_cur]
    cmp     rax, [rel u_eol]
    jb      .err_syntax                 ; trailing junk

    call    encode_instruction
    test    eax, eax
    js      .fail
    jmp     .line_lp

; --- Pass 2: Resolve all forward label fixups ---
.resolve_fixups:
    xor     ebx, ebx
.fix_lp:
    cmp     ebx, [rel u_n_fixups]
    jae     .success
    imul    eax, ebx, FIX_ENTRY
    lea     r14, [rel u_fixups]
    add     r14, rax                    ; r14 = FixupEntry*

    mov     rdi, r14                    ; label name
    call    find_label
    cmp     rax, -1
    jne     .fix_have_target
    ; Allow reserved `exit` label to auto-target an appended exit epilogue
    mov     rdi, r14
    lea     rsi, [rel mn_exit]
    call    streq
    test    eax, eax
    jz      .err_undef_lbl
    lea     rdi, [rel mn_exit]
    call    add_label
    ; Preserve EAX (0=present frame, 1=exit game in 160x120 mode) & RDI!
    mov     edi, 0xCD
    call    emit_u8
    mov     edi, 0x80
    call    emit_u8
    lea     rdi, [rel mn_exit]
    call    find_label
.fix_have_target:

    ; rel32 = target_off - (patch_off + 4)
    mov     edx, [r14 + 24]             ; patch_off
    lea     ecx, [edx + 4]
    sub     eax, ecx                    ; rel32
    mov     rdi, [rel u_out_ptr]
    mov     [rdi + rdx], eax

    inc     ebx
    jmp     .fix_lp

.err_undef_lbl:
    mov     eax, [r14 + 28]             ; saved line_num
    mov     [rel g_uasm_err_line], eax
    lea     rax, [rel err_undef_label]
    mov     [rel g_uasm_err_msg], rax
    jmp     .fail_keep_err

.err_syntax:
    lea     rdi, [rel err_syntax_msg]
    call    set_err
.fail:
    cmp     qword [rel g_uasm_err_msg], 0
    jne     .fail_keep_err
    lea     rdi, [rel err_generic_msg]
    call    set_err
.fail_keep_err:
    mov     rax, -1
    jmp     .ret

.success:
    mov     rax, [rel u_out_pos]
    test    rax, rax
    jz      .err_empty
    ; Append 2-byte ud2 (0F 0B) guard so fallthrough without exit ALWAYS traps #UD!
    mov     rcx, [rel u_out_ptr]
    lea     rdx, [rax + 2]
    cmp     rdx, [rel u_out_max]
    ja      .ret
    mov     byte [rcx + rax + 0], 0x0F
    mov     byte [rcx + rax + 1], 0x0B
    jmp     .ret
.err_empty:
    lea     rdi, [rel err_empty_msg]
    call    set_err
    mov     rax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; uint32 uasm_lookup_line(uint64 code_offset in rdi) -> eax = 1-based line or 0
; ============================================================================
uasm_lookup_line:
    mov     ecx, [rel u_n_linemap]
    test    ecx, ecx
    jz      .not_found
    lea     rdx, [rel u_linemap]
    xor     eax, eax                    ; best line
    xor     r8d, r8d
.lp:
    cmp     r8d, ecx
    jae     .done
    movzx   r9d, word [rdx + r8*4 + 0]  ; insn offset
    cmp     r9, rdi
    ja      .done
    movzx   eax, word [rdx + r8*4 + 2]  ; line_num
    inc     r8d
    jmp     .lp
.done:
    ret
.not_found:
    xor     eax, eax
    ret

; ============================================================================
; Helpers: Error, Byte Emitters, Tokenizer, Labels
; ============================================================================
set_err:
    ; rdi = error cstr
    mov     [rel g_uasm_err_msg], rdi
    mov     eax, [rel u_line_num]
    mov     [rel g_uasm_err_line], eax
    mov     eax, -1
    ret

emit_u8:
    ; dil = byte
    mov     rax, [rel u_out_pos]
    cmp     rax, [rel u_out_max]
    jae     .ovf
    mov     rcx, [rel u_out_ptr]
    mov     [rcx + rax], dil
    inc     rax
    mov     [rel u_out_pos], rax
    xor     eax, eax
    ret
.ovf:
    lea     rdi, [rel err_buf_ovf]
    jmp     set_err

emit_u32:
    ; edi = dword
    mov     rax, [rel u_out_pos]
    lea     rdx, [rax + 4]
    cmp     rdx, [rel u_out_max]
    ja      .ovf
    mov     rcx, [rel u_out_ptr]
    mov     [rcx + rax], edi
    mov     [rel u_out_pos], rdx
    xor     eax, eax
    ret
.ovf:
    lea     rdi, [rel err_buf_ovf]
    jmp     set_err

emit_u64:
    ; rdi = qword
    mov     rax, [rel u_out_pos]
    lea     rdx, [rax + 8]
    cmp     rdx, [rel u_out_max]
    ja      .ovf
    mov     rcx, [rel u_out_ptr]
    mov     [rcx + rax], rdi
    mov     [rel u_out_pos], rdx
    xor     eax, eax
    ret
.ovf:
    lea     rdi, [rel err_buf_ovf]
    jmp     set_err

skip_ws:
    mov     rax, [rel u_cur]
    mov     rcx, [rel u_eol]
.lp:
    cmp     rax, rcx
    jae     .done
    movzx   edx, byte [rax]
    cmp     dl, ' '
    je      .adv
    cmp     dl, 9
    je      .adv
    jmp     .done
.adv:
    inc     rax
    jmp     .lp
.done:
    mov     [rel u_cur], rax
    ret

; int is_ident_char(al) -> eax = 1 if [A-Za-z0-9_.]
is_ident_char:
    cmp     al, 'a'
    jb      .chk_up
    cmp     al, 'z'
    jbe     .yes
.chk_up:
    cmp     al, 'A'
    jb      .chk_dig
    cmp     al, 'Z'
    jbe     .yes
.chk_dig:
    cmp     al, '0'
    jb      .chk_sym
    cmp     al, '9'
    jbe     .yes
.chk_sym:
    cmp     al, '_'
    je      .yes
    cmp     al, '.'
    je      .yes
    xor     eax, eax
    ret
.yes:
    mov     eax, 1
    ret

; int read_ident(char *dst in rdi, int max_len in esi) -> eax = len (lowercased!)
read_ident:
    push    rbx
    mov     rbx, rdi
    dec     esi                         ; leave space for NUL
    xor     ecx, ecx
    mov     r8, [rel u_cur]
    mov     r9, [rel u_eol]
.lp:
    cmp     r8, r9
    jae     .done
    movzx   eax, byte [r8]
    ; First char cannot be digit
    test    ecx, ecx
    jnz     .chk_any
    cmp     al, '0'
    jb      .chk_any
    cmp     al, '9'
    jbe     .done
.chk_any:
    push    rax
    call    is_ident_char
    mov     edx, eax
    pop     rax
    test    edx, edx
    jz      .done
    ; Lowercase A..Z -> a..z
    cmp     al, 'A'
    jb      .store
    cmp     al, 'Z'
    ja      .store
    add     al, 32
.store:
    cmp     ecx, esi
    jae     .skip_ch
    mov     [rbx + rcx], al
    inc     ecx
.skip_ch:
    inc     r8
    jmp     .lp
.done:
    mov     byte [rbx + rcx], 0
    mov     [rel u_cur], r8
    mov     eax, ecx
    pop     rbx
    ret

; int streq(const char *a in rdi, const char *b in rsi) -> eax = 1 if equal
streq:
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

; Add label name (rdi) -> current u_out_pos
add_label:
    push    rbx
    push    rdi
    call    find_label
    pop     rdi
    cmp     rax, -1
    jne     .dup_lbl
    mov     ebx, [rel g_uasm_n_labels]
    cmp     ebx, MAX_LABELS
    jae     .full
    imul    eax, ebx, LBL_ENTRY
    lea     rsi, [rel u_labels]
    add     rsi, rax
    ; Copy up to 23 chars
    xor     ecx, ecx
.cpy:
    cmp     ecx, 23
    jae     .cpy_end
    mov     al, [rdi + rcx]
    mov     [rsi + rcx], al
    test    al, al
    jz      .cpy_done
    inc     ecx
    jmp     .cpy
.cpy_end:
    mov     byte [rsi + 23], 0
.cpy_done:
    mov     eax, [rel u_out_pos]
    mov     [rsi + 24], eax
    inc     ebx
    mov     [rel g_uasm_n_labels], ebx
    xor     eax, eax
    pop     rbx
    ret
.dup_lbl:
    lea     rdi, [rel err_dup_lbl]
    call    set_err
    pop     rbx
    ret
.full:
    lea     rdi, [rel err_too_many_lbl]
    call    set_err
    pop     rbx
    ret

; int64 find_label(const char *name in rdi) -> offset or -1
find_label:
    push    rbx
    push    r12
    mov     r12, rdi
    xor     ebx, ebx
.lp:
    cmp     ebx, [rel g_uasm_n_labels]
    jae     .not_found
    imul    eax, ebx, LBL_ENTRY
    lea     rsi, [rel u_labels]
    add     rsi, rax
    mov     rdi, r12
    push    rsi
    call    streq
    pop     rsi
    test    eax, eax
    jnz     .found
    inc     ebx
    jmp     .lp
.found:
    mov     eax, [rsi + 24]
    pop     r12
    pop     rbx
    ret
.not_found:
    mov     rax, -1
    pop     r12
    pop     rbx
    ret

; Emit 4-byte rel32 to label in op1 (either immediately if defined, or queue fixup)
emit_rel32_op1:
    push    rbx
    ; Copy op1 label into NUL-term scratch tok_tmp
    mov     rsi, [rel op1 + O_LBL_PTR]
    mov     rcx, [rel op1 + O_LBL_LEN]
    cmp     rcx, 23
    jbe     .len_ok
    mov     rcx, 23
.len_ok:
    lea     rdi, [rel tok_tmp]
    xor     edx, edx
.cpy:
    cmp     rdx, rcx
    jae     .cpy_done
    mov     al, [rsi + rdx]
    cmp     al, 'A'
    jb      .st
    cmp     al, 'Z'
    ja      .st
    add     al, 32
.st:
    mov     [rdi + rdx], al
    inc     rdx
    jmp     .cpy
.cpy_done:
    mov     byte [rdi + rdx], 0

    call    find_label
    cmp     rax, -1
    jne     .known

    ; Queue forward fixup
    mov     ebx, [rel u_n_fixups]
    cmp     ebx, MAX_FIXUPS
    jae     .fix_full
    imul    eax, ebx, FIX_ENTRY
    lea     rdi, [rel u_fixups]
    add     rdi, rax
    lea     rsi, [rel tok_tmp]
    xor     ecx, ecx
.fcpy:
    mov     al, [rsi + rcx]
    mov     [rdi + rcx], al
    inc     ecx
    test    al, al
    jnz     .fcpy
    mov     eax, [rel u_out_pos]
    mov     [rdi + 24], eax             ; patch_off
    mov     eax, [rel u_line_num]
    mov     [rdi + 28], eax             ; line_num
    inc     ebx
    mov     [rel u_n_fixups], ebx
    xor     edi, edi                    ; placeholder 0
    call    emit_u32
    pop     rbx
    ret

.known:
    ; rel32 = target - (u_out_pos + 4)
    mov     rcx, [rel u_out_pos]
    add     rcx, 4
    sub     rax, rcx
    mov     edi, eax
    call    emit_u32
    pop     rbx
    ret

.fix_full:
    lea     rdi, [rel err_too_many_fix]
    call    set_err
    pop     rbx
    ret

; ============================================================================
; Register Lookup: int lookup_reg(const char *tok in rdi, uint8 *out_size in rsi)
; Returns reg number 0..15, or -1 if not a register.
; ============================================================================
lookup_reg:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    lea     rbx, [rel reg_table]
.lp:
    cmp     byte [rbx], 0
    je      .not_found
    mov     rdi, r12
    mov     rsi, rbx
    call    streq
    test    eax, eax
    jnz     .found
    add     rbx, 8                      ; 6 bytes name + 1 byte num + 1 byte size
    jmp     .lp
.found:
    movzx   eax, byte [rbx + 6]         ; reg num 0..15
    mov     dl, [rbx + 7]               ; size (8, 32, 64)
    mov     [r13], dl
    pop     r13
    pop     r12
    pop     rbx
    ret
.not_found:
    mov     eax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Integer Parser: int parse_int(int64 *out in rdi) -> 1 ok, 0 fail
; Supports optional +/-, 0xHEX, decimal, 'C' char literal
; ============================================================================
parse_int:
    push    rbx
    push    r12
    mov     r12, rdi
    call    skip_ws
    mov     rsi, [rel u_cur]
    mov     rcx, [rel u_eol]
    cmp     rsi, rcx
    jae     .fail

    xor     ebx, ebx                    ; neg flag = 0
    movzx   eax, byte [rsi]
    cmp     al, '-'
    je      .is_neg
    cmp     al, '+'
    je      .is_pos
    cmp     al, "'"
    je      .char_lit
    jmp     .chk_prefix
.is_neg:
    mov     ebx, 1
.is_pos:
    inc     rsi
    cmp     rsi, rcx
    jae     .fail
    movzx   eax, byte [rsi]

.chk_prefix:
    cmp     al, '0'
    jb      .fail
    cmp     al, '9'
    ja      .fail

    ; Check 0x / 0X
    cmp     al, '0'
    jne     .dec
    lea     rdx, [rsi + 1]
    cmp     rdx, rcx
    jae     .dec
    movzx   eax, byte [rdx]
    cmp     al, 'x'
    je      .hex
    cmp     al, 'X'
    je      .hex

.dec:
    xor     r8, r8                      ; val
.dec_lp:
    cmp     rsi, rcx
    jae     .finish
    movzx   eax, byte [rsi]
    cmp     al, '0'
    jb      .finish
    cmp     al, '9'
    ja      .finish
    imul    r8, r8, 10
    sub     eax, '0'
    add     r8, rax
    inc     rsi
    jmp     .dec_lp

.hex:
    add     rsi, 2
    cmp     rsi, rcx
    jae     .fail
    xor     r8, r8
    xor     r9d, r9d                    ; digit count
.hex_lp:
    cmp     rsi, rcx
    jae     .hex_done
    movzx   eax, byte [rsi]
    cmp     al, '0'
    jb      .hex_done
    cmp     al, '9'
    jbe     .h_dig
    cmp     al, 'a'
    jb      .h_up
    cmp     al, 'f'
    jbe     .h_lo
    jmp     .hex_done
.h_up:
    cmp     al, 'A'
    jb      .hex_done
    cmp     al, 'F'
    ja      .hex_done
    sub     eax, 'A' - 10
    jmp     .h_add
.h_lo:
    sub     eax, 'a' - 10
    jmp     .h_add
.h_dig:
    sub     eax, '0'
.h_add:
    shl     r8, 4
    or      r8, rax
    inc     r9d
    inc     rsi
    jmp     .hex_lp
.hex_done:
    test    r9d, r9d
    jz      .fail
    jmp     .finish

.char_lit:
    lea     rdx, [rsi + 2]
    cmp     rdx, rcx
    jae     .fail
    cmp     byte [rsi + 2], "'"
    jne     .fail
    movzx   r8d, byte [rsi + 1]
    add     rsi, 3

.finish:
    test    ebx, ebx
    jz      .pos_val
    neg     r8
.pos_val:
    mov     [r12], r8
    mov     [rel u_cur], rsi
    mov     eax, 1
    pop     r12
    pop     rbx
    ret
.fail:
    xor     eax, eax
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Operand Parser: int parse_operand(Op *op in rdi) -> 0 ok, -1 err
; ============================================================================
clear_op:
    xor     eax, eax
    mov     [rdi + 0], rax
    mov     [rdi + 8], rax
    mov     [rdi + 16], rax
    mov     [rdi + 24], rax
    mov     byte [rdi + O_REG], -1
    mov     byte [rdi + O_INDEX], -1
    mov     byte [rdi + O_SCALE], 1
    ret

parse_operand:
    push    rbx
    push    r12
    mov     r12, rdi
    call    clear_op
    call    skip_ws

    mov     rax, [rel u_cur]
    cmp     rax, [rel u_eol]
    jae     .err

    ; Check '[' directly (memory operand without size prefix)
    cmp     byte [rax], '['
    je      .parse_mem

    ; Try immediate first (starts with digit, '-', '+', or '\'')
    movzx   edx, byte [rax]
    cmp     dl, '-'
    je      .try_imm
    cmp     dl, '+'
    je      .try_imm
    cmp     dl, "'"
    je      .try_imm
    cmp     dl, '0'
    jb      .try_ident
    cmp     dl, '9'
    jbe     .try_imm

.try_ident:
    mov     rbx, [rel u_cur]            ; save start for OP_LBL
    lea     rdi, [rel tok_tmp]
    mov     esi, 24
    call    read_ident
    test    eax, eax
    jle     .err
    mov     r8d, eax                    ; token len

    ; Check memory size qualifiers: byte / dword / qword
    lea     rdi, [rel tok_tmp]
    lea     rsi, [rel kw_byte]
    call    streq
    test    eax, eax
    jnz     .sz_8
    lea     rdi, [rel tok_tmp]
    lea     rsi, [rel kw_dword]
    call    streq
    test    eax, eax
    jnz     .sz_32
    lea     rdi, [rel tok_tmp]
    lea     rsi, [rel kw_qword]
    call    streq
    test    eax, eax
    jnz     .sz_64

    ; Check register
    lea     rdi, [rel tok_tmp]
    lea     rsi, [r12 + O_SIZE]
    call    lookup_reg
    cmp     eax, -1
    jne     .is_reg

    ; Otherwise label reference!
    mov     byte [r12 + O_KIND], OP_LBL
    mov     [r12 + O_LBL_PTR], rbx
    mov     [r12 + O_LBL_LEN], r8
    xor     eax, eax
    jmp     .ret

.is_reg:
    mov     byte [r12 + O_KIND], OP_REG
    mov     [r12 + O_REG], al
    xor     eax, eax
    jmp     .ret

.try_imm:
    lea     rdi, [r12 + O_IMM]
    call    parse_int
    test    eax, eax
    jz      .err
    mov     byte [r12 + O_KIND], OP_IMM
    xor     eax, eax
    jmp     .ret

.sz_8:
    mov     byte [r12 + O_SIZE], 8
    jmp     .expect_mem
.sz_32:
    mov     byte [r12 + O_SIZE], 32
    jmp     .expect_mem
.sz_64:
    mov     byte [r12 + O_SIZE], 64
.expect_mem:
    call    skip_ws
    mov     rax, [rel u_cur]
    cmp     rax, [rel u_eol]
    jae     .err
    ; Optional "ptr" keyword (ignored gracefully if LLM writes "dword ptr [...]")
    cmp     byte [rax], '['
    je      .parse_mem
    lea     rdi, [rel tok_tmp]
    mov     esi, 24
    call    read_ident
    lea     rdi, [rel tok_tmp]
    lea     rsi, [rel kw_ptr]
    call    streq
    test    eax, eax
    jz      .err
    call    skip_ws
    mov     rax, [rel u_cur]
    cmp     rax, [rel u_eol]
    jae     .err
    cmp     byte [rax], '['
    jne     .err

.parse_mem:
    ; Consume '['
    inc     qword [rel u_cur]
    mov     byte [r12 + O_KIND], OP_MEM
    mov     byte [r12 + O_REG], -1
    mov     byte [r12 + O_INDEX], -1
    mov     byte [r12 + O_SCALE], 1
    mov     qword [r12 + O_IMM], 0

    mov     ebx, 1                      ; sign (+1 or -1) for next term
.mem_term:
    call    skip_ws
    mov     rax, [rel u_cur]
    cmp     rax, [rel u_eol]
    jae     .err
    movzx   edx, byte [rax]
    cmp     dl, ']'
    je      .mem_done

    ; Check if term is a number (disp)
    cmp     dl, '0'
    jb      .mem_ident
    cmp     dl, '9'
    ja      .mem_ident
    lea     rdi, [rel tmp_int]
    call    parse_int
    test    eax, eax
    jz      .err
    mov     rax, [rel tmp_int]
    cmp     ebx, 0
    jge     .disp_add
    neg     rax
.disp_add:
    add     [r12 + O_IMM], rax
    jmp     .mem_next

.mem_ident:
    cmp     ebx, 0
    jl      .err                        ; cannot subtract a register
    lea     rdi, [rel tok_tmp]
    mov     esi, 24
    call    read_ident
    test    eax, eax
    jle     .err
    lea     rdi, [rel tok_tmp]
    lea     rsi, [rel tmp_sz]
    call    lookup_reg
    cmp     eax, -1
    je      .err
    mov     r9d, eax                    ; reg num 0..15

    ; Check for '*scale'
    call    skip_ws
    mov     rcx, [rel u_cur]
    cmp     rcx, [rel u_eol]
    jae     .no_scale
    cmp     byte [rcx], '*'
    jne     .no_scale
    inc     qword [rel u_cur]
    lea     rdi, [rel tmp_int]
    call    parse_int
    test    eax, eax
    jz      .err
    mov     rax, [rel tmp_int]
    cmp     rax, 1
    je      .sc_ok
    cmp     rax, 2
    je      .sc_ok
    cmp     rax, 4
    je      .sc_ok
    cmp     rax, 8
    jne     .err
.sc_ok:
    cmp     byte [r12 + O_INDEX], -1
    jne     .err
    cmp     r9d, 4                      ; rsp cannot be index
    je      .err
    mov     [r12 + O_INDEX], r9b
    mov     [r12 + O_SCALE], al
    jmp     .mem_next

.no_scale:
    cmp     byte [r12 + O_REG], -1
    jne     .as_index
    mov     [r12 + O_REG], r9b
    jmp     .mem_next
.as_index:
    cmp     byte [r12 + O_INDEX], -1
    jne     .err
    cmp     r9d, 4
    je      .err
    mov     [r12 + O_INDEX], r9b
    mov     byte [r12 + O_SCALE], 1

.mem_next:
    call    skip_ws
    mov     rax, [rel u_cur]
    cmp     rax, [rel u_eol]
    jae     .err
    movzx   edx, byte [rax]
    cmp     dl, ']'
    je      .mem_done
    cmp     dl, '+'
    je      .mem_plus
    cmp     dl, '-'
    je      .mem_minus
    jmp     .err
.mem_plus:
    mov     ebx, 1
    inc     qword [rel u_cur]
    jmp     .mem_term
.mem_minus:
    mov     ebx, -1
    inc     qword [rel u_cur]
    jmp     .mem_term

.mem_done:
    inc     qword [rel u_cur]           ; consume ']'
    xor     eax, eax
    jmp     .ret

.err:
    lea     rdi, [rel err_operand_msg]
    call    set_err
.ret:
    pop     r12
    pop     rbx
    ret

; ============================================================================
; REX + ModRM + SIB + Displacement Emitters
; ============================================================================

; void emit_rex(uint8 w in dil, uint8 r in sil, uint8 x in dl, uint8 b in cl)
emit_rex:
    mov     al, 0x40
    and     dil, 1
    shl     dil, 3
    or      al, dil
    and     sil, 1
    shl     sil, 2
    or      al, sil
    and     dl, 1
    shl     dl, 1
    or      al, dl
    and     cl, 1
    or      al, cl
    cmp     al, 0x40
    je      .skip
    movzx   edi, al
    jmp     emit_u8
.skip:
    xor     eax, eax
    ret

; void emit_rex_rm(uint8 is64 in dil, uint8 reg_num in sil, Op *rm in rdx)
emit_rex_rm:
    mov     r8b, sil
    shr     r8b, 3
    and     r8b, 1                      ; R
    xor     r9d, r9d                    ; X = 0
    xor     ecx, ecx                    ; B = 0
    cmp     byte [rdx + O_KIND], OP_REG
    je      .rm_reg
    ; OP_MEM
    movsx   eax, byte [rdx + O_REG]
    cmp     eax, 0
    jl      .chk_idx
    mov     ecx, eax
    shr     ecx, 3
    and     ecx, 1                      ; B
.chk_idx:
    movsx   eax, byte [rdx + O_INDEX]
    cmp     eax, 0
    jl      .do_emit
    mov     r9d, eax
    shr     r9d, 3
    and     r9d, 1                      ; X
    jmp     .do_emit
.rm_reg:
    movsx   eax, byte [rdx + O_REG]
    mov     ecx, eax
    shr     ecx, 3
    and     ecx, 1                      ; B
.do_emit:
    mov     sil, r8b
    mov     dl, r9b
    jmp     emit_rex

; int emit_modrm_rm(uint8 reg_low3 in dil, Op *rm in rsi)
emit_modrm_rm:
    push    rbx
    push    r12
    push    r13
    and     edi, 7
    mov     r12d, edi                   ; reg_low3
    mov     r13, rsi                    ; Op *rm

    cmp     byte [r13 + O_KIND], OP_REG
    jne     .is_mem
    movzx   eax, byte [r13 + O_REG]
    and     eax, 7
    mov     ecx, r12d
    shl     ecx, 3
    or      eax, ecx
    or      eax, 0xC0
    mov     edi, eax
    call    emit_u8
    jmp     .done

.is_mem:
    movsx   ebx, byte [r13 + O_REG]     ; base (-1 or 0..15)
    movsx   r8d, byte [r13 + O_INDEX]   ; index (-1 or 0..15)
    mov     r9,  [r13 + O_IMM]          ; disp

    ; With no base the SIB uses mod=00 and a mandatory disp32.
    cmp     ebx, -1
    jne     .has_base
    xor     r10d, r10d
    jmp     .emit_sib

.has_base:
    ; Determine mod (0=no disp, 1=disp8, 2=disp32)
    mov     eax, ebx
    and     eax, 7
    test    r9, r9
    jnz     .chk_disp8
    cmp     eax, 5                      ; rbp/r13 needs disp8=0
    je      .mod1
    xor     r10d, r10d                  ; mod = 0
    jmp     .chk_sib
.chk_disp8:
    cmp     r9, -128
    jl      .mod2
    cmp     r9, 127
    jg      .mod2
.mod1:
    mov     r10d, 1
    jmp     .chk_sib
.mod2:
    mov     r10d, 2

.chk_sib:
    ; Need SIB if index >= 0 OR (base & 7) == 4 (rsp/r12)
    cmp     r8d, 0
    jge     .emit_sib
    mov     eax, ebx
    and     eax, 7
    cmp     eax, 4
    je      .emit_sib

    ; No SIB: ModRM = (mod<<6) | (reg<<3) | (base&7)
    mov     eax, r10d
    shl     eax, 6
    mov     ecx, r12d
    shl     ecx, 3
    or      eax, ecx
    mov     ecx, ebx
    and     ecx, 7
    or      eax, ecx
    mov     edi, eax
    call    emit_u8
    jmp     .emit_disp

.emit_sib:
    ; ModRM = (mod<<6) | (reg<<3) | 4
    mov     eax, r10d
    shl     eax, 6
    mov     ecx, r12d
    shl     ecx, 3
    or      eax, ecx
    or      eax, 4
    mov     edi, eax
    call    emit_u8

    ; SIB = (ss<<6) | (idx<<3) | (base&7)
    movzx   eax, byte [r13 + O_SCALE]
    xor     ecx, ecx                    ; ss = 0 (scale=1)
    cmp     eax, 2
    je      .ss1
    cmp     eax, 4
    je      .ss2
    cmp     eax, 8
    je      .ss3
    jmp     .ss_ok
.ss1:
    mov     ecx, 1
    jmp     .ss_ok
.ss2:
    mov     ecx, 2
    jmp     .ss_ok
.ss3:
    mov     ecx, 3
.ss_ok:
    shl     ecx, 6
    mov     eax, 4                      ; idx = 4 (no index)
    cmp     r8d, 0
    jl      .idx_ok
    mov     eax, r8d
    and     eax, 7
.idx_ok:
    shl     eax, 3
    or      ecx, eax
    mov     eax, 5                      ; no base with mod=00
    cmp     ebx, -1
    je      .sib_base_ok
    mov     eax, ebx
    and     eax, 7
.sib_base_ok:
    or      ecx, eax
    mov     edi, ecx
    call    emit_u8

.emit_disp:
    cmp     ebx, -1
    je      .do_d32
    cmp     r10d, 1
    je      .do_d8
    cmp     r10d, 2
    je      .do_d32
    xor     eax, eax
    jmp     .done
.do_d8:
    mov     edi, r9d
    call    emit_u8
    jmp     .done
.do_d32:
    mov     edi, r9d
    call    emit_u32
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; Helper: determine is64 (1 if 64-bit, 0 if 32-bit) from Op* in rdi (fallback rsi)
op_is64:
    movzx   eax, byte [rdi + O_SIZE]
    test    eax, eax
    jnz     .have
    test    rsi, rsi
    jz      .def32
    movzx   eax, byte [rsi + O_SIZE]
.have:
    cmp     eax, 64
    sete    al
    movzx   eax, al
    ret
.def32:
    xor     eax, eax
    ret

; ============================================================================
; Main Instruction Encoder (dispatches tok_mnem + op1, op2, op3)
; ============================================================================
%macro MATCH_MNEM 2
    lea     rdi, [rel tok_mnem]
    lea     rsi, [rel %1]
    call    streq
    test    eax, eax
    jnz     %2
%endmacro

encode_instruction:
    push    rbx
    push    r12

    ; --- Data movement ---
    MATCH_MNEM mn_mov,    .enc_mov
    MATCH_MNEM mn_movzx,  .enc_movzx
    MATCH_MNEM mn_movsxd, .enc_movsxd
    MATCH_MNEM mn_lea,    .enc_lea
    MATCH_MNEM mn_push,   .enc_push
    MATCH_MNEM mn_pop,    .enc_pop

    ; --- ALU group ---
    MATCH_MNEM mn_add,    .enc_add
    MATCH_MNEM mn_or,     .enc_or
    MATCH_MNEM mn_and,    .enc_and
    MATCH_MNEM mn_sub,    .enc_sub
    MATCH_MNEM mn_xor,    .enc_xor
    MATCH_MNEM mn_cmp,    .enc_cmp
    MATCH_MNEM mn_test,   .enc_test
    MATCH_MNEM mn_imul,   .enc_imul

    ; --- Unary & Shifts ---
    MATCH_MNEM mn_inc,    .enc_inc
    MATCH_MNEM mn_dec,    .enc_dec
    MATCH_MNEM mn_not,    .enc_not
    MATCH_MNEM mn_neg,    .enc_neg
    MATCH_MNEM mn_div,    .enc_div
    MATCH_MNEM mn_idiv,   .enc_idiv
    MATCH_MNEM mn_shl,    .enc_shl
    MATCH_MNEM mn_shr,    .enc_shr
    MATCH_MNEM mn_sar,    .enc_sar

    ; --- Jumps & Calls ---
    MATCH_MNEM mn_jmp,    .enc_jmp
    MATCH_MNEM mn_call,   .enc_call
    MATCH_MNEM mn_je,     .enc_je
    MATCH_MNEM mn_jz,     .enc_je
    MATCH_MNEM mn_jne,    .enc_jne
    MATCH_MNEM mn_jnz,    .enc_jne
    MATCH_MNEM mn_jl,     .enc_jl
    MATCH_MNEM mn_jle,    .enc_jle
    MATCH_MNEM mn_jg,     .enc_jg
    MATCH_MNEM mn_jge,    .enc_jge
    MATCH_MNEM mn_jb,     .enc_jb
    MATCH_MNEM mn_jbe,    .enc_jbe
    MATCH_MNEM mn_ja,     .enc_ja
    MATCH_MNEM mn_jae,    .enc_jae
    MATCH_MNEM mn_js,     .enc_js
    MATCH_MNEM mn_jns,    .enc_jns

    ; --- Zero-op & Special ---
    MATCH_MNEM mn_ret,    .enc_ret
    MATCH_MNEM mn_nop,    .enc_nop
    MATCH_MNEM mn_pause,  .enc_pause
    MATCH_MNEM mn_cdq,    .enc_cdq
    MATCH_MNEM mn_cqo,    .enc_cqo
    MATCH_MNEM mn_ud2,    .enc_ud2
    MATCH_MNEM mn_int,    .enc_int
    MATCH_MNEM mn_exit,   .enc_exit

    lea     rdi, [rel err_unknown_mnem]
    call    set_err
    jmp     .done

; --- MOV ---
.enc_mov:
    ; 8-bit MOV has its own opcodes. An unsized memory operand can
    ; infer its size from a register, but explicit sizes must agree.
    xor     ebx, ebx
    cmp     byte [rel op1 + O_SIZE], 8
    je      .mov_byte
    cmp     byte [rel op2 + O_SIZE], 8
    jne     .mov_kinds
.mov_byte:
    mov     al, [rel op1 + O_SIZE]
    or      al, [rel op2 + O_SIZE]
    cmp     al, 8                       ; each operand must be 8 or unsized
    jne     .bad_ops
    mov     ebx, 1
.mov_kinds:
    movzx   eax, byte [rel op1 + O_KIND]
    movzx   ecx, byte [rel op2 + O_KIND]
    cmp     eax, OP_REG
    je      .mov_r_x
    cmp     eax, OP_MEM
    je      .mov_m_x
    jmp     .bad_ops

.mov_r_x:
    cmp     ecx, OP_REG
    je      .mov_r_r
    cmp     ecx, OP_MEM
    je      .mov_r_m
    cmp     ecx, OP_IMM
    je      .mov_r_i
    jmp     .bad_ops

.mov_r_r:
    lea     rdi, [rel op1]
    lea     rsi, [rel op2]
    call    op_is64
    mov     edi, eax
    movzx   esi, byte [rel op2 + O_REG]
    lea     rdx, [rel op1]
    call    emit_rex_rm
    mov     edi, 0x89
    sub     edi, ebx                    ; 0x88 for byte stores
    call    emit_u8
    movzx   edi, byte [rel op2 + O_REG]
    lea     rsi, [rel op1]
    call    emit_modrm_rm
    jmp     .done

.mov_r_m:
    lea     rdi, [rel op1]
    lea     rsi, [rel op2]
    call    op_is64
    mov     edi, eax
    movzx   esi, byte [rel op1 + O_REG]
    lea     rdx, [rel op2]
    call    emit_rex_rm
    mov     edi, 0x8B
    sub     edi, ebx                    ; 0x8A for byte loads
    call    emit_u8
    movzx   edi, byte [rel op1 + O_REG]
    lea     rsi, [rel op2]
    call    emit_modrm_rm
    jmp     .done

.mov_r_i:
    movzx   r12d, byte [rel op1 + O_REG]
    test    ebx, ebx
    jnz     .mov_r8_i
    mov     rbx, [rel op2 + O_IMM]
    cmp     byte [rel op1 + O_SIZE], 64
    je      .mov_r64_i
    ; 32-bit mov r32, imm32 -> [REX.B] B8+rd id
    xor     edi, edi
    xor     esi, esi
    xor     edx, edx
    mov     ecx, r12d
    shr     ecx, 3
    call    emit_rex
    mov     edi, r12d
    and     edi, 7
    add     edi, 0xB8
    call    emit_u8
    mov     edi, ebx
    call    emit_u32
    jmp     .done

.mov_r8_i:
    lea     edi, [r12 + 0xB0]           ; AL, CL, DL, BL are the supported byte registers
    call    emit_u8
    jmp     .mov_i8

.mov_r64_i:
    ; Check if imm fits in signed 32-bit [-0x80000000, 0x7FFFFFFF]
    movsxd  rax, ebx
    cmp     rax, rbx
    jne     .mov_r64_imm64
    ; Compact sign-extended imm32: REX.W(+B) C7 /0 id
    mov     edi, 1
    xor     esi, esi
    xor     edx, edx
    mov     ecx, r12d
    shr     ecx, 3
    call    emit_rex
    mov     edi, 0xC7
    call    emit_u8
    mov     edi, r12d
    and     edi, 7
    or      edi, 0xC0
    call    emit_u8
    mov     edi, ebx
    call    emit_u32
    jmp     .done

.mov_r64_imm64:
    ; Full 64-bit movabs: REX.W(+B) B8+rd iq
    mov     edi, 1
    xor     esi, esi
    xor     edx, edx
    mov     ecx, r12d
    shr     ecx, 3
    call    emit_rex
    mov     edi, r12d
    and     edi, 7
    add     edi, 0xB8
    call    emit_u8
    mov     rdi, rbx
    call    emit_u64
    jmp     .done

.mov_m_x:
    cmp     ecx, OP_REG
    je      .mov_m_r
    cmp     ecx, OP_IMM
    je      .mov_m_i
    jmp     .bad_ops

.mov_m_r:
    lea     rdi, [rel op2]
    lea     rsi, [rel op1]
    call    op_is64
    mov     edi, eax
    movzx   esi, byte [rel op2 + O_REG]
    lea     rdx, [rel op1]
    call    emit_rex_rm
    mov     edi, 0x89
    sub     edi, ebx
    call    emit_u8
    movzx   edi, byte [rel op2 + O_REG]
    lea     rsi, [rel op1]
    call    emit_modrm_rm
    jmp     .done

.mov_m_i:
    lea     rdi, [rel op1]
    xor     esi, esi
    call    op_is64
    mov     edi, eax
    xor     esi, esi
    lea     rdx, [rel op1]
    call    emit_rex_rm
    mov     edi, 0xC7
    sub     edi, ebx                    ; 0xC6 for a byte immediate
    call    emit_u8
    xor     edi, edi
    lea     rsi, [rel op1]
    call    emit_modrm_rm
    test    ebx, ebx
    jnz     .mov_i8
    mov     edi, [rel op2 + O_IMM]
    call    emit_u32
    jmp     .done

.mov_i8:
    mov     edi, [rel op2 + O_IMM]
    call    emit_u8
    jmp     .done

; --- MOVZX reg, byte [mem] ---
.enc_movzx:
    cmp     byte [rel op1 + O_KIND], OP_REG
    jne     .bad_ops
    cmp     byte [rel op2 + O_KIND], OP_MEM
    jne     .bad_ops
    xor     edi, edi                    ; 32-bit dest zero-extends full 64-bit reg!
    movzx   esi, byte [rel op1 + O_REG]
    lea     rdx, [rel op2]
    call    emit_rex_rm
    mov     edi, 0x0F
    call    emit_u8
    mov     edi, 0xB6
    call    emit_u8
    movzx   edi, byte [rel op1 + O_REG]
    lea     rsi, [rel op2]
    call    emit_modrm_rm
    jmp     .done

; --- MOVSXD r64, r/m32 ---
.enc_movsxd:
    cmp     byte [rel op1 + O_KIND], OP_REG
    jne     .bad_ops
    movzx   eax, byte [rel op2 + O_KIND]
    cmp     eax, OP_REG
    je      .msxd_ok
    cmp     eax, OP_MEM
    jne     .bad_ops
.msxd_ok:
    mov     edi, 1                      ; REX.W = 1
    movzx   esi, byte [rel op1 + O_REG]
    lea     rdx, [rel op2]
    call    emit_rex_rm
    mov     edi, 0x63
    call    emit_u8
    movzx   edi, byte [rel op1 + O_REG]
    lea     rsi, [rel op2]
    call    emit_modrm_rm
    jmp     .done

; --- LEA reg, [mem] ---
.enc_lea:
    cmp     byte [rel op1 + O_KIND], OP_REG
    jne     .bad_ops
    cmp     byte [rel op2 + O_KIND], OP_MEM
    jne     .bad_ops
    lea     rdi, [rel op1]
    xor     esi, esi
    call    op_is64
    mov     edi, eax
    movzx   esi, byte [rel op1 + O_REG]
    lea     rdx, [rel op2]
    call    emit_rex_rm
    mov     edi, 0x8D
    call    emit_u8
    movzx   edi, byte [rel op1 + O_REG]
    lea     rsi, [rel op2]
    call    emit_modrm_rm
    jmp     .done

; --- PUSH / POP ---
.enc_push:
    cmp     byte [rel op1 + O_KIND], OP_REG
    jne     .bad_ops
    movzx   r12d, byte [rel op1 + O_REG]
    xor     edi, edi
    xor     esi, esi
    xor     edx, edx
    mov     ecx, r12d
    shr     ecx, 3
    call    emit_rex
    mov     edi, r12d
    and     edi, 7
    add     edi, 0x50
    call    emit_u8
    jmp     .done

.enc_pop:
    cmp     byte [rel op1 + O_KIND], OP_REG
    jne     .bad_ops
    movzx   r12d, byte [rel op1 + O_REG]
    xor     edi, edi
    xor     esi, esi
    xor     edx, edx
    mov     ecx, r12d
    shr     ecx, 3
    call    emit_rex
    mov     edi, r12d
    and     edi, 7
    add     edi, 0x58
    call    emit_u8
    jmp     .done

; --- ALU Group (alu_id in ebx: add=0, or=1, and=4, sub=5, xor=6, cmp=7) ---
.enc_add:   mov ebx, 0
            jmp .enc_alu
.enc_or:    mov ebx, 1
            jmp .enc_alu
.enc_and:   mov ebx, 4
            jmp .enc_alu
.enc_sub:   mov ebx, 5
            jmp .enc_alu
.enc_xor:   mov ebx, 6
            jmp .enc_alu
.enc_cmp:   mov ebx, 7
            jmp .enc_alu

.enc_alu:
    movzx   eax, byte [rel op1 + O_KIND]
    movzx   ecx, byte [rel op2 + O_KIND]
    cmp     ecx, OP_IMM
    je      .alu_imm
    cmp     eax, OP_REG
    je      .alu_r_x
    cmp     eax, OP_MEM
    jne     .bad_ops
    cmp     ecx, OP_REG
    jne     .bad_ops
    ; alu [mem], reg -> (alu<<3)+1
    lea     rdi, [rel op2]
    lea     rsi, [rel op1]
    call    op_is64
    mov     edi, eax
    movzx   esi, byte [rel op2 + O_REG]
    lea     rdx, [rel op1]
    call    emit_rex_rm
    mov     edi, ebx
    shl     edi, 3
    add     edi, 1
    call    emit_u8
    movzx   edi, byte [rel op2 + O_REG]
    lea     rsi, [rel op1]
    call    emit_modrm_rm
    jmp     .done

.alu_r_x:
    cmp     ecx, OP_REG
    je      .alu_r_r
    cmp     ecx, OP_MEM
    jne     .bad_ops
    ; alu reg, [mem] -> (alu<<3)+3
    lea     rdi, [rel op1]
    lea     rsi, [rel op2]
    call    op_is64
    mov     edi, eax
    movzx   esi, byte [rel op1 + O_REG]
    lea     rdx, [rel op2]
    call    emit_rex_rm
    mov     edi, ebx
    shl     edi, 3
    add     edi, 3
    call    emit_u8
    movzx   edi, byte [rel op1 + O_REG]
    lea     rsi, [rel op2]
    call    emit_modrm_rm
    jmp     .done

.alu_r_r:
    lea     rdi, [rel op1]
    lea     rsi, [rel op2]
    call    op_is64
    mov     edi, eax
    movzx   esi, byte [rel op2 + O_REG]
    lea     rdx, [rel op1]
    call    emit_rex_rm
    mov     edi, ebx
    shl     edi, 3
    add     edi, 1
    call    emit_u8
    movzx   edi, byte [rel op2 + O_REG]
    lea     rsi, [rel op1]
    call    emit_modrm_rm
    jmp     .done

.alu_imm:
    cmp     eax, OP_REG
    je      .alu_imm_ok
    cmp     eax, OP_MEM
    jne     .bad_ops
.alu_imm_ok:
    lea     rdi, [rel op1]
    xor     esi, esi
    call    op_is64
    mov     edi, eax
    xor     esi, esi
    lea     rdx, [rel op1]
    call    emit_rex_rm
    mov     r12, [rel op2 + O_IMM]
    cmp     r12, -128
    jl      .alu_imm32
    cmp     r12, 127
    jg      .alu_imm32
    mov     edi, 0x83
    call    emit_u8
    mov     edi, ebx
    lea     rsi, [rel op1]
    call    emit_modrm_rm
    mov     edi, r12d
    call    emit_u8
    jmp     .done
.alu_imm32:
    mov     edi, 0x81
    call    emit_u8
    mov     edi, ebx
    lea     rsi, [rel op1]
    call    emit_modrm_rm
    mov     edi, r12d
    call    emit_u32
    jmp     .done

; --- TEST ---
.enc_test:
    movzx   eax, byte [rel op1 + O_KIND]
    movzx   ecx, byte [rel op2 + O_KIND]
    cmp     ecx, OP_IMM
    je      .test_imm
    cmp     ecx, OP_REG
    jne     .bad_ops
    cmp     eax, OP_REG
    je      .test_rm_r
    cmp     eax, OP_MEM
    jne     .bad_ops
.test_rm_r:
    lea     rdi, [rel op2]
    lea     rsi, [rel op1]
    call    op_is64
    mov     edi, eax
    movzx   esi, byte [rel op2 + O_REG]
    lea     rdx, [rel op1]
    call    emit_rex_rm
    mov     edi, 0x85
    call    emit_u8
    movzx   edi, byte [rel op2 + O_REG]
    lea     rsi, [rel op1]
    call    emit_modrm_rm
    jmp     .done
.test_imm:
    lea     rdi, [rel op1]
    xor     esi, esi
    call    op_is64
    mov     edi, eax
    xor     esi, esi
    lea     rdx, [rel op1]
    call    emit_rex_rm
    mov     edi, 0xF7
    call    emit_u8
    xor     edi, edi
    lea     rsi, [rel op1]
    call    emit_modrm_rm
    mov     edi, [rel op2 + O_IMM]
    call    emit_u32
    jmp     .done

; --- IMUL ---
.enc_imul:
    cmp     byte [rel op1 + O_KIND], OP_REG
    jne     .bad_ops
    cmp     byte [rel op3 + O_KIND], OP_IMM
    je      .imul_3op
    cmp     byte [rel op2 + O_KIND], OP_IMM
    je      .imul_2imm
    ; 2-op imul reg, r/m -> 0F AF /r
    lea     rdi, [rel op1]
    lea     rsi, [rel op2]
    call    op_is64
    mov     edi, eax
    movzx   esi, byte [rel op1 + O_REG]
    lea     rdx, [rel op2]
    call    emit_rex_rm
    mov     edi, 0x0F
    call    emit_u8
    mov     edi, 0xAF
    call    emit_u8
    movzx   edi, byte [rel op1 + O_REG]
    lea     rsi, [rel op2]
    call    emit_modrm_rm
    jmp     .done
.imul_2imm:
    ; imul reg, imm -> 69 /r id (src=dst=op1)
    lea     rdi, [rel op1]
    xor     esi, esi
    call    op_is64
    mov     edi, eax
    movzx   esi, byte [rel op1 + O_REG]
    lea     rdx, [rel op1]
    call    emit_rex_rm
    mov     edi, 0x69
    call    emit_u8
    movzx   edi, byte [rel op1 + O_REG]
    lea     rsi, [rel op1]
    call    emit_modrm_rm
    mov     edi, [rel op2 + O_IMM]
    call    emit_u32
    jmp     .done
.imul_3op:
    ; imul reg, r/m, imm -> 69 /r id
    lea     rdi, [rel op1]
    lea     rsi, [rel op2]
    call    op_is64
    mov     edi, eax
    movzx   esi, byte [rel op1 + O_REG]
    lea     rdx, [rel op2]
    call    emit_rex_rm
    mov     edi, 0x69
    call    emit_u8
    movzx   edi, byte [rel op1 + O_REG]
    lea     rsi, [rel op2]
    call    emit_modrm_rm
    mov     edi, [rel op3 + O_IMM]
    call    emit_u32
    jmp     .done

; --- Unary (inc/dec -> 0xFF /0,/1; not/neg/div/idiv -> 0xF7 /2,/3,/6,/7) ---
.enc_inc:   mov r12d, 0xFF
            mov ebx, 0
            jmp .enc_unary
.enc_dec:   mov r12d, 0xFF
            mov ebx, 1
            jmp .enc_unary
.enc_not:   mov r12d, 0xF7
            mov ebx, 2
            jmp .enc_unary
.enc_neg:   mov r12d, 0xF7
            mov ebx, 3
            jmp .enc_unary
.enc_div:   mov r12d, 0xF7
            mov ebx, 6
            jmp .enc_unary
.enc_idiv:  mov r12d, 0xF7
            mov ebx, 7
.enc_unary:
    movzx   eax, byte [rel op1 + O_KIND]
    cmp     eax, OP_REG
    je      .un_ok
    cmp     eax, OP_MEM
    jne     .bad_ops
.un_ok:
    lea     rdi, [rel op1]
    xor     esi, esi
    call    op_is64
    mov     edi, eax
    xor     esi, esi
    lea     rdx, [rel op1]
    call    emit_rex_rm
    mov     edi, r12d
    call    emit_u8
    mov     edi, ebx
    lea     rsi, [rel op1]
    call    emit_modrm_rm
    jmp     .done

; --- Shifts (shl=4, shr=5, sar=7) ---
.enc_shl:   mov ebx, 4
            jmp .enc_shift
.enc_shr:   mov ebx, 5
            jmp .enc_shift
.enc_sar:   mov ebx, 7
.enc_shift:
    lea     rdi, [rel op1]
    xor     esi, esi
    call    op_is64
    mov     edi, eax
    xor     esi, esi
    lea     rdx, [rel op1]
    call    emit_rex_rm
    cmp     byte [rel op2 + O_KIND], OP_IMM
    je      .sh_imm
    ; shift by cl (reg 1, size 8)
    cmp     byte [rel op2 + O_KIND], OP_REG
    jne     .bad_ops
    cmp     byte [rel op2 + O_REG], 1
    jne     .bad_ops
    mov     edi, 0xD3
    call    emit_u8
    mov     edi, ebx
    lea     rsi, [rel op1]
    call    emit_modrm_rm
    jmp     .done
.sh_imm:
    mov     edi, 0xC1
    call    emit_u8
    mov     edi, ebx
    lea     rsi, [rel op1]
    call    emit_modrm_rm
    mov     edi, [rel op2 + O_IMM]
    call    emit_u8
    jmp     .done

; --- Jumps & Calls (fixed rel32!) ---
.enc_jmp:
    cmp     byte [rel op1 + O_KIND], OP_LBL
    jne     .bad_ops
    mov     edi, 0xE9
    call    emit_u8
    call    emit_rel32_op1
    jmp     .done

.enc_call:
    cmp     byte [rel op1 + O_KIND], OP_LBL
    jne     .bad_ops
    mov     edi, 0xE8
    call    emit_u8
    call    emit_rel32_op1
    jmp     .done

.enc_je:    mov ebx, 0x84
            jmp .enc_jcc
.enc_jne:   mov ebx, 0x85
            jmp .enc_jcc
.enc_jb:    mov ebx, 0x82
            jmp .enc_jcc
.enc_jae:   mov ebx, 0x83
            jmp .enc_jcc
.enc_jbe:   mov ebx, 0x86
            jmp .enc_jcc
.enc_ja:    mov ebx, 0x87
            jmp .enc_jcc
.enc_jl:    mov ebx, 0x8C
            jmp .enc_jcc
.enc_jge:   mov ebx, 0x8D
            jmp .enc_jcc
.enc_jle:   mov ebx, 0x8E
            jmp .enc_jcc
.enc_js:    mov ebx, 0x88
            jmp .enc_jcc
.enc_jns:   mov ebx, 0x89
            jmp .enc_jcc
.enc_jg:    mov ebx, 0x8F
.enc_jcc:
    cmp     byte [rel op1 + O_KIND], OP_LBL
    jne     .bad_ops
    mov     edi, 0x0F
    call    emit_u8
    mov     edi, ebx
    call    emit_u8
    call    emit_rel32_op1
    jmp     .done

; --- Zero-op & Special ---
.enc_ret:
    mov     edi, 0xC3
    call    emit_u8
    jmp     .done

.enc_nop:
    mov     edi, 0x90
    call    emit_u8
    jmp     .done

.enc_pause:
    mov     edi, 0xF3
    call    emit_u8
    mov     edi, 0x90
    call    emit_u8
    jmp     .done

.enc_cdq:
    mov     edi, 0x99
    call    emit_u8
    jmp     .done

.enc_cqo:
    mov     edi, 0x48
    call    emit_u8
    mov     edi, 0x99
    call    emit_u8
    jmp     .done

.enc_ud2:
    mov     edi, 0x0F
    call    emit_u8
    mov     edi, 0x0B
    call    emit_u8
    jmp     .done

.enc_int:
    cmp     byte [rel op1 + O_KIND], OP_IMM
    jne     .bad_ops
    mov     edi, 0xCD
    call    emit_u8
    mov     edi, [rel op1 + O_IMM]
    call    emit_u8
    jmp     .done

.enc_exit:
    ; exit [code] -> mov edi, code (or xor edi, edi); xor eax, eax; int 0x80
    cmp     byte [rel op1 + O_KIND], OP_IMM
    je      .exit_with_code
    mov     edi, 0x31
    call    emit_u8
    mov     edi, 0xFF
    call    emit_u8
    jmp     .exit_tail
.exit_with_code:
    mov     edi, 0xBF
    call    emit_u8
    mov     edi, [rel op1 + O_IMM]
    call    emit_u32
.exit_tail:
    mov     edi, 0x31
    call    emit_u8
    mov     edi, 0xC0
    call    emit_u8
    mov     edi, 0xCD
    call    emit_u8
    mov     edi, 0x80
    call    emit_u8
    jmp     .done

.bad_ops:
    lea     rdi, [rel err_operand_msg]
    call    set_err
.done:
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Read-only Keyword & Register Tables
; ============================================================================
section .rodata

; Register table: 6-byte NUL-padded name + uint8 reg_num + uint8 size (8 bytes/entry)
%macro REG_ENT 3
    db %1
    times (6 - ($ - ($ - 0))) db 0
%endmacro

reg_table:
    ; 64-bit GPRs
    db "rax",0,0,0,  0, 64
    db "rcx",0,0,0,  1, 64
    db "rdx",0,0,0,  2, 64
    db "rbx",0,0,0,  3, 64
    db "rsp",0,0,0,  4, 64
    db "rbp",0,0,0,  5, 64
    db "rsi",0,0,0,  6, 64
    db "rdi",0,0,0,  7, 64
    db "r8",0,0,0,0, 8, 64
    db "r9",0,0,0,0, 9, 64
    db "r10",0,0,0, 10, 64
    db "r11",0,0,0, 11, 64
    db "r12",0,0,0, 12, 64
    db "r13",0,0,0, 13, 64
    db "r14",0,0,0, 14, 64
    db "r15",0,0,0, 15, 64
    ; 32-bit GPRs
    db "eax",0,0,0,  0, 32
    db "ecx",0,0,0,  1, 32
    db "edx",0,0,0,  2, 32
    db "ebx",0,0,0,  3, 32
    db "esp",0,0,0,  4, 32
    db "ebp",0,0,0,  5, 32
    db "esi",0,0,0,  6, 32
    db "edi",0,0,0,  7, 32
    db "r8d",0,0,0,  8, 32
    db "r9d",0,0,0,  9, 32
    db "r10d",0,0,  10, 32
    db "r11d",0,0,  11, 32
    db "r12d",0,0,  12, 32
    db "r13d",0,0,  13, 32
    db "r14d",0,0,  14, 32
    db "r15d",0,0,  15, 32
    ; 8-bit (cl for shifts, etc.)
    db "al",0,0,0,0, 0, 8
    db "cl",0,0,0,0, 1, 8
    db "dl",0,0,0,0, 2, 8
    db "bl",0,0,0,0, 3, 8
    db 0

kw_byte:    db "byte", 0
kw_dword:   db "dword", 0
kw_qword:   db "qword", 0
kw_ptr:     db "ptr", 0

mn_mov:     db "mov", 0
mn_movzx:   db "movzx", 0
mn_movsxd:  db "movsxd", 0
mn_lea:     db "lea", 0
mn_push:    db "push", 0
mn_pop:     db "pop", 0
mn_add:     db "add", 0
mn_or:      db "or", 0
mn_and:     db "and", 0
mn_sub:     db "sub", 0
mn_xor:     db "xor", 0
mn_cmp:     db "cmp", 0
mn_test:    db "test", 0
mn_imul:    db "imul", 0
mn_inc:     db "inc", 0
mn_dec:     db "dec", 0
mn_not:     db "not", 0
mn_neg:     db "neg", 0
mn_div:     db "div", 0
mn_idiv:    db "idiv", 0
mn_shl:     db "shl", 0
mn_shr:     db "shr", 0
mn_sar:     db "sar", 0
mn_jmp:     db "jmp", 0
mn_call:    db "call", 0
mn_je:      db "je", 0
mn_jz:      db "jz", 0
mn_jne:     db "jne", 0
mn_jnz:     db "jnz", 0
mn_jl:      db "jl", 0
mn_jle:     db "jle", 0
mn_jg:      db "jg", 0
mn_jge:     db "jge", 0
mn_jb:      db "jb", 0
mn_jbe:     db "jbe", 0
mn_ja:      db "ja", 0
mn_jae:     db "jae", 0
mn_js:      db "js", 0
mn_jns:     db "jns", 0
mn_ret:     db "ret", 0
mn_nop:     db "nop", 0
mn_pause:   db "pause", 0
mn_cdq:     db "cdq", 0
mn_cqo:     db "cqo", 0
mn_ud2:     db "ud2", 0
mn_int:     db "int", 0
mn_exit:    db "exit", 0

err_syntax_msg:   db "syntax error", 0
err_operand_msg:  db "invalid operand", 0
err_unknown_mnem: db "unknown mnemonic", 0
err_undef_label:  db "undefined label", 0
err_too_many_lbl: db "too many labels", 0
err_dup_lbl:      db "duplicate label", 0
err_too_many_fix: db "too many fixups", 0
err_buf_ovf:      db "output buffer overflow", 0
err_generic_msg:  db "assembly failed", 0
err_empty_msg:    db "empty program", 0

; ============================================================================
; Assembler State (.bss)
; ============================================================================
section .bss
alignb 8
u_src_ptr:          resq 1
u_src_end:          resq 1
u_cur:              resq 1
u_eol:              resq 1
u_out_ptr:          resq 1
u_out_max:          resq 1
u_out_pos:          resq 1
tmp_int:            resq 1
g_uasm_err_msg:     resq 1
g_uasm_err_line:    resd 1
g_uasm_n_labels:    resd 1
g_uasm_n_insns:     resd 1
u_n_fixups:         resd 1
u_n_linemap:        resd 1
u_line_num:         resd 1
tmp_sz:             resb 4

alignb 8
op1:                resb 32
op2:                resb 32
op3:                resb 32
tok_mnem:           resb 32
tok_tmp:            resb 32

alignb 8
u_labels:           resb MAX_LABELS * LBL_ENTRY
u_fixups:           resb MAX_FIXUPS * FIX_ENTRY
u_linemap:          resb MAX_LINEMAP * 4
