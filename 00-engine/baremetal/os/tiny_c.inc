; ============================================================================
; os/tiny_c.inc - Pure x86-64 NASM Standard-C Subset Compiler + Safe Bytecode VM
;
; Zero C compiler, zero libc, zero Linux: compiles real idiomatic Standard C
; with <os.h> directly in RAM in <1 ms into bounds-checked 8-byte bytecode.
; 100% PIC-safe (all jump & lookup tables use relative offsets).
;
; Public API:
;   tiny_c_compile(rdi=src, rsi=len, rdx=code32k, rcx=data32k, r8=meta64, r9=err128)
;     -> eax = 1 ok / 0 error (err128 = "Line N: <reason>")
;   tiny_c_exec(rdi=code32k, rsi=data32k, rdx=meta64, ecx=entry_pc,
;               r8d=arg0, r9d=has_arg0)
;     -> rax = return value, rdx = fault_code (0=OK, non-0=fault; msg in tc_vm_err)
;
; Host must provide:
;   tc_os_call(edi=fn_id, rsi=args_u64_ptr, edx=nargs, rcx=data_base) -> rax
; ============================================================================

; Limits & Sandbox geometry
%define TC_MAX_CODE         4096        ; 4096 * 8 = 32768 bytes
%define TC_DATA_GUARD       16          ; [0..15] NULL guard (faults on access)
%define TC_DATA_STATIC_MAX  24576       ; [16..24575] globals + strings (24 KiB)
%define TC_DATA_TOTAL       32768       ; [24576..32767] local call frames (8 KiB)
%define TC_MAX_STEPS        500000      ; per-callback instruction budget
%define TC_MAX_CALL_DEPTH   64
%define TC_MAX_EVAL_DEPTH   512
%define TC_MAX_PARSE_DEPTH  64

%define TC_MAX_DEFS         64
%define TC_MAX_GLOBS        128
%define TC_MAX_LOCS         64
%define TC_MAX_FUNCS        64
%define TC_MAX_LOOPS        16
%define TC_MAX_CASES        128

; Struct offsets
%define TC_META_CODE_LEN    0
%define TC_META_DATA_END    4
%define TC_META_PC_INIT     8
%define TC_META_PC_KEY      12
%define TC_META_PC_TICK     16
%define TC_META_PC_DRAW     20
%define TC_META_PC_MAIN     24
%define TC_META_SEED        28
%define TC_META_PC_MOUSE    32

%define SYM_SZ              48
%define SYM_NAME            0           ; 32 bytes
%define SYM_OFF             32          ; dd
%define SYM_TY              36          ; dd
%define SYM_SIZE            40          ; dd (total bytes)
%define SYM_DIM2            44          ; dd (optional 2nd array dimension)

%define FN_SZ               56
%define FN_NAME             0           ; 32 bytes
%define FN_PC               32          ; dd (-1 = undefined)
%define FN_NPARAMS          36          ; dd (-1 = unknown)
%define FN_RET_TY           40          ; dd
%define FN_PATCH_HEAD       44          ; dd (-1 = none)
%define FN_FIRST_LINE       48          ; dd
%define FN_FLAGS            52          ; dd

%define LOOP_SZ             24
%define LOOP_IS_SW          0
%define LOOP_BRK_HEAD       4
%define LOOP_CONT_HEAD      8
%define LOOP_CONT_PC        12
%define LOOP_SW_OFF         16

; Type encoding
%define TY_VOID             0
%define TY_CHAR             1
%define TY_UCHAR            2
%define TY_INT              3
%define TY_BASE_MASK        0x0F
%define TY_PTR_SHIFT        4
%define TY_PTR_MASK         0xF0
%define TY_IS_ARRAY         0x100

; Token codes
%define TK_EOF              0
%define TK_NUM              128
%define TK_STR              129
%define TK_ID               130
%define TK_INT              140
%define TK_CHAR             141
%define TK_VOID             142
%define TK_IF               143
%define TK_ELSE             144
%define TK_WHILE            145
%define TK_FOR              146
%define TK_DO               147
%define TK_SWITCH           148
%define TK_CASE             149
%define TK_DEFAULT          150
%define TK_BREAK            151
%define TK_CONTINUE         152
%define TK_RETURN           153
%define TK_SIZEOF           154
%define TK_UNSIGNED         155
%define TK_SIGNED           156
%define TK_CONST            157
%define TK_STATIC           158
%define TK_LONG             159
%define TK_SHORT            160
%define TK_BOOL             161

%define TK_EQ               170
%define TK_NE               171
%define TK_LE               172
%define TK_GE               173
%define TK_LAND             174
%define TK_LOR              175
%define TK_SHL              176
%define TK_SHR              177
%define TK_INC              178
%define TK_DEC              179
%define TK_ADDEQ            180
%define TK_SUBEQ            181
%define TK_MULEQ            182
%define TK_DIVEQ            183
%define TK_MODEQ            184
%define TK_ANDEQ            185
%define TK_OREQ             186
%define TK_XOREQ            187
%define TK_SHLEQ            188
%define TK_SHREQ            189

; VM Opcodes
%define OP_HALT             0
%define OP_IMM              1
%define OP_LEA_G            2
%define OP_LEA_L            3
%define OP_PUSH             4
%define OP_LI               5
%define OP_LC               6
%define OP_LBU              7
%define OP_SI               8
%define OP_SC               9
%define OP_JMP              10
%define OP_JZ               11
%define OP_JNZ              12
%define OP_ENT              13
%define OP_POP_ARG          14
%define OP_CALL             15
%define OP_RET              16
%define OP_SYS              17
%define OP_OR               18
%define OP_XOR              19
%define OP_AND              20
%define OP_EQ               21
%define OP_NE               22
%define OP_LT               23
%define OP_GT               24
%define OP_LE               25
%define OP_GE               26
%define OP_SHL              27
%define OP_SHR              28
%define OP_ADD              29
%define OP_SUB              30
%define OP_MUL              31
%define OP_DIV              32
%define OP_MOD              33
%define OP_NEG              34
%define OP_NOT              35
%define OP_BNOT             36
%define OP_PRE_ADD_I        37
%define OP_POST_ADD_I       38
%define OP_PRE_ADD_C        39
%define OP_POST_ADD_C       40
%define OP_COUNT            41

; Built-in OS / libc function IDs
%define SYS_CLEAR           0
%define SYS_RECT            1
%define SYS_BOX             2
%define SYS_TEXT            3
%define SYS_TEXT2           4
%define SYS_NUM             5
%define SYS_NUM2            6
%define SYS_STRLEN          7
%define SYS_ITOA            8
%define SYS_ABS             9
%define SYS_RAND            10
%define SYS_WIN_W           11
%define SYS_WIN_H           12
%define SYS_TIME_MS         13
%define SYS_GPU_TEMP        14
%define SYS_VRAM_USED       15
%define SYS_VRAM_TOTAL      16
%define SYS_LAST_TPS        17
%define SYS_STRCPY          18
%define SYS_STRCMP          19
%define SYS_MEMSET          20
%define SYS_MOUSE_X         21
%define SYS_MOUSE_Y         22
%define SYS_MOUSE_B         23

; Runtime fault codes
%define TC_FAULT_NONE       0
%define TC_FAULT_STEPS      1
%define TC_FAULT_DIV0       2
%define TC_FAULT_OOB        3
%define TC_FAULT_STACK      4
%define TC_FAULT_BADPC      5

; ============================================================================
; Section 1: Core String, Emit, Patch, and Error Helpers
; ============================================================================

; tc_streq(rdi=a, rsi=b) -> eax=1 equal / 0 not
tc_streq:
    push rdi
    push rsi
.lp:
    mov al,[rdi]
    cmp al,[rsi]
    jne .ne
    test al,al
    jz .eq
    inc rdi
    inc rsi
    jmp .lp
.eq:
    mov eax,1
    pop rsi
    pop rdi
    ret
.ne:
    xor eax,eax
    pop rsi
    pop rdi
    ret

; tc_strcpy31(rdi=dst32, rsi=src) - preserves rax, rdi, rsi, rcx
tc_strcpy31:
    push rax
    push rcx
    xor ecx,ecx
.lp:
    cmp ecx,31
    jae .fin
    mov al,[rsi+rcx]
    mov [rdi+rcx],al
    test al,al
    jz .done
    inc ecx
    jmp .lp
.fin:
    mov byte [rdi+31],0
.done:
    pop rcx
    pop rax
    ret

; tc_append_z(rdi=dst, r14=dst_end, rsi=src) -> rdi
tc_append_z:
.lp:
    mov al,[rsi]
    test al,al
    jz .done
    cmp rdi,r14
    jae .done
    mov [rdi],al
    inc rdi
    inc rsi
    jmp .lp
.done:
    ret

; tc_append_u32(rdi=dst, r14=dst_end, eax=val) -> rdi
tc_append_u32:
    push rbx
    push rcx
    push rdx
    sub rsp,24
    lea rbx,[rsp+23]
    mov byte [rbx],0
    test eax,eax
    jnz .div
    dec rbx
    mov byte [rbx],'0'
    jmp .cp
.div:
    test eax,eax
    jz .cp
    xor edx,edx
    mov ecx,10
    div ecx
    add dl,'0'
    dec rbx
    mov [rbx],dl
    jmp .div
.cp:
    mov rsi,rbx
    call tc_append_z
    add rsp,24
    pop rdx
    pop rcx
    pop rbx
    ret

; tc_error_line(edi=line_no, rsi=msg_zstr) -> unwinds to tiny_c_compile -> eax=0
tc_error_line:
    mov rbx,[tc_err_out]
    test rbx,rbx
    jz .unwind
    cmp dword [tc_had_err],0
    jne .unwind
    mov dword [tc_had_err],1
    push rdi
    push rsi
    mov rdi,rbx
    lea r14,[rbx+126]
    lea rsi,[k_tc_line_pre]
    call tc_append_z
    mov eax,[rsp+8]                     ; line_no
    call tc_append_u32
    lea rsi,[k_tc_colon_sp]
    call tc_append_z
    mov rsi,[rsp+0]                     ; msg_zstr
    call tc_append_z
    mov byte [rdi],0
    pop rsi
    pop rdi
.unwind:
    mov rsp,[tc_err_rsp]
    xor eax,eax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; tc_error(rdi=msg_zstr) -> reports at [tc_line]
tc_error:
    mov rsi,rdi
    mov edi,[tc_line]
    jmp tc_error_line

; tc_error_ident(rdi=msg_zstr, rsi=ident_zstr) -> "Line N: <msg> '<ident>'"
tc_error_ident:
    mov rbx,[tc_err_out]
    test rbx,rbx
    jz .unw
    cmp dword [tc_had_err],0
    jne .unw
    mov dword [tc_had_err],1
    push rdi
    push rsi
    mov rdi,rbx
    lea r14,[rbx+126]
    lea rsi,[k_tc_line_pre]
    call tc_append_z
    mov eax,[tc_line]
    call tc_append_u32
    lea rsi,[k_tc_colon_sp]
    call tc_append_z
    mov rsi,[rsp+8]
    call tc_append_z
    lea rsi,[k_tc_sq_open]
    call tc_append_z
    mov rsi,[rsp+0]
    call tc_append_z
    lea rsi,[k_tc_sq_close]
    call tc_append_z
    mov byte [rdi],0
    pop rsi
    pop rdi
.unw:
    mov rsp,[tc_err_rsp]
    xor eax,eax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; tc_emit(edi=opcode, esi=operand) -> eax = pc of emitted instruction
tc_emit:
    mov eax,[tc_code_len]
    cmp eax,TC_MAX_CODE
    jb .ok
    lea rdi,[k_tc_err_codefull]
    jmp tc_error
.ok:
    mov rdx,[tc_code_buf]
    mov [rdx+rax*8],edi
    mov [rdx+rax*8+4],esi
    inc dword [tc_code_len]
    ret

; tc_patch(edi=pc, esi=val) -> sets operand of instruction at pc
tc_patch:
    cmp edi,0
    jl .done
    cmp edi,[tc_code_len]
    jae .done
    mov rdx,[tc_code_buf]
    mov [rdx+rdi*8+4],esi
.done:
    ret

; tc_patch_list(edi=head_pc, esi=target_pc) -> patches linked list of jump operands
tc_patch_list:
    mov rdx,[tc_code_buf]
.lp:
    cmp edi,0
    jl .done
    cmp edi,[tc_code_len]
    jae .done
    mov ecx,[rdx+rdi*8+4]               ; next link
    mov [rdx+rdi*8+4],esi               ; patch target
    mov edi,ecx
    jmp .lp
.done:
    ret

; tc_alloc_static(edi=bytes, esi=align) -> eax = offset in data_buf
tc_alloc_static:
    mov eax,[tc_data_end]
    cmp esi,1
    jbe .aligned
    dec esi
    add eax,esi
    not esi
    and eax,esi
.aligned:
    mov ecx,eax
    add ecx,edi
    jc .oom
    cmp ecx,TC_DATA_STATIC_MAX
    jbe .ok
.oom:
    lea rdi,[k_tc_err_datafull]
    jmp tc_error
.ok:
    mov [tc_data_end],ecx
    ret

; tc_is_alnum(al) -> cf=1 if [A-Za-z0-9_]
tc_is_alpha:
    cmp al,'_'
    je .yes
    cmp al,'A'
    jb .no
    cmp al,'Z'
    jbe .yes
    cmp al,'a'
    jb .no
    cmp al,'z'
    jbe .yes
.no:
    clc
    ret
.yes:
    stc
    ret

tc_is_alnum:
    cmp al,'0'
    jb tc_is_alpha
    cmp al,'9'
    jbe .yes
    jmp tc_is_alpha
.yes:
    stc
    ret

; ============================================================================
; Section 2: Lexer + Preprocessor (#include skip, #define int constants)
; ============================================================================

; Helper: decode backslash escape at [tc_src_cur] -> al = char, advances tc_src_cur
tc_read_escape:
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .zero
    movzx eax,byte [rsi]
    inc qword [tc_src_cur]
    cmp al,'n'
    je .nl
    cmp al,'r'
    je .cr
    cmp al,'t'
    je .tb
    cmp al,'0'
    je .nul
    cmp al,'x'
    je .hex
    ret
.nl: mov al,10
    ret
.cr: mov al,13
    ret
.tb: mov al,9
    ret
.nul: xor eax,eax
    ret
.hex:
    xor eax,eax
    mov ecx,2
.hlp:
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .hdone
    movzx edx,byte [rsi]
    cmp dl,'0'
    jb .hdone
    cmp dl,'9'
    jbe .hd
    or dl,32
    cmp dl,'a'
    jb .hdone
    cmp dl,'f'
    ja .hdone
    sub dl,'a'-10
    jmp .ha
.hd:
    sub dl,'0'
.ha:
    shl eax,4
    or eax,edx
    inc qword [tc_src_cur]
    dec ecx
    jnz .hlp
.hdone:
    ret
.zero:
    xor eax,eax
    ret

; Helper: lookup #define by name rdi -> rax = ptr to val (qword) or 0
tc_find_def:
    push rbx
    push r12
    mov r12d,[tc_def_cnt]
    lea rbx,[tc_defs]
.lp:
    test r12d,r12d
    jz .no
    mov rsi,rbx
    call tc_streq
    test eax,eax
    jnz .yes
    add rbx,40
    dec r12d
    jmp .lp
.yes:
    lea rax,[rbx+32]
    pop r12
    pop rbx
    ret
.no:
    xor eax,eax
    pop r12
    pop rbx
    ret

; Parse simple constant on a #define line (up to '\n' or '//')
; Reads from [tc_src_cur], returns rax = val, edx = 1 valid / 0 skip
tc_pp_skip_ws:
.lp:
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .done
    mov al,[rsi]
    cmp al,' '
    je .adv
    cmp al,9
    je .adv
    cmp al,13
    je .adv
.done:
    ret
.adv:
    inc qword [tc_src_cur]
    jmp .lp

tc_pp_atom:
    push rbx
    call tc_pp_skip_ws
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .bad
    movzx eax,byte [rsi]
    cmp al,'('
    je .paren
    cmp al,'-'
    je .neg
    cmp al,'+'
    je .pos
    cmp al,'~'
    je .bnot
    cmp al,39                           ; '\''
    je .ch
    cmp al,'0'
    jb .chk_id
    cmp al,'9'
    jbe .num
.chk_id:
    call tc_is_alpha
    jnc .bad
    lea rdi,[tc_saved_id]
    xor ecx,ecx
.idlp:
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .iddone
    mov al,[rsi]
    call tc_is_alnum
    jnc .iddone
    cmp ecx,31
    jae .idskip
    mov [rdi+rcx],al
    inc ecx
.idskip:
    inc qword [tc_src_cur]
    jmp .idlp
.iddone:
    mov byte [rdi+rcx],0
    call tc_find_def
    test rax,rax
    jz .bad
    mov rax,[rax]
    mov edx,1
    pop rbx
    ret
.paren:
    inc qword [tc_src_cur]
    call tc_enter_depth
    call tc_pp_expr
    call tc_leave_depth
    test edx,edx
    jz .bad
    mov rbx,rax
    call tc_pp_skip_ws
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .bad
    cmp byte [rsi],')'
    jne .bad
    inc qword [tc_src_cur]
    mov rax,rbx
    mov edx,1
    pop rbx
    ret
.neg:
    inc qword [tc_src_cur]
    call tc_enter_depth
    call tc_pp_atom
    call tc_leave_depth
    neg rax
    pop rbx
    ret
.pos:
    inc qword [tc_src_cur]
    call tc_enter_depth
    call tc_pp_atom
    call tc_leave_depth
    pop rbx
    ret
.bnot:
    inc qword [tc_src_cur]
    call tc_enter_depth
    call tc_pp_atom
    call tc_leave_depth
    not rax
    pop rbx
    ret
.ch:
    inc qword [tc_src_cur]
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .bad
    movzx eax,byte [rsi]
    inc qword [tc_src_cur]
    cmp al,'\'
    jne .ch_cl
    call tc_read_escape
.ch_cl:
    mov rbx,rax
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .bad
    cmp byte [rsi],39
    jne .bad
    inc qword [tc_src_cur]
    mov rax,rbx
    mov edx,1
    pop rbx
    ret
.num:
    xor ebx,ebx
    cmp al,'0'
    jne .dec
    lea rcx,[rsi+1]
    cmp rcx,[tc_src_end]
    jae .dec
    mov dl,[rcx]
    cmp dl,'x'
    je .hex
    cmp dl,'X'
    je .hex
.dec:
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .num_done
    movzx eax,byte [rsi]
    sub eax,'0'
    cmp eax,9
    ja .num_done
    imul rbx,10
    add rbx,rax
    inc qword [tc_src_cur]
    jmp .dec
.hex:
    add qword [tc_src_cur],2
.hlp:
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .num_done
    movzx eax,byte [rsi]
    cmp al,'0'
    jb .num_done
    cmp al,'9'
    jbe .hd
    or al,32
    cmp al,'a'
    jb .num_done
    cmp al,'f'
    ja .num_done
    sub al,'a'-10
    jmp .ha
.hd:
    sub al,'0'
.ha:
    shl rbx,4
    or rbx,rax
    inc qword [tc_src_cur]
    jmp .hlp
.num_done:
    mov rax,rbx
    mov edx,1
    pop rbx
    ret
.bad:
    xor eax,eax
    xor edx,edx
    pop rbx
    ret

tc_pp_expr:
    push rbx
    push r12
    call tc_pp_atom
    test edx,edx
    jz .bad
    mov rbx,rax
.lp:
    call tc_pp_skip_ws
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .ok
    movzx r12d,byte [rsi]
    cmp r12d,'+'
    je .bin
    cmp r12d,'-'
    je .bin
    cmp r12d,'*'
    je .bin
    cmp r12d,'/'
    je .chk_div
    cmp r12d,'|'
    je .bin
    cmp r12d,'&'
    je .bin
    cmp r12d,'^'
    je .bin
    cmp r12d,'<'
    je .chk_shl
    cmp r12d,'>'
    je .chk_shr
    jmp .ok
.chk_div:
    lea rcx,[rsi+1]
    cmp rcx,[tc_src_end]
    jae .bin
    cmp byte [rcx],'/'
    je .ok
    cmp byte [rcx],'*'
    je .ok
    jmp .bin
.chk_shl:
    lea rcx,[rsi+1]
    cmp rcx,[tc_src_end]
    jae .ok
    cmp byte [rcx],'<'
    jne .ok
    add qword [tc_src_cur],2
    call tc_pp_atom
    test edx,edx
    jz .bad
    mov ecx,eax
    shl rbx,cl
    jmp .lp
.chk_shr:
    lea rcx,[rsi+1]
    cmp rcx,[tc_src_end]
    jae .ok
    cmp byte [rcx],'>'
    jne .ok
    add qword [tc_src_cur],2
    call tc_pp_atom
    test edx,edx
    jz .bad
    mov ecx,eax
    sar rbx,cl
    jmp .lp
.bin:
    inc qword [tc_src_cur]
    call tc_pp_atom
    test edx,edx
    jz .bad
    cmp r12d,'+'
    jne .n1
    add rbx,rax
    jmp .lp
.n1: cmp r12d,'-'
    jne .n2
    sub rbx,rax
    jmp .lp
.n2: cmp r12d,'*'
    jne .n3
    imul rbx,rax
    jmp .lp
.n3: cmp r12d,'/'
    jne .n4
    test rax,rax
    jz .bad
    cmp rax,-1
    jne .pp_div
    mov rcx,0x8000000000000000
    cmp rbx,rcx
    je .lp
.pp_div:
    mov rcx,rax
    mov rax,rbx
    cqo
    idiv rcx
    mov rbx,rax
    jmp .lp
.n4: cmp r12d,'|'
    jne .n5
    or rbx,rax
    jmp .lp
.n5: cmp r12d,'&'
    jne .n6
    and rbx,rax
    jmp .lp
.n6: xor rbx,rax
    jmp .lp
.ok:
    mov rax,rbx
    mov edx,1
    pop r12
    pop rbx
    ret
.bad:
    xor eax,eax
    xor edx,edx
    pop r12
    pop rbx
    ret

; Handle preprocessor line starting just after '#'
tc_handle_pp:
    push rbx
    call tc_pp_skip_ws
    ; Check if word is "define"
    mov rsi,[tc_src_cur]
    lea rcx,[rsi+6]
    cmp rcx,[tc_src_end]
    ja .skip_line
    lea rdi,[k_tc_pp_define]
    mov ecx,6
.cmplp:
    mov al,[rsi]
    cmp al,[rdi]
    jne .skip_line
    inc rsi
    inc rdi
    dec ecx
    jnz .cmplp
    ; Must be followed by space or tab
    cmp rsi,[tc_src_end]
    jae .skip_line
    mov al,[rsi]
    cmp al,' '
    je .is_def
    cmp al,9
    jne .skip_line
.is_def:
    mov [tc_src_cur],rsi
    call tc_pp_skip_ws
    ; Read macro name into tc_ident
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .skip_line
    mov al,[rsi]
    call tc_is_alpha
    jnc .skip_line
    lea rdi,[tc_ident]
    xor ecx,ecx
.nmlp:
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .nmdone
    mov al,[rsi]
    call tc_is_alnum
    jnc .nmdone
    cmp ecx,31
    jae .nmskip
    mov [rdi+rcx],al
    inc ecx
.nmskip:
    inc qword [tc_src_cur]
    jmp .nmlp
.nmdone:
    mov byte [rdi+rcx],0
    ; If immediately followed by '(', it's a function-like macro -> skip line
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .skip_line
    cmp byte [rsi],'('
    je .skip_line
    call tc_pp_expr
    test edx,edx
    jz .skip_line
    mov rbx,rax
    ; Store or update in tc_defs
    lea rdi,[tc_ident]
    call tc_find_def
    test rax,rax
    jz .new_def
    mov [rax],rbx
    jmp .skip_line
.new_def:
    mov eax,[tc_def_cnt]
    cmp eax,TC_MAX_DEFS
    jae .skip_line
    imul rcx,rax,40
    lea rdi,[tc_defs]
    add rdi,rcx
    lea rsi,[tc_ident]
    call tc_strcpy31
    mov [rdi+32],rbx
    inc dword [tc_def_cnt]
.skip_line:
    mov rsi,[tc_src_cur]
.sklp:
    cmp rsi,[tc_src_end]
    jae .skdone
    mov al,[rsi]
    inc rsi
    cmp al,10
    jne .sklp
    inc dword [tc_line]
.skdone:
    mov [tc_src_cur],rsi
    pop rbx
    ret

; tc_next() -> advances lexer, sets [tc_tok], [tc_ival], [tc_ident]
tc_next:
    push rbx
    push r12
    push r13
.again:
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .eof
    movzx eax,byte [rsi]
    ; Skip whitespace
    cmp al,' '
    je .ws
    cmp al,9
    je .ws
    cmp al,13
    je .ws
    cmp al,10
    je .nl
    ; Preprocessor line
    cmp al,'#'
    je .pp
    ; Comments // and /* ... */
    cmp al,'/'
    jne .not_comment
    lea rcx,[rsi+1]
    cmp rcx,[tc_src_end]
    jae .not_comment
    mov dl,[rcx]
    cmp dl,'/'
    je .line_cmt
    cmp dl,'*'
    je .blk_cmt
.not_comment:
    ; Identifier or keyword
    call tc_is_alpha
    jc .ident
    ; Number
    cmp al,'0'
    jb .not_num
    cmp al,'9'
    jbe .number
.not_num:
    ; String literal
    cmp al,'"'
    je .string
    ; Char literal
    cmp al,39
    je .char_lit
    ; Operators & punctuation
    inc qword [tc_src_cur]
    mov r12d,eax                        ; first char
    ; Peek next char into r13d (0 if EOF)
    xor r13d,r13d
    mov rcx,[tc_src_cur]
    cmp rcx,[tc_src_end]
    jae .op1
    movzx r13d,byte [rcx]
.op1:
    cmp r12d,'='
    jne .chk_bang
    cmp r13d,'='
    jne .single
    inc qword [tc_src_cur]
    mov dword [tc_tok],TK_EQ
    jmp .ret
.chk_bang:
    cmp r12d,'!'
    jne .chk_lt
    cmp r13d,'='
    jne .single
    inc qword [tc_src_cur]
    mov dword [tc_tok],TK_NE
    jmp .ret
.chk_lt:
    cmp r12d,'<'
    jne .chk_gt
    cmp r13d,'='
    jne .chk_shl
    inc qword [tc_src_cur]
    mov dword [tc_tok],TK_LE
    jmp .ret
.chk_shl:
    cmp r13d,'<'
    jne .single
    inc qword [tc_src_cur]
    mov rcx,[tc_src_cur]
    cmp rcx,[tc_src_end]
    jae .do_shl
    cmp byte [rcx],'='
    jne .do_shl
    inc qword [tc_src_cur]
    mov dword [tc_tok],TK_SHLEQ
    jmp .ret
.do_shl:
    mov dword [tc_tok],TK_SHL
    jmp .ret
.chk_gt:
    cmp r12d,'>'
    jne .chk_amp
    cmp r13d,'='
    jne .chk_shr
    inc qword [tc_src_cur]
    mov dword [tc_tok],TK_GE
    jmp .ret
.chk_shr:
    cmp r13d,'>'
    jne .single
    inc qword [tc_src_cur]
    mov rcx,[tc_src_cur]
    cmp rcx,[tc_src_end]
    jae .do_shr
    cmp byte [rcx],'='
    jne .do_shr
    inc qword [tc_src_cur]
    mov dword [tc_tok],TK_SHREQ
    jmp .ret
.do_shr:
    mov dword [tc_tok],TK_SHR
    jmp .ret
.chk_amp:
    cmp r12d,'&'
    jne .chk_bar
    cmp r13d,'&'
    jne .chk_aeq
    inc qword [tc_src_cur]
    mov dword [tc_tok],TK_LAND
    jmp .ret
.chk_aeq:
    cmp r13d,'='
    jne .single
    inc qword [tc_src_cur]
    mov dword [tc_tok],TK_ANDEQ
    jmp .ret
.chk_bar:
    cmp r12d,'|'
    jne .chk_plus
    cmp r13d,'|'
    jne .chk_oeq
    inc qword [tc_src_cur]
    mov dword [tc_tok],TK_LOR
    jmp .ret
.chk_oeq:
    cmp r13d,'='
    jne .single
    inc qword [tc_src_cur]
    mov dword [tc_tok],TK_OREQ
    jmp .ret
.chk_plus:
    cmp r12d,'+'
    jne .chk_minus
    cmp r13d,'+'
    jne .chk_peq
    inc qword [tc_src_cur]
    mov dword [tc_tok],TK_INC
    jmp .ret
.chk_peq:
    cmp r13d,'='
    jne .single
    inc qword [tc_src_cur]
    mov dword [tc_tok],TK_ADDEQ
    jmp .ret
.chk_minus:
    cmp r12d,'-'
    jne .chk_star
    cmp r13d,'-'
    jne .chk_meq
    inc qword [tc_src_cur]
    mov dword [tc_tok],TK_DEC
    jmp .ret
.chk_meq:
    cmp r13d,'='
    jne .single
    inc qword [tc_src_cur]
    mov dword [tc_tok],TK_SUBEQ
    jmp .ret
.chk_star:
    cmp r12d,'*'
    jne .chk_slash
    cmp r13d,'='
    jne .single
    inc qword [tc_src_cur]
    mov dword [tc_tok],TK_MULEQ
    jmp .ret
.chk_slash:
    cmp r12d,'/'
    jne .chk_pct
    cmp r13d,'='
    jne .single
    inc qword [tc_src_cur]
    mov dword [tc_tok],TK_DIVEQ
    jmp .ret
.chk_pct:
    cmp r12d,'%'
    jne .chk_caret
    cmp r13d,'='
    jne .single
    inc qword [tc_src_cur]
    mov dword [tc_tok],TK_MODEQ
    jmp .ret
.chk_caret:
    cmp r12d,'^'
    jne .single
    cmp r13d,'='
    jne .single
    inc qword [tc_src_cur]
    mov dword [tc_tok],TK_XOREQ
    jmp .ret
.single:
    mov [tc_tok],r12d
    jmp .ret

.ws:
    inc qword [tc_src_cur]
    jmp .again
.nl:
    inc qword [tc_src_cur]
    inc dword [tc_line]
    jmp .again
.pp:
    inc qword [tc_src_cur]
    call tc_handle_pp
    jmp .again
.line_cmt:
    add rsi,2
.lclp:
    cmp rsi,[tc_src_end]
    jae .lcdone
    cmp byte [rsi],10
    je .lcdone
    inc rsi
    jmp .lclp
.lcdone:
    mov [tc_src_cur],rsi
    jmp .again
.blk_cmt:
    add rsi,2
.bclp:
    cmp rsi,[tc_src_end]
    jae .bcerr
    mov al,[rsi]
    inc rsi
    cmp al,10
    jne .bc2
    inc dword [tc_line]
    jmp .bclp
.bc2:
    cmp al,'*'
    jne .bclp
    cmp rsi,[tc_src_end]
    jae .bcerr
    cmp byte [rsi],'/'
    jne .bclp
    inc rsi
    mov [tc_src_cur],rsi
    jmp .again
.bcerr:
    lea rdi,[k_tc_err_cmt]
    jmp tc_error

.ident:
    lea rdi,[tc_ident]
    xor ecx,ecx
.id_lp:
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .id_done
    mov al,[rsi]
    call tc_is_alnum
    jnc .id_done
    cmp ecx,31
    jae .id_sk
    mov [rdi+rcx],al
    inc ecx
.id_sk:
    inc qword [tc_src_cur]
    jmp .id_lp
.id_done:
    mov byte [rdi+rcx],0
    ; 1. Check keywords table
    lea rbx,[tc_kw_table]
.kw_lp:
    mov eax,[rbx]
    test eax,eax
    jz .chk_builtin_const
    mov edx,[rbx+4]
    lea rsi,[tc_kw_table]
    add rsi,rdx
    lea rdi,[tc_ident]
    call tc_streq
    test eax,eax
    jnz .kw_hit
    add rbx,8
    jmp .kw_lp
.kw_hit:
    mov eax,[rbx]
    mov [tc_tok],eax
    jmp .ret
.chk_builtin_const:
    ; true -> 1, false -> 0, NULL -> 0
    lea rdi,[tc_ident]
    lea rsi,[k_tc_true]
    call tc_streq
    test eax,eax
    jz .chk_false
    mov qword [tc_ival],1
    mov dword [tc_tok],TK_NUM
    jmp .ret
.chk_false:
    lea rsi,[k_tc_false]
    call tc_streq
    test eax,eax
    jnz .const0
    lea rsi,[k_tc_null]
    call tc_streq
    test eax,eax
    jnz .const0
    ; 2. Check #define table
    lea rdi,[tc_ident]
    call tc_find_def
    test rax,rax
    jz .plain_id
    mov rax,[rax]
    mov [tc_ival],rax
    mov dword [tc_tok],TK_NUM
    jmp .ret
.const0:
    mov qword [tc_ival],0
    mov dword [tc_tok],TK_NUM
    jmp .ret
.plain_id:
    mov dword [tc_tok],TK_ID
    jmp .ret

.number:
    xor ebx,ebx
    cmp al,'0'
    jne .num_dec
    lea rcx,[rsi+1]
    cmp rcx,[tc_src_end]
    jae .num_dec
    mov dl,[rcx]
    cmp dl,'x'
    je .num_hex
    cmp dl,'X'
    je .num_hex
.num_dec:
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .num_sfx
    movzx eax,byte [rsi]
    sub eax,'0'
    cmp eax,9
    ja .num_sfx
    imul rbx,10
    add rbx,rax
    inc qword [tc_src_cur]
    jmp .num_dec
.num_hex:
    add qword [tc_src_cur],2
.num_hlp:
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .num_sfx
    movzx eax,byte [rsi]
    cmp al,'0'
    jb .num_sfx
    cmp al,'9'
    jbe .nhd
    or al,32
    cmp al,'a'
    jb .num_sfx
    cmp al,'f'
    ja .num_sfx
    sub al,'a'-10
    jmp .nha
.nhd:
    sub al,'0'
.nha:
    shl rbx,4
    or rbx,rax
    inc qword [tc_src_cur]
    jmp .num_hlp
.num_sfx:
    ; Consume optional u/U/l/L integer suffixes
.sfx_lp:
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .num_ok
    mov al,[rsi]
    or al,32
    cmp al,'u'
    je .sfx_adv
    cmp al,'l'
    jne .num_ok
.sfx_adv:
    inc qword [tc_src_cur]
    jmp .sfx_lp
.num_ok:
    mov [tc_ival],rbx
    mov dword [tc_tok],TK_NUM
    jmp .ret

.char_lit:
    inc qword [tc_src_cur]
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .ch_err
    movzx eax,byte [rsi]
    inc qword [tc_src_cur]
    cmp al,'\'
    jne .ch_end
    call tc_read_escape
.ch_end:
    mov [tc_ival],rax
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .ch_err
    cmp byte [rsi],39
    jne .ch_err
    inc qword [tc_src_cur]
    mov dword [tc_tok],TK_NUM
    jmp .ret
.ch_err:
    lea rdi,[k_tc_err_char]
    jmp tc_error

.string:
    ; Allocate string directly in data_buf at current tc_data_end!
    mov r12d,[tc_data_end]              ; start offset
    mov r13,[tc_data_buf]
.str_seg:
    inc qword [tc_src_cur]              ; skip opening '"'
.str_lp:
    mov rsi,[tc_src_cur]
    cmp rsi,[tc_src_end]
    jae .str_err
    movzx eax,byte [rsi]
    inc qword [tc_src_cur]
    cmp al,'"'
    je .str_chk_adj
    cmp al,10
    je .str_err
    cmp al,'\'
    jne .str_put
    call tc_read_escape
.str_put:
    mov ecx,[tc_data_end]
    cmp ecx,TC_DATA_STATIC_MAX - 2
    jae .str_oom
    mov [r13+rcx],al
    inc dword [tc_data_end]
    jmp .str_lp
.str_chk_adj:
    ; Support standard C adjacent string literal concatenation: "a" "b"
    mov rsi,[tc_src_cur]
.adj_ws:
    cmp rsi,[tc_src_end]
    jae .str_fin
    mov al,[rsi]
    cmp al,' '
    je .adj_adv
    cmp al,9
    je .adj_adv
    cmp al,13
    je .adj_adv
    cmp al,10
    je .adj_nl
    cmp al,'"'
    jne .str_fin
    mov [tc_src_cur],rsi
    jmp .str_seg
.adj_nl:
    inc dword [tc_line]
.adj_adv:
    inc rsi
    jmp .adj_ws
.str_fin:
    mov ecx,[tc_data_end]
    cmp ecx,TC_DATA_STATIC_MAX
    jae .str_oom
    mov byte [r13+rcx],0
    inc dword [tc_data_end]
    mov [tc_ival],r12
    mov dword [tc_tok],TK_STR
    jmp .ret
.str_err:
    lea rdi,[k_tc_err_str]
    jmp tc_error
.str_oom:
    lea rdi,[k_tc_err_datafull]
    jmp tc_error

.eof:
    mov dword [tc_tok],TK_EOF
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; tc_expect(edi=expected_tok, rsi=err_msg_zstr)
tc_expect:
    cmp [tc_tok],edi
    je .ok
    mov rdi,rsi
    jmp tc_error
.ok:
    jmp tc_next

; ============================================================================
; Section 3: Types, Symbol Tables, and Built-in Function Lookup
; ============================================================================

; tc_is_type_tok(edi=tok) -> eax=1 if starts a declaration type
tc_is_type_tok:
    cmp edi,TK_INT
    je .y
    cmp edi,TK_CHAR
    je .y
    cmp edi,TK_VOID
    je .y
    cmp edi,TK_UNSIGNED
    je .y
    cmp edi,TK_SIGNED
    je .y
    cmp edi,TK_CONST
    je .y
    cmp edi,TK_STATIC
    je .y
    cmp edi,TK_LONG
    je .y
    cmp edi,TK_SHORT
    je .y
    cmp edi,TK_BOOL
    je .y
    xor eax,eax
    ret
.y:
    mov eax,1
    ret

; tc_parse_base_type() -> eax = base type (TY_INT/TY_CHAR/TY_UCHAR/TY_VOID)
tc_parse_base_type:
    push rbx
    push r12
    xor ebx,ebx                         ; 0=default int, 1=char, 2=void
    xor r12d,r12d                       ; unsigned flag
.lp:
    mov eax,[tc_tok]
    cmp eax,TK_CONST
    je .adv
    cmp eax,TK_STATIC
    je .adv
    cmp eax,TK_SIGNED
    je .adv
    cmp eax,TK_LONG
    je .adv
    cmp eax,TK_SHORT
    je .adv
    cmp eax,TK_INT
    je .adv
    cmp eax,TK_BOOL
    je .adv
    cmp eax,TK_UNSIGNED
    je .set_u
    cmp eax,TK_CHAR
    je .set_c
    cmp eax,TK_VOID
    je .set_v
    jmp .done
.set_u:
    mov r12d,1
    jmp .adv
.set_c:
    mov ebx,1
    jmp .adv
.set_v:
    mov ebx,2
.adv:
    call tc_next
    jmp .lp
.done:
    cmp ebx,2
    je .ret_v
    cmp ebx,1
    jne .ret_i
    mov eax,TY_CHAR
    test r12d,r12d
    jz .out
    mov eax,TY_UCHAR
    jmp .out
.ret_v:
    mov eax,TY_VOID
    jmp .out
.ret_i:
    mov eax,TY_INT
.out:
    pop r12
    pop rbx
    ret

; tc_parse_ptr_stars(edi=base_ty) -> eax = ty with ptr_depth incremented
tc_parse_ptr_stars:
    push rbx
    mov ebx,edi
.lp:
    cmp dword [tc_tok],'*'
    jne .done
    add ebx,(1 << TY_PTR_SHIFT)
    call tc_next
    jmp .lp
.done:
    mov eax,ebx
    pop rbx
    ret

; tc_type_size(edi=ty) -> eax = 1 or 4 (size of scalar/pointer variable)
tc_type_size:
    test edi,TY_PTR_MASK
    jnz .s4
    mov eax,edi
    and eax,TY_BASE_MASK
    cmp eax,TY_CHAR
    je .s1
    cmp eax,TY_UCHAR
    je .s1
.s4:
    mov eax,4
    ret
.s1:
    mov eax,1
    ret

; tc_ptr_stride(edi=ty) -> eax = pointee size (1 for char*, 4 for int*/T**)
tc_ptr_stride:
    mov eax,edi
    and eax,TY_PTR_MASK
    shr eax,TY_PTR_SHIFT
    cmp eax,2
    jae .s4
    cmp eax,1
    jne .s1
    mov eax,edi
    and eax,TY_BASE_MASK
    cmp eax,TY_CHAR
    je .s1
    cmp eax,TY_UCHAR
    je .s1
.s4:
    mov eax,4
    ret
.s1:
    mov eax,1
    ret

; tc_deref_ty(edi=ty) -> eax = ty with ptr_depth-1 and TY_IS_ARRAY cleared
tc_deref_ty:
    mov eax,edi
    and eax,~TY_IS_ARRAY
    test eax,TY_PTR_MASK
    jz .done
    sub eax,(1 << TY_PTR_SHIFT)
.done:
    ret

; tc_emit_load(edi=ty) -> emits OP_LI / OP_LC / OP_LBU
tc_emit_load:
    test edi,TY_PTR_MASK
    jnz .li
    mov eax,edi
    and eax,TY_BASE_MASK
    cmp eax,TY_CHAR
    je .lc
    cmp eax,TY_UCHAR
    je .lbu
.li:
    mov edi,OP_LI
    xor esi,esi
    jmp tc_emit
.lc:
    mov edi,OP_LC
    xor esi,esi
    jmp tc_emit
.lbu:
    mov edi,OP_LBU
    xor esi,esi
    jmp tc_emit

; tc_emit_store(edi=ty) -> emits OP_SI / OP_SC
tc_emit_store:
    test edi,TY_PTR_MASK
    jnz .si
    mov eax,edi
    and eax,TY_BASE_MASK
    cmp eax,TY_CHAR
    je .sc
    cmp eax,TY_UCHAR
    je .sc
.si:
    mov edi,OP_SI
    xor esi,esi
    jmp tc_emit
.sc:
    mov edi,OP_SC
    xor esi,esi
    jmp tc_emit

; tc_rvalue() -> if [tc_is_lval]==1, converts address in A to value (unless array)
tc_rvalue:
    cmp dword [tc_is_lval],0
    je .done
    mov dword [tc_is_lval],0
    mov edi,[tc_expr_ty]
    test edi,TY_IS_ARRAY
    jnz .decay
    jmp tc_emit_load
.decay:
    and dword [tc_expr_ty],~TY_IS_ARRAY
.done:
    ret

; Symbol lookup: searches locals backwards (innermost block first), then globals
; tc_find_local(rdi=name) -> rax = sym_ptr or 0
tc_find_local:
    push rbx
    mov ecx,[tc_loc_cnt]
    test ecx,ecx
    jz .no
.lp:
    dec ecx
    imul rbx,rcx,SYM_SZ
    lea rsi,[tc_locs]
    add rsi,rbx
    call tc_streq
    test eax,eax
    jnz .yes
    test ecx,ecx
    jnz .lp
.no:
    xor eax,eax
    pop rbx
    ret
.yes:
    mov rax,rsi
    pop rbx
    ret

; tc_find_global(rdi=name) -> rax = sym_ptr or 0
tc_find_global:
    push rbx
    mov ecx,[tc_glob_cnt]
    xor edx,edx
.lp:
    cmp edx,ecx
    jae .no
    imul rbx,rdx,SYM_SZ
    lea rsi,[tc_globs]
    add rsi,rbx
    call tc_streq
    test eax,eax
    jnz .yes
    inc edx
    jmp .lp
.no:
    xor eax,eax
    pop rbx
    ret
.yes:
    mov rax,rsi
    pop rbx
    ret

; tc_find_func(rdi=name) -> rax = fn_ptr or 0
tc_find_func:
    push rbx
    mov ecx,[tc_func_cnt]
    xor edx,edx
.lp:
    cmp edx,ecx
    jae .no
    imul rbx,rdx,FN_SZ
    lea rsi,[tc_funcs]
    add rsi,rbx
    call tc_streq
    test eax,eax
    jnz .yes
    inc edx
    jmp .lp
.no:
    xor eax,eax
    pop rbx
    ret
.yes:
    mov rax,rsi
    pop rbx
    ret

; tc_get_or_add_func(rdi=name) -> rax = fn_ptr
tc_get_or_add_func:
    push rbx
    push rdi
    call tc_find_func
    test rax,rax
    jnz .found
    mov eax,[tc_func_cnt]
    cmp eax,TC_MAX_FUNCS
    jb .add
    lea rdi,[k_tc_err_toomanyfn]
    jmp tc_error
.add:
    imul rbx,rax,FN_SZ
    lea rax,[tc_funcs]
    add rax,rbx
    mov rdi,rax
    mov rsi,[rsp]
    call tc_strcpy31
    mov dword [rax+FN_PC],-1
    mov dword [rax+FN_NPARAMS],-1
    mov dword [rax+FN_RET_TY],TY_INT
    mov dword [rax+FN_PATCH_HEAD],-1
    mov ecx,[tc_line]
    mov [rax+FN_FIRST_LINE],ecx
    mov dword [rax+FN_FLAGS],0
    inc dword [tc_func_cnt]
.found:
    pop rdi
    pop rbx
    ret

; tc_find_builtin(rdi=name) -> rax = ptr to builtin entry (12B: id, nargs, name_off) or 0
tc_find_builtin:
    push rbx
    lea rbx,[tc_builtin_table]
.lp:
    cmp dword [rbx],-1
    je .no
    mov edx,[rbx+8]
    lea rsi,[tc_builtin_table]
    add rsi,rdx
    call tc_streq
    test eax,eax
    jnz .yes
    add rbx,12
    jmp .lp
.yes:
    mov rax,rbx
    pop rbx
    ret
.no:
    xor eax,eax
    pop rbx
    ret

; ============================================================================
; Section 4: Constant Expression Evaluator (for global initializers, case, dims)
; ============================================================================
tc_const_primary:
    push rbx
    mov eax,[tc_tok]
    cmp eax,TK_NUM
    je .num
    cmp eax,TK_STR
    je .str
    cmp eax,'('
    je .par
    cmp eax,'-'
    je .neg
    cmp eax,'+'
    je .pos
    cmp eax,'~'
    je .bnot
    cmp eax,'!'
    je .lnot
    lea rdi,[k_tc_err_const]
    jmp tc_error
.num:
.str:
    mov rbx,[tc_ival]
    call tc_next
    mov rax,rbx
    pop rbx
    ret
.par:
    call tc_next
    call tc_enter_depth
    call tc_const_expr
    call tc_leave_depth
    mov rbx,rax
    mov edi,')'
    lea rsi,[k_tc_err_rparen]
    call tc_expect
    mov rax,rbx
    pop rbx
    ret
.neg:
    call tc_next
    call tc_enter_depth
    call tc_const_primary
    call tc_leave_depth
    neg rax
    pop rbx
    ret
.pos:
    call tc_next
    call tc_enter_depth
    call tc_const_primary
    call tc_leave_depth
    pop rbx
    ret
.bnot:
    call tc_next
    call tc_enter_depth
    call tc_const_primary
    call tc_leave_depth
    not rax
    pop rbx
    ret
.lnot:
    call tc_next
    call tc_enter_depth
    call tc_const_primary
    call tc_leave_depth
    test rax,rax
    sete al
    movzx eax,al
    pop rbx
    ret

tc_const_mul:
    push rbx
    push r12
    call tc_const_primary
    mov rbx,rax
.lp:
    mov r12d,[tc_tok]
    cmp r12d,'*'
    je .do
    cmp r12d,'/'
    je .do
    cmp r12d,'%'
    jne .done
.do:
    call tc_next
    call tc_const_primary
    cmp r12d,'*'
    jne .dv
    imul rbx,rax
    jmp .lp
.dv:
    test rax,rax
    jnz .dv_ok
    lea rdi,[k_tc_err_div0]
    jmp tc_error
.dv_ok:
    cmp rax,-1
    jne .dv_go
    mov rcx,0x8000000000000000
    cmp rbx,rcx
    jne .dv_go
    xor edx,edx
    cmp r12d,'/'
    cmovne rbx,rdx
    jmp .lp
.dv_go:
    mov rcx,rax
    mov rax,rbx
    cqo
    idiv rcx
    cmp r12d,'/'
    cmove rbx,rax
    cmovne rbx,rdx
    jmp .lp
.done:
    mov rax,rbx
    pop r12
    pop rbx
    ret

tc_const_add:
    push rbx
    push r12
    call tc_const_mul
    mov rbx,rax
.lp:
    mov r12d,[tc_tok]
    cmp r12d,'+'
    je .do
    cmp r12d,'-'
    jne .done
.do:
    call tc_next
    call tc_const_mul
    cmp r12d,'+'
    jne .sub
    add rbx,rax
    jmp .lp
.sub:
    sub rbx,rax
    jmp .lp
.done:
    mov rax,rbx
    pop r12
    pop rbx
    ret

; Shift: add ( ('<<'|'>>') add )*
tc_const_shift:
    push rbx
    push r12
    call tc_const_add
    mov rbx,rax
.lp:
    mov r12d,[tc_tok]
    cmp r12d,TK_SHL
    je .do
    cmp r12d,TK_SHR
    jne .done
.do:
    call tc_next
    call tc_const_add
    mov ecx,eax
    cmp r12d,TK_SHL
    jne .shr
    shl rbx,cl
    jmp .lp
.shr:
    sar rbx,cl
    jmp .lp
.done:
    mov rax,rbx
    pop r12
    pop rbx
    ret

; Bitwise AND: shift ( '&' shift )*
tc_const_band:
    push rbx
    call tc_const_shift
    mov rbx,rax
.lp:
    cmp dword [tc_tok],'&'
    jne .done
    call tc_next
    call tc_const_shift
    and rbx,rax
    jmp .lp
.done:
    mov rax,rbx
    pop rbx
    ret

; Bitwise XOR: band ( '^' band )*
tc_const_bxor:
    push rbx
    call tc_const_band
    mov rbx,rax
.lp:
    cmp dword [tc_tok],'^'
    jne .done
    call tc_next
    call tc_const_band
    xor rbx,rax
    jmp .lp
.done:
    mov rax,rbx
    pop rbx
    ret

; Bitwise OR: bxor ( '|' bxor )*
tc_const_expr:
    push rbx
    call tc_const_bxor
    mov rbx,rax
.lp:
    cmp dword [tc_tok],'|'
    jne .done
    call tc_next
    call tc_const_bxor
    or rbx,rax
    jmp .lp
.done:
    mov rax,rbx
    pop rbx
    ret

; ============================================================================
; Section 5: Recursive-Descent Expression Parser (Exact Standard C Precedence)
; ============================================================================

tc_enter_depth:
    inc dword [tc_depth]
    cmp dword [tc_depth],TC_MAX_PARSE_DEPTH
    jbe .ok
    lea rdi,[k_tc_err_depth]
    jmp tc_error
.ok:
    ret

tc_leave_depth:
    dec dword [tc_depth]
    ret

; Primary: NUM | STR | '(' expr ')' | ID | call(...)
tc_parse_primary:
    push rbx
    push r12
    push r13
    mov dword [tc_expr_dim2],0
    mov eax,[tc_tok]
    cmp eax,TK_NUM
    je .num
    cmp eax,TK_STR
    je .str
    cmp eax,'('
    je .paren
    cmp eax,TK_ID
    je .ident
    lea rdi,[k_tc_err_expr]
    jmp tc_error

.num:
    mov edi,OP_IMM
    mov esi,[tc_ival]
    call tc_emit
    mov dword [tc_expr_ty],TY_INT
    mov dword [tc_is_lval],0
    call tc_next
    jmp .done

.str:
    mov edi,OP_LEA_G
    mov esi,[tc_ival]
    call tc_emit
    mov dword [tc_expr_ty],TY_CHAR | (1 << TY_PTR_SHIFT)
    mov dword [tc_is_lval],0
    call tc_next
    jmp .done

.paren:
    call tc_next
    call tc_enter_depth
    call tc_parse_expr
    call tc_leave_depth
    mov edi,')'
    lea rsi,[k_tc_err_rparen]
    call tc_expect
    jmp .done

.ident:
    ; Save identifier name before advancing
    sub rsp,32
    mov rdi,rsp
    lea rsi,[tc_ident]
    call tc_strcpy31
    call tc_next
    cmp dword [tc_tok],'('
    je .func_call

    ; Variable lookup: locals first, then globals
    mov rdi,rsp
    call tc_find_local
    test rax,rax
    jz .try_glob
    mov edi,OP_LEA_L
    mov esi,[rax+SYM_OFF]
    mov ebx,[rax+SYM_TY]
    mov r12d,[rax+SYM_DIM2]
    call tc_emit
    mov [tc_expr_ty],ebx
    mov [tc_expr_dim2],r12d
    mov dword [tc_is_lval],1
    add rsp,32
    jmp .done

.try_glob:
    mov rdi,rsp
    call tc_find_global
    test rax,rax
    jz .undef_id
    mov edi,OP_LEA_G
    mov esi,[rax+SYM_OFF]
    mov ebx,[rax+SYM_TY]
    mov r12d,[rax+SYM_DIM2]
    call tc_emit
    mov [tc_expr_ty],ebx
    mov [tc_expr_dim2],r12d
    mov dword [tc_is_lval],1
    add rsp,32
    jmp .done

.undef_id:
    mov rsi,rsp
    lea rdi,[k_tc_err_undef]
    call tc_error_ident

.func_call:
    call tc_next                        ; consume '('
    ; Parse argument list (each pushed onto VM eval stack left-to-right!)
    xor r13d,r13d                       ; arg_count = 0
    cmp dword [tc_tok],')'
    je .args_done
.arg_lp:
    call tc_enter_depth
    call tc_parse_assign
    call tc_leave_depth
    call tc_rvalue
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    inc r13d
    cmp dword [tc_tok],','
    jne .args_done
    call tc_next
    jmp .arg_lp
.args_done:
    mov edi,')'
    lea rsi,[k_tc_err_rparen]
    call tc_expect

    ; 1. Check built-in OS / libc function table
    mov rdi,rsp
    call tc_find_builtin
    test rax,rax
    jz .user_call
    mov ebx,[rax+0]                     ; fn_id
    mov ecx,[rax+4]                     ; expected nargs
    cmp r13d,ecx
    je .sys_ok
    lea rdi,[k_tc_err_nargs]
    mov rsi,rsp
    call tc_error_ident
.sys_ok:
    mov esi,r13d
    shl esi,8
    or esi,ebx                          ; packed = (nargs<<8) | fn_id
    mov edi,OP_SYS
    call tc_emit
    ; Return type: itoa/strcpy -> char*, others -> int
    mov dword [tc_expr_ty],TY_INT
    cmp ebx,SYS_ITOA
    je .ret_cptr
    cmp ebx,SYS_STRCPY
    jne .sys_done
.ret_cptr:
    mov dword [tc_expr_ty],TY_CHAR | (1 << TY_PTR_SHIFT)
.sys_done:
    mov dword [tc_is_lval],0
    add rsp,32
    jmp .done

.user_call:
    mov rdi,rsp
    call tc_get_or_add_func
    mov rbx,rax                         ; fn_ptr
    ; If already defined, check nargs if known
    cmp dword [rbx+FN_NPARAMS],0
    jl .emit_ucall
    cmp r13d,[rbx+FN_NPARAMS]
    je .emit_ucall
    lea rdi,[k_tc_err_nargs]
    mov rsi,rsp
    call tc_error_ident
.emit_ucall:
    mov esi,[rbx+FN_PC]
    cmp esi,0
    jge .defined_fn
    ; Forward / mutual call: chain onto FN_PATCH_HEAD!
    mov esi,[rbx+FN_PATCH_HEAD]
    mov edi,OP_CALL
    call tc_emit
    mov [rbx+FN_PATCH_HEAD],eax
    jmp .ucall_fin
.defined_fn:
    mov edi,OP_CALL
    call tc_emit
.ucall_fin:
    mov eax,[rbx+FN_RET_TY]
    mov [tc_expr_ty],eax
    mov dword [tc_is_lval],0
    add rsp,32
.done:
    pop r13
    pop r12
    pop rbx
    ret

; Postfix: primary ( '[' expr ']' | '++' | '--' )*
tc_parse_postfix:
    push rbx
    push r12
    push r13
    call tc_parse_primary
.lp:
    mov eax,[tc_tok]
    cmp eax,'['
    je .index
    cmp eax,TK_INC
    je .post_inc
    cmp eax,TK_DEC
    je .post_dec
    jmp .done

.index:
    mov r12d,[tc_expr_ty]               ; base type
    mov r13d,[tc_expr_dim2]             ; 2D inner dim (0 if 1D)
    ; If base is NOT an array, dereference pointer variable first!
    test r12d,TY_IS_ARRAY
    jnz .idx_arr
    call tc_rvalue
    jmp .idx_push
.idx_arr:
    mov dword [tc_is_lval],0
.idx_push:
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    call tc_next                        ; consume '['
    call tc_enter_depth
    call tc_parse_expr
    call tc_leave_depth
    call tc_rvalue
    mov edi,']'
    lea rsi,[k_tc_err_rbrack]
    call tc_expect

    ; Compute element stride
    mov edi,r12d
    call tc_ptr_stride
    mov ebx,eax                         ; elem_size (1 or 4)
    test r13d,r13d
    jz .idx_1d
    imul ebx,r13d                       ; row_bytes = dim2 * elem_size
.idx_1d:
    cmp ebx,1
    jbe .idx_add
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    mov edi,OP_IMM
    mov esi,ebx
    call tc_emit
    mov edi,OP_MUL
    xor esi,esi
    call tc_emit
.idx_add:
    mov edi,OP_ADD
    xor esi,esi
    call tc_emit
    test r13d,r13d
    jz .idx_deref
    ; First index of 2D array -> still array of row!
    mov [tc_expr_ty],r12d
    mov dword [tc_expr_dim2],0
    mov dword [tc_is_lval],1
    jmp .lp
.idx_deref:
    mov edi,r12d
    call tc_deref_ty
    mov [tc_expr_ty],eax
    mov dword [tc_expr_dim2],0
    mov dword [tc_is_lval],1
    jmp .lp

.post_inc:
    mov r12d,1
    jmp .do_post
.post_dec:
    mov r12d,-1
.do_post:
    cmp dword [tc_is_lval],0
    jne .pi_ok
    lea rdi,[k_tc_err_lval]
    jmp tc_error
.pi_ok:
    mov edi,[tc_expr_ty]
    test edi,TY_PTR_MASK
    jz .pi_sc
    call tc_ptr_stride
    imul r12d,eax
    mov edi,OP_POST_ADD_I
    jmp .pi_em
.pi_sc:
    call tc_type_size
    cmp eax,1
    je .pi_c
    mov edi,OP_POST_ADD_I
    jmp .pi_em
.pi_c:
    mov edi,OP_POST_ADD_C
.pi_em:
    mov esi,r12d
    call tc_emit
    mov dword [tc_is_lval],0
    call tc_next
    jmp .lp

.done:
    pop r13
    pop r12
    pop rbx
    ret

; Unary: ++ | -- | + | - | ! | ~ | * | & | sizeof | (type) cast | postfix
tc_parse_unary:
    push rbx
    push r12
    mov eax,[tc_tok]
    cmp eax,TK_INC
    je .pre_inc
    cmp eax,TK_DEC
    je .pre_dec
    cmp eax,'+'
    je .u_plus
    cmp eax,'-'
    je .u_minus
    cmp eax,'!'
    je .u_not
    cmp eax,'~'
    je .u_bnot
    cmp eax,'*'
    je .u_deref
    cmp eax,'&'
    je .u_addr
    cmp eax,TK_SIZEOF
    je .u_sizeof
    ; Check C cast: '(' followed by a type keyword (e.g. (int)x, (char*)p)
    cmp eax,'('
    jne .fall_post
    ; Peek ahead by saving lexer state!
    mov rbx,[tc_src_cur]
    mov r12d,[tc_line]
    call tc_next
    mov edi,[tc_tok]
    call tc_is_type_tok
    test eax,eax
    jnz .do_cast
    ; Not a cast -> restore lexer state to '('!
    mov [tc_src_cur],rbx
    mov [tc_line],r12d
    mov dword [tc_tok],'('
.fall_post:
    call tc_parse_postfix
    jmp .done

.do_cast:
    call tc_parse_base_type
    mov edi,eax
    call tc_parse_ptr_stars
    mov ebx,eax                         ; target cast type
    mov edi,')'
    lea rsi,[k_tc_err_rparen]
    call tc_expect
    call tc_enter_depth
    call tc_parse_unary
    call tc_leave_depth
    call tc_rvalue
    mov [tc_expr_ty],ebx
    mov dword [tc_is_lval],0
    jmp .done

.pre_inc:
    mov r12d,1
    jmp .do_pre
.pre_dec:
    mov r12d,-1
.do_pre:
    call tc_next
    call tc_enter_depth
    call tc_parse_unary
    call tc_leave_depth
    cmp dword [tc_is_lval],0
    jne .pr_ok
    lea rdi,[k_tc_err_lval]
    jmp tc_error
.pr_ok:
    mov edi,[tc_expr_ty]
    test edi,TY_PTR_MASK
    jz .pr_sc
    call tc_ptr_stride
    imul r12d,eax
    mov edi,OP_PRE_ADD_I
    jmp .pr_em
.pr_sc:
    call tc_type_size
    cmp eax,1
    je .pr_c
    mov edi,OP_PRE_ADD_I
    jmp .pr_em
.pr_c:
    mov edi,OP_PRE_ADD_C
.pr_em:
    mov esi,r12d
    call tc_emit
    mov dword [tc_is_lval],0
    jmp .done

.u_plus:
    call tc_next
    call tc_enter_depth
    call tc_parse_unary
    call tc_leave_depth
    call tc_rvalue
    jmp .done

.u_minus:
    call tc_next
    call tc_enter_depth
    call tc_parse_unary
    call tc_leave_depth
    call tc_rvalue
    mov edi,OP_NEG
    xor esi,esi
    call tc_emit
    mov dword [tc_expr_ty],TY_INT
    jmp .done

.u_not:
    call tc_next
    call tc_enter_depth
    call tc_parse_unary
    call tc_leave_depth
    call tc_rvalue
    mov edi,OP_NOT
    xor esi,esi
    call tc_emit
    mov dword [tc_expr_ty],TY_INT
    jmp .done

.u_bnot:
    call tc_next
    call tc_enter_depth
    call tc_parse_unary
    call tc_leave_depth
    call tc_rvalue
    mov edi,OP_BNOT
    xor esi,esi
    call tc_emit
    mov dword [tc_expr_ty],TY_INT
    jmp .done

.u_deref:
    call tc_next
    call tc_enter_depth
    call tc_parse_unary
    call tc_leave_depth
    call tc_rvalue
    mov edi,[tc_expr_ty]
    call tc_deref_ty
    mov [tc_expr_ty],eax
    mov dword [tc_is_lval],1
    jmp .done

.u_addr:
    call tc_next
    call tc_enter_depth
    call tc_parse_unary
    call tc_leave_depth
    cmp dword [tc_is_lval],0
    jne .ad_ok
    lea rdi,[k_tc_err_lval]
    jmp tc_error
.ad_ok:
    mov dword [tc_is_lval],0
    and dword [tc_expr_ty],~TY_IS_ARRAY
    add dword [tc_expr_ty],(1 << TY_PTR_SHIFT)
    jmp .done

.u_sizeof:
    call tc_next
    mov edi,'('
    lea rsi,[k_tc_err_lparen]
    call tc_expect
    mov edi,[tc_tok]
    call tc_is_type_tok
    test eax,eax
    jz .sz_var
    call tc_parse_base_type
    mov edi,eax
    call tc_parse_ptr_stars
    mov edi,eax
    call tc_type_size
    mov ebx,eax
    jmp .sz_end
.sz_var:
    cmp dword [tc_tok],TK_ID
    jne .sz_def
    lea rdi,[tc_ident]
    call tc_find_local
    test rax,rax
    jnz .sz_sym
    lea rdi,[tc_ident]
    call tc_find_global
    test rax,rax
    jz .sz_def
.sz_sym:
    mov ebx,[rax+SYM_SIZE]
    call tc_next
    jmp .sz_end
.sz_def:
    mov ebx,4
    call tc_next
.sz_end:
    mov edi,')'
    lea rsi,[k_tc_err_rparen]
    call tc_expect
    mov edi,OP_IMM
    mov esi,ebx
    call tc_emit
    mov dword [tc_expr_ty],TY_INT
    mov dword [tc_is_lval],0

.done:
    pop r12
    pop rbx
    ret

; Multiplicative: unary ( ('*'|'/'|'%') unary )*
tc_parse_mul:
    push rbx
    call tc_parse_unary
.lp:
    mov ebx,[tc_tok]
    cmp ebx,'*'
    je .op
    cmp ebx,'/'
    je .op
    cmp ebx,'%'
    jne .done
.op:
    call tc_rvalue
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    call tc_next
    call tc_parse_unary
    call tc_rvalue
    mov edi,OP_MUL
    cmp ebx,'*'
    je .em
    mov edi,OP_DIV
    cmp ebx,'/'
    je .em
    mov edi,OP_MOD
.em:
    xor esi,esi
    call tc_emit
    mov dword [tc_expr_ty],TY_INT
    jmp .lp
.done:
    pop rbx
    ret

; Additive: mul ( ('+'|'-') mul )*  (with real C pointer arithmetic!)
tc_parse_add:
    push rbx
    push r12
    push r13
    call tc_parse_mul
.lp:
    mov ebx,[tc_tok]
    cmp ebx,'+'
    je .op
    cmp ebx,'-'
    jne .done
.op:
    call tc_rvalue
    mov r12d,[tc_expr_ty]               ; lhs type
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    call tc_next
    call tc_parse_mul
    call tc_rvalue
    mov r13d,[tc_expr_ty]               ; rhs type

    ; Pointer + int or Pointer - int scaling
    test r12d,TY_PTR_MASK
    jz .plain
    test r13d,TY_PTR_MASK
    jnz .ptr_diff
    mov edi,r12d
    call tc_ptr_stride
    cmp eax,1
    jbe .ptr_op
    push rax
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    mov edi,OP_IMM
    pop rsi
    call tc_emit
    mov edi,OP_MUL
    xor esi,esi
    call tc_emit
.ptr_op:
    mov edi,OP_ADD
    cmp ebx,'+'
    je .pem
    mov edi,OP_SUB
.pem:
    xor esi,esi
    call tc_emit
    mov [tc_expr_ty],r12d
    jmp .lp

.ptr_diff:
    mov edi,OP_SUB
    xor esi,esi
    call tc_emit
    mov edi,r12d
    call tc_ptr_stride
    cmp eax,1
    jbe .pd_done
    push rax
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    mov edi,OP_IMM
    pop rsi
    call tc_emit
    mov edi,OP_DIV
    xor esi,esi
    call tc_emit
.pd_done:
    mov dword [tc_expr_ty],TY_INT
    jmp .lp

.plain:
    mov edi,OP_ADD
    cmp ebx,'+'
    je .em
    mov edi,OP_SUB
.em:
    xor esi,esi
    call tc_emit
    mov dword [tc_expr_ty],TY_INT
    jmp .lp
.done:
    pop r13
    pop r12
    pop rbx
    ret

; Shift: add ( ('<<'|'>>') add )*
tc_parse_shift:
    push rbx
    call tc_parse_add
.lp:
    mov ebx,[tc_tok]
    cmp ebx,TK_SHL
    je .op
    cmp ebx,TK_SHR
    jne .done
.op:
    call tc_rvalue
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    call tc_next
    call tc_parse_add
    call tc_rvalue
    mov edi,OP_SHL
    cmp ebx,TK_SHL
    je .em
    mov edi,OP_SHR
.em:
    xor esi,esi
    call tc_emit
    mov dword [tc_expr_ty],TY_INT
    jmp .lp
.done:
    pop rbx
    ret

; Relational: shift ( ('<'|'>'|'<='|'>=') shift )*
tc_parse_rel:
    push rbx
    call tc_parse_shift
.lp:
    mov ebx,[tc_tok]
    cmp ebx,'<'
    je .op
    cmp ebx,'>'
    je .op
    cmp ebx,TK_LE
    je .op
    cmp ebx,TK_GE
    jne .done
.op:
    call tc_rvalue
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    call tc_next
    call tc_parse_shift
    call tc_rvalue
    mov edi,OP_LT
    cmp ebx,'<'
    je .em
    mov edi,OP_GT
    cmp ebx,'>'
    je .em
    mov edi,OP_LE
    cmp ebx,TK_LE
    je .em
    mov edi,OP_GE
.em:
    xor esi,esi
    call tc_emit
    mov dword [tc_expr_ty],TY_INT
    jmp .lp
.done:
    pop rbx
    ret

; Equality: rel ( ('=='|'!=') rel )*
tc_parse_eq:
    push rbx
    call tc_parse_rel
.lp:
    mov ebx,[tc_tok]
    cmp ebx,TK_EQ
    je .op
    cmp ebx,TK_NE
    jne .done
.op:
    call tc_rvalue
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    call tc_next
    call tc_parse_rel
    call tc_rvalue
    mov edi,OP_EQ
    cmp ebx,TK_EQ
    je .em
    mov edi,OP_NE
.em:
    xor esi,esi
    call tc_emit
    mov dword [tc_expr_ty],TY_INT
    jmp .lp
.done:
    pop rbx
    ret

; Bitwise AND: eq ( '&' eq )*
tc_parse_band:
    call tc_parse_eq
.lp:
    cmp dword [tc_tok],'&'
    jne .done
    call tc_rvalue
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    call tc_next
    call tc_parse_eq
    call tc_rvalue
    mov edi,OP_AND
    xor esi,esi
    call tc_emit
    mov dword [tc_expr_ty],TY_INT
    jmp .lp
.done:
    ret

; Bitwise XOR: band ( '^' band )*
tc_parse_bxor:
    call tc_parse_band
.lp:
    cmp dword [tc_tok],'^'
    jne .done
    call tc_rvalue
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    call tc_next
    call tc_parse_band
    call tc_rvalue
    mov edi,OP_XOR
    xor esi,esi
    call tc_emit
    mov dword [tc_expr_ty],TY_INT
    jmp .lp
.done:
    ret

; Bitwise OR: bxor ( '|' bxor )*
tc_parse_bor:
    call tc_parse_bxor
.lp:
    cmp dword [tc_tok],'|'
    jne .done
    call tc_rvalue
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    call tc_next
    call tc_parse_bxor
    call tc_rvalue
    mov edi,OP_OR
    xor esi,esi
    call tc_emit
    mov dword [tc_expr_ty],TY_INT
    jmp .lp
.done:
    ret

; Logical AND (short-circuit!): bor ( '&&' bor )*
tc_parse_land:
    push rbx
    call tc_parse_bor
    cmp dword [tc_tok],TK_LAND
    jne .done
    mov ebx,-1                          ; false_patch_head
.lp:
    call tc_rvalue
    mov edi,OP_JZ
    mov esi,ebx
    call tc_emit
    mov ebx,eax
    call tc_next
    call tc_parse_bor
    cmp dword [tc_tok],TK_LAND
    je .lp
    call tc_rvalue
    mov edi,OP_JZ
    mov esi,ebx
    call tc_emit
    mov ebx,eax
    mov edi,OP_IMM
    mov esi,1
    call tc_emit
    mov edi,OP_JMP
    xor esi,esi
    call tc_emit
    push rax                            ; end_jmp_pc
    mov esi,[tc_code_len]
    mov edi,ebx
    call tc_patch_list
    mov edi,OP_IMM
    xor esi,esi
    call tc_emit
    pop rdi
    mov esi,[tc_code_len]
    call tc_patch
    mov dword [tc_expr_ty],TY_INT
.done:
    pop rbx
    ret

; Logical OR (short-circuit!): land ( '||' land )*
tc_parse_lor:
    push rbx
    call tc_parse_land
    cmp dword [tc_tok],TK_LOR
    jne .done
    mov ebx,-1                          ; true_patch_head
.lp:
    call tc_rvalue
    mov edi,OP_JNZ
    mov esi,ebx
    call tc_emit
    mov ebx,eax
    call tc_next
    call tc_parse_land
    cmp dword [tc_tok],TK_LOR
    je .lp
    call tc_rvalue
    mov edi,OP_JNZ
    mov esi,ebx
    call tc_emit
    mov ebx,eax
    mov edi,OP_IMM
    xor esi,esi
    call tc_emit
    mov edi,OP_JMP
    xor esi,esi
    call tc_emit
    push rax                            ; end_jmp_pc
    mov esi,[tc_code_len]
    mov edi,ebx
    call tc_patch_list
    mov edi,OP_IMM
    mov esi,1
    call tc_emit
    pop rdi
    mov esi,[tc_code_len]
    call tc_patch
    mov dword [tc_expr_ty],TY_INT
.done:
    pop rbx
    ret

; Ternary: lor ( '?' expr ':' ternary )?
tc_parse_ternary:
    push rbx
    push r12
    call tc_parse_lor
    cmp dword [tc_tok],'?'
    jne .done
    call tc_rvalue
    mov edi,OP_JZ
    xor esi,esi
    call tc_emit
    mov ebx,eax                         ; jz_pc
    call tc_next
    call tc_enter_depth
    call tc_parse_expr
    call tc_rvalue
    mov edi,OP_JMP
    xor esi,esi
    call tc_emit
    mov r12d,eax                        ; jmp_end_pc
    mov edi,':'
    lea rsi,[k_tc_err_colon]
    call tc_expect
    mov edi,ebx
    mov esi,[tc_code_len]
    call tc_patch
    call tc_parse_ternary
    call tc_leave_depth
    call tc_rvalue
    mov edi,r12d
    mov esi,[tc_code_len]
    call tc_patch
.done:
    pop r12
    pop rbx
    ret

; Assignment: ternary ( ('='|'+='|'-='|'*='|'/='|'%='|'&='|'|='|'^='|'<<='|'>>=') assign )?
tc_parse_assign:
    push rbx
    push r12
    call tc_parse_ternary
    mov ebx,[tc_tok]
    cmp ebx,'='
    je .simple_eq
    cmp ebx,TK_ADDEQ
    jb .done
    cmp ebx,TK_SHREQ
    ja .done

    ; Compound assignment (+=, -=, *=, /=, %=, &=, |=, ^=, <<=, >>=)
    cmp dword [tc_is_lval],0
    jne .cmp_ok
    lea rdi,[k_tc_err_lval]
    jmp tc_error
.cmp_ok:
    mov r12d,[tc_expr_ty]
    test r12d,TY_IS_ARRAY
    jz .cmp_na
    lea rdi,[k_tc_err_lval]
    jmp tc_error
.cmp_na:
    ; Stack: [addr, old_val]
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    mov edi,r12d
    call tc_emit_load
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    call tc_next
    call tc_enter_depth
    call tc_parse_assign
    call tc_leave_depth
    call tc_rvalue
    ; Scale RHS if lhs is pointer and op is += or -=
    test r12d,TY_PTR_MASK
    jz .cmp_alu
    cmp ebx,TK_ADDEQ
    je .cmp_pscale
    cmp ebx,TK_SUBEQ
    jne .cmp_alu
.cmp_pscale:
    mov edi,r12d
    call tc_ptr_stride
    cmp eax,1
    jbe .cmp_alu
    push rax
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    mov edi,OP_IMM
    pop rsi
    call tc_emit
    mov edi,OP_MUL
    xor esi,esi
    call tc_emit
.cmp_alu:
    ; Map TK_ADDEQ..TK_SHREQ -> OP_*
    mov edi,OP_ADD
    cmp ebx,TK_ADDEQ
    je .ca_em
    mov edi,OP_SUB
    cmp ebx,TK_SUBEQ
    je .ca_em
    mov edi,OP_MUL
    cmp ebx,TK_MULEQ
    je .ca_em
    mov edi,OP_DIV
    cmp ebx,TK_DIVEQ
    je .ca_em
    mov edi,OP_MOD
    cmp ebx,TK_MODEQ
    je .ca_em
    mov edi,OP_AND
    cmp ebx,TK_ANDEQ
    je .ca_em
    mov edi,OP_OR
    cmp ebx,TK_OREQ
    je .ca_em
    mov edi,OP_XOR
    cmp ebx,TK_XOREQ
    je .ca_em
    mov edi,OP_SHL
    cmp ebx,TK_SHLEQ
    je .ca_em
    mov edi,OP_SHR
.ca_em:
    xor esi,esi
    call tc_emit
    mov edi,r12d
    call tc_emit_store
    mov [tc_expr_ty],r12d
    mov dword [tc_is_lval],0
    jmp .done

.simple_eq:
    cmp dword [tc_is_lval],0
    jne .eq_ok
    lea rdi,[k_tc_err_lval]
    jmp tc_error
.eq_ok:
    mov r12d,[tc_expr_ty]
    test r12d,TY_IS_ARRAY
    jz .eq_na
    lea rdi,[k_tc_err_lval]
    jmp tc_error
.eq_na:
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    call tc_next
    call tc_enter_depth
    call tc_parse_assign
    call tc_leave_depth
    call tc_rvalue
    mov edi,r12d
    call tc_emit_store
    mov [tc_expr_ty],r12d
    mov dword [tc_is_lval],0
.done:
    pop r12
    pop rbx
    ret

; Comma expression: assign ( ',' assign )*
tc_parse_expr:
    call tc_parse_assign
.lp:
    cmp dword [tc_tok],','
    jne .done
    call tc_rvalue
    call tc_next
    call tc_parse_assign
    jmp .lp
.done:
    ret

; ============================================================================
; Section 6: Statements & Local Declarations
; ============================================================================

; Push loop/switch context: tc_loop_push(edi=is_sw, esi=cont_pc, edx=sw_off)
tc_loop_push:
    mov eax,[tc_loop_sp]
    cmp eax,TC_MAX_LOOPS
    jb .ok
    lea rdi,[k_tc_err_depth]
    jmp tc_error
.ok:
    imul rcx,rax,LOOP_SZ
    lea r8,[tc_loops]
    add r8,rcx
    mov [r8+LOOP_IS_SW],edi
    mov dword [r8+LOOP_BRK_HEAD],-1
    mov dword [r8+LOOP_CONT_HEAD],-1
    mov [r8+LOOP_CONT_PC],esi
    mov [r8+LOOP_SW_OFF],edx
    inc dword [tc_loop_sp]
    ret

; Pop loop/switch context -> patches break_head to current tc_code_len
tc_loop_pop:
    dec dword [tc_loop_sp]
    mov eax,[tc_loop_sp]
    imul rcx,rax,LOOP_SZ
    lea r8,[tc_loops]
    add r8,rcx
    mov edi,[r8+LOOP_BRK_HEAD]
    mov esi,[tc_code_len]
    jmp tc_patch_list

; tc_peek_init_count(edi=dim2) -> eax = inferred dim1 for unsized local array []
; Scans raw characters starting at [tc_src_cur] right after '=' without mutating
; any lexer or data_buf state! Handles "...", {...}, nested {{...}}, comments, parens.
tc_peek_init_count:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edi                        ; dim2 (0 for 1D)
    mov rsi,[tc_src_cur]
    mov r15,[tc_src_end]
.skip_ws:
    cmp rsi,r15
    jae .fail
    mov al,[rsi]
    cmp al,' '
    jbe .ws_inc
    cmp al,'/'
    jne .chk_kind
    lea rax,[rsi+1]
    cmp rax,r15
    jae .chk_kind
    cmp byte [rsi+1],'/'
    je .sl_cmt
    cmp byte [rsi+1],'*'
    je .bk_cmt
    jmp .chk_kind
.ws_inc:
    inc rsi
    jmp .skip_ws
.sl_cmt:
    add rsi,2
.sl_lp:
    cmp rsi,r15
    jae .fail
    mov al,[rsi]
    inc rsi
    cmp al,10
    jne .sl_lp
    jmp .skip_ws
.bk_cmt:
    add rsi,2
.bk_lp:
    lea rax,[rsi+1]
    cmp rax,r15
    jae .fail
    cmp byte [rsi],'*'
    jne .bk_n
    cmp byte [rsi+1],'/'
    je .bk_end
.bk_n:
    inc rsi
    jmp .bk_lp
.bk_end:
    add rsi,2
    jmp .skip_ws

.chk_kind:
    cmp al,'"'
    je .do_str
    cmp al,'{'
    je .do_brace
    jmp .fail

.do_str:
    inc rsi                             ; skip opening '"'
    xor ecx,ecx                         ; decoded char count
.str_lp:
    cmp rsi,r15
    jae .fail
    mov al,[rsi]
    inc rsi
    cmp al,'"'
    je .str_end
    cmp al,'\'
    jne .str_c
    cmp rsi,r15
    jae .fail
    mov dl,[rsi]
    inc rsi
    cmp dl,'x'
    jne .str_c
    ; skip up to 2 hex digits
    cmp rsi,r15
    jae .str_c
    inc rsi
    cmp rsi,r15
    jae .str_c
    inc rsi
.str_c:
    inc ecx
    jmp .str_lp
.str_end:
    lea eax,[ecx+1]                     ; include NUL byte
    jmp .ret

.do_brace:
    inc rsi                             ; skip outer '{'
    mov ebx,1                           ; brace depth
    xor ecx,ecx                         ; outer item count
    xor r13d,r13d                       ; paren depth
    xor r14d,r14d                       ; bit0=seen_nonws, bit1=seen_subbrace
.br_lp:
    cmp rsi,r15
    jae .fail
    mov al,[rsi]
    inc rsi
    cmp al,' '
    jbe .br_lp
    ; Skip comments inside {...}
    cmp al,'/'
    jne .br_not_cmt
    cmp rsi,r15
    jae .br_not_cmt
    cmp byte [rsi],'/'
    je .br_sl
    cmp byte [rsi],'*'
    je .br_bk
    jmp .br_not_cmt
.br_sl:
    inc rsi
.br_sl_lp:
    cmp rsi,r15
    jae .fail
    mov al,[rsi]
    inc rsi
    cmp al,10
    jne .br_sl_lp
    jmp .br_lp
.br_bk:
    inc rsi
.br_bk_lp:
    lea rax,[rsi+1]
    cmp rax,r15
    jae .fail
    cmp byte [rsi],'*'
    jne .br_bkn
    cmp byte [rsi+1],'/'
    je .br_bke
.br_bkn:
    inc rsi
    jmp .br_bk_lp
.br_bke:
    add rsi,2
    jmp .br_lp

.br_not_cmt:
    ; Skip string / char literals
    cmp al,'"'
    je .br_q
    cmp al,39
    je .br_q
    cmp al,'('
    jne .br_rp
    inc r13d
    or r14d,1
    jmp .br_lp
.br_rp:
    cmp al,')'
    jne .br_lb
    test r13d,r13d
    jz .br_lp
    dec r13d
    jmp .br_lp
.br_lb:
    cmp al,'{'
    jne .br_rb
    inc ebx
    or r14d,3                           ; seen_nonws | seen_subbrace
    jmp .br_lp
.br_rb:
    cmp al,'}'
    jne .br_cm
    dec ebx
    jnz .br_lp
    ; Outer '}' reached
    test r14d,1
    jz .br_fin
    call .br_count
.br_fin:
    mov eax,ecx
    test r12d,r12d
    jz .ret
    ; Count scalar slots, including the omitted slots in braced rows.
    add eax,r12d
    dec eax
    xor edx,edx
    div r12d
    jmp .ret
.br_cm:
    cmp al,','
    jne .br_other
    cmp ebx,1
    jne .br_lp
    test r13d,r13d
    jnz .br_lp
    call .br_count
    xor r14d,r14d                       ; next outer item
    jmp .br_lp
.br_other:
    or r14d,1
    jmp .br_lp

.br_q:
    mov dl,al                           ; quote char ('"' or '\'')
    or r14d,1
.br_qlp:
    cmp rsi,r15
    jae .fail
    mov al,[rsi]
    inc rsi
    cmp al,'\'
    jne .br_qc
    cmp rsi,r15
    jae .fail
    inc rsi
    jmp .br_qlp
.br_qc:
    cmp al,dl
    jne .br_qlp
    jmp .br_lp

.br_count:
    test r14d,1
    jz .br_count_ret
    test r14d,2
    jz .br_count_one
    test r12d,r12d
    jz .br_count_one
    mov eax,ecx
    xor edx,edx
    div r12d
    test edx,edx
    jnz .br_count_one                  ; braces around a scalar within a row
    add ecx,r12d
    ret
.br_count_one:
    inc ecx
.br_count_ret:
    ret

.fail:
    xor eax,eax
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Emit memset(local_offset, 0, byte_count) using the existing bounded VM call.
; edi = local offset, esi = byte count. Preserves callee-saved registers.
tc_emit_local_zero:
    push rbx
    mov ebx,esi
    mov esi,edi
    mov edi,OP_LEA_L
    call tc_emit
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    mov edi,OP_IMM
    call tc_emit
    mov edi,OP_PUSH
    call tc_emit
    mov edi,OP_IMM
    mov esi,ebx
    call tc_emit
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    mov edi,OP_SYS
    mov esi,(3 << 8) | SYS_MEMSET
    call tc_emit
    pop rbx
    ret

; edi = next scalar index, esi = second dimension (0 for a 1D array).
; A brace at a row boundary encloses a row, otherwise it encloses one scalar.
tc_init_brace_end:
    lea eax,[rdi+1]
    test esi,esi
    jz .done
    mov eax,edi
    xor edx,edx
    div esi
    lea eax,[rdi+1]
    test edx,edx
    jnz .done
    lea eax,[rdi+rsi]
.done:
    ret

; tc_parse_local_decl(edi=expect_semi)
tc_parse_local_decl:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,48
    ; [rsp+0]  = expect_semi
    ; [rsp+4]  = base_ty
    ; [rsp+8]  = var_ty
    ; [rsp+12] = var_off
    ; [rsp+16] = dim1
    ; [rsp+20] = dim2
    ; [rsp+24] = elem_sz
    ; [rsp+28] = is_arr
    ; [rsp+32] = end index of the current inner brace
    mov [rsp+0],edi
    call tc_parse_base_type
    mov [rsp+4],eax

.decl_lp:
    mov edi,[rsp+4]
    call tc_parse_ptr_stars
    mov [rsp+8],eax                     ; var_ty
    cmp dword [tc_tok],TK_ID
    je .got_id
    lea rdi,[k_tc_err_ident]
    jmp tc_error
.got_id:
    lea rdi,[tc_saved_id]
    lea rsi,[tc_ident]
    call tc_strcpy31
    call tc_next

    mov dword [rsp+16],1                ; dim1
    mov dword [rsp+20],0                ; dim2
    mov dword [rsp+28],0                ; is_arr
    mov edi,[rsp+8]
    call tc_type_size
    mov [rsp+24],eax                    ; elem_sz

    cmp dword [tc_tok],'['
    jne .alloc_loc
    mov dword [rsp+28],1
    call tc_next
    cmp dword [tc_tok],']'
    jne .d1_expr
    mov dword [rsp+16],0                ; unsized local array []
    jmp .d1_cl
.d1_expr:
    call tc_const_expr
    cmp rax,1
    jl .bad_dim
    cmp rax,4096
    jbe .d1_ok
.bad_dim:
    lea rdi,[k_tc_err_arrdim]
    jmp tc_error
.d1_ok:
    mov [rsp+16],eax
.d1_cl:
    mov edi,']'
    lea rsi,[k_tc_err_rbrack]
    call tc_expect
    cmp dword [tc_tok],'['
    jne .chk_unsized
    call tc_next
    call tc_const_expr
    cmp rax,1
    jl .bad_dim
    cmp rax,4096
    ja .bad_dim
.d2_ok:
    mov [rsp+20],eax
    mov edi,']'
    lea rsi,[k_tc_err_rbrack]
    call tc_expect
.chk_unsized:
    cmp dword [rsp+16],0
    jne .arr_ty
    cmp dword [tc_tok],'='
    je .peek_u
    lea rdi,[k_tc_err_arrdim]
    jmp tc_error
.peek_u:
    mov edi,[rsp+20]
    call tc_peek_init_count
    cmp eax,1
    jge .u_ok
    lea rdi,[k_tc_err_arrdim]
    jmp tc_error
.u_ok:
    mov [rsp+16],eax
.arr_ty:
    or dword [rsp+8],TY_IS_ARRAY
    add dword [rsp+8],(1 << TY_PTR_SHIFT)

.alloc_loc:
    ; Compute total byte size
    mov eax,[rsp+16]
    mov ecx,[rsp+20]
    test ecx,ecx
    jz .no_d2
    imul eax,ecx
.no_d2:
    imul eax,[rsp+24]
    mov r12d,eax                        ; exact byte size
    add eax,3
    and eax,-4                          ; 4-byte aligned frame slot
    cmp eax,4096
    jbe .sz_ok
    lea rdi,[k_tc_err_datafull]
    jmp tc_error
.sz_ok:
    sub [tc_cur_loc_off],eax
    mov ebx,[tc_cur_loc_off]
    cmp ebx,[tc_max_loc_off]
    jge .max_ok
    mov [tc_max_loc_off],ebx
.max_ok:
    mov [rsp+12],ebx                    ; var_off

    ; Add to tc_locs
    mov eax,[tc_loc_cnt]
    cmp eax,TC_MAX_LOCS
    jb .add_loc
    lea rdi,[k_tc_err_toomanyvar]
    jmp tc_error
.add_loc:
    imul rcx,rax,SYM_SZ
    lea r13,[tc_locs]
    add r13,rcx
    mov rdi,r13
    lea rsi,[tc_saved_id]
    call tc_strcpy31
    mov [r13+SYM_OFF],ebx
    mov eax,[rsp+8]
    mov [r13+SYM_TY],eax
    mov [r13+SYM_SIZE],r12d
    mov eax,[rsp+20]
    mov [r13+SYM_DIM2],eax
    inc dword [tc_loc_cnt]

    ; Optional initializer '='
    cmp dword [tc_tok],'='
    jne .next_decl
    call tc_next
    cmp dword [rsp+28],0
    jne .arr_init
    ; Scalar / pointer local initializer
    mov edi,OP_LEA_L
    mov esi,[rsp+12]
    call tc_emit
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    call tc_parse_assign
    call tc_rvalue
    mov edi,[rsp+8]
    call tc_emit_store
    jmp .next_decl

.arr_init:
    cmp dword [tc_tok],TK_STR
    je .arr_str_init
    cmp dword [tc_tok],'{'
    jne .bad_init
    call tc_next
    xor r14d,r14d                       ; elem index
    xor ebx,ebx                         ; sub-brace depth (0 or 1 for 2D rows)
    mov r15d,[rsp+16]
    mov eax,[rsp+20]
    test eax,eax
    jz .ai_lp
    imul r15d,eax
.ai_lp:
    cmp dword [tc_tok],'}'
    je .ai_close
    cmp dword [tc_tok],'{'
    jne .ai_elem
    test ebx,ebx
    jnz .bad_init
    mov ebx,1
    mov edi,r14d
    mov esi,[rsp+20]
    call tc_init_brace_end
    mov [rsp+32],eax
    call tc_next
    jmp .ai_lp
.ai_elem:
    test ebx,ebx
    jz .ai_capacity
    cmp r14d,[rsp+32]
    jae .bad_init
.ai_capacity:
    cmp r14d,r15d
    jae .ai_skip
    mov eax,r14d
    imul eax,[rsp+24]
    add eax,[rsp+12]
    mov edi,OP_LEA_L
    mov esi,eax
    call tc_emit
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    call tc_parse_assign
    call tc_rvalue
    mov edi,OP_SI
    cmp dword [rsp+24],1
    jne .ai_st
    mov edi,OP_SC
.ai_st:
    xor esi,esi
    call tc_emit
    jmp .ai_nxt
.ai_skip:
    call tc_parse_assign
    call tc_rvalue
.ai_nxt:
    inc r14d
    cmp dword [tc_tok],','
    jne .ai_chk_sub
    call tc_next
    jmp .ai_lp
.ai_chk_sub:
    test ebx,ebx
    jz .ai_end
.ai_close:
    test ebx,ebx
    jz .ai_end
    mov edi,'}'
    lea rsi,[k_tc_err_rbrace]
    call tc_expect
    mov eax,[rsp+32]
    cmp eax,r15d
    cmova eax,r15d                     ; keep writes within the declared array
    sub eax,r14d
    jle .ai_row_done
    imul eax,[rsp+24]
    mov esi,eax
    mov edi,r14d
    imul edi,[rsp+24]
    add edi,[rsp+12]
    call tc_emit_local_zero
.ai_row_done:
    mov r14d,[rsp+32]
    xor ebx,ebx
    cmp dword [tc_tok],','
    jne .ai_lp
    call tc_next
    jmp .ai_lp
.ai_end:
    mov edi,'}'
    lea rsi,[k_tc_err_rbrace]
    call tc_expect
    mov ebx,r14d
    imul ebx,[rsp+24]                  ; bytes explicitly initialized
    jmp .zero_tail

.arr_str_init:
    mov r14,[tc_ival]                   ; string offset in data_buf
    mov r15,[tc_data_buf]
    add r15,r14                         ; ptr to string bytes
    xor ebx,ebx                         ; byte index
.as_lp:
    cmp ebx,r12d
    jae .as_done
    movzx eax,byte [r15+rbx]
    push rax
    mov edi,OP_LEA_L
    mov esi,[rsp+12+8]
    add esi,ebx
    call tc_emit
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    pop rsi
    mov edi,OP_IMM
    call tc_emit
    mov edi,OP_SC
    xor esi,esi
    call tc_emit
    inc ebx
    cmp byte [r15+rbx-1],0
    je .as_done
    jmp .as_lp
.as_done:
    call tc_next

.zero_tail:
    ; Initialize omitted bytes on each execution of the declaration. Reuse
    ; the bounded VM memset so large arrays need only seven bytecode ops.
    cmp ebx,r12d
    jae .next_decl
    mov edi,[rsp+12]
    add edi,ebx
    mov esi,r12d
    sub esi,ebx
    call tc_emit_local_zero
    jmp .next_decl

.bad_init:
    lea rdi,[k_tc_err_expr]
    jmp tc_error

.next_decl:
    cmp dword [tc_tok],','
    jne .end_decl
    call tc_next
    jmp .decl_lp

.end_decl:
    cmp dword [rsp+0],0
    je .done
    mov edi,';'
    lea rsi,[k_tc_err_semi]
    call tc_expect
.done:
    add rsp,48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; tc_parse_block() -> parses '{' stmt* '}' with block-scoped locals
tc_parse_block:
    push rbx
    push r12
    mov edi,'{'
    lea rsi,[k_tc_err_lbrace]
    call tc_expect
    mov ebx,[tc_loc_cnt]
    mov r12d,[tc_cur_loc_off]
.lp:
    cmp dword [tc_tok],'}'
    je .end
    cmp dword [tc_tok],TK_EOF
    je .eof_err
    call tc_parse_stmt
    jmp .lp
.eof_err:
    lea rdi,[k_tc_err_rbrace]
    jmp tc_error
.end:
    mov [tc_loc_cnt],ebx
    mov [tc_cur_loc_off],r12d
    call tc_next                        ; consume '}'
    pop r12
    pop rbx
    ret

; tc_parse_stmt() -> parses any Standard C statement
tc_parse_stmt:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    call tc_enter_depth
    mov eax,[tc_tok]

    cmp eax,'{'
    je .st_block
    cmp eax,';'
    je .st_empty
    cmp eax,TK_IF
    je .st_if
    cmp eax,TK_WHILE
    je .st_while
    cmp eax,TK_DO
    je .st_do
    cmp eax,TK_FOR
    je .st_for
    cmp eax,TK_SWITCH
    je .st_switch
    cmp eax,TK_CASE
    je .st_case
    cmp eax,TK_DEFAULT
    je .st_default
    cmp eax,TK_BREAK
    je .st_break
    cmp eax,TK_CONTINUE
    je .st_continue
    cmp eax,TK_RETURN
    je .st_return

    mov edi,eax
    call tc_is_type_tok
    test eax,eax
    jnz .st_decl

    ; Expression statement
    call tc_parse_expr
    call tc_rvalue
    mov edi,';'
    lea rsi,[k_tc_err_semi]
    call tc_expect
    jmp .done

.st_empty:
    call tc_next
    jmp .done

.st_block:
    call tc_parse_block
    jmp .done

.st_decl:
    mov edi,1
    call tc_parse_local_decl
    jmp .done

.st_if:
    call tc_next
    mov edi,'('
    lea rsi,[k_tc_err_lparen]
    call tc_expect
    call tc_parse_expr
    call tc_rvalue
    mov edi,')'
    lea rsi,[k_tc_err_rparen]
    call tc_expect
    mov edi,OP_JZ
    xor esi,esi
    call tc_emit
    mov ebx,eax                         ; jz_pc
    call tc_parse_stmt
    cmp dword [tc_tok],TK_ELSE
    jne .if_no_else
    mov edi,OP_JMP
    xor esi,esi
    call tc_emit
    mov r12d,eax                        ; jmp_end_pc
    mov edi,ebx
    mov esi,[tc_code_len]
    call tc_patch
    call tc_next
    call tc_parse_stmt
    mov edi,r12d
    mov esi,[tc_code_len]
    call tc_patch
    jmp .done
.if_no_else:
    mov edi,ebx
    mov esi,[tc_code_len]
    call tc_patch
    jmp .done

.st_while:
    call tc_next
    mov r12d,[tc_code_len]              ; cond_pc (continue target!)
    xor edi,edi                         ; is_sw = 0
    mov esi,r12d                        ; cont_pc
    xor edx,edx
    call tc_loop_push
    mov edi,'('
    lea rsi,[k_tc_err_lparen]
    call tc_expect
    call tc_parse_expr
    call tc_rvalue
    mov edi,')'
    lea rsi,[k_tc_err_rparen]
    call tc_expect
    ; Emit JZ chained to loop's break list
    mov eax,[tc_loop_sp]
    dec eax
    imul rcx,rax,LOOP_SZ
    lea r13,[tc_loops]
    add r13,rcx
    mov edi,OP_JZ
    mov esi,[r13+LOOP_BRK_HEAD]
    call tc_emit
    mov [r13+LOOP_BRK_HEAD],eax
    call tc_parse_stmt
    mov edi,OP_JMP
    mov esi,r12d
    call tc_emit
    call tc_loop_pop
    jmp .done

.st_do:
    call tc_next
    mov r12d,[tc_code_len]              ; body_pc
    xor edi,edi                         ; is_sw = 0
    mov esi,-1                          ; cont_pc patched later
    xor edx,edx
    call tc_loop_push
    call tc_parse_stmt
    ; Patch any 'continue;' to condition pc
    mov eax,[tc_loop_sp]
    dec eax
    imul rcx,rax,LOOP_SZ
    lea r13,[tc_loops]
    add r13,rcx
    mov edi,[r13+LOOP_CONT_HEAD]
    mov esi,[tc_code_len]
    call tc_patch_list
    mov edi,TK_WHILE
    lea rsi,[k_tc_err_while]
    call tc_expect
    mov edi,'('
    lea rsi,[k_tc_err_lparen]
    call tc_expect
    call tc_parse_expr
    call tc_rvalue
    mov edi,')'
    lea rsi,[k_tc_err_rparen]
    call tc_expect
    mov edi,';'
    lea rsi,[k_tc_err_semi]
    call tc_expect
    mov edi,OP_JNZ
    mov esi,r12d
    call tc_emit
    call tc_loop_pop
    jmp .done

.st_for:
    ; Save block scope for C99 for(int i=0;...)
    mov r14d,[tc_loc_cnt]
    mov r15d,[tc_cur_loc_off]
    call tc_next
    mov edi,'('
    lea rsi,[k_tc_err_lparen]
    call tc_expect
    ; 1. Init clause (optional decl or expr)
    cmp dword [tc_tok],';'
    je .for_no_init
    mov edi,[tc_tok]
    call tc_is_type_tok
    test eax,eax
    jz .for_init_expr
    xor edi,edi                         ; expect_semi = 0
    call tc_parse_local_decl
    jmp .for_init_semi
.for_init_expr:
    call tc_parse_expr
    call tc_rvalue
.for_init_semi:
    mov edi,';'
    lea rsi,[k_tc_err_semi]
    call tc_expect
    jmp .for_cond
.for_no_init:
    call tc_next

.for_cond:
    mov r12d,[tc_code_len]              ; cond_pc
    xor edi,edi                         ; is_sw = 0
    mov esi,-1                          ; cont_pc set to step_pc below
    xor edx,edx
    call tc_loop_push
    mov eax,[tc_loop_sp]
    dec eax
    imul rcx,rax,LOOP_SZ
    lea r13,[tc_loops]
    add r13,rcx

    cmp dword [tc_tok],';'
    je .for_cond_done
    call tc_parse_expr
    call tc_rvalue
    mov edi,OP_JZ
    mov esi,[r13+LOOP_BRK_HEAD]
    call tc_emit
    mov [r13+LOOP_BRK_HEAD],eax
.for_cond_done:
    mov edi,';'
    lea rsi,[k_tc_err_semi]
    call tc_expect
    ; Jump over step clause to body
    mov edi,OP_JMP
    xor esi,esi
    call tc_emit
    mov ebx,eax                         ; jmp_body_pc

    ; 3. Step clause (continue jumps here!)
    mov ebp,[tc_code_len]               ; step_pc
    mov [r13+LOOP_CONT_PC],ebp
    cmp dword [tc_tok],')'
    je .for_step_done
    call tc_parse_expr
    call tc_rvalue
.for_step_done:
    mov edi,')'
    lea rsi,[k_tc_err_rparen]
    call tc_expect
    mov edi,OP_JMP
    mov esi,r12d                        ; back to cond_pc
    call tc_emit

    ; 4. Body clause
    mov edi,ebx
    mov esi,[tc_code_len]
    call tc_patch
    call tc_parse_stmt
    mov edi,OP_JMP
    mov esi,ebp                         ; jump to step_pc
    call tc_emit
    call tc_loop_pop
    mov [tc_loc_cnt],r14d
    mov [tc_cur_loc_off],r15d
    jmp .done

.st_switch:
    call tc_next
    mov edi,'('
    lea rsi,[k_tc_err_lparen]
    call tc_expect
    ; Allocate 4-byte hidden local temp for switch value
    sub dword [tc_cur_loc_off],4
    mov r12d,[tc_cur_loc_off]
    cmp r12d,[tc_max_loc_off]
    jge .sw_mo
    mov [tc_max_loc_off],r12d
.sw_mo:
    mov edi,OP_LEA_L
    mov esi,r12d
    call tc_emit
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    call tc_parse_expr
    call tc_rvalue
    mov edi,OP_SI
    xor esi,esi
    call tc_emit
    mov edi,')'
    lea rsi,[k_tc_err_rparen]
    call tc_expect

    ; Jump forward to dispatch block emitted after switch body
    mov edi,OP_JMP
    xor esi,esi
    call tc_emit
    mov ebx,eax                         ; jmp_disp_pc

    ; Save enclosing switch default_pc & active depth on CPU stack
    push qword [tc_sw_def_pc]
    mov r14d,[tc_loop_sp]               ; my switch depth = loop_sp (before push)
    mov dword [tc_sw_def_pc],-1
    mov edi,1                           ; is_sw = 1
    mov esi,-1
    mov edx,r12d                        ; sw_off
    call tc_loop_push

    ; Parse switch body (usually '{ ... }')
    call tc_parse_stmt

    ; Fall-through at end of switch jumps past dispatch to end
    mov eax,[tc_loop_sp]
    dec eax
    imul rcx,rax,LOOP_SZ
    lea r13,[tc_loops]
    add r13,rcx
    mov edi,OP_JMP
    mov esi,[r13+LOOP_BRK_HEAD]
    call tc_emit
    mov [r13+LOOP_BRK_HEAD],eax

    ; Patch jmp_disp_pc -> dispatch code right here!
    mov edi,ebx
    mov esi,[tc_code_len]
    call tc_patch

    ; Emit comparisons for all cases matching depth == r14d, compacting tc_cases
    xor r15d,r15d                       ; read idx
    xor ebp,ebp                         ; write idx (keep outer switch cases)
.sw_emit:
    cmp r15d,[tc_sw_case_cnt]
    jae .sw_emit_done
    mov rax,r15
    shl rax,4
    lea rcx,[tc_cases]
    add rcx,rax
    cmp [rcx+12],r14d
    jne .sw_keep
    ; Emit: LEA_L sw_off; LI; PUSH; IMM val; EQ; JNZ case_pc
    push qword [rcx+0]                  ; val
    push qword [rcx+8]                  ; case_pc (low 32)
    mov edi,OP_LEA_L
    mov esi,r12d
    call tc_emit
    mov edi,OP_LI
    xor esi,esi
    call tc_emit
    mov edi,OP_PUSH
    xor esi,esi
    call tc_emit
    mov edi,OP_IMM
    mov esi,[rsp+8]
    call tc_emit
    mov edi,OP_EQ
    xor esi,esi
    call tc_emit
    mov edi,OP_JNZ
    mov esi,[rsp+0]
    call tc_emit
    add rsp,16
    inc r15d
    jmp .sw_emit
.sw_keep:
    cmp ebp,r15d
    je .sw_k2
    mov rax,rbp
    shl rax,4
    lea rdx,[tc_cases]
    add rdx,rax
    mov r8,[rcx+0]
    mov [rdx+0],r8
    mov r8,[rcx+8]
    mov [rdx+8],r8
.sw_k2:
    inc ebp
    inc r15d
    jmp .sw_emit
.sw_emit_done:
    mov [tc_sw_case_cnt],ebp
    mov esi,[tc_sw_def_pc]
    cmp esi,0
    jl .sw_no_def
    mov edi,OP_JMP
    call tc_emit
.sw_no_def:
    call tc_loop_pop
    pop qword [tc_sw_def_pc]
    jmp .done

.st_case:
    ; Verify inside a switch
    mov eax,[tc_loop_sp]
    dec eax
    js .bad_case
    imul rcx,rax,LOOP_SZ
    lea r8,[tc_loops]
    cmp dword [r8+rcx+LOOP_IS_SW],1
    jne .bad_case
    mov r14d,eax                        ; sw_depth = loop_sp - 1
    call tc_next
    call tc_const_expr
    mov rbx,rax                         ; case_val
    mov edi,':'
    lea rsi,[k_tc_err_colon]
    call tc_expect
    mov eax,[tc_sw_case_cnt]
    cmp eax,TC_MAX_CASES
    jae .bad_case
    shl rax,4
    lea rcx,[tc_cases]
    mov [rcx+rax+0],rbx
    mov edx,[tc_code_len]
    mov [rcx+rax+8],edx
    mov [rcx+rax+12],r14d
    inc dword [tc_sw_case_cnt]
    jmp .done
.bad_case:
    lea rdi,[k_tc_err_case]
    jmp tc_error

.st_default:
    mov eax,[tc_loop_sp]
    dec eax
    js .bad_case
    imul rcx,rax,LOOP_SZ
    lea r8,[tc_loops]
    cmp dword [r8+rcx+LOOP_IS_SW],1
    jne .bad_case
    call tc_next
    mov edi,':'
    lea rsi,[k_tc_err_colon]
    call tc_expect
    mov eax,[tc_code_len]
    mov [tc_sw_def_pc],eax
    jmp .done

.st_break:
    mov eax,[tc_loop_sp]
    dec eax
    jns .brk_ok
    lea rdi,[k_tc_err_brk]
    jmp tc_error
.brk_ok:
    imul rcx,rax,LOOP_SZ
    lea r13,[tc_loops]
    add r13,rcx
    mov edi,OP_JMP
    mov esi,[r13+LOOP_BRK_HEAD]
    call tc_emit
    mov [r13+LOOP_BRK_HEAD],eax
    call tc_next
    mov edi,';'
    lea rsi,[k_tc_err_semi]
    call tc_expect
    jmp .done

.st_continue:
    mov eax,[tc_loop_sp]
.cont_find:
    dec eax
    js .cont_err
    imul rcx,rax,LOOP_SZ
    lea r13,[tc_loops]
    add r13,rcx
    cmp dword [r13+LOOP_IS_SW],0
    jne .cont_find
    mov esi,[r13+LOOP_CONT_PC]
    cmp esi,0
    jge .cont_direct
    mov edi,OP_JMP
    mov esi,[r13+LOOP_CONT_HEAD]
    call tc_emit
    mov [r13+LOOP_CONT_HEAD],eax
    jmp .cont_semi
.cont_direct:
    mov edi,OP_JMP
    call tc_emit
.cont_semi:
    call tc_next
    mov edi,';'
    lea rsi,[k_tc_err_semi]
    call tc_expect
    jmp .done
.cont_err:
    lea rdi,[k_tc_err_cont]
    jmp tc_error

.st_return:
    call tc_next
    cmp dword [tc_tok],';'
    je .ret_void
    call tc_parse_expr
    call tc_rvalue
    jmp .ret_em
.ret_void:
    mov edi,OP_IMM
    xor esi,esi
    call tc_emit
.ret_em:
    mov edi,OP_RET
    xor esi,esi
    call tc_emit
    mov edi,';'
    lea rsi,[k_tc_err_semi]
    call tc_expect

.done:
    call tc_leave_depth
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Section 7: Top-Level Declarations (Globals & Functions) + tiny_c_compile
; ============================================================================

tc_parse_top:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    ; Reserve 256 (value, destination index) pairs for global brace initializers
    ; plus 64 bytes of local variables!
    sub rsp,2128
    ; [rsp+0]   = base_ty
    ; [rsp+4]   = decl_ty
    ; [rsp+8]   = dim1
    ; [rsp+12]  = dim2
    ; [rsp+16]  = elem_sz
    ; [rsp+20]  = is_arr
    ; [rsp+24]  = param_cnt
    ; [rsp+28]  = ent_pc
    ; [rsp+32]  = fn_ptr (u64)
    ; [rsp+40]  = number of collected explicit values (u32)
    ; [rsp+44]  = end index of the current inner brace
    ; [rsp+64..2111] = temp (u32 value, u32 index)[256]

    ; Skip stray top-level semicolons
    cmp dword [tc_tok],';'
    jne .go
    call tc_next
    jmp .done
.go:
    mov edi,[tc_tok]
    call tc_is_type_tok
    test eax,eax
    jnz .ty_ok
    lea rdi,[k_tc_err_decl]
    jmp tc_error
.ty_ok:
    call tc_parse_base_type
    mov [rsp+0],eax
    mov edi,eax
    call tc_parse_ptr_stars
    mov [rsp+4],eax
    cmp dword [tc_tok],TK_ID
    je .id_ok
    lea rdi,[k_tc_err_ident]
    jmp tc_error
.id_ok:
    lea rdi,[tc_saved_id]
    lea rsi,[tc_ident]
    call tc_strcpy31
    call tc_next

    ; Function declaration or definition?
    cmp dword [tc_tok],'('
    je .parse_func

    ; Otherwise global variable(s)
    jmp .glob_entry

; --- Function Prototype / Definition ---
.parse_func:
    lea rdi,[tc_saved_id]
    call tc_get_or_add_func
    mov [rsp+32],rax                    ; fn_ptr
    mov ecx,[rsp+4]
    mov [rax+FN_RET_TY],ecx
    call tc_next                        ; consume '('

    ; Reset local table for parameters
    mov dword [tc_loc_cnt],0
    mov dword [tc_cur_loc_off],0
    mov dword [tc_max_loc_off],0
    mov dword [rsp+24],0                ; param_cnt

    cmp dword [tc_tok],')'
    je .params_done
    ; Check "(void)"
    cmp dword [tc_tok],TK_VOID
    jne .param_lp
    ; Peek if next is ')'
    mov rbx,[tc_src_cur]
    mov r12d,[tc_line]
    call tc_next
    cmp dword [tc_tok],')'
    je .params_done
    ; Actually "void *p" -> restore
    mov [tc_src_cur],rbx
    mov [tc_line],r12d
    mov dword [tc_tok],TK_VOID

.param_lp:
    call tc_parse_base_type
    mov edi,eax
    call tc_parse_ptr_stars
    mov r12d,eax                        ; param_ty
    ; Optional param name (prototypes may omit names!)
    lea rdi,[tc_saved_id]
    mov byte [rdi],0
    cmp dword [tc_tok],TK_ID
    jne .p_noname
    lea rsi,[tc_ident]
    call tc_strcpy31
    call tc_next
    ; Handle array parameter syntax e.g. "int arr[]" -> pointer!
    cmp dword [tc_tok],'['
    jne .p_noname
    call tc_next
    cmp dword [tc_tok],']'
    je .p_arrcl
    call tc_const_expr
.p_arrcl:
    mov edi,']'
    lea rsi,[k_tc_err_rbrack]
    call tc_expect
    add r12d,(1 << TY_PTR_SHIFT)
.p_noname:
    ; Reserve 4-byte local slot for parameter
    sub dword [tc_cur_loc_off],4
    mov ebx,[tc_cur_loc_off]
    mov [tc_max_loc_off],ebx
    mov eax,[tc_loc_cnt]
    cmp eax,TC_MAX_LOCS
    jae .too_many_p
    imul rcx,rax,SYM_SZ
    lea r13,[tc_locs]
    add r13,rcx
    mov rdi,r13
    lea rsi,[tc_saved_id]
    call tc_strcpy31
    mov [r13+SYM_OFF],ebx
    mov [r13+SYM_TY],r12d
    mov dword [r13+SYM_SIZE],4
    mov dword [r13+SYM_DIM2],0
    inc dword [tc_loc_cnt]
    inc dword [rsp+24]
    cmp dword [tc_tok],','
    jne .params_done
    call tc_next
    jmp .param_lp
.too_many_p:
    lea rdi,[k_tc_err_toomanyvar]
    jmp tc_error

.params_done:
    mov edi,')'
    lea rsi,[k_tc_err_rparen]
    call tc_expect

    mov rbx,[rsp+32]                    ; fn_ptr
    mov eax,[rsp+24]
    mov [rbx+FN_NPARAMS],eax

    ; Forward prototype ending with ';'?
    cmp dword [tc_tok],';'
    jne .func_body
    call tc_next
    mov dword [tc_loc_cnt],0
    jmp .done

.func_body:
    ; Record PC and backpatch all forward calls to this function!
    mov r12d,[tc_code_len]
    mov [rbx+FN_PC],r12d
    mov edi,[rbx+FN_PATCH_HEAD]
    mov esi,r12d
    call tc_patch_list
    mov dword [rbx+FN_PATCH_HEAD],-1

    ; Emit OP_ENT 0 (patched after body!)
    mov edi,OP_ENT
    xor esi,esi
    call tc_emit
    mov [rsp+28],eax                    ; ent_pc

    ; Emit OP_POP_ARG in reverse order (param_cnt-1 .. 0)
    mov ecx,[rsp+24]
.pop_p:
    test ecx,ecx
    jz .pop_done
    dec ecx
    push rcx
    imul rdx,rcx,SYM_SZ
    lea r8,[tc_locs]
    mov esi,[r8+rdx+SYM_OFF]
    mov edi,OP_POP_ARG
    call tc_emit
    pop rcx
    jmp .pop_p
.pop_done:
    mov eax,[rsp+4]
    mov [tc_cur_ret_ty],eax
    ; Parse function body block (keep params in tc_locs during block!)
    call tc_parse_block
    ; Default trailing return 0
    mov edi,OP_IMM
    xor esi,esi
    call tc_emit
    mov edi,OP_RET
    xor esi,esi
    call tc_emit
    ; Patch OP_ENT frame size (aligned up to 8 bytes)
    mov esi,[tc_max_loc_off]
    neg esi
    add esi,7
    and esi,-8
    mov edi,[rsp+28]
    call tc_patch
    mov dword [tc_loc_cnt],0
    jmp .done

; --- Global Variable(s) ---
.glob_next:
    mov edi,[rsp+0]
    call tc_parse_ptr_stars
    mov [rsp+4],eax
    cmp dword [tc_tok],TK_ID
    je .g_id_ok
    lea rdi,[k_tc_err_ident]
    jmp tc_error
.g_id_ok:
    lea rdi,[tc_saved_id]
    lea rsi,[tc_ident]
    call tc_strcpy31
    call tc_next

.glob_entry:
    mov dword [rsp+8],1                 ; dim1
    mov dword [rsp+12],0                ; dim2
    mov dword [rsp+20],0                ; is_arr
    mov edi,[rsp+4]
    call tc_type_size
    mov [rsp+16],eax                    ; elem_sz

    cmp dword [tc_tok],'['
    jne .g_scalar
    mov dword [rsp+20],1
    call tc_next
    cmp dword [tc_tok],']'
    jne .g_d1_expr
    mov dword [rsp+8],0                 ; unsized []
    jmp .g_d1_cl
.g_d1_expr:
    call tc_const_expr
    cmp rax,1
    jge .g_d1_ok
    lea rdi,[k_tc_err_arrdim]
    jmp tc_error
.g_d1_ok:
    ; Bound the full constant before narrowing it to a stored dimension.
    cmp rax,TC_DATA_STATIC_MAX
    ja .g_datafull
    mov [rsp+8],eax
.g_d1_cl:
    mov edi,']'
    lea rsi,[k_tc_err_rbrack]
    call tc_expect
    cmp dword [tc_tok],'['
    jne .g_arr_ty
    call tc_next
    call tc_const_expr
    cmp rax,1
    jge .g_d2_ok
    lea rdi,[k_tc_err_arrdim]
    jmp tc_error
.g_d2_ok:
    cmp rax,TC_DATA_STATIC_MAX
    ja .g_datafull
    mov [rsp+12],eax
    mov edi,']'
    lea rsi,[k_tc_err_rbrack]
    call tc_expect
.g_arr_ty:
    or dword [rsp+4],TY_IS_ARRAY
    add dword [rsp+4],(1 << TY_PTR_SHIFT)

    ; Handle global array initializer BEFORE static alloc so string literals inside {} never interleave!
    cmp dword [tc_tok],'='
    je .g_arr_init
    ; No initializer -> dim1 must be > 0
    cmp dword [rsp+8],0
    jg .g_arr_alloc_zero
    lea rdi,[k_tc_err_arrdim]
    jmp tc_error
.g_arr_alloc_zero:
    mov eax,[rsp+8]
    mov ecx,[rsp+12]
    test ecx,ecx
    jz .ga_nd2
    imul rax,rcx
.ga_nd2:
    mov ecx,[rsp+16]
    imul rax,rcx
    cmp rax,TC_DATA_STATIC_MAX
    ja .g_datafull
    mov r12d,eax                        ; total bytes
    mov edi,eax
    mov esi,[rsp+16]
    call tc_alloc_static
    mov ebx,eax                         ; static off
    jmp .g_add_sym

.g_datafull:
    lea rdi,[k_tc_err_datafull]
    jmp tc_error

.g_arr_init:
    call tc_next
    cmp dword [tc_tok],TK_STR
    je .g_arr_str
    cmp dword [tc_tok],'{'
    je .g_arr_brace
    lea rdi,[k_tc_err_expr]
    jmp tc_error

.g_arr_str:
    ; Global char array initialized from string literal
    mov r14,[tc_ival]                   ; str offset in data_buf
    mov r15,[tc_data_buf]
    lea r8,[r15+r14]
    ; Measure strlen + 1
    xor ecx,ecx
.gsl:
    cmp byte [r8+rcx],0
    je .gsl_end
    inc ecx
    jmp .gsl
.gsl_end:
    inc ecx                             ; include NUL
    call tc_next
    cmp dword [rsp+8],0
    jne .g_str_fixed
    ; Unsized char s[] = "..." -> point directly at the string literal!
    mov ebx,r14d
    mov r12d,ecx
    jmp .g_add_sym
.g_str_fixed:
    mov r12d,[rsp+8]
    mov edi,r12d
    mov esi,1
    call tc_alloc_static
    mov ebx,eax
    ; Copy min(ecx, r12d) bytes
    cmp ecx,r12d
    jbe .gsc_ok
    mov ecx,r12d
.gsc_ok:
    mov rdi,r15
    add rdi,rbx
    lea rsi,[r15+r14]
    rep movsb
    jmp .g_add_sym

.g_arr_brace:
    call tc_next                        ; consume '{'
    xor r14d,r14d                       ; logical element index, including padding
    mov dword [rsp+40],0
    xor ebx,ebx                         ; sub-brace depth (0 or 1 for 2D rows)
.gb_lp:
    cmp dword [tc_tok],'}'
    je .gb_close
    cmp dword [tc_tok],'{'
    jne .gb_elem
    test ebx,ebx
    jnz .gb_bad
    mov ebx,1
    mov edi,r14d
    mov esi,[rsp+12]
    call tc_init_brace_end
    ; Both inputs are bounded, so the row end cannot wrap before this check.
    cmp eax,TC_DATA_STATIC_MAX
    ja .g_datafull
    mov [rsp+44],eax
    call tc_next
    jmp .gb_lp
.gb_bad:
    lea rdi,[k_tc_err_expr]
    jmp tc_error
.gb_elem:
    test ebx,ebx
    jz .gb_value
    cmp r14d,[rsp+44]
    jae .gb_bad
.gb_value:
    call tc_const_expr
    mov ecx,[rsp+40]
    cmp ecx,256
    jae .gb_skip
    mov [rsp+64+rcx*8],eax
    mov [rsp+68+rcx*8],r14d
    inc dword [rsp+40]
.gb_skip:
    inc r14d
    cmp r14d,TC_DATA_STATIC_MAX
    ja .g_datafull
    cmp dword [tc_tok],','
    jne .gb_chk_sub
    call tc_next
    jmp .gb_lp
.gb_chk_sub:
    test ebx,ebx
    jz .gb_end
.gb_close:
    test ebx,ebx
    jz .gb_end
    mov edi,'}'
    lea rsi,[k_tc_err_rbrace]
    call tc_expect
    ; Static data starts zeroed; omitted elements need no staging entries.
    mov r14d,[rsp+44]
    xor ebx,ebx
    cmp dword [tc_tok],','
    jne .gb_lp
    call tc_next
    jmp .gb_lp
.gb_end:
    mov edi,'}'
    lea rsi,[k_tc_err_rbrace]
    call tc_expect
    ; Determine total elements
    mov eax,[rsp+8]
    test eax,eax
    jnz .gb_hasd1
    mov eax,r14d
    mov ecx,[rsp+12]
    test ecx,ecx
    jz .gb_nodiv
    add rax,rcx
    dec rax
    xor edx,edx
    div rcx
.gb_nodiv:
    test eax,eax
    jnz .gb_setd1
    mov eax,1
.gb_setd1:
    mov [rsp+8],eax
.gb_hasd1:
    mov ecx,[rsp+12]
    test ecx,ecx
    jz .gb_nd2
    imul rax,rcx
.gb_nd2:
    ; Validate the full element and byte extents before narrowing or writing.
    cmp rax,TC_DATA_STATIC_MAX
    ja .g_datafull
    mov r13d,eax                        ; total elem count
    mov ecx,[rsp+16]
    imul rax,rcx
    cmp rax,TC_DATA_STATIC_MAX
    ja .g_datafull
    mov r12d,eax                        ; total bytes
    mov edi,eax
    mov esi,[rsp+16]
    call tc_alloc_static
    mov ebx,eax                         ; static off
    ; Write explicit values at their logical indices; leave padding zeroed.
    mov r15,[tc_data_buf]
    xor ecx,ecx
.gb_wr:
    cmp ecx,[rsp+40]
    jae .g_add_sym
    mov edx,[rsp+68+rcx*8]
    cmp edx,r13d
    jae .g_add_sym
    mov eax,[rsp+64+rcx*8]
    cmp dword [rsp+16],1
    je .gb_w1
    shl edx,2
    add edx,ebx
    mov [r15+rdx],eax
    inc ecx
    jmp .gb_wr
.gb_w1:
    lea edx,[ebx+edx]
    mov [r15+rdx],al
    inc ecx
    jmp .gb_wr

.g_scalar:
    ; Optional '= const_expr' evaluated BEFORE alloc (handles char *s = "abc" cleanly!)
    xor r14d,r14d                       ; has_init
    xor r15d,r15d                       ; init_val
    cmp dword [tc_tok],'='
    jne .gs_alloc
    call tc_next
    call tc_const_expr
    mov r15d,eax
    mov r14d,1
.gs_alloc:
    mov r12d,[rsp+16]                   ; size = 1 or 4
    mov edi,r12d
    mov esi,r12d
    call tc_alloc_static
    mov ebx,eax                         ; static off
    test r14d,r14d
    jz .g_add_sym
    mov rdx,[tc_data_buf]
    cmp r12d,1
    je .gs_w1
    mov [rdx+rbx],r15d
    jmp .g_add_sym
.gs_w1:
    mov [rdx+rbx],r15b

.g_add_sym:
    mov eax,[tc_glob_cnt]
    cmp eax,TC_MAX_GLOBS
    jb .ga_ok
    lea rdi,[k_tc_err_toomanyvar]
    jmp tc_error
.ga_ok:
    imul rcx,rax,SYM_SZ
    lea r13,[tc_globs]
    add r13,rcx
    mov rdi,r13
    lea rsi,[tc_saved_id]
    call tc_strcpy31
    mov [r13+SYM_OFF],ebx
    mov eax,[rsp+4]
    mov [r13+SYM_TY],eax
    mov [r13+SYM_SIZE],r12d
    mov eax,[rsp+12]
    mov [r13+SYM_DIM2],eax
    inc dword [tc_glob_cnt]

    cmp dword [tc_tok],','
    jne .g_semi
    call tc_next
    jmp .glob_next
.g_semi:
    mov edi,';'
    lea rsi,[k_tc_err_semi]
    call tc_expect

.done:
    add rsp,2128
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; tiny_c_compile(rdi=src, rsi=len, rdx=code32k, rcx=data32k, r8=meta64, r9=err128)
; -> eax = 1 ok / 0 error (writes exact "Line N: ..." to err128 on failure!)
; ----------------------------------------------------------------------------
tiny_c_compile:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [tc_err_rsp],rsp

    mov [tc_src_ptr],rdi
    mov [tc_src_cur],rdi
    add rdi,rsi
    mov [tc_src_end],rdi
    mov [tc_code_buf],rdx
    mov [tc_data_buf],rcx
    mov [tc_meta_out],r8
    mov [tc_err_out],r9
    test r9,r9
    jz .no_errclr
    mov byte [r9],0
.no_errclr:
    ; Zero app data_buf (32 KiB) so all uninitialized globals start at 0!
    mov rdi,rcx
    xor eax,eax
    mov ecx,TC_DATA_TOTAL / 8
    rep stosq

    ; Reset compiler tables & counters
    mov dword [tc_code_len],0
    mov dword [tc_data_end],TC_DATA_GUARD
    mov dword [tc_line],1
    mov dword [tc_had_err],0
    mov dword [tc_depth],0
    mov dword [tc_def_cnt],0
    mov dword [tc_glob_cnt],0
    mov dword [tc_loc_cnt],0
    mov dword [tc_func_cnt],0
    mov dword [tc_loop_sp],0
    mov dword [tc_sw_case_cnt],0
    mov dword [tc_sw_def_pc],-1

    ; Prime first token and parse all top-level declarations
    call tc_next
.top_lp:
    cmp dword [tc_tok],TK_EOF
    je .top_done
    call tc_parse_top
    jmp .top_lp

.top_done:
    ; Verify every called function was actually defined!
    xor ebx,ebx
.chk_fn:
    cmp ebx,[tc_func_cnt]
    jae .fns_ok
    imul rcx,rbx,FN_SZ
    lea r12,[tc_funcs]
    add r12,rcx
    cmp dword [r12+FN_PC],0
    jge .fn_ok
    cmp dword [r12+FN_PATCH_HEAD],0
    jl .fn_ok                           ; prototype declared but never called -> ok
    ; Called undefined function -> report exact first call line!
    mov eax,[r12+FN_FIRST_LINE]
    mov [tc_line],eax
    lea rdi,[k_tc_err_undeffn]
    mov rsi,r12
    call tc_error_ident
.fn_ok:
    inc ebx
    jmp .chk_fn

.fns_ok:
    ; Populate output tc_meta struct (64 bytes)
    mov r13,[tc_meta_out]
    mov eax,[tc_code_len]
    mov [r13+TC_META_CODE_LEN],eax
    mov eax,[tc_data_end]
    add eax,7
    and eax,-8
    mov [r13+TC_META_DATA_END],eax
    mov dword [r13+TC_META_PC_INIT],-1
    mov dword [r13+TC_META_PC_KEY],-1
    mov dword [r13+TC_META_PC_TICK],-1
    mov dword [r13+TC_META_PC_DRAW],-1
    mov dword [r13+TC_META_PC_MAIN],-1
    mov dword [r13+TC_META_PC_MOUSE],-1
    mov dword [r13+TC_META_SEED],0x13579bdf

    ; Resolve well-known entry points
    lea rdi,[k_tc_fn_init]
    call tc_find_func
    test rax,rax
    jz .e2
    mov ecx,[rax+FN_PC]
    mov [r13+TC_META_PC_INIT],ecx
.e2:
    lea rdi,[k_tc_fn_key]
    call tc_find_func
    test rax,rax
    jz .e3
    mov ecx,[rax+FN_PC]
    mov [r13+TC_META_PC_KEY],ecx
.e3:
    lea rdi,[k_tc_fn_tick]
    call tc_find_func
    test rax,rax
    jz .e4
    mov ecx,[rax+FN_PC]
    mov [r13+TC_META_PC_TICK],ecx
.e4:
    lea rdi,[k_tc_fn_draw]
    call tc_find_func
    test rax,rax
    jz .e5
    mov ecx,[rax+FN_PC]
    mov [r13+TC_META_PC_DRAW],ecx
.e5:
    lea rdi,[k_tc_fn_main]
    call tc_find_func
    test rax,rax
    jz .e6
    mov ecx,[rax+FN_PC]
    mov [r13+TC_META_PC_MAIN],ecx
.e6:
    lea rdi,[k_tc_fn_mouse]
    call tc_find_func
    test rax,rax
    jz .ok
    mov ecx,[rax+FN_PC]
    mov [r13+TC_META_PC_MOUSE],ecx

.ok:
    mov eax,1
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Section 8: Bounds-Checked Safe Bytecode VM (tiny_c_exec)
; ============================================================================
; tiny_c_exec(rdi=code_buf, rsi=data_buf, rdx=meta_ptr, ecx=entry_pc,
;             r8d=arg0, r9d=has_arg0)
;   -> rax = return value, rdx = fault_code (0=OK, non-0=fault; tc_vm_err set)
;
; Register assignments inside hot VM loop:
;   rax = VM accumulator A (64-bit signed)
;   rbx = PC (u32)
;   r12 = code_buf
;   r13 = data_buf
;   r14 = (LSP << 32) | FP  (both u32 offsets inside data_buf!)
;   r15 = call_sp (0..TC_MAX_CALL_DEPTH)
;   rbp = eval_sp (0..TC_MAX_EVAL_DEPTH)
;   r11 = steps_remaining (starts at TC_MAX_STEPS)
; ============================================================================
tiny_c_exec:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov byte [tc_vm_err],0
    mov dword [tc_vm_fault],TC_FAULT_NONE
    mov [tc_vm_meta],rdx
    mov eax,[rdx+TC_META_CODE_LEN]
    mov [tc_vm_code_len],eax
    mov eax,[rdx+TC_META_DATA_END]
    mov [tc_vm_data_end],eax

    cmp ecx,0
    jl .fault_badpc
    cmp ecx,[tc_vm_code_len]
    jae .fault_badpc

    mov r12,rdi                         ; code_buf
    mov r13,rsi                         ; data_buf
    mov ebx,ecx                         ; PC = entry_pc
    mov r14d,TC_DATA_TOTAL
    shl r14,32
    or r14,TC_DATA_TOTAL                ; LSP = 32768, FP = 32768
    xor r15d,r15d                       ; call_sp = 0
    xor ebp,ebp                         ; eval_sp = 0
    xor eax,eax                         ; A = 0
    mov r11d,TC_MAX_STEPS

    ; If has_arg0 != 0, push arg0 onto eval stack for entry function (e.g. on_key(k))!
    test r9d,r9d
    jz .vm_loop
    movsxd rcx,r8d
    mov [tc_eval_stk],rcx
    mov ebp,1

.vm_loop:
    dec r11d
    js .fault_steps
    cmp ebx,[tc_vm_code_len]
    jae .fault_badpc
    mov ecx,[r12+rbx*8]                 ; opcode
    movsxd rdx,dword [r12+rbx*8+4]      ; sign-extended operand
    inc ebx
    cmp ecx,OP_COUNT
    jae .fault_badpc
    lea r10,[vm_jt_base]
    movsxd r9,dword [r10+rcx*4]
    add r9,r10
    jmp r9

.op_halt:
    jmp .vm_ok

.op_imm:
    mov rax,rdx
    jmp .vm_loop

.op_lea_g:
    mov rax,rdx
    jmp .vm_loop

.op_lea_l:
    mov eax,r14d                        ; FP
    add rax,rdx
    jmp .vm_loop

.op_push:
    cmp ebp,TC_MAX_EVAL_DEPTH
    jae .fault_stack
    lea r10,[tc_eval_stk]
    mov [r10+rbp*8],rax
    inc ebp
    jmp .vm_loop

.op_li:
    cmp rax,TC_DATA_GUARD
    jb .fault_oob
    cmp rax,TC_DATA_TOTAL - 4
    ja .fault_oob
    movsxd rax,dword [r13+rax]
    jmp .vm_loop

.op_lc:
    cmp rax,TC_DATA_GUARD
    jb .fault_oob
    cmp rax,TC_DATA_TOTAL - 1
    ja .fault_oob
    movsx rax,byte [r13+rax]
    jmp .vm_loop

.op_lbu:
    cmp rax,TC_DATA_GUARD
    jb .fault_oob
    cmp rax,TC_DATA_TOTAL - 1
    ja .fault_oob
    movzx eax,byte [r13+rax]
    jmp .vm_loop

.op_si:
    dec ebp
    js .fault_stack
    lea r10,[tc_eval_stk]
    mov rcx,[r10+rbp*8]                 ; addr
    cmp rcx,TC_DATA_GUARD
    jb .fault_oob
    cmp rcx,TC_DATA_TOTAL - 4
    ja .fault_oob
    mov [r13+rcx],eax
    jmp .vm_loop

.op_sc:
    dec ebp
    js .fault_stack
    lea r10,[tc_eval_stk]
    mov rcx,[r10+rbp*8]
    cmp rcx,TC_DATA_GUARD
    jb .fault_oob
    cmp rcx,TC_DATA_TOTAL - 1
    ja .fault_oob
    mov [r13+rcx],al
    jmp .vm_loop

.op_jmp:
    mov ebx,edx
    jmp .vm_loop

.op_jz:
    test rax,rax
    jnz .vm_loop
    mov ebx,edx
    jmp .vm_loop

.op_jnz:
    test rax,rax
    jz .vm_loop
    mov ebx,edx
    jmp .vm_loop

.op_ent:
    ; FP = current LSP; LSP -= frame_bytes; verify LSP >= data_end!
    mov rcx,r14
    shr rcx,32                          ; old LSP
    mov r8,rcx                          ; new FP = old LSP
    sub rcx,rdx                         ; new LSP = old LSP - frame_bytes
    mov r9d,[tc_vm_data_end]
    cmp rcx,r9
    jl .fault_stack
    mov r14,rcx
    shl r14,32
    or r14,r8
    jmp .vm_loop

.op_pop_arg:
    dec ebp
    js .fault_stack
    lea r10,[tc_eval_stk]
    mov r8,[r10+rbp*8]                  ; arg val
    mov ecx,r14d                        ; FP
    add rcx,rdx                         ; FP + local_off
    cmp rcx,TC_DATA_GUARD
    jb .fault_oob
    cmp rcx,TC_DATA_TOTAL - 4
    ja .fault_oob
    mov [r13+rcx],r8d
    jmp .vm_loop

.op_call:
    cmp r15d,TC_MAX_CALL_DEPTH
    jae .fault_stack
    mov rcx,r15
    shl rcx,4
    lea r10,[tc_call_stk]
    mov [r10+rcx+0],ebx                 ; ret_pc
    mov [r10+rcx+4],r14d                ; prev_fp
    mov r8,r14
    shr r8,32
    mov [r10+rcx+8],r8d                 ; prev_lsp
    inc r15d
    mov ebx,edx
    jmp .vm_loop

.op_ret:
    test r15d,r15d
    jz .vm_ok
    dec r15d
    mov rcx,r15
    shl rcx,4
    lea r10,[tc_call_stk]
    mov ebx,[r10+rcx+0]
    mov r8d,[r10+rcx+8]                 ; prev_lsp
    shl r8,32
    mov r9d,[r10+rcx+4]                 ; prev_fp
    or r8,r9
    mov r14,r8
    jmp .vm_loop

.op_sys:
    ; packed edx = (nargs << 8) | fn_id
    mov r8d,edx
    and r8d,0xff                        ; fn_id
    mov r9d,edx
    shr r9d,8
    and r9d,0xff                        ; nargs (<= 8)
    cmp r9d,8
    ja .fault_stack
    cmp ebp,r9d
    jb .fault_stack
    sub ebp,r9d
    ; Copy args in left-to-right order to tc_sys_args[0..nargs-1]
    lea r10,[tc_eval_stk]
    lea r10,[r10+rbp*8]
    lea rsi,[tc_sys_args]
    xor ecx,ecx
.sy_cp:
    cmp ecx,r9d
    jae .sy_go
    mov rax,[r10+rcx*8]
    mov [rsi+rcx*8],rax
    inc ecx
    jmp .sy_cp
.sy_go:
    ; Handle pure-VM built-ins directly (strlen, itoa, abs, rand, strcpy, strcmp, memset)
    cmp r8d,SYS_STRLEN
    je .bi_strlen
    cmp r8d,SYS_ITOA
    je .bi_itoa
    cmp r8d,SYS_ABS
    je .bi_abs
    cmp r8d,SYS_RAND
    je .bi_rand
    cmp r8d,SYS_STRCPY
    je .bi_strcpy
    cmp r8d,SYS_STRCMP
    je .bi_strcmp
    cmp r8d,SYS_MEMSET
    je .bi_memset
    ; External host OS call: tc_os_call(edi=fn_id, rsi=args_ptr, edx=nargs, rcx=data_base)
    push r11
    mov edi,r8d
    mov edx,r9d
    mov rcx,r13
    call tc_os_call
    pop r11
    jmp .vm_loop

.bi_abs:
    mov rax,[rsi+0]
    test rax,rax
    jns .vm_loop
    neg rax
    jmp .vm_loop

.bi_rand:
    mov r10,[tc_vm_meta]
    mov eax,[r10+TC_META_SEED]
    imul eax,eax,1103515245
    add eax,12345
    mov [r10+TC_META_SEED],eax
    shr eax,16
    and eax,0x7fff
    jmp .vm_loop

.bi_strlen:
    mov rcx,[rsi+0]
    xor eax,eax
.sl_lp:
    cmp rcx,TC_DATA_GUARD
    jb .fault_oob
    cmp rcx,TC_DATA_TOTAL
    jae .fault_oob
    cmp byte [r13+rcx],0
    je .vm_loop
    inc rcx
    inc eax
    jmp .sl_lp

.bi_itoa:
    ; itoa(val=[rsi+0], dst_off=[rsi+8]) -> returns dst_off
    mov rax,[rsi+0]
    mov r8,[rsi+8]                      ; dst_off
    mov r9,r8                           ; orig dst_off
    cmp r8,TC_DATA_GUARD
    jb .fault_oob
    cmp r8,TC_DATA_TOTAL - 1
    ja .fault_oob
    push r11
    sub rsp,24
    mov r10d,0                          ; neg flag
    test rax,rax
    jns .it_pos
    mov r10d,1
    neg rax
.it_pos:
    lea r11,[rsp+23]
    mov byte [r11],0
    test rax,rax
    jnz .it_div
    dec r11
    mov byte [r11],'0'
    jmp .it_sign
.it_div:
    test rax,rax
    jz .it_sign
    xor edx,edx
    mov ecx,10
    div rcx
    add dl,'0'
    dec r11
    mov [r11],dl
    jmp .it_div
.it_sign:
    test r10d,r10d
    jz .it_cp
    dec r11
    mov byte [r11],'-'
.it_cp:
    mov al,[r11]
    inc r11
    cmp r8,TC_DATA_TOTAL
    jae .it_oob
    mov [r13+r8],al
    inc r8
    test al,al
    jnz .it_cp
    add rsp,24
    pop r11
    mov rax,r9
    jmp .vm_loop
.it_oob:
    add rsp,24
    pop r11
    jmp .fault_oob

.bi_strcpy:
    mov r8,[rsi+0]                      ; dst
    mov r9,[rsi+8]                      ; src
    mov r10,r8
.sc_lp:
    cmp r8,TC_DATA_GUARD
    jb .fault_oob
    cmp r8,TC_DATA_TOTAL
    jae .fault_oob
    cmp r9,TC_DATA_GUARD
    jb .fault_oob
    cmp r9,TC_DATA_TOTAL
    jae .fault_oob
    mov al,[r13+r9]
    mov [r13+r8],al
    inc r8
    inc r9
    test al,al
    jnz .sc_lp
    mov rax,r10
    jmp .vm_loop

.bi_strcmp:
    mov r8,[rsi+0]
    mov r9,[rsi+8]
.sm_lp:
    cmp r8,TC_DATA_GUARD
    jb .fault_oob
    cmp r8,TC_DATA_TOTAL
    jae .fault_oob
    cmp r9,TC_DATA_GUARD
    jb .fault_oob
    cmp r9,TC_DATA_TOTAL
    jae .fault_oob
    movzx eax,byte [r13+r8]
    movzx ecx,byte [r13+r9]
    sub eax,ecx
    jnz .sm_done
    test ecx,ecx
    jz .sm_done
    inc r8
    inc r9
    jmp .sm_lp
.sm_done:
    movsxd rax,eax
    jmp .vm_loop

.bi_memset:
    mov r8,[rsi+0]                      ; dst
    mov r9,[rsi+8]                      ; val
    mov rcx,[rsi+16]                    ; n
    mov rax,r8
    cmp rcx,0
    jl .fault_oob
    je .vm_loop
    cmp r8,TC_DATA_GUARD
    jb .fault_oob
    cmp r8,TC_DATA_TOTAL
    jae .fault_oob
    mov r10,TC_DATA_TOTAL
    sub r10,r8
    cmp rcx,r10
    ja .fault_oob
.ms_lp:
    mov [r13+r8],r9b
    inc r8
    dec rcx
    jnz .ms_lp
    jmp .vm_loop

; Binary ALU ops (pop LHS into rcx, RHS in rax)
%macro VM_POP_LHS 0
    dec ebp
    js .fault_stack
    lea r10,[tc_eval_stk]
    mov rcx,[r10+rbp*8]
%endmacro

.op_or:
    VM_POP_LHS
    or rax,rcx
    jmp .vm_loop
.op_xor:
    VM_POP_LHS
    xor rax,rcx
    jmp .vm_loop
.op_and:
    VM_POP_LHS
    and rax,rcx
    jmp .vm_loop
.op_eq:
    VM_POP_LHS
    cmp rcx,rax
    sete al
    movzx eax,al
    jmp .vm_loop
.op_ne:
    VM_POP_LHS
    cmp rcx,rax
    setne al
    movzx eax,al
    jmp .vm_loop
.op_lt:
    VM_POP_LHS
    cmp rcx,rax
    setl al
    movzx eax,al
    jmp .vm_loop
.op_gt:
    VM_POP_LHS
    cmp rcx,rax
    setg al
    movzx eax,al
    jmp .vm_loop
.op_le:
    VM_POP_LHS
    cmp rcx,rax
    setle al
    movzx eax,al
    jmp .vm_loop
.op_ge:
    VM_POP_LHS
    cmp rcx,rax
    setge al
    movzx eax,al
    jmp .vm_loop
.op_shl:
    VM_POP_LHS
    mov r8,rcx
    mov ecx,eax
    and ecx,31
    shl r8,cl
    movsxd rax,r8d
    jmp .vm_loop
.op_shr:
    VM_POP_LHS
    mov r8,rcx
    mov ecx,eax
    and ecx,31
    sar r8,cl
    mov rax,r8
    jmp .vm_loop
.op_add:
    VM_POP_LHS
    add rax,rcx
    jmp .vm_loop
.op_sub:
    VM_POP_LHS
    sub rcx,rax
    mov rax,rcx
    jmp .vm_loop
.op_mul:
    VM_POP_LHS
    imul rax,rcx
    jmp .vm_loop
.op_div:
    VM_POP_LHS
    test rax,rax
    jz .fault_div0
    mov r8,rax
    mov rax,rcx
    cmp r8,-1
    jne .do_div
    mov rcx,0x8000000000000000
    cmp rax,rcx
    je .vm_loop
.do_div:
    cqo
    idiv r8
    jmp .vm_loop
.op_mod:
    VM_POP_LHS
    test rax,rax
    jz .fault_div0
    mov r8,rax
    mov rax,rcx
    cmp r8,-1
    jne .do_mod
    mov rcx,0x8000000000000000
    cmp rax,rcx
    jne .do_mod
    xor eax,eax
    jmp .vm_loop
.do_mod:
    cqo
    idiv r8
    mov rax,rdx
    jmp .vm_loop

.op_neg:
    neg rax
    jmp .vm_loop
.op_not:
    test rax,rax
    sete al
    movzx eax,al
    jmp .vm_loop
.op_bnot:
    not rax
    jmp .vm_loop

.op_pre_add_i:
    cmp rax,TC_DATA_GUARD
    jb .fault_oob
    cmp rax,TC_DATA_TOTAL - 4
    ja .fault_oob
    movsxd rcx,dword [r13+rax]
    add rcx,rdx
    mov [r13+rax],ecx
    mov rax,rcx
    jmp .vm_loop

.op_post_add_i:
    cmp rax,TC_DATA_GUARD
    jb .fault_oob
    cmp rax,TC_DATA_TOTAL - 4
    ja .fault_oob
    movsxd rcx,dword [r13+rax]
    lea r8,[rcx+rdx]
    mov [r13+rax],r8d
    mov rax,rcx
    jmp .vm_loop

.op_pre_add_c:
    cmp rax,TC_DATA_GUARD
    jb .fault_oob
    cmp rax,TC_DATA_TOTAL - 1
    ja .fault_oob
    movsx rcx,byte [r13+rax]
    add rcx,rdx
    mov [r13+rax],cl
    movsx rax,cl
    jmp .vm_loop

.op_post_add_c:
    cmp rax,TC_DATA_GUARD
    jb .fault_oob
    cmp rax,TC_DATA_TOTAL - 1
    ja .fault_oob
    movsx rcx,byte [r13+rax]
    lea r8,[rcx+rdx]
    mov [r13+rax],r8b
    mov rax,rcx
    jmp .vm_loop

.fault_steps:
    mov dword [tc_vm_fault],TC_FAULT_STEPS
    lea rsi,[k_tc_f_steps]
    jmp .set_fault
.fault_div0:
    mov dword [tc_vm_fault],TC_FAULT_DIV0
    lea rsi,[k_tc_f_div0]
    jmp .set_fault
.fault_oob:
    mov dword [tc_vm_fault],TC_FAULT_OOB
    lea rsi,[k_tc_f_oob]
    jmp .set_fault
.fault_stack:
    mov dword [tc_vm_fault],TC_FAULT_STACK
    lea rsi,[k_tc_f_stack]
    jmp .set_fault
.fault_badpc:
    mov dword [tc_vm_fault],TC_FAULT_BADPC
    lea rsi,[k_tc_f_badpc]
.set_fault:
    lea rdi,[tc_vm_err]
    lea r14,[rdi+126]
    call tc_append_z
    mov byte [rdi],0
    xor eax,eax
    mov edx,[tc_vm_fault]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

.vm_ok:
    xor edx,edx
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Section 9: 100% PIC-Safe Read-Only Tables & Diagnostic Strings
; ============================================================================
align 4, db 0
vm_jt_base:
    dd tiny_c_exec.op_halt       - vm_jt_base
    dd tiny_c_exec.op_imm        - vm_jt_base
    dd tiny_c_exec.op_lea_g      - vm_jt_base
    dd tiny_c_exec.op_lea_l      - vm_jt_base
    dd tiny_c_exec.op_push       - vm_jt_base
    dd tiny_c_exec.op_li         - vm_jt_base
    dd tiny_c_exec.op_lc         - vm_jt_base
    dd tiny_c_exec.op_lbu        - vm_jt_base
    dd tiny_c_exec.op_si         - vm_jt_base
    dd tiny_c_exec.op_sc         - vm_jt_base
    dd tiny_c_exec.op_jmp        - vm_jt_base
    dd tiny_c_exec.op_jz         - vm_jt_base
    dd tiny_c_exec.op_jnz        - vm_jt_base
    dd tiny_c_exec.op_ent        - vm_jt_base
    dd tiny_c_exec.op_pop_arg    - vm_jt_base
    dd tiny_c_exec.op_call       - vm_jt_base
    dd tiny_c_exec.op_ret        - vm_jt_base
    dd tiny_c_exec.op_sys        - vm_jt_base
    dd tiny_c_exec.op_or         - vm_jt_base
    dd tiny_c_exec.op_xor        - vm_jt_base
    dd tiny_c_exec.op_and        - vm_jt_base
    dd tiny_c_exec.op_eq         - vm_jt_base
    dd tiny_c_exec.op_ne         - vm_jt_base
    dd tiny_c_exec.op_lt         - vm_jt_base
    dd tiny_c_exec.op_gt         - vm_jt_base
    dd tiny_c_exec.op_le         - vm_jt_base
    dd tiny_c_exec.op_ge         - vm_jt_base
    dd tiny_c_exec.op_shl        - vm_jt_base
    dd tiny_c_exec.op_shr        - vm_jt_base
    dd tiny_c_exec.op_add        - vm_jt_base
    dd tiny_c_exec.op_sub        - vm_jt_base
    dd tiny_c_exec.op_mul        - vm_jt_base
    dd tiny_c_exec.op_div        - vm_jt_base
    dd tiny_c_exec.op_mod        - vm_jt_base
    dd tiny_c_exec.op_neg        - vm_jt_base
    dd tiny_c_exec.op_not        - vm_jt_base
    dd tiny_c_exec.op_bnot       - vm_jt_base
    dd tiny_c_exec.op_pre_add_i  - vm_jt_base
    dd tiny_c_exec.op_post_add_i - vm_jt_base
    dd tiny_c_exec.op_pre_add_c  - vm_jt_base
    dd tiny_c_exec.op_post_add_c - vm_jt_base

tc_kw_table:
    dd TK_INT,      k_kw_int      - tc_kw_table
    dd TK_CHAR,     k_kw_char     - tc_kw_table
    dd TK_VOID,     k_kw_void     - tc_kw_table
    dd TK_IF,       k_kw_if       - tc_kw_table
    dd TK_ELSE,     k_kw_else     - tc_kw_table
    dd TK_WHILE,    k_kw_while    - tc_kw_table
    dd TK_FOR,      k_kw_for      - tc_kw_table
    dd TK_DO,       k_kw_do       - tc_kw_table
    dd TK_SWITCH,   k_kw_switch   - tc_kw_table
    dd TK_CASE,     k_kw_case     - tc_kw_table
    dd TK_DEFAULT,  k_kw_default  - tc_kw_table
    dd TK_BREAK,    k_kw_break    - tc_kw_table
    dd TK_CONTINUE, k_kw_continue - tc_kw_table
    dd TK_RETURN,   k_kw_return   - tc_kw_table
    dd TK_SIZEOF,   k_kw_sizeof   - tc_kw_table
    dd TK_UNSIGNED, k_kw_unsigned - tc_kw_table
    dd TK_SIGNED,   k_kw_signed   - tc_kw_table
    dd TK_CONST,    k_kw_const    - tc_kw_table
    dd TK_STATIC,   k_kw_static   - tc_kw_table
    dd TK_LONG,     k_kw_long     - tc_kw_table
    dd TK_SHORT,    k_kw_short    - tc_kw_table
    dd TK_BOOL,     k_kw_bool     - tc_kw_table
    dd 0, 0
k_kw_int:       db 'int',0
k_kw_char:      db 'char',0
k_kw_void:      db 'void',0
k_kw_if:        db 'if',0
k_kw_else:      db 'else',0
k_kw_while:     db 'while',0
k_kw_for:       db 'for',0
k_kw_do:        db 'do',0
k_kw_switch:    db 'switch',0
k_kw_case:      db 'case',0
k_kw_default:   db 'default',0
k_kw_break:     db 'break',0
k_kw_continue:  db 'continue',0
k_kw_return:    db 'return',0
k_kw_sizeof:    db 'sizeof',0
k_kw_unsigned:  db 'unsigned',0
k_kw_signed:    db 'signed',0
k_kw_const:     db 'const',0
k_kw_static:    db 'static',0
k_kw_long:      db 'long',0
k_kw_short:     db 'short',0
k_kw_bool:      db 'bool',0

align 4, db 0
tc_builtin_table:
    dd SYS_CLEAR,      1, k_bi_clear      - tc_builtin_table
    dd SYS_RECT,       5, k_bi_rect       - tc_builtin_table
    dd SYS_BOX,        6, k_bi_box        - tc_builtin_table
    dd SYS_TEXT,       4, k_bi_text       - tc_builtin_table
    dd SYS_TEXT2,      4, k_bi_text2      - tc_builtin_table
    dd SYS_NUM,        4, k_bi_num        - tc_builtin_table
    dd SYS_NUM2,       4, k_bi_num2       - tc_builtin_table
    dd SYS_STRLEN,     1, k_bi_strlen     - tc_builtin_table
    dd SYS_ITOA,       2, k_bi_itoa       - tc_builtin_table
    dd SYS_ABS,        1, k_bi_abs        - tc_builtin_table
    dd SYS_RAND,       0, k_bi_rand       - tc_builtin_table
    dd SYS_WIN_W,      0, k_bi_win_w      - tc_builtin_table
    dd SYS_WIN_H,      0, k_bi_win_h      - tc_builtin_table
    dd SYS_TIME_MS,    0, k_bi_time_ms    - tc_builtin_table
    dd SYS_GPU_TEMP,   0, k_bi_gpu_temp   - tc_builtin_table
    dd SYS_VRAM_USED,  0, k_bi_vram_used  - tc_builtin_table
    dd SYS_VRAM_TOTAL, 0, k_bi_vram_total - tc_builtin_table
    dd SYS_LAST_TPS,   0, k_bi_last_tps   - tc_builtin_table
    dd SYS_STRCPY,     2, k_bi_strcpy     - tc_builtin_table
    dd SYS_STRCMP,     2, k_bi_strcmp     - tc_builtin_table
    dd SYS_MEMSET,     3, k_bi_memset     - tc_builtin_table
    dd SYS_MOUSE_X,    0, k_bi_mouse_x    - tc_builtin_table
    dd SYS_MOUSE_Y,    0, k_bi_mouse_y    - tc_builtin_table
    dd SYS_MOUSE_B,    0, k_bi_mouse_b    - tc_builtin_table
    dd -1, 0, 0
k_bi_clear:      db 'clear',0
k_bi_rect:       db 'rect',0
k_bi_box:        db 'box',0
k_bi_text:       db 'text',0
k_bi_text2:      db 'text2',0
k_bi_num:        db 'num',0
k_bi_num2:       db 'num2',0
k_bi_strlen:     db 'strlen',0
k_bi_itoa:       db 'itoa',0
k_bi_abs:        db 'abs',0
k_bi_rand:       db 'rand',0
k_bi_win_w:      db 'win_w',0
k_bi_win_h:      db 'win_h',0
k_bi_time_ms:    db 'time_ms',0
k_bi_gpu_temp:   db 'gpu_temp',0
k_bi_vram_used:  db 'vram_used',0
k_bi_vram_total: db 'vram_total',0
k_bi_last_tps:   db 'last_tps',0
k_bi_strcpy:     db 'strcpy',0
k_bi_strcmp:     db 'strcmp',0
k_bi_memset:     db 'memset',0
k_bi_mouse_x:    db 'mouse_x',0
k_bi_mouse_y:    db 'mouse_y',0
k_bi_mouse_b:    db 'mouse_b',0

k_tc_pp_define:   db 'define',0
k_tc_true:        db 'true',0
k_tc_false:       db 'false',0
k_tc_null:        db 'NULL',0
k_tc_fn_init:     db 'on_init',0
k_tc_fn_key:      db 'on_key',0
k_tc_fn_tick:     db 'on_tick',0
k_tc_fn_draw:     db 'on_draw',0
k_tc_fn_main:     db 'main',0
k_tc_fn_mouse:    db 'on_mouse',0

k_tc_line_pre:    db 'Line ',0
k_tc_colon_sp:    db ': ',0
k_tc_sq_open:     db " '",0
k_tc_sq_close:    db "'",0

k_tc_err_codefull:   db 'Bytecode buffer full (>4096 ops)',0
k_tc_err_datafull:   db 'Static data buffer full (>24 KiB)',0
k_tc_err_cmt:        db 'Unterminated block comment',0
k_tc_err_char:       db 'Invalid character literal',0
k_tc_err_str:        db 'Unterminated string literal',0
k_tc_err_const:      db 'Expected constant integer expression',0
k_tc_err_div0:       db 'Division by zero in constant expression',0
k_tc_err_depth:      db 'Nesting depth exceeded',0
k_tc_err_expr:       db 'Expected expression',0
k_tc_err_rparen:     db "Expected ')'",0
k_tc_err_lparen:     db "Expected '('",0
k_tc_err_rbrack:     db "Expected ']'",0
k_tc_err_lbrace:     db "Expected '{'",0
k_tc_err_rbrace:     db "Expected '}'",0
k_tc_err_semi:       db "Expected ';'",0
k_tc_err_colon:      db "Expected ':'",0
k_tc_err_while:      db "Expected 'while'",0
k_tc_err_ident:      db 'Expected identifier',0
k_tc_err_decl:       db 'Expected type declaration (int/char/void/bool only; no float/double/struct/typedef)',0
k_tc_err_undef:      db 'Undefined identifier',0
k_tc_err_undeffn:    db 'Undefined function',0
k_tc_err_nargs:      db 'Wrong argument count for',0
k_tc_err_lval:       db 'Expression is not assignable',0
k_tc_err_arrdim:     db 'Invalid array dimension',0
k_tc_err_toomanyvar: db 'Too many variables',0
k_tc_err_toomanyfn:  db 'Too many functions',0
k_tc_err_case:       db 'case/default outside switch',0
k_tc_err_brk:        db 'break outside loop or switch',0
k_tc_err_cont:       db 'continue outside loop',0

k_tc_f_steps:        db 'Step limit exceeded (infinite loop?)',0
k_tc_f_div0:         db 'Division by zero',0
k_tc_f_oob:          db 'Memory out of bounds',0
k_tc_f_stack:        db 'Stack overflow/underflow',0
k_tc_f_badpc:        db 'Invalid instruction pointer',0
