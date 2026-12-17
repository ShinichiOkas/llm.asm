; ============================================================================
; os/app_fs.inc - Bare-Metal RAM-FS App Registry & Atomic Hot-Reload Engine
;
; Stores up to 16 live apps in RAM (`lang="c"` native Right-Pane apps compiled
; via os/tiny_c.inc, `lang="web"` HTML/JS apps served at GET /apps/<name>,
; and reserved `lang="asm"` slot for V2 uasm.asm + Ring-3).
; Also owns the writable 64 KiB `web_ui_ram_buf` for the sandboxed GET /preview page.
; ============================================================================

%define APP_MAX_SLOTS       16
%define APP_META_SZ         256
%define APP_SRC_CAP         16384
%define APP_CODE_CAP        32768
%define APP_DATA_CAP        32768
%define APP_ERR_CAP         128

; app_meta[slot] offsets (256 bytes per slot)
%define AM_NAME             0           ; 32 bytes (NUL-terminated)
%define AM_LANG             32          ; dd (0=empty, 1=c, 2=web, 3=asm)
%define AM_STATUS           36          ; dd (0=empty, 1=ready, 2=error, 3=fault)
%define AM_SRC_LEN          40          ; dd
%define AM_HAS_CODE         44          ; dd (1 if valid bytecode committed)
%define AM_TC_META          48          ; 64 bytes (tc_meta struct)
%define AM_LAST_ERR         112         ; 128 bytes (NUL-terminated)
; 240..255 reserved

%define APP_LANG_NONE       0
%define APP_LANG_C          1
%define APP_LANG_WEB        2
%define APP_LANG_ASM        3

%define APP_ST_EMPTY        0
%define APP_ST_READY        1
%define APP_ST_ERROR        2
%define APP_ST_FAULT        3

%define WEB_UI_RAM_CAP      65536

; ----------------------------------------------------------------------------
; Slot address helpers: slot_idx in edi (0..15)
; ----------------------------------------------------------------------------
app_meta_ptr:
    mov eax,edi
    shl rax,8                           ; * 256
    lea rcx,[app_meta]
    add rax,rcx
    ret

app_src_ptr:
    mov eax,edi
    shl rax,14                          ; * 16384
    lea rcx,[app_src_pool]
    add rax,rcx
    ret

app_code_ptr:
    mov eax,edi
    shl rax,15                          ; * 32768
    lea rcx,[app_code_pool]
    add rax,rcx
    ret

app_data_ptr:
    mov eax,edi
    shl rax,15                          ; * 32768
    lea rcx,[app_data_pool]
    add rax,rcx
    ret

; ----------------------------------------------------------------------------
; web_ui_ram_init() - Initializes writable 64 KiB web_ui_ram_buf from k_web_ui_html
; ----------------------------------------------------------------------------
web_ui_ram_init:
    lea rsi,[k_web_ui_html]
    lea rdi,[web_ui_ram_buf]
    mov ecx,K_WEB_UI_HTML_LEN
    mov [web_ui_ram_len],ecx
    rep movsb
    mov byte [rdi],0
    ret

; ----------------------------------------------------------------------------
; app_fs_init() - Clears 16 slots, initializes web_ui RAM buffer, and compiles
;                 built-in starter C app "sysmon" directly in Ring 0!
; ----------------------------------------------------------------------------
app_fs_init:
    push rbx
    ; Zero app_meta (16 * 256 = 4096 bytes)
    lea rdi,[app_meta]
    xor eax,eax
    mov ecx,(APP_MAX_SLOTS * APP_META_SZ) / 8
    rep stosq
    mov byte [app_last_err],0
    mov dword [wm_active_app],-1

    call web_ui_ram_init

    ; Pre-install & compile starter C app "sysmon" (open=0 so HUD shows on boot,
    ; but wm_active_app=0 so pressing F3 or Tab immediately runs sysmon!)
    lea rdi,[k_app_sysmon_name]
    mov esi,6
    lea rdx,[k_app_sysmon_code]
    mov ecx,K_APP_SYSMON_CODE_LEN
    mov r8d,APP_LANG_C
    xor r9d,r9d                         ; open=0 at boot (HUD active first)
    call app_fs_write
    cmp eax,0
    jl .done
    mov [wm_active_app],eax
.done:
    pop rbx
    ret

; ----------------------------------------------------------------------------
; app_fs_find(rdi=name_ptr, esi=name_len) -> eax = slot_idx (0..15) or -1
; ----------------------------------------------------------------------------
app_fs_find:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13d,esi
    xor ebx,ebx
.lp:
    cmp ebx,APP_MAX_SLOTS
    jae .not_found
    mov edi,ebx
    call app_meta_ptr
    cmp dword [rax+AM_LANG],APP_LANG_NONE
    je .nxt
    mov rdi,r12
    mov esi,r13d
    mov rdx,rax                         ; AM_NAME == 0
    call http_slice_eq
    test eax,eax
    jnz .found
.nxt:
    inc ebx
    jmp .lp
.found:
    mov eax,ebx
    pop r13
    pop r12
    pop rbx
    ret
.not_found:
    mov eax,-1
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; app_fs_find_web(rdi=name_ptr, esi=name_len) -> rax = src_ptr (or 0), edx = len
; Used by net/http_openai.inc for GET /apps/<name>.
; ----------------------------------------------------------------------------
app_fs_find_web:
    push rbx
    call app_fs_find
    cmp eax,0
    jl .none
    mov ebx,eax
    mov edi,ebx
    call app_meta_ptr
    cmp dword [rax+AM_LANG],APP_LANG_WEB
    jne .none
    mov edx,[rax+AM_SRC_LEN]
    mov edi,ebx
    call app_src_ptr
    pop rbx
    ret
.none:
    xor eax,eax
    xor edx,edx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; app_fs_write(rdi=name_ptr, esi=name_len, rdx=code_ptr, ecx=code_len,
;              r8d=lang, r9d=open_flag) -> eax = slot_idx (0..15) or -1 on err
; Atomic hot-reload: compiles C into staging buffers first so compile errors
; NEVER corrupt an already-running app! Exact diagnostics written to app_last_err.
; ----------------------------------------------------------------------------
app_fs_write:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,48
    ; [rsp+0]  = name_ptr
    ; [rsp+8]  = name_len (u32)
    ; [rsp+16] = code_ptr
    ; [rsp+24] = code_len (u32)
    ; [rsp+28] = lang (u32)
    ; [rsp+32] = open_flag (u32)
    ; [rsp+36] = slot_idx (s32)
    ; [rsp+40] = is_new (u32)
    mov [rsp+0],rdi
    mov [rsp+8],esi
    mov [rsp+16],rdx
    mov [rsp+24],ecx
    mov [rsp+28],r8d
    mov [rsp+32],r9d
    mov byte [app_last_err],0

    ; Validate name_len (1..31) and code_len (< APP_SRC_CAP)
    test esi,esi
    jz .err_name
    cmp esi,31
    jbe .nm_ok
    mov esi,31
    mov [rsp+8],esi
.nm_ok:
    cmp ecx,APP_SRC_CAP - 1
    jb .sz_ok
    lea rsi,[k_app_err_big]
    jmp .ret_err_msg

.sz_ok:
    ; Look up existing slot or allocate first free slot
    mov rdi,[rsp+0]
    mov esi,[rsp+8]
    call app_fs_find
    mov dword [rsp+40],0
    cmp eax,0
    jge .have_slot

    ; Find free slot
    xor ebx,ebx
.find_free:
    cmp ebx,APP_MAX_SLOTS
    jae .err_full
    mov edi,ebx
    call app_meta_ptr
    cmp dword [rax+AM_LANG],APP_LANG_NONE
    je .got_free
    inc ebx
    jmp .find_free
.got_free:
    mov eax,ebx
    mov dword [rsp+40],1

.have_slot:
    mov [rsp+36],eax                    ; slot_idx
    mov ebx,eax
    mov edi,ebx
    call app_meta_ptr
    mov r12,rax                         ; meta_ptr

    ; If lang == APP_LANG_C, compile into staging buffers FIRST!
    cmp dword [rsp+28],APP_LANG_C
    jne .save_non_c

    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[app_tmp_code]
    lea rcx,[app_tmp_data]
    lea r8,[app_tmp_meta]
    lea r9,[app_last_err]
    call tiny_c_compile
    test eax,eax
    jnz .c_comp_ok

    ; Compile FAILED! Keep existing running bytecode intact if slot already had valid code!
    cmp dword [r12+AM_HAS_CODE],1
    je .c_fail_keep
    ; New or previously-broken slot: still save source & name so app_read works!
    mov rdi,r12
    mov rsi,[rsp+0]
    mov ecx,[rsp+8]
    rep movsb
    mov byte [rdi],0
    mov dword [r12+AM_LANG],APP_LANG_C
    mov dword [r12+AM_STATUS],APP_ST_ERROR
    mov ecx,[rsp+24]
    mov [r12+AM_SRC_LEN],ecx
    mov edi,ebx
    call app_src_ptr
    mov rdi,rax
    mov rsi,[rsp+16]
    mov ecx,[rsp+24]
    rep movsb
    mov byte [rdi],0
    ; Copy error into slot AM_LAST_ERR
    lea rdi,[r12+AM_LAST_ERR]
    lea rsi,[app_last_err]
    mov ecx,APP_ERR_CAP
    rep movsb
.c_fail_keep:
    mov eax,-1
    jmp .out

.c_comp_ok:
    ; Atomic commit: save name, source, bytecode, data_mem, tc_meta!
    mov rdi,r12
    mov rsi,[rsp+0]
    mov ecx,[rsp+8]
    rep movsb
    mov byte [rdi],0
    mov dword [r12+AM_LANG],APP_LANG_C
    mov dword [r12+AM_STATUS],APP_ST_READY
    mov dword [r12+AM_HAS_CODE],1
    mov byte [r12+AM_LAST_ERR],0
    mov ecx,[rsp+24]
    mov [r12+AM_SRC_LEN],ecx

    ; Copy source
    mov edi,ebx
    call app_src_ptr
    mov rdi,rax
    mov rsi,[rsp+16]
    mov ecx,[rsp+24]
    rep movsb
    mov byte [rdi],0

    ; Copy bytecode (code_len * 8 bytes)
    mov edi,ebx
    call app_code_ptr
    mov rdi,rax
    lea rsi,[app_tmp_code]
    mov ecx,[app_tmp_meta+TC_META_CODE_LEN]
    rep movsq

    ; Copy initialized 32 KiB data_mem
    mov edi,ebx
    call app_data_ptr
    mov rdi,rax
    lea rsi,[app_tmp_data]
    mov ecx,APP_DATA_CAP / 8
    rep movsq

    ; Copy tc_meta (64 bytes)
    lea rdi,[r12+AM_TC_META]
    lea rsi,[app_tmp_meta]
    mov ecx,8
    rep movsq

    ; Execute on_init() if defined!
    mov ecx,[r12+AM_TC_META+TC_META_PC_INIT]
    cmp ecx,0
    jl .c_after_init
    mov edi,ebx
    call app_code_ptr
    mov r13,rax
    mov edi,ebx
    call app_data_ptr
    mov rdi,r13
    mov rsi,rax
    lea rdx,[r12+AM_TC_META]
    mov ecx,[r12+AM_TC_META+TC_META_PC_INIT]
    xor r8d,r8d
    xor r9d,r9d
    call tiny_c_exec
    test edx,edx
    jz .c_after_init
    ; on_init faulted -> mark fault & copy message
    mov dword [r12+AM_STATUS],APP_ST_FAULT
    lea rdi,[r12+AM_LAST_ERR]
    lea rsi,[tc_vm_err]
    mov ecx,APP_ERR_CAP
    rep movsb
    lea rdi,[app_last_err]
    lea rsi,[tc_vm_err]
    mov ecx,APP_ERR_CAP
    rep movsb

.c_after_init:
    ; Live hot-reload! If open_flag != 0 OR this slot is currently wm_active_app
    ; (and TUI is active!), switch/keep MODE_APP_LIVE and immediately redraw!
    cmp byte [tui_active],0
    je .ok_slot
    cmp dword [rsp+32],0
    jne .hot_open
    cmp ebx,[wm_active_app]
    jne .ok_slot
    cmp byte [wm_right_mode],WM_MODE_APP
    jne .ok_slot
.hot_open:
    mov [wm_active_app],ebx
    mov byte [wm_right_mode],WM_MODE_APP
    call wm_draw_topbar
    call wm_render_right_pane
    jmp .ok_slot

.save_non_c:
    ; Web (or reserved ASM) app: store name + source directly
    mov rdi,r12
    mov rsi,[rsp+0]
    mov ecx,[rsp+8]
    rep movsb
    mov byte [rdi],0
    mov eax,[rsp+28]
    mov [r12+AM_LANG],eax
    mov dword [r12+AM_STATUS],APP_ST_READY
    mov dword [r12+AM_HAS_CODE],0
    mov byte [r12+AM_LAST_ERR],0
    mov ecx,[rsp+24]
    mov [r12+AM_SRC_LEN],ecx
    mov edi,ebx
    call app_src_ptr
    mov rdi,rax
    mov rsi,[rsp+16]
    mov ecx,[rsp+24]
    rep movsb
    mov byte [rdi],0
    ; Refresh launcher if currently open
    cmp byte [tui_active],0
    je .ok_slot
    cmp byte [wm_right_mode],WM_MODE_APPS
    jne .ok_slot
    call wm_render_right_pane

.ok_slot:
    mov eax,ebx
    jmp .out

.err_name:
    lea rsi,[k_app_err_name]
    jmp .ret_err_msg
.err_full:
    lea rsi,[k_app_err_full]
.ret_err_msg:
    lea rdi,[app_last_err]
    lea r14,[rdi+APP_ERR_CAP-2]
    call tc_append_z
    mov byte [rdi],0
    mov eax,-1

.out:
    add rsp,48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; app_fs_run_cb(edi=slot_idx, esi=meta_pc_off, edx=arg0, ecx=has_arg0) -> eax=1/0
; Safely executes one callback (on_draw / on_key / on_tick) on slot_idx.
; ----------------------------------------------------------------------------
app_fs_run_cb:
    push rbx
    push r12
    push r13
    push r14
    push r15
    cmp edi,0
    jl .no
    cmp edi,APP_MAX_SLOTS
    jae .no
    mov ebx,edi                         ; slot_idx
    mov r12d,esi                        ; meta_pc_off
    mov r13d,edx                        ; arg0
    mov r14d,ecx                        ; has_arg0

    call app_meta_ptr
    mov r15,rax                         ; meta_ptr
    cmp dword [r15+AM_LANG],APP_LANG_C
    jne .no
    cmp dword [r15+AM_HAS_CODE],1
    jne .no
    cmp dword [r15+AM_STATUS],APP_ST_FAULT
    je .no

    mov ecx,[r15+AM_TC_META+r12]
    cmp ecx,0
    jl .ok                              ; optional callback absent -> ok

    push rcx
    mov edi,ebx
    call app_code_ptr
    push rax
    mov edi,ebx
    call app_data_ptr
    mov rsi,rax
    pop rdi                             ; code_ptr
    pop rcx                             ; entry_pc
    lea rdx,[r15+AM_TC_META]
    mov r8d,r13d
    mov r9d,r14d
    call tiny_c_exec
    test edx,edx
    jz .ok

    ; Runtime fault trapped safely! Never crash OS; record error & show red banner!
    mov dword [r15+AM_STATUS],APP_ST_FAULT
    lea rdi,[r15+AM_LAST_ERR]
    lea rsi,[tc_vm_err]
    mov ecx,APP_ERR_CAP
    rep movsb
    xor eax,eax
    jmp .out
.ok:
    mov eax,1
    jmp .out
.no:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Convenience dispatchers for WM:
;   app_fs_dispatch_draw(edi=slot_idx)
;   app_fs_dispatch_key(edi=slot_idx, esi=key)
;   app_fs_dispatch_tick(edi=slot_idx)
;   app_fs_dispatch_mouse(edi=slot_idx, esi=buttons)
; ----------------------------------------------------------------------------
app_fs_dispatch_draw:
    push rbx
    mov ebx,edi
    mov esi,TC_META_PC_DRAW
    xor edx,edx
    xor ecx,ecx
    call app_fs_run_cb
    pop rbx
    ret

app_fs_dispatch_key:
    push rbx
    mov ebx,edi
    mov edx,esi                         ; arg0 = key
    mov esi,TC_META_PC_KEY
    mov ecx,1                           ; has_arg0 = 1
    call app_fs_run_cb
    mov edi,ebx
    call wm_render_right_pane
    pop rbx
    ret

app_fs_dispatch_mouse:
    push rbx
    mov ebx,edi
    mov edx,esi                         ; arg0 = buttons now
    mov esi,TC_META_PC_MOUSE
    mov ecx,1                           ; has_arg0 = 1
    call app_fs_run_cb
    mov edi,ebx
    call wm_render_right_pane
    pop rbx
    ret

app_fs_dispatch_tick:
    push rbx
    mov ebx,edi
    call app_meta_ptr
    cmp dword [rax+AM_LANG],APP_LANG_C
    jne .done
    cmp dword [rax+AM_HAS_CODE],1
    jne .done
    cmp dword [rax+AM_STATUS],APP_ST_READY
    jne .done
    cmp dword [rax+AM_TC_META+TC_META_PC_TICK],0
    jl .done
    mov edi,ebx
    mov esi,TC_META_PC_TICK
    xor edx,edx
    xor ecx,ecx
    call app_fs_run_cb
    mov edi,ebx
    call app_fs_dispatch_draw
.done:
    pop rbx
    ret
