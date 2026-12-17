; ============================================================================
; os/tiny_c_state.inc - BSS State for Pure-NASM Standard-C Compiler & VM
; Included by both state.inc (UEFI Ring 0) and tests/native_tiny_c.asm (Linux).
; ============================================================================

; Compiler transient scratch state (used only during tiny_c_compile)
tc_src_ptr:     resq 1
tc_src_end:     resq 1
tc_src_cur:     resq 1
tc_code_buf:    resq 1
tc_data_buf:    resq 1
tc_meta_out:    resq 1
tc_err_out:     resq 1
tc_err_rsp:     resq 1
tc_ival:        resq 1
tc_code_len:    resd 1
tc_data_end:    resd 1
tc_line:        resd 1
tc_tok:         resd 1
tc_had_err:     resd 1
tc_depth:       resd 1
tc_expr_ty:     resd 1
tc_is_lval:     resd 1
tc_expr_dim2:   resd 1
tc_def_cnt:     resd 1
tc_glob_cnt:    resd 1
tc_loc_cnt:     resd 1
tc_func_cnt:    resd 1
tc_loop_sp:     resd 1
tc_cur_loc_off: resd 1
tc_max_loc_off: resd 1
tc_cur_ret_ty:  resd 1
tc_sw_case_cnt: resd 1
tc_sw_def_pc:   resd 1
tc_sw_active:   resd 1
tc_pad0:        resd 1
tc_ident:       resb 36
tc_saved_id:    resb 36

; Symbol tables (compiler scratch)
; #define entry (40 bytes): name[32], val(dq)
tc_defs:        resb 64 * 40
; Global/Local entry (48 bytes): name[32], off(dd), ty(dd), size(dd), dim2(dd)
tc_globs:       resb 128 * 48
tc_locs:        resb 64 * 48
; Function entry (56 bytes): name[32], pc(dd), nparams(dd), ret_ty(dd), patch_head(dd), first_line(dd), flags(dd)
tc_funcs:       resb 64 * 56
; Loop/switch stack entry (24 bytes): is_sw(dd), brk_head(dd), cont_head(dd), cont_pc(dd), sw_off(dd), pad(dd)
tc_loops:       resb 16 * 24
; Switch case table (128 entries * 16 bytes: val(dq), pc(dd), sw_depth(dd))
tc_cases:       resb 128 * 16

; VM runtime scratch state (used during tiny_c_exec, naturally 8-byte aligned)
tc_eval_stk:    resq 512
; Call frame: ret_pc(dd), prev_fp(dd), prev_lsp(dd), pad(dd) = 16 bytes
tc_call_stk:    resb 64 * 16
tc_sys_args:    resq 8
tc_vm_meta:     resq 1
tc_vm_data_end: resd 1
tc_vm_code_len: resd 1
tc_vm_fault:    resd 1
tc_vm_pad:      resd 1
tc_vm_err:      resb 128
