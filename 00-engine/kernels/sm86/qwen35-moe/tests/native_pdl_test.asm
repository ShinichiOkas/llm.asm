; Host shared-library harness for testing the real host_pdl.inc::bake_dec_pdl.
bits 64
default rel

%define SASS_SM120 1
%define QMD5_MAX_POOLS 3

section .bss
alignb 64
global pdl_test_dec_pool, pdl_test_dec_tot_cnt, pdl_test_dec_fwd_cnt
global pdl_test_program, pdl_test_qmd_host, pdl_test_v5_pool
pdl_test_dec_pool:
dec_pool:       resq 1
pdl_test_dec_tot_cnt:
dec_tot_cnt:    resq 1
pdl_test_dec_fwd_cnt:
dec_fwd_cnt:    resq 1
pdl_test_program:
program:        resq 1
alignb 64
pdl_test_qmd_host:
qmd_host:       resb 16 * 1024
alignb 64
pdl_test_v5_pool:
v5_pool:        resb 16 * 1024

section .rodata
align 16
global pdl_test_sass_begin, pdl_test_syms
pdl_test_sass_begin:
sass_begin:
k_gemv_q8_dp4a_k2048_l1:         dq 0
k_gemv_q8_dp4a_k4096_2w_l2:      dq 0
k_router_norm_bf16_c130:         dq 0
k_moe_down_q5k_q8_shared_2w_ef:  dq 0
k_moe_gu_q8out_rank:             dq 0
k_delta128_conv4_smem:           dq 0
k_delta128_conv4_smem_norm:      dq 0
k_rmsnorm_swiglu_heads_q8_1_cs:  dq 0
k_norm_quant256_l2el:            dq 0
k_attn_gate_256_half_q8_1_qk:    dq 0
k_non_whitelisted:               dq 0

section .data.rel.ro
align 8
pdl_test_syms:
    dq k_gemv_q8_dp4a_k2048_l1
    dq k_gemv_q8_dp4a_k4096_2w_l2
    dq k_router_norm_bf16_c130
    dq k_moe_down_q5k_q8_shared_2w_ef
    dq k_moe_gu_q8out_rank
    dq k_delta128_conv4_smem
    dq k_delta128_conv4_smem_norm
    dq k_rmsnorm_swiglu_heads_q8_1_cs
    dq k_norm_quant256_l2el
    dq k_attn_gate_256_half_q8_1_qk
    dq k_non_whitelisted

section .text
; qmd5_delta(rdi = dec_pool) -> rax = v5_pool - dec_pool
qmd5_delta:
    lea rax,[rel v5_pool]
    sub rax,rdi
    ret

%include "host_pdl.inc"

global pdl_test_run
pdl_test_run:
    jmp bake_dec_pdl
