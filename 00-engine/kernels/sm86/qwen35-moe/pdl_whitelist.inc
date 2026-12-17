; Single source of truth for the SM120 decode kernels carrying D8_ACQBULK
; (shared by host_pdl.inc and baremetal/m5/m5_device.asm).
    dq k_gemv_q8_dp4a_k2048_l1
%ifndef NO_D7_K4096_OCC
    dq k_gemv_q8_dp4a_k4096_2w_l2
%endif
%ifndef NO_D8_ROUTER_FAST
    dq k_router_norm_bf16_c130
%ifndef NO_D7_MOE_Q5K_DP4A
    dq k_moe_down_q5k_q8_shared_2w_ef
%endif
%endif
%ifndef NO_D7_MOE_Q5K_DP4A
%ifndef NO_D7_ROUTER_IN_MOE_GU
    dq k_moe_gu_q8out_rank
%endif
%endif
    dq k_delta128_conv4_smem
%ifndef NO_D8_DELTA_HEADNORM
    dq k_delta128_conv4_smem_norm
%endif
    dq k_rmsnorm_swiglu_heads_q8_1_cs
%ifndef NO_D7_NORM_L2EL
    dq k_norm_quant256_l2el
%endif
%ifndef NO_D8_QKNORM_IN_ATTN
    dq k_attn_gate_256_half_q8_1_qk
%endif
