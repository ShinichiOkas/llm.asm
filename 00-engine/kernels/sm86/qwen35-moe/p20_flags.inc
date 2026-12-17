; P20 prefill bisect flags (SM120 builds; no effect on SM86 bytes). Each cut has its
; own -DNO_P20_* flag; these two drop groups of them:
;   -DNO_P20_IMMA_FUSE  NO_P20_AB_FUSE + NO_P20_SHARED_GU + NO_P20_IMMA_64X64
;   -DNO_P20            every P20 cut
%ifdef NO_P20
%define NO_P20_MOE_UNROLL
%define NO_P20_RMS_QUANT
%define NO_P20_IMMA_FUSE
%define NO_P20_ROUTER_F16
%define NO_P20_BUCKET_DELTA
%endif
%ifdef NO_P20_IMMA_FUSE
%define NO_P20_AB_FUSE
%define NO_P20_SHARED_GU
%define NO_P20_IMMA_64X64
%endif
; P21 prefill bisect flags (SM120 builds; no effect on SM86 bytes). Each cut has its
; own -DNO_P21_* flag; -DNO_P21 drops all of them.
;   -DNO_P21_MOE_FP16X   FP16 activations into and out of the grouped MoE HMMA GEMMs
;   -DNO_P21_ROUTER_F16X FP16 activations into the FP16-weight router GEMM
;   -DNO_P21_IMMA_MULTI  one Q8_0 IMMA launch for qkv | gate | alpha | beta and q | k | v
%ifdef NO_P21
%define NO_P21_MOE_FP16X
%define NO_P21_ROUTER_F16X
%define NO_P21_IMMA_MULTI
%endif
; The FP16 activation copy comes from the fused norm; the FP16X MoE kernels are built
; on the two-chunk k-loop and the router reads its FP16 weight copy.
%ifdef NO_P20_RMS_QUANT
%define NO_P21_MOE_FP16X
%define NO_P21_ROUTER_F16X
%endif
%ifdef P20_MOE_UNROLL
%define NO_P21_MOE_FP16X
%endif
%ifdef NO_MOE_Q4K_128
%define NO_P21_MOE_FP16X
%endif
%ifdef NO_MOE_Q5K_128
%define NO_P21_MOE_FP16X
%endif
%ifdef NO_P20_ROUTER_F16
%define NO_P21_ROUTER_F16X
%endif
%ifndef NO_P21_MOE_FP16X
%define P21_XF16
%elifndef NO_P21_ROUTER_F16X
%define P21_XF16
%endif
; P22 prefill bisect flags (SM120 builds; no effect on SM86 bytes). Each cut has its
; own -DNO_P22_* flag; -DNO_P22 drops all of them and reproduces the P21 SM120 .rodata.
;   -DNO_P22_MOE_SMEM5   FP16X grouped MoE: one B tile + a 16 B CTA record (0x2880
;                        shared, 5 CTAs/SM in the 64 KiB carveout), Q5_K/Q4_K down on cfg 17
;   -DNO_P22_MOE_SCALE   FP16X grouped MoE: sub-block select predicate set once per
;                        chunk pair, scale math interleaved with the nibble unpack
;   -DNO_P22_SHARED_NOSK shared down on one CTA per tile (k_gemm_imma_64x128_sig_q8_0)
;                        and an N-way split-K reduce in k_gemm_imma_64x128_sk_q8_0
;   -DNO_P22_FLASH_PF    k_flash256_half_pf (next K/V tile loaded during this one)
;   -DNO_P22_BUCKET_FUSE router top-k and bucket counts in one QMD, lean bucket p3,
;                        k_delta_chunk_prep at 3 CTAs/SM
; Opt-in (silicon A/B only):
;   -DP22_MOE_CFG21      SM_CONFIG 21 (80 KiB, not a documented SM120 carveout) for both
;                        FP16X MoE GEMMs
;   -DP22_MOE_DN_CFG26   keep the FP16X down GEMM on the 100 KiB carveout
;   -DP22_SHARED_GU_SK4  split the shared Gate | Up GEMM in 4 instead of 2
;   -DP22_SSM_SK4        split ssm_out and attn_output in 4 (16 MiB sk_part)
%ifdef NO_P22
%define NO_P22_MOE_SMEM5
%define NO_P22_MOE_SCALE
%define NO_P22_SHARED_NOSK
%define NO_P22_FLASH_PF
%define NO_P22_BUCKET_FUSE
%endif
%ifdef NO_P21_MOE_FP16X
%define NO_P22_MOE_SMEM5
%define NO_P22_MOE_SCALE
%endif
%ifdef NO_IMMA_SK
%define NO_P22_SHARED_NOSK
%endif
%ifdef SASS_SM120
%ifndef NO_P22_SHARED_NOSK
%ifndef NO_P22_SHARED_GU_SK4
%ifndef P22_SHARED_GU_SK4
%define P22_SHARED_GU_SK4
%endif
%endif
%endif
%endif
%ifdef NO_P22_SHARED_NOSK
%undef P22_SHARED_GU_SK4
%undef P22_SSM_SK4
%endif
; P23 prefill bisect flags (SM120 builds; no effect on SM86 bytes). Each cut has its
; own -DNO_P23_* flag; -DNO_P23 drops all of them and reproduces the P22 SM120 .rodata.
;   -DNO_P23_L2_POLICIES   plain LDGs on an L2::evict_first descriptor (UR8:UR9, set
;                          at every kernel entry) with L1 evict-first, MoE X on
;                          L2::evict_last (UR4:UR5); also restores the P22 MoE
;                          defaults (two B tiles, Q5_K/Q4_K down on cfg 17)
;   -DNO_P23_RMS_SWIGLU_Q8 k_rmsnorm_swiglu_heads_q8_batch: the gated head norm also
;                          packs ssm_out's Q8_0 input (no k_quant_q8_batch)
;   -DNO_P23_ROUTER_NOSK   k_gemm_f16wx_hmma_router: router without split-K plus the
;                          shared-expert gate row in the same launch
;   -DNO_P23_FLASH_4W      k_flash256_half_4w: four query tiles per CTA share each
;                          K/V tile through shared memory
%ifdef NO_P23
%define NO_P23_L2_POLICIES
%define NO_P23_RMS_SWIGLU_Q8
%define NO_P23_ROUTER_NOSK
%define NO_P23_FLASH_4W
%endif
%ifdef SASS_SM120
%ifndef NO_P23_L2_POLICIES
%define SASS_SM120_L2POL
; measured fastest with the L2 policies on the RTX 5090 (19,324 tok/s)
%ifndef NO_P22_MOE_SMEM5
%define NO_P22_MOE_SMEM5
%endif
%ifndef P22_MOE_DN_CFG26
%define P22_MOE_DN_CFG26
%endif
%endif
%endif
; The router cut reads the FP16 weight copy and sx_norm_f16 (P21_ROUTER_F16X).
%ifdef NO_P21_ROUTER_F16X
%define NO_P23_ROUTER_NOSK
%endif
; Shared by the Linux host (host_device.asm) and the M5 bare-metal device layer.
; Decode attention switches to split-K stripes at this position.
%define STRIPE_POSITION 512
; The decode graph is rebuilt for long context at this position. SM120 rebuilds where
; the stripes start, so MTP verify and single-token decode pick the same attention
; kernel; SM86 keeps 1024 (not measured there).
%ifdef SASS_SM120
%define DECODE_LONG_POSITION STRIPE_POSITION
%else
%define DECODE_LONG_POSITION 1024
%endif
