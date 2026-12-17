%ifdef SASS_SM120_L2POL
; Restore plain S_LDG_E* for the decode pack below: every decode kernel explicitly names
; WLDG_* (L2EF) vs XLDG_* (L2EL), so plain loads on state/scratch/history must not evict L2.
%unmacro S_LDG_E_S8 4-5
%unmacro S_LDG_E_U16 4-5
%unmacro S_LDG_E 4-5
%unmacro S_LDG_E_64 4-5
%unmacro S_LDG_E_128 4-5
%macro S_LDG_E_S8 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (S_URZ << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c1e1300 | (%4))
%endmacro
%macro S_LDG_E_U16 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (S_URZ << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c1e1500 | (%4))
%endmacro
%macro S_LDG_E 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (S_URZ << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c1e1900 | (%4))
%endmacro
%macro S_LDG_E_64 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (S_URZ << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c1e1b00 | (%4))
%endmacro
%macro S_LDG_E_128 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (S_URZ << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c1e1d00 | (%4))
%endmacro
%endif

%ifndef D6_LMHEAD_LTC256
%ifndef NO_D6_LMHEAD_LTC256
%define NO_D6_LMHEAD_LTC256
%endif
%endif
; D6 load/store selectors. Each D6 cut names its loads through these, so a -DNO_D6_*
; build emits the D5 bytes for that cut.
; Cut 1 (-DNO_D6_L2_PIN): decode weights read with L2::evict_first (W*), activations,
; KV cache and the delta state with L2::evict_last (X*); D6_L2_INIT sets the policies.
; Cut 1b (-DNO_D6_Q8_LDG256, needs Cut 1): planar Q8_0 GEMV rows as one 256-bit load
; per lane (LDG.E.EF.EFL2.LTC256B.256) instead of two 128-bit loads.
%macro D6_NO_OP 0-*
%endmacro
%ifndef NO_D6_L2_PIN
%ifdef SASS_SM120_L2POL
%define D6_L2_INIT                  D6_NO_OP
%else
%define D6_L2_INIT                  S_INIT_L2_POLICIES
%endif
%define WLDG_E                      S_LDG_E_L2EF
%define WLDG_E_U16                  S_LDG_E_U16_L2EF
%define WLDG_E_S8                   S_LDG_E_S8_L2EF
%define WLDG_E_64                   S_LDG_E_64_L2EF
%define WLDG_E_128                  S_LDG_E_128_L2EF
%define XLDG_E                      S_LDG_E_L2EL
%define XLDG_E_64                   S_LDG_E_64_L2EL
%define XLDG_E_128                  S_LDG_E_128_L2EL
%define XLDG_E_128_STRONG_GPU       S_LDG_E_128_STRONG_GPU_L2EL
%define XSTG_E                      S_STG_E_L2EL
%define XSTG_E_64                   S_STG_E_64_L2EL
%define XSTG_E_128                  S_STG_E_128_L2EL
%else
%define D6_L2_INIT                  D6_NO_OP
%define WLDG_E                      S_LDG_E
%define WLDG_E_U16                  S_LDG_E_U16
%define WLDG_E_S8                   S_LDG_E_S8
%define WLDG_E_64                   S_LDG_E_64
%define WLDG_E_128                  S_LDG_E_128
%define XLDG_E                      S_LDG_E
%define XLDG_E_64                   S_LDG_E_64
%define XLDG_E_128                  S_LDG_E_128
%define XLDG_E_128_STRONG_GPU       S_LDG_E_128_STRONG_GPU
%define XSTG_E                      S_STG_E
%define XSTG_E_64                   S_STG_E_64
%define XSTG_E_128                  S_STG_E_128
%define NO_D6_Q8_LDG256
%endif
; Cut 2 (-DNO_D6_ROUTER_STGREL): the router's rank fold runs one release fence per CTA
; (thread 0's warp, after it stores both logits) instead of one per warp.
%ifndef NO_D6_ROUTER_STGREL
%define D6_ROUTER_REL 1
%else
%define D6_ROUTER_REL 0
%endif
; Cut 4 (-DNO_D6_MOE_GU_LTC256, needs Cut 1): MoE gate/up weights add L1::evict_first
; and the L2 256-byte prefetch (LDG.E.EF.LTC256B, Q4_K experts) and read the shared
; expert's Q8_0 rows with one 256-bit load per lane.
%ifdef NO_D6_L2_PIN
%define NO_D6_MOE_GU_LTC256
%endif
%ifndef NO_D6_MOE_GU_LTC256
%define GU_LDG_E                    S_LDG_E_EF256
%define GU_LDG_E_U16                S_LDG_E_U16_EF256
%define GU_LDG_E_128                S_LDG_E_128_EF256
%macro D6_GU_Q8_W32 5
    S_LDG_E_256_EFL2    %1, %2, %3, %4, %5
%endmacro
%else
%define GU_LDG_E                    WLDG_E
%define GU_LDG_E_U16                WLDG_E_U16
%define GU_LDG_E_128                WLDG_E_128
%macro D6_GU_Q8_W32 5
    WLDG_E_128          %1, %3, %4, %5
    WLDG_E_128          %2, %3, (%4) + 16, %5
%endmacro
%endif
; Cut 5 (-DNO_D6_LMHEAD_LTC256, needs Cut 1): the greedy Q6_K LM head's weight loads add
; L1::evict_first and the L2 256-byte prefetch (LDG.E.EF.LTC256B.U16 / .S8).
%ifdef NO_D6_L2_PIN
%define NO_D6_LMHEAD_LTC256
%endif
%ifndef NO_D6_LMHEAD_LTC256
%define D6_LM_LDG_U16               S_LDG_E_U16_EF256
%define D6_LM_LDG_S8                S_LDG_E_S8_EF256
%else
%define D6_LM_LDG_U16               WLDG_E_U16
%define D6_LM_LDG_S8                WLDG_E_S8
%endif
; D6_Q8_W32 Rlo, Rhi, Ra, imm, ctrl: one lane's 32 planar Q8_0 bytes at Ra + imm.
%ifndef NO_D6_Q8_LDG256
%macro D6_Q8_W32 5
    S_LDG_E_256_EFL2    %1, %2, %3, %4, %5
%endmacro
%else
%macro D6_Q8_W32 5
    WLDG_E_128          %1, %3, %4, %5
    WLDG_E_128          %2, %3, (%4) + 16, %5
%endmacro
%endif


; D8 load selectors (L1::evict_first forms; with -DNO_D6_L2_PIN the D6 fallbacks).
%ifndef NO_D6_L2_PIN
%macro D8_LDG_E_64_EF256 4-5 PRED_PT
    S_LDG_POL 0x000000000c0e1b30, 8, %1, %2, %3, %4, %5     ; LDG.E.EF.LTC256B.64 desc[UR8]
%endmacro
%macro D8_LDG_E_64_EF 4-5 PRED_PT
    S_LDG_POL 0x000000000c0e1b00, 8, %1, %2, %3, %4, %5     ; LDG.E.EF.64 desc[UR8]
%endmacro
%macro D8_LDG_E_128_EF 4-5 PRED_PT
    S_LDG_POL 0x000000000c0e1d00, 8, %1, %2, %3, %4, %5     ; LDG.E.EF.128 desc[UR8]
%endmacro
%else
%define D8_LDG_E_64_EF256           WLDG_E_64
%define D8_LDG_E_64_EF              WLDG_E_64
%define D8_LDG_E_128_EF             WLDG_E_128
%endif


%ifndef NO_D8_PDL
%define D8_PREEXIT S_PREEXIT
%define D8_ACQBULK S_ACQBULK
%else
%define D8_PREEXIT D6_NO_OP
%define D8_ACQBULK D6_NO_OP
%endif

; ============================================================================
; [GHI] D2 decode pack (SM120 only). Every kernel below is bisect-toggleable from
; host_graph.asm via -DNO_D2_*; with every flag set the decode graph is the 151b7e6 one.
; ============================================================================

; ============================================================================
; D2 Cut 4: k_router_gemv2048_rank   (-DNO_D2_ROUTER)
; k_router_gemv2048 (bit-identical per-row math, reduction tree and grid) with
; k_router_rank256 folded in behind a one-shot global CTA counter: the last CTA
; to finish ranks the 256 logits (max value, lowest id on ties: the rank256
; order) and writes sids[0..7] / sprob[0..7] (raw logits; the GU QMD normalizes).
; x (sx_norm, written by the previous QMD) and the sroute read-back are L2 reads.
;   grid = (M0 + 1, 1, 1), block = 256, regs = 48, shmem = 0x400
;   c0[0x160] u64 w0_va   c0[0x168] u64 x_va   c0[0x170] u64 y0_va (sroute)
;   c0[0x178] u32 M0 (256, also the counter limit)  c0[0x17c] u32 K (2048)
;   c0[0x188] u64 w1_va (SROUTER)  c0[0x190] u64 y1_va (ssroute)
;   c0[0x198] u64 sids_va  c0[0x1a0] u64 sprob_va  c0[0x1a8] u64 ctr_va (self-resetting)
; D2 Cut 5b: k_router_norm_gemv2048_rank   (-DNO_D2_NORMFOLD)
; Same, but it also replaces the layer's post-attention k_norm_quant256 QMD: every
; CTA normalizes sx itself (k_norm_quant256's op order, so bit-identical) and CTA 0
; stores sx_norm (c0[0x168]) and its Q8_1 copy for the gate/up QMDs.
;   c0[0x1b0] u64 sx_va  c0[0x1b8] u64 norm_w_va  c0[0x1c0] f32 eps  c0[0x1c4] f32 inv_dim
;   c0[0x1c8] u64 imma_q_va  c0[0x1d0] u64 imma_sc_va   (regs = 58)
; ============================================================================
%macro RTR_PICK 6
    ; (%1 v, %2 id) = better((%1, %2), (%3 v, %4 id)): larger value, lower id on equal.
    ; Value and id always move together. %5, %6 = scratch. Clobbers P0..P2.
    S_FSETP_R           CMP_GT, P0, %3, %1, CTRL_ALU(1)
    S_FSETP_R           CMP_EQ, P1, %3, %1, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P2, %4, %2, CTRL_ALU(5)
    S_FSEL_R            %5, %3, %1, P2, CTRL_ALU(1)
    S_SEL_R             %6, %4, %2, P2, CTRL_ALU(5)
    S_FSEL_R            %5, %5, %1, P1, CTRL_ALU(1)
    S_SEL_R             %6, %6, %2, P1, CTRL_ALU(5)
    S_FSEL_R            %1, %3, %5, P0, CTRL_ALU(1)
    S_SEL_R             %2, %4, %6, P0, CTRL_ALU(5)
%endmacro

%macro ROUTER_RANK 2
KERNEL %1
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0 R4, 0x160, CTRL_ALU(1)
    S_MOV_C0 R5, 0x164, CTRL_ALU(1)
    S_MOV_C0 R8, 0x168, CTRL_ALU(1)
    S_MOV_C0 R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0 R10, 0x170, CTRL_ALU(1)
    S_MOV_C0 R11, 0x174, CTRL_ALU(1)
    S_MOV_C0 R2, 0x178, CTRL_ALU(6)
    S_ISETP_U32_R CMP_EQ, P3, R1, R2, CTRL_WAIT_YLD(2, 13)
    S_IMAD_WIDE_U32_I R4, R1, 8192, R4, CTRL_ALU(1), PRED_NP3
    S_IMAD_WIDE_U32_I R10, R1, 4, R10, CTRL_ALU(1), PRED_NP3
    S_MOV_C0 R4, 0x188, CTRL_ALU(1), PRED_P3
    S_MOV_C0 R5, 0x18c, CTRL_ALU(1), PRED_P3
    S_MOV_C0 R10, 0x190, CTRL_ALU(1), PRED_P3
    S_MOV_C0 R11, 0x194, CTRL_ALU(6), PRED_P3
    S_IMAD_WIDE_U32_I R4, R0, 16, R4, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I R8, R0, 16, R8, CTRL_ALU(6)
    S_LDG_E_128 R16, R4, 0, CTRL_WR(0, 1)
    S_LDG_E_128 R20, R4, 4096, CTRL_WR(1, 1)
%if %2
    ; NormFold: x = sx (raw residual) and the post-attention norm weight. ss, inv_rms and
    ; x*inv*w follow k_norm_quant256's dim == 2048 path op for op (same lanes, same tree),
    ; so the normalized x below is bit-identical to the sx_norm that kernel would store.
    S_MOV_C0 R8, 0x1b0, CTRL_ALU(1)                         ; sx_va
    S_MOV_C0 R9, 0x1b4, CTRL_ALU(1)
    S_MOV_C0 R40, 0x1b8, CTRL_ALU(1)                        ; norm_w_va
    S_MOV_C0 R41, 0x1bc, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R8, R0, 16, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R40, R0, 16, R40, CTRL_ALU(6)
%endif
    S_LDG_E_128_STRONG_GPU R24, R8, 0, CTRL_WR(2, 1)
    S_LDG_E_128_STRONG_GPU R28, R8, 4096, CTRL_WR(3, 1)
%if %2
    S_LDG_E_128 R32, R40, 0, CTRL_WR(4, 1)
    S_LDG_E_128 R36, R40, 4096, CTRL_WR(4, 1)
%endif
    S_SHF_R_U32_I R3, R0, 5, CTRL_ALU(1)
    S_LOP3_I R2, R0, 31, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R3, R3, 2, CTRL_ALU(1)
    S_ISETP_U32_I CMP_EQ, P5, R2, 0, CTRL_YLD(13)           ; P5 = lane 0 (kept to the end)
    S_ISETP_U32_I CMP_EQ, P4, R0, 0, CTRL_YLD(13)           ; P4 = tid 0 (kept to the end)
%if %2
    S_ISETP_U32_I CMP_EQ, P6, R1, 0, CTRL_YLD(13)           ; P6 = CTA 0 publishes sx_norm
    S_FMUL_R R12, R24, R24, CTRL_WAIT(4, 1)
    S_FMUL_R R13, R25, R25, CTRL_ALU(4)
    S_FFMA_R R12, R26, R26, R12, CTRL_ALU(1)
    S_FFMA_R R13, R27, R27, R13, CTRL_ALU(4)
    S_FFMA_R R12, R28, R28, R12, CTRL_WAIT(8, 1)
    S_FFMA_R R13, R29, R29, R13, CTRL_ALU(4)
    S_FFMA_R R12, R30, R30, R12, CTRL_ALU(1)
    S_FFMA_R R13, R31, R31, R13, CTRL_ALU(4)
    S_FADD_R R12, R12, R13, CTRL_ALU(6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R13, R12, _d, CTRL_WR(0, 4)
        S_FADD_R R12, R12, R13, CTRL_WAIT(1, 6)
        %assign _d (_d>>1)
    %endrep
    S_STS R3, 0x80, R12, CTRL_RD(5, 2), PRED_P5
    S_BAR_SYNC CTRL_WAIT(32, 6)
    S_MOV_C0 R14, 0x1c0, CTRL_ALU(1)                        ; eps
    S_MOV_C0 R15, 0x1c4, CTRL_ALU(1)                        ; inv_dim
    S_LDS_128 R44, RZ, 0x80, CTRL_WR(0, 4)
    S_FADD_R R12, R44, R45, CTRL_WAIT(1, 1)
    S_FADD_R R13, R46, R47, CTRL_ALU(4)
    S_LDS_128 R44, RZ, 0x90, CTRL_WR(0, 1)
    S_FADD_R R12, R12, R13, CTRL_ALU(4)
    S_FADD_R R13, R44, R45, CTRL_WAIT(1, 1)
    S_FADD_R R2, R46, R47, CTRL_ALU(4)
    S_FADD_R R13, R13, R2, CTRL_ALU(4)
    S_FADD_R R12, R12, R13, CTRL_ALU(4)
    S_FFMA_R R12, R12, R15, R14, CTRL_ALU(6)
    S_MUFU MUFU_RSQ, R12, R12, CTRL_WR(0, 4)
    S_FMUL_R R24, R24, R12, CTRL_WAIT(17, 1)                ; bar 0 (rsq) + bar 4 (norm w)
    S_FMUL_R R25, R25, R12, CTRL_ALU(1)
    S_FMUL_R R26, R26, R12, CTRL_ALU(1)
    S_FMUL_R R27, R27, R12, CTRL_ALU(1)
    S_FMUL_R R28, R28, R12, CTRL_ALU(1)
    S_FMUL_R R29, R29, R12, CTRL_ALU(1)
    S_FMUL_R R30, R30, R12, CTRL_ALU(1)
    S_FMUL_R R31, R31, R12, CTRL_ALU(4)
    S_FMUL_R R24, R24, R32, CTRL_ALU(1)
    S_FMUL_R R25, R25, R33, CTRL_ALU(1)
    S_FMUL_R R26, R26, R34, CTRL_ALU(1)
    S_FMUL_R R27, R27, R35, CTRL_ALU(1)
    S_FMUL_R R28, R28, R36, CTRL_ALU(1)
    S_FMUL_R R29, R29, R37, CTRL_ALU(1)
    S_FMUL_R R30, R30, R38, CTRL_ALU(1)
    S_FMUL_R R31, R31, R39, CTRL_ALU(4)
    %assign _j 0
    %rep 8
        S_MOV_R (48+_j), (24+_j), CTRL_ALU(1)               ; kept for CTA 0's Q8_1 pass
        %assign _j _j+1
    %endrep
    S_FMUL_R R12, R16, R24, CTRL_WAIT(1, 1)                 ; bar 0 = W lo
%else
    S_FMUL_R R12, R16, R24, CTRL_WAIT(5, 1)
%endif
    S_FMUL_R R13, R17, R25, CTRL_ALU(1)
    S_FMUL_R R14, R18, R26, CTRL_ALU(1)
    S_FMUL_R R15, R19, R27, CTRL_ALU(4)
%if %2
    S_FFMA_R R12, R20, R28, R12, CTRL_WAIT(2, 1)
%else
    S_FFMA_R R12, R20, R28, R12, CTRL_WAIT(10, 1)
%endif
    S_FFMA_R R13, R21, R29, R13, CTRL_ALU(1)
    S_FFMA_R R14, R22, R30, R14, CTRL_ALU(1)
    S_FFMA_R R15, R23, R31, R15, CTRL_ALU(4)
    S_FADD_R R12, R12, R13, CTRL_ALU(1)
    S_FADD_R R14, R14, R15, CTRL_ALU(4)
    S_FADD_R R12, R12, R14, CTRL_ALU(6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R16, R12, _d, CTRL_WR(0, 4)
        S_FADD_R R12, R12, R16, CTRL_WAIT(1, 6)
        %assign _d (_d>>1)
    %endrep
    S_STS R3, 0, R12, CTRL_RD(4, 2), PRED_P5
    S_BAR_SYNC CTRL_WAIT(16, 6)
    ; Every thread runs tid 0's row sum (cheap, keeps the CTA converged); only tid 0 stores.
    S_LDS_128 R16, RZ, 0, CTRL_WR(0, 1)
    S_LDS_128 R20, RZ, 16, CTRL_WR(1, 4)
    S_FADD_R R16, R16, R17, CTRL_WAIT(1, 1)
    S_FADD_R R18, R18, R19, CTRL_ALU(1)
    S_FADD_R R20, R20, R21, CTRL_WAIT(2, 1)
    S_FADD_R R22, R22, R23, CTRL_ALU(4)
    S_FADD_R R16, R16, R18, CTRL_ALU(1)
    S_FADD_R R20, R20, R22, CTRL_ALU(4)
    S_FADD_R R16, R16, R20, CTRL_ALU(6)
    S_STG_E R10, 0, R16, CTRL_RD(4, 1), PRED_P4
    ; Release: the logit store is GPU-visible before this CTA's counter increment.
    S_MEMBAR_ALL_GPU CTRL_WAIT(16, 6)
    S_ERRBAR
    S_CGAERRBAR CTRL_ALU(1)
    S_MOV_C0 R14, 0x1a8, CTRL_ALU(1)
    S_MOV_C0 R15, 0x1ac, CTRL_ALU(1)
    S_MOV_C0 R22, 0x178, CTRL_ALU(6)                        ; limit = M0 = grid - 1
    S_MOV_I R23, 0, CTRL_ALU(6)
    S_ATOMG_E_INC_STRONG_GPU R23, R14, R22, CTRL_WR(0, 2), PRED_P4
    S_STS RZ, 0x40, R23, CTRL_RD_WAIT(3, 1, 2), PRED_P4
    S_BAR_SYNC CTRL_WAIT(8, 6)
    S_LDS R23, RZ, 0x40, CTRL_WR(0, 2)
%if %2
    S_BRA .%1_no_pub, PRED_NP6, CTRL_ALU(5)
    ; CTA 0: store sx_norm and its Q8_1 copy exactly as k_norm_quant256 does.
    S_MOV_C0 R40, 0x168, CTRL_ALU(1)                        ; sx_norm_va
    S_MOV_C0 R41, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R40, R0, 16, R40, CTRL_ALU(6)
    S_STG_E_128 R40, 0, R48, CTRL_RD(5, 1)
    S_STG_E_128 R40, 4096, R52, CTRL_RD(5, 1)
    S_MOV_C0 R40, 0x1c8, CTRL_WAIT(32, 1)                   ; imma_q (after the STG reads of R40)
    S_MOV_C0 R41, 0x1cc, CTRL_ALU(1)
    S_MOV_C0 R42, 0x1d0, CTRL_ALU(1)                        ; imma_sc
    S_MOV_C0 R43, 0x1d4, CTRL_ALU(1)
    S_SHF_R_U32_I R44, R0, 3, CTRL_ALU(1)
    S_LOP3_I R45, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R40, R0, 4, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R42, R44, 8, R42, CTRL_ALU(1)
    S_ISETP_U32_I CMP_EQ, P1, R45, 0, CTRL_YLD(13)
    RMS_QUANT4 48, 0
    RMS_QUANT4 52, 1024
.%1_no_pub:
    S_NOP CTRL_WAIT(1, 1)
%endif
    S_ISETP_U32_R CMP_NE, P1, R23, R22, CTRL_WAIT_YLD(1, 13)
    S_EXIT PRED_P1, CTRL_ALU(5)

    ; Last CTA: thread t holds (sroute[t], t). Eight rounds of argmax + mask.
    S_MOV_C0 R10, 0x170, CTRL_ALU(1)
    S_MOV_C0 R11, 0x174, CTRL_ALU(1)
    S_MOV_C0 R12, 0x198, CTRL_ALU(1)                        ; sids_va
    S_MOV_C0 R13, 0x19c, CTRL_ALU(1)
    S_MOV_C0 R14, 0x1a0, CTRL_ALU(1)                        ; sprob_va
    S_MOV_C0 R15, 0x1a4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R0, 4, R10, CTRL_ALU(6)
    S_LDG_E_STRONG_GPU R16, R10, 0, CTRL_WR(0, 2)           ; acquire: L2 copy
    S_MOV_R R18, R0, CTRL_ALU(1)                            ; id = tid
    S_SHL_I R21, R3, 1, CTRL_ALU(1)                         ; warp * 8
    S_MOV_I R32, F32_NEG_INF, CTRL_ALU(1)
    S_NOP CTRL_WAIT(1, 1)
    %assign _r 0
    %rep 8
        S_MOV_R R24, R16, CTRL_ALU(1)
        S_MOV_R R25, R18, CTRL_ALU(5)
        %assign _d 16
        %rep 5
            S_SHFL_BFLY R26, R24, _d, CTRL_WR(0, 1)
            S_SHFL_BFLY R27, R25, _d, CTRL_WR(1, 2)
            S_NOP CTRL_WAIT(3, 1)
            RTR_PICK R24, R25, R26, R27, R28, R29
            %assign _d (_d>>1)
        %endrep
        S_STS_64 R21, 0, R24, CTRL_RD(4, 2), PRED_P5
        S_BAR_SYNC CTRL_WAIT(16, 6)
        S_LDS_128 R24, RZ, 0, CTRL_WR(0, 1)
        S_LDS_128 R28, RZ, 16, CTRL_WR(1, 1)
        S_LDS_128 R36, RZ, 32, CTRL_WR(2, 1)
        S_LDS_128 R40, RZ, 48, CTRL_WR(3, 2)
        S_NOP CTRL_WAIT(15, 1)
        RTR_PICK R24, R25, R26, R27, R44, R45
        RTR_PICK R28, R29, R30, R31, R44, R45
        RTR_PICK R36, R37, R38, R39, R44, R45
        RTR_PICK R40, R41, R42, R43, R44, R45
        RTR_PICK R24, R25, R28, R29, R44, R45
        RTR_PICK R36, R37, R40, R41, R44, R45
        RTR_PICK R24, R25, R36, R37, R44, R45
        S_ISETP_U32_R CMP_EQ, P0, R18, R25, CTRL_ALU(5)
        S_FSEL_R R16, R32, R16, P0, CTRL_ALU(1)
        S_STG_E R12, (_r*4), R25, CTRL_RD(4, 1), PRED_P4
        S_STG_E R14, (_r*4), R24, CTRL_RD(4, 2), PRED_P4
        S_BAR_SYNC CTRL_WAIT(16, 6)                         ; SMEM reuse + STG reads of R24/R25
        %assign _r _r+1
    %endrep
    FINISH
%endmacro
ROUTER_RANK k_router_gemv2048_rank, 0
ROUTER_RANK k_router_norm_gemv2048_rank, 1

; ============================================================================
; D2 Cut 5a (-DNO_D2_INLINE_Q8), D2 Cut 6b (-DNO_D2_CONV4) and D2 Cut 3 (-DNO_D2_MOE_GU_SH):
; ported unchanged from ghi/q35-decode 6b2b11f (NO_G2_INLINE_Q8, NO_G2_CONV4, NO_G2_MOE_GU_SH),
; each token-parity clean on the RTX 5090 bisect.
; ============================================================================
; ============================================================================
; Cut 3 Helper: EMIT_WARP_Q8_1_STORE val, xq_ptr, xds_ptr, xq_off, xds_off, sc6_even, pred_lane0
; Bit-exact match to k_quant_q8_1_vec for 1 warp = 32 contiguous floats!
; Uses bars 0, 1, 2, 4 (never touches bar 3 or bar 5!). Clobbers P2 and sc6..sc6+5.
; ============================================================================
%macro EMIT_WARP_Q8_1_STORE 7
    S_FMAX_ABS_R        (%6+0), RZ, %1, CTRL_ALU(1)         ; amax
    S_MOV_R             (%6+1), %1, CTRL_ALU(5)             ; sum
    %assign _wqd 16
    %rep 5
        S_SHFL_BFLY     (%6+2), (%6+0), _wqd, CTRL_WR(0, 1)
        S_SHFL_BFLY     (%6+3), (%6+1), _wqd, CTRL_WR(1, 2)
        S_FMAX_R        (%6+0), (%6+0), (%6+2), CTRL_WAIT(1, 1)
        S_FADD_R        (%6+1), (%6+1), (%6+3), CTRL_WAIT(2, 6)
        %assign _wqd (_wqd >> 1)
    %endrep
    S_FMUL_I            (%6+2), (%6+0), F32_INV_127, CTRL_ALU(1) ; d_x (even reg!)
    S_FMUL_I            (%6+3), (%6+1), F32_EIGHTH,  CTRL_ALU(1) ; s_x8
    S_MUFU              MUFU_RCP, (%6+4), (%6+0), CTRL_WR(2, 2)  ; inv_amax (bar 2)
    S_FSETP_R           CMP_GT, P2, (%6+0), RZ, CTRL_ALU(5)
    S_STG_E_64          %3, %5, (%6+2), CTRL_RD(4, 1), %7        ; {d_x, s_x8} (rd bar 4)
    S_FMUL_I            (%6+4), (%6+4), F32_127, CTRL_WAIT(4, 5)
    S_FSEL_R            (%6+4), (%6+4), RZ, P2, CTRL_ALU(6)
    S_FMUL_R            (%6+5), %1, (%6+4), CTRL_ALU(6)
    S_F2I_S32_RN        (%6+5), (%6+5), CTRL_WR(0, 2)
    S_IMIN_S32_I        (%6+5), (%6+5), 127,  CTRL_WAIT(1, 5)
    S_IMAX_S32_I        (%6+5), (%6+5), -127, CTRL_ALU(6)
    S_STG_E_U8          %2, %4, (%6+5), CTRL_RD(4, 2)
    S_NOP               CTRL_WAIT(16, 1)                    ; retire STG rd bar 4
%endmacro

; ============================================================================
; Cut 3a: k_rmsnorm_swiglu_heads_q8_1
; Fused per-128-element head RMSNorm + SiLU(sz) + inline warp Q8_1 quant!
; Eliminates 30 k_quant_q8_1_vec QMDs on 35B-A3B decode (bit-exact!).
;   grid = (hvalue, 1, 1), block = 128, regs = 34 (+2=36 -> 12 CTAs/SM), shmem = 1024
;   c0[0x160..0x184] same as k_rmsnorm_swiglu_heads; 0x188 u64 xq_va, 0x190 u64 xds_va
; ============================================================================
KERNEL k_rmsnorm_swiglu_heads_q8_1
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; head
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; sout_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; w_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; sz_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; snorm_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)             ; eps

    S_IMAD_I            R14, R1, 128, R0, CTRL_WAIT(3, 6)   ; idx = h*128 + tid
    S_IMAD_WIDE_U32_I   R4,  R14, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R0,  4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R14, 4, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R14, 4, R10, CTRL_ALU(6)

    S_LDG_E             R16, R4, 0, CTRL_WR(0, 1)           ; sout
    S_LDG_E             R17, R6, 0, CTRL_WR(1, 1)           ; norm w
    S_LDG_E             R18, R8, 0, CTRL_WR(2, 1)           ; z

    S_LOP3_I            R19, R0, 31, LOP3_AND, CTRL_ALU(1)  ; lane
    S_SHF_R_U32_I       R20, R0, 5, CTRL_ALU(6)             ; warp
    S_ISETP_U32_I       CMP_EQ, P0, R19, 0, CTRL_ALU(1)     ; P0 = (lane == 0)
    S_SHL_I             R20, R20, 2, CTRL_ALU(1)

    ; Start SiLU(z) while waiting sout (bar 2)
    S_FMUL_I            R21, R18, F32_NEG_LOG2E, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_EX2, R21, R21, CTRL_WR(3, 1)

    ; RMSNorm over 128 elements (wait bar 0 = sout)
    S_FMUL_R            R22, R16, R16, CTRL_WAIT(1, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R23, R22, _d, CTRL_WR(4, 2)
        S_FADD_R        R22, R22, R23, CTRL_WAIT(16, 6)
        %assign _d (_d >> 1)
    %endrep
    S_STS               R20, 0, R22, CTRL_RD(5, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LDS_128           R24, RZ, 0, CTRL_WR(4, 2)
    S_FADD_R            R22, R24, R25, CTRL_WAIT(16, 1)
    S_FADD_R            R23, R26, R27, CTRL_ALU(4)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    S_FFMA_I            R22, R22, 0x3c000000, R13, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R22, R22, CTRL_WR(4, 1)

    ; Finish SiLU(z) (wait bar 3)
    S_FADD_I            R21, R21, F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, R21, R21, CTRL_WR(3, 2)
    S_FMUL_R            R18, R18, R21, CTRL_WAIT(8, 4)

    ; out = sout * inv_rms * w * silu(z) (wait bar 1+4 = mask 18)
    S_FMUL_R            R16, R16, R22, CTRL_WAIT(18, 4)
    S_FMUL_R            R16, R16, R17, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R18, CTRL_ALU(6)

    ; Setup xq_ptr (R24:25) & xds_ptr (R26:27) before STG snorm
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R25, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R26, 0x190, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R27, 0x194, CTRL_ALU(6)
    S_SHF_R_U32_I       R20, R14, 5, CTRL_ALU(6)            ; blk = idx >> 5
    S_IMAD_WIDE_U32_I   R24, R14, 1, R24, CTRL_ALU(1)       ; &xq[idx]
    S_IMAD_WIDE_U32_I   R26, R20, 8, R26, CTRL_ALU(1)       ; &xds[blk]
    S_STG_E             R10, 0, R16, CTRL_ALU(6)            ; snorm[idx] (R16 never overwritten below!)

    EMIT_WARP_Q8_1_STORE R16, R24, R26, 0, 0, 28, PRED_P0
    FINISH

; ============================================================================
; Cut 3b: k_attn_gate_256_half_q8_1
; Fused 4-Warp FP16-KV FlashDecoding (hdim=256) + Sigmoid Gate + Inline Q8_1 Quant!
; Eliminates 10 k_quant_q8_1_vec QMDs on 35B-A3B decode (bit-exact!).
;   grid = (nhead, 1, 1), block = 128, regs = 50 (+2=52 -> 9 CTAs/SM), shmem = 0x1400
;   c0[0x160..0x19f] same as k_attn_gate_256_half; 0x1a0 u64 xq_va, 0x1a8 u64 xds_va
; ============================================================================
%macro ATTN_STEP_MATH 0
    ; Expand FP16 -> FP32 (K then V)
    S_F16_TO_F32_H1     R19, R17, CTRL_WAIT(2, 1)
    S_F16_TO_F32_H0     R18, R17, CTRL_ALU(1)
    S_F16_TO_F32_H1     R17, R16, CTRL_ALU(1)
    S_F16_TO_F32_H0     R16, R16, CTRL_ALU(1)
    S_F16_TO_F32_H1     R23, R21, CTRL_ALU(1)
    S_F16_TO_F32_H0     R22, R21, CTRL_ALU(1)
    S_F16_TO_F32_H1     R21, R20, CTRL_ALU(1)
    S_F16_TO_F32_H0     R20, R20, CTRL_ALU(4)
    S_F16_TO_F32_H1     R27, R25, CTRL_WAIT(4, 1)
    S_F16_TO_F32_H0     R26, R25, CTRL_ALU(1)
    S_F16_TO_F32_H1     R25, R24, CTRL_ALU(1)
    S_F16_TO_F32_H0     R24, R24, CTRL_ALU(1)
    S_F16_TO_F32_H1     R31, R29, CTRL_ALU(1)
    S_F16_TO_F32_H0     R30, R29, CTRL_ALU(1)
    S_F16_TO_F32_H1     R29, R28, CTRL_ALU(1)
    S_F16_TO_F32_H0     R28, R28, CTRL_ALU(4)

    S_FMUL_R            R16, R16, R32, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R33, CTRL_ALU(4)
    S_FFMA_R            R16, R18, R34, R16, CTRL_ALU(1)
    S_FFMA_R            R17, R19, R35, R17, CTRL_ALU(4)
    S_FFMA_R            R16, R20, R36, R16, CTRL_ALU(1)
    S_FFMA_R            R17, R21, R37, R17, CTRL_ALU(4)
    S_FFMA_R            R16, R22, R38, R16, CTRL_ALU(1)
    S_FFMA_R            R17, R23, R39, R17, CTRL_ALU(4)
    S_FADD_R            R16, R16, R17, CTRL_ALU(5)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R17, R16, _d, CTRL_WR(3, 2)
        S_FADD_R        R16, R16, R17, CTRL_WAIT(8, 6)
        %assign _d (_d >> 1)
    %endrep

    S_FMUL_R            R16, R16, R11, CTRL_ALU(6)
    S_FMAX_R            R17, R12, R16, CTRL_ALU(6)
    S_FSUB_R            R18, R12, R17, CTRL_ALU(1)
    S_FSUB_R            R19, R16, R17, CTRL_ALU(4)
    S_FMUL_I            R18, R18, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R19, R19, F32_LOG2E, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R18, R18, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R19, R19, CTRL_WR(4, 2)
    S_MOV_R             R12, R17, CTRL_ALU(1)

    S_FFMA_R            R13, R13, R18, R19, CTRL_WAIT(24, 1)
    S_FMUL_R            R40, R40, R18, CTRL_ALU(1)
    S_FMUL_R            R41, R41, R18, CTRL_ALU(1)
    S_FMUL_R            R42, R42, R18, CTRL_ALU(1)
    S_FMUL_R            R43, R43, R18, CTRL_ALU(1)
    S_FMUL_R            R44, R44, R18, CTRL_ALU(1)
    S_FMUL_R            R45, R45, R18, CTRL_ALU(1)
    S_FMUL_R            R46, R46, R18, CTRL_ALU(1)
    S_FMUL_R            R47, R47, R18, CTRL_ALU(1)
    S_FFMA_R            R40, R24, R19, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R25, R19, R41, CTRL_ALU(1)
    S_FFMA_R            R42, R26, R19, R42, CTRL_ALU(1)
    S_FFMA_R            R43, R27, R19, R43, CTRL_ALU(1)
    S_FFMA_R            R44, R28, R19, R44, CTRL_ALU(1)
    S_FFMA_R            R45, R29, R19, R45, CTRL_ALU(1)
    S_FFMA_R            R46, R30, R19, R46, CTRL_ALU(1)
    S_FFMA_R            R47, R31, R19, R47, CTRL_ALU(4)
%endmacro

%macro ATTN_GATE_256_Q8 2
KERNEL %1
    D8_ACQBULK          CTRL_ALU(1)
    D8_PREEXIT          CTRL_ALU(1)
    D6_L2_INIT
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)       ; q_h
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)       ; b (0)
    S_MOV_C0            R4,  0x188, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R5,  0x18c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x194, CTRL_ALU(1)             ; nkv
    S_MOV_C0            R11, 0x19c, CTRL_ALU(1)             ; scale
    S_MOV_I             R12, F32_NEG_BIG, CTRL_ALU(1)       ; m_w
    S_MOV_I             R13, F32_ZERO, CTRL_ALU(1)          ; l_w
    S_MOV_I             R15, 1, CTRL_ALU(1)
    %assign _oi 40
    %rep 8
        S_MOV_I         _oi, F32_ZERO, CTRL_ALU(1)
        %assign _oi (_oi + 1)
    %endrep

    XLDG_E              R9, R4, 4, CTRL_WR_RD_WAIT(3, 5, 0, 1)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_WAIT(7, 1)          ; warp (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)   ; lane (0..31)

%if %2 == 0
    S_MOV_C0            R4,  0x160, CTRL_WAIT(32, 1)        ; sq_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R14, 0x190, CTRL_ALU(6)             ; nhead
    S_IMAD_R            R16, R3, R14, R2, CTRL_ALU(6)
    S_IMAD_I            R16, R16, 256, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R0, 4, R16, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R16, 4, R4, CTRL_ALU(6)
    XLDG_E_128          R32, R4, 0,   CTRL_WR(4, 1)
    XLDG_E_128          R36, R4, 512, CTRL_WR(4, 1)
%endif

    S_MOV_C0            R17, 0x198, CTRL_ALU(6)             ; gqa_shift
    S_MOV_R             R18, R2, CTRL_ALU(1)
.aq_sh_lp:
    S_ISETP_U32_I       CMP_EQ, P0, R17, 0, CTRL_YLD(13)
    S_BRA               .aq_sh_done, PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I       R18, R18, 1, CTRL_ALU(1)
    S_IADD3_I           R17, R17, -1, RZ, CTRL_ALU(6)
    S_BRA               .aq_sh_lp, PRED_PT, CTRL_ALU(5)
.aq_sh_done:

    S_IADD3_R           R9, R9, R3, RZ, CTRL_WAIT(8, 6)
%if %2
    D8_ATTN_QK_PROLOGUE
%endif
    S_IMAD_I            R10, R10, 512, RZ, CTRL_ALU(6)
    S_SHL_I             R14, R10, 2, CTRL_ALU(1)
%if %2
    S_MOV_R             R8, R1, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GE, P0, R8, R9, CTRL_YLD(13)    ; t = warp >= pos: no cached step
    S_BRA               .aq_cur, PRED_P0, CTRL_ALU(5)
%else
    S_NOP               CTRL_WAIT(16, 1)
    S_MOV_R             R8, R1, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_GT, P0, R8, R9, CTRL_YLD(13)
    S_BRA               .aq_merge, PRED_P0, CTRL_ALU(5)
%endif

    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_IMAD_I            R18, R18, 256, RZ, CTRL_ALU(6)
    S_IMAD_I            R18, R0, 4, R18, CTRL_ALU(6)
    S_SHL_I             R18, R18, 1, CTRL_ALU(6)
    S_IMAD_R            R18, R8, R10, R18, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R18, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R18, 1, R6, CTRL_ALU(6)

.aq_kv_lp:
    XLDG_E_64           R16, R4, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    XLDG_E_64           R20, R4, 256, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    XLDG_E_64           R24, R6, 0,   CTRL_WR_RD_WAIT(2, 0, 0, 1)
    XLDG_E_64           R28, R6, 256, CTRL_WR_RD_WAIT(2, 0, 0, 2)
    S_IMAD_WIDE_U32_R   R4, R15, R14, R4, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_R   R6, R15, R14, R6, CTRL_ALU(1)
    S_IADD3_I           R8, R8, 4, RZ, CTRL_ALU(5)
%if %2
    S_ISETP_U32_R       CMP_LT, P1, R8, R9, CTRL_ALU(1)     ; cached steps t < pos
%else
    S_ISETP_U32_R       CMP_LE, P1, R8, R9, CTRL_ALU(1)
%endif

    ATTN_STEP_MATH
    S_BRA               .aq_kv_lp, PRED_P1, CTRL_ALU(5)
%if %2
.aq_cur:
    ; t == pos (the warp pos % 4): K_cur / V_cur from SMEM, k_qk_norm_rope_kv_half's FP16 bytes.
    S_ISETP_U32_R       CMP_NE, P0, R8, R9, CTRL_YLD(13)
    S_BRA               .aq_merge, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R14, R0, 3, CTRL_ALU(5)             ; lane * 8
    S_LDS_64            R16, R14, D8_AQ_KC,         CTRL_WR(1, 1)
    S_LDS_64            R20, R14, D8_AQ_KC + 256,   CTRL_WR(1, 1)
    S_LDS_64            R24, R14, D8_AQ_VC,         CTRL_WR(2, 1)
    S_LDS_64            R28, R14, D8_AQ_VC + 256,   CTRL_WR(2, 2)
    ATTN_STEP_MATH
%endif

.aq_merge:
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    S_SHL_I             R16, R1, 2, CTRL_ALU(1)
    S_SHL_I             R17, R1, 10, CTRL_ALU(1)
    S_SHL_I             R18, R0, 4, CTRL_ALU(4)
    S_STS               R16, 0,  R12, CTRL_RD(5, 1), PRED_P0
    S_STS               R16, 16, R13, CTRL_RD(5, 1), PRED_P0
    S_IADD3_I           R17, R17, 0x100, R18, CTRL_ALU(6)
    S_STS_128           R17, 0,   R40, CTRL_RD(5, 1)
    S_STS_128           R17, 512, R44, CTRL_RD(5, 2)
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    S_LDS_128           R20, RZ, 0,  CTRL_WR(0, 1)
    S_LDS_128           R24, RZ, 16, CTRL_WR(1, 1)
    S_IMAD_I            R16, R1, 32, R0, CTRL_ALU(4)        ; tid (0..127)
    S_ISETP_U32_I       CMP_EQ, P4, R0, 0, CTRL_ALU(1)      ; P4 = (lane == 0) (PERSISTENT!)

    S_FMAX_R            R17, R20, R21, CTRL_WAIT(1, 1)
    S_FMAX_R            R18, R22, R23, CTRL_ALU(6)
    S_FMAX_R            R17, R17, R18, CTRL_ALU(6)

    S_FSUB_R            R28, R20, R17, CTRL_ALU(1)
    S_FSUB_R            R29, R21, R17, CTRL_ALU(1)
    S_FSUB_R            R30, R22, R17, CTRL_ALU(1)
    S_FSUB_R            R31, R23, R17, CTRL_ALU(4)
    S_FMUL_I            R28, R28, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R29, R29, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R30, R30, F32_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R31, R31, F32_LOG2E, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R28, R28, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R29, R29, CTRL_WR(3, 1)
    S_MUFU              MUFU_EX2, R30, R30, CTRL_WR(4, 1)
    S_MUFU              MUFU_EX2, R31, R31, CTRL_WR(5, 2)

    S_FSETP_R           CMP_GT, P0, R24, RZ, CTRL_WAIT(62, 1)
    S_FSETP_R           CMP_GT, P1, R25, RZ, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P2, R26, RZ, CTRL_ALU(1)
    S_FSETP_R           CMP_GT, P3, R27, RZ, CTRL_YLD(13)
    S_FSEL_R            R28, R28, RZ, P0, CTRL_ALU(1)
    S_FSEL_R            R29, R29, RZ, P1, CTRL_ALU(1)
    S_FSEL_R            R30, R30, RZ, P2, CTRL_ALU(1)
    S_FSEL_R            R31, R31, RZ, P3, CTRL_ALU(4)

    S_FMUL_R            R18, R24, R28, CTRL_ALU(1)
    S_FMUL_R            R19, R25, R29, CTRL_ALU(4)
    S_FFMA_R            R18, R26, R30, R18, CTRL_ALU(1)
    S_FFMA_R            R19, R27, R31, R19, CTRL_ALU(4)
    S_FADD_R            R18, R18, R19, CTRL_ALU(6)
    S_MUFU              MUFU_RCP, R18, R18, CTRL_WR(0, 2)

    ; Load gate, out, xq_va (R34:35), xds_va (R36:37) while rcp finishes
    S_MOV_C0            R4,  0x178, CTRL_ALU(1)
    S_MOV_C0            R5,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x180, CTRL_ALU(1)
    S_MOV_C0            R7,  0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x190, CTRL_ALU(1)
    S_MOV_C0            R34, 0x1a0, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R35, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R36, 0x1a8, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R37, 0x1ac, CTRL_ALU(6)

    S_IMAD_R            R19, R3, R14, R2, CTRL_ALU(6)       ; q_h
    S_IMAD_I            R20, R19, 256, R16, CTRL_ALU(1)     ; out_idx = q_h*256 + tid
    S_IMAD_I            R21, R19, 512, R16, CTRL_ALU(6)
    S_IADD3_I           R21, R21, 256, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R44, R20, 5, CTRL_ALU(6)            ; blk_lo = out_idx >> 5
    S_IMAD_WIDE_U32_I   R4,  R21, 4, R4,  CTRL_ALU(1)       ; gate_ptr
    S_IMAD_WIDE_U32_I   R6,  R20, 4, R6,  CTRL_ALU(1)       ; out_ptr
    S_IMAD_WIDE_U32_I   R34, R20, 1, R34, CTRL_ALU(1)       ; xq_ptr_lo
    S_IMAD_WIDE_U32_I   R36, R44, 8, R36, CTRL_ALU(6)       ; xds_ptr_lo

    S_FMUL_R            R28, R28, R18, CTRL_WAIT(1, 1)
    S_FMUL_R            R29, R29, R18, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R18, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R18, CTRL_ALU(1)

    S_SHL_I             R17, R16, 2, CTRL_ALU(6)
    S_IADD3_I           R17, R17, 0x100, RZ, CTRL_ALU(6)
    S_LDS               R20, R17, 0x000, CTRL_WR(1, 1)
    S_LDS               R21, R17, 0x400, CTRL_WR(1, 1)
    S_LDS               R22, R17, 0x800, CTRL_WR(1, 1)
    S_LDS               R23, R17, 0xc00, CTRL_WR(1, 1)
    XLDG_E              R24, R4,  0,     CTRL_WR(2, 1)      ; gate_lo
    XLDG_E              R25, R4,  512,   CTRL_WR(3, 2)      ; gate_hi (bar 3!)

    ; Half 0 (elem 0..127)
    S_FMUL_I            R24, R24, F32_NEG_LOG2E, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_EX2, R24, R24, CTRL_WR(2, 1)
    S_FMUL_R            R32, R20, R28, CTRL_WAIT(2, 1)
    S_FMUL_R            R33, R21, R29, CTRL_ALU(4)
    S_FFMA_R            R32, R22, R30, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R23, R31, R33, CTRL_ALU(4)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R24, R24, CTRL_WR(2, 2)
    S_FMUL_R            R32, R32, R24, CTRL_WAIT(4, 6)
    S_STG_E             R6, 0, R32, CTRL_RD(5, 1)           ; snorm_lo (rd bar 5)
%if %2
    D4_WARP_Q8_1_STORE  R32, R34, R36, 0, 0, 38, PRED_P4   ; FSEL P2 at 13 cycles (3.9)
%else
    EMIT_WARP_Q8_1_STORE R32, R34, R36, 0, 0, 38, PRED_P4
%endif

    ; Half 1 (elem 128..255)
    S_LDS               R20, R17, 0x200, CTRL_WR(1, 1)
    S_LDS               R21, R17, 0x600, CTRL_WR(1, 1)
    S_LDS               R22, R17, 0xa00, CTRL_WR(1, 1)
    S_LDS               R23, R17, 0xe00, CTRL_WR(1, 1)
    S_FMUL_I            R25, R25, F32_NEG_LOG2E, CTRL_WAIT(8, 6) ; wait gate_hi (bar 3)
    S_MUFU              MUFU_EX2, R25, R25, CTRL_WR(3, 1)
    S_FMUL_R            R32, R20, R28, CTRL_WAIT(34, 1)     ; wait bar 1 + STG rd bar 5
    S_FMUL_R            R33, R21, R29, CTRL_ALU(4)
    S_FFMA_R            R32, R22, R30, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R23, R31, R33, CTRL_ALU(4)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, R25, R25, CTRL_WR(3, 2)
    S_FMUL_R            R32, R32, R25, CTRL_WAIT(8, 6)
    S_STG_E             R6, 512, R32, CTRL_ALU(6)
%if %2
    D4_WARP_Q8_1_STORE  R32, R34, R36, 128, 32, 38, PRED_P4   ; FSEL P2 at 13 cycles (3.9)
%else
    EMIT_WARP_Q8_1_STORE R32, R34, R36, 128, 32, 38, PRED_P4
%endif
    FINISH

%endmacro
ATTN_GATE_256_Q8 k_attn_gate_256_half_q8_1, 0

; ============================================================================
; Cut 3c: k_attn_merge_stripes_q8_1
; Long-context stripe merge (position >= 512) + inline warp Q8_1 quant!
;   grid = (nhead, 1, 1), block = 256, regs = 34 (+2=36 -> 12 CTAs/SM), shmem = 1024
;   c0[0x160..0x1a7] same as k_attn_merge_stripes; 0x1a8 u64 xq_va, 0x1b0 u64 xds_va
; ============================================================================
KERNEL k_attn_merge_stripes_q8_1
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4,  0x1a0, CTRL_ALU(1)
    S_MOV_C0            R5,  0x1a4, CTRL_ALU(1)
    S_MOV_C0            R6,  0x178, CTRL_ALU(1)
    S_MOV_C0            R7,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x180, CTRL_ALU(1)
    S_MOV_C0            R9,  0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x190, CTRL_ALU(6)
    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_WAIT(1, 1)
    S_IMAD_R            R1, R3, R14, R1, CTRL_WAIT(6, 6)
    S_IMAD_WIDE_U32_I   R4, R1, 33792, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R2, 1056, R4, CTRL_ALU(6)
    S_LDG_E_64          R16, R10, 1024, CTRL_WR(0, 1)
    S_IMAD_I            R12, R1, 512, R0, CTRL_ALU(1)
    S_IMAD_I            R13, R1, 256, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R12, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R13, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R0, 4, R4, CTRL_ALU(6)
    S_LDG_E             R24, R6, 1024, CTRL_WR(1, 1)
    S_MOV_R             R18, R16, CTRL_WAIT(1, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R19, R18, _d, CTRL_WR(2, 2)
        S_FMAX_R        R18, R18, R19, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep
    S_FSUB_R            R18, R16, R18, CTRL_ALU(6)
    S_FMUL_I            R18, R18, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R18, R18, CTRL_WR(2, 2)
    S_FMUL_R            R19, R17, R18, CTRL_WAIT(4, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R19, _d, CTRL_WR(2, 2)
        S_FADD_R        R19, R19, R20, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep
    S_MUFU              MUFU_RCP, R19, R19, CTRL_WR(2, 2)
    S_FMUL_R            R18, R18, R19, CTRL_WAIT(4, 6)
    S_FMUL_I            R24, R24, F32_NEG_LOG2E, CTRL_WAIT(2, 6)
    S_MUFU              MUFU_EX2, R24, R24, CTRL_WR(2, 2)
    S_FADD_I            R24, R24, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R24, R24, CTRL_WR(2, 2)
    S_MOV_R             R25, R24, CTRL_WAIT(4, 4)
    S_MOV_I             R26, 0, CTRL_ALU(1)
    S_MOV_I             R27, 0, CTRL_ALU(1)
    %assign _part 0
    %rep 8
        %assign _j 0
        %rep 4
            S_LDG_E     (28+_j), R4, ((_part+_j)*1056), CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 4
            S_SHFL_IDX  R20, R18, (_part+_j), CTRL_WR(4, 2)
            S_FFMA_R    (26+(_j & 1)), (28+_j), R20, (26+(_j & 1)), CTRL_WAIT(16 | (1<<_j), 4)
            %assign _j _j+1
        %endrep
        %assign _part _part+4
    %endrep
    S_FADD_R            R26, R26, R27, CTRL_ALU(6)
    S_FMUL_R            R26, R26, R25, CTRL_ALU(6)

    S_MOV_C0            R28, 0x1a8, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R29, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R30, 0x1b0, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R31, 0x1b4, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_ALU(1)      ; P0 = (lane == 0)
    S_SHF_R_U32_I       R14, R13, 5, CTRL_ALU(6)            ; blk = idx >> 5
    S_IMAD_WIDE_U32_I   R28, R13, 1, R28, CTRL_ALU(1)       ; &xq[idx]
    S_IMAD_WIDE_U32_I   R30, R14, 8, R30, CTRL_ALU(1)       ; &xds[blk]
    S_STG_E             R8, 0, R26, CTRL_ALU(6)
    EMIT_WARP_Q8_1_STORE R26, R28, R30, 0, 0, 16, PRED_P0
    FINISH

; ============================================================================
; Cut 7 (Bonus): k_conv4_l2_dec
; Single-token decode (T=1) Conv4 + SiLU + Q/K L2-norm: 1 warp/CTA, ZERO BAR.SYNC,
; ZERO SMEM, 100% 128-bit coalesced Q/K loads & stores, 160 CTAs on 35B!
;   grid = (2*hkey + valuewidth/32, 1, 1), block = 32, regs = 54 (+2=56), shmem = 1024
;   Exact same c0[0x160..0x1a7] ABI as k_conv4_l2_fused!
; ============================================================================
KERNEL k_conv4_l2_dec
    S_S2R               R0, SR_LANEID,  CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; x_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; taps_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; hist_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R14, 0x19c, CTRL_ALU(1)             ; hkey
    S_MOV_C0            R15, 0x1a4, CTRL_ALU(6)             ; eps

    S_SHL_I             R2, R14, 1, CTRL_WAIT(3, 6)         ; 2*hkey
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_BRA               .c4d_v, PRED_P0, CTRL_ALU(5)

    ; --- Branch A: Q or K head (4 consecutive channels/lane, 128-bit vectorized!) ---
    S_IMAD_I            R3, R1, 32, R0, CTRL_ALU(6)         ; grp4 = cta*32 + lane
    S_IMAD_WIDE_U32_I   R4, R3, 16, R4, CTRL_ALU(1)         ; &x[grp4*4]
    S_IMAD_WIDE_U32_I   R6, R3, 64, R6, CTRL_ALU(1)         ; &taps[grp4*4, 0]
    S_IMAD_WIDE_U32_I   R8, R3, 48, R8, CTRL_ALU(6)         ; &hist[grp4*4, 0]

    S_LDG_E_128         R16, R4, 0,  CTRL_WR(0, 1)          ; x0..3
    S_LDG_E_128         R20, R8, 0,  CTRL_WR(1, 1)          ; h0.0, h0.1, h0.2, h1.0
    S_LDG_E_128         R24, R8, 16, CTRL_WR(1, 1)          ; h1.1, h1.2, h2.0, h2.1
    S_LDG_E_128         R28, R8, 32, CTRL_WR(1, 1)          ; h2.2, h3.0, h3.1, h3.2
    S_LDG_E_128         R32, R6, 0,  CTRL_WR(2, 1)          ; t0.0..3
    S_LDG_E_128         R36, R6, 16, CTRL_WR(2, 1)          ; t1.0..3
    S_LDG_E_128         R40, R6, 32, CTRL_WR(3, 1)          ; t2.0..3
    S_LDG_E_128         R44, R6, 48, CTRL_WR(3, 2)          ; t3.0..3

    ; Output pointer: Q if cta < hkey else K
    S_ISETP_U32_R       CMP_LT, P1, R1, R14, CTRL_YLD(13)
    S_BRA               .c4d_q, PRED_P1, CTRL_ALU(5)
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)             ; sk_va
    S_MOV_C0            R11, 0x184, CTRL_ALU(1)
    S_SHL_I             R12, R14, 5, CTRL_ALU(6)            ; hkey * 32
    S_ISUB_R            R12, R3, R12, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R12, 16, R10, CTRL_ALU(6)
    S_BRA               .c4d_comp, PRED_PT, CTRL_ALU(5)
.c4d_q:
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; sq_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R3, 16, R10, CTRL_ALU(6)

.c4d_comp:
    ; 4-tap conv for 4 channels (wait bars 0+1+2+3 = mask 15)
    S_FMUL_R            R48, R32, R20, CTRL_WAIT(7, 1)      ; t0.0*h0.0
    S_FMUL_R            R49, R36, R23, CTRL_ALU(1)          ; t1.0*h1.0
    S_FMUL_R            R50, R40, R26, CTRL_WAIT(8, 1)      ; t2.0*h2.0
    S_FMUL_R            R51, R44, R29, CTRL_ALU(4)          ; t3.0*h3.0
    S_FFMA_R            R48, R33, R21, R48, CTRL_ALU(1)     ; + t0.1*h0.1
    S_FFMA_R            R49, R37, R24, R49, CTRL_ALU(1)     ; + t1.1*h1.1
    S_FFMA_R            R50, R41, R27, R50, CTRL_ALU(1)     ; + t2.1*h2.1
    S_FFMA_R            R51, R45, R30, R51, CTRL_ALU(4)     ; + t3.1*h3.1
    S_FFMA_R            R48, R34, R22, R48, CTRL_ALU(1)     ; + t0.2*h0.2
    S_FFMA_R            R49, R38, R25, R49, CTRL_ALU(1)     ; + t1.2*h1.2
    S_FFMA_R            R50, R42, R28, R50, CTRL_ALU(1)     ; + t2.2*h2.2
    S_FFMA_R            R51, R46, R31, R51, CTRL_ALU(4)     ; + t3.2*h3.2
    S_FFMA_R            R48, R35, R16, R48, CTRL_ALU(1)     ; + t0.3*x0
    S_FFMA_R            R49, R39, R17, R49, CTRL_ALU(1)     ; + t1.3*x1
    S_FFMA_R            R50, R43, R18, R50, CTRL_ALU(1)     ; + t2.3*x2
    S_FFMA_R            R51, R47, R19, R51, CTRL_ALU(4)     ; + t3.3*x3

    ; Store updated 3-token history for all 4 channels via 3x STG.E.128!
    S_MOV_R             R32, R21, CTRL_ALU(1)
    S_MOV_R             R33, R22, CTRL_ALU(1)
    S_MOV_R             R34, R16, CTRL_ALU(1)
    S_MOV_R             R35, R24, CTRL_ALU(1)
    S_MOV_R             R36, R25, CTRL_ALU(1)
    S_MOV_R             R37, R17, CTRL_ALU(1)
    S_MOV_R             R38, R27, CTRL_ALU(1)
    S_MOV_R             R39, R28, CTRL_ALU(1)
    S_MOV_R             R40, R18, CTRL_ALU(1)
    S_MOV_R             R41, R30, CTRL_ALU(1)
    S_MOV_R             R42, R31, CTRL_ALU(1)
    S_MOV_R             R43, R19, CTRL_ALU(5)
    S_STG_E_128         R8, 0,  R32, CTRL_ALU(1)
    S_STG_E_128         R8, 16, R36, CTRL_ALU(1)
    S_STG_E_128         R8, 32, R40, CTRL_ALU(1)

    ; 4x parallel SiLU
    S_FMUL_I            R20, R48, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R21, R49, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R22, R50, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R23, R51, F32_NEG_LOG2E, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R20, R20, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, R21, R21, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R22, R22, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R23, R23, CTRL_WR(3, 2)
    S_FADD_I            R20, R20, F32_ONE, CTRL_WAIT(1, 1)
    S_FADD_I            R21, R21, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R22, R22, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R23, R23, F32_ONE, CTRL_WAIT(8, 4)
    S_MUFU              MUFU_RCP, R20, R20, CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, R21, R21, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, R22, R22, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R23, R23, CTRL_WR(3, 2)
    S_FMUL_R            R48, R48, R20, CTRL_WAIT(1, 1)
    S_FMUL_R            R49, R49, R21, CTRL_WAIT(2, 1)
    S_FMUL_R            R50, R50, R22, CTRL_WAIT(4, 1)
    S_FMUL_R            R51, R51, R23, CTRL_WAIT(8, 4)

    ; Exact 128-ch warp L2-norm (ZERO BAR.SYNC, ZERO SMEM!)
    S_FMUL_R            R24, R48, R48, CTRL_ALU(1)
    S_FMUL_R            R25, R49, R49, CTRL_ALU(4)
    S_FFMA_R            R24, R50, R50, R24, CTRL_ALU(1)
    S_FFMA_R            R25, R51, R51, R25, CTRL_ALU(4)
    S_FADD_R            R24, R24, R25, CTRL_ALU(6)
    %assign _cd 16
    %rep 5
        S_SHFL_BFLY     R25, R24, _cd, CTRL_WR(0, 2)
        S_FADD_R        R24, R24, R25, CTRL_WAIT(1, 6)
        %assign _cd (_cd >> 1)
    %endrep
    S_FADD_R            R24, R24, R15, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R24, R24, CTRL_WR(0, 2)
    S_FMUL_R            R48, R48, R24, CTRL_WAIT(1, 1)
    S_FMUL_R            R49, R49, R24, CTRL_ALU(1)
    S_FMUL_R            R50, R50, R24, CTRL_ALU(1)
    S_FMUL_R            R51, R51, R24, CTRL_ALU(5)
    S_STG_E_128         R10, 0, R48, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.c4d_v:
    ; --- Branch B: V channels (1 channel/lane -> 128 CTAs on 35B!) ---
    S_MOV_C0            R10, 0x188, CTRL_ALU(1)             ; sv_va
    S_MOV_C0            R11, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x194, CTRL_ALU(6)             ; keywidth
    S_ISUB_R            R13, R1, R2, CTRL_ALU(6)            ; v_cta = cta - 2*hkey
    S_IMAD_I            R13, R13, 32, R0, CTRL_ALU(6)       ; v_ch
    S_SHL_I             R12, R12, 1, CTRL_ALU(6)            ; 2*keywidth
    S_IADD3_R           R3,  R12, R13, RZ, CTRL_ALU(6)      ; ch = 2*keywidth + v_ch
    S_IMAD_WIDE_U32_I   R4,  R3,  4,  R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R3,  16, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R3,  12, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R13, 4,  R10, CTRL_ALU(6)

    S_LDG_E_128         R16, R6, 0, CTRL_WR(0, 1)
    S_LDG_E             R20, R8, 0, CTRL_WR(1, 1)
    S_LDG_E             R21, R8, 4, CTRL_WR(1, 1)
    S_LDG_E             R22, R8, 8, CTRL_WR(1, 1)
    S_LDG_E             R23, R4, 0, CTRL_WR(2, 2)

    S_FMUL_R            R24, R16, R20, CTRL_WAIT(3, 4)
    S_FFMA_R            R24, R17, R21, R24, CTRL_ALU(4)
    S_FFMA_R            R24, R18, R22, R24, CTRL_ALU(4)
    S_FFMA_R            R24, R19, R23, R24, CTRL_WAIT(4, 6)
    S_STG_E             R8,  0, R21, CTRL_ALU(1)
    S_STG_E             R8,  4, R22, CTRL_ALU(1)
    S_STG_E             R8,  8, R23, CTRL_ALU(1)
    S_FMUL_I            R25, R24, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R25, R25, CTRL_WR(0, 2)
    S_FADD_I            R25, R25, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R25, R25, CTRL_WR(0, 2)
    S_FMUL_R            R24, R24, R25, CTRL_WAIT(1, 6)
    S_STG_E             R10, 0, R24, CTRL_ALU(6)
    FINISH

; ============================================================================
; Cut 8: k_moe_gu_shared_dp4a_softmax
; Fuses k_shared_gu_q8_dp4a (ctaid_y == 8) into k_moe_gate_up_dp4a_softmax
; (ctaid_y == 0..7) so BOTH routed Q4_K GU and shared Q8_0 GU share the exact
; same L1/L2-hot imma_q/imma_sc in ONE QMD (eliminates 40 QMDs!).
;   grid = (ffwidth / 4, 9, 1), block = 128, regs = 52 (+2=54 <= 56 -> 9 CTAs/SM), shmem = 1024
;   c0[0x160..0x1ab] same as k_moe_gate_up_dp4a_softmax (for K=2048, topk=8, ffwidth=sharedwidth)
;   c0[0x1b0] u64 sgate_va, 0x1b8 u64 w_sg_va, 0x1c0 u64 w_su_va, 0x1c8 u32 sg_row_stride (2176)
; ============================================================================
; Head of k_moe_gu_shared_dp4a_softmax (softmax warp + the ctaid_y == 8 shared
; path), shared with D3 Cut 5. Both end by branching to their own .routed_proj.
%macro D2_GU_SHARED_HEAD 0
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 2)
    S_ISETP_U32_I       CMP_EQ, P0, R2, 8, CTRL_WAIT_YLD(4, 13)
    S_BRA               .shgu_path, PRED_P0, CTRL_ALU(5)

    ; Routed path: CTA(0,0) warp 0 normalizes sprob[0..7], all CTAs run Q4_GATE_UP_ROWS
    S_LOP3_R            R1, R1, R2, LOP3_OR, CTRL_WAIT(3, 6)
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_BRA               .routed_proj, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_GE, P0, R0, 32, CTRL_YLD(13)
    S_BRA               .routed_proj, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R8,  0x1a0, CTRL_ALU(1)
    S_MOV_C0            R9,  0x1a4, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1a8, CTRL_ALU(6)
    S_LOP3_I            R2, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R2, 4, R8, CTRL_ALU(6)
    S_LDG_E             R13, R8, 0, CTRL_WR(0, 2)
    S_SHFL_IDX          R14, R13, 0, CTRL_WR_WAIT(1, 1, 2)
    S_FSUB_R            R13, R13, R14, CTRL_WAIT(2, 6)
    S_FMUL_I            R13, R13, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R13, R13, CTRL_WR(2, 2)
    S_MOV_R             R15, R13, CTRL_WAIT(4, 6)
    %assign _sd 4
    %rep 3
        S_SHFL_BFLY     R14, R15, _sd, CTRL_WR(0, 2)
        S_FADD_R        R15, R15, R14, CTRL_WAIT(1, 6)
        %assign _sd (_sd >> 1)
    %endrep
    S_MUFU              MUFU_RCP, R15, R15, CTRL_WR(2, 2)
    S_FMUL_R            R15, R15, R12, CTRL_WAIT(4, 6)
    S_FMUL_R            R13, R13, R15, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R0, 8, CTRL_YLD(13)
    S_STG_E             R8, 0, R13, CTRL_RD(5, 1), PRED_P0
    S_BRA               .routed_proj, PRED_PT, CTRL_WAIT(32, 5)

.shgu_path:
    ; Shared Q8_0 Gate + Up + SwiGLU (K=2048, 1 warp/row, 4 rows/CTA, ZERO BAR.SYNC!)
    S_MOV_C0            R3,  0x178, CTRL_ALU(1)             ; M (sharedwidth == ffwidth)
    S_MOV_C0            R6,  0x1b8, CTRL_ALU(1)             ; w_sg_va
    S_MOV_C0            R7,  0x1bc, CTRL_ALU(1)
    S_MOV_C0            R14, 0x1c0, CTRL_ALU(1)             ; w_su_va
    S_MOV_C0            R15, 0x1c4, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; imma_q
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x190, CTRL_ALU(1)             ; imma_sc
    S_MOV_C0            R13, 0x194, CTRL_ALU(1)
    S_MOV_C0            R2,  0x1c8, CTRL_ALU(6)             ; sg_row_stride (2176)

    S_SHF_R_U32_I       R4, R0, 5, CTRL_WAIT(3, 1)          ; warp (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)   ; lane (0..31)
    S_IMAD_I            R1, R1, 4, R4, CTRL_ALU(6)          ; row
    S_ISETP_U32_R       CMP_GE, P0, R1, R3, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_R   R6,  R1, R2, R6,  CTRL_ALU(1)       ; sg_row_base
    S_IMAD_WIDE_U32_R   R14, R1, R2, R14, CTRL_ALU(6)       ; su_row_base
    S_IMAD_I            R2,  R0, 2,  RZ,  CTRL_ALU(6)
    S_IADD3_I           R2,  R2, 2048, RZ, CTRL_ALU(6)      ; 2048 + lane*2
    S_IMAD_WIDE_U32_I   R10, R2, 1,  R6,  CTRL_ALU(1)       ; wgsc_ptr
    S_IMAD_WIDE_U32_I   R4,  R2, 1,  R14, CTRL_ALU(1)       ; wusc_ptr
    S_IMAD_WIDE_U32_I   R6,  R0, 32, R6,  CTRL_ALU(1)       ; wg_ptr
    S_IMAD_WIDE_U32_I   R14, R0, 32, R14, CTRL_ALU(1)       ; wu_ptr
    S_IMAD_WIDE_U32_I   R8,  R0, 32, R8,  CTRL_ALU(1)       ; xq_ptr
    S_IMAD_WIDE_U32_I   R12, R0, 8,  R12, CTRL_ALU(6)       ; xsc_ptr

    ; Half 0 loads: wg (bar 0), wu (bar 1), x (bar 2), scales (bar 3)
    S_LDG_E_128         R16, R6,  0,  CTRL_WR(0, 1)
    S_LDG_E_128         R20, R6,  16, CTRL_WR(0, 1)
    S_LDG_E_U16         R40, R10, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R24, R14, 0,  CTRL_WR(1, 1)
    S_LDG_E_128         R28, R14, 16, CTRL_WR(1, 1)
    S_LDG_E_U16         R41, R4,  0,  CTRL_WR(1, 1)
    S_LDG_E_128         R32, R8,  0,  CTRL_WR(2, 1)
    S_LDG_E_128         R36, R8,  16, CTRL_WR(2, 1)
    S_LDG_E             R42, R12, 0,  CTRL_WR(2, 2)

    ; Half 0 gate dot (wait bar 0 + bar 2 = mask 5)
    S_IDP4A_S8          R44, R16, R32, RZ,  CTRL_WAIT(5, 1)
    S_IDP4A_S8          R45, R20, R36, RZ,  CTRL_ALU(4)
    S_IDP4A_S8          R44, R17, R33, R44, CTRL_ALU(1)
    S_IDP4A_S8          R45, R21, R37, R45, CTRL_ALU(4)
    S_IDP4A_S8          R44, R18, R34, R44, CTRL_ALU(1)
    S_IDP4A_S8          R45, R22, R38, R45, CTRL_ALU(4)
    S_IDP4A_S8          R44, R19, R35, R44, CTRL_ALU(1)
    S_IDP4A_S8          R45, R23, R39, R45, CTRL_ALU(5)
    S_F16_TO_F32_H0     R43, R40, CTRL_ALU(1)
    S_IADD3_R           R44, R44, R45, RZ, CTRL_ALU(5)
    S_I2F_S32           R44, R44, CTRL_WR(4, 2)
    ; Prefetch Half 1 gate (bar 0) overlapped with Half 0 up dot!
    S_LDG_E_128         R16, R6,  1024, CTRL_WR(0, 1)
    S_LDG_E_128         R20, R6,  1040, CTRL_WR(0, 1)
    S_LDG_E_U16         R40, R10, 64,   CTRL_WR(0, 1)
    S_FMUL_R            R43, R43, R42, CTRL_ALU(5)
    S_FMUL_R            R48, R44, R43, CTRL_WAIT(16, 4)     ; acc_g = half0

    ; Half 0 up dot (wait bar 1 = mask 2)
    S_IDP4A_S8          R46, R24, R32, RZ,  CTRL_WAIT(2, 1)
    S_IDP4A_S8          R47, R28, R36, RZ,  CTRL_ALU(4)
    S_IDP4A_S8          R46, R25, R33, R46, CTRL_ALU(1)
    S_IDP4A_S8          R47, R29, R37, R47, CTRL_ALU(4)
    S_IDP4A_S8          R46, R26, R34, R46, CTRL_ALU(1)
    S_IDP4A_S8          R47, R30, R38, R47, CTRL_ALU(4)
    S_IDP4A_S8          R46, R27, R35, R46, CTRL_ALU(1)
    S_IDP4A_S8          R47, R31, R39, R47, CTRL_ALU(5)
    S_F16_TO_F32_H0     R43, R41, CTRL_ALU(1)
    S_IADD3_R           R46, R46, R47, RZ, CTRL_ALU(5)
    S_I2F_S32           R46, R46, CTRL_WR(5, 2)
    S_FMUL_R            R43, R43, R42, CTRL_ALU(5)
    S_FMUL_R            R49, R46, R43, CTRL_WAIT(32, 4)     ; acc_u = half0

    ; Half 1 up (bar 1) + Half 1 x (bar 2)
    S_LDG_E_128         R24, R14, 1024, CTRL_WR(1, 1)
    S_LDG_E_128         R28, R14, 1040, CTRL_WR(1, 1)
    S_LDG_E_U16         R41, R4,  64,   CTRL_WR(1, 1)
    S_LDG_E_128         R32, R8,  1024, CTRL_WR(2, 1)
    S_LDG_E_128         R36, R8,  1040, CTRL_WR(2, 1)
    S_LDG_E             R42, R12, 256,  CTRL_WR(2, 2)

    ; Half 1 gate dot (wait bar 0 + bar 2 = mask 5)
    S_IDP4A_S8          R44, R16, R32, RZ,  CTRL_WAIT(5, 1)
    S_IDP4A_S8          R45, R20, R36, RZ,  CTRL_ALU(4)
    S_IDP4A_S8          R44, R17, R33, R44, CTRL_ALU(1)
    S_IDP4A_S8          R45, R21, R37, R45, CTRL_ALU(4)
    S_IDP4A_S8          R44, R18, R34, R44, CTRL_ALU(1)
    S_IDP4A_S8          R45, R22, R38, R45, CTRL_ALU(4)
    S_IDP4A_S8          R44, R19, R35, R44, CTRL_ALU(1)
    S_IDP4A_S8          R45, R23, R39, R45, CTRL_ALU(5)
    S_F16_TO_F32_H0     R43, R40, CTRL_ALU(1)
    S_IADD3_R           R44, R44, R45, RZ, CTRL_ALU(5)
    S_I2F_S32           R44, R44, CTRL_WR(4, 2)
    S_FMUL_R            R43, R43, R42, CTRL_ALU(5)
    S_FFMA_R            R48, R44, R43, R48, CTRL_WAIT(16, 4)

    ; Half 1 up dot (wait bar 1 = mask 2)
    S_IDP4A_S8          R46, R24, R32, RZ,  CTRL_WAIT(2, 1)
    S_IDP4A_S8          R47, R28, R36, RZ,  CTRL_ALU(4)
    S_IDP4A_S8          R46, R25, R33, R46, CTRL_ALU(1)
    S_IDP4A_S8          R47, R29, R37, R47, CTRL_ALU(4)
    S_IDP4A_S8          R46, R26, R34, R46, CTRL_ALU(1)
    S_IDP4A_S8          R47, R30, R38, R47, CTRL_ALU(4)
    S_IDP4A_S8          R46, R27, R35, R46, CTRL_ALU(1)
    S_IDP4A_S8          R47, R31, R39, R47, CTRL_ALU(5)
    S_F16_TO_F32_H0     R43, R41, CTRL_ALU(1)
    S_IADD3_R           R46, R46, R47, RZ, CTRL_ALU(5)
    S_I2F_S32           R46, R46, CTRL_WR(5, 2)
    S_FMUL_R            R43, R43, R42, CTRL_ALU(5)
    S_FFMA_R            R49, R46, R43, R49, CTRL_WAIT(32, 6)

    ; Warp reduce R48 (gate) & R49 (up)
    %assign _sd 16
    %rep 5
        S_SHFL_BFLY     R44, R48, _sd, CTRL_WR(0, 1)
        S_SHFL_BFLY     R45, R49, _sd, CTRL_WR(1, 2)
        S_FADD_R        R48, R48, R44, CTRL_WAIT(1, 1)
        S_FADD_R        R49, R49, R45, CTRL_WAIT(2, 6)
        %assign _sd (_sd >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x1b0, CTRL_ALU(1)              ; sgate_va
    S_MOV_C0            R7, 0x1b4, CTRL_ALU(1)
    S_MOV_I             R24, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R25, F32_POS_80, CTRL_ALU(1)
    S_FMUL_I            R26, R48, F32_NEG_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R26, R26, R24, CTRL_ALU(6)
    S_FMIN_R            R26, R26, R25, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R26, R26, CTRL_WR(0, 2)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R26, R26, CTRL_WR(0, 2)
    S_FMUL_R            R48, R48, R26, CTRL_WAIT(1, 6)
    S_FMUL_R            R48, R48, R49, CTRL_ALU(6)
    S_STG_E             R6, 0, R48, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)

%endmacro

KERNEL k_moe_gu_shared_dp4a_softmax
    D2_GU_SHARED_HEAD
.routed_proj:
    Q4_GATE_UP_ROWS

; ============================================================================
; D2 Cut 2: k_moe_down_q5k_shared_accum   (-DNO_D2_MOE_DOWN_SH)
; k_moe_down_q5k_accum's K == 512 path plus the shared-expert down projection
; (k_gemv_q8_planar, flags = add_res | mul_sigmoid) for the same row, in one QMD.
; The shared row and its 512 sgate inputs are loaded under the routed loop, so
; the shared GEMV adds no memory round trip and the 40 planar QMDs go away. The
; per-lane math, both warp reductions and the two residual adds keep the order of
; the two kernels they replace (bit-identical sx). Needs sgate before this QMD
; (D2 Cut 3 fuses the shared gate/up into the routed gate/up QMD).
;   grid = (N / 4, 1, 1), block = 128, regs = 90, shmem = 0x400
;   c0[0x160..0x19b] as k_moe_down_q5k_accum (K = 512, add_res = 1)
;   c0[0x1a0] u64 sgate_va  c0[0x1a8] u64 w_sd_va (planar Q8_0)
;   c0[0x1b0] u64 ssroute_va  c0[0x1b8] u32 sd_row_stride (K + K/16 = 544)
; ============================================================================
%macro SHD_Q8_BLK 3
    ; EMIT_Q8_COMPUTE_BLK (Q8_PLANAR=1) on preloaded registers:
    ; %1 = qs pair (w0, w1), %2 = d (f16), %3 = x0..x7. Accumulates into R29.
    S_F16_TO_F32_H0     R34, %2, CTRL_ALU(1)
    S_LOP3_R            R30, (%1 + 0), R5, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R31, (%1 + 1), R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R32, R30, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, R30, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R30, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(3)
    S_LOP3_3I           R26, R32, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R32, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1_M128, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1_M128, CTRL_ALU(2)
    S_FMUL_R            R35, R24, (%3 + 0), CTRL_ALU(1)
    S_FMUL_R            R36, R25, (%3 + 1), CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R31, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, R31, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FFMA_R            R35, R26, (%3 + 2), R35, CTRL_ALU(1)
    S_FFMA_R            R36, R27, (%3 + 3), R36, CTRL_ALU(1)
    S_LOP3_3I           R25, R31, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R33, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R33, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(3)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1_M128, CTRL_ALU(3)
    S_FFMA_R            R35, R24, (%3 + 4), R35, CTRL_ALU(1)
    S_FFMA_R            R36, R25, (%3 + 5), R36, CTRL_ALU(3)
    S_FFMA_R            R35, R26, (%3 + 6), R35, CTRL_ALU(1)
    S_FFMA_R            R36, R27, (%3 + 7), R36, CTRL_ALU(4)
    S_FADD_R            R35, R35, R36, CTRL_ALU(4)
    S_FFMA_R            R29, R35, R34, R29, CTRL_ALU(3)
%endmacro

KERNEL k_moe_down_q5k_shared_accum
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)   ; cta_x
    S_S2R               R44, SR_CTAID_Y, CTRL_WR(2, 1)  ; tok (0..batch-1)
    S_MOV_C0            R40, 0x194, CTRL_ALU(1)         ; topk
    S_MOV_C0            R45, 0x190, CTRL_ALU(1)         ; row_stride
    S_MOV_C0            R47, 0x188, CTRL_ALU(1)         ; N
    S_MOV_C0            R54, 0x160, CTRL_ALU(1)         ; w_va
    S_MOV_C0            R55, 0x164, CTRL_ALU(1)
    S_MOV_C0            R56, 0x168, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R57, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R58, 0x18c, CTRL_ALU(1)         ; K
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R37, F32_ZERO, CTRL_ALU(1)      ; row_acc = 0.0f
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(4)

    ; Cooperatively cache sids[tok, 0..topk-1] & sprob[tok, 0..topk-1] in SMEM ONCE!
    ; Uniform warp branch (Warps 1..3 skip; Warp 0 stays 100% converged with @P0 predication!)
    S_ISETP_U32_I       CMP_GE, P1, R0, 32, CTRL_WAIT_YLD(7, 13)
    S_BRA               .q5s_smem_wait, PRED_P1, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P0, R0, R40, CTRL_YLD(13)
    S_IMAD_R            R5, R44, R40, R0, CTRL_ALU(6)
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)
    S_MOV_C0            R17, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)
    S_MOV_C0            R19, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R5, 4, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R5, 4, R18, CTRL_ALU(6)
    S_LDG_E             R12, R16, 0, CTRL_WR(3, 1), PRED_P0
    S_LDG_E             R13, R18, 0, CTRL_WR(4, 1), PRED_P0
    S_SHL_I             R14, R0, 2, CTRL_ALU(6)
    S_STS               R14, 0,   R12, CTRL_RD_WAIT(RB120(2), 8, 1),  PRED_P0
    S_STS               R14, 128, R13, CTRL_RD_WAIT(RB120(2), 16, 4), PRED_P0
.q5s_smem_wait:
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)          ; SM120: STS read R12..R14 (3.8)

    ; Assign 1 row per warp (4 rows/CTA): no more BAR.SYNC needed!
    S_SHF_R_U32_I       R38, R0, 5, CTRL_ALU(1)         ; warp (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)
    S_IMAD_I            R1, R1, 4, R38, CTRL_ALU(6)     ; row = cta_x*4 + warp
    S_ISETP_U32_R       CMP_GE, P0, R1, R47, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(1)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(1)

    ; Precompute lane offsets ONCE: R39 = 48 + lane*4, R46 = 16 + (lane&7)*4
    S_SHL_I             R39, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R46, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R39, R39, 48, RZ, CTRL_ALU(1)
    S_SHL_I             R46, R46, 2, CTRL_ALU(6)
    S_IADD3_I           R46, R46, 16, RZ, CTRL_ALU(1)

    ; Base x_ptr for (tok, rank=0, lane): x_va + (tok*topk*K + c*64 + off4)*4
    S_IMAD_R            R15, R44, R40, RZ, CTRL_ALU(6)  ; tok * topk
    S_IMAD_R            R15, R15, R58, RZ, CTRL_ALU(6)  ; tok * topk * K
    S_IMAD_WIDE_U32_I   R56, R15, 4, R56, CTRL_ALU(6)
    S_SHF_R_U32_I       R15, R0, 3, CTRL_ALU(1)         ; c = lane >> 3
    S_LOP3_I            R20, R0, 7, LOP3_AND, CTRL_ALU(6) ; lane & 7
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)        ; off4 * 4 bytes
    S_IMAD_I            R15, R15, 256, R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R56, R15, 1, R56, CTRL_ALU(6)   ; x_tok_lane_base!

    ; --- K == 512 2-Stage Pipelined Loop Across All topk Experts ---
    S_LDS               R59, RZ, 0,   CTRL_WR(5, 1)     ; eid[0] (bar 5)
    S_LDS               R41, RZ, 128, CTRL_WR(5, 1)     ; prob[0] (bar 5)
    S_MOV_R             R8,  R56, CTRL_ALU(1)
    S_MOV_R             R9,  R57, CTRL_ALU(1)
    S_MOV_I             R38, 0, CTRL_ALU(4)             ; rank = 0

    S_IMAD_R            R59, R59, R47, R1, CTRL_WAIT(32, 6) ; eid[0]*N + row
    S_IMAD_WIDE_U32_R   R6,  R59, R45, R54, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R39, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R46, 1, R6, CTRL_ALU(6)

    ; Prologue: load expert 0 Stage A (blk 0) + x[0, 0]
    S_LDG_E_128         R12, R6,  0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R30, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R31, R42, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)

    ; Shared expert row (planar Q8_0 K=512 + sgate) -> R62..R83 on wr bar 0. Bar 0 is the
    ; loop's read barrier; its first wait (step 3) comes after Stage A's own data wait.
    S_MOV_C0            R84, 0x1a8, CTRL_ALU(1)         ; w_sd_va (planar)
    S_MOV_C0            R85, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R88, 0x1a0, CTRL_ALU(1)         ; sgate_va
    S_MOV_C0            R89, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R60, 0x1b8, CTRL_ALU(6)         ; sd row_stride
    S_IMAD_WIDE_U32_R   R84, R1, R60, R84, CTRL_ALU(1)  ; row base
    S_SHF_R_U32_I       R60, R0, 2, CTRL_ALU(5)
    S_SHL_I             R60, R60, 1, CTRL_ALU(5)
    S_IADD3_I           R60, R60, 512, RZ, CTRL_ALU(5)  ; K + (lane >> 2) * 2
    S_IMAD_WIDE_U32_I   R86, R60, 1, R84, CTRL_ALU(1)   ; d_ptr
    S_IMAD_WIDE_U32_I   R84, R0, 8, R84, CTRL_ALU(1)    ; q_ptr
    S_IMAD_WIDE_U32_I   R88, R0, 32, R88, CTRL_ALU(6)   ; x_ptr
    S_LDG_E_64          R62, R84, 0,    CTRL_WR(0, 1)
    S_LDG_E_64          R64, R84, 256,  CTRL_WR(0, 1)
    S_LDG_E_U16         R66, R86, 0,    CTRL_WR(0, 1)
    S_LDG_E_U16         R67, R86, 16,   CTRL_WR(0, 1)
    S_LDG_E_128         R68, R88, 0,    CTRL_WR(0, 1)
    S_LDG_E_128         R72, R88, 16,   CTRL_WR(0, 1)
    S_LDG_E_128         R76, R88, 1024, CTRL_WR(0, 1)
    S_LDG_E_128         R80, R88, 1040, CTRL_WR(0, 2)

.q5s_lp:
    ; 1. Issue Stage B (blk 1 of current expert at +176) overlapped with Stage A compute!
    S_LDG_E_128         R48, R6,  Q5K_BLOCK_BYTES, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R52, R10, Q5K_BLOCK_BYTES, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R53, R42, Q5K_BLOCK_BYTES, CTRL_WR_RD_WAIT(2, 0, 0, 2)

    ; 2. Compute Stage A (blk 0 -> R29 fresh)
    EMIT_Q5K_COMPUTE_STAGE 12, 30, 31, 2, 1

    ; 3. Issue x[r, 1] (L1-resident) and advance R8:R9 by 512*4 = 2048 bytes (wait rd bar 0!)
    S_LDG_E_128         R16, R8, 1024, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8, 1152, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R8,  R28, 2048, R8, CTRL_WAIT(1, 1)

    ; 4. Advance rank and prefetch NEXT expert's Stage A (blk 0) overlapped with Stage B compute!
    S_IADD3_I           R38, R38, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R38, R40, CTRL_YLD(13)
    S_SHL_I             R60, R38, 2, CTRL_ALU(6), PRED_P1
    S_LDS               R59, R60, 0, CTRL_WR(5, 4), PRED_P1 ; eid[r+1] (bar 5)
    S_IMAD_R            R59, R59, R47, R1,  CTRL_WAIT(32, 6), PRED_P1
    S_IMAD_WIDE_U32_R   R6,  R59, R45, R54, CTRL_ALU(6), PRED_P1
    S_IMAD_WIDE_U32_I   R10, R39, 1, R6,    CTRL_ALU(1), PRED_P1
    S_IMAD_WIDE_U32_I   R42, R46, 1, R6,    CTRL_ALU(6), PRED_P1
    S_LDG_E_128         R12, R6,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_E             R30, R10, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    S_LDG_E             R31, R42, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1

    ; 5. Compute Stage B (blk 1 -> accumulate into R29; hides next expert Stage A load!)
    EMIT_Q5K_COMPUTE_STAGE 48, 52, 53, 4, 0

    ; 6. row_acc += prob[r] * dot_e (bar 5 clean for prob[r] from prev iter!)
    S_FFMA_R            R37, R29, R41, R37, CTRL_ALU(4)
    S_BRA               .q5s_reduce, PRED_NP1, CTRL_ALU(5)

    ; 7. Load prob[r+1] + x[r+1, 0] and loop!
    S_LDS               R41, R60, 128, CTRL_WR(5, 1)
    S_LDG_E_128         R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    ; Wait bar 5 (prob[r+1]) & bar 0 (Stage A rd) before Stage B uses R6/R10/R42!
    S_NOP               CTRL_WAIT(33, 1)
    S_BRA               .q5s_lp, PRED_PT, CTRL_ALU(5)

.q5s_reduce:
    ; Shared dot: k_gemv_q8_planar's per-lane math for K=512 (two 256-column chunks).
    S_MOV_I             R5, 0x80808080, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_WAIT(1, 4)  ; bar 0: shared row landed
    SHD_Q8_BLK          62, 66, 68
    SHD_Q8_BLK          64, 67, 76

    ; Warp reductions: routed (R37) and shared (R29), each k_*'s own butterfly.
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R37, _d, CTRL_WR(1, 1)
        S_SHFL_BFLY     R21, R29, _d, CTRL_WR(2, 4)
        S_FADD_R        R37, R37, R20, CTRL_WAIT(2, 1)
        S_FADD_R        R29, R29, R21, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6,  0x170, CTRL_ALU(1)         ; y_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R14, 0x1b0, CTRL_ALU(1)         ; ssroute_va
    S_MOV_C0            R15, 0x1b4, CTRL_ALU(4)
    S_IMAD_R            R12, R44, R47, R1, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R44, 4, R14, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R6, R12, 4, R6, CTRL_ALU(6)
    S_LDG_E             R16, R14, 0, CTRL_WR(2, 1)
    S_LDG_E             R20, R6, 0, CTRL_WR(1, 4)
    ; sigmoid(ssroute) exactly as k_gemv_q8_planar's flags bit 1
    S_FMUL_I            R16, R16, F32_NEG_LOG2E, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(2, 4)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(2, 4)
    S_FMUL_R            R29, R29, R16, CTRL_WAIT(4, 6)
    ; y = (routed + y) then (shared * sig) + y: the two QMDs' adds in their order.
    S_FADD_R            R37, R37, R20, CTRL_WAIT(2, 6)
    S_FADD_R            R29, R29, R37, CTRL_ALU(6)
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    FINISH

; ============================================================================
; D2 Cut 6a: k_delta128_dec   (-DNO_D2_DELTA_DEC)
; k_delta128_fast for T == 1. Same per-warp math in the same order (bit-identical
; out and state); what changes is the load schedule: k_delta128_fast waits for the
; A/dt loads to land before it issues the k/q/alpha/beta/v loads (their address
; registers alias the k/q destinations), so every warp paid two memory round
; trips. Here A/dt use their own address registers and all nine loads leave in one
; burst: one round trip per warp, and no loop counter or pointer bumps.
;   grid = (valuewidth / 4, 1, 1), block = 128, regs = 48, shmem = 0x400
;   c0[0x160..0x1b3] as k_delta128_fast (T is ignored, must be 1)
; ============================================================================
KERNEL k_delta128_dec
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)         ; sq_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)         ; sk_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)         ; sv_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)         ; sa_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; sb_va
    S_MOV_C0            R13, 0x184, CTRL_ALU(1)
    S_MOV_C0            R14, 0x198, CTRL_ALU(1)         ; state_va
    S_MOV_C0            R15, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x1a0, CTRL_ALU(1)         ; out_va
    S_MOV_C0            R17, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R18, 0x1a8, CTRL_ALU(1)         ; Hk
    S_MOV_C0            R42, 0x188, CTRL_ALU(1)         ; acoef_va
    S_MOV_C0            R43, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R44, 0x190, CTRL_ALU(1)         ; dt_va
    S_MOV_C0            R45, 0x194, CTRL_ALU(4)

    S_SHF_R_U32_I       R22, R0, 5, CTRL_WAIT(3, 1)     ; warp (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane (0..31)
    S_IMAD_I            R1, R1, 4, R22, CTRL_ALU(6)     ; v_idx = cta*4 + warp
    S_SHF_R_U32_I       R2, R1, 7, CTRL_ALU(6)          ; h = v_idx >> 7

    S_IADD3_I           R23, R18, -1, RZ, CTRL_ALU(6)
    S_LOP3_R            R23, R2, R23, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R24, R0, 2, CTRL_ALU(6)         ; lane * 4
    S_IMAD_I            R23, R23, 128, R24, CTRL_ALU(6) ; kh*128 + lane*4

    S_IMAD_WIDE_U32_I   R4,  R23, 4, R4,  CTRL_ALU(1)   ; q_ptr
    S_IMAD_WIDE_U32_I   R6,  R23, 4, R6,  CTRL_ALU(1)   ; k_ptr
    S_IMAD_WIDE_U32_I   R8,  R1,  4, R8,  CTRL_ALU(1)   ; v_ptr
    S_IMAD_WIDE_U32_I   R10, R2,  4, R10, CTRL_ALU(1)   ; alpha_ptr
    S_IMAD_WIDE_U32_I   R12, R2,  4, R12, CTRL_ALU(1)   ; beta_ptr
    S_IMAD_WIDE_U32_I   R16, R1,  4, R16, CTRL_ALU(1)   ; out_ptr
    S_IMAD_WIDE_U32_I   R42, R2,  4, R42, CTRL_ALU(1)   ; A_ptr
    S_IMAD_WIDE_U32_I   R44, R2,  4, R44, CTRL_ALU(1)   ; dt_ptr
    S_IMAD_I            R25, R1, 128, R24, CTRL_ALU(6)  ; v_idx*128 + lane*4
    S_IMAD_WIDE_U32_I   R14, R25, 4, R14, CTRL_ALU(6)   ; state_ptr

    ; One burst: S, A, dt, k, q, alpha, beta, v (k_delta128_fast's barrier map).
    S_LDG_E_128         R32, R14, 0, CTRL_WR(0, 1)      ; S[0..3] (bar 0)
    S_LDG_E             R22, R42, 0, CTRL_WR(5, 1)      ; A_val (bar 5)
    S_LDG_E             R23, R44, 0, CTRL_WR(5, 1)      ; dt_bias (bar 5)
    S_LDG_E_128         R24, R6,  0, CTRL_WR(1, 1)      ; k[0..3] (bar 1)
    S_LDG_E_128         R28, R4,  0, CTRL_WR(2, 1)      ; q[0..3] (bar 2)
    S_LDG_E             R36, R10, 0, CTRL_WR(3, 1)      ; alpha (bar 3)
    S_LDG_E             R37, R12, 0, CTRL_WR(3, 1)      ; beta (bar 3)
    S_LDG_E             R38, R8,  0, CTRL_WR(4, 1)      ; v (bar 4)
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_YLD(13) ; P5 = (lane == 0)

    ; Exact softplus(alpha + dt_bias) -> g = exp(A * softplus) (wait bar 3+5 = mask 40)
    S_FADD_R            R36, R36, R23, CTRL_WAIT(40, 4)
    S_FMUL_I            R37, R37, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMAX_ABS_R        R39, RZ, R36, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R37, R37, CTRL_WR(3, 1)
    S_FMUL_I            R39, R39, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R39, R39, CTRL_WR(5, 4)
    S_FADD_I            R37, R37, F32_ONE, CTRL_WAIT(8, 1)
    S_FADD_I            R40, R39, F32_ONE, CTRL_WAIT(32, 4)
    S_MUFU              MUFU_RCP, R37, R37, CTRL_WR(3, 1)
    S_FADD_I            R41, R40, 0xbf800000, CTRL_ALU(4)
    S_MUFU              MUFU_RCP, R42, R40, CTRL_WR(5, 1)
    S_FSUB_R            R41, R39, R41, CTRL_ALU(4)
    S_MUFU              MUFU_LG2, R39, R40, CTRL_WR(0, 1)
    S_FMUL_R            R41, R41, R42, CTRL_WAIT(32, 4)
    S_FMAX_R            R36, R36, RZ, CTRL_ALU(1)
    S_FFMA_I            R39, R39, F32_LN2, R41, CTRL_WAIT(1, 6)  ; bar 0: LG2 and S[0..3]
    S_FADD_R            R36, R36, R39, CTRL_ALU(4)
    S_FMUL_R            R36, R36, R22, CTRL_ALU(4)
    S_FMUL_I            R36, R36, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R36, R36, CTRL_WR(5, 1)

    ; dot_sk = sum(S[0..3] * k[0..3]) (wait bar 1)
    S_FMUL_R            R39, R24, R32, CTRL_WAIT(2, 1)
    S_FMUL_R            R40, R25, R33, CTRL_ALU(4)
    S_FFMA_R            R39, R26, R34, R39, CTRL_ALU(1)
    S_FFMA_R            R40, R27, R35, R40, CTRL_ALU(4)
    S_FADD_R            R39, R39, R40, CTRL_ALU(4)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R40, R39, _d, CTRL_WR(0, 4)
        S_FADD_R        R39, R39, R40, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep

    ; delta = beta_sig * (v - g * dot_sk) (wait bar 3+4+5 = mask 56)
    S_FMUL_R            R39, R39, R36, CTRL_WAIT(56, 4)
    S_FSUB_R            R39, R38, R39, CTRL_ALU(4)
    S_FMUL_R            R39, R39, R37, CTRL_ALU(4)

    S_FMUL_R            R32, R32, R36, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R36, CTRL_ALU(1)
    S_FMUL_R            R34, R34, R36, CTRL_ALU(1)
    S_FMUL_R            R35, R35, R36, CTRL_ALU(4)
    S_FFMA_R            R32, R24, R39, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R25, R39, R33, CTRL_ALU(1)
    S_FFMA_R            R34, R26, R39, R34, CTRL_ALU(1)
    S_FFMA_R            R35, R27, R39, R35, CTRL_ALU(4)

    S_FMUL_R            R40, R28, R32, CTRL_WAIT(4, 1)
    S_FMUL_R            R41, R29, R33, CTRL_ALU(4)
    S_FFMA_R            R40, R30, R34, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R31, R35, R41, CTRL_ALU(4)
    S_FADD_R            R40, R40, R41, CTRL_ALU(4)
    S_STG_E_128         R14, 0, R32, CTRL_ALU(1)        ; state write leaves early
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R41, R40, _d, CTRL_WR(0, 4)
        S_FADD_R        R40, R40, R41, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep

    S_FMUL_I            R40, R40, F32_INV_SQRT128, CTRL_ALU(6)
    S_STG_E             R16, 0, R40, CTRL_ALU(6), PRED_P5
    FINISH

; ============================================================================
; D2 Cut 1: k_gemv_q8_dp4a_k4096   (-DNO_D2_Q8_PF)
; k_gemv_q8_dp4a (planar Q8_0 x Q8_1 DP4A, 1 warp/row) for K == 4096, batch 1,
; single matrix: ssm_out and attn_output. k_gemv_q8_dp4a runs K/1024 = 4 loop
; trips and each trip waits for its own loads, so a warp pays four round trips
; on a 512-CTA (single wave) launch. Here the four trips' loads leave in one
; burst on bars 0..3 and the trips then reduce in the original order (same
; per-lane FFMA chain, butterfly and epilogue: bit-identical y).
;   grid = (M / 4, 1, 1), block = 128, regs = 118, shmem = 0x400
;   c0[0x160] u64 w_va (planar), 0x170 u64 y_va, 0x178 u32 M, 0x180 u32 row_stride,
;   0x184 u32 flags (bit0 add_res, bit1 mul_sigmoid), 0x188 u64 scale_va,
;   0x1d0 u64 xq_va, 0x1d8 u64 xsc_va   (k_gemv_q8_dp4a's ABI, K fixed at 4096)
; ============================================================================
%macro Q8PF_LOAD 3
    ; %1 = register base (w 0..7, x 8..15, dw 16, dx 17), %2 = trip, %3 = bar
    S_LDG_E_128         (%1 + 0),  R6,  (%2 * 1024),      CTRL_WR(%3, 1)
    S_LDG_E_128         (%1 + 4),  R6,  (%2 * 1024 + 16), CTRL_WR(%3, 1)
    S_LDG_E_128         (%1 + 8),  R8,  (%2 * 1024),      CTRL_WR(%3, 1)
    S_LDG_E_128         (%1 + 12), R8,  (%2 * 1024 + 16), CTRL_WR(%3, 1)
    S_LDG_E_U16         (%1 + 16), R10, (%2 * 64),        CTRL_WR(%3, 1)
    S_LDG_E             (%1 + 17), R26, (%2 * 256),       CTRL_WR(%3, 1)
%endmacro

%macro Q8PF_TRIP 2
    ; one .q8_int_block trip of k_gemv_q8_dp4a on preloaded registers; %2 = bar mask
    S_IDP4A_S8          R24, (%1 + 0), (%1 + 8),  RZ, CTRL_WAIT(%2, 1)
    S_IDP4A_S8          R25, (%1 + 4), (%1 + 12), RZ, CTRL_ALU(4)
    S_IDP4A_S8          R24, (%1 + 1), (%1 + 9),  R24, CTRL_ALU(1)
    S_IDP4A_S8          R25, (%1 + 5), (%1 + 13), R25, CTRL_ALU(4)
    S_IDP4A_S8          R24, (%1 + 2), (%1 + 10), R24, CTRL_ALU(1)
    S_IDP4A_S8          R25, (%1 + 6), (%1 + 14), R25, CTRL_ALU(4)
    S_IDP4A_S8          R24, (%1 + 3), (%1 + 11), R24, CTRL_ALU(1)
    S_IDP4A_S8          R25, (%1 + 7), (%1 + 15), R25, CTRL_ALU(4)
    S_F16_TO_F32_H0     R34, (%1 + 16), CTRL_ALU(1)
    S_IADD3_R           R24, R24, R25, RZ, CTRL_ALU(6)
    S_I2F_S32           R24, R24, CTRL_WR(4, 1)
    S_FMUL_R            R34, R34, (%1 + 17), CTRL_ALU(4)
    S_FFMA_R            R29, R24, R34, R29, CTRL_WAIT(16, 4)
%endmacro

KERNEL k_gemv_q8_dp4a_k4096
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R38, 0x170, CTRL_ALU(1)         ; y_va
    S_MOV_C0            R39, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x1d0, CTRL_ALU(1)          ; xq_va
    S_MOV_C0            R9, 0x1d4, CTRL_ALU(1)
    S_MOV_C0            R26, 0x1d8, CTRL_ALU(1)         ; xsc_va
    S_MOV_C0            R27, 0x1dc, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R14, R0, 5, CTRL_WAIT(3, 1)     ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_IMAD_I            R1, R1, 4, R14, CTRL_ALU(6)     ; row
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_IMAD_WIDE_U32_I   R38, R1, 4, R38, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)
    S_IMAD_I            R14, R0, 2, RZ, CTRL_ALU(6)
    S_IADD3_I           R14, R14, 4096, RZ, CTRL_ALU(5) ; K + lane*2
    S_IMAD_WIDE_U32_I   R10, R14, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R0, 32, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R0, 32, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R0, 8, R26, CTRL_ALU(6)

    Q8PF_LOAD           40, 0, 0
    Q8PF_LOAD           60, 1, 1
    Q8PF_LOAD           80, 2, 2
    Q8PF_LOAD           100, 3, 3

    Q8PF_TRIP           40, 1
    Q8PF_TRIP           60, 2
    Q8PF_TRIP           80, 4
    Q8PF_TRIP           100, 8

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R12, 0x184, CTRL_ALU(6)         ; flags
    S_LOP3_I            R13, R12, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_BRA               .q8pf_chk_res, PRED_P2, CTRL_ALU(5)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)
    S_LDG_E             R16, R14, 0, CTRL_WR(2, 4)
    S_FMUL_I            R16, R16, F32_NEG_LOG2E, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(2, 4)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(2, 4)
    S_FMUL_R            R29, R29, R16, CTRL_WAIT(4, 6)

.q8pf_chk_res:
    S_LOP3_I            R13, R12, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_BRA               .q8pf_store, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R38, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_STG_E             R38, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.q8pf_store:
    S_STG_E             R38, 0, R29, CTRL_ALU(6)
    FINISH

; ============================================================================
; D3 decode pack. Each kernel below replaces one D2 decode kernel for the 35B shape and
; keeps its per-lane op order, so sx, the router logits and the tokens are bit-identical.
; host_graph.asm picks them unless -DNO_D3_ROUTER_FP16, -DNO_D3_Q8_K2048,
; -DNO_D3_Q8_K4096_4W, -DNO_D3_MOE_DOWN_4W or -DNO_D3_MOE_GU_SMEM is given
; (-DD3_K4096_4W picks the 4-warp K=4096 variant). tests/check_d3_decode.py runs each
; one next to the kernel it replaces in tests/sass_emu.py on real 35B tensors;
; tests/sm120_sched_check.py checks guard distance, scoreboards and register tuples.
; ============================================================================

; ============================================================================
; D3 Cut 2: k_gemv_q8_dp4a_k2048   (-DNO_D3_Q8_K2048)
; k_gemv_q8_dp4a (planar Q8_0 x Q8_1 DP4A, 1 warp/row) for K == 2048, batch 1:
; attn_qkv+gate+alpha+beta and q+k+v (multi_proj) and any single K=2048 matrix.
; k_gemv_q8_dp4a runs two loop trips and each waits for its own W and X loads.
; Here both trips' W loads leave in one burst, and the CTA stages X (imma_q
; 2048 B + imma_sc 512 B, L2 reads) in shared memory once for its four warps.
; Each lane runs the same two-trip DP4A/FFMA chain, butterfly and epilogue as
; k_gemv_q8_dp4a (bit-identical y). Rows past the end skip the W loads and
; exit after the staging barrier.
;   grid = (rows / 4, 1, 1), block = 128, regs = 56, shmem = 0xc00
;   c0[0x160..0x1dc] as k_gemv_q8_dp4a (K fixed at 2048, ctaid_y == 0)
; ============================================================================
%macro D3_Q8_TRIP 5
    ; %1 = w (8 regs), %2 = x (8 regs), %3 = dw (f16), %4 = xsc, %5 = wait mask.
    ; Same op order as Q8PF_TRIP. Temps R13..R15, acc R29.
    S_IDP4A_S8          R13, (%1 + 0), (%2 + 0), RZ,  CTRL_WAIT(%5, 1)
    S_IDP4A_S8          R14, (%1 + 4), (%2 + 4), RZ,  CTRL_ALU(4)
    S_IDP4A_S8          R13, (%1 + 1), (%2 + 1), R13, CTRL_ALU(1)
    S_IDP4A_S8          R14, (%1 + 5), (%2 + 5), R14, CTRL_ALU(4)
    S_IDP4A_S8          R13, (%1 + 2), (%2 + 2), R13, CTRL_ALU(1)
    S_IDP4A_S8          R14, (%1 + 6), (%2 + 6), R14, CTRL_ALU(4)
    S_IDP4A_S8          R13, (%1 + 3), (%2 + 3), R13, CTRL_ALU(1)
    S_IDP4A_S8          R14, (%1 + 7), (%2 + 7), R14, CTRL_ALU(4)
    S_F16_TO_F32_H0     R15, %3, CTRL_ALU(1)
    S_IADD3_R           R13, R13, R14, RZ, CTRL_ALU(6)
    S_I2F_S32           R13, R13, CTRL_WR(5, 1)
    S_FMUL_R            R15, R15, %4, CTRL_ALU(4)
    S_FFMA_R            R29, R13, R15, R29, CTRL_WAIT(32, 4)
%endmacro

KERNEL k_gemv_q8_dp4a_k2048
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M0
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w0_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)         ; y0_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)         ; flags
    S_MOV_C0            R34, 0x1d0, CTRL_ALU(1)         ; xq_va
    S_MOV_C0            R35, 0x1d4, CTRL_ALU(1)
    S_MOV_C0            R36, 0x1d8, CTRL_ALU(1)         ; xsc_va
    S_MOV_C0            R37, 0x1dc, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    ; X staging loads: thread t copies xq[16t, +16) and, for t < 32, xsc[16t, +16).
    S_SHL_I             R5, R0, 4, CTRL_WAIT(3, 6)      ; tid * 16
    S_ISETP_U32_I       CMP_LT, P5, R0, 32, CTRL_YLD(13) ; P5 = tid < 32
    S_IMAD_WIDE_U32_I   R34, R5, 1, R34, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R5, 1, R36, CTRL_ALU(5)
    S_LDG_E_128_STRONG_GPU R48, R34, 0, CTRL_WR(2, 1)
    S_LDG_E_128_STRONG_GPU R52, R36, 0, CTRL_WR(2, 1), PRED_P5

    S_SHF_R_U32_I       R14, R0, 5, CTRL_ALU(1)         ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_IMAD_I            R1, R1, 4, R14, CTRL_ALU(6)     ; g_row = ctaid_x*4 + warp

    ; Matrix select (k_gemv_q8_dp4a's), P6 = row past the end (no exit before the barrier)
    S_LOP3_I            R13, R12, 4, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R13, 0, CTRL_YLD(13)
    S_BRA               .k2_single, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R14, 0x1a4, CTRL_ALU(6)         ; total_M
    S_ISETP_U32_R       CMP_GE, P6, R1, R14, CTRL_YLD(13)
    S_BRA               .k2_stage, PRED_P6, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P0, R1, R2, CTRL_YLD(13)
    S_BRA               .k2_sel_done, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R14, 0x1a0, CTRL_ALU(6)         ; M01
    S_ISETP_U32_R       CMP_LT, P0, R1, R14, CTRL_YLD(13)
    S_BRA               .k2_m23, PRED_NP0, CTRL_ALU(5)
    S_ISUB_R            R1, R1, R2, CTRL_ALU(1)
    S_MOV_C0            R6, 0x190, CTRL_ALU(1)
    S_MOV_C0            R7, 0x194, CTRL_ALU(1)
    S_MOV_C0            R8, 0x198, CTRL_ALU(1)
    S_MOV_C0            R9, 0x19c, CTRL_ALU(4)
    S_BRA               .k2_sel_done, PRED_PT, CTRL_ALU(5)
.k2_m23:
    S_MOV_C0            R15, 0x1b8, CTRL_ALU(6)         ; M012
    S_ISETP_U32_R       CMP_LT, P0, R1, R15, CTRL_YLD(13)
    S_BRA               .k2_m3, PRED_NP0, CTRL_ALU(5)
    S_ISUB_R            R1, R1, R14, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R7, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R8, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R9, 0x1b4, CTRL_ALU(4)
    S_BRA               .k2_sel_done, PRED_PT, CTRL_ALU(5)
.k2_m3:
    S_ISUB_R            R1, R1, R15, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1c0, CTRL_ALU(1)
    S_MOV_C0            R7, 0x1c4, CTRL_ALU(1)
    S_MOV_C0            R8, 0x1c8, CTRL_ALU(1)
    S_MOV_C0            R9, 0x1cc, CTRL_ALU(4)
    S_BRA               .k2_sel_done, PRED_PT, CTRL_ALU(5)
.k2_single:
    S_ISETP_U32_R       CMP_GE, P6, R1, R2, CTRL_YLD(13)
    S_BRA               .k2_stage, PRED_P6, CTRL_ALU(5)
.k2_sel_done:
    ; Both trips' W in one burst: trip 0 -> R16..R23, R24 (bar 0); trip 1 -> R40..R47, R25 (bar 1)
    S_IMAD_WIDE_U32_I   R8, R1, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)     ; row base
    S_IMAD_I            R14, R0, 2, RZ, CTRL_ALU(6)
    S_IADD3_I           R14, R14, 2048, RZ, CTRL_ALU(6) ; K + lane*2
    S_IMAD_WIDE_U32_I   R10, R14, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R0, 32, R6, CTRL_ALU(6)
    S_LDG_E_128         R16, R6,  0,    CTRL_WR(0, 1)
    S_LDG_E_128         R20, R6,  16,   CTRL_WR(0, 1)
    S_LDG_E_U16         R24, R10, 0,    CTRL_WR(0, 1)
    S_LDG_E_128         R40, R6,  1024, CTRL_WR(1, 1)
    S_LDG_E_128         R44, R6,  1040, CTRL_WR(1, 1)
    S_LDG_E_U16         R25, R10, 64,   CTRL_WR(1, 1)

.k2_stage:
    ; SM120: STS read R5/R48../R52.. after the barrier lets the warp go (3.7): rd bar 3.
    S_STS_128           R5, 0,    R48, CTRL_RD_WAIT(RB120(3), 4, 1)
    S_STS_128           R5, 2048, R52, CTRL_RD(RB120(3), 1), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(WB120(8), 6)
    S_EXIT              PRED_P6, CTRL_ALU(4)

    ; X from SMEM: trip 0 -> R32..R39 + R26 (bar 3), trip 1 -> R48..R55 + R27 (bar 4)
    S_SHL_I             R5, R0, 5, CTRL_ALU(1)          ; lane * 32
    S_SHL_I             R3, R0, 3, CTRL_ALU(6)          ; lane * 8
    S_LDS_128           R32, R5, 0,    CTRL_WR(3, 1)
    S_LDS_128           R36, R5, 16,   CTRL_WR(3, 1)
    S_LDS               R26, R3, 2048, CTRL_WR(3, 1)
    S_LDS_128           R48, R5, 1024, CTRL_WR(4, 1)
    S_LDS_128           R52, R5, 1040, CTRL_WR(4, 1)
    S_LDS               R27, R3, 2304, CTRL_WR(4, 2)

    D3_Q8_TRIP          R16, R32, R24, R26, 9           ; bars 0 + 3
    D3_Q8_TRIP          R40, R48, R25, R27, 18          ; bars 1 + 4

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LOP3_I            R13, R12, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_BRA               .k2_chk_res, PRED_P2, CTRL_ALU(5)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)
    S_LDG_E             R16, R14, 0, CTRL_WR(2, 4)
    S_FMUL_I            R16, R16, F32_NEG_LOG2E, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(2, 4)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(2, 4)
    S_FMUL_R            R29, R29, R16, CTRL_WAIT(4, 6)

.k2_chk_res:
    S_LOP3_I            R13, R12, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_BRA               .k2_store, PRED_P2, CTRL_ALU(5)
    S_LDG_E             R20, R8, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
    S_STG_E             R8, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.k2_store:
    S_STG_E             R8, 0, R29, CTRL_ALU(6)
    FINISH

; ============================================================================
; D3 Cut 3: k_gemv_q8_dp4a_k4096_2w / _4w   (-DNO_D3_Q8_K4096_4W)
; k_gemv_q8_dp4a_k4096 (ssm_out, attn_output: M = 2048, K = 4096, single matrix)
; with one row per CTA and W warps per row (W = 2: trips 0-1 / 2-3; W = 4: one
; trip each). Warp w loads only its trips (W and X in one burst), turns each
; lane's trip into the pair (float(dot), f16(dw) * xsc) and warps 1..W-1 hand
; their pairs to warp 0 through SMEM. Warp 0 runs the original per-lane FFMA
; chain over trips 0..3 in order, then the same butterfly and epilogue: the y it
; stores is bit-identical to k_gemv_q8_dp4a_k4096. Warp 0 prefetches y (sx,
; L2-direct) at entry, so the residual add costs no round trip at the end.
; 512 CTAs of 4 rows left 2 SMs with a fourth CTA; 2048 single-row CTAs
; spread to 12 or 13 per SM. W = 2 (24 warps/SM) is the default: W = 4 needs
; 48.2 warps/SM, past the 48 an SM holds, so 8 CTAs would run as a second wave.
;   grid = (M, 1, 1), block = 32 * W, regs = 48, shmem = 0x400
;   c0 as k_gemv_q8_dp4a_k4096 (0x160 w_va, 0x170 y_va, 0x178 M, 0x180 row_stride,
;   0x184 flags, 0x188 scale_va, 0x1d0 xq_va, 0x1d8 xsc_va)
; ============================================================================
%macro D3_K4_LOAD 5
    ; %1 = w (8 regs), %2 = x (8 regs), %3 = dw, xsc at %3 + 1, %4 = local trip, %5 = bar
    S_LDG_E_128         (%1 + 0), R6,  (%4 * 1024),      CTRL_WR(%5, 1)
    S_LDG_E_128         (%1 + 4), R6,  (%4 * 1024 + 16), CTRL_WR(%5, 1)
    S_LDG_E_128         (%2 + 0), R8,  (%4 * 1024),      CTRL_WR(%5, 1)
    S_LDG_E_128         (%2 + 4), R8,  (%4 * 1024 + 16), CTRL_WR(%5, 1)
    S_LDG_E_U16         (%3 + 0), R10, (%4 * 64),        CTRL_WR(%5, 1)
    S_LDG_E             (%3 + 1), R26, (%4 * 256),       CTRL_WR(%5, 1)
%endmacro

%macro D3_K4_PAIR 5
    ; Q8PF_TRIP up to its FFMA: %1 = w, %2 = x, %3 = dw (xsc at %3 + 1), %4 = wait mask,
    ; %5 = out pair (%5 = float(dot), %5 + 1 = f16(dw) * xsc) on wr bar 4.
    S_IDP4A_S8          R24, (%1 + 0), (%2 + 0), RZ, CTRL_WAIT(%4, 1)
    S_IDP4A_S8          R25, (%1 + 4), (%2 + 4), RZ, CTRL_ALU(4)
    S_IDP4A_S8          R24, (%1 + 1), (%2 + 1), R24, CTRL_ALU(1)
    S_IDP4A_S8          R25, (%1 + 5), (%2 + 5), R25, CTRL_ALU(4)
    S_IDP4A_S8          R24, (%1 + 2), (%2 + 2), R24, CTRL_ALU(1)
    S_IDP4A_S8          R25, (%1 + 6), (%2 + 6), R25, CTRL_ALU(4)
    S_IDP4A_S8          R24, (%1 + 3), (%2 + 3), R24, CTRL_ALU(1)
    S_IDP4A_S8          R25, (%1 + 7), (%2 + 7), R25, CTRL_ALU(4)
    S_F16_TO_F32_H0     (%5 + 1), (%3 + 0), CTRL_ALU(1)
    S_IADD3_R           R24, R24, R25, RZ, CTRL_ALU(6)
    S_I2F_S32           %5, R24, CTRL_WR(4, 1)
    S_FMUL_R            (%5 + 1), (%5 + 1), (%3 + 1), CTRL_ALU(4)
%endmacro

%macro D3_Q8_K4096_SPLIT 2
    ; %1 = kernel name, %2 = warps per row (2 or 4)
%assign _tpw (4 / %2)
KERNEL %1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R22, 0x170, CTRL_ALU(1)         ; y_va
    S_MOV_C0            R23, 0x174, CTRL_ALU(1)
    S_MOV_C0            R8, 0x1d0, CTRL_ALU(1)          ; xq_va
    S_MOV_C0            R9, 0x1d4, CTRL_ALU(1)
    S_MOV_C0            R26, 0x1d8, CTRL_ALU(1)         ; xsc_va
    S_MOV_C0            R27, 0x1dc, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R14, R0, 5, CTRL_WAIT(3, 1)     ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1) ; lane
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13) ; row = ctaid >= M: the whole CTA exits
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P1, R14, 0, CTRL_YLD(13) ; P1 = warp != 0

    S_IMAD_WIDE_U32_I   R22, R1, 4, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(1)     ; row base
    S_IMAD_I            R15, R14, (_tpw * 1024), RZ, CTRL_ALU(1) ; first trip * 1024
    S_IMAD_I            R13, R14, (_tpw * 64), RZ, CTRL_ALU(1)
    S_IMAD_I            R12, R14, (_tpw * 256), RZ, CTRL_ALU(4)
    S_LDG_E_STRONG_GPU  R28, R22, 0, CTRL_WR(2, 1), PRED_NP1 ; y prefetch (warp 0)
    S_IMAD_I            R15, R0, 32, R15, CTRL_ALU(1)   ; + lane * 32
    S_IMAD_I            R13, R0, 2, R13, CTRL_ALU(1)
    S_IMAD_I            R12, R0, 8, R12, CTRL_ALU(4)
    S_IADD3_I           R13, R13, 4096, RZ, CTRL_ALU(6) ; K + first trip * 64 + lane * 2
    S_IMAD_WIDE_U32_I   R10, R13, 1, R6, CTRL_ALU(1)    ; dw
    S_IMAD_WIDE_U32_I   R6, R15, 1, R6, CTRL_ALU(1)     ; w
    S_IMAD_WIDE_U32_I   R8, R15, 1, R8, CTRL_ALU(1)     ; xq
    S_IMAD_WIDE_U32_I   R26, R12, 1, R26, CTRL_ALU(6)   ; xsc

    D3_K4_LOAD          36, 44, 16, 0, 0
%if _tpw == 2
    D3_K4_LOAD          52, 60, 18, 1, 1
%endif

    ; SMEM slot of this warp's first trip in warp 0's table: ((w - 1) * tpw * 32 + lane) * 8
    S_IMAD_I            R5, R14, (_tpw * 256), RZ, CTRL_ALU(1)
    S_SHL_I             R3, R0, 3, CTRL_ALU(6)
    S_IADD3_R           R5, R5, R3, RZ, CTRL_ALU(6)
    S_IADD3_I           R5, R5, -(_tpw * 256), RZ, CTRL_ALU(6)

    D3_K4_PAIR          36, 44, 16, 1, R30              ; this warp's trips -> R30:R31 (, R32:R33)
%if _tpw == 2
    D3_K4_PAIR          52, 60, 18, 18, R32             ; bar 4: the first pair's I2F read R24
%endif
    ; Warps 1..W-1: hand the pairs to warp 0. Warp 0: its own trips, in order.
    S_STS_64            R5, 0, R30, CTRL_RD_WAIT(RB120(3), 16, 1), PRED_P1
%if _tpw == 2
    S_STS_64            R5, 256, R32, CTRL_RD(RB120(3), 1), PRED_P1
%endif
    S_FFMA_R            R29, R30, R31, R29, CTRL_WAIT(16, 4), PRED_NP1
%if _tpw == 2
    S_FFMA_R            R29, R32, R33, R29, CTRL_ALU(4), PRED_NP1
%endif
    S_BAR_SYNC          CTRL_WAIT(WB120(8), 6)
    S_EXIT              PRED_P1, CTRL_ALU(4)

    S_SHL_I             R3, R0, 3, CTRL_ALU(6)
%assign _t _tpw
%rep (4 - _tpw)
    S_LDS_64            (30 + 2 * (_t - _tpw)), R3, ((_t - _tpw) * 256), CTRL_WR(3, 1)
    %assign _t _t + 1
%endrep
%assign _t _tpw
%rep (4 - _tpw)
%if _t == _tpw
    S_FFMA_R            R29, (30 + 2 * (_t - _tpw)), (31 + 2 * (_t - _tpw)), R29, CTRL_WAIT(8, 4)
%else
    S_FFMA_R            R29, (30 + 2 * (_t - _tpw)), (31 + 2 * (_t - _tpw)), R29, CTRL_ALU(4)
%endif
    %assign _t _t + 1
%endrep

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R12, 0x184, CTRL_ALU(6)         ; flags
    S_LOP3_I            R13, R12, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_BRA               %%chk_res, PRED_P2, CTRL_ALU(5)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)
    S_LDG_E             R16, R14, 0, CTRL_WR(1, 4)
    S_FMUL_I            R16, R16, F32_NEG_LOG2E, CTRL_WAIT(2, 6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(1, 4)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(2, 6)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(1, 4)
    S_FMUL_R            R29, R29, R16, CTRL_WAIT(2, 6)

%%chk_res:
    S_LOP3_I            R13, R12, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_BRA               %%store, PRED_P2, CTRL_ALU(5)
    S_FADD_R            R29, R29, R28, CTRL_WAIT(4, 6)  ; prefetched y (bar 2)
    S_STG_E             R22, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)

%%store:
    S_STG_E             R22, 0, R29, CTRL_WAIT(4, 6)    ; drain the y prefetch first
    FINISH
%endmacro

D3_Q8_K4096_SPLIT k_gemv_q8_dp4a_k4096_2w, 2
D3_Q8_K4096_SPLIT k_gemv_q8_dp4a_k4096_4w, 4

; ============================================================================
; D3 Cut 4: k_moe_down_q5k_shared_pf   (-DNO_D3_MOE_DOWN_4W)
; k_moe_down_q5k_shared_accum for topk == 8, batch 1 (K = 512, 1 warp/row,
; 4 rows/CTA). The routed loop held at most two Q5_K blocks of one expert in
; flight, so each of the 8 experts cost about one DRAM round trip. Here the
; 8 ranks are unrolled over 3 register slots: experts 0..2 load at entry and
; expert r+3 loads into slot r%3 as soon as expert r's block is consumed, so a
; warp waits about 3 round trips. The shared row, y and ssroute load at entry
; (y, ssroute L2-direct) and nothing is loaded after the reduction. Every
; per-lane op, both butterflies and the residual adds run in the order of
; k_moe_down_q5k_shared_accum (bit-identical sx).
;   grid = (N / 4, 1, 1), block = 128, regs = 124, shmem = 0x400
;   c0 as k_moe_down_q5k_shared_accum (topk must be 8, ctaid_y == 0)
; ============================================================================
%macro D3_Q5K_STAGE 5
    ; EMIT_Q5K_COMPUTE_STAGE with its two spill temps moved from R58/R61 to R3/R28
    ; (same instructions, order and control words otherwise). %4 = 0: no weight wait.
    ; Wait weight bar (%4) covering hdr, qs, qh
    S_NOP               CTRL_WAIT(%4, 1)
    S_SHF_R_U32_I       %3, %3, 4, CTRL_ALU(PAD120(4, 1)), PRED_P4
    S_SHF_R_U32_I       %3, %3, 2, CTRL_ALU(PAD120(4, 1)), PRED_P5

    S_LOP3_I            R24, %3, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, %3, 0x02020202, LOP3_AND, CTRL_ALU(4)
    S_SHL_I             R24, R24, 4, CTRL_ALU(1)
    S_SHL_I             R25, R25, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, %2, 4, CTRL_ALU(4)
    S_LOP3_3I           %2, %2,  0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           %3, R26, 0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(4)

    S_SHF_R_U32_I       R36, %2, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, %2,  0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, %2,  0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(3)
    S_LOP3_3I           R26, R36, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R36, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1, CTRL_ALU(2)

    ; Wait bar 3 (mask=8, x_lo in R16..19)
    S_FMUL_R            R32, R24, R16, CTRL_WAIT(8, 1)
    S_FMUL_R            R33, R25, R17, CTRL_ALU(1)
    S_FADD_R            R34, R16, R17, CTRL_ALU(1)
    S_FADD_R            R35, R18, R19, CTRL_ALU(1)
    S_SHF_R_U32_I       R36, %3, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, %3,  0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FFMA_R            R32, R26, R18, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R19, R33, CTRL_ALU(1)
    S_LOP3_3I           R25, %3,  0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R36, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R36, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1, CTRL_ALU(2)

    ; Wait bar 4 (mask=16, x_hi in R20..23)
    S_FMUL_R            R35, R24, R20, CTRL_WAIT(16, 1)
    S_FMUL_R            R33, R25, R21, CTRL_ALU(1)
    S_FADD_R            R36, R20, R21, CTRL_ALU(1)
    S_FADD_R            R28, R22, R23, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, (%1 + 1), 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R25, (%1 + 2), 2, CTRL_ALU(1), PRED_P4
    S_FFMA_R            R35, R26, R22, R35, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R23, R33, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, (%1 + 3), 4, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R24, R24, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_FADD_R            R36, R36, R28, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_FADD_R            R35, R35, R33, CTRL_ALU(1)
    S_F16_TO_F32_H0     R26, (%1 + 0), CTRL_ALU(1)
    S_LOP3_3I           (%1 + 1), (%1 + 3), 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_F16_TO_F32_H1     R27, (%1 + 0), CTRL_ALU(1)
    S_LOP3_3I           (%1 + 2), R3,      0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(PAD120(3, 1)), PRED_P4

    S_SHF_R_U32_I       (%1 + 1), (%1 + 1), 16, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       (%1 + 2), (%1 + 2), 16, CTRL_ALU(4), PRED_P5

    S_LOP3_3I           R24, (%1 + 1), 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, (%1 + 2), 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R3, (%1 + 1), 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R28, (%1 + 2), 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R3, R3, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R28, R28, F32_NEG_MAGIC_B1, CTRL_ALU(2)

    S_FMUL_R            R32, R24, R32, CTRL_ALU(1)
    S_FMUL_R            R34, R25, R34, CTRL_ALU(4)
    S_FFMA_R            R32, R3, R35, R32, CTRL_ALU(1)
    S_FFMA_R            R34, R28, R36, R34, CTRL_ALU(4)
%if %5 == 1
    S_FMUL_R            R29, R26, R32, CTRL_ALU(4)
    S_FFMA_NEGA_R       R29, R27, R34, R29, CTRL_ALU(4)
%else
    S_FFMA_R            R29, R26, R32, R29, CTRL_ALU(4)
    S_FFMA_NEGA_R       R29, R27, R34, R29, CTRL_ALU(4)
%endif
%endmacro

; slot s: data D = 48 + 12 s (blk A hdr D..D+3, blk B hdr D+4..D+7, qs A/B D+8/D+10, qh A/B D+9/D+11),
; address pairs (hdr, qs, qh): s0 R6/R8/R10, s1 R12/R14/R30, s2 R122/R40/R42, wr bar s
%macro D3_DN_SLOT 1
    %assign _sd (48 + 12 * (%1))
    %if (%1) == 0
        %assign _sh 6
        %assign _sq 8
        %assign _sx 10
    %elif (%1) == 1
        %assign _sh 12
        %assign _sq 14
        %assign _sx 30
    %else
        %assign _sh 122
        %assign _sq 40
        %assign _sx 42
    %endif
%endmacro

%macro D3_DN_ISSUE_A 2
    ; %1 = rank, %2 = slot: expert pointers + block 0 loads
    D3_DN_SLOT          %2
    S_LDS               R28, RZ, ((%1) * 4), CTRL_WR(5, 2)        ; eid[rank]
    S_IMAD_R            R28, R28, R47, R1, CTRL_WAIT(32, 6)       ; eid * N + row
    S_IMAD_WIDE_U32_R   _sh, R28, R45, R116, CTRL_ALU(6)          ; expert row
    S_IMAD_WIDE_U32_I   _sq, R39, 1, _sh, CTRL_ALU(1)             ; + 48 + lane * 4
    S_IMAD_WIDE_U32_I   _sx, R46, 1, _sh, CTRL_ALU(5)             ; + 16 + (lane & 7) * 4
    S_LDG_E_128         (_sd + 0), _sh, 0, CTRL_WR(%2, 1)
    S_LDG_E             (_sd + 8), _sq, 0, CTRL_WR(%2, 1)
    S_LDG_E             (_sd + 9), _sx, 0, CTRL_WR(%2, 1)
%endmacro

%macro D3_DN_ISSUE_B 1
    D3_DN_SLOT          %1
    S_LDG_E_128         (_sd + 4),  _sh, Q5K_BLOCK_BYTES, CTRL_WR(%1, 1)
    S_LDG_E             (_sd + 10), _sq, Q5K_BLOCK_BYTES, CTRL_WR(%1, 1)
    S_LDG_E             (_sd + 11), _sx, Q5K_BLOCK_BYTES, CTRL_WR(%1, 1)
%endmacro

%macro D3_DN_X 2
    ; x[rank %1, block %2] -> R16..R19 (bar 3), R20..R23 (bar 4)
    S_LDG_E_128         R16, R114, ((%1) * 2048 + (%2) * 1024),       CTRL_WR(3, 1)
    S_LDG_E_128         R20, R114, ((%1) * 2048 + (%2) * 1024 + 128), CTRL_WR(4, 1)
%endmacro

KERNEL k_moe_down_q5k_shared_pf
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R45, 0x190, CTRL_ALU(1)         ; row_stride
    S_MOV_C0            R47, 0x188, CTRL_ALU(1)         ; N
    S_MOV_C0            R116, 0x160, CTRL_ALU(1)        ; w_va
    S_MOV_C0            R117, 0x164, CTRL_ALU(1)
    S_MOV_C0            R114, 0x168, CTRL_ALU(1)        ; x_va (token 0)
    S_MOV_C0            R115, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)         ; sids_va
    S_MOV_C0            R17, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)         ; sprob_va
    S_MOV_C0            R19, 0x184, CTRL_ALU(1)
    S_MOV_I             R37, F32_ZERO, CTRL_ALU(1)      ; row_acc = 0.0f
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(4)

    ; sids[0..7] -> SMEM 0, sprob[0..7] -> SMEM 128 (threads 0..7, L2-direct)
    S_ISETP_U32_I       CMP_LT, P0, R0, 8, CTRL_WAIT_YLD(1, 13)
    S_SHL_I             R5, R0, 2, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R5, 1, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R5, 1, R18, CTRL_ALU(5)
    S_LDG_E_STRONG_GPU  R20, R16, 0, CTRL_WR(2, 1), PRED_P0
    S_LDG_E_STRONG_GPU  R21, R18, 0, CTRL_WR(2, 1), PRED_P0
    S_STS               R5, 0,   R20, CTRL_RD_WAIT(RB120(3), 4, 1), PRED_P0
    S_STS               R5, 128, R21, CTRL_RD(RB120(3), 1), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(8), 6)          ; SM120: STS read R5/R20/R21 (3.8)

    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)          ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_IMAD_I            R1, R1, 4, R3, CTRL_WAIT(2, 6)  ; row = cta_x * 4 + warp
    S_ISETP_U32_R       CMP_GE, P0, R1, R47, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(1)
    S_LOP3_I            R5, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R5, 0, CTRL_ALU(1)
    S_SHL_I             R39, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R46, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R39, R39, 48, RZ, CTRL_ALU(1)   ; qs: 48 + lane * 4
    S_SHL_I             R46, R46, 2, CTRL_ALU(6)
    S_IADD3_I           R46, R46, 16, RZ, CTRL_ALU(1)   ; qh: 16 + (lane & 7) * 4
    S_SHF_R_U32_I       R5, R0, 3, CTRL_ALU(1)          ; c = lane >> 3
    S_LOP3_I            R28, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R28, R28, 4, CTRL_ALU(6)
    S_IMAD_I            R5, R5, 256, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R114, R5, 1, R114, CTRL_ALU(1)  ; x lane base: c * 256 + off4 * 4

    ; Entry loads on bar 4: shared row (planar Q8_0, K = 512), sgate, y and ssroute.
    S_MOV_C0            R108, 0x1a8, CTRL_ALU(1)        ; w_sd_va (planar)
    S_MOV_C0            R109, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R112, 0x1a0, CTRL_ALU(1)        ; sgate_va
    S_MOV_C0            R113, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R118, 0x170, CTRL_ALU(1)        ; y_va
    S_MOV_C0            R119, 0x174, CTRL_ALU(1)
    S_MOV_C0            R120, 0x1b0, CTRL_ALU(1)        ; ssroute_va (token 0)
    S_MOV_C0            R121, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R5, 0x1b8, CTRL_ALU(6)          ; sd row_stride
    S_IMAD_WIDE_U32_I   R118, R1, 4, R118, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R108, R1, R5, R108, CTRL_ALU(1) ; shared row base
    S_SHF_R_U32_I       R5, R0, 2, CTRL_ALU(5)
    S_SHL_I             R5, R5, 1, CTRL_ALU(5)
    S_IADD3_I           R5, R5, 512, RZ, CTRL_ALU(5)    ; K + (lane >> 2) * 2
    S_IMAD_WIDE_U32_I   R110, R5, 1, R108, CTRL_ALU(1)  ; d_ptr
    S_IMAD_WIDE_U32_I   R108, R0, 8, R108, CTRL_ALU(1)  ; q_ptr
    S_IMAD_WIDE_U32_I   R112, R0, 32, R112, CTRL_ALU(6) ; sgate ptr
    S_LDG_E_STRONG_GPU  R90, R118, 0, CTRL_WR(4, 1)     ; y
    S_LDG_E_STRONG_GPU  R44, R120, 0, CTRL_WR(4, 1)     ; ssroute
    S_LDG_E_64          R84, R108, 0,    CTRL_WR(4, 1)
    S_LDG_E_64          R86, R108, 256,  CTRL_WR(4, 1)
    S_LDG_E_U16         R88, R110, 0,    CTRL_WR(4, 1)
    S_LDG_E_U16         R89, R110, 16,   CTRL_WR(4, 1)
    S_LDG_E_128         R92, R112, 0,    CTRL_WR(4, 1)
    S_LDG_E_128         R96, R112, 16,   CTRL_WR(4, 1)
    S_LDG_E_128         R100, R112, 1024, CTRL_WR(4, 1)
    S_LDG_E_128         R104, R112, 1040, CTRL_WR(4, 1)

    ; Experts 0..2 into slots 0..2, x[0, 0]
    D3_DN_ISSUE_A       0, 0
    D3_DN_ISSUE_B       0
    D3_DN_ISSUE_A       1, 1
    D3_DN_ISSUE_B       1
    D3_DN_ISSUE_A       2, 2
    D3_DN_ISSUE_B       2
    D3_DN_X             0, 0

%assign _r 0
%rep 8
    %assign _s (_r % 3)
    D3_DN_SLOT          _s
    %assign _da _sd
    D3_Q5K_STAGE        (_da + 0), (_da + 8), (_da + 9), (1 << _s), 1   ; block 0 -> R29 fresh
    D3_DN_X             _r, 1
%if _r + 3 < 8
    D3_DN_ISSUE_A       (_r + 3), _s
%endif
    D3_Q5K_STAGE        (_da + 4), (_da + 10), (_da + 11), 0, 0         ; block 1 -> R29 +=
%if _r + 3 < 8
    D3_DN_ISSUE_B       _s
%endif
%if _r + 1 < 8
    D3_DN_X             (_r + 1), 0
%endif
    S_LDS               R91, RZ, (128 + _r * 4), CTRL_WR(5, 2)          ; prob[rank]
    S_FFMA_R            R37, R29, R91, R37, CTRL_WAIT(32, 4)            ; row_acc += prob * dot
    %assign _r _r + 1
%endrep

    ; Shared dot: k_gemv_q8_planar's per-lane math for K=512 (two 256-column chunks).
    S_MOV_I             R5, 0x80808080, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_WAIT(16, 4) ; bar 4: shared row, y, ssroute
    SHD_Q8_BLK          84, 88, 92
    SHD_Q8_BLK          86, 89, 100

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R37, _d, CTRL_WR(1, 1)
        S_SHFL_BFLY     R21, R29, _d, CTRL_WR(2, 4)
        S_FADD_R        R37, R37, R20, CTRL_WAIT(2, 1)
        S_FADD_R        R29, R29, R21, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    ; sigmoid(ssroute) exactly as k_gemv_q8_planar's flags bit 1
    S_FMUL_I            R16, R44, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(2, 4)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(2, 4)
    S_FMUL_R            R29, R29, R16, CTRL_WAIT(4, 6)
    ; y = (routed + y) then (shared * sig) + y: the two QMDs' adds in their order.
    S_FADD_R            R37, R37, R90, CTRL_ALU(6)
    S_FADD_R            R29, R29, R37, CTRL_ALU(6)
    S_STG_E             R118, 0, R29, CTRL_ALU(6)
    FINISH

; ============================================================================
; D3 Cut 5: k_moe_gu_shared_dp4a_smem   (-DNO_D3_MOE_GU_SMEM)
; k_moe_gu_shared_dp4a_softmax with a new routed path (ctaid_y 0..7, K = 2048).
; Q4_GATE_UP_ROWS issued Up[k+1] and X[k+1] only after Up[k] and then waited on
; X right away: one L1/L2 round trip per superblock, and Up[k+1] had one
; superblock of compute to arrive in. Here the CTA stages X (imma_q 2048 B +
; imma_sc 512 B, L2-direct) in shared memory once, the 8 superblocks are
; unrolled, Gate and Up run two superblocks ahead in two register slots, and
; each superblock's X comes from shared memory one superblock ahead. Per-lane
; math, butterflies and the SwiGLU epilogue are Q4_GATE_UP_ROWS's (bit-identical
; sgate/sup inputs to down). The softmax warp and the shared path are unchanged.
;   grid = (ffwidth / 4, 9, 1), block = 128, regs = 70, shmem = 0xc00
;   c0 as k_moe_gu_shared_dp4a_softmax (K = 2048)
; ============================================================================
%macro D3_Q4K_COMPUTE 8
    ; EMIT_Q4K_DP4A_COMPUTE with the X registers and their waits as arguments:
    ; %5 = xq pair (x_lo, x_hi), %6 = xds (4 regs), %7 / %8 = their wait masks.
    S_SHF_R_U32_I       R37, %2, 4, CTRL_WAIT(%3, 1)
    S_LOP3_I            R36, %2, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R38, (%1 + 1), 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R39, (%1 + 2), 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R40, (%1 + 3), 4, CTRL_ALU(2), PRED_P4
    S_LOP3_I            R37, R37, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)

    ; Wait x (%7): 2x 1-cycle dp4a interleaved with header unpack
    S_IDP4A_S8          R36, R36, %5, RZ, CTRL_WAIT(%7, 1)
    S_LOP3_I            R38, R38, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R39, R39, 0x30303030, LOP3_AND, CTRL_ALU(3), PRED_P4
    S_IDP4A_S8          R37, R37, (%5 + 1), RZ, CTRL_ALU(1)

    S_LOP3_3I           (%1 + 1), (%1 + 3), 0x0f0f0f0f, R38, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_LOP3_3I           (%1 + 2), R40,      0x0f0f0f0f, R39, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_I2F_S32           R36, R36, CTRL_ALU(1)
    S_F16_TO_F32_H0     R38, (%1 + 0), CTRL_ALU(1)          ; d
    S_F16_TO_F32_H1     R39, (%1 + 0), CTRL_ALU(1)          ; dmin
    S_I2F_S32           R37, R37, CTRL_ALU(1)
    S_SHF_R_U32_I       (%1 + 1), (%1 + 1), 16, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       (%1 + 2), (%1 + 2), 16, CTRL_ALU(4), PRED_P5

    S_LOP3_3I           R40, (%1 + 1), 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R41, (%1 + 2), 0x003f, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R42, (%1 + 1), 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R43, (%1 + 2), 0x3f00, R5, LOP3_AB_OR_C, CTRL_ALU(2)
    S_FADD_I            R40, R40, F32_NEG_MAGIC_B0, CTRL_ALU(1) ; sc0
    S_FADD_I            R41, R41, F32_NEG_MAGIC_B0, CTRL_ALU(1) ; m0
    S_FADD_I            R42, R42, F32_NEG_MAGIC_B1, CTRL_ALU(1) ; sc1
    S_FADD_I            R43, R43, F32_NEG_MAGIC_B1, CTRL_ALU(2) ; m1

    ; Wait xds (%8):
    S_FMUL_R            R36, R36, %6, CTRL_WAIT(%8, 1)     ; dot_lo * d_lo
    S_FMUL_R            R37, R37, (%6 + 2), CTRL_ALU(1)          ; dot_hi * d_hi
    S_FMUL_R            R41, R41, (%6 + 1), CTRL_ALU(1)          ; m0 * s_lo
    S_FMUL_R            R43, R43, (%6 + 3), CTRL_ALU(3)          ; m1 * s_hi
    S_FMUL_R            R36, R36, R40, CTRL_ALU(1)          ; sc0 * dot_lo * d_lo
    S_FADD_R            R41, R41, R43, CTRL_ALU(4)          ; m0*s_lo + m1*s_hi
    S_FFMA_R            R36, R37, R42, R36, CTRL_ALU(6)     ; + sc1 * dot_hi * d_hi
    S_FFMA_R            %4,  R38, R36, %4,  CTRL_ALU(4)     ; acc += d * (...)
    S_FFMA_NEGA_R       %4,  R39, R41, %4,  CTRL_ALU(3)     ; acc -= dmin * (...)
%endmacro

; superblock slot s (B = 48 + 12 s): gate hdr B..B+3, qs B+8 (wr bar 2s); up hdr B+4..B+7, qs B+9 (wr bar 2s+1).
; R58:R59 (slot 0's spare pair) holds the up qs pointer.
%macro D3_GU_SLOT 1
    %assign _gh (48 + 12 * (%1))
    %assign _uh (52 + 12 * (%1))
    %assign _gq (56 + 12 * (%1))
    %assign _uq (57 + 12 * (%1))
    %assign _gb (2 * (%1))
    %assign _ub (2 * (%1) + 1)
%endmacro

%macro D3_GU_LDG 2
    ; gate W of superblock %1 into slot %2 (rows past the end skip it)
    D3_GU_SLOT          %2
    S_LDG_E_128         _gh, R6,  ((%1) * Q4K_BLOCK_BYTES), CTRL_WR(_gb, 1), PRED_NP6
    S_LDG_E             _gq, R10, ((%1) * Q4K_BLOCK_BYTES), CTRL_WR(_gb, 1), PRED_NP6
%endmacro

%macro D3_GU_LDU 2
    D3_GU_SLOT          %2
    S_LDG_E_128         _uh, R14, ((%1) * Q4K_BLOCK_BYTES), CTRL_WR(_ub, 1), PRED_NP6
    S_LDG_E             _uq, R58, ((%1) * Q4K_BLOCK_BYTES), CTRL_WR(_ub, 1), PRED_NP6
%endmacro

%macro D3_GU_LDX 1
    ; X of superblock %1 from SMEM: even -> R30/R31 + R32..R35 (bar 4), odd -> R16/R17 + R20..R23 (bar 5)
%if ((%1) % 2) == 0
    S_LDS               R30, R8,  ((%1) * 256),      CTRL_WR(4, 1)
    S_LDS               R31, R8,  ((%1) * 256 + 32), CTRL_WR(4, 1)
    S_LDS_128           R32, R12, ((%1) * 64),       CTRL_WR(4, 1)
%else
    S_LDS               R16, R8,  ((%1) * 256),      CTRL_WR(5, 1)
    S_LDS               R17, R8,  ((%1) * 256 + 32), CTRL_WR(5, 1)
    S_LDS_128           R20, R12, ((%1) * 64),       CTRL_WR(5, 1)
%endif
%endmacro

KERNEL k_moe_gu_shared_dp4a_smem
    D2_GU_SHARED_HEAD
.routed_proj:
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R46, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R2,  0x178, CTRL_ALU(1)             ; M
    S_MOV_C0            R9,  0x180, CTRL_ALU(1)             ; row_stride
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; w_gate_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; w_up_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R24, 0x170, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R25, 0x174, CTRL_ALU(1)
    S_MOV_C0            R26, 0x190, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R27, 0x194, CTRL_ALU(1)
    S_MOV_C0            R48, 0x198, CTRL_ALU(1)             ; sids_va
    S_MOV_C0            R49, 0x19c, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)          ; acc_g
    S_MOV_I             R44, F32_ZERO, CTRL_ALU(1)          ; acc_u
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(4)

    S_IMAD_WIDE_U32_I   R48, R46, 4, R48, CTRL_WAIT(4, 6)   ; &sids[rank]
    S_LDG_E_STRONG_GPU  R47, R48, 0, CTRL_WR(5, 1)          ; eid (bar 5)

    ; X staging loads: thread t copies xq[16t, +16) and, for t < 32, xds[16t, +16).
    S_SHL_I             R3, R0, 4, CTRL_WAIT(1, 6)          ; tid * 16
    S_ISETP_U32_I       CMP_LT, P3, R0, 32, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R24, R3, 1, R24, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R3, 1, R26, CTRL_ALU(5)
    S_LDG_E_128_STRONG_GPU R16, R24, 0, CTRL_WR(4, 1)
    S_LDG_E_128_STRONG_GPU R36, R26, 0, CTRL_WR(4, 1), PRED_P3

    S_SHF_R_U32_I       R11, R0, 5, CTRL_ALU(1)             ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)   ; lane
    S_IMAD_I            R1, R1, 4, R11, CTRL_WAIT(2, 6)     ; row
    S_ISETP_U32_R       CMP_GE, P6, R1, R2, CTRL_YLD(13)    ; P6 = row past the end
    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(1)
    S_LOP3_I            R11, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R11, 0, CTRL_ALU(1)

    ; SMEM X lane offsets: R8 = c * 64 + sub * 4 (xq), R12 = 2048 + c * 16 (xds)
    S_SHF_R_U32_I       R8, R0, 3, CTRL_ALU(1)              ; c
    S_LOP3_I            R13, R0, 7, LOP3_AND, CTRL_ALU(1)   ; sub
    S_MOV_I             R12, 2048, CTRL_ALU(5)
    S_SHL_I             R13, R13, 2, CTRL_ALU(1)
    S_IMAD_I            R12, R8, 16, R12, CTRL_ALU(4)
    S_IMAD_I            R8, R8, 64, R13, CTRL_ALU(1)

    ; Expert rows: Q4_GATE_UP_ROWS's pointer math
    S_IMAD_R            R47, R47, R2, R1, CTRL_WAIT(32, 6)  ; eid * M + row (bar 5)
    S_IMAD_R            R1, R46, R2, R1, CTRL_ALU(1)        ; out = rank * M + row
    S_IMAD_WIDE_U32_R   R6,  R47, R9, R6,  CTRL_ALU(1)      ; gate_blk
    S_IMAD_WIDE_U32_R   R14, R47, R9, R14, CTRL_ALU(1)      ; up_blk
    S_IMAD_I            R13, R0, 4, RZ, CTRL_ALU(6)
    S_IADD3_I           R13, R13, 16, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R13, 1, R6,  CTRL_ALU(1)       ; gate_qs
    S_IMAD_WIDE_U32_I   R58, R13, 1, R14, CTRL_ALU(5)       ; up_qs (slot 0's spare pair)

    ; Superblocks 0 and 1 into slots 0 and 1
    D3_GU_LDG           0, 0
    D3_GU_LDU           0, 0
    D3_GU_LDG           1, 1
    D3_GU_LDU           1, 1

    ; SM120: STS read R3/R16../R36.. after the barrier lets the warp go (3.7): rd bar 5.
    S_STS_128           R3, 0,    R16, CTRL_RD_WAIT(RB120(5), 16, 1)
    S_STS_128           R3, 2048, R36, CTRL_RD(RB120(5), 1), PRED_P3
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)
    S_EXIT              PRED_P6, CTRL_ALU(4)

    D3_GU_LDX           0
%assign _k 0
%rep 8
    %assign _s (_k % 2)
%if _k + 1 < 8
    D3_GU_LDX           (_k + 1)
%endif
    D3_GU_SLOT          _s
%if _s == 0
    D3_Q4K_COMPUTE      _gh, _gq, (1 << _gb), R29, R30, R32, 16, 16
%else
    D3_Q4K_COMPUTE      _gh, _gq, (1 << _gb), R29, R16, R20, 32, 32
%endif
%if _k + 2 < 8
    D3_GU_LDG           (_k + 2), _s
%endif
    D3_GU_SLOT          _s
%if _s == 0
    D3_Q4K_COMPUTE      _uh, _uq, (1 << _ub), R44, R30, R32, 16, 16
%else
    D3_Q4K_COMPUTE      _uh, _uq, (1 << _ub), R44, R16, R20, 32, 32
%endif
%if _k + 2 < 8
    D3_GU_LDU           (_k + 2), _s
%endif
    %assign _k _k + 1
%endrep

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 2)
        S_SHFL_BFLY     R21, R44, _d, CTRL_WR(2, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(6, 1)
        S_FADD_R        R44, R44, R21, CTRL_ALU(6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_I             R24, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R25, F32_POS_80, CTRL_ALU(1)
    S_FMUL_I            R26, R29, F32_NEG_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R26, R26, R24, CTRL_ALU(6)
    S_FMIN_R            R26, R26, R25, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R26, R26, CTRL_WR(0, 4)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R26, R26, CTRL_WR(0, 4)
    S_FMUL_R            R29, R29, R26, CTRL_WAIT(1, 6)
    S_FMUL_R            R29, R29, R44, CTRL_ALU(6)
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    FINISH

; ============================================================================
; D3 Cut 1a: k_f32_to_bf16   (load time, -DNO_D3_ROUTER_FP16 skips it)
; dst[i] = high 16 bits of src[i] (F32 -> BF16 by truncation). The host runs it
; only on tensors whose every low half-word is zero, so the copy is exact.
;   grid = (count / 2048, 1, 1), block = 256, regs = 24, shmem = 0x400
;   c0[0x160] u64 dst_va, 0x168 u64 src_va (both 16 B aligned)
; ============================================================================
KERNEL k_f32_to_bf16
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)          ; dst_va
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)          ; src_va
    S_MOV_C0            R5, 0x16c, CTRL_ALU(4)
    S_IMAD_I            R6, R1, 256, R0, CTRL_WAIT(3, 6) ; global thread
    S_IMAD_WIDE_U32_I   R4, R6, 32, R4, CTRL_ALU(1)     ; 8 floats per thread
    S_IMAD_WIDE_U32_I   R2, R6, 16, R2, CTRL_ALU(5)
    S_LDG_E_128         R8,  R4, 0,  CTRL_WR(0, 1)
    S_LDG_E_128         R12, R4, 16, CTRL_WR(0, 2)
    S_PRMT_I            R16, R8,  0x7632, R9,  CTRL_WAIT(1, 1)
    S_PRMT_I            R17, R10, 0x7632, R11, CTRL_ALU(1)
    S_PRMT_I            R18, R12, 0x7632, R13, CTRL_ALU(1)
    S_PRMT_I            R19, R14, 0x7632, R15, CTRL_ALU(5)
    S_STG_E_128         R2, 0, R16, CTRL_ALU(6)
    FINISH

; ============================================================================
; D3 Cut 1b: k_router_bf16_gemv2048   (-DNO_D3_ROUTER_FP16)
; k_router_gemv2048 on the exact BF16 copy of ROUTER/SROUTER (half the bytes),
; two rows per 256-thread CTA: 129 CTAs instead of 257. Each half-CTA plays the
; 256 threads of one k_router_gemv2048 CTA: thread t' runs virtual threads t' and
; t' + 128 (same lane, virtual warps w and w + 4) with the original per-thread
; FMUL/FFMA/FADD order, both butterflies, and the original 8-warp FADD tree.
; BF16 -> F32 is a shift, so every sroute/ssroute logit is bit-identical to
; k_router_gemv2048. k_router_rank256 still ranks them in its own QMD. sx_norm is
; read L2-direct. CTA M/2 runs the SROUTER row in both halves (same value twice).
;   grid = (M / 2 + 1, 1, 1), block = 256, regs = 50, shmem = 0x400
;   c0 as k_router_gemv2048 with w0_va / w1_va pointing at the BF16 copies
; ============================================================================
%macro D3_RTR_VT 4
    ; %1 = first-group words (2 regs), %2 = second-group words, %3 = x first group
    ; (4 regs; second group follows at %3 + 4), %4 = partial out
    S_SHL_I             R40, (%1 + 0), 16, CTRL_ALU(1)
    S_LOP3_I            R41, (%1 + 0), 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R42, (%1 + 1), 16, CTRL_ALU(1)
    S_LOP3_I            R43, (%1 + 1), 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R44, (%2 + 0), 16, CTRL_ALU(1)
    S_LOP3_I            R45, (%2 + 0), 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R46, (%2 + 1), 16, CTRL_ALU(1)
    S_LOP3_I            R47, (%2 + 1), 0xffff0000, LOP3_AND, CTRL_ALU(5)
    S_FMUL_R            R12, R40, (%3 + 0), CTRL_ALU(1)
    S_FMUL_R            R13, R41, (%3 + 1), CTRL_ALU(1)
    S_FMUL_R            R14, R42, (%3 + 2), CTRL_ALU(1)
    S_FMUL_R            R15, R43, (%3 + 3), CTRL_ALU(4)
    S_FFMA_R            R12, R44, (%3 + 4), R12, CTRL_ALU(1)
    S_FFMA_R            R13, R45, (%3 + 5), R13, CTRL_ALU(1)
    S_FFMA_R            R14, R46, (%3 + 6), R14, CTRL_ALU(1)
    S_FFMA_R            R15, R47, (%3 + 7), R15, CTRL_ALU(4)
    S_FADD_R            R12, R12, R13, CTRL_ALU(1)
    S_FADD_R            R14, R14, R15, CTRL_ALU(4)
    S_FADD_R            %4, R12, R14, CTRL_ALU(4)
%endmacro

KERNEL k_router_bf16_gemv2048
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; w0_va (ROUTER, BF16)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; x_va (sx_norm)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)         ; y0_va (sroute)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(6)          ; M
    S_SHF_R_U32_I       R2, R2, 1, CTRL_ALU(1)          ; M / 2
    S_SHF_R_U32_I       R3, R0, 7, CTRL_WAIT(3, 1)      ; half
    S_LOP3_I            R6, R0, 127, LOP3_AND, CTRL_ALU(4) ; t'
    S_ISETP_U32_R       CMP_EQ, P3, R1, R2, CTRL_YLD(13) ; P3 = SROUTER CTA
    S_IMAD_I            R7, R1, 2, R3, CTRL_ALU(6)      ; row = 2 * cta + half
    S_IMAD_WIDE_U32_I   R4, R7, 4096, R4, CTRL_ALU(1), PRED_NP3
    S_IMAD_WIDE_U32_I   R10, R7, 4, R10, CTRL_ALU(1), PRED_NP3
    S_MOV_C0            R4, 0x188, CTRL_ALU(1), PRED_P3 ; w1_va (SROUTER, BF16)
    S_MOV_C0            R5, 0x18c, CTRL_ALU(1), PRED_P3
    S_MOV_C0            R10, 0x190, CTRL_ALU(1), PRED_P3 ; y1_va (ssroute)
    S_MOV_C0            R11, 0x194, CTRL_ALU(6), PRED_P3
    S_IMAD_WIDE_U32_I   R4, R6, 8, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R6, 16, R8, CTRL_ALU(5)
    ; virtual thread t': elements 4t'.. and 1024+4t'..; t'+128: 512+4t'.. and 1536+4t'..
    S_LDG_E_64          R16, R4, 0,    CTRL_WR(0, 1)
    S_LDG_E_64          R18, R4, 2048, CTRL_WR(0, 1)
    S_LDG_E_64          R20, R4, 1024, CTRL_WR(1, 1)
    S_LDG_E_64          R22, R4, 3072, CTRL_WR(1, 1)
    S_LDG_E_128_STRONG_GPU R24, R8, 0,    CTRL_WR(0, 1)
    S_LDG_E_128_STRONG_GPU R28, R8, 4096, CTRL_WR(0, 1)
    S_LDG_E_128_STRONG_GPU R32, R8, 2048, CTRL_WR(1, 1)
    S_LDG_E_128_STRONG_GPU R36, R8, 6144, CTRL_WR(1, 1)
    S_SHF_R_U32_I       R7, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_ALU(4) ; lane
    S_LOP3_I            R7, R7, 3, LOP3_AND, CTRL_ALU(1)  ; virtual warp w (0..3)
    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_YLD(13)   ; P0 = lane 0
    S_ISETP_U32_I       CMP_EQ, P1, R6, 0, CTRL_YLD(13)   ; P1 = t' == 0
    S_IMAD_I            R7, R7, 4, RZ, CTRL_ALU(4)
    S_IMAD_I            R7, R3, 32, R7, CTRL_ALU(1)       ; half * 32 + w * 4

    S_NOP               CTRL_WAIT(1, 1)
    D3_RTR_VT           R16, R18, R24, R48
    S_NOP               CTRL_WAIT(2, 1)
    D3_RTR_VT           R20, R22, R32, R49

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R16, R48, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R17, R49, _d, CTRL_WR(1, 2)
        S_FADD_R        R48, R48, R16, CTRL_WAIT(1, 1)
        S_FADD_R        R49, R49, R17, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    ; SM120: STS read R7/R48/R49 after the barrier lets the warp go (3.7): rd bar 4.
    S_STS               R7, 0,  R48, CTRL_RD(RB120(4), 1), PRED_P0
    S_STS               R7, 16, R49, CTRL_RD(RB120(4), 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(16), 6)
    S_EXIT              PRED_NP1, CTRL_ALU(4)
    S_SHL_I             R3, R3, 5, CTRL_ALU(6)            ; half * 32
    S_LDS_128           R16, R3, 0,  CTRL_WR(0, 1)
    S_LDS_128           R20, R3, 16, CTRL_WR(1, 4)
    S_FADD_R            R16, R16, R17, CTRL_WAIT(1, 1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(1)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(2, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    S_FADD_R            R16, R16, R18, CTRL_ALU(1)
    S_FADD_R            R20, R20, R22, CTRL_ALU(4)
    S_FADD_R            R16, R16, R20, CTRL_ALU(6)
    S_STG_E             R10, 0, R16, CTRL_ALU(4)
    FINISH

; ============================================================================
; [GHI] D4 decode pack (SM120 only). Every kernel below is bisect-toggleable from
; host_graph.asm via -DNO_D4_*. Each keeps the per-lane op order of the kernel it
; replaces (bit-identical outputs, checked by tests/check_d4_decode.py).
; ============================================================================

; ============================================================================
; D4 Cut 3: k_moe_down_q5k_shared_2w   (-DNO_D4_MOE_DOWN_2W)
; k_moe_down_q5k_shared_accum for topk == 8, K == 512, N == 2048, batch 1, with two
; warps per row: 2 rows per 128-thread CTA, 1024 CTAs (6 per SM), regs <= 62, so
; 8 CTAs (32 warps) fit an SM instead of 5 (20 warps).
; Warp pair (0, 1) owns row 2*cta, (2, 3) row 2*cta + 1. The even warp runs ranks
; 0..3 and the shared Q8_0 block 0, the odd warp ranks 4..7 and shared block 1,
; each with the D2 kernel's two-stage loop. The routed sum is a per-lane FFMA chain
; over the 8 ranks (row_acc = dot_r * prob_r + row_acc), so the odd warp hands its
; four per-lane dots (and its shared block's per-lane dot and scale) to the even
; warp through SMEM, and the even warp continues the chain in rank order: the same
; FFMAs on the same values as the one-warp kernel, then its two butterflies and
; residual adds. The shared row's q/d load at entry; sgate, ssroute and y at loop exit.
;   grid = (N / 2, 1, 1), block = 128, regs = 62, shmem = 0x800
;   c0 as k_moe_down_q5k_shared_accum (topk, N, K, row_stride fixed: 8, 2048, 512, 352)
;   SMEM: 0 sids[8], 128 sprob[8], 256 + 768*slot: dots[4][32], 512 bd1[32], 640 d1[32]
; ============================================================================
%macro D4_SHD_Q8_HALF 3
    ; SHD_Q8_BLK without its last FFMA: R35 = the block's per-lane dot, R34 = f32(d).
    S_F16_TO_F32_H0     R34, %2, CTRL_ALU(1)
    S_LOP3_R            R30, (%1 + 0), R5, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R31, (%1 + 1), R5, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R32, R30, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, R30, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R30, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(3)
    S_LOP3_3I           R26, R32, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R32, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1_M128, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1_M128, CTRL_ALU(2)
    S_FMUL_R            R35, R24, (%3 + 0), CTRL_ALU(1)
    S_FMUL_R            R36, R25, (%3 + 1), CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R31, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, R31, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FFMA_R            R35, R26, (%3 + 2), R35, CTRL_ALU(1)
    S_FFMA_R            R36, R27, (%3 + 3), R36, CTRL_ALU(1)
    S_LOP3_3I           R25, R31, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R33, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R33, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(3)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1_M128, CTRL_ALU(3)
    S_FFMA_R            R35, R24, (%3 + 4), R35, CTRL_ALU(1)
    S_FFMA_R            R36, R25, (%3 + 5), R36, CTRL_ALU(3)
    S_FFMA_R            R35, R26, (%3 + 6), R35, CTRL_ALU(1)
    S_FFMA_R            R36, R27, (%3 + 7), R36, CTRL_ALU(4)
    S_FADD_R            R35, R35, R36, CTRL_ALU(4)
%endmacro

KERNEL k_moe_down_q5k_shared_2w
    D6_L2_INIT
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R54, 0x160, CTRL_ALU(1)         ; w_va
    S_MOV_C0            R55, 0x164, CTRL_ALU(1)
    S_MOV_C0            R56, 0x168, CTRL_ALU(1)         ; x_va
    S_MOV_C0            R57, 0x16c, CTRL_ALU(1)
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R37, F32_ZERO, CTRL_ALU(1)      ; row_acc = 0.0f
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(4)

    ; Warp 0 caches sids[0..7] / sprob[0..7] in SMEM.
    S_ISETP_U32_I       CMP_GE, P1, R0, 32, CTRL_WAIT_YLD(3, 13)
    S_BRA               .md2_smem_wait, PRED_P1, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P0, R0, 8, CTRL_YLD(13)
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)
    S_MOV_C0            R17, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)
    S_MOV_C0            R19, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R0, 4, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R0, 4, R18, CTRL_ALU(6)
    XLDG_E              R12, R16, 0, CTRL_WR(3, 1), PRED_P0
    XLDG_E              R13, R18, 0, CTRL_WR(4, 1), PRED_P0
    S_SHL_I             R14, R0, 2, CTRL_ALU(6)
    S_STS               R14, 0,   R12, CTRL_RD_WAIT(RB120(2), 8, 1),  PRED_P0
    S_STS               R14, 128, R13, CTRL_RD_WAIT(RB120(2), 16, 4), PRED_P0
.md2_smem_wait:
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)          ; SM120: STS read R12..R14 (3.8)

    S_SHF_R_U32_I       R38, R0, 5, CTRL_ALU(1)         ; warp (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_SHF_R_U32_I       R3, R38, 1, CTRL_ALU(1)         ; slot (row within CTA)
    S_LOP3_I            R5, R38, 1, LOP3_AND, CTRL_ALU(6) ; half (0 = even warp)
    S_IMAD_I            R1, R1, 2, R3, CTRL_ALU(1)      ; row = cta*2 + slot
    S_ISETP_U32_I       CMP_NE, P6, R5, 0, CTRL_ALU(1)  ; P6 = odd warp (kept to the end)
    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(1)
    S_LOP3_I            R20, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R20, 0, CTRL_ALU(1)

    ; Lane offsets: R39 = 48 + lane*4, R46 = 16 + (lane&7)*4
    S_SHL_I             R39, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R46, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IADD3_I           R39, R39, 48, RZ, CTRL_ALU(1)
    S_SHL_I             R46, R46, 2, CTRL_ALU(6)
    S_IADD3_I           R46, R46, 16, RZ, CTRL_ALU(1)

    ; x_ptr = x_va + half*4*2048 + (lane>>3)*256 + (lane&7)*16
    S_SHF_R_U32_I       R15, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R20, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)
    S_IMAD_I            R15, R15, 256, R20, CTRL_ALU(6)
    S_IMAD_I            R15, R5, 8192, R15, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R15, 1, R56, CTRL_ALU(1)

    ; Odd warp's SMEM handoff address: 256 + slot*768 + lane*4
    S_IMAD_I            R3, R3, 768, R39, CTRL_ALU(1)   ; slot*768 + 48 + lane*4
    S_SHL_I             R38, R5, 2, CTRL_ALU(4)         ; rank = half*4
    S_IADD3_I           R3, R3, 208, RZ, CTRL_ALU(1)
    S_SHL_I             R60, R5, 4, CTRL_ALU(1)         ; rank*4
    S_IADD3_I           R40, R38, 4, RZ, CTRL_ALU(4)    ; end = rank + 4

    S_LDS               R59, R60, 0,   CTRL_WR(5, 1)    ; eid[rank] (bar 5)
    S_LDS               R41, R60, 128, CTRL_WR(5, 1)    ; prob[rank] (bar 5)

    ; Shared row: q pair (this warp's 256-column block) and its d, on wr bar 0.
    S_MOV_C0            R44, 0x1a8, CTRL_ALU(1)         ; w_sd_va (planar)
    S_MOV_C0            R45, 0x1ac, CTRL_ALU(1)
    S_SHF_R_U32_I       R20, R0, 2, CTRL_ALU(1)         ; lane >> 2
    S_IMAD_I            R21, R5, 256, RZ, CTRL_ALU(4)   ; half*256
    S_IMAD_WIDE_U32_I   R44, R1, 544, R44, CTRL_ALU(1)  ; row base
    S_IMAD_I            R20, R5, 8, R20, CTRL_ALU(4)    ; half*8 + (lane>>2)
    S_IMAD_I            R21, R0, 8, R21, CTRL_ALU(1)    ; half*256 + lane*8
    S_SHL_I             R20, R20, 1, CTRL_ALU(5)
    S_IADD3_I           R20, R20, 512, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R56, R20, 1, R44, CTRL_ALU(1)   ; d_ptr
    S_IMAD_WIDE_U32_I   R44, R21, 1, R44, CTRL_ALU(5)   ; q_ptr
    WLDG_E_U16          R47, R56, 0, CTRL_WR(0, 1)
    WLDG_E_64           R44, R44, 0, CTRL_WR(0, 1)

    S_NOP               CTRL_WAIT(32, 1)                ; bar 5 (eid, prob)
    S_IMAD_I            R59, R59, 2048, R1, CTRL_ALU(6) ; eid*N + row
    S_IMAD_WIDE_U32_I   R6,  R59, 352, R54, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R39, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R46, 1, R6, CTRL_ALU(6)

    ; Prologue: first rank's Stage A (blk 0) + x[r, 0]
    WLDG_E_128          R12, R6,  0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    WLDG_E              R30, R10, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    WLDG_E              R31, R42, 0,   CTRL_WR_RD_WAIT(1, 0, 0, 1)
    XLDG_E_128          R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    XLDG_E_128          R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)

.md2_lp:
    ; 1. Stage B (blk 1) loads under Stage A compute
    WLDG_E_128          R48, R6,  Q5K_BLOCK_BYTES, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    WLDG_E              R52, R10, Q5K_BLOCK_BYTES, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    WLDG_E              R53, R42, Q5K_BLOCK_BYTES, CTRL_WR_RD_WAIT(2, 0, 0, 2)

    ; 2. Stage A (blk 0 -> R29 fresh)
    EMIT_Q5K_COMPUTE_STAGE 12, 30, 31, 2, 1

    ; 3. x[r, 1], then advance x_ptr by 2048 (wait rd bar 0)
    XLDG_E_128          R16, R8, 1024, CTRL_WR_RD_WAIT(3, 0, 0, 1)
    XLDG_E_128          R20, R8, 1152, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_IMAD_WIDE_U32_I   R8,  R28, 2048, R8, CTRL_WAIT(1, 1)

    ; 4. Next rank's Stage A under Stage B compute
    S_IADD3_I           R38, R38, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R38, R40, CTRL_YLD(13)
    S_SHL_I             R60, R38, 2, CTRL_ALU(6), PRED_P1
    S_LDS               R59, R60, 0, CTRL_WR(5, 4), PRED_P1 ; eid[r+1] (bar 5)
    S_IMAD_I            R59, R59, 2048, R1,  CTRL_WAIT(32, 6), PRED_P1
    S_IMAD_WIDE_U32_I   R6,  R59, 352, R54, CTRL_ALU(6), PRED_P1
    S_IMAD_WIDE_U32_I   R10, R39, 1, R6,    CTRL_ALU(1), PRED_P1
    S_IMAD_WIDE_U32_I   R42, R46, 1, R6,    CTRL_ALU(6), PRED_P1
    WLDG_E_128          R12, R6,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    WLDG_E              R30, R10, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1
    WLDG_E              R31, R42, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1), PRED_P1

    ; 5. Stage B (blk 1 -> accumulate into R29)
    EMIT_Q5K_COMPUTE_STAGE 48, 52, 53, 4, 0

    ; 6. Even warp: row_acc += dot_r * prob_r. Odd warp: hand dot_r to the even warp.
    S_FFMA_R            R37, R29, R41, R37, CTRL_ALU(1), PRED_NP6
    S_STS               R3, 0, R29, CTRL_RD(0, 4), PRED_P6
    S_BRA               .md2_reduce, PRED_NP1, CTRL_ALU(5)

    ; 7. prob[r+1] + x[r+1, 0], loop (bar 0: Stage A address reads, STS reads of R3/R29)
    S_LDS               R41, R60, 128, CTRL_WR(5, 1)
    XLDG_E_128          R16, R8,  0,   CTRL_WR_RD_WAIT(3, 0, 0, 1)
    XLDG_E_128          R20, R8,  128, CTRL_WR_RD_WAIT(4, 0, 0, 2)
    S_NOP               CTRL_WAIT(33, 1)
    S_IADD3_I           R3, R3, 128, RZ, CTRL_ALU(1), PRED_P6
    S_BRA               .md2_lp, PRED_PT, CTRL_ALU(5)

.md2_reduce:
    ; sgate (this warp's 256 columns), ssroute, y[row]; q/d landed on bar 0.
    S_MOV_C0            R12, 0x1a0, CTRL_WAIT(3, 1)     ; sgate_va (bars 0, 1: STS, shared row, Stage A)
    S_MOV_C0            R13, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R14, 0x170, CTRL_ALU(1)         ; y_va
    S_MOV_C0            R15, 0x174, CTRL_ALU(1)
    S_MOV_C0            R6,  0x1b0, CTRL_ALU(1)         ; ssroute_va
    S_MOV_C0            R7,  0x1b4, CTRL_ALU(1)
    S_IMAD_I            R20, R5, 1024, RZ, CTRL_ALU(4)
    S_IMAD_I            R20, R0, 32, R20, CTRL_ALU(1)   ; half*1024 + lane*32
    S_IMAD_WIDE_U32_I   R14, R1, 4, R14, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R12, R20, 1, R12, CTRL_ALU(5)
    XLDG_E_128          R16, R12, 0,  CTRL_WR(3, 1)
    XLDG_E_128          R20, R12, 16, CTRL_WR(3, 1)
    XLDG_E              R56, R6, 0,   CTRL_WR(4, 1)     ; ssroute
    XLDG_E              R57, R14, 0,  CTRL_WR(4, 1)     ; y[row]
    S_MOV_I             R5, 0x80808080, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)
    S_BRA               .md2_even, PRED_NP6, CTRL_ALU(5)

    ; Odd warp: shared block 1's per-lane dot and scale to SMEM, then done.
    S_NOP               CTRL_WAIT(8, 1)                 ; bar 3: sgate
    D4_SHD_Q8_HALF      44, 47, 16
    S_STS               R3, 128, R35, CTRL_RD(0, 1)     ; R3 = base + 384: bd1 at base + 512
    S_STS               R3, 256, R34, CTRL_RD(0, 1)     ; d1 at base + 640
    S_BAR_SYNC          CTRL_WAIT(1, 6)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.md2_even:
    S_NOP               CTRL_WAIT(8, 1)                 ; bar 3: sgate
    SHD_Q8_BLK          44, 47, 16                      ; R29 = dot0 * d0 + 0
    S_BAR_SYNC          CTRL_ALU(6)
    ; R3 = 256 + slot*768 + lane*4 (only the odd warp's copy advanced)
    S_LDS_128           R24, RZ, 144, CTRL_WR(1, 1)     ; prob[4..7]
    S_LDS               R48, R3, 0x000, CTRL_WR(2, 1)   ; dot4
    S_LDS               R49, R3, 0x080, CTRL_WR(2, 1)   ; dot5
    S_LDS               R50, R3, 0x100, CTRL_WR(2, 1)   ; dot6
    S_LDS               R51, R3, 0x180, CTRL_WR(2, 1)   ; dot7
    S_LDS               R52, R3, 0x200, CTRL_WR(2, 1)   ; shared block 1 dot
    S_LDS               R53, R3, 0x280, CTRL_WR(2, 2)   ; shared block 1 d
    S_FFMA_R            R37, R48, R24, R37, CTRL_WAIT(6, 4)
    S_FFMA_R            R37, R49, R25, R37, CTRL_ALU(4)
    S_FFMA_R            R37, R50, R26, R37, CTRL_ALU(4)
    S_FFMA_R            R37, R51, R27, R37, CTRL_ALU(1)
    S_FFMA_R            R29, R52, R53, R29, CTRL_ALU(4)

    ; Warp reductions: routed (R37) and shared (R29), each k_*'s own butterfly.
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R37, _d, CTRL_WR(1, 1)
        S_SHFL_BFLY     R21, R29, _d, CTRL_WR(2, 4)
        S_FADD_R        R37, R37, R20, CTRL_WAIT(2, 1)
        S_FADD_R        R29, R29, R21, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    ; sigmoid(ssroute) exactly as k_gemv_q8_planar's flags bit 1 (bar 4: ssroute, y)
    S_FMUL_I            R16, R56, F32_NEG_LOG2E, CTRL_WAIT(16, 6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(2, 4)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(2, 4)
    S_FMUL_R            R29, R29, R16, CTRL_WAIT(4, 6)
    S_FADD_R            R37, R37, R57, CTRL_ALU(6)
    S_FADD_R            R29, R29, R37, CTRL_ALU(6)
    XSTG_E              R14, 0, R29, CTRL_ALU(6)
    FINISH

; D5_C0_PF Rd, c0_off, bar: the LDC half of S_MOV_C0 on write scoreboard bar, no wait.
; On SM120 every S_MOV_C0 is an LDC its NOP waits on, so a kernel whose c0 reads span
; several constant-cache lines waits for each line's fill in turn. One D5_C0_PF per line
; at entry starts the fills together; Rd must stay unwritten until bar is waited.
%macro D5_C0_PF 3
    dq (0x0b82 | (7 << 12) | (((%1) & 255) << 16) | (255 << 24) | CBUF0_ENC(%2))
    dq (0x0000000000000800 | SASS_CTRL(2, 1, %3, 7, 0))
%endmacro

; ============================================================================
; D4 Cut 1: k_router_norm_bf16_rank   (-DNO_D4_ROUTER_NORM_BF16)
;           k_router_bf16_rank        (-DD4_ROUTER_NO_NORM)
; k_router_bf16_gemv2048 (129 CTAs, two BF16 rows per 256-thread CTA, same per-lane
; math and trees) with D2's k_router_rank256 fold: after its logit store and a
; MEMBAR.GPU + BAR.SYNC, thread 0 bumps a self-resetting counter (limit = grid - 1);
; the CTA that sees the limit ranks the 256 logits as k_router_rank256 does (max value,
; lowest id on ties) and writes sids[0..7] / sprob[0..7] (raw logits). -40 QMDs.
; The _norm_ form also replaces the post-attention k_norm_quant256 (-40 QMDs): each CTA
; normalizes sx with k_norm_quant256's lane layout and tree. Thread t' of either half
; holds the elements of norm threads t' and t' + 128 (the two BF16 virtual threads),
; so each physical warp runs norm warps w and w + 4 side by side; CTA 0 stores sx_norm
; and its Q8_1 copy (thread t publishes norm thread t, as k_norm_quant256).
;   grid = (129, 1, 1), block = 256, regs = 58 (_norm) / 58, shmem = 0x400
;   c0 as k_router_norm_gemv2048_rank / k_router_gemv2048_rank, with w0_va / w1_va at
;   the BF16 copies (c0[0x178] M0 = 256; the counter limit is M0 / 2)
; ============================================================================
%macro D4_RANK_TAIL 0
    ; Last CTA. k_router_rank256's order is a strict total order: logit descending, id
    ; ascending on equal logits (FSETP compares: -0 == +0). Each logit maps to an
    ; order-preserving u32 key u (after x + 0.0 turns -0 into +0), and "j beats i" is
    ; u_j > u_i, or u_j >= u_i when j < i, i.e. u_j > a with a = u_i or u_i - 1. The
    ; compare is the borrow of a - u_j, read from the high word of IMAD.WIDE.U32
    ; a * 1 + (2^64 - u_j): -1 when u_j > a, else 0. No predicates, no guards.
    ; Stage 1: each thread's rank among its warp's 32 logits (31 butterfly partners;
    ; partner l ^ k is the lower id iff bit msb(k) of the lane is set). The 8 lanes of
    ; rank < 8 land in SMEM slot warp*8 + rank. Stage 2: thread c < 64 counts the
    ; candidates of the other warps that beat it (lower warps: u >= u_c, higher: u > u_c)
    ; plus its in-warp rank. A global top-8 member is beaten only by global top-7
    ; members, all of them candidates, so its count is its exact rank; any other
    ; candidate counts at least 8. SMEM: 0x100 (2^64 - u)[64], 0x300 id[64], 0x400 logit[64].
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)           ; sroute_va
    S_MOV_C0            R11, 0x174, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R0, 4, R10, CTRL_ALU(6)
    S_LDG_E_STRONG_GPU  R16, R10, 0, CTRL_WR(0, 2)        ; acquire: L2 copy
    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_ALU(1) ; lane
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)            ; warp
    S_MOV_I             R19, 0x80000000, CTRL_ALU(1)
    S_MOV_I             R21, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R25, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R27, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R29, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R31, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R45, 0, CTRL_ALU(1)               ; -rank
    S_LOP3_I            R40, R2, 1, LOP3_AND, CTRL_ALU(1) ; b0 = lane bit 0
    S_SHF_R_U32_I       R41, R2, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R42, R2, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R43, R2, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R44, R2, 4, CTRL_ALU(2)           ; b4 (lane < 32)
    S_LOP3_I            R41, R41, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R42, R42, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R43, R43, 1, LOP3_AND, CTRL_ALU(1)
    S_FADD_R            R17, R16, RZ, CTRL_WAIT(1, 6)     ; -0 -> +0
    S_SHF_R_U32_I       R18, R17, 31, CTRL_ALU(6)
    S_IMAD_I            R18, R18, 0x7fffffff, R19, CTRL_ALU(6) ; 0x80000000 / 0xffffffff
    S_LOP3_R            R17, R17, R18, LOP3_XOR, CTRL_ALU(6)   ; u
    S_ISUB_R            R20, RZ, R17, CTRL_ALU(1)         ; (R20, R21) = 2^64 - u
    S_ISUB_R            R40, R17, R40, CTRL_ALU(1)        ; a_h = u - b_h
    S_ISUB_R            R41, R17, R41, CTRL_ALU(1)
    S_ISUB_R            R42, R17, R42, CTRL_ALU(1)
    S_ISUB_R            R43, R17, R43, CTRL_ALU(1)
    S_ISUB_R            R44, R17, R44, CTRL_ALU(5)
    %assign _k 1
    %rep 8
        %assign _n 0
        %rep 4
            %if _k + _n < 32
                S_SHFL_BFLY (24 + 2*_n), R20, (_k + _n), CTRL_WR(1 + _n, 1)
            %endif
            %assign _n _n + 1
        %endrep
        %assign _n 0
        %rep 4
            %if _k + _n < 32
                %assign _m (_k + _n)
                %assign _h 0
                %rep 4
                    %if (_m >> (_h + 1)) > 0
                        %assign _h _h + 1
                    %endif
                %endrep
                S_IMAD_WIDE_U32_I (32 + 2*_n), (40 + _h), 1, (24 + 2*_n), CTRL_WAIT(1 << (1 + _n), 1 + 3*(_n == 3 || _k + _n == 31))
            %endif
            %assign _n _n + 1
        %endrep
        %if _k + 3 < 32
            S_IADD3_R   R45, R45, R33, R35, CTRL_ALU(5)
            S_IADD3_R   R45, R45, R37, R39, CTRL_ALU(5)
        %else
            S_IADD3_R   R45, R45, R33, R35, CTRL_ALU(5)
            S_IADD3_R   R45, R45, R37, RZ, CTRL_ALU(5)
        %endif
        %assign _k _k + 4
    %endrep
    S_ISUB_R            R45, RZ, R45, CTRL_ALU(6)         ; in-warp rank
    S_ISETP_U32_I       CMP_LT, P0, R45, 8, CTRL_YLD(13)
    S_IMAD_I            R46, R3, 8, R45, CTRL_ALU(6)      ; slot
    S_SHL_I             R47, R46, 3, CTRL_ALU(1)
    S_SHL_I             R46, R46, 2, CTRL_ALU(5)
    S_STS_64            R47, 0x100, R20, CTRL_RD(5, 1), PRED_P0
    S_STS               R46, 0x300, R0,  CTRL_RD(5, 1), PRED_P0
    S_STS               R46, 0x400, R16, CTRL_RD(5, 1), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(32, 6)

    ; Stage 2: candidates c = tid < 64.
    S_ISETP_U32_I       CMP_GE, P0, R0, 64, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_SHL_I             R46, R0, 3, CTRL_ALU(1)
    S_SHL_I             R47, R0, 2, CTRL_ALU(5)
    S_LDS_64            R20, R46, 0x100, CTRL_WR(0, 1)    ; 2^64 - u_c
    S_LDS               R22, R47, 0x300, CTRL_WR(1, 1)    ; id_c
    S_LDS               R23, R47, 0x400, CTRL_WR(1, 1)    ; logit_c
    S_SHF_R_U32_I       R2, R0, 3, CTRL_ALU(1)            ; w_c
    S_LOP3_I            R3, R0, 7, LOP3_AND, CTRL_ALU(5)  ; in-warp rank (slot)
    S_ISUB_R            R44, RZ, R2, CTRL_ALU(1)          ; -w_c
    S_ISUB_R            R45, RZ, R3, CTRL_ALU(1)          ; -rank so far
    S_ISUB_R            R17, RZ, R20, CTRL_WAIT(1, 6)     ; u_c
    %assign _w 0
    %rep 8
        S_LDS_128       R24, RZ, (0x100 + 64*_w),      CTRL_WR(2, 1)
        S_LDS_128       R28, RZ, (0x100 + 64*_w + 16), CTRL_WR(3, 1)
        S_LDS_128       R32, RZ, (0x100 + 64*_w + 32), CTRL_WR(4, 1)
        S_LDS_128       R36, RZ, (0x100 + 64*_w + 48), CTRL_WR(5, 1)
        ; a = u_c - (w < w_c), or 0xffffffff (nothing beats it) on the own warp's block
        S_IADD3_I       R4, R44, _w, RZ, CTRL_ALU(1)
        S_LOP3_I        R5, R2, _w, LOP3_XOR, CTRL_ALU(4)
        S_SHF_R_U32_I   R4, R4, 31, CTRL_ALU(1)
        S_IADD3_I       R5, R5, -1, RZ, CTRL_ALU(4)
        S_ISUB_R        R6, R17, R4, CTRL_ALU(1)
        S_SHF_R_U32_I   R5, R5, 31, CTRL_ALU(5)
        S_ISUB_R        R5, RZ, R5, CTRL_ALU(5)
        S_LOP3_R        R6, R6, R5, LOP3_OR, CTRL_ALU(5)
        S_IMAD_WIDE_U32_I R8,  R6, 1, R24, CTRL_WAIT(4, 1)
        S_IMAD_WIDE_U32_I R10, R6, 1, R26, CTRL_ALU(1)
        S_IMAD_WIDE_U32_I R12, R6, 1, R28, CTRL_WAIT(8, 1)
        S_IMAD_WIDE_U32_I R14, R6, 1, R30, CTRL_ALU(4)
        S_IADD3_R       R45, R45, R9, R11, CTRL_ALU(1)
        S_IMAD_WIDE_U32_I R8,  R6, 1, R32, CTRL_WAIT(16, 1)
        S_IMAD_WIDE_U32_I R10, R6, 1, R34, CTRL_ALU(4)
        S_IADD3_R       R45, R45, R13, R15, CTRL_ALU(1)
        S_IMAD_WIDE_U32_I R12, R6, 1, R36, CTRL_WAIT(32, 1)
        S_IMAD_WIDE_U32_I R14, R6, 1, R38, CTRL_ALU(4)
        S_IADD3_R       R45, R45, R9, R11, CTRL_ALU(5)
        S_IADD3_R       R45, R45, R13, R15, CTRL_ALU(5)
        %assign _w _w + 1
    %endrep
    S_ISUB_R            R45, RZ, R45, CTRL_ALU(6)         ; global rank
    S_ISETP_U32_I       CMP_LT, P0, R45, 8, CTRL_YLD(13)
    S_MOV_C0            R12, 0x198, CTRL_ALU(1)           ; sids_va
    S_MOV_C0            R13, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x1a0, CTRL_ALU(1)           ; sprob_va
    S_MOV_C0            R15, 0x1a4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R45, 4, R12, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R14, R45, 4, R14, CTRL_ALU(5)
    XSTG_E              R12, 0, R22, CTRL_WAIT(2, 1), PRED_P0
    XSTG_E              R14, 0, R23, CTRL_ALU(1), PRED_P0
%endmacro

%macro D4_ROUTER_BF16 4-5 0
KERNEL %1
    D6_L2_INIT
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
%if %4
    ; D5 Cut 3: start the c0 line fills the MOV_C0s below wait on one by one.
    D5_C0_PF            R58, 0x180, 3                   ; sx, norm_w, w1/y1, sids/sprob, ctr
    D5_C0_PF            R59, 0x1c0, 3                   ; eps, inv_dim, imma_q/sc
%endif
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; w0_va (ROUTER, BF16)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
%if %2
    S_MOV_C0            R8, 0x1b0, CTRL_ALU(1)          ; sx_va (raw residual)
    S_MOV_C0            R9, 0x1b4, CTRL_ALU(1)
    S_MOV_C0            R56, 0x1b8, CTRL_ALU(1)         ; norm_w_va
    S_MOV_C0            R57, 0x1bc, CTRL_ALU(1)
%else
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; x_va (sx_norm)
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
%endif
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)         ; y0_va (sroute)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(6)          ; M
    S_SHF_R_U32_I       R2, R2, 1, CTRL_ALU(1)          ; M / 2
    S_SHF_R_U32_I       R3, R0, 7, CTRL_WAIT(3, 1)      ; half
    S_LOP3_I            R6, R0, 127, LOP3_AND, CTRL_ALU(4) ; t'
%if %5
    S_ISETP_U32_R       CMP_GT, P6, R1, R2, CTRL_ALU(1)  ; P6 = CTA M/2 + 1 publishes sx_norm, no rows
%endif
    S_ISETP_U32_R       CMP_EQ, P3, R1, R2, CTRL_YLD(13) ; P3 = SROUTER CTA
    S_IMAD_I            R7, R1, 2, R3, CTRL_ALU(6)      ; row = 2 * cta + half
    S_IMAD_WIDE_U32_I   R4, R7, 4096, R4, CTRL_ALU(1), PRED_NP3
    S_IMAD_WIDE_U32_I   R10, R7, 4, R10, CTRL_ALU(1), PRED_NP3
    S_MOV_C0            R4, 0x188, CTRL_ALU(1), PRED_P3 ; w1_va (SROUTER, BF16)
    S_MOV_C0            R5, 0x18c, CTRL_ALU(1), PRED_P3
    S_MOV_C0            R10, 0x190, CTRL_ALU(1), PRED_P3 ; y1_va (ssroute)
    S_MOV_C0            R11, 0x194, CTRL_ALU(6), PRED_P3
    S_IMAD_WIDE_U32_I   R4, R6, 8, R4, CTRL_ALU(1)
%if %2
    S_IMAD_WIDE_U32_I   R56, R6, 16, R56, CTRL_ALU(1)
%endif
    S_IMAD_WIDE_U32_I   R8, R6, 16, R8, CTRL_ALU(5)
%if %5
    ; D8 Cut 1: sx and norm w L1-cached L2::evict_last (the QMD's DW5 invalidates L1),
    ; router rows L1::evict_first + L2 256-byte prefetch; CTA M/2 + 1 loads no rows.
    D8_LDG_E_64_EF256   R16, R4, 0,    CTRL_WR(0, 1), PRED_NP6
    D8_LDG_E_64_EF256   R18, R4, 2048, CTRL_WR(0, 1), PRED_NP6
    D8_LDG_E_64_EF256   R20, R4, 1024, CTRL_WR(1, 1), PRED_NP6
    D8_LDG_E_64_EF256   R22, R4, 3072, CTRL_WR(1, 1), PRED_NP6
    XLDG_E_128          R40, R56, 0,    CTRL_WR(3, 1)
    XLDG_E_128          R44, R56, 4096, CTRL_WR(3, 1)
    XLDG_E_128          R48, R56, 2048, CTRL_WR(3, 1)
    XLDG_E_128          R52, R56, 6144, CTRL_WR(3, 1)
    D8_ACQBULK          CTRL_ALU(1)
    XLDG_E_128          R24, R8, 0,    CTRL_WR(2, 1)
    XLDG_E_128          R28, R8, 4096, CTRL_WR(2, 1)
    XLDG_E_128          R32, R8, 2048, CTRL_WR(2, 1)
    XLDG_E_128          R36, R8, 6144, CTRL_WR(2, 1)
%elif %2
    ; norm threads t' (R24, R28) and t' + 128 (R32, R36): sx L2-direct, on bar 2
    XLDG_E_128_STRONG_GPU R24, R8, 0,    CTRL_WR(2, 1)
    XLDG_E_128_STRONG_GPU R28, R8, 4096, CTRL_WR(2, 1)
    XLDG_E_128_STRONG_GPU R32, R8, 2048, CTRL_WR(2, 1)
    XLDG_E_128_STRONG_GPU R36, R8, 6144, CTRL_WR(2, 1)
    WLDG_E_64           R16, R4, 0,    CTRL_WR(0, 1)
    WLDG_E_64           R18, R4, 2048, CTRL_WR(0, 1)
    WLDG_E_64           R20, R4, 1024, CTRL_WR(1, 1)
    WLDG_E_64           R22, R4, 3072, CTRL_WR(1, 1)
    S_LDG_E_128         R40, R56, 0,    CTRL_WR(3, 1)
    S_LDG_E_128         R44, R56, 4096, CTRL_WR(3, 1)
    S_LDG_E_128         R48, R56, 2048, CTRL_WR(3, 1)
    S_LDG_E_128         R52, R56, 6144, CTRL_WR(3, 1)
%else
    ; virtual thread t': elements 4t'.. and 1024+4t'..; t'+128: 512+4t'.. and 1536+4t'..
    WLDG_E_64           R16, R4, 0,    CTRL_WR(0, 1)
    WLDG_E_64           R18, R4, 2048, CTRL_WR(0, 1)
    WLDG_E_64           R20, R4, 1024, CTRL_WR(1, 1)
    WLDG_E_64           R22, R4, 3072, CTRL_WR(1, 1)
    XLDG_E_128_STRONG_GPU R24, R8, 0,    CTRL_WR(0, 1)
    XLDG_E_128_STRONG_GPU R28, R8, 4096, CTRL_WR(0, 1)
    XLDG_E_128_STRONG_GPU R32, R8, 2048, CTRL_WR(1, 1)
    XLDG_E_128_STRONG_GPU R36, R8, 6144, CTRL_WR(1, 1)
%endif
    S_SHF_R_U32_I       R7, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_ALU(4) ; lane
    S_LOP3_I            R7, R7, 3, LOP3_AND, CTRL_ALU(1)  ; virtual warp w (0..3)
%if %5
    ; D8 Cut 1: no guard reads these within 13 cycles; no yields.
    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_ALU(1)    ; P0 = lane 0
    S_ISETP_U32_I       CMP_EQ, P5, R2, 0, CTRL_ALU(1)    ; P5 = lane 0
    S_ISETP_U32_I       CMP_EQ, P1, R6, 0, CTRL_ALU(1)    ; P1 = t' == 0
    S_ISETP_U32_I       CMP_EQ, P4, R0, 0, CTRL_ALU(1)    ; P4 = tid 0
    S_IMAD_I            R7, R7, 4, RZ, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_NE, P2, R3, 0, CTRL_ALU(1)    ; P2 = half 1
    S_MOV_R             R2, R7, CTRL_ALU(1)               ; w * 4 (norm warp slot)
%else
    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_YLD(13)   ; P0 = lane 0
    S_ISETP_U32_I       CMP_EQ, P5, R2, 0, CTRL_YLD(13)   ; P5 = lane 0 (rank: RTR_PICK clobbers P0)
    S_ISETP_U32_I       CMP_EQ, P1, R6, 0, CTRL_YLD(13)   ; P1 = t' == 0
    S_ISETP_U32_I       CMP_EQ, P4, R0, 0, CTRL_YLD(13)   ; P4 = tid 0
    S_IMAD_I            R7, R7, 4, RZ, CTRL_ALU(4)
%if %2
    S_ISETP_U32_I       CMP_EQ, P6, R1, 0, CTRL_YLD(13)   ; P6 = CTA 0 publishes sx_norm
    S_ISETP_U32_I       CMP_NE, P2, R3, 0, CTRL_YLD(13)   ; P2 = half 1
    S_MOV_R             R2, R7, CTRL_ALU(1)               ; w * 4 (norm warp slot)
%endif
%endif
    S_IMAD_I            R7, R3, 32, R7, CTRL_ALU(1)       ; half * 32 + w * 4
%if %2
    ; Sum of squares of norm threads t' (R12) and t' + 128 (R14), k_norm_quant256's order.
    S_FMUL_R            R12, R24, R24, CTRL_WAIT(4, 1)
    S_FMUL_R            R13, R25, R25, CTRL_ALU(1)
    S_FMUL_R            R14, R32, R32, CTRL_ALU(1)
    S_FMUL_R            R15, R33, R33, CTRL_ALU(1)
    S_FFMA_R            R12, R26, R26, R12, CTRL_ALU(1)
    S_FFMA_R            R13, R27, R27, R13, CTRL_ALU(1)
    S_FFMA_R            R14, R34, R34, R14, CTRL_ALU(1)
    S_FFMA_R            R15, R35, R35, R15, CTRL_ALU(1)
    S_FFMA_R            R12, R28, R28, R12, CTRL_ALU(1)
    S_FFMA_R            R13, R29, R29, R13, CTRL_ALU(1)
    S_FFMA_R            R14, R36, R36, R14, CTRL_ALU(1)
    S_FFMA_R            R15, R37, R37, R15, CTRL_ALU(1)
    S_FFMA_R            R12, R30, R30, R12, CTRL_ALU(1)
    S_FFMA_R            R13, R31, R31, R13, CTRL_ALU(1)
    S_FFMA_R            R14, R38, R38, R14, CTRL_ALU(1)
    S_FFMA_R            R15, R39, R39, R15, CTRL_ALU(3)
    S_FADD_R            R12, R12, R13, CTRL_ALU(1)
    S_FADD_R            R14, R14, R15, CTRL_ALU(4)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R13, R12, _d, CTRL_WR(4, 1)
        S_SHFL_BFLY     R15, R14, _d, CTRL_WR(5, 2)
        S_FADD_R        R12, R12, R13, CTRL_WAIT(16, 1)
        S_FADD_R        R14, R14, R15, CTRL_WAIT(32, 6)
        %assign _d (_d >> 1)
    %endrep
    S_STS               R2, 0x80, R12, CTRL_RD(4, 1), PRED_P0
    S_STS               R2, 0x90, R14, CTRL_RD(4, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(16, 6)
    S_LDS_128           R12, RZ, 0x80, CTRL_WR(4, 2)
    S_FADD_R            R2, R12, R13, CTRL_WAIT(16, 1)
    S_FADD_R            R13, R14, R15, CTRL_ALU(4)
    S_FADD_R            R2, R2, R13, CTRL_ALU(1)         ; (s0 + s1) + (s2 + s3)
    S_LDS_128           R12, RZ, 0x90, CTRL_WR(4, 2)
    S_FADD_R            R13, R12, R13, CTRL_WAIT(16, 1)
    S_FADD_R            R14, R14, R15, CTRL_ALU(4)
    S_FADD_R            R13, R13, R14, CTRL_ALU(4)       ; (s4 + s5) + (s6 + s7)
    S_FADD_R            R12, R2, R13, CTRL_ALU(1)
    S_MOV_C0            R14, 0x1c0, CTRL_ALU(1)          ; eps
    S_MOV_C0            R15, 0x1c4, CTRL_ALU(6)          ; inv_dim
    S_FFMA_R            R12, R12, R15, R14, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RSQ, R12, R12, CTRL_WR(4, 2)
    %assign _j 0
    %rep 16
        S_FMUL_R        (24+_j), (24+_j), R12, CTRL_WAIT(24*(_j==0), 1) ; bars 3 (norm w), 4 (rsq)
        %assign _j _j+1
    %endrep
    %assign _j 0
    %rep 16
        S_FMUL_R        (24+_j), (24+_j), (40+_j), CTRL_ALU(1)
        %assign _j _j+1
    %endrep
    ; Publish copy: half 0 holds norm thread t' (R24..R31), half 1 norm thread 128 + t'.
    %assign _j 0
    %rep 8
        S_MOV_R         (48+_j), (24+_j), CTRL_ALU(1), PRED_NP2
        S_MOV_R         (48+_j), (32+_j), CTRL_ALU(1), PRED_P2
        %assign _j _j+1
    %endrep
%if %5
    S_BRA               .%1_pub, PRED_P6, CTRL_ALU(5)     ; CTA M/2 + 1: publish only
%endif
    S_NOP               CTRL_WAIT(1, 1)                  ; bar 0 = W lo
%else
    S_NOP               CTRL_WAIT(1, 1)
%endif
    D3_RTR_VT           R16, R18, R24, R56
    S_NOP               CTRL_WAIT(2, 1)
    D3_RTR_VT           R20, R22, R32, R57

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R16, R56, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R17, R57, _d, CTRL_WR(1, 2)
        S_FADD_R        R56, R56, R16, CTRL_WAIT(1, 1)
        S_FADD_R        R57, R57, R17, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_STS               R7, 0,  R56, CTRL_RD(RB120(4), 1), PRED_P0
    S_STS               R7, 16, R57, CTRL_RD(RB120(4), 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(WB120(16), 6)
    ; Every thread sums its half's 8 partials (k_router_gemv2048's tree); t' == 0 stores.
    S_SHL_I             R3, R3, 5, CTRL_ALU(6)            ; half * 32
    S_LDS_128           R16, R3, 0,  CTRL_WR(0, 1)
    S_LDS_128           R20, R3, 16, CTRL_WR(1, 4)
    S_FADD_R            R16, R16, R17, CTRL_WAIT(1, 1)
    S_FADD_R            R18, R18, R19, CTRL_ALU(1)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(2, 1)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    S_FADD_R            R16, R16, R18, CTRL_ALU(1)
    S_FADD_R            R20, R20, R22, CTRL_ALU(4)
    S_FADD_R            R16, R16, R20, CTRL_ALU(6)
%if %3 && D6_ROUTER_REL
    ; D6 Cut 2: thread 0 stores both halves' logits and alone runs the release fence
    ; before its increment; the other warps go straight to the BAR.SYNC that hands out
    ; the counter. Half 1's sum is the same tree on its own SMEM partials.
    S_MOV_C0            R14, 0x1a8, CTRL_ALU(1)           ; ctr_va
    S_MOV_C0            R15, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R22, 0x178, CTRL_ALU(6)
    S_SHF_R_U32_I       R22, R22, 1, CTRL_ALU(1)          ; limit = M0 / 2 = grid - 1
    S_MOV_I             R23, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P1, R0, 32, CTRL_YLD(13)
    S_BRA               .%1_ctr, PRED_P1, CTRL_ALU(5)
    S_LDS_128           R24, RZ, 32, CTRL_WR(0, 1)
    S_LDS_128           R28, RZ, 48, CTRL_WR(1, 4)
    S_FADD_R            R24, R24, R25, CTRL_WAIT(1, 1)
    S_FADD_R            R26, R26, R27, CTRL_ALU(1)
    S_FADD_R            R28, R28, R29, CTRL_WAIT(2, 1)
    S_FADD_R            R30, R30, R31, CTRL_ALU(4)
    S_FADD_R            R24, R24, R26, CTRL_ALU(1)
    S_FADD_R            R28, R28, R30, CTRL_ALU(4)
    S_FADD_R            R17, R24, R28, CTRL_ALU(5)
    S_BRA               .%1_st1, PRED_P3, CTRL_ALU(5)
    XSTG_E_64           R10, 0, R16, CTRL_RD(4, 1), PRED_P4
    S_BRA               .%1_rel, PRED_PT, CTRL_ALU(5)
.%1_st1:
    XSTG_E              R10, 0, R16, CTRL_RD(4, 1), PRED_P4
.%1_rel:
    S_MEMBAR_ALL_GPU    CTRL_WAIT(16, 6)
    S_ERRBAR
    S_CGAERRBAR         CTRL_ALU(1)
    S_ATOMG_E_INC_STRONG_GPU R23, R14, R22, CTRL_WR(0, 2), PRED_P4
    S_STS               RZ, 0x40, R23, CTRL_RD_WAIT(3, 1, 2), PRED_P4
.%1_ctr:
    S_BAR_SYNC          CTRL_WAIT(8, 6)
    S_LDS               R23, RZ, 0x40, CTRL_WR(0, 2)
%else
    XSTG_E              R10, 0, R16, CTRL_RD(4, 1), PRED_P1
%if %3
    ; Release: both halves' logit stores are GPU-visible before thread 0's increment.
    S_MEMBAR_ALL_GPU    CTRL_WAIT(16, 6)
    S_ERRBAR
    S_CGAERRBAR         CTRL_ALU(1)
    S_BAR_SYNC          CTRL_ALU(6)
    S_MOV_C0            R14, 0x1a8, CTRL_ALU(1)           ; ctr_va
    S_MOV_C0            R15, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R22, 0x178, CTRL_ALU(6)
    S_SHF_R_U32_I       R22, R22, 1, CTRL_ALU(1)          ; limit = M0 / 2 = grid - 1
    S_MOV_I             R23, 0, CTRL_ALU(5)
    S_ATOMG_E_INC_STRONG_GPU R23, R14, R22, CTRL_WR(0, 2), PRED_P4
    S_STS               RZ, 0x40, R23, CTRL_RD_WAIT(3, 1, 2), PRED_P4
    S_BAR_SYNC          CTRL_WAIT(8, 6)
    S_LDS               R23, RZ, 0x40, CTRL_WR(0, 2)
%endif
%endif
%if %2
    S_BRA               .%1_no_pub, PRED_NP6, CTRL_ALU(5)
.%1_pub:
    ; CTA 0 (CTA M/2 + 1 with D8): store sx_norm and its Q8_1 copy as k_norm_quant256 does.
    S_MOV_C0            R40, 0x168, CTRL_ALU(1)           ; sx_norm_va
    S_MOV_C0            R41, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R0, 16, R40, CTRL_ALU(6)
    XSTG_E_128          R40, 0, R48, CTRL_RD(5, 1)
    XSTG_E_128          R40, 4096, R52, CTRL_RD(5, 1)
    S_MOV_C0            R40, 0x1c8, CTRL_WAIT(32, 1)      ; imma_q (after the STG reads of R40)
    S_MOV_C0            R41, 0x1cc, CTRL_ALU(1)
    S_MOV_C0            R42, 0x1d0, CTRL_ALU(1)           ; imma_sc
    S_MOV_C0            R43, 0x1d4, CTRL_ALU(1)
    S_SHF_R_U32_I       R44, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R45, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R0, 4, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R44, 8, R42, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R45, 0, CTRL_YLD(13)
    RMS_QUANT4          48, 0
    RMS_QUANT4          52, 1024
.%1_no_pub:
    S_NOP               CTRL_WAIT(1, 1)
%endif
%if %3
    S_ISETP_U32_R       CMP_NE, P1, R23, R22, CTRL_WAIT_YLD(1, 13)
    S_EXIT              PRED_P1, CTRL_ALU(5)
    D4_RANK_TAIL
%endif
    FINISH
%endmacro
D4_ROUTER_BF16 k_router_norm_bf16_rank, 1, 1, 0
D4_ROUTER_BF16 k_router_bf16_rank, 0, 1, 0
D4_ROUTER_BF16 k_router_norm_bf16, 1, 0, 0

; ============================================================================
; D4 Cut 4a: k_gemv_q8_dp4a_k2048_l1   (-DNO_D4_Q8_L1_P2)
; k_gemv_q8_dp4a (planar Q8_0 x Q8_1 DP4A, 1 warp/row, 4 rows/CTA) for K == 2048,
; batch 1: attn_qkv+gate+alpha+beta and q+k+v (multi_proj) and single K=2048
; matrices. Both trips' W loads leave in one burst (k_gemv_q8_dp4a waits one DRAM
; round trip per trip). X stays a per-lane plain LDG as in k_gemv_q8_dp4a (L1 serves
; the CTA's other warps): no SMEM, no BAR.SYNC, no STRONG loads (D3's SMEM-staged
; k_gemv_q8_dp4a_k2048 measured +97 us). Same two-trip DP4A/FFMA chain, butterfly
; and epilogue as k_gemv_q8_dp4a (bit-identical y). Rows past the end exit at once.
;   grid = (rows / 4, 1, 1), block = 128, regs = 56, shmem = 0x400
;   c0[0x160..0x1dc] as k_gemv_q8_dp4a (K fixed at 2048, ctaid_y == 0)
; ============================================================================
%macro D4_Q8_EPILOGUE 2
    ; %1 = label prefix, %2 = y prefetched in R28 on bar 4 (1) or loaded here (0).
    ; k_gemv_q8_dp4a's butterfly and flags epilogue on R29; y_ptr in R8:R9, flags in R12.
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_LOP3_I            R13, R12, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_BRA               .%1_chk_res, PRED_P2, CTRL_ALU(5)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)
    S_MOV_C0            R15, 0x18c, CTRL_ALU(6)
    S_LDG_E             R16, R14, 0, CTRL_WR(2, 4)
    S_FMUL_I            R16, R16, F32_NEG_LOG2E, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(2, 4)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(2, 4)
    S_FMUL_R            R29, R29, R16, CTRL_WAIT(4, 6)

.%1_chk_res:
    S_LOP3_I            R13, R12, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P2, R13, 0, CTRL_YLD(13)
    S_BRA               .%1_store, PRED_P2, CTRL_ALU(5)
%if %2
    S_FADD_R            R29, R29, R28, CTRL_WAIT(16, 6)
%else
    XLDG_E              R20, R8, 0, CTRL_WR(1, 4)
    S_FADD_R            R29, R29, R20, CTRL_WAIT(2, 6)
%endif
    XSTG_E              R8, 0, R29, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.%1_store:
    XSTG_E              R8, 0, R29, CTRL_ALU(6)
    FINISH
%endmacro

KERNEL k_gemv_q8_dp4a_k2048_l1
    D6_L2_INIT
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R2, 0x178, CTRL_ALU(1)          ; M0
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w0_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; y0_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)         ; flags
    S_MOV_C0            R30, 0x1d0, CTRL_ALU(1)         ; xq_va
    S_MOV_C0            R31, 0x1d4, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R14, R0, 5, CTRL_WAIT(3, 1)     ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_IMAD_I            R1, R1, 4, R14, CTRL_ALU(1)     ; g_row = ctaid_x*4 + warp
    S_IMAD_WIDE_U32_I   R30, R0, 32, R30, CTRL_ALU(1)   ; &xq[lane*32]

    ; Matrix select (k_gemv_q8_dp4a's)
    S_LOP3_I            R13, R12, 4, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R13, 0, CTRL_YLD(13)
    S_BRA               .k2l_single, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R14, 0x1a4, CTRL_ALU(6)         ; total_M
    S_ISETP_U32_R       CMP_GE, P0, R1, R14, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_ISETP_U32_R       CMP_LT, P0, R1, R2, CTRL_YLD(13)
    S_BRA               .k2l_sel_done, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R14, 0x1a0, CTRL_ALU(6)         ; M01
    S_ISETP_U32_R       CMP_LT, P0, R1, R14, CTRL_YLD(13)
    S_BRA               .k2l_m23, PRED_NP0, CTRL_ALU(5)
    S_ISUB_R            R1, R1, R2, CTRL_ALU(1)
    S_MOV_C0            R6, 0x190, CTRL_ALU(1)
    S_MOV_C0            R7, 0x194, CTRL_ALU(1)
    S_MOV_C0            R8, 0x198, CTRL_ALU(1)
    S_MOV_C0            R9, 0x19c, CTRL_ALU(4)
    S_BRA               .k2l_sel_done, PRED_PT, CTRL_ALU(5)
.k2l_m23:
    S_MOV_C0            R15, 0x1b8, CTRL_ALU(6)         ; M012
    S_ISETP_U32_R       CMP_LT, P0, R1, R15, CTRL_YLD(13)
    S_BRA               .k2l_m3, PRED_NP0, CTRL_ALU(5)
    S_ISUB_R            R1, R1, R14, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R7, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R8, 0x1b0, CTRL_ALU(1)
    S_MOV_C0            R9, 0x1b4, CTRL_ALU(4)
    S_BRA               .k2l_sel_done, PRED_PT, CTRL_ALU(5)
.k2l_m3:
    S_ISUB_R            R1, R1, R15, CTRL_ALU(1)
    S_MOV_C0            R6, 0x1c0, CTRL_ALU(1)
    S_MOV_C0            R7, 0x1c4, CTRL_ALU(1)
    S_MOV_C0            R8, 0x1c8, CTRL_ALU(1)
    S_MOV_C0            R9, 0x1cc, CTRL_ALU(4)
    S_BRA               .k2l_sel_done, PRED_PT, CTRL_ALU(5)
.k2l_single:
    S_ISETP_U32_R       CMP_GE, P0, R1, R2, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
.k2l_sel_done:
    ; W: trip 0 -> R16..R23 + R24 (bar 0), trip 1 -> R40..R47 + R25 (bar 1)
    ; X: trip 0 -> R32..R39 + R26 (bar 2), trip 1 -> R48..R55 + R27 (bar 3)
    S_MOV_C0            R2, 0x1d8, CTRL_ALU(1)          ; xsc_va
    S_MOV_C0            R3, 0x1dc, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8, R1, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(6)     ; row base
    S_IMAD_I            R14, R0, 2, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R2, R0, 8, R2, CTRL_ALU(4)      ; &xsc[lane] (d, s pairs)
    S_IADD3_I           R14, R14, 2048, RZ, CTRL_ALU(6) ; K + lane*2
    S_IMAD_WIDE_U32_I   R10, R14, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R0, 32, R6, CTRL_ALU(6)
    D6_Q8_W32           R16, R20, R6, 0,    CTRL_WR(0, 1)
    WLDG_E_U16          R24, R10, 0,    CTRL_WR(0, 1)
    D6_Q8_W32           R40, R44, R6, 1024, CTRL_WR(1, 1)
    WLDG_E_U16          R25, R10, 64,   CTRL_WR(1, 1)
    D8_ACQBULK          CTRL_ALU(1)
    XLDG_E_128          R32, R30, 0,    CTRL_WR(2, 1)
    XLDG_E_128          R36, R30, 16,   CTRL_WR(2, 1)
    XLDG_E              R26, R2,  0,    CTRL_WR(2, 1)
    XLDG_E_128          R48, R30, 1024, CTRL_WR(3, 1)
    XLDG_E_128          R52, R30, 1040, CTRL_WR(3, 1)
    XLDG_E              R27, R2,  256,  CTRL_WR(3, 1)

    D3_Q8_TRIP          R16, R32, R24, R26, 5           ; bars 0 + 2
    D3_Q8_TRIP          R40, R48, R25, R27, 10          ; bars 1 + 3
    D4_Q8_EPILOGUE      k2l, 0

; ============================================================================
; D4 Cut 4b: k_gemv_q8_dp4a_k4096_l1   (-DNO_D4_Q8_L1_P2)
; k_gemv_q8_dp4a for K == 4096, single matrix, batch 1 (ssm_out, attn_output):
; two rows per 64-thread CTA (1024 CTAs, one wave), 1 warp/row, 56 registers
; (k_gemv_q8_dp4a_k4096 holds all four trips: 118). Trips 0 and 1 load at entry into
; two register stages; trip t + 2 reloads stage t as soon as trip t is consumed, so
; each warp waits two DRAM round trips instead of four. X is a per-lane plain LDG
; (no SMEM, no BAR.SYNC) and y[row] is prefetched at entry for the residual add. The
; four trips run in order through k_gemv_q8_dp4a's DP4A/FFMA chain (bit-identical y).
;   grid = (rows / 2, 1, 1), block = 64, regs = 56, shmem = 0x400
;   c0[0x160..0x1dc] as k_gemv_q8_dp4a (K fixed at 4096, flags bits 0/1 only)
; ============================================================================
%macro D4_K4_STAGE 3
    ; %1 = trip, %2 = W/X stage regs base (16 or 40 / 32 or 48 pattern), %3 = stage 0/1
%if %3 == 0
    D6_Q8_W32           R16, R20, R6, (1024*%1),  CTRL_WR(0, 1)
    WLDG_E_U16          R24, R10, (64*%1),        CTRL_WR(0, 1)
    XLDG_E_128          R32, R30, (1024*%1),      CTRL_WR(2, 1)
    XLDG_E_128          R36, R30, (1024*%1 + 16), CTRL_WR(2, 1)
    XLDG_E              R26, R2,  (256*%1),       CTRL_WR(2, 1)
%else
    D6_Q8_W32           R40, R44, R6, (1024*%1),  CTRL_WR(1, 1)
    WLDG_E_U16          R25, R10, (64*%1),        CTRL_WR(1, 1)
    XLDG_E_128          R48, R30, (1024*%1),      CTRL_WR(3, 1)
    XLDG_E_128          R52, R30, (1024*%1 + 16), CTRL_WR(3, 1)
    XLDG_E              R27, R2,  (256*%1),       CTRL_WR(3, 1)
%endif
%endmacro

KERNEL k_gemv_q8_dp4a_k4096_l1
    D6_L2_INIT
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; y_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)         ; flags
    S_MOV_C0            R30, 0x1d0, CTRL_ALU(1)         ; xq_va
    S_MOV_C0            R31, 0x1d4, CTRL_ALU(1)
    S_MOV_C0            R2, 0x1d8, CTRL_ALU(1)          ; xsc_va
    S_MOV_C0            R3, 0x1dc, CTRL_ALU(1)
    S_MOV_C0            R14, 0x178, CTRL_ALU(1)         ; M
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R15, R0, 5, CTRL_WAIT(3, 1)     ; warp (0, 1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6) ; lane
    S_IMAD_I            R1, R1, 2, R15, CTRL_ALU(6)     ; row = ctaid_x*2 + warp
    S_ISETP_U32_R       CMP_GE, P0, R1, R14, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R8, R1, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_ALU(1)     ; row base
    S_IMAD_I            R14, R0, 2, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R0, 32, R30, CTRL_ALU(1)   ; &xq[lane*32]
    S_IMAD_WIDE_U32_I   R2, R0, 8, R2, CTRL_ALU(3)      ; &xsc[lane]
    S_IADD3_I           R14, R14, 4096, RZ, CTRL_ALU(4) ; K + lane*2
    XLDG_E              R28, R8, 0, CTRL_WR(4, 1)       ; y[row] for the residual add
    S_IMAD_WIDE_U32_I   R10, R14, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R0, 32, R6, CTRL_ALU(5)

    D4_K4_STAGE         0, 0, 0
    D4_K4_STAGE         1, 0, 1
    D3_Q8_TRIP          R16, R32, R24, R26, 5           ; trip 0: bars 0 + 2
    D4_K4_STAGE         2, 0, 0
    D3_Q8_TRIP          R40, R48, R25, R27, 10          ; trip 1: bars 1 + 3
    D4_K4_STAGE         3, 0, 1
    D3_Q8_TRIP          R16, R32, R24, R26, 5           ; trip 2
    D3_Q8_TRIP          R40, R48, R25, R27, 10          ; trip 3
    D4_Q8_EPILOGUE      k4l, 1

; ============================================================================
; D4 Cut 5: k_moe_gu_shared_dp4a_l1p2   (-DNO_D4_MOE_GU_L1P2)
; k_moe_gu_shared_dp4a_softmax with a new routed path (ctaid_y 0..7, K = 2048).
; Q4_GATE_UP_ROWS issues Up[k+1] and X[k+1] only after Up[k] and then waits on them
; at once: about one round trip per superblock. Here the 8 superblocks are unrolled
; into two register slots, each holding a superblock's Gate, Up and X (imma_q pair
; + imma_sc quad, plain per-lane LDG as in Q4_GATE_UP_ROWS: no SMEM, no BAR.SYNC,
; no STRONG loads, the parts of D3's k_moe_gu_shared_dp4a_smem the 9fe510f bisect
; blamed for its +88 us). Superblock k + 2 reloads slot k % 2 as soon as k is
; consumed, so every load has a whole superblock of compute to arrive in. Per-lane
; math (D3_Q4K_COMPUTE = EMIT_Q4K_DP4A_COMPUTE), butterflies and the SwiGLU
; epilogue are Q4_GATE_UP_ROWS's: bit-identical sup. The softmax warp and the
; shared path (ctaid_y == 8) are D2's.
;   grid = (ffwidth / 4, 9, 1), block = 128, regs = 60, shmem = 0x400
;   c0 as k_moe_gu_shared_dp4a_softmax (K = 2048)
; slot 0: gate hdr R16..R19 + qs R32 (bar 0), up hdr R20..R23 + qs R33 (bar 1),
;         xq R30/R31 + xds R24..R27 (bar 2)
; slot 1: gate hdr R48..R51 + qs R34 (bar 3), up hdr R52..R55 + qs R35 (bar 4),
;         xq R46/R47 + xds R56..R59 (bar 5)
; ============================================================================
%macro D4_GU_LOAD 2
    ; superblock %1 into slot %2
%if %2 == 0
    GU_LDG_E_128        R16, R6,  ((%1) * Q4K_BLOCK_BYTES), CTRL_WR(0, 1)
    GU_LDG_E            R32, R10, ((%1) * Q4K_BLOCK_BYTES), CTRL_WR(0, 1)
    GU_LDG_E_128        R20, R14, ((%1) * Q4K_BLOCK_BYTES), CTRL_WR(1, 1)
    GU_LDG_E            R33, R2,  ((%1) * Q4K_BLOCK_BYTES), CTRL_WR(1, 1)
    XLDG_E              R30, R8,  ((%1) * 256),      CTRL_WR(2, 1)
    XLDG_E              R31, R8,  ((%1) * 256 + 32), CTRL_WR(2, 1)
    XLDG_E_128          R24, R12, ((%1) * 64),       CTRL_WR(2, 1)
%else
    GU_LDG_E_128        R48, R6,  ((%1) * Q4K_BLOCK_BYTES), CTRL_WR(3, 1)
    GU_LDG_E            R34, R10, ((%1) * Q4K_BLOCK_BYTES), CTRL_WR(3, 1)
    GU_LDG_E_128        R52, R14, ((%1) * Q4K_BLOCK_BYTES), CTRL_WR(4, 1)
    GU_LDG_E            R35, R2,  ((%1) * Q4K_BLOCK_BYTES), CTRL_WR(4, 1)
    XLDG_E              R46, R8,  ((%1) * 256),      CTRL_WR(5, 1)
    XLDG_E              R47, R8,  ((%1) * 256 + 32), CTRL_WR(5, 1)
    XLDG_E_128          R56, R12, ((%1) * 64),       CTRL_WR(5, 1)
%endif
%endmacro

; Routed path of k_moe_gu_shared_dp4a_l1p2 (rank = ctaid_y - %1), shared with D5 Cut 1.
; %2 = 1 (D7 Cut 1): the CTA ranked the router logits itself; eid = SMEM 0x500[rank].
%macro D4_GU_L1P2_ROUTED 1-2 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R46, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R3,  0x178, CTRL_ALU(1)             ; M
    S_MOV_C0            R9,  0x180, CTRL_ALU(1)             ; row_stride
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; w_gate_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; w_up_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R48, 0x198, CTRL_ALU(1)             ; sids_va
    S_MOV_C0            R49, 0x19c, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)          ; acc_g
    S_MOV_I             R44, F32_ZERO, CTRL_ALU(1)          ; acc_u
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(4)

%if %2
    S_IADD3_I           R46, R46, -(%1), RZ, CTRL_WAIT(4, 6) ; rank = ctaid_y - %1
    S_SHL_I             R48, R46, 2, CTRL_ALU(5)
    S_LDS               R47, R48, 0x500, CTRL_WR(5, 1)      ; eid = the CTA's own rank (bar 5)
%elif %1
    S_IADD3_I           R46, R46, -(%1), RZ, CTRL_WAIT(4, 6) ; rank = ctaid_y - %1
    S_IMAD_WIDE_U32_I   R48, R46, 4, R48, CTRL_ALU(6)       ; &sids[rank]
    S_LDG_E_STRONG_GPU  R47, R48, 0, CTRL_WR(5, 1)          ; eid (bar 5)
%else
    S_IMAD_WIDE_U32_I   R48, R46, 4, R48, CTRL_WAIT(4, 6)   ; &sids[rank]
    S_LDG_E_STRONG_GPU  R47, R48, 0, CTRL_WR(5, 1)          ; eid (bar 5)
%endif

    S_SHF_R_U32_I       R11, R0, 5, CTRL_WAIT(1, 1)         ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)   ; lane
    S_IMAD_I            R1, R1, 4, R11, CTRL_WAIT(2, 6)     ; row
    S_ISETP_U32_R       CMP_GE, P6, R1, R3, CTRL_YLD(13)    ; row past the end
    S_EXIT              PRED_P6, CTRL_ALU(4)
    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(1)
    S_LOP3_I            R11, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R11, 0, CTRL_ALU(1)

    ; Expert rows: Q4_GATE_UP_ROWS's pointer math (bar 5 = eid)
    S_IMAD_R            R47, R47, R3, R1, CTRL_WAIT(32, 6)  ; eid * M + row
    S_IMAD_R            R1, R46, R3, R1, CTRL_ALU(1)        ; out = rank * M + row
    S_IMAD_I            R3, R0, 4, RZ, CTRL_ALU(4)          ; (M is dead from here)
    S_IMAD_WIDE_U32_R   R6,  R47, R9, R6,  CTRL_ALU(1)      ; gate_blk
    S_IMAD_WIDE_U32_R   R14, R47, R9, R14, CTRL_ALU(1)      ; up_blk
    S_IADD3_I           R3, R3, 16, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R10, R3, 1, R6,  CTRL_ALU(1)        ; gate_qs
    S_IMAD_WIDE_U32_I   R2, R3, 1, R14, CTRL_ALU(1)         ; up_qs

    ; X lane pointers (Q4_GATE_UP_ROWS's): xq + c*64 + sub*4, xds + c*16
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x190, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R13, 0x194, CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R0, 3, CTRL_ALU(1)             ; c
    S_LOP3_I            R16, R0, 7, LOP3_AND, CTRL_ALU(5)   ; sub
    S_SHL_I             R16, R16, 2, CTRL_ALU(5)
    S_IMAD_I            R16, R17, 64, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R17, 16, R12, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R8, R16, 1, R8, CTRL_ALU(5)

    D4_GU_LOAD          0, 0
    D4_GU_LOAD          1, 1
%assign _k 0
%rep 8
    %assign _s (_k % 2)
%if _s == 0
    D3_Q4K_COMPUTE      R16, R32, 1, R29, R30, R24, 4, 4    ; gate[k]: bars 0, 2
    D3_Q4K_COMPUTE      R20, R33, 2, R44, R30, R24, 0, 0    ; up[k]: bar 1
%else
    D3_Q4K_COMPUTE      R48, R34, 8, R29, R46, R56, 32, 32  ; gate[k]: bars 3, 5
    D3_Q4K_COMPUTE      R52, R35, 16, R44, R46, R56, 0, 0   ; up[k]: bar 4
%endif
%if _k + 2 < 8
    D4_GU_LOAD          (_k + 2), _s
%endif
    %assign _k _k + 1
%endrep

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 2)
        S_SHFL_BFLY     R21, R44, _d, CTRL_WR(2, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(6, 1)
        S_FADD_R        R44, R44, R21, CTRL_ALU(6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_MOV_I             R24, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R25, F32_POS_80, CTRL_ALU(1)
    S_FMUL_I            R26, R29, F32_NEG_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R26, R26, R24, CTRL_ALU(6)
    S_FMIN_R            R26, R26, R25, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R26, R26, CTRL_WR(0, 4)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R26, R26, CTRL_WR(0, 4)
    S_FMUL_R            R29, R29, R26, CTRL_WAIT(1, 6)
    S_FMUL_R            R29, R29, R44, CTRL_ALU(6)
    XSTG_E              R6, 0, R29, CTRL_ALU(6)
    FINISH
%endmacro

KERNEL k_moe_gu_shared_dp4a_l1p2
    D6_L2_INIT
    D2_GU_SHARED_HEAD
.routed_proj:
    D4_GU_L1P2_ROUTED 0

; ============================================================================
; D4 Cut 2: k_delta128_conv4_dec + k_rmsnorm_swiglu_heads_q8_1_cs   (-DNO_D4_DELTA_CONV4)
; k_conv4_l2_dec (30 QMDs) folded into k_delta128_dec. Each warp (v_idx, head h,
; key head kh = h & (Hk - 1)) computes, in registers, k_conv4_l2_dec's outputs it
; needs: q[kh] and k[kh] (4 channels per lane: 4-tap conv, SiLU, warp L2 norm; the
; branch-A op order) and v[v_idx] (branch B), then runs k_delta128_dec's step on
; them. sq/sk/sv are no longer written. Every warp of a CTA reads the same q/k
; inputs (L1). The v history is per warp (lane 0 updates it). The q/k history
; cannot be updated here: 256 warps in 64 CTAs read each key head's history, and a
; CTA of head kh + 16 may run after the writer. k_rmsnorm_swiglu_heads_q8_1_cs (the
; next QMD, 4096 threads = the 4096 q/k channels) shifts it instead.
;   grid = (valuewidth / 4, 1, 1), block = 128, regs = 64, shmem = 0x400 (1024 CTAs,
;   7 per SM fit at 64 registers: one wave)
;   keywidth = 2048, valuewidth = 4096 (hkey * 128, hvalue * 128) fixed
;   c0[0x160] sqkv_va  0x168 taps_va (CONV, f32 [convwidth][4])  0x170 hist_va (conv
;   state [convwidth][3])  0x178 sa_va  0x180 sb_va  0x188 acoef_va  0x190 dt_va
;   0x198 ssm_state_va  0x1a0 out_va  0x1a8 u32 Hk  0x1ac f32 eps
; ============================================================================
%macro D4_CONV4_QK 0
    ; k_conv4_l2_dec branch A on x R20..R23, hist R24..R35, taps R36..R51 (bars 1..3).
    ; Channel j's sum lands in its h_j.0 register: c0 R24, c1 R27, c2 R30, c3 R33.
    S_FMUL_R            R24, R36, R24, CTRL_WAIT(14, 1)     ; t0.0*h0.0
    S_FMUL_R            R27, R40, R27, CTRL_ALU(1)          ; t1.0*h1.0
    S_FMUL_R            R30, R44, R30, CTRL_ALU(1)          ; t2.0*h2.0
    S_FMUL_R            R33, R48, R33, CTRL_ALU(4)          ; t3.0*h3.0
    S_FFMA_R            R24, R37, R25, R24, CTRL_ALU(1)
    S_FFMA_R            R27, R41, R28, R27, CTRL_ALU(1)
    S_FFMA_R            R30, R45, R31, R30, CTRL_ALU(1)
    S_FFMA_R            R33, R49, R34, R33, CTRL_ALU(4)
    S_FFMA_R            R24, R38, R26, R24, CTRL_ALU(1)
    S_FFMA_R            R27, R42, R29, R27, CTRL_ALU(1)
    S_FFMA_R            R30, R46, R32, R30, CTRL_ALU(1)
    S_FFMA_R            R33, R50, R35, R33, CTRL_ALU(4)
    S_FFMA_R            R24, R39, R20, R24, CTRL_ALU(1)     ; + t0.3*x0
    S_FFMA_R            R27, R43, R21, R27, CTRL_ALU(1)
    S_FFMA_R            R30, R47, R22, R30, CTRL_ALU(1)
    S_FFMA_R            R33, R51, R23, R33, CTRL_ALU(4)
    ; 4x SiLU
    S_MOV_C0            R40, 0x1ac, CTRL_ALU(1)             ; eps
    S_FMUL_I            R36, R24, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R37, R27, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R38, R30, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R39, R33, F32_NEG_LOG2E, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R36, R36, CTRL_WR(0, 1)
    S_MUFU              MUFU_EX2, R37, R37, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R38, R38, CTRL_WR(2, 1)
    S_MUFU              MUFU_EX2, R39, R39, CTRL_WR(3, 2)
    S_FADD_I            R36, R36, F32_ONE, CTRL_WAIT(1, 1)
    S_FADD_I            R37, R37, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R38, R38, F32_ONE, CTRL_WAIT(4, 1)
    S_FADD_I            R39, R39, F32_ONE, CTRL_WAIT(8, 4)
    S_MUFU              MUFU_RCP, R36, R36, CTRL_WR(0, 1)
    S_MUFU              MUFU_RCP, R37, R37, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, R38, R38, CTRL_WR(2, 1)
    S_MUFU              MUFU_RCP, R39, R39, CTRL_WR(3, 2)
    S_FMUL_R            R24, R24, R36, CTRL_WAIT(1, 1)
    S_FMUL_R            R27, R27, R37, CTRL_WAIT(2, 1)
    S_FMUL_R            R30, R30, R38, CTRL_WAIT(4, 1)
    S_FMUL_R            R33, R33, R39, CTRL_WAIT(8, 4)
    ; Exact 128-channel warp L2 norm
    S_FMUL_R            R36, R24, R24, CTRL_ALU(1)
    S_FMUL_R            R37, R27, R27, CTRL_ALU(4)
    S_FFMA_R            R36, R30, R30, R36, CTRL_ALU(1)
    S_FFMA_R            R37, R33, R33, R37, CTRL_ALU(4)
    S_FADD_R            R36, R36, R37, CTRL_ALU(6)
    %assign _cd 16
    %rep 5
        S_SHFL_BFLY     R37, R36, _cd, CTRL_WR(0, 2)
        S_FADD_R        R36, R36, R37, CTRL_WAIT(1, 6)
        %assign _cd (_cd >> 1)
    %endrep
    S_FADD_R            R36, R36, R40, CTRL_ALU(6)          ; + eps
    S_MUFU              MUFU_RSQ, R36, R36, CTRL_WR(0, 2)
    S_FMUL_R            R24, R24, R36, CTRL_WAIT(1, 1)
    S_FMUL_R            R27, R27, R36, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R36, CTRL_ALU(1)
    S_FMUL_R            R33, R33, R36, CTRL_ALU(5)
%endmacro

%macro D4_CONV4_QK_LOAD 1
    ; q (%1 = 0) or k (%1 = 1) inputs of this lane's 4 channels
    S_LDG_E_128         R20, R4, (8192 * %1),       CTRL_WR(1, 1)  ; x0..3
    S_LDG_E_128         R24, R8, (24576 * %1),      CTRL_WR(1, 1)  ; h0.0 h0.1 h0.2 h1.0
    S_LDG_E_128         R28, R8, (24576 * %1 + 16), CTRL_WR(1, 1)  ; h1.1 h1.2 h2.0 h2.1
    S_LDG_E_128         R32, R8, (24576 * %1 + 32), CTRL_WR(1, 1)  ; h2.2 h3.0 h3.1 h3.2
    S_LDG_E_128         R36, R6, (32768 * %1),      CTRL_WR(2, 1)  ; t0.0..3
    S_LDG_E_128         R40, R6, (32768 * %1 + 16), CTRL_WR(2, 1)  ; t1.0..3
    S_LDG_E_128         R44, R6, (32768 * %1 + 32), CTRL_WR(3, 1)  ; t2.0..3
    S_LDG_E_128         R48, R6, (32768 * %1 + 48), CTRL_WR(3, 1)  ; t3.0..3
%endmacro

KERNEL k_delta128_conv4_dec
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; sqkv_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; taps_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; hist_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R16, 0x198, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R17, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x1a0, CTRL_ALU(1)             ; out_va
    S_MOV_C0            R19, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R3,  0x1a8, CTRL_ALU(4)             ; Hk

    S_SHF_R_U32_I       R2, R0, 5, CTRL_WAIT(3, 1)          ; warp (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)   ; lane
    S_IMAD_I            R1, R1, 4, R2, CTRL_ALU(1)          ; v_idx = cta*4 + warp
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(4)
    S_SHF_R_U32_I       R2, R1, 7, CTRL_ALU(1)              ; h = v_idx >> 7
    S_SHL_I             R20, R0, 2, CTRL_ALU(4)             ; lane * 4
    S_LOP3_R            R3, R2, R3, LOP3_AND, CTRL_ALU(1)   ; kh
    S_IMAD_I            R20, R1, 128, R20, CTRL_ALU(4)      ; v_idx*128 + lane*4
    S_IMAD_I            R3, R3, 32, R0, CTRL_ALU(1)         ; g = kh*32 + lane
    S_IMAD_WIDE_U32_I   R10, R1, 4,  R4, CTRL_ALU(1)        ; v: sqkv + v_idx*4 (+16384)
    S_IMAD_WIDE_U32_I   R12, R1, 16, R6, CTRL_ALU(1)        ; v: taps + v_idx*16 (+65536)
    S_IMAD_WIDE_U32_I   R14, R1, 12, R8, CTRL_ALU(1)        ; v: hist + v_idx*12 (+49152)
    S_IMAD_WIDE_U32_I   R16, R20, 4, R16, CTRL_ALU(1)       ; state_ptr
    S_IMAD_WIDE_U32_I   R18, R1, 4, R18, CTRL_ALU(1)        ; out_ptr
    S_IMAD_WIDE_U32_I   R4, R3, 16, R4, CTRL_ALU(1)         ; q: x + g*16 (k: +8192)
    S_IMAD_WIDE_U32_I   R6, R3, 64, R6, CTRL_ALU(1)         ; q: taps + g*64 (k: +32768)
    S_IMAD_WIDE_U32_I   R8, R3, 48, R8, CTRL_ALU(4)         ; q: hist + g*48 (k: +24576)

    ; Burst 1: S (bar 5), v inputs (bar 4), q inputs (bars 1..3)
    S_LDG_E_128         R56, R16, 0,     CTRL_WR(5, 1)      ; S[0..3]
    S_LDG_E_128         R52, R12, 65536, CTRL_WR(4, 1)      ; v taps
    S_LDG_E             R60, R14, 49152, CTRL_WR(4, 1)      ; v h0
    S_LDG_E             R61, R14, 49156, CTRL_WR(4, 1)      ; v h1
    S_LDG_E             R62, R14, 49160, CTRL_WR(4, 1)      ; v h2
    S_LDG_E             R63, R10, 16384, CTRL_WR(4, 1)      ; v x
    D4_CONV4_QK_LOAD    0
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_YLD(13)     ; P5 = lane 0

    ; v (branch B): conv, history (lane 0), SiLU -> R3
    S_FMUL_R            R3, R52, R60, CTRL_WAIT(16, 4)
    S_FFMA_R            R3, R53, R61, R3, CTRL_ALU(4)
    S_FFMA_R            R3, R54, R62, R3, CTRL_ALU(4)
    S_FFMA_R            R3, R55, R63, R3, CTRL_ALU(6)
    S_STG_E             R14, 49152, R61, CTRL_RD(4, 1), PRED_P5
    S_STG_E             R14, 49156, R62, CTRL_RD(4, 1), PRED_P5
    S_STG_E             R14, 49160, R63, CTRL_RD(4, 1), PRED_P5
    S_FMUL_I            R10, R3, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R10, R10, CTRL_WR(0, 2)
    S_FADD_I            R10, R10, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R10, R10, CTRL_WR(0, 2)
    S_FMUL_R            R3, R3, R10, CTRL_WAIT(1, 6)        ; v

    ; q -> R10..R13
    D4_CONV4_QK
    S_MOV_R             R10, R24, CTRL_ALU(1)
    S_MOV_R             R11, R27, CTRL_ALU(1)
    S_MOV_R             R12, R30, CTRL_ALU(1)
    S_MOV_R             R13, R33, CTRL_ALU(1)

    ; Burst 2: k inputs (bars 1..3) and the head scalars (bar 4)
    D4_CONV4_QK_LOAD    1
    S_MOV_C0            R52, 0x178, CTRL_WAIT(16, 1)        ; sa_va (bar 4: v history STG read R61..R63)
    S_MOV_C0            R53, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R54, 0x180, CTRL_ALU(1)             ; sb_va
    S_MOV_C0            R55, 0x184, CTRL_ALU(1)
    S_MOV_C0            R60, 0x188, CTRL_ALU(1)             ; acoef_va
    S_MOV_C0            R61, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R62, 0x190, CTRL_ALU(1)             ; dt_va
    S_MOV_C0            R63, 0x194, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R52, R2, 4, R52, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R54, R2, 4, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R60, R2, 4, R60, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R62, R2, 4, R62, CTRL_ALU(5)
    S_LDG_E             R52, R52, 0, CTRL_WR(4, 1)          ; alpha
    S_LDG_E             R54, R54, 0, CTRL_WR(4, 1)          ; beta
    S_LDG_E             R60, R60, 0, CTRL_WR(4, 1)          ; A
    S_LDG_E             R62, R62, 0, CTRL_WR(4, 1)          ; dt_bias

    ; k -> R24, R27, R30, R33
    D4_CONV4_QK

    ; k_delta128_dec's step. Exact softplus(alpha + dt_bias) -> g = exp(A * softplus)
    S_FADD_R            R36, R52, R62, CTRL_WAIT(16, 4)     ; bar 4: alpha, beta, A, dt
    S_FMUL_I            R37, R54, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMAX_ABS_R        R39, RZ, R36, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R37, R37, CTRL_WR(1, 1)
    S_FMUL_I            R39, R39, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R39, R39, CTRL_WR(2, 4)
    S_FADD_I            R37, R37, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R40, R39, F32_ONE, CTRL_WAIT(4, 4)
    S_MUFU              MUFU_RCP, R37, R37, CTRL_WR(1, 1)
    S_FADD_I            R41, R40, 0xbf800000, CTRL_ALU(4)
    S_MUFU              MUFU_RCP, R42, R40, CTRL_WR(2, 1)
    S_FSUB_R            R41, R39, R41, CTRL_ALU(4)
    S_MUFU              MUFU_LG2, R39, R40, CTRL_WR(0, 1)
    S_FMUL_R            R41, R41, R42, CTRL_WAIT(4, 4)
    S_FMAX_R            R36, R36, RZ, CTRL_ALU(1)
    S_FFMA_I            R39, R39, F32_LN2, R41, CTRL_WAIT(1, 6)
    S_FADD_R            R36, R36, R39, CTRL_ALU(4)
    S_FMUL_R            R36, R36, R60, CTRL_ALU(4)
    S_FMUL_I            R36, R36, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R36, R36, CTRL_WR(2, 1)

    ; dot_sk = sum(S[0..3] * k[0..3]) (bar 5 = S)
    S_FMUL_R            R39, R24, R56, CTRL_WAIT(32, 1)
    S_FMUL_R            R40, R27, R57, CTRL_ALU(4)
    S_FFMA_R            R39, R30, R58, R39, CTRL_ALU(1)
    S_FFMA_R            R40, R33, R59, R40, CTRL_ALU(4)
    S_FADD_R            R39, R39, R40, CTRL_ALU(4)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R40, R39, _d, CTRL_WR(0, 4)
        S_FADD_R        R39, R39, R40, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep

    ; delta = beta_sig * (v - g * dot_sk) (bars 1, 2: beta_sig, g)
    S_FMUL_R            R39, R39, R36, CTRL_WAIT(6, 4)
    S_FSUB_R            R39, R3, R39, CTRL_ALU(4)
    S_FMUL_R            R39, R39, R37, CTRL_ALU(4)

    S_FMUL_R            R56, R56, R36, CTRL_ALU(1)
    S_FMUL_R            R57, R57, R36, CTRL_ALU(1)
    S_FMUL_R            R58, R58, R36, CTRL_ALU(1)
    S_FMUL_R            R59, R59, R36, CTRL_ALU(4)
    S_FFMA_R            R56, R24, R39, R56, CTRL_ALU(1)
    S_FFMA_R            R57, R27, R39, R57, CTRL_ALU(1)
    S_FFMA_R            R58, R30, R39, R58, CTRL_ALU(1)
    S_FFMA_R            R59, R33, R39, R59, CTRL_ALU(4)

    S_FMUL_R            R40, R10, R56, CTRL_ALU(1)
    S_FMUL_R            R41, R11, R57, CTRL_ALU(4)
    S_FFMA_R            R40, R12, R58, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R13, R59, R41, CTRL_ALU(4)
    S_FADD_R            R40, R40, R41, CTRL_ALU(4)
    S_STG_E_128         R16, 0, R56, CTRL_ALU(1)            ; state write leaves early
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R41, R40, _d, CTRL_WR(0, 4)
        S_FADD_R        R40, R40, R41, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep

    S_FMUL_I            R40, R40, F32_INV_SQRT128, CTRL_ALU(6)
    S_STG_E             R18, 0, R40, CTRL_ALU(6), PRED_P5
    FINISH

; EMIT_WARP_Q8_1_STORE with its FSEL 13 cycles after the FSETP (one more stall).
%macro D4_WARP_Q8_1_STORE 7
    S_FMAX_ABS_R        (%6+0), RZ, %1, CTRL_ALU(1)         ; amax
    S_MOV_R             (%6+1), %1, CTRL_ALU(5)             ; sum
    %assign _wqd 16
    %rep 5
        S_SHFL_BFLY     (%6+2), (%6+0), _wqd, CTRL_WR(0, 1)
        S_SHFL_BFLY     (%6+3), (%6+1), _wqd, CTRL_WR(1, 2)
        S_FMAX_R        (%6+0), (%6+0), (%6+2), CTRL_WAIT(1, 1)
        S_FADD_R        (%6+1), (%6+1), (%6+3), CTRL_WAIT(2, 6)
        %assign _wqd (_wqd >> 1)
    %endrep
    S_FMUL_I            (%6+2), (%6+0), F32_INV_127, CTRL_ALU(1) ; d_x (even reg!)
    S_FMUL_I            (%6+3), (%6+1), F32_EIGHTH,  CTRL_ALU(1) ; s_x8
    S_MUFU              MUFU_RCP, (%6+4), (%6+0), CTRL_WR(2, 2)  ; inv_amax (bar 2)
    S_FSETP_R           CMP_GT, P2, (%6+0), RZ, CTRL_ALU(5)
    S_STG_E_64          %3, %5, (%6+2), CTRL_RD(4, 1), %7        ; {d_x, s_x8} (rd bar 4)
    S_FMUL_I            (%6+4), (%6+4), F32_127, CTRL_WAIT(4, 6)       ; FSEL P2 at 13 cycles (3.9)
    S_FSEL_R            (%6+4), (%6+4), RZ, P2, CTRL_ALU(6)
    S_FMUL_R            (%6+5), %1, (%6+4), CTRL_ALU(6)
    S_F2I_S32_RN        (%6+5), (%6+5), CTRL_WR(0, 2)
    S_IMIN_S32_I        (%6+5), (%6+5), 127,  CTRL_WAIT(1, 5)
    S_IMAX_S32_I        (%6+5), (%6+5), -127, CTRL_ALU(6)
    S_STG_E_U8          %2, %4, (%6+5), CTRL_RD(4, 2)
    S_NOP               CTRL_WAIT(16, 1)                    ; retire STG rd bar 4
%endmacro

; k_rmsnorm_swiglu_heads_q8_1 plus the q/k conv-history shift that
; k_delta128_conv4_dec leaves for this QMD: thread idx = h*128 + tid (one per q/k
; channel; hvalue * 128 == 2 * keywidth) sets hist[idx] = (hist[idx][1],
; hist[idx][2], sqkv[idx]), exactly k_conv4_l2_dec's update.
;   grid = (hvalue, 1, 1), block = 128, regs = 42, shmem = 1024
;   c0 as k_rmsnorm_swiglu_heads_q8_1; 0x198 u64 sqkv_va, 0x1a0 u64 hist_va
KERNEL k_rmsnorm_swiglu_heads_q8_1_cs
    D8_ACQBULK          CTRL_ALU(1)
    D8_PREEXIT          CTRL_ALU(1)
    D6_L2_INIT
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; head
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; sout_va
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; w_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; sz_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)             ; snorm_va
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R36, 0x198, CTRL_ALU(1)             ; sqkv_va
    S_MOV_C0            R37, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R34, 0x1a0, CTRL_ALU(1)             ; hist_va
    S_MOV_C0            R35, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R13, 0x184, CTRL_ALU(6)             ; eps

    S_IMAD_I            R14, R1, 128, R0, CTRL_WAIT(3, 6)   ; idx = h*128 + tid
    S_IMAD_WIDE_U32_I   R4,  R14, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R0,  4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R14, 4, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R14, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R14, 4, R36, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R14, 12, R34, CTRL_ALU(4)

    XLDG_E              R16, R4, 0, CTRL_WR(0, 1)           ; sout (L2EL)
    XLDG_E              R17, R6, 0, CTRL_WR(1, 1)           ; norm w (L2EL)
    XLDG_E              R18, R8, 0, CTRL_WR(2, 1)           ; z (L2EL)
    XLDG_E              R38, R34, 4, CTRL_WR(2, 1)          ; hist[idx][1] (L2EL)
    XLDG_E              R39, R34, 8, CTRL_WR(2, 1)          ; hist[idx][2] (L2EL)
    XLDG_E              R40, R36, 0, CTRL_WR(2, 1)          ; x = sqkv[idx] (L2EL)

    S_LOP3_I            R19, R0, 31, LOP3_AND, CTRL_ALU(1)  ; lane
    S_SHF_R_U32_I       R20, R0, 5, CTRL_ALU(6)             ; warp
    S_ISETP_U32_I       CMP_EQ, P0, R19, 0, CTRL_ALU(1)     ; P0 = (lane == 0)
    S_SHL_I             R20, R20, 2, CTRL_ALU(1)

    ; Start SiLU(z) while waiting sout (bar 2); shift the conv history (L2EL)
    S_FMUL_I            R21, R18, F32_NEG_LOG2E, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_EX2, R21, R21, CTRL_WR(3, 1)
    XSTG_E              R34, 0, R38, CTRL_ALU(1)
    XSTG_E              R34, 4, R39, CTRL_ALU(1)
    XSTG_E              R34, 8, R40, CTRL_ALU(1)

    ; RMSNorm over 128 elements (wait bar 0 = sout)
    S_FMUL_R            R22, R16, R16, CTRL_WAIT(1, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R23, R22, _d, CTRL_WR(4, 2)
        S_FADD_R        R22, R22, R23, CTRL_WAIT(16, 6)
        %assign _d (_d >> 1)
    %endrep
    S_STS               R20, 0, R22, CTRL_RD(5, 2), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LDS_128           R24, RZ, 0, CTRL_WR(4, 2)
    S_FADD_R            R22, R24, R25, CTRL_WAIT(16, 1)
    S_FADD_R            R23, R26, R27, CTRL_ALU(4)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    S_FFMA_I            R22, R22, 0x3c000000, R13, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R22, R22, CTRL_WR(4, 1)

    ; Finish SiLU(z) (wait bar 3)
    S_FADD_I            R21, R21, F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, R21, R21, CTRL_WR(3, 2)
    S_FMUL_R            R18, R18, R21, CTRL_WAIT(8, 4)

    ; out = sout * inv_rms * w * silu(z) (wait bar 1+4 = mask 18)
    S_FMUL_R            R16, R16, R22, CTRL_WAIT(18, 4)
    S_FMUL_R            R16, R16, R17, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R18, CTRL_ALU(6)

    ; Setup xq_ptr (R24:25) & xds_ptr (R26:27) before STG snorm
    S_MOV_C0            R24, 0x188, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R25, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R26, 0x190, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R27, 0x194, CTRL_ALU(6)
    S_SHF_R_U32_I       R20, R14, 5, CTRL_ALU(6)            ; blk = idx >> 5
    S_IMAD_WIDE_U32_I   R24, R14, 1, R24, CTRL_ALU(1)       ; &xq[idx]
    S_IMAD_WIDE_U32_I   R26, R20, 8, R26, CTRL_ALU(1)       ; &xds[blk]
    S_STG_E             R10, 0, R16, CTRL_ALU(6)            ; snorm[idx]

    D4_WARP_Q8_1_STORE R16, R24, R26, 0, 0, 28, PRED_P0
    FINISH

; ============================================================================
; D4 Cut 6: k_matvec_q6_k_q8_1_argmax   (-DNO_D4_LMHEAD_ARGMAX)
; Greedy decode head: k_matvec_q6_k_q8_1 + k_argmax_fast_p1 + k_argmax_fast_p2 in one
; QMD, with no logits write (1 MB) or read-back. Persistent grid (G CTAs, 128 threads):
; warp w of CTA c computes rows c*4 + w, + 4G, ... through k_matvec_q6_k_q8_1's exact
; per-row code (EMIT_Q6K_DP4A_LOOP, then its butterfly), so every logit is
; bit-identical, and keeps the first row of strictly larger logit (rows ascend, so
; the lowest id wins ties, as in k_argmax_fast_p1). The CTA's four warp winners and
; then the G CTA winners reduce with ARGMAX_TIE_UPDATE (max value, lowest id on
; ties): the CTA's thread 0 stores its pair to scratch, MEMBAR.GPU, bumps a
; self-resetting counter (limit G - 1), and the last CTA reduces the G pairs and
; stores the token id. Same winner as the three QMDs.
;   grid = (G, 1, 1) with G <= 1408, block = 128, regs = 56, shmem = 0x400
;   c0 as k_matvec_q6_k_q8_1 (0x160 y_va unused); 0x190 u64 scratch_va (G pairs),
;   0x198 u64 out_id_va, 0x1a0 u64 ctr_va, 0x1a8 u32 G
; ============================================================================
KERNEL k_matvec_q6_k_q8_1_argmax
    D6_L2_INIT
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2,  0x178, CTRL_ALU(1)             ; M
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)             ; K
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)             ; row_stride
    S_MOV_C0            R44, 0x168, CTRL_ALU(1)             ; w_va
    S_MOV_C0            R45, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R50, 0x170, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R51, 0x174, CTRL_ALU(1)
    S_MOV_C0            R52, 0x188, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R53, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R5,  0x1a8, CTRL_ALU(1)             ; G
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R54, F32_NEG_INF, CTRL_ALU(1)       ; best_val
    S_MOV_I             R55, 0x7fffffff, CTRL_ALU(4)        ; best_id

    S_SHF_R_U32_I       R46, R0, 5, CTRL_WAIT(3, 2)         ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(4)   ; lane
    S_SHL_I             R5, R5, 2, CTRL_ALU(1)              ; row step = 4G
    S_IMAD_I            R1, R1, 4, R46, CTRL_ALU(1)         ; first row = cta*4 + warp
    S_SHF_R_U32_I       R49, R3, 8, CTRL_ALU(1)             ; n_blks

    ; h = lane>>4 (R16), g = (lane>>3)&1 (R17), q*4 (R18), sub16 = (lane&7)>>2 (R19)
    S_SHF_R_U32_I       R16, R0, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R18, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R18, 2, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P4, R17, 0, CTRL_ALU(2)     ; P4 = (g != 0)
    S_SHL_I             R18, R18, 2, CTRL_ALU(6)
    ; per-row lane offsets: ql = h*64 + g*32 + q*4, qh = 128 + h*32 + q*4,
    ; sc = 192 + h*8 + g*2 + sub16; x bases as k_matvec_q6_k_q8_1
    S_IMAD_I            R46, R16, 64, R18, CTRL_ALU(6)
    S_IMAD_I            R46, R17, 32, R46, CTRL_ALU(1)
    S_IMAD_I            R47, R16, 32, R18, CTRL_ALU(6)
    S_IADD3_I           R47, R47, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            R48, R16, 8, R19, CTRL_ALU(6)
    S_IMAD_I            R48, R17, 2, R48, CTRL_ALU(6)
    S_IADD3_I           R48, R48, 192, RZ, CTRL_ALU(1)
    S_IMAD_I            R20, R16, 128, R18, CTRL_ALU(6)
    S_IMAD_I            R20, R17, 32,  R20, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R50, R20, 1,   R50, CTRL_ALU(1)
    S_IMAD_I            R20, R16, 4,   R17, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R52, R20, 8,   R52, CTRL_ALU(2)

    S_ISETP_U32_R       CMP_LT, P3, R1, R2, CTRL_YLD(13)
    S_BRA               .q6am_rows_done, PRED_NP3, CTRL_ALU(5)
.q6am_row:
    ; previous row's loads (rd bar 0, bars 1..4) are done before the pointers move
    S_IMAD_WIDE_U32_R   R6, R1, R4, R44, CTRL_WAIT(31, 6)   ; blk_ptr
    S_IMAD_WIDE_U32_I   R10, R46, 1, R6, CTRL_ALU(1)        ; ql_ptr
    S_IMAD_WIDE_U32_I   R12, R47, 1, R6, CTRL_ALU(1)        ; qh_ptr
    S_IMAD_WIDE_U32_I   R14, R48, 1, R6, CTRL_ALU(1)        ; sc_ptr
    S_MOV_R             R8,  R50, CTRL_ALU(1)
    S_MOV_R             R9,  R51, CTRL_ALU(1)
    S_MOV_R             R22, R52, CTRL_ALU(1)
    S_MOV_R             R23, R53, CTRL_ALU(1)
    S_MOV_R             R3,  R49, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

%define Q6K_LDG_W_U16 D6_LM_LDG_U16
%define Q6K_LDG_W_S8 D6_LM_LDG_S8
%define Q6K_LDG_X XLDG_E
    EMIT_Q6K_DP4A_LOOP  R3, 1, q6am
%define Q6K_LDG_W_U16 S_LDG_E_U16
%define Q6K_LDG_W_S8 S_LDG_E_S8
%define Q6K_LDG_X S_LDG_E
    S_NOP               CTRL_WAIT(2, 1)                     ; bar 1: the predicated-off last LD_A

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_FSETP_R           CMP_GT, P2, R29, R54, CTRL_YLD(13)
    S_MOV_R             R54, R29, CTRL_ALU(1), PRED_P2
    S_MOV_R             R55, R1, CTRL_ALU(1), PRED_P2
    S_IADD3_R           R1, R1, R5, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P3, R1, R2, CTRL_YLD(13)
    S_BRA               .q6am_row, PRED_P3, CTRL_ALU(5)
.q6am_rows_done:
    ; CTA winner (k_argmax_fast_p2's 4-warp merge)
    S_S2R               R16, SR_TID_X, CTRL_WR(0, 1)
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_YLD(13)     ; lane 0
    S_SHF_R_U32_I       R17, R16, 5, CTRL_WAIT(1, 6)
    S_SHL_I             R17, R17, 3, CTRL_ALU(6)            ; warp * 8
    S_STS_64            R17, 0, R54, CTRL_RD(RB120(2), 4), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)
    S_ISETP_U32_I       CMP_EQ, P6, R16, 0, CTRL_YLD(13)    ; P6 = thread 0 (kept)
    S_LDS_64            R10, RZ, 0,  CTRL_WR(0, 1)
    S_LDS_64            R12, RZ, 8,  CTRL_WR(1, 1)
    S_LDS_64            R14, RZ, 16, CTRL_WR(2, 1)
    S_LDS_64            R18, RZ, 24, CTRL_WR(3, 4)
    S_NOP               CTRL_WAIT(15, 1)
    ARGMAX_TIE_UPDATE   R10, R11, R12, R13
    ARGMAX_TIE_UPDATE   R10, R11, R14, R15
    ARGMAX_TIE_UPDATE   R10, R11, R18, R19
    S_S2R               R1, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R6, 0x190, CTRL_ALU(1)              ; scratch_va
    S_MOV_C0            R7, 0x194, CTRL_ALU(1)
    S_MOV_C0            R8, 0x1a0, CTRL_ALU(1)              ; ctr_va
    S_MOV_C0            R9, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R2, 0x1a8, CTRL_ALU(4)              ; G
    S_IMAD_WIDE_U32_I   R20, R1, 8, R6, CTRL_WAIT(1, 1)
    S_IADD3_I           R3, R2, -1, RZ, CTRL_ALU(5)         ; counter limit
    S_STG_E_64          R20, 0, R10, CTRL_RD(4, 1), PRED_P6
    ; Release: the pair is GPU-visible before this CTA's counter increment.
    S_MEMBAR_ALL_GPU    CTRL_WAIT(16, 6)
    S_ERRBAR
    S_CGAERRBAR         CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(5)
    S_ATOMG_E_INC_STRONG_GPU R23, R8, R3, CTRL_WR(0, 2), PRED_P6
    S_STS               RZ, 0x40, R23, CTRL_RD_WAIT(3, 1, 2), PRED_P6
    S_BAR_SYNC          CTRL_WAIT(8, 6)
    S_LDS               R23, RZ, 0x40, CTRL_WR(0, 2)
    S_ISETP_U32_R       CMP_NE, P1, R23, R3, CTRL_WAIT_YLD(1, 13)
    S_EXIT              PRED_P1, CTRL_ALU(5)

    ; Last CTA: thread t merges pairs t, t + 128, ... (< G, at most 11), L2-direct.
    S_IMAD_WIDE_U32_I   R6, R16, 8, R6, CTRL_ALU(1)
    S_MOV_I             R10, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R11, 0x7fffffff, CTRL_ALU(1)
    %assign _i 0
    %rep 11
        S_MOV_I         (24 + 2*_i), F32_NEG_INF, CTRL_ALU(1)
        S_MOV_I         (25 + 2*_i), 0x7fffffff, CTRL_ALU(1)
        %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 11
        S_IADD3_I       R12, R16, (128*_i), RZ, CTRL_ALU(6)
        S_ISETP_U32_R   CMP_LT, P0, R12, R2, CTRL_YLD(13)
        S_LDG_E_64_STRONG_GPU (24 + 2*_i), R6, (1024*_i), CTRL_WR(1, 1), PRED_P0
        %assign _i _i + 1
    %endrep
    S_NOP               CTRL_WAIT(2, 1)
    %assign _i 0
    %rep 11
        ARGMAX_TIE_UPDATE R10, R11, (24 + 2*_i), (25 + 2*_i)
        %assign _i _i + 1
    %endrep
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R12, R10, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R13, R11, _d, CTRL_WR(1, 4)
        S_NOP           CTRL_WAIT(3, 1)
        ARGMAX_TIE_UPDATE R10, R11, R12, R13
        %assign _d (_d >> 1)
    %endrep
    S_STS_64            R17, 0x80, R10, CTRL_RD(RB120(2), 4), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)
    S_EXIT              PRED_NP6, CTRL_ALU(4)
    S_LDS_64            R10, RZ, 0x80, CTRL_WR(0, 1)
    S_LDS_64            R12, RZ, 0x88, CTRL_WR(1, 1)
    S_LDS_64            R14, RZ, 0x90, CTRL_WR(2, 1)
    S_LDS_64            R18, RZ, 0x98, CTRL_WR(3, 4)
    S_MOV_C0            R6, 0x198, CTRL_ALU(1)              ; out_id_va
    S_MOV_C0            R7, 0x19c, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(15, 1)
    ARGMAX_TIE_UPDATE   R10, R11, R12, R13
    ARGMAX_TIE_UPDATE   R10, R11, R14, R15
    ARGMAX_TIE_UPDATE   R10, R11, R18, R19
    S_STG_E             R6, 0, R11, CTRL_ALU(6)
    FINISH

; Shared expert path of k_moe_gu_shared_dp4a_bal (ctaid_y 0, 1): warp pair (2s, 2s + 1)
; owns row y * M/2 + %1 * x + s (the even warp K 0..1023, the odd warp K 1024..2047).
%macro D5_GU_SHARED_ROWS 1
    ; R0 = tid (bar 0), R1 = ctaid_x (bar 1), R2 = ctaid_y (0 or 1)
    S_MOV_C0            R3,  0x178, CTRL_ALU(1)             ; M (sharedwidth == ffwidth)
    S_MOV_C0            R6,  0x1b8, CTRL_ALU(1)             ; w_sg_va
    S_MOV_C0            R7,  0x1bc, CTRL_ALU(1)
    S_MOV_C0            R14, 0x1c0, CTRL_ALU(1)             ; w_su_va
    S_MOV_C0            R15, 0x1c4, CTRL_ALU(1)
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; imma_q
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x190, CTRL_ALU(1)             ; imma_sc
    S_MOV_C0            R13, 0x194, CTRL_ALU(1)
    S_MOV_C0            R16, 0x1c8, CTRL_ALU(6)             ; sg_row_stride (2176)

    S_SHF_R_U32_I       R4, R0, 5, CTRL_WAIT(3, 1)          ; warp (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)   ; lane (0..31)
    S_SHF_R_U32_I       R3, R3, 1, CTRL_ALU(4)              ; M / 2
    S_LOP3_I            R17, R4, 1, LOP3_AND, CTRL_ALU(1)   ; half
    S_SHF_R_U32_I       R4, R4, 1, CTRL_ALU(4)              ; slot
    S_IMAD_I            R18, R0, 32, RZ, CTRL_ALU(1)        ; lane*32
    S_IMAD_I            R19, R0, 2, RZ, CTRL_ALU(1)         ; lane*2
    S_IMAD_I            R20, R0, 8, RZ, CTRL_ALU(1)         ; lane*8
    S_IMAD_I            R5, R0, 16, RZ, CTRL_ALU(1)         ; lane*16
    S_IMAD_I            R1, R1, %1, R4, CTRL_ALU(1)         ; rows_per_cta * x + slot
    S_IMAD_I            R18, R17, 1024, R18, CTRL_ALU(1)    ; half*1024 + lane*32
    S_IMAD_I            R19, R17, 64, R19, CTRL_ALU(1)      ; half*64 + lane*2
    S_IMAD_I            R20, R17, 256, R20, CTRL_ALU(1)     ; half*256 + lane*8
    S_IMAD_I            R5, R4, 512, R5, CTRL_ALU(1)        ; SMEM: slot*512 + lane*16
    S_ISETP_U32_I       CMP_NE, P1, R17, 0, CTRL_ALU(1)     ; P1 = odd warp (half 1)
    S_IMAD_R            R1, R2, R3, R1, CTRL_ALU(5)         ; row = y * M/2 + 2x + slot
    S_IADD3_I           R19, R19, 2048, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R6,  R1, R16, R6,  CTRL_ALU(1)      ; sg_row_base
    S_IMAD_WIDE_U32_R   R14, R1, R16, R14, CTRL_ALU(4)      ; su_row_base
    S_IMAD_WIDE_U32_I   R10, R19, 1, R6,  CTRL_ALU(1)       ; wgsc_ptr
    S_IMAD_WIDE_U32_I   R2,  R19, 1, R14, CTRL_ALU(1)       ; wusc_ptr
    S_IMAD_WIDE_U32_I   R6,  R18, 1, R6,  CTRL_ALU(1)       ; wg_ptr
    S_IMAD_WIDE_U32_I   R14, R18, 1, R14, CTRL_ALU(1)       ; wu_ptr
    S_IMAD_WIDE_U32_I   R8,  R18, 1, R8,  CTRL_ALU(1)       ; xq_ptr
    S_IMAD_WIDE_U32_I   R12, R20, 1, R12, CTRL_ALU(5)       ; xsc_ptr

    ; This warp's half: wg (bar 0), wu (bar 1), x and its scale (bar 2)
    D6_GU_Q8_W32        R16, R20, R6, 0,  CTRL_WR(0, 1)
    GU_LDG_E_U16        R40, R10, 0,  CTRL_WR(0, 1)
    D6_GU_Q8_W32        R24, R28, R14, 0, CTRL_WR(1, 1)
    GU_LDG_E_U16        R41, R2,  0,  CTRL_WR(1, 1)
    XLDG_E_128          R32, R8,  0,  CTRL_WR(2, 1)
    XLDG_E_128          R36, R8,  16, CTRL_WR(2, 1)
    XLDG_E              R42, R12, 0,  CTRL_WR(2, 2)

    ; Gate dot (bars 0 + 2): R44 = f32(dot), R45 = f32(d_w) * x_scale
    S_IDP4A_S8          R44, R16, R32, RZ,  CTRL_WAIT(5, 1)
    S_IDP4A_S8          R45, R20, R36, RZ,  CTRL_ALU(4)
    S_IDP4A_S8          R44, R17, R33, R44, CTRL_ALU(1)
    S_IDP4A_S8          R45, R21, R37, R45, CTRL_ALU(4)
    S_IDP4A_S8          R44, R18, R34, R44, CTRL_ALU(1)
    S_IDP4A_S8          R45, R22, R38, R45, CTRL_ALU(4)
    S_IDP4A_S8          R44, R19, R35, R44, CTRL_ALU(1)
    S_IDP4A_S8          R45, R23, R39, R45, CTRL_ALU(5)
    S_F16_TO_F32_H0     R43, R40, CTRL_ALU(1)
    S_IADD3_R           R44, R44, R45, RZ, CTRL_ALU(5)
    S_I2F_S32           R44, R44, CTRL_WR(4, 5)
    S_FMUL_R            R45, R43, R42, CTRL_ALU(1)

    ; Up dot (bar 1): R46 = f32(dot), R47 = f32(d_w) * x_scale
    S_IDP4A_S8          R46, R24, R32, RZ,  CTRL_WAIT(2, 1)
    S_IDP4A_S8          R47, R28, R36, RZ,  CTRL_ALU(4)
    S_IDP4A_S8          R46, R25, R33, R46, CTRL_ALU(1)
    S_IDP4A_S8          R47, R29, R37, R47, CTRL_ALU(4)
    S_IDP4A_S8          R46, R26, R34, R46, CTRL_ALU(1)
    S_IDP4A_S8          R47, R30, R38, R47, CTRL_ALU(4)
    S_IDP4A_S8          R46, R27, R35, R46, CTRL_ALU(1)
    S_IDP4A_S8          R47, R31, R39, R47, CTRL_ALU(5)
    S_F16_TO_F32_H0     R43, R41, CTRL_ALU(1)
    S_IADD3_R           R46, R46, R47, RZ, CTRL_ALU(5)
    S_I2F_S32           R46, R46, CTRL_WR(5, 5)
    S_FMUL_R            R47, R43, R42, CTRL_ALU(1)
    S_BRA               .gub_even, PRED_NP1, CTRL_ALU(5)

    ; Odd warp: (dot, scale) pairs to SMEM for the even warp, then done.
    S_STS_128           R5, 0, R44, CTRL_RD_WAIT(0, 48, 1)
    S_BAR_SYNC          CTRL_WAIT(1, 6)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.gub_even:
    S_FMUL_R            R48, R44, R45, CTRL_WAIT(16, 1)     ; acc_g = half 0
    S_FMUL_R            R49, R46, R47, CTRL_WAIT(32, 6)     ; acc_u = half 0
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS_128           R20, R5, 0, CTRL_WR(0, 2)
    S_FFMA_R            R48, R20, R21, R48, CTRL_WAIT(1, 1) ; acc_g += dot1 * scale1
    S_FFMA_R            R49, R22, R23, R49, CTRL_ALU(6)     ; acc_u += dot1 * scale1

    ; Warp reduce R48 (gate) & R49 (up), as D2_GU_SHARED_HEAD
    %assign _sd 16
    %rep 5
        S_SHFL_BFLY     R44, R48, _sd, CTRL_WR(0, 1)
        S_SHFL_BFLY     R45, R49, _sd, CTRL_WR(1, 2)
        S_FADD_R        R48, R48, R44, CTRL_WAIT(1, 1)
        S_FADD_R        R49, R49, R45, CTRL_WAIT(2, 6)
        %assign _sd (_sd >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)

    S_MOV_C0            R6, 0x1b0, CTRL_ALU(1)              ; sgate_va
    S_MOV_C0            R7, 0x1b4, CTRL_ALU(1)
    S_MOV_I             R24, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R25, F32_POS_80, CTRL_ALU(1)
    S_FMUL_I            R26, R48, F32_NEG_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R26, R26, R24, CTRL_ALU(6)
    S_FMIN_R            R26, R26, R25, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R26, R26, CTRL_WR(0, 2)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R26, R26, CTRL_WR(0, 2)
    S_FMUL_R            R48, R48, R26, CTRL_WAIT(1, 6)
    S_FMUL_R            R48, R48, R49, CTRL_ALU(6)
    XSTG_E              R6, 0, R48, CTRL_ALU(6)
    S_EXIT              PRED_PT, CTRL_ALU(5)

%endmacro

; ============================================================================
; D5 Cut 1: k_moe_gu_shared_dp4a_bal   (-DNO_D5_MOE_GU_BALANCED)
; k_moe_gu_shared_dp4a_l1p2 with the shared expert split so every CTA carries about
; the same bytes. In l1p2 the 128 shared CTAs (ctaid_y == 8, 4 Q8_0 rows each, 17.4 KB)
; launch last and do 1.9x the work of a routed CTA (4 Q4_K rows, 9.2 KB): they end
; every MoE gate/up QMD as a tail. Here the shared CTAs are ctaid_y 0 and 1 (launched
; first) with 2 rows each (8.7 KB): warp pair (0, 1) owns row y * M/2 + 2x, (2, 3)
; row y * M/2 + 2x + 1. The even warp runs l1p2's half 0 (K 0..1023), the odd warp
; half 1 (K 1024..2047). The odd warp hands its per-lane gate/up dots (I2F) and
; scales to the even warp through SMEM, which issues l1p2's half 1 FFMAs on the same
; values, then l1p2's butterflies and SwiGLU: bit-identical sgate. ctaid_y 2..9 run
; l1p2's routed path with rank = ctaid_y - 2 (CTA (0, 2) warp 0 normalizes sprob).
;   grid = (ffwidth / 4, 10, 1), block = 128, regs = 60, shmem = 0x400
;   c0 as k_moe_gu_shared_dp4a_softmax (K = 2048, ffwidth == sharedwidth, M % 4 == 0)
;   SMEM: slot * 512 + lane * 16: odd warp's (gate dot, gate scale, up dot, up scale)
; ============================================================================
%macro D5_GU_BAL 2
KERNEL %1
    D6_L2_INIT
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 2)
    S_ISETP_U32_I       CMP_LT, P0, R2, 2, CTRL_WAIT_YLD(4, 13)
    S_BRA               .gub_shared, PRED_P0, CTRL_ALU(5)

%if %2
    D7_GU_RANK_HEAD
%else
    ; Routed path: CTA (0, 2) warp 0 normalizes sprob[0..7] (D2_GU_SHARED_HEAD's code)
    S_IADD3_I           R2, R2, -2, RZ, CTRL_ALU(6)
    S_LOP3_R            R1, R1, R2, LOP3_OR, CTRL_WAIT(3, 6)
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_BRA               .routed_proj, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_GE, P0, R0, 32, CTRL_YLD(13)
    S_BRA               .routed_proj, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R8,  0x1a0, CTRL_ALU(1)
    S_MOV_C0            R9,  0x1a4, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1a8, CTRL_ALU(6)
    S_LOP3_I            R2, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R2, 4, R8, CTRL_ALU(6)
    XLDG_E              R13, R8, 0, CTRL_WR(0, 2)
    S_SHFL_IDX          R14, R13, 0, CTRL_WR_WAIT(1, 1, 2)
    S_FSUB_R            R13, R13, R14, CTRL_WAIT(2, 6)
    S_FMUL_I            R13, R13, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R13, R13, CTRL_WR(2, 2)
    S_MOV_R             R15, R13, CTRL_WAIT(4, 6)
    %assign _sd 4
    %rep 3
        S_SHFL_BFLY     R14, R15, _sd, CTRL_WR(0, 2)
        S_FADD_R        R15, R15, R14, CTRL_WAIT(1, 6)
        %assign _sd (_sd >> 1)
    %endrep
    S_MUFU              MUFU_RCP, R15, R15, CTRL_WR(2, 2)
    S_FMUL_R            R15, R15, R12, CTRL_WAIT(4, 6)
    S_FMUL_R            R13, R13, R15, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R0, 8, CTRL_YLD(13)
    XSTG_E              R8, 0, R13, CTRL_RD(5, 1), PRED_P0
    S_BRA               .routed_proj, PRED_PT, CTRL_WAIT(32, 5)

%endif
.gub_shared:
    D5_GU_SHARED_ROWS 2

.routed_proj:
    D4_GU_L1P2_ROUTED 2, %2
%endmacro
D5_GU_BAL k_moe_gu_shared_dp4a_bal, 0

; ============================================================================
; D5 Cut 2: k_moe_down_q5k_shared_4w   (-DNO_D5_MOE_DOWN_4W)
; k_moe_down_q5k_shared_2w with four warps per row: one row per 128-thread CTA,
; 2048 CTAs, 46 registers (+2 = 48: 10 CTAs, 40 warps per SM, against 2w's 24).
; Warp w runs ranks 2w and 2w + 1 (2w's two-stage loop, unrolled: rank 2w + 1's
; Stage A loads under rank 2w's Stage B compute) and stores both per-lane dots to
; SMEM. Warps 2 and 3 also run shared Q8_0 block w - 2 (2w's D4_SHD_Q8_HALF, loads
; issued at entry with the eid load) and store its per-lane dot and scale. After
; one BAR.SYNC warp 0 issues 2w's FFMAs in its order: row_acc = dot_r * prob_r +
; row_acc for r = 0..7 from +0, the shared sum dot0 * d0 + 0 then dot1 * d1 + it,
; then 2w's butterflies, sigmoid and residual adds: bit-identical y.
; D5_Q5K_STAGE is EMIT_Q5K_COMPUTE_STAGE with its R58/R61 temps moved to R21/R20
; (x_hi words already consumed when they are written): same ops, same order.
;   grid = (N, 1, 1), block = 128, regs = 46, shmem = 0x800 (0x600 used)
;   c0 as k_moe_down_q5k_shared_accum (topk, N, K, row_stride fixed: 8, 2048, 512, 352)
;   SMEM: dot[r] at r*128 + lane*4 (r = 0..7), shared block h: dot at 1024 + h*256
;         + lane*4, scale at 1152 + h*256 + lane*4
; bars: 0 weight-address / STS reads, 1 Stage A, 2 Stage B (+ shared q/d), 3 x_lo
;       (+ sgate lo), 4 x_hi (+ sgate hi), 5 eids
; ============================================================================
%macro D5_Q5K_STAGE 5
    S_NOP               CTRL_WAIT(%4, 1)
    S_SHF_R_U32_I       %3, %3, 4, CTRL_ALU(PAD120(4, 1)), PRED_P4
    S_SHF_R_U32_I       %3, %3, 2, CTRL_ALU(PAD120(4, 1)), PRED_P5

    S_LOP3_I            R24, %3, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R25, %3, 0x02020202, LOP3_AND, CTRL_ALU(4)
    S_SHL_I             R24, R24, 4, CTRL_ALU(1)
    S_SHL_I             R25, R25, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R26, %2, 4, CTRL_ALU(4)
    S_LOP3_3I           %2, %2,  0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           %3, R26, 0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(4)

    S_SHF_R_U32_I       R36, %2, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, %2,  0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, %2,  0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(3)
    S_LOP3_3I           R26, R36, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R36, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1, CTRL_ALU(2)

    S_FMUL_R            R32, R24, R16, CTRL_WAIT(8, 1)
    S_FMUL_R            R33, R25, R17, CTRL_ALU(1)
    S_FADD_R            R34, R16, R17, CTRL_ALU(1)
    S_FADD_R            R35, R18, R19, CTRL_ALU(1)
    S_SHF_R_U32_I       R36, %3, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, %3,  0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FFMA_R            R32, R26, R18, R32, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R19, R33, CTRL_ALU(1)
    S_LOP3_3I           R25, %3,  0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R36, 0x001f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R36, 0x1f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_R            R34, R34, R35, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_R            R32, R32, R33, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1, CTRL_ALU(2)

    S_FMUL_R            R35, R24, R20, CTRL_WAIT(16, 1)
    S_FMUL_R            R33, R25, R21, CTRL_ALU(1)
    S_FADD_R            R36, R20, R21, CTRL_ALU(1)
    S_FADD_R            R20, R22, R23, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, (%1 + 1), 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R25, (%1 + 2), 2, CTRL_ALU(1), PRED_P4
    S_FFMA_R            R35, R26, R22, R35, CTRL_ALU(1)
    S_FFMA_R            R33, R27, R23, R33, CTRL_ALU(1)
    S_SHF_R_U32_I       R21, (%1 + 3), 4, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R24, R24, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_FADD_R            R36, R36, R20, CTRL_ALU(1)
    S_LOP3_I            R25, R25, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_FADD_R            R35, R35, R33, CTRL_ALU(1)
    S_F16_TO_F32_H0     R26, (%1 + 0), CTRL_ALU(1)
    S_LOP3_3I           (%1 + 1), (%1 + 3), 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_F16_TO_F32_H1     R27, (%1 + 0), CTRL_ALU(1)
    S_LOP3_3I           (%1 + 2), R21,      0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(PAD120(3, 1)), PRED_P4

    S_SHF_R_U32_I       (%1 + 1), (%1 + 1), 16, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       (%1 + 2), (%1 + 2), 16, CTRL_ALU(4), PRED_P5

    S_LOP3_3I           R24, (%1 + 1), 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, (%1 + 2), 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R21, (%1 + 1), 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R20, (%1 + 2), 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(2)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R21, R21, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R20, R20, F32_NEG_MAGIC_B1, CTRL_ALU(2)

    S_FMUL_R            R32, R24, R32, CTRL_ALU(1)
    S_FMUL_R            R34, R25, R34, CTRL_ALU(4)
    S_FFMA_R            R32, R21, R35, R32, CTRL_ALU(1)
    S_FFMA_R            R34, R20, R36, R34, CTRL_ALU(4)
%if %5 == 1
    S_FMUL_R            R29, R26, R32, CTRL_ALU(4)
    S_FFMA_NEGA_R       R29, R27, R34, R29, CTRL_ALU(4)
%else
    S_FFMA_R            R29, R26, R32, R29, CTRL_ALU(4)
    S_FFMA_NEGA_R       R29, R27, R34, R29, CTRL_ALU(4)
%endif
%endmacro

%macro D5_SHD_Q8_HALF 4
    ; D4_SHD_Q8_HALF with its R30/R31 temps moved to R28/R29 and the 0x80808080 XOR
    ; constant in %4: R35 = the block's per-lane dot, R34 = f32(d).
    S_F16_TO_F32_H0     R34, %2, CTRL_ALU(1)
    S_LOP3_R            R28, (%1 + 0), %4, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R29, (%1 + 1), %4, LOP3_XOR, CTRL_ALU(4)
    S_SHF_R_U32_I       R32, R28, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, R28, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R25, R28, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(3)
    S_LOP3_3I           R26, R32, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R32, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1_M128, CTRL_ALU(2)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1_M128, CTRL_ALU(2)
    S_FMUL_R            R35, R24, (%3 + 0), CTRL_ALU(1)
    S_FMUL_R            R36, R25, (%3 + 1), CTRL_ALU(1)
    S_SHF_R_U32_I       R33, R29, 16, CTRL_ALU(1)
    S_LOP3_3I           R24, R29, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_FFMA_R            R35, R26, (%3 + 2), R35, CTRL_ALU(1)
    S_FFMA_R            R36, R27, (%3 + 3), R36, CTRL_ALU(1)
    S_LOP3_3I           R25, R29, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R26, R33, 0x00ff, R2, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R27, R33, 0xff00, R4, LOP3_AB_OR_C, CTRL_ALU(3)
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B1_M128, CTRL_ALU(1)
    S_FADD_I            R26, R26, F32_NEG_MAGIC_B0_M128, CTRL_ALU(1)
    S_FADD_I            R27, R27, F32_NEG_MAGIC_B1_M128, CTRL_ALU(3)
    S_FFMA_R            R35, R24, (%3 + 4), R35, CTRL_ALU(1)
    S_FFMA_R            R36, R25, (%3 + 5), R36, CTRL_ALU(3)
    S_FFMA_R            R35, R26, (%3 + 6), R35, CTRL_ALU(1)
    S_FFMA_R            R36, R27, (%3 + 7), R36, CTRL_ALU(4)
    S_FADD_R            R35, R35, R36, CTRL_ALU(4)
%endmacro

%macro D5_DN_RANK_PTRS 1
    ; R6 = w_va + (%1 * N + row) * 352 (%1 = eid*N + row precomputed), R10 = qs ptr
    ; (+ 48 + lane*4), R38 = qh ptr (+ 16 + (lane & 7)*4). Clobbers R24, R25.
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)              ; w_va
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_SHL_I             R24, R0, 2, CTRL_ALU(1)
    S_LOP3_I            R25, R0, 7, LOP3_AND, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R6, %1, 352, R6, CTRL_ALU(1)
    S_IADD3_I           R24, R24, 48, RZ, CTRL_ALU(1)
    S_SHL_I             R25, R25, 2, CTRL_ALU(5)
    S_IADD3_I           R25, R25, 16, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R10, R24, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R38, R25, 1, R6, CTRL_ALU(5)
%endmacro

KERNEL k_moe_down_q5k_shared_4w
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)       ; row
    S_MOV_C0            R8,  0x168, CTRL_ALU(1)             ; x_va
    S_MOV_C0            R9,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R28, 0x178, CTRL_ALU(1)             ; sids_va
    S_MOV_C0            R29, 0x17c, CTRL_ALU(1)
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R0, 5, CTRL_WAIT(3, 1)          ; w (0..3) (bars 0, 1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(4)   ; lane
    S_IMAD_WIDE_U32_I   R28, R3, 8, R28, CTRL_ALU(1)        ; &sids[2w]
    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(1)
    S_LOP3_I            R24, R0, 8, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R5, R0, 3, CTRL_ALU(1)              ; lane >> 3
    S_LOP3_I            R25, R0, 7, LOP3_AND, CTRL_ALU(1)   ; lane & 7
    S_LDG_E_64          R28, R28, 0, CTRL_WR(5, 1)          ; eid[2w], eid[2w + 1] (bar 5)
    S_ISETP_U32_I       CMP_EQ, P6, R3, 0, CTRL_ALU(1)      ; P6 = warp 0 (kept to the end)
    S_ISETP_U32_I       CMP_GE, P3, R3, 2, CTRL_ALU(1)      ; P3 = warps 2, 3 (shared block w - 2)
    S_ISETP_U32_I       CMP_NE, P5, R24, 0, CTRL_ALU(1)
    S_IMAD_I            R26, R3, 4096, RZ, CTRL_ALU(1)      ; x row 2w: w * 2 * 2048
    S_IMAD_I            R27, R0, 4, RZ, CTRL_ALU(4)
    S_IMAD_I            R26, R5, 256, R26, CTRL_ALU(1)      ; + (lane >> 3) * 256
    S_IMAD_I            R3, R3, 256, R27, CTRL_ALU(4)       ; SMEM dot[2w] slot: w*256 + lane*4
    S_IMAD_I            R26, R25, 16, R26, CTRL_ALU(5)      ; + (lane & 7) * 16
    S_IMAD_WIDE_U32_I   R8, R26, 1, R8, CTRL_ALU(1)         ; x_ptr
    S_BRA               .dn4_no_shared, PRED_NP3, CTRL_ALU(5)

    ; Warps 2, 3: shared block h = w - 2 loads (q pair, d: bar 2; sgate: bars 3, 4)
    S_MOV_C0            R44, 0x1a8, CTRL_ALU(1)             ; w_sd_va (planar)
    S_MOV_C0            R45, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R6,  0x1a0, CTRL_ALU(1)             ; sgate_va
    S_MOV_C0            R7,  0x1a4, CTRL_ALU(1)
    S_SHF_R_U32_I       R24, R0, 2, CTRL_ALU(1)             ; lane >> 2
    S_LOP3_I            R25, R3, 256, LOP3_AND, CTRL_ALU(1) ; h * 256 (w & 1 = h)
    S_IMAD_WIDE_U32_I   R44, R1, 544, R44, CTRL_ALU(4)      ; shared row base
    S_IMAD_I            R26, R0, 8, R25, CTRL_ALU(1)        ; h*256 + lane*8
    S_SHF_R_U32_I       R27, R25, 5, CTRL_ALU(4)            ; h * 8
    S_IMAD_I            R25, R25, 4, RZ, CTRL_ALU(1)        ; h * 1024
    S_IADD3_R           R24, R24, R27, RZ, CTRL_ALU(5)      ; h*8 + (lane >> 2)
    S_IMAD_I            R25, R0, 32, R25, CTRL_ALU(1)       ; h*1024 + lane*32
    S_IMAD_I            R24, R24, 2, RZ, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R26, R26, 1, R44, CTRL_ALU(1)       ; q_ptr
    S_IMAD_WIDE_U32_I   R6, R25, 1, R6, CTRL_ALU(1)         ; sgate_ptr
    S_IADD3_I           R24, R24, 512, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R44, R24, 1, R44, CTRL_ALU(5)       ; d_ptr
    S_LDG_E_64          R40, R26, 0, CTRL_WR(2, 1)
    S_LDG_E_U16         R42, R44, 0, CTRL_WR(2, 1)
    S_LDG_E_128         R16, R6, 0,  CTRL_WR_RD_WAIT(3, 0, 0, 1)
    S_LDG_E_128         R20, R6, 16, CTRL_WR_RD_WAIT(4, 0, 0, 1)
    S_MOV_I             R37, 0x80808080, CTRL_ALU(1)

    ; rank 2w pointers, Stage A loads, then the shared block on its data
    S_NOP               CTRL_WAIT(33, 1)                    ; bars 5 (eids), 0 (sgate_ptr read)
    S_IMAD_I            R28, R28, 2048, R1, CTRL_ALU(1)     ; eid_a * N + row
    S_IMAD_I            R5, R29, 2048, R1, CTRL_ALU(4)      ; eid_b * N + row
    D5_DN_RANK_PTRS     R28
    S_LDG_E_128         R12, R6,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R30, R10, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R31, R38, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_NOP               CTRL_WAIT(28, 1)                    ; bars 2, 3, 4: q/d, sgate
    D5_SHD_Q8_HALF      40, 42, 16, R37
    S_STS               R3, 512, R35, CTRL_RD(0, 1)         ; shared dot at 1024 + h*256
    S_STS               R3, 640, R34, CTRL_RD(0, 1)         ; scale at 1152 + h*256
    S_BRA               .dn4_rank_a, PRED_PT, CTRL_ALU(5)

.dn4_no_shared:
    S_NOP               CTRL_WAIT(32, 1)                    ; bar 5: eids
    S_IMAD_I            R28, R28, 2048, R1, CTRL_ALU(1)     ; eid_a * N + row
    S_IMAD_I            R5, R29, 2048, R1, CTRL_ALU(4)      ; eid_b * N + row
    D5_DN_RANK_PTRS     R28
    S_LDG_E_128         R12, R6,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R30, R10, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R31, R38, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1)

.dn4_rank_a:
    ; x[2w, 0], rank 2w Stage B
    S_LDG_E_128         R16, R8, 0,   CTRL_WR(3, 1)
    S_LDG_E_128         R20, R8, 128, CTRL_WR(4, 1)
    S_LDG_E_128         R40, R6,  Q5K_BLOCK_BYTES, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R44, R10, Q5K_BLOCK_BYTES, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R45, R38, Q5K_BLOCK_BYTES, CTRL_WR_RD_WAIT(2, 0, 0, 2)
    D5_Q5K_STAGE        12, 30, 31, 3, 1                    ; bars 0 (STS), 1
    S_LDG_E_128         R16, R8, 1024, CTRL_WR(3, 1)
    S_LDG_E_128         R20, R8, 1152, CTRL_WR(4, 1)
    ; rank 2w + 1 pointers (bar 0: rank 2w's weight loads have read R6/R10/R38)
    S_NOP               CTRL_WAIT(1, 1)
    D5_DN_RANK_PTRS     R5
    S_LDG_E_128         R12, R6,  0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R30, R10, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E             R31, R38, 0, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    D5_Q5K_STAGE        40, 44, 45, 4, 0                    ; R29 = dot[2w]
    S_STS               R3, 0, R29, CTRL_RD(0, 1)
    S_LDG_E_128         R16, R8, 2048, CTRL_WR(3, 1)
    S_LDG_E_128         R20, R8, 2176, CTRL_WR(4, 1)
    S_LDG_E_128         R40, R6,  Q5K_BLOCK_BYTES, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R44, R10, Q5K_BLOCK_BYTES, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R45, R38, Q5K_BLOCK_BYTES, CTRL_WR_RD_WAIT(2, 0, 0, 2)
    D5_Q5K_STAGE        12, 30, 31, 3, 1                    ; bars 0 (STS R29), 1
    S_LDG_E_128         R16, R8, 3072, CTRL_WR(3, 1)
    S_LDG_E_128         R20, R8, 3200, CTRL_WR(4, 1)
    D5_Q5K_STAGE        40, 44, 45, 4, 0                    ; R29 = dot[2w + 1]
    S_STS               R3, 128, R29, CTRL_RD(0, 1)
    S_BRA               .dn4_reduce, PRED_P6, CTRL_ALU(5)
    S_BAR_SYNC          CTRL_WAIT(1, 6)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.dn4_reduce:
    ; Warp 0: sprob[0..7] (bar 3), ssroute + y[row] (bar 4); then all dots (bar 1).
    S_MOV_C0            R10, 0x180, CTRL_WAIT(1, 1)         ; sprob_va (bar 0: R6/R10/R38 read)
    S_MOV_C0            R11, 0x184, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)             ; y_va
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R38, 0x1b0, CTRL_ALU(1)             ; ssroute_va
    S_MOV_C0            R39, 0x1b4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R1, 4, R6, CTRL_ALU(5)
    S_LDG_E_128         R16, R10, 0,  CTRL_WR(3, 1)
    S_LDG_E_128         R20, R10, 16, CTRL_WR(3, 1)
    S_LDG_E             R28, R38, 0,  CTRL_WR(4, 1)         ; ssroute
    S_LDG_E             R5,  R6, 0,   CTRL_WR(4, 1)         ; y[row]
    S_MOV_I             R37, F32_ZERO, CTRL_ALU(1)          ; row_acc = 0.0f
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)          ; shared acc = 0.0f
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS               R12, R3, 0x000, CTRL_WR(1, 1)       ; dot0 .. dot7
    S_LDS               R13, R3, 0x080, CTRL_WR(1, 1)
    S_LDS               R14, R3, 0x100, CTRL_WR(1, 1)
    S_LDS               R15, R3, 0x180, CTRL_WR(1, 1)
    S_LDS               R24, R3, 0x200, CTRL_WR(1, 1)
    S_LDS               R25, R3, 0x280, CTRL_WR(1, 1)
    S_LDS               R26, R3, 0x300, CTRL_WR(1, 1)
    S_LDS               R27, R3, 0x380, CTRL_WR(1, 1)
    S_LDS               R30, R3, 0x400, CTRL_WR(1, 1)       ; shared block 0 dot, d
    S_LDS               R31, R3, 0x480, CTRL_WR(1, 1)
    S_LDS               R32, R3, 0x500, CTRL_WR(1, 1)       ; shared block 1 dot, d
    S_LDS               R33, R3, 0x580, CTRL_WR(1, 1)
    S_FFMA_R            R37, R12, R16, R37, CTRL_WAIT(10, 4)
    S_FFMA_R            R37, R13, R17, R37, CTRL_ALU(4)
    S_FFMA_R            R37, R14, R18, R37, CTRL_ALU(4)
    S_FFMA_R            R37, R15, R19, R37, CTRL_ALU(4)
    S_FFMA_R            R37, R24, R20, R37, CTRL_ALU(4)
    S_FFMA_R            R37, R25, R21, R37, CTRL_ALU(4)
    S_FFMA_R            R37, R26, R22, R37, CTRL_ALU(4)
    S_FFMA_R            R37, R27, R23, R37, CTRL_ALU(1)
    S_FFMA_R            R29, R30, R31, R29, CTRL_ALU(4)
    S_FFMA_R            R29, R32, R33, R29, CTRL_ALU(4)

    ; Warp reductions: routed (R37) and shared (R29), as 2w
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R37, _d, CTRL_WR(1, 1)
        S_SHFL_BFLY     R21, R29, _d, CTRL_WR(2, 4)
        S_FADD_R        R37, R37, R20, CTRL_WAIT(2, 1)
        S_FADD_R        R29, R29, R21, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    ; sigmoid(ssroute) as k_gemv_q8_planar's flags bit 1 (bar 4: ssroute, y)
    S_FMUL_I            R16, R28, F32_NEG_LOG2E, CTRL_WAIT(16, 6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(2, 4)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(2, 4)
    S_FMUL_R            R29, R29, R16, CTRL_WAIT(4, 6)
    S_FADD_R            R37, R37, R5, CTRL_ALU(6)
    S_FADD_R            R29, R29, R37, CTRL_ALU(6)
    S_STG_E             R6, 0, R29, CTRL_ALU(6)
    FINISH

; ============================================================================
; D5 Cut 3: k_router_norm_bf16_rank_pf   (-DNO_D5_ROUTER_FAST)
; k_router_norm_bf16_rank with two LDCs at entry that start the fills of c0 lines
; 0x180 and 0x1c0 (R58, R59 on bar 3, waited with the norm weights). Its BF16 W, sx and
; norm-weight loads already leave before the norm; what serializes ahead of them is
; the S_MOV_C0 chain (LDC + wait each) crossing lines 0x140 -> 0x180, and eps/inv_dim
; (line 0x1c0) between the sum of squares and the RSQ. No math changes: bit-identical.
;   grid = (129, 1, 1), block = 256, regs = 60, shmem = 0x400; c0 as the D4 kernel
; ============================================================================
D4_ROUTER_BF16 k_router_norm_bf16_rank_pf, 1, 1, 1

; ============================================================================
; D5 Cut 4: k_delta128_conv4_smem   (-DNO_D5_DELTA_SMEM)
; k_delta128_conv4_dec without the 4x redundant q/k conv. The 4 warps of a CTA share
; head h (v_idx = cta*4 + warp, 128 v rows per head), so they share q[kh] and k[kh].
; Warp w runs k_conv4_l2_dec branch A's conv and SiLU for one channel pair: which =
; w >> 1 (q, k), pair p = w & 1 (channels 2p, 2p + 1 of each lane's 4), and stores it
; to SMEM. After one BAR.SYNC every warp loads its lane's 4 q and 4 k channels and
; runs D4_CONV4_QK's L2 norm on them (same ops, same order), then k_delta128_dec's
; step exactly as the D4 kernel. Every load leaves at entry (S, v inputs, the pair's
; x/hist/taps), and no S_MOV_C0 follows the S load: on SM120 an S_MOV_C0's NOP waits
; on scoreboard 5, which the D4 kernel's S load also sets, so its eps and head-scalar
; reads (and the k inputs behind them) waited for S. Here eps and the four scalar
; pointers come from D5_C0_PF LDCs on bar 3. Bit-identical out and state.
;   grid = (valuewidth / 4, 1, 1), block = 128, regs = 44, shmem = 0x400
;   c0 as k_delta128_conv4_dec (keywidth 2048, valuewidth 4096 fixed)
;   SMEM: q channels at lane*16 (+ p*8), k at 512 + lane*16 (+ p*8)
; bars: 0 MUFU / rd, 1 pair x + hist, 2 pair taps, 3 c0 LDCs + head scalars, 4 v, 5 S
; q, k after the norm: R32..R35, R20..R23; S R4..R7; alpha, beta, A, dt R24, R26, R28, R30
; ============================================================================
%macro D5_DELTA_SMEM 2
KERNEL %1
    D6_L2_INIT
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R20, 0x160, CTRL_ALU(1)             ; sqkv_va
    S_MOV_C0            R21, 0x164, CTRL_ALU(1)
    S_MOV_C0            R28, 0x168, CTRL_ALU(1)             ; taps_va
    S_MOV_C0            R29, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R22, 0x170, CTRL_ALU(1)             ; hist_va
    S_MOV_C0            R23, 0x174, CTRL_ALU(1)
    S_MOV_C0            R16, 0x198, CTRL_ALU(1)             ; state_va
    S_MOV_C0            R17, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x1a0, CTRL_ALU(1)             ; out_va
    S_MOV_C0            R19, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R3,  0x1a8, CTRL_ALU(4)             ; Hk

    S_SHF_R_U32_I       R2, R0, 5, CTRL_WAIT(3, 1)          ; warp (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(5)   ; lane
    S_IMAD_I            R1, R1, 4, R2, CTRL_ALU(1)          ; v_idx = cta*4 + warp
    S_IADD3_I           R3, R3, -1, RZ, CTRL_ALU(1)
    S_SHL_I             R9, R0, 2, CTRL_ALU(1)              ; lane * 4
    S_SHF_R_U32_I       R25, R2, 1, CTRL_ALU(1)             ; which (0 = q, 1 = k)
    S_LOP3_I            R24, R2, 1, LOP3_AND, CTRL_ALU(1)   ; pair p
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_ALU(1)      ; P5 = lane 0
    S_SHF_R_U32_I       R2, R1, 7, CTRL_ALU(1)              ; h = v_idx >> 7
    S_IMAD_I            R9, R1, 128, R9, CTRL_ALU(4)        ; v_idx*128 + lane*4
    S_LOP3_R            R3, R2, R3, LOP3_AND, CTRL_ALU(1)   ; kh
    S_IMAD_WIDE_U32_I   R16, R9, 4, R16, CTRL_ALU(5)        ; state_ptr
    XLDG_E_128          R4, R16, 0, CTRL_WR(5, 1)           ; S[0..3] (bar 5)
    D8_ACQBULK          CTRL_ALU(1)
    S_IMAD_I            R26, R3, 32, R0, CTRL_ALU(1)        ; g = kh*32 + lane
    S_IMAD_WIDE_U32_I   R18, R1, 4, R18, CTRL_ALU(1)        ; out_ptr
    S_IMAD_WIDE_U32_I   R8,  R1, 4,  R20, CTRL_ALU(1)       ; v x: sqkv + v_idx*4 (+16384)
    S_IMAD_WIDE_U32_I   R36, R1, 16, R28, CTRL_ALU(1)       ; v taps: taps + v_idx*16 (+65536)
    S_IMAD_WIDE_U32_I   R14, R1, 12, R22, CTRL_ALU(1)       ; v hist: hist + v_idx*12 (+49152)
    S_SHL_I             R27, R0, 4, CTRL_ALU(1)             ; lane*16
    S_IMAD_I            R3, R25, 8192, RZ, CTRL_ALU(1)      ; which*8192
    S_IMAD_I            R1, R25, 512, RZ, CTRL_ALU(4)       ; which*512
    S_IMAD_I            R3, R24, 8, R3, CTRL_ALU(1)         ; + p*8
    S_IMAD_I            R1, R24, 8, R1, CTRL_ALU(1)         ; + p*8
    S_LDG_E_128         R36, R36, 65536, CTRL_WR(4, 1)      ; v taps
    XLDG_E              R40, R14, 49152, CTRL_WR(4, 1)      ; v h0
    XLDG_E              R41, R14, 49156, CTRL_WR(4, 1)      ; v h1
    XLDG_E              R42, R14, 49160, CTRL_WR(4, 1)      ; v h2
    XLDG_E              R43, R8, 16384, CTRL_WR(4, 1)       ; v x
    S_IADD3_R           R1, R1, R27, RZ, CTRL_ALU(1)        ; SMEM slot: which*512 + lane*16 + p*8
    S_IMAD_I            R3, R26, 16, R3, CTRL_ALU(1)        ; x: g*16 + which*8192 + p*8
    S_IMAD_I            R27, R25, 24576, RZ, CTRL_ALU(1)
    S_IMAD_I            R25, R25, 32768, RZ, CTRL_ALU(4)
    S_IMAD_I            R27, R24, 24, R27, CTRL_ALU(1)
    S_IMAD_I            R25, R24, 32, R25, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R20, R3, 1, R20, CTRL_ALU(1)        ; x ptr
    S_IMAD_I            R27, R26, 48, R27, CTRL_ALU(1)      ; hist: g*48 + which*24576 + p*24
    S_IMAD_I            R25, R26, 64, R25, CTRL_ALU(4)      ; taps: g*64 + which*32768 + p*32
    S_IMAD_WIDE_U32_I   R22, R27, 1, R22, CTRL_ALU(1)       ; hist ptr
    S_IMAD_WIDE_U32_I   R28, R25, 1, R28, CTRL_ALU(4)       ; taps ptr
    ; Pair inputs: x_2p, x_2p+1 / h(2p).0..2, h(2p+1).0..2 (bar 1) / t(2p).0..3, t(2p+1).0..3 (bar 2)
    XLDG_E_64           R20, R20, 0, CTRL_WR(1, 1)
    XLDG_E_64           R24, R22, 8,  CTRL_WR_RD_WAIT(1, 0, 0, 1)
    XLDG_E_64           R26, R22, 16, CTRL_WR_RD_WAIT(1, 0, 0, 1)
    S_LDG_E_128         R32, R28, 16, CTRL_WR_RD_WAIT(2, 0, 0, 2)
    XLDG_E_64           R22, R22, 0,  CTRL_WR_WAIT(1, 1, 1)
    S_LDG_E_128         R28, R28, 0,  CTRL_WR(2, 1)

    ; v (branch B): conv, history (lane 0), SiLU -> R3
    S_FMUL_R            R3, R36, R40, CTRL_WAIT(16, 4)
    S_FFMA_R            R3, R37, R41, R3, CTRL_ALU(4)
    S_FFMA_R            R3, R38, R42, R3, CTRL_ALU(4)
    S_FFMA_R            R3, R39, R43, R3, CTRL_ALU(6)
    XSTG_E              R14, 49152, R41, CTRL_RD(4, 1), PRED_P5
    XSTG_E              R14, 49156, R42, CTRL_RD(4, 1), PRED_P5
    XSTG_E              R14, 49160, R43, CTRL_RD(4, 1), PRED_P5
    S_FMUL_I            R36, R3, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R36, R36, CTRL_WR(0, 2)
    S_FADD_I            R36, R36, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R36, R36, CTRL_WR(0, 2)
    S_FMUL_R            R3, R3, R36, CTRL_WAIT(1, 6)        ; v

    ; This warp's channel pair: 4-tap conv (D4_CONV4_QK's order), SiLU -> R8, R9
    S_FMUL_R            R22, R28, R22, CTRL_WAIT(6, 1)      ; t.0*h.0
    S_FMUL_R            R25, R32, R25, CTRL_ALU(4)
    S_FFMA_R            R22, R29, R23, R22, CTRL_ALU(1)
    S_FFMA_R            R25, R33, R26, R25, CTRL_ALU(4)
    S_FFMA_R            R22, R30, R24, R22, CTRL_ALU(1)
    S_FFMA_R            R25, R34, R27, R25, CTRL_ALU(4)
    S_FFMA_R            R22, R31, R20, R22, CTRL_ALU(1)     ; + t.3*x
    S_FFMA_R            R25, R35, R21, R25, CTRL_ALU(4)
    S_FMUL_I            R28, R22, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMUL_I            R29, R25, F32_NEG_LOG2E, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R28, R28, CTRL_WR(1, 1)
    S_MUFU              MUFU_EX2, R29, R29, CTRL_WR(2, 2)
    S_FADD_I            R28, R28, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R29, R29, F32_ONE, CTRL_WAIT(4, 4)
    S_MUFU              MUFU_RCP, R28, R28, CTRL_WR(1, 1)
    S_MUFU              MUFU_RCP, R29, R29, CTRL_WR(2, 2)
    S_FMUL_R            R8, R22, R28, CTRL_WAIT(2, 1)
    S_FMUL_R            R9, R25, R29, CTRL_WAIT(4, 4)
    S_STS_64            R1, 0, R8, CTRL_RD(0, 1)

    ; eps and the head scalars (alpha, beta, A, dt_bias), c0 by LDC on bar 3
    D5_C0_PF            R24, 0x178, 3                       ; sa_va
    D5_C0_PF            R25, 0x17c, 3
    D5_C0_PF            R26, 0x180, 3                       ; sb_va
    D5_C0_PF            R27, 0x184, 3
    D5_C0_PF            R28, 0x188, 3                       ; acoef_va
    D5_C0_PF            R29, 0x18c, 3
    D5_C0_PF            R30, 0x190, 3                       ; dt_va
    D5_C0_PF            R31, 0x194, 3
    D5_C0_PF            R12, 0x1ac, 3                       ; eps
    S_IMAD_WIDE_U32_I   R24, R2, 4, R24, CTRL_WAIT(8, 1)
    S_IMAD_WIDE_U32_I   R26, R2, 4, R26, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R2, 4, R28, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R30, R2, 4, R30, CTRL_ALU(5)
    S_LDG_E             R24, R24, 0, CTRL_WR(3, 1)          ; alpha
    S_LDG_E             R26, R26, 0, CTRL_WR(3, 1)          ; beta
    S_LDG_E             R28, R28, 0, CTRL_WR(3, 1)          ; A
    S_LDG_E             R30, R30, 0, CTRL_WR(3, 1)          ; dt_bias
    S_SHL_I             R36, R0, 4, CTRL_ALU(1)             ; lane*16
    S_BAR_SYNC          CTRL_WAIT(1, 6)                     ; STS read R1/R8/R9
    S_LDS_128           R32, R36, 0,   CTRL_WR(1, 1)        ; q[4 lane .. 4 lane + 3]
    S_LDS_128           R20, R36, 512, CTRL_WR(2, 1)        ; k

    ; Exact 128-channel warp L2 norms (D4_CONV4_QK's): q -> R32..R35, k -> R20..R23
    S_FMUL_R            R36, R32, R32, CTRL_WAIT(6, 1)
    S_FMUL_R            R37, R33, R33, CTRL_ALU(1)
    S_FMUL_R            R38, R20, R20, CTRL_ALU(1)
    S_FMUL_R            R39, R21, R21, CTRL_ALU(1)
    S_FFMA_R            R36, R34, R34, R36, CTRL_ALU(1)
    S_FFMA_R            R37, R35, R35, R37, CTRL_ALU(1)
    S_FFMA_R            R38, R22, R22, R38, CTRL_ALU(1)
    S_FFMA_R            R39, R23, R23, R39, CTRL_ALU(4)
    S_FADD_R            R36, R36, R37, CTRL_ALU(1)
    S_FADD_R            R38, R38, R39, CTRL_ALU(6)
    %assign _cd 16
    %rep 5
        S_SHFL_BFLY     R37, R36, _cd, CTRL_WR(0, 1)
        S_SHFL_BFLY     R39, R38, _cd, CTRL_WR(1, 2)
        S_FADD_R        R36, R36, R37, CTRL_WAIT(1, 1)
        S_FADD_R        R38, R38, R39, CTRL_WAIT(2, 6)
        %assign _cd (_cd >> 1)
    %endrep
    S_FADD_R            R36, R36, R12, CTRL_WAIT(8, 1)      ; + eps (bar 3)
    S_FADD_R            R38, R38, R12, CTRL_ALU(5)
    S_MUFU              MUFU_RSQ, R36, R36, CTRL_WR(0, 1)
    S_MUFU              MUFU_RSQ, R38, R38, CTRL_WR(1, 2)
    S_FMUL_R            R32, R32, R36, CTRL_WAIT(1, 1)
    S_FMUL_R            R33, R33, R36, CTRL_ALU(1)
    S_FMUL_R            R34, R34, R36, CTRL_ALU(1)
    S_FMUL_R            R35, R35, R36, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R38, CTRL_WAIT(2, 1)
    S_FMUL_R            R21, R21, R38, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R38, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R38, CTRL_ALU(5)

    ; k_delta128_dec's step. Exact softplus(alpha + dt_bias) -> g = exp(A * softplus)
    S_FADD_R            R36, R24, R30, CTRL_WAIT(24, 4)     ; bars 3 (scalars), 4 (v history STG reads)
    S_FMUL_I            R37, R26, F32_NEG_LOG2E, CTRL_ALU(1)
    S_FMAX_ABS_R        R39, RZ, R36, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R37, R37, CTRL_WR(1, 1)
    S_FMUL_I            R39, R39, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R39, R39, CTRL_WR(2, 4)
    S_FADD_I            R37, R37, F32_ONE, CTRL_WAIT(2, 1)
    S_FADD_I            R40, R39, F32_ONE, CTRL_WAIT(4, 4)
    S_MUFU              MUFU_RCP, R37, R37, CTRL_WR(1, 1)
    S_FADD_I            R41, R40, 0xbf800000, CTRL_ALU(4)
    S_MUFU              MUFU_RCP, R42, R40, CTRL_WR(2, 1)
    S_FSUB_R            R41, R39, R41, CTRL_ALU(4)
    S_MUFU              MUFU_LG2, R39, R40, CTRL_WR(0, 1)
    S_FMUL_R            R41, R41, R42, CTRL_WAIT(4, 4)
    S_FMAX_R            R36, R36, RZ, CTRL_ALU(1)
    S_FFMA_I            R39, R39, F32_LN2, R41, CTRL_WAIT(1, 6)
    S_FADD_R            R36, R36, R39, CTRL_ALU(4)
    S_FMUL_R            R36, R36, R28, CTRL_ALU(4)
    S_FMUL_I            R36, R36, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R36, R36, CTRL_WR(2, 1)

    ; dot_sk = sum(S[0..3] * k[0..3]) (bar 5 = S)
    S_FMUL_R            R39, R20, R4, CTRL_WAIT(32, 1)
    S_FMUL_R            R40, R21, R5, CTRL_ALU(4)
    S_FFMA_R            R39, R22, R6, R39, CTRL_ALU(1)
    S_FFMA_R            R40, R23, R7, R40, CTRL_ALU(4)
    S_FADD_R            R39, R39, R40, CTRL_ALU(4)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R40, R39, _d, CTRL_WR(0, 4)
        S_FADD_R        R39, R39, R40, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep

    ; delta = beta_sig * (v - g * dot_sk) (bars 1, 2: beta_sig, g)
    S_FMUL_R            R39, R39, R36, CTRL_WAIT(6, 4)
    S_FSUB_R            R39, R3, R39, CTRL_ALU(4)
    S_FMUL_R            R39, R39, R37, CTRL_ALU(4)

    S_FMUL_R            R4, R4, R36, CTRL_ALU(1)
    S_FMUL_R            R5, R5, R36, CTRL_ALU(1)
    S_FMUL_R            R6, R6, R36, CTRL_ALU(1)
    S_FMUL_R            R7, R7, R36, CTRL_ALU(4)
    S_FFMA_R            R4, R20, R39, R4, CTRL_ALU(1)
    S_FFMA_R            R5, R21, R39, R5, CTRL_ALU(1)
    S_FFMA_R            R6, R22, R39, R6, CTRL_ALU(1)
    S_FFMA_R            R7, R23, R39, R7, CTRL_ALU(4)

    S_FMUL_R            R40, R32, R4, CTRL_ALU(1)
    S_FMUL_R            R41, R33, R5, CTRL_ALU(4)
    S_FFMA_R            R40, R34, R6, R40, CTRL_ALU(1)
    S_FFMA_R            R41, R35, R7, R41, CTRL_ALU(4)
    S_FADD_R            R40, R40, R41, CTRL_ALU(4)
%if %2
    XSTG_E_128          R16, 0, R4, CTRL_RD(4, 1)           ; state write leaves early (rd bar 4)
%else
    XSTG_E_128          R16, 0, R4, CTRL_ALU(1)             ; state write leaves early
%endif
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R41, R40, _d, CTRL_WR(0, 4)
        S_FADD_R        R40, R40, R41, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep

%if %2
    D8_DELTA_HEADNORM_TAIL %1
%else
    S_FMUL_I            R40, R40, F32_INV_SQRT128, CTRL_ALU(6)
    XSTG_E              R18, 0, R40, CTRL_ALU(6), PRED_P5
    FINISH
%endif
%endmacro
D5_DELTA_SMEM k_delta128_conv4_smem, 0

; ============================================================================
; D5 Cut 5: k_matvec_q6_k_q8_1_argmax46   (-DNO_D5_LMHEAD_46R)
; k_matvec_q6_k_q8_1_argmax at 46 registers (+2 = 48): 10 CTAs, 40 warps per SM, so
; G = 1700 (10 x 170 SMs) instead of 1360 (8 per SM at 56). The D4 kernel kept twelve
; row-invariant words in R44..R55 (w_va, the three Q6_K lane offsets, n_blks, the xq
; and xds bases, best). Here only lane (R0) and best (R44, R45) stay outside the
; row loop's R3..R43: each row re-reads w_va, xq_va, xds_va and K with LDCs on bar 5
; (constant-cache hits after the first row) and recomputes the lane offsets, about a
; hundred cycles per row next to its DRAM round trips. The per-row code
; (EMIT_Q6K_DP4A_LOOP, its butterfly), the row order and every merge are the D4
; kernel's, so the token is the same. The last CTA merges up to 14 pairs per thread
; (G <= 1792; R18..R45).
;   grid = (G, 1, 1) with G <= 1792, block = 128, regs = 46, shmem = 0x400
;   c0 as k_matvec_q6_k_q8_1_argmax
; ============================================================================
KERNEL k_matvec_q6_k_q8_1_argmax46
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 4)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 4)
    S_MOV_C0            R2,  0x178, CTRL_ALU(1)             ; M
    S_MOV_C0            R3,  0x17c, CTRL_ALU(1)             ; K
    S_MOV_C0            R4,  0x180, CTRL_ALU(1)             ; row_stride
    S_MOV_C0            R5,  0x1a8, CTRL_ALU(1)             ; G
    S_MOV_I             R28, 1, CTRL_ALU(1)
    S_MOV_I             R44, F32_NEG_INF, CTRL_ALU(1)       ; best_val
    S_MOV_I             R45, 0x7fffffff, CTRL_ALU(4)        ; best_id

    S_SHF_R_U32_I       R6, R0, 5, CTRL_WAIT(3, 2)          ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(4)   ; lane (kept)
    S_SHL_I             R5, R5, 2, CTRL_ALU(1)              ; row step = 4G
    S_IMAD_I            R1, R1, 4, R6, CTRL_ALU(1)          ; first row = cta*4 + warp
    S_SHF_R_U32_I       R17, R0, 3, CTRL_ALU(5)
    S_LOP3_I            R17, R17, 1, LOP3_AND, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P4, R17, 0, CTRL_ALU(2)     ; P4 = (g != 0)

    S_ISETP_U32_R       CMP_LT, P3, R1, R2, CTRL_YLD(13)
    S_BRA               .q6am5_rows_done, PRED_NP3, CTRL_ALU(5)
.q6am5_row:
    ; previous row's loads (rd bar 0, bars 1..4) are done before the pointers move;
    ; w_va, xq_va, xds_va and K come back from c0 (LDCs on bar 5), the lane offsets
    ; from the lane, so nothing row-invariant stays in R46..R53.
    S_NOP               CTRL_WAIT(31, 1)
    D5_C0_PF            R6,  0x168, 5                       ; w_va
    D5_C0_PF            R7,  0x16c, 5
    D5_C0_PF            R8,  0x170, 5                       ; xq_va
    D5_C0_PF            R9,  0x174, 5
    D5_C0_PF            R22, 0x188, 5                       ; xds_va
    D5_C0_PF            R23, 0x18c, 5
    D5_C0_PF            R3,  0x17c, 5                       ; K
    ; h = lane>>4 (R38), g = (lane>>3)&1 (R39), q*4 (R40), sub16 = (lane&7)>>2 (R41)
    S_SHF_R_U32_I       R38, R0, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R39, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R40, R0, 7, LOP3_AND, CTRL_ALU(4)
    S_LOP3_I            R39, R39, 1, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R41, R40, 2, CTRL_ALU(1)
    S_SHL_I             R40, R40, 2, CTRL_ALU(4)
    ; ql = h*64 + g*32 + q*4 (R42), qh = 128 + h*32 + q*4 (R43),
    ; sc = 192 + h*8 + g*2 + sub16 (R41), xq = h*128 + g*32 + q*4 (R40), xds = (h*4 + g)*8
    S_IMAD_I            R42, R38, 64, R40, CTRL_ALU(1)
    S_IMAD_I            R43, R38, 32, R40, CTRL_ALU(1)
    S_IMAD_I            R41, R38, 8, R41, CTRL_ALU(1)
    S_IMAD_I            R40, R38, 128, R40, CTRL_ALU(1)
    S_IMAD_I            R38, R38, 4, R39, CTRL_ALU(1)
    S_IMAD_I            R42, R39, 32, R42, CTRL_ALU(1)
    S_IADD3_I           R43, R43, 128, RZ, CTRL_ALU(1)
    S_IMAD_I            R41, R39, 2, R41, CTRL_ALU(1)
    S_IMAD_I            R40, R39, 32, R40, CTRL_ALU(4)
    S_IADD3_I           R41, R41, 192, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R6, R1, R4, R6, CTRL_WAIT(32, 6)    ; blk_ptr (bar 5: c0)
    S_IMAD_WIDE_U32_I   R10, R42, 1, R6, CTRL_ALU(1)        ; ql_ptr
    S_IMAD_WIDE_U32_I   R12, R43, 1, R6, CTRL_ALU(1)        ; qh_ptr
    S_IMAD_WIDE_U32_I   R14, R41, 1, R6, CTRL_ALU(1)        ; sc_ptr
    S_IMAD_WIDE_U32_I   R8,  R40, 1, R8, CTRL_ALU(1)        ; xq_ptr
    S_IMAD_WIDE_U32_I   R22, R38, 8, R22, CTRL_ALU(1)       ; xds_ptr
    S_SHF_R_U32_I       R3, R3, 8, CTRL_ALU(1)              ; n_blks
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    EMIT_Q6K_DP4A_LOOP  R3, 1, q6am5
    S_NOP               CTRL_WAIT(2, 1)                     ; bar 1: the predicated-off last LD_A

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(2, 6)
        %assign _d (_d >> 1)
    %endrep

    S_FSETP_R           CMP_GT, P2, R29, R44, CTRL_YLD(13)
    S_MOV_R             R44, R29, CTRL_ALU(1), PRED_P2
    S_MOV_R             R45, R1, CTRL_ALU(1), PRED_P2
    S_IADD3_R           R1, R1, R5, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P3, R1, R2, CTRL_YLD(13)
    S_BRA               .q6am5_row, PRED_P3, CTRL_ALU(5)
.q6am5_rows_done:
    ; CTA winner (k_argmax_fast_p2's 4-warp merge)
    S_S2R               R16, SR_TID_X, CTRL_WR(0, 1)
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_YLD(13)     ; lane 0
    S_SHF_R_U32_I       R17, R16, 5, CTRL_WAIT(1, 6)
    S_SHL_I             R17, R17, 3, CTRL_ALU(6)            ; warp * 8
    S_STS_64            R17, 0, R44, CTRL_RD(RB120(2), 4), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)
    S_ISETP_U32_I       CMP_EQ, P6, R16, 0, CTRL_YLD(13)    ; P6 = thread 0 (kept)
    S_LDS_64            R10, RZ, 0,  CTRL_WR(0, 1)
    S_LDS_64            R12, RZ, 8,  CTRL_WR(1, 1)
    S_LDS_64            R14, RZ, 16, CTRL_WR(2, 1)
    S_LDS_64            R18, RZ, 24, CTRL_WR(3, 4)
    S_NOP               CTRL_WAIT(15, 1)
    ARGMAX_TIE_UPDATE   R10, R11, R12, R13
    ARGMAX_TIE_UPDATE   R10, R11, R14, R15
    ARGMAX_TIE_UPDATE   R10, R11, R18, R19
    S_S2R               R1, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R6, 0x190, CTRL_ALU(1)              ; scratch_va
    S_MOV_C0            R7, 0x194, CTRL_ALU(1)
    S_MOV_C0            R8, 0x1a0, CTRL_ALU(1)              ; ctr_va
    S_MOV_C0            R9, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R2, 0x1a8, CTRL_ALU(4)              ; G
    S_IMAD_WIDE_U32_I   R20, R1, 8, R6, CTRL_WAIT(1, 1)
    S_IADD3_I           R3, R2, -1, RZ, CTRL_ALU(5)         ; counter limit
    S_STG_E_64          R20, 0, R10, CTRL_RD(4, 1), PRED_P6
    ; Release: the pair is GPU-visible before this CTA's counter increment.
    S_MEMBAR_ALL_GPU    CTRL_WAIT(16, 6)
    S_ERRBAR
    S_CGAERRBAR         CTRL_ALU(1)
    S_MOV_I             R23, 0, CTRL_ALU(5)
    S_ATOMG_E_INC_STRONG_GPU R23, R8, R3, CTRL_WR(0, 2), PRED_P6
    S_STS               RZ, 0x40, R23, CTRL_RD_WAIT(3, 1, 2), PRED_P6
    S_BAR_SYNC          CTRL_WAIT(8, 6)
    S_LDS               R23, RZ, 0x40, CTRL_WR(0, 2)
    S_ISETP_U32_R       CMP_NE, P1, R23, R3, CTRL_WAIT_YLD(1, 13)
    S_EXIT              PRED_P1, CTRL_ALU(5)

    ; Last CTA: thread t merges pairs t, t + 128, ... (< G, at most 14), L2-direct.
    S_IMAD_WIDE_U32_I   R6, R16, 8, R6, CTRL_ALU(1)
    S_MOV_I             R10, F32_NEG_INF, CTRL_ALU(1)
    S_MOV_I             R11, 0x7fffffff, CTRL_ALU(1)
    %assign _i 0
    %rep 14
        S_MOV_I         (18 + 2*_i), F32_NEG_INF, CTRL_ALU(1)
        S_MOV_I         (19 + 2*_i), 0x7fffffff, CTRL_ALU(1)
        %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 14
        S_IADD3_I       R12, R16, (128*_i), RZ, CTRL_ALU(6)
        S_ISETP_U32_R   CMP_LT, P0, R12, R2, CTRL_YLD(13)
        S_LDG_E_64_STRONG_GPU (18 + 2*_i), R6, (1024*_i), CTRL_WR(1, 1), PRED_P0
        %assign _i _i + 1
    %endrep
    S_NOP               CTRL_WAIT(2, 1)
    %assign _i 0
    %rep 14
        ARGMAX_TIE_UPDATE R10, R11, (18 + 2*_i), (19 + 2*_i)
        %assign _i _i + 1
    %endrep
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R12, R10, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY     R13, R11, _d, CTRL_WR(1, 4)
        S_NOP           CTRL_WAIT(3, 1)
        ARGMAX_TIE_UPDATE R10, R11, R12, R13
        %assign _d (_d >> 1)
    %endrep
    S_STS_64            R17, 0x80, R10, CTRL_RD(RB120(2), 4), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(WB120(4), 6)
    S_EXIT              PRED_NP6, CTRL_ALU(4)
    S_LDS_64            R10, RZ, 0x80, CTRL_WR(0, 1)
    S_LDS_64            R12, RZ, 0x88, CTRL_WR(1, 1)
    S_LDS_64            R14, RZ, 0x90, CTRL_WR(2, 1)
    S_LDS_64            R18, RZ, 0x98, CTRL_WR(3, 4)
    S_MOV_C0            R6, 0x198, CTRL_ALU(1)              ; out_id_va
    S_MOV_C0            R7, 0x19c, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(15, 1)
    ARGMAX_TIE_UPDATE   R10, R11, R12, R13
    ARGMAX_TIE_UPDATE   R10, R11, R14, R15
    ARGMAX_TIE_UPDATE   R10, R11, R18, R19
    S_STG_E             R6, 0, R11, CTRL_ALU(6)
    FINISH

; ============================================================================
; D5 Cut 6a: k_gemv_q8_dp4a_k4096_l1w2   (-DNO_D5_K4096_4W)
; k_gemv_q8_dp4a_k4096_l1 with two warps per row: 2 rows per 128-thread CTA (1024
; CTAs, 24 warps per SM instead of 12). Warp pair (0, 1) owns row 2*cta, (2, 3) row
; 2*cta + 1. The even warp runs trips 0 and 1, the odd warp trips 2 and 3, each with
; both trips' W (and both scales) loaded at entry; X is a per-lane plain LDG as in the
; D4 kernel. The odd warp hands its per-lane I2F(dot) and scale for trips 2 and 3 to
; the even warp through SMEM (one BAR.SYNC), which issues D3_Q8_TRIP's FFMAs for them
; in trip order after its own two: the same four FFMAs on the same values, then
; D4_Q8_EPILOGUE (y prefetched at entry): bit-identical y. M must be even. Unlike D3's
; k_gemv_q8_dp4a_k4096_2w (+8 us on the 9fe510f bisect), X is not staged in SMEM.
;   grid = (M / 2, 1, 1), block = 128, regs = 46, shmem = 0x400
;   c0[0x160..0x1dc] as k_gemv_q8_dp4a (K fixed at 4096, flags bits 0/1 only)
;   SMEM: slot * 512 + lane * 16: odd warp's (dot2, sc2, dot3, sc3)
; ============================================================================
%macro D5_Q8_TRIP_OUT 7
    ; D3_Q8_TRIP without its FFMA: %6 = f32(dot) (on bar 5), %7 = f32(dw) * xsc.
    S_IDP4A_S8          R13, (%1 + 0), (%2 + 0), RZ,  CTRL_WAIT(%5, 1)
    S_IDP4A_S8          R14, (%1 + 4), (%2 + 4), RZ,  CTRL_ALU(4)
    S_IDP4A_S8          R13, (%1 + 1), (%2 + 1), R13, CTRL_ALU(1)
    S_IDP4A_S8          R14, (%1 + 5), (%2 + 5), R14, CTRL_ALU(4)
    S_IDP4A_S8          R13, (%1 + 2), (%2 + 2), R13, CTRL_ALU(1)
    S_IDP4A_S8          R14, (%1 + 6), (%2 + 6), R14, CTRL_ALU(4)
    S_IDP4A_S8          R13, (%1 + 3), (%2 + 3), R13, CTRL_ALU(1)
    S_IDP4A_S8          R14, (%1 + 7), (%2 + 7), R14, CTRL_ALU(4)
    S_F16_TO_F32_H0     R15, %3, CTRL_ALU(1)
    S_IADD3_R           R13, R13, R14, RZ, CTRL_ALU(6)
    S_I2F_S32           %6, R13, CTRL_WR(5, 1)
    S_FMUL_R            %7, R15, %4, CTRL_ALU(4)
%endmacro

; D5_K4096_W2 name, l2: k_gemv_q8_dp4a_k4096_l1w2's body. l2 = 0 emits D5's loads byte for
; byte; l2 = 1 (D7 Cut 3a) uses D6's 256-bit W load and L2 policies. Trip 1's X:
%macro D7_K4_X1_PLAIN 0
    S_LDG_E_128         R32, R30, 1024, CTRL_WR(3, 1)
    S_LDG_E_128         R36, R30, 1040, CTRL_WR(3, 1)
%endmacro
%macro D7_K4_X1_EL 0
    XLDG_E_128          R32, R30, 1024, CTRL_WR(3, 1)
    XLDG_E_128          R36, R30, 1040, CTRL_WR(3, 1)
%endmacro
%macro D5_K4096_W2 2
KERNEL %1
    D6_L2_INIT
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x180, CTRL_ALU(1)          ; row_stride
    S_MOV_C0            R40, 0x160, CTRL_ALU(1)         ; w_va
    S_MOV_C0            R41, 0x164, CTRL_ALU(1)
    S_MOV_C0            R44, 0x170, CTRL_ALU(1)         ; y_va
    S_MOV_C0            R45, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x184, CTRL_ALU(1)         ; flags
    S_MOV_C0            R30, 0x1d0, CTRL_ALU(1)         ; xq_va
    S_MOV_C0            R31, 0x1d4, CTRL_ALU(1)
    S_MOV_C0            R2, 0x1d8, CTRL_ALU(1)          ; xsc_va
    S_MOV_C0            R3, 0x1dc, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)

    S_SHF_R_U32_I       R15, R0, 5, CTRL_WAIT(3, 1)     ; warp (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(4) ; lane
    S_SHF_R_U32_I       R13, R15, 1, CTRL_ALU(1)        ; slot (row within CTA)
    S_LOP3_I            R14, R15, 1, LOP3_AND, CTRL_ALU(4) ; half
    S_IMAD_I            R1, R1, 2, R13, CTRL_ALU(1)     ; row = ctaid_x*2 + slot
    S_IMAD_I            R15, R0, 32, RZ, CTRL_ALU(1)    ; lane*32
    S_IMAD_I            R5, R0, 2, RZ, CTRL_ALU(1)      ; lane*2
    S_IMAD_I            R6, R0, 8, RZ, CTRL_ALU(1)      ; lane*8
    S_ISETP_U32_I       CMP_NE, P6, R14, 0, CTRL_ALU(1) ; P6 = odd warp (trips 2, 3)
    S_IMAD_I            R15, R14, 2048, R15, CTRL_ALU(1) ; half*2048 + lane*32
    S_IMAD_I            R5, R14, 128, R5, CTRL_ALU(1)   ; half*128 + lane*2
    S_IMAD_I            R6, R14, 512, R6, CTRL_ALU(1)   ; half*512 + lane*8
    S_IMAD_WIDE_U32_I   R44, R1, 4, R44, CTRL_ALU(1)    ; &y[row]
    S_IMAD_WIDE_U32_R   R40, R1, R4, R40, CTRL_ALU(2)   ; row base
    S_IADD3_I           R5, R5, 4096, RZ, CTRL_ALU(1)   ; K + half*128 + lane*2
    S_IMAD_WIDE_U32_I   R30, R15, 1, R30, CTRL_ALU(1)   ; &xq[half*2048 + lane*32]
    S_IMAD_WIDE_U32_I   R2, R6, 1, R2, CTRL_ALU(1)      ; &xsc[half*64 + lane]
    S_IMAD_I            R13, R13, 512, RZ, CTRL_ALU(4)  ; slot*512
    S_IMAD_WIDE_U32_I   R42, R5, 1, R40, CTRL_ALU(1)    ; dw_ptr
    S_IMAD_WIDE_U32_I   R40, R15, 1, R40, CTRL_ALU(5)   ; w_ptr
%if %2
    D6_Q8_W32           R16, R20, R40, 0,    CTRL_WR(0, 1)
    WLDG_E_U16          R24, R42, 0,    CTRL_WR(0, 1)
    WLDG_E_U16          R25, R42, 64,   CTRL_WR(0, 1)
    D6_Q8_W32           R4,  R8,  R40, 1024, CTRL_WR(1, 1)
    D8_ACQBULK          CTRL_ALU(1)
    XLDG_E              R28, R44, 0, CTRL_WR(4, 1), PRED_NP6 ; y[row] after ACQBULK
    XLDG_E_128          R32, R30, 0,    CTRL_WR(2, 1)
    XLDG_E_128          R36, R30, 16,   CTRL_WR(2, 1)
    XLDG_E              R26, R2, 0,     CTRL_WR(2, 1)
    XLDG_E              R27, R2, 256,   CTRL_WR(2, 1)
%else
    S_LDG_E             R28, R44, 0, CTRL_WR(4, 1), PRED_NP6 ; y[row] for the residual add
    S_LDG_E_128         R16, R40, 0,    CTRL_WR(0, 1)
    S_LDG_E_128         R20, R40, 16,   CTRL_WR(0, 1)
    S_LDG_E_U16         R24, R42, 0,    CTRL_WR(0, 1)
    S_LDG_E_U16         R25, R42, 64,   CTRL_WR(0, 1)
    S_LDG_E_128         R4,  R40, 1024, CTRL_WR(1, 1)
    S_LDG_E_128         R8,  R40, 1040, CTRL_WR(1, 1)
    S_LDG_E_128         R32, R30, 0,    CTRL_WR(2, 1)
    S_LDG_E_128         R36, R30, 16,   CTRL_WR(2, 1)
    S_LDG_E             R26, R2, 0,     CTRL_WR(2, 1)
    S_LDG_E             R27, R2, 256,   CTRL_WR(2, 1)
%endif
    S_IMAD_I            R1, R0, 16, R13, CTRL_ALU(1)    ; SMEM: slot*512 + lane*16
    S_BRA               .k4w_odd, PRED_P6, CTRL_ALU(5)

    D3_Q8_TRIP          R16, R32, R24, R26, 5           ; trip 0: bars 0 + 2
%if %2
    D7_K4_X1_EL
%else
    D7_K4_X1_PLAIN
%endif
    D3_Q8_TRIP          R4, R32, R25, R27, 10           ; trip 1: bars 1 + 3
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS_128           R16, R1, 0, CTRL_WR(0, 2)
    S_FFMA_R            R29, R16, R17, R29, CTRL_WAIT(1, 4) ; trip 2
    S_FFMA_R            R29, R18, R19, R29, CTRL_ALU(4)     ; trip 3
    S_MOV_R             R8, R44, CTRL_ALU(1)            ; y_ptr for the epilogue
    S_MOV_R             R9, R45, CTRL_ALU(1)
    D4_Q8_EPILOGUE      k4w, 1

.k4w_odd:
    D5_Q8_TRIP_OUT      R16, R32, R24, R26, 5, R16, R17 ; trip 2
%if %2
    D7_K4_X1_EL
%else
    D7_K4_X1_PLAIN
%endif
    S_NOP               CTRL_WAIT(32, 1)                ; bar 5: I2F into R16 before reusing R13
    D5_Q8_TRIP_OUT      R4, R32, R25, R27, 10, R18, R19 ; trip 3
    S_STS_128           R1, 0, R16, CTRL_RD_WAIT(0, 32, 1)
    S_BAR_SYNC          CTRL_WAIT(1, 6)
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endmacro
D5_K4096_W2 k_gemv_q8_dp4a_k4096_l1w2, 0

; ============================================================================
; D7 Cut 3a: k_gemv_q8_dp4a_k4096_2w_l2   (-DNO_D7_K4096_OCC)
; k_gemv_q8_dp4a_k4096_l1w2 (two warps per row, 128-thread CTAs: 24 warps per SM on
; the 2048-row K = 4096 GEMVs, against k_gemv_q8_dp4a_k4096_l1's 12) with D6's load
; forms: each lane's 32 planar W bytes in one LDG.E.EF.EFL2.LTC256B.256 (desc[URZ]),
; W scales L2::evict_first, X, its scales and y L2::evict_last. Same values in the same
; registers as l1w2, same math (bit-identical y). 46 registers.
;   grid = (M / 2, 1, 1), block = 128, regs = 46, shmem = 0x400 (M even)
; ============================================================================
%ifndef NO_D7_K4096_OCC
D5_K4096_W2 k_gemv_q8_dp4a_k4096_2w_l2, 1
%endif

; ============================================================================
; D7 Cut 3b: k_norm_quant256_l2el   (-DNO_D7_NORM_L2EL)
; k_norm_quant256's dim == 2048 path (the decode input norm of layers 1..39) with sx
; read and sx_norm, imma_q and imma_sc written L2::evict_last, so the residual stream and
; the norm's Q8_1 copy stay pinned in L2 for the GEMVs that read them next. The norm
; weights keep the plain load. Same lanes, same tree, same RMS_QUANT4 math as
; k_norm_quant256 (bit-identical outputs).
;   grid = (1, 1, 1), block = 256, regs = 46, shmem = 0x400
;   c0 as k_norm_quant256 (dim == 2048 only)
; ============================================================================
%ifndef NO_D7_NORM_L2EL
%macro D7_RMS_QUANT4_EL 2
    ; RMS_QUANT4 with its two stores L2::evict_last.
    S_FMAX_ABS_R R24, RZ, %1, CTRL_ALU(1)
    S_FMAX_ABS_R R25, RZ, (%1+1), CTRL_ALU(1)
    S_FADD_R R26, %1, (%1+1), CTRL_ALU(1)
    S_FADD_R R27, (%1+2), (%1+3), CTRL_ALU(4)
    S_FMAX_ABS_R R24, R24, (%1+2), CTRL_ALU(1)
    S_FMAX_ABS_R R25, R25, (%1+3), CTRL_ALU(4)
    S_FADD_R R26, R26, R27, CTRL_ALU(1)
    S_FMAX_R R24, R24, R25, CTRL_ALU(6)
    %assign _d 4
    %rep 3
        S_SHFL_BFLY R30, R24, _d, CTRL_WR(0, 1)
        S_SHFL_BFLY R31, R26, _d, CTRL_WR(1, 4)
        S_FMAX_R R24, R24, R30, CTRL_WAIT(1, 1)
        S_FADD_R R26, R26, R31, CTRL_WAIT(2, 6)
        %assign _d (_d>>1)
    %endrep
    S_MUFU MUFU_RCP, R25, R24, CTRL_WR(2, 1)
    S_FMUL_I R28, R24, F32_INV_127, CTRL_ALU(1)
    S_FMUL_I R29, R26, 0x3e000000, CTRL_ALU(1)
    S_FSETP_R CMP_GT, P0, R24, RZ, CTRL_YLD(13)
    S_FMUL_I R25, R25, F32_127, CTRL_WAIT(4, 6)
    S_FSEL_R R25, R25, RZ, P0, CTRL_ALU(6)
    S_MOV_I R30, 0x4b400000, CTRL_ALU(6)
    %assign _j 0
    %rep 4
        S_FFMA_R (32+_j), (%1+_j), R25, R30, CTRL_ALU(2+4*(_j==3))
        %assign _j _j+1
    %endrep
    S_PRMT_I R32, R32, 0x0040, R33, CTRL_ALU(4)
    S_PRMT_I R34, R34, 0x0040, R35, CTRL_ALU(6)
    S_PRMT_I R32, R32, 0x5410, R34, CTRL_ALU(6)
    XSTG_E R40, %2, R32, CTRL_RD(5, 1)
    XSTG_E_64 R42, ((%2)/4), R28, CTRL_RD(5, 1), PRED_P1
    S_NOP CTRL_WAIT(32, 1)
%endmacro

KERNEL k_norm_quant256_l2el
    D8_ACQBULK          CTRL_ALU(1)
    D8_PREEXIT          CTRL_ALU(1)
    D6_L2_INIT
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)          ; x_va
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)          ; w_va
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)          ; y_va
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)         ; eps
    S_MOV_C0            R12, 0x180, CTRL_ALU(1)         ; inv_dim
    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_WAIT(1, 1) ; lane
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)          ; warp (0..7)
    S_SHL_I             R15, R0, 2, CTRL_ALU(5)         ; elem = tid * 4
    S_IMAD_WIDE_U32_I   R32, R15, 4, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R15, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R15, 4, R8, CTRL_ALU(6)
    XLDG_E_128          R16, R32, 0,    CTRL_WR(1, 1)   ; x0..3
    XLDG_E_128          R20, R32, 4096, CTRL_WR(2, 1)   ; x4..7
    S_LDG_E_128         R24, R34, 0,    CTRL_WR_RD_WAIT(3, 5, 0, 1)   ; w0..3
    S_LDG_E_128         R28, R34, 4096, CTRL_WR_RD_WAIT(4, 5, 0, 2)   ; w4..7

    S_FMUL_R            R13, R16, R16, CTRL_WAIT(2, 1)
    S_FMUL_R            R14, R17, R17, CTRL_ALU(4)
    S_FFMA_R            R13, R18, R18, R13, CTRL_ALU(1)
    S_FFMA_R            R14, R19, R19, R14, CTRL_ALU(4)
    S_FFMA_R            R13, R20, R20, R13, CTRL_WAIT(4, 1)
    S_FFMA_R            R14, R21, R21, R14, CTRL_ALU(4)
    S_FFMA_R            R13, R22, R22, R13, CTRL_ALU(1)
    S_FFMA_R            R14, R23, R23, R14, CTRL_ALU(4)
    S_FADD_R            R13, R13, R14, CTRL_ALU(6)

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R14, R13, _d, CTRL_WR(0, 4)
        S_FADD_R        R13, R13, R14, CTRL_WAIT(1, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_EQ, P0, R2, 0, CTRL_YLD(13)
    S_SHL_I             R14, R3, 2, CTRL_ALU(6)
    S_STS               R14, 0, R13, CTRL_RD(5, 4), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(32, 6)                ; STS and the w loads read R13/R14/R34

    S_LDS_128           R32, RZ, 0, CTRL_WR(0, 4)
    S_FADD_R            R13, R32, R33, CTRL_WAIT(1, 1)
    S_FADD_R            R14, R34, R35, CTRL_ALU(4)
    S_LDS_128           R32, RZ, 16, CTRL_WR(0, 1)
    S_FADD_R            R13, R13, R14, CTRL_ALU(4)
    S_FADD_R            R14, R32, R33, CTRL_WAIT(1, 1)
    S_FADD_R            R15, R34, R35, CTRL_ALU(4)
    S_FADD_R            R14, R14, R15, CTRL_ALU(4)
    S_FADD_R            R13, R13, R14, CTRL_ALU(4)
    S_FFMA_R            R13, R13, R12, R11, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R13, R13, CTRL_WR(0, 4)

    S_FMUL_R            R16, R16, R13, CTRL_WAIT(25, 1)  ; bars 0 (rsq), 3 + 4 (w)
    S_FMUL_R            R17, R17, R13, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R13, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R13, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R13, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R13, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R13, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R13, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R24, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R25, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R26, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R27, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R28, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R29, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R30, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R31, CTRL_ALU(4)
    XSTG_E_128          R36, 0,    R16, CTRL_ALU(1)
    XSTG_E_128          R36, 4096, R20, CTRL_ALU(6)
    S_MOV_C0            R40, 0x188, CTRL_ALU(1)         ; imma_q
    S_MOV_C0            R41, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R42, 0x190, CTRL_ALU(1)         ; imma_sc
    S_MOV_C0            R43, 0x194, CTRL_ALU(1)
    S_SHF_R_U32_I       R44, R0, 3, CTRL_ALU(1)
    S_LOP3_I            R45, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R40, R0, 4, R40, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R44, 8, R42, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R45, 0, CTRL_YLD(13)
    D7_RMS_QUANT4_EL    16, 0
    D7_RMS_QUANT4_EL    20, 1024
    FINISH
%endif

; ============================================================================
; D7 Cut 1: k_moe_gu_shared_dp4a_bal_rank   (-DNO_D7_ROUTER_IN_MOE_GU)
; The router runs rank-free (k_router_norm_bf16 / k_router_bf16_gemv2048: no counter,
; no MEMBAR.ALL.GPU + ERRBAR + CGAERRBAR, no ATOMG.INC, no last-CTA rank) and every
; routed CTA of the MoE gate/up QMD ranks the 256 logits itself: D4_RANK_TAIL's two
; stages (same keys, same strict order: logit descending, id ascending, -0 == +0) on the
; CTA's 128 threads, stage 1 in two passes (ids tid and tid + 128, blocks warp and
; warp + 4). The 8 winners' ids and raw logits land in SMEM (0x500 ids, 0x520 logits),
; each warp takes eid = ids[ctaid_y - 2] from there, and CTA (0, 2) warp 0 normalizes
; the logits with the bal kernel's softmax code and stores sids[0..7] and sprob[0..7]
; for MoE down. The shared CTAs (ctaid_y 0, 1) skip the rank. Same sids, sprob, sup and
; sgate bits as router-with-rank + k_moe_gu_shared_dp4a_bal.
;   grid = (ffwidth / 4, 10, 1), block = 128, regs = 60, shmem = 0x800
;   c0 as k_moe_gu_shared_dp4a_bal, plus c0[0x1d0] u64 sroute_va
;   SMEM: D4_RANK_TAIL's 0x100 (2^64 - u)[64], 0x300 id[64], 0x400 logit[64]; 0x500
;         ids[8], 0x520 logits[8]
; ============================================================================
%macro D7_RANK_PASS 2
    ; D4_RANK_TAIL stage 1 for ids 128 * %1 + tid: the thread's rank among its 32-id
    ; block; the block's top 8 go to SMEM slot R3 * 8 + rank (R3 = block). Logit in R16
    ; (wait mask %2), id in R14, lane in R2; R19, R21, R25..R31 preset.
    S_LOP3_I            R40, R2, 1, LOP3_AND, CTRL_ALU(1) ; b0 = lane bit 0
    S_SHF_R_U32_I       R41, R2, 1, CTRL_ALU(1)
    S_SHF_R_U32_I       R42, R2, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R43, R2, 3, CTRL_ALU(1)
    S_SHF_R_U32_I       R44, R2, 4, CTRL_ALU(2)           ; b4 (lane < 32)
    S_LOP3_I            R41, R41, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R42, R42, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R43, R43, 1, LOP3_AND, CTRL_ALU(1)
    S_MOV_I             R45, 0, CTRL_ALU(1)               ; -rank
    S_FADD_R            R17, R16, RZ, CTRL_WAIT(%2, 6)    ; -0 -> +0
    S_SHF_R_U32_I       R18, R17, 31, CTRL_ALU(6)
    S_IMAD_I            R18, R18, 0x7fffffff, R19, CTRL_ALU(6) ; 0x80000000 / 0xffffffff
    S_LOP3_R            R17, R17, R18, LOP3_XOR, CTRL_ALU(6)   ; u
    S_ISUB_R            R20, RZ, R17, CTRL_ALU(1)         ; (R20, R21) = 2^64 - u
    S_ISUB_R            R40, R17, R40, CTRL_ALU(1)        ; a_h = u - b_h
    S_ISUB_R            R41, R17, R41, CTRL_ALU(1)
    S_ISUB_R            R42, R17, R42, CTRL_ALU(1)
    S_ISUB_R            R43, R17, R43, CTRL_ALU(1)
    S_ISUB_R            R44, R17, R44, CTRL_ALU(5)
    %assign _k 1
    %rep 8
        %assign _n 0
        %rep 4
            %if _k + _n < 32
                S_SHFL_BFLY (24 + 2*_n), R20, (_k + _n), CTRL_WR(1 + _n, 1)
            %endif
            %assign _n _n + 1
        %endrep
        %assign _n 0
        %rep 4
            %if _k + _n < 32
                %assign _m (_k + _n)
                %assign _h 0
                %rep 4
                    %if (_m >> (_h + 1)) > 0
                        %assign _h _h + 1
                    %endif
                %endrep
                S_IMAD_WIDE_U32_I (32 + 2*_n), (40 + _h), 1, (24 + 2*_n), CTRL_WAIT(1 << (1 + _n), 1 + 3*(_n == 3 || _k + _n == 31))
            %endif
            %assign _n _n + 1
        %endrep
        %if _k + 3 < 32
            S_IADD3_R   R45, R45, R33, R35, CTRL_ALU(5)
            S_IADD3_R   R45, R45, R37, R39, CTRL_ALU(5)
        %else
            S_IADD3_R   R45, R45, R33, R35, CTRL_ALU(5)
            S_IADD3_R   R45, R45, R37, RZ, CTRL_ALU(5)
        %endif
        %assign _k _k + 4
    %endrep
    S_ISUB_R            R45, RZ, R45, CTRL_ALU(6)         ; in-block rank
    S_ISETP_U32_I       CMP_LT, P0, R45, 8, CTRL_YLD(13)
    S_IMAD_I            R46, R3, 8, R45, CTRL_ALU(6)      ; slot
    S_SHL_I             R47, R46, 3, CTRL_ALU(1)
    S_SHL_I             R46, R46, 2, CTRL_ALU(5)
    S_STS_64            R47, 0x100, R20, CTRL_RD(5, 1), PRED_P0
    S_STS               R46, 0x300, R14, CTRL_RD(5, 1), PRED_P0
    S_STS               R46, 0x400, R16, CTRL_RD(5, 1), PRED_P0
%endmacro

%macro D7_RANK_STAGE2 1
    ; D4_RANK_TAIL stage 2 (candidates c = tid < 64; the other threads go to %1, the
    ; BAR.SYNC that publishes the result). The 8 winners' ids and raw logits go to SMEM
    ; 0x500 + 4 * rank and 0x520 + 4 * rank instead of sids / sprob.
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_ISETP_U32_I       CMP_GE, P0, R0, 64, CTRL_YLD(13)
    S_BRA               %1, PRED_P0, CTRL_ALU(5)
    S_SHL_I             R46, R0, 3, CTRL_ALU(1)
    S_SHL_I             R47, R0, 2, CTRL_ALU(5)
    S_LDS_64            R20, R46, 0x100, CTRL_WR(0, 1)    ; 2^64 - u_c
    S_LDS               R22, R47, 0x300, CTRL_WR(1, 1)    ; id_c
    S_LDS               R23, R47, 0x400, CTRL_WR(1, 1)    ; logit_c
    S_SHF_R_U32_I       R2, R0, 3, CTRL_ALU(1)            ; w_c
    S_LOP3_I            R3, R0, 7, LOP3_AND, CTRL_ALU(5)  ; in-block rank (slot)
    S_ISUB_R            R44, RZ, R2, CTRL_ALU(1)          ; -w_c
    S_ISUB_R            R45, RZ, R3, CTRL_ALU(1)          ; -rank so far
    S_ISUB_R            R17, RZ, R20, CTRL_WAIT(1, 6)     ; u_c
    %assign _w 0
    %rep 8
        S_LDS_128       R24, RZ, (0x100 + 64*_w),      CTRL_WR(2, 1)
        S_LDS_128       R28, RZ, (0x100 + 64*_w + 16), CTRL_WR(3, 1)
        S_LDS_128       R32, RZ, (0x100 + 64*_w + 32), CTRL_WR(4, 1)
        S_LDS_128       R36, RZ, (0x100 + 64*_w + 48), CTRL_WR(5, 1)
        ; a = u_c - (w < w_c), or 0xffffffff (nothing beats it) on the own block
        S_IADD3_I       R4, R44, _w, RZ, CTRL_ALU(1)
        S_LOP3_I        R5, R2, _w, LOP3_XOR, CTRL_ALU(4)
        S_SHF_R_U32_I   R4, R4, 31, CTRL_ALU(1)
        S_IADD3_I       R5, R5, -1, RZ, CTRL_ALU(4)
        S_ISUB_R        R6, R17, R4, CTRL_ALU(1)
        S_SHF_R_U32_I   R5, R5, 31, CTRL_ALU(5)
        S_ISUB_R        R5, RZ, R5, CTRL_ALU(5)
        S_LOP3_R        R6, R6, R5, LOP3_OR, CTRL_ALU(5)
        S_IMAD_WIDE_U32_I R8,  R6, 1, R24, CTRL_WAIT(4, 1)
        S_IMAD_WIDE_U32_I R10, R6, 1, R26, CTRL_ALU(1)
        S_IMAD_WIDE_U32_I R12, R6, 1, R28, CTRL_WAIT(8, 1)
        S_IMAD_WIDE_U32_I R14, R6, 1, R30, CTRL_ALU(4)
        S_IADD3_R       R45, R45, R9, R11, CTRL_ALU(1)
        S_IMAD_WIDE_U32_I R8,  R6, 1, R32, CTRL_WAIT(16, 1)
        S_IMAD_WIDE_U32_I R10, R6, 1, R34, CTRL_ALU(4)
        S_IADD3_R       R45, R45, R13, R15, CTRL_ALU(1)
        S_IMAD_WIDE_U32_I R12, R6, 1, R36, CTRL_WAIT(32, 1)
        S_IMAD_WIDE_U32_I R14, R6, 1, R38, CTRL_ALU(4)
        S_IADD3_R       R45, R45, R9, R11, CTRL_ALU(5)
        S_IADD3_R       R45, R45, R13, R15, CTRL_ALU(5)
        %assign _w _w + 1
    %endrep
    S_ISUB_R            R45, RZ, R45, CTRL_ALU(6)         ; global rank
    S_ISETP_U32_I       CMP_LT, P0, R45, 8, CTRL_YLD(13)
    S_SHL_I             R45, R45, 2, CTRL_ALU(5)
    S_STS               R45, 0x500, R22, CTRL_RD_WAIT(5, 2, 1), PRED_P0 ; bar 1: id_c, logit_c
    S_STS               R45, 0x520, R23, CTRL_RD(5, 1), PRED_P0
%1:
    S_BAR_SYNC          CTRL_WAIT(32, 6)
%endmacro

%macro D7_GU_SOFTMAX_OUT 0
    ; CTA (0, 2) warp 0: the bal kernel's softmax on the SMEM logits; sids and sprob out.
    S_ISETP_U32_I       CMP_NE, P0, R48, 0, CTRL_YLD(13)
    S_BRA               .routed_proj, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_GE, P0, R0, 32, CTRL_YLD(13)
    S_BRA               .routed_proj, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R8,  0x1a0, CTRL_ALU(1)           ; sprob_va
    S_MOV_C0            R9,  0x1a4, CTRL_ALU(1)
    S_MOV_C0            R10, 0x198, CTRL_ALU(1)           ; sids_va
    S_MOV_C0            R11, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1a8, CTRL_ALU(6)           ; expert_scale
    S_LOP3_I            R2, R0, 7, LOP3_AND, CTRL_ALU(5)
    S_SHL_I             R3, R2, 2, CTRL_ALU(5)
    S_LDS               R13, R3, 0x520, CTRL_WR(0, 1)     ; raw logit[lane & 7]
    S_LDS               R16, R3, 0x500, CTRL_WR(3, 1)     ; id[lane & 7]
    S_IMAD_WIDE_U32_I   R8, R2, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R2, 4, R10, CTRL_ALU(2)
    S_SHFL_IDX          R14, R13, 0, CTRL_WR_WAIT(1, 1, 2)
    S_FSUB_R            R13, R13, R14, CTRL_WAIT(2, 6)
    S_FMUL_I            R13, R13, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R13, R13, CTRL_WR(2, 2)
    S_MOV_R             R15, R13, CTRL_WAIT(4, 6)
    %assign _sd 4
    %rep 3
        S_SHFL_BFLY     R14, R15, _sd, CTRL_WR(0, 2)
        S_FADD_R        R15, R15, R14, CTRL_WAIT(1, 6)
        %assign _sd (_sd >> 1)
    %endrep
    S_MUFU              MUFU_RCP, R15, R15, CTRL_WR(2, 2)
    S_FMUL_R            R15, R15, R12, CTRL_WAIT(4, 6)
    S_FMUL_R            R13, R13, R15, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R0, 8, CTRL_YLD(13)
    XSTG_E              R8, 0, R13, CTRL_RD(5, 1), PRED_P0
    XSTG_E              R10, 0, R16, CTRL_RD_WAIT(5, 8, 1), PRED_P0
    S_BRA               .routed_proj, PRED_PT, CTRL_WAIT(32, 5)
%endmacro

%macro D7_GU_RANK_HEAD 0
    ; Routed path. R0 = tid (bar 0), R1 = ctaid_x (bar 1), R2 = ctaid_y (waited).
    S_IADD3_I           R2, R2, -2, RZ, CTRL_ALU(5)
    S_LOP3_R            R48, R1, R2, LOP3_OR, CTRL_WAIT(3, 6) ; 0 on CTA (0, 2) only
    S_MOV_C0            R4, 0x1d0, CTRL_ALU(1)            ; sroute_va
    S_MOV_C0            R5, 0x1d4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R0, 4, R4, CTRL_ALU(6)
    XLDG_E              R16, R4, 0,   CTRL_WR(0, 1)       ; logit[tid]
    XLDG_E              R15, R4, 512, CTRL_WR(1, 1)       ; logit[tid + 128]
    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_ALU(1) ; lane
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)            ; block = warp (pass 0)
    S_MOV_R             R14, R0, CTRL_ALU(1)              ; id (pass 0)
    S_MOV_I             R19, 0x80000000, CTRL_ALU(1)
    S_MOV_I             R21, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R25, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R27, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R29, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R31, 0xffffffff, CTRL_ALU(1)
    D7_RANK_PASS        0, 1
    S_MOV_R             R16, R15, CTRL_WAIT(34, 1)        ; bar 1: logit[tid + 128]; bar 5: STS reads
    S_IADD3_I           R14, R0, 128, RZ, CTRL_ALU(1)     ; id (pass 1)
    S_IADD3_I           R3, R3, 4, RZ, CTRL_ALU(1)        ; block = warp + 4
    D7_RANK_PASS        1, 0
    D7_RANK_STAGE2      .gubr_ranked

    D7_GU_SOFTMAX_OUT
%endmacro

%ifndef NO_D7_ROUTER_IN_MOE_GU
D5_GU_BAL k_moe_gu_shared_dp4a_bal_rank, 1
%endif

; ============================================================================
; D7 Cut 2a: k_moe_gu_q8out / k_moe_gu_q8out_rank   (-DNO_D7_MOE_Q5K_DP4A)
; k_moe_gu_shared_dp4a_bal (or _bal_rank) at 32 warps per CTA, so each routed CTA owns
; 32 consecutive rows of one expert = one Q8_1 block of sup: grid = (M / 32, 10), 160
; CTAs, one per SM, one wave. Routed CTAs (ctaid_y 2..9): warp w runs l1p2's routed row
; 32x + w (same loads, math, butterflies and SwiGLU), parks it in SMEM, and after one
; BAR.SYNC warp 0 quantizes the 32 values as RMS_QUANT4 does (d = amax / 127, q =
; rint(v * 127 / amax)) to sup_q8[rank][32x + l] and stores (d, sum(v) / 4) to
; sup_ds[rank][x]: the input of k_moe_down_q5k_q8_shared_2w. No FP32 sup. Shared CTAs
; (ctaid_y 0, 1): 16 warp pairs, row y * M/2 + 16x + s, the bal kernel's shared path
; (bit-identical sgate). _rank: D7 Cut 1's in-CTA rank on warps 0..7 (one 32-id block
; each, one pass), stage 2 and the softmax as k_moe_gu_shared_dp4a_bal_rank.
;   grid = (M / 32, 10, 1), block = 1024, regs = 60, shmem = 0x2000 (M % 32 == 0)
;   c0 as k_moe_gu_shared_dp4a_bal(_rank) (c0[0x160] sup unused), plus c0[0x1d0] sroute_va
;   (_rank), c0[0x1d8] u64 sup_q8_va (int8 [8][M]), c0[0x1e0] u64 sup_ds_va (f32 [8][M/32][2])
;   SMEM: shared rows slot * 512 + lane * 16 (16 slots); routed: rank 0x100..0x53f, the 32
;         SwiGLU values at 0x600
; ============================================================================
%macro D7_GU_Q8_ROUTED 1
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R46, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R3,  0x178, CTRL_ALU(1)             ; M
    S_MOV_C0            R9,  0x180, CTRL_ALU(1)             ; row_stride
    S_MOV_C0            R6,  0x168, CTRL_ALU(1)             ; w_gate_va
    S_MOV_C0            R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0            R14, 0x188, CTRL_ALU(1)             ; w_up_va
    S_MOV_C0            R15, 0x18c, CTRL_ALU(1)
    S_MOV_C0            R48, 0x198, CTRL_ALU(1)             ; sids_va
    S_MOV_C0            R49, 0x19c, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(1)          ; acc_g
    S_MOV_I             R44, F32_ZERO, CTRL_ALU(1)          ; acc_u
    S_MOV_I             R4, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R5, F32_MAGIC_B1, CTRL_ALU(4)

    S_IADD3_I           R46, R46, -2, RZ, CTRL_WAIT(4, 6)   ; rank = ctaid_y - 2
%if %1
    S_SHL_I             R48, R46, 2, CTRL_ALU(5)
    S_LDS               R47, R48, 0x500, CTRL_WR(5, 1)      ; eid = the CTA's own rank (bar 5)
%else
    S_IMAD_WIDE_U32_I   R48, R46, 4, R48, CTRL_ALU(6)       ; &sids[rank]
    S_LDG_E_STRONG_GPU  R47, R48, 0, CTRL_WR(5, 1)          ; eid (bar 5)
%endif

    S_SHF_R_U32_I       R11, R0, 5, CTRL_WAIT(1, 1)         ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(6)   ; lane
    S_IMAD_I            R1, R1, 32, R11, CTRL_WAIT(2, 6)    ; row = 32 * ctaid_x + warp (M % 32 == 0)
    S_ISETP_U32_I       CMP_GE, P4, R0, 16, CTRL_ALU(1)
    S_LOP3_I            R11, R0, 8, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P5, R11, 0, CTRL_ALU(1)

    ; Expert rows: Q4_GATE_UP_ROWS's pointer math (bar 5 = eid)
    S_IMAD_R            R47, R47, R3, R1, CTRL_WAIT(32, 6)  ; eid * M + row
    S_IMAD_R            R1, R46, R3, R1, CTRL_ALU(1)        ; out = rank * M + row
    S_IMAD_I            R3, R0, 4, RZ, CTRL_ALU(4)          ; (M is dead from here)
    S_IMAD_WIDE_U32_R   R6,  R47, R9, R6,  CTRL_ALU(1)      ; gate_blk
    S_IMAD_WIDE_U32_R   R14, R47, R9, R14, CTRL_ALU(1)      ; up_blk
    S_IADD3_I           R3, R3, 16, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R10, R3, 1, R6,  CTRL_ALU(1)        ; gate_qs
    S_IMAD_WIDE_U32_I   R2, R3, 1, R14, CTRL_ALU(1)         ; up_qs

    ; X lane pointers (Q4_GATE_UP_ROWS's): xq + c*64 + sub*4, xds + c*16
    S_MOV_C0            R8,  0x170, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R9,  0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x190, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R13, 0x194, CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R0, 3, CTRL_ALU(1)             ; c
    S_LOP3_I            R16, R0, 7, LOP3_AND, CTRL_ALU(5)   ; sub
    S_SHL_I             R16, R16, 2, CTRL_ALU(5)
    S_IMAD_I            R16, R17, 64, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R12, R17, 16, R12, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R8, R16, 1, R8, CTRL_ALU(5)

    D4_GU_LOAD          0, 0
    D4_GU_LOAD          1, 1
%assign _k 0
%rep 8
    %assign _s (_k % 2)
%if _s == 0
    D3_Q4K_COMPUTE      R16, R32, 1, R29, R30, R24, 4, 4    ; gate[k]: bars 0, 2
    D3_Q4K_COMPUTE      R20, R33, 2, R44, R30, R24, 0, 0    ; up[k]: bar 1
%else
    D3_Q4K_COMPUTE      R48, R34, 8, R29, R46, R56, 32, 32  ; gate[k]: bars 3, 5
    D3_Q4K_COMPUTE      R52, R35, 16, R44, R46, R56, 0, 0   ; up[k]: bar 4
%endif
%if _k + 2 < 8
    D4_GU_LOAD          (_k + 2), _s
%endif
    %assign _k _k + 1
%endrep

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R29, _d, CTRL_WR(1, 2)
        S_SHFL_BFLY     R21, R44, _d, CTRL_WR(2, 4)
        S_FADD_R        R29, R29, R20, CTRL_WAIT(6, 1)
        S_FADD_R        R44, R44, R21, CTRL_ALU(6)
        %assign _d (_d >> 1)
    %endrep

    ; SwiGLU on every lane (the butterflies left the sums in all of them), lane 0 parks
    ; it in SMEM; after the BAR.SYNC warp 0 quantizes the CTA's 32 rows to one Q8_1 block.
    S_MOV_I             R24, F32_NEG_80, CTRL_ALU(1)
    S_MOV_I             R25, F32_POS_80, CTRL_ALU(1)
    S_FMUL_I            R26, R29, F32_NEG_LOG2E, CTRL_ALU(6)
    S_FMAX_R            R26, R26, R24, CTRL_ALU(6)
    S_FMIN_R            R26, R26, R25, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R26, R26, CTRL_WR(0, 4)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_ALU(1)
    S_LOP3_I            R5, R1, 31, LOP3_AND, CTRL_ALU(1)   ; warp (out = rank * M + 32x + warp)
    S_FADD_I            R26, R26, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R26, R26, CTRL_WR(0, 4)
    S_SHL_I             R5, R5, 2, CTRL_ALU(2)
    S_FMUL_R            R29, R29, R26, CTRL_WAIT(1, 6)
    S_FMUL_R            R29, R29, R44, CTRL_ALU(6)
    S_STS               R5, 0x600, R29, CTRL_RD(0, 1), PRED_P0
    S_BAR_SYNC          CTRL_WAIT(1, 6)
    S_ISETP_U32_I       CMP_NE, P0, R5, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    ; Warp 0: lane l holds row 32x + l. RMS_QUANT4's Q8_1 math over the 32 lanes:
    ; d = amax / 127, q = rint(v * 127 / amax) (0 when amax == 0), and sum(v) / 4.
    S_SHL_I             R6, R0, 2, CTRL_ALU(1)
    S_MOV_C0            R8,  0x1d8, CTRL_ALU(1)             ; sup_q8_va
    S_MOV_C0            R9,  0x1dc, CTRL_ALU(1)
    S_MOV_C0            R10, 0x1e0, CTRL_ALU(1)             ; sup_ds_va
    S_MOV_C0            R11, 0x1e4, CTRL_ALU(1)
    S_LDS               R4, R6, 0x600, CTRL_WR(1, 1)
    S_LOP3_I            R12, R1, 0xffffffe0, LOP3_AND, CTRL_ALU(1) ; rank * M + 32x
    S_SHF_R_U32_I       R13, R1, 5, CTRL_ALU(4)             ; block = rank * M/32 + x
    S_IMAD_WIDE_U32_I   R8, R12, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R13, 8, R10, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R8, R0, 1, R8, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_ALU(1)
    S_FMAX_ABS_R        R6, RZ, R4, CTRL_WAIT(2, 1)
    S_MOV_R             R15, R4, CTRL_ALU(5)                ; sum(x)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R7, R6, _d, CTRL_WR(1, 1)
        S_SHFL_BFLY     R14, R15, _d, CTRL_WR(2, 2)
        S_FMAX_R        R6, R6, R7, CTRL_WAIT(2, 1)
        S_FADD_R        R15, R15, R14, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep
    S_MUFU              MUFU_RCP, R7, R6, CTRL_WR(2, 1)
    S_FMUL_I            R12, R6, F32_INV_127, CTRL_ALU(1)   ; d
    S_FMUL_I            R13, R15, 0x3e800000, CTRL_ALU(1)  ; sum(x) / 4 (each of a block's 4 lanes adds it)
    S_FSETP_R           CMP_GT, P0, R6, RZ, CTRL_YLD(13)
    S_FMUL_I            R7, R7, F32_127, CTRL_WAIT(4, 6)
    S_FSEL_R            R7, R7, RZ, P0, CTRL_ALU(6)
    S_MOV_I             R14, 0x4b400000, CTRL_ALU(5)
    S_FFMA_R            R14, R4, R7, R14, CTRL_ALU(6)       ; q in the low byte
    S_STG_E_U8          R8, 0, R14, CTRL_ALU(1)
    XSTG_E_64           R10, 0, R12, CTRL_ALU(1), PRED_P1
    FINISH
%endmacro

%macro D7_GU_Q8 2
KERNEL %1
    D6_L2_INIT
    D8_ACQBULK          CTRL_ALU(1)
    S_S2R               R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 2)
    S_ISETP_U32_I       CMP_LT, P0, R2, 2, CTRL_WAIT_YLD(4, 13)
    S_BRA               .gub_shared, PRED_P0, CTRL_ALU(5)
%if %2
    ; Rank on warps 0..7 (ids = tid); warps 8..31 wait at stage 2's BAR.SYNC.
    S_IADD3_I           R2, R2, -2, RZ, CTRL_ALU(5)
    S_LOP3_R            R48, R1, R2, LOP3_OR, CTRL_WAIT(3, 6) ; 0 on CTA (0, 2) only
    S_ISETP_U32_I       CMP_GE, P1, R0, 256, CTRL_YLD(13)
    S_BRA               .guq_stage2, PRED_P1, CTRL_ALU(5)
    S_MOV_C0            R4, 0x1d0, CTRL_ALU(1)            ; sroute_va
    S_MOV_C0            R5, 0x1d4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R0, 4, R4, CTRL_ALU(6)
    XLDG_E              R16, R4, 0, CTRL_WR(0, 1)         ; logit[tid]
    S_LOP3_I            R2, R0, 31, LOP3_AND, CTRL_ALU(1) ; lane
    S_SHF_R_U32_I       R3, R0, 5, CTRL_ALU(1)            ; block = warp
    S_MOV_R             R14, R0, CTRL_ALU(1)              ; id
    S_MOV_I             R19, 0x80000000, CTRL_ALU(1)
    S_MOV_I             R21, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R25, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R27, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R29, 0xffffffff, CTRL_ALU(1)
    S_MOV_I             R31, 0xffffffff, CTRL_ALU(1)
    D7_RANK_PASS        0, 1
.guq_stage2:
    D7_RANK_STAGE2      .guq_ranked
    D7_GU_SOFTMAX_OUT
%else
    ; Routed path: CTA (0, 2) warp 0 normalizes sprob[0..7] (D2_GU_SHARED_HEAD's code)
    S_IADD3_I           R2, R2, -2, RZ, CTRL_ALU(6)
    S_LOP3_R            R1, R1, R2, LOP3_OR, CTRL_WAIT(3, 6)
    S_ISETP_U32_I       CMP_NE, P0, R1, 0, CTRL_YLD(13)
    S_BRA               .routed_proj, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_GE, P0, R0, 32, CTRL_YLD(13)
    S_BRA               .routed_proj, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R8,  0x1a0, CTRL_ALU(1)
    S_MOV_C0            R9,  0x1a4, CTRL_ALU(1)
    S_MOV_C0            R12, 0x1a8, CTRL_ALU(6)
    S_LOP3_I            R2, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R2, 4, R8, CTRL_ALU(6)
    XLDG_E              R13, R8, 0, CTRL_WR(0, 2)
    S_SHFL_IDX          R14, R13, 0, CTRL_WR_WAIT(1, 1, 2)
    S_FSUB_R            R13, R13, R14, CTRL_WAIT(2, 6)
    S_FMUL_I            R13, R13, F32_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R13, R13, CTRL_WR(2, 2)
    S_MOV_R             R15, R13, CTRL_WAIT(4, 6)
    %assign _sd 4
    %rep 3
        S_SHFL_BFLY     R14, R15, _sd, CTRL_WR(0, 2)
        S_FADD_R        R15, R15, R14, CTRL_WAIT(1, 6)
        %assign _sd (_sd >> 1)
    %endrep
    S_MUFU              MUFU_RCP, R15, R15, CTRL_WR(2, 2)
    S_FMUL_R            R15, R15, R12, CTRL_WAIT(4, 6)
    S_FMUL_R            R13, R13, R15, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R0, 8, CTRL_YLD(13)
    XSTG_E              R8, 0, R13, CTRL_RD(5, 1), PRED_P0
    S_BRA               .routed_proj, PRED_PT, CTRL_WAIT(32, 5)

%endif

.gub_shared:
    D5_GU_SHARED_ROWS 16

.routed_proj:
    D7_GU_Q8_ROUTED %2
%endmacro

%ifndef NO_D7_MOE_Q5K_DP4A
%define F32_NEG_MAGIC_23_22 0xcb400000      ; -(2^23 + 2^22): 0x4b400000 + i as f32, minus it, is i
D7_GU_Q8 k_moe_gu_q8out, 0
%ifndef NO_D7_ROUTER_IN_MOE_GU
D7_GU_Q8 k_moe_gu_q8out_rank, 1
%endif

; ============================================================================
; D7 Cut 2b: k_moe_down_q5k_q8_shared_2w   (-DNO_D7_MOE_Q5K_DP4A)
; k_moe_down_q5k_shared_2w on the Q8_1 copy of sup that k_moe_gu_q8out writes: the
; routed Q5_K rows run as Q5_K x Q8_1 DP4A (llama.cpp's vec_dot_q5_K_q8_1 math: per
; 32-value sub-block, d * sc * d8 * sum(q5 * q8) - dmin * m * sum(x)) instead of FP32
; dequant FMAs. Lane l = 16s + 4g + t covers 16 values of a 512-value expert row:
; superblock s, qs chunk g (sub-blocks 2g, 2g + 1), positions 8t..8t + 7 of each; one
; pass per expert (2w ran two stages of 8 values). Per lane per expert: the 16-byte
; header, 8 qs bytes, 8 qh bytes, 8 + 8 int8 x and the two blocks' (d, sum(x) / 4).
; The 5-bit weights unpack to bytes (qs nibble | qh bit << 4), two IDP4A chains per
; sub-block start from 0x4b400000 so FADD -12582912 gives the exact float dot, and the
; min term uses the block's float sum (each of the 4 lanes of a block adds a quarter).
; Rows, warps, the SMEM handoff, the shared Q8_0 down (FP32 sgate), sigmoid and the
; residual adds are 2w's: even warp ranks 0..3 + shared block 0, odd warp ranks 4..7 +
; shared block 1. Each warp's 4 experts are unrolled: expert k + 1's weights load
; under expert k's math (two register slots), its x right after expert k's dots.
;   grid = (N / 2, 1, 1), block = 128, regs = 62, shmem = 0x800
;   c0 as k_moe_down_q5k_shared_2w with c0[0x168] = xq_va (int8 [8][512]) and
;   c0[0x1c0] u64 xd_va (f32 [8][16][2]: d, sum(x) / 4 per 32-value block)
;   SMEM: 2w's (0 sids[8], 128 sprob[8], 256 + 768 * slot: dots[4][32], 512 bd1, 640 d1)
; bars: 0 weight-pointer reads, 1 slot A weights, 2 slot B weights, 3 x, 4 shared row
;       / sgate, 5 SMEM eid / prob
; ============================================================================
%macro D7_Q5K_Q8_A 4
    ; %1 = header (4 regs), %2 = qs pair, %3 = qh pair (weight bar mask %4); x in R16..R23
    ; (bar 3). Out: R32 = d8_lo * dot_lo, R33 = d8_hi * dot_hi, R34 = m_lo * s_lo + m_hi *
    ; s_hi, R24 / R58 = sc_lo / sc_hi (f32). %2 / %3 are consumed.
    S_SHF_R_U32_I       R24, (%1 + 1), 2, CTRL_WAIT(%4, 1), PRED_P4
    S_SHF_R_U32_I       R25, (%1 + 2), 2, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R58, (%1 + 3), 4, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       %3, %3, 4, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       (%3 + 1), (%3 + 1), 4, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R24, R24, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_LOP3_I            R25, R25, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P4
    S_SHF_R_U32_I       R26, %2, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R27, (%2 + 1), 4, CTRL_ALU(1)
    S_SHF_R_U32_I       %3, %3, 2, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       (%3 + 1), (%3 + 1), 2, CTRL_ALU(1), PRED_P5
    S_LOP3_3I           (%1 + 1), (%1 + 3), 0x0f0f0f0f, R24, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P4
    S_LOP3_3I           (%1 + 2), R58,      0x0f0f0f0f, R25, LOP3_AB_OR_C, CTRL_ALU(3), PRED_P4
    S_LOP3_I            R32, %3, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, %3, 0x02020202, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R34, (%3 + 1), 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R35, (%3 + 1), 0x02020202, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       (%1 + 1), (%1 + 1), 16, CTRL_ALU(1), PRED_P5
    S_SHF_R_U32_I       (%1 + 2), (%1 + 2), 16, CTRL_ALU(1), PRED_P5
    S_SHL_I             R32, R32, 4, CTRL_ALU(1)
    S_SHL_I             R33, R33, 3, CTRL_ALU(1)
    S_SHL_I             R34, R34, 4, CTRL_ALU(1)
    S_SHL_I             R35, R35, 3, CTRL_ALU(1)
    S_LOP3_3I           R24, (%1 + 1), 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1) ; sc_lo
    S_LOP3_3I           R25, (%1 + 2), 0x003f, R2, LOP3_AB_OR_C, CTRL_ALU(1) ; m_lo
    S_LOP3_3I           %2, %2, 0x0f0f0f0f, R32, LOP3_AB_OR_C, CTRL_ALU(1)   ; q5, sub-block 2g
    S_LOP3_3I           %3, R26, 0x0f0f0f0f, R33, LOP3_AB_OR_C, CTRL_ALU(1)  ; q5, sub-block 2g + 1
    S_LOP3_3I           (%2 + 1), (%2 + 1), 0x0f0f0f0f, R34, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           (%3 + 1), R27, 0x0f0f0f0f, R35, LOP3_AB_OR_C, CTRL_ALU(1)
    S_LOP3_3I           R58, (%1 + 1), 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(1) ; sc_hi
    S_LOP3_3I           R59, (%1 + 2), 0x3f00, R4, LOP3_AB_OR_C, CTRL_ALU(1) ; m_hi
    S_FADD_I            R24, R24, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_FADD_I            R25, R25, F32_NEG_MAGIC_B0, CTRL_ALU(1)
    S_IDP4A_S8          R32, %2, R16, R28, CTRL_WAIT(8, 1)              ; bar 3: x
    S_IDP4A_S8          R33, %3, R18, R28, CTRL_ALU(1)
    S_FADD_I            R58, R58, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FADD_I            R59, R59, F32_NEG_MAGIC_B1, CTRL_ALU(1)
    S_FMUL_R            R34, R25, R21, CTRL_ALU(1)                      ; m_lo * s_lo
    S_IDP4A_S8          R32, (%2 + 1), R17, R32, CTRL_ALU(1)
    S_IDP4A_S8          R33, (%3 + 1), R19, R33, CTRL_ALU(3)
    S_FFMA_R            R34, R59, R23, R34, CTRL_ALU(1)                 ; + m_hi * s_hi
    S_FADD_I            R32, R32, F32_NEG_MAGIC_23_22, CTRL_ALU(1)      ; exact float dot
    S_FADD_I            R33, R33, F32_NEG_MAGIC_23_22, CTRL_ALU(3)
    S_FMUL_R            R32, R32, R20, CTRL_ALU(1)                      ; * d8_lo
    S_FMUL_R            R33, R33, R22, CTRL_ALU(1)                      ; * d8_hi
%endmacro

%macro D7_Q5K_Q8_B 1
    ; %1 = header. R29 = d * (sc_lo * f_lo + sc_hi * f_hi) - dmin * R34.
    S_F16_TO_F32_H0     R26, %1, CTRL_ALU(1)
    S_F16_TO_F32_H1     R27, %1, CTRL_ALU(1)
    S_FMUL_R            R32, R24, R32, CTRL_ALU(4)
    S_FFMA_R            R32, R58, R33, R32, CTRL_ALU(4)
    S_FMUL_R            R29, R26, R32, CTRL_WAIT(16, 4)                 ; bar 4: the last STS of R29
    S_FFMA_NEGA_R       R29, R27, R34, R29, CTRL_ALU(4)
%endmacro

; D7_DN_LOAD k, hdr, qs, qh, bar: expert rank half * 4 + k of this row into a weight slot.
%macro D7_DN_LOAD 5-6 0
    S_LDS               R59, R36, ((%1) * 4), CTRL_WR_WAIT(5, 1, 2)      ; eid (waits bar 0: last slot's pointer reads)
    S_IMAD_I            R59, R59, 2048, R1, CTRL_WAIT(32, 6)            ; eid * N + row
    S_IMAD_WIDE_U32_I   R6,  R59, 352, R54, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R10, R39, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R42, R46, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R38, 1, R6, CTRL_ALU(5)
%if %6
    D8_LDG_E_128_EF     %2, R6,  0, CTRL_WR_RD_WAIT(%5, 0, 0, 1)        ; D8 Cut 1: L1::evict_first
    D8_LDG_E_64_EF      %3, R10, 0, CTRL_WR_RD_WAIT(%5, 0, 0, 1)
    D8_LDG_E_64_EF      %4, R42, 0, CTRL_WR_RD_WAIT(%5, 0, 0, 1)
%else
    WLDG_E_128          %2, R6,  0, CTRL_WR_RD_WAIT(%5, 0, 0, 1)
    WLDG_E_64           %3, R10, 0, CTRL_WR_RD_WAIT(%5, 0, 0, 1)
    WLDG_E_64           %4, R42, 0, CTRL_WR_RD_WAIT(%5, 0, 0, 1)
%endif
%endmacro

; D7_DN_X k: expert rank half * 4 + k's x for this lane (bar 3).
%macro D7_DN_X 1
    XLDG_E_64           R16, R8,  ((%1) * 512),      CTRL_WR(3, 1)
    XLDG_E_64           R18, R8,  ((%1) * 512 + 32), CTRL_WR(3, 1)
    XLDG_E_128          R20, R56, ((%1) * 128),      CTRL_WR(3, 1)
%endmacro

; D7_DN_ACC k: even warp row_acc = dot_k * prob_k + row_acc; odd warp hands dot_k over.
%macro D7_DN_ACC 1
    S_LDS               R35, R36, (128 + (%1) * 4), CTRL_WR(5, 1), PRED_NP6
    S_STS               R3, ((%1) * 128), R29, CTRL_RD(4, 4), PRED_P6
    S_FFMA_R            R37, R29, R35, R37, CTRL_WAIT(32, 1), PRED_NP6
%endmacro

%macro D7_MOE_DOWN_Q8 2
KERNEL %1
    D6_L2_INIT
    D8_ACQBULK          CTRL_ALU(1)
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_MOV_C0            R54, 0x160, CTRL_ALU(1)         ; w_va
    S_MOV_C0            R55, 0x164, CTRL_ALU(1)
    S_MOV_C0            R8, 0x168, CTRL_ALU(1)          ; xq_va
    S_MOV_C0            R9, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R56, 0x1c0, CTRL_ALU(1)         ; xd_va
    S_MOV_C0            R57, 0x1c4, CTRL_ALU(1)
    S_MOV_I             R28, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R37, F32_ZERO, CTRL_ALU(1)      ; row_acc = 0.0f
    S_MOV_I             R2, F32_MAGIC_B0, CTRL_ALU(1)
    S_MOV_I             R4, F32_MAGIC_B1, CTRL_ALU(4)

    ; Warp 0 caches sids[0..7] / sprob[0..7] in SMEM (2w's code).
    S_ISETP_U32_I       CMP_GE, P1, R0, 32, CTRL_WAIT_YLD(3, 13)
    S_BRA               .md7_smem_wait, PRED_P1, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P0, R0, 8, CTRL_YLD(13)
    S_MOV_C0            R16, 0x178, CTRL_ALU(1)
    S_MOV_C0            R17, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)
    S_MOV_C0            R19, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R16, R0, 4, R16, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R0, 4, R18, CTRL_ALU(6)
    XLDG_E              R12, R16, 0, CTRL_WR(3, 1), PRED_P0
    XLDG_E              R13, R18, 0, CTRL_WR(4, 1), PRED_P0
    S_SHL_I             R14, R0, 2, CTRL_ALU(6)
    S_STS               R14, 0,   R12, CTRL_RD_WAIT(2, 8, 1),  PRED_P0
    S_STS               R14, 128, R13, CTRL_RD_WAIT(2, 16, 4), PRED_P0
.md7_smem_wait:
    S_BAR_SYNC          CTRL_WAIT(4, 6)                 ; STS read R12..R14

    S_SHF_R_U32_I       R38, R0, 5, CTRL_ALU(1)         ; warp (0..3)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(5) ; lane
    S_SHF_R_U32_I       R3, R38, 1, CTRL_ALU(1)         ; slot (row within CTA)
    S_LOP3_I            R5, R38, 1, LOP3_AND, CTRL_ALU(1) ; half (0 = even warp)
    S_LOP3_I            R20, R0, 8, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R21, R0, 4, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R22, R0, 4, CTRL_ALU(1)         ; s = superblock
    S_SHF_R_U32_I       R23, R0, 2, CTRL_ALU(1)
    S_IMAD_I            R1, R1, 2, R3, CTRL_ALU(1)      ; row = cta*2 + slot
    S_ISETP_U32_I       CMP_NE, P6, R5, 0, CTRL_ALU(1)  ; P6 = odd warp (kept to the end)
    S_ISETP_U32_I       CMP_NE, P4, R20, 0, CTRL_ALU(1) ; P4 = g >= 2
    S_ISETP_U32_I       CMP_NE, P5, R21, 0, CTRL_ALU(1) ; P5 = g odd
    S_LOP3_I            R23, R23, 3, LOP3_AND, CTRL_ALU(1) ; g = qs chunk
    S_LOP3_I            R20, R0, 3, LOP3_AND, CTRL_ALU(1)  ; t
    S_IMAD_I            R38, R22, 176, RZ, CTRL_ALU(1)  ; header: s*176
    S_SHL_I             R36, R5, 4, CTRL_ALU(4)         ; half*16: SMEM eid / prob of ranks half*4..
    S_SHL_I             R20, R20, 3, CTRL_ALU(1)        ; 8t
    S_IMAD_I            R21, R23, 64, RZ, CTRL_ALU(4)   ; 64g
    S_IMAD_I            R46, R38, 1, R20, CTRL_ALU(1)   ; s*176 + 8t
    S_IMAD_I            R21, R21, 1, R20, CTRL_ALU(1)   ; 64g + 8t
    S_IMAD_I            R20, R23, 16, RZ, CTRL_ALU(3)   ; 16g
    S_IMAD_I            R39, R23, 32, R46, CTRL_ALU(1)  ; s*176 + 32g + 8t
    S_IADD3_I           R46, R46, 16, RZ, CTRL_ALU(1)   ; qh: s*176 + 16 + 8t
    S_IMAD_I            R21, R22, 256, R21, CTRL_ALU(1) ; s*256 + 64g + 8t
    S_IMAD_I            R20, R22, 64, R20, CTRL_ALU(2)  ; s*64 + 16g
    S_IADD3_I           R39, R39, 48, RZ, CTRL_ALU(1)   ; qs: s*176 + 48 + 32g + 8t
    S_IMAD_I            R21, R5, 2048, R21, CTRL_ALU(1) ; + half*4*512
    S_IMAD_I            R20, R5, 512, R20, CTRL_ALU(4)  ; + half*4*128
    S_IMAD_WIDE_U32_I   R8, R21, 1, R8, CTRL_ALU(1)     ; xq_ptr
    S_IMAD_WIDE_U32_I   R56, R20, 1, R56, CTRL_ALU(1)   ; xd_ptr

    ; Odd warp's SMEM handoff address: 256 + slot*768 + lane*4
    S_SHL_I             R20, R0, 2, CTRL_ALU(5)
    S_IMAD_I            R3, R3, 768, R20, CTRL_ALU(5)
    S_IADD3_I           R3, R3, 256, RZ, CTRL_ALU(1)

%if %2
    ; D8 Cut 1: the shared row's base now; its loads leave after expert 3's (on bar 0,
    ; which only the reduce waits), so D7_DN_LOAD 0's LDS never waits their DRAM trip.
    S_MOV_C0            R44, 0x1a8, CTRL_ALU(1)         ; w_sd_va (planar)
    S_MOV_C0            R45, 0x1ac, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R44, R1, 544, R44, CTRL_ALU(1)  ; row base
%else
    ; Shared row: q pair (this warp's 256-column block) and its d, on wr bar 0 (2w's).
    S_MOV_C0            R44, 0x1a8, CTRL_ALU(1)         ; w_sd_va (planar)
    S_MOV_C0            R45, 0x1ac, CTRL_ALU(1)
    S_SHF_R_U32_I       R20, R0, 2, CTRL_ALU(1)         ; lane >> 2
    S_IMAD_I            R21, R5, 256, RZ, CTRL_ALU(4)   ; half*256
    S_IMAD_WIDE_U32_I   R44, R1, 544, R44, CTRL_ALU(1)  ; row base
    S_IMAD_I            R20, R5, 8, R20, CTRL_ALU(4)    ; half*8 + (lane>>2)
    S_IMAD_I            R21, R0, 8, R21, CTRL_ALU(1)    ; half*256 + lane*8
    S_SHL_I             R20, R20, 1, CTRL_ALU(5)
    S_IADD3_I           R20, R20, 512, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R6, R20, 1, R44, CTRL_ALU(1)    ; d_ptr
    S_IMAD_WIDE_U32_I   R44, R21, 1, R44, CTRL_ALU(5)   ; q_ptr
    WLDG_E_U16          R47, R6, 0, CTRL_WR(0, 1)
    WLDG_E_64           R44, R44, 0, CTRL_WR(0, 1)
%endif

    ; Experts half*4 + k, k = 0..3: slot A (R12.., R30, R40; bar 1) for k even,
    ; slot B (R48.., R52, R60; bar 2) for k odd.
    D7_DN_LOAD          0, R12, R30, R40, 1, %2
    D7_DN_X             0
    D7_DN_LOAD          1, R48, R52, R60, 2, %2
    D7_Q5K_Q8_A         R12, R30, R40, 2
    D7_DN_X             1
    D7_Q5K_Q8_B         R12
    D7_DN_ACC           0
    D7_DN_LOAD          2, R12, R30, R40, 1, %2
    D7_Q5K_Q8_A         R48, R52, R60, 4
    D7_DN_X             2
    D7_Q5K_Q8_B         R48
    D7_DN_ACC           1
    D7_DN_LOAD          3, R48, R52, R60, 2, %2
%if %2
    ; Shared row: q pair (this warp's 256-column block) and its d, on wr bar 0. R24/R25
    ; are free until D7_Q5K_Q8_A (R20..R23 hold expert 2's x in flight); R6 is free once
    ; expert 3's pointer reads retire (rd bar 0).
    S_SHF_R_U32_I       R24, R0, 2, CTRL_ALU(1)         ; lane >> 2
    S_IMAD_I            R25, R5, 256, RZ, CTRL_ALU(4)   ; half*256
    S_IMAD_I            R24, R5, 8, R24, CTRL_ALU(1)    ; half*8 + (lane>>2)
    S_IMAD_I            R25, R0, 8, R25, CTRL_ALU(4)    ; half*256 + lane*8
    S_SHL_I             R24, R24, 1, CTRL_ALU(5)
    S_IADD3_I           R24, R24, 512, RZ, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R6, R24, 1, R44, CTRL_WAIT(1, 1) ; d_ptr (rd bar 0: expert 3's R6)
    S_IMAD_WIDE_U32_I   R44, R25, 1, R44, CTRL_ALU(5)   ; q_ptr
    WLDG_E_U16          R47, R6, 0, CTRL_WR(0, 1)
    WLDG_E_64           R44, R44, 0, CTRL_WR(0, 1)
%endif
    D7_Q5K_Q8_A         R12, R30, R40, 2
    D7_DN_X             3
    D7_Q5K_Q8_B         R12
    D7_DN_ACC           2
    D7_Q5K_Q8_A         R48, R52, R60, 4
    D7_Q5K_Q8_B         R48
    D7_DN_ACC           3

    ; 2w's reduce: sgate (this warp's 256 columns), ssroute, y[row]; q/d landed on bar 0.
    S_MOV_C0            R12, 0x1a0, CTRL_WAIT(17, 1)    ; sgate_va (bars 0: shared row, 4: STS of R29)
    S_MOV_C0            R13, 0x1a4, CTRL_ALU(1)
    S_MOV_C0            R14, 0x170, CTRL_ALU(1)         ; y_va
    S_MOV_C0            R15, 0x174, CTRL_ALU(1)
    S_MOV_C0            R6,  0x1b0, CTRL_ALU(1)         ; ssroute_va
    S_MOV_C0            R7,  0x1b4, CTRL_ALU(1)
    S_IMAD_I            R20, R5, 1024, RZ, CTRL_ALU(4)
    S_IMAD_I            R20, R0, 32, R20, CTRL_ALU(1)   ; half*1024 + lane*32
    S_IMAD_WIDE_U32_I   R14, R1, 4, R14, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R12, R20, 1, R12, CTRL_ALU(5)
    XLDG_E_128          R16, R12, 0,  CTRL_WR(3, 1)
    XLDG_E_128          R20, R12, 16, CTRL_WR(3, 1)
    XLDG_E              R56, R6, 0,   CTRL_WR(4, 1)     ; ssroute
    XLDG_E              R57, R14, 0,  CTRL_WR(4, 1)     ; y[row]
    S_MOV_I             R5, 0x80808080, CTRL_ALU(1)
    S_MOV_I             R29, F32_ZERO, CTRL_ALU(4)
    S_BRA               .md7_even, PRED_NP6, CTRL_ALU(5)

    ; Odd warp: shared block 1's per-lane dot and scale to SMEM, then done.
    S_NOP               CTRL_WAIT(8, 1)                 ; bar 3: sgate
    D4_SHD_Q8_HALF      44, 47, 16
    S_STS               R3, 512, R35, CTRL_RD(0, 1)     ; bd1 at base + 512
    S_STS               R3, 640, R34, CTRL_RD(0, 1)     ; d1 at base + 640
    S_BAR_SYNC          CTRL_WAIT(1, 6)
    S_EXIT              PRED_PT, CTRL_ALU(5)

.md7_even:
    S_NOP               CTRL_WAIT(8, 1)                 ; bar 3: sgate
    SHD_Q8_BLK          44, 47, 16                      ; R29 = dot0 * d0 + 0
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS_128           R24, RZ, 144, CTRL_WR(1, 1)     ; prob[4..7]
    S_LDS               R48, R3, 0x000, CTRL_WR(2, 1)   ; dot4
    S_LDS               R49, R3, 0x080, CTRL_WR(2, 1)   ; dot5
    S_LDS               R50, R3, 0x100, CTRL_WR(2, 1)   ; dot6
    S_LDS               R51, R3, 0x180, CTRL_WR(2, 1)   ; dot7
    S_LDS               R52, R3, 0x200, CTRL_WR(2, 1)   ; shared block 1 dot
    S_LDS               R53, R3, 0x280, CTRL_WR(2, 2)   ; shared block 1 d
    S_FFMA_R            R37, R48, R24, R37, CTRL_WAIT(6, 4)
    S_FFMA_R            R37, R49, R25, R37, CTRL_ALU(4)
    S_FFMA_R            R37, R50, R26, R37, CTRL_ALU(4)
    S_FFMA_R            R37, R51, R27, R37, CTRL_ALU(1)
    S_FFMA_R            R29, R52, R53, R29, CTRL_ALU(4)

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R37, _d, CTRL_WR(1, 1)
        S_SHFL_BFLY     R21, R29, _d, CTRL_WR(2, 4)
        S_FADD_R        R37, R37, R20, CTRL_WAIT(2, 1)
        S_FADD_R        R29, R29, R21, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    S_FMUL_I            R16, R56, F32_NEG_LOG2E, CTRL_WAIT(16, 6)
    S_MUFU              MUFU_EX2, R16, R16, CTRL_WR(2, 4)
    S_FADD_I            R16, R16, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_RCP, R16, R16, CTRL_WR(2, 4)
    S_FMUL_R            R29, R29, R16, CTRL_WAIT(4, 6)
    S_FADD_R            R37, R37, R57, CTRL_ALU(6)
    S_FADD_R            R29, R29, R37, CTRL_ALU(6)
    XSTG_E              R14, 0, R29, CTRL_ALU(6)
    FINISH
%endmacro
D7_MOE_DOWN_Q8 k_moe_down_q5k_q8_shared_2w, 0
%endif

; ============================================================================
; D8 decode cuts. Every D8 kernel sits here, after the D7 pack, so a build with every
; -DNO_D8_* flag emits the D7 pack byte for byte.
; ============================================================================

; ============================================================================
; D8 Cut 1: k_router_norm_bf16_c130, k_moe_down_q5k_q8_shared_2w_ef   (-DNO_D8_ROUTER_FAST)
; k_router_norm_bf16_c130 is k_router_norm_bf16 on 130 CTAs: CTAs 0..128 run the BF16
; rows as before and CTA 129 (P6 = ctaid > M / 2) only normalizes and publishes
; sx_norm and its Q8_1 copy (CTA 0 did it after its rows), so the publish overlaps the
; dot products. sx and the norm weights load L1-cached with L2::evict_last, the router
; rows with L1::evict_first and the L2 256-byte prefetch, and the predicate setup no
; longer stalls 13 cycles per ISETP. Same math, same lanes: bit-identical outputs.
;   grid = (M / 2 + 2, 1, 1) = 130, block = 256, regs = 58, shmem = 0x400; c0 as
;   k_router_norm_bf16
; k_moe_down_q5k_q8_shared_2w_ef is k_moe_down_q5k_q8_shared_2w with the shared
; expert's row loads issued after expert 3's (D7_DN_LOAD 0 waited on bar 0, which the
; shared loads also set, so it waited one DRAM round trip for them) and the Q5_K
; weight loads L1::evict_first. Same math: bit-identical y.
;   grid, block, regs, shmem and c0 as k_moe_down_q5k_q8_shared_2w
; ============================================================================
%ifndef NO_D8_ROUTER_FAST
D4_ROUTER_BF16 k_router_norm_bf16_c130, 1, 0, 0, 1
%ifndef NO_D7_MOE_Q5K_DP4A
D7_MOE_DOWN_Q8 k_moe_down_q5k_q8_shared_2w_ef, 1
%endif
%endif

; ============================================================================
; D8 Cut 2: k_delta128_conv4_smem_norm   (-DNO_D8_DELTA_HEADNORM)
; k_delta128_conv4_smem plus k_rmsnorm_swiglu_heads_q8_1_cs (-30 QMDs). The 32 CTAs of
; value head h (h = ctaid >> 5) each hand their 4 outs to thread 0 through SMEM; thread
; 0 stores them (one 128-bit STG), runs the release fence and bumps head h's
; self-resetting counter (limit 31). The CTA that reads 31 is the last of its head:
; every out of head h is in L2, so it runs k_rmsnorm_swiglu_heads_q8_1_cs's head body
; for h (out read L2-direct, same lanes, tree and Q8_1 quant): snorm, imma_q, imma_sc.
; The q/k conv-history shift waits for both value heads of key head kh = h & 15 (h
; and h + 16 read kh's q and k history): the second of the two head winners (key
; counter kh, limit 1) shifts q channel kh*128 + tid and k channel 2048 + kh*128 + tid,
; exactly the _cs kernel's update. All reads after a counter are L2-direct.
;   grid = (valuewidth / 4, 1, 1), block = 128, regs = 44, shmem = 0x800
;   c0 as k_delta128_conv4_smem, plus 0x1b0 snw_va (ssm_norm weight), 0x1b8 sz_va,
;   0x1c0 snorm_va, 0x1c8 xq_va (imma_q), 0x1d0 xds_va (imma_sc), 0x1d8 ctr_va (head
;   counters at +4h, key-head counters at +0x80 + 4kh; zero on first use)
;   SMEM: 0x400 outs[4], 0x410 head count, 0x420 norm partials[4], 0x430 key count
; ============================================================================
%macro D8_DELTA_HEADNORM_TAIL 1
    ; In: R40 = this warp's out (every lane), R18:R19 = &out[v_idx], R2 = h, R0 = lane,
    ; R12 = eps, P5 = lane 0; the state store reads R4..R7, R16, R17 on rd bar 4.
    S_FMUL_I            R40, R40, F32_INV_SQRT128, CTRL_ALU(1)
    S_S2R               R41, SR_TID_X, CTRL_WR(1, 2)
    S_SHF_R_U32_I       R42, R41, 3, CTRL_WAIT(2, 1)        ; tid >> 3 = 4 * warp on lane 0
    S_ISETP_U32_I       CMP_EQ, P4, R41, 0, CTRL_ALU(1)     ; P4 = tid 0
    S_ISETP_U32_I       CMP_GE, P3, R41, 32, CTRL_ALU(1)    ; P3 = warps 1..3
    S_MOV_C0            R8, 0x1d8, CTRL_ALU(1)              ; ctr_va
    S_MOV_C0            R9, 0x1dc, CTRL_ALU(1)
    S_MOV_I             R10, 31, CTRL_ALU(1)                ; limit: 32 CTAs per head
    S_IMAD_WIDE_U32_I   R8, R2, 4, R8, CTRL_ALU(1)          ; &head_ctr[h]
    S_STS               R42, 0x400, R40, CTRL_RD(1, 1), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(18, 6)                    ; bars 1 (STS), 4 (state STG)
    S_BRA               .%1_hctr, PRED_P3, CTRL_ALU(5)
    S_LDS_128           R20, RZ, 0x400, CTRL_WR(0, 2)
    XSTG_E_128          R18, 0, R20, CTRL_RD_WAIT(1, 1, 1), PRED_P4 ; out[4 * cta ..] (thread 0's R18)
    S_MEMBAR_ALL_GPU    CTRL_WAIT(2, 6)                     ; release (rd bar 1: the STG read R20..R23)
    S_ERRBAR
    S_CGAERRBAR         CTRL_ALU(1)
    S_ATOMG_E_INC_STRONG_GPU R11, R8, R10, CTRL_WR(0, 2), PRED_P4
    S_STS               RZ, 0x410, R11, CTRL_RD_WAIT(3, 1, 2), PRED_P4
.%1_hctr:
    S_BAR_SYNC          CTRL_WAIT(8, 6)
    S_LDS               R11, RZ, 0x410, CTRL_WR(0, 2)
    S_ISETP_U32_R       CMP_NE, P1, R11, R10, CTRL_WAIT_YLD(1, 13)
    S_EXIT              PRED_P1, CTRL_ALU(5)

    ; Last CTA of head h: k_rmsnorm_swiglu_heads_q8_1_cs's body for head h, thread tid.
    S_MOV_C0            R4,  0x1a0, CTRL_ALU(1)             ; sout_va
    S_MOV_C0            R5,  0x1a4, CTRL_ALU(1)
    S_MOV_C0            R6,  0x1b0, CTRL_ALU(1)             ; snw_va
    S_MOV_C0            R7,  0x1b4, CTRL_ALU(1)
    S_MOV_C0            R8,  0x1b8, CTRL_ALU(1)             ; sz_va
    S_MOV_C0            R9,  0x1bc, CTRL_ALU(1)
    S_MOV_C0            R10, 0x1c0, CTRL_ALU(1)             ; snorm_va
    S_MOV_C0            R11, 0x1c4, CTRL_ALU(4)
    S_IMAD_I            R14, R2, 128, R41, CTRL_ALU(5)      ; idx = h*128 + tid
    S_IMAD_WIDE_U32_I   R4,  R14, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R41, 4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R8,  R14, 4, R8,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R14, 4, R10, CTRL_ALU(5)
    S_LDG_E_STRONG_GPU  R16, R4, 0, CTRL_WR(0, 1)           ; sout (other CTAs' stores: L2)
    S_LDG_E             R17, R6, 0, CTRL_WR(1, 1)           ; norm w
    S_LDG_E_STRONG_GPU  R18, R8, 0, CTRL_WR(2, 1)           ; z
    S_SHF_R_U32_I       R20, R41, 5, CTRL_ALU(5)            ; warp
    S_SHL_I             R20, R20, 2, CTRL_ALU(1)

    ; Start SiLU(z) while waiting sout (bar 2)
    S_FMUL_I            R21, R18, F32_NEG_LOG2E, CTRL_WAIT(4, 6)
    S_MUFU              MUFU_EX2, R21, R21, CTRL_WR(3, 1)

    ; RMSNorm over 128 elements (wait bar 0 = sout)
    S_FMUL_R            R22, R16, R16, CTRL_WAIT(1, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R23, R22, _d, CTRL_WR(4, 2)
        S_FADD_R        R22, R22, R23, CTRL_WAIT(16, 6)
        %assign _d (_d >> 1)
    %endrep
    S_STS               R20, 0x420, R22, CTRL_RD(5, 2), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(32, 6)
    S_LDS_128           R24, RZ, 0x420, CTRL_WR(4, 2)
    S_FADD_R            R22, R24, R25, CTRL_WAIT(16, 1)
    S_FADD_R            R23, R26, R27, CTRL_ALU(4)
    S_FADD_R            R22, R22, R23, CTRL_ALU(4)
    S_FFMA_I            R22, R22, 0x3c000000, R12, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R22, R22, CTRL_WR(4, 1)

    ; Finish SiLU(z) (wait bar 3)
    S_FADD_I            R21, R21, F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, R21, R21, CTRL_WR(3, 2)
    S_FMUL_R            R18, R18, R21, CTRL_WAIT(8, 4)

    ; out = sout * inv_rms * w * silu(z) (wait bar 1+4 = mask 18)
    S_FMUL_R            R16, R16, R22, CTRL_WAIT(18, 4)
    S_FMUL_R            R16, R16, R17, CTRL_ALU(4)
    S_FMUL_R            R16, R16, R18, CTRL_ALU(6)

    S_MOV_C0            R24, 0x1c8, CTRL_ALU(1)             ; xq_va
    S_MOV_C0            R25, 0x1cc, CTRL_ALU(1)
    S_MOV_C0            R26, 0x1d0, CTRL_ALU(1)             ; xds_va
    S_MOV_C0            R27, 0x1d4, CTRL_ALU(6)
    S_SHF_R_U32_I       R20, R14, 5, CTRL_ALU(6)            ; blk = idx >> 5
    S_IMAD_WIDE_U32_I   R24, R14, 1, R24, CTRL_ALU(1)       ; &xq[idx]
    S_IMAD_WIDE_U32_I   R26, R20, 8, R26, CTRL_ALU(1)       ; &xds[blk]
    S_STG_E             R10, 0, R16, CTRL_ALU(6)            ; snorm[idx]
    D4_WARP_Q8_1_STORE  R16, R24, R26, 0, 0, 28, PRED_P5

    ; Key head kh = h & (Hk - 1): the second of heads kh, kh + 16 to get here shifts it.
    S_MOV_C0            R43, 0x1a8, CTRL_ALU(1)             ; Hk
    S_MOV_C0            R36, 0x1d8, CTRL_ALU(1)             ; ctr_va
    S_MOV_C0            R37, 0x1dc, CTRL_ALU(4)
    S_IADD3_I           R43, R43, -1, RZ, CTRL_ALU(5)
    S_LOP3_R            R43, R2, R43, LOP3_AND, CTRL_ALU(5) ; kh
    S_IADD3_I           R35, R43, 32, RZ, CTRL_ALU(5)       ; key counters at ctr_va + 0x80
    S_IMAD_WIDE_U32_I   R36, R35, 4, R36, CTRL_ALU(1)       ; &key_ctr[kh]
    S_MOV_I             R38, 1, CTRL_ALU(1)                 ; limit: two heads
    S_BRA               .%1_kctr, PRED_P3, CTRL_ALU(5)
    S_ATOMG_E_INC_STRONG_GPU R39, R36, R38, CTRL_WR(0, 2), PRED_P4
    S_STS               RZ, 0x430, R39, CTRL_RD_WAIT(3, 1, 2), PRED_P4
.%1_kctr:
    S_BAR_SYNC          CTRL_WAIT(8, 6)
    S_LDS               R39, RZ, 0x430, CTRL_WR(0, 2)
    S_ISETP_U32_R       CMP_NE, P1, R39, R38, CTRL_WAIT_YLD(1, 13)
    S_EXIT              PRED_P1, CTRL_ALU(5)

    ; hist[c] = (hist[c][1], hist[c][2], sqkv[c]) for c = kh*128 + tid (q), + 2048 (k).
    S_MOV_C0            R34, 0x170, CTRL_ALU(1)             ; hist_va
    S_MOV_C0            R35, 0x174, CTRL_ALU(1)
    S_MOV_C0            R36, 0x160, CTRL_ALU(1)             ; sqkv_va
    S_MOV_C0            R37, 0x164, CTRL_ALU(4)
    S_IMAD_I            R42, R43, 128, R41, CTRL_ALU(5)     ; c = kh*128 + tid
    S_IMAD_WIDE_U32_I   R34, R42, 12, R34, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R36, R42, 4, R36, CTRL_ALU(5)
    S_LDG_E_STRONG_GPU  R38, R34, 4, CTRL_WR(0, 1)          ; hist[c][1]
    S_LDG_E_STRONG_GPU  R39, R34, 8, CTRL_WR(0, 1)          ; hist[c][2]
    S_LDG_E_STRONG_GPU  R40, R36, 0, CTRL_WR(0, 1)          ; sqkv[c]
    S_LDG_E_STRONG_GPU  R28, R34, 24580, CTRL_WR(1, 1)      ; hist[c + 2048][1]
    S_LDG_E_STRONG_GPU  R29, R34, 24584, CTRL_WR(1, 1)      ; hist[c + 2048][2]
    S_LDG_E_STRONG_GPU  R30, R36, 8192, CTRL_WR(1, 2)       ; sqkv[c + 2048]
    XSTG_E              R34, 0, R38, CTRL_WAIT(1, 1)
    XSTG_E              R34, 4, R39, CTRL_ALU(1)
    XSTG_E              R34, 8, R40, CTRL_ALU(1)
    XSTG_E              R34, 24576, R28, CTRL_WAIT(2, 1)
    XSTG_E              R34, 24580, R29, CTRL_ALU(1)
    XSTG_E              R34, 24584, R30, CTRL_ALU(1)
    FINISH
%endmacro
%ifndef NO_D8_DELTA_HEADNORM
D5_DELTA_SMEM k_delta128_conv4_smem_norm, 1
%endif

; ============================================================================
; D8 Cut 3: k_attn_gate_256_half_q8_1_qk   (-DNO_D8_QKNORM_IN_ATTN)
; k_attn_gate_256_half_q8_1 with k_qk_norm_rope_kv_half folded into its prologue
; (-10 QMDs). Every CTA (Q head q_h, KV head kvh = q_h >> gqa_shift) normalizes and
; ropes its own Q head and its KV head's K (k_qk_norm_rope_kv_half's per-thread ops:
; thread tid owns dims tid and tid + 128, the 4-warp sum of squares tree, x * rsq * w,
; the split-half RoPE pair (tid, tid + half)) through SMEM, converts K and V to FP16
; (F2FP, as the cache store does) and keeps them in SMEM. CTAs with q_h & mask == 0 (one
; per KV head) also store K and V at the cache row pos, as k_qk_norm_rope_kv_half did;
; no CTA reads row pos from the cache: the warp that owns t == pos (pos % 4) runs that
; step on the SMEM copy, after its cached steps t < pos, so every step and the merge are
; the D2 kernel's in the same order. sq is not written (nothing reads it). Bit-identical
; snorm, imma_q, imma_sc and K/V cache rows.
;   grid = (nhead, 1, 1), block = 128, regs = 62, shmem = 0x2000
;   c0 as k_attn_gate_256_half_q8_1 (0x160 sq_va unused) plus 0x1b0 sk_va, 0x1b8 sv_va,
;   0x1c0 qn_va, 0x1c8 kn_va, 0x1d0 rope_va, 0x1d8 f32 eps, 0x1dc f32 1 / hdim,
;   0x1e0 u32 rope_dim / 2, 0x1e4 u32 gqa mask (nhead / nkv - 1); hdim == 256
;   SMEM: the D2 merge at 0..0x10ff, K_cur 0x1200, V_cur 0x1400 (FP16 cache rows),
;   sum-of-squares partials 0x1600, Q (FP32) 0x1800, K (FP32) 0x1c00
; ============================================================================
%define D8_AQ_KC 0x1200
%define D8_AQ_VC 0x1400
%define D8_AQ_SS 0x1600
%define D8_AQ_QS 0x1800
%define D8_AQ_KS 0x1c00
%macro D8_ATTN_QK_PROLOGUE 0
    ; In: R0 lane, R1 warp, R2 q_h, R3 b, R9 pos, R10 nkv, R18 kvh. Keeps R11..R13, R15,
    ; R40..R47. Out: Q (FP32, this lane's 8 dims) in R32..R39, K/V_cur in SMEM.
    S_IMAD_I            R16, R1, 32, R0, CTRL_ALU(1)        ; tid
    S_MOV_C0            R14, 0x190, CTRL_ALU(1)             ; nhead
    S_MOV_C0            R4,  0x178, CTRL_ALU(1)             ; sqkv_va (q, then gate, per head)
    S_MOV_C0            R5,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R6,  0x1b0, CTRL_ALU(1)             ; sk_va
    S_MOV_C0            R7,  0x1b4, CTRL_ALU(1)
    S_MOV_C0            R20, 0x1c0, CTRL_ALU(1)             ; qn_va
    S_MOV_C0            R21, 0x1c4, CTRL_ALU(1)
    S_MOV_C0            R22, 0x1c8, CTRL_ALU(1)             ; kn_va
    S_MOV_C0            R23, 0x1cc, CTRL_ALU(1)
    S_MOV_C0            R24, 0x1d0, CTRL_ALU(1)             ; rope_va
    S_MOV_C0            R25, 0x1d4, CTRL_ALU(1)
    S_MOV_C0            R38, 0x1b8, CTRL_ALU(1)             ; sv_va
    S_MOV_C0            R39, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            R8,  0x1e0, CTRL_ALU(1)             ; half = rope_dim / 2
    S_MOV_C0            R60, 0x1d8, CTRL_ALU(1)             ; eps
    S_MOV_C0            R61, 0x1dc, CTRL_ALU(1)             ; 1 / hdim
    S_MOV_C0            R59, 0x1e4, CTRL_ALU(1)             ; gqa mask
    S_IMAD_R            R17, R3, R14, R2, CTRL_ALU(1)       ; b*nhead + q_h
    S_IMAD_R            R19, R3, R10, R18, CTRL_ALU(1)      ; b*nkv + kvh
    S_SHL_I             R26, R8, 1, CTRL_ALU(1)             ; rope_dim
    S_LOP3_R            R59, R2, R59, LOP3_AND, CTRL_ALU(1) ; q_h & mask
    S_IMAD_I            R17, R17, 512, R16, CTRL_ALU(1)     ; q: (b*nhead + q_h)*512 + tid
    S_IMAD_I            R27, R19, 256, RZ, CTRL_ALU(1)
    S_IMAD_I            R19, R19, 256, R16, CTRL_ALU(1)     ; k: (b*nkv + kvh)*256 + tid
    S_IMAD_R            R26, R3, R26, R16, CTRL_ALU(2)      ; rope: b*rope_dim + tid
    S_IMAD_I            R27, R0, 4, R27, CTRL_ALU(1)        ; v: (b*nkv + kvh)*256 + 4*lane
    S_IADD3_R           R59, R59, R1, RZ, CTRL_ALU(1)       ; (q_h & mask) + warp
    S_IMAD_WIDE_U32_I   R4,  R17, 4, R4,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6,  R19, 4, R6,  CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R20, R16, 4, R20, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R16, 4, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R26, 4, R24, CTRL_ALU(1)       ; &cos[b][tid]
    S_IMAD_WIDE_U32_I   R38, R27, 4, R38, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R36, R8, 4, R24, CTRL_ALU(5)        ; &sin[b][tid] = &cos + half
    S_LDG_E_STRONG_GPU  R26, R4, 0,   CTRL_WR(0, 1)         ; q x_lo (L2: the previous QMD's rows)
    S_LDG_E_STRONG_GPU  R27, R4, 512, CTRL_WR(0, 1)         ; q x_hi
    S_LDG_E_STRONG_GPU  R28, R6, 0,   CTRL_WR(0, 1)         ; k x_lo
    S_LDG_E_STRONG_GPU  R29, R6, 512, CTRL_WR(0, 1)         ; k x_hi
    S_LDG_E             R30, R20, 0,   CTRL_WR(1, 1)        ; qn lo
    S_LDG_E             R31, R20, 512, CTRL_WR(1, 1)        ; qn hi
    S_LDG_E             R32, R22, 0,   CTRL_WR(1, 1)        ; kn lo
    S_LDG_E             R33, R22, 512, CTRL_WR(1, 1)        ; kn hi
    S_LDG_E             R34, R24, 0,   CTRL_WR(2, 1)        ; cos
    S_LDG_E             R35, R36, 0,   CTRL_WR(2, 1)        ; sin
    XLDG_E_128_STRONG_GPU R48, R38, 0,   CTRL_WR(3, 1)      ; v dims 4 lane ..
    XLDG_E_128_STRONG_GPU R52, R38, 512, CTRL_WR(3, 1)      ; v dims 128 + 4 lane ..
    S_ISETP_U32_I       CMP_EQ, P5, R0, 0, CTRL_ALU(1)      ; P5 = lane 0
    S_ISETP_U32_R       CMP_LT, P4, R16, R8, CTRL_ALU(1)    ; P4 = tid < half (rotates)
    S_ISETP_U32_I       CMP_EQ, P6, R1, 0, CTRL_ALU(1)      ; P6 = warp 0
    S_ISETP_U32_I       CMP_EQ, P3, R59, 0, CTRL_ALU(1)     ; P3 = warp 0 of the KV head's writer

    ; ss = x_lo^2 + x_hi^2 for q (R56) and k (R57); 4-warp trees (k_qk_norm_rope_kv's)
    S_FMUL_R            R56, R26, R26, CTRL_WAIT(1, 1)
    S_FMUL_R            R57, R28, R28, CTRL_ALU(4)
    S_FFMA_R            R56, R27, R27, R56, CTRL_ALU(1)
    S_FFMA_R            R57, R29, R29, R57, CTRL_ALU(4)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R58, R56, _d, CTRL_WR(4, 1)
        S_SHFL_BFLY     R59, R57, _d, CTRL_WR(5, 2)
        S_FADD_R        R56, R56, R58, CTRL_WAIT(16, 1)
        S_FADD_R        R57, R57, R59, CTRL_WAIT(32, 6)
        %assign _d (_d >> 1)
    %endrep
    S_SHL_I             R58, R1, 2, CTRL_ALU(5)             ; warp * 4
    S_STS               R58, D8_AQ_SS,      R56, CTRL_RD(4, 1), PRED_P5
    S_STS               R58, D8_AQ_SS + 16, R57, CTRL_RD(4, 2), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(31, 6)                    ; bars 0..3 (loads), 4 (STS)
    S_LDS_128           R20, RZ, D8_AQ_SS,      CTRL_WR(4, 1)
    S_LDS_128           R36, RZ, D8_AQ_SS + 16, CTRL_WR(4, 2)
    S_FADD_R            R56, R20, R21, CTRL_WAIT(16, 1)
    S_FADD_R            R57, R22, R23, CTRL_ALU(1)
    S_FADD_R            R58, R36, R37, CTRL_ALU(1)
    S_FADD_R            R59, R38, R39, CTRL_ALU(4)
    S_FADD_R            R56, R56, R57, CTRL_ALU(1)
    S_FADD_R            R58, R58, R59, CTRL_ALU(4)
    S_FFMA_R            R56, R56, R61, R60, CTRL_ALU(1)     ; ss * inv_hdim + eps
    S_FFMA_R            R58, R58, R61, R60, CTRL_ALU(5)
    S_MUFU              MUFU_RSQ, R56, R56, CTRL_WR(0, 1)
    S_MUFU              MUFU_RSQ, R58, R58, CTRL_WR(1, 2)
    S_FMUL_R            R26, R26, R56, CTRL_WAIT(1, 1)
    S_FMUL_R            R27, R27, R56, CTRL_ALU(1)
    S_FMUL_R            R28, R28, R58, CTRL_WAIT(2, 1)
    S_FMUL_R            R29, R29, R58, CTRL_ALU(4)
    S_FMUL_R            R26, R26, R30, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R31, CTRL_ALU(1)
    S_FMUL_R            R28, R28, R32, CTRL_ALU(1)
    S_FMUL_R            R29, R29, R33, CTRL_ALU(1)
    S_SHL_I             R20, R16, 2, CTRL_ALU(5)            ; tid * 4
    S_STS               R20, D8_AQ_QS,       R26, CTRL_RD(4, 1)
    S_STS               R20, D8_AQ_QS + 512, R27, CTRL_RD(4, 1)
    S_STS               R20, D8_AQ_KS,       R28, CTRL_RD(4, 1)
    S_STS               R20, D8_AQ_KS + 512, R29, CTRL_RD(4, 2)
    S_BAR_SYNC          CTRL_WAIT(16, 6)

    ; Split-half RoPE: tid < half rotates (tid, tid + half) of q and k.
    S_IADD3_R           R21, R16, R8, RZ, CTRL_ALU(5)       ; tid + half
    S_SHL_I             R21, R21, 2, CTRL_ALU(5)
    S_LDS               R22, R21, D8_AQ_QS, CTRL_WR(0, 1)   ; q v1
    S_LDS               R23, R21, D8_AQ_KS, CTRL_WR(0, 2)   ; k v1
    S_FMUL_R            R37, R26, R34, CTRL_ALU(1)          ; q: v0 * cos
    S_FMUL_R            R57, R28, R34, CTRL_WAIT(1, 1)      ; k: v0 * cos
    S_FMUL_R            R36, R22, R35, CTRL_ALU(1)          ; q: v1 * sin
    S_FMUL_R            R38, R22, R34, CTRL_ALU(1)          ; q: v1 * cos
    S_FMUL_R            R56, R23, R35, CTRL_ALU(1)          ; k: v1 * sin
    S_FMUL_R            R58, R23, R34, CTRL_ALU(1)          ; k: v1 * cos
    S_FSUB_R            R37, R37, R36, CTRL_ALU(1)          ; rot0 = v0*cos - v1*sin
    S_FFMA_R            R38, R26, R35, R38, CTRL_ALU(1)     ; rot1 = v0*sin + v1*cos
    S_FSUB_R            R57, R57, R56, CTRL_ALU(1)
    S_FFMA_R            R58, R28, R35, R58, CTRL_ALU(4)
    S_STS               R20, D8_AQ_QS, R37, CTRL_RD(4, 1), PRED_P4
    S_STS               R21, D8_AQ_QS, R38, CTRL_RD(4, 1), PRED_P4
    S_STS               R20, D8_AQ_KS, R57, CTRL_RD(4, 1), PRED_P4
    S_STS               R21, D8_AQ_KS, R58, CTRL_RD(4, 2), PRED_P4
    S_BAR_SYNC          CTRL_WAIT(16, 6)

    ; Q (FP32) for the dots; K and V to FP16 cache rows in SMEM (warp 0) and the cache.
    S_SHL_I             R19, R0, 4, CTRL_ALU(5)             ; lane * 16
    S_LDS_128           R32, R19, D8_AQ_QS,       CTRL_WR(0, 1)
    S_LDS_128           R36, R19, D8_AQ_QS + 512, CTRL_WR(0, 1)
    S_LDS_128           R20, R19, D8_AQ_KS,       CTRL_WR(1, 1)
    S_LDS_128           R24, R19, D8_AQ_KS + 512, CTRL_WR(1, 1)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)              ; k_cache_va
    S_MOV_C0            R5, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R6, 0x170, CTRL_ALU(1)              ; v_cache_va
    S_MOV_C0            R7, 0x174, CTRL_ALU(1)
    S_SHL_I             R56, R0, 3, CTRL_ALU(1)             ; lane * 8
    S_IMAD_R            R57, R9, R10, R18, CTRL_ALU(4)      ; pos*nkv + kvh
    S_IMAD_I            R57, R57, 512, R56, CTRL_ALU(4)     ; row byte offset + lane * 8
    S_F32_TO_F16_PACK   R28, R49, R48, CTRL_ALU(1)          ; v
    S_F32_TO_F16_PACK   R29, R51, R50, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R30, R53, R52, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R31, R55, R54, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R57, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R57, 1, R6, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R48, R21, R20, CTRL_WAIT(2, 1)      ; k (bar 1)
    S_F32_TO_F16_PACK   R49, R23, R22, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R50, R25, R24, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R51, R27, R26, CTRL_ALU(4)
    S_STS_64            R56, D8_AQ_VC,       R28, CTRL_RD(4, 1), PRED_P6
    S_STS_64            R56, D8_AQ_VC + 256, R30, CTRL_RD(4, 1), PRED_P6
    S_STS_64            R56, D8_AQ_KC,       R48, CTRL_RD(4, 1), PRED_P6
    S_STS_64            R56, D8_AQ_KC + 256, R50, CTRL_RD(4, 1), PRED_P6
    XSTG_E_64           R6, 0,   R28, CTRL_RD(4, 1), PRED_P3
    XSTG_E_64           R6, 256, R30, CTRL_RD(4, 1), PRED_P3
    XSTG_E_64           R4, 0,   R48, CTRL_RD(4, 1), PRED_P3
    XSTG_E_64           R4, 256, R50, CTRL_RD(4, 2), PRED_P3
    S_BAR_SYNC          CTRL_WAIT(17, 6)                    ; bars 0 (Q), 4 (STS / STG reads)
%endmacro
%ifndef NO_D8_QKNORM_IN_ATTN
ATTN_GATE_256_Q8 k_attn_gate_256_half_q8_1_qk, 1
%endif
