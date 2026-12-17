; Online softmax of the 8 scores in R48..55: two query rows, four key columns a
; lane, over the four lanes of a row. Both rows advance together.
%define FLASH_BUF(b) (64+(b)*16+((b)!=0)*112)
%define FLASH_T(r,n) (240+(r)*6+(n))
; A MUFU must not set a write barrier that another one still holds, so take
; barriers 2 to 5 in turn and wait for each before its reuse.
%macro FLASH_EX2 2
    S_MUFU MUFU_EX2, %1, %2, CTRL_WR_WAIT(2+(_x&3), (_x>3)*(4<<(_x&3)), 1)
    %assign _x _x+1
%endmacro
%macro FLASH_SOFTMAX 0
    %assign _x 0
    %assign _r 0
    %rep 2
        S_FMAX_R FLASH_T(_r,0), (48+2*_r), (49+2*_r), CTRL_ALU(1)
        S_FMAX_R FLASH_T(_r,1), (52+2*_r), (53+2*_r), CTRL_ALU(6)
        S_FMAX_R FLASH_T(_r,0), FLASH_T(_r,0), FLASH_T(_r,1), CTRL_ALU(6)
        S_SHFL_BFLY FLASH_T(_r,3), FLASH_T(_r,0), 2, CTRL_WR(4, 2)
        %assign _r _r+1
    %endrep
    %assign _r 0
    %rep 2
        S_FMAX_R FLASH_T(_r,4), FLASH_T(_r,0), FLASH_T(_r,3), CTRL_WAIT((_r==0)*16, 6)
        %assign _r _r+1
    %endrep
    S_SHFL_BFLY FLASH_T(0,5), FLASH_T(0,4), 1, CTRL_WR(4, 2)
    S_SHFL_BFLY FLASH_T(1,5), FLASH_T(1,4), 1, CTRL_WR(4, 2)
    %assign _r 0
    %rep 2
        S_FMAX_R FLASH_T(_r,0), FLASH_T(_r,4), FLASH_T(_r,5), CTRL_WAIT((_r==0)*16, 6)
        S_FMAX_R FLASH_T(_r,0), FLASH_T(_r,0), (40+_r), CTRL_ALU(6)
        S_FSUB_R FLASH_T(_r,1), (40+_r), FLASH_T(_r,0), CTRL_ALU(1)
        S_MOV_R (40+_r), FLASH_T(_r,0), CTRL_ALU(1)
        %assign _j 0
        %rep 4
            %assign _s (48+2*_r+(_j&1)+(_j>>1)*4)
            S_FSUB_R _s, _s, FLASH_T(_r,0), CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        S_FMUL_I FLASH_T(_r,1), FLASH_T(_r,1), F32_LOG2E, CTRL_ALU(1)
        %assign _j 0
        %rep 4
            %assign _s (48+2*_r+(_j&1)+(_j>>1)*4)
            S_FMUL_I _s, _s, F32_LOG2E, CTRL_ALU(1+(_j==3)*5)
            %assign _j _j+1
        %endrep
        FLASH_EX2 FLASH_T(_r,2), FLASH_T(_r,1)
        %assign _j 0
        %rep 4
            %assign _s (48+2*_r+(_j&1)+(_j>>1)*4)
            FLASH_EX2 _s, _s
            %assign _j _j+1
        %endrep
        %assign _r _r+1
    %endrep
    %assign _r 0
    %rep 2
        S_FADD_R FLASH_T(_r,0), (48+2*_r), (49+2*_r), CTRL_WAIT((_r==0)*60, 1)
        S_FADD_R FLASH_T(_r,1), (52+2*_r), (53+2*_r), CTRL_ALU(1)
        %assign _r _r+1
    %endrep
    %assign _r 0
    %rep 2
        %assign _j 0
        %rep 8
            S_FMUL_R (160+4*_j+2*_r), (160+4*_j+2*_r), FLASH_T(_r,2), CTRL_ALU(1)
            S_FMUL_R (161+4*_j+2*_r), (161+4*_j+2*_r), FLASH_T(_r,2), CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        S_FADD_R FLASH_T(_r,0), FLASH_T(_r,0), FLASH_T(_r,1), CTRL_ALU(6)
        S_SHFL_BFLY FLASH_T(_r,3), FLASH_T(_r,0), 2, CTRL_WR(4, 2)
        %assign _r _r+1
    %endrep
    S_FADD_R FLASH_T(0,4), FLASH_T(0,0), FLASH_T(0,3), CTRL_WAIT(16, 1)
    S_FADD_R FLASH_T(1,4), FLASH_T(1,0), FLASH_T(1,3), CTRL_ALU(6)
    S_SHFL_BFLY FLASH_T(0,5), FLASH_T(0,4), 1, CTRL_WR(4, 2)
    S_SHFL_BFLY FLASH_T(1,5), FLASH_T(1,4), 1, CTRL_WR(4, 2)
    S_FADD_R FLASH_T(0,0), FLASH_T(0,4), FLASH_T(0,5), CTRL_WAIT(16, 1)
    S_FADD_R FLASH_T(1,0), FLASH_T(1,4), FLASH_T(1,5), CTRL_ALU(6)
    S_FFMA_R R42, R42, FLASH_T(0,2), FLASH_T(0,0), CTRL_ALU(1)
    S_FFMA_R R43, R43, FLASH_T(1,2), FLASH_T(1,0), CTRL_ALU(1)
%endmacro
; Head dimension 256, FP16 cache. One warp computes 16 queries and a
; 64-channel value panel. The host selects complete 16-token causal tiles.
; R96..159 hold all Q fragments. R160..191 hold the FP32 output fragments.
; FLASH256 %1 emits that one-warp kernel; grid z picks the panel. The FLASH_*
; macros are shared with k_flash256_decode below, where four warps each score one
; key tile and share the result through shared memory: R64..79 and R192..239
; (FLASH_BUF) buffer keys, then values; 2 KiB of staged values per warp, then
; 1 KiB of scores per warp at FLASH_SCORES. Prefill's four-warp kernel is P23's
; k_flash256_half_4w (kernels_sm120_prefill.asm).
%define FLASH_SCORES 0x2000
; Score this warp's key tile: R92 and R94 point at the lane's two rows of K.
%macro FLASH_SCORE 0
    %assign _i 0
    %rep 8
        S_MOV_I (48+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    ; Load the whole key tile at once. Barrier _b guards FLASH_BUF(_b).
    %assign _k 0
    %rep 16
        %assign _b (_k>>2)
        %assign _g (FLASH_BUF(_b)+4*(_k&3))
        S_LDG_E (_g),   R92, (_k*32),    CTRL_WR(_b, 1)
        S_LDG_E (_g+1), R92, (_k*32+16), CTRL_WR(_b, 1)
        S_LDG_E (_g+2), R94, (_k*32),    CTRL_WR(_b, 1)
        S_LDG_E (_g+3), R94, (_k*32+16), CTRL_WR(_b, 1)
        %assign _k _k+1
    %endrep
    %assign _k 0
    %rep 16
        %assign _b (_k>>2)
        %assign _g (FLASH_BUF(_b)+4*(_k&3))
        S_HMMA_16816_F32 R48, (96+4*_k), (_g), R48, CTRL_WAIT(((_k&3)==0) << _b, 4)
        S_HMMA_16816_F32 R52, (96+4*_k), (_g+2), R52, CTRL_ALU(4)
        %assign _k _k+1
    %endrep
%endmacro
%macro FLASH_SCALE 0
    %assign _i 0
    %rep 8
        S_FMUL_I (48+_i), (48+_i), 0x3d800000, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
%endmacro
; Share the scores, then reduce the group's four tiles in order.
%macro FLASH_REDUCE 0
    S_NOP CTRL_ALU(6)
    S_STS_128 R46, FLASH_SCORES, R48, CTRL_RD(RB120(4), 2)
    S_STS_128 R46, (FLASH_SCORES+16), R52, CTRL_RD(RB120(4), 2)
    S_BAR_SYNC CTRL_WAIT(WB120(16), 6)
    ; Barriers 0 and 1 still guard the pending values: the rest uses 2 to 5.
    %assign _t 0
    %rep 4
        S_ISETP_U32_R CMP_EQ, P4, R38, R39, CTRL_ALU(1)
        S_LDS_128 R48, R44, (FLASH_SCORES+_t*1024), CTRL_WR(4, 2)
        S_LDS_128 R52, R44, (FLASH_SCORES+_t*1024+16), CTRL_WR(4, 2)
        S_NOP CTRL_WAIT(16, 1)
        FLASH_SOFTMAX
        S_F32_TO_F16_PACK R56, R49, R48, CTRL_ALU(1)
        S_F32_TO_F16_PACK R57, R51, R50, CTRL_ALU(1)
        S_F32_TO_F16_PACK R58, R53, R52, CTRL_ALU(1)
        S_F32_TO_F16_PACK R59, R55, R54, CTRL_ALU(6)
        %assign _i 0
        %rep 4
            S_STS_128 R30, (_i*512), (FLASH_BUF(_t)+4*_i), CTRL_RD_WAIT(4, (1 << (_t>>1)), 1)
            %assign _i _i+1
        %endrep
        S_BAR_SYNC CTRL_WAIT(16, 6)
        %assign _i 0
        %rep 4
            S_LDSM_16_MT88_4 (FLASH_BUF(_t)+4*_i), R31, (_i*32), CTRL_WR(4+(_i>>1), 1)
            %assign _i _i+1
        %endrep
        %assign _i 0
        %rep 8
            S_HMMA_16816_F32 (160+4*_i), R56, (FLASH_BUF(_t)+2*_i), (160+4*_i), CTRL_WAIT(((_i&3)==0) << (4+(_i>>2)), 4)
            %assign _i _i+1
        %endrep
        S_IADD3_I R38, R38, 16, RZ, CTRL_ALU(1)
        S_BRA .last, PRED_P4, CTRL_ALU(5)
        %assign _t _t+1
    %endrep
%endmacro
%macro FLASH_LOAD_Q 0
    ; Each lane owns two adjacent channels of query g and query g+8.
    %assign _k 0
    %rep 16
        S_LDG_E_64 R64, R10, (_k*64), CTRL_WR(0, 1)
        S_LDG_E_64 R66, R12, (_k*64), CTRL_WR(1, 1)
        S_LDG_E_64 R68, R10, (_k*64+32), CTRL_WR(2, 1)
        S_LDG_E_64 R70, R12, (_k*64+32), CTRL_WR(3, 1)
        S_F32_TO_F16_PACK (96+_k*4), R65, R64, CTRL_WAIT(1, 1)
        S_F32_TO_F16_PACK (97+_k*4), R67, R66, CTRL_WAIT(2, 1)
        S_F32_TO_F16_PACK (98+_k*4), R69, R68, CTRL_WAIT(4, 1)
        S_F32_TO_F16_PACK (99+_k*4), R71, R70, CTRL_WAIT(8, 4)
        %assign _k _k+1
    %endrep
%endmacro
%macro FLASH256 1
KERNEL %1
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R R3, SR_CTAID_Z, CTRL_WR(3, 1)
    S_MOV_C0 R10, 0x160, CTRL_ALU(1)
    S_MOV_C0 R11, 0x164, CTRL_ALU(1)
    S_MOV_C0 R14, 0x168, CTRL_ALU(1)
    S_MOV_C0 R15, 0x16c, CTRL_ALU(1)
    S_MOV_C0 R80, 0x170, CTRL_ALU(1)
    S_MOV_C0 R81, 0x174, CTRL_ALU(1)
    S_MOV_C0 R26, 0x178, CTRL_ALU(1)
    S_MOV_C0 R27, 0x17c, CTRL_ALU(1)
    S_MOV_C0 R22, 0x180, CTRL_ALU(1)
    S_MOV_C0 R23, 0x184, CTRL_ALU(1)
    S_MOV_C0 R6, 0x1a4, CTRL_ALU(1)     ; qwidth
    S_MOV_C0 R7, 0x1a8, CTRL_ALU(1)     ; kvwidth
    S_MOV_C0 R39, 0x1ac, CTRL_ALU(1)    ; position before this batch
    S_MOV_C0 R9, 0x198, CTRL_ALU(4)     ; log2 GQA group size
    S_SHF_R_U32_I R4, R0, 2, CTRL_WAIT(15, 1)
    S_LOP3_I R5, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R5, R5, 1, CTRL_ALU(1)      ; pair column
    S_SHL_I R2, R2, 4, CTRL_ALU(1)      ; tile's first query
    S_SHL_I R3, R3, 6, CTRL_ALU(6)
    S_IADD3_R R39, R39, R2, RZ, CTRL_ALU(1)
    S_IADD3_R R8, R2, R4, RZ, CTRL_ALU(6)
    S_IMAD_R R8, R8, R6, RZ, CTRL_ALU(6)
    S_IMAD_I R8, R1, 256, R8, CTRL_ALU(6)
    S_IADD3_R R32, R8, R5, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R32, 4, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R12, R6, 32, R10, CTRL_ALU(1)
    S_IADD3_R R32, R32, R3, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R22, R32, 4, R22, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R24, R6, 32, R22, CTRL_ALU(1)
    S_IADD3_R R32, R32, R8, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R26, R32, 4, R26, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R28, R6, 64, R26, CTRL_ALU(1)
    S_MOV_R R8, R1, CTRL_ALU(6)
.kh:
    S_ISETP_U32_I CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_BRA .kh_done, PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I R8, R8, 1, CTRL_ALU(1)
    S_IADD3_I R9, R9, -1, RZ, CTRL_ALU(6)
    S_BRA .kh, PRED_PT, CTRL_ALU(5)
.kh_done:
    S_IMAD_I R32, R8, 256, R5, CTRL_ALU(6)
    S_IMAD_R R32, R4, R7, R32, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R14, R32, 2, R14, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R16, R7, 16, R14, CTRL_ALU(1)
    S_SHF_R_U32_I R32, R0, 3, CTRL_ALU(1)
    S_LOP3_I R33, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I R33, R33, 8, R3, CTRL_ALU(6)
    S_IMAD_I R33, R8, 256, R33, CTRL_ALU(6)
    S_IMAD_R R32, R32, R7, R33, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R80, R32, 2, R80, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R82, R7, 8, R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R84, R7, 16, R80, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R86, R7, 24, R80, CTRL_ALU(1)
    S_SHL_I R30, R0, 4, CTRL_ALU(1)
    S_SHF_R_U32_I R31, R0, 4, CTRL_ALU(1)
    S_LOP3_I R32, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R31, R31, 4, CTRL_ALU(6)
    S_IMAD_I R31, R32, 128, R31, CTRL_ALU(6)
    FLASH_LOAD_Q
    S_MOV_R R32, R4, CTRL_ALU(1)
    S_IADD3_I R33, R4, 8, RZ, CTRL_ALU(1)
    S_MOV_R R34, R5, CTRL_ALU(1)
    S_IADD3_I R35, R5, 1, RZ, CTRL_ALU(1)
    S_IADD3_I R36, R5, 8, RZ, CTRL_ALU(1)
    S_IADD3_I R37, R5, 9, RZ, CTRL_ALU(1)
    S_MOV_I R38, 0, CTRL_ALU(1)
    S_MOV_I R40, 0xff800000, CTRL_ALU(1)
    S_MOV_I R41, 0xff800000, CTRL_ALU(1)
    S_MOV_I R42, 0, CTRL_ALU(1)
    S_MOV_I R43, 0, CTRL_ALU(1)
    %assign _i 0
    %rep 32
        S_MOV_I (160+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
.tile:
    ; Stage 16 rows x 64 FP16 values while the warp multiplies Q by K.
    %assign _i 0
    %rep 4
        S_LDG_E_128 (64+4*_i), (80+2*_i), 0, CTRL_WR(_i, 1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 4
        S_STS_128 R30, (_i*512), (64+4*_i), CTRL_RD_WAIT(4, (1 << _i), 1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_MOV_I (48+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_NOP CTRL_WAIT(16, 1)
    %assign _k 0
    %rep 4
        %assign _i 0
        %rep 4
            S_LDG_E (64+4*_i), R14, ((_k+_i)*32), CTRL_WR(_i, 1)
            S_LDG_E (65+4*_i), R14, ((_k+_i)*32+16), CTRL_WR(_i, 1)
            S_LDG_E (66+4*_i), R16, ((_k+_i)*32), CTRL_WR(_i, 1)
            S_LDG_E (67+4*_i), R16, ((_k+_i)*32+16), CTRL_WR(_i, 1)
            %assign _i _i+1
        %endrep
        %assign _i 0
        %rep 4
            S_HMMA_16816_F32 R48, (96+4*(_k+_i)), (64+4*_i), R48, CTRL_WAIT((1<<_i), 4)
            S_HMMA_16816_F32 R52, (96+4*(_k+_i)), (66+4*_i), R52, CTRL_ALU(4)
            %assign _i _i+1
        %endrep
        %assign _k _k+4
    %endrep
    S_ISETP_U32_R CMP_EQ, P4, R38, R39, CTRL_YLD(13)
    S_NOP CTRL_YLD(12)
    %assign _i 0
    %rep 8
        S_FMUL_I (48+_i), (48+_i), 0x3d800000, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_BRA .scores, PRED_NP4, CTRL_ALU(5)
    %assign _i 0
    %rep 8
        S_ISETP_U32_R CMP_GT, P0, (34+(_i>>2)*2+(_i&1)), (32+((_i>>1)&1)), CTRL_YLD(13)
        S_MOV_I (48+_i), 0xff800000, CTRL_ALU(1), PRED_P0
        %assign _i _i+1
    %endrep
.scores:
    ; Softmax statistics are shared by the four lanes of each query row.
    %assign _r 0
    %rep 2
        S_FMAX_R R56, (48+2*_r), (49+2*_r), CTRL_ALU(1)
        S_FMAX_R R57, (52+2*_r), (53+2*_r), CTRL_ALU(6)
        S_FMAX_R R56, R56, R57, CTRL_ALU(6)
        S_SHFL_BFLY R89, R56, 2, CTRL_WR(0, 2)
        S_FMAX_R R90, R56, R89, CTRL_WAIT(1, 6)
        S_SHFL_BFLY R91, R90, 1, CTRL_WR(1, 2)
        S_FMAX_R R56, R90, R91, CTRL_WAIT(2, 6)
        S_FMAX_R R56, R56, (40+_r), CTRL_ALU(6)
        S_FSUB_R R57, (40+_r), R56, CTRL_ALU(1)
        S_MOV_R (40+_r), R56, CTRL_ALU(1)
        %assign _j 0
        %rep 4
            %assign _s (48+2*_r+(_j&1)+(_j>>1)*4)
            S_FSUB_R _s, _s, R56, CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        S_FMUL_I R57, R57, F32_LOG2E, CTRL_ALU(6)
        S_MUFU MUFU_EX2, R58, R57, CTRL_WR(4, 1)
        %assign _j 0
        %rep 4
            %assign _s (48+2*_r+(_j&1)+(_j>>1)*4)
            S_FMUL_I _s, _s, F32_LOG2E, CTRL_ALU(6)
            S_MUFU MUFU_EX2, _s, _s, CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 8
            S_FMUL_R (160+4*_j+2*_r), (160+4*_j+2*_r), R58, CTRL_WAIT((_j==0)*16, 1)
            S_FMUL_R (161+4*_j+2*_r), (161+4*_j+2*_r), R58, CTRL_ALU(1)
            %assign _j _j+1
        %endrep
        S_FADD_R R56, (48+2*_r), (49+2*_r), CTRL_WAIT(3, 1)
        S_FADD_R R57, (52+2*_r), (53+2*_r), CTRL_WAIT(12, 6)
        S_FADD_R R56, R56, R57, CTRL_ALU(6)
        S_SHFL_BFLY R89, R56, 2, CTRL_WR(0, 2)
        S_FADD_R R90, R56, R89, CTRL_WAIT(1, 6)
        S_SHFL_BFLY R91, R90, 1, CTRL_WR(1, 2)
        S_FADD_R R56, R90, R91, CTRL_WAIT(2, 6)
        S_FFMA_R (42+_r), (42+_r), R58, R56, CTRL_ALU(6)
        %assign _r _r+1
    %endrep
    S_F32_TO_F16_PACK R56, R49, R48, CTRL_ALU(1)
    S_F32_TO_F16_PACK R57, R51, R50, CTRL_ALU(1)
    S_F32_TO_F16_PACK R58, R53, R52, CTRL_ALU(1)
    S_F32_TO_F16_PACK R59, R55, R54, CTRL_ALU(6)
    S_BAR_SYNC CTRL_ALU(6)
    %assign _i 0
    %rep 4
        S_LDSM_16_MT88_4 (64+4*_i), R31, (_i*32), CTRL_WR(_i, 1)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_HMMA_16816_F32 (160+4*_i), R56, (64+2*_i), (160+4*_i), CTRL_WAIT(((_i&1)==0) << (_i/2), 4)
        %assign _i _i+1
    %endrep
    S_IMAD_WIDE_U32_I R14, R7, 32, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R16, R7, 32, R16, CTRL_ALU(1)
    %assign _i 0
    %rep 4
        S_IMAD_WIDE_U32_I (80+2*_i), R7, 32, (80+2*_i), CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_IADD3_I R38, R38, 16, RZ, CTRL_ALU(6)
    S_BRA .tile, PRED_NP4, CTRL_ALU(5)
    ; The gate follows its query in the interleaved raw projection.
    S_MUFU MUFU_RCP, R42, R42, CTRL_WR(0, 1)
    S_MUFU MUFU_RCP, R43, R43, CTRL_WR(1, 1)
    S_NOP CTRL_WAIT(3, 1)
    %assign _i 0
    %rep 8
        S_LDG_E_64 R64, R26, (1024+32*_i), CTRL_WR(2, 1)
        S_LDG_E_64 R66, R28, (1024+32*_i), CTRL_WR(3, 1)
        %assign _j 0
        %rep 4
            S_FMUL_I (64+_j), (64+_j), F32_NEG_LOG2E, CTRL_WAIT(((_j&1)==0) << (2+(_j/2)), 6)
            S_MUFU MUFU_EX2, (68+_j), (64+_j), CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 4
            S_FADD_I (68+_j), (68+_j), F32_ONE, CTRL_WAIT(1<<_j, 6)
            S_MUFU MUFU_RCP, (68+_j), (68+_j), CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 4
            S_FMUL_R (68+_j), (68+_j), (42+(_j/2)), CTRL_WAIT(1<<_j, 4)
            S_FMUL_R (68+_j), (68+_j), (160+_i*4+_j), CTRL_ALU(6)
            %assign _j _j+1
        %endrep
        S_STG_E_64 R22, (_i*32), R68, CTRL_RD(5, 1)
        S_STG_E_64 R24, (_i*32), R70, CTRL_RD(5, 1)
        S_NOP CTRL_WAIT(32, 1)
        %assign _i _i+1
    %endrep
    FINISH
%endmacro
FLASH256 k_flash256_half

%ifdef SASS_SM120 ; launched only by the SM120 host path
; Decode with a 256 head dimension, eight heads per KV head and an FP16 cache.
; One CTA takes one KV head and one of 32 key stripes. The eight heads that
; share the cache are the query rows, for two batch rows, so each key is read
; once instead of eight times.
; A stripe owns every 32nd group of 64 keys, whatever the batch or position, so
; a query gives the same bits alone or next to another one.
; k_attn_merge_stripes reduces the records: 256 FP32 values, maximum, sum.
;     c0[0x160] u64 sq_va, c0[0x168] u64 k_cache_va, c0[0x170] u64 v_cache_va
;     c0[0x188] u64 state_va ([+4] = u32 start_pos), c0[0x190] u32 nhead
;     c0[0x194] u32 nkv, c0[0x1a0] u64 records_va, c0[0x1a8] u32 batch
;     grid = (nkv, ceil(batch / 2), FLASH_STRIPES)
%define FLASH_STRIPES 32
%define FLASH_GROUP_KEYS 64
KERNEL k_flash256_decode
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)         ; KV head
    S_S2R R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_S2R R38, SR_CTAID_Z, CTRL_WR(3, 1)        ; stripe
    S_MOV_C0 R10, 0x160, CTRL_ALU(1)
    S_MOV_C0 R11, 0x164, CTRL_ALU(1)
    S_MOV_C0 R14, 0x168, CTRL_ALU(1)
    S_MOV_C0 R15, 0x16c, CTRL_ALU(1)
    S_MOV_C0 R28, 0x170, CTRL_ALU(1)
    S_MOV_C0 R29, 0x174, CTRL_ALU(1)
    S_MOV_C0 R12, 0x188, CTRL_ALU(1)
    S_MOV_C0 R13, 0x18c, CTRL_ALU(1)
    S_MOV_C0 R22, 0x1a0, CTRL_ALU(1)
    S_MOV_C0 R23, 0x1a4, CTRL_ALU(1)
    S_MOV_C0 R6, 0x190, CTRL_ALU(1)
    S_MOV_C0 R7, 0x194, CTRL_ALU(1)
    S_MOV_C0 R9, 0x1a8, CTRL_ALU(6)
    S_LDG_E R39, R12, 4, CTRL_WR(4, 2)          ; start_pos
    S_SHF_R_U32_I R3, R0, 5, CTRL_WAIT(15, 1)   ; warp = value panel
    S_LOP3_I R63, R0, 0x63, LOP3_AND, CTRL_ALU(1) ; 0 for a row's first thread
    S_LOP3_I R0, R0, 31, LOP3_AND, CTRL_ALU(6)  ; lane
    S_SHF_R_U32_I R4, R0, 2, CTRL_ALU(1)
    S_LOP3_I R5, R0, 3, LOP3_AND, CTRL_ALU(1)
    S_SHL_I R2, R2, 1, CTRL_ALU(1)              ; first batch row
    S_IADD3_I R9, R9, -1, RZ, CTRL_ALU(1)
    S_IMAD_I R19, R7, 512, RZ, CTRL_ALU(6)      ; bytes per key row
    S_SHL_I R5, R5, 1, CTRL_ALU(1)              ; pair column
    S_IADD3_I R8, R2, 1, RZ, CTRL_ALU(6)
    S_IMIN_U32_R R8, R8, R9, CTRL_ALU(6)        ; second row, or the first again
    S_IADD3_R R32, R39, R2, RZ, CTRL_WAIT(16, 1) ; query positions
    S_IADD3_R R33, R39, R8, RZ, CTRL_ALU(6)
    S_LOP3_I R39, R33, 0xfffffff0, LOP3_AND, CTRL_ALU(1) ; last tile
    S_IMAD_I R20, R1, 8, R4, CTRL_ALU(6)        ; query head
    S_IMAD_R R56, R2, R6, R20, CTRL_ALU(1)
    S_IMAD_R R57, R8, R6, R20, CTRL_ALU(6)
    S_IMAD_I R58, R56, 256, R5, CTRL_ALU(1)
    S_IMAD_I R59, R57, 256, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R12, R59, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R10, R58, 4, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R24, R57, 33792, R22, CTRL_ALU(1) ; 32 records per head
    S_IMAD_WIDE_U32_I R22, R56, 33792, R22, CTRL_ALU(1)
    S_IMAD_I R58, R38, 1056, RZ, CTRL_ALU(6)
    S_IMAD_I R58, R3, 256, R58, CTRL_ALU(6)
    S_IMAD_I R58, R5, 4, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R22, R58, 1, R22, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R24, R58, 1, R24, CTRL_ALU(1)
    S_IMAD_I R58, R1, 256, R5, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R14, R58, 2, R14, CTRL_ALU(1)
    S_LOP3_I R58, R0, 7, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I R58, R58, 8, RZ, CTRL_ALU(6)
    S_IMAD_I R58, R3, 64, R58, CTRL_ALU(6)
    S_IMAD_I R58, R1, 256, R58, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R28, R58, 2, R28, CTRL_ALU(1)
    S_SHF_R_U32_I R61, R0, 3, CTRL_ALU(1)       ; lane's value row
    S_SHL_I R38, R38, 6, CTRL_ALU(1)            ; stripe's first key
    S_SHL_I R30, R0, 4, CTRL_ALU(1)
    S_SHF_R_U32_I R31, R0, 4, CTRL_ALU(1)
    S_LOP3_I R58, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I R31, R31, 4, CTRL_ALU(6)
    S_IMAD_I R31, R58, 128, R31, CTRL_ALU(6)
    S_IMAD_I R30, R3, 2048, R30, CTRL_ALU(1)    ; 2 KiB value stage per warp
    S_IMAD_I R31, R3, 2048, R31, CTRL_ALU(1)
    S_SHL_I R44, R0, 5, CTRL_ALU(6)             ; lane's score slot
    S_IMAD_I R46, R3, 1024, R44, CTRL_ALU(1)    ; where this warp puts its scores
    S_SHL_I R47, R3, 4, CTRL_ALU(1)             ; warp's first key in a group
    S_MOV_R R34, R5, CTRL_ALU(1)
    S_IADD3_I R35, R5, 1, RZ, CTRL_ALU(1)
    S_IADD3_I R36, R5, 8, RZ, CTRL_ALU(1)
    S_IADD3_I R37, R5, 9, RZ, CTRL_ALU(1)
    ; Finite, so that a tile with every key masked leaves the state as it is.
    S_MOV_I R40, F32_NEG_BIG, CTRL_ALU(1)
    S_MOV_I R41, F32_NEG_BIG, CTRL_ALU(1)
    S_MOV_I R42, 0, CTRL_ALU(1)
    S_MOV_I R43, 0, CTRL_ALU(1)
    %assign _i 0
    %rep 32
        S_MOV_I (160+_i), 0, CTRL_ALU(1)
        %assign _i _i+1
    %endrep
    S_ISETP_U32_R CMP_GT, P5, R38, R39, CTRL_YLD(13)
    S_BRA .last, PRED_P5, CTRL_ALU(5)
    FLASH_LOAD_Q
.group:
    ; No load may pass the last key: stop the rows there. Their scores are masked.
    S_IADD3_R R18, R38, R47, RZ, CTRL_ALU(6)
    S_IADD3_R R20, R18, R4, RZ, CTRL_ALU(6)
    S_IADD3_I R21, R20, 8, RZ, CTRL_ALU(6)
    S_IMIN_U32_R R20, R20, R33, CTRL_ALU(1)
    S_IMIN_U32_R R21, R21, R33, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R R92, R20, R19, R14, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R R94, R21, R19, R14, CTRL_ALU(6)
    FLASH_SCORE
    S_ISETP_U32_R CMP_GE, P4, R18, R39, CTRL_YLD(13)
    S_NOP CTRL_YLD(12)
    %assign _t 0
    %rep 4
        %assign _i 0
        %rep 4
            S_IADD3_I (88+_i), R38, (_t*16+4*_i), R61, CTRL_ALU(1+(_i==3)*5)
            %assign _i _i+1
        %endrep
        %assign _i 0
        %rep 4
            S_IMIN_U32_R (88+_i), (88+_i), R33, CTRL_ALU(1+(_i==3)*5)
            %assign _i _i+1
        %endrep
        %assign _i 0
        %rep 4
            S_IMAD_WIDE_U32_R (80+2*_i), (88+_i), R19, R28, CTRL_WAIT((_t!=0)*(_i==0)*WB120(16), (1+(_i==3)*5))
            %assign _i _i+1
        %endrep
        %assign _i 0
        %rep 4
            S_LDG_E_128 (FLASH_BUF(_t)+4*_i), (80+2*_i), 0, CTRL_WR_RD_WAIT((_t>>1), RB120(4), 0, 1)
            %assign _i _i+1
        %endrep
        %assign _t _t+1
    %endrep
    FLASH_SCALE
    S_BRA .scores, PRED_NP4, CTRL_WAIT(WB120(16), 5)
    %assign _i 0
    %rep 4
        S_IADD3_R (56+_i), R18, (34+_i), RZ, CTRL_ALU(1+(_i==3)*5)
        %assign _i _i+1
    %endrep
    %assign _i 0
    %rep 8
        S_ISETP_U32_R CMP_GT, P0, (56+(_i>>2)*2+(_i&1)), (32+((_i>>1)&1)), CTRL_YLD(13)
        S_MOV_I (48+_i), 0xff800000, CTRL_ALU(1), PRED_P0
        %assign _i _i+1
    %endrep
.scores:
    FLASH_REDUCE
    S_IADD3_I R38, R38, ((FLASH_STRIPES-1)*FLASH_GROUP_KEYS), RZ, CTRL_ALU(6)
    S_ISETP_U32_R CMP_LE, P5, R38, R39, CTRL_YLD(13)
    S_BRA .group, PRED_P5, CTRL_ALU(5)
.last:
    S_ISETP_U32_I CMP_EQ, P5, R63, 0, CTRL_YLD(13)
    S_STG_E R22, 1024, R40, CTRL_ALU(2), PRED_P5
    S_STG_E R22, 1028, R42, CTRL_ALU(2), PRED_P5
    S_STG_E R24, 1024, R41, CTRL_ALU(2), PRED_P5
    S_STG_E R24, 1028, R43, CTRL_ALU(2), PRED_P5
    %assign _i 0
    %rep 8
        S_STG_E_64 R22, (_i*32), (160+4*_i), CTRL_ALU(2)
        S_STG_E_64 R24, (_i*32), (162+4*_i), CTRL_ALU(2)
        %assign _i _i+1
    %endrep
    FINISH

%endif

; A lane owns one score stripe. All eight warps in a head CTA compute identical
; coefficients, then each thread reduces one of the 256 output channels.
KERNEL k_attn_merge_stripes
    S_S2R R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R R3, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0 R4, 0x1a0, CTRL_ALU(1)
    S_MOV_C0 R5, 0x1a4, CTRL_ALU(1)
    S_MOV_C0 R6, 0x178, CTRL_ALU(1)
    S_MOV_C0 R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0 R8, 0x180, CTRL_ALU(1)
    S_MOV_C0 R9, 0x184, CTRL_ALU(1)
    S_MOV_C0 R14, 0x190, CTRL_ALU(6)
    S_LOP3_I R2, R0, 31, LOP3_AND, CTRL_WAIT(1, 1)
    S_IMAD_R R1, R3, R14, R1, CTRL_WAIT(6, 6)
    S_IMAD_WIDE_U32_I R4, R1, 33792, R4, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R10, R2, 1056, R4, CTRL_ALU(6)
    S_LDG_E_64 R16, R10, 1024, CTRL_WR(0, 1)
    S_IMAD_I R12, R1, 512, R0, CTRL_ALU(1)
    S_IMAD_I R13, R1, 256, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R6, R12, 4, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R8, R13, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R4, R0, 4, R4, CTRL_ALU(6)
    S_LDG_E R24, R6, 1024, CTRL_WR(1, 1)
    S_MOV_R R18, R16, CTRL_WAIT(1, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R19, R18, _d, CTRL_WR(2, 4)
        S_FMAX_R R18, R18, R19, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep
    S_FSUB_R R18, R16, R18, CTRL_ALU(6)
    S_FMUL_I R18, R18, F32_LOG2E, CTRL_ALU(6)
    S_MUFU MUFU_EX2, R18, R18, CTRL_WR(2, 4)
    S_FMUL_R R19, R17, R18, CTRL_WAIT(4, 6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY R20, R19, _d, CTRL_WR(2, 4)
        S_FADD_R R19, R19, R20, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep
    S_MUFU MUFU_RCP, R19, R19, CTRL_WR(2, 4)
    S_FMUL_R R18, R18, R19, CTRL_WAIT(4, 6)
    S_FMUL_I R24, R24, F32_NEG_LOG2E, CTRL_WAIT(2, 6)
    S_MUFU MUFU_EX2, R24, R24, CTRL_WR(2, 4)
    S_FADD_I R24, R24, F32_ONE, CTRL_WAIT(4, 6)
    S_MUFU MUFU_RCP, R24, R24, CTRL_WR(2, 4)
    S_MOV_R R25, R24, CTRL_WAIT(4, 4)
    S_MOV_I R26, 0, CTRL_ALU(1)
    S_MOV_I R27, 0, CTRL_ALU(1)
    %assign _part 0
    %rep 8
        %assign _j 0
        %rep 4
            S_LDG_E (28+_j), R4, ((_part+_j)*1056), CTRL_WR(_j, 1)
            %assign _j _j+1
        %endrep
        %assign _j 0
        %rep 4
            S_SHFL_IDX R20, R18, (_part+_j), CTRL_WR(4, 4)
            S_FFMA_R (26+(_j & 1)), (28+_j), R20, (26+(_j & 1)), CTRL_WAIT(16 | (1<<_j), 4)
            %assign _j _j+1
        %endrep
        %assign _part _part+4
    %endrep
    S_FADD_R R26, R26, R27, CTRL_ALU(6)
    S_FMUL_R R26, R26, R25, CTRL_ALU(6)
    S_STG_E R8, 0, R26, CTRL_ALU(4)
    FINISH
