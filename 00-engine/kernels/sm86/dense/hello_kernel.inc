; hello_kernel.inc: the proof-of-life SASS kernel, shared by test_hello.asm (Linux,
; NVRM ioctls) and the bare-metal M2 image (baremetal/drivers/nvidia_gb20x/bmb_m2.inc)
; so both launch the same bytes. Needs sass_sm86.inc (and SASS_SM120 for Blackwell).
;
; Hand-assembled NVIDIA Ampere SM86 (GA102) SASS Kernel!
;   cbuf0[0x160] = uint64 out_ptr
;   cbuf0[0x168] = uint32 add_const (0x1000)
; Computes for each thread tid in 0..255:
;   out_ptr[tid] = tid * 3 + add_const
; ============================================================================
align 256
sass_hello_kernel:
    ; R0 = SR_TID.X (write barrier 0)
    S_S2R           R0, SR_TID_X, CTRL_WR(0, 1)
    ; R2 = out_ptr_lo, R3 = out_ptr_hi, R4 = add_const
    S_MOV_C0        R2, 0x160, CTRL_ALU(2)
    S_MOV_C0        R3, 0x164, CTRL_ALU(2)
    S_MOV_C0        R4, 0x168, CTRL_ALU(4)
    ; Wait barrier 0 (R0 ready), compute 64-bit address (R6, R7) = R0 * 4 + (R2, R3)
    S_IMAD_WIDE_U32_I R6, R0, 4, R2, CTRL_WAIT(1, 6)
    ; R5 = R0 * 3 + R4
    S_IMAD_I        R5, R0, 3, R4, CTRL_ALU(6)
    ; Store R5 -> [R6.64]
    S_STG_E         R6, 0, R5, CTRL_ALU(6)
    ; Exit cleanly
    S_EXIT          PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
sass_hello_end:
%define SASS_HELLO_SIZE (sass_hello_end - sass_hello_kernel)
