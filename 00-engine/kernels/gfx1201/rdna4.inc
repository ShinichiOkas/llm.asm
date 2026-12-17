; RDNA4 wave32 (gfx1201). Keep the gfx1100 kernel bodies, scalar/vector
; ALU and DS encoders. Only the ISA and ABI differences live here.
%ifndef RDNA4_INC
%define RDNA4_INC
%include "rdna3.inc"

; Workgroup X arrives in TTMP9, not a system SGPR. Point the descriptor
; at the prologue so the shared kernels can keep using s2.
; GFX12 drops the old DX10_CLAMP / IEEE bits. Preserve the FP mode
; (flush f32 denorms, preserve f16/f64), WGP, MEM_ORDERED and FWD_PROGRESS.
%define R_TTMP9 117
%undef RSRC1_GFX10
%define RSRC1_GFX10(vgprs) (0xE00C0000 | ((((vgprs) + 7) / 8) - 1))
%undef AMD_KD
%macro AMD_KD 6
    RDNA_KD %1, %%entry, %3, %4, %5, %6
%%entry:
    S_SOP1 SOP1_MOV_B32, 2, R_TTMP9
%endmacro

%undef VOP2_MAX_F32
%define VOP2_MAX_F32 0x16

; SMEM op moves to bits 17:13. SBASE is still a register pair.
%unmacro S_LOAD 4
%macro S_LOAD 4
    dd 0xF4000000 | ((%1) << 13) | ((%2) << 6) | ((%3) >> 1)
    dd 0xF8000000 | ((%4) & 0x1FFFFF)
%endmacro

; GLOBAL is a 96-bit instruction. SADDR is in word 0, VDST / VDATA
; in word 1 and VADDR plus a signed 24-bit byte offset in word 2.
%unmacro G_LOADX 5
%macro G_LOADX 5
    dd 0xEE000000 | ((%1) << 14) | (%4)
    dd %2
    dd (((%5) & 0xFFFFFF) << 8) | (%3)
%endmacro

%unmacro G_STOREX 5
%macro G_STOREX 5
    dd 0xEE000000 | ((%1) << 14) | (%4)
    dd (%3) << 23
    dd (((%5) & 0xFFFFFF) << 8) | (%2)
%endmacro

; The shared kernels use full waits only. VM tracks loads here. The
; old LGKM counter covers both SMEM and LDS (including ds_swizzle).
%unmacro S_WAITCNT 3
%macro S_WAITCNT 3
    %if (%2) != WAIT_NONE_EXP
        %error "unsupported gfx1201 export wait"
    %endif
    %if (%1) == 0
        S_SOPP 0x40, 0                  ; s_wait_loadcnt 0
    %elif (%1) != WAIT_NONE_VM
        %error "unsupported gfx1201 partial VM wait"
    %endif
    %if (%3) == 0
        S_SOPP 0x47, 0                  ; s_wait_kmcnt 0
        S_SOPP 0x46, 0                  ; s_wait_dscnt 0
    %elif (%3) != WAIT_NONE_LGKM
        %error "unsupported gfx1201 partial LGKM wait"
    %endif
%endmacro

%unmacro S_BARRIER 0
%macro S_BARRIER 0
    S_SOP1 0x4E, 0, 193                 ; s_barrier_signal -1
    S_SOPP 0x14, -1                     ; s_barrier_wait -1
%endmacro

%endif
