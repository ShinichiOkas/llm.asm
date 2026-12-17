; ============================================================================
; drivers/amd_polaris10/polaris_sdma.inc - M2b: SDMA0 + coherent sysmem (AGP, WC)
;
;   pol_sdma_init   - sdma_v3_0_start (golden regs, ring in VRAM, doorbell or
;                     MMIO wptr) and a WRITE_LINEAR self-test into VRAM
;   pol_sdma_copy   - HAL dma_copy: COPY_LINEAR in <= 0x3fffe0-byte chunks,
;                     FENCE into VRAM, synchronous
;   pol_agp_setup   - MC AGP aperture BASE=BOT=0, so MC address == physical
;                     address for the UEFI pool (GPU VA == PA). AGP accesses
;                     are not snooped, so the loader maps the pool WC for the
;                     CPU: neither side caches it and no flushes are needed.
;                     (A snooped context-0 GART read wrong data; see
;                     PORTING_POLARIS.md, finding 8.)
;   pol_run_m2b     - sysmem->VRAM, VRAM->sysmem and compute->sysmem checks
;
; The SDMA0/1 microcode is already loaded by the SMU (polaris_smu.inc).
; ============================================================================

; --- SDMA v3 registers (oss_3_0_d.h / sh_mask.h, compiled values) ------------
%define mmSDMA0_UCODE_ADDR              0x3400
%define mmSDMA0_CLK_CTRL                0x3403
%define mmSDMA0_CNTL                    0x3404
%define SDMA0_CNTL_ATC_L1_ENABLE        0x00000002
%define SDMA0_CNTL_AUTO_CTXSW_ENABLE    0x00040000
%define mmSDMA0_CHICKEN_BITS            0x3405
%define mmSDMA0_TILING_CONFIG           0x3406
%define mmSDMA0_SEM_WAIT_FAIL_TIMER_CNTL 0x3409
%define mmSDMA0_STATUS_REG              0x340d
%define mmSDMA0_F32_CNTL                0x3412
%define SDMA0_F32_CNTL_HALT             0x00000001
%define mmSDMA0_GFX_RB_CNTL             0x3480
%define SDMA_RB_CNTL_RB_ENABLE          0x00000001
%define SDMA_RB_CNTL_RB_SIZE_MASK       0x0000003e
%define SDMA_RB_CNTL_RPTR_WB_ENABLE     0x00001000
%define mmSDMA0_GFX_RB_BASE             0x3481
%define mmSDMA0_GFX_RB_BASE_HI          0x3482
%define mmSDMA0_GFX_RB_RPTR             0x3483
%define mmSDMA0_GFX_RB_WPTR             0x3484
%define mmSDMA0_GFX_RB_WPTR_POLL_CNTL   0x3485
%define mmSDMA0_GFX_RB_WPTR_POLL_ADDR_HI 0x3486
%define mmSDMA0_GFX_RB_WPTR_POLL_ADDR_LO 0x3487
%define mmSDMA0_GFX_RB_RPTR_ADDR_HI     0x3488
%define mmSDMA0_GFX_RB_RPTR_ADDR_LO     0x3489
%define mmSDMA0_GFX_IB_CNTL             0x348a
%define SDMA_IB_CNTL_IB_ENABLE          0x00000001
%define mmSDMA0_GFX_IB_RPTR             0x348b
%define mmSDMA0_GFX_IB_OFFSET           0x348c
%define mmSDMA0_GFX_DOORBELL            0x3492
%define SDMA_DOORBELL_ENABLE            0x10000000
%define SDMA_DOORBELL_OFFSET_MASK       0x001fffff
%define mmSDMA0_GFX_VIRTUAL_ADDR        0x34a7
%define mmSDMA0_GFX_APE1_CNTL           0x34a8
%define mmSDMA0_RLC0_IB_CNTL            0x350a
%define mmSDMA0_RLC1_IB_CNTL            0x358a
%define mmMC_VM_SYSTEM_APERTURE_DEFAULT_ADDR 0x080f
%define POL_DOORBELL_SDMA0              0x1e0       ; AMDGPU_DOORBELL_sDMA_ENGINE0

; --- SDMA packets (iceland/tonga_sdma_pkt_open.h) ------------------------------
%define SDMA_OP_NOP                     0
%define SDMA_OP_COPY                    1           ; sub-op 0 = COPY_LINEAR
%define SDMA_OP_WRITE                   2           ; sub-op 0 = WRITE_LINEAR
%define SDMA_OP_FENCE                   5
%define POL_SDMA_MAX_COPY               0x3fffe0    ; copy_max_bytes (HW limit)

POL_SDMA_RING_DW equ 1024
POL_SDMA_RING_ORDER equ 10
POL_W_SDMA_RING  equ 0x300000           ; 4 KiB SDMA0 GFX ring
POL_W_SDMA_WB    equ 0x301000           ; +0 rptr wb, +0x10 fence, +0x20 self-test
POL_W_VBUF       equ 0x400000           ; 1 MiB VRAM test buffer

; Coherent sysmem pool, allocated by the loader before ExitBootServices.
POL_SYSPOOL_PAGES equ 8192              ; 32 MiB, mapped WC by build_tables
POL_SYS_SRC      equ 0x000000           ; 1 MiB pattern
POL_SYS_DST      equ 0x100000           ; 1 MiB copy-back
POL_SYS_OUT      equ 0x200000           ; compute output (256 x u32)
POL_M2B_BYTES    equ 0x100000
POL_M2B_BASE     equ 0x2000             ; kernel base for the sysmem dispatch

; ----------------------------------------------------------------------------
; pol_sdma_submit(rsi = packet dwords, ecx = count) - append to the ring,
; NOP-pad to 16 dwords and publish wptr (bytes) by doorbell or MMIO.
; ----------------------------------------------------------------------------
pol_sdma_submit:
    push r15
    mov r15,[pol_mmio]
    mov r8,[pol_work_cpu]
    mov edx,[pol_sdma_wptr]
.cp:
    test ecx,ecx
    jz .pad
    mov eax,[rsi]
    mov [r8+POL_W_SDMA_RING+rdx*4],eax
    add rsi,4
    inc edx
    and edx,POL_SDMA_RING_DW-1
    dec ecx
    jmp .cp
.pad:
    test edx,15
    jz .go
    mov dword [r8+POL_W_SDMA_RING+rdx*4],SDMA_OP_NOP
    inc edx
    and edx,POL_SDMA_RING_DW-1
    jmp .pad
.go:
    mov [pol_sdma_wptr],edx
    call pol_hdp_flush
    shl edx,2
    cmp byte [pol_sdma_db],0
    je .mmio
    mov rax,[pol_db_bar]
    mov [rax+POL_DOORBELL_SDMA0*4],edx
    mfence
    pop r15
    ret
.mmio:
    PWR mmSDMA0_GFX_RB_WPTR,edx
    pop r15
    ret

; rdi = packet cursor -> NOP + FENCE(VRAM wb+0x10, ++seq); ebx = seq
pol_sdma_emit_fence:
    inc dword [pol_sdma_seq]
    mov ebx,[pol_sdma_seq]
    xor eax,eax                         ; NOP (hang workaround, as amdgpu)
    stosd
    mov eax,SDMA_OP_FENCE
    stosd
    mov rax,[pol_work_mc]
    add rax,POL_W_SDMA_WB+0x10
    stosd
    shr rax,32
    stosd
    mov eax,ebx
    stosd
    ret

; ----------------------------------------------------------------------------
; pol_sdma_copy(rdi = dst GPU VA, rsi = src GPU VA, rdx = bytes) -> eax 1 / 0
; GPU VA: VRAM MC address, or a sysmem pool physical address (AGP identity).
; ----------------------------------------------------------------------------
pol_sdma_copy:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    xor eax,eax
    cmp qword [pol_work_cpu],0
    je .out
.batch:
    lea rdi,[pol_sdma_pkt]
    xor ebp,ebp
.chunk:
    test r14,r14
    jz .flush
    cmp ebp,64
    jae .flush
    mov rcx,r14
    cmp rcx,POL_SDMA_MAX_COPY
    jbe .c
    mov ecx,POL_SDMA_MAX_COPY
.c:
    mov eax,SDMA_OP_COPY                ; COPY_LINEAR
    stosd
    mov eax,ecx                         ; byte count
    stosd
    xor eax,eax                         ; no endian swap
    stosd
    mov rax,r13
    stosd
    shr rax,32
    stosd
    mov rax,r12
    stosd
    shr rax,32
    stosd
    add r13,rcx
    add r12,rcx
    sub r14,rcx
    inc ebp
    jmp .chunk
.flush:
    call pol_sdma_emit_fence
    lea rsi,[pol_sdma_pkt]
    mov rcx,rdi
    sub rcx,rsi
    shr ecx,2
    call pol_sdma_submit
    mov rdi,[pol_work_cpu]
    add rdi,POL_W_SDMA_WB+0x10
    mov esi,ebx
    mov edx,2000
    call pol_wait_u32
    test eax,eax
    jz .fail
    test r14,r14
    jnz .batch
    mov eax,1
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Self-test: WRITE_LINEAR 0xDEADBEEF to VRAM wb+0x20 -> eax 1 / 0 (edx = ms)
pol_sdma_selftest:
    push rbx
    push r12
    mov r12d,edx
    mov dword [r14+POL_W_SDMA_WB+0x20],0xcafedead
    lea rdi,[pol_sdma_pkt]
    mov eax,SDMA_OP_WRITE
    stosd
    lea rax,[r13+POL_W_SDMA_WB+0x20]
    stosd
    shr rax,32
    stosd
    mov eax,1                           ; one dword
    stosd
    mov eax,0xdeadbeef
    stosd
    lea rsi,[pol_sdma_pkt]
    mov ecx,5
    call pol_sdma_submit
    lea rdi,[r14+POL_W_SDMA_WB+0x20]
    mov esi,0xdeadbeef
    mov edx,r12d
    call pol_wait_u32
    pop r12
    pop rbx
    ret

; Dump SDMA state on one line
pol_sdma_dump:
    PSHOW k_pol_sf32,mmSDMA0_F32_CNTL
    PSHOW k_pol_sstat,mmSDMA0_STATUS_REG
    PSHOW k_pol_srptr,mmSDMA0_GFX_RB_RPTR
    PSHOW k_pol_swptr,mmSDMA0_GFX_RB_WPTR
    PSHOW k_pol_sdb,mmSDMA0_GFX_DOORBELL
    lea rdi,[k_pol_swb]
    mov esi,[r14+POL_W_SDMA_WB]
    call pol_field
    jmp nl

; ----------------------------------------------------------------------------
; pol_sdma_init (r15 = MMIO, r13/r14 = work MC/CPU) -> eax 1 / 0
; ----------------------------------------------------------------------------
pol_sdma_init:
    ; golden_settings_polaris10_a11 (SDMA0)
    PRD mmSDMA0_CHICKEN_BITS
    and eax,0x036efff8                  ; ~0xfc910007
    or eax,0x00810007
    PWR mmSDMA0_CHICKEN_BITS,eax
    PRD mmSDMA0_CLK_CTRL
    and eax,0x00fff000                  ; ~0xff000fff
    PWR mmSDMA0_CLK_CTRL,eax
%macro POL_IB_GOLDEN 1
    PRD %1
    and eax,0x7ff0feee                  ; ~0x800f0111
    or eax,0x00000100
    PWR %1,eax
%endmacro
    POL_IB_GOLDEN mmSDMA0_GFX_IB_CNTL
    POL_IB_GOLDEN mmSDMA0_RLC0_IB_CNTL
    POL_IB_GOLDEN mmSDMA0_RLC1_IB_CNTL

    ; sdma_v3_0_start: ctx switch off, gfx stop, halt
    PRD mmSDMA0_CNTL
    and eax,~SDMA0_CNTL_AUTO_CTXSW_ENABLE
    or eax,SDMA0_CNTL_ATC_L1_ENABLE
    PWR mmSDMA0_CNTL,eax
    PRD mmSDMA0_GFX_RB_CNTL
    and eax,~SDMA_RB_CNTL_RB_ENABLE
    PWR mmSDMA0_GFX_RB_CNTL,eax
    PRD mmSDMA0_GFX_IB_CNTL
    and eax,~SDMA_IB_CNTL_IB_ENABLE
    PWR mmSDMA0_GFX_IB_CNTL,eax
    PRD mmSDMA0_F32_CNTL
    or eax,SDMA0_F32_CNTL_HALT
    PWR mmSDMA0_F32_CNTL,eax

    ; sdma_v3_0_gfx_resume
    xor ecx,ecx
.vmid:
    mov eax,ecx
    shl eax,4
    PWR mmSRBM_GFX_CNTL,eax
    PWR mmSDMA0_GFX_VIRTUAL_ADDR,0
    PWR mmSDMA0_GFX_APE1_CNTL,0
    inc ecx
    cmp ecx,16
    jb .vmid
    PWR mmSRBM_GFX_CNTL,0
    PRD mmGB_ADDR_CONFIG
    and eax,0x70
    PWR mmSDMA0_TILING_CONFIG,eax
    PWR mmSDMA0_SEM_WAIT_FAIL_TIMER_CNTL,0

    lea rdi,[r14+POL_W_SDMA_RING]
    mov ecx,POL_SDMA_RING_DW+0x400      ; ring + wb page
    xor eax,eax
    rep stosd
    mov dword [pol_sdma_wptr],0
    mov dword [pol_sdma_seq],0
    mov byte [pol_sdma_db],1            ; amdgpu uses the doorbell on VI

    PRD mmSDMA0_GFX_RB_CNTL
    and eax,~SDMA_RB_CNTL_RB_SIZE_MASK
    or eax,POL_SDMA_RING_ORDER << 1
    mov ebx,eax
    PWR mmSDMA0_GFX_RB_CNTL,ebx
    PWR mmSDMA0_GFX_RB_RPTR,0
    PWR mmSDMA0_GFX_RB_WPTR,0
    PWR mmSDMA0_GFX_IB_RPTR,0
    PWR mmSDMA0_GFX_IB_OFFSET,0
    lea rax,[r13+POL_W_SDMA_WB]
    mov rdx,rax
    shr rdx,32
    PWR mmSDMA0_GFX_RB_RPTR_ADDR_HI,edx
    and eax,~3
    PWR mmSDMA0_GFX_RB_RPTR_ADDR_LO,eax
    or ebx,SDMA_RB_CNTL_RPTR_WB_ENABLE
    lea rax,[r13+POL_W_SDMA_RING]
    shr rax,8
    PWR mmSDMA0_GFX_RB_BASE,eax
    shr rax,32
    PWR mmSDMA0_GFX_RB_BASE_HI,eax
    PRD mmSDMA0_GFX_DOORBELL
    and eax,~(SDMA_DOORBELL_OFFSET_MASK|SDMA_DOORBELL_ENABLE)
    or eax,POL_DOORBELL_SDMA0|SDMA_DOORBELL_ENABLE
    PWR mmSDMA0_GFX_DOORBELL,eax
    lea rax,[r13+POL_W_SDMA_WB+8]
    PWR mmSDMA0_GFX_RB_WPTR_POLL_ADDR_LO,eax
    shr rax,32
    PWR mmSDMA0_GFX_RB_WPTR_POLL_ADDR_HI,eax
    PRD mmSDMA0_GFX_RB_WPTR_POLL_CNTL
    and eax,~1
    PWR mmSDMA0_GFX_RB_WPTR_POLL_CNTL,eax
    or ebx,SDMA_RB_CNTL_RB_ENABLE
    PWR mmSDMA0_GFX_RB_CNTL,ebx
    PRD mmSDMA0_GFX_IB_CNTL
    or eax,SDMA_IB_CNTL_IB_ENABLE
    PWR mmSDMA0_GFX_IB_CNTL,eax
    ; unhalt, then enable ring preemption
    PRD mmSDMA0_F32_CNTL
    and eax,~SDMA0_F32_CNTL_HALT
    PWR mmSDMA0_F32_CNTL,eax
    PRD mmSDMA0_CNTL
    or eax,SDMA0_CNTL_AUTO_CTXSW_ENABLE|SDMA0_CNTL_ATC_L1_ENABLE
    PWR mmSDMA0_CNTL,eax
    mov edi,1
    call pol_delay_ms

    ; ring test through the doorbell; fall back to the MMIO wptr
    mov edx,200
    call pol_sdma_selftest
    test eax,eax
    jnz .alive
    lea rdi,[k_pol_sdma_dbfail]
    call puts
    call nl
    call pol_sdma_dump
    PRD mmSDMA0_GFX_DOORBELL
    and eax,~SDMA_DOORBELL_ENABLE
    PWR mmSDMA0_GFX_DOORBELL,eax
    mov byte [pol_sdma_db],0
    mov eax,[pol_sdma_wptr]
    shl eax,2
    PWR mmSDMA0_GFX_RB_WPTR,eax
    lea rdi,[r14+POL_W_SDMA_WB+0x20]
    mov esi,0xdeadbeef
    mov edx,500
    call pol_wait_u32
    test eax,eax
    jnz .alive
    call pol_sdma_dump
    xor eax,eax
    ret
.alive:
    lea rdi,[k_pol_sdma_ok]
    call puts
    lea rdi,[k_pol_sdma_db]
    cmp byte [pol_sdma_db],0
    jne .mode
    lea rdi,[k_pol_sdma_mmio]
.mode:
    call puts
    call nl
    call pol_sdma_dump
    mov eax,1
    ret

; ----------------------------------------------------------------------------
; pol_agp_setup (r15) -> eax 1 / 0. MC [0, pool end] -> system RAM, identity.
; ----------------------------------------------------------------------------
pol_agp_setup:
    PSHOW k_pol_saplo,mmMC_VM_SYSTEM_APERTURE_LOW_ADDR
    PSHOW k_pol_saphi,mmMC_VM_SYSTEM_APERTURE_HIGH_ADDR
    PSHOW k_pol_mxl1,mmMC_VM_MX_L1_TLB_CNTL
    PSHOW k_pol_ctx0,mmVM_CONTEXT0_CNTL
    call nl
    mov rax,[pol_sys_pa]
    test rax,rax
    jz .fail
    add rax,POL_SYSPOOL_PAGES*4096
    cmp rax,[pol_fb_mc]
    ja .fail                            ; pool would alias the FB range
    dec rax
    shr rax,22
    inc eax                             ; one spare 4 MiB unit if TOP is exclusive
    PWR mmMC_VM_AGP_BASE,0
    PWR mmMC_VM_AGP_BOT,0
    PWR mmMC_VM_AGP_TOP,eax
    lea rdi,[k_pol_agpset]
    mov rsi,[pol_sys_pa]
    call pol_field
    PSHOW k_pol_agptop,mmMC_VM_AGP_TOP
    call nl
    mov eax,1
    ret
.fail:
    lea rdi,[k_pol_agpbad]
    mov rsi,[pol_sys_pa]
    call pol_field
    call nl
    xor eax,eax
    ret

; pattern(i) for the sysmem tests
%define POL_PAT(r) imul r,r,-1640531535   ; * 0x9e3779b1

; Fill rdi with POL_M2B_BYTES of pattern
pol_m2b_fill:
    xor ecx,ecx
.f:
    mov eax,ecx
    POL_PAT(eax)
    xor eax,0x5a5a0000
    mov [rdi+rcx*4],eax
    inc ecx
    cmp ecx,POL_M2B_BYTES/4
    jb .f
    ret

; Check rdi against the pattern -> eax = 1 ok; else 0, ebx = index, edx = got
pol_m2b_check:
    xor ecx,ecx
.c:
    mov eax,ecx
    POL_PAT(eax)
    xor eax,0x5a5a0000
    mov edx,[rdi+rcx*4]
    cmp edx,eax
    jne .bad
    inc ecx
    cmp ecx,POL_M2B_BYTES/4
    jb .c
    mov eax,1
    ret
.bad:
    mov ebx,ecx
    xor eax,eax
    ret

; print "<label> idx got" for a failed check (rdi = label)
pol_m2b_report_bad:
    push rdx
    mov esi,ebx
    call pol_field
    lea rdi,[k_pol_got]
    pop rsi
    call pol_field
    jmp nl

; ----------------------------------------------------------------------------
; pol_run_m2b (r15 = MMIO, after pol_run_m2 passed) -> eax 1 / 0
; ----------------------------------------------------------------------------
pol_run_m2b:
    push rbx
    push r12
    push r13
    push r14
    mov r13,[pol_work_mc]
    mov r14,[pol_work_cpu]
    mov dword [pol_step],10
    call pol_sdma_init
    test eax,eax
    jz .err

    ; ---- step 11: CPU writes the 1 MiB pattern into the sysmem pool --------
    mov dword [pol_step],11
    mov rdi,[pol_sys_pa]                ; CPU pattern source (also checked below)
    test rdi,rdi
    jz .err
    call pol_m2b_fill
    mov r12,[pol_sys_pa]

    ; ---- step 12: AGP aperture (pool is WC for the CPU) --------------------
    mov dword [pol_step],12
    wbinvd                              ; drop any WB lines from before the WC remap
    call pol_agp_setup
    test eax,eax
    jz .err

    ; ---- step 13: sysmem -> VRAM ----------------------------------------------
.sys2v:
    mov dword [pol_step],13
    lea rdi,[r14+POL_W_VBUF]
    mov ecx,POL_M2B_BYTES/4
    xor eax,eax
    rep stosd
    call pol_hdp_flush
    lea rdi,[r13+POL_W_VBUF]
    lea rsi,[r12+POL_SYS_SRC]
    mov edx,POL_M2B_BYTES
    call pol_sdma_copy
    test eax,eax
    jz .copy_tmo
    lea rdi,[r14+POL_W_VBUF]
    call pol_m2b_check
    test eax,eax
    jnz .sys2v_ok
    lea rdi,[k_pol_s2v_bad]
    call pol_m2b_report_bad
    jmp .err
.sys2v_ok:
    lea rdi,[k_pol_s2v_ok]
    mov esi,[r14+POL_W_VBUF+4*(POL_M2B_BYTES/4-1)]
    call pol_field
    call nl

    ; ---- step 14: VRAM -> sysmem ----------------------------------------------
    mov dword [pol_step],14
    lea rdi,[r12+POL_SYS_DST]
    mov ecx,POL_M2B_BYTES/4
    xor eax,eax
    rep stosd
    lea rdi,[r12+POL_SYS_DST]
    lea rsi,[r13+POL_W_VBUF]
    mov edx,POL_M2B_BYTES
    call pol_sdma_copy
    test eax,eax
    jz .copy_tmo
    lea rdi,[r12+POL_SYS_DST]
    call pol_m2b_check
    test eax,eax
    jnz .v2sys_ok
    lea rdi,[k_pol_v2s_bad]
    call pol_m2b_report_bad
    jmp .err
.v2sys_ok:
    lea rdi,[k_pol_v2s_ok]
    mov esi,[r12+POL_SYS_DST]
    call pol_field
    call nl

    ; ---- step 15: compute kernel writes straight into sysmem ---------------
    mov dword [pol_step],15
    lea rdi,[r12+POL_SYS_OUT]
    mov ecx,256
    xor eax,eax
    rep stosd
    lea rax,[r12+POL_SYS_OUT]
    mov [r14+POL_W_KARG+0],eax          ; V#.base_lo
    shr rax,32
    mov [r14+POL_W_KARG+4],eax          ; V#.base_hi, stride 0
    mov dword [r14+POL_W_KARG+16],POL_M2B_BASE
    mov dword [r14+POL_W_WB+0x40],0     ; re-arm the RELEASE_MEM fence
    call pol_hdp_flush
    lea rsi,[pol_pm4]
    mov ecx,[pol_pm4_dw]
    call pol_submit_compute
    test eax,eax
    jz .err
    lea rdi,[r14+POL_W_WB+0x40]
    mov esi,POL_FENCE_SEQ
    mov edx,2000
    call pol_wait_u32
    test eax,eax
    jz .cs_tmo
    xor ebx,ebx
.cv:
    lea eax,[rbx+rbx*2+POL_M2B_BASE]
    cmp [r12+POL_SYS_OUT+rbx*4],eax
    jne .cs_bad
    inc ebx
    cmp ebx,256
    jb .cv
    lea rdi,[k_pol_m2b_pass]
    mov esi,[r12+POL_SYS_OUT+255*4]
    call pol_field
    call nl
    mov byte [pol_m2b_ok],1
    mov eax,1
    jmp .out

.cs_bad:
    lea rdi,[k_pol_mis]
    mov esi,ebx
    call pol_field
    lea rdi,[k_pol_got]
    mov esi,[r12+POL_SYS_OUT+rbx*4]
    call pol_field
    call nl
    jmp .err
.cs_tmo:
    lea rdi,[k_pol_tmo]
    call puts
    call nl
    call pol_cp_dump
    jmp .err
.copy_tmo:
    lea rdi,[k_pol_sdma_tmo]
    mov esi,[r14+POL_W_SDMA_WB+0x10]
    call pol_field
    lea rdi,[k_pol_sdma_seq]
    mov esi,[pol_sdma_seq]
    call pol_field
    call nl
    call pol_sdma_dump
.err:
    lea rdi,[k_pol_err]
    mov esi,[pol_step]
    call pol_field
    call nl
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
