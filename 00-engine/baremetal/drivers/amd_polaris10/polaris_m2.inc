; ============================================================================
; drivers/amd_polaris10/polaris_m2.inc - Bare-metal AMD Polaris (RX 580) driver
;
; Zero Linux, zero amdgpu. The UEFI GOP option ROM has already posted the ASIC
; (memory controller trained, display running), so this driver only has to:
;
;   1. find the GPU, enable MEM+BusMaster, map BAR0 (VRAM) / BAR5 (MMIO)
;   2. read MC_VM_FB_LOCATION + CONFIG_MEMSIZE, prove BAR0 offset == VRAM offset
;   3. direct-load RLC and MEC microcode (amdgpu fw_load_type=0 path)
;   4. program one MEC HQD (ME1 / pipe 0 / queue 0, VMID 0) without KIQ/HWS
;   5. submit PM4 SET_SH_REG + DISPATCH_DIRECT + RELEASE_MEM and run the
;      256-thread gfx803 smoke kernel out[tid] = tid*3 + base  (M2)
;
; Everything the GPU touches lives in VRAM, written by the CPU through BAR0 and
; made visible with an HDP flush, so no GART / page tables are needed for M2.
; VMID 0 with VM_CONTEXT0 off means GPU addresses are raw MC addresses.
; ============================================================================

%include "drivers/amd_polaris10/polaris_regs.inc"

; Work area layout (offsets inside the VRAM window picked by pol_pick_window)
POL_W_RING      equ 0x0000          ; 4 KiB PM4 ring (1024 dwords)
POL_W_EOP       equ 0x2000          ; 2 KiB HQD EOP buffer
POL_W_MQD       equ 0x3000          ; MQD backing page (CP save area)
POL_W_WB        equ 0x4000          ; +0 rptr report, +8 wptr poll, +0x40 fence
POL_W_KARG      equ 0x5000          ; kernarg: V# (16 B) + base (4 B)
POL_W_CODE      equ 0x6000          ; gfx803 machine code (256 B aligned)
POL_W_OUT       equ 0x8000          ; 256 x u32 output
POL_W_SIZE      equ 0x500000        ; + SMU fw/TOC (polaris_smu.inc), SDMA (polaris_sdma.inc)
POL_RING_DW     equ 1024
POL_RING_ORDER  equ 10              ; log2(POL_RING_DW)
POL_EOP_SIZE    equ 8               ; order_base_2(2048/4) - 1
POL_FENCE_SEQ   equ 0xc0ffee01
POL_M2_BASE     equ 0x1000
POL_NOP         equ PACKET3(PACKET3_NOP, 0x3fff)


%macro PRD 1
    mov eax,[r15+(%1)*4]
%endmacro
%macro PWR 2
    mov dword [r15+(%1)*4],%2
%endmacro
%macro PSHOW 2
    mov esi,[r15+(%2)*4]
    lea rdi,[%1]
    call pol_field
%endmacro
%macro PDW 1
    mov eax,%1
    stosd
%endmacro
%macro SH_REG 2                     ; SH_REG first_reg, count
    PDW PACKET3_COMPUTE(PACKET3_SET_SH_REG, %2)
    PDW ((%1) - PACKET3_SET_SH_REG_START)
%endmacro

; rdi = label, rsi = value (printed as hex)
pol_field:
    push rsi
    call puts
    pop rax
    jmp hex

; edi = milliseconds (TSC-based, >= requested)
pol_delay_ms:
    push rbx
    push r12
    mov r12d,edi
    call net_now_ms
    mov rbx,rax
.w:
    pause
    call net_now_ms
    sub rax,rbx
    cmp rax,r12
    jbe .w
    pop r12
    pop rbx
    ret

; Push every CPU write through the HDP write cache into VRAM.
pol_hdp_flush:
    sfence
    PWR mmHDP_MEM_COHERENCY_FLUSH_CNTL,1
    PRD mmHDP_MEM_COHERENCY_FLUSH_CNTL
    ret

; rdi = VRAM byte offset -> eax = dword read through MM_INDEX/MM_DATA
pol_vram_peek:
    mov eax,edi
    or eax,0x80000000
    PWR mmMM_INDEX,eax
    mov rax,rdi
    shr rax,31
    PWR mmMM_INDEX_HI,eax
    PRD mmMM_DATA
    ret

%include "drivers/amd_polaris10/polaris_smu.inc"
%include "drivers/amd_polaris10/polaris_sdma.inc"
%include "drivers/amd_polaris10/polaris_hal.inc"
%include "drivers/amd_polaris10/polaris_m3.inc"

; ----------------------------------------------------------------------------
; pol_fixup_bar_lengths - runs before build_tables. Some board firmware only
; describes the GOP's BAR0 through PciIo.GetBarAttributes, which would leave
; the doorbell and MMIO windows unmapped. Polaris fixes their sizes in silicon
; (BAR2 = 2 MiB doorbells, BAR5 = 256 KiB registers), so fill in the gaps for
; every matched GPU whose BAR is assigned but whose length is unknown.
; ----------------------------------------------------------------------------
pol_fixup_bar_lengths:
    push rbx
    push r12
    push r13
    lea r12,[pci_list]
    lea r13,[bar_lengths]
    mov ebx,[pci_count]
.dev:
    test ebx,ebx
    jz .done
    mov eax,[r12+4]
    call gpu_match_pci_id
    test rax,rax
    jz .next
    cmp qword [r12+24],0
    je .bar5
    cmp qword [r13+24],0
    jne .bar5
    mov qword [r13+24],0x200000
.bar5:
    mov rax,[r12+48]
    test rax,rax
    jz .next
    shr rax,32                  ; BAR5 is a 32-bit BAR
    jnz .next
    cmp qword [r13+48],0
    jne .next
    mov qword [r13+48],0x40000
    lea rdi,[k_pol_fixbar]
    mov eax,[r12]
    mov esi,eax
    call pol_field
    call nl
.next:
    add r12,64
    add r13,64
    dec ebx
    jmp .dev
.done:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; gpu_probe - shell `gpu` command and boot-time entry for the Polaris target
; ----------------------------------------------------------------------------
gpu_probe:
    cmp byte [pol_engines_up],0
    je .first
    ; The SMU, MEC and SDMA run from the work window that M2 rewrites; after a
    ; run (or a timeout) they may still read it. Only a reset makes it safe.
    lea rdi,[k_pol_rerun]
    call puts
    jmp nl
.first:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    lea r12,[pci_list]
    mov r13d,[pci_count]
    xor ebx,ebx
.find:
    cmp ebx,r13d
    jae .none
    mov eax,[r12+4]
    call gpu_match_pci_id
    test rax,rax
    jnz .found
    add r12,64
    inc ebx
    jmp .find
.none:
    lea rdi,[k_pol_none]
    call puts
    jmp .done
.found:
    mov ecx,[r12+4]
    mov [gpu_pci_id],ecx
    lea rsi,[gpu_pci_id_table]
    mov edx,[rax+GPU_PCI_NAME_OFF]
    add rdx,rsi
    mov [gpu_name_ptr],rdx
    mov edx,[rax+GPU_PCI_ARCH_OFF]
    add rdx,rsi
    mov [gpu_arch_ptr],rdx
    mov edx,[rax+GPU_PCI_TDP_OFF]
    add rdx,rsi
    mov [gpu_tdp_ptr],rdx
    mov rdi,[gpu_name_ptr]
    call puts
    call nl

    ; Polaris BARs: 0/1 = 64-bit VRAM, 2/3 = 64-bit doorbells, 4 = IO, 5 = MMIO
    mov rax,[r12+8]
    mov [pol_vram_bar],rax
    mov [gpu_bar1],rax
    mov rax,[r12+24]
    mov [pol_db_bar],rax
    mov [gpu_bar3],rax
    mov rax,[r12+48]
    mov [pol_mmio],rax
    mov [gpu_bar0],rax
    mov eax,ebx
    shl rax,6
    lea rdx,[bar_lengths]
    add rdx,rax
    mov rax,[rdx+8]
    mov [pol_vram_bar_len],rax
    mov rax,[rdx+48]
    mov [pol_mmio_len],rax

    ; PCI COMMAND: Memory Space + Bus Master
    mov rbp,[gpu_ecam]
    test rbp,rbp
    jz .bars
    mov ax,[rbp+4]
    or ax,0x0006
    mov [rbp+4],ax
    movzx esi,word [rbp+4]
    lea rdi,[k_pol_cmd]
    call pol_field
    call nl
.bars:
    lea rdi,[k_pol_vram]
    mov rsi,[pol_vram_bar]
    call pol_field
    lea rdi,[k_pol_len]
    mov rsi,[pol_vram_bar_len]
    call pol_field
    lea rdi,[k_pol_db]
    mov rsi,[pol_db_bar]
    call pol_field
    lea rdi,[k_pol_mmio]
    mov rsi,[pol_mmio]
    call pol_field
    lea rdi,[k_pol_len]
    mov rsi,[pol_mmio_len]
    call pol_field
    call nl

    ; BAR5 must be an assigned, firmware-described (hence identity-mapped UC) window.
    mov r15,[pol_mmio]
    test r15,r15
    jz .no_mmio
    cmp qword [pol_mmio_len],0x40000
    jb .no_mmio
    cmp qword [pol_vram_bar],0
    je .no_mmio
    cmp qword [pol_vram_bar_len],0
    je .no_mmio

    PSHOW k_pol_memsize,mmCONFIG_MEMSIZE
    PSHOW k_pol_fbloc,mmMC_VM_FB_LOCATION
    PSHOW k_pol_gbaddr,mmGB_ADDR_CONFIG
    call nl
    PSHOW k_pol_grbm,mmGRBM_STATUS
    PSHOW k_pol_srbm,mmSRBM_STATUS
    PSHOW k_pol_mec,mmCP_MEC_CNTL
    PSHOW k_pol_rlc,mmRLC_CNTL
    PSHOW k_pol_vmctx0,mmVM_CONTEXT0_CNTL
    call nl
    call pol_query_telemetry
    lea rdi,[k_pol_temp]
    mov esi,[hud_temp_c]
    call pol_field
    call nl

    call pol_run_m2
    test eax,eax
    jz .done
    call pol_run_m2b
    test eax,eax
    jz .done
    call pol_run_m2c
    test eax,eax
    jz .done
    call pol_run_m3
    test eax,eax
    jz .done
    call pol_run_m3b
    jmp .done
.no_mmio:
    lea rdi,[k_pol_nommio]
    call puts
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; pol_query_telemetry - SMC CG_MULT_THERMAL_STATUS.CTF_TEMP -> [hud_temp_c]
; ----------------------------------------------------------------------------
pol_query_telemetry:
    push r15
    mov r15,[pol_mmio]
    test r15,r15
    jz .out
    PWR mmSMC_IND_INDEX_11,ixCG_MULT_THERMAL_STATUS
    PRD mmSMC_IND_DATA_11
    and eax,CTF_TEMP_MASK
    shr eax,CTF_TEMP_SHIFT          ; 9-bit degrees C, clamp like smu7_thermal
    cmp eax,255
    jbe .store
    mov eax,255
.store:
    mov [hud_temp_c],eax
    PRD mmGRBM_STATUS
    shr eax,31                      ; GUI_ACTIVE
    mov [hud_pstate_num],eax
.out:
    pop r15
    ret

; edi = SMC indirect address -> eax (needs r15)
pol_smc_rd:
    PWR mmSMC_IND_INDEX_11,edi
    PRD mmSMC_IND_DATA_11
    ret

; Print CP/RLC/SMC state (r15 = MMIO). Used after bring-up and on timeout.
pol_cp_dump:
    PSHOW k_pol_grbm,mmGRBM_STATUS
    PSHOW k_pol_grbm2,mmGRBM_STATUS2
    PSHOW k_pol_srbm,mmSRBM_STATUS
    PSHOW k_pol_mec,mmCP_MEC_CNTL
    call nl
    PSHOW k_pol_cpcst,mmCP_CPC_STATUS
    PSHOW k_pol_cpcbusy,mmCP_CPC_BUSY_STAT
    PSHOW k_pol_cpcstall,mmCP_CPC_STALLED_STAT1
    PSHOW k_pol_cpfst,mmCP_CPF_STATUS
    PSHOW k_pol_cpfbusy,mmCP_CPF_BUSY_STAT
    call nl
    PSHOW k_pol_rlc,mmRLC_CNTL
    PSHOW k_pol_rlcstat,mmRLC_STAT
    PSHOW k_pol_rlcgpm,mmRLC_GPM_STAT
    PSHOW k_pol_cpsched,mmRLC_CP_SCHEDULERS
    call nl
    ; HEADER_DUMP walks MEC internal state: changing values = ME1 is executing
    lea rdi,[k_pol_hdump]
    call puts
    mov ecx,6
.hd:
    push rcx
    PRD mmCP_MEC_ME1_HEADER_DUMP
    call hex
    mov al,' '
    call emit
    pop rcx
    dec ecx
    jnz .hd
    call nl
    mov edi,ixSMC_PC_C
    call pol_smc_rd
    lea rdi,[k_pol_smcpc]
    mov esi,eax
    call pol_field
    mov edi,ixSMC_PC_C
    call pol_smc_rd
    lea rdi,[k_pol_smcpc2]
    mov esi,eax
    call pol_field
    mov edi,ixFIRMWARE_FLAGS
    call pol_smc_rd
    lea rdi,[k_pol_fwflags]
    mov esi,eax
    call pol_field
    mov edi,ixRCU_UC_EVENTS
    call pol_smc_rd
    lea rdi,[k_pol_rcuev]
    mov esi,eax
    call pol_field
    mov edi,ixSMC_SYSCON_RESET_CNTL
    call pol_smc_rd
    lea rdi,[k_pol_smcrst]
    mov esi,eax
    call pol_field
    mov edi,ixSMC_SYSCON_CLOCK_CNTL_0
    call pol_smc_rd
    lea rdi,[k_pol_smcclk]
    mov esi,eax
    call pol_field
    jmp nl

; ----------------------------------------------------------------------------
; pol_submit_compute(rsi = PM4 dwords (CPU), ecx = count) -> eax = 1 / 0
; Copies into the HQD ring (wrapping with NOP fill) and publishes the new wptr
; through the wptr-poll slot and CP_HQD_PQ_WPTR.
; ----------------------------------------------------------------------------
pol_submit_compute:
    push r15
    push r14
    push rdi
    mov r15,[pol_mmio]
    mov r14,[pol_work_cpu]
    test r14,r14
    jz .bad
    cmp ecx,POL_RING_DW-8
    ja .bad
    ; One submission in flight: wait (2 s at most) until the CP has read
    ; everything up to pol_wptr, so the ring is empty and the copy below can
    ; never overwrite packets it has not fetched yet.
    push rsi
    push rcx
    call net_now_ms
    mov rdi,rax
.drain:
    PWR mmSRBM_GFX_CNTL,SRBM_SEL(1,0,0,0)
    PRD mmCP_HQD_PQ_RPTR
    mov edx,eax
    PWR mmSRBM_GFX_CNTL,0
    and edx,POL_RING_DW-1
    cmp edx,[pol_wptr]
    je .drained
    pause
    push rdi
    call net_now_ms
    pop rdi
    sub rax,rdi
    cmp rax,2000
    jb .drain
    pop rcx
    pop rsi
    jmp .bad
.drained:
    pop rcx
    pop rsi
    mov edx,[pol_wptr]
    lea eax,[edx+ecx]
    cmp eax,POL_RING_DW
    jbe .fits
    ; NOP-fill to the end of the ring and wrap to 0
    lea rdi,[r14+POL_W_RING+rdx*4]
.fill:
    cmp edx,POL_RING_DW
    jae .wrapped
    mov dword [rdi],POL_NOP
    add rdi,4
    inc edx
    jmp .fill
.wrapped:
    xor edx,edx
.fits:
    lea rdi,[r14+POL_W_RING+rdx*4]
    add edx,ecx
    rep movsd
    and edx,POL_RING_DW-1
    mov [pol_wptr],edx
    mov [r14+POL_W_WB+8],edx
    mov dword [r14+POL_W_WB+12],0
    call pol_hdp_flush
    mov rdx,[pol_db_bar]
    mov eax,[pol_wptr]
    mov [rdx+POL_DOORBELL_MEC_RING0*4],eax
    mfence
    mov eax,1
    jmp .out
.bad:
    xor eax,eax
.out:
    pop rdi
    pop r14
    pop r15
    ret

; ----------------------------------------------------------------------------
; pol_wait_u32(rdi = CPU ptr, esi = target, edx = timeout ms) -> eax = 1 / 0
; ----------------------------------------------------------------------------
pol_wait_u32:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13d,esi
    mov r14d,edx
    call net_now_ms
    mov rbx,rax
.poll:
    mov eax,[r12]
    cmp eax,r13d
    je .ok
    pause
    call net_now_ms
    sub rax,rbx
    cmp rax,r14
    jb .poll
    xor eax,eax
    jmp .out
.ok:
    mov eax,1
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; pol_run_m2 - full CP/MEC bring-up and 256-thread smoke dispatch.
; In: r15 = MMIO. Uses r13 = work MC base, r14 = work CPU base.
; ----------------------------------------------------------------------------
pol_run_m2:
    push rbx
    push r12
    push r13
    push r14

    ; ---- step 1: VRAM geometry ---------------------------------------------
    mov dword [pol_step],1
    PRD mmMC_VM_FB_LOCATION
    cmp eax,-1
    je .err
    movzx eax,ax
    shl rax,24
    mov [pol_fb_mc],rax
    PRD mmCONFIG_MEMSIZE
    test eax,eax
    jz .err
    cmp eax,32768
    ja .err
    shl rax,20
    mov [pol_vram_bytes],rax
    mov [m1_usable_fb],rax
    lea rdi,[k_pol_fbmc]
    mov rsi,[pol_fb_mc]
    call pol_field
    lea rdi,[k_pol_vbytes]
    mov rsi,[pol_vram_bytes]
    call pol_field
    call nl

    ; ---- step 2: work window past the GOP scanout buffer -------------------
    mov dword [pol_step],2
    mov rcx,[pol_vram_bar_len]
    cmp rcx,[pol_vram_bytes]
    cmova rcx,[pol_vram_bytes]
    mov rax,[fb]
    sub rax,[pol_vram_bar]
    jc .fb_outside
    cmp rax,rcx
    jae .fb_outside
    add rax,[fb_size]
    add rax,0xffffff
    and rax,-0x1000000
    jmp .w_ok
.fb_outside:
    mov eax,0x1000000
.w_ok:
    lea rdx,[rax+POL_W_SIZE]
    cmp rdx,rcx
    ja .err
    mov [pol_work_off],rax
    mov r14,[pol_vram_bar]
    add r14,rax
    mov r13,[pol_fb_mc]
    add r13,rax
    mov [pol_work_cpu],r14
    mov [pol_work_mc],r13
    ; remaining BAR0 window becomes the VRAM bump allocator
    mov rdx,[pol_fb_mc]
    lea rax,[rax+POL_W_SIZE+0x1fffff]
    and rax,-0x200000
    add rax,rdx
    mov [m2_vram_base],rax
    mov [m2_vram_cur],rax
    add rcx,rdx
    mov [m2_vram_limit],rcx
    lea rdi,[k_pol_work]
    mov rsi,r13
    call pol_field
    lea rdi,[k_pol_workcpu]
    mov rsi,r14
    call pol_field
    call nl

    ; ---- step 3: BAR0 offset must alias the same VRAM offset ----------------
    mov dword [pol_step],3
    mov rdi,r14
    mov ecx,POL_W_SIZE/4
    xor eax,eax
    rep stosd
    mov dword [r14+POL_W_OUT],0x5a17c0de
    call pol_hdp_flush
    mov rdi,[pol_work_off]
    add rdi,POL_W_OUT
    call pol_vram_peek
    cmp eax,0x5a17c0de
    je .alias_ok
    push rax
    lea rdi,[k_pol_alias]
    pop rsi
    call pol_field
    call nl
    jmp .err
.alias_ok:
    ; kernel, kernarg, sentinel output
    lea rsi,[pol_kernel]
    lea rdi,[r14+POL_W_CODE]
    mov ecx,POL_KERNEL_SIZE
    rep movsb
    lea rax,[r13+POL_W_OUT]
    mov [r14+POL_W_KARG+0],eax          ; V#.base_lo
    shr rax,32
    and eax,0xffff                      ; base_hi[15:0], stride 0
    mov [r14+POL_W_KARG+4],eax
    mov dword [r14+POL_W_KARG+8],256*4  ; num_records (bytes, stride 0)
    mov dword [r14+POL_W_KARG+12],0x00027fac ; DST_SEL XYZW, FLOAT, 32
    mov dword [r14+POL_W_KARG+16],POL_M2_BASE
    lea rdi,[r14+POL_W_OUT]
    mov ecx,256
    mov eax,0xdeadbeef
    rep stosd

    ; ---- step 4: SMC RAM firmware (polaris10_start_smu) -------------------
    ; Polaris microcode RAMs are not host-writable: the SMU loads them.
    ; From here on the engines may reference the work window: no second run.
    mov dword [pol_step],4
    mov byte [pol_engines_up],1
    PWR mmGRBM_GFX_INDEX,GRBM_GFX_INDEX_BROADCAST
    call pol_smu_start
    test eax,eax
    jz .err

    ; ---- step 5: SMU LoadUcodes (RLC/CE/PFP/ME/MEC/SDMA), then RLC + MEC up -
    mov dword [pol_step],5
    call pol_smu_load_ucodes
    test eax,eax
    jz .err
    ; gfx_v8_0_rlc_resume without ucode load: stop, reset, CG/PG off, start
    PRD mmRLC_CNTL
    and eax,~RLC_CNTL_ENABLE_F32
    PWR mmRLC_CNTL,eax
    PRD mmGRBM_SOFT_RESET
    or eax,GRBM_SOFT_RESET_RLC
    PWR mmGRBM_SOFT_RESET,eax
    PRD mmGRBM_SOFT_RESET
    mov edi,1
    call pol_delay_ms
    PRD mmGRBM_SOFT_RESET
    and eax,~GRBM_SOFT_RESET_RLC
    PWR mmGRBM_SOFT_RESET,eax
    PRD mmGRBM_SOFT_RESET
    mov edi,1
    call pol_delay_ms
    PRD mmRLC_CGCG_CGLS_CTRL
    and eax,~3
    PWR mmRLC_CGCG_CGLS_CTRL,eax
    PWR mmRLC_PG_CNTL,0
    PRD mmRLC_CNTL
    or eax,RLC_CNTL_ENABLE_F32
    PWR mmRLC_CNTL,eax
    mov edi,1
    call pol_delay_ms
    ; gfx_v8_0_cp_compute_enable(true)
    PWR mmCP_MEC_CNTL,0
    mov edi,2
    call pol_delay_ms
    lea rdi,[k_pol_mecok]
    lea rax,[pol_fw_mec]
    mov esi,[rax+FW_HDR_UCODE_VERSION]
    call pol_field
    call nl

    ; ---- step 6: HQD ME1/pipe0/queue0, VMID 0, doorbell via BAR2 ------------
    mov dword [pol_step],6
    cmp qword [pol_db_bar],0
    je .err
    PRD mmBIF_DOORBELL_APER_EN
    or eax,BIF_DOORBELL_APER_EN_EN
    PWR mmBIF_DOORBELL_APER_EN,eax
    PWR mmSRBM_GFX_CNTL,SRBM_SEL(1,0,0,0)
    lea rax,[r13+POL_W_EOP]
    shr rax,8
    PWR mmCP_HQD_EOP_BASE_ADDR,eax
    shr rax,32
    PWR mmCP_HQD_EOP_BASE_ADDR_HI,eax
    PRD mmCP_HQD_EOP_CONTROL
    and eax,~EOP_CONTROL_EOP_SIZE_MASK
    or eax,POL_EOP_SIZE
    PWR mmCP_HQD_EOP_CONTROL,eax
    PRD mmCP_HQD_ACTIVE
    test al,1
    jz .inactive
    PWR mmCP_HQD_DEQUEUE_REQUEST,1
    mov ebx,100
.deq:
    mov edi,1
    call pol_delay_ms
    PRD mmCP_HQD_ACTIVE
    test al,1
    jz .deq_ok
    dec ebx
    jnz .deq
    PWR mmSRBM_GFX_CNTL,0
    jmp .err
.deq_ok:
    PWR mmCP_HQD_DEQUEUE_REQUEST,0
    PWR mmCP_HQD_PQ_RPTR,0
.inactive:
    lea rax,[r13+POL_W_MQD]
    PWR mmCP_MQD_BASE_ADDR,eax
    shr rax,32
    PWR mmCP_MQD_BASE_ADDR_HI,eax
    PRD mmCP_MQD_CONTROL
    and eax,~MQD_CONTROL_VMID_MASK
    PWR mmCP_MQD_CONTROL,eax
    lea rax,[r13+POL_W_RING]
    shr rax,8
    PWR mmCP_HQD_PQ_BASE,eax
    shr rax,32
    PWR mmCP_HQD_PQ_BASE_HI,eax
    PRD mmCP_HQD_PQ_CONTROL
    and eax,~(PQ_CONTROL_QUEUE_SIZE_MASK|PQ_CONTROL_RPTR_BLOCK_MASK|PQ_CONTROL_UNORD_DISPATCH|PQ_CONTROL_ROQ_PQ_IB_FLIP)
    or eax,(POL_RING_ORDER-1)|(5 << PQ_CONTROL_RPTR_BLOCK_SHIFT)|PQ_CONTROL_PRIV_STATE|PQ_CONTROL_KMD_QUEUE
    PWR mmCP_HQD_PQ_CONTROL,eax
    lea rax,[r13+POL_W_WB]
    PWR mmCP_HQD_PQ_RPTR_REPORT_ADDR,eax
    shr rax,32
    and eax,0xffff
    PWR mmCP_HQD_PQ_RPTR_REPORT_ADDR_HI,eax
    lea rax,[r13+POL_W_WB+8]
    PWR mmCP_HQD_PQ_WPTR_POLL_ADDR,eax
    shr rax,32
    and eax,0xffff
    PWR mmCP_HQD_PQ_WPTR_POLL_ADDR_HI,eax
    ; doorbell: BAR2 dword POL_DOORBELL_MEC_RING0 (amdgpu vi layout)
    PWR mmCP_MEC_DOORBELL_RANGE_LOWER,POL_DOORBELL_KIQ << 2
    PWR mmCP_MEC_DOORBELL_RANGE_UPPER,POL_DOORBELL_MEC_RING7 << 2
    PRD mmCP_HQD_PQ_DOORBELL_CONTROL
    and eax,~(DOORBELL_CONTROL_OFFSET_MASK|DOORBELL_CONTROL_SOURCE|DOORBELL_CONTROL_HIT)
    or eax,(POL_DOORBELL_MEC_RING0 << DOORBELL_CONTROL_OFFSET_SHIFT)|DOORBELL_CONTROL_EN
    PWR mmCP_HQD_PQ_DOORBELL_CONTROL,eax
    PWR mmCP_HQD_PQ_WPTR,0
    PWR mmCP_HQD_VMID,0
    PRD mmCP_HQD_PERSISTENT_STATE
    and eax,~PERSISTENT_PRELOAD_SIZE_MASK
    or eax,0x53 << PERSISTENT_PRELOAD_SIZE_SHIFT
    PWR mmCP_HQD_PERSISTENT_STATE,eax
    ; MQD image in VRAM, as amdgpu gfx_v8_0_mqd_init leaves it: the MEC
    ; firmware reads queue state (CU mask, header, ...) from here.
    lea rdi,[r14+POL_W_MQD]
    mov dword [rdi+MQD_HEADER*4],0xc0310800
    mov dword [rdi+MQD_PIPELINESTAT_ENABLE*4],1
    mov dword [rdi+MQD_STM_SE0*4],0xffffffff
    mov dword [rdi+MQD_STM_SE1*4],0xffffffff
    mov dword [rdi+MQD_STM_SE2*4],0xffffffff
    mov dword [rdi+MQD_STM_SE3*4],0xffffffff
    mov dword [rdi+MQD_MISC_RESERVED*4],3
    mov dword [rdi+POL_MQD_CU_MASK_OFF],0xffffffff
    mov dword [rdi+POL_MQD_CU_MASK_OFF+4],0xffffffff
    lea rax,[r13+POL_W_MQD+POL_MQD_CU_MASK_OFF]
    mov [rdi+MQD_DYN_CU_MASK_ADDR_LO*4],eax
    shr rax,32
    mov [rdi+MQD_DYN_CU_MASK_ADDR_HI*4],eax
    mov ecx,mmCP_MQD_BASE_ADDR
.mqd_copy:
    mov eax,[r15+rcx*4]
    mov [rdi+(MQD_HQD_REGS-mmCP_MQD_BASE_ADDR)*4+rcx*4],eax
    inc ecx
    cmp ecx,POL_HQD_LAST_REG
    jbe .mqd_copy
    mov dword [rdi+MQD_HQD_ACTIVE*4],1
    call pol_hdp_flush
    PWR mmCP_HQD_ACTIVE,1
    PRD mmCP_HQD_ACTIVE
    mov ebx,eax
    PWR mmSRBM_GFX_CNTL,0
    ; doorbell queue: wptr polling off (amdgpu gfx_v8_0 does the same)
    PRD mmCP_PQ_WPTR_POLL_CNTL
    and eax,~CP_PQ_WPTR_POLL_CNTL_EN
    PWR mmCP_PQ_WPTR_POLL_CNTL,eax
    mov dword [pol_wptr],0
    lea rdi,[k_pol_hqdok]
    mov esi,ebx
    call pol_field
    call nl
    call pol_cp_dump
    test bl,1
    jz .err

    ; ---- step 7: PM4 stream -------------------------------------------------
    mov dword [pol_step],7
    ; dispatch: the HAL launch template (4 VGPRs, 24 SGPRs, no LDS, 256x1x1)
    lea rdi,[pol_pm4]
    lea rsi,[r13+POL_W_CODE]
    mov edx,POL_KERNEL_SIZE
    lea rcx,[r13+POL_W_KARG]
    mov r8d,4
    xor r9d,r9d
    call pol_hal_fill_launch
    lea rdi,[rdi+rax*4]
    PDW PACKET3_COMPUTE(PACKET3_RELEASE_MEM,5)
    PDW EOP_TCL1_ACTION_EN|EOP_TC_ACTION_EN|EOP_TC_WB_ACTION_EN|EVENT_TYPE(CACHE_FLUSH_AND_INV_TS_EVENT)|EVENT_INDEX(5)
    PDW DATA_SEL(1)|INT_SEL(0)
    lea rax,[r13+POL_W_WB+0x40]
    stosd
    shr rax,32
    stosd
    PDW POL_FENCE_SEQ
    PDW 0
    lea rcx,[pol_pm4]
    sub rdi,rcx
    mov rcx,rdi
    shr ecx,2
    mov [pol_pm4_dw],ecx
    lea rdi,[k_pol_launch]
    mov esi,ecx
    call pol_field
    call nl
    lea rsi,[pol_pm4]
    mov ecx,[pol_pm4_dw]
    call pol_submit_compute
    test eax,eax
    jz .err

    ; ---- step 8: fence ----------------------------------------------------
    mov dword [pol_step],8
    lea rdi,[r14+POL_W_WB+0x40]
    mov esi,POL_FENCE_SEQ
    mov edx,2000
    call pol_wait_u32
    test eax,eax
    jz .timeout
    lea rdi,[k_pol_fenceok]
    mov esi,[r14+POL_W_WB]
    call pol_field
    call nl

    ; ---- step 9: verify out[tid] == tid*3 + base ----------------------------
    mov dword [pol_step],9
    xor ebx,ebx
.verify:
    lea eax,[rbx+rbx*2+POL_M2_BASE]
    cmp [r14+POL_W_OUT+rbx*4],eax
    jne .mismatch
    inc ebx
    cmp ebx,256
    jb .verify
    lea rdi,[k_pol_pass]
    mov esi,[r14+POL_W_OUT]
    call pol_field
    lea rdi,[k_pol_o255]
    mov esi,[r14+POL_W_OUT+255*4]
    call pol_field
    call nl
    mov eax,1
    jmp .out

.mismatch:
    lea rdi,[k_pol_mis]
    mov esi,ebx
    call pol_field
    lea rdi,[k_pol_got]
    mov esi,[r14+POL_W_OUT+rbx*4]
    call pol_field
    lea rdi,[k_pol_exp]
    lea esi,[rbx+rbx*2+POL_M2_BASE]
    call pol_field
    call nl
    jmp .err

.timeout:
    lea rdi,[k_pol_tmo]
    call puts
    call nl
    call pol_cp_dump
    PWR mmSRBM_GFX_CNTL,SRBM_SEL(1,0,0,0)
    PSHOW k_pol_act,mmCP_HQD_ACTIVE
    PSHOW k_pol_rptr,mmCP_HQD_PQ_RPTR
    PSHOW k_pol_wptr,mmCP_HQD_PQ_WPTR
    PSHOW k_pol_pqc,mmCP_HQD_PQ_CONTROL
    PSHOW k_pol_dbc,mmCP_HQD_PQ_DOORBELL_CONTROL
    PSHOW k_pol_hqderr,mmCP_HQD_ERROR
    PWR mmSRBM_GFX_CNTL,0
    PSHOW k_pol_dbap,mmBIF_DOORBELL_APER_EN
    call nl
    lea rdi,[k_pol_wbr]
    mov esi,[r14+POL_W_WB]
    call pol_field
    lea rdi,[k_pol_fence]
    mov esi,[r14+POL_W_WB+0x40]
    call pol_field
    mov rdi,[pol_work_off]
    add rdi,POL_W_WB+0x40
    call pol_vram_peek
    lea rdi,[k_pol_fmm]
    mov esi,eax
    call pol_field
    lea rdi,[k_pol_o0]
    mov esi,[r14+POL_W_OUT]
    call pol_field
    call nl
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
