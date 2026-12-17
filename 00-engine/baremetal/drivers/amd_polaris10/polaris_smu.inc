; ============================================================================
; drivers/amd_polaris10/polaris_smu.inc - SMU7 firmware loading for Polaris
;
; Polaris CP/RLC/SDMA microcode RAMs cannot be written by the host (verified
; on hardware: UCODE_ADDR/DATA readback = 0, MEC HEADER_DUMP = DEADBEEF), so
; this is the amdgpu AMDGPU_FW_LOAD_SMU path, translated from
; pm/powerplay/smumgr/{polaris10,smu7}_smumgr.c:
;
;   pol_smu_start        - start the SMC RAM firmware if it is not running
;                          (protection or non-protection mode, SMU_FIRMWARE)
;   pol_smu_load_ucodes  - place RLC/CE/PFP/ME/MEC(+JT)/SDMA0/1 images in
;                          VRAM, publish a SMU_DRAMData_TOC and send
;                          PPSMC_MSG_LoadUcodes, wait for UcodeLoadStatus
;
; All routines need r15 = MMIO, r13 = work MC base, r14 = work CPU base.
; ============================================================================

; --- SMU7 registers / fields (Linux headers, compiled offsets) ---------------
%define mmSMC_IND_ACCESS_CNTL           0x0092
%define SMC_IND_ACCESS_AUTO_INC_11      0x00000800
%define mmSMC_MESSAGE_0                 0x0094
%define mmSMC_RESP_0                    0x0095
%define mmSMC_MSG_ARG_0                 0x00a4
%define ixSMU_STATUS                    0xe0003088
%define SMU_STATUS_SMU_DONE             0x00000001
%define SMU_STATUS_SMU_PASS             0x00000002
%define ixSMU_FIRMWARE                  0xe00030a4
%define SMU_FIRMWARE_SMU_MODE           0x00010000  ; 1 = protection mode
%define SMU_FIRMWARE_SMU_SEL            0x00020000  ; security_hard_key
%define RCU_UC_EVENTS_BOOT_SEQ_DONE     0x00000080
%define RCU_UC_EVENTS_INTERRUPTS_EN     0x00010000
%define FIRMWARE_FLAGS_INTERRUPTS_EN    0x00000001
%define SMC_SYSCON_RST_REG              0x00000001
%define SMC_SYSCON_CK_DISABLE           0x00000001
%define SMU7_FIRMWARE_HEADER_LOCATION   0x20000
%define SMU7_SMC_SIZE                   0x20000
%define SMU74_FWHDR_SOFTREGISTERS       0x30
%define SMU74_SOFTREG_UCODELOADSTATUS   0x6c

; --- PPSMC messages (inc/smu7_ppsmc.h) ----------------------------------------
%define PPSMC_MSG_Test                  0x100
%define PPSMC_MSG_DRV_DRAM_ADDR_HI      0x250
%define PPSMC_MSG_DRV_DRAM_ADDR_LO      0x251
%define PPSMC_MSG_SMU_DRAM_ADDR_HI      0x252
%define PPSMC_MSG_SMU_DRAM_ADDR_LO      0x253
%define PPSMC_MSG_LoadUcodes            0x254

; --- inc/smu_ucode_xfer_vi.h ---------------------------------------------------
%define UCODE_ID_SDMA0                  1
%define UCODE_ID_SDMA1                  2
%define UCODE_ID_CP_CE                  3
%define UCODE_ID_CP_PFP                 4
%define UCODE_ID_CP_ME                  5
%define UCODE_ID_CP_MEC                 6
%define UCODE_ID_CP_MEC_JT1             7
%define UCODE_ID_CP_MEC_JT2             8
%define UCODE_ID_RLC_G                  10
; RLC_G | SDMA0 | SDMA1 | CE | ME | PFP | MEC  (smu7_request_smu_load_fw)
%define POL_FW_TO_LOAD                  0x0000047e
%define SMU_ENTRY_SIZE                  28          ; struct SMU_Entry
%define SMU_TOC_ENTRIES                 8           ; offsetof(SMU_DRAMData_TOC, entry)

; gfx_firmware_header_v1_0 / smc_firmware_header_v1_0
%define FW_HDR_JT_OFFSET                36
%define FW_HDR_JT_SIZE                  40

; Work-window layout for the SMU path (after the M2 area, 1 MiB aligned)
POL_W_FW        equ 0x100000            ; ucode images, 4 KiB aligned each
POL_W_SMUBUF    equ 0x200000            ; smu_buffer: 200 * 4096 bytes
POL_W_TOC       equ 0x2d0000            ; header_buffer (SMU_DRAMData_TOC)

; ----------------------------------------------------------------------------
; edi = SMC address, esi = value
pol_smc_wr:
    PWR mmSMC_IND_INDEX_11,edi
    PWR mmSMC_IND_DATA_11,esi
    ret

; pol_smc_wait(edi = SMC addr, esi = mask, edx = want, ecx = timeout ms)
; -> eax = 1 when (value & mask) == want, 0 on timeout. Last value in [pol_last].
pol_smc_wait:
    push rbx
    push r12
    push r13
    push r14
    push rbp
    mov r12d,edi
    mov r13d,esi
    mov r14d,edx
    mov ebp,ecx
    call net_now_ms
    mov rbx,rax
.poll:
    mov edi,r12d
    call pol_smc_rd
    mov [pol_last],eax
    and eax,r13d
    cmp eax,r14d
    je .ok
    pause
    call net_now_ms
    sub rax,rbx
    cmp rax,rbp
    jb .poll
    xor eax,eax
    jmp .out
.ok:
    mov eax,1
.out:
    pop rbp
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Wait until SMC_RESP_0 != 0 (ecx = timeout ms) -> eax = RESP (0 on timeout)
pol_smc_wait_resp:
    push rbx
    push r12
    mov r12d,ecx
    call net_now_ms
    mov rbx,rax
.poll:
    PRD mmSMC_RESP_0
    and eax,0xffff
    jnz .out
    pause
    call net_now_ms
    sub rax,rbx
    cmp rax,r12
    jb .poll
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

; pol_smc_msg(edi = msg, esi = argument) -> eax = SMC response (1 = OK)
pol_smc_msg:
    push rbx
    push r12
    mov ebx,edi
    mov r12d,esi
    mov ecx,100
    call pol_smc_wait_resp              ; previous message done (ignore timeout)
    PWR mmSMC_MSG_ARG_0,r12d
    PWR mmSMC_RESP_0,0
    PWR mmSMC_MESSAGE_0,ebx
    mov ecx,2000
    call pol_smc_wait_resp
    pop r12
    pop rbx
    ret

; Read-modify-write one bit of an SMC register: edi = addr, esi = mask, edx = 0/1
pol_smc_setbit:
    push rbx
    push r12
    push r13
    mov ebx,edi
    mov r12d,esi
    mov r13d,edx
    call pol_smc_rd
    not r12d
    and eax,r12d
    not r12d
    test r13d,r13d
    jz .w
    or eax,r12d
.w:
    mov edi,ebx
    mov esi,eax
    call pol_smc_wr
    pop r13
    pop r12
    pop rbx
    ret

; Upload the SMC image (rsi = amdgpu smc .bin, edx = its file bytes) to SMC
; SRAM 0x20000 with auto-increment, as smu7_upload_smc_firmware_data.
; The header must describe the file: size_bytes == file bytes, a nonzero
; dword-aligned ucode no larger than the SRAM, inside the file. -> eax = 1 / 0
pol_smc_upload:
    cmp edx,FW_HDR_MIN
    jb .bad
    cmp [rsi+FW_HDR_SIZE_BYTES],edx
    jne .bad
    mov ecx,[rsi+FW_HDR_UCODE_SIZE_BYTES]
    test ecx,ecx
    jz .bad
    test ecx,3
    jnz .bad
    cmp ecx,SMU7_SMC_SIZE
    ja .bad
    mov eax,[rsi+FW_HDR_UCODE_ARRAY_OFFSET]
    cmp eax,FW_HDR_MIN
    jb .bad
    add rax,rcx                         ; 64-bit: no wrap
    cmp rax,rdx
    ja .bad
    mov eax,[rsi+FW_HDR_UCODE_ARRAY_OFFSET]
    add rsi,rax
    shr ecx,2
    PWR mmSMC_IND_INDEX_11,0x20000
    PRD mmSMC_IND_ACCESS_CNTL
    or eax,SMC_IND_ACCESS_AUTO_INC_11
    PWR mmSMC_IND_ACCESS_CNTL,eax
.copy:
    mov eax,[rsi]
    PWR mmSMC_IND_DATA_11,eax
    add rsi,4
    dec ecx
    jnz .copy
    PRD mmSMC_IND_ACCESS_CNTL
    and eax,~SMC_IND_ACCESS_AUTO_INC_11
    PWR mmSMC_IND_ACCESS_CNTL,eax
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

; Pick the SMC image like amdgpu_cgs_get_firmware_info (CHIP_POLARIS10):
; SMU_SEL=1 -> k_smc (P20 kicker) / k2_smc (P30) / smc, SMU_SEL=0 -> smc_sk.
; edi = SMU_FIRMWARE value -> rsi = image, edx = its bytes, rdi = name string
pol_smc_pick:
    test edi,SMU_FIRMWARE_SMU_SEL
    jz .sk
    mov eax,[gpu_pci_id]
    shr eax,16                          ; device id
    xor ecx,ecx
    mov rdx,[gpu_ecam]
    test rdx,rdx
    jz .have_rev
    movzx ecx,byte [rdx+8]              ; revision id
.have_rev:
    cmp eax,0x67df
    jne .dev6fdf
    cmp ecx,0xe3
    je .k
    cmp ecx,0xe4
    je .k
    cmp ecx,0xe5
    je .k
    cmp ecx,0xe7
    je .k
    cmp ecx,0xef
    je .k
    cmp ecx,0xe1
    je .k2
    cmp ecx,0xf7
    je .k2
    jmp .plain
.dev6fdf:
    cmp eax,0x6fdf
    jne .plain
    cmp ecx,0xe7
    je .k
    cmp ecx,0xef
    je .k
    cmp ecx,0xff
    je .k
.plain:
    lea rsi,[pol_fw_smc]
    mov edx,POL_FW_SMC_SIZE
    lea rdi,[k_pol_fw_smc]
    ret
.k:
    lea rsi,[pol_fw_k_smc]
    mov edx,POL_FW_K_SMC_SIZE
    lea rdi,[k_pol_fw_ksmc]
    ret
.k2:
    lea rsi,[pol_fw_k2_smc]
    mov edx,POL_FW_K2_SMC_SIZE
    lea rdi,[k_pol_fw_k2smc]
    ret
.sk:
    lea rsi,[pol_fw_smc_sk]
    mov edx,POL_FW_SMC_SK_SIZE
    lea rdi,[k_pol_fw_smcsk]
    ret

; ----------------------------------------------------------------------------
; pol_smu_start -> eax = 1 ok / 0 fail. polaris10_start_smu (minus AVFS).
; ----------------------------------------------------------------------------
pol_smu_start:
    push rbx
    push r12
    ; smu7_is_smc_ram_running: ck_disable == 0 && SMC_PC_C >= 0x20100
    mov edi,ixSMC_SYSCON_CLOCK_CNTL_0
    call pol_smc_rd
    mov ebx,eax
    mov edi,ixSMC_PC_C
    call pol_smc_rd
    mov r12d,eax
    lea rdi,[k_pol_smc_pc]
    mov esi,r12d
    call pol_field
    lea rdi,[k_pol_smcclk]
    mov esi,ebx
    call pol_field
    mov edi,ixSMU_FIRMWARE
    call pol_smc_rd
    mov [pol_smu_fw],eax
    lea rdi,[k_pol_smufw]
    mov esi,eax
    call pol_field
    call nl
    test ebx,SMC_SYSCON_CK_DISABLE
    jnz .load
    cmp r12d,0x20100
    jb .load
    lea rdi,[k_pol_smc_running]
    call puts
    call nl
    mov eax,1
    jmp .out

.load:
    mov edi,[pol_smu_fw]
    call pol_smc_pick
    mov [pol_smc_img],rsi
    mov [pol_smc_img_len],edx
    call puts                           ; rdi = firmware name
    call nl
    test dword [pol_smu_fw],SMU_FIRMWARE_SMU_MODE
    jnz .protected

    ; --- polaris10_start_smu_in_non_protection_mode ---
    mov edi,ixRCU_UC_EVENTS
    mov esi,RCU_UC_EVENTS_BOOT_SEQ_DONE
    mov edx,RCU_UC_EVENTS_BOOT_SEQ_DONE
    mov ecx,1000
    call pol_smc_wait
    mov edi,ixFIRMWARE_FLAGS
    xor esi,esi
    call pol_smc_wr
    mov edi,ixSMC_SYSCON_RESET_CNTL
    mov esi,SMC_SYSCON_RST_REG
    mov edx,1
    call pol_smc_setbit
    mov rsi,[pol_smc_img]
    mov edx,[pol_smc_img_len]
    call pol_smc_upload
    test eax,eax
    jz .fail
    mov edi,0                           ; smu7_program_jump_on_start: E0 00 80 40
    mov esi,0xe0008040
    call pol_smc_wr
    mov edi,ixSMC_SYSCON_CLOCK_CNTL_0
    mov esi,SMC_SYSCON_CK_DISABLE
    xor edx,edx
    call pol_smc_setbit
    mov edi,ixSMC_SYSCON_RESET_CNTL
    mov esi,SMC_SYSCON_RST_REG
    xor edx,edx
    call pol_smc_setbit
    jmp .wait_fw

.protected:
    ; --- polaris10_start_smu_in_protection_mode ---
    mov edi,ixSMC_SYSCON_RESET_CNTL
    mov esi,SMC_SYSCON_RST_REG
    mov edx,1
    call pol_smc_setbit
    mov rsi,[pol_smc_img]
    mov edx,[pol_smc_img_len]
    call pol_smc_upload
    test eax,eax
    jz .fail
    mov edi,ixSMU_STATUS
    xor esi,esi
    call pol_smc_wr
    mov edi,ixSMC_SYSCON_CLOCK_CNTL_0
    mov esi,SMC_SYSCON_CK_DISABLE
    xor edx,edx
    call pol_smc_setbit
    mov edi,ixSMC_SYSCON_RESET_CNTL
    mov esi,SMC_SYSCON_RST_REG
    xor edx,edx
    call pol_smc_setbit
    mov edi,ixRCU_UC_EVENTS
    mov esi,RCU_UC_EVENTS_INTERRUPTS_EN
    mov edx,RCU_UC_EVENTS_INTERRUPTS_EN
    mov ecx,1000
    call pol_smc_wait
    mov edi,PPSMC_MSG_Test
    mov esi,0x20000
    call pol_smc_msg
    mov edi,ixSMU_STATUS
    mov esi,SMU_STATUS_SMU_DONE
    mov edx,SMU_STATUS_SMU_DONE
    mov ecx,2000
    call pol_smc_wait
    mov edi,ixSMU_STATUS
    call pol_smc_rd
    lea rdi,[k_pol_smustat]
    mov esi,eax
    push rax
    call pol_field
    call nl
    pop rax
    test eax,SMU_STATUS_SMU_PASS
    jz .fail
    mov edi,ixFIRMWARE_FLAGS
    xor esi,esi
    call pol_smc_wr
    mov edi,ixSMC_SYSCON_RESET_CNTL
    mov esi,SMC_SYSCON_RST_REG
    mov edx,1
    call pol_smc_setbit
    mov edi,ixSMC_SYSCON_RESET_CNTL
    mov esi,SMC_SYSCON_RST_REG
    xor edx,edx
    call pol_smc_setbit

.wait_fw:
    mov edi,ixFIRMWARE_FLAGS
    mov esi,FIRMWARE_FLAGS_INTERRUPTS_EN
    mov edx,FIRMWARE_FLAGS_INTERRUPTS_EN
    mov ecx,2000
    call pol_smc_wait
    mov ebx,eax
    mov edi,ixSMC_PC_C
    call pol_smc_rd
    lea rdi,[k_pol_smc_up]
    mov esi,eax
    call pol_field
    lea rdi,[k_pol_fwflags]
    mov esi,[pol_last]
    call pol_field
    call nl
    mov eax,ebx
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; pol_fw_place(rsi = amdgpu .bin, rdx = file bytes) -> rax = MC address of the
; ucode array copied to the next 4 KiB slot of POL_W_FW, 0 if malformed.
; ----------------------------------------------------------------------------
pol_fw_place:
    cmp rdx,44
    jb .bad
    mov eax,[rsi+FW_HDR_SIZE_BYTES]
    cmp rax,rdx
    jne .bad
    mov ecx,[rsi+FW_HDR_UCODE_SIZE_BYTES]
    jecxz .bad
    mov r8d,[rsi+FW_HDR_UCODE_ARRAY_OFFSET]
    lea rax,[r8+rcx]
    cmp rax,rdx
    ja .bad
    mov r9,[pol_fw_cur]                 ; offset inside the work window
    lea rax,[r9+rcx+0xfff]
    and rax,-0x1000
    cmp rax,POL_W_SMUBUF
    ja .bad
    mov [pol_fw_cur],rax
    push rsi
    push rdi
    add rsi,r8
    lea rdi,[r14+r9]
    rep movsb
    pop rdi
    pop rsi
    lea rax,[r13+r9]
    ret
.bad:
    xor eax,eax
    ret

; rdi = SMU_Entry, esi = id, edx = version, rcx = MC address, r8d = bytes,
; r9d = flags
pol_toc_entry:
    mov [rdi+0],si
    mov [rdi+2],dx
    mov rax,rcx
    shr rax,32
    mov [rdi+4],eax
    mov [rdi+8],ecx
    mov dword [rdi+12],0
    mov dword [rdi+16],0
    mov [rdi+20],r8d
    mov [rdi+24],r9w
    mov word [rdi+26],0
    add rdi,SMU_ENTRY_SIZE
    ret

; Macro: place one gfx image and append its TOC entry (size = ucode_size_bytes)
%macro TOC_SIMPLE 4                     ; fw_label, fw_size, ucode_id, flags
    lea rsi,[%1]
    mov edx,%2
    call pol_fw_place
    test rax,rax
    jz .fail
    mov rcx,rax
    lea rsi,[%1]
    mov r8d,[rsi+FW_HDR_UCODE_SIZE_BYTES]
    movzx edx,word [rsi+FW_HDR_UCODE_VERSION]
    mov esi,%3
    mov r9d,%4
    mov rdi,[pol_toc_ptr]
    call pol_toc_entry
    mov [pol_toc_ptr],rdi
    inc dword [r14+POL_W_TOC+4]
%endmacro

; ----------------------------------------------------------------------------
; pol_smu_load_ucodes -> eax = 1 ok / 0 fail (smu7_request_smu_load_fw)
; ----------------------------------------------------------------------------
pol_smu_load_ucodes:
    push rbx
    push r12
    ; soft_regs_start from the SMU74 firmware header in SMC SRAM
    mov edi,SMU7_FIRMWARE_HEADER_LOCATION+SMU74_FWHDR_SOFTREGISTERS
    call pol_smc_rd
    mov ebx,eax
    lea rdi,[k_pol_softregs]
    mov esi,ebx
    call pol_field
    call nl
    test ebx,ebx
    jz .fail
    lea r12d,[rbx+SMU74_SOFTREG_UCODELOADSTATUS]
    mov edi,r12d
    xor esi,esi
    call pol_smc_wr

    ; smu_buffer (scratch for the SMU)
    lea rax,[r13+POL_W_SMUBUF]
    shr rax,32
    mov edi,PPSMC_MSG_SMU_DRAM_ADDR_HI
    mov esi,eax
    call pol_smc_msg
    lea rax,[r13+POL_W_SMUBUF]
    mov edi,PPSMC_MSG_SMU_DRAM_ADDR_LO
    mov esi,eax
    call pol_smc_msg
    lea rdi,[k_pol_smumsg]
    mov esi,eax
    call pol_field
    call nl

    ; images + TOC (order of smu7_request_smu_load_fw)
    mov qword [pol_fw_cur],POL_W_FW
    mov dword [r14+POL_W_TOC+0],1       ; structure_version
    mov dword [r14+POL_W_TOC+4],0       ; num_entries
    lea rax,[r14+POL_W_TOC+SMU_TOC_ENTRIES]
    mov [pol_toc_ptr],rax
    TOC_SIMPLE pol_fw_rlc, POL_FW_RLC_SIZE, UCODE_ID_RLC_G, 1
    TOC_SIMPLE pol_fw_ce,  POL_FW_CE_SIZE,  UCODE_ID_CP_CE, 0
    TOC_SIMPLE pol_fw_pfp, POL_FW_PFP_SIZE, UCODE_ID_CP_PFP, 0
    TOC_SIMPLE pol_fw_me,  POL_FW_ME_SIZE,  UCODE_ID_CP_ME, 0

    ; MEC: ucode array, then the jump table at ALIGN(ucode_size, 4 KiB)
    lea rsi,[pol_fw_mec]
    mov edx,POL_FW_MEC_SIZE
    call pol_fw_place
    test rax,rax
    jz .fail
    mov [pol_mec_mc],rax
    lea rsi,[pol_fw_mec]
    mov ecx,[rsi+FW_HDR_JT_SIZE]
    shl ecx,2
    mov eax,[rsi+FW_HDR_UCODE_SIZE_BYTES]
    add eax,0xfff
    and eax,-0x1000
    mov [pol_mec_jt_off],eax
    mov edx,[rsi+FW_HDR_UCODE_ARRAY_OFFSET]
    mov r8d,[rsi+FW_HDR_JT_OFFSET]
    lea rsi,[rsi+rdx]
    lea rsi,[rsi+r8*4]                  ; JT source
    mov rdi,[pol_mec_mc]
    sub rdi,r13
    add rdi,r14
    add rdi,rax                         ; CPU dst = mec + ALIGN(size)
    mov rax,rdi
    sub rax,r14
    add rax,rcx
    add rax,0xfff
    and rax,-0x1000
    mov [pol_fw_cur],rax                ; fw_offset += ALIGN(jt_size*4)
    rep movsb
    lea rsi,[pol_fw_mec]
    movzx ebx,word [rsi+FW_HDR_UCODE_VERSION]
    ; MEC entry: size = jt_offset * 4, flags = 1
    mov r8d,[rsi+FW_HDR_JT_OFFSET]
    shl r8d,2
    mov rcx,[pol_mec_mc]
    mov esi,UCODE_ID_CP_MEC
    mov edx,ebx
    mov r9d,1
    mov rdi,[pol_toc_ptr]
    call pol_toc_entry
    ; JT1 and JT2 (VI: both point at the MEC1 jump table)
    lea rax,[pol_fw_mec]
    mov r8d,[rax+FW_HDR_JT_SIZE]
    shl r8d,2
    mov rcx,[pol_mec_mc]
    mov eax,[pol_mec_jt_off]
    add rcx,rax
    mov esi,UCODE_ID_CP_MEC_JT1
    mov edx,ebx
    xor r9d,r9d
    push rcx
    push r8
    call pol_toc_entry
    pop r8
    pop rcx
    mov esi,UCODE_ID_CP_MEC_JT2
    mov edx,ebx
    xor r9d,r9d
    call pol_toc_entry
    mov [pol_toc_ptr],rdi
    add dword [r14+POL_W_TOC+4],3

    TOC_SIMPLE pol_fw_sdma,  POL_FW_SDMA_SIZE,  UCODE_ID_SDMA0, 0
    TOC_SIMPLE pol_fw_sdma1, POL_FW_SDMA1_SIZE, UCODE_ID_SDMA1, 0

    call pol_hdp_flush
    lea rdi,[k_pol_toc]
    mov esi,[r14+POL_W_TOC+4]
    call pol_field
    lea rdi,[k_pol_tocmc]
    lea rsi,[r13+POL_W_TOC]
    call pol_field
    call nl

    lea rax,[r13+POL_W_TOC]
    shr rax,32
    mov edi,PPSMC_MSG_DRV_DRAM_ADDR_HI
    mov esi,eax
    call pol_smc_msg
    lea rax,[r13+POL_W_TOC]
    mov edi,PPSMC_MSG_DRV_DRAM_ADDR_LO
    mov esi,eax
    call pol_smc_msg
    mov edi,PPSMC_MSG_LoadUcodes
    mov esi,POL_FW_TO_LOAD
    call pol_smc_msg
    lea rdi,[k_pol_loadmsg]
    mov esi,eax
    call pol_field

    ; smu7_check_fw_load_finish: (UcodeLoadStatus & mask) == mask
    mov edi,r12d
    mov esi,POL_FW_TO_LOAD
    mov edx,POL_FW_TO_LOAD
    mov ecx,3000
    call pol_smc_wait
    mov ebx,eax
    lea rdi,[k_pol_ldstat]
    mov esi,[pol_last]
    call pol_field
    call nl
    mov eax,ebx
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret
