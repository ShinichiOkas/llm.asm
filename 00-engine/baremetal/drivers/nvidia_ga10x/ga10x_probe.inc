; ============================================================================
; gpu/ga102_probe.inc - Live GA102 (RTX 3090) BAR0, Falcon & VBIOS ROM probe
; ============================================================================

; Safe helper: print label rdi + hex qword rsi (never clobbered by say/puts).
field_reg:
    push rsi
    call puts
    pop rax
    jmp hex

%macro show32 2
    mov esi,%2
    lea rdi,[%1]
    call field_reg
%endmacro

%macro show64 2
    mov rsi,%2
    lea rdi,[%1]
    call field_reg
%endmacro

gpu_probe:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    ; Locate any supported Ampere GA10x GPU in pci_list via HAL gpu_match_pci_id
    lea r12,[pci_list]
    mov r13d,[pci_count]
    xor ebx,ebx
.find_gpu:
    cmp ebx,r13d
    jae .no_gpu
    mov eax,[r12+4]
    call gpu_match_pci_id
    test rax,rax
    jnz .found_gpu
    add r12,64
    inc ebx
    jmp .find_gpu
.no_gpu:
    say k_no_gpu
    jmp .done

.found_gpu:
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
    mov rax,[r12+8]             ; BAR0
    mov [gpu_bar0],rax
    mov rax,[r12+16]            ; BAR1
    mov [gpu_bar1],rax
    mov rax,[r12+32]            ; BAR3
    mov [gpu_bar3],rax

    ; Enable PCI Memory Space (bit 1) + Bus Master (bit 2) via ECAM
    mov r15,[gpu_ecam]
    test r15,r15
    jz .bar0_regs
    mov ax,[r15+4]
    or ax,0x0006
    mov [r15+4],ax
    movzx esi,word [r15+4]
    lea rdi,[k_pci_cmd]
    call field_reg
    call nl

.bar0_regs:
    mov r14,[gpu_bar0]
    ; If UEFI GOP framebuffer lives in this GPU's BAR1, snapshot BAR1_BLOCK so
    ; console output can immediately restore physical VRAM access if GSP-RM
    ; rebinds BAR1 during init.
    mov rax,[gpu_pci_record]
    test rax,rax
    jz .no_bar1_watch
    mov eax,[rax]
    cmp eax,[gop_owner]
    jne .no_bar1_watch
    mov eax,[r14+0x00b80f40]
    mov [bar1_saved_vreg],eax
    mov eax,[r14+0x00001704]
    mov [bar1_saved_pbus],eax
    mov dword [bar1_restore_cnt],0
    mov byte [bar1_watch_en],1
.no_bar1_watch:
    show64 k_gpu_bar0,r14
    show64 k_gpu_bar1,[gpu_bar1]
    show64 k_gpu_bar3,[gpu_bar3]
    call nl

    ; Core chip ID & VRAM geometry
    show32 k_pmc0,[r14+0x000000]        ; NV_PMC_BOOT_0
    show32 k_pmc42,[r14+0x000a00]       ; NV_PMC_BOOT_42
    show32 k_fb_range,[r14+0x100c80]    ; NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE
    call nl

    ; WPR2 & VBIOS scratch registers (GA102: WPR2 is 0x1FA824/0x1FA828!)
    show32 k_wpr2_lo,[r14+0x1fa824]     ; NV_PFB_PRI_MMU_WPR2_ADDR_LO
    show32 k_wpr2_hi,[r14+0x1fa828]     ; NV_PFB_PRI_MMU_WPR2_ADDR_HI
    show32 k_scratch14,[r14+0x001438]   ; NV_PBUS_VBIOS_SCRATCH(14)
    call nl

    ; GSP Falcon & RISC-V state (NV_PGSP = 0x110000, NV_FALCON2_GSP = 0x111000)
    show32 k_gsp_cpu,[r14+0x110100]     ; NV_PGSP_FALCON_CPUCTL
    show32 k_gsp_mb0,[r14+0x110040]     ; NV_PGSP_FALCON_MAILBOX0
    show32 k_gsp_rv,[r14+0x111388]      ; NV_PRISCV_RISCV_CPUCTL (GSP)
    show32 k_gsp_bcr,[r14+0x111668]     ; NV_PRISCV_RISCV_BCR_CTRL (GSP)
    call nl

    ; SEC2 Falcon state (NV_PSEC = 0x840000) & PMC enables
    show32 k_sec_cpu,[r14+0x840100]     ; NV_PSEC_FALCON_CPUCTL
    show32 k_sec_mb0,[r14+0x840040]     ; NV_PSEC_FALCON_MAILBOX0
    show32 k_sec_hw,[r14+0x8400f4]      ; NV_PSEC_FALCON_HWCFG2
    show32 k_pmc_en,[r14+0x000200]      ; NV_PMC_ENABLE
    show32 k_pmc_de0,[r14+0x000600]     ; NV_PMC_DEVICE_ENABLE(0)
    show32 k_pmc_de1,[r14+0x000604]     ; NV_PMC_DEVICE_ENABLE(1)
    call nl

%ifdef GPU_TARGET_AD10X
    ; AD10x boards with an external root of trust (ERoT, e.g. the L40S) keep the
    ; VBIOS EEPROM, and the PROM window reads zeros, until the driver asks for it.
    ; NVIDIA's driver does this on every AD102..AD107 before it reads the VBIOS
    ; (open-gpu-kernel-modules 610.43.02, kbifPreOsGlobalErotGrantRequest_AD102).
    ; NV_PBUS_SW_GLOBAL_EROT_GRANT = NV_PBUS_SW_SCRATCH(0): VALID (bit 3) = ERoT
    ; present, REQUEST (bit 4), ALLOW (bit 5) = EEPROM granted. No ERoT, or the
    ; grant already given: nothing is written. Uses r13/r15 (reloaded below).
    mov r15d,[r14+0x001400]
    show32 k_erot,r15d
    test r15d,1 << 3
    jz .erot_done
    test r15d,1 << 5
    jnz .erot_done
    or r15d,1 << 4
    mov [r14+0x001400],r15d
    mov r13d,10000000                   ; ~10 s of BAR0 reads
.erot_wait:
    mov r15d,[r14+0x001400]
    test r15d,1 << 5
    jnz .erot_granted
    pause
    dec r13d
    jnz .erot_wait
    show32 k_erot_timeout,r15d
    jmp .erot_done
.erot_granted:
    show32 k_erot_granted,r15d
.erot_done:
    call nl
%endif

    ; Copy 1 MiB VBIOS ROM via 32-bit UC reads from BAR0 + 0x300000 (NV_PROM_DATA)
    lea rsi,[r14+0x300000]
    lea rbp,[vbios_buf]
    mov rdi,rbp
    mov ecx,262144
.rom_copy:
    mov eax,[rsi]
    mov [rdi],eax
    add rsi,4
    add rdi,4
    dec ecx
    jnz .rom_copy

    show64 k_prom0,[rbp]

    ; Scan 512-byte aligned offsets in rbp (= vbios_buf) for 55 AA + PCIR
    xor ebx,ebx
.scan_rom:
    cmp ebx,1048576-64
    jae .rom_not_found
    cmp word [rbp+rbx],0xaa55
    jne .scan_next
    movzx edx,word [rbp+rbx+24]
    lea eax,[ebx+edx+24]
    cmp eax,1048576
    ja .scan_next
    lea rax,[rbp+rbx]
    cmp dword [rax+rdx],'PCIR'
    je .rom_found
.scan_next:
    add ebx,512
    jmp .scan_rom

.rom_not_found:
    say k_rom_none
    jmp .done

.rom_found:
    mov [vbios_rom_off],rbx
    show64 k_rom_off,rbx
    call nl

    ; Parse real MSI RTX 3090 VBIOS with our pure-NASM vbios_fwsec()!
    lea rdi,[rbp+rbx]
    mov esi,1048576
    sub esi,ebx
    lea rdx,[vbios_out]
    call vbios_fwsec
    test eax,eax
    jz .fwsec_fail

    say k_fwsec_ok
    show64 k_fw_bit,[vbios_out+0]
    show64 k_fw_desc,[vbios_out+8]
    show64 k_fw_img,[vbios_out+16]
    show64 k_fw_dmem,[vbios_out+24]
    show64 k_fw_if,[vbios_out+32]
    call nl
    call ga102_run_fwsec_frts
    test eax,eax
    jz .done
    call ga102_run_m2
    test eax,eax
    jz .done
%ifdef QWEN35_ENGINE
    call ga102_run_qwen35
%else
    call ga102_run_m3
%endif
    jmp .done

.fwsec_fail:
    say k_fwsec_bad
    ; Diagnostic walk of MSI RTX 3090 VBIOS PCI images + BIT header
    xor r12d,r12d
    mov r13d,8
.diag_img:
    mov eax,r12d
    add eax,64
    cmp eax,1048576
    ja .diag_bit
    show32 k_di_off,r12d
    movzx esi,word [rbp+r12]
    lea rdi,[k_di_sig]
    call field_reg
    movzx ebx,word [rbp+r12+24]
    add ebx,r12d
    cmp ebx,1048576-64
    jae .diag_bit
    show32 k_di_pcir,[rbp+rbx]
    movzx esi,word [rbp+rbx+16]
    lea rdi,[k_di_len]
    call field_reg
    movzx esi,byte [rbp+rbx+20]
    lea rdi,[k_di_type]
    call field_reg
    movzx esi,byte [rbp+rbx+21]
    lea rdi,[k_di_last]
    call field_reg
    movzx ecx,word [rbp+rbx+10]
    lea r14,[rbx+rcx+15]
    and r14,-16
    show32 k_di_npde,[rbp+r14]
    movzx esi,word [rbp+r14+4]
    lea rdi,[k_di_nrev]
    call field_reg
    movzx esi,word [rbp+r14+8]
    lea rdi,[k_di_nlen]
    call field_reg
    call nl
    movzx esi,word [rbp+rbx+16]
    cmp dword [rbp+r14],'NPDE'
    jne .diag_step
    movzx esi,word [rbp+r14+8]
.diag_step:
    shl esi,9
    test esi,esi
    jz .diag_bit
    add r12d,esi
    dec r13d
    jnz .diag_img
.diag_bit:
    ; Scan whole 1 MiB for FF B8 'B' 'I' 'T' 00
    xor r12d,r12d
.scan_bit:
    cmp r12d,1048576-16
    jae .done
    cmp word [rbp+r12],0xb8ff
    jne .next_bit
    cmp dword [rbp+r12+2],'BIT'
    jne .next_bit
    show32 k_di_bit,r12d
    movzx esi,word [rbp+r12+6]
    lea rdi,[k_di_bver]
    call field_reg
    movzx esi,byte [rbp+r12+8]
    lea rdi,[k_di_bhdr]
    call field_reg
    movzx esi,byte [rbp+r12+9]
    lea rdi,[k_di_btok]
    call field_reg
    movzx esi,byte [rbp+r12+10]
    lea rdi,[k_di_bcnt]
    call field_reg
    call nl
    ; Dump BIT tokens looking for 0x70 ('p')
    movzx ecx,byte [rbp+r12+8]
    lea r13,[r12+rcx]
    movzx r14d,byte [rbp+r12+9]
    movzx r15d,byte [rbp+r12+10]
.tok_loop:
    test r15d,r15d
    jz .done
    cmp byte [rbp+r13],'p'
    jne .tok_next
    show32 k_di_pver,[rbp+r13]
    show32 k_di_pptr,[rbp+r13+4]
    movzx eax,word [rbp+r13+4]
    show32 k_di_fval,[rbp+rax]
    call nl
.tok_next:
    add r13,r14
    dec r15d
    jmp .tok_loop
.next_bit:
    inc r12d
    jmp .scan_bit
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
