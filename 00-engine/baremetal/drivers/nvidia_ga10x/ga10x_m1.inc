; ============================================================================
; gpu/ga102_m1.inc - Pure NASM GA102 (RTX 3090) M1 Full Cold Boot to GSP_INIT_DONE
; ============================================================================
; Register bases & offsets verified 100% against R610 GA102 published headers.

%define NV_PMC_BOOT_0                  0x000000
%define NV_PBUS_VBIOS_SCRATCH_0E       0x001438
%define NV_USABLE_FB_SIZE_IN_MB        0x1183A4
%define NV_PFB_PRI_MMU_WPR2_ADDR_LO    0x1FA824
%define NV_PFB_PRI_MMU_WPR2_ADDR_HI    0x1FA828
%define NV_PFB_PRI_MMU_LOCK_ADDR_LO    0x1FA82C
%define NV_PFB_PRI_MMU_LOCK_ADDR_HI    0x1FA830
%define NV_PDISP_VGA_WORKSPACE_BASE    0x625F04
%define NV_FUSE_OPT_FPF_GSP_UCODE1     0x8241C0
%define NV_FUSE_OPT_FPF_SEC2_UCODE1    0x824140
%define NV_PGSP_QUEUE_HEAD0            0x110C00

; GSP & SEC2 engine bases
%define GSP_FLCN_BASE                  0x110000
%define GSP_RISCV_BASE                 0x111000
%define GSP_FBIF_BASE                  0x110600
%define SEC2_FLCN_BASE                 0x840000
%define SEC2_RISCV_BASE                0x841000
%define SEC2_FBIF_BASE                 0x840600

; Falcon v4 register offsets (relative to FLCN_BASE)
%define FLCN_MAILBOX0                  0x040
%define FLCN_MAILBOX1                  0x044
%define FLCN_OS                        0x080
%define FLCN_RM                        0x084
%define FLCN_HWCFG2                    0x0F4
%define FLCN_CPUCTL                    0x100
%define FLCN_BOOTVEC                   0x104
%define FLCN_DMACTL                    0x10C
%define FLCN_DMATRFBASE                0x110
%define FLCN_DMATRFMOFFS               0x114
%define FLCN_DMATRFCMD                 0x118
%define FLCN_DMATRFFBOFFS              0x11C
%define FLCN_DMATRFBASE1               0x128
%define FLCN_CPUCTL_ALIAS              0x130
%define FLCN_ENGINE                    0x3C0

; FBIF v4 register offsets (relative to FBIF_BASE)
%define FBIF_TRANSCFG0                 0x000
%define FBIF_CTL                       0x024

; Falcon2 / RISC-V register offsets (relative to RISCV_BASE)
%define FLCN2_MOD_SEL                  0x180
%define FLCN2_BROM_CURR_UCODE_ID       0x198
%define FLCN2_BROM_ENGIDMASK           0x19C
%define FLCN2_BROM_PARAADDR0           0x210
%define RISCV_CPUCTL                   0x388
%define RISCV_BCR_CTRL                 0x668

; R610 GSP RPC function / event IDs
%define RPC_FN_SET_SYSTEM_INFO         72
%define RPC_FN_SET_REGISTRY            73
%define RPC_EV_GSP_INIT_DONE           0x1001
%define RPC_EV_LOAD_EXEC_HS_BINARY     0x1027

; ----------------------------------------------------------------------------
; flcn_reset_hw(r14=bar0, r12d=flcn_base) -> eax=1 ok / 0 timeout
; ----------------------------------------------------------------------------
flcn_reset_hw:
    lea rax,[r14+r12]
    mov dword [rax+FLCN_ENGINE],1
    mov ecx,10
.d1:
    mov edx,[rax+FLCN_ENGINE]
    dec ecx
    jnz .d1
    mov dword [rax+FLCN_ENGINE],0
    mov ecx,10
.d2:
    mov edx,[rax+FLCN_ENGINE]
    dec ecx
    jnz .d2
    mov ecx,2000000
.wait_scrub:
    mov edx,[rax+FLCN_HWCFG2]
    test edx,(1<<12)
    jnz .spin_scrub
    mov edx,[rax+FLCN_DMACTL]
    test edx,0x6
    jz .ok
.spin_scrub:
    pause
    dec ecx
    jnz .wait_scrub
    xor eax,eax
    ret
.ok:
    mov eax,1
    ret

; ----------------------------------------------------------------------------
; flcn_reset_falcon(r14=bar0, r12d=flcn_base, r13d=riscv_base) -> eax=1 ok
; ----------------------------------------------------------------------------
flcn_reset_falcon:
    call flcn_reset_hw
    test eax,eax
    jz .fail
    lea rax,[r14+r13]
    mov edx,[rax+RISCV_BCR_CTRL]
    test edx,(1<<4)
    jz .in_falcon
    mov dword [rax+RISCV_BCR_CTRL],0
    mov ecx,2000000
.wait_valid:
    mov edx,[rax+RISCV_BCR_CTRL]
    test edx,1
    jnz .in_falcon
    pause
    dec ecx
    jnz .wait_valid
    xor eax,eax
    ret
.in_falcon:
    mov edx,[r14+NV_PMC_BOOT_0]
    lea rax,[r14+r12]
    mov [rax+FLCN_RM],edx
    mov eax,1
    ret
.fail:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; flcn_reset_riscv(r14=bar0, r12d=flcn_base, r13d=riscv_base) -> eax=1 ok
; ----------------------------------------------------------------------------
flcn_reset_riscv:
    call flcn_reset_hw
    test eax,eax
    jz .fail
    lea rax,[r14+r13]
    mov dword [rax+RISCV_BCR_CTRL],0x111
    mov eax,1
    ret
.fail:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; flcn_dma_xfer(r14=bar0, r12d=flcn_base,
;   edi=dest_off, esi=mem_off, rdx=src_phys_addr, ecx=size_bytes, r8d=dma_cmd)
; ----------------------------------------------------------------------------
flcn_dma_xfer:
    push rbx
    push r9
    lea r9,[r14+r12]
    mov ebx,2000000
.w_init:
    test dword [r9+FLCN_DMATRFCMD],1
    jz .base
    pause
    dec ebx
    jnz .w_init
    jmp .timeout
.base:
    mov rax,rdx
    shr rax,8
    mov [r9+FLCN_DMATRFBASE],eax
    shr rax,32
    and eax,0x1ff
    mov [r9+FLCN_DMATRFBASE1],eax
    xor ebx,ebx
.loop:
    cmp ebx,ecx
    jae .wait_idle
    push rcx
    mov ecx,2000000
.w_nf:
    test dword [r9+FLCN_DMATRFCMD],1
    jz .issue
    pause
    dec ecx
    jnz .w_nf
    pop rcx
    jmp .timeout
.issue:
    pop rcx
    mov [r9+FLCN_DMATRFMOFFS],edi
    mov [r9+FLCN_DMATRFFBOFFS],esi
    mov [r9+FLCN_DMATRFCMD],r8d
    add ebx,256
    add edi,256
    add esi,256
    jmp .loop
.wait_idle:
    mov ebx,2000000
.w_id:
    test dword [r9+FLCN_DMATRFCMD],2
    jnz .ok
    pause
    dec ebx
    jnz .w_id
.timeout:
    xor eax,eax
    pop r9
    pop rbx
    ret
.ok:
    mov eax,1
    pop r9
    pop rbx
    ret

; ----------------------------------------------------------------------------
; flcn_exec_hs(r14=bar0, r12d=flcn_base, r13d=riscv_base, ebp=fbif_base,
;              rdi=hs_params_struct) -> eax=1 ok / 0 fail
; ----------------------------------------------------------------------------
flcn_exec_hs:
    push rbx
    push r15
    mov r15,rdi

    lea rax,[r14+rbp]
    mov edx,[rax+FBIF_CTL]
    or edx,(1<<7)
    mov [rax+FBIF_CTL],edx
    lea rbx,[r14+r12]
    mov dword [rbx+FLCN_DMACTL],0

    mov edx,[rax+FBIF_TRANSCFG0]
    and edx,~0x7
    or edx,0x5
    mov [rax+FBIF_TRANSCFG0],edx

    ; DMA IMEM
    mov edi,[r15+12]
    mov esi,[r15+16]
    mov rdx,[r15+0]
    mov eax,[r15+8]
    add rdx,rax
    mov eax,esi
    sub rdx,rax
    mov ecx,[r15+20]
    mov r8d,0x0614
    call flcn_dma_xfer
    test eax,eax
    jz .fail

    ; DMA DMEM
    mov edi,[r15+28]
    xor esi,esi
    mov rdx,[r15+0]
    mov eax,[r15+24]
    add rdx,rax
    mov r8d,0x0600
    mov eax,[r15+32]
    cmp eax,0xffffffff
    je .dma_dmem
    or r8d,(1<<16)
    mov esi,eax
    sub rdx,rax
.dma_dmem:
    mov ecx,[r15+36]
    call flcn_dma_xfer
    test eax,eax
    jz .fail

    ; BROM/PKC params
    lea rax,[r14+r13]
    mov edx,[r15+40]
    mov [rax+FLCN2_BROM_PARAADDR0],edx
    mov edx,[r15+44]
    mov [rax+FLCN2_BROM_ENGIDMASK],edx
    mov edx,[r15+48]
    and edx,0xff
    mov [rax+FLCN2_BROM_CURR_UCODE_ID],edx
    mov dword [rax+FLCN2_MOD_SEL],1

    ; BOOTVEC
    lea rbx,[r14+r12]
    mov edx,[r15+16]
    mov [rbx+FLCN_BOOTVEC],edx

    ; Optional MAILBOX0/1
    cmp dword [r15+52],0
    je .start_cpu
    mov edx,[r15+56]
    mov [rbx+FLCN_MAILBOX0],edx
    mov edx,[r15+60]
    mov [rbx+FLCN_MAILBOX1],edx

.start_cpu:
    mov edx,[rbx+FLCN_CPUCTL]
    test edx,(1<<6)
    jz .start_direct
    mov dword [rbx+FLCN_CPUCTL_ALIAS],2
    jmp .wait_halt
.start_direct:
    mov dword [rbx+FLCN_CPUCTL],2

.wait_halt:
    mov ecx,40000000
.poll_h:
    mov edx,[rbx+FLCN_CPUCTL]
    test edx,(1<<4)
    jnz .halted
    pause
    dec ecx
    jnz .poll_h
    xor eax,eax
    jmp .out

.halted:
    cmp dword [r15+52],0
    je .ok
    mov edx,[rbx+FLCN_MAILBOX0]
    mov [r15+56],edx
    mov edx,[rbx+FLCN_MAILBOX1]
    mov [r15+60],edx
.ok:
    mov eax,1
.out:
    pop r15
    pop rbx
    ret
.fail:
    xor eax,eax
    jmp .out

; ----------------------------------------------------------------------------
; gsp_send_rpc(rdi=body, rsi=body_len, edx=function, ecx=peer_linked) -> eax=1 ok
; Uses gsp_tx_seq & gsp_rpc_seq, pushes onto CMD queue, rings GSP doorbell!
; ----------------------------------------------------------------------------
gsp_send_rpc:
    push rbx
    push r12
    mov r12d,ecx                        ; peer_linked (0 before statq, 1 after)
    mov ecx,edx                         ; function
    mov rdx,rsi                         ; body_len
    mov rsi,rdi                         ; body
    lea rdi,[gsp_tx_wire]
    mov r8d,[gsp_tx_seq]
    mov r9d,[gsp_rpc_seq]
    call rpc_wire
    test rax,rax
    jz .bad
    inc dword [gsp_tx_seq]
    inc dword [gsp_rpc_seq]
    mov rcx,rax                         ; padded wire bytes
    lea rdx,[gsp_tx_wire]
    lea rdi,[gsp_mq_buf+0x1000]         ; CMD queue
    xor esi,esi                         ; peer = 0 before statq links
    test r12d,r12d
    jz .do_push
    lea rsi,[gsp_mq_buf+0x41000]        ; STATUS queue as peer
.do_push:
    call queue_push
    test eax,eax
    jz .bad
    mfence
    mov rax,[gpu_bar0]
    mov dword [rax+NV_PGSP_QUEUE_HEAD0],0
    mov eax,1
    jmp .out
.bad:
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; ga102_run_fwsec_frts() -> full M1 cold boot: FWSEC-FRTS + BooterLoad + GSP_INIT_DONE!
; ----------------------------------------------------------------------------
ga102_run_fwsec_frts:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r14,[gpu_bar0]

    ; === M1a: Compute WPR2/FRTS layout & execute FWSEC-FRTS on GSP ===
    mov eax,[r14+NV_USABLE_FB_SIZE_IN_MB]
    shl rax,20
    mov [m1_usable_fb],rax
    show64 k_m1_fb,rax

    mov eax,[r14+NV_PDISP_VGA_WORKSPACE_BASE]
    xor edx,edx
    test eax,(1<<3)
    jz .no_vga
    and eax,~0xff
    mov rdx,rax
    shl rdx,8
.no_vga:
    mov [m1_vga_ws],rdx
    show64 k_m1_vga,rdx

    ; GA10x does NOT use GA100's MMU_LOCK for WPR2 placement (WPR2 goes at the top of usable FB)
    mov qword [m1_mmu_lock],0

    ; Exact R610 WPR2 layout via verified wpr_layout()
    lea rsi,[wpr_in]
    mov rax,[m1_usable_fb]
    mov [rsi+0],rax
    mov rax,[m1_vga_ws]
    mov [rsi+8],rax
    mov rax,[m1_mmu_lock]
    mov [rsi+16],rax
    mov qword [rsi+24],0                ; end_margin = 0
    mov qword [rsi+32],GSPRM_BOOT_SIZE  ; 24576 B bootloader
    mov rax,[fw_ranges+8]               ; 84226048 B .fwimage
    mov [rsi+40],rax
    mov rdi,[m1_usable_fb]
    call gsp_fw_heap_size               ; R610 heap size; keeps rsi
    mov [rsi+48],rax
    mov qword [rsi+56],0x100000         ; 1 MiB non-WPR heap
    lea rdi,[wpr_out]
    call wpr_layout
    test eax,eax
    jz .err_wpr
    mov rax,[wpr_out+16]                ; frtsOffset
    mov [m1_frts_off],rax
    show64 k_m1_frts,rax
    call nl

    ; Parse FALCON_UCODE_DESC_V3 from MSI RTX 3090 VBIOS
    lea rbp,[vbios_buf]
    add rbp,[vbios_rom_off]
    mov rax,[vbios_out+8]
    lea rbx,[rbp+rax]

    movzx esi,byte [rbx+38]
    lea rdi,[k_m1_uid]
    call field_reg
    movzx esi,word [rbx+36]
    lea rdi,[k_m1_emask]
    call field_reg
    movzx esi,word [rbx+40]
    lea rdi,[k_m1_sver]
    call field_reg
    movzx esi,byte [rbx+39]
    lea rdi,[k_m1_scnt]
    call field_reg

    ; Read GSP fuse version & choose RSA-3K signature
    movzx eax,byte [rbx+38]
    dec eax
    cmp eax,16
    jae .err_fuse
    shl eax,2
    mov edx,[r14+NV_FUSE_OPT_FPF_GSP_UCODE1+rax]
    xor ecx,ecx
    test edx,edx
    jz .fuse_ready
    bsr ecx,edx
    inc ecx
.fuse_ready:
    mov [m1_fuse_ver],rcx
    show32 k_m1_fuse,ecx

    mov ecx,[m1_fuse_ver]
    mov eax,1
    shl eax,cl
    movzx edx,word [rbx+40]
    test eax,edx
    jz .err_sig
    xor esi,esi
.sig_scan:
    mov r8d,eax
    and r8d,edx
    test r8d,1
    jnz .sig_found
    test edx,1
    jz .sig_shift
    add esi,384
.sig_shift:
    shr edx,1
    shr eax,1
    jmp .sig_scan
.sig_found:
    mov [m1_sig_off],rsi
    show32 k_m1_soff,esi
    call nl

    ; Copy FWSEC image to fwsec_dma_buf
    mov ecx,[rbx+4]
    add ecx,255
    and ecx,-256
    cmp ecx,262144
    ja .err_size
    lea rdi,[fwsec_dma_buf]
    push rcx
    xor eax,eax
    shr ecx,3
    rep stosq
    pop rcx
    lea rdi,[fwsec_dma_buf]
    mov rax,[vbios_out+16]
    lea rsi,[rbp+rax]
    mov ecx,[rbx+4]
    rep movsb

    ; Patch DMEM mapper for FRTS
    lea rdi,[fwsec_dma_buf]
    mov eax,[rbx+20]
    add rdi,rax
    mov esi,[rbx+32]
    mov edx,[rbx+12]
    mov rcx,[m1_frts_off]
    call fwsec_frts
    test eax,eax
    jz .err_patch

    ; Patch 384B RSA-3K signature
    lea rdi,[fwsec_dma_buf]
    mov eax,[rbx+20]
    add rdi,rax
    mov eax,[rbx+8]
    add rdi,rax
    lea rsi,[rbx+44]
    add rsi,[m1_sig_off]
    mov ecx,384/8
    rep movsq

    ; Reset GSP to Falcon & run FWSEC-FRTS
    mov r12d,GSP_FLCN_BASE
    mov r13d,GSP_RISCV_BASE
    mov ebp,GSP_FBIF_BASE
    call flcn_reset_falcon
    test eax,eax
    jz .err_rst

    lea rdi,[m1_hs_params]
    lea rax,[fwsec_dma_buf]
    mov [rdi+0],rax
    mov dword [rdi+8],0
    mov eax,[rbx+16]
    mov [rdi+12],eax
    mov eax,[rbx+24]
    mov [rdi+16],eax
    mov eax,[rbx+20]
    mov [rdi+20],eax
    mov [rdi+24],eax
    mov eax,[rbx+28]
    mov [rdi+28],eax
    mov dword [rdi+32],0xffffffff
    mov eax,[rbx+32]
    mov [rdi+36],eax
    mov eax,[rbx+8]
    mov [rdi+40],eax
    movzx eax,word [rbx+36]
    mov [rdi+44],eax
    movzx eax,byte [rbx+38]
    mov [rdi+48],eax
    mov dword [rdi+52],1
    mov dword [rdi+56],0
    mov dword [rdi+60],0
    call flcn_exec_hs
    test eax,eax
    jz .err_exec

    say k_m1_frts_done
    show32 k_m1_mb0,[m1_hs_params+56]
    show32 k_scratch14,[r14+NV_PBUS_VBIOS_SCRATCH_0E]
    show32 k_wpr2_lo,[r14+NV_PFB_PRI_MMU_WPR2_ADDR_LO]
    show32 k_wpr2_hi,[r14+NV_PFB_PRI_MMU_WPR2_ADDR_HI]
    call nl

    ; === M1b: Build 20,563-frame Radix3 + Queues + LibosArgs + WprMeta + BooterLoad ===
    ; 1. Build 20,563-frame Radix3 of GSP.DAT .fwimage (reuse frame_alloc & fw_tables!)
    mov r12,[payloads+16]
    add r12,[fw_ranges+0]
    lea r13,[fw_frames]
    mov ebx,[fw_frame_count]
    cmp ebx,20563
    je .radix_build
.radix_copy:
    call frame_alloc
    test rax,rax
    jz .err_rx
    mov [r13+rbx*8],rax
    mov rdi,rax
    mov rsi,rbx
    shl rsi,12
    add rsi,r12
    mov ecx,512
    rep movsq
    inc ebx
    mov [fw_frame_count],ebx
    cmp ebx,20563
    jb .radix_copy
.radix_build:
    lea rdi,[fw_tables]
    mov esi,43*4096
    mov rdx,rdi
    mov rcx,r13
    mov r8d,20563
    call radix3_build
    cmp eax,43*4096
    jne .err_rx

    ; Copy .fwsignature_ga10x into 4K-aligned gsp_sig_buf
    mov rsi,[payloads+16]
    add rsi,[fw_ranges+32]
    mov rcx,[fw_ranges+40]
    cmp rcx,16384
    ja .err_rx
    lea rdi,[gsp_sig_buf]
    rep movsb

    lea rax,[fw_tables]
    show64 k_m1_radix_ok,rax
    show64 k_m1_sig_sz,[fw_ranges+40]
    call nl

    ; 2. Initialize 516 KiB Message Queue shared memory (page table + CMDQ + STATQ)
    lea rdi,[gsp_mq_buf]
    xor eax,eax
    mov ecx,(129*4096)/8
    rep stosq
    lea rdi,[gsp_mq_buf]
    mov rax,rdi
    mov ecx,129
.mq_pt:
    mov [rdi],rax
    add rdi,8
    add rax,4096
    dec ecx
    jnz .mq_pt
    lea rdi,[gsp_mq_buf+0x1000]
    call queue_init

    ; Zero all LIBOS3 log buffers + rmStateMonitor + CrashCat + NotifyOp and fill full PTE arrays!
    lea rdi,[gsp_log_init]
    xor eax,eax
    mov ecx,(4*65536 + 2*262144 + 5*4096)/8
    rep stosq
    lea rdi,[gsp_log_init]
    mov ecx,16
    call m1_fill_log_ptes
    lea rdi,[gsp_log_intr]
    mov ecx,64
    call m1_fill_log_ptes
    lea rdi,[gsp_log_rm]
    mov ecx,64
    call m1_fill_log_ptes
    lea rdi,[gsp_log_mnoc]
    mov ecx,16
    call m1_fill_log_ptes
    lea rdi,[gsp_log_dbg]
    mov ecx,16
    call m1_fill_log_ptes
    lea rdi,[gsp_log_root]
    mov ecx,1
    call m1_fill_log_ptes
    lea rdi,[gsp_log_rmon]
    mov ecx,1
    call m1_fill_log_ptes
    lea rdi,[gsp_log_krnl]
    mov ecx,16
    call m1_fill_log_ptes

    ; 3. Populate GSP_ARGUMENTS_CACHED (152 bytes) with bDmemStack=1 & rmStateMonitorBufferArgs
    lea rdi,[gsp_args_cached]
    lea rsi,[gsp_mq_buf]
    lea rdx,[gsp_zero8]
    call cached_args
    mov byte [gsp_args_cached+80],1     ; bDmemStack = NV_TRUE
    lea rax,[gsp_rm_mon_buf]
    mov [gsp_args_cached+120],rax       ; rmStateMonitorBufferArgs.pa
    mov qword [gsp_args_cached+128],4096 ; rmStateMonitorBufferArgs.size

    ; 4. Populate LibosMemoryRegionInitArgument table: all LIBOS3 logs + RMARGS
    lea rdi,[gsp_libos_args]
    xor eax,eax
    mov ecx,4096/8
    rep stosq

    lea rdi,[gsp_libos_args+0*32]
    lea rsi,[k_tag_loginit]
    lea rdx,[gsp_log_init]
    mov ecx,65536
    call libos_region

    lea rdi,[gsp_libos_args+1*32]
    lea rsi,[k_tag_logintr]
    lea rdx,[gsp_log_intr]
    mov ecx,262144
    call libos_region

    lea rdi,[gsp_libos_args+2*32]
    lea rsi,[k_tag_logrm]
    lea rdx,[gsp_log_rm]
    mov ecx,262144
    call libos_region

    lea rdi,[gsp_libos_args+3*32]
    lea rsi,[k_tag_logmnoc]
    lea rdx,[gsp_log_mnoc]
    mov ecx,65536
    call libos_region

    lea rdi,[gsp_libos_args+4*32]
    lea rsi,[k_tag_logdbg]
    lea rdx,[gsp_log_dbg]
    mov ecx,65536
    call libos_region

    lea rdi,[gsp_libos_args+5*32]
    lea rsi,[k_tag_logroot]
    lea rdx,[gsp_log_root]
    mov ecx,4096
    call libos_region

    lea rdi,[gsp_libos_args+6*32]
    lea rsi,[k_tag_logrmon]
    lea rdx,[gsp_log_rmon]
    mov ecx,4096
    call libos_region

    lea rdi,[gsp_libos_args+7*32]
    lea rsi,[k_tag_logkrnl]
    lea rdx,[gsp_log_krnl]
    mov ecx,65536
    call libos_region

    lea rdi,[gsp_libos_args+8*32]
    lea rsi,[k_tag_rmargs]
    lea rdx,[gsp_args_cached]
    mov ecx,4096
    call libos_region

    ; 5. Populate GspFwWprMeta (256 bytes) via verified wpr_meta()
    lea rdi,[gsp_wpr_pack]
    lea rax,[fw_tables]
    mov [rdi+0*8],rax                   ; sysmemAddrOfRadix3Elf
    mov rax,[fw_ranges+8]
    mov [rdi+1*8],rax                   ; sizeOfRadix3Elf
    lea rax,[ga102_gsp_rm_boot_img]
    mov [rdi+2*8],rax                   ; sysmemAddrOfBootloader
    mov qword [rdi+3*8],GSPRM_BOOT_SIZE ; sizeOfBootloader
    mov qword [rdi+4*8],GSPRM_BOOT_CODE_OFF
    mov qword [rdi+5*8],GSPRM_BOOT_DATA_OFF
    mov qword [rdi+6*8],GSPRM_BOOT_MANIFEST_OFF
    lea rax,[gsp_sig_buf]
    mov [rdi+7*8],rax                   ; sysmemAddrOfSignature
    mov rax,[fw_ranges+40]
    mov [rdi+8*8],rax                   ; sizeOfSignature
    mov rax,[wpr_out+7*8]               ; nonWprHeapOffset (= gspFwRsvdStart)
    mov [rdi+9*8],rax                   ; gspFwRsvdStart
    mov [rdi+10*8],rax                  ; nonWprHeapOffset
    mov qword [rdi+11*8],0x100000       ; nonWprHeapSize
    mov rax,[wpr_out+6*8]
    mov [rdi+12*8],rax                  ; gspFwWprStart
    mov rax,[wpr_out+5*8]
    mov [rdi+13*8],rax                  ; gspFwHeapOffset
    mov rdx,[wpr_out+4*8]
    sub rdx,rax
    and rdx,-0x100000                   ; R610: ALIGN_DOWN(gspFwOffset - heapOffset, 1 MiB)
    mov [rdi+14*8],rdx                  ; gspFwHeapSize
    mov rax,[wpr_out+4*8]
    mov [rdi+15*8],rax                  ; gspFwOffset
    mov rax,[wpr_out+3*8]
    mov [rdi+16*8],rax                  ; bootBinOffset
    mov rax,[wpr_out+2*8]
    mov [rdi+17*8],rax                  ; frtsOffset
    mov qword [rdi+18*8],0x100000       ; frtsSize
    mov rax,[wpr_out+1*8]
    mov [rdi+19*8],rax                  ; gspFwWprEnd
    mov rax,[m1_usable_fb]
    mov [rdi+20*8],rax                  ; fbSize
    mov rax,[wpr_out+0*8]
    mov [rdi+21*8],rax                  ; vgaWorkspaceOffset
    mov rdx,[m1_usable_fb]
    sub rdx,rax
    mov [rdi+22*8],rdx                  ; vgaWorkspaceSize
    mov byte [rdi+23*8],0               ; flags = 0 (no clock boost needed for cold boot)

    lea rsi,[gsp_wpr_pack]
    lea rdi,[gsp_wpr_meta]
    call wpr_meta

    lea rax,[gsp_wpr_meta]
    show64 k_m1_wpr_pa,rax
    show64 k_m1_wpr_st,[wpr_out+6*8]
    show64 k_m1_wpr_en,[wpr_out+1*8]
    call nl

    ; Program PTIMER to wall-clock epoch (~Dec 2026 in ns: TIME_1 first, TIME_0 triggers load!)
    mov dword [r14+0x9410],0x18EC9C56
    mov dword [r14+0x9400],0xE55A0000

    ; Program GA102 Sysmem Flush Buffer (NV_PFB_NISO_FLUSH_SYSMEM_ADDR / HI = pa >> 8)!
    ; Required by GSP-RM kmemsysAssertSysmemFlushBufferValid_GA100 before GSP_INIT_DONE!
    lea rax,[gsp_crashcat_buf]
    shr rax,8
    mov [r14+0x100c10],eax
    shr rax,32
    and eax,0x7f
    mov [r14+0x100c40],eax

    ; 6. Reset GSP into RISC-V & program LibosInitArgs PA into GSP MAILBOX0/1
    mov r12d,GSP_FLCN_BASE
    mov r13d,GSP_RISCV_BASE
    call flcn_reset_riscv
    test eax,eax
    jz .err_grv

    mfence
    lea rax,[gsp_libos_args]
    mov [r14+GSP_FLCN_BASE+FLCN_MAILBOX0],eax
    shr rax,32
    mov [r14+GSP_FLCN_BASE+FLCN_MAILBOX1],eax

    ; 7. Prepare BooterLoad in fwsec_dma_buf + patch SEC2 RSA-3K signature
    lea rdi,[fwsec_dma_buf]
    xor eax,eax
    mov ecx,65536/8
    rep stosq
    lea rdi,[fwsec_dma_buf]
    lea rsi,[ga102_booter_load_img]
    mov ecx,BOOTER_LOAD_SIZE
    rep movsb

    ; Read SEC2 fuse version: NV_FUSE_OPT_FPF_SEC2_UCODE1 + 4*(UCODE_ID - 1)
    mov edx,[r14+NV_FUSE_OPT_FPF_SEC2_UCODE1+4*(BOOTER_LOAD_UCODE_ID-1)]
    xor ecx,ecx
    test edx,edx
    jz .sec_fuse_ok
    bsr ecx,edx
    inc ecx
.sec_fuse_ok:
    ; sigIndex = numSigs - 1 - fuseVer
    mov ebx,BOOTER_LOAD_NUM_SIGS-1
    sub ebx,ecx
    show32 k_m1_bl_fuse,ecx
    show32 k_m1_bl_sidx,ebx
    call nl

    lea rdi,[fwsec_dma_buf+BOOTER_LOAD_PATCH_LOC]
    imul eax,ebx,BOOTER_LOAD_SIG_SIZE
    lea rsi,[ga102_booter_load_sigs]
    add rsi,rax
    mov ecx,BOOTER_LOAD_SIG_SIZE/8
    rep movsq

    ; 8. Reset SEC2 to Falcon & execute BooterLoad with MAILBOX0/1 = pa(gsp_wpr_meta)!
    mov r12d,SEC2_FLCN_BASE
    mov r13d,SEC2_RISCV_BASE
    mov ebp,SEC2_FBIF_BASE
    call flcn_reset_falcon
    test eax,eax
    jz .err_sec

    lea rdi,[m1_hs_params]
    lea rax,[fwsec_dma_buf]
    mov [rdi+0],rax
    mov dword [rdi+8],BOOTER_LOAD_CODE_OFF
    mov dword [rdi+12],0                ; imemPa = 0
    mov dword [rdi+16],BOOTER_LOAD_CODE_OFF ; imemVa = appCodeOffset
    mov dword [rdi+20],BOOTER_LOAD_IMEM_SIZE
    mov dword [rdi+24],BOOTER_LOAD_DATA_OFF
    mov dword [rdi+28],0                ; dmemPa = 0
    mov dword [rdi+32],0xffffffff       ; dmemVa = INVALID
    mov dword [rdi+36],BOOTER_LOAD_DMEM_SIZE
    mov dword [rdi+40],BOOTER_LOAD_SIG_DMEM
    mov dword [rdi+44],BOOTER_LOAD_ENG_MASK
    mov dword [rdi+48],BOOTER_LOAD_UCODE_ID
    mov dword [rdi+52],1                ; write/read MB0/MB1
    lea rax,[gsp_wpr_meta]
    mov [rdi+56],eax                    ; MB0 = lo32(pa(WprMeta))
    shr rax,32
    mov [rdi+60],eax                    ; MB1 = hi32(pa(WprMeta))

    mfence
    call flcn_exec_hs
    test eax,eax
    jz .err_bl
    cmp dword [m1_hs_params+56],0
    jne .err_bl

    say k_m1_bl_ok
    show32 k_m1_mb0,[m1_hs_params+56]
    show32 k_m1_gsp_rv,[r14+GSP_RISCV_BASE+RISCV_CPUCTL]
    show32 k_wpr2_lo,[r14+NV_PFB_PRI_MMU_WPR2_ADDR_LO]
    show32 k_wpr2_hi,[r14+NV_PFB_PRI_MMU_WPR2_ADDR_HI]
    call nl

    ; === M1c: Send GSP_SET_SYSTEM_INFO + SET_REGISTRY & Wait for GSP_INIT_DONE! ===
    mov dword [gsp_tx_seq],0
    mov dword [gsp_rpc_seq],0

    ; Build GspSystemInfo packed input
    lea rdi,[gsp_sysinfo_in]
    xor eax,eax
    mov ecx,128/8
    rep stosq
    lea rdi,[gsp_sysinfo_in]
    mov rax,[gpu_bar0]
    mov [rdi+0],rax                     ; gpuPhysAddr
    mov rax,[gpu_bar1]
    mov [rdi+8],rax                     ; gpuPhysFbAddr
    mov rax,[gpu_bar3]
    mov [rdi+16],rax                    ; gpuPhysInstAddr
    mov qword [rdi+24],0                ; gpuPhysIoAddr
    ; R610 gpuEncodeDomainBusDevice: domain[63:32], bus[15:8], slot[7:0].
    ; The ECAM record stores device/function together in its low byte.
    mov rbx,[gpu_pci_record]
    movzx eax,word [rbx+2]
    shl rax,32
    movzx edx,word [rbx]
    shr dl,3
    or rax,rdx
    mov [rdi+32],rax                    ; nvDomainBusDeviceFunc
    lea rax,[gsp_notify_buf]
    mov [rdi+48],rax                    ; notifyOpSharedSurfacePhysAddr
    mov rax,0x00007ffffffff000
    mov [rdi+72],rax                    ; maxUserVa
    mov dword [rdi+80],0x00088000       ; pciConfigMirrorBase (NV_PCFG)
    mov dword [rdi+84],0x00001000       ; pciConfigMirrorSize
    mov rbx,[gpu_ecam]
    mov eax,[rbx+0x00]
    mov [rdi+88],eax                    ; PCIDeviceID, read from config space (e.g. 0x250410DE)
    mov eax,[rbx+0x2c]
    mov [rdi+92],eax                    ; PCISubDeviceID
    movzx eax,byte [rbx+0x08]
    mov [rdi+96],eax                    ; PCIRevisionID
    ; Keep the verified compute-only GspSystemInfo profile on both VM and real
    ; single-GPU hardware: avoids unaligned consoleMemSize / missing upstream
    ; root-port PCIe caps / Display handover disrupting UEFI GOP scanout.
    ; m2_vram_base starts at 64 MiB, preserving the UEFI GOP framebuffer at 0.
    mov byte [rdi+100],0                ; bGpuBehindBridge = 0
    mov byte [rdi+101],1                ; bFlrSupported = 1
    mov byte [rdi+102],0                ; bIsPrimary = 0
    mov byte [rdi+103],1                ; bIsPassthru = 1
    mov dword [rdi+104],3               ; hypervisorType = OS_HYPERVISOR_KVM (3)
    mov qword [rdi+108],4096            ; hostPageSize

    lea rdi,[gsp_sysinfo_buf]
    lea rsi,[gsp_sysinfo_in]
    call system_info

    ; Fill additional R610 GspSystemInfo fields (clPdbProperties + PCIe Cap LinkCap/DevCtl2)
    mov qword [gsp_sysinfo_buf+112],1   ; clPdbProperties: PDB_PROP_CL_PCIE_CONFIG_ACCESSIBLE
    mov rbx,[gpu_ecam]
    movzx ecx,byte [rbx+0x34]
    and ecx,0xfc
.find_pcie_cap:
    test ecx,ecx
    jz .pcie_cap_done
    mov al,[rbx+rcx]
    cmp al,0x10                         ; PCI_CAP_ID_EXP
    je .pcie_cap_found
    movzx ecx,byte [rbx+rcx+1]
    and ecx,0xfc
    jmp .find_pcie_cap
.pcie_cap_found:
    mov eax,[rbx+rcx+0x0c]
    mov [gsp_sysinfo_buf+900],eax       ; pcieConfigReg.linkCap
    mov eax,[rbx+rcx+0x28]
    mov [gsp_sysinfo_buf+940],eax       ; pf0DeviceControl2Reg
.pcie_cap_done:

    ; Send RPC 72: GSP_SET_SYSTEM_INFO
    lea rdi,[gsp_sysinfo_buf]
    mov esi,SYSTEM_BYTES
    mov edx,RPC_FN_SET_SYSTEM_INFO
    xor ecx,ecx
    call gsp_send_rpc
    test eax,eax
    jz .err_push

    ; Send RPC 73: SET_REGISTRY (Nouveau/R610 mandatory entries)
    lea rdi,[gsp_reg_tbl_default]
    mov esi,GSP_REG_TBL_BYTES
    mov edx,RPC_FN_SET_REGISTRY
    xor ecx,ecx
    call gsp_send_rpc
    test eax,eax
    jz .err_push

    ; Program FALCON_OS = appVersion (0)
    mov dword [r14+GSP_FLCN_BASE+FLCN_OS],GSPRM_BOOT_APP_VER
    say k_m1_rpcs_sent

    ; Wait up to ~6 seconds (via TSC) for GSP-RM to initialize STATUS queue TX header
    rdtsc
    shl rdx,32
    or rax,rdx
    mov r15,rax
    mov rbx,15000000000                 ; ~5-6s at 2.5-3.5 GHz
.wait_statq:
    lfence
    lea rdi,[gsp_mq_buf+0x41000]
    call queue_header_valid
    test eax,eax
    jnz .statq_ready
    pause
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,r15
    cmp rax,rbx
    jb .wait_statq
    say k_m1_statq_to
    show32 k_m1_gsp_rv,[r14+GSP_RISCV_BASE+RISCV_CPUCTL]
    show32 k_gsp_mb0,[r14+GSP_FLCN_BASE+FLCN_MAILBOX0]
    show32 k_m1_mb1,[r14+GSP_FLCN_BASE+FLCN_MAILBOX1]
    show32 k_m1_brret,[r14+GSP_RISCV_BASE+0x65c]
    call nl
    ; Dump statQ[0..3], cmdQ.readPtr, log_init[0..1]
    show32 k_m1_sq0,[gsp_mq_buf+0x41000]
    show32 k_m1_sq1,[gsp_mq_buf+0x41004]
    show32 k_m1_sq2,[gsp_mq_buf+0x41008]
    show32 k_m1_sq3,[gsp_mq_buf+0x4100c]
    show32 k_m1_cqrd,[gsp_mq_buf+0x41020]
    show64 k_m1_log0,[gsp_log_init]
    show64 k_m1_log1,[gsp_log_intr]
    show64 k_m1_log2,[gsp_log_rm]
    show64 k_m1_logk,[gsp_log_krnl]
    call nl
    ; Dump gsp_log_krnl first 32 qwords if timeout
    say k_m1_cc
    lea r12,[gsp_log_krnl]
    xor ebx,ebx
.cc_dump:
    cmp ebx,32
    jae .done
    mov rax,[r12+rbx*8]
    call hex
    mov al,' '
    call emit
    inc ebx
    test ebx,3
    jnz .cc_dump
    call nl
    jmp .cc_dump

.statq_ready:
    say k_m1_statq_ok

    ; Poll STATUS queue up to ~10 seconds for GSP_INIT_DONE (0x1001)!
    rdtsc
    shl rdx,32
    or rax,rdx
    mov r15,rax
.poll_ev:
    lea rdi,[gsp_mq_buf+0x41000]        ; producer = STATUS queue
    lea rsi,[gsp_mq_buf+0x1000]         ; peer = CMD queue (holds our RX readPtr)
    lea rdx,[gsp_rx_wire]
    mov ecx,65536
    call queue_pop
    test rax,rax
    jz .ev_spin

    ; Got a GSP message! Print fn, len, res
    call gpu_restore_bar1_fb
    mov ebx,[gsp_rx_wire+16+12]         ; R610_RPC.function
    show32 k_m1_ev_fn,ebx
    show32 k_m1_ev_len,[gsp_rx_wire+16+8]
    show32 k_m1_ev_res,[gsp_rx_wire+16+16]
    call nl

    cmp ebx,RPC_EV_GSP_INIT_DONE
    je .init_done

    cmp ebx,RPC_EV_LOAD_EXEC_HS_BINARY
    jne .poll_ev
    lea rdi,[gsp_rx_wire+16]
    mov esi,[gsp_rx_wire+16+8]
    lea rdx,[gsp_hs_ev]
    call hs_binary_event
    test eax,eax
    jz .poll_ev
    call m1_handle_load_exec_hs
    jmp .poll_ev

.ev_spin:
    pause
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,r15
    mov rbx,30000000000
    cmp rax,rbx
    jb .poll_ev
    call gpu_restore_bar1_fb
    say k_m1_init_to
    show32 k_m1_gsp_rv,[r14+GSP_RISCV_BASE+RISCV_CPUCTL]
    show32 k_gsp_mb0,[r14+GSP_FLCN_BASE+FLCN_MAILBOX0]
    show32 k_m1_mb1,[r14+GSP_FLCN_BASE+FLCN_MAILBOX1]
    call nl
    jmp .done

.init_done:
    call gpu_restore_bar1_fb
    say k_m1_init_done
    mov esi,[gsp_rx_wire+16+16]
    mov rax,rsi
    call hex
    show64 k_m1_log0,[gsp_log_init]
    show64 k_m1_log1,[gsp_log_intr]
    show64 k_m1_log2,[gsp_log_rm]
    show64 k_m1_logk,[gsp_log_krnl]
    call nl
    cmp dword [gsp_rx_wire+16+16],0
    sete al
    movzx eax,al
    jmp .done_ret

.err_wpr:   say k_m1_ewpr
            jmp .done
.err_fuse:  say k_m1_efuse
            jmp .done
.err_sig:   say k_m1_esig
            jmp .done
.err_size:  say k_m1_esize
            jmp .done
.err_patch: say k_m1_epatch
            jmp .done
.err_rst:   say k_m1_erst
            jmp .done
.err_exec:  say k_m1_eexec
            show32 k_gsp_cpu,[r14+GSP_FLCN_BASE+FLCN_CPUCTL]
            show32 k_gsp_mb0,[r14+GSP_FLCN_BASE+FLCN_MAILBOX0]
            call nl
            jmp .done
.err_rx:    say k_m1_erx
            jmp .done
.err_grv:   say k_m1_egrv
            jmp .done
.err_sec:   say k_m1_esec
            jmp .done
.err_bl:    say k_m1_bl_fail
            show32 k_m1_mb0,[m1_hs_params+56]
            show32 k_sec_cpu,[r14+SEC2_FLCN_BASE+FLCN_CPUCTL]
            call nl
            jmp .done
.err_push:  say k_m1_epush
.done:
    xor eax,eax
.done_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

m1_fill_log_ptes:
    ; rdi = buf (phys==virt), ecx = num 4K pages
    mov rax,rdi
    add rdi,8
.p:
    mov [rdi],rax
    add rdi,8
    add rax,4096
    dec ecx
    jnz .p
    ret

; ----------------------------------------------------------------------------
; m1_handle_load_exec_hs(r14=bar0)
; Handles NV_VGPU_MSG_EVENT_GSP_LOAD_EXEC_HS_BINARY (0x1027) on GA102:
;   1. Wait for GSP RISC-V suspend (HALTED)
;   2. Reset GSP to Falcon, set FBIF TRANSCFG(0) = LOCAL_FB | PHYSICAL
;   3. DMA IMEM + DMEM from FB into GSP Falcon, set BROM PKC params, run to HALT
;   4. Core resume: reset GSP to RISC-V, reload MAILBOX0/1, kick SEC2, wait
;      for BSI_SECURE_SCRATCH_14 (0x1180F8) bit 26, write GSP FALCON_OS = 0!
; ----------------------------------------------------------------------------
m1_handle_load_exec_hs:
    push rbx
    push rbp
    push r12
    push r13
    push r15
    lea r15,[gsp_hs_ev]

    ; 1. Wait for GSP processor suspend (GSP MAILBOX0 bit 31 = 0x80000000)
    mov ecx,40000000
.wait_susp:
    test dword [r14+GSP_FLCN_BASE+FLCN_MAILBOX0],0x80000000
    jnz .suspended
    pause
    dec ecx
    jnz .wait_susp
    jmp .out
.suspended:

    ; 2. Reset GSP into Falcon mode
    mov r12d,GSP_FLCN_BASE
    mov r13d,GSP_RISCV_BASE
    mov ebp,GSP_FBIF_BASE
    call flcn_reset_falcon
    test eax,eax
    jz .out

    ; Disable CTX req & set TRANSCFG(0) = LOCAL_FB (0) | PHYSICAL (4) | BAR2_FN0 (0)
    lea rax,[r14+rbp]
    or dword [rax+FBIF_CTL],(1<<7)
    lea rbx,[r14+r12]
    mov dword [rbx+FLCN_DMACTL],0
    mov edx,[rax+FBIF_TRANSCFG0]
    and edx,~((1<<16)|0xf)
    or edx,0x4
    mov [rax+FBIF_TRANSCFG0],edx

    ; 3a. DMA IMEM from FB (imemPhysAddr @ +0, ucodeImemVA @ +32, PA @ +36, Size @ +40)
    ; NOTE: GSP already passes srcPhysAddr directly (NO memOff subtraction!)
    mov edi,[r15+36]
    mov esi,[r15+32]
    mov rdx,[r15+0]
    mov ecx,[r15+40]
    mov r8d,(1<<4)|(1<<2)|(6<<8)
    call flcn_dma_xfer
    test eax,eax
    jz .out

    ; 3b. DMA DMEM from FB (dmemPhysAddr @ +8, ucodeDmemVA @ +44, PA @ +48, Size @ +52)
    mov edi,[r15+48]
    xor esi,esi
    mov rdx,[r15+8]
    mov r8d,(6<<8)
    mov eax,[r15+44]
    cmp eax,0xffffffff
    je .dma_dmem
    or r8d,(1<<16)
    mov esi,eax
.dma_dmem:
    mov ecx,[r15+52]
    call flcn_dma_xfer
    test eax,eax
    jz .out

    ; 3c. Program GSP BROM PKC params (hsSigDmemAddr @ +56, engIdMask @ +60, ucodeId @ +64)
    lea rax,[r14+r13]
    mov edx,[r15+56]
    mov [rax+FLCN2_BROM_PARAADDR0],edx
    mov edx,[r15+60]
    mov [rax+FLCN2_BROM_ENGIDMASK],edx
    mov edx,[r15+64]
    and edx,0xff
    mov [rax+FLCN2_BROM_CURR_UCODE_ID],edx
    mov dword [rax+FLCN2_MOD_SEL],1

    ; Write FLCN_ERR_BINARY_NOT_STARTED (0xFE) to MAILBOX0, set BOOTVEC = ucodeImemVA
    lea rbx,[r14+r12]
    mov dword [rbx+FLCN_MAILBOX0],0xfe
    mov edx,[r15+32]
    mov [rbx+FLCN_BOOTVEC],edx

    ; Start GSP Falcon CPU & wait for HALT
    mov edx,[rbx+FLCN_CPUCTL]
    test edx,(1<<6)
    jz .gsp_start_dir
    mov dword [rbx+FLCN_CPUCTL_ALIAS],2
    jmp .gsp_wait_h
.gsp_start_dir:
    mov dword [rbx+FLCN_CPUCTL],2
.gsp_wait_h:
    mov ecx,40000000
.gsp_poll_h:
    test dword [rbx+FLCN_CPUCTL],(1<<4)
    jnz .hs_halted
    pause
    dec ecx
    jnz .gsp_poll_h
    jmp .out

.hs_halted:
    show32 k_gsp_mb0,[r14+GSP_FLCN_BASE+FLCN_MAILBOX0]
    ; 4. Core resume (kgspExecuteCoreResume_TU102): reset GSP to RISC-V, reload MAILBOX0/1
    call flcn_reset_riscv
    test eax,eax
    jz .out
    mfence
    lea rax,[gsp_libos_args]
    mov [r14+GSP_FLCN_BASE+FLCN_MAILBOX0],eax
    shr rax,32
    mov [r14+GSP_FLCN_BASE+FLCN_MAILBOX1],eax

    ; Kick SEC2 (BooterReload loaded by GSP) to resume GSP-RM in WPR2!
    lea rbx,[r14+SEC2_FLCN_BASE]
    mov edx,[rbx+FLCN_CPUCTL]
    test edx,(1<<6)
    jz .sec_start_dir
    mov dword [rbx+FLCN_CPUCTL_ALIAS],2
    jmp .wait_reload
.sec_start_dir:
    mov dword [rbx+FLCN_CPUCTL],2

.wait_reload:
    ; Wait for NV_PGC6_BSI_SECURE_SCRATCH_14 (0x1180F8) bit 26 (0x04000000)
    mov ecx,40000000
.poll_reload:
    test dword [r14+0x1180f8],0x04000000
    jnz .reloaded
    pause
    dec ecx
    jnz .poll_reload
    jmp .out

.reloaded:
    ; Program GSP FALCON_OS = appVersion (0)
    mov dword [r14+GSP_FLCN_BASE+FLCN_OS],GSPRM_BOOT_APP_VER
    show32 k_m1_mb0,[r14+SEC2_FLCN_BASE+FLCN_MAILBOX0]
    show32 k_m1_gsp_rv,[r14+GSP_RISCV_BASE+RISCV_CPUCTL]
    call nl

.out:
    pop r15
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
