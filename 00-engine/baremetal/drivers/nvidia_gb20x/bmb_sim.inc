; BM-B test seam, QEMU only: a simulated GB202 behind QEMU's edu device.
; Never assembled into a hardware image (tests/bmb_audit.py refuses any image
; holding the SIM banner or the edu id). PciIo AllocateBuffer, Map, Unmap,
; FreeBuffer, Attributes and config reads go to the real QEMU device; BAR0
; reads and allowed writes go to this register model instead.
;
; The model follows section 1 of 09-bmb-design: FSP takes a COT through EMEM
; and replies 20 bytes, drops the target mask, then the lockdown; GSP-RM reads
; the CMDQ pre-fill on the first doorbell and posts GSP_INIT_DONE; the second
; doorbell carries UNLOADING_GUEST_DRIVER, answered with a reply, MAILBOX0
; 0x80000000 and a halted RISC-V core. BMB_FAULT=<n> breaks one link:
;   1 I2CS never 0xFF        2 WPR2 already up       3 no FSP reply
;   4 FSP errorCode 0x11     5 mask never released   6 lockdown never clears
;   7 FMC error in MAILBOX0  8 no GSP_INIT_DONE      9 sequencer with a write
;  10 no unload reply, GSP suspends and halts anyway (S7 hardware shape)
;  11 core never halts     12 FMCHASH.BIN corrupted
;  13 bus master already on 14 GPU off the bus      15 write outside allow-list
;  16 OS_ERROR_LOG event    17 INIT_DONE rpc_result 0x40, then GSP suspended
;                              (the S6/S7 hardware shape, 10-bmb-s01 and 11-bmb-r2)
;  18 unload reply rpc_result 0x65, GSP suspends and halts
;  19 flush LO reads back with bit 8 flipped after it was written
;  20 a flush LO write of a value other than the D11 address (allow-list test)
;  21 BMB_PROBE: stuck in probe_exit before the exit screen (watchdog test);
;     plain S7 (RAM log): stuck in log_exit before the replay
;  22 BMB_PROBE or plain S7: stuck in the first B8 poll turn (watchdog test)
;  23 BMB_PROBE S7 or plain S7: stuck in the first unload reply poll turn
;  24 S8: RM_ALLOC of the device answers status NV_ERR_INVALID_CLASS (0x22)
;  25 S8: no reply to FIFO_GET_DEVICE_INFO_TABLE (M1 timeout, then unload)
;  26 S9: GR context buffer info answers NV_ERR_NOT_SUPPORTED (M2 step 1)
;  27 S9: the W12 doorbell is ignored (no GPU work: semaphore timeout, step 22)
;  28 S9: the hello kernel writes a wrong value for thread 77 (step 25)
;  29 S9: channels take sysmem instance blocks too (golden and user shape 1)
;  30 S9: every golden channel shape refused 0x1F (M2 step 5 after four tries)
;  31 S9: the W13 BAR1 block write is ignored (BAR1 stays virtual: no live console)
; S9 channel allocs follow the S9 HW RESULT (22:51:15Z) and S9w: GSP refused
; the golden channel with sysmem descriptors (0x1F); the sim requires
; (internalFlags & 0x3C) == 0x14 (error/ECC notifier types NONE), engineType ==
; M2_ENG_GR, userdOffset == 0, userdMem.size == 0x200, an instance block in FB
; (unprotected region 0, 4K aligned, at or above M2_FB_FLOOR), and for a TSG
; channel a sysmem USERD.
; S9 BAR1 block (W13): GSP-RM state load binds BAR1 virtual (SIM_BAR1_VIRT at
; INIT_DONE, doc 15); a W13 write stores its value; a good unload clears MODE
; and TARGET as kbusTeardownMailbox_GH100 does (kern_bus_gh100.c:81-105).
; S8 (M1): doorbells after the boot carry RM RPCs or the unload; sim_rm_rpc
; answers GET_GSP_STATIC_INFO, RM_ALLOC, RM_CONTROL (name, arch, device info)
; and RM_FREE, checking parents and handles like GSP-RM's resource server.
; S9 (M2): sim_rm_rpc also answers the M2 allocs, SET_PAGE_DIRECTORY and the
; GRCTX, RESERVED_PDES, PROMOTE, SCHEDULE and work-submit token controls. A
; W12 doorbell write runs that channel's GPFIFO from GP_GET to the USERD
; GP_PUT through the app's own page tables (sim_va2host walks MMU v3 from the
; root GSP was given, checking every PDE/PTE); host semaphores, compute
; SET_OBJECT/PCAS launch and copy LAUNCH_DMA are modelled. The launch reads
; the QMD at the bit positions of open-gpu-doc clcec0qmd.h (QMD V05_00), not
; through qmd_v5_table.inc, and runs out[tid] = tid * 3 + cbuf0[0x168].
; BMB_PROBE builds count every BAR0 read and allowed write made while the app
; is silent (sim_quiet_io); probe_exit prints the count on its exit screen.
; S7 builds (plain and probe) also count and hash every BAR0 access from B8 on
; (phase >= 8: offset, write flag, value read or written) and print it at X0,
; X1 or the probe exit screen, so a probe run can be matched against the plain
; run of the same fault.
; The flush registers (0x8A1D5C HI, 0x8A1D58 LO) keep what was written. The
; first FSP write checks they were written HI then LO, both before it, with the
; D11 device address; otherwise FSP never replies (stands in for GSP-RM's
; kmemsysAssertSysmemFlushBufferValid_GB10B, which needs them before init).
; Events carry rpc_result 0 unless a fault sets sim_res (real GSP-RM: 0 on success).

%ifndef BMB_FAULT
%define BMB_FAULT 0
%endif
%define SIM_BOOT 0x1b2000a1             ; arch 0x1B in bits 29:24
%define SIM_BAR1_VIRT 0x7ffe0200        ; MODE VIRTUAL (bit 9), TARGET VID_MEM, a PTR (gh100/dev_vm.h:76-83)
%if BMB_STEP >= 9
%define SIM_MAXOBJ 16                   ; M1 4 + M2 11 objects
%else
%define SIM_MAXOBJ 8
%endif

%macro sim_reg 2
    cmp edi,%1
    jne %%next
    call %2
    jmp .out
%%next:
%endmacro

sim_rd32:
%ifdef BMB_PROBE
    call sim_count_quiet
%endif
    push rdi
%if BMB_FAULT == 14
    mov eax,0xffffffff
    jmp .out
%endif
    sim_reg NV_PMC_BOOT_0,sim_h_boot
    sim_reg NV_PMC_BOOT_42,sim_h_boot
    sim_reg NV_VRAM_MIB,sim_h_vram
    sim_reg NV_GFW_FSP_UCODE_VERSION,sim_h_fspver
    sim_reg NV_THERM_I2CS_SCRATCH,sim_h_i2cs
    sim_reg NV_WPR2_HI_PFB,sim_h_wpr2_pfb
    sim_reg NV_WPR2_HI_HUBMMU,sim_h_wpr2_hub
    sim_reg NV_GSP_HWCFG2,sim_h_hwcfg2
    sim_reg NV_PFSP_QUEUE_HEAD0,sim_h_qhead
    sim_reg NV_PFSP_QUEUE_TAIL0,sim_h_qtail
    sim_reg NV_PFSP_MSGQ_HEAD0,sim_h_mhead
    sim_reg NV_PFSP_MSGQ_TAIL0,sim_h_mtail
    sim_reg NV_PBUS_SW_SCRATCH_FMC_ERROR,sim_h_fmcerr
    sim_reg NV_GSP_MAILBOX0,sim_h_mb0
    sim_reg NV_GSP_MAILBOX1,sim_h_mb1
    sim_reg NV_GSP_RISCV_CPUCTL,sim_h_cpuctl
    sim_reg NV_PFSP_EMEMD0,sim_h_ememd
    sim_reg NV_PFB_FBHUB0_FLUSH_LO,sim_h_flush_lo
    sim_reg NV_PFB_FBHUB0_FLUSH_HI,sim_h_flush_hi
%if BMB_STEP >= 9
    sim_reg M2_BAR1_BLOCK,sim_h_bar1
    sim_reg NV_WPR2_LO_PFB,sim_h_wpr2_lo
    sim_reg NV_GSP_RISCV_RPC,sim_h_rpc
    sim_reg NV_GSP_RISCV_PRIV_ERR_STAT,sim_h_zero
    sim_reg NV_GSP_RISCV_PRIV_ERR_INFO,sim_h_zero
    sim_reg NV_GSP_RISCV_PRIV_ERR_ADDR,sim_h_zero
    sim_reg NV_GSP_RISCV_PRIV_ERR_ADDR_HI,sim_h_zero
    sim_reg NV_GSP_RISCV_HUB_ERR_STAT,sim_h_zero
    sim_reg 0xb83080,sim_h_zero
    sim_reg 0xb83084,sim_h_zero
    sim_reg 0xb83088,sim_h_zero
    sim_reg 0xb8308c,sim_h_zero
    sim_reg 0xb83090,sim_h_zero
    sim_reg 0xb83094,sim_h_zero
    sim_reg 0xb83000,sim_h_zero
    sim_reg 0xb83004,sim_h_zero
    sim_reg 0xb83008,sim_h_zero
    sim_reg 0xb8300c,sim_h_zero
    sim_reg 0xb83010,sim_h_zero
    sim_reg 0xb83020,sim_h_zero
    sim_reg 0xb83024,sim_h_zero
    sim_reg 0xb83028,sim_h_zero
    sim_reg 0xb8302c,sim_h_zero
    sim_reg 0xb83030,sim_h_zero
    sim_reg 0x409100,sim_h_zero
    sim_reg 0x409700,sim_h_zero
    sim_reg 0x409604,sim_h_zero
    sim_reg 0x409380,sim_h_zero
    sim_reg 0x409384,sim_h_zero
    sim_reg 0x409390,sim_h_zero
    sim_reg 0x409144,sim_h_zero
    sim_reg 0x41a100,sim_h_zero
    sim_reg 0x41a700,sim_h_zero
    sim_reg 0x41a604,sim_h_zero
    sim_reg 0x41a380,sim_h_zero
    sim_reg 0x41a384,sim_h_zero
    sim_reg 0x41a390,sim_h_zero
    sim_reg 0x41a144,sim_h_zero
    sim_reg 0x840100,sim_h_zero
    sim_reg 0x840700,sim_h_zero
    sim_reg 0x840604,sim_h_zero
    sim_reg 0x840380,sim_h_zero
    sim_reg 0x840384,sim_h_zero
    sim_reg 0x840390,sim_h_zero
    sim_reg 0x840144,sim_h_zero
%endif
    inc dword [sim_unknown]
    xor eax,eax
.out:
    pop rdi
%if BMB_STEP >= 7
    call sim_trace
%endif
    ret

%if BMB_STEP >= 7
; sim_trace(edi = offset, bit 31 set for a write; eax = value): from phase 8
; on, count the access and fold it into an FNV-1a style hash. Keeps registers.
sim_trace:
    cmp byte [phase],8
    jb .out
    push rdx
    inc dword [sim_b8_io]
    mov edx,[sim_b8_hash]
    xor edx,edi
    imul edx,edx,16777619
    xor edx,eax
    imul edx,edx,16777619
    mov [sim_b8_hash],edx
    pop rdx
.out:
    ret

sim_trace_report:
    say k_sim_b8_io
    mov eax,[sim_b8_io]
    call print_dec
    say k_sim_b8_hash
    mov eax,[sim_b8_hash]
    mov ecx,8
    call print_hex
    say k_nl
    ret
%endif

%ifdef BMB_PROBE
sim_count_quiet:
    cmp byte [quiet],0
    je .out
    inc dword [sim_quiet_io]
.out:
    ret
%endif

sim_h_boot:
    mov eax,SIM_BOOT
    ret
sim_h_vram:
    mov eax,32768
    ret
sim_h_fspver:
    mov eax,0x123
    ret
sim_h_i2cs:
%if BMB_FAULT == 1
    xor eax,eax
%else
    mov eax,0xff
%endif
    ret
sim_h_wpr2_pfb:
%if BMB_FAULT == 2
    mov eax,0x0001ffe0
%elif BMB_FAULT == 34
    xor eax,eax
    cmp byte [phase],0x0e
    jne .out
    mov eax,0x00200000                  ; during M2: WPR2 up to 512 MB, over the table window
.out:
%else
    xor eax,eax
%endif
    ret
sim_h_wpr2_hub:
    mov eax,[sim_wpr2]
    ret
sim_h_hwcfg2:
    call sim_step
    mov eax,[sim_hwcfg2]
    ret
sim_h_qhead:
    mov eax,[sim_qhead]
    ret
sim_h_qtail:
    mov eax,[sim_qtail]
    ret
sim_h_mhead:
    mov eax,[sim_mhead]
    ret
sim_h_mtail:
    mov eax,[sim_mtail]
    ret
sim_h_fmcerr:
    mov eax,[sim_fmcerr]
    ret
sim_h_mb0:
    call sim_step
    mov eax,[sim_mb0]
    ret
sim_h_mb1:
    xor eax,eax
    ret
sim_h_cpuctl:
    call sim_step
    mov eax,[sim_cpuctl]
    ret
sim_h_ememd:
    mov ecx,[sim_rd_idx]
    xor eax,eax
    cmp ecx,5
    jae .past
    lea rdx,[sim_reply]
    mov eax,[rdx+rcx*4]
.past:
    inc dword [sim_rd_idx]
    ret
sim_h_flush_lo:
    mov eax,[sim_flush_lo]
%if BMB_FAULT == 19
    cmp dword [sim_flush_seq],2
    jne .out
    xor eax,0x100
.out:
%endif
    ret
sim_h_flush_hi:
    mov eax,[sim_flush_hi]
    ret
%if BMB_STEP >= 9
sim_h_bar1:
    mov eax,[sim_bar1]
    ret
; WPR2_ADDR_LO (pfb alias, fb_page): the sim's pfb WPR2 is down (LO init value,
; HI 0); 34 puts it at 256 MB during M2, so the table window lies inside it.
sim_h_wpr2_lo:
    mov eax,0x0fffffff                  ; gh100/dev_fb.h:46 VAL_INIT
%if BMB_FAULT == 34
    cmp byte [phase],0x0e
    jne .out
    mov eax,0x00100000
.out:
%endif
    ret

; sim_fb_page (fb_page's transfer once its checks passed; rbx = FB address,
; r12 = host page, r13d = 1 write): the sim FB holds the table window only,
; sim_fbpt at the offset from m2_tbase; the sim GPU walks it (sim_va2pa).
; 35 drops the write of PD4's first entry (read-back differs).
sim_fb_page:
    mov rdi,rbx
    sub rdi,[m2_tbase]
    lea rax,[sim_fbpt]
    add rdi,rax
    test r13d,r13d
    jz .read
    mov rsi,r12
    mov ecx,512
    rep movsq
    sub rdi,0x1000
%if BMB_FAULT == 35
    cmp rbx,[m2_tbase]
    jne .read
    mov qword [rdi],0
%endif
.read:
    mov rsi,rdi
    lea rdi,[fb_vbuf]
    mov ecx,512
    rep movsq
    mov eax,1
    ret
%endif
sim_h_zero:
    xor eax,eax
    ret
%if BMB_STEP >= 9
sim_h_rpc:
    mov eax,0x0135a7c4                  ; a fixed PC: the sim's GSP never runs
    ret
%endif

; sim_step: one poll read moves FSP/FMC along: three reads per transition.
sim_step:
    mov eax,[sim_state]
    cmp eax,1
    je .mask
    cmp eax,2
    je .lock
    ret
.mask:
    inc dword [sim_ticks]
    cmp dword [sim_ticks],3
    jb .ret
    mov dword [sim_ticks],0
%if BMB_FAULT != 5
    mov dword [sim_hwcfg2],HWCFG2_LOCKDOWN
    mov dword [sim_state],2
%endif
.ret:
    ret
.lock:
    inc dword [sim_ticks]
    cmp dword [sim_ticks],3
    jb .ret
    mov dword [sim_ticks],0
%if BMB_FAULT == 7
    mov dword [sim_mb0],0xbeef
    mov dword [sim_fmcerr],0x11
    mov dword [sim_state],3
%elif BMB_FAULT != 6
    mov dword [sim_hwcfg2],0
    mov dword [sim_wpr2],0x0001ffe0
    mov dword [sim_cpuctl],CPUCTL_ACTIVE
    mov dword [sim_state],3
%endif
    ret

; sim_wr32(edi = offset, esi = value): only called for allow-list hits.
sim_wr32:
%ifdef BMB_PROBE
    call sim_count_quiet
%endif
%if BMB_STEP >= 7
    push rax
    push rdi
    mov eax,esi
    or edi,0x80000000
    call sim_trace
    pop rdi
    pop rax
%endif
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov eax,edi
    and eax,0xffffc000
    cmp eax,0x8f0000                    ; FSP block 0x8F0000-0x8F3FFF
    jne .not_fsp
    cmp dword [sim_fsp_writes],0
    jne .fsp_seen
    call sim_check_flush
.fsp_seen:
    inc dword [sim_fsp_writes]
.not_fsp:
    cmp edi,NV_PFB_FBHUB0_FLUSH_HI
    je .flush_hi
    cmp edi,NV_PFB_FBHUB0_FLUSH_LO
    je .flush_lo
    cmp edi,NV_PFSP_EMEMC0
    je .ememc
    cmp edi,NV_PFSP_EMEMD0
    je .ememd
    cmp edi,NV_PFSP_QUEUE_TAIL0
    je .qtail
    cmp edi,NV_PFSP_QUEUE_HEAD0
    je .qhead
    cmp edi,NV_PFSP_MSGQ_TAIL0
    je .mtail
    cmp edi,NV_PFSP_MSGQ_HEAD0
    je .mhead
    cmp edi,NV_GSP_FALCON_OS
    je .falcon_os
    cmp edi,NV_GSP_QUEUE_HEAD0
    je .doorbell
%if BMB_STEP >= 9
    cmp edi,M2_BAR1_BLOCK
    jne .not_bar1
%if BMB_FAULT != 31
    mov [sim_bar1],esi
%endif
    jmp .out
.not_bar1:
    cmp edi,M2_DOORBELL
    jne .out
    call sim_m2_db
%endif
    jmp .out
.flush_hi:
    mov [sim_flush_hi],esi
    mov eax,1                           ; first write, nothing before it
    cmp dword [sim_flush_seq],0
    je .flush_seq
    mov eax,0xff
    jmp .flush_seq
.flush_lo:
    mov [sim_flush_lo],esi
    mov eax,2                           ; right after HI
    cmp dword [sim_flush_seq],1
    je .flush_seq
    mov eax,0xff
.flush_seq:
    cmp dword [sim_fsp_writes],0
    je .flush_store
    mov eax,0xff                        ; after an FSP write: out of order
.flush_store:
    mov [sim_flush_seq],eax
    jmp .out
.ememc:
    mov [sim_ememc],esi
    mov dword [sim_wr_idx],0
    mov dword [sim_rd_idx],0
    jmp .out
.ememd:
    mov ecx,[sim_wr_idx]
    cmp ecx,COT_DWORDS
    jae .over
    lea rdx,[sim_emem]
    mov [rdx+rcx*4],esi
.over:
    inc dword [sim_wr_idx]
    jmp .out
.qtail:
    mov [sim_qtail],esi
    jmp .out
.mtail:
    mov [sim_mtail],esi
    jmp .out
.mhead:
    mov [sim_mhead],esi
    jmp .out
.falcon_os:
    mov [sim_falcon_os],esi
    jmp .out
.qhead:
    ; FSP takes the message: 217 dwords, tail 864, the COT headers.
    mov [sim_qhead],esi
    mov eax,[sim_qtail]
    mov [sim_qhead],eax
    cmp dword [sim_wr_idx],COT_DWORDS
    jne .bad_cot
    cmp dword [sim_qtail],COT_TAIL
    jne .bad_cot
    cmp dword [sim_emem],COT_MCTP
    jne .bad_cot
    cmp dword [sim_emem+4],COT_NVDM
    jne .bad_cot
    say k_sim_cot
    cmp byte [sim_flush_good],1
    jne .out                            ; flush page missing: no FSP reply
%if BMB_FAULT != 3
    mov dword [sim_mhead],0
    mov dword [sim_mtail],16
%if BMB_FAULT == 4
    mov dword [sim_reply+16],0x11
%else
    mov dword [sim_state],1
%endif
%endif
    jmp .out
.bad_cot:
    say k_sim_bad_cot
    jmp .out
.doorbell:
    inc dword [sim_doorbells]
    cmp dword [sim_doorbells],1
    jne .unload
    call sim_gsp_boot
    jmp .out
.unload:
%if BMB_STEP >= 8
    call sim_rm_rpc
%else
    say k_sim_db2
    call sim_gsp_unload
%endif
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; sim_check_flush: at the first FSP write, require HI then LO, nothing else in
; between or before, with the D11 device address. Keeps edi/esi.
sim_check_flush:
    push rdi
    push rsi
    mov byte [sim_flush_good],0
    cmp dword [sim_flush_seq],2
    jne .bad
    mov rax,[buf_dev+8*D11]
    cmp [sim_flush_lo],eax
    jne .bad
    shr rax,32
    cmp [sim_flush_hi],eax
    jne .bad
    mov byte [sim_flush_good],1
    say k_sim_flush_ok
    jmp .out
.bad:
    say k_sim_flush_bad
.out:
    pop rsi
    pop rdi
    ret

; Flush entry hook: fault 20 tries LO = D11 address + 0x1000. eax = 0 then.
sim_flush_hook:
%if BMB_FAULT == 20
    mov rsi,[buf_dev+8*D11]
    add esi,0x1000
    mov edi,NV_PFB_FBHUB0_FLUSH_LO
    jmp gpu_wr32
%else
    mov eax,1
    ret
%endif

; GSP-RM side of the first doorbell: initialise the STATQ, read the two
; pre-filled RPCs from the CMDQ, post the events.
sim_gsp_boot:
    cmp dword [sim_falcon_os],0
    jne .bad_prefill
    mov rdi,[buf_host+8*D10]
    add rdi,0x41000
    call queue_init
    mov ebx,RPC_FN_SET_SYSTEM_INFO
    call sim_pop_cmd
    test eax,eax
    jz .bad_prefill
    mov ebx,RPC_FN_SET_REGISTRY
    call sim_pop_cmd
    test eax,eax
    jz .bad_prefill
    say k_sim_prefill
%if BMB_FAULT == 9
    lea rsi,[sim_seq_body]
    mov edx,SIM_SEQ_BYTES
    mov ecx,EV_RUN_CPU_SEQUENCER
    call sim_post
%elif BMB_FAULT == 16
    lea rsi,[sim_errlog_body]
    mov edx,SIM_ERRLOG_BYTES
    mov ecx,EV_OS_ERROR_LOG
    call sim_post
%elif BMB_FAULT != 8
    ; The S6 order on hardware: two lockdown notices, PMU print(s), INIT_DONE.
    lea rsi,[sim_lock_on]
    mov edx,1
    mov ecx,EV_LOCKDOWN_NOTICE
    call sim_post
    lea rsi,[zero8]
    mov edx,1
    mov ecx,EV_LOCKDOWN_NOTICE
    call sim_post
    lea rsi,[sim_pmu_body]
    mov edx,SIM_PMU_BYTES
    mov ecx,EV_LIBOS_PRINT
    call sim_post
%if BMB_FAULT == 17
    lea rsi,[sim_pmu_long]              ; 40-byte buffer: B8 shows EV_PRINT_MAX of it
    mov edx,SIM_PMU_LONG_BYTES
    mov ecx,EV_LIBOS_PRINT
    call sim_post
    call sim_init_fail
%endif
%if BMB_STEP >= 9
    mov dword [sim_bar1],SIM_BAR1_VIRT  ; state load bound BAR1 virtual (doc 15)
    mov rax,0x800000000                 ; the edu device has no FB BAR: model the 5090's 32 GB
    mov [bar_len+8],rax                 ; (B0 line, s7log/06) for fb_page's bound, after B0 printed it
%endif
    lea rsi,[zero8]
    mov edx,1                           ; rpc_init_done_v17_00: NvBool bIsD3Hot
    mov ecx,EV_GSP_INIT_DONE
    call sim_post
%endif
    ret
.bad_prefill:
    say k_sim_bad_prefill
    ret

%if BMB_FAULT == 17
; Fault 17: what S6/S7 read after INIT_DONE on the 5090. INIT_DONE carries
; NV_ERR_INVALID_STATE (0x40); WPR2 down, MAILBOX0 suspended, lockdown back
; (HWCFG2 8187A7F7, bit 13), RISC-V halted (CPUCTL not read on hardware yet).
sim_init_fail:
    mov dword [sim_res],0x40
    mov dword [sim_wpr2],0
    mov dword [sim_mb0],MAILBOX0_UNLOADED
    mov dword [sim_hwcfg2],0x8187a7f7
    mov dword [sim_cpuctl],CPUCTL_HALTED
    ; LIBOS logs in the record shape of 13-bmb-gsp-log-decode section 1
    ; (args, packed meta, timestamp; put = qwords written).
    mov eax,179                         ; LOGKRNL, D8 page 179
    lea rsi,[sim_log_krnl]
    mov ecx,SIM_LOG_KRNL_Q
    call sim_fill_log
    mov eax,81                          ; LOGRM, D8 page 81
    lea rsi,[sim_log_rm]
    mov ecx,SIM_LOG_RM_Q
    call sim_fill_log
    ; LOGINIT (D8 page 1): 50 two-argument frame records, 200 qwords, so the
    ; dump runs to three pages of DUMP_LPP lines.
    mov rdi,[buf_host+8*D8]
    add rdi,0x1000
    mov qword [rdi],200
    add rdi,8
    xor ecx,ecx
.frame:
    mov eax,ecx
    shl eax,4
    add eax,0x1aea000
    mov [rdi],rax
    mov [rdi+8],rax
    mov rax,0x0204000000003f68
    mov [rdi+16],rax
    imul eax,ecx,0xc0
    mov rdx,0xc0c4f76b0000
    add rax,rdx
    mov [rdi+24],rax
    add rdi,32
    inc ecx
    cmp ecx,50
    jb .frame
    ret

; sim_fill_log(eax = first D8 page, rsi = qwords, ecx = count): put = count,
; entries from qword 1.
sim_fill_log:
    shl rax,12
    add rax,[buf_host+8*D8]
    mov [rax],rcx
    lea rdi,[rax+8]
    rep movsq
    ret
%endif

sim_gsp_unload:
    mov ebx,RPC_FN_UNLOADING_GUEST_DRIVER
    call sim_pop_cmd
    test eax,eax
    jz sim_unload_bad
sim_unload_reply:
%if BMB_STEP >= 8
    cmp dword [sim_nobj],0
    je .no_live
    say k_sim_live
.no_live:
%endif
%if BMB_FAULT != 10
%if BMB_FAULT == 18
    mov dword [sim_res],0x65
%endif
    lea rsi,[zero8]
    mov edx,8
    mov ecx,RPC_FN_UNLOADING_GUEST_DRIVER
    call sim_post
%endif
    mov dword [sim_mb0],MAILBOX0_UNLOADED
%if BMB_STEP >= 9
    and dword [sim_bar1],~M2_BAR1_NOTPHYS ; teardown: MODE PHYSICAL, TARGET VID_MEM
%endif
%if BMB_FAULT != 11
    mov dword [sim_cpuctl],CPUCTL_HALTED
%endif
    ret
sim_unload_bad:
    say k_sim_bad_unload
    ret

%if BMB_STEP >= 8
%if BMB_FAULT == 32
SIM_REC_OLD equ 0x03020000000bef00      ; zero-argument records: meta (task 3, size 2), timestamp
SIM_REC_SEEN equ 0x0302000000a11ce0
SIM_REC_DUMP equ 0x0302000000d0d0d0
; sim_rm_log(rdx = packed meta, ecx = records): append to LOGRM (D8 page 81,
; put = qwords written, entry k at qword 1 + k; 64 pages, no wrap here).
sim_rm_log:
    mov rdi,[buf_host+8*D8]
    add rdi,81*0x1000
.rec:
    mov rax,[rdi]
    mov [rdi+8+rax*8],rdx
    mov [rdi+16+rax*8],rax
    add qword [rdi],2
    dec ecx
    jnz .rec
    ret
%endif

; sim_rm_rpc: pop the next CMDQ message and answer it. The unload goes to
; sim_unload_reply; RM RPCs are echoed with their reply fields filled.
sim_rm_rpc:
%if BMB_FAULT == 32
    cmp byte [sim_dead],0
    je .live
    say k_sim_dead
    ret                                 ; GSP reads no more of CMDQ (S9c on HW)
.live:
    mov rdx,SIM_REC_OLD
    mov ecx,3
    call sim_rm_log                     ; three LOGRM records per RPC before step 07
%endif
    mov rdi,[buf_host+8*D10]
    add rdi,0x1000
    lea rsi,[rdi+0x40000]
    lea rdx,[sim_wire]
    mov ecx,65536
    call queue_pop
    test rax,rax
    jz sim_unload_bad
    mov eax,[sim_wire+16+12]
    cmp eax,RPC_FN_UNLOADING_GUEST_DRIVER
    jne .rm
    say k_sim_db2
    jmp sim_unload_reply
.rm:
    inc dword [sim_rm_rpcs]
    mov ecx,[sim_wire+16+8]
    sub ecx,32
    mov [sim_body_len],ecx
    lea rsi,[sim_wire+48]
    lea rdi,[sim_body]
    rep movsb
    cmp eax,RPC_FN_STATIC_INFO
    je .static
    cmp eax,RPC_ALLOC
    je .alloc
    cmp eax,RPC_CONTROL
    je .control
    cmp eax,RPC_FN_FREE
    je .free
%if BMB_STEP >= 9
    cmp eax,RPC_FN_SET_PD
    je .setpd
%endif
    say k_sim_rm_unknown
    ret
%if BMB_STEP >= 9
.setpd:
    ; rpc_set_page_directory_v: physAddress +16, numEntries +24, flags +28, hVASpace +32.
    mov eax,[sim_body+32]
    call sim_find
    jz .setpd_bad
    cmp dword [sim_body+24],2
    jne .setpd_bad
    cmp dword [sim_body+28],M2_SETPD_FLAGS
    jne .setpd_bad
    mov rax,[sim_body+16]
    call sim_m2_root
    jmp .setpd_echo
.setpd_bad:
    mov dword [sim_res],0x1f            ; NV_ERR_INVALID_ARGUMENT as rpc_result
.setpd_echo:
    mov ecx,RPC_FN_SET_PD
    jmp .echo
%endif
.static:
    lea rsi,[sim_static]
    mov edx,STATIC_BYTES
    mov ecx,RPC_FN_STATIC_INFO
    jmp sim_post
.alloc:
    ; Client: hParent 0, hObject = hClient. Others: hClient is the live
    ; client and hParent a live object (resserv parent lookup).
    mov eax,[sim_body+4]
    test eax,eax
    jnz .alloc_child
    mov eax,[sim_body+8]
    cmp eax,[sim_body]
    jne .bad_handle
    cmp dword [sim_body+12],M_CL_ROOT
    jne .bad_class
    jmp .alloc_add
.alloc_child:
    call sim_find
    jz .bad_parent
%if BMB_FAULT == 32
    cmp dword [sim_body+12],M2_CL_3D        ; S9o: the golden object
    jne .alive
    ; S9f on HW: GSP-RM logged the alloc, then its GR dump filled the newest
    ; LOGRM pages within 3 s. 3 records, then 250 dump records.
    mov rdx,SIM_REC_SEEN
    mov ecx,3
    call sim_rm_log
    mov rdx,SIM_REC_DUMP
    mov ecx,250
    call sim_rm_log
    mov byte [sim_dead],1               ; consumed, never answered: S9c step 07 on HW
    ret
.alive:
%endif
%if BMB_FAULT == 36
    ; S9l on HW: the golden CAB5 alloc drew MMU_FAULT_QUEUED, OS_ERROR_LOG
    ; (FECS UCODE Fatal Error), RECOVERY_ACTION and RC_TRIGGERED, then its reply.
    ; S9n has no golden CAB5, so the first CAB5 (copy channel, step 18) draws it.
    cmp dword [sim_body+12],M2_CL_DMA
    jne .no_fecs
    lea rsi,[zero8]
    xor edx,edx
    call sim_sfb_push                   ; S9q: one packet first, as GSP-RM does
    mov ecx,0x1005
    call sim_post
    lea rsi,[sim_fecs_errlog]
    mov edx,SIM_FECS_ERRLOG_BYTES
    mov ecx,EV_OS_ERROR_LOG
    call sim_post
    lea rsi,[sim_recovery]
    mov edx,8
    mov ecx,EV_RECOVERY_ACTION
    call sim_post
    lea rsi,[sim_rc_body]
    mov edx,SIM_RC_BYTES
    mov ecx,EV_RC_TRIGGERED
    call sim_post
.no_fecs:
%endif
%if BMB_FAULT == 24
    cmp dword [sim_body+12],M_CL_DEVICE
    je .bad_class
%endif
%if BMB_STEP == 8 && BMB_FAULT == 26
    cmp dword [sim_body+12],M_CL_DEVICE
    je .short_reply
%endif
%if BMB_STEP >= 9
    cmp dword [sim_body+12],M2_CL_GPFIFO
    jne .alloc_add
    call sim_m2_gpfifo_ok
    jnz .alloc_add
    mov dword [sim_res],0x1f            ; NV_ERR_INVALID_ARGUMENT as rpc_result, as S9 on HW
    mov ecx,RPC_ALLOC
    jmp .echo
%endif
.alloc_add:
    mov eax,[sim_nobj]
    cmp eax,SIM_MAXOBJ
    jae .bad_handle
    mov ecx,[sim_body+8]
    lea rdx,[sim_objs]
    mov [rdx+4*rax],ecx
    inc dword [sim_nobj]
%if BMB_STEP >= 9
    cmp dword [sim_body+12],M2_CL_GPFIFO
    jne .alloc_echo
    call sim_m2_channel
.alloc_echo:
%endif
    mov ecx,RPC_ALLOC
    jmp .echo
.bad_class:
    mov dword [sim_body+16],0x22        ; NV_ERR_INVALID_CLASS
    mov ecx,RPC_ALLOC
    jmp .echo
.short_reply:
    lea rsi,[sim_body]
    xor edx,edx                         ; header-only RPC reply (rpc_len=32, 0 body bytes)
    mov ecx,RPC_ALLOC
    jmp sim_post
.bad_parent:
    mov dword [sim_body+16],0x36        ; NV_ERR_INVALID_OBJECT_PARENT
    mov ecx,RPC_ALLOC
    jmp .echo
.bad_handle:
    mov dword [sim_body+16],0x33        ; NV_ERR_INVALID_OBJECT_HANDLE
    mov ecx,RPC_ALLOC
    jmp .echo
.control:
    mov eax,[sim_body+4]
    call sim_find
    jnz .ctl_cmd
    mov dword [sim_body+12],0x33
    jmp .ctl_echo
.ctl_cmd:
    mov eax,[sim_body+8]
    cmp eax,M_CMD_NAME
    je .name
    cmp eax,M_CMD_ARCH
    je .arch
    cmp eax,M_CMD_DI
    je .di
%if BMB_STEP >= 9
    call sim_m2_control
    jmp .ctl_echo
%else
    mov dword [sim_body+12],0x56        ; NV_ERR_NOT_SUPPORTED
    jmp .ctl_echo
%endif
.name:
    lea rsi,[sim_static+M_STATIC_NAME]
    lea rdi,[sim_body+M_CTL_HDR+4]
    mov ecx,64
    rep movsb
    jmp .ctl_echo
.arch:
    mov dword [sim_body+M_CTL_HDR],M_ARCH_GB200
    mov dword [sim_body+M_CTL_HDR+4],2
    mov dword [sim_body+M_CTL_HDR+8],0xa1
    jmp .ctl_echo
.di:
%if BMB_FAULT == 25
    ret                                 ; no reply
%endif
    lea rsi,[sim_di]
    lea rdi,[sim_body+M_CTL_HDR+4]
    mov ecx,SIM_DI_BYTES
    rep movsb
.ctl_echo:
    mov ecx,RPC_CONTROL
    jmp .echo
.free:
    mov eax,[sim_body+8]                ; hObjectOld: the client frees everything
    cmp eax,[sim_objs]
    je .free_all
    mov dword [sim_body+12],0x33
    jmp .free_echo
.free_all:
    mov dword [sim_nobj],0
%if BMB_STEP >= 9
    mov dword [sim_nch],0
%endif
.free_echo:
    mov ecx,RPC_FN_FREE
.echo:
    lea rsi,[sim_body]
    mov edx,[sim_body_len]
    jmp sim_post

; sim_find(eax = handle): ZF clear when it is a live object.
sim_find:
    xor ecx,ecx
.next:
    cmp ecx,[sim_nobj]
    jae .no
    lea rdx,[sim_objs]
    cmp [rdx+4*rcx],eax
    je .yes
    inc ecx
    jmp .next
.yes:
    or ecx,1                            ; ZF = 0
    ret
.no:
    xor ecx,ecx                         ; ZF = 1
    ret
%endif

%if BMB_STEP >= 9
; ---- S9 (M2) model ----
; Channel record (SC_BYTES): handle, ChID, GPFIFO VA, entries, GP_GET, USERD
; device address, class per subchannel.
%define SC_H 0
%define SC_CHID 4
%define SC_GPFIFO 8
%define SC_ENTRIES 16
%define SC_GET 20
%define SC_USERD 24
%define SC_SUBC 32
%define SC_BYTES 64
%define SIM_MAXCH 4
%define SIM_SFB_BYTES 0x1e12c0            ; GMMU static info as HW S9q: 61590 packets
%define SIM_RL_GR 1                     ; sim_di: GR0 on runlist 1
%define SIM_GSP_PDE 0x7bfe00012         ; sim GSP: its page table for [VBASE, +2 MB), in FB
%define SIM_CTX_SIZE 0x3000             ; every GR context buffer (QEMU arena stays small)
%define SIM_QMD5_BYTES 384              ; clcec0qmd.h QMDV05_00 spans bits 3071:0

; sim_m2_gpfifo_ok: GSP's GPFIFO_A alloc checks as the sim models them (header
; above). ZF = 0 accepted, ZF = 1 refused.
sim_m2_gpfifo_ok:
%if BMB_FAULT == 30
    cmp dword [sim_body+4],M_H_DEVICE
    je .no
%endif
    cmp dword [sim_body+M_ALLOC_HDR+CH_IFLAGS],M2_UP_IFLAGS
    jne .no
    cmp dword [sim_body+M_ALLOC_HDR+CH_ENGINE],M2_ENG_GR
    jne .no
    cmp qword [sim_body+M_ALLOC_HDR+CH_USERD_OFF],0
    jne .no
    cmp qword [sim_body+M_ALLOC_HDR+CH_USERD+8],0x200
    jne .no
    mov eax,[sim_body+M_ALLOC_HDR+CH_INST+16]
    cmp eax,M2_ADDR_FBMEM
    je .fb
%if BMB_FAULT == 29
    cmp eax,M2_ADDR_SYSMEM
    je .userd
%endif
    jmp .no
.fb:
    mov rax,[sim_body+M_ALLOC_HDR+CH_INST]
    test eax,0xfff
    jnz .no
    cmp rax,M2_FB_FLOOR
    jb .no
    add rax,[sim_body+M_ALLOC_HDR+CH_INST+8]
    dec rax
    cmp rax,[sim_static+STATIC_REGION_ARRAY+8]  ; region 0 limit
    ja .no
.userd:
    cmp dword [sim_body+4],M2_H_TSG
    jne .yes
    cmp dword [sim_body+M_ALLOC_HDR+CH_USERD+16],M2_ADDR_SYSMEM
    jne .no
.yes:
    or eax,1
    ret
.no:
    xor eax,eax
    ret

; sim_m2_channel: record the GPFIFO channel just allocated (params in
; sim_body). GSP picks the ChID: 0x20 + index. The token control answers the
; bare ChID, as measured by tinygrad (ip.py:615: "gsp only fills in the channel
; id"); the app adds the runlist and bit 30.
sim_m2_channel:
    mov eax,[sim_nch]
    cmp eax,SIM_MAXCH
    jae .out
    imul ecx,eax,SC_BYTES
    lea rdx,[sim_ch]
    add rdx,rcx
    mov ecx,[sim_body+8]
    mov [rdx+SC_H],ecx
    lea ecx,[eax+0x20]
    mov [rdx+SC_CHID],ecx
    mov rcx,[sim_body+M_ALLOC_HDR+CH_GPFIFO]
    mov [rdx+SC_GPFIFO],rcx
    mov ecx,[sim_body+M_ALLOC_HDR+CH_ENTRIES]
    mov [rdx+SC_ENTRIES],ecx
    mov dword [rdx+SC_GET],0
    mov rcx,[sim_body+M_ALLOC_HDR+CH_USERD]
    mov [rdx+SC_USERD],rcx
    inc dword [sim_nch]
.out:
    ret

; sim_m2_ch(eax = handle if edx = SC_H, ChID if edx = SC_CHID): rax = record or 0.
sim_m2_ch:
    lea r8,[sim_ch]
    xor ecx,ecx
.next:
    cmp ecx,[sim_nch]
    jae .no
    cmp [r8+rdx],eax
    je .yes
    add r8,SC_BYTES
    inc ecx
    jmp .next
.yes:
    mov rax,r8
    ret
.no:
    xor eax,eax
    ret

; sim_m2_root(rax = PD4 device address from RESERVED_PDES or SET_PD): both
; VASes must share our one root.
sim_m2_root:
    mov rcx,[sim_pd_root]
    test rcx,rcx
    jz .set
    cmp rcx,rax
    je .set
    push rax
    say k_sim_m2_root
    pop rax
.set:
    mov [sim_pd_root],rax
    ret

; sim_m2_control: the M2 controls (hObject is live). Sets the status field.
sim_m2_control:
    mov eax,[sim_body+8]
    cmp eax,M2_CMD_GRCTX
    je .grctx
    cmp eax,M2_CMD_RESPDES
    je .respdes
    cmp eax,M2_CMD_PROMOTE
    je .promote
    cmp eax,M2_CMD_SCHED
    je .sched
    cmp eax,M2_CMD_TOKEN
    je .token
    cmp eax,M2_CMD_GMMU_INFO
    je .gmmu
    cmp eax,M2_CMD_SFB_REG
    je .sfb_reg
    cmp eax,M2_CMD_SFB_UNREG
    je .sfb_unreg
    mov dword [sim_body+12],0x56        ; NV_ERR_NOT_SUPPORTED
    ret
.gmmu:
    ; S9q: GMMU_GET_STATIC_INFO, non-replayable sizes as GB202 reported (HW S9q):
    ; 0x1E12C0 packet bytes, no metadata.
    mov dword [sim_body+M_CTL_HDR+8],SIM_SFB_BYTES
    mov dword [sim_body+M_CTL_HDR+12],0
    ret
.sfb_reg:
    ; S9q: queue and the first packet page inside the arena, size as given,
    ; non-replayable, and the whole 0x5DE0-byte params (a multi-slot record).
    cmp dword [sim_body+16],SFB_PARAMS
    jne .bad
    cmp dword [sim_body+M_CTL_HDR+8],SIM_SFB_BYTES
    jne .bad
    cmp dword [sim_body+M_CTL_HDR+16+SFB_PTES*8],0
    jne .bad
    mov rax,[sim_body+M_CTL_HDR]
    call sim_pa2host
    test rax,rax
    jz .bad
    mov [sim_sfq],rax
    mov rax,[sim_body+M_CTL_HDR+16]
    call sim_pa2host
    test rax,rax
    jz .bad
    mov [sim_sfb],rax
    ret
.sfb_unreg:
    mov qword [sim_sfq],0
    ret
.grctx:
%if BMB_FAULT == 26
    mov dword [sim_body+12],0x56
    ret
%endif
    cmp dword [sim_body+4],M_H_SUBDEV
    jne .bad
    lea rdx,[sim_body+M_CTL_HDR]
    xor ecx,ecx
.gr_row:
    mov dword [rdx+rcx*8],SIM_CTX_SIZE
    mov dword [rdx+rcx*8+4],0x1000
    inc ecx
    cmp ecx,26
    jb .gr_row
%if BMB_FAULT == 33
    mov dword [rdx+CTX_RTV*8],-1        ; NV_U32_MAX: not on this GPU
%endif
    ret
.respdes:
    cmp dword [sim_body+4],M2_H_VASG
    jne .bad
    ; S9s: CPU-RM's recipe, 2 MB page size, PD4..PD0 for [VBASE, +512 MB);
    ; GSP-RM then owns the server range's PD0 entries (its PTs), written in our
    ; A_RPD0 page: the first one (small half) here.
    cmp dword [sim_body+M_CTL_HDR+RP_NLEVELS],5
    jne .bad
    cmp qword [sim_body+M_CTL_HDR+RP_PAGESIZE],0x200000
    jne .bad
    mov rax,M2_VBASE
    cmp [sim_body+M_CTL_HDR+RP_LO],rax
    jne .bad
    cmp dword [sim_body+M_CTL_HDR+RP_LEVEL+16],M2_GMMU_VIDEO
    jne .bad
    cmp byte [sim_body+M_CTL_HDR+RP_LEVEL+116],21
    jne .bad
    mov rax,[sim_body+M_CTL_HDR+RP_LEVEL+96]
    sub rax,[sim_body+M_CTL_HDR+RP_LEVEL]
    cmp rax,A_RPD0
    jne .bad
    mov rax,SIM_GSP_PDE
    mov [sim_fbpt+A_RPD0+8],rax
    mov rax,[sim_body+M_CTL_HDR+RP_LEVEL]
    jmp sim_m2_root
.sched:
    cmp dword [sim_body+4],M2_H_TSG
    jne .bad
    cmp byte [sim_body+M_CTL_HDR],1
    jne .bad
    ret
.token:
    mov eax,[sim_body+4]
    mov edx,SC_H
    call sim_m2_ch
    test rax,rax
    jz .bad
    mov eax,[rax+SC_CHID]
    mov [sim_body+M_CTL_HDR],eax
    ret
.promote:
    ; Every entry: phys (when size) inside the arena (physAttr COH_SYS) or the
    ; FB slab past the instance blocks (VIDMEM; 33 refuses that), virt (when
    ; given) walking to the phys, or at least mapped when virt only.
    push rbx
    push r12
    push r13
    mov eax,[sim_body+M_CTL_HDR+PR_OBJECT]
    mov edx,SC_H
    call sim_m2_ch
    test rax,rax
    jz .pr_bad
    mov r12d,[sim_body+M_CTL_HDR+PR_COUNT]
    cmp r12d,16
    ja .pr_bad
    lea rbx,[sim_body+M_CTL_HDR+PR_ENTRY]
.pr_row:
    test r12d,r12d
    jz .pr_ok
    xor r13d,r13d                       ; device address of phys, 0 if none
    cmp qword [rbx+16],0
    je .pr_virt
    test byte [rbx+24],3
    jz .pr_fb
    cmp dword [rbx+24],M2_PHYS_ATTR
    jne .pr_bad
    mov rax,[rbx]
    add rax,[rbx+16]
    dec rax
    call sim_pa2host
    test rax,rax
    jz .pr_bad
    mov rax,[rbx]
    call sim_pa2host
    test rax,rax
    jz .pr_bad
    mov r13,[rbx]
    jmp .pr_virt
.pr_fb:
%if BMB_FAULT == 33
    jmp .pr_bad
%endif
    cmp dword [rbx+24],M2_PHYS_ATTR_FB
    jne .pr_bad
    mov rax,[m2_fb]
    add rax,A_CTX
    cmp [rbx],rax
    jb .pr_bad
    mov rax,[rbx]
    add rax,[rbx+16]
    mov rdx,[m2_fb]
    add rdx,M2_FB_BYTES
    cmp rax,rdx
    ja .pr_bad
    mov r13,[rbx]
    bts r13,63
.pr_virt:
    mov rax,[rbx+8]
    test rax,rax
    jz .pr_next
    call sim_va2pa
    cmp rax,-1
    je .pr_bad
    test r13,r13
    jz .pr_next
    cmp rax,r13
    jne .pr_bad
.pr_next:
    add rbx,32
    dec r12d
    jmp .pr_row
.pr_bad:
    mov dword [sim_body+12],0x1f        ; NV_ERR_INVALID_ARGUMENT
.pr_ok:
    pop r13
    pop r12
    pop rbx
    ret
.bad:
    mov dword [sim_body+12],0x1f
    ret

%if BMB_FAULT == 36
; sim_sfb_push: S9q. With a shadow fault buffer registered, write one packet
; at putIdx (sim_fault_pkt, clc369.h layout) and advance putIdx. Keeps rsi, rdx.
sim_sfb_push:
    push rdx
    mov rdx,[sim_sfq]
    test rdx,rdx
    jz .out
    push rsi
    mov rax,[rdx+SFQ_PUT]
    shl rax,5
    mov rdi,[sim_sfb]
    add rdi,rax
    lea rsi,[sim_fault_pkt]
    mov ecx,32
    rep movsb
    inc qword [rdx+SFQ_PUT]
    pop rsi
.out:
    pop rdx
    ret
%endif

; sim_pa2host(rax = device address): rax = host address inside the arena, or 0.
sim_pa2host:
    sub rax,[m2_dev]
    jb .no
    cmp rax,[m2_size]
    jae .no
    add rax,[m2_host]
    ret
.no:
    xor eax,eax
    ret

; sim_va2host(rax = GPU VA): host address of a sysmem page, or 0 (unmapped,
; or an FB page: the sim GPU touches only sysmem). Keeps rbx, rbp, r11-r15.
sim_va2host:
    call sim_va2pa
    cmp rax,-1
    je .no
    bt rax,63
    jc .no
    jmp sim_pa2host
.no:
    xor eax,eax
    ret

; sim_tb2host(rax = FB address of a table page): rax = its host address in
; sim_fbpt (what fb_page wrote), or 0.
sim_tb2host:
    sub rax,[m2_tbase]
    jb .no
    cmp rax,[m2_tbytes]
    jae .no
    lea rdx,[sim_fbpt]
    add rax,rdx
    ret
.no:
    xor eax,eax
    ret

; sim_va2pa(rax = GPU VA): the MMU v3 walk from sim_pd_root (PD4 2 entries,
; PD3, PD2, PD1, PD0 dual entries on the small half, PT), all tables in the
; sim FB (sim_tb2host); every PDE must be 0x12 (VIDEO) in bits 5:0, the PTE
; 0x60D (sysmem) or 0x601 (FB) in bits 11:0.
; rax = device address (bit 63 set for FB), or -1. Keeps rbx, rbp, r11-r15.
sim_va2pa:
    mov r8,rax
    shr rax,57
    jnz .no
    mov rax,[sim_pd_root]
    lea r9,[sim_m2_shifts]
    mov r10d,4
.lv:
    call sim_tb2host
    test rax,rax
    jz .no
    movzx ecx,byte [r9]
    mov rdx,r8
    shr rdx,cl
    and edx,0x1ff
    mov rax,[rax+rdx*8]
    mov rdx,rax
    and edx,0x3f
    cmp edx,M2_PDE_VID
    jne .no
    mov rdx,0xffffffffff000
    and rax,rdx
    inc r9
    dec r10d
    jnz .lv
    call sim_tb2host                    ; PD0
    test rax,rax
    jz .no
    mov rdx,r8
    shr rdx,21
    and edx,0xff
    shl edx,4
    mov rax,[rax+rdx+8]
    mov rdx,rax
    and edx,0x3f
    cmp edx,M2_PDE_VID
    jne .no
    mov rdx,0xffffffffff000
    and rax,rdx
    call sim_tb2host                    ; PT
    test rax,rax
    jz .no
    mov rdx,r8
    shr rdx,12
    and edx,0x1ff
    mov rax,[rax+rdx*8]
    mov rdx,rax
    and edx,0xfff
    xor ecx,ecx
    cmp edx,M2_PTE
    je .pte
    cmp edx,M2_PTE_VID
    jne .no
    inc ecx
.pte:
    mov rdx,0xffffffffff000
    and rax,rdx
    mov rdx,r8
    and edx,0xfff
    or rax,rdx
    test ecx,ecx
    jz .done
    bts rax,63
.done:
    ret
.no:
    mov rax,-1
    ret

; sim_m2_db(esi = value written to W12): must be ChID | GR runlist << 16 |
; 1 << 30 of a recorded channel; runs its GPFIFO from GP_GET to USERD GP_PUT.
; Called from sim_wr32 (rbx, rbp, r12-r15 saved there).
sim_m2_db:
%if BMB_FAULT == 27
    ret
%endif
    mov eax,esi
    and eax,0xffff0000
    cmp eax,(1 << 30) | (SIM_RL_GR << 16)
    jne .bad_tok
    movzx eax,si
    mov edx,SC_CHID
    call sim_m2_ch
    test rax,rax
    jz .bad_tok
    mov rbx,rax
    mov [sim_m2_cur],rax
    mov rax,[rbx+SC_USERD]
    call sim_pa2host
    test rax,rax
    jz .bad_dma
    mov r12,rax                         ; USERD host
.entry:
    mov eax,[rbx+SC_GET]
    cmp eax,[r12+USERD_GPPUT]
    je .done
    mov rax,[rbx+SC_GPFIFO]
    mov ecx,[rbx+SC_GET]
    lea rax,[rax+rcx*8]
    call sim_va2host
    test rax,rax
    jz .bad_dma
    mov rax,[rax]
    mov r14,rax
    shr r14,42
    and r14d,0x1fffff                   ; GP_ENTRY1_LENGTH (dwords)
    mov r15,0xfffffffffc
    and r15,rax                         ; GP_ENTRY0_GET | GP_ENTRY1_GET_HI
    call sim_m2_pb
    mov eax,[rbx+SC_GET]
    inc eax
    cmp eax,[rbx+SC_ENTRIES]
    jb .wrap
    xor eax,eax
.wrap:
    mov [rbx+SC_GET],eax
    mov [r12+USERD_GPGET],eax
    jmp .entry
.done:
    ret
.bad_tok:
    say k_sim_m2_tok
    ret
.bad_dma:
    say k_sim_m2_dma
    ret

; sim_m2_pb(r15 = pushbuffer VA, r14d = dwords): incrementing method headers
; only; each method goes to sim_m2_method. Keeps rbx, r12, r13.
sim_m2_pb:
    push rbx
    push r12
    push r13
    test r14d,r14d
    jz .out
    mov rax,r15
    call sim_va2host
    test rax,rax
    jz .dma
    mov r12,rax
    lea rax,[r15+r14*4-4]
    call sim_va2host
    sub rax,r12
    lea rcx,[r14*4-4]
    cmp rax,rcx
    jne .dma                            ; must be contiguous (one arena page run)
    xor ebx,ebx
.hdr:
    cmp ebx,r14d
    jae .out
    mov eax,[r12+rbx*4]
    inc ebx
    mov ecx,eax
    shr ecx,29
    cmp ecx,1                           ; SEC_OP INC_METHOD
    jne .bad
    mov r13d,eax
.data:
    mov ecx,r13d
    shr ecx,16
    and ecx,0x1fff
    jz .hdr
    cmp ebx,r14d
    jae .bad
    mov esi,[r12+rbx*4]
    inc ebx
    mov edi,r13d
    and edi,0xfff
    shl edi,2
    mov edx,r13d
    shr edx,13
    and edx,7
    call sim_m2_method
    inc r13d                            ; next method
    sub r13d,1 << 16                    ; one data dword fewer
    jmp .data
.bad:
    say k_sim_m2_hdr
    jmp .out
.dma:
    say k_sim_m2_dma
.out:
    pop r13
    pop r12
    pop rbx
    ret

; sim_m2_method(edx = subchannel, edi = method byte address, esi = data).
sim_m2_method:
    cmp edi,0x100
    jae .class
    test edi,edi
    jnz .host
    mov rax,[sim_m2_cur]                ; SET_OBJECT: class on this subchannel
    mov [rax+SC_SUBC+rdx*4],esi
    ret
.host:
    cmp edi,NVC56F_SEM_ADDR_LO
    jb .unknown
    cmp edi,NVC56F_SEM_EXECUTE
    ja .unknown
    je .sem_exec
    lea rax,[sim_sem]
    mov [rax+rdi-NVC56F_SEM_ADDR_LO],esi    ; ADDR_LO, ADDR_HI, PAYLOAD_LO, PAYLOAD_HI
    ret
.sem_exec:
    mov eax,esi
    and eax,7
    cmp eax,1                           ; OPERATION_RELEASE
    jne .unknown
    mov rax,[sim_sem]
    push rsi
    call sim_va2host
    pop rsi
    test rax,rax
    jz .dma
    mov rdx,[sim_sem+8]
    test esi,1 << 24                    ; PAYLOAD_SIZE_64BIT
    jz .sem32
    mov [rax],rdx
    ret
.sem32:
    mov [rax],edx
    ret
.class:
    mov rax,[sim_m2_cur]
    mov eax,[rax+SC_SUBC+rdx*4]
    cmp eax,M2_CL_COMPUTE
    je .compute
    cmp eax,M2_CL_DMA
    je .copy
    jmp .unknown
.compute:
    cmp edi,NVC7C0_SEND_PCAS_A
    jne .c1
    mov [sim_pcas],esi
    ret
.c1:
    cmp edi,NVC7C0_SEND_SIGNALING_PCAS2_B
    jne .c2
    cmp esi,NVC7C0_PCAS_PREFETCH_SCHEDULE
    jne .unknown
    jmp sim_m2_launch
.c2:
    cmp edi,NVC7C0_INV_SHADER_CACHES_NO_WFI
    je .ok
    mov eax,edi
    and eax,~4
    cmp eax,NVC7C0_SET_SHADER_LOCAL_MEM_WIN_A
    je .ok
    cmp eax,NVC7C0_SET_SHADER_SHARED_MEM_WIN_A
    je .ok
    jmp .unknown
.copy:
    mov eax,edi
    sub eax,NVC7B5_OFFSET_IN_UPPER
    cmp eax,16
    jae .k1
    lea rcx,[sim_cp]
    mov [rcx+rax],esi                   ; IN_UPPER, IN_LOWER, OUT_UPPER, OUT_LOWER
    ret
.k1:
    cmp edi,NVC7B5_LINE_LENGTH_IN
    jne .k2
    mov [sim_cp_len],esi
    ret
.k2:
    cmp edi,NVC7B5_LAUNCH_DMA
    jne .unknown
    cmp esi,NVC7B5_DMA_COPY_PITCH_NP
    jne .unknown
    jmp sim_m2_copy
.ok:
    ret
.unknown:
    inc dword [sim_unknown]
    say k_sim_m2_mthd
    ret
.dma:
    say k_sim_m2_dma
    ret

; sim_m2_copy: LINE_LENGTH_IN bytes from OFFSET_IN to OFFSET_OUT, a dword at a
; time through the page walk.
sim_m2_copy:
    push rbx
    push r12
    push r13
    mov ebx,[sim_cp+4]
    mov eax,[sim_cp]
    shl rax,32
    or rbx,rax                          ; source VA
    mov r12d,[sim_cp+12]
    mov eax,[sim_cp+8]
    shl rax,32
    or r12,rax                          ; destination VA
    mov r13d,[sim_cp_len]
    shr r13d,2
.lp:
    test r13d,r13d
    jz .out
    mov rax,rbx
    call sim_va2host
    test rax,rax
    jz .dma
    mov r11d,[rax]
    mov rax,r12
    call sim_va2host
    test rax,rax
    jz .dma
    mov [rax],r11d
    add rbx,4
    add r12,4
    dec r13d
    jmp .lp
.dma:
    say k_sim_m2_dma
.out:
    pop r13
    pop r12
    pop rbx
    ret

; sim_m2_launch: the QMD at SEND_PCAS_A << 8, read at clcec0qmd.h QMDV05_00
; positions: QMD_MAJOR_VERSION 471:468 = 5, SASS_VERSION 455:448 = 0xA4,
; QMD_TYPE 153:151 = GRID_CTA, CONSTANT_BUFFER_VALID(0) 1856, program
; 1076:1024 << 4 mapped, CTA_THREAD_DIMENSION0 1103:1088 x GRID_WIDTH
; 1279:1248 threads, cbuf0 1394:1344 << 6; out = cbuf0[0x160], add =
; cbuf0[0x168]; then RELEASE_ENABLE(0) 288 -> SEMAPHORE0 address 536:480,
; payload 607:544 (64-bit when RELEASE_PAYLOAD64B(0) 300).
sim_m2_launch:
    push rbx
    push r12
    push r13
    push r14
    mov eax,[sim_pcas]
    shl rax,8
    mov r13,rax
    call sim_va2host
    test rax,rax
    jz .dma
    mov rbx,rax
    lea rax,[r13+SIM_QMD5_BYTES-1]
    call sim_va2host
    sub rax,rbx
    cmp rax,SIM_QMD5_BYTES-1
    jne .dma
    mov eax,[rbx+14*4]
    mov ecx,eax
    shr ecx,20
    and ecx,0xf
    cmp ecx,5
    jne .bad_qmd
    cmp al,0xa4
    jne .bad_qmd
    mov eax,[rbx+4*4]
    shr eax,23
    and eax,7
    cmp eax,2
    jne .bad_qmd
    test byte [rbx+58*4],1
    jz .bad_qmd
    mov eax,[rbx+33*4]
    and eax,0x1fffff
    shl rax,32
    mov ecx,[rbx+32*4]
    or rax,rcx
    shl rax,4
    call sim_va2host
    test rax,rax
    jz .dma
    mov eax,[rbx+43*4]
    and eax,0x7ffff
    shl rax,32
    mov ecx,[rbx+42*4]
    or rax,rcx
    shl rax,6
    add rax,0x160
    call sim_va2host
    test rax,rax
    jz .dma
    mov r12,[rax]                       ; out VA
    mov r14d,[rax+8]                    ; add
    movzx r13d,word [rbx+34*4]
    imul r13d,[rbx+39*4]
    cmp r13d,1024
    ja .bad_qmd
    push rbp
    xor ebp,ebp
.thread:
    cmp ebp,r13d
    jae .threads_done
    lea rax,[r12+rbp*4]
    call sim_va2host
    test rax,rax
    jz .thread_dma
    lea ecx,[rbp+rbp*2]
    add ecx,r14d
%if BMB_FAULT == 28
    cmp ebp,77
    jne .store
    inc ecx
.store:
%endif
    mov [rax],ecx
    inc ebp
    jmp .thread
.thread_dma:
    pop rbp
    jmp .dma
.threads_done:
    pop rbp
    test byte [rbx+9*4],1               ; RELEASE_ENABLE(0)
    jz .out
    mov eax,[rbx+16*4]
    and eax,0x1ffffff
    shl rax,32
    mov ecx,[rbx+15*4]
    or rax,rcx
    call sim_va2host
    test rax,rax
    jz .dma
    mov rdx,[rbx+17*4]
    test dword [rbx+9*4],1 << 12        ; RELEASE_PAYLOAD64B(0)
    jz .rel32
    mov [rax],rdx
    jmp .out
.rel32:
    mov [rax],edx
    jmp .out
.bad_qmd:
    say k_sim_m2_qmd
    jmp .out
.dma:
    say k_sim_m2_dma
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%endif

; sim_pop_cmd(ebx = expected function): eax = 1 if the next CMDQ message
; is that RPC.
sim_pop_cmd:
    mov rdi,[buf_host+8*D10]
    add rdi,0x1000
    lea rsi,[rdi+0x40000]
    lea rdx,[sim_wire]
    mov ecx,65536
    call queue_pop
    test rax,rax
    jz .no
    cmp [sim_wire+16+12],ebx
    jne .no
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; sim_post(rsi = body, edx = bytes, ecx = function): one STATQ message.
sim_post:
    lea rdi,[sim_wire]
    mov r8d,[sim_tx_seq]
    mov r9d,[sim_rpc_seq]
    call rpc_wire
    test rax,rax
    jz .out
    ; rpc_result = sim_res (0 unless a fault set it), private 0, checksum again.
    mov ecx,[sim_res]
    mov [sim_wire+16+16],ecx
    mov dword [sim_wire+16+20],0
    mov dword [sim_res],0
    mov dword [sim_wire+8],0
    push rax
    lea rsi,[sim_wire]
    mov rcx,rax
    call xor_fold
    mov [sim_wire+8],eax
    pop rax
    inc dword [sim_tx_seq]
    inc dword [sim_rpc_seq]
    mov rcx,rax
    mov rdi,[buf_host+8*D10]
    add rdi,0x41000
    lea rsi,[rdi-0x40000]
    lea rdx,[sim_wire]
    call queue_push
.out:
    ret

; OVMF leaves the edu device with command 0x0007 (I/O, memory and bus master
; on; measured in QEMU). The 5090 starts at 0x0002 (05), so the test build
; first turns the edu bus master off through firmware (Attributes Disable).
; From then on B0, B3 and B12 see the real command register.
sim_setup:
    mov rdi,[pci_io]
    mov esi,3                           ; EfiPciIoAttributeOperationDisable
    mov edx,ATTR_BUS_MASTER
    xor ecx,ecx
    mov rax,[rdi+PCI_IO_ATTRIBUTES]
    call efi_call
    push rax
    say k_sim_setup
    pop rax
    mov ecx,16
    call print_hex
    say k_nl
    ret

; Config-space view: fault 13 reports bus master already on at B0.
sim_cfg:
%if BMB_FAULT == 13
    cmp edx,4
    jne .out
    or eax,4
.out:
%endif
    ret

sim_after_load:
%if BMB_FAULT == 12
    cmp r12d,2
    jne .out
    xor byte [fmc_hash],1
.out:
%endif
    ret

; B4 entry hook: fault 15 tries one write outside the allow-list. eax = 0 then.
sim_b4:
%if BMB_FAULT == 15
    mov edi,NV_PFSP_QUEUE_TAIL0
    mov esi,0x123
    jmp gpu_wr32
%else
    mov eax,1
    ret
%endif

%ifdef BMB_DUMP
; DUMPV <name> <hex64> and DUMPB <name> <offset> <16 bytes hex> lines for
; tests/bmb_reference.py.
dump_all:
    push rbx
    push r12
    push r13
    xor ebx,ebx
.dev:
    lea rdi,[dump_dname]
    lea eax,[rbx+'0']
    mov [rdi+1],al
    lea rax,[buf_dev]
    mov rax,[rax+rbx*8]
    call dump_val
    inc ebx
    cmp ebx,NBUF
    jb .dev
    lea rbx,[dump_vals]
.val:
    mov rax,[rbx]
    test rax,rax
    jz .bytes
    lea rdi,[image]
    add rdi,rax                         ; name
    mov rax,[rbx+8]
    lea rcx,[image]
    add rax,rcx
    movzx ecx,byte [rbx+16]             ; width
    cmp ecx,8
    je .q
    mov eax,[rax]
    jmp .v
.q:
    mov rax,[rax]
.v:
    call dump_val
    add rbx,24
    jmp .val
.bytes:
    mov rsi,[buf_host+8*D2]
    lea rdi,[dn_fmc]
    mov edx,FMC_PARAMS_BYTES
    call dump_bytes
    mov rsi,[buf_host+8*D3]
    lea rdi,[dn_wpr]
    mov edx,WPR_BYTES
    call dump_bytes
    mov rsi,[buf_host+8*D9]
    lea rdi,[dn_rmargs]
    mov edx,RMARGS_BYTES
    call dump_bytes
    mov rsi,[buf_host+8*D8]
    lea rdi,[dn_libos]
    mov edx,9*32
    call dump_bytes
    lea r12,[libos_logs]
    xor r13d,r13d
.log:
    lea rdi,[dump_lname]
    lea eax,[r13+'0']
    mov [rdi+3],al
    movzx eax,word [r12]
    shl rax,12
    mov rsi,[buf_host+8*D8]
    add rsi,rax
    push rsi
    mov edx,24
    call dump_bytes
    pop rsi
    movzx eax,word [r12+2]
    lea rsi,[rsi+rax*8]
    lea rdi,[dump_ename]
    lea eax,[r13+'0']
    mov [rdi+3],al
    mov edx,8
    call dump_bytes
    add r12,LIBOS_LOG_ENTRY
    inc r13d
    cmp r13d,8
    jb .log
    mov rsi,[buf_host+8*D5]
    lea rdi,[dn_root]
    mov edx,16
    call dump_bytes
    mov rsi,[buf_host+8*D5]
    add rsi,4096
    lea rdi,[dn_mid]
    mov edx,RADIX_LEAF*8
    call dump_bytes
    mov rsi,[buf_host+8*D5]
    add rsi,8192
    lea rdi,[dn_leaf0]
    mov edx,16
    call dump_bytes
    mov rsi,[buf_host+8*D5]
    add rsi,8192+(FRAMES-1)*8
    lea rdi,[dn_leafn]
    mov edx,8
    call dump_bytes
    mov rsi,[buf_host+8*D6]
    lea rdi,[dn_sig]
    mov edx,32
    call dump_bytes
    mov rsi,[buf_host+8*D10]
    lea rdi,[dn_qpte]
    mov edx,16
    call dump_bytes
    mov rsi,[buf_host+8*D10]
    add rsi,128*8
    lea rdi,[dn_qpten]
    mov edx,8
    call dump_bytes
    mov rsi,[buf_host+8*D10]
    add rsi,0x1000
    lea rdi,[dn_cmdq]
    mov edx,64
    call dump_bytes
%if QUEUE_PREFILL
    mov rsi,[buf_host+8*D10]
    add rsi,0x2000
    lea rdi,[dn_cmd0]
    mov edx,1024
    call dump_bytes
    mov rsi,[buf_host+8*D10]
    add rsi,0x3000
    lea rdi,[dn_cmd1]
    mov edx,256
    call dump_bytes
%endif
    lea rsi,[cot_msg]
    lea rdi,[dn_cot]
    mov edx,COT_BYTES
    call dump_bytes
    say k_dump_end
    pop r13
    pop r12
    pop rbx
    ret

; dump_val(rdi = name, rax = value)
dump_val:
    push rax
    push rdi
    say k_dumpv
    pop rdi
    call puts
    say k_space
    pop rax
    mov ecx,16
    call print_hex
    say k_nl
    ret

; dump_bytes(rdi = name, rsi = source, edx = length), 16 bytes per line.
dump_bytes:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13,rsi
    mov r14d,edx
    xor ebx,ebx
.line:
    cmp ebx,r14d
    jae .done
    lea rdi,[dump_line]
    mov rsi,r12
.name:
    lodsb
    test al,al
    jz .named
    stosb
    jmp .name
.named:
    mov al,' '
    stosb
    mov eax,ebx
    mov ecx,4
    call hex_into
    mov al,' '
    stosb
    xor ecx,ecx
.byte:
    lea eax,[rbx+rcx]
    cmp eax,r14d
    jae .end
    cmp ecx,16
    jae .end
    movzx eax,byte [r13+rax]
    push rcx
    mov ecx,2
    call hex_into
    pop rcx
    inc ecx
    jmp .byte
.end:
    mov word [rdi],10
    say k_dumpb
    lea rdi,[dump_line]
    call puts
    add ebx,16
    jmp .line
.done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; hex_into: the low ecx nibbles of eax at rdi, rdi advanced.
hex_into:
    lea r8,[hex_digits]
    add rdi,rcx
    push rdi
.d:
    dec rdi
    mov edx,eax
    and edx,15
    mov dl,[r8+rdx]
    mov [rdi],dl
    shr eax,4
    dec ecx
    jnz .d
    pop rdi
    ret
%endif
