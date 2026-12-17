; ============================================================================
; drivers/amd_polaris10/polaris_data.inc - Polaris driver data (data section)
; ============================================================================

; --- Hand-assembled gfx803 (GCN3 encoding, VI) M2 smoke kernel ---------------
; s[0:1] = kernarg (COMPUTE_USER_DATA_0/1), s2 = workgroup id X, v0 = tid.x
; kernarg: +0 V# (16 B, raw buffer over out[]), +16 base (u32)
; Check with: python3 tools/check_gfx803.py  (llvm-mc -mcpu=gfx803)
align 256, db 0
pol_kernel:
    dd 0xc00a0100, 0x00000000   ; s_load_dwordx4 s[4:7], s[0:1], 0x0
    dd 0xc0020200, 0x00000010   ; s_load_dword s8, s[0:1], 0x10
    dd 0xbf8c007f               ; s_waitcnt lgkmcnt(0)
    dd 0x8e098802               ; s_lshl_b32 s9, s2, 8
    dd 0x32020009               ; v_add_u32_e32 v1, vcc, s9, v0
    dd 0x10040283               ; v_mul_u32_u24_e32 v2, 3, v1
    dd 0x32040408               ; v_add_u32_e32 v2, vcc, s8, v2
    dd 0x24060282               ; v_lshlrev_b32_e32 v3, 2, v1
    dd 0xe0701000, 0x80010203   ; buffer_store_dword v2, v3, s[4:7], 0 offen
    dd 0xbf8c0f70               ; s_waitcnt vmcnt(0)
    dd 0xbf810000               ; s_endpgm
    times 8 dd 0xbf800000       ; s_nop 0 (instruction prefetch padding)
pol_kernel_end:
POL_KERNEL_SIZE equ (pol_kernel_end - pol_kernel)

; --- amdgpu firmware, copied from /lib/firmware/amdgpu by the Makefile -------
; The SMU loads the gfx/SDMA images (polaris_smu.inc); the SMC image is chosen
; at run time from SMU_FIRMWARE.SMU_SEL and the PCI revision (kicker parts).
align 16, db 0
pol_fw_rlc:
    incbin "build/polaris10_rlc.bin"
pol_fw_rlc_end:
POL_FW_RLC_SIZE equ (pol_fw_rlc_end - pol_fw_rlc)
align 16, db 0
pol_fw_mec:
    incbin "build/polaris10_mec.bin"
pol_fw_mec_end:
POL_FW_MEC_SIZE equ (pol_fw_mec_end - pol_fw_mec)
align 16, db 0
pol_fw_ce:
    incbin "build/polaris10_ce.bin"
pol_fw_ce_end:
POL_FW_CE_SIZE equ (pol_fw_ce_end - pol_fw_ce)
align 16, db 0
pol_fw_pfp:
    incbin "build/polaris10_pfp.bin"
pol_fw_pfp_end:
POL_FW_PFP_SIZE equ (pol_fw_pfp_end - pol_fw_pfp)
align 16, db 0
pol_fw_me:
    incbin "build/polaris10_me.bin"
pol_fw_me_end:
POL_FW_ME_SIZE equ (pol_fw_me_end - pol_fw_me)
align 16, db 0
pol_fw_sdma:
    incbin "build/polaris10_sdma.bin"
pol_fw_sdma_end:
POL_FW_SDMA_SIZE equ (pol_fw_sdma_end - pol_fw_sdma)
align 16, db 0
pol_fw_sdma1:
    incbin "build/polaris10_sdma1.bin"
pol_fw_sdma1_end:
POL_FW_SDMA1_SIZE equ (pol_fw_sdma1_end - pol_fw_sdma1)
align 16, db 0
pol_fw_smc:
    incbin "build/polaris10_smc.bin"
pol_fw_smc_end:
POL_FW_SMC_SIZE equ (pol_fw_smc_end - pol_fw_smc)
align 16, db 0
pol_fw_smc_sk:
    incbin "build/polaris10_smc_sk.bin"
pol_fw_smc_sk_end:
POL_FW_SMC_SK_SIZE equ (pol_fw_smc_sk_end - pol_fw_smc_sk)
align 16, db 0
pol_fw_k_smc:
    incbin "build/polaris10_k_smc.bin"
pol_fw_k_smc_end:
POL_FW_K_SMC_SIZE equ (pol_fw_k_smc_end - pol_fw_k_smc)
align 16, db 0
pol_fw_k2_smc:
    incbin "build/polaris10_k2_smc.bin"
pol_fw_k2_smc_end:
POL_FW_K2_SMC_SIZE equ (pol_fw_k2_smc_end - pol_fw_k2_smc)

; --- gfx803 kernel pack (kernels/gfx803, built by tools/build_gfx803.py) -------
align 256, db 0
pol_g803_blob:
    incbin "build/gfx803_kernels.bin"
align 16, db 0
pol_g803_tests:
    incbin "build/gfx803_tests.bin"
align 16, db 0
pol_m3_absmask:   times 4 dd 0x7fffffff
pol_m3_f1:        dd 0x3f800000         ; 1.0
pol_m3_f3:        dd 0x40400000         ; 3.0
pol_m3_invdim:    dd 0x3a800000         ; 1/1024
pol_m3_eps:       dd 0x358637bd         ; 1e-6

; --- Strings -----------------------------------------------------------------
k_pol_none:    db `GPU: no AMD Polaris (1002:67df/6fdf/67c4/67c7) found\r\n`,0
k_pol_nommio:  db `POLARIS: BAR0/BAR5 not assigned or not described by firmware\r\n`,0
k_pol_fixbar:  db `POLARIS: firmware gave no BAR2/BAR5 size, using 2 MiB / 256 KiB for BDF=`,0
k_pol_cmd:     db `POLARIS PCI_CMD=`,0
k_pol_vram:    db `BAR0(VRAM)=`,0
k_pol_len:     db ` len=`,0
k_pol_db:      db ` BAR2(DB)=`,0
k_pol_mmio:    db ` BAR5(MMIO)=`,0
k_pol_memsize: db `CONFIG_MEMSIZE(MiB)=`,0
k_pol_fbloc:   db ` MC_VM_FB_LOCATION=`,0
k_pol_gbaddr:  db ` GB_ADDR_CONFIG=`,0
k_pol_grbm:    db `GRBM_STATUS=`,0
k_pol_srbm:    db ` SRBM_STATUS=`,0
k_pol_mec:     db ` CP_MEC_CNTL=`,0
k_pol_rlc:     db ` RLC_CNTL=`,0
k_pol_vmctx0:  db ` VM_CONTEXT0_CNTL=`,0
k_pol_temp:    db `SMC CTF_TEMP(C)=`,0
k_pol_fbmc:    db `M2 FB MC base=`,0
k_pol_vbytes:  db ` VRAM bytes=`,0
k_pol_work:    db `M2 work MC=`,0
k_pol_workcpu: db ` CPU=`,0
k_pol_alias:   db `M2 BAR0/VRAM alias mismatch MM_DATA=`,0
k_pol_mecok:   db `M2 SMU loaded ucodes, RLC restarted, MEC enabled. MEC ver=`,0
k_pol_hqdok:   db `M2 HQD ME1/P0/Q0 VMID0 CP_HQD_ACTIVE=`,0
k_pol_launch:  db `M2 Launching 256-thread gfx803 kernel on REAL Polaris (ZERO LINUX) PM4 dwords=`,0
k_pol_fenceok: db `M2 RELEASE_MEM fence signaled rptr=`,0
k_pol_pass:    db `*** M2 PASS: 256/256 gfx803 THREADS VERIFIED ON POLARIS (ZERO LINUX!) *** out[0]=`,0
k_pol_o255:    db ` out[255]=`,0
k_pol_mis:     db `M2 GCN MISMATCH tid=`,0
k_pol_got:     db ` got=`,0
k_pol_exp:     db ` exp=`,0
k_pol_tmo:     db `M2 fence TIMEOUT (2 s)`,0
k_pol_rerun:   db `GPU: the Polaris bring-up already ran on this boot; reset the machine to run it again`,0
k_pol_act:     db `HQD_ACTIVE=`,0
k_pol_rptr:    db ` PQ_RPTR=`,0
k_pol_wptr:    db ` PQ_WPTR=`,0
k_pol_pqc:     db ` PQ_CONTROL=`,0
k_pol_dbc:     db ` DB_CONTROL=`,0
k_pol_dbap:    db ` DB_APER_EN=`,0
k_pol_grbm2:   db ` GRBM_STATUS2=`,0
k_pol_cpcst:   db `CPC_STATUS=`,0
k_pol_cpcbusy: db ` CPC_BUSY=`,0
k_pol_cpcstall: db ` CPC_STALL1=`,0
k_pol_cpfst:   db ` CPF_STATUS=`,0
k_pol_cpfbusy: db ` CPF_BUSY=`,0
k_pol_rlcstat: db ` RLC_STAT=`,0
k_pol_rlcgpm:  db ` RLC_GPM_STAT=`,0
k_pol_cpsched: db ` RLC_CP_SCHED=`,0
k_pol_hdump:   db `MEC1 HEADER_DUMP: `,0
k_pol_smcpc:   db `SMC_PC=`,0
k_pol_smcpc2:  db ` SMC_PC'=`,0
k_pol_fwflags: db ` FW_FLAGS=`,0
k_pol_rcuev:   db ` RCU_UC_EVENTS=`,0
k_pol_smcrst:  db ` SMC_RST=`,0
k_pol_smcclk:  db ` SMC_CLK0=`,0
k_pol_hqderr:  db ` HQD_ERROR=`,0
k_pol_smc_pc:  db `SMC_PC=`,0
k_pol_smufw:   db ` SMU_FIRMWARE=`,0
k_pol_smc_running: db `SMC RAM firmware already running`,0
k_pol_fw_smc:  db `SMC: uploading polaris10_smc.bin`,0
k_pol_fw_ksmc: db `SMC: uploading polaris10_k_smc.bin (P20 kicker)`,0
k_pol_fw_k2smc: db `SMC: uploading polaris10_k2_smc.bin (P30 kicker)`,0
k_pol_fw_smcsk: db `SMC: uploading polaris10_smc_sk.bin`,0
k_pol_smustat: db `SMU_STATUS=`,0
k_pol_smc_up:  db `SMC started PC=`,0
k_pol_softregs: db `SMU soft_regs_start=`,0
k_pol_smumsg:  db `SMU_DRAM_ADDR resp=`,0
k_pol_toc:     db `SMU TOC entries=`,0
k_pol_tocmc:   db ` TOC MC=`,0
k_pol_loadmsg: db `LoadUcodes resp=`,0
k_pol_ldstat:  db ` UcodeLoadStatus=`,0
k_pol_sdma_ok: db `M2b SDMA0 ring alive (WRITE_LINEAR) via `,0
k_pol_sdma_db: db `doorbell 0x1E0`,0
k_pol_sdma_mmio: db `MMIO RB_WPTR`,0
k_pol_sdma_dbfail: db `M2b SDMA0 doorbell test timed out, trying MMIO RB_WPTR`,0
k_pol_sf32:    db `SDMA F32_CNTL=`,0
k_pol_sstat:   db ` STATUS=`,0
k_pol_srptr:   db ` RPTR=`,0
k_pol_swptr:   db ` WPTR=`,0
k_pol_sdb:     db ` DB=`,0
k_pol_swb:     db ` rptr_wb=`,0
k_pol_saplo:   db `MC SYS_APER_LO=`,0
k_pol_saphi:   db ` SYS_APER_HI=`,0
k_pol_mxl1:    db ` MX_L1_TLB=`,0
k_pol_agpset:  db `M2b AGP identity aperture, WC sysmem pool PA=`,0
k_pol_agptop:  db ` AGP_TOP=`,0
k_pol_ctx0:    db ` VM_CTX0_CNTL=`,0
k_pol_agpbad:  db `M2b no usable sysmem pool below the FB MC range, PA=`,0
k_pol_s2v_bad: db `M2b sysmem->VRAM MISMATCH dword=`,0
k_pol_s2v_ok:  db `M2b SDMA sysmem->VRAM 1 MiB OK last=`,0
k_pol_v2s_bad: db `M2b VRAM->sysmem MISMATCH dword=`,0
k_pol_v2s_ok:  db `M2b SDMA VRAM->sysmem 1 MiB OK first=`,0
k_pol_m2b_pass: db `*** M2b PASS: SDMA sysmem<->VRAM + compute->sysmem (256/256) *** out[255]=`,0
k_pol_sdma_tmo: db `M2b SDMA fence TIMEOUT fence=`,0
k_pol_sdma_seq: db ` want=`,0
k_pol_m2c_pass: db `*** M2c PASS: HAL alloc/dma_copy/fill_launch/submit/wait_u64 - 1024 gfx803 threads *** out[1023]=`,0
k_pol_hfence:  db ` HAL fence=`,0
k_pol_m3_up:   db `M3 gfx803 kernel pack uploaded to VRAM at `,0
k_pol_m3_va:   db `M3 k_vec_add_128    `,0
k_pol_m3_rn:   db `M3 k_rmsnorm_256    `,0
k_pol_m3_gv:   db `M3 k_gemv_f32_4w    `,0
k_pol_m3_am:   db `M3 k_argmax_fast_p1+p2 `,0
k_pol_m3_ok:   db `OK  `,0
k_pol_m3_fail: db `FAIL`,0
k_pol_m3_err:  db ` maxerr=`,0
k_pol_m3_bad:  db ` bad=`,0
k_pol_m3_id:   db `id=`,0
k_pol_m3b:     db `M3b `,0
k_pol_m3_sp:   db `  `,0
k_pol_m3_buf:  db ` buf=`,0
k_pol_m3b_pack: db `M3b test pack missing or bad`,0
k_pol_m3b_pass: db `*** M3b PASS: gfx803 Qwen3.5 decode kernels match the Python reference ***`,0
k_pol_m3_oom:  db `M3 out of HAL memory`,0
k_pol_m3_pass: db `*** M3a PASS: 5 gfx803 decode kernels match the CPU reference on Polaris ***`,0
k_pol_wbr:     db `rptr_report=`,0
k_pol_fence:   db ` fence(BAR)=`,0
k_pol_fmm:     db ` fence(MM_DATA)=`,0
k_pol_o0:      db ` out[0]=`,0
k_pol_err:     db `POLARIS M2 ERR step=`,0

; --- Driver state (lives in the writable data image) --------------------------
align 8, db 0
pol_mmio:         dq 0
pol_mmio_len:     dq 0
pol_vram_bar:     dq 0
pol_vram_bar_len: dq 0
pol_db_bar:       dq 0
pol_fb_mc:        dq 0
pol_vram_bytes:   dq 0
pol_work_off:     dq 0
pol_work_cpu:     dq 0
pol_work_mc:      dq 0
pol_step:         dd 0
pol_wptr:         dd 0
pol_pm4_dw:       dd 0
pol_last:         dd 0
pol_smu_fw:       dd 0
pol_mec_jt_off:   dd 0
align 8, db 0
pol_smc_img:      dq 0
pol_smc_img_len:  dd 0                  ; its file bytes (pol_smc_pick)
pol_engines_up:   db 0                  ; M2 started the SMU/MEC/SDMA: no rerun
align 8, db 0
pol_fw_cur:       dq 0
pol_toc_ptr:      dq 0
pol_mec_mc:       dq 0
pol_sys_pa:       dq 0                  ; coherent sysmem pool (loader, PA == GPU VA)
pol_sdma_wptr:    dd 0
pol_sdma_seq:     dd 0
pol_sdma_db:      db 0
pol_m2b_ok:       db 0
pol_hal_ready:    db 0
align 8, db 0
pol_sys_cur:      dq 0                  ; HAL sysmem bump allocator
pol_sys_end:      dq 0
pol_hal_seq:      dq 0                  ; last submit fence value
pol_gpu_ops:      times 8 dq 0          ; hal/gpu_ops.inc vtable (pol_hal_publish)
pol_m3_code:      dq 0                  ; gfx803 blob in VRAM
pol_m3_karg:      dq 0
pol_m3_ib:        dq 0
pol_m3_w0:        dq 0
pol_m3_seed:      dd 0
pol_m3_maxerr:    dd 0
pol_m3_bad:       dd 0
pol_m3_fails:     db 0
align 8, db 0
pol_m3b_va:       times 16 dq 0         ; GPU VA of each buffer of a test case
pol_m3b_cpu:      times 16 dq 0         ; and its CPU address
pol_m3b_ok:       dd 0
pol_m3b_badbuf:   dd 0
align 8, db 0
pol_hal_pkt:      times 32 dd 0
align 16, db 0
pol_sdma_pkt:     times 512 dd 0
align 16, db 0
pol_pm4:          times 128 dd 0
