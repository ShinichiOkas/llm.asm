%include "gpu_strings.inc"
loaded_guid: dd 0x5b1b31a1
    dw 0x9562,0x11d2
    db 0x8e,0x3f,0,0xa0,0xc9,0x69,0x72,0x3b
fs_guid: dd 0x964e5b22
    dw 0x6459,0x11d2
    db 0x8e,0x39,0,0xa0,0xc9,0x69,0x72,0x3b
file_info_guid: dd 0x09576e92
    dw 0x6d3f,0x11d2
    db 0x8e,0x39,0,0xa0,0xc9,0x69,0x72,0x3b
gop_guid: dd 0x9042a9de
    dw 0x23dc,0x4a38
    db 0x96,0xfb,0x7a,0xde,0xd0,0x80,0x51,0x6a
acpi_guid: dd 0x8868e871
    dw 0xe4f1,0x11d3
    db 0xbc,0x22,0,0x80,0xc7,0x3c,0x88,0x81
align 8,db 0
gdt: dq 0,0x00af9a000000ffff,0x00cf92000000ffff,0,0
gdtr: dw 39
    dq 0
idtr: dw 4095
    dq 0
font:
%include "font8x8.inc"
welcome: db `M0 EFI x64 / boot-device filesystem\r\n`,0
failure: db `M0 ERROR `,0
survived: db `ExitBootServices OK / private stack GDT IDT CR3 active`,0
k_retry: db ` stale-key retries=`,0
k_bdf: db `PCI seg:BDF=`,0
k_id: db ` device:vendor=`,0
k_bar: db ` BAR`,0
k_ga102: db GPU_CHIP, ` `, GPU_PCI_ID, ` matches=`,0
k_rsdp: db `ACPI RSDP=`,0
k_xsdt: db ` XSDT=`,0
k_mcfg: db ` MCFG=`,0
k_dmar: db ` DMAR=`,0
k_ivrs: db ` IVRS=`,0
k_vector: db `exception vector=`,0
k_rip: db ` RIP=`,0
k_cs: db ` CS=`,0
k_flags: db ` RFLAGS=`,0
k_cr2: db ` CR2=`,0
k_error: db ` error=`,0
k_fb: db `GOP base=`,0
k_bytes: db ` bytes=`,0
k_width: db ` width=`,0
k_height: db ` height=`,0
k_stride: db ` pitch(px)=`,0
k_format: db ` format=`,0
k_payload: db `payload PA=`,0
k_crc: db ` verified CRC32=`,0
k_type: db `EFI type=`,0
k_pa: db ` PA=`,0
k_pages: db ` pages=`,0
k_pat: db `IA32_PAT=`,0
k_cr3: db ` CR3=`,0
k_xcr: db ` XCR0=`,0
k_high: db `Synthetic 32 GiB BAR final 2 MiB PDE=`,0
k_glyph: db `GOP high-alias glyph and identity readback OK\r\n`,0
k_frame: db `Conventional frame write/read PA=`,0
pass_msg: db `R610 / GMMUv2 / Radix3 selftest PASS\r\n`,0
fail_test: db `selftest FAIL\r\n`,0
console_ready: db `COM1 RX/TX and GOP console online\r\n`,0
xhci_ready_msg: db `USB: xHCI HID input ready\r\n`,0
; Chat font sizes (console.inc CHAT_FONT_*): x scale, y scale, cell width, line pitch
chat_font_tab: db 1,1,8,10, 1,2,8,18, 2,2,16,18
k_xk_hdr:   db `USB: xHCI `,0
k_xk_spad:  db ` spad `,0
k_xk_ports: db ` ports `,0
k_xk_halt:  db ` halt-timeout`,0
k_xk_rst:   db ` reset-timeout`,0
k_xk_cnr:   db ` not-ready`,0
k_xk_run:   db ` run-timeout`,0
k_xk_nokbd: db ` - no keyboard\r\n`,0
k_xk_hub:   db `hub`,0
k_xk_nodma: db `USB: no DMA memory for xHCI\r\n`,0
k_xk_noctl: db `USB: no xHCI controller found\r\n`,0
prompt: db `m0> `,0
help_msg: db `help memmap pci acpi pat payload selftest gpu net reboot shutdown\r\n`,0
unknown: db `Unknown command\r\n`,0
k_s5: db `ACPI S5 shutdown\r\n`,0
no_s5: db `ACPI S5 unavailable\r\n`,0
c_help: db `help`,0
c_memmap: db `memmap`,0
c_pci: db `pci`,0
c_acpi: db `acpi`,0
c_pat: db `pat`,0
c_payload: db `payload`,0
c_selftest: db `selftest`,0
c_gpu: db `gpu`,0
c_reboot: db `reboot`,0
c_shutdown: db `shutdown`,0
k_no_gpu: db `GPU: no `, GPU_CHIP, ` (`, GPU_PCI_ID, `) found\r\n`,0
k_pci_cmd: db GPU_CHIP, ` PCI_CMD=`,0
k_gpu_bar0: db GPU_CHIP, ` BAR0=`,0
k_gpu_bar1: db ` BAR1=`,0
k_gpu_bar3: db ` BAR3=`,0
k_pmc0: db `PMC_BOOT_0=`,0
k_pmc42: db ` PMC_BOOT_42=`,0
k_fb_range: db ` FB_RANGE=`,0
k_wpr2_lo: db `WPR2_LO=`,0
k_wpr2_hi: db ` WPR2_HI=`,0
k_scratch14: db ` VBIOS_SCR14=`,0
k_gsp_cpu: db `GSP_CPUCTL=`,0
k_gsp_mb0: db ` GSP_MB0=`,0
k_gsp_rv: db ` GSP_RV_CPU=`,0
k_gsp_bcr: db ` GSP_BCR=`,0
k_sec_cpu: db `SEC2_CPUCTL=`,0
k_sec_mb0: db ` SEC2_MB0=`,0
k_sec_hw: db ` SEC2_HWCFG=`,0
k_prom0: db `PROM[0]=`,0
%ifdef GPU_TARGET_AD10X
k_erot: db `EROT_GRANT=`,0
k_erot_granted: db ` granted, now=`,0
k_erot_timeout: db ` not granted, now=`,0
%endif
k_rom_off: db ` 55AA_OFF=`,0
k_rom_none: db ` 55AA/PCIR not found in PROM\r\n`,0
k_fwsec_ok: db `VBIOS FWSEC PARSED OK:`,0
k_fwsec_bad: db `VBIOS vbios_fwsec() FAILED\r\n`,0
k_fw_bit: db ` BIT=`,0
k_fw_desc: db ` DESC=`,0
k_fw_img: db ` IMG=`,0
k_fw_dmem: db ` DMEM=`,0
k_fw_if: db ` IF=`,0
k_pmc_en: db ` PMC_EN=`,0
k_pmc_de0: db ` DE0=`,0
k_pmc_de1: db ` DE1=`,0
k_di_off: db `IMG off=`,0
k_di_sig: db ` sig=`,0
k_di_pcir: db ` pcir=`,0
k_di_len: db ` len=`,0
k_di_type: db ` type=`,0
k_di_last: db ` last=`,0
k_di_npde: db ` npde=`,0
k_di_nrev: db ` nrev=`,0
k_di_nlen: db ` nlen=`,0
k_di_bit: db `BIT off=`,0
k_di_bver: db ` ver=`,0
k_di_bhdr: db ` hdr=`,0
k_di_btok: db ` tok=`,0
k_di_bcnt: db ` cnt=`,0
k_di_pver: db ` tokP=`,0
k_di_pptr: db ` ptr=`,0
k_di_fval: db ` fval=`,0
k_m1_fb: db `M1 usable_fb=`,0
k_m1_vga: db ` vga_ws=`,0
k_m1_frts: db ` frts_off=`,0
k_m1_uid: db `FWSEC ucodeId=`,0
k_m1_emask: db ` engMask=`,0
k_m1_sver: db ` sigVer=`,0
k_m1_scnt: db ` sigCnt=`,0
k_m1_fuse: db ` fuse=`,0
k_m1_soff: db ` sigOff=`,0
k_m1_frts_done: db `FWSEC-FRTS EXECUTED! `,0
k_m1_mb0: db `MB0=`,0
k_m1_sec_rst: db `SEC2 reset=`,0
k_m1_ewpr: db `M1 ERR: wpr_layout failed\r\n`,0
k_m1_efuse: db `M1 ERR: bad ucodeId fuse\r\n`,0
k_m1_esig: db `M1 ERR: no matching sig version\r\n`,0
k_m1_esize: db `M1 ERR: fwsec stored size > 256K\r\n`,0
k_m1_epatch: db `M1 ERR: fwsec_frts patch failed\r\n`,0
k_m1_erst: db `M1 ERR: GSP falcon reset timeout\r\n`,0
k_m1_eexec: db `M1 ERR: FWSEC-FRTS exec timeout `,0
k_m1_radix_ok: db `M1 Radix3 ready PA=`,0
k_m1_sig_sz: db ` sigSize=`,0
k_m1_wpr_pa: db `M1 WPRMeta PA=`,0
k_m1_wpr_st: db ` wprStart=`,0
k_m1_wpr_en: db ` wprEnd=`,0
k_m1_bl_fuse: db `BooterLoad SEC2 fuse=`,0
k_m1_bl_sidx: db ` sigIdx=`,0
k_m1_bl_ok: db `BooterLoad DONE! SEC2_MB0=`,0
k_m1_bl_fail: db `M1 ERR: BooterLoad failed SEC2_MB0=`,0
k_m1_gsp_rv: db ` GSP_RV_CPU=`,0
k_m1_rpcs_sent: db `M1 Init RPCs queued (SYSINFO + REGISTRY), waiting for GSP status queue...\r\n`,0
k_m1_statq_ok: db `M1 GSP STATUS QUEUE LINKED! Polling GSP events...\r\n`,0
k_m1_statq_to: db `M1 ERR: GSP status queue timeout `,0
k_m1_ev_fn: db `GSP EVENT fn=`,0
k_m1_ev_len: db ` len=`,0
k_m1_ev_res: db ` res=`,0
k_m1_init_done: db `*** GSP_INIT_DONE RECEIVED FROM REAL `, GPU_CARD, ` (ZERO LINUX!) *** res=`,0
k_m1_init_to: db `M1 ERR: timeout waiting for GSP_INIT_DONE `,0
k_m1_erx: db `M1 ERR: Radix3 build failed\r\n`,0
k_m1_egrv: db `M1 ERR: GSP reset into RISC-V failed\r\n`,0
k_m1_esec: db `M1 ERR: SEC2 reset failed\r\n`,0
k_m1_epush: db `M1 ERR: CMD queue push failed\r\n`,0
k_tag_loginit: db `LOGINIT`,0
k_tag_logintr: db `LOGINTR`,0
k_tag_logrm: db `LOGRM`,0
k_tag_logmnoc: db `LOGMNOC`,0
k_tag_logdbg: db `LOGDBG`,0
k_tag_logroot: db `LOGROOT`,0
k_tag_logrmon: db `LOGRMON`,0
k_tag_logkrnl: db `LOGKRNL`,0
k_tag_rmargs: db `RMARGS`,0
k_m1_lplm: db ` L_PLM=`,0
k_m1_llo: db ` L_LO=`,0
k_m1_lhi: db ` L_HI=`,0
k_m1_mb1: db ` MB1=`,0
k_m1_brret: db ` BRRET=`,0
k_m1_sq0: db `SQ0=`,0
k_m1_sq1: db ` SQ1=`,0
k_m1_sq2: db ` SQ2=`,0
k_m1_sq3: db ` SQ3=`,0
k_m1_cqrd: db ` CQ_RD=`,0
k_m1_log0: db ` LOG0=`,0
k_m1_log1: db ` LOG1=`,0
k_m1_log2: db ` LOG2=`,0
k_m1_logk: db ` LOGK=`,0
k_m1_cc: db `CRASHCAT:\r\n`,0
k_m1_diag: db `DIAG mseq=`,0
k_m1_priv: db ` priv=`,0
k_m1_pmu: db ` PMU=`,0
k_m1_pmumb: db ` PMUMB0=`,0
k_m1_did: db ` DID=`,0
k_m1_sub: db ` SUB=`,0
align 4, db 0
gsp_reg_tbl_default:
    dd gsp_reg_tbl_default_end - gsp_reg_tbl_default ; size
    dd 3                                             ; numEntries
    ; Entry 0: RMSecBusResetEnable = 1
    dd gsp_reg_s0 - gsp_reg_tbl_default
    db 1, 0, 0, 0
    dd 1, 4
    ; Entry 1: RMForcePcieConfigSave = 1
    dd gsp_reg_s1 - gsp_reg_tbl_default
    db 1, 0, 0, 0
    dd 1, 4
    ; Entry 2: RMDevidCheckIgnore = 1
    dd gsp_reg_s2 - gsp_reg_tbl_default
    db 1, 0, 0, 0
    dd 1, 4
gsp_reg_s0: db 'RMSecBusResetEnable',0
gsp_reg_s1: db 'RMForcePcieConfigSave',0
gsp_reg_s2: db 'RMDevidCheckIgnore',0
gsp_reg_tbl_default_end:
GSP_REG_TBL_BYTES equ gsp_reg_tbl_default_end - gsp_reg_tbl_default
k_model: db 'Loaded ASML v2 MODEL.DAT',0
k_firmware: db 'Loaded R610 ELF GSP.DAT',0
align 8, db 0
pci_io_guid: dd 0x4cf5b200
    dw 0x68b8,0x4ca5
    db 0x9e,0xec,0xb2,0x3e,0x3f,0x50,0x02,0x9a
k_size: db ' size=',0
k_owner: db ' GOP owner=',0
k_bar_map: db 'High assigned BAR PTE=',0
k_timer: db 'ACPI PM timer advancing, ticks=',0
k_mtrr: db ' MTRR default=',0
k_tsc: db ' TSC=',0
k_expected: db ' expected=',0
k_crc_fail: db 'Payload CRC32 mismatch, observed=',0
k_bad_size: db 'Payload file size mismatch',13,10,0
k_bad_magic: db 'Payload magic mismatch',13,10,0
k_bad_read: db 'Premature EOF or oversized file read',13,10,0
k_radix: db 'R610 .fwimage: 20563 frames, 41 leaf pages, 176128 table bytes, 84226048 image bytes matched',13,10,0
k_descriptor: db 'EFI descriptor stride=',0
; --- M2 status strings ---
k_m2_start: db `M2: Starting Bare-Metal R610 RM + GMMU v2 + `, GPU_SM, ` SASS Bring-Up...\r\n`,0
k_m2_si_ok: db `M2 STATIC_INFO OK fb=`,0
k_m2_icli:  db ` hIntCli=`,0
k_m2_idev:  db ` hIntDev=`,0
k_m2_isub:  db ` hIntSub=`,0
k_m2_reg0:  db `M2 FB Region0 base=`,0
k_m2_lim:   db ` limit=`,0
k_m2_mbuf:  db `M2 CE mthdbuf_sz=`,0
k_m2_boost: db `M2 PERF_BOOST_2X OK\r\n`,0
k_m2_rmok:  db `M2 RM Hierarchy OK (Client/Dev/Sub/VASpace/ChGrp/CtxShare)\r\n`,0
k_m2_pdok:  db `M2 `, GPU_ARCH, ` GMMU v2 SET_PAGE_DIRECTORY OK PD3=`,0
k_m2_chok:  db `M2 Channels OK (0xC56F + `, GPU_COMPUTE, ` Compute + 0xC7B5 Copy) tokComp=`,0
k_m2_tkcp:  db ` tokCopy=`,0
k_m2_subok: db `M2 Subchannels 1(Compute) & 4(Copy) initialized & sem signaled!\r\n`,0
k_m2_sass:  db `M2 Launching 256-thread `, GPU_SM, ` SASS kernel on REAL `, GPU_CARD, ` (ZERO LINUX)...\r\n`,0
k_m2_semok: db `M2 QMD RELEASE0 semaphore signaled! Running 0xC7B5 DMA VRAM->Sysmem...\r\n`,0
k_m2_pass:  db `*** M2 PASS: 256/256 `, GPU_SM, ` SASS THREADS + GDDR6X DMA VERIFIED (ZERO LINUX!) *** out[0]=`,0
k_m2_o255:  db ` out[255]=`,0
k_m2_fail:  db `M2 ERR step=`,0
k_m2_fn:    db ` fn=`,0
k_m2_res:   db ` res=`,0
k_m2_rmst:  db ` rmSt=`,0
k_m2_mis:   db `M2 SASS MISMATCH tid=`,0
k_m2_got:   db ` got=`,0
k_m2_exp:   db ` exp=`,0
; --- Hand-assembled NVIDIA Ampere SM86 (GA10x) SASS Smoke Kernel ---
%include "../kernels/sm86/dense/sass_sm86.inc"
%ifdef GPU_TARGET_POLARIS
%include "drivers/amd_polaris10/pci_ids.inc"
%include "drivers/amd_polaris10/polaris_data.inc"
%elifdef GPU_TARGET_AD10X
%include "drivers/nvidia_ad10x/pci_ids.inc"
%else
%include "drivers/nvidia_ga10x/pci_ids.inc"
%endif
%include "hal/net_pci_ids.inc"
%include "net/net_data.inc"
%include "net/web_ui.inc"
align 256, db 0
m2_sass_hello:
    S_S2R           R0, SR_TID_X, CTRL_WR(0, 1)
    S_MOV_C0        R2, 0x160, CTRL_ALU(2)
    S_MOV_C0        R3, 0x164, CTRL_ALU(2)
    S_MOV_C0        R4, 0x168, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I R6, R0, 4, R2, CTRL_WAIT(1, 6)
    S_IMAD_I        R5, R0, 3, R4, CTRL_ALU(6)
    S_STG_E         R6, 0, R5, CTRL_ALU(6)
    S_EXIT          PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
m2_sass_hello_end:
M2_SASS_HELLO_SIZE equ (m2_sass_hello_end - m2_sass_hello)
%ifdef QWEN35_ENGINE
block_io_guid: dd 0x964e5b21
    dw 0x6459,0x11d2
    db 0x8e,0x39,0,0xa0,0xc9,0x69,0x72,0x3b
k_q35_loading: db `Loading GGUF via UEFI BlockIO: `,0
k_q35_mib:     db ` MiB `,0
k_q35_menu_head: db `\r\nModels on this drive:\r\n`,0
k_q35_menu_ask:  db `Press a number to choose. Enter or no key for 10 seconds starts 1.\r\n`,0
k_q35_menu_go:   db `Starting `,0
k_q35_loaded:  db `GGUF v3 loaded into RAM OK!\r\n`,0
; GGUF scalar sizes by type id 0..12 (u8 i8 u16 i16 u32 i32 f32 bool string array u64 i64 f64)
q35_gguf_tsize: db 1,1,2,2,4,4,4,1,0,0,8,8,8
k_q35_ple_load: db `Loading PLE N-gram shard via UEFI BlockIO: `,0
k_q35_ple_ok:   db `PLE N-gram shard loaded into RAM OK!\r\n`,0
k_q35_ple_segs: db `PLE N-gram shard: no single free block is big enough, loading it in `,0
k_q35_pieces:   db ` pieces\r\n`,0
k_q35_noram:    db `\r\n*** NOT ENOUGH SYSTEM RAM ***\r\n`,0
k_q35_nr_gguf:  db `The model GGUF needs one contiguous block of `,0
k_q35_nr_ple:   db `The PLE N-gram shard needs `,0
k_q35_nr_ple2:  db `more, but only `,0
k_q35_nr_ple3:  db ` is left (the model already holds `,0
k_q35_nr_mib:   db ` MiB`,0
k_q35_nr_close: db `)`,0
k_q35_nr_free:  db `Free system RAM: `,0
k_q35_nr_big:   db ` MiB, largest free block: `,0
k_q35_nr_total: db `This image needs about `,0
k_q35_nr_hint:  db ` MiB of free system RAM in total (model plus PLE shard).\r\n`
                db `Stopped before the long model read. Add RAM or use a smaller model.\r\n`,0
; --- llm.asm TUI & nvtop GPU HUD Strings ---
k_tui_brand:   db `llm.asm`,0
k_tui_badge:   db `BARE-METAL OS`,0
k_tui_m35b:    db `MODEL: Qwen3.5-35B-A3B Q4_K_M  |  40L  256-MoE  DeltaNet`,0
k_tui_m36b:    db `MODEL: Qwen3.6-35B-A3B Q4_K_M  |  40L  256-MoE  DeltaNet`,0
k_tui_m08b:    db `MODEL: Qwen3.5-0.8B Q8_0  |  24L  Dense  DeltaNet`,0
k_tui_sub:     db `ZERO LINUX * ZERO nvidia.ko * ZERO CUDA * ZERO C * `, GPU_SM, ` SASS`,0
k_tui_chat35:  db ` CHAT :: Qwen3.5-35B-A3B `,0
k_tui_chat36:  db ` CHAT :: Qwen3.6-35B-A3B `,0
k_tui_chat08:  db ` CHAT :: Qwen3.5-0.8B `,0
k_chip_th_off: db ` 64K CTX | THINK:OFF `,0
k_chip_th_on:  db ` 64K CTX | THINK:ON  `,0
k_st_online:   db `GPU ONLINE`,0
k_st_prefill:  db `PREFILLING`,0
k_st_decode:   db `INFERRING `,0
k_hud_c1:      db ` GPU 0 :: `, GPU_CARD, ` `, GPU_CHIP, ` `,0
k_hud_c2:      db ` GPU COMPUTE UTIL (NVTOP) `,0
k_hud_c3:      db ` GDDR6X MEMORY (24 GB) `,0
k_hud_c4:      db ` INFERENCE & CONTEXT `,0
k_hud_c5:      db ` RING-0 RUNTIME `,0
k_hud_pcie:    db `PCIe : Gen`,0
k_hud_x:       db ` x`,0
k_hud_devid:   db `ID: 10DE:2204`,0
k_hud_arch:    db `ARCH : `, GPU_ARCH, ` `, GPU_SM, ` | GSP R610`,0
k_hud_pstat:   db `PSTAT: P`,0
k_hud_boost:   db `(BOOST 2X | 350W)`,0
k_hud_temp:    db `TEMP : `,0
k_hud_degc:    db `C`,0
k_hud_95c:     db `95C`,0
k_hud_core:    db `CORE `,0
k_hud_pct:     db `%`,0
k_ax_100:      db `100`,0
k_ax_50:       db ` 50`,0
k_ax_0:        db `  0`,0
k_ax_250:      db `250`,0
k_ax_125:      db `125`,0
k_hud_gr_idle: db `GR: IDLE     |  `, GPU_COMPUTE, ` `, GPU_SM, ` SASS  `,0
k_hud_gr_busy: db `GR: ACTIVE   |  QMD TENSOR GRAPH  `,0
k_hud_vram:    db `VRAM `,0
k_hud_used:    db `USED : `,0
k_hud_slash:   db `/ `,0
k_hud_mib:     db `MiB`,0
k_hud_free:    db `FREE : `,0
k_hud_huge:    db `MiB (2M HUGE PAGES)`,0
k_leg_wts:     db `WTS 20.5G`,0
k_leg_kv:      db `KV 64K`,0
k_leg_imma:    db `IMMA+ACT+GSP`,0
k_hud_tps:     db `tok/s`,0
k_hud_peak:    db `PEAK `,0
k_hud_ctx:     db `CTX  `,0
k_hud_toks:    db `TOKS : `,0
k_hud_fp16:    db `(FP16 KV)`,0
k_hud_gen:     db `GEN  : `,0
k_hud_turns:   db `tok  | TURNS:`,0
k_hud_host:    db `HOST : x86-64 Ring0 (ZERO OS)`,0
k_hud_uptm:    db `UPTM : `,0
k_hud_64k:     db `| 64K NATIVE`,0
k_hud_kvarch:  db `KV   : 10L FP16 + 30L DeltaNet`,0
k_hud_io:      db `I/O  : 1280x800 GOP + COM1/PS2`,0
k_tui_foot_l:  db `llm.asm  |  Zero-Linux Bare-Metal `, GPU_CARD, ` Inference OS`,0
k_tui_foot_r:  db `/clear /think /stats /net /help /reboot /shutdown`,0
%include "os/os_data.inc"
align 256, db 0
q35_engine_bin:
    incbin "qwen35/build/qwen35_bm.bin"
q35_engine_bin_end:
Q35_ENGINE_BIN_SIZE equ (q35_engine_bin_end - q35_engine_bin)
%else
; --- M3: Hand-Assembled SM86 SASS Decode Kernels (Qwen3-0.6B Q8_0) ---
%include "drivers/nvidia_ga10x/sass_decode_sm86.inc"
%endif
; --- M3 FP64 RoPE Constants ---
align 16, db 0
m3_f_one:       dd 1.0
align 16, db 0
m3_d_one:       dq 1.0
m3_d_half:      dq 0.5
m3_d_sqrt2:     dq 1.4142135623730951
m3_d_ln2:       dq 0.69314718055994530942
m3_d_log2e:     dq 1.44269504088896340736
m3_d_inv_pio2:  dq 0.63661977236758134308
m3_d_pio2_hi:   dq 0x3FF921FB54400000
m3_d_pio2_lo:   dq 0x3DD0B4611A626331
m3_d_sign:      dq 0x8000000000000000, 0
m3_d_sin_s1:    dq -0.16666666666666666667
m3_d_sin_s2:    dq  0.00833333333333333333
m3_d_sin_s3:    dq -0.00019841269841269841
m3_d_sin_s4:    dq  0.00000275573192239859
m3_d_sin_s5:    dq -0.00000002505210838544
m3_d_cos_c1:    dq -0.5
m3_d_cos_c2:    dq  0.04166666666666666667
m3_d_cos_c3:    dq -0.00138888888888888889
m3_d_cos_c4:    dq  0.00002480158730158730
m3_d_cos_c5:    dq -0.00000027557319223986
m3_d_inv3:      dq 0.33333333333333333333
m3_d_inv5:      dq 0.2
m3_d_inv7:      dq 0.14285714285714285714
m3_d_inv9:      dq 0.11111111111111111111
m3_d_inv11:     dq 0.09090909090909090909
m3_d_inv13:     dq 0.07692307692307692308
m3_d_e3:        dq 0.16666666666666666667
m3_d_e4:        dq 0.04166666666666666667
m3_d_e5:        dq 0.00833333333333333333
m3_d_e6:        dq 0.00138888888888888889
m3_d_e7:        dq 0.00019841269841269841
m3_d_e8:        dq 0.00002480158730158730
m3_d_e9:        dq 0.00000275573192239859
m3_d_e10:       dq 0.00000027557319223986
; --- PS/2 US Scancode Set 1 Keymaps (0x00..0x39) ---
ps2_map_lo:
    db 0,0,'1','2','3','4','5','6','7','8','9','0','-','=',8,0
    db 'q','w','e','r','t','y','u','i','o','p','[',']',13,0,'a','s'
    db 'd','f','g','h','j','k','l',';',39,'`',0,92,'z','x','c','v'
    db 'b','n','m',',','.','/',0,'*',0,' '
ps2_map_hi:
    db 0,0,'!','@','#','$','%','^','&','*','(',')','_','+',8,0
    db 'Q','W','E','R','T','Y','U','I','O','P','{','}',13,0,'A','S'
    db 'D','F','G','H','J','K','L',':','"','~',0,'|','Z','X','C','V'
    db 'B','N','M','<','>','?',0,'*',0,' '
; --- M3 Status & Chat UI Strings ---
k_m3_start:   db `M3: Initializing Bare-Metal Qwen3-0.6B Q8_0 on `, GPU_CARD, ` (ZERO LINUX)...\r\n`,0
k_m3_dma_w:   db `M3: Streaming 604 MiB Q8_0 weights -> GDDR6X via 0xC7B5 Copy Engine...\r\n`,0
k_m3_rope:    db `M3: Precomputing FP64 RoPE tables & uploading `, GPU_SM, ` SASS kernels...\r\n`,0
k_m3_bake:    db `M3: Baking 145-QMD hardware DEPENDENT_QMD0 inference graph...\r\n`,0
k_m3_ready:   db `*** M3 READY: Qwen3-0.6B Q8_0 LIVE ON `, GPU_CARD, ` (ZERO LINUX / ZERO CUDA / ZERO C) ***\r\n`,0
k_m3_nomodel: db `M3: MODEL.DAT not loaded (skipping inference; staying in m0> shell)\r\n`,0
k_m3_gpu_err: db `[GPU forward timeout/error]\r\n`,0
k_m3_smoke_prompt: db `Explain in two short sentences what a GPU is.`,0
k_ui_hdr:     db `ZERO LINUX  |  `, GPU_CARD, ` `, GPU_CHIP, ` 24GB  |  PURE x86-64 NASM + `, GPU_SM, ` SASS  |  Qwen3-0.6B Q8_0  |  /help`,0
k_ui_banner1: db `Bare-Metal `, GPU_CARD, ` LLM Online (Zero Linux, Zero nvidia.ko, Zero CUDA, Zero C)\r\n`,0
k_ui_banner2: db `145 chained `, GPU_SM, ` SASS kernels on `, GPU_CHIP, ` | Type below (PS/2 or COM1) | /clear /think /help\r\n`,0
k_ui_you:     db `You> `,0
k_ui_qwen:    db `Qwen3> `,0
k_ui_stat0:   db `[`,0
k_ui_stat1:   db ` tok | `,0
k_ui_stat2:   db ` tok/s | ctx=`,0
k_ui_stat3:   db `/2048]`,0
k_ui_think_on:  db `[Thinking mode: ON]\r\n`,0
k_ui_think_off: db `[Thinking mode: OFF]\r\n`,0
k_ui_help:    db `Commands: /clear (reset KV)  /think (toggle CoT)  /shell (m0>)  /reboot  /shutdown\r\n`,0
k_cmd_clear:    db `/clear`,0
k_cmd_think:    db `/think`,0
k_cmd_help:     db `/help`,0
k_cmd_shell:    db `/shell`,0
k_cmd_reboot:   db `/reboot`,0
k_cmd_shutdown: db `/shutdown`,0
k_version: db ' version=',0
k_image: db 'DIR64 checked, loaded image base=',0
