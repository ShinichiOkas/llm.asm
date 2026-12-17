; BM-B test seam data (QEMU only), see bmb_sim.inc.
align 4, db 0
sim_hwcfg2: dd HWCFG2_TARGET_MASK
sim_reply:
    dd 0xc0000000                       ; MCTP SOM | EOM
    dd 0x1510de7e                       ; NVDM type 0x15 (FSP response)
    dd 0                                ; taskId
    dd 0x14                             ; commandNvdmType (COT)
    dd 0                                ; errorCode
; RUN_CPU_SEQUENCER body (570 layout): 40-byte header, REG_WRITE then DELAY_US.
sim_seq_body:
    dd 5,0
    times 8 dd 0
    dd 0,0x00110040,0x1                 ; REG_WRITE MAILBOX0 = 1
    dd 3,10                             ; DELAY_US 10
SIM_SEQ_BYTES equ $-sim_seq_body
; UCODE_LIBOS_PRINT: ucodeEngDesc, libosPrintBufSize, buffer (text so the ASCII column shows).
sim_pmu_body:
    dd 0,16
    db 'PMU init: sim ok'
SIM_PMU_BYTES equ $-sim_pmu_body
sim_pmu_long:
    dd 0,40
    db 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmn'
SIM_PMU_LONG_BYTES equ $-sim_pmu_long
sim_lock_on: db 1
; OS_ERROR_LOG: exceptType, preemptiveRemovalPreviousXid, runlistId, chid, errString.
sim_errlog_body:
    dd 0,0,0,0
    db 'sim os error log',0
SIM_ERRLOG_BYTES equ $-sim_errlog_body
%if BMB_FAULT == 36
sim_fecs_errlog:
    dd 0x45,0,1,3                       ; Xid 69, prev 0, runlist 1 (GR), chid 3
    db 'Graphics FECS Exception: UCODE Fatal Error',0
SIM_FECS_ERRLOG_BYTES equ $-sim_fecs_errlog
sim_recovery: dd 1,0
; RC_TRIGGERED (g_rpc-structures.h:1481-1496): GR, chid 3, gfid 0, level 1,
; Xid 0x45, scope 0, partition 0, fault 0x10_00200000 type 2, callback 1, journal 0.
align 4, db 0
sim_rc_body:
    dd 1,3,0,1,0x45,0
    dw 0,0
    dd 0x00200000,0x10,2,1,0
SIM_RC_BYTES equ $-sim_rc_body
; S9q: the fault packet (clc369.h:34-63): inst 0x101000 VID, addr 0x10_00200000,
; timestamp, engine 0x40, type 2 (PTE), client 0x20, access 0, valid bit 31.
sim_fault_pkt:
    dd 0x00101000,0,0x00200000,0x10,0x11223344,0x55,0x40,0x80002002
%endif
%if BMB_FAULT == 17
; Fault 17 LIBOS logs. LOGKRNL: a breakpoint record at 0x134909A (the
; kmemsysStatePreLoad assert site, 13 section 4), then the six S6r2 screen-3
; records. LOGRM: three entries that do not parse (raw), ASSERT_OK_FAILED(0x40)
; meta 0x2BAA48, a six-argument record that wraps, two S6r2 records.
align 8, db 0
sim_log_krnl:
    dq 3,3,0x134909a,0x134909a,0x0106000000001d60,0x0000c0c4f6d00000
    dq 3,3,0x1959974,0x1959974,0x0106000000001d60,0x0000c0c4f6df5520
    dq 3,3,0x1959974,0x1959974,0x0106000000001d60,0x0000c0c4f6e6f6e0
    dq 3,3,0x195a096,0x195a096,0x0106000000001d60,0x0000c0c4f7509580
    dq 3,3,0x14253ec,0x14253ec,0x0106000000001d60,0x0000c0c4f75efd40
    dq 3,3,0x14253ec,0x14253ec,0x0106000000001d60,0x0000c0c4f767ea20
    dq 0x0102000000001c70,0x0000c0c4f783d7a0
SIM_LOG_KRNL_Q equ ($-sim_log_krnl)/8
sim_log_rm:
    dq 0xdeadbeef00000001,0x7fad000000000002,0x7fad000000000003
    dq 0x40,0x03030000002baa48,0x0000c0c4f6d00100
    dq 0x0123456789abcdef,0xfedcba9876543210,0x1111111111111111,0x2222222222222222
    dq 0x3333333333333333,0x4444444444444444,0x0308000000388400,0x0000c0c4f6d00200
    dq 0x1a43,0xc97758,0xc7d328,0x1a430,0x0306000000388308,0x0000c0c4f7827960
    dq 0x0302000000388200,0x0000c0c4f7827a20
SIM_LOG_RM_Q equ ($-sim_log_rm)/8
%endif
%if BMB_FAULT == 32
k_sim_dead: db 'SIM: GSP reads no more of the CMDQ.',10,0
%endif
k_sim_setup: db 'SIM: edu Attributes(Disable BUS_MASTER) status ',0
k_sim_cot: db 'SIM: FSP took a well-formed COT (217 dwords, tail 864).',10,0
k_sim_bad_cot: db 'SIM: FSP saw a malformed COT; no reply.',10,0
k_sim_prefill: db 'SIM: GSP read SET_SYSTEM_INFO and SET_REGISTRY from the CMDQ.',10,0
k_sim_bad_prefill: db 'SIM: CMDQ pre-fill missing or FALCON_OS nonzero; no events.',10,0
k_sim_bad_unload: db 'SIM: no UNLOADING_GUEST_DRIVER on the CMDQ.',10,0
k_sim_flush_ok: db 'SIM: flush page programmed HI then LO with the D11 device address before the first FSP write.',10,0
k_sim_flush_bad: db 'SIM: flush page not programmed HI then LO with the D11 address before the first FSP write; FSP will not reply.',10,0
k_sim_db2: db 'SIM: doorbell 2 (unload path).',10,0
%if BMB_STEP >= 7
k_sim_b8_io: db 'SIM: BAR0 from B8: ',0
k_sim_b8_hash: db ' accesses, hash ',0
%endif
%ifdef BMB_DUMP
k_dumpv: db 'DUMPV ',0
k_dumpb: db 'DUMPB ',0
k_dump_end: db 'DUMPEND',10,0
dump_dname: db 'D?',0
dump_lname: db 'LOG?',0
dump_ename: db 'END?',0
dn_fmc: db 'FMCPARAMS',0
dn_wpr: db 'WPRMETA',0
dn_rmargs: db 'RMARGS',0
dn_libos: db 'LIBOSARGS',0
dn_root: db 'RADIXROOT',0
dn_mid: db 'RADIXMID',0
dn_leaf0: db 'RADIXLEAF0',0
dn_leafn: db 'RADIXLAST',0
dn_sig: db 'SIG',0
dn_qpte: db 'QPTE',0
dn_qpten: db 'QPTELAST',0
dn_cmdq: db 'CMDQHDR',0
dn_cmd0: db 'CMDQ0',0
dn_cmd1: db 'CMDQ1',0
dn_cot: db 'COT',0
v_bar0: db 'BAR0',0
v_bar1: db 'BAR1',0
v_bar2: db 'BAR2',0
v_seg: db 'SEG',0
v_bus: db 'BUS',0
v_dev: db 'DEV',0
v_cfgid: db 'CFGID',0
v_cfgsub: db 'CFGSUB',0
v_cfgclass: db 'CFGCLASS',0
v_linkcap: db 'LINKCAP',0
v_devctl2: db 'DEVCTL2',0
v_txseq: db 'TXSEQ',0
align 8, db 0
%macro dump_v 3
    dq %1-image,%2-image
    db %3
    times 7 db 0
%endmacro
dump_vals:
    dump_v v_bar0,bar_base,8
    dump_v v_bar1,bar_base+8,8
    dump_v v_bar2,bar_base+16,8
    dump_v v_seg,location,8
    dump_v v_bus,location+8,8
    dump_v v_dev,location+16,8
    dump_v v_cfgid,cfg_id,4
    dump_v v_cfgsub,cfg_subsys,4
    dump_v v_cfgclass,cfg_class,4
    dump_v v_linkcap,pcie_linkcap,4
    dump_v v_devctl2,pcie_devctl2,4
    dump_v v_txseq,tx_seq,4
    dq 0
%endif
%if BMB_STEP >= 8
k_sim_live: db 'SIM: unload with RM objects still allocated.',10,0
k_sim_rm_unknown: db 'SIM: RPC function not modelled; no reply.',10,0
%if BMB_STEP >= 9
k_sim_m2_root: db 'SIM: page directory root differs between the VASes.',10,0
k_sim_m2_tok: db 'SIM: W12 doorbell value is not a work-submit token.',10,0
k_sim_m2_dma: db 'SIM: GPU access outside the mapped arena or the page tables.',10,0
k_sim_m2_hdr: db 'SIM: pushbuffer header not modelled.',10,0
k_sim_m2_mthd: db 'SIM: method not modelled.',10,0
k_sim_m2_qmd: db 'SIM: QMD refused (v05 version, SASS, type, cbuf0 or size).',10,0
sim_m2_shifts: db 56,47,38,29
%endif
; GspStaticConfigInfo (1600 B, offsets from oracle-m.json): one 32 GiB FB
; region less a reserved tail, the 5090 name, internal handles.
align 8, db 0
sim_static:
    times STATIC_REGION_COUNT db 0
    dd 2,0                              ; numFBRegions
    dq 0x0,0x7bfffffff,0x0              ; region 0: base, limit, reserved
    dd 0                                ; performance
    db 1,1,0                            ; supportCompressed, supportISO, bProtected
    times 56-31 db 0
    dq 0x7c0000000,0x7ffffffff,0x0      ; region 1: protected (WPR)
    dd 0
    db 0,0,1
    times 56-31 db 0
    times STATIC_FB_LENGTH-($-sim_static) db 0
    dq 0x800000000                      ; fb_length 32 GiB
    db 'NVIDIA GeForce RTX 5090'
    times STATIC_FB_LENGTH+8+64-($-sim_static) db 0
    times STATIC_CLIENT-($-sim_static) db 0
    dd 0xc1d00001,0xc1d00002,0xc1d00003 ; hInternalClient, Device, Subdevice
    times STATIC_BYTES-($-sim_static) db 0
; FIFO_GET_DEVICE_INFO_TABLE from numEntries: three engines, bMore 0.
%macro sim_di_entry 3
    dd 0,0,%1,%2                        ; engineData: [2] RM engine type, [3] runlist
    times 12 dd 0
    times 4 dd 0                        ; pbdmaIds, pbdmaFaultIds
    dd 1                                ; numPbdmas
    db %3
    times 16-%strlen(%3) db 0
%endmacro
sim_di:
    dd 3,0
    sim_di_entry 0x13,4,'NVDEC0'
    sim_di_entry M_ENG_GR0,1,'GR0'
    sim_di_entry M_ENG_COPY0,2,'CE0'
SIM_DI_BYTES equ $-sim_di
%endif
