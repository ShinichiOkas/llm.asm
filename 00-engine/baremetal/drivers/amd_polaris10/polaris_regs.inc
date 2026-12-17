; ============================================================================
; drivers/amd_polaris10/polaris_regs.inc - AMD Polaris (VI / GCN4 / gfx803)
;
; Register offsets are DWORD indices into BAR5 (MMIO, 256 KiB); byte offset is
; index*4. Values marked [hdr] were checked verbatim against Linux
; drivers/gpu/drm/amd/include/asic_reg/{gca/gfx_8_0_d.h,gmc/gmc_8_1_d.h,
; oss/oss_3_0_d.h,bif/bif_5_0_d.h,smu/smu_7_1_3_d.h} and amdgpu/vid.h.
; Values marked [mem] come from the amdgpu gfx_v8_0 / smu7 sources and still
; need `tools/check_polaris_regs.py` against a kernel tree before trusting them.
; ============================================================================

; --- BIF / HDP -------------------------------------------------------------
%define mmMM_INDEX                      0x0000  ; [hdr]
%define mmMM_DATA                       0x0001  ; [hdr]
%define mmMM_INDEX_HI                   0x0006  ; [hdr]
%define mmCONFIG_MEMSIZE                0x150a  ; [hdr] VRAM size in MiB
%define mmHDP_MEM_COHERENCY_FLUSH_CNTL  0x1520  ; [hdr]
%define mmBIF_FB_EN                     0x1524  ; [hdr]
%define mmBIF_DOORBELL_APER_EN          0x1501  ; [hdr]
%define BIF_DOORBELL_APER_EN_EN         0x00000001 ; [hdr]

; --- OSS / SRBM ------------------------------------------------------------
%define mmSRBM_GFX_CNTL                 0x0391  ; [hdr]
%define mmSRBM_STATUS                   0x0394  ; [hdr]
%define mmSRBM_SOFT_RESET               0x0398  ; [hdr]
; SRBM_GFX_CNTL fields [mem]: PIPEID[1:0] MEID[3:2] VMID[7:4] QUEUEID[10:8]
%define SRBM_SEL(me,pipe,queue,vmid)    (((queue) << 8) | ((vmid) << 4) | ((me) << 2) | (pipe))

; --- GMC -------------------------------------------------------------------
%define mmVM_CONTEXT0_CNTL              0x0504  ; [hdr]
%define mmMC_VM_FB_LOCATION             0x0809  ; [hdr] BASE[15:0]/TOP[31:16], 16 MiB units
%define mmMC_VM_AGP_TOP                 0x080a  ; [hdr]
%define mmMC_VM_AGP_BOT                 0x080b  ; [hdr]
%define mmMC_VM_AGP_BASE                0x080c  ; [hdr]
%define mmMC_VM_SYSTEM_APERTURE_LOW_ADDR  0x080d ; [hdr]
%define mmMC_VM_SYSTEM_APERTURE_HIGH_ADDR 0x080e ; [hdr]
%define mmMC_VM_MX_L1_TLB_CNTL          0x0819  ; [hdr]
%define mmMC_VM_FB_OFFSET               0x081a  ; [hdr]

; --- GRBM / RLC ------------------------------------------------------------
%define mmGRBM_STATUS                   0x2004  ; [hdr]
%define mmGRBM_SOFT_RESET               0x2008  ; [hdr]
%define mmGRBM_GFX_INDEX                0xc200  ; [hdr]
%define mmGB_ADDR_CONFIG                0x263e  ; [hdr]
%define mmRLC_CNTL                      0xec00  ; [hdr]
%define mmRLC_PG_CNTL                   0xec43  ; [hdr]
%define mmRLC_CGCG_CGLS_CTRL            0xec49  ; [hdr]
%define mmRLC_GPM_UCODE_ADDR            0xf83c  ; [hdr]
%define mmRLC_GPM_UCODE_DATA            0xf83d  ; [hdr]

%define GRBM_STATUS_GUI_ACTIVE          0x80000000  ; [mem]
%define GRBM_SOFT_RESET_RLC             0x00000004  ; [mem]
%define RLC_CNTL_ENABLE_F32             0x00000001  ; [mem]
%define GRBM_GFX_INDEX_BROADCAST        0xe0000000  ; [mem] SE|SH|INSTANCE broadcast
%define POLARIS10_GB_ADDR_CONFIG_GOLDEN 0x22011003  ; [mem] gfx_v8_0.c

; --- CP / MEC --------------------------------------------------------------
%define mmCP_MEC_CNTL                   0x208d  ; [hdr]
%define mmCP_MEC_DOORBELL_RANGE_LOWER   0x305c  ; [hdr]
%define mmCP_MEC_DOORBELL_RANGE_UPPER   0x305d  ; [hdr]
%define mmCP_PQ_WPTR_POLL_CNTL          0x3083  ; [hdr]
%define mmCP_MEC_ME1_UCODE_ADDR         0xf81a  ; [hdr]
%define mmCP_MEC_ME1_UCODE_DATA         0xf81b  ; [hdr]

%define CP_MEC_CNTL_ME1_HALT            0x40000000  ; [mem]
%define CP_MEC_CNTL_ME2_HALT            0x10000000  ; [mem]
%define CP_PQ_WPTR_POLL_CNTL_EN         0x80000000  ; [mem]

; HQD (selected through SRBM_GFX_CNTL me/pipe/queue)
%define mmCP_MQD_BASE_ADDR              0x3245  ; [hdr]
%define mmCP_MQD_BASE_ADDR_HI           0x3246  ; [hdr]
%define mmCP_HQD_ACTIVE                 0x3247  ; [hdr]
%define mmCP_HQD_VMID                   0x3248  ; [hdr]
%define mmCP_HQD_PERSISTENT_STATE       0x3249  ; [hdr]
%define mmCP_HQD_PQ_BASE                0x324d  ; [hdr]
%define mmCP_HQD_PQ_BASE_HI             0x324e  ; [hdr]
%define mmCP_HQD_PQ_RPTR                0x324f  ; [hdr]
%define mmCP_HQD_PQ_RPTR_REPORT_ADDR    0x3250  ; [hdr]
%define mmCP_HQD_PQ_RPTR_REPORT_ADDR_HI 0x3251  ; [hdr]
%define mmCP_HQD_PQ_WPTR_POLL_ADDR      0x3252  ; [hdr]
%define mmCP_HQD_PQ_WPTR_POLL_ADDR_HI   0x3253  ; [hdr]
%define mmCP_HQD_PQ_DOORBELL_CONTROL    0x3254  ; [hdr]
%define mmCP_HQD_PQ_WPTR                0x3255  ; [hdr]
%define mmCP_HQD_PQ_CONTROL             0x3256  ; [hdr]
%define mmCP_HQD_DEQUEUE_REQUEST        0x325d  ; [hdr]
%define mmCP_MQD_CONTROL                0x3267  ; [hdr]
%define mmCP_HQD_EOP_BASE_ADDR          0x326a  ; [hdr]
%define mmCP_HQD_EOP_BASE_ADDR_HI       0x326b  ; [hdr]
%define mmCP_HQD_EOP_CONTROL            0x326c  ; [hdr]

; CP_HQD_PQ_CONTROL fields [mem]
%define PQ_CONTROL_QUEUE_SIZE_MASK      0x0000003f
%define PQ_CONTROL_RPTR_BLOCK_SHIFT     8
%define PQ_CONTROL_RPTR_BLOCK_MASK      0x00003f00
%define PQ_CONTROL_UNORD_DISPATCH       0x10000000
%define PQ_CONTROL_ROQ_PQ_IB_FLIP       0x20000000
%define PQ_CONTROL_PRIV_STATE           0x40000000
%define PQ_CONTROL_KMD_QUEUE            0x80000000
%define EOP_CONTROL_EOP_SIZE_MASK       0x0000003f  ; [mem]
%define PERSISTENT_PRELOAD_SIZE_MASK    0x0003ff00  ; [mem]
%define PERSISTENT_PRELOAD_SIZE_SHIFT   8
%define MQD_CONTROL_VMID_MASK           0x0000000f  ; [mem]
%define DOORBELL_CONTROL_OFFSET_MASK    0x007ffffc  ; [hdr] dword index << 2
%define DOORBELL_CONTROL_OFFSET_SHIFT   2
%define DOORBELL_CONTROL_SOURCE         0x10000000  ; [hdr]
%define DOORBELL_CONTROL_EN             0x40000000  ; [hdr]
%define DOORBELL_CONTROL_HIT            0x80000000  ; [hdr]
; amdgpu_doorbell.h (VI): KIQ = 0x00, MEC_RING0..7 = 0x10..0x17 (dword index)
%define POL_DOORBELL_KIQ                0x00
%define POL_DOORBELL_MEC_RING0          0x10
%define POL_DOORBELL_MEC_RING7          0x17

; --- Compute SH registers (written through PM4 SET_SH_REG) ------------------
%define mmCOMPUTE_DISPATCH_INITIATOR    0x2e00  ; [hdr]
%define mmCOMPUTE_START_X               0x2e04  ; [hdr] START_X/Y/Z, NUM_THREAD_X/Y/Z contiguous
%define mmCOMPUTE_NUM_THREAD_X          0x2e07  ; [hdr]
%define mmCOMPUTE_PGM_LO                0x2e0c  ; [hdr] PGM_LO, PGM_HI
%define mmCOMPUTE_PGM_RSRC1             0x2e12  ; [hdr] RSRC1, RSRC2
%define mmCOMPUTE_RESOURCE_LIMITS       0x2e15  ; [hdr]
%define mmCOMPUTE_STATIC_THREAD_MGMT_SE0 0x2e16 ; [hdr] SE0, SE1 (SE2/SE3 at +3/+4)
%define mmCOMPUTE_TMPRING_SIZE          0x2e18  ; [hdr]
%define mmCOMPUTE_USER_DATA_0           0x2e40  ; [hdr]

; --- PM4 (amdgpu/vid.h) [hdr] -----------------------------------------------
%define PACKET3_SET_SH_REG_START        0x2c00
%define PACKET3_NOP                     0x10
%define PACKET3_DISPATCH_DIRECT         0x15
%define PACKET3_RELEASE_MEM             0x49
%define PACKET3_ACQUIRE_MEM             0x58
%define PACKET3_SET_SH_REG              0x76
%define PACKET3(op,n)                   ((3 << 30) | (((n) & 0x3fff) << 16) | (((op) & 0xff) << 8))
%define PACKET3_COMPUTE(op,n)           (PACKET3(op,n) | 2)
%define EOP_TC_WB_ACTION_EN             (1 << 15)
%define EOP_TCL1_ACTION_EN              (1 << 16)
%define EOP_TC_ACTION_EN                (1 << 17)
%define EVENT_TYPE(x)                   (x)
%define EVENT_INDEX(x)                  ((x) << 8)
%define DATA_SEL(x)                     ((x) << 29)
%define INT_SEL(x)                      ((x) << 24)
%define CACHE_FLUSH_AND_INV_TS_EVENT    0x14    ; [mem] radeon/sid.h
%define CP_COHER_TCL1                   (1 << 22) ; ACQUIRE_MEM CP_COHER_CNTL [hdr]
%define CP_COHER_TC                     (1 << 23)
%define CP_COHER_SH_KCACHE              (1 << 27)
%define CP_COHER_SH_ICACHE              (1 << 29)

; --- CP / RLC status (diagnostics) [hdr] -------------------------------------
%define mmGRBM_STATUS2                  0x2002
%define mmCP_CPC_STATUS                 0x2084
%define mmCP_CPC_BUSY_STAT              0x2085
%define mmCP_CPC_STALLED_STAT1          0x2086
%define mmCP_CPF_STATUS                 0x2087
%define mmCP_CPF_BUSY_STAT              0x2088
%define mmCP_MEC_ME1_HEADER_DUMP        0x208e
%define mmCP_HQD_ERROR                  0x3278
%define mmRLC_STAT                      0xec04
%define mmRLC_GPM_STAT                  0xec40
%define mmRLC_CP_SCHEDULERS             0xecaa
%define POL_HQD_LAST_REG                0x3279  ; CP_HQD_EOP_WPTR_MEM (vi_mqd ordinal 180)

; --- vi_mqd (include/vi_structs.h) dword ordinals [hdr] -----------------------
%define MQD_HEADER                      0
%define MQD_PIPELINESTAT_ENABLE         11
%define MQD_STM_SE0                     23
%define MQD_STM_SE1                     24
%define MQD_STM_SE2                     26
%define MQD_STM_SE3                     27
%define MQD_MISC_RESERVED               32
%define MQD_DYN_CU_MASK_ADDR_LO         126
%define MQD_DYN_CU_MASK_ADDR_HI         127
%define MQD_HQD_REGS                    128     ; = CP_MQD_BASE_ADDR, then 1:1 to 0x3279
%define MQD_HQD_ACTIVE                  130
%define POL_MQD_CU_MASK_OFF             0xf00   ; dynamic_cu_mask / dynamic_rb_mask

; --- SMC indirect (thermal) --------------------------------------------------
%define mmSMC_IND_INDEX_11              0x01ac  ; [hdr]
%define mmSMC_IND_DATA_11               0x01ad  ; [hdr]
%define ixCG_MULT_THERMAL_STATUS        0xc0300014 ; [mem]
%define CTF_TEMP_MASK                   0x0003fe00 ; [mem]
%define CTF_TEMP_SHIFT                  9
%define ixSMC_SYSCON_RESET_CNTL         0x80000000 ; [hdr]
%define ixSMC_SYSCON_CLOCK_CNTL_0       0x80000004 ; [hdr]
%define ixSMC_PC_C                      0x80000370 ; [hdr]
%define ixRCU_UC_EVENTS                 0xc0000004 ; [hdr]
%define ixFIRMWARE_FLAGS                0x0003f000 ; [hdr]

; --- amdgpu firmware container (amdgpu_ucode.h) ------------------------------
%define FW_HDR_SIZE_BYTES               0
%define FW_HDR_UCODE_VERSION            16
%define FW_HDR_UCODE_SIZE_BYTES         20
%define FW_HDR_UCODE_ARRAY_OFFSET       24
%define FW_HDR_MIN                      32      ; common_firmware_header bytes
