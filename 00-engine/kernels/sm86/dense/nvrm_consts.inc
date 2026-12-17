; ============================================================================
; nvrm_consts.inc - Exact NVIDIA Open Kernel Module 610.43.02 + UVM + QMDv03_00
;                   constants, ioctl numbers, and struct offsets for Ampere GA102
; Pure x86-64 NASM assembly (zero libc, zero libcuda.so)
; ============================================================================

; --- Linux x86-64 syscalls ---
%define SYS_read                0
%define SYS_write               1
%define SYS_close               3
%define SYS_fstat               5
%define SYS_mmap                9
%define SYS_munmap              11
%define SYS_ioctl               16
%define SYS_sched_yield         24
%define SYS_clock_gettime       228
%define SYS_exit_group          231
%define SYS_openat              257

%define AT_FDCWD                -100
%define O_RDONLY                0
%define O_RDWR                  2
%define O_CLOEXEC               0x80000
%define O_RDWR_CLOEXEC          0x80002

%define PROT_READ               1
%define PROT_WRITE              2
%define PROT_RW                 3
%define MAP_SHARED              1
%define MAP_PRIVATE             2
%define MAP_FIXED               0x10
%define MAP_ANONYMOUS           0x20
%define MAP_PRIV_ANON           0x22
%define MAP_SHARED_FIXED        0x11
%define CLOCK_MONOTONIC         1

; --- NVRM ioctl command numbers (verified against open-gpu-kernel-modules 610.43.02) ---
%define IOCTL_NV_CARD_INFO          0xd20046c8  ; _IOWR('F', 200, nv_ioctl_card_info_t[64])
%define IOCTL_NV_REGISTER_FD        0xc00446c9  ; _IOWR('F', 201, nv_ioctl_register_fd_t)
%define IOCTL_NV_RM_FREE            0xc0104629  ; _IOWR('F', 0x29, NVOS00_PARAMETERS)
%define IOCTL_NV_RM_CONTROL         0xc020462a  ; _IOWR('F', 0x2a, NVOS54_PARAMETERS)
%define IOCTL_NV_RM_ALLOC           0xc020462b  ; _IOWR('F', 0x2b, NVOS21_PARAMETERS)
%define IOCTL_NV_RM_MAP_MEMORY      0xc038464e  ; _IOWR('F', 0x4e, nv_ioctl_nvos33_parameters_with_fd)
%define IOCTL_NV_RM_MAP_MEMORY_DMA  0xc0404657  ; _IOWR('F', 0x57, NVOS46_PARAMETERS)

; --- UVM ioctl command numbers (driver 610.43.02) ---
%define IOCTL_UVM_INITIALIZE                0x30000001
%define IOCTL_UVM_MM_INITIALIZE             0x0000004b
%define IOCTL_UVM_REGISTER_GPU              0x00000025
%define IOCTL_UVM_REGISTER_GPU_VASPACE      0x00000019
%define IOCTL_UVM_REGISTER_CHANNEL          0x0000001b
%define IOCTL_UVM_CREATE_EXTERNAL_RANGE     0x00000049
%define IOCTL_UVM_MAP_EXTERNAL_ALLOCATION   0x00000021
%define IOCTL_UVM_FREE                      0x00000022

; --- NVRM Class IDs (Ampere GA10x sm_86 / Ada AD10x sm_89) ---
%define NV01_ROOT_CLIENT            0x00000041
%define NV01_DEVICE_0               0x00000080
%define NV20_SUBDEVICE_0            0x00002080
%define NV01_MEMORY_VIRTUAL         0x00000070
%define NV01_MEMORY_LOCAL_USER      0x00000040
%define NV01_MEMORY_SYSTEM          0x0000003e
%define FERMI_VASPACE_A             0x000090f1
%define FERMI_CONTEXT_SHARE_A       0x00009067
%define KEPLER_CHANNEL_GROUP_A      0x0000a06c
%define TURING_USERMODE_A           0x0000c461
%define AMPERE_CHANNEL_GPFIFO_A     0x0000c56f
%define AMPERE_COMPUTE_B            0x0000c7c0
%define ADA_COMPUTE_A               0x0000c9c0
%define AMPERE_DMA_COPY_B           0x0000c7b5
%define BLACKWELL_COMPUTE_B         0x0000cec0  ; GB20x (RTX 50xx), SM120, QMD v05_00 only
%define BLACKWELL_DMA_COPY_B        0x0000cab5  ; GB20x copy engine; method offsets match 0xC7B5

; --- NVRM Status Codes (subset used for runtime ABI/class fallback) ---
%define NV_ERR_INVALID_ARGUMENT     0x0000001f
%define NV_ERR_INVALID_PARAM_STRUCT 0x00000020

; --- NVRM Control Command IDs ---
%define NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2          0x00000205
%define NV2080_CTRL_CMD_GPU_GET_GID_INFO            0x2080014a
%define NV2080_CTRL_CMD_PERF_BOOST                  0x2080200a
%define NV2080_CTRL_CMD_FB_FLUSH_GPU_CACHE          0x2080130e
%define NVA06C_CTRL_CMD_GPFIFO_SCHEDULE             0xa06c0101
%define NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN 0xc36f0108

; --- Struct Sizes & Field Offsets ---

; nv_ioctl_card_info_t (72 bytes)
%define CARDINFO_SIZE           72
%define CARDINFO_VALID          0
%define CARDINFO_PCI_DOMAIN     4
%define CARDINFO_PCI_BUS        8       ; bus, slot, function, padding
%define CARDINFO_GPU_ID         16
%define CARDINFO_FB_SIZE        48
%define CARDINFO_MINOR          56

; NVOS21_PARAMETERS (32 bytes)
%define NVOS21_SIZE             32
%define NVOS21_HROOT            0
%define NVOS21_HPARENT          4
%define NVOS21_HNEW             8
%define NVOS21_HCLASS           12
%define NVOS21_PPARMS           16
%define NVOS21_PARMSSIZE        24
%define NVOS21_STATUS           28

; NVOS54_PARAMETERS (32 bytes)
%define NVOS54_SIZE             32
%define NVOS54_HCLIENT          0
%define NVOS54_HOBJECT          4
%define NVOS54_CMD              8
%define NVOS54_FLAGS            12
%define NVOS54_PARAMS           16
%define NVOS54_PARAMSSIZE       24
%define NVOS54_STATUS           28

; nv_ioctl_nvos33_parameters_with_fd (56 bytes)
%define NVOS33FD_SIZE           56
%define NVOS33_HCLIENT          0
%define NVOS33_HDEVICE          4
%define NVOS33_HMEMORY          8
%define NVOS33_OFFSET           16
%define NVOS33_LENGTH           24
%define NVOS33_PLINEAR          32
%define NVOS33_STATUS           40
%define NVOS33_FLAGS            44
%define NVOS33_FD               48

; NVOS46_PARAMETERS (64 bytes)
%define NVOS46_SIZE             64
%define NVOS46_HCLIENT          0
%define NVOS46_HDEVICE          4
%define NVOS46_HDMA             8
%define NVOS46_HMEMORY          12
%define NVOS46_OFFSET           16
%define NVOS46_LENGTH           24
%define NVOS46_FLAGS            32
%define NVOS46_DMAOFFSET        48
%define NVOS46_STATUS           56

; NV0080_ALLOC_PARAMETERS (56 bytes)
%define NV0080_SIZE             56
%define NV0080_DEVICE_ID        0
%define NV0080_HCLIENT_SHARE    4
%define NV0080_VA_MODE          48

; NV2080_ALLOC_PARAMETERS (4 bytes)
%define NV2080_SIZE             4

; NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS (24 bytes)
%define NVMEMVIRT_SIZE          24
%define NVMEMVIRT_OFFSET        0
%define NVMEMVIRT_LIMIT         8
%define NVMEMVIRT_HVASPACE      16

; NV_VASPACE_ALLOCATION_PARAMETERS (56 bytes)
%define NVVASPACE_SIZE          56
%define NVVASPACE_INDEX         0
%define NVVASPACE_FLAGS         4
%define NVVASPACE_VASIZE        8
%define NVVASPACE_VABASE        40

; NV_MEMORY_ALLOCATION_PARAMS (128 bytes)
%define NVMEMALLOC_SIZE         128
%define NVMEMALLOC_OWNER        0
%define NVMEMALLOC_TYPE         4
%define NVMEMALLOC_FLAGS        8
%define NVMEMALLOC_ATTR         24
%define NVMEMALLOC_ATTR2        28
%define NVMEMALLOC_FORMAT       32
%define NVMEMALLOC_MEMSIZE      64
%define NVMEMALLOC_ALIGN        72
%define NVMEMALLOC_OFFSET       80
%define NVMEMALLOC_LIMIT        88

; NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS (20 bytes)
%define NVCHGRP_SIZE            20
%define NVCHGRP_ENGINETYPE      12

; NV_CTXSHARE_ALLOCATION_PARAMETERS (12 bytes)
%define NVCTXSHARE_SIZE         12
%define NVCTXSHARE_HVASPACE     0
%define NVCTXSHARE_FLAGS        4

; NV_CHANNEL_ALLOC_PARAMS
;   R610+:     376 bytes (hHandleVASpace@32 shifts hUserdMemory/userdOffset/engineType)
;   R580/R595: 368 bytes (without hHandleVASpace; tried first at runtime in nvrm.asm)
%define NVCHAN_SIZE             376
%define NVCHAN_HOBJ_ERR         0
%define NVCHAN_HOBJ_BUF         4
%define NVCHAN_GPFIFO_OFF       8
%define NVCHAN_GPFIFO_ENT       16
%define NVCHAN_FLAGS            20
%define NVCHAN_HCTXSHARE        24
%define NVCHAN_HVASPACE         28
%define NVCHAN_HUSERD_MEM       36
%define NVCHAN_USERD_OFF        72
%define NVCHAN_ENGINETYPE       136

%define NVCHAN_R595_SIZE        368
%define NVCHAN_R595_HUSERD_MEM  32
%define NVCHAN_R595_USERD_OFF   64
%define NVCHAN_R595_ENGINETYPE  128

; Control param sizes & offsets
%define CTRL_IDINFO_SIZE        32
%define CTRL_IDINFO_GPUID       0
%define CTRL_IDINFO_DEVINST     8

%define CTRL_GID_SIZE           268
%define CTRL_GID_INDEX          0
%define CTRL_GID_FLAGS          4
%define CTRL_GID_LENGTH         8
%define CTRL_GID_DATA           12

%define CTRL_BOOST_SIZE         8
%define CTRL_BOOST_FLAGS        0
%define CTRL_BOOST_DURATION     4

%define CTRL_SCHED_SIZE         4       ; NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS (3 bytes, pass 3)
%define CTRL_SCHED_ACTUAL_SIZE  3
%define CTRL_TOKEN_SIZE         4

; AmpereAControlGPFifo (USERD, 512 bytes)
%define USERD_GPGET             136
%define USERD_GPPUT             140

; BAR0 Usermode doorbell offset
%define USERMODE_DOORBELL_OFF   0x90

; --- UVM Struct Sizes & Offsets ---
%define UVM_INIT_SIZE           16
%define UVM_INIT_FLAGS          0
%define UVM_INIT_STATUS         8

%define UVM_MM_INIT_SIZE        8
%define UVM_MM_INIT_FD          0
%define UVM_MM_INIT_STATUS      4

%define UVM_REGGPU_SIZE         40
%define UVM_REGGPU_UUID         0
%define UVM_REGGPU_RMFD         24
%define UVM_REGGPU_STATUS       36

%define UVM_REGVA_SIZE          32
%define UVM_REGVA_UUID          0
%define UVM_REGVA_RMFD          16
%define UVM_REGVA_HCLIENT       20
%define UVM_REGVA_HVASPACE      24
%define UVM_REGVA_STATUS        28

%define UVM_REGCH_SIZE          56
%define UVM_REGCH_UUID          0
%define UVM_REGCH_RMFD          16
%define UVM_REGCH_HCLIENT       20
%define UVM_REGCH_HCHAN         24
%define UVM_REGCH_BASE          32
%define UVM_REGCH_LENGTH        40
%define UVM_REGCH_STATUS        48

%define UVM_EXTRANGE_SIZE       24
%define UVM_EXTRANGE_BASE       0
%define UVM_EXTRANGE_LENGTH     8
%define UVM_EXTRANGE_STATUS     16

%define UVM_MAPEXT_SIZE         9264
%define UVM_MAPEXT_BASE         0
%define UVM_MAPEXT_LENGTH       8
%define UVM_MAPEXT_OFFSET       16
%define UVM_MAPEXT_ATTRS        24      ; perGpuAttributes[0]: uuid at +0 (16B), mappingType at +16 (4B)
%define UVM_MAPEXT_ATTR_MTYPE   40      ; 24 + 16
%define UVM_MAPEXT_ATTR_CNT     9240
%define UVM_MAPEXT_RMFD         9248
%define UVM_MAPEXT_HCLIENT      9252
%define UVM_MAPEXT_HMEMORY      9256
%define UVM_MAPEXT_STATUS       9260

; --- Memory & Channel Flags ---
%define VASPACE_FLAGS_UVM       0x48    ; ENABLE_PAGE_FAULTING (1<<6) | IS_EXTERNALLY_OWNED (1<<3)
%define CTXSHARE_FLAGS_ASYNC    1
%define ENGINE_TYPE_GRAPHICS    1
%define PERF_BOOST_FLAGS        0x52    ; (CUDA_YES<<4) | (PRIORITY_HIGH<<6) | BOOST_TO_MAX (2)

; NVOS32 allocation flags
%define NVOS32_TYPE_IMAGE       0
%define NVOS32_TYPE_NOTIFIER    13
%define NVOS32_FL_VRAM          0x0001c101  ; MAP_NOT_REQ | HANDLE_PROV | ALIGN_FORCE | IGNORE_BANK | PERSISTENT_VIDMEM
%define NVOS32_FL_SYSMEM        0x0000c101  ; same without PERSISTENT_VIDMEM

; attr / attr2 presets:
; VRAM 4KB non-contig:  ALLOW_NONCONTIG(3<<27)=0x18000000, attr2: GPU_CACHEABLE_YES(1<<2)|NO_ZBC(1)=0x5
; VRAM 4KB contig:      CONTIG(2<<27)=0x10000000,          attr2: 0x5
; VRAM 2MB huge non-c:  (3<<27)|(3<<23)=0x19800000,        attr2: (1<<2)|(1<<20)|1=0x00100005
; SYSMEM 4KB non-c:     (3<<27)|(1<<25)=0x1a000000,        attr2: GPU_CACHEABLE_NO(2<<2)|NO_ZBC(1)=0x9
%define NVOS32_ATTR_VRAM_4K     0x18000000
%define NVOS32_ATTR_VRAM_4K_C   0x10000000
%define NVOS32_ATTR_VRAM_2M     0x19800000
%define NVOS32_ATTR_SYSMEM_4K   0x1a000000
%define NVOS32_ATTR2_VRAM_4K    0x00000005
%define NVOS32_ATTR2_VRAM_2M    0x00100005
%define NVOS32_ATTR2_SYSMEM_4K  0x00000009

%define NVOS33_FLAGS_WC         0x01000000  ; CACHING_TYPE_WRITECOMBINED(2) << 23
%define NVOS46_FLAGS_MAP        0x00008110  ; PAGE_SIZE_4KB(1<<8) | SNOOP(1<<4) | OFFSET_FIXED(1<<15)

; --- GPU Virtual Address Windows ---
%define GPU_LOW_VA_BASE         0x0000001000000000  ; 64 GB - under 40-bit limit for semaphores & GPFIFO
%define GPU_HIGH_VA_BASE        0x0000002000000000  ; 128 GB - VRAM weights, KV cache, activations, code
%define GPU_LOCAL_MEM_WINDOW    0x0000729300000000
%define GPU_SHARED_MEM_WINDOW   0x0000729400000000

; --- Pushbuffer Methods (subchannel 0 = GPFIFO, subchannel 1 = COMPUTE 0xC7C0, subchannel 4 = COPY 0xC7B5) ---
%define NVC56F_NON_STALL_INTR   0x0020
%define NVC56F_SEM_ADDR_LO      0x005c
%define NVC56F_SEM_EXECUTE      0x006c
%define NVC56F_SEM_EXEC_REL64   0x01100001  ; OPERATION_RELEASE(1) | WFI_EN(1<<20) | PAYLOAD_64BIT(1<<24)
%define NVC56F_SEM_EXEC_ACQ64   0x01000003  ; OPERATION_ACQ_CIRC_GEQ(3) | PAYLOAD_64BIT(1<<24)

%define NVC7C0_SET_OBJECT                       0x0000
%define NVC7C0_WAIT_FOR_IDLE                    0x0110
%define NVC7C0_INVALIDATE_SKED_CACHES           0x0298
%define NVC7C0_SET_SHADER_SHARED_MEM_WIN_A      0x02a0
%define NVC7C0_SEND_PCAS_A                      0x02b4
%define NVC7C0_SEND_SIGNALING_PCAS2_B           0x02c0
%define NVC7C0_PCAS_PREFETCH_SCHEDULE           0x00000009
%define NVC7C0_SET_SHADER_LOCAL_MEM_NT_A        0x02e4
%define NVC7C0_SET_SHADER_LOCAL_MEM_A           0x0790
%define NVC7C0_SET_SHADER_LOCAL_MEM_WIN_A       0x07b0
%define NVC7C0_INV_SHADER_CACHES_NO_WFI         0x1698
%define NVC7C0_INV_ALL_CACHES_VAL               0x00001011  ; INSTRUCTION(1) | GLOBAL_DATA(1<<4) | CONSTANT(1<<12)
%define NVC7C0_INV_GLOBAL_DATA_VAL              0x00000010  ; GLOBAL_DATA(1<<4) only (code & cbuf0 are immutable!)

%define NVC7B5_SET_SEMAPHORE_A                  0x0240
%define NVC7B5_LAUNCH_DMA                       0x0300
%define NVC7B5_OFFSET_IN_UPPER                  0x0400
%define NVC7B5_LINE_LENGTH_IN                   0x0418
%define NVC7B5_DMA_COPY_PITCH_NP                0x00000182  ; NON_PIPELINED(2) | SRC_PITCH(1<<7) | DST_PITCH(1<<8)
%define NVC7B5_DMA_REL_SEM_1W                   0x0000000c  ; FLUSH_EN(1<<2) | RELEASE_ONE_WORD(1<<3)

; Pushbuffer INCR header macro: (2 << 28) | (count << 16) | (subc << 13) | (mthd >> 2)
%define NVM_HDR(subc, mthd, cnt) ((2 << 28) | ((cnt) << 16) | ((subc) << 13) | ((mthd) >> 2))

; --- QMD v03_00 (NVC6C0_QMDV03_00, 256 bytes = 64 dwords) ---
; Fixed template dwords for Ampere sm_86:
;   dw4  (off 0x10): QMD_GROUP_ID=0x3f (bits 5:0) | SM_GLOBAL_CACHING_ENABLE=1 (bit 6) => 0x0000007f
;   dw5  (off 0x14): INVALIDATE_TEX_HDR/SMPL/DATA + SHADER_DATA (bits 26..29) => 0x3c000000
;   dw11 (off 0x2c): CWD_MEMBAR_TYPE=1 (bits 17:16 -> wait: bit 368 = dw11 bit 16!)
;                    API_VISIBLE_CALL_LIMIT=1 (bit 378 = dw11 bit 26), SAMPLER_INDEX=1 (bit 382 = dw11 bit 30)
;                    => (1<<16) | (1<<26) | (1<<30) = 0x44010000
;   dw17 (off 0x44): SHARED_MEM_SIZE[17:0] | MIN_SM_CFG[23:18] | MAX_SM_CFG[30:25]=0x1a
;   dw18 (off 0x48): QMD_MAJOR_VER=3 (bits 7:4 => 0x30) | CTA_THREAD_DIM0[31:16]
;   dw19 (off 0x4c): CTA_THREAD_DIM1[15:0] | CTA_THREAD_DIM2[31:16]
;   dw20 (off 0x50): CBUF_VALID[7:0]=1 | REG_COUNT_V[16:8] | TARGET_SM_CFG[22:17]
;   dw23 (off 0x5c): SHADER_LOCAL_MEM_LOW_SIZE[23:0] | BARRIER_COUNT[31:27]
;   dw24 (off 0x60): RELEASE0_ADDR_LO
;   dw25 (off 0x64): RELEASE0_ADDR_HI[7:0] | MEMBAR_SYSMEM(1<<19) | REL0_EN(1<<23) | PAYLOAD64B(1<<29) | STRUCT_2W(2<<30)
;   dw26 (off 0x68): RELEASE0_PAYLOAD_LO
;   dw27 (off 0x6c): RELEASE0_PAYLOAD_HI
;   dw32 (off 0x80): CBUF0_ADDR_LO
;   dw33 (off 0x84): CBUF0_ADDR_HI[16:0] | CBUF0_INV(1<<18) | CBUF0_SIZE_SH4[31:19]
;   dw48 (off 0xc0): PROG_ADDR_LO
;   dw49 (off 0xc4): PROG_ADDR_HI[16:0]
;   dw50 (off 0xc8): SHADER_LOCAL_MEM_HIGH_SIZE[23:0]
;   dw51 (off 0xcc): PREFETCH_ADDR_HI[8:0] | PREFETCH_SIZE[17:9] | SASS_VERSION[31:24]=0x86
%define QMD_SIZE                256
%define QMD_SLOT_STRIDE         512     ; 256B QMD + 256B cbuf0 (aligned 256B) -> use 1024B if cbuf0 > 256B!
%define QMD_DW4_FLAGS           0x0000007f
%define QMD_DW5_INVALIDATE      0x20000000  ; INVALIDATE_SHADER_DATA_CACHE only (zero texture ops!)
%define QMD_DW11_FLAGS          0x44030000  ; CWD_MEMBAR_TYPE=L1_MEMBAR(3) | API_CALL_LIMIT(1) | SAMPLER_INDEX(1)
%define QMD_DW11_SYSMEMBAR      0x44010000  ; CWD_MEMBAR_TYPE=L1_SYSMEMBAR(1) for sysmem writer (k_argmax_p2)
%define QMD_REL0_FLAGS_64B      0xa0880000  ; STRUCT_2W(2<<30=0x80000000) | PAYLOAD64B(1<<29=0x20000000) | EN(1<<23=0x00800000) | SYSMEMBAR(1<<19=0x00080000)
%define QMD_DEP0_PTR_OFF        (15 * 4)    ; DW15[31:0] = child_va >> 8
%define QMD_DEP0_CTRL_OFF       (16 * 4)    ; DW16[4:0] = ENABLE(1) | ACTION_SCHEDULE(1<<1) | PREFETCH(1<<4)
%define QMD_DEP0_LINK           0x13
%define QMD_DEP0_MASK           0x1f
%define QMD_SASS_SM86           0x86
%define QMD_SASS_SM89           0x89
%define QMD_SASS_SM120          0xa4        ; RM sm_version 0xa04 -> (0xa04 & 0xf00) >> 4 | (0xa04 & 0xf)

; --- Runtime-detected GPU architecture fields in g_gpu (appended after GPU_FB_SIZE) ---
%define GPU_COMPUTE_CLASS       192     ; u32: AMPERE_COMPUTE_B (0xC7C0) or ADA_COMPUTE_A (0xC9C0)
%define GPU_SASS_VERSION        196     ; u32: QMD_SASS_SM86 (0x86) or QMD_SASS_SM89 (0x89)
%define GPU_CHAN_R595           200     ; u32: 0 = unprobed, 1 = R580/R595 368B, 2 = R610+ 376B
%define GPU_COPY_CLASS          204     ; u32: AMPERE_DMA_COPY_B (0xC7B5) or BLACKWELL_DMA_COPY_B (0xCAB5)
