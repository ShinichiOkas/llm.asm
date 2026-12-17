; BM-GSP M2 (BMB_STEP >= 9): compute and copy channels, a semaphore the CPU
; sees, and the SM120 hello kernel checked 256/256, all on M1's client between
; its VAS alloc (step 8) and the client free (step 9).
;
; Memory: one sysmem arena (PciIo AllocateBuffer + Map, like the GSP buffers),
; 2 MB aligned, zeroed, mapped by our own MMU v3 page tables at M2_AVA.
; Page tables, USERD, GPFIFOs, pushbuffers, QMD, code and output live in it.
; Instance blocks, RAMFC and method buffers go in it too, or in the FB slab
; when GSP refuses them in sysmem (m2_golden, m2_user_channel). The GR context
; buffers (arena offsets from A_CTX) are mapped to the FB slab at the same
; offset (S9d: CPU-RM's default and tinygrad's placement), or to the arena when
; GSP refuses that promote. S9l: the page tables live in the FB slab at F_PT
; (VIDEO PDEs), built in the arena's host copy and written page by page through
; BAR1 in physical mode by fb_page, the one BAR1 access, then read back (ledger
; 08:12Z: VRAM RM gave our client only, bounds-checked here and in bmb_audit).
; S9c-S9k had them in sysmem (SYS_COH PDEs) and FECS never acked BIND; tinygrad
; keeps them in VRAM, written through BAR1 (nvdev.py:31, 42-43, 128; ip.py:508-513). New BAR0
; writes: the usermode doorbell W12 0xBB0090, allow-listed for the two
; work-submit tokens GSP returned and nothing else; and W13 0xB80F60 = 0,
; BAR1 back to physical mode (bar1_phys, S9c), after B9 and again at x1.
;
; Flow (m2_step, stored as 0xNN so the hex print reads as step NN; the first
; failure stops it, M1 step 9 frees everything):
;    1 INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO: GR context buffer sizes
;    2 arena: allocate, map, zero; FB slab; page tables into it, walk check
;    3 FERMI_VASPACE_A, RM managed (golden channel's VAS)
;    4 COPY_SERVER_RESERVED_PDES: our PD4/PD3/PD2/PD1 and the server range's own
;      PD0 into it for [VBASE, +512 MB), pageSize 2 MB (S9s: CPU-RM 610's recipe)
;    5 golden channel (GPFIFO_A under the device), up to four shapes
;    6 PROMOTE_CTX golden: main, patch, bundle, pagepool, attribute, RTV,
;      GFXP pool and control block, FECS event, priv access maps. S9o: CPU-RM's
;      3D set, which it promotes on any legacy-mode (bare) channel such as the
;      golden one (kernel_graphics_object.c kgrobjGetPromoteIds_FWCLIENT,
;      bLegacyMode -> bAcquire3d); tinygrad's set lacks GFXP (ip.py:523-533).
;      Page walk again after 4 and 6 (GSP must not have changed our tables),
;      and S9p after 7: GSP's own PDEs/PTEs in our empty slots are shown
;    7 3D object CE97 on it (GSP builds the golden image), CPU-RM's choice on
;      a GPU with graphics (kernel_graphics.c:2513-2531). S9l-S9n had compute
;      CEC0 (tinygrad, GSP fw 570): on HW, FECS "UCODE Fatal Error" (Xid 13 on
;      chid 1) followed it. 8 is unused: S9n dropped tinygrad's golden copy
;      object (ip.py:535-536); CPU-RM's golden channel takes one GR object and
;      frees the client. S9e: M1's
;      client is an internal one (bmb_rm.inc M_H_CLIENT), as tinygrad's and
;      CPU-RM's golden clients are
;    9 FERMI_VASPACE_A, externally owned, 10 SET_PAGE_DIRECTORY to our PD4
;   11 TSG (GR), 12 context share (async subcontext on the external VAS)
;   13 compute channel, 14 compute object, 15 PROMOTE_CTX phys, 16 virt
;   17 copy channel, 18 copy object, 19 TSG schedule
;   20 work-submit token compute, 21 copy (GSP gives the ChID; we add the
;      runlist << 16 and the GB202 doorbell bit 30)
;   22 compute SET_OBJECT + windows + host semaphore release, CPU waits
;   23 copy SET_OBJECT + host semaphore release, CPU waits
;   24 hello kernel: QMD v03 -> v05, SEND_PCAS, QMD release semaphore
;   25 out[tid] == tid * 3 + 0x1000 for 256 threads (CPU, sysmem)
;   26 copy engine out -> out2 (1024 B), semaphore, 256/256 again
; This is tinygrad's PCI flow (runtime/support/nv/ip.py:496-534 golden,
; ops_nv.py:602-690 user channels) with OG610 CPU-RM fields
; (kernel_channel.c:104-260, kernel_graphics_context.c:1709-1875) and the
; launch, copy and submit sequences of kernels/sm86/dense/nvrm.asm and
; test_hello.asm. Offsets: clang on the R610 headers (q-bm/tools/oracle_m.py).

%define SASS_SM120
%include "../kernels/sm86/dense/nvrm_consts.inc"
%include "../kernels/sm86/dense/sass_sm86.inc"

; The kernel and QMD v05 table are emitted with the data (BMB_M2_DATA); their
; constants are needed earlier, so they are restated here and the data macro
; stops the build if the generated table ever disagrees.
%define M2_HELLO_BYTES (sass_hello_end - sass_hello_kernel)
%define M2_QMD5_ROWS 90
%define M2_QMD5_MAJOR_BIT 468
%define M2_QMD5_TYPE_BIT 151
%define M2_QMD5_REGS_BIT 1128

%define RPC_FN_SET_PD 54                ; rpc_global_enums.h:64
%define M2_CL_GPFIFO 0xc96f             ; clc96f.h:27 BLACKWELL_CHANNEL_GPFIFO_A (tinygrad ip.py:390)
%define M2_CL_COMPUTE 0xcec0            ; clcec0.h:27 BLACKWELL_COMPUTE_B
%define M2_CL_3D 0xce97                 ; clce97.h:27 BLACKWELL_B (GB202 GR classes: g_gpu_class_list.c:2884-2904)
%define M2_CL_DMA 0xcab5                ; clcab5.h:27 BLACKWELL_DMA_COPY_B
%define M2_CL_TSG 0xa06c                ; cla06c.h:33 KEPLER_CHANNEL_GROUP_A
%define M2_CL_CTXSHARE 0x9067           ; cl9067.h:33 FERMI_CONTEXT_SHARE_A
%define M2_CMD_GRCTX 0x20800a32         ; ctrl2080internal.h:532
%define M2_CMD_PROMOTE 0x2080012b       ; ctrl2080gpu.h:955
%define M2_CMD_RESPDES 0x90f10106       ; ctrl90f1.h:268
%define M2_CMD_GMMU_INFO 0x20800a59     ; ctrl2080internal.h:1417 GMMU_GET_STATIC_INFO
%define M2_CMD_SFB_REG 0x20800a9d       ; :1863 REGISTER_CLIENT_SHADOW_FAULT_BUFFER
%define M2_CMD_SFB_UNREG 0x20800a9e     ; :1888 UNREGISTER_CLIENT_SHADOW_FAULT_BUFFER
%define SFB_PARAMS 0x5de0               ; register params bytes; type at +0x5dd0
%define SFB_PTES 3000                   ; shadowFaultBufferPteArray[] entries
%define SFQ_CAP 0x00                    ; Queue (queue.h): capacity, pAllocator, pData,
%define SFQ_MSG 0x18                    ; msgSize, getIdx at +0x40, putIdx at +0x80
%define SFQ_GET 0x40
%define SFQ_PUT 0x80
%define M2_CMD_SCHED 0xa06c0101         ; ctrla06c.h:97
%define M2_CMD_TOKEN 0xc36f0108         ; ctrlc36f.h:79
%define M2_ENG_GR 1                     ; NV2080_ENGINE_TYPE_GRAPHICS
%define M2_CTXS_ASYNC 1                 ; nvos.h:3232
%define M2_ADDR_SYSMEM 1                ; g_mem_desc_nvoc.h:97 ADDR_SYSMEM
%define M2_ADDR_FBMEM 2                 ; g_mem_desc_nvoc.h:98 ADDR_FBMEM (tinygrad ip.py:510 addressSpace=2)
%define M2_CACHED 0                     ; nv_memory_type.h:30 NV_MEMORY_CACHED (coherent)
%define M2_PHYS_ATTR 5                  ; ctrl2080gpu.h:1066-1073 APERTURE_COH_SYS | GPU_CACHEABLE_NO
%define M2_PHYS_ATTR_FB 4               ; APERTURE_VIDMEM | GPU_CACHEABLE_NO (tinygrad ip.py:491)
%define M2_GMMU_VIDEO 1                 ; gmmu_fmt.h:291 GMMU_APERTURE_VIDEO (tinygrad ip.py:512 aperture=1)
%define M2_SETPD_FLAGS 8                ; ctrl0080dma.h:812-821 APERTURE_VIDMEM | ALL_CHANNELS (tinygrad ip.py:624 flags=0x8)
%define NV_WPR2_LO_PFB 0x1fa824          ; gh100/dev_fb.h:43-47 WPR2_ADDR_LO, VAL 31:4 = address >> 12 (reads only, fb_page)
%define M2_GOLD_FLAGS 0x200320          ; alloc_channel.h:141,184,203: PRIVILEGED, USERD index 3, page fixed
%define M2_GOLD_IFLAGS 0x1a             ; g_kernel_channel_nvoc.h:173-180: KERNEL, CTXDMA notifier, ECC none
%define M2_UP_IFLAGS 0x15               ; ga10x_m2.inc:765-766: ADMIN, notifier none, ECC none
%define M2_TOKEN_DB (1 << 30)           ; GB202 runlist doorbell enable (kernel_fifo_gb202.c:48-83)
%define M2_DOORBELL 0xbb0090            ; gb100/dev_vm.h:39 VF base 0xB80000 + gb202/dev_vm.h:27 DOORBELL 0x30090
%define M2_BAR1_BLOCK 0xb80f60          ; W13: VREG base 0xB80000 (kern_gpu_tu102.c:94-101, gb100/dev_vm.h:39) + PRIV_FUNC_BAR1_BLOCK_LOW_ADDR 0xF60 (gh100/dev_vm.h:68)
%define NV_GSP_RISCV_RPC 0x1113ec         ; gb202/dev_riscv_pri.h:28 RPC (reads only, gsp_stuck)
%define NV_GSP_RISCV_PRIV_ERR_STAT 0x111420 ; :32
%define NV_GSP_RISCV_PRIV_ERR_INFO 0x111424 ; :33
%define NV_GSP_RISCV_PRIV_ERR_ADDR 0x111428 ; :34
%define NV_GSP_RISCV_PRIV_ERR_ADDR_HI 0x11142c ; :35
%define NV_GSP_RISCV_HUB_ERR_STAT 0x111430 ; :36
%define ST_MMU_REGS 16                  ; st_mmu_regs (gsp_stuck, reads only)
%define M2_GOLD_FIRST 4                 ; m2_golden's first shape (S9k: 4, then 3)
%define ST_FL_OFFS 7                    ; st_fl_offs (gsp_stuck, reads only)
%define ST_GR_REGS 5                    ; st_gr_regs (gr_regs, reads only)
%define M2_GPCS 11                      ; GPCs on the 5090: GSP-RM's GR handler loops 0..A (S9r LOGRM)

; st_falcon label, base: one line of the registers at st_fl_offs from base.
%macro st_falcon 2
    say %1
    xor ebx,ebx
%%reg:
    lea rax,[st_fl_offs]
    mov edi,[rax+rbx*4]
    add edi,%2
    call gpu_rd32
    show k_space,eax,8
    inc ebx
    cmp ebx,ST_FL_OFFS
    jb %%reg
    say k_nl
%endmacro
%define M2_BAR1_NOTPHYS 0xe00           ; gh100/dev_vm.h:76-80: MODE 9:9 (PHYSICAL 0), TARGET 11:10 (VID_MEM 0)

; Context buffer ids (ctrl0080fifo.h:122-146) and promote ids (ctrl2080gpu.h:903-914).
%define CTX_GR 0x00
%define CTX_PATCH 0x10
%define CTX_BUNDLE 0x11
%define CTX_PAGEPOOL 0x12
%define CTX_ATTRIB 0x13
%define CTX_RTV 0x14
%define CTX_GFXP_POOL 0x15              ; ctrl0080fifo.h:143-144
%define CTX_GFXP_CTRL 0x16
%define CTX_FECS 0x17
%define CTX_PAM 0x18
%define CTX_ENG_STRIDE 208              ; engineContextBuffersInfo[] stride (26 x 8)

; Struct offsets (oracle-m.json).
%define CH_BYTES 376                    ; NV_CHANNEL_ALLOC_PARAMS
%define CH_GPFIFO 8
%define CH_ENTRIES 16
%define CH_FLAGS 20
%define CH_CTXSHARE 24
%define CH_VAS 28
%define CH_USERD_OFF 72                 ; userdOffset[0]
%define CH_ENGINE 136
%define CH_CID 140
%define CH_INST 152                     ; NV_MEMORY_DESC_PARAMS: base, size, addressSpace, cacheAttrib
%define CH_USERD 176
%define CH_RAMFC 200
%define CH_MTHD 224
%define CH_IFLAGS 252
%define PR_BYTES 560                    ; NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS
%define PR_ENGINE 0
%define PR_CHCLIENT 12
%define PR_OBJECT 16
%define PR_COUNT 40
%define PR_ENTRY 48                     ; 32-byte entries: phys, virt, size, physAttr, id16, init8, nonmapped8
%define RP_BYTES 184                    ; COPY_SERVER_RESERVED_PDES_PARAMS
%define RP_PAGESIZE 8
%define RP_LO 16
%define RP_HI 24
%define RP_NLEVELS 32
%define RP_LEVEL 40                     ; 24-byte levels: physAddress, size, aperture, pageShift
%define SPD_BYTES 48                    ; rpc_set_page_directory_v
%define GRCTX_BYTES 1664
%define VAS_FLAGS 4
%define VAS_SIZE 8
%define VAS_BASE 40

; Handles: M1 owns c1000001..4.
%define M2_H_VASG 0xc1000005
%define M2_H_GOLD 0xc1000006
%define M2_H_G3D 0xc1000007
%define M2_H_VASU 0xc1000009
%define M2_H_TSG 0xc100000a
%define M2_H_CTXS 0xc100000b
%define M2_H_CCH 0xc100000c
%define M2_H_CMP 0xc100000d
%define M2_H_ECH 0xc100000e
%define M2_H_DMA 0xc100000f

; GPU VA: PD4/PD3/PD2 index 0; PD1 entry 8 = [VBASE, +512 MB), the server-RM
; range, points at its own empty PD0 (A_RPD0) whose entries GSP-RM writes; entry
; 129 maps the arena 1:1 at M2_AVA. S9s: CPU-RM 610 puts the server range at
; 4 GB (SPLIT_VAS_SERVER_RM_MANAGED_VA_START/SIZE, g_gpu_vaspace_nvoc.h:90-91;
; gpu_vaspace.c:410-420), pins its levels down to PD0 (gpu_vaspace.c:329-360)
; and copies every level down to PD0 with pageSize 2 MB (gpu_vaspace.c:5014-5038).
; GSP-RM swaps in those levels without copying entries or updating the parent
; PDE (gpu_vaspace.c:4262-4329, mmuWalkModifyLevelInstance(.., NV_FALSE x3)), so
; a level we do not hand over stays GSP memory the GPU never walks. S9c-S9r had
; tinygrad's 3 levels at 64 GB (PD1[128] empty): HW S9m/S9n RC fault 1_00000000
; type 0 (PDE) = 4 GB.
%define M2_VBASE 0x100000000
%define M2_PD1_SRV 8
%define M2_AVA 0x1020000000
%define M2_PD1_ARENA 129
%define M2_MAX 0xfe00000                 ; arena cap 254 MB = 127 page tables
%define M2_PDE_VID 0x12                 ; PCF VALID_CACHED_ATS_NOT_ALLOWED (2 << 3) | VIDEO (1 << 1) (gh100/dev_mmu.h:59-72; tinygrad nvdev.py:42-43)
%define M2_PTE 0x60d                    ; KIND GENERIC 6 << 8 | PCF RW_ATOMIC_UNCACHED 1 << 3 | SYS_COH 2 << 1 | VALID
%define M2_PTE_VID 0x601                ; KIND GENERIC | PCF RW_ATOMIC_CACHED 0 | VIDEO 0 | VALID (nvdev.py:37-38)
; (gh100/dev_mmu.h: PDE 0:0 IS_PTE, 2:1 APERTURE, 5:3 PCF, 51:12 ADDRESS; dual PDE small half
; in the high qword 66:65 / 69:67 / 115:76; PTE 0:0 VALID, 2:1, 7:3 PCF, 11:8 KIND, 51:12;
; gb202/dev_mmu.h:28 KIND_GENERIC_MEMORY 6. Levels 56/47/38/29/21/12, tinygrad nvdev.py:138.)

; Arena layout (byte offsets; VA = M2_AVA + offset, device address = m2_dev + offset).
%define A_PD4 0x0000
%define A_PD3 0x1000
%define A_PD2 0x2000
%define A_PD1 0x3000
%define A_PD0 0x4000
%define A_RPD0 0x5000                   ; S9s: PD0 of the server range (GSP fills it)
%define A_PT 0x6000                     ; 127 page tables end at 0x85000
%define A_GRING 0x100000                ; golden GPFIFO 32 entries, USERD at +0x100 (ip.py:510-511)
%define A_GINST 0x101000                ; golden instance block, RAMFC = its first 0x200
%define A_GMTHD 0x102000                ; golden method buffer 0x5000
%define A_CRING 0x108000                ; compute GPFIFO
%define A_CUSERD 0x109000
%define A_CINST 0x10a000
%define A_CMTHD 0x10b000
%define A_ERING 0x110000                ; copy GPFIFO
%define A_EUSERD 0x111000
%define A_EINST 0x112000
%define A_EMTHD 0x113000
%define A_CPB 0x118000                  ; compute pushbuffers: +0 init, +0x400 launch
%define A_EPB 0x119000                  ; copy pushbuffers: +0 init, +0x400 copy
%define A_SEM 0x11a000                  ; +0 compute, +0x10 copy, +0x20 QMD release, +0x30 copy 2
%define A_QMD 0x11b000                  ; v03 +0, cbuf0 +0x100, v05 +0x500
%define A_CODE 0x11c000
%define A_OUT 0x11d000
%define A_OUT2 0x11e000
%define M2_SFB_REGION 0x200000          ; S9r: the arena's last 2 MB: shadow fault queue header,
%define M2_SFB_MAX (M2_SFB_REGION - 0x1000) ; then its packet and metadata pages (HW S9q: GSP
                                        ; wants 0x1E12C0 + 0 metadata, more than S9q's gap)
%define A_CTX 0x200000                  ; GR context buffers from here

; FB slab [m2_fb, +M2_FB_BYTES): instance blocks, RAMFC and method buffers when
; GSP wants them in FB (as tinygrad ip.py:510, 567-571 and OG610 CPU-RM for a
; GSP client, kernel_channel_gm107.c:210-214, place them). GSP and the GPU use
; it; the CPU touches only the page table window [F_PT, + m2_tbytes), through
; BAR1 in fb_page (S9l), and nothing else in it. Carved from the largest
; unprotected static-info FB region like ga10x_m2.inc:820-867, at 256 MB or
; above (upstream: 64 MB) so a GOP scanout up to 8K (133 MB) stays clear.
; S9d: the GR context buffers follow at slab offset A_CTX (the arena offset),
; so the slab reserves M2_FB_BYTES (the whole arena must fit; [bm-engine]'s
; carve starts above m2_fb + M2_FB_BYTES).
%define M2_FB_FLOOR 0x10000000
%define M2_FB_BYTES 0x8000000
%define F_GINST 0x0000                  ; golden instance block, RAMFC = its first 0x200
%define F_GUSERD 0x1000
%define F_GMTHD 0x2000
%define F_CINST 0x8000                  ; compute: instance + RAMFC, method buffer at +0x1000
%define F_EINST 0x10000                 ; copy: same
%define F_PT 0x100000                   ; S9l page tables, arena layout A_PD4..A_PT+ (table window, fb_page)
%define M2_TWIN (A_PT + (M2_MAX >> 21) * 0x1000) ; largest table window: 127 page tables
%define M2_RING 32                      ; GPFIFO entries
%define M2_MTHD 0x5000
%if F_PT < F_EINST + 0x1000 + M2_MTHD || F_PT + M2_TWIN > A_CTX
%error F_PT table window overlaps the instance blocks or the context buffers
%endif
%define M2_QMD5 0x500
%define M2_CBUF 0x100
%define M2_REL 0xcafebabe12345678

; m2 buffer table (m2_buf): one 16-byte row per context buffer: offset, size.
%define B_G0 0                          ; golden main
%define B_G2 1                          ; golden patch
%define B_G3 2                          ; bundle CB
%define B_G4 3                          ; pagepool
%define B_G5 4                          ; attribute CB
%define B_G6 5                          ; RTV CB
%define B_G7 6                          ; GFXP pool
%define B_G8 7                          ; GFXP control block
%define B_G9 8                          ; FECS event
%define B_G10 9                         ; priv access map (phys only)
%define B_G11 10                        ; unrestricted priv access map
%define B_U0 11                         ; user main
%define B_U1 12                         ; user PM
%define B_U2 13                         ; user patch
%define B_COUNT 14
%define M2_GOLD_ROWS 11                 ; m2_gold_rows

; m2_run: the steps above. Sets m2_ok = 1 when all passed. Never frees: the
; arena stays until M1 step 9 has freed the client (m2_release).
m2_run:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov byte [phase],0x0e
    say k_m2
    lea rdi,[k_gr_m2s]                          ; S9u: reads only, before any M2 RPC
    call gr_regs
    mov byte [m2_step],0x01
    call m_clear
    mov edi,M_H_SUBDEV
    mov edx,M2_CMD_GRCTX
    mov ecx,GRCTX_BYTES
    call m2_ctl
    test eax,eax
    jz .fail
    call m2_sizes
    test eax,eax
    jz .fail

    mov byte [m2_step],0x02
    call m2_arena
    test eax,eax
    jz .fail
    call m2_fb_pick
    test eax,eax
    jz .fail
    mov byte [m2_ctx_fb],1
    xor edi,edi                                 ; write every table page
    call m2_tables
    test eax,eax
    jz .fail
    call m2_check
    test eax,eax
    jz .fail
    call m2_sfb_reg                             ; S9q: diagnostics only, never fails M2

    mov byte [m2_step],0x03
    call m_clear
    mov edi,M_H_DEVICE
    mov esi,M2_H_VASG
    mov edx,M_CL_VAS
    mov ecx,M_VAS_BYTES
    call m_alloc
    test eax,eax
    jz .fail

    mov byte [m2_step],0x04
    call m_clear
    lea rbx,[m_tx+M_CTL_HDR]
    mov qword [rbx+RP_PAGESIZE],0x200000        ; NVBIT64(GMMU_PD0_VADDR_BIT_LO) (gpu_vaspace.c:5034)
    mov rax,M2_VBASE
    mov [rbx+RP_LO],rax
    mov rax,M2_VBASE+0x20000000-1
    mov [rbx+RP_HI],rax
    mov dword [rbx+RP_NLEVELS],5                ; PD4..PD0 (gpu_vaspace.c:5023-5031)
    mov rax,[m2_tbase]
    mov [rbx+RP_LEVEL+0],rax                    ; PD4, 2 entries (FB)
    mov qword [rbx+RP_LEVEL+8],16
    mov dword [rbx+RP_LEVEL+16],M2_GMMU_VIDEO
    mov byte [rbx+RP_LEVEL+20],56
    add rax,A_PD3
    mov [rbx+RP_LEVEL+24],rax
    mov qword [rbx+RP_LEVEL+32],0x1000
    mov dword [rbx+RP_LEVEL+40],M2_GMMU_VIDEO
    mov byte [rbx+RP_LEVEL+44],47
    add rax,A_PD2-A_PD3
    mov [rbx+RP_LEVEL+48],rax
    mov qword [rbx+RP_LEVEL+56],0x1000
    mov dword [rbx+RP_LEVEL+64],M2_GMMU_VIDEO
    mov byte [rbx+RP_LEVEL+68],38
    add rax,A_PD1-A_PD2
    mov [rbx+RP_LEVEL+72],rax                   ; PD1
    mov qword [rbx+RP_LEVEL+80],0x1000
    mov dword [rbx+RP_LEVEL+88],M2_GMMU_VIDEO
    mov byte [rbx+RP_LEVEL+92],29
    add rax,A_RPD0-A_PD1
    mov [rbx+RP_LEVEL+96],rax                   ; the server range's PD0
    mov qword [rbx+RP_LEVEL+104],0x1000
    mov dword [rbx+RP_LEVEL+112],M2_GMMU_VIDEO
    mov byte [rbx+RP_LEVEL+116],21
    mov edi,M2_H_VASG
    mov edx,M2_CMD_RESPDES
    mov ecx,RP_BYTES
    call m2_ctl
    test eax,eax
    jz .fail
    call m2_check                               ; GSP holds our PD4/PD3/PD2 now
    test eax,eax
    jz .fail

    mov byte [m2_step],0x05
    call m2_golden
    test eax,eax
    jz .fail
    lea rdi,[k_gr_chan]                         ; S9u: reads only, before the promote
    call gr_regs

    mov byte [m2_step],0x06
    call m2_gold_promote
    test eax,eax
    jz .fail
    call m2_check
    test eax,eax
    jz .fail
    lea rdi,[k_gr_prom]                         ; S9u: reads only, before the CE97 alloc
    call gr_regs

    mov byte [m2_step],0x07
    call m_clear
    mov edi,M2_H_GOLD
    mov esi,M2_H_G3D
    mov edx,M2_CL_3D
    xor ecx,ecx
    call m_alloc
    test eax,eax
    jz .fail
    call m2_check                               ; S9p: what GSP-RM wrote into our tables
    test eax,eax                                ; while it built the golden image
    jz .fail
    lea rdi,[k_gr_gold]                         ; S9t: reads only, before the next RPC
    call gr_regs
    mov edi,200
    call stall_ms
    add dword [pb_turns],200                    ; counted toward the coded reset time
    lea rdi,[k_gr_late]
    call gr_regs

    mov byte [m2_step],0x09
    call m_clear
    mov dword [m_tx+M_ALLOC_HDR+VAS_FLAGS],M_VAS_EXT
    mov rax,0x1fffffb000000                     ; tinygrad ops_nv.py:602
    mov [m_tx+M_ALLOC_HDR+VAS_SIZE],rax
    mov qword [m_tx+M_ALLOC_HDR+VAS_BASE],0x1000
    mov edi,M_H_DEVICE
    mov esi,M2_H_VASU
    mov edx,M_CL_VAS
    mov ecx,M_VAS_BYTES
    call m_alloc
    test eax,eax
    jz .fail

    mov byte [m2_step],0x10
    call m_clear
    mov dword [m_tx+0],M_H_CLIENT
    mov dword [m_tx+4],M_H_DEVICE
    mov dword [m_tx+8],-1                       ; pasid
    mov rax,[m2_tbase]                          ; PD4 (FB)
    mov [m_tx+16],rax
    mov dword [m_tx+24],2                       ; numEntries (57-bit root)
    mov dword [m_tx+28],M2_SETPD_FLAGS
    mov dword [m_tx+32],M2_H_VASU
    mov dword [m_tx+36],0                       ; chId
    mov dword [m_tx+40],1                       ; subDeviceId (ip.py:624)
    mov dword [m_tx+44],-1
    say k_m2_setpd
    mov edx,SPD_BYTES
    mov ecx,RPC_FN_SET_PD
    mov byte [m_rpc_anylen],1                   ; no output: rpc_result 0 suffices
    call m_rpc
    mov byte [m_rpc_anylen],0
    test eax,eax
    jz .fail

    mov byte [m2_step],0x11
    call m_clear
    mov dword [m_tx+M_ALLOC_HDR+12],M2_ENG_GR   ; NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS.engineType
    mov edi,M_H_DEVICE
    mov esi,M2_H_TSG
    mov edx,M2_CL_TSG
    mov ecx,20
    call m_alloc
    test eax,eax
    jz .fail

    mov byte [m2_step],0x12
    call m_clear
    mov dword [m_tx+M_ALLOC_HDR+0],M2_H_VASU
    mov dword [m_tx+M_ALLOC_HDR+4],M2_CTXS_ASYNC
    mov edi,M2_H_TSG
    mov esi,M2_H_CTXS
    mov edx,M2_CL_CTXSHARE
    mov ecx,12
    call m_alloc
    test eax,eax
    jz .fail

    mov byte [m2_step],0x13
    mov esi,M2_H_CCH
    mov edi,A_CRING
    mov edx,F_CINST
    call m2_user_channel
    test eax,eax
    jz .fail
    mov byte [m2_step],0x14
    call m_clear
    mov edi,M2_H_CCH
    mov esi,M2_H_CMP
    mov edx,M2_CL_COMPUTE
    xor ecx,ecx
    call m_alloc
    test eax,eax
    jz .fail
    mov byte [m2_step],0x15
    mov esi,M2_H_CCH
    lea rdi,[m2_user_rows]
    mov ecx,3
    mov edx,1                                   ; phys only (ops_nv.py:595)
    call m2_promote
    test eax,eax
    jz .fail
    mov byte [m2_step],0x16
    mov esi,M2_H_CCH
    lea rdi,[m2_user_rows]
    mov ecx,11
    mov edx,2                                   ; virt only: local 0..2 + global 3..9,11 in M2_H_VASU
    call m2_promote
    test eax,eax
    jz .fail

    mov byte [m2_step],0x17
    mov esi,M2_H_ECH
    mov edi,A_ERING
    mov edx,F_EINST
    call m2_user_channel
    test eax,eax
    jz .fail
    mov byte [m2_step],0x18
    call m_clear
    mov edi,M2_H_ECH
    mov esi,M2_H_DMA
    mov edx,M2_CL_DMA
    mov ecx,8                                   ; NVB0B5_ALLOCATION_PARAMETERS {version=0, engineType=0} -> GRCE0
    call m_alloc
    test eax,eax
    jz .fail

    mov byte [m2_step],0x19
    call m_clear
    mov byte [m_tx+M_CTL_HDR],1                 ; bEnable
    mov edi,M2_H_TSG
    mov edx,M2_CMD_SCHED
    mov ecx,3
    call m2_ctl
    test eax,eax
    jz .fail

    mov byte [m2_step],0x20
    mov edi,M2_H_CCH
    call m2_token
    test eax,eax
    jz .fail
    mov [m2_tok_c],edx
    mov byte [m2_step],0x21
    mov edi,M2_H_ECH
    call m2_token
    test eax,eax
    jz .fail
    mov [m2_tok_e],edx
    show k_m2_tok,[m2_tok_c],8
    show k_m2_tok_e,[m2_tok_e],8
    say k_nl

    mov byte [m2_step],0x22
    call m2_compute_init
    test eax,eax
    jz .gpu_fail
    mov byte [m2_step],0x23
    call m2_copy_init
    test eax,eax
    jz .gpu_fail
    mov byte [m2_step],0x24
    call m2_launch
    test eax,eax
    jz .gpu_fail
    mov byte [m2_step],0x25
    mov eax,A_OUT
    call m2_verify
    test eax,eax
    jz .fail
    mov byte [m2_step],0x26
    call m2_copy_out
    test eax,eax
    jz .gpu_fail
    mov eax,A_OUT2
    call m2_verify
    test eax,eax
    jz .fail
    mov byte [m2_ok],1
    say k_m2_ok
    jmp .out
.gpu_fail:
    call m2_drain
.fail:
    movzx eax,byte [m2_step]
    mov [m2_fail_step],al
    show k_m2_fail,eax,2
    say k_nl
.out:
    call m2_sfb_unreg                           ; S9q: before the client free (kept off
    pop r15                                     ; bmb_rm.inc so m3-hook.patch still applies)
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; m2_ctl(edi = hObject, edx = cmd, ecx = param bytes, params at m_tx + 40):
; m_ctl on any object. eax = 1 when rpc_result and status are 0.
m2_ctl:
    mov dword [m_tx+0],M_H_CLIENT
    mov [m_tx+4],edi
    mov [m_tx+8],edx
    mov [m_tx+16],ecx
    show k_m_ctl,edx,8
    show k_m_h,[m_tx+4],8
    say k_nl
    mov edx,[m_tx+16]
    add edx,M_CTL_HDR
    mov ecx,RPC_CONTROL
    call m_rpc
    test eax,eax
    jz .out
    mov eax,[rx_wire+48+12]
    jmp m_status
.out:
    ret

; m2_token(edi = channel): GET_WORK_SUBMIT_TOKEN, eax = 1 ok. edx = the GB202
; doorbell value: VECTOR = ChID, RUNLIST_ID 22:16, RUNLIST_DOORBELL bit 30
; (gb202/dev_vm.h:27-32). GSP answers the bare ChID (tinygrad ip.py:615), so the
; GR runlist << 16 and bit 30 are added (both channels sit in the GR TSG); a
; value that already has bit 30 (kernel_fifo_gb202.c:71-74 shape) is kept.
m2_token:
    push rbx
    mov ebx,edi                                 ; m_clear takes rdi
    call m_clear
    mov dword [m_tx+M_CTL_HDR],-1
    mov edi,ebx
    mov edx,M2_CMD_TOKEN
    mov ecx,4
    call m2_ctl
    test eax,eax
    jz .out
    mov edx,[rx_wire+48+M_CTL_HDR]
    test edx,M2_TOKEN_DB
    jnz .out
    mov ecx,[m_rl_gr]
    shl ecx,16
    or edx,ecx
    or edx,M2_TOKEN_DB
.out:
    pop rbx
    ret

; m2_sizes: GR context buffer sizes from the GRCTX reply (engine 0), placed
; from A_CTX each at its alignment (attribute CB at 2 MB, ip.py:527-531); a
; size of NV_U32_MAX (buffer not on this GPU) leaves the row at size 0;
; m2_size = arena bytes (2 MB multiple). eax = 1 when it fits M2_MAX.
m2_sizes:
    push rbx
    push r12
    push r13
    push r14
    lea r12,[rx_wire+48+M_CTL_HDR]
    lea rbx,[m2_size_rows]
    mov r13d,A_CTX                              ; cursor
    xor r14d,r14d                               ; row
.row:
    movzx eax,byte [rbx]                        ; ctx id
    mov ecx,[r12+rax*8]                         ; size
    mov edx,[r12+rax*8+4]                       ; alignment
    cmp ecx,-1
    jne .present
    xor ecx,ecx                                 ; NV_U32_MAX: not on this GPU, size 0,
    mov edx,0x1000                              ; never promoted (kernel_graphics.c:2486)
    jmp .sz_ok
.present:
    mov ecx,ecx                                 ; zero-extend to 64-bit for overflow-free sizing
    mov edx,edx
    movzx r10d,byte [rbx+1]                     ; extra: 1 = +0x40000 (main), 2 = 2 MB align
    cmp r10d,1
    jne .no_add
    add rcx,0x40000
.no_add:
    cmp r10d,2
    jne .no_big
    mov edx,0x200000
.no_big:
    cmp rdx,0x1000
    jae .al_chk
    mov edx,0x1000
.al_chk:
    cmp rdx,M2_MAX
    ja .big
    lea rax,[rdx-1]                             ; alignment must be a power of two
    test rdx,rax
    jnz .big
    add rcx,rax                                 ; size = round_up(size, align) in 64-bit
    jc .big
    not rax
    and rcx,rax
    test rcx,rcx
    jnz .sz_bound
    mov ecx,0x1000
.sz_bound:
    cmp rcx,M2_MAX
    ja .big
.sz_ok:
    mov r13d,r13d
    lea rax,[rdx-1]                             ; cursor = round_up(cursor, align) in 64-bit
    add r13,rax
    jc .big
    not rax
    and r13,rax
    cmp r13,M2_MAX
    ja .big
    mov eax,r14d
    shl eax,4
    lea r10,[m2_buf]
    mov [r10+rax],r13
    mov [r10+rax+8],rcx
    add r13,rcx
    jc .big
    cmp r13,M2_MAX
    ja .big
    show k_m2_buf,r14d,2
    mov eax,r14d
    shl eax,4
    lea r10,[m2_buf]
    show k_m2_off,[r10+rax],8
    mov eax,r14d
    shl eax,4
    lea r10,[m2_buf]
    show k_m2_sz,[r10+rax+8],8
    say k_nl
    add rbx,2
    inc r14d
    cmp r14d,B_COUNT
    jb .row
    add r13,0x1fffff
    jc .big
    and r13,~0x1fffff
    cmp r13,M2_MAX
    ja .big
    mov [m2_sfb_off],r13d                       ; S9r: shadow fault buffer region
    add r13,M2_SFB_REGION
    jc .big
    cmp r13,M2_MAX
    ja .big
    mov [m2_size],r13
    show k_m2_arena,r13d,8
    say k_nl
    mov eax,1
    jmp .out
.big:
    say k_m2_big
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; m2_arena: PciIo AllocateBuffer + Map (BusMasterCommonBuffer) of m2_size
; + 2 MB; device address aligned up to 2 MB; zeroed. eax = 1 ok.
m2_arena:
    push rbx
    mov rax,[m2_size]
    add rax,0x200000
    shr rax,12
    mov [m2_pages],rax
    mov rdi,[pci_io]
    mov esi,ALLOCATE_ANY_PAGES
    mov edx,EFI_BOOT_SERVICES_DATA
    mov rcx,rax
    lea r8,[m2_raw_host]
    mov r9d,ATTR_MEMORY_CACHED
    mov rax,[rdi+PCI_IO_ALLOCATE_BUFFER]
    call efi_call
    test rax,rax
    js .alloc_fail
    mov byte [m2_up],1
    mov rax,[m2_pages]
    shl rax,12
    mov [m2_map_bytes],rax
    mov rdi,[pci_io]
    mov esi,OP_BUS_MASTER_COMMON_BUFFER
    mov rdx,[m2_raw_host]
    lea rcx,[m2_map_bytes]
    lea r8,[m2_raw_dev]
    lea r9,[m2_map]
    mov rax,[rdi+PCI_IO_MAP]
    call efi_call
    test rax,rax
    js .map_fail
    mov byte [m2_up],2
    mov rax,[m2_pages]
    shl rax,12
    cmp [m2_map_bytes],rax
    jne .short
    mov rax,[m2_raw_dev]
    neg rax
    and eax,0x1fffff                            ; bytes to the next 2 MB
    mov rdx,[m2_raw_host]
    add rdx,rax
    mov [m2_host],rdx
    add rax,[m2_raw_dev]
    mov [m2_dev],rax
    shr rax,52
    jnz .short                                  ; PTE address field is 51:12
    mov rdi,[m2_host]
    mov rcx,[m2_size]
    shr rcx,3
    xor eax,eax
    rep stosq
    show64 k_m2_host,[m2_host]
    show64 k_m2_dev,[m2_dev]
    say k_nl
    mov eax,1
    pop rbx
    ret
.alloc_fail:
    push rax
    say k_m2_alloc_fail
    jmp .status
.map_fail:
    push rax
    say k_m2_map_fail
.status:
    pop rax
    mov ecx,16
    call print_hex
    say k_nl
    xor eax,eax
    pop rbx
    ret
.short:
    say k_m2_short
    xor eax,eax
    pop rbx
    ret

; m2_release: after M1 step 9. Unmap and free the arena only once the client
; is gone (GPU work and GSP mappings are torn down with it); otherwise leave it.
; m2_sfb_reg: S9q. Register a non-replayable client shadow fault buffer, as
; CPU-RM does for a GSP client (kern_gmmu.c:1700-1830), so the packet behind
; event 1005 MMU_FAULT_QUEUED lands in our sysmem (q-bm/shadow-fault-buffer.md).
; Sizes from GMMU_GET_STATIC_INFO; the queue header (queue.c:29-48) at the
; arena's last 2 MB (m2_sfb_off, S9r), the packet pages then the metadata pages
; from the next page, all in the zeroed arena; the
; PTE array holds each page's device address. Host memory and RPCs only. A
; refusal prints and leaves m2_sfb_on 0; m_nv_status is kept as it was.
m2_sfb_reg:
    push rbx
    push r12
    push r13
    mov r13d,[m_nv_status]
    call m_clear
    mov edi,M_H_SUBDEV
    mov edx,M2_CMD_GMMU_INFO
    mov ecx,16
    call m2_ctl
    test eax,eax
    jz .out
    mov r12d,[rx_wire+48+M_CTL_HDR+8]           ; nonReplayableFaultBufferSize
    mov ebx,[rx_wire+48+M_CTL_HDR+12]           ; its metadata size
    show k_sfb_size,r12d,8
    show k_sfb_meta,ebx,8
    say k_nl
    test r12d,r12d
    jz .skip
    test r12d,31
    jnz .skip
    cmp r12d,M2_SFB_MAX                         ; reject raw sizes >= M2_SFB_MAX before rounding
    ja .skip
    cmp ebx,M2_SFB_MAX
    ja .skip
    mov eax,r12d                                ; 64-bit checked page rounding
    add rax,0xfff
    and rax,-0x1000
    mov ecx,ebx
    add rcx,0xfff
    and rcx,-0x1000
    add rax,rcx
    cmp rax,M2_SFB_MAX
    ja .skip
    shr rax,12
    cmp rax,SFB_PTES
    ja .skip
    mov ebx,eax                                 ; pages
    mov rdi,[m2_host]
    mov eax,[m2_sfb_off]
    add rdi,rax
    mov eax,r12d
    shr eax,5
    mov [rdi+SFQ_CAP],rax                       ; capacity = size / NVC369_BUF_SIZE
    mov qword [rdi+SFQ_MSG],32
    mov qword [rdi+SFQ_GET],0
    mov qword [rdi+SFQ_PUT],0
    mov [m2_sfb_cap],eax
    call m_clear
    lea rdi,[m_tx+M_CTL_HDR]
    mov rax,[m2_dev]
    mov ecx,[m2_sfb_off]
    add rax,rcx
    mov [rdi+0],rax                             ; shadowFaultBufferQueuePhysAddr
    mov [rdi+8],r12d                            ; shadowFaultBufferSize
    mov eax,[rx_wire+48+M_CTL_HDR+12]
    mov [rdi+12],eax                            ; shadowFaultBufferMetadataSize
    mov rax,[m2_dev]
    mov ecx,[m2_sfb_off]
    add rax,rcx
    add rax,0x1000
    xor ecx,ecx
.pte:
    mov [rdi+16+rcx*8],rax                      ; shadowFaultBufferPteArray[i]
    add rax,0x1000
    inc ecx
    cmp ecx,ebx
    jb .pte
    mov dword [rdi+16+SFB_PTES*8],0             ; NON_REPLAYABLE (ctrl2080internal.h:1836)
    mov edi,M_H_SUBDEV
    mov edx,M2_CMD_SFB_REG
    mov ecx,SFB_PARAMS
    call m2_ctl
    test eax,eax
    jz .out
    mov byte [m2_sfb_on],1
    say k_sfb_on
    jmp .out
.skip:
    say k_sfb_skip
.out:
    mov [m_nv_status],r13d
    pop r13
    pop r12
    pop rbx
    ret

; m2_sfb_unreg: S9q. Before the client free: GSP stops using our pages.
m2_sfb_unreg:
    cmp byte [m2_sfb_on],0
    je .out
    push rbx
    mov ebx,[m_nv_status]
    call m_clear
    mov edi,M_H_SUBDEV
    mov edx,M2_CMD_SFB_UNREG
    mov ecx,4
    call m2_ctl
    mov [m_nv_status],ebx
    mov byte [m2_sfb_on],0
    pop rbx
.out:
    ret

; m2_sfb_show: S9q, from event_detail on 1005. Print the queue indices and up
; to 4 packets from getIdx (8 raw dwords each, clc369.h:34-63: inst, addr,
; timestamp, engine id, then fault type 4:0 / client 14:8 / access 19:16 /
; gpc 28:24), then advance getIdx past what was shown. Host memory only.
m2_sfb_show:
    cmp byte [m2_sfb_on],0
    je .none
    push rbx
    push r12
    push r13
    mov rbx,[m2_host]
    mov eax,[m2_sfb_off]
    add rbx,rax
    show k_sfb_get,[rbx+SFQ_GET],8
    show k_sfb_put,[rbx+SFQ_PUT],8
    say k_nl
    mov r12,[rbx+SFQ_GET]
    xor r13d,r13d
.pkt:
    cmp r12,[rbx+SFQ_PUT]
    je .done
    cmp r12d,[m2_sfb_cap]
    jae .done
    cmp r13d,4
    jae .done
    say k_sfb_pkt
    mov rsi,rbx
    add rsi,0x1000
    mov eax,r12d
    shl eax,5
    add rsi,rax
    push rbx
    xor ebx,ebx
.dw:
    push rsi
    show k_space,[rsi+rbx*4],8
    pop rsi
    inc ebx
    cmp ebx,8
    jb .dw
    pop rbx
    say k_nl
    inc r13d
    inc r12d
    cmp r12d,[m2_sfb_cap]
    jb .pkt
    xor r12d,r12d
    jmp .pkt
.done:
    mov [rbx+SFQ_GET],r12
    pop r13
    pop r12
    pop rbx
    ret
.none:
    say k_nl
    ret

m2_release:
    cmp byte [m2_up],0
    je .out
    cmp byte [m_client_up],0
    jne .keep
    cmp byte [m2_up],2
    jne .free
    mov rdi,[pci_io]
    mov rsi,[m2_map]
    mov rax,[rdi+PCI_IO_UNMAP]
    call efi_call
.free:
    mov rdi,[pci_io]
    mov rsi,[m2_pages]
    mov rdx,[m2_raw_host]
    mov rax,[rdi+PCI_IO_FREE_BUFFER]
    call efi_call
    mov byte [m2_up],0
    say k_m2_freed
    ret
.keep:
    say k_m2_kept
.out:
    ret

; m2_tables(edi = first table offset to write): PD4[0] -> PD3[0] -> PD2[0] ->
; PD1[129] -> PD0 (small halves) -> one 4 KB page table per 2 MB of arena,
; S9s: PD2[0] -> PD1[8] -> A_RPD0, left empty for GSP-RM (server range),
; every page mapped 1:1. Built in the arena's host copy (offsets A_PD4..), the
; tables' FB home is m2_tbase = m2_fb + F_PT (VIDEO PDEs); then m2_vram writes
; the host pages from the given offset on to FB and reads them back. Step 02
; writes all; the sysmem re-promote rewrites only the page tables (A_PT on),
; so whatever GSP put in our upper levels since step 04 stays. eax = 1 ok.
m2_tables:
    push rdi
    mov rax,[m2_fb]
    add rax,F_PT
    mov [m2_tbase],rax
    mov rcx,[m2_size]
    shr rcx,21
    shl rcx,12
    add rcx,A_PT
    mov [m2_tbytes],rcx
    mov rdi,[m2_host]
    lea rdx,[rax+A_PD3+M2_PDE_VID]
    mov [rdi+A_PD4],rdx
    lea rdx,[rax+A_PD2+M2_PDE_VID]
    mov [rdi+A_PD3],rdx
    lea rdx,[rax+A_PD1+M2_PDE_VID]
    mov [rdi+A_PD2],rdx
    lea rdx,[rax+A_PD0+M2_PDE_VID]
    mov [rdi+A_PD1+8*M2_PD1_ARENA],rdx
    lea rdx,[rax+A_RPD0+M2_PDE_VID]
    mov [rdi+A_PD1+8*M2_PD1_SRV],rdx
    mov rcx,[m2_size]
    shr rcx,21                                  ; page tables
    xor r8d,r8d
.pde:
    mov rdx,r8
    shl rdx,12
    lea rdx,[rax+rdx+A_PT+M2_PDE_VID]
    mov r9,r8
    shl r9,4
    mov qword [rdi+r9+A_PD0],0                  ; big half invalid
    mov [rdi+r9+A_PD0+8],rdx                    ; small half
    inc r8
    cmp r8,rcx
    jb .pde
    mov rax,[m2_dev]
    mov rcx,[m2_size]
    shr rcx,12                                  ; pages
    xor r8d,r8d
.pte:
    mov rdx,r8
    shl rdx,12
    cmp rdx,A_CTX
    jb .sys
    cmp byte [m2_ctx_fb],0
    je .sys
    add rdx,[m2_fb]                             ; GR context: FB slab, same offset
    or rdx,M2_PTE_VID
    jmp .put
.sys:
    lea rdx,[rax+rdx+M2_PTE]
.put:
    mov [rdi+r8*8+A_PT],rdx
    inc r8
    cmp r8,rcx
    jb .pte
    pop rdi
    mov esi,1
    jmp m2_vram

; m2_vram(edi = first table offset, esi = 1 write, 0 check): for every table
; page from that offset to m2_tbytes, fb_page writes the host copy to FB
; (esi 1) and reads the page back. A written page must read back exactly. A
; check (esi 0) also takes a qword the host copy holds as 0 and FB does not
; (GSP's own entry in a slot we left empty, e.g. after RESERVED_PDES); the
; first 16 are shown (S9p: also after the golden object, where GSP-RM may add
; its own mappings). Any other difference, or a page fb_page refuses, fails.
; eax = 1 ok.
m2_vram:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov ebx,edi
    mov r12d,esi
    xor r15d,r15d                               ; filled slots shown
.page:
    cmp rbx,[m2_tbytes]
    jae .done
    mov rdi,[m2_tbase]
    add rdi,rbx
    mov rsi,[m2_host]
    add rsi,rbx
    mov edx,r12d
    call fb_page
    test eax,eax
    jz .io
    xor r13d,r13d                               ; qword
.q:
    lea rcx,[fb_vbuf]
    mov rax,[rcx+r13*8]
    mov rdx,[m2_host]
    add rdx,rbx
    mov rdx,[rdx+r13*8]
    cmp rax,rdx
    je .next
    test r12d,r12d
    jnz .diff
    test rdx,rdx
    jnz .diff
    cmp r15d,16
    jae .next
    inc r15d
    mov r14,rax
    lea eax,[rbx+r13*8]
    show k_m2_vfill,eax,8
    show64 k_m2_vgsp,r14
    say k_nl
.next:
    inc r13d
    cmp r13d,512
    jb .q
    add ebx,0x1000
    jmp .page
.diff:
    mov r14,rax
    mov r15,rdx
    lea eax,[rbx+r13*8]
    show k_m2_vbad,eax,8
    show64 k_m2_vfb,r14
    show64 k_m2_vhost,r15
    say k_nl
    xor eax,eax
    jmp .out
.io:
    mov rax,[m2_tbase]
    add rax,rbx
    show64 k_m2_vio,rax
    say k_nl
    xor eax,eax
    jmp .out
.done:
    test r12d,r12d
    jz .ok
    show64 k_m2_vram,[m2_tbase]
    show k_m2_vbytes,[m2_tbytes],8
    say k_m2_vok
.ok:
    mov eax,1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; fb_page(rdi = FB address, rsi = host page, edx = 1 write the page then read
; it back, 0 read only) -> eax = 1 with fb_vbuf = the page as read, 0 refused
; or failed. The only BAR1 access (S9l; ledger 08:12Z: CPU writes only into
; VRAM RM gave our client). Checked here on every page, before any access:
; 4 KB aligned; inside the table window [m2_tbase, + m2_tbytes), the window at
; m2_fb + F_PT and at most M2_TWIN long, so inside the FB slab below the
; context buffers (F_PT asserts); inside B0's FB BAR (bar_len + 8); clear of
; WPR2 [LO, HI + 4 KB) while WPR2 is up (gh100/dev_fb.h:43-56: VAL 31:4 =
; address >> 12), a failed read (FFFFFFFF) refusing; BAR1 block physical
; (MODE and TARGET bits 0xE00 clear, gh100/dev_vm.h:76-84) right before. In
; physical mode a BAR1 offset is the FB address (tinygrad nvdev.py:128, 31
; writes its page tables this way). BarIndex 1 is the FB BAR in both
; numberings read_bars meets (BAR0 is 32-bit, the FB BAR the next one).
fb_page:
    push rbx
    push r12
    push r13
    push r14
    mov rbx,rdi
    mov r12,rsi
    mov r13d,edx
    test ebx,0xfff
    jnz .deny
    mov rax,[m2_fb]
    add rax,F_PT
    cmp [m2_tbase],rax
    jne .deny
    mov rcx,[m2_tbytes]
    cmp rcx,M2_TWIN
    ja .deny
    cmp rbx,rax
    jb .deny
    add rax,rcx
    lea rdx,[rbx+0x1000]
    cmp rdx,rax
    ja .deny
    cmp rdx,[bar_len+8]
    ja .deny
    mov edi,NV_WPR2_LO_PFB
    call gpu_rd32
    mov r14d,eax
    mov edi,NV_WPR2_HI_PFB
    call gpu_rd32
    cmp r14d,-1
    je .deny
    cmp eax,-1
    je .deny
    and r14d,0xfffffff0
    shl r14,8                                   ; WPR2 start
    and eax,0xfffffff0
    shl rax,8
    add rax,0x1000                              ; WPR2 end
    cmp r14,rax
    jae .clear                                  ; WPR2 down
    cmp rbx,rax
    jae .clear                                  ; page above it
    lea rdx,[rbx+0x1000]
    cmp rdx,r14
    ja .deny                                    ; page not below it
.clear:
    mov edi,M2_BAR1_BLOCK
    call gpu_rd32
    test eax,M2_BAR1_NOTPHYS
    jnz .deny
%ifdef BMB_SIM
    call sim_fb_page
%else
    test r13d,r13d
    jz .read
    mov rdi,[pci_io]
    mov esi,WIDTH_UINT32
    mov edx,1                                   ; BarIndex 1: FB BAR
    mov rcx,rbx                                 ; Offset: the FB address
    mov r8d,1024
    mov r9,r12
    mov rax,[rdi+PCI_IO_MEM_WRITE]
    call efi_call
    test rax,rax
    js .deny
.read:
    mov rdi,[pci_io]
    mov esi,WIDTH_UINT32
    mov edx,1                                   ; BarIndex 1: FB BAR
    mov rcx,rbx
    mov r8d,1024
    lea r9,[fb_vbuf]
    mov rax,[rdi+PCI_IO_MEM_READ]
    call efi_call
    test rax,rax
    js .deny
    mov eax,1
%endif
    jmp .out
.deny:
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; m2_walk(rax = GPU VA): rax = device address the tables give (bit 63 set
; for a VIDEO aperture PTE: an FB address), or -1. Walks the host copy as the
; MMU would (levels 56/47/38/29/21/12, root 2 entries, PD0 256 dual entries
; read on the small half; every table must lie in the FB table window, read at
; the same offset in the host copy; m2_vram checks FB against that copy).
m2_walk:
    push rbx
    push r12
    mov r10,rax
    shr rax,57
    jnz .bad
    mov rbx,[m2_tbase]                          ; table FB address
    lea r12,[m2_levels]
.level:
    movzx ecx,byte [r12]
    mov rax,r10
    shr rax,cl
    mov edx,0x1ff
    cmp ecx,21
    jne .mask
    mov edx,0xff
.mask:
    cmp ecx,56
    jne .masked
    mov edx,1
.masked:
    and eax,edx
    mov rdx,rbx
    sub rdx,[m2_tbase]
    cmp rdx,[m2_tbytes]
    jae .bad
    add rdx,[m2_host]
    cmp ecx,21
    jne .single
    shl eax,4
    mov rax,[rdx+rax+8]                         ; small half
    jmp .entry
.single:
    mov rax,[rdx+rax*8]
.entry:
    cmp ecx,12
    je .pte
    mov edx,eax
    and edx,0x3f                                ; IS_PTE, APERTURE, PCF
    cmp edx,M2_PDE_VID
    jne .bad
    mov rbx,0x000ffffffffff000
    and rbx,rax
    inc r12
    jmp .level
.pte:
    mov edx,eax
    and edx,0xfff
    mov r11,1 << 63
    cmp edx,M2_PTE_VID
    je .addr
    xor r11d,r11d
    cmp edx,M2_PTE
    jne .bad
.addr:
    mov rdx,0x000ffffffffff000
    and rax,rdx
    mov rdx,r10
    and edx,0xfff
    add rax,rdx
    or rax,r11
    pop r12
    pop rbx
    ret
.bad:
    mov rax,-1
    pop r12
    pop rbx
    ret

; m2_check: the walk gives device address = m2_dev + offset for the first and
; last byte of every fixed page, and for every context buffer either that or
; (m2_ctx_fb) FB address m2_fb + offset on a VIDEO PTE. Run after the tables
; are built, after RESERVED_PDES and after the golden promote: GSP holds our
; upper levels from step 04 on and must not have changed them. S9l: first m2_vram reads the FB tables
; back against the host copy. eax = 1 ok.
m2_check:
    push rbx
    push r12
    xor edi,edi
    xor esi,esi
    call m2_vram
    test eax,eax
    jz .bad
    lea rbx,[m2_check_offs]
.fixed:
    mov eax,[rbx]
    cmp eax,-1
    je .bufs
    call m2_check_one
    test eax,eax
    jz .bad
    add rbx,4
    jmp .fixed
.bufs:
    xor r12d,r12d
.buf:
    mov eax,r12d
    shl eax,4
    lea rcx,[m2_buf]
    cmp qword [rcx+rax+8],0
    je .next                                    ; absent buffer
    mov rdx,[rcx+rax]
    push rdx
    mov eax,edx
    call m2_check_one
    pop rdx
    test eax,eax
    jz .bad
    mov eax,r12d
    shl eax,4
    lea rcx,[m2_buf]
    add rdx,[rcx+rax+8]
    lea eax,[edx-1]
    call m2_check_one
    test eax,eax
    jz .bad
.next:
    inc r12d
    cmp r12d,B_COUNT
    jb .buf
    say k_m2_walk_ok
    mov eax,1
    jmp .out
.bad:
    say k_m2_walk_bad
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

; m2_check_one(eax = arena offset): eax = 1 when walk(VA) = dev + offset, or
; for a context buffer with m2_ctx_fb, FB m2_fb + offset on a VIDEO PTE.
m2_check_one:
    push rbx
    mov ebx,eax
    call m2_va
    call m2_walk
    mov rdx,[m2_dev]
    add rdx,rbx
    cmp ebx,A_CTX
    jb .cmp
    cmp byte [m2_ctx_fb],0
    je .cmp
    mov rdx,[m2_fb]
    add rdx,rbx
    bts rdx,63
.cmp:
    cmp rax,rdx
    je .ok
    push rax
    show k_m2_walk_at,ebx,8
    pop rax
    show64 k_m2_got,rax
    say k_nl
    xor eax,eax
    pop rbx
    ret
.ok:
    mov eax,1
    pop rbx
    ret

; m2_va(eax = arena offset): rax = GPU VA. m2_pa: rax = device address.
; m2_hp: rax = host pointer.
m2_va:
    mov eax,eax
    mov rdx,M2_AVA
    add rax,rdx
    ret
m2_pa:
    mov eax,eax
    add rax,[m2_dev]
    ret
m2_hp:
    mov eax,eax
    add rax,[m2_host]
    ret

; m2_desc(rdi = NV_MEMORY_DESC_PARAMS, eax = arena offset, edx = size): sysmem,
; cached (coherent), device address.
m2_desc:
    mov ecx,edx
    call m2_pa
    mov [rdi],rax
    mov [rdi+8],rcx
    mov dword [rdi+16],M2_ADDR_SYSMEM
    mov dword [rdi+20],M2_CACHED
    ret

; m2_fdesc(rdi = NV_MEMORY_DESC_PARAMS, eax = FB slab offset, edx = size):
; FB, cacheAttrib 0 as tinygrad ip.py:510, 567-571.
m2_fdesc:
    mov eax,eax
    add rax,[m2_fb]
    mov [rdi],rax
    mov [rdi+8],rdx
    mov dword [rdi+16],M2_ADDR_FBMEM
    mov dword [rdi+20],0
    ret

; m2_fb_pick: m2_fb = the FB slab (see M2_FB_FLOOR): the largest unprotected
; static-info FB region by size less its reserved tail, from 256 MB or its
; base, 2 MB aligned; the slab (M2_FB_BYTES) must end inside the region and
; hold the arena (m2_size: the context buffers sit at their arena offset).
; eax = 1 ok.
m2_fb_pick:
    push rbx
    xor ebx,ebx
    xor r8d,r8d                                 ; best usable bytes
    xor r9d,r9d                                 ; its base
    xor r10d,r10d                               ; its last usable byte
.region:
    cmp ebx,[m_static+STATIC_REGION_COUNT]
    jae .pick
    imul eax,ebx,STATIC_REGION_BYTES
    lea rcx,[m_static+STATIC_REGION_ARRAY]
    add rcx,rax
    cmp byte [rcx+30],0                         ; bProtected
    jne .next
    mov rax,[rcx+8]
    sub rax,[rcx+16]                            ; limit less reserved
    jb .next
    mov rdx,rax
    sub rax,[rcx]
    jb .next
    inc rax                                     ; usable bytes
    cmp rax,r8
    jbe .next
    mov r8,rax
    mov r9,[rcx]
    mov r10,rdx
.next:
    inc ebx
    jmp .region
.pick:
    test r8,r8
    jz .bad
    mov eax,M2_FB_FLOOR
    cmp r9,rax
    cmova rax,r9
    add rax,0x1fffff
    and rax,-0x200000
    lea rcx,[rax+M2_FB_BYTES-1]
    cmp rcx,r10
    ja .bad
    cmp qword [m2_size],M2_FB_BYTES
    ja .bad
    mov [m2_fb],rax
    show64 k_m2_fb,rax
    say k_nl
    mov eax,1
    pop rbx
    ret
.bad:
    say k_m2_fb_bad
    xor eax,eax
    pop rbx
    ret

; m2_golden: the golden channel, GPFIFO_A under the device on the RM-managed
; VAS; no work is ever submitted to it. S9 on HW: GSP refused tinygrad's shape
; (ip.py:509-512) with sysmem descriptors, NV_ERR_INVALID_ARGUMENT (HW RESULT
; 22:51:15Z). Four shapes in turn; the first GSP accepts is kept. A refusal
; (nonzero NV_STATUS) tries the next one; no reply stops. All four take OG610
; CPU-RM's own golden channel fields (kernel_graphics.c:2425-2440: GR0,
; gpFifoOffset 0 since no work runs) and a 0x200 USERD (ga10x_m2.inc:744):
;   1 sysmem; flags 0x200320 (privileged, ChID 3), internal flags 0x1a (ip.py:512)
;   2 as 1, with instance, RAMFC, USERD and method buffer in the FB slab
;     (ip.py:510, 567-571; kernel_channel_gm107.c:210-214)
;   3 as 2, with flags 0 (GSP picks the ChID), internal flags 0x15 (ga10x_m2.inc:730, 765-766)
;   4 as 1, with the flags of 3
; S9k: shape 4 (sysmem instance block, flags 0), then shape 3 (FB slab).
; S9c-S9j: with shape 3, GSP-RM's first GR object sends FECS BIND_POINTER for
; this channel's instance block and FECS never acks (RM fn 0x1B8B004 ->
; 0x1457E6C, ledger 07:40Z). Shape 4 was never tried (3 always won); a sysmem
; instance block tests whether FECS can read the FB slab one. Shapes 1 and 2
; (refused 0x1F every boot, S9i ruled their state out) are not tried.
; eax = 1 ok, m2_gshape = the shape kept.
m2_golden:
    push rbx
    push r12
    mov r12d,M2_GOLD_FIRST
.try:
    show k_m2_gtry,r12d,1
    say k_nl
    call m_clear
    lea rbx,[m_tx+M_ALLOC_HDR]
    mov dword [rbx+CH_ENTRIES],M2_RING
    mov dword [rbx+CH_VAS],M2_H_VASG
    mov dword [rbx+CH_ENGINE],M2_ENG_GR
    mov dword [rbx+CH_IFLAGS],M2_UP_IFLAGS
    cmp r12d,3
    jae .mem
    mov dword [rbx+CH_FLAGS],M2_GOLD_FLAGS
    mov dword [rbx+CH_CID],3
    mov dword [rbx+CH_IFLAGS],M2_GOLD_IFLAGS
.mem:
    mov eax,r12d
    and eax,3
    cmp eax,2                                   ; shapes 2 and 3
    jb .sys
    lea rdi,[rbx+CH_INST]
    mov eax,F_GINST
    mov edx,0x1000
    call m2_fdesc
    lea rdi,[rbx+CH_RAMFC]
    mov eax,F_GINST
    mov edx,0x200
    call m2_fdesc
    lea rdi,[rbx+CH_USERD]
    mov eax,F_GUSERD
    mov edx,0x200
    call m2_fdesc
    lea rdi,[rbx+CH_MTHD]
    mov eax,F_GMTHD
    mov edx,M2_MTHD
    call m2_fdesc
    jmp .alloc
.sys:
    lea rdi,[rbx+CH_INST]
    mov eax,A_GINST
    mov edx,0x1000
    call m2_desc
    lea rdi,[rbx+CH_RAMFC]
    mov eax,A_GINST
    mov edx,0x200
    call m2_desc
    lea rdi,[rbx+CH_USERD]
    mov eax,A_GRING+M2_RING*8
    mov edx,0x200
    call m2_desc
    lea rdi,[rbx+CH_MTHD]
    mov eax,A_GMTHD
    mov edx,M2_MTHD
    call m2_desc
.alloc:
    mov dword [m_nv_status],0
    mov edi,M_H_DEVICE
    mov esi,M2_H_GOLD
    mov edx,M2_CL_GPFIFO
    mov ecx,CH_BYTES
    call m_alloc
    test eax,eax
    jnz .ok
    cmp dword [m_nv_status],0
    je .out                                     ; no reply: stop
    cmp r12d,4
    jne .none                                   ; shape 3 refused: none left
    mov r12d,3
    jmp .try
.none:
    xor eax,eax
    jmp .out
.ok:
    mov [m2_gshape],r12b
    show k_m2_gok,r12d,1
    say k_nl
    mov eax,1
.out:
    pop r12
    pop rbx
    ret

; m2_user_channel(esi = handle, edi = ring offset, edx = FB slab offset):
; GPFIFO_A under the TSG on the context share, flags 0 (GSP picks the ChID),
; GR engine, internalFlags 0x15 (ADMIN, error/ECC notifiers NONE), userdOffset
; 0 and 0x200 USERD (matching golden shape 4 and ga10x_m2.inc:730-766). USERD
; is always sysmem at ring + 0x1000 (the CPU writes GP_PUT there). Shape 1 puts
; instance, RAMFC and method buffer in sysmem (ring + 0x2000 / + 0x3000), shape 2
; in the FB slab (+0 / +0x1000); a refusal of 1 tries 2. eax = 1 ok.
m2_user_channel:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,esi
    mov r13d,edi
    mov r14d,edx
    mov r15d,1
.try:
    show k_m2_utry,r15d,1
    say k_nl
    call m_clear
    lea rbx,[m_tx+M_ALLOC_HDR]
    mov eax,r13d
    call m2_va
    mov [rbx+CH_GPFIFO],rax
    mov dword [rbx+CH_ENTRIES],M2_RING
    mov dword [rbx+CH_CTXSHARE],M2_H_CTXS
    mov dword [rbx+CH_ENGINE],M2_ENG_GR
    mov dword [rbx+CH_IFLAGS],M2_UP_IFLAGS
    lea rdi,[rbx+CH_USERD]
    lea eax,[r13d+0x1000]
    mov edx,0x200                               ; kernel_fifo_gm107.c:1088, ga10x_m2.inc:744
    call m2_desc
    cmp r15d,2
    je .fb
    lea rdi,[rbx+CH_INST]
    lea eax,[r13d+0x2000]
    mov edx,0x1000
    call m2_desc
    lea rdi,[rbx+CH_RAMFC]
    lea eax,[r13d+0x2000]
    mov edx,0x200
    call m2_desc
    lea rdi,[rbx+CH_MTHD]
    lea eax,[r13d+0x3000]
    mov edx,M2_MTHD
    call m2_desc
    jmp .alloc
.fb:
    lea rdi,[rbx+CH_INST]
    mov eax,r14d
    mov edx,0x1000
    call m2_fdesc
    lea rdi,[rbx+CH_RAMFC]
    mov eax,r14d
    mov edx,0x200
    call m2_fdesc
    lea rdi,[rbx+CH_MTHD]
    lea eax,[r14d+0x1000]
    mov edx,M2_MTHD
    call m2_fdesc
.alloc:
    mov dword [m_nv_status],0
    mov edi,M2_H_TSG
    mov esi,r12d
    mov edx,M2_CL_GPFIFO
    mov ecx,CH_BYTES
    call m_alloc
    test eax,eax
    jnz .out
    cmp dword [m_nv_status],0
    je .out                                     ; no reply: stop
    inc r15d
    cmp r15d,2
    jbe .try
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; m2_gold_promote: step 06. The golden PROMOTE_CTX with the context buffers
; in the FB slab; if GSP refuses it (nonzero NV_STATUS), the context PTEs go
; back to the arena (nothing has run on the GPU yet) and the same promote is
; sent with sysmem buffers, as upstream GA10x does (ga10x_m2.inc:1213-1220).
; eax = 1 ok.
m2_gold_promote:
    mov dword [m_nv_status],0
    mov esi,M2_H_GOLD
    lea rdi,[m2_gold_rows]
    mov ecx,M2_GOLD_ROWS
    xor edx,edx                                 ; per-row phys/virt flags
    call m2_promote
    test eax,eax
    jnz .ok
    cmp dword [m_nv_status],0
    je .ok                                      ; no reply: stop
    say k_m2_ctx_sys
    mov byte [m2_ctx_fb],0
    mov edi,A_PT                                ; page tables only
    call m2_tables
    test eax,eax
    jz .ok
    mov esi,M2_H_GOLD
    lea rdi,[m2_gold_rows]
    mov ecx,M2_GOLD_ROWS
    xor edx,edx
    call m2_promote
.ok:
    ret

; m2_promote(esi = channel, rdi = rows, ecx = count, edx = mode): one
; PROMOTE_CTX for GR on the channel. A row is id, buffer, flags (1 phys,
; 2 virt). Mode 0 takes the row flags, 1 phys only, 2 virt only (ip.py:485-494:
; phys sets bInitialize, size, physAttr; phys without virt sets bNonmapped).
; Rows whose buffer is absent (size 0) are left out. Phys is the FB slab
; address (physAttr VIDMEM) while m2_ctx_fb, else the arena's (COH_SYS).
m2_promote:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,esi
    mov r13,rdi
    mov r14d,ecx
    mov r15d,edx
    call m_clear
    lea rbx,[m_tx+M_CTL_HDR]
    mov dword [rbx+PR_ENGINE],M2_ENG_GR
    mov dword [rbx+PR_CHCLIENT],M_H_CLIENT
    mov [rbx+PR_OBJECT],r12d
    lea rbx,[rbx+PR_ENTRY]
.row:
    movzx r9d,byte [r13+1]                      ; m2_buf row
    shl r9d,4
    lea r10,[m2_buf]
    cmp qword [r10+r9+8],0
    je .skip                                    ; absent on this GPU
    movzx r8d,byte [r13+2]                      ; flags
    test r15d,r15d
    jz .flags
    mov r8d,r15d
.flags:
    movzx eax,byte [r13]
    mov [rbx+28],ax                             ; bufferId
    movzx r9d,byte [r13+1]                      ; m2_buf row
    shl r9d,4
    lea r10,[m2_buf]
    add r9,r10
    test r8d,2
    jz .no_virt
    mov eax,[r9]
    call m2_va
    mov [rbx+8],rax
.no_virt:
    test r8d,1
    jz .next
    mov eax,[r9]
    mov ecx,M2_PHYS_ATTR_FB
    cmp byte [m2_ctx_fb],0
    je .sys
    add rax,[m2_fb]
    jmp .phys
.sys:
    call m2_pa
    mov ecx,M2_PHYS_ATTR
.phys:
    mov [rbx+0],rax
    mov rax,[r9+8]
    mov [rbx+16],rax
    mov [rbx+24],ecx
    mov byte [rbx+30],1                         ; bInitialize
    test r8d,2
    jnz .next
    mov byte [rbx+31],1                         ; bNonmapped
.next:
    add rbx,32
    inc dword [m_tx+M_CTL_HDR+PR_COUNT]
.skip:
    add r13,3
    dec r14d
    jnz .row
    mov edi,M_H_SUBDEV
    mov edx,M2_CMD_PROMOTE
    mov ecx,PR_BYTES
    call m2_ctl
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; m2_submit(esi = 0 compute / 1 copy, eax = pushbuffer arena offset, ecx =
; dwords): GPFIFO entry, GPPut in USERD, then the doorbell with the token
; (nvrm.asm gpu_submit_compute; the pushbuffer is already written).
m2_submit:
    push rbx
    push r12
    mov r12d,ecx
    call m2_va
    mov rdx,r12
    shl rdx,42
    or rax,rdx
    mov rdx,1 << 41
    or rax,rdx                                  ; entry = va | dwords << 42 | 1 << 41
    lea rbx,[m2_put]
    mov ecx,esi
    mov edx,[rbx+rcx*4]                         ; put
    mov r8d,A_CRING
    test esi,esi
    jz .ring
    mov r8d,A_ERING
.ring:
    mov r9,[m2_host]
    add r9,r8                                   ; ring host
    mov r10d,edx
    and r10d,M2_RING-1
    mov [r9+r10*8],rax
    inc edx
    mov [rbx+rcx*4],edx
    and edx,M2_RING-1
    sfence
    mov [r9+0x1000+USERD_GPPUT],edx             ; USERD page follows the ring
    mfence
    mov eax,[m2_tok_c]
    test esi,esi
    jz .tok
    mov eax,[m2_tok_e]
.tok:
    mov esi,eax
    mov edi,M2_DOORBELL
    call gpu_wr32                               ; W12, token values only
    pop r12
    pop rbx
    ret

; m2_wait(eax = semaphore arena offset, rdx = value): 2 s for the qword to
; reach the value. eax = 1 ok; else prints what it holds.
m2_wait:
    push r12
    push rbx
    mov ebx,eax
    call m2_hp
    mov [m2_wptr],rax
    mov [m2_wval],rdx
    poll_until m2_chk_sem,2000
    test eax,eax
    jnz .ok
    show k_m2_sem_at,ebx,8
    mov rax,[m2_wptr]
    show64 k_m2_holds,[rax]
    show64 k_m2_want,[m2_wval]
    say k_nl
    xor eax,eax
.ok:
    pop rbx
    pop r12
    ret

m2_chk_sem:
    mov rax,[m2_wptr]
    mov rax,[rax]
    cmp rax,[m2_wval]
    setae al
    movzx eax,al
    ret

; m2_pb_sem(rdi = pushbuffer host, ecx = dword index, eax = semaphore arena
; offset, rdx = value): host semaphore release on subchannel 0 with WFI
; (nvrm.asm gpu_dma_copy). ecx = next index.
m2_pb_sem:
    push rdx
    call m2_va
    pop rdx
    mov dword [rdi+rcx*4],NVM_HDR(0, NVC56F_SEM_ADDR_LO, 5)
    mov [rdi+rcx*4+4],eax
    shr rax,32
    mov [rdi+rcx*4+8],eax
    mov [rdi+rcx*4+12],edx
    shr rdx,32
    mov [rdi+rcx*4+16],edx
    mov dword [rdi+rcx*4+20],NVC56F_SEM_EXEC_REL64
    add ecx,6
    ret

; m2_compute_init: SET_OBJECT compute on subchannel 1, local and shared
; memory windows (nvrm.asm step 14), semaphore 1. eax = 1 when seen.
m2_compute_init:
    mov eax,A_CPB
    call m2_hp
    mov rdi,rax
    mov dword [rdi+0],NVM_HDR(1, NVC7C0_SET_OBJECT, 1)
    mov dword [rdi+4],M2_CL_COMPUTE
    mov dword [rdi+8],NVM_HDR(1, NVC7C0_SET_SHADER_LOCAL_MEM_WIN_A, 2)
    mov dword [rdi+12],GPU_LOCAL_MEM_WINDOW >> 32
    mov dword [rdi+16],GPU_LOCAL_MEM_WINDOW & 0xffffffff
    mov dword [rdi+20],NVM_HDR(1, NVC7C0_SET_SHADER_SHARED_MEM_WIN_A, 2)
    mov dword [rdi+24],GPU_SHARED_MEM_WINDOW >> 32
    mov dword [rdi+28],GPU_SHARED_MEM_WINDOW & 0xffffffff
    mov ecx,8
    mov eax,A_SEM
    mov edx,1
    call m2_pb_sem
    push rbx
    mov ebx,ecx
    say k_m2_cinit
    mov ecx,ebx
    pop rbx
    xor esi,esi
    mov eax,A_CPB
    call m2_submit
    test eax,eax
    jz .out
    mov eax,A_SEM
    mov edx,1
    call m2_wait
.out:
    ret

; m2_copy_init: SET_OBJECT copy on subchannel 4, semaphore 1.
m2_copy_init:
    mov eax,A_EPB
    call m2_hp
    mov rdi,rax
    mov dword [rdi+0],NVM_HDR(4, NVC7C0_SET_OBJECT, 1)
    mov dword [rdi+4],M2_CL_DMA
    mov ecx,2
    mov eax,A_SEM+0x10
    mov edx,1
    call m2_pb_sem
    push rbx
    mov ebx,ecx
    say k_m2_einit
    mov ecx,ebx
    pop rbx
    mov esi,1
    mov eax,A_EPB
    call m2_submit
    test eax,eax
    jz .out
    mov eax,A_SEM+0x10
    mov edx,1
    call m2_wait
.out:
    ret

; m2_launch: test_hello.asm steps 2, 5 and the SM120 launch: code copied in,
; QMD v03 (gpu_fill_qmd_base), grid 1, block 256, cbuf0 args, release0 at
; A_SEM+0x20, v05 shadow, INV_SHADER_CACHES + SEND_PCAS + SEND_SIGNALING_PCAS2.
m2_launch:
    push rbx
    mov eax,A_CODE
    call m2_hp
    mov rdi,rax
    lea rsi,[sass_hello_kernel]
    mov ecx,M2_HELLO_BYTES
    rep movsb
    mov eax,A_QMD
    call m2_hp
    mov rbx,rax
    call m2_fill_qmd
    mov dword [rbx+12*4],1
    mov dword [rbx+18*4],(256 << 16) | 0x30
    mov eax,A_OUT
    call m2_va
    mov [rbx+M2_CBUF+0x160],rax
    mov dword [rbx+M2_CBUF+0x168],0x1000
    mov eax,A_SEM+0x20
    call m2_va
    mov [rbx+24*4],eax
    shr rax,32
    and eax,0xff
    or eax,QMD_REL0_FLAGS_64B
    mov [rbx+25*4],eax
    mov dword [rbx+26*4],M2_REL & 0xffffffff
    mov dword [rbx+27*4],M2_REL >> 32
    mov rdi,rbx
    lea rsi,[rbx+M2_QMD5]
    call m2_qmd_to_v5
    mov eax,A_CPB+0x400
    call m2_hp
    mov rdi,rax
    mov dword [rdi+0],NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov dword [rdi+4],NVC7C0_INV_ALL_CACHES_VAL
    mov dword [rdi+8],NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    push rdi
    mov eax,A_QMD+M2_QMD5
    call m2_va
    pop rdi
    shr rax,8
    mov [rdi+12],eax
    mov dword [rdi+16],NVM_HDR(1, NVC7C0_SEND_SIGNALING_PCAS2_B, 1)
    mov dword [rdi+20],NVC7C0_PCAS_PREFETCH_SCHEDULE
    say k_m2_launch
    xor esi,esi
    mov eax,A_CPB+0x400
    mov ecx,6
    call m2_submit
    test eax,eax
    jz .out
    mov eax,A_SEM+0x20
    mov rdx,M2_REL
    call m2_wait
.out:
    pop rbx
    ret

; m2_fill_qmd(rbx = QMD host): nvrm.asm gpu_fill_qmd_base for prog A_CODE,
; cbuf0 at +M2_CBUF, 16 registers, 1 KB shared memory, SASS 0xa4 (SM120).
m2_fill_qmd:
    mov dword [rbx+4*4],QMD_DW4_FLAGS
    mov dword [rbx+5*4],QMD_DW5_INVALIDATE
    mov dword [rbx+11*4],QMD_DW11_SYSMEMBAR     ; A_OUT is in sysmem, read directly by CPU at step 25
    mov dword [rbx+12*4],1
    mov dword [rbx+13*4],1
    mov dword [rbx+14*4],1
    mov dword [rbx+17*4],0x400 | (9 << 18) | (0x1a << 25)
    mov dword [rbx+18*4],0x00010030
    mov dword [rbx+19*4],0x00010001
    mov dword [rbx+20*4],1 | (16 << 8) | (9 << 17)
    mov dword [rbx+23*4],1 << 27
    mov eax,A_QMD+M2_CBUF
    call m2_va
    mov [rbx+32*4],eax
    shr rax,32
    and eax,0x1ffff
    or eax,0x30 << 19
    mov [rbx+33*4],eax
    mov eax,A_CODE
    call m2_va
    mov [rbx+48*4],eax
    mov rdx,rax
    shr rdx,32
    and edx,0x1ffff
    mov [rbx+49*4],edx
    shr rax,8
    mov [rbx+8*4],eax
    shr rax,32
    and eax,0x1ff
    mov ecx,M2_HELLO_BYTES >> 8
    test ecx,ecx
    jnz .pf
    mov ecx,1
.pf:
    shl ecx,9
    or eax,ecx
    or eax,QMD_SASS_SM120 << 24
    mov [rbx+51*4],eax
    mov rax,GPU_SHARED_MEM_WINDOW
    mov [rbx+M2_CBUF+0x18],rax
    mov rax,GPU_LOCAL_MEM_WINDOW
    mov [rbx+M2_CBUF+0x20],rax
    mov qword [rbx+M2_CBUF+0x28],0xfffdc0
    ret

; m2_qmd_to_v5(rdi = v03, rsi = v05 destination, zeroed): nvrm.asm
; gpu_qmd_to_v5 without the ymm copies (no dependent QMD here).
m2_qmd_to_v5:
    push rbx
    push r12
    mov rbx,rdi
    mov r12,rsi
    lea r8,[qmd5_rows]
    mov r9d,M2_QMD5_ROWS
.row:
    movzx eax,word [r8]                         ; src bit
    movzx edx,word [r8+2]                       ; dst bit
    mov ecx,eax
    shr ecx,3
    mov rsi,[rbx+rcx]
    mov ecx,eax
    and ecx,7
    shr rsi,cl
    movzx ecx,byte [r8+4]                       ; width
    mov eax,1
    shl rax,cl
    dec rax
    and rsi,rax
    movzx ecx,byte [r8+5]                       ; shift
    shr rsi,cl
    mov ecx,edx
    and ecx,7
    shl rsi,cl
    shr edx,3
    or [r12+rdx],rsi
    add r8,6
    dec r9d
    jnz .row
    mov rax,5 << (M2_QMD5_MAJOR_BIT & 7)
    or [r12+(M2_QMD5_MAJOR_BIT >> 3)],rax
    mov rax,2 << (M2_QMD5_TYPE_BIT & 7)
    or [r12+(M2_QMD5_TYPE_BIT >> 3)],rax
    movzx eax,word [r12+(M2_QMD5_REGS_BIT >> 3)]
    mov ecx,eax
    and eax,0x1ff
    add eax,2                                   ; SM120 keeps two registers per thread
    cmp eax,255
    jbe .regs
    mov eax,255
.regs:
    and ecx,~0x1ff
    or ecx,eax
    mov [r12+(M2_QMD5_REGS_BIT >> 3)],cx
    pop r12
    pop rbx
    ret

; m2_verify(eax = arena offset): out[tid] == tid * 3 + 0x1000, 256 threads.
m2_verify:
    call m2_hp
    mov rsi,rax
    xor ecx,ecx
.lp:
    mov eax,[rsi+rcx*4]
    lea edx,[rcx+rcx*2+0x1000]
    cmp eax,edx
    jne .bad
    inc ecx
    cmp ecx,256
    jb .lp
    show k_m2_v0,[rsi],8
    show k_m2_v255,[rsi+255*4],8
    say k_m2_v_ok
    mov eax,1
    ret
.bad:
    push rdx
    push rax
    show k_m2_v_bad,ecx,4
    pop rax
    show k_m2_got32,eax,8
    pop rax
    show k_m2_want32,eax,8
    say k_nl
    xor eax,eax
    ret

; m2_copy_out: nvrm.asm gpu_dma_copy A_OUT -> A_OUT2, 1024 bytes, then the
; host semaphore at A_SEM+0x30.
m2_copy_out:
    mov eax,A_EPB+0x400
    call m2_hp
    mov rdi,rax
    mov dword [rdi+0],NVM_HDR(4, NVC7B5_OFFSET_IN_UPPER, 4)
    push rdi
    mov eax,A_OUT
    call m2_va
    pop rdi
    mov rdx,rax
    shr rdx,32
    mov [rdi+4],edx
    mov [rdi+8],eax
    push rdi
    mov eax,A_OUT2
    call m2_va
    pop rdi
    mov rdx,rax
    shr rdx,32
    mov [rdi+12],edx
    mov [rdi+16],eax
    mov dword [rdi+20],NVM_HDR(4, NVC7B5_LINE_LENGTH_IN, 1)
    mov dword [rdi+24],1024
    mov dword [rdi+28],NVM_HDR(4, NVC7B5_LAUNCH_DMA, 1)
    mov dword [rdi+32],NVC7B5_DMA_COPY_PITCH_NP
    mov ecx,9
    mov eax,A_SEM+0x30
    mov edx,1
    call m2_pb_sem
    push rbx
    mov ebx,ecx
    say k_m2_copy
    mov ecx,ebx
    pop rbx
    mov esi,1
    mov eax,A_EPB+0x400
    call m2_submit
    test eax,eax
    jz .out
    mov eax,A_SEM+0x30
    mov edx,1
    call m2_wait
.out:
    ret

; m2_drain: after a GPU-side miss, 1 s of status-queue events (RC, MMU
; fault, error log) for the record.
m2_drain:
    push r12
    say k_m2_drain
    mov dword [want_event],-1
    poll_until probe_chk,1000
    pop r12
    ret

; gsp_log_mark: the LOGRM and LOGINIT put pointers (host memory, no GPU
; access) as an RPC goes out (m_rpc), so gsp_stuck's 3 s snapshot prints
; those logs from that RPC on. S9f on HW: GSP-RM's timeout dump inside the
; golden CEC0 alloc filled the newest LOGRM pages within 3 s.
gsp_log_mark:
    push rbx
    push rdx                            ; m_rpc's queue_rpc arguments: edx bytes, ecx function
    mov ebx,1
.slot:
    lea rax,[dl_order]
    movzx eax,byte [rax+rbx]
    imul eax,eax,LIBOS_LOG_ENTRY
    lea rdx,[libos_logs]
    movzx eax,word [rdx+rax]
    shl rax,12
    add rax,[buf_host+8*D8]
    mov rax,[rax]
    lea rdx,[dl_mark]
    mov [rdx+rbx*8],rax
    inc ebx
    cmp ebx,3
    jb .slot
    pop rdx
    pop rbx
    ret

; gsp_stuck: the first RPC of M1/M2 with no reply in 10 s (m_rpc), once per
; boot. S9c: GSP-RM consumed the step 07 alloc and went silent (HW RESULT
; 01:35:00Z). Reads only, nothing is written: the GSP RISC-V retired PC four
; times 250 ms apart (a fixed PC = a hang at one instruction, changing = a
; loop), PRIV_ERR and HUB_ERR state, as OG610's own core dump reads them on
; GB202 (kernel_falcon_gb202.c:36-50; dev_riscv_pri.h:27-36 at the GSP RISC-V
; base 0x111000 of NV_GSP_RISCV_CPUCTL); the queue pointers; the LIBOS put
; pointers twice, 2 s apart (a log still growing = GSP-RM alive); then the
; tails of LOGKRNL (task crash and breakpoint records), LOGRM and LOGINIT,
; at most st_pages pages each, newest kept (13-bmb-gsp-log-decode).
; S9f: edi = 0 for the snapshot m_rpc takes 3 s into a silent RPC, 1 at the
; 10 s timeout; each runs once per boot. S9m: edi = 2 when GSP posts a fatal
; event (OS_ERROR_LOG) while M2 waits on a reply (S9l on HW: FECS UCODE Fatal
; Error at the golden CAB5): the snapshot's content and page budget, its own
; header, also once per boot. S9e on HW: GSP's own GR timeout dump
; fills LOGRM in the last ~70 us before it gives up, so only the 3 s snapshot
; still holds the records from around the stalled RPC. Both add the MMU's
; latched fault registers and fault buffer 0/1 pointers (CPU-RM reads the same:
; kern_gmmu_tu102.c:295, 637-648; offsets gb100/dev_vm.h:148-184, 201-258 at
; VREG base 0xB80000).
gsp_stuck:
    mov ecx,edi
    mov eax,1
    shl eax,cl                          ; once-per-boot bit: 1, 2, 4 for edi 0, 1, 2
    test [m2_stuck],al
    jnz .out
    or [m2_stuck],al
    push rbx
    push r12
    mov r12d,edi
    lea rdi,[k_st_slow]
    test r12d,r12d
    jz .head
    lea rdi,[k_st_err]
    cmp r12d,2
    je .head
    lea rdi,[k_st_head]
.head:
    call puts
    say k_st_pc
    mov ebx,4
.pc:
    mov edi,NV_GSP_RISCV_RPC
    call gpu_rd32
    show k_space,eax,8
    dec ebx
    jz .err
    mov edi,250
    call stall_ms
    add dword [pb_turns],250            ; counted toward the coded reset time
    jmp .pc
.err:
    say k_nl
    mov edi,NV_GSP_RISCV_PRIV_ERR_STAT
    call gpu_rd32
    show k_st_perr,eax,8
    mov edi,NV_GSP_RISCV_PRIV_ERR_INFO
    call gpu_rd32
    show k_st_info,eax,8
    mov edi,NV_GSP_RISCV_PRIV_ERR_ADDR_HI
    call gpu_rd32
    show k_st_addr,eax,8
    mov edi,NV_GSP_RISCV_PRIV_ERR_ADDR
    call gpu_rd32
    show k_space,eax,8
    mov edi,NV_GSP_RISCV_HUB_ERR_STAT
    call gpu_rd32
    show k_st_hub,eax,8
    say k_nl
    say k_st_mmu
    xor ebx,ebx
.mmu:
    lea rax,[st_mmu_regs]
    mov edi,[rax+rbx*4]
    call gpu_rd32
    show k_space,eax,8
    inc ebx
    cmp ebx,ST_MMU_REGS
    jb .mmu
    say k_nl
    ; S9g on HW: GSP-RM's first timeout dump (RM fn 0x14B3AC4) reads one falcon at
    ; st_fl_offs. The same offsets at three bases, to match its values (0x89, 0x6000).
    say k_st_fl
    st_falcon k_st_fecs,0x409000
    st_falcon k_st_gpccs,0x41a000
    st_falcon k_st_sec2,0x840000
    lea rdi,[k_gr_err]
    call gr_regs
    call dump_queues
    call dump_logs
    mov edi,2000
    call stall_ms
    add dword [pb_turns],2000
    call dump_logs
    ; Count pass with a page budget per log (dl_order: KRNL, RM, INIT), then
    ; dump_full_logs' print pass pages them out.
    mov byte [dl_print],0
    mov dword [dl_total],0
    xor ebx,ebx
    xor eax,eax
    cmp r12d,1
    setne al
    mov [dl_mark_on],al                 ; the 3 s snapshot (and S9m's event dump) print RM and INIT from the mark
.count:
    lea rax,[st_pages]
    mov ecx,ebx                         ; budget: KRNL RM INIT at 3 s, then at 10 s
    cmp r12d,1
    jne .budget
    add ecx,3
.budget:
    movzx eax,byte [rax+rcx]
    mov [dl_left],eax
    lea rax,[dl_order]
    movzx eax,byte [rax+rbx]
    imul eax,eax,LIBOS_LOG_ENTRY
    lea rdi,[libos_logs]
    add rdi,rax
    mov esi,ebx
    call dump_log
    cmp byte [dl_mark_on],0
    je .next
    test ebx,ebx
    jz .next                            ; KRNL: newest kept
    mov eax,[dl_mark_line]
    cmp eax,-1
    je .next
    sub eax,DUMP_LPP                    ; one page before it: the send's timestamp
    jae .cut
    xor eax,eax
.cut:
    lea rdx,[dl_skip]
    mov [rdx+rbx*4],eax                 ; cut the lines before that
.next:
    inc ebx
    cmp ebx,3
    jb .count
    mov byte [dl_mark_on],0
    mov byte [dl_print],1
    call dump_full_logs
    say k_st_end
    pop r12
    pop rbx
.out:
    ret

; gr_regs(rdi = header): S9t, reads only. The GR interrupt state GSP-RM's
; own handlers read, so the FECS UCODE Fatal Error (Xid 13) shows its cause
; next to GSP-RM's records. S9r on HW (ledger round-5 decode): no MMU fault
; at the Xid; LOGRM then repeats the GR exception handler (rmtask.elf fn
; 0x147F564, 'Graphics Exception: ESR ..') every ~0.8 ms with 0x1000000,
; 0x7FF and, per GPC 0..10, 0x4000 and 4. OG610 publishes no GR register
; manual, so the offsets are GSP-RM's own read sites and nouveau's names:
;   0x400100 PGRAPH_INTR, 0x400108 trap/exception, 0x400118 GPC exception
;   mask (nouveau gf100_gr_intr / gf100_gr_trap_intr);
;   0x409C18 FECS HOST_INT_STATUS (rmtask 0x14C0CDC: bit 0 'UCODE Error',
;   bit 3 'UCODE Fatal Error', fn 0x14C0CB4), 0x4096E4 (rmtask 0x14C0D94,
;   read when bit 2 is set), 0x409800-0x40983C FECS CTXSW_MAILBOX 0..15
;   (nouveau gf100_gr_ctxctl_isr reads the error code there);
;   per GPC g: GPC_UNIT(g, 0x2C90) GPC exception (rmtask 0x147F564 a1 =
;   0x2C90; nouveau gf100_gr_trap_gpc) and GPC_UNIT(g, 0x2C98) (rmtask
;   0x149DC2C, GSP-RM's GPCCS handler), GPC_UNIT = 0x500000 + g * 0x8000
;   (nouveau gf100.h). A register the CPU may not read returns BADFxxxx.
; S9u (ledger round-6 decode): names from nvgpu hw_gr_ga10b.h: 409C18 bit 16
; fault_during_ctxsw (:539), 2C90 bit 14 gpccs (:938), 2C98 GPCCS_HWW_ESR
; (:406). S9t read BADF1002 at every odd 0x8000 slot, so a fifth line reads
; 2C90 / 2C98 for GPC 6..10 at a 0x10000 stride (0x500000 + g * 0x10000;
; GPC 0..5 at that stride are the even slots above). Reads only.
gr_regs:
    push rbx
    call puts
    say k_gr_top
    xor ebx,ebx
.top:
    lea rax,[st_gr_regs]
    mov edi,[rax+rbx*4]
    call gpu_rd32
    show k_space,eax,8
    inc ebx
    cmp ebx,ST_GR_REGS
    jb .top
    say k_nl
    say k_gr_mbox
    xor ebx,ebx
.mbox:
    lea edi,[0x409800+rbx*4]
    call gpu_rd32
    show k_space,eax,8
    inc ebx
    cmp ebx,16
    jb .mbox
    say k_nl
    say k_gr_gpc0
    xor ebx,ebx
.gpc0:
    mov edi,ebx
    shl edi,15
    add edi,0x502c90
    call gpu_rd32
    show k_space,eax,8
    inc ebx
    cmp ebx,M2_GPCS
    jb .gpc0
    say k_nl
    say k_gr_gpc8
    xor ebx,ebx
.gpc8:
    mov edi,ebx
    shl edi,15
    add edi,0x502c98
    call gpu_rd32
    show k_space,eax,8
    inc ebx
    cmp ebx,M2_GPCS
    jb .gpc8
    say k_nl
    say k_gr_g16
    mov ebx,6
.g16:
    mov edi,ebx
    shl edi,16
    add edi,0x502c90
    call gpu_rd32
    show k_space,eax,8
    mov edi,ebx
    shl edi,16
    add edi,0x502c98
    call gpu_rd32
    show k_space,eax,8
    inc ebx
    cmp ebx,M2_GPCS
    jb .g16
    say k_nl
    pop rbx
    ret

; m2_summary: two lines for the final screen.
m2_summary:
    movzx eax,byte [m2_gshape]
    show k_m2_sum_gold,eax,1
    say k_nl
    cmp byte [m2_ok],0
    je .fail
    say k_m2_sum_ok
    ret
.fail:
    movzx eax,byte [m2_fail_step]
    show k_m2_sum_fail,eax,2
    show k_m_status,[m_nv_status],8
    say k_nl
    ret

; bar1_phys(edi = 1 after INIT_DONE, 0 at x1): W13 puts BAR1 back in physical
; mode with a VID_MEM target. GSP-RM binds BAR1 virtual during state load and
; nothing maps the GOP framebuffer in it, so the console goes dark until GSP
; unload (15-bmb-s6r3-host-hang); in S9b it stayed dark after unload too.
; Same write as OG610 kbusTeardownMailbox_GH100 (kern_bus_gh100.c:81-105,
; bound for GB202 at g_kern_bus_nvoc.c:1866-1871: MODE PHYSICAL, TARGET
; VID_MEM, LOW half only) and as tinygrad on GB202 right after GSP_INIT_DONE
; (ip.py:544-545, value 0). 0 is the register's reset value (gh100/dev_vm.h:
; 76-84: MODE_PHYSICAL, TARGET_VID_MEM, PTR_0 are the I values); the PTR is
; unused in physical mode. After INIT_DONE, a read-back with MODE and TARGET 0
; turns the console on next to the RAM log (lg_live, puts); else it stays dark.
bar1_phys:
    push rbx
    mov ebx,edi
    mov edi,M2_BAR1_BLOCK
    call gpu_rd32
    mov [bar1_was],eax
    mov edi,M2_BAR1_BLOCK
    xor esi,esi
    call gpu_wr32
    mov edi,M2_BAR1_BLOCK
    call gpu_rd32
    mov [bar1_now],eax
    test eax,M2_BAR1_NOTPHYS
    jnz .dark
    test ebx,ebx
    jz .say
    mov byte [lg_live],1
.say:
    show k_b1blk,[bar1_was],8
    show k_b1blk_to,[bar1_now],8
    lea rdi,[rel k_b1blk_exit]
    test ebx,ebx
    jz .out
    lea rdi,[rel k_b1blk_live]
    jmp .out
.dark:
    show k_b1blk,[bar1_was],8
    show k_b1blk_to,[bar1_now],8
    lea rdi,[rel k_b1blk_dark]
.out:
    call puts
    pop rbx
    ret

%macro BMB_M2_DATA 0
k_m2: db 'M2 channels and the SM120 hello kernel',10,0
k_m2_ok: db 'M2 ok: compute and copy channels, semaphores seen, hello kernel 256/256, copy 256/256.',10,0
k_m2_fail: db 'M2 FAIL at step ',0
k_m2_sum_ok: db 'M2 PASS (channels, semaphores, SM120 hello 256/256, copy 256/256).',10,0
k_m2_sum_fail: db 'M2 FAIL step ',0
k_m2_sum_gold: db 'M2 golden channel shape kept (0: none) ',0
k_b1blk: db 'BAR1 block ',0
k_b1blk_to: db ' -> ',0
k_b1blk_live: db ' physical: console live from here; the RAM log replays after unload.',10,0
k_b1blk_dark: db ' NOT physical: console stays dark.',10,0
k_b1blk_exit: db ' physical at exit.',10,0
k_m2_buf: db 'ctx buf ',0
k_m2_off: db ' at ',0
k_m2_sz: db ' size ',0
k_m2_arena: db 'arena bytes ',0
k_m2_big: db 'M2: context buffers past the 256 MB arena cap.',10,0
k_m2_alloc_fail: db 'M2: arena AllocateBuffer failed ',0
k_m2_map_fail: db 'M2: arena Map failed ',0
k_m2_short: db 'M2: arena mapped short or above 2^52.',10,0
k_m2_host: db 'arena host ',0
k_m2_dev: db ' device ',0
k_m2_walk_ok: db 'page walk ok: every fixed page and buffer edge maps as built.',10,0
k_m2_walk_bad: db 'M2: page walk mismatch.',10,0
k_st_head: db 'GSP stuck: reads only from here (RISC-V state, queues, LIBOS logs).',10,0
k_st_err: db 'GSP error event during M2: reads only from here (RISC-V state, MMU fault, queues, LIBOS logs).',10,0
k_st_slow: db 'GSP slow (no reply in 3 s): reads only from here (RISC-V state, MMU fault, queues, LIBOS logs).',10,0
k_st_fl: db 'Falcon regs at offsets 100 700 604 380 384 390 144:',10,0
k_st_fecs: db 'FECS  409000:',0
k_st_gpccs: db 'GPCCS 41A000:',0
k_st_sec2: db 'SEC2  840000:',0
k_st_mmu: db 'MMU fault addr lo hi inst lo hi info status; buf0 lo hi get put size; buf1 lo hi get put size:',10,0
k_st_pc: db 'RISC-V PC x4 (250 ms):',0
k_st_perr: db 'RISC-V PRIV_ERR stat ',0
k_st_info: db ' info ',0
k_st_addr: db ' addr ',0
k_st_hub: db ' HUB_ERR stat ',0
k_st_end: db 'GSP stuck: end of state dump.',10,0
st_pages: db 2,10,5, 2,1,2               ; page budget LOGKRNL, LOGRM, LOGINIT: at 3 s, at 10 s
st_fl_offs: dd 0x100, 0x700, 0x604, 0x380, 0x384, 0x390, 0x144
st_gr_regs: dd 0x400100, 0x400108, 0x400118, 0x409c18, 0x4096e4 ; gr_regs, reads only
k_gr_gold: db 'GR state after the golden object (reads only):',10,0
k_gr_late: db 'GR state 200 ms later:',10,0
k_gr_err: db 'GR state in this dump (reads only):',10,0
k_gr_top: db 'GR 400100 400108 400118 FECS 409C18 4096E4:',0
k_gr_mbox: db 'FECS mailbox 409800..83C:',0
k_gr_gpc0: db 'GPC0..10 exception 2C90:',0
k_gr_gpc8: db 'GPC0..10 2C98:',0
k_gr_g16: db 'GPC6..10 at stride 10000, 2C90 2C98 pairs:',0
k_gr_m2s: db 'GR state at M2 start, before any M2 RPC (reads only):',10,0
k_gr_chan: db 'GR state after the golden channel, before the promote:',10,0
k_gr_prom: db 'GR state after the promote, before CE97:',10,0
st_mmu_regs: dd 0xb83080, 0xb83084, 0xb83088, 0xb8308c, 0xb83090, 0xb83094 ; MMU_FAULT_ADDR_LO..STATUS
             dd 0xb83000, 0xb83004, 0xb83008, 0xb8300c, 0xb83010 ; MMU_FAULT_BUFFER_LO/HI/GET/PUT/SIZE(0)
             dd 0xb83020, 0xb83024, 0xb83028, 0xb8302c, 0xb83030 ; (1)
k_m2_ctx_sys: db 'GSP refused the FB context buffers; promote again with them in sysmem.',10,0
k_m2_walk_at: db 'walk offset ',0
k_m2_got: db ' gives ',0
k_m2_setpd: db 'set page directory (RPC 0036)',10,0
k_m2_fb: db 'FB slab (CPU writes only its page tables) ',0
k_m2_vram: db 'page tables in FB ',0
k_m2_vbytes: db ' bytes ',0
k_m2_vok: db ', written through BAR1 and read back.',10,0
k_m2_vfill: db 'FB table qword ',0
k_m2_vgsp: db ' filled by GSP ',0
k_m2_vbad: db 'M2: FB page table differs at ',0
k_m2_vfb: db ' FB ',0
k_m2_vhost: db ' host ',0
k_m2_vio: db 'M2: BAR1 page refused or failed at FB ',0
k_sfb_size: db 'shadow fault buffer bytes ',0
k_sfb_meta: db ' metadata ',0
k_sfb_on: db 'shadow fault buffer registered (non-replayable): 1005 packets will show.',10,0
k_sfb_skip: db 'shadow fault buffer not registered (size).',10,0
k_sfb_get: db '  shadow fault queue get ',0
k_sfb_put: db ' put ',0
k_sfb_pkt: db '  MMU fault packet:',0
k_m2_fb_bad: db 'M2: no unprotected FB region holds a 128 MB slab at 256 MB or above.',10,0
k_m2_gtry: db 'golden channel shape ',0
k_m2_gok: db 'golden channel accepted, shape ',0
k_m2_utry: db 'user channel shape ',0
k_m2_tok: db 'token compute ',0
k_m2_tok_e: db ' copy ',0
k_m2_cinit: db 'compute SET_OBJECT + semaphore',10,0
k_m2_einit: db 'copy SET_OBJECT + semaphore',10,0
k_m2_launch: db 'launch hello kernel (QMD v05, 256 threads)',10,0
k_m2_copy: db 'copy engine out -> out2 + semaphore',10,0
k_m2_sem_at: db 'semaphore at ',0
k_m2_holds: db ' holds ',0
k_m2_want: db ' want ',0
k_m2_v0: db 'out[0] ',0
k_m2_v255: db ' out[255] ',0
k_m2_v_ok: db ' 256/256 ok',10,0
k_m2_v_bad: db 'mismatch tid ',0
k_m2_got32: db ' got ',0
k_m2_want32: db ' want ',0
k_m2_drain: db 'status queue for 1 s:',10,0
k_m2_freed: db 'arena freed.',10,0
k_m2_kept: db 'arena kept (client not freed).',10,0
m2_levels: db 56,47,38,29,21,12
; m2_size_rows: (ctx id, extra) per m2_buf row; extra 1 = main (+0x40000),
; 2 = 2 MB aligned (ip.py:526-531; 11 reuses the priv access map size).
m2_size_rows:
    db CTX_GR,1, CTX_PATCH,0, CTX_BUNDLE,0, CTX_PAGEPOOL,0, CTX_ATTRIB,2, CTX_RTV,0
    db CTX_GFXP_POOL,0, CTX_GFXP_CTRL,0
    db CTX_FECS,0, CTX_PAM,0, CTX_PAM,0, CTX_GR,1, CTX_PATCH,0, CTX_PATCH,0
; Promote rows: (buffer id, m2_buf row, 1 phys | 2 virt), ip.py:529-533, plus
; S9o's GFXP pool (VA only: no kernel-RM init) and control block (init + VA),
; as kgrctxPrepareInitializeCtxBuffer / PreparePromoteCtxBuffer set them.
m2_gold_rows:
    db 0,B_G0,3, 2,B_G2,3, 3,B_G3,2, 4,B_G4,2, 5,B_G5,2, 6,B_G6,2, 7,B_G7,2, 8,B_G8,3
    db 9,B_G9,3, 10,B_G10,1, 11,B_G11,3
m2_user_rows:
    db 0,B_U0,3, 1,B_U1,3, 2,B_U2,3
    db 3,B_G3,2, 4,B_G4,2, 5,B_G5,2, 6,B_G6,2, 7,B_G7,2, 8,B_G8,2, 9,B_G9,2, 11,B_G11,2
align 4, db 0
m2_check_offs:
    dd A_PD4, A_PT, A_GRING, A_GINST, A_GMTHD, A_GMTHD+M2_MTHD-1, A_CRING, A_CUSERD, A_CINST
    dd A_CMTHD+M2_MTHD-1, A_ERING, A_EUSERD, A_EINST, A_EMTHD+M2_MTHD-1, A_CPB, A_EPB, A_SEM, A_QMD
    dd A_QMD+M2_QMD5, A_CODE, A_OUT, A_OUT2+0xfff, -1
%include "../kernels/sm86/dense/qmd_v5_table.inc"
%if QMD5_ROWS != M2_QMD5_ROWS || QMD5_MAJOR_BIT != M2_QMD5_MAJOR_BIT || QMD5_TYPE_BIT != M2_QMD5_TYPE_BIT || QMD5_REGS_BIT != M2_QMD5_REGS_BIT
%error "qmd_v5_table.inc changed: update the M2_QMD5_* restatement in bmb_m2.inc"
%endif
%include "../kernels/sm86/dense/hello_kernel.inc"
%endmacro

%macro BMB_M2_BSS 0
alignb 16
m2_buf: resq 2*B_COUNT
m2_size: resq 1
m2_pages: resq 1
m2_raw_host: resq 1
m2_raw_dev: resq 1
m2_map: resq 1
m2_map_bytes: resq 1
m2_host: resq 1
m2_dev: resq 1
m2_fb: resq 1
m2_tbase: resq 1
m2_tbytes: resq 1
m2_sfb_cap: resd 1
m2_sfb_off: resd 1
m2_sfb_on: resb 1
m2_gshape: resb 1
m2_ctx_fb: resb 1
m2_stuck: resb 1
dl_mark_on: resb 1
alignb 8
dl_mark: resq 3
dl_mark_line: resd 1
dl_show_left: resd 1
alignb 8
m2_wptr: resq 1
m2_wval: resq 1
m2_put: resd 2
m2_tok_c: resd 1
m2_tok_e: resd 1
m2_step: resb 1
m_rpc_anylen: resb 1
m2_fail_step: resb 1
m2_ok: resb 1
m2_up: resb 1
lg_live: resb 1
alignb 4
bar1_was: resd 1
bar1_now: resd 1
alignb 16
fb_vbuf: resb 4096
%endmacro
