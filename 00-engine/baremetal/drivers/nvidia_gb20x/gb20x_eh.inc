; gb20x_eh.inc: the engine HAL on bare-metal GB20x ([bm-engine]).
;
; Gives an inference engine the GPU surface kernels/sm86/dense/nvrm.asm gives
; it under Linux (gpu_alloc, gpu_submit_compute/copy, gpu_wait_u64,
; gpu_dma_copy), on top of [bm-gsp]'s M2 (bmb_m2.inc): its external VAS and
; MMU v3 tables, its compute and copy channels in the GR TSG, and m2_submit,
; the only writer of the W12 doorbell. Design and citations: q-bm/engine-hal.md.
;
; Memory, all mapped once by eh_init before the first HAL submit:
;   pool  PciIo AllocateBuffer + Map (like the M2 arena), EH_POOL bytes, every
;         4 KB page mapped at GPU VA == device address == host address (the
;         CPU pointer the engine holds is the GPU VA, as nvrm.asm's UVM
;         mapping gives it). Its first EH_TBL bytes hold our page tables.
;   VRAM  the largest unprotected static-info FB region from max(base, 64 MB)
;         (ga10x_m2.inc:818-866; tinygrad nvdev.py:141 does the same on
;         GB20x), 2 MB PTEs in PD0's low qword (gh100/dev_mmu.h:130-150,
;         uvm_hopper_mmu.c:54-83) at GPU VA EH_VRAM_VA + FB offset.
; New mappings exist before the GPU sees our VAs, but the GPU ran M2's work
; on these tables before, so each channel's first HAL pushbuffer starts with
; a host MEM_OP TLB invalidate (clc96f.h:36-70, uvm_hopper_host.c:168-222):
; no BAR0 write, so the allow-list stays S9's.
;
; Submits: the engine's pushbuffer is copied into an arena slot after an
; optional MEM_OP, and a host semaphore release (no WFI) of the submit count
; follows it; slot n % 32 is reused only after that release of submit n - 32
; has landed, which also keeps the 32-entry GPFIFO from overflowing. Then
; m2_submit(channel, slot) writes the GPFIFO entry, GP_PUT and the doorbell.
;
; Waits spin on the TSC with a bound (EH_WAIT_MS), re-arming the watchdog
; once a second. A wait that runs out calls eh_abort, which unwinds to
; eh_guard with eh_fault set, so the image still frees the client and
; unloads GSP (the S8/S9 exit).
;
; Needs from the image: m2_submit, m2_host, m2_dev, m2_tbase, m2_tbytes,
; fb_page, fb_vbuf, the A_* arena offsets, M2_TWIN, pci_io, efi_call,
; boot_call, EH_WATCHDOG(edi = code) (default bmb.asm's watchdog),
; m_static + static_region.

%define EH_POOL 0x8000000               ; 128 MB coherent sysmem pool
%define EH_TBL 0x200000                 ; sysmem pool page tables at the pool's start
%define EH_SYS_CPU_MAX 0x1000000        ; CPU-mapped "VRAM" asks up to 16 MB come from the pool
%define EH_VRAM_VA 0x2000000000         ; nvrm_consts.inc:308 GPU_HIGH_VA_BASE
%define EH_FB_MIN 0x4000000             ; skip the GOP framebuffer at FB 0 (ga10x_m2.inc:856)
%define EH_GSP_VA 0x100000000           ; [bm-gsp] M2_VBASE: GSP's 4 GB server-RM range (PD1[8])
%ifdef M2_VBASE
%if EH_GSP_VA != M2_VBASE
%error "EH_GSP_VA must match M2_VBASE"
%endif
%endif
%define EH_PTE_SYS 0x60d                ; = M2_PTE: KIND 6, PCF RW_ATOMIC_UNCACHED_ACE, SYS_COH, VALID
%define EH_PTE_VID 0x601                ; KIND 6 (gb202/dev_mmu.h:28), PCF RW_ATOMIC_CACHED_ACE 0, VIDEO 0, VALID
%define EH_PDE 0x14                     ; sysmem PDE: PCF VALID_CACHED_ATS_NOT_ALLOWED | SYS_COH
%define EH_PDE_VID 0x12                 ; = M2_PDE_VID: PCF VALID_CACHED_ATS_NOT_ALLOWED | VIDEO
%ifdef M2_PDE_VID
%if EH_PDE_VID != M2_PDE_VID
%error "EH_PDE_VID must match M2_PDE_VID"
%endif
%endif
%define EH_A_PB 0x120000                ; arena: 2 x 32 slots of 4 KB (free space between A_OUT2 and A_CTX)
%define EH_A_DONE 0x160000              ; arena: per-channel completed-submit counters (+0 compute, +0x10 copy)
%define EH_SLOT 0x1000
%define EH_SLOTS 32
%define EH_SLOT_DW ((EH_SLOT / 4) - 6 - 5)
%ifndef EH_WATCHDOG
%define EH_WATCHDOG watchdog          ; (edi = code), as bmb.asm's
%endif
%ifndef EH_WAIT_MS
%define EH_WAIT_MS 20000
%endif
%define EH_CPB_DW (0xf00 / 4)           ; eh_cpb: pushbuffer dwords before its semaphore at +0xf00
%define EH_CE_LINE 0x40000000           ; one LAUNCH_DMA moves at most 1 GB here (LINE_LENGTH_IN is 32 bit)

; MEM_OP (clc96f.h:36-70), as uvm_hal_blackwell_host_tlb_invalidate_all with a
; sys membar: A = SYSMEMBAR_EN | INVAL_SCOPE NON_LINK_TLBS, B = 0,
; C = PDB_ONE | GPC_ENABLE | REPLAY_NONE | ACK_TYPE_GLOBALLY | LEVEL_ALL |
; PDB_APERTURE VID_MEM (0 << 10) | PDB_ADDR_LO, D = MMU_TLB_INVALIDATE | PDB_ADDR_HI.
%define EH_MEMOP_A ((1 << 11) | (2 << 6))
%define EH_MEMOP_C (1 << 5)
%define EH_MEMOP_D (9 << 27)
%define EH_MEMOP_M 0x28                 ; NVC96F_MEM_OP_A
%define EH_SEM_REL64_NOWFI 0x01000001   ; RELEASE | PAYLOAD_64BIT (nvrm_consts.inc:316 without WFI_EN)

%define EH_CL_COMPUTE 0xcec0            ; clcec0.h:27 BLACKWELL_COMPUTE_B (= M2_CL_COMPUTE)
%define EH_CL_DMA 0xcab5                ; clcab5.h:27 BLACKWELL_DMA_COPY_B (= M2_CL_DMA)
%define EH_LMEM 0x2000000               ; 32 MB shader local memory (85 TPCs x 256 KB = 21.25 MB + headroom)

; Fault codes (eh_fault).
%define EH_F_WAIT 1                     ; a GPU wait ran out
%define EH_F_PB 2                       ; pushbuffer longer than a slot
%define EH_F_SLOT 3                     ; slot reuse wait ran out

; eh_init: pool, VRAM carve, every mapping, TSC rate. eax = 1 ok, else 0
; with eh_why set (1 pool alloc, 2 pool map, 3 pool address, 4 no FB region,
; 5 table space).
eh_init:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov byte [eh_why],0
    call eh_tsc_rate
    call eh_pool_alloc
    test eax,eax
    jz .out
    call eh_carve
    test eax,eax
    jz .out
    ; save M2's table window cursor so failure leaves it untouched
    mov rax,[m2_tbytes]
    mov [eh_tbytes_save],rax
    mov [eh_vram_pt_off],rax
    test eax,0xfff
    jnz .tbl_fail
    cmp rax,M2_TWIN
    ja .tbl_fail
    ; read live VRAM A_PD1 first so PD1[8] (GSP), PD1[129] (arena) and any
    ; GSP-populated entries stay intact
    mov rdi,[m2_tbase]
    add rdi,A_PD1
    xor esi,esi
    xor edx,edx
    call eh_fb_page
    test eax,eax
    jz .tbl_fail
    lea rsi,[fb_vbuf]
    lea rdi,[eh_pd1_buf]
    mov ecx,512
    rep movsq
    ; verify every target PD1 slot (pool < 4 GB and VRAM < 256 GB) is empty
    mov r12,[eh_pool_dev]
    lea r13,[r12+EH_POOL-1]
    shr r12,29
    shr r13,29
    lea rdx,[eh_pd1_buf]
.chk_sys_pd1:
    cmp qword [rdx+r12*8],0
    jne .tbl_fail
    inc r12
    cmp r12,r13
    jbe .chk_sys_pd1
    mov rax,EH_VRAM_VA
    mov r12,[eh_vram_base]
    add r12,rax
    mov r13,[eh_vram_limit]
    add r13,rax
    mov rcx,0x4000000000                ; PD2[0] ceiling (256 GB)
    cmp r13,rcx
    ja .tbl_fail
    dec r13
    shr r12,29
    shr r13,29
.chk_vid_pd1:
    cmp qword [rdx+r12*8],0
    jne .tbl_fail
    inc r12
    cmp r12,r13
    jbe .chk_vid_pd1
    ; sysmem pool tables: bump from the pool's start; each new table is zeroed
    mov rax,[eh_pool_dev]
    mov [eh_tbl_cur],rax
    add rax,EH_TBL
    mov [eh_tbl_end],rax
    mov [eh_pool_cur],rax               ; the pool's user area follows the tables
    ; pool: 4 KB identity pages in sysmem (EH_TBL), PD0 PDEs staged in eh_pd1_buf
    mov r12,[eh_pool_dev]
    mov r13,EH_POOL >> 12
.sys:
    mov rdi,r12
    call eh_map_4k
    test eax,eax
    jz .tbl_fail
    add r12,0x1000
    dec r13
    jnz .sys
    ; VRAM: 2 MB big-PTE pages per 512 MB PD0 in VRAM [m2_tbase + eh_vram_pt_off]
    ; published and read-back verified BEFORE A_PD1 is updated (leaves before parents)
    call eh_map_vram
    test eax,eax
    jz .tbl_fail
    ; publish updated A_PD1 to VRAM last (all sysmem and VRAM leaves visible first)
    sfence
    mov rdi,[m2_tbase]
    add rdi,A_PD1
    lea rsi,[eh_pd1_buf]
    mov edx,1
    call eh_fb_page
    test eax,eax
    jz .tbl_fail
.mapped:
    mov rax,[eh_vram_base]
    mov rdx,EH_VRAM_VA
    add rax,rdx
    mov [eh_vram_va_cur],rax
    mov byte [eh_inval],1
    mov byte [eh_inval+1],1
    mov rdi,[m2_host]
    mov qword [rdi+EH_A_DONE],0
    mov qword [rdi+EH_A_DONE+0x10],0
    mov qword [eh_seq],0
    mov qword [eh_seq+8],0
    mov qword [eh_sem_seq],0
    ; the HAL's own copy pushbuffer and semaphore (eh_dma_copy)
    mov edi,0x1000
    call eh_pool_take
    mov [eh_cpb],rax
    mov eax,1
    jmp .out
.tbl_fail:
    mov rax,[eh_tbytes_save]
    mov [m2_tbytes],rax
    mov byte [eh_why],5
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; eh_tsc_rate: TSC ticks per ms over a 10 ms firmware Stall.
eh_tsc_rate:
    rdtsc
    shl rdx,32
    or rax,rdx
    push rax
    mov edi,10000
    boot_call BS_STALL
    rdtsc
    shl rdx,32
    or rax,rdx
    pop rdx
    sub rax,rdx
    xor edx,edx
    mov ecx,10
    div rcx
    test rax,rax
    jnz .ok
    mov eax,1000000
.ok:
    mov [eh_tsc_ms],rax
    ret

; eh_pool_alloc: PciIo AllocateBuffer + Map as m2_arena, 2 MB aligned;
; device address must equal the host address (identity GPU VA) and end below
; GSP's VA window.
eh_pool_alloc:
    mov rax,EH_POOL + 0x200000
    shr rax,12
    mov [eh_pool_pages],rax
    mov rdi,[pci_io]
    mov esi,ALLOCATE_ANY_PAGES
    mov edx,EFI_BOOT_SERVICES_DATA
    mov rcx,rax
    lea r8,[eh_raw_host]
    mov r9d,ATTR_MEMORY_CACHED
    mov rax,[rdi+PCI_IO_ALLOCATE_BUFFER]
    call efi_call
    test rax,rax
    js .alloc_fail
    mov byte [eh_up],1
    mov rax,[eh_pool_pages]
    shl rax,12
    mov [eh_map_bytes],rax
    mov rdi,[pci_io]
    mov esi,OP_BUS_MASTER_COMMON_BUFFER
    mov rdx,[eh_raw_host]
    lea rcx,[eh_map_bytes]
    lea r8,[eh_raw_dev]
    lea r9,[eh_map]
    mov rax,[rdi+PCI_IO_MAP]
    call efi_call
    test rax,rax
    js .map_fail
    mov byte [eh_up],2
    mov rax,[eh_pool_pages]
    shl rax,12
    cmp [eh_map_bytes],rax
    jne .addr
    mov rax,[eh_raw_dev]
    cmp rax,[eh_raw_host]
    jne .addr                           ; identity GPU VA needs device == host
    neg rax
    and eax,0x1fffff
    add rax,[eh_raw_dev]
    mov [eh_pool_dev],rax
    lea rdx,[rax+EH_POOL]
    mov rcx,EH_GSP_VA
    cmp rdx,rcx
    ja .addr
    mov rdi,rax
    mov rcx,EH_POOL >> 3
    xor eax,eax
    rep stosq
    mov eax,1
    ret
.alloc_fail:
    mov byte [eh_why],1
    xor eax,eax
    ret
.map_fail:
    mov byte [eh_why],2
    xor eax,eax
    ret
.addr:
    mov byte [eh_why],3
    xor eax,eax
    ret

; eh_pool_free: after the client free (the GPU can no longer reach it).
eh_pool_free:
    cmp byte [eh_up],0
    je .out
    cmp byte [eh_up],2
    jne .free
    mov rdi,[pci_io]
    mov rsi,[eh_map]
    mov rax,[rdi+PCI_IO_UNMAP]
    call efi_call
.free:
    mov rdi,[pci_io]
    mov rsi,[eh_pool_pages]
    mov rdx,[eh_raw_host]
    mov rax,[rdi+PCI_IO_FREE_BUFFER]
    call efi_call
    mov byte [eh_up],0
.out:
    ret

; eh_carve: largest static-info FB region that is neither protected nor
; blacklisted, usable = size - reserved, from max(base, 64 MB), 2 MB aligned
; (ga10x_m2.inc:818-866). With M2's FB slab (M2_FB_BYTES, [bm-gsp] 8fe8b58)
; in that region, from the slab's end instead.
eh_carve:
    push rbx
    push r12
    push r13
    push r14
    xor r12d,r12d
    xor r13,r13
    xor r14,r14
.lp:
    cmp r12d,[m_static+STATIC_REGION_COUNT]
    jae .done
    lea rdi,[m_static]
    mov esi,STATIC_BYTES
    mov edx,r12d
    call static_region
    test rax,rax
    jz .next
    cmp byte [rax+30],0
    jne .next
    cmp byte [rax+31],0
    jne .next
    mov rdx,[rax+8]
    sub rdx,[rax]
    inc rdx
    sub rdx,[rax+16]
    cmp rdx,r14
    jbe .next
    mov r14,rdx
    mov r13,[rax]
.next:
    inc r12d
    jmp .lp
.done:
    test r14,r14
    jz .none
    lea rdx,[r13+r14]
    and rdx,-0x200000
    mov [eh_vram_limit],rdx
    mov rax,EH_FB_MIN
    cmp r13,rax
    cmova rax,r13
%ifdef M2_FB_BYTES
    ; M2's FB slab (bmb_m2.inc m2_fb_pick: the same region, from 256 MB)
    ; holds GSP's instance blocks; the engine's VRAM starts above it.
    mov rcx,[m2_fb]
    test rcx,rcx
    jz .base
    cmp rcx,rdx
    jae .base
    add rcx,M2_FB_BYTES
    cmp rcx,rax
    cmova rax,rcx
.base:
%endif
    add rax,0x1fffff
    and rax,-0x200000
    mov [eh_vram_base],rax
    cmp rax,rdx
    jae .none
    mov eax,1
    jmp .out
.none:
    mov byte [eh_why],4
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; eh_table: a zeroed 4 KB table from the pool's table area. rax = device
; address (== host address), 0 when full.
eh_table:
    mov rax,[eh_tbl_cur]
    lea rdx,[rax+0x1000]
    cmp rdx,[eh_tbl_end]
    ja .full
    mov [eh_tbl_cur],rdx
    push rdi
    push rcx
    push rax
    mov rdi,rax
    mov ecx,0x200
    xor eax,eax
    rep stosq
    pop rax
    pop rcx
    pop rdi
    ret
.full:
    xor eax,eax
    ret

; eh_fb_page(rdi = FB address, rsi = host page, edx = 1 write+verify / 0 read):
; Single engine-side caller of fb_page (BAR1 physical access, bounds-checked to
; [m2_tbase, m2_tbase + m2_tbytes) <= M2_TWIN). On write, verifies the 4 KB
; read-back in fb_vbuf equals rsi. eax = 1 ok, 0 refused/failed/mismatch.
eh_fb_page:
    push rbx
    push r12
    mov rbx,rsi
    mov r12d,edx
    call fb_page
    test eax,eax
    jz .out
    test r12d,r12d
    jz .ok
    mov rsi,rbx
    lea rdi,[fb_vbuf]
    mov ecx,512
    repe cmpsq
    je .ok
    xor eax,eax
    jmp .out
.ok:
    mov eax,1
.out:
    pop r12
    pop rbx
    ret

; eh_pd0(rdi = sysmem pool GPU VA < 4 GB): host address of the sysmem PD0
; table for its 512 MB, made from EH_TBL and linked in eh_pd1_buf (not yet
; published to VRAM A_PD1) on first use. Never dereferences a VRAM PDE.
; rax = 0 on no table space or non-sysmem PDE.
eh_pd0:
    mov rax,rdi
    shr rax,29
    and eax,0x1ff
    lea rdx,[eh_pd1_buf]
    lea rdx,[rdx+rax*8]
    mov rax,[rdx]
    test rax,rax
    jnz .have
    push rdx
    call eh_table
    pop rdx
    test rax,rax
    jz .out
    lea rcx,[rax+EH_PDE]
    mov [rdx],rcx
    ret
.have:
    mov ecx,eax
    and ecx,0x3f
    cmp ecx,EH_PDE
    jne .bad                            ; never dereference a VRAM PDE as host ptr
    mov rcx,0xffffffffff000
    and rax,rcx
    ret
.bad:
    xor eax,eax
.out:
    ret

; eh_map_4k(rdi = address): identity 4 KB page, sysmem coherent, through a
; sysmem PD0 small half and a 4 KB page table in EH_TBL. eax = 1 ok.
eh_map_4k:
    push rbx
    mov rbx,rdi
    call eh_pd0
    test rax,rax
    jz .fail
    mov rdx,rbx
    shr rdx,21
    and edx,0xff
    shl edx,4
    lea rdx,[rax+rdx+8]                 ; small half
    mov rax,[rdx]
    test rax,rax
    jnz .pt
    push rdx
    call eh_table
    pop rdx
    test rax,rax
    jz .fail
    lea rcx,[rax+EH_PDE]
    mov [rdx],rcx
    jmp .pte
.pt:
    mov rcx,0xffffffffff000
    and rax,rcx
.pte:
    mov rdx,rbx
    shr rdx,12
    and edx,0x1ff
    lea rcx,[rbx+EH_PTE_SYS]
    mov [rax+rdx*8],rcx
    mov eax,1
    pop rbx
    ret
.fail:
    xor eax,eax
    pop rbx
    ret

; eh_map_vram: map [eh_vram_base, eh_vram_limit) as 2 MB VIDEO PTEs
; (EH_PTE_VID) at EH_VRAM_VA + FB offset, grouped per 512 MB PD0. Each PD0 is
; staged in eh_tbl_stage, allocated in VRAM at [m2_tbase + eh_vram_pt_off]
; (growing m2_tbytes <= M2_TWIN), published and read-back verified via
; eh_fb_page, and linked in eh_pd1_buf with EH_PDE_VID (M2_PDE_VID) so leaves
; are in VRAM before A_PD1 is updated. eax = 1 ok.
eh_map_vram:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,[eh_vram_base]
.pd0:
    cmp r12,[eh_vram_limit]
    jae .ok
    mov rax,EH_VRAM_VA
    add rax,r12
    mov r13,rax
    shr r13,29                          ; PD1 index for this 512 MB slice
    lea r14,[r13+1]
    shl r14,29
    mov rax,EH_VRAM_VA
    sub r14,rax                         ; FB offset at end of this PD0
    cmp r14,[eh_vram_limit]
    cmova r14,[eh_vram_limit]
    lea rdi,[eh_tbl_stage]
    mov ecx,512
    xor eax,eax
    rep stosq
.pte:
    mov rax,EH_VRAM_VA
    add rax,r12
    shr rax,21
    and eax,0xff
    shl eax,4                           ; 16-byte dual PDE offset in PD0
    lea rdx,[eh_tbl_stage]
    lea rcx,[r12+EH_PTE_VID]            ; 2 MB big PTE in low qword (small half 0)
    mov [rdx+rax],rcx
    add r12,0x200000
    cmp r12,r14
    jb .pte
    mov rbx,[eh_vram_pt_off]
    lea rax,[rbx+0x1000]
    cmp rax,M2_TWIN
    ja .fail
    mov [eh_vram_pt_off],rax
    mov [m2_tbytes],rax                 ; expand fb_page's window within M2_TWIN
    mov r15,[m2_tbase]
    add r15,rbx                         ; VRAM FB address of this PD0 page
    mov rdi,r15
    lea rsi,[eh_tbl_stage]
    mov edx,1
    call eh_fb_page
    test eax,eax
    jz .fail
    lea rcx,[r15+EH_PDE_VID]
    lea rdx,[eh_pd1_buf]
    mov [rdx+r13*8],rcx
    jmp .pd0
.ok:
    mov eax,1
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; eh_pool_take(rdi = bytes): 4 KB aligned, zeroed pool bytes. rax = address
; (CPU pointer == GPU VA), 0 when the pool is out.
eh_pool_take:
    lea rcx,[rdi+0xfff]
    and rcx,-0x1000
    jnz .sz
    mov ecx,0x1000
.sz:
    mov rax,[eh_pool_cur]
    lea rdx,[rax+rcx]
    mov r8,[eh_pool_dev]
    add r8,EH_POOL
    cmp rdx,r8
    ja .oom
    mov [eh_pool_cur],rdx
    push rax
    mov rdi,rax
    shr rcx,3
    xor eax,eax
    rep stosq
    pop rax
    ret
.oom:
    xor eax,eax
    ret

; eh_alloc(rdi = bytes, rsi = nvrm flags) -> rax = GPU VA (0 on failure),
; rdx = 0. Flags as nvrm.asm: SYSMEM 1 -> pool; CPU 2 without SYSMEM (CPU
; mapped VRAM, which needs BAR1) -> pool when <= 16 MB, else 0 so the engine
; takes its pure-VRAM + copy-engine path; otherwise VRAM, page size and
; alignment as nvrm.asm gpu_alloc (2 MB from 8 MB up, else 4 KB).
; Keeps every register but rax and rdx.
eh_alloc:
    push rcx
    push rsi
    push rdi
    push r8
    test esi,1
    jnz .sys
    test esi,2
    jz .vid
    cmp rdi,EH_SYS_CPU_MAX
    ja .zero
.sys:
    call eh_pool_take
    jmp .out
.vid:
    mov ecx,0x1000
    cmp rdi,0x800000
    jb .pg
    mov ecx,0x200000
.pg:
    lea rdx,[rcx-1]
    lea r8,[rdi+rdx]
    not rdx
    and r8,rdx                          ; size rounded to the page
    mov rax,[eh_vram_va_cur]
    lea rcx,[rcx-1]
    add rax,rcx
    not rcx
    and rax,rcx                         ; VA aligned to the page
    lea rdx,[rax+r8]
    mov rcx,EH_VRAM_VA
    add rcx,[eh_vram_limit]
    cmp rdx,rcx
    ja .zero
    mov [eh_vram_va_cur],rdx
    jmp .out
.zero:
    xor eax,eax
.out:
    xor edx,edx
    pop r8
    pop rdi
    pop rsi
    pop rcx
    ret

; eh_submit_compute / eh_submit_copy(rdi = pushbuffer VA == CPU pointer,
; rsi = dwords). Keeps every register but rax.
eh_submit_compute:
    push rcx
    xor ecx,ecx
    jmp eh_submit
eh_submit_copy:
    push rcx
    mov ecx,1
eh_submit:
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    push rbx
    push r12
    push r13
    push r14
    mov ebx,ecx                         ; channel
    mov r12,rdi
    mov r13,rsi
    cmp r13,EH_SLOT_DW
    ja .too_long
    ; slot n % 32 is free once submit n - 32 has released its count
    lea r11,[eh_seq]
    mov r14,[r11+rbx*8]              ; n
    mov rax,r14
    sub rax,EH_SLOTS - 1
    jbe .free
    mov rdi,[m2_host]
    mov rcx,rbx
    shl ecx,4
    lea rdi,[rdi+rcx+EH_A_DONE]
    mov rsi,rax
    call eh_spin
    test eax,eax
    jz .slot_fail
.free:
    mov eax,r14d
    and eax,EH_SLOTS - 1
    shl eax,12
    mov ecx,ebx
    shl ecx,17                          ; 32 slots of 4 KB per channel
    add eax,ecx
    add eax,EH_A_PB
    mov [eh_slot_off],eax
    mov rdi,[m2_host]
    add rdi,rax                         ; slot host
    xor ecx,ecx
    lea r11,[eh_inval]
    cmp byte [r11+rbx],0
    je .copy
    lea r11,[eh_inval]
    mov byte [r11+rbx],0
    mov rax,[m2_tbase]                  ; VRAM PD4 (m2_fb + F_PT)
    shr rax,12                          ; PDB in 4 KB units
    mov dword [rdi+0],NVM_HDR(0, EH_MEMOP_M, 4)
    mov dword [rdi+4],EH_MEMOP_A
    mov dword [rdi+8],0
    mov edx,eax
    and edx,0xfffff
    shl edx,12
    or edx,EH_MEMOP_C
    mov [rdi+12],edx
    shr rax,20
    and eax,0x7ffffff
    or eax,EH_MEMOP_D
    mov [rdi+16],eax
    mov ecx,5
.copy:
    lea rdi,[rdi+rcx*4]
    mov rsi,r12
    push rcx
    mov rcx,r13
    rep movsd
    pop rcx
    add rcx,r13
    ; host semaphore release of n + 1 into this channel's done counter
    mov rdi,[m2_host]
    mov eax,[eh_slot_off]
    add rdi,rax
    mov eax,ebx
    shl eax,4
    add eax,EH_A_DONE
    call m2_va
    lea r8,[r14+1]
    mov dword [rdi+rcx*4],NVM_HDR(0, NVC56F_SEM_ADDR_LO, 5)
    mov [rdi+rcx*4+4],eax
    shr rax,32
    mov [rdi+rcx*4+8],eax
    mov [rdi+rcx*4+12],r8d
    shr r8,32
    mov [rdi+rcx*4+16],r8d
    mov dword [rdi+rcx*4+20],EH_SEM_REL64_NOWFI
    add ecx,6
    lea r11,[eh_seq]
    inc qword [r11+rbx*8]
    sfence
    mov esi,ebx
    mov eax,[eh_slot_off]
    call m2_submit
    jmp .out
.too_long:
    mov edi,EH_F_PB
    jmp eh_abort
.slot_fail:
    mov edi,EH_F_SLOT
    jmp eh_abort
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    ret

; eh_spin(rdi = qword pointer, rsi = target): until [rdi] >= rsi, at most
; EH_WAIT_MS. The watchdog is re-armed whenever a second has passed since the
; last re-arm (eh_wd_last), checked on every wait, so a long run of short
; waits (token after token) keeps it alive as well as one long wait does.
; eax = 1 reached, 0 timeout. Keeps every register but rax.
eh_spin:
    push rcx
    push rdx
    push r8
    push r9
    push r10
    push r11
    rdtsc
    shl rdx,32
    or rax,rdx
    mov r8,rax                          ; start
    call eh_wd_due
    lfence
    mov rax,[rdi]
    cmp rax,rsi
    jae .hit
.lp:
    pause
    mov rax,[rdi]
    cmp rax,rsi
    jae .hit
    rdtsc
    shl rdx,32
    or rax,rdx
    mov r10,rax
    call eh_wd_due
    mov rax,r10
    sub rax,r8
    mov rcx,[eh_tsc_ms]
    imul rcx,rcx,EH_WAIT_MS
    cmp rax,rcx
    jb .lp
    xor eax,eax
    jmp .out
.hit:
    lfence
    mov eax,1
.out:
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
    ret

; eh_wd_due(rax = TSC now): re-arm the watchdog if a second has passed since
; the last re-arm. Keeps rdi, rsi, r8, r10.
eh_wd_due:
    mov r9,rax
    sub rax,[eh_wd_last]
    mov rcx,[eh_tsc_ms]
    imul rcx,rcx,1000
    cmp rax,rcx
    jb .no
    mov [eh_wd_last],r9
    jmp eh_wd_kick
.no:
    ret

; eh_wait_u64(rdi = CPU pointer, rsi = target) as gpu_wait_u64; a timeout
; aborts the engine run. Keeps every register but rax.
eh_wait_u64:
    call eh_spin
    test eax,eax
    jz .fail
    ret
.fail:
    mov [eh_fault_ptr],rdi
    mov [eh_fault_want],rsi
    mov edi,EH_F_WAIT
    jmp eh_abort

; eh_dma_copy(rdi = dst VA, rsi = src VA, rdx = bytes): copy engine on the
; copy channel (subchannel 4), as nvrm.asm gpu_dma_copy, split into 1 GB
; lines; then a host semaphore release with WFI and a wait. eax = 1.
eh_dma_copy:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov rbx,[eh_cpb]                    ; pushbuffer +0, semaphore +0xf00
    xor ecx,ecx
.line:
    test r14,r14
    jz .sem
    mov r15,r14
    mov rax,EH_CE_LINE
    cmp r15,rax
    cmova r15,rax
    mov dword [rbx+rcx*4],NVM_HDR(4, NVC7B5_OFFSET_IN_UPPER, 4)
    mov rax,r13
    shr rax,32
    mov [rbx+rcx*4+4],eax
    mov [rbx+rcx*4+8],r13d
    mov rax,r12
    shr rax,32
    mov [rbx+rcx*4+12],eax
    mov [rbx+rcx*4+16],r12d
    mov dword [rbx+rcx*4+20],NVM_HDR(4, NVC7B5_LINE_LENGTH_IN, 1)
    mov [rbx+rcx*4+24],r15d
    mov dword [rbx+rcx*4+28],NVM_HDR(4, NVC7B5_LAUNCH_DMA, 1)
    mov dword [rbx+rcx*4+32],NVC7B5_DMA_COPY_PITCH_NP
    add ecx,9
    add r12,r15
    add r13,r15
    sub r14,r15
    cmp ecx,EH_CPB_DW - 9 - 6
    jb .line
    ; a copy too large for one pushbuffer: submit this part and go on
    call .send
    xor ecx,ecx
    jmp .line
.sem:
    call .send
    mov eax,1
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.send:
    inc qword [eh_sem_seq]
    mov r8,[eh_sem_seq]
    lea r9,[rbx+0xf00]
    mov dword [rbx+rcx*4],NVM_HDR(0, NVC56F_SEM_ADDR_LO, 5)
    mov [rbx+rcx*4+4],r9d
    mov rax,r9
    shr rax,32
    mov [rbx+rcx*4+8],eax
    mov [rbx+rcx*4+12],r8d
    mov rax,r8
    shr rax,32
    mov [rbx+rcx*4+16],eax
    mov dword [rbx+rcx*4+20],NVC56F_SEM_EXEC_REL64
    add ecx,6
    mov rdi,rbx
    mov esi,ecx
    call eh_submit_copy
    mov rdi,r9
    mov rsi,r8
    jmp eh_wait_u64

; eh_gpu_init: the channel state nvrm.asm gpu_init steps 13-15 leave for the
; engine, on M2's channels: 32 MB VRAM shader local memory (85 TPCs x 256 KB);
; compute (subchannel 1) SET_OBJECT, local and shared memory windows, local memory
; base and per-TPC size; copy (subchannel 4) SET_OBJECT; a semaphore after
; each. M2 already bound both objects to these subchannels; binding the same
; class again keeps the Linux sequence byte for byte. eax = 1 ok.
eh_gpu_init:
    push rbx
    push r12
    mov edi,EH_LMEM
    xor esi,esi
    call eh_alloc
    test rax,rax
    jz .fail
    mov [eh_lmem],rax
    mov rbx,[eh_cpb]
    mov dword [rbx+0],NVM_HDR(1, NVC7C0_SET_OBJECT, 1)
    mov dword [rbx+4],EH_CL_COMPUTE
    mov dword [rbx+8],NVM_HDR(1, NVC7C0_SET_SHADER_LOCAL_MEM_WIN_A, 2)
    mov dword [rbx+12],GPU_LOCAL_MEM_WINDOW >> 32
    mov dword [rbx+16],GPU_LOCAL_MEM_WINDOW & 0xffffffff
    mov dword [rbx+20],NVM_HDR(1, NVC7C0_SET_SHADER_SHARED_MEM_WIN_A, 2)
    mov dword [rbx+24],GPU_SHARED_MEM_WINDOW >> 32
    mov dword [rbx+28],GPU_SHARED_MEM_WINDOW & 0xffffffff
    mov dword [rbx+32],NVM_HDR(1, NVC7C0_SET_SHADER_LOCAL_MEM_A, 2)
    mov rax,[eh_lmem]
    shr rax,32
    mov [rbx+36],eax
    mov eax,[eh_lmem]
    mov [rbx+40],eax
    mov dword [rbx+44],NVM_HDR(1, NVC7C0_SET_SHADER_LOCAL_MEM_NT_A, 3)
    mov dword [rbx+48],0
    mov dword [rbx+52],0x40000
    mov dword [rbx+56],0xff
    mov ecx,15
    xor r12d,r12d                       ; compute
    call .send
    mov rbx,[eh_cpb]
    mov dword [rbx+0],NVM_HDR(4, NVC7C0_SET_OBJECT, 1)
    mov dword [rbx+4],EH_CL_DMA
    mov ecx,2
    mov r12d,1                          ; copy
    call .send
    mov eax,1
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret
; .send(rbx = pushbuffer, ecx = dwords, r12d = channel): + semaphore, submit, wait.
.send:
    inc qword [eh_sem_seq]
    mov r8,[eh_sem_seq]
    lea r9,[rbx+0xf00]
    mov dword [rbx+rcx*4],NVM_HDR(0, NVC56F_SEM_ADDR_LO, 5)
    mov [rbx+rcx*4+4],r9d
    mov rax,r9
    shr rax,32
    mov [rbx+rcx*4+8],eax
    mov [rbx+rcx*4+12],r8d
    mov rax,r8
    shr rax,32
    mov [rbx+rcx*4+16],eax
    mov dword [rbx+rcx*4+20],NVC56F_SEM_EXEC_REL64
    add ecx,6
    mov rdi,rbx
    mov esi,ecx
    test r12d,r12d
    jnz .copy
    call eh_submit_compute
    jmp .wait
.copy:
    call eh_submit_copy
.wait:
    mov rdi,r9
    mov rsi,r8
    jmp eh_wait_u64

; eh_guard(rdi = function, rsi = its argument): runs it; rax = its result,
; or -1 with eh_fault set when eh_abort unwound it.
eh_guard:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [eh_jmp_rsp],rsp
    mov dword [eh_fault],0
    mov rax,rdi
    mov rdi,rsi
    call rax
.back:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; eh_abort(edi = fault code): back to eh_guard's caller with rax = -1.
eh_abort:
    mov [eh_fault],edi
    mov rsp,[eh_jmp_rsp]
    mov rax,-1
    jmp eh_guard.back

; eh_cpu_avx: AVX2, FMA and F16C for the dense engine in boot services
; (runtime.inc setup_cpu does this after ExitBootServices): CPUID checks,
; CR4.OSFXSR | OSXMMEXCPT | OSXSAVE, XCR0 |= x87 | SSE | AVX. eax = 1 ok.
eh_cpu_avx:
    push rbx
    xor eax,eax
    cpuid
    cmp eax,7
    jb .unsupported
    mov eax,1
    cpuid
    xor eax,eax
    bt ecx,26                           ; XSAVE
    jnc .out
    bt ecx,28                           ; AVX
    jnc .out
    bt ecx,29                           ; F16C
    jnc .out
    bt ecx,12                           ; FMA
    jnc .out
    mov eax,7
    xor ecx,ecx
    cpuid
    bt ebx,5                            ; AVX2
    jnc .unsupported
    mov rax,cr4
    or eax,(1 << 9) | (1 << 10) | (1 << 18)
    mov cr4,rax
    xor ecx,ecx
    xgetbv
    or eax,7
    xsetbv
    mov eax,1
.out:
    pop rbx
    ret
.unsupported:
    xor eax,eax
    jmp .out

; eh_wd_kick: the engine's per-token watchdog re-arm (code eh_wd_code).
eh_wd_kick:
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    ; UEFI may use XMM0-XMM5. The engine can wait with live vector data.
    push rbp
    mov rbp,rsp
    and rsp,-16
    sub rsp,512
    fxsave64 [rsp]
    mov edi,[eh_wd_code]
    call EH_WATCHDOG
    fxrstor64 [rsp]
    leave
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
    ret

%macro EH_BSS 0
alignb 16
eh_tsc_ms: resq 1
eh_pool_pages: resq 1
eh_raw_host: resq 1
eh_raw_dev: resq 1
eh_map_bytes: resq 1
eh_map: resq 1
eh_pool_dev: resq 1
eh_pool_cur: resq 1
eh_tbl_cur: resq 1
eh_tbl_end: resq 1
eh_tbytes_save: resq 1
eh_vram_pt_off: resq 1
eh_vram_base: resq 1
eh_vram_limit: resq 1
eh_vram_va_cur: resq 1
eh_seq: resq 2
eh_sem_seq: resq 1
eh_cpb: resq 1
eh_lmem: resq 1
eh_jmp_rsp: resq 1
eh_wd_last: resq 1
eh_fault_ptr: resq 1
eh_fault_want: resq 1
eh_fault: resd 1
eh_wd_code: resd 1
eh_slot_off: resd 1
eh_why: resb 1
eh_up: resb 1
eh_inval: resb 2
alignb 16
eh_pd1_buf: resb 4096
eh_tbl_stage: resb 4096
%endmacro
