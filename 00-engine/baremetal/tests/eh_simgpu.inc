; eh_simgpu.inc: the GPU model behind the engine HAL in QEMU ([bm-engine]).
; Never in a hardware image: it allocates through QEMU's edu device
; (1234:11e8) and touches no NVIDIA device.
;
; It stands in for [bm-gsp]'s M2 with an arena holding PD4/PD3/PD2/PD1 at the
; bmb_m2.inc offsets and an m2_submit that queues the GPFIFO entry, and for
; the GPU with a model that a 1 ms UEFI timer event runs while the CPU spins:
; per-channel FIFO order, at most a few entries per tick, so submits run
; ahead of completion as on hardware. The model walks the HAL's MMU v3
; entries bit for bit (PDE 0x14, 4 KB sysmem PTE 0x60D in the PD0 small half,
; 2 MB video PTE 0x601 in the PD0 low qword) into the edu-mapped pool or a
; RAM stand-in for FB, runs host MEM_OP / semaphore methods, copy-engine
; LAUNCH_DMA and compute QMD v05 launches (the QMD chain's semaphore releases
; and DEPENDENT_QMD0 links; no shader runs), and flags: a GPFIFO deeper than
; 32 entries, a slot rewritten before the GPU read it, any VA through new
; tables used before that channel's TLB invalidate, a malformed MEM_OP, a
; QMD that is not v05 or asks for a reduction.
;
; Users: tests/eh_sim.asm (HAL cases) and tests/m3_sim.inc (M3 engine).
; Needs from the image: efi_call, boot_call, say, puts, bs, the EFI and
; PciIo offsets eh_sim.asm defines; data SIMGPU_DATA, bss SIMGPU_BSS.

; bmb_m2.inc restated (the sim cannot include it); same values.
%define A_PD4 0x0000
%define A_PD3 0x1000
%define A_PD2 0x2000
%define A_PD1 0x3000
%define A_PD0 0x4000
%define A_RPD0 0x5000
%define A_PT 0x6000
%define M2_VBASE 0x100000000
%define M2_PD1_SRV 8
%define M2_AVA 0x1020000000
%define M2_PD1_ARENA 129
%define M2_MAX 0xfe00000
%define M2_PDE_VID 0x12
%define M2_PDE_SYS 0x14
%define M2_TWIN (A_PT + (M2_MAX >> 21) * 0x1000) ; 0x85000 (133 table pages)
%define SIM_TBASE 0x100000              ; VRAM page tables in sim_vram (< EH_FB_MIN 64 MB)
%define SIM_INIT_TBYTES 0x27000         ; matches HW S9x M2 (39 table pages, 94 free in M2_TWIN)
%define ARENA 0x400000                  ; 4 MB stand-in arena (HAL slots end at 0x170000)

; synthetic FB: region 0 = SIM_FB bytes (carve from 64 MB), region 1 reserved
%ifndef SIM_FB
%define SIM_FB 0x10000000
%endif
%define SIM_Q 64                        ; per-channel entry queue (power of 2)
%define SIM_PER_TICK 3

%define ERR_DEPTH 1
%define ERR_SLOT 2
%define ERR_TLB 4
%define ERR_MEMOP 8
%define ERR_WALK 16
%define ERR_METHOD 32
m2_va:
    mov eax,eax
    mov rdx,M2_AVA
    add rax,rdx
    ret

; fb_page(rdi = FB address, rsi = host page, edx = 1 write+read / 0 read) ->
; eax = 1 with fb_vbuf = page as read, 0 denied. Mirrors bmb_m2.inc fb_page
; bounds: 4 KB aligned, inside [m2_tbase, m2_tbase + m2_tbytes) <= M2_TWIN.
fb_page:
    test edi,0xfff
    jnz .deny
    mov rax,[m2_tbase]
    cmp rdi,rax
    jb .deny
    mov rcx,[m2_tbytes]
    cmp rcx,M2_TWIN
    ja .deny
    add rax,rcx
    lea r8,[rdi+0x1000]
    cmp r8,rax
    ja .deny
    mov rax,SIM_FB
    cmp r8,rax
    ja .deny
    mov r8,[sim_vram]
    add r8,rdi
    test edx,edx
    jz .read
    push rdi
    push rsi
    mov rdi,r8
    mov ecx,512
    rep movsq
    pop rsi
    pop rdi
.read:
    push rdi
    push rsi
    mov rsi,r8
    lea rdi,[fb_vbuf]
    mov ecx,512
    rep movsq
    pop rsi
    pop rdi
    mov eax,1
    ret
.deny:
    xor eax,eax
    ret

; m2_submit(esi = channel, eax = arena offset, ecx = dwords): the GPFIFO
; entry goes into the model's queue (the doorbell), with a checksum of the
; slot as it is now.
m2_submit:
    push rbx
    push r12
    mov r12d,esi
    mov ebx,eax
    mov rsi,[m2_host]
    add rsi,rbx
    call sim_sum
    mov r8,rax
    lea r11,[sim_tail]
    mov rax,[r11+r12*8]
    mov rdx,rax
    lea r11,[sim_head]
    sub rdx,[r11+r12*8]
    cmp rdx,32                          ; GPFIFO holds 32 entries
    jb .room
    or dword [sim_err],ERR_DEPTH
.room:
    cmp rdx,[sim_maxdepth]
    jbe .nm
    mov [sim_maxdepth],rdx
.nm:
    and eax,SIM_Q - 1
    mov rdx,r12
    shl rdx,6                           ; SIM_Q entries per channel
    add rax,rdx
    shl rax,4
    lea rdx,[sim_q]
    add rdx,rax
    mov [rdx],ebx
    mov [rdx+4],ecx
    mov [rdx+8],r8
    sfence
    lea r11,[sim_tail]
    inc qword [r11+r12*8]
    pop r12
    pop rbx
    ret

; sim_sum(rsi = slot host, ecx = dwords): rax = sum of dword * (index + 1).
sim_sum:
    xor eax,eax
    xor edx,edx
.lp:
    cmp edx,ecx
    jae .out
    mov r9d,[rsi+rdx*4]
    lea r10,[rdx+1]
    imul r9,r10
    add rax,r9
    inc edx
    jmp .lp
.out:
    ret

; sim_tick(Event, Context): MS ABI, called by the firmware timer.
sim_tick:
    push rbx
    push rbp
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    xor r12d,r12d
.chan:
    mov r13d,SIM_PER_TICK
.one:
    lea r11,[sim_dead]
    cmp byte [r11+r12],0
    jne .next_chan
    lea r11,[sim_head]
    mov rax,[r11+r12*8]
    lea r11,[sim_tail]
    cmp rax,[r11+r12*8]
    jae .next_chan
    and eax,SIM_Q - 1
    mov rdx,r12
    shl rdx,6
    add rax,rdx
    shl rax,4
    lea rbx,[sim_q]
    add rbx,rax
    mov esi,[rbx]
    add rsi,[m2_host]
    mov ecx,[rbx+4]
    call sim_sum
    cmp rax,[rbx+8]
    je .intact
    or dword [sim_err],ERR_SLOT
.intact:
    mov r14d,[rbx]
    add r14,[m2_host]                   ; methods
    mov r15d,[rbx+4]
    mov [sim_chan],r12d
    lea r11,[sim_head]
    inc qword [r11+r12*8]          ; fetched (GP_GET moves on)
    call sim_run
    dec r13d
    jnz .one
.next_chan:
    inc r12d
    cmp r12d,2
    jb .chan
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbp
    pop rbx
    ret

; sim_run(r14 = methods host, r15d = dwords): incrementing headers only.
sim_run:
    xor ebx,ebx
.hdr:
    cmp ebx,r15d
    jae .out
    mov eax,[r14+rbx*4]
    inc ebx
    mov edx,eax
    shr edx,28
    cmp edx,2
    jne .bad
    mov ecx,eax
    shr ecx,16
    and ecx,0x1fff                      ; count
    mov ebp,eax
    and ebp,0x1fff
    shl ebp,2                           ; method byte address
    shr eax,13
    and eax,7
    mov [sim_subch],eax
.data:
    test ecx,ecx
    jz .hdr
    mov esi,[r14+rbx*4]
    inc ebx
    push rcx
    mov edi,ebp
    call sim_method
    pop rcx
    add ebp,4
    dec ecx
    jmp .data
.bad:
    or dword [sim_err],ERR_METHOD
.out:
    ret

; sim_method(edi = method byte address, esi = data).
sim_method:
    lea rax,[sim_mthd]
    cmp edi,0x2000
    jae .ignore
    mov [rax+rdi*2],esi                 ; data by method (dword per 4 bytes -> rdi/4*8)
    cmp dword [sim_subch],4
    je .ce
    cmp edi,0x34                        ; MEM_OP_D
    je sim_memop
    cmp edi,0x6c                        ; SEM_EXECUTE
    je sim_sem
    cmp dword [sim_subch],1
    jne .ignore
    cmp edi,0x2c0                       ; compute SEND_SIGNALING_PCAS2_B
    je sim_pcas
    jmp .ignore
.ce:
    cmp edi,0x300                       ; LAUNCH_DMA
    je sim_ce
.ignore:
    test edi,edi                        ; SET_OBJECT: class per subchannel
    jnz .lmem
    mov eax,[sim_subch]
    shl eax,2
    lea rdx,[sim_obj]
    mov [rdx+rax],esi
.lmem:
    cmp edi,0x794                       ; SET_SHADER_LOCAL_MEM_B (A at 0x790)
    jne .r
    cmp dword [sim_subch],1
    jne .r
    mov eax,[sim_mthd+0x790*2]
    shl rax,32
    or rax,rsi
    mov [sim_lmem],rax
.r:
    ret

%define MTHD(m) [sim_mthd+(m)*2]

sim_memop:
    mov eax,MTHD(0x34)
    shr eax,27
    cmp eax,9
    jne .bad
    mov eax,MTHD(0x30)
    test eax,1                          ; PDB_ONE (0)
    jnz .bad
    mov edx,eax
    shr edx,10
    and edx,3
    test edx,edx                        ; VID_MEM (0)
    jnz .bad
    shr eax,12                          ; ADDR_LO
    mov edx,MTHD(0x34)
    and edx,0x7ffffff
    shl rdx,20
    or rax,rdx
    shl rax,12
    cmp rax,[m2_tbase]                  ; VRAM PD4
    jne .bad
    mov eax,[sim_chan]
    lea r11,[sim_inval]
    mov byte [r11+rax],1
    lea r11,[sim_memops]
    inc dword [r11+rax*4]
    ret
.bad:
    or dword [sim_err],ERR_MEMOP
    ret

sim_sem:
    mov eax,MTHD(0x60)
    shl rax,32
    mov edx,MTHD(0x5c)
    or rax,rdx
    call sim_va
    test rax,rax
    jz .out
    mov edx,MTHD(0x68)
    shl rdx,32
    mov ecx,MTHD(0x64)
    or rdx,rcx
    mov [rax],rdx
.out:
    ret

; sim_pcas: launch the QMD at SEND_PCAS_A << 8 and follow its DEPENDENT_QMD0
; chain (at most 8192 QMDs), doing each QMD's semaphore releases. QMD v05
; positions (clcec0qmd.h via kernels/sm86/dense/qmd_v5_table.inc): MAJOR
; 471:468, RELEASE_ENABLE(0) 288, REDUCTION(0) 292, PAYLOAD64B(0) 300,
; RELEASE(1) at +16 bits, RELEASE_SEMAPHORE0 addr 519:480 / payload 575:544,
; 607:576, SEMAPHORE1 807:768 / 863:832, 895:864, DEPENDENT_QMD0 ENABLE 336,
; POINTER 415:384. Shaders do not run.
sim_pcas:
    push rbx
    push r12
    mov eax,MTHD(0x2b4)
    shl rax,8
    mov r12d,8192
.q:
    mov rdx,0x2000000000                ; EH_VRAM_VA
    cmp rax,rdx
    jb .q_sys
    inc dword [sim_vram_qmds]
    jmp .q_walk
.q_sys:
    inc dword [sim_sys_qmds]
.q_walk:
    call sim_va
    test rax,rax
    jz .out
    mov rbx,rax
    inc dword [sim_qmds]
    mov eax,[rbx+56]
    shr eax,20
    and eax,15
    cmp eax,5
    jne .bad
    mov eax,[rbx+36]
    test eax,(1 << 4) | (1 << 20)
    jnz .bad
    ; Verify PROGRAM_ADDRESS (v05 bit 1024 = byte 128, 45 bits << 4) walks MMU v3
    mov rax,[rbx+128]
    mov rdx,0x1fffffffffff
    and rax,rdx
    shl rax,4
    mov rdx,0x2000000000
    cmp rax,rdx
    jb .p_sys
    inc dword [sim_vram_progs]
    jmp .p_walk
.p_sys:
    inc dword [sim_sys_progs]
.p_walk:
    call sim_va
    test rax,rax
    jz .out
    ; Verify CONSTANT_BUFFER_ADDR(0) when VALID(0) set (bit 1856 = byte 232 bit 0; bit 1344 = byte 168, 43 bits << 6)
    test byte [rbx+232],1
    jz .no_cb0
    mov rax,[rbx+168]
    mov rdx,0x7ffffffffff
    and rax,rdx
    shl rax,6
    mov rdx,0x2000000000
    cmp rax,rdx
    jb .c_sys
    inc dword [sim_vram_cbufs]
    jmp .c_walk
.c_sys:
    inc dword [sim_sys_cbufs]
.c_walk:
    call sim_va
    test rax,rax
    jz .out
.no_cb0:
    mov eax,[rbx+36]
    test eax,1
    jz .r1
    mov rax,[rbx+60]
    mov ecx,[rbx+68]
    mov edx,[rbx+72]
    mov r10d,[rbx+36]
    and r10d,1 << 12
    call sim_release
.r1:
    test dword [rbx+36],1 << 16
    jz .dep
    mov rax,[rbx+96]
    mov ecx,[rbx+104]
    mov edx,[rbx+108]
    mov r10d,[rbx+36]
    and r10d,1 << 28
    call sim_release
.dep:
    test dword [rbx+40],1 << 16
    jz .out
    mov eax,[rbx+48]
    shl rax,8
    dec r12d
    jnz .q
.bad:
    or dword [sim_err],ERR_METHOD
.out:
    pop r12
    pop rbx
    ret

; sim_release(rax = VA, bits 39:0; ecx = payload low, edx = high, r10d != 0
; for a 64-bit payload).
sim_release:
    push rcx
    push rdx
    mov rdx,0xffffffffff
    and rax,rdx
    call sim_va
    pop rdx
    pop rcx
    test rax,rax
    jz .out
    mov [rax],ecx
    test r10d,r10d
    jz .out
    mov [rax+4],edx
.out:
    ret

; LAUNCH_DMA: pitch copy of LINE_LENGTH_IN bytes, page by page.
sim_ce:
    push r12
    push r13
    push r14
    mov r12d,MTHD(0x400)
    shl r12,32
    mov eax,MTHD(0x404)
    or r12,rax                          ; src
    mov r13d,MTHD(0x408)
    shl r13,32
    mov eax,MTHD(0x40c)
    or r13,rax                          ; dst
    mov r14d,MTHD(0x418)
.lp:
    test r14,r14
    jz .out
    mov ecx,0x1000
    mov eax,r12d
    and eax,0xfff
    sub ecx,eax
    mov eax,r13d
    and eax,0xfff
    mov edx,0x1000
    sub edx,eax
    cmp ecx,edx
    cmova ecx,edx
    cmp rcx,r14
    cmova rcx,r14
    push rcx
    mov rax,r12
    call sim_va
    mov rsi,rax
    mov rax,r13
    call sim_va
    mov rdi,rax
    pop rcx
    test rsi,rsi
    jz .out
    test rdi,rdi
    jz .out
    add r12,rcx
    add r13,rcx
    sub r14,rcx
    rep movsb
    jmp .lp
.out:
    pop r14
    pop r13
    pop r12
    ret

; sim_va(rax = GPU VA): host address, or 0 with ERR_WALK. The arena window
; is M2's (proven by [bm-gsp]'s own sim); everything else walks the tables.
sim_va:
    mov rdx,M2_AVA
    mov rcx,rax
    sub rcx,rdx
    jb .walk
    cmp rcx,ARENA
    jae .walk
    mov rax,[m2_host]
    add rax,rcx
    ret
.walk:
    mov ecx,[sim_chan]
    lea r11,[sim_inval]
    cmp byte [r11+rcx],0
    jne .tlb_ok
    or dword [sim_err],ERR_TLB
.tlb_ok:
    mov r8,rax
    mov r9,0xffffffffff000
    mov rax,[m2_tbase]
    add rax,[sim_vram]                  ; VRAM PD4
    mov rdx,r8
    shr rdx,56
    and edx,1
    mov rax,[rax+rdx*8]
    call .pde_vid                       ; PD3 (VRAM)
    mov rdx,r8
    shr rdx,47
    and edx,0x1ff
    mov rax,[rax+rdx*8]
    call .pde_vid                       ; PD2 (VRAM)
    mov rdx,r8
    shr rdx,38
    and edx,0x1ff
    mov rax,[rax+rdx*8]
    call .pde_vid                       ; PD1 (VRAM)
    mov rdx,r8
    shr rdx,29
    and edx,0x1ff
    mov rax,[rax+rdx*8]
    call .pde_any                       ; PD0 (VRAM 0x12 or sysmem 0x14)
    mov rdx,r8
    shr rdx,21
    and edx,0xff
    shl edx,4
    mov rcx,[rax+rdx]                   ; low qword
    test ecx,1
    jz .small
    mov rdx,rcx
    and edx,0xfff
    cmp edx,0x601
    jne .bad
    and rcx,r9
    test ecx,0x1ff000
    jnz .bad
    mov rdx,SIM_FB
    cmp rcx,rdx
    jae .bad
    mov rax,r8
    and eax,0x1fffff
    add rax,rcx
    add rax,[sim_vram]
    ret
.small:
    mov rax,[rax+rdx+8]
    call .pde_any                       ; PT (sysmem 0x14 or VRAM 0x12)
    mov rdx,r8
    shr rdx,12
    and edx,0x1ff
    mov rcx,[rax+rdx*8]
    mov rdx,rcx
    and edx,0xfff
    cmp edx,0x60d
    jne .bad
    and rcx,r9
    mov rax,r8
    and eax,0xfff
    add rax,rcx
    ret
.pde_vid:
    mov rdx,rax
    and edx,0x3f
    cmp edx,M2_PDE_VID
    jne .bad_pde
    and rax,r9
    mov rdx,SIM_FB
    cmp rax,rdx
    jae .bad_pde
    add rax,[sim_vram]
    ret
.pde_any:
    mov rdx,rax
    and edx,0x3f
    cmp edx,M2_PDE_VID
    je .vid_ok
    cmp edx,M2_PDE_SYS
    jne .bad_pde
    and rax,r9
    ret
.vid_ok:
    and rax,r9
    mov rdx,SIM_FB
    cmp rax,rdx
    jae .bad_pde
    add rax,[sim_vram]
    ret
.bad_pde:
    add rsp,8                           ; out of .pde_*
.bad:
    or dword [sim_err],ERR_WALK
    xor eax,eax
    ret

; find_edu: PciIo of QEMU's edu device into pci_io. eax = 1 found.
find_edu:
    push rbx
    mov edi,BY_PROTOCOL
    lea rsi,[pci_io_guid]
    xor edx,edx
    lea rcx,[handle_count]
    lea r8,[handles]
    boot_call BS_LOCATE_HANDLE_BUFFER
    test rax,rax
    js .none
    xor ebx,ebx
.h:
    cmp rbx,[handle_count]
    jae .none
    mov rax,[handles]
    mov rdi,[rax+rbx*8]
    lea rsi,[pci_io_guid]
    lea rdx,[pci_io]
    boot_call BS_HANDLE_PROTOCOL
    test rax,rax
    js .next
    mov rdi,[pci_io]
    mov esi,2                           ; Width uint32
    xor edx,edx
    mov ecx,1
    lea r8,[cfg_id]
    mov rax,[rdi+PCI_IO_PCI_READ]
    call efi_call
    cmp dword [cfg_id],EDU_ID
    je .found
.next:
    inc rbx
    jmp .h
.found:
    mov eax,1
    pop rbx
    ret
.none:
    say k_no_edu
    xor eax,eax
    pop rbx
    ret

; sim_setup: arena (PciIo, as M2's), its PD4 -> PD3 -> PD2 -> PD1 chain,
; synthetic static info and the FB stand-in.
sim_setup:
    mov rdi,[pci_io]
    mov esi,ALLOCATE_ANY_PAGES
    mov edx,EFI_BOOT_SERVICES_DATA
    mov ecx,ARENA >> 12
    lea r8,[m2_host]
    mov r9d,ATTR_MEMORY_CACHED
    mov rax,[rdi+PCI_IO_ALLOCATE_BUFFER]
    call efi_call
    test rax,rax
    js .fail
    mov qword [arena_bytes],ARENA
    mov rdi,[pci_io]
    mov esi,OP_BUS_MASTER_COMMON_BUFFER
    mov rdx,[m2_host]
    lea rcx,[arena_bytes]
    lea r8,[m2_dev]
    lea r9,[arena_map]
    mov rax,[rdi+PCI_IO_MAP]
    call efi_call
    test rax,rax
    js .fail
    mov rdi,[m2_host]
    mov ecx,ARENA >> 3
    xor eax,eax
    rep stosq
    ; static info: 2 regions
    mov dword [m_static+STATIC_REGION_COUNT],2
    lea rdi,[m_static+STATIC_REGION_ARRAY]
    mov qword [rdi],0
    mov qword [rdi+8],SIM_FB - 1
    mov qword [rdi+16],0
    add rdi,STATIC_REGION_BYTES
    mov qword [rdi],SIM_FB
    mov rax,SIM_FB + 0x1000000 - 1
    mov [rdi+8],rax
    mov qword [rdi+16],0x1000000
    ; FB stand-in: plain pages
    xor edi,edi
    mov esi,EFI_BOOT_SERVICES_DATA
    mov edx,SIM_FB >> 12
    lea rcx,[sim_vram]
    boot_call BS_ALLOCATE_PAGES
    test rax,rax
    js .fail
    ; VRAM page tables at [sim_vram + SIM_TBASE], matching S9x M2 (VIDEO PDEs)
    mov qword [m2_tbase],SIM_TBASE
    mov qword [m2_tbytes],SIM_INIT_TBYTES
    mov rdi,[sim_vram]
    add rdi,SIM_TBASE
    mov ecx,M2_TWIN >> 3
    xor eax,eax
    rep stosq
    mov rdi,[sim_vram]
    add rdi,SIM_TBASE
    mov rax,SIM_TBASE
    lea rdx,[rax+A_PD3+M2_PDE_VID]
    mov [rdi+A_PD4],rdx
    lea rdx,[rax+A_PD2+M2_PDE_VID]
    mov [rdi+A_PD3],rdx
    lea rdx,[rax+A_PD1+M2_PDE_VID]
    mov [rdi+A_PD2],rdx
    lea rdx,[rax+A_RPD0+M2_PDE_VID]
    mov [rdi+A_PD1+8*M2_PD1_SRV],rdx    ; PD1[8]: GSP 4 GB server-RM sentinel
    lea rdx,[rax+A_PD0+M2_PDE_VID]
    mov [rdi+A_PD1+8*M2_PD1_ARENA],rdx  ; PD1[129]: M2 arena sentinel
    mov eax,1
    ret
.fail:
    say k_setup_fail
    xor eax,eax
    ret

; sim_start: the 1 ms timer that runs the model.
sim_start:
    mov edi,EVT_TIMER_NOTIFY
    mov esi,TPL_CALLBACK
    lea rdx,[sim_tick]
    xor ecx,ecx
    lea r8,[sim_event]
    boot_call BS_CREATE_EVENT
    mov rdi,[sim_event]
    mov esi,1                           ; TimerPeriodic
    mov edx,10000                       ; 1 ms
    boot_call BS_SET_TIMER
    ret

%macro SIMGPU_DATA 0
pci_io_guid: dd 0x4cf5b200
    dw 0x68b8,0x4ca5
    db 0x9e,0xec,0xb2,0x3e,0x3f,0x50,0x02,0x9a
k_no_edu: db 'no edu device',13,10,0
k_setup_fail: db 'sim setup failed',13,10,0
%endmacro

%macro SIMGPU_BSS 0
pci_io: resq 1
handle_count: resq 1
handles: resq 1
cfg_id: resd 1
sim_err: resd 1
sim_chan: resd 1
sim_subch: resd 1
sim_memops: resd 2
sim_obj: resd 8
sim_qmds: resd 1
sim_vram_qmds: resd 1
sim_vram_cbufs: resd 1
sim_vram_progs: resd 1
sim_sys_qmds: resd 1
sim_sys_cbufs: resd 1
sim_sys_progs: resd 1
sim_inval: resb 2
sim_dead: resb 2
alignb 16
m2_host: resq 1
m2_dev: resq 1
m2_tbase: resq 1
m2_tbytes: resq 1
arena_bytes: resq 1
arena_map: resq 1
sim_vram: resq 1
sim_event: resq 1
sim_head: resq 2
sim_tail: resq 2
sim_maxdepth: resq 1
sim_lmem: resq 1
sim_q: resb 2 * SIM_Q * 16
sim_mthd: resb 0x4000
m_static: resb STATIC_BYTES
alignb 16
fb_vbuf: resb 4096
%endmacro
