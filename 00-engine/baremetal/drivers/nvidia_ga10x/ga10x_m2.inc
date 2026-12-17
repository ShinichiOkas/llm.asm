; ============================================================================
; ga102_m2.inc - M2 Zero-Linux Bare-Metal R610 RM + Ampere GMMU v2 + GPFIFO +
;                Compute (0xC7C0) + DMA Copy (0xC7B5) + SM86 SASS Smoke Test
; Pure x86-64 NASM, zero Linux, zero nvidia.ko, zero CUDA, zero C.
; ============================================================================

%define RPC_GET_STATIC_INFO             65
%define M2_NV01_ROOT_CLIENT             0x00000041
%define M2_NV01_DEVICE_0                0x00000080
%define M2_NV20_SUBDEVICE_0             0x00002080
%define M2_FERMI_VASPACE_A              0x000090f1
%define M2_KEPLER_CHANNEL_GROUP_A       0x0000a06c
%define M2_FERMI_CONTEXT_SHARE_A        0x00009067
%define M2_AMPERE_CHANNEL_GPFIFO_A      0x0000c56f
%ifdef GPU_TARGET_AD10X
%define M2_COMPUTE_CLASS                0x0000c9c0  ; ADA_COMPUTE_A
%define M2_3D_CLASS                     0x0000c997  ; ADA_A
%define M2_QMD_SASS_VERSION             0x89
%else
%define M2_COMPUTE_CLASS                0x0000c7c0  ; AMPERE_COMPUTE_B
%define M2_3D_CLASS                     0x0000c797  ; AMPERE_B
%define M2_QMD_SASS_VERSION             0x86
%endif
%define M2_AMPERE_DMA_COPY_B            0x0000c7b5

%define M2_CTRL_CE_MTHDBUF_SIZE         0x20802a08
%define M2_CTRL_GR_CTX_BUF_INFO         0x20800a32
%define M2_CTRL_GPU_PROMOTE_CTX         0x2080012b
%define M2_CTRL_DMA_INVALIDATE_TLB      0x20802502
%define M2_CTRL_GPFIFO_SCHEDULE         0xa06c0101
%define M2_CTRL_GET_WORK_SUBMIT_TOKEN   0xc36f0108

; Our RM object handles
%define M2_H_CLIENT                     0xc1000001
%define M2_H_DEVICE                     0xc1000002
%define M2_H_SUBDEV                     0xc1000003
%define M2_H_VASPACE                    0xc1000004
%define M2_H_CHGRP                      0xc1000005
%define M2_H_CTXSHARE                   0xc1000006
%define M2_H_CH_COMP                    0xc1000007
%define M2_H_OBJ_COMP                   0xc1000008
%define M2_H_CH_COPY                    0xc1000009
%define M2_H_OBJ_COPY                   0xc100000a

; GA102 BAR0 Usermode Doorbell: NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET (0xB80000)
;                             + NV_VIRTUAL_FUNCTION_DOORBELL (0x30090) = 0xBB0090
%define M2_BAR0_DOORBELL                0x00bb0090
%define M2_USERD_GPGET                  136
%define M2_USERD_GPPUT                  140
%define M2_GPFIFO_ENTRIES               4096
%define M2_GPFIFO_MASK                  4095

; Fixed GPU Virtual Addresses (<40-bit low window at 64 GiB)
%define M2_VA_GPFIFO_COMP               0x0000001000000000  ; 32 KiB
%define M2_VA_GPFIFO_COPY               0x0000001000010000  ; 32 KiB
%define M2_VA_PB                        0x0000001000020000  ; 64 KiB (pushbuf + sem @ +0x8000)
%define M2_VA_QMD                       0x0000001000030000  ; 64 KiB (QMD + cbuf0 @ +0x100 + out_host @ +0x3000)
%define M2_VA_CODE                      0x0000001000040000  ; 64 KiB (SM86 SASS code)
%define M2_VA_LMEM                      0x0000001000050000  ; 64 KiB (shader local mem)
%define M2_VA_SMOKE_VRAM                0x0000002000000000  ; 2 MiB GDDR6X VRAM test buffer!

%define M2_GPU_LOCAL_MEM_WINDOW         0x0000729300000000
%define M2_GPU_SHARED_MEM_WINDOW        0x0000729400000000

; Pushbuffer & QMDv03_00 constants (verified against 00-engine/dense)
%define M2_NVM_HDR(subc, mthd, cnt) ((2 << 28) | ((cnt) << 16) | ((subc) << 13) | ((mthd) >> 2))
%define M2_NVC56F_NON_STALL_INTR        0x0020
%define M2_NVC56F_SEM_ADDR_LO           0x005c
%define M2_NVC56F_SEM_EXEC_REL64        0x01100001
%define M2_NVC7C0_SET_OBJECT            0x0000
%define M2_NVC7C0_SET_SHMEM_WIN_A       0x02a0
%define M2_NVC7C0_SEND_PCAS_A           0x02b4
%define M2_NVC7C0_SEND_PCAS2_B          0x02c0
%define M2_NVC7C0_PCAS_PREFETCH_SCHED   0x00000009
%define M2_NVC7C0_SET_LMEM_NT_A         0x02e4
%define M2_NVC7C0_SET_LMEM_A            0x0790
%define M2_NVC7C0_SET_LMEM_WIN_A        0x07b0
%define M2_NVC7C0_INV_CACHES_NO_WFI     0x1698
%define M2_NVC7C0_INV_ALL_CACHES        0x00001011
%define M2_NVC7B5_LAUNCH_DMA            0x0300
%define M2_NVC7B5_OFFSET_IN_UPPER       0x0400
%define M2_NVC7B5_LINE_LENGTH_IN        0x0418
%define M2_NVC7B5_DMA_COPY_PITCH_NP     0x00000182

%define M2_QMD_DW4_FLAGS                0x0000007f
%define M2_QMD_DW5_INVALIDATE           0x20000000
%define M2_QMD_DW11_FLAGS               0x44030000
%define M2_QMD_REL0_FLAGS_64B           0xa0880000

; ----------------------------------------------------------------------------
; m2_zero(rdi=ptr, rcx=bytes) -> preserves rdi
; ----------------------------------------------------------------------------
m2_zero:
    push rdi
    xor eax,eax
    rep stosb
    pop rdi
    ret

; ----------------------------------------------------------------------------
; m2_rpc_call(rdi=body, rsi=body_len, edx=fn) -> eax=1 ok (reply in gsp_rx_wire)
; ----------------------------------------------------------------------------
m2_rpc_call:
    push rbx
    push r12
    push r14
    push r15
    mov r12d,edx                        ; expected fn
    mov r14,[gpu_bar0]
    mov ecx,1                           ; peer_linked = 1
    call gsp_send_rpc
    test eax,eax
    jz .fail

    rdtsc
    shl rdx,32
    or rax,rdx
    mov r15,rax
.poll:
    lea rdi,[gsp_mq_buf+0x41000]        ; STATUS queue
    lea rsi,[gsp_mq_buf+0x1000]         ; CMD queue
    lea rdx,[gsp_rx_wire]
    mov ecx,65536
    call queue_pop
    test rax,rax
    jz .spin

    mov ebx,[gsp_rx_wire+16+12]         ; R610_RPC.function
    cmp ebx,r12d
    je .matched

    ; Async GSP event while waiting for reply
    show32 k_m1_ev_fn,ebx
    show32 k_m1_ev_res,[gsp_rx_wire+16+16]
    call nl
    cmp ebx,RPC_EV_LOAD_EXEC_HS_BINARY
    jne .poll
    lea rdi,[gsp_rx_wire+16]
    mov esi,[gsp_rx_wire+16+8]
    lea rdx,[gsp_hs_ev]
    call hs_binary_event
    test eax,eax
    jz .poll
    call m1_handle_load_exec_hs
    jmp .poll

.spin:
    pause
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,r15
    mov rbx,20000000000
    cmp rax,rbx
    jb .poll
    ; Timeout
    show32 k_m2_fn,r12d
    show32 k_m2_res,0xdeadbeef
    call nl
    jmp .fail

.matched:
    mov eax,[gsp_rx_wire+16+16]         ; R610_RPC.result
    test eax,eax
    jnz .rpc_err
    mov eax,1
    jmp .out
.rpc_err:
    push rax
    show32 k_m2_fn,r12d
    pop rax
    show32 k_m2_res,eax
    call nl
.fail:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; m2_rm_alloc(edi=hClient, esi=hParent, edx=hObject, ecx=hClass,
;             r8=pParams, r9d=paramsSize) -> eax=1 ok / 0 fail
; ----------------------------------------------------------------------------
m2_rm_alloc:
    push rbx
    push r12
    ; Build rpc_gsp_rm_alloc_v (32B header + paramsSize inline) in m2_rpc_body
    lea rbx,[m2_rpc_body]
    mov [rbx+0],edi                     ; hClient
    mov [rbx+4],esi                     ; hParent
    mov [rbx+8],edx                     ; hObject
    mov [rbx+12],ecx                    ; hClass
    mov dword [rbx+16],0                ; status
    mov [rbx+20],r9d                    ; paramsSize
    mov dword [rbx+24],0                ; flags
    mov dword [rbx+28],0                ; reserved
    mov r12d,ecx                        ; save hClass for error log
    test r9d,r9d
    jz .no_cp
    lea rdi,[rbx+32]
    mov rsi,r8
    mov ecx,r9d
    rep movsb
.no_cp:
    mov rdi,rbx
    lea esi,[r9d+32]
    mov edx,RPC_ALLOC
    call m2_rpc_call
    test eax,eax
    jz .fail
    ; Check inline rpc_gsp_rm_alloc_v.status at gsp_rx_wire + 48 + 16
    mov eax,[gsp_rx_wire+48+16]
    test eax,eax
    jnz .rm_err
    mov eax,1
    jmp .out
.rm_err:
    push rax
    show32 k_m2_fn,r12d
    pop rax
    show32 k_m2_rmst,eax
    call nl
.fail:
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; m2_rm_control(edi=hClient, esi=hObject, edx=cmd,
;               rcx=pParams, r8d=paramsSize) -> eax=1 ok (copies reply params back!)
; ----------------------------------------------------------------------------
m2_rm_control:
    push rbx
    push r12
    push r13
    push r14
    mov r12d,edx                        ; cmd
    mov r13,rcx                         ; pParams
    mov r14d,r8d                        ; paramsSize
    lea rbx,[m2_rpc_body]
    mov [rbx+0],edi                     ; hClient
    mov [rbx+4],esi                     ; hObject
    mov [rbx+8],edx                     ; cmd
    mov dword [rbx+12],0                ; status
    mov [rbx+16],r8d                    ; paramsSize
    mov dword [rbx+20],0                ; rmapiRpcFlags
    mov dword [rbx+24],0                ; rmctrlFlags
    mov dword [rbx+28],0                ; rmctrlAccessRight
    mov qword [rbx+32],0                ; reserved0
    test r8d,r8d
    jz .no_cp
    lea rdi,[rbx+40]
    mov rsi,rcx
    mov ecx,r8d
    rep movsb
.no_cp:
    mov rdi,rbx
    lea esi,[r14d+40]
    mov edx,RPC_CONTROL
    call m2_rpc_call
    test eax,eax
    jz .fail
    mov eax,[gsp_rx_wire+48+12]         ; inline rm_control.status
    test eax,eax
    jnz .rm_err
    ; Copy returned params back into caller's pParams!
    test r14d,r14d
    jz .ok
    mov rdi,r13
    lea rsi,[gsp_rx_wire+48+40]
    mov ecx,r14d
    rep movsb
.ok:
    mov eax,1
    jmp .out
.rm_err:
    push rax
    show32 k_m2_fn,r12d
    pop rax
    show32 k_m2_rmst,eax
    call nl
.fail:
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; m2_map_pages_4k(rdi=va, rsi=pa, rdx=num_pages, ecx=aperture(0=FB,2=SYS), r8d=vol)
; ----------------------------------------------------------------------------
m2_map_pages_4k:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                         ; va
    mov r13,rsi                         ; pa
    mov r14,rdx                         ; count
    mov r15d,ecx                        ; aperture
    mov ebp,r8d                         ; volatile
.lp:
    test r14,r14
    jz .ok
    lea rdi,[m2_gmmu_ctx]
    mov rsi,r12
    mov rdx,r13
    mov ecx,12                          ; 4 KiB leaf
    mov r8d,r15d
    mov r9d,ebp
    call gmmu_map
    test eax,eax
    jz .fail
    add r12,4096
    add r13,4096
    dec r14
    jmp .lp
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
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; m2_map_pages_2m(rdi=va, rsi=pa, rdx=num_2m_pages, ecx=aperture(0=FB,2=SYS), r8d=vol)
; ----------------------------------------------------------------------------
m2_map_pages_2m:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov r15d,ecx
    mov ebp,r8d
.lp:
    test r14,r14
    jz .ok
    lea rdi,[m2_gmmu_ctx]
    mov rsi,r12
    mov rdx,r13
    mov ecx,21                          ; 2 MiB huge page leaf
    mov r8d,r15d
    mov r9d,ebp
    call gmmu_map
    test eax,eax
    jz .fail
    add r12,0x200000
    add r13,0x200000
    dec r14
    jmp .lp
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
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; m2_or_leaf_4k(rdi=va, rsi=num_pages, rdx=or_bits) -> ORs flags (e.g. PRIV=0x20, RO=0x40)
; into already-mapped 4 KiB PTEs in m2_gmmu_ctx. Preserves rbx,rbp,r12-r15.
; ----------------------------------------------------------------------------
m2_or_leaf_4k:
    mov r8,rdi                          ; cur VA
    mov r9,rsi                          ; count
.pg:
    test r9,r9
    jz .done
    mov r10,[m2_gmmu_ctx+0]             ; PD3
    mov ecx,47
.d:
    mov rax,r8
    shr rax,cl
    and eax,511
    mov rax,[r10+rax*8]
    shr rax,8
    shl rax,12
    mov r10,rax                         ; identity-mapped sysmem
    sub ecx,9
    cmp ecx,20
    jne .d
    ; PD0 dual-PDE small-PT pointer is at +8
    mov rax,r8
    shr rax,21
    and eax,255
    shl eax,4
    mov rax,[r10+rax+8]
    shr rax,8
    shl rax,12
    mov r10,rax                         ; 4K PT page
    mov rax,r8
    shr rax,12
    and eax,511
    or [r10+rax*8],rdx
    add r8,4096
    dec r9
    jmp .pg
.done:
    ret

; ----------------------------------------------------------------------------
; m2_tlb_invalidate() -> direct GA102 BAR0 MMU TLB invalidation
; (NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE_PDB/UPPER_PDB/INVALIDATE @ 0xB830A0..B0)
; Required for IS_EXTERNALLY_OWNED VASpaces where RM's DMA_INVALIDATE_TLB is a no-op!
; Preserves m2_params!
; ----------------------------------------------------------------------------
m2_tlb_invalidate:
    mfence
    mov r8,[gpu_bar0]
    mov rax,[m2_gmmu_ctx+8]             ; PD3 PA (coherent sysmem)
    mov rdx,rax
    shr rax,12
    shl eax,4
    or eax,2                            ; APERTURE_SYS_MEM (bit 1)
    mov [r8+0xb830a0],eax
    shr rdx,40
    and edx,0xfffff
    mov [r8+0xb830a4],edx
    ; TRIGGER(1<<31) | ACK_GLOBALLY(1<<7) | SYS_MEMBAR(1<<6) | ALL_PDB(1<<1) | ALL_VA(1<<0)
    mov dword [r8+0xb830b0],0x800000c3
    mov ecx,1000000
.wait_tlb:
    test dword [r8+0xb830b0],0x80000000
    jz .done
    pause
    dec ecx
    jnz .wait_tlb
.done:
    mov eax,1
    ret

; ----------------------------------------------------------------------------
; m2_submit_comp(rdi=pb_va, rsi=num_dwords)
; ----------------------------------------------------------------------------
m2_submit_comp:
    push r9
    push r10
    mov rcx,[m2_comp_put]
    mov r9,rcx
    and r9,M2_GPFIFO_MASK
    mov rax,rsi
    shl rax,42
    mov rdx,(1<<41)
    or rax,rdx
    or rax,rdi
    lea r10,[m2_gpfifo_comp]
    mov [r10+r9*8],rax
    inc rcx
    mov [m2_comp_put],rcx
    and ecx,M2_GPFIFO_MASK
    sfence
    mov [m2_userd_comp+M2_USERD_GPPUT],ecx
    sfence
    mov r11,[gpu_bar0]
    mov eax,[m2_tok_comp]
    mov [r11+M2_BAR0_DOORBELL],eax
    sfence
    pop r10
    pop r9
    ret

; ----------------------------------------------------------------------------
; m2_submit_copy(rdi=pb_va, rsi=num_dwords) -> uses GRCE subc 4 on M2_H_CH_COMP
; ----------------------------------------------------------------------------
m2_submit_copy:
    jmp m2_submit_comp

; ----------------------------------------------------------------------------
; m2_wait_u64(rdi=sem_cpu_ptr, rsi=target_val) -> eax=1 ok / 0 timeout
; ----------------------------------------------------------------------------
m2_wait_u64:
    push r15
    rdtsc
    shl rdx,32
    or rax,rdx
    mov r15,rax
%ifdef QWEN35_ENGINE
    xor r11d,r11d
%endif
    lfence
.spin:
    mov rax,[rdi]
    cmp rax,rsi
    jae .ok
%ifdef QWEN35_ENGINE
    inc r11d
    test r11d,0xff
    jnz .no_gr_s
    mov rcx,[gpu_bar0]
    test rcx,rcx
    jz .no_gr_s
    inc qword [hud_wait_tot]
    test dword [rcx+0x400700],1
    jz .no_gr_s
    inc qword [hud_wait_busy]
.no_gr_s:
%endif
    pause
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,r15
    mov rcx,45000000000
    cmp rax,rcx
    jb .spin
    xor eax,eax
    pop r15
    ret
.ok:
    lfence
    mov eax,1
    pop r15
    ret

; ----------------------------------------------------------------------------
; m2_dma_copy(rdi=dst_va, rsi=src_va, rdx=size_bytes) -> eax=1 ok
; Uses Ampere Copy Engine (0xC7B5) on COPY channel + waits for semaphore
; ----------------------------------------------------------------------------
m2_dma_copy:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi                         ; dst_va
    mov r13,rsi                         ; src_va
    mov r14,rdx                         ; size_bytes
    lea r8,[m2_pb_buf]
    mov r9,M2_VA_PB+0x8000              ; sem GPU VA
    inc qword [m2_sem_seq]
    mov r10,[m2_sem_seq]

    xor ecx,ecx
    mov dword [r8+rcx*4],M2_NVM_HDR(4, M2_NVC7B5_OFFSET_IN_UPPER, 4)
    inc ecx
    mov rax,r13
    shr rax,32
    mov [r8+rcx*4],eax
    inc ecx
    mov [r8+rcx*4],r13d
    inc ecx
    mov rax,r12
    shr rax,32
    mov [r8+rcx*4],eax
    inc ecx
    mov [r8+rcx*4],r12d
    inc ecx

    mov dword [r8+rcx*4],M2_NVM_HDR(4, M2_NVC7B5_LINE_LENGTH_IN, 1)
    inc ecx
    mov [r8+rcx*4],r14d
    inc ecx

    mov dword [r8+rcx*4],M2_NVM_HDR(4, M2_NVC7B5_LAUNCH_DMA, 1)
    inc ecx
    mov dword [r8+rcx*4],M2_NVC7B5_DMA_COPY_PITCH_NP
    inc ecx

    mov dword [r8+rcx*4],M2_NVM_HDR(0, M2_NVC56F_SEM_ADDR_LO, 5)
    inc ecx
    mov [r8+rcx*4],r9d
    inc ecx
    mov rax,r9
    shr rax,32
    mov [r8+rcx*4],eax
    inc ecx
    mov [r8+rcx*4],r10d
    inc ecx
    mov rax,r10
    shr rax,32
    mov [r8+rcx*4],eax
    inc ecx
    mov dword [r8+rcx*4],M2_NVC56F_SEM_EXEC_REL64
    inc ecx

    mov dword [r8+rcx*4],M2_NVM_HDR(0, M2_NVC56F_NON_STALL_INTR, 1)
    inc ecx
    mov dword [r8+rcx*4],0
    inc ecx

    mov rdi,M2_VA_PB
    mov rsi,rcx
    call m2_submit_copy

    lea rdi,[m2_pb_buf+0x8000]
    mov rsi,r10
    call m2_wait_u64

    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; m2_fill_qmd_base(rdi=qmd_cpu_ptr, rsi=prog_va, rdx=prog_sz,
;                  rcx=cbuf0_gpu_va, r8d=regs, r9d=shmem_bytes, [rsp+8]=cbuf0_cpu_ptr)
; Note: caller fills cbuf0_cpu_ptr windows cleanly if cbuf0_cpu_ptr != cbuf0_gpu_va.
; Here we pass r10 = cbuf0_cpu_ptr so it works with ANY CPU/GPU VA mapping!
; ----------------------------------------------------------------------------
m2_fill_qmd_base:
    push rbx
    push r12
    mov rbx,rdi                         ; qmd_cpu_ptr
    mov r12,rcx                         ; cbuf0_gpu_va
    mov r11,r10                         ; cbuf0_cpu_ptr

    mov rcx,256
    call m2_zero

    mov dword [rbx+4*4],M2_QMD_DW4_FLAGS
    mov dword [rbx+5*4],M2_QMD_DW5_INVALIDATE
    mov dword [rbx+11*4],M2_QMD_DW11_FLAGS
    mov dword [rbx+12*4],1
    mov dword [rbx+13*4],1
    mov dword [rbx+14*4],1

    cmp r9d,0x400
    jae .sm_ok
    mov r9d,0x400
.sm_ok:
    mov eax,9                           ; 32KB SMEM / 96KB L1 uniform carveout
    mov ecx,r9d
    and ecx,0x3ffff
    mov r10d,eax
    shl r10d,18
    or ecx,r10d
    or ecx,(0x1a<<25)
    mov [rbx+17*4],ecx

    mov dword [rbx+18*4],0x00010030
    mov dword [rbx+19*4],0x00010001

    mov ecx,r8d
    and ecx,0x1ff
    shl ecx,8
    or ecx,1
    shl eax,17
    or ecx,eax
    mov [rbx+20*4],ecx

    mov dword [rbx+23*4],(1<<27)        ; BARRIER_COUNT=1

    mov [rbx+32*4],r12d
    mov rax,r12
    shr rax,32
    and eax,0x1ffff
    or eax,(0x30<<19)                   ; 768B cbuf0
    mov [rbx+33*4],eax

    mov [rbx+48*4],esi
    mov rax,rsi
    shr rax,32
    and eax,0x1ffff
    mov [rbx+49*4],eax
    mov dword [rbx+50*4],0

    mov rax,rsi
    shr rax,8
    mov [rbx+8*4],eax
    shr rax,32
    and eax,0x1ff
    mov rcx,rdx
    shr rcx,8
    test rcx,rcx
    jnz .pf_nz
    mov ecx,1
.pf_nz:
    cmp ecx,0x1ff
    jbe .pf_ok
    mov ecx,0x1ff
.pf_ok:
    shl ecx,9
    or eax,ecx
    or eax,(M2_QMD_SASS_VERSION<<24)
    mov [rbx+51*4],eax

    ; Populate cbuf0 driver windows via cbuf0_cpu_ptr (r11)
    mov rax,M2_GPU_SHARED_MEM_WINDOW
    mov [r11+0x18],rax
    mov rax,M2_GPU_LOCAL_MEM_WINDOW
    mov [r11+0x20],rax
    mov qword [r11+0x28],0xfffdc0

    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; m2_build_chan_params(rdi=gpfifo_va, rsi=inst_pa, rdx=userd_pa, ecx=cid)
; Populates m2_params (376 bytes NV_CHANNEL_ALLOC_PARAMS)
; ----------------------------------------------------------------------------
m2_build_chan_params:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                         ; gpfifo_va
    mov r13,rsi                         ; inst_pa
    mov r14,rdx                         ; userd_pa
    mov r15d,ecx                        ; cid

    lea rdi,[m2_params]
    mov rcx,376
    call m2_zero
    lea rbx,[m2_params]

    mov [rbx+8],r12                     ; gpFifoOffset (GPU VA)
    mov dword [rbx+16],M2_GPFIFO_ENTRIES ; gpFifoEntries = 4096
    mov dword [rbx+20],0                ; flags = 0 (let GSP-RM pick free ChID!)
    mov dword [rbx+24],M2_H_CTXSHARE    ; hContextShare (hVASpace MUST be 0 for TSG!)
    mov dword [rbx+136],1               ; engineType = ENGINE_TYPE_GRAPHICS
    mov dword [rbx+140],0               ; cid = 0 (auto)
    mov dword [rbx+144],0               ; subDeviceId = 0

    ; instanceMem @ +152 (24B: base, size, addressSpace=1 SYSMEM, cacheAttrib=0 CACHED)
    mov [rbx+152+0],r13
    mov qword [rbx+152+8],4096
    mov dword [rbx+152+16],1
    mov dword [rbx+152+20],0

    ; userdMem @ +176 (24B)
    mov [rbx+176+0],r14
    mov qword [rbx+176+8],512
    mov dword [rbx+176+16],1
    mov dword [rbx+176+20],0

    ; ramfcMem @ +200 (24B: submem of instanceMem, offset 0, size 512)
    mov [rbx+200+0],r13
    mov qword [rbx+200+8],512
    mov dword [rbx+200+16],1
    mov dword [rbx+200+20],0

    ; mthdbufMem @ +224 (24B) - give each channel its own 64 KiB slice of m2_mthdbuf!
    lea rax,[m2_mthdbuf]
    mov edx,r15d
    shl rdx,16
    add rax,rdx
    mov [rbx+224+0],rax
    mov eax,[m2_mthdbuf_size]
    mov [rbx+224+8],rax
    mov dword [rbx+224+16],1
    mov dword [rbx+224+20],0

    ; internalFlags @ +252: PRIVILEGE_ADMIN(1) | ERROR_NOTIFIER_NONE(1<<2) | ECC_NONE(1<<4) = 0x15
    mov dword [rbx+252],0x15

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; ga102_run_m2() -> brings up RM + GMMU v2 + Compute/Copy + SM86 SASS smoke test!
; Returns eax = 1 on full M2 PASS, 0 on error.
; ----------------------------------------------------------------------------
ga102_run_m2:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    say k_m2_start

    ; === Step 1: GET_GSP_STATIC_INFO (fn 65, 1600B) ===
    lea rdi,[m2_static_info]
    mov rcx,1600
    call m2_zero
    lea rdi,[m2_static_info]
    mov esi,1600
    mov edx,RPC_GET_STATIC_INFO
    call m2_rpc_call
    test eax,eax
    jz .err1

    lea rdi,[m2_static_info]
    lea rsi,[gsp_rx_wire+48]
    mov ecx,1600
    rep movsb

    lea rdi,[m2_static_info]
    mov esi,1600
    lea rdx,[m2_static_sum]
    call static_summary
    test eax,eax
    jz .err2

    say k_m2_si_ok
    mov rax,[m2_static_sum+0]
    call hex
    show32 k_m2_icli,[m2_static_sum+24]
    show32 k_m2_idev,[m2_static_sum+32]
    show32 k_m2_isub,[m2_static_sum+40]
    call nl

    ; Scan all FB regions and pick the largest usable (non-protected, non-blacklisted) region
    xor r12d,r12d                       ; idx
    xor r13,r13                         ; best_base
    xor r14,r14                         ; best_size
.reg_lp:
    cmp r12d,[m2_static_info+STATIC_REGION_COUNT]
    jae .reg_done
    lea rdi,[m2_static_info]
    mov esi,1600
    mov edx,r12d
    call static_region
    test rax,rax
    jz .reg_next
    mov rbp,rax                         ; preserve region descriptor across show64/nl
    mov rbx,[rbp+0]                     ; base
    mov r15,[rbp+8]                     ; limit
    show64 k_m2_reg0,rbx
    show64 k_m2_lim,r15
    call nl
    ; Skip protected (byte [rbp+30]) or blacklisted (byte [rbp+31])
    cmp byte [rbp+30],0
    jne .reg_next
    cmp byte [rbp+31],0
    jne .reg_next
    mov rdx,r15
    sub rdx,rbx
    inc rdx
    sub rdx,[rbp+16]                    ; usable = (limit - base + 1) - reserved
    cmp rdx,r14
    jbe .reg_next
    mov r14,rdx
    mov r13,rbx
.reg_next:
    inc r12d
    jmp .reg_lp
.reg_done:
    test r14,r14
    jz .err2
    ; Reserve usable VRAM starting at max(best_base, 64 MiB), 2 MiB aligned
    mov rax,0x04000000
    cmp r13,rax
    cmova rax,r13
    add rax,0x1fffff
    and rax,-0x200000
    mov [m2_vram_base],rax
    mov [m2_vram_cur],rax
    lea rax,[r13+r14]
    and rax,-0x200000
    mov [m2_vram_limit],rax

    ; === Step 2: Query CE fault method buffer size (0x20802a08) + PERF_BOOST_2X ===
    mov dword [m2_params],0
    mov edi,[m2_static_sum+24]          ; hInternalClient
    mov esi,[m2_static_sum+40]          ; hInternalSubdevice
    mov edx,M2_CTRL_CE_MTHDBUF_SIZE
    lea rcx,[m2_params]
    mov r8d,4
    call m2_rm_control
    test eax,eax
    jz .err3
    mov eax,[m2_params]
    test eax,eax
    jnz .mbuf_nz
    mov eax,0x5000
.mbuf_nz:
    cmp eax,131072
    ja .err3
    mov [m2_mthdbuf_size],eax
    show32 k_m2_mbuf,eax
    call nl

    ; PERF_BOOST_2X (flags=0x52, duration=3600s -> lock P0 max clocks!)
    lea rdi,[m2_rpc_body]
    mov esi,[m2_static_sum+24]
    mov edx,[m2_static_sum+40]
    mov ecx,0x52
    mov r8d,3600
    call perf_boost
    lea rdi,[m2_rpc_body]
    mov esi,48
    mov edx,RPC_CONTROL
    call m2_rpc_call
    ; Don't fail hard if boost returns non-zero on passthru, just log OK if succeeded
    test eax,eax
    jz .skip_boost_log
    cmp dword [gsp_rx_wire+48+12],0
    jne .skip_boost_log
    say k_m2_boost
.skip_boost_log:

    ; === Step 3: Allocate RM Client / Device / Subdevice / VASpace / ChGrp / CtxShare ===
    ; 3a. NV01_ROOT_CLIENT (0x41)
    mov dword [m2_params],M2_H_CLIENT
    mov edi,M2_H_CLIENT
    mov esi,M2_H_CLIENT
    mov edx,M2_H_CLIENT
    mov ecx,M2_NV01_ROOT_CLIENT
    lea r8,[m2_params]
    mov r9d,4
    call m2_rm_alloc
    test eax,eax
    jz .err4

    ; 3b. NV01_DEVICE_0 (0x80, 56B NV0080_ALLOC_PARAMETERS)
    lea rdi,[m2_params]
    mov rcx,56
    call m2_zero
    mov edi,M2_H_CLIENT
    mov esi,M2_H_CLIENT
    mov edx,M2_H_DEVICE
    mov ecx,M2_NV01_DEVICE_0
    lea r8,[m2_params]
    mov r9d,56
    call m2_rm_alloc
    test eax,eax
    jz .err5

    ; 3c. NV20_SUBDEVICE_0 (0x2080, 4B NV2080_ALLOC_PARAMETERS)
    mov dword [m2_params],0
    mov edi,M2_H_CLIENT
    mov esi,M2_H_DEVICE
    mov edx,M2_H_SUBDEV
    mov ecx,M2_NV20_SUBDEVICE_0
    lea r8,[m2_params]
    mov r9d,4
    call m2_rm_alloc
    test eax,eax
    jz .err6

    ; 3d. FERMI_VASPACE_A (0x90F1, 56B, externally-owned 49-bit VA)
    lea rdi,[m2_params]
    mov rcx,56
    call m2_zero
    mov dword [m2_params+4],0x08        ; NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED
    mov rax,0x0001fffffb000000
    mov [m2_params+8],rax               ; vaSize
    mov qword [m2_params+40],0x1000     ; vaBase
    mov edi,M2_H_CLIENT
    mov esi,M2_H_DEVICE
    mov edx,M2_H_VASPACE
    mov ecx,M2_FERMI_VASPACE_A
    lea r8,[m2_params]
    mov r9d,56
    call m2_rm_alloc
    test eax,eax
    jz .err7

    ; === Step 4: Initialize Ampere GMMU v2 Page Tables + SET_PAGE_DIRECTORY ===
    ; (MUST happen BEFORE FERMI_CONTEXT_SHARE_A for externally-owned VA spaces!)
    lea rax,[m2_gmmu_arena]
    mov [m2_gmmu_ctx+0],rax             ; cpu_base
    mov [m2_gmmu_ctx+8],rax             ; dma_base (identity-mapped!)
    mov qword [m2_gmmu_ctx+16],512      ; 512 pages = 2 MiB capacity
    mov qword [m2_gmmu_ctx+24],0
    mov qword [m2_gmmu_ctx+32],2        ; table aperture = COHERENT_SYSMEM
    mov qword [m2_gmmu_ctx+40],1        ; pointer policy = UVM volatile
    lea rdi,[m2_gmmu_ctx]
    call gmmu_init
    test eax,eax
    jz .err10

    ; Map all M2 control buffers into GPU VA (coherent sysmem aperture=2, vol=1)
    mov rdi,M2_VA_GPFIFO_COMP
    lea rsi,[m2_gpfifo_comp]
    mov edx,8                           ; 32 KiB
    mov ecx,2
    mov r8d,1
    call m2_map_pages_4k
    test eax,eax
    jz .err10

    mov rdi,M2_VA_GPFIFO_COPY
    lea rsi,[m2_gpfifo_copy]
    mov edx,8                           ; 32 KiB
    mov ecx,2
    mov r8d,1
    call m2_map_pages_4k
    test eax,eax
    jz .err10

    mov rdi,M2_VA_PB
    lea rsi,[m2_pb_buf]
    mov edx,16                          ; 64 KiB
    mov ecx,2
    mov r8d,1
    call m2_map_pages_4k
    test eax,eax
    jz .err10

    mov rdi,M2_VA_QMD
    lea rsi,[m2_qmd_buf]
    mov edx,16                          ; 64 KiB
    mov ecx,2
    mov r8d,1
    call m2_map_pages_4k
    test eax,eax
    jz .err10

    mov rdi,M2_VA_CODE
    lea rsi,[m2_code_buf]
    mov edx,16                          ; 64 KiB
    mov ecx,2
    mov r8d,1
    call m2_map_pages_4k
    test eax,eax
    jz .err10

    mov rdi,M2_VA_LMEM
    lea rsi,[m2_lmem_buf]
    mov edx,16                          ; 64 KiB
    mov ecx,2
    mov r8d,1
    call m2_map_pages_4k
    test eax,eax
    jz .err10

    ; Map 2 MiB of REAL GDDR6X VRAM at M2_VA_SMOKE_VRAM (aperture=0 VIDMEM, vol=0)!
    mov rdi,M2_VA_SMOKE_VRAM
    mov rsi,[m2_vram_cur]
    add qword [m2_vram_cur],0x200000
    mov edx,1                           ; 1 x 2 MiB huge page
    xor ecx,ecx                         ; aperture = 0 (VIDEO_MEMORY!)
    xor r8d,r8d                         ; vol = 0 (GPU L2 cacheable!)
    call m2_map_pages_2m
    test eax,eax
    jz .err10
    mfence

    ; Bind PD3 root to M2_H_VASPACE via RPC_SET_PD (54)!
    ; packed input for set_page_directory: [hClient, hDevice, pasid, physAddr(u64), numEntries(u32), hVASpace(u32)]
    lea rsi,[m2_params]
    mov dword [rsi+0],M2_H_CLIENT
    mov dword [rsi+4],M2_H_DEVICE
    mov dword [rsi+8],0
    lea rax,[m2_gmmu_arena]
    mov [rsi+12],rax
    mov dword [rsi+20],4                ; 4 entries for 49-bit Ampere PD3
    mov dword [rsi+24],M2_H_VASPACE
    lea rdi,[m2_rpc_body]
    call set_page_directory
    ; Set APERTURE_SYSMEM_COH (bit 0) alongside ALL_CHANNELS_TRUE (bit 3 = 8) => flags = 9!
    or dword [m2_rpc_body+28],1
    lea rdi,[m2_rpc_body]
    mov esi,SET_PD_BYTES
    mov edx,RPC_SET_PD
    call m2_rpc_call
    test eax,eax
    jz .err11

    show64 k_m2_pdok,[m2_gmmu_ctx+8]
    call nl

    ; 3e. KEPLER_CHANNEL_GROUP_A (0xA06C, 20B, engineType=GRAPHICS)
    lea rdi,[m2_params]
    mov rcx,20
    call m2_zero
    mov dword [m2_params+12],1          ; ENGINE_TYPE_GRAPHICS
    mov edi,M2_H_CLIENT
    mov esi,M2_H_DEVICE
    mov edx,M2_H_CHGRP
    mov ecx,M2_KEPLER_CHANNEL_GROUP_A
    lea r8,[m2_params]
    mov r9d,20
    call m2_rm_alloc
    test eax,eax
    jz .err8

    ; 3f. FERMI_CONTEXT_SHARE_A (0x9067, 12B)
    lea rdi,[m2_params]
    mov rcx,12
    call m2_zero
    mov dword [m2_params+0],M2_H_VASPACE
    mov dword [m2_params+4],0           ; SYNC (subctx 0 - required for first-boot GR golden ctx!)
    mov edi,M2_H_CLIENT
    mov esi,M2_H_CHGRP
    mov edx,M2_H_CTXSHARE
    mov ecx,M2_FERMI_CONTEXT_SHARE_A
    lea r8,[m2_params]
    mov r9d,12
    call m2_rm_alloc
    test eax,eax
    jz .err9

    say k_m2_rmok

    ; === Step 5: Allocate Compute + Copy GPFIFO channels + 0xC7C0 + 0xC7B5 ===
    ; 5a. Compute channel (cid=0)
    mov rdi,M2_VA_GPFIFO_COMP
    lea rsi,[m2_inst_comp]
    lea rdx,[m2_userd_comp]
    xor ecx,ecx                         ; cid = 0
    call m2_build_chan_params
    mov edi,M2_H_CLIENT
    mov esi,M2_H_CHGRP
    mov edx,M2_H_CH_COMP
    mov ecx,M2_AMPERE_CHANNEL_GPFIFO_A
    lea r8,[m2_params]
    mov r9d,376
    call m2_rm_alloc
    test eax,eax
    jz .err12

    ; 5b. Attach AMPERE_COMPUTE_B (0xC7C0) + AMPERE_B (0xC797 3D for first-boot golden GR ctx!)
    mov edi,M2_H_CLIENT
    mov esi,M2_H_CH_COMP
    mov edx,M2_H_OBJ_COMP
    mov ecx,M2_COMPUTE_CLASS
    xor r8d,r8d
    xor r9d,r9d
    call m2_rm_alloc
    test eax,eax
    jz .err13

    mov edi,M2_H_CLIENT
    mov esi,M2_H_CH_COMP
    mov edx,0x42000009                  ; M2_H_OBJ_3D
    mov ecx,M2_3D_CLASS                 ; AMPERE_B / ADA_A (3D)
    xor r8d,r8d
    xor r9d,r9d
    call m2_rm_alloc
    test eax,eax
    jz .err13

    ; 5c. Get Compute work submit token
    mov dword [m2_params],-1
    mov edi,M2_H_CLIENT
    mov esi,M2_H_CH_COMP
    mov edx,M2_CTRL_GET_WORK_SUBMIT_TOKEN
    lea rcx,[m2_params]
    mov r8d,4
    call m2_rm_control
    test eax,eax
    jz .err14
    mov eax,[m2_params]
    mov [m2_tok_comp],eax

    ; 5e. Attach AMPERE_DMA_COPY_B (0xC7B5 / GRCE) directly to Compute channel (subc 4)!
    mov edi,M2_H_CLIENT
    mov esi,M2_H_CH_COMP
    mov edx,M2_H_OBJ_COPY
    mov ecx,M2_AMPERE_DMA_COPY_B
    xor r8d,r8d
    xor r9d,r9d
    call m2_rm_alloc
    test eax,eax
    jz .err16
    mov eax,[m2_tok_comp]
    mov [m2_tok_copy],eax

    ; 5f2. Query GR context buffer sizes (0x20800a32) & promote GR ctx buffers (AFTER all TSG channels exist!)
    lea rdi,[m2_grctx_info]
    mov rcx,1664
    call m2_zero
    mov edi,[m2_static_sum+24]          ; hInternalClient
    mov esi,[m2_static_sum+40]          ; hInternalSubdevice
    mov edx,M2_CTRL_GR_CTX_BUF_INFO
    lea rcx,[m2_grctx_info]
    mov r8d,1664
    call m2_rm_control
    test eax,eax
    jz .err13

    ; Build NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS (560B) in m2_params for ALL GR ctx buffers
    lea rdi,[m2_params]
    mov rcx,560
    call m2_zero
    mov dword [m2_params+0],1           ; engineType = GRAPHICS (GR0)
    mov dword [m2_params+12],M2_H_CLIENT ; hChanClient
    mov dword [m2_params+16],M2_H_CHGRP ; hObject = Channel Group (binds BOTH Compute + Copy/GRCE channels!)

    mov r12,0x0000001800000000          ; GPU VA cursor (16 MiB stride = naturally size-aligned!)
    xor r13d,r13d                       ; entryCount
    lea r14,[m2_params+48]              ; &promoteEntry[0]
    lea r15,[m2_grctx_mem]              ; 100% zeroed coherent sysmem cursor!

    ; Macro: M2_ADD_GRBUF bufId, engIdx, bInit, extraBytes
    %macro M2_ADD_GRBUF 4
        mov eax,[m2_grctx_info+(%2)*8]  ; exact size in bytes
        test eax,eax
        jz %%skip
        cmp eax,-1
        je %%skip
        mov rbp,rax                     ; exact size for PROMOTE_CTX (GSP computes header = size - 0x40600!)
        lea rbx,[rax+(%4)]              ; mapped size with headroom AFTER size so FECS never walks off end!
    %ifdef GPU_TARGET_AD10X
        %if %1 == 0
            ; AD102 FECS fails the first GR context load (CTXSW mailbox0=2, mailbox6=0x15)
            ; unless MAIN is promoted the way kernel RM does it:
            ; ALIGN_UP(size, 4K) + 4K * 64 per-subcontext headers.
            add rbp,4095
            and rbp,-4096
            add rbp,0x40000
        %endif
        lea rax,[r15+rbx+4095]
        and rax,-4096
        lea rcx,[m2_grctx_mem+M2_GRCTX_MEM_BYTES]
        cmp rax,rcx
        ja .err13                       ; GR ctx buffers exceed the coherent sysmem arena
    %endif
        lea rdx,[rbx+4095]
        shr rdx,12                      ; num 4K pages
        ; Map zeroed coherent sysmem at r15 into GMMU v2 at r12 (aperture=2 COH_SYS, vol=1)
        mov rdi,r12
        mov rsi,r15
        mov ecx,2                       ; COH_SYS
        mov r8d,1                       ; vol=1
        call m2_map_pages_4k
        test eax,eax
        jz .err13
        ; Fill NV2080_CTRL_GPU_PROMOTE_CTX_BUFFER_ENTRY (32B)
        %if %3
            mov [r14+0],r15             ; gpuPhysAddr (zeroed coherent sysmem)
            mov [r14+16],rbp            ; EXACT reported size (NOT padded!)
            mov dword [r14+24],5        ; physAttr = COH_SYS(1) | GPU_CACHEABLE_NO(4)
            mov byte [r14+30],1         ; bInitialize = 1
        %else
            mov qword [r14+0],0
            mov qword [r14+16],0
            mov dword [r14+24],0
            mov byte [r14+30],0         ; bInitialize = 0 (global CB/pool: bind VA only)
        %endif
        mov [r14+8],r12                 ; gpuVirtAddr (mapped 4K VA)
        mov word [r14+28],%1            ; bufferId
        mov byte [r14+31],0             ; bNonmapped = 0
        add r14,32
        inc r13d
        lea rax,[rbx+4095]
        and rax,-4096
        add r15,rax
    %ifdef GPU_TARGET_AD10X
        add rax,0xffffff                ; a fixed 16 MiB stride would overlap the ~34 MiB
        and rax,-0x1000000              ; ATTRIBUTE_CB: advance by the mapped size
        add r12,rax                     ; rounded up to 16 MiB
    %else
        add r12,0x1000000               ; +16 MiB stride (size-aligned for ATTRIBUTE_CB!)
    %endif
    %%skip:
    %endmacro

    ; Put all secondary/global buffers FIRST and MAIN (0) LAST so PATCH/PRIV_MAP/CBs
    ; are already initialized & bound before MAIN triggers FECS context load!
    M2_ADD_GRBUF 2,  0x10, 1, 0x10000   ; PATCH
    M2_ADD_GRBUF 3,  0x11, 0, 0x10000   ; BUFFER_BUNDLE_CB
    M2_ADD_GRBUF 4,  0x12, 0, 0x10000   ; PAGEPOOL
    M2_ADD_GRBUF 5,  0x13, 0, 0x10000   ; ATTRIBUTE_CB
    M2_ADD_GRBUF 6,  0x14, 0, 0x10000   ; RTV_CB_GLOBAL
    M2_ADD_GRBUF 7,  0x15, 0, 0x10000   ; GFXP_POOL
    M2_ADD_GRBUF 8,  0x16, 1, 0x10000   ; GFXP_CTRL_BLK
    M2_ADD_GRBUF 9,  0x17, 1, 0x10000   ; FECS_EVENT
    M2_ADD_GRBUF 10, 0x18, 1, 0x10000   ; PRIV_ACCESS_MAP
    M2_ADD_GRBUF 11, 0x18, 1, 0x10000   ; UNRESTRICTED_PRIV_ACCESS_MAP
    M2_ADD_GRBUF 0,  0x00, 1, 0x200000  ; MAIN (LAST! +2 MiB headroom for FECS golden image!)

    mov [m2_params+40],r13d             ; entryCount
    call m2_tlb_invalidate
    test eax,eax
    jz .err12
    ; Single-pass PROMOTE_CTX via RPC_CONTROL (76): init zeroed sysmem PA + bind VA!
    mov edi,M2_H_CLIENT
    mov esi,M2_H_SUBDEV
    mov edx,M2_CTRL_GPU_PROMOTE_CTX
    lea rcx,[m2_params]
    mov r8d,560
    call m2_rm_control
    test eax,eax
    jz .err14

    ; 5g. Schedule channel group (bEnable=1, 3 bytes)
    mov dword [m2_params],1
    mov edi,M2_H_CLIENT
    mov esi,M2_H_CHGRP
    mov edx,M2_CTRL_GPFIFO_SCHEDULE
    lea rcx,[m2_params]
    mov r8d,3
    call m2_rm_control
    test eax,eax
    jz .err18

    ; 5h. Invalidate GPU MMU TLB so all GMMU mappings are live!
    call m2_tlb_invalidate
    test eax,eax
    jz .err19

    show32 k_m2_chok,[m2_tok_comp]
    show32 k_m2_tkcp,[m2_tok_copy]
    call nl

    ; === Step 6: Initialize Compute subc 1 (0xC7C0) & Copy subc 4 (0xC7B5) ===
    mov qword [m2_comp_put],0
    mov qword [m2_copy_put],0
    mov qword [m2_sem_seq],0
    mov qword [m2_pb_buf+0x8000],0

    ; 6a-pre. Test bare subc-0 semaphore release first (no GR/Compute yet!)
    lea r8,[m2_pb_buf]
    mov r9,M2_VA_PB+0x8000
    inc qword [m2_sem_seq]
    mov r10,[m2_sem_seq]
    xor ecx,ecx
    mov dword [r8+rcx*4],M2_NVM_HDR(0, M2_NVC56F_SEM_ADDR_LO, 5)
    inc ecx
    mov [r8+rcx*4],r9d
    inc ecx
    mov rax,r9
    shr rax,32
    mov [r8+rcx*4],eax
    inc ecx
    mov [r8+rcx*4],r10d
    inc ecx
    mov rax,r10
    shr rax,32
    mov [r8+rcx*4],eax
    inc ecx
    mov dword [r8+rcx*4],0x01000001     ; RELEASE 64-bit, NO WFI!
    inc ecx
    mov rdi,M2_VA_PB
    mov rsi,rcx
    call m2_submit_comp
    lea rdi,[m2_pb_buf+0x8000]
    mov rsi,r10
    call m2_wait_u64
    test eax,eax
    jz .err19

    ; 6a. Compute subc 1 init pushbuffer
    lea r8,[m2_pb_buf]
    mov r9,M2_VA_PB+0x8000
    inc qword [m2_sem_seq]
    mov r10,[m2_sem_seq]
    xor ecx,ecx

    mov dword [r8+rcx*4],M2_NVM_HDR(1, M2_NVC7C0_SET_OBJECT, 1)
    inc ecx
    mov dword [r8+rcx*4],M2_COMPUTE_CLASS
    inc ecx

    mov dword [r8+rcx*4],M2_NVM_HDR(1, M2_NVC7C0_SET_LMEM_WIN_A, 2)
    inc ecx
    mov rax,M2_GPU_LOCAL_MEM_WINDOW
    shr rax,32
    mov [r8+rcx*4],eax
    inc ecx
    mov dword [r8+rcx*4],(M2_GPU_LOCAL_MEM_WINDOW & 0xffffffff)
    inc ecx

    mov dword [r8+rcx*4],M2_NVM_HDR(1, M2_NVC7C0_SET_SHMEM_WIN_A, 2)
    inc ecx
    mov rax,M2_GPU_SHARED_MEM_WINDOW
    shr rax,32
    mov [r8+rcx*4],eax
    inc ecx
    mov dword [r8+rcx*4],(M2_GPU_SHARED_MEM_WINDOW & 0xffffffff)
    inc ecx

    mov dword [r8+rcx*4],M2_NVM_HDR(1, M2_NVC7C0_SET_LMEM_A, 2)
    inc ecx
    mov rax,M2_VA_LMEM
    shr rax,32
    mov [r8+rcx*4],eax
    inc ecx
    mov dword [r8+rcx*4],(M2_VA_LMEM & 0xffffffff)
    inc ecx

    mov dword [r8+rcx*4],M2_NVM_HDR(1, M2_NVC7C0_SET_LMEM_NT_A, 3)
    inc ecx
    mov dword [r8+rcx*4],0
    inc ecx
    mov dword [r8+rcx*4],0x40000
    inc ecx
    mov dword [r8+rcx*4],0xff
    inc ecx

    mov dword [r8+rcx*4],M2_NVM_HDR(0, M2_NVC56F_SEM_ADDR_LO, 5)
    inc ecx
    mov [r8+rcx*4],r9d
    inc ecx
    mov rax,r9
    shr rax,32
    mov [r8+rcx*4],eax
    inc ecx
    mov [r8+rcx*4],r10d
    inc ecx
    mov rax,r10
    shr rax,32
    mov [r8+rcx*4],eax
    inc ecx
    mov dword [r8+rcx*4],M2_NVC56F_SEM_EXEC_REL64
    inc ecx

    mov dword [r8+rcx*4],M2_NVM_HDR(0, M2_NVC56F_NON_STALL_INTR, 1)
    inc ecx
    mov dword [r8+rcx*4],0
    inc ecx

    mov rdi,M2_VA_PB
    mov rsi,rcx
    call m2_submit_comp

    lea rdi,[m2_pb_buf+0x8000]
    mov rsi,r10
    call m2_wait_u64
    test eax,eax
    jz .err20

    ; 6b. Copy subc 4 init pushbuffer
    lea r8,[m2_pb_buf]
    mov r9,M2_VA_PB+0x8000
    inc qword [m2_sem_seq]
    mov r10,[m2_sem_seq]
    xor ecx,ecx

    mov dword [r8+rcx*4],M2_NVM_HDR(4, M2_NVC7C0_SET_OBJECT, 1)
    inc ecx
    mov dword [r8+rcx*4],M2_AMPERE_DMA_COPY_B
    inc ecx

    mov dword [r8+rcx*4],M2_NVM_HDR(0, M2_NVC56F_SEM_ADDR_LO, 5)
    inc ecx
    mov [r8+rcx*4],r9d
    inc ecx
    mov rax,r9
    shr rax,32
    mov [r8+rcx*4],eax
    inc ecx
    mov [r8+rcx*4],r10d
    inc ecx
    mov rax,r10
    shr rax,32
    mov [r8+rcx*4],eax
    inc ecx
    mov dword [r8+rcx*4],M2_NVC56F_SEM_EXEC_REL64
    inc ecx

    mov dword [r8+rcx*4],M2_NVM_HDR(0, M2_NVC56F_NON_STALL_INTR, 1)
    inc ecx
    mov dword [r8+rcx*4],0
    inc ecx

    mov rdi,M2_VA_PB
    mov rsi,rcx
    call m2_submit_copy

    lea rdi,[m2_pb_buf+0x8000]
    mov rsi,r10
    call m2_wait_u64
    test eax,eax
    jz .err21

    say k_m2_subok

    ; === Step 7: Launch 256-thread Hand-Assembled SM86 SASS Kernel on REAL RTX 3090! ===
    ; Copy SM86 SASS machine code into m2_code_buf (mapped at M2_VA_CODE)
    lea rdi,[m2_code_buf]
    lea rsi,[m2_sass_hello]
    mov ecx,M2_SASS_HELLO_SIZE
    rep movsb
    sfence

    ; Build QMDv03_00 at m2_qmd_buf+0, cbuf0 at m2_qmd_buf+0x100
    lea rdi,[m2_qmd_buf]
    mov rsi,M2_VA_CODE
    mov edx,M2_SASS_HELLO_SIZE
    mov rcx,M2_VA_QMD+0x100             ; cbuf0 GPU VA
    lea r10,[m2_qmd_buf+0x100]          ; cbuf0 CPU ptr
    mov r8d,16                          ; regs = 16
    mov r9d,0x400                       ; shmem = 1 KiB
    call m2_fill_qmd_base

    ; Grid=(1,1,1), Block=(256,1,1)
    lea r13,[m2_qmd_buf]
    mov dword [r13+12*4],1
    mov dword [r13+18*4],(256<<16)|0x30

    ; Kernel args: cbuf0[0x160] = M2_VA_SMOKE_VRAM (real GDDR6X!), cbuf0[0x168] = 0x1000
    mov rax,M2_VA_SMOKE_VRAM
    mov [r13+0x100+0x160],rax
    mov dword [r13+0x100+0x168],0x1000

    ; QMD RELEASE0 semaphore at M2_VA_QMD + 0x2000 -> writes 0xCAFEBABE12345678
    mov qword [r13+0x2000],0
    mov rax,M2_VA_QMD+0x2000
    mov [r13+24*4],eax
    shr rax,32
    and eax,0xff
    or eax,M2_QMD_REL0_FLAGS_64B
    mov [r13+25*4],eax
    mov dword [r13+26*4],0x12345678
    mov dword [r13+27*4],0xcafebabe

    ; Compute pushbuffer at m2_pb_buf
    lea r8,[m2_pb_buf]
    xor ecx,ecx
    mov dword [r8+rcx*4],M2_NVM_HDR(1, M2_NVC7C0_INV_CACHES_NO_WFI, 1)
    inc ecx
    mov dword [r8+rcx*4],M2_NVC7C0_INV_ALL_CACHES
    inc ecx
    mov dword [r8+rcx*4],M2_NVM_HDR(1, M2_NVC7C0_SEND_PCAS_A, 1)
    inc ecx
    mov rax,M2_VA_QMD
    shr rax,8
    mov [r8+rcx*4],eax
    inc ecx
    mov dword [r8+rcx*4],M2_NVM_HDR(1, M2_NVC7C0_SEND_PCAS2_B, 1)
    inc ecx
    mov dword [r8+rcx*4],M2_NVC7C0_PCAS_PREFETCH_SCHED
    inc ecx

    say k_m2_sass

    mov rdi,M2_VA_PB
    mov esi,6
    call m2_submit_comp

    lea rdi,[m2_qmd_buf+0x2000]
    mov rsi,0xcafebabe12345678
    call m2_wait_u64
    test eax,eax
    jz .err22

    say k_m2_semok

    ; Clear out_host at m2_qmd_buf + 0x3000, then DMA 1024B from GDDR6X -> Sysmem!
    lea rdi,[m2_qmd_buf+0x3000]
    mov rcx,1024
    call m2_zero
    mov rdi,M2_VA_QMD+0x3000            ; dst = sysmem
    mov rsi,M2_VA_SMOKE_VRAM            ; src = real GDDR6X VRAM!
    mov rdx,1024                        ; 256 * 4 bytes
    call m2_dma_copy
    test eax,eax
    jz .err23

    ; Verify all 256/256 GPU threads: out[tid] == tid * 3 + 0x1000!
    lea r8,[m2_qmd_buf+0x3000]
    xor ecx,ecx
.v_lp:
    cmp ecx,256
    jae .pass
    mov eax,[r8+rcx*4]
    lea edx,[rcx+rcx*2+0x1000]
    cmp eax,edx
    jne .mis
    inc ecx
    jmp .v_lp

.mis:
    push rdx
    push rax
    show32 k_m2_mis,ecx
    pop rax
    show32 k_m2_got,eax
    pop rdx
    show32 k_m2_exp,edx
    call nl
    jmp .err24

.pass:
    show32 k_m2_pass,[r8]
    show32 k_m2_o255,[r8+255*4]
    call nl
    mov eax,1
    jmp .out

%macro M2_ERR 1
.err%1:
    show32 k_m2_fail,%1
    show32 k_m2_res,[m2_userd_comp+M2_USERD_GPGET]
    show32 k_m2_rmst,[m2_userd_comp+0x44]
    mov r12,[gpu_bar0]
    show32 k_m1_sq2,[r12+0x100e60]
    show32 k_gsp_rv,[r12+0x111388]
    call nl
    xor eax,eax
    jmp .out
%endmacro
M2_ERR 1
M2_ERR 2
M2_ERR 3
M2_ERR 4
M2_ERR 5
M2_ERR 6
M2_ERR 7
M2_ERR 8
M2_ERR 9
M2_ERR 10
M2_ERR 11
M2_ERR 12
M2_ERR 13
M2_ERR 14
M2_ERR 15
M2_ERR 16
M2_ERR 17
M2_ERR 18
M2_ERR 19
M2_ERR 20
M2_ERR 21
M2_ERR 22
M2_ERR 23
M2_ERR 24

.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
