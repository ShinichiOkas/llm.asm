; ============================================================================
; drivers/amd_polaris10/polaris_hal.inc - M2c: hal/gpu_ops.inc for Polaris
;
; AMD meaning of the eight HAL entry points (pol_gpu_ops below):
;   alloc(rdi=bytes, rsi=flags)       flags & 2: WC sysmem pool, GPU VA == PA
;                                     else: VRAM MC address, 256 B aligned, in
;                                     the CPU-visible BAR0 window
;                                     (pol_hal_cpu_ptr gives its CPU address)
;   dma_copy(rdi=dst, rsi=src, rdx)   SDMA0 COPY_LINEAR, synchronous
;   submit_compute(rdi=ib_va, rsi=dw) PM4 INDIRECT_BUFFER on the MEC queue,
;                                     followed by a 64-bit RELEASE_MEM fence;
;                                     returns rax = fence value to wait for
;   wait_u64(rdi=cpu ptr, rsi=target) spin until *ptr >= target (2 s timeout).
;                                     The submit fence lives at pol_hal_fence_cpu
;   fill_launch(rdi=ib_cpu, rsi=code_va, rdx=code_bytes, rcx=kernarg_va,
;               r8d=VGPRs | SGPRs<<16, r9d=LDS bytes)
;                                     writes POL_LAUNCH_DW dwords of PM4
;                                     dispatch (block 256x1x1, grid 1x1x1);
;                                     patch the POL_LAUNCH_* dword offsets for
;                                     other shapes. Returns eax = dwords.
;   query_telemetry                   pol_query_telemetry
; ============================================================================

; Dword offsets inside a fill_launch IB (patch block / grid after filling)
POL_LAUNCH_THREADS_X equ 27             ; COMPUTE_NUM_THREAD_X/Y/Z = +27..+29
POL_LAUNCH_GRID_X    equ 35             ; DISPATCH_DIRECT dims    = +35..+37
POL_LAUNCH_DW        equ 39

POL_W_HAL_FENCE      equ POL_W_WB+0x80  ; 64-bit submit fence (VRAM)
%define PACKET3_INDIRECT_BUFFER 0x3f
%define INDIRECT_BUFFER_VALID   (1 << 23)
POL_M2C_BASE         equ 0x3000
POL_M2C_GROUPS       equ 4              ; 4 x 256 threads

; ----------------------------------------------------------------------------
; Sizes are checked against what is left before they are rounded up, so a
; huge request cannot wrap to a small one.
pol_hal_alloc:
    test esi,2
    jnz .sys
    mov rax,[m2_vram_cur]
    test rax,rax
    jz .oom
    mov rcx,[m2_vram_limit]
    sub rcx,rax                         ; bytes left
    jb .oom
    cmp rdi,rcx
    ja .oom
    lea rdx,[rdi+255]                   ; no wrap: rdi <= bytes left
    and rdx,-256
    jnz .vsz
    mov edx,256
.vsz:
    cmp rdx,rcx
    ja .oom
    add rdx,rax
    mov [m2_vram_cur],rdx
    ret
.sys:
    mov rax,[pol_sys_cur]
    test rax,rax
    jz .oom
    mov rcx,[pol_sys_end]
    sub rcx,rax                         ; bytes left
    jb .oom
    cmp rdi,rcx
    ja .oom
    lea rdx,[rdi+4095]
    and rdx,-4096
    jnz .ssz
    mov edx,4096
.ssz:
    cmp rdx,rcx
    ja .oom
    lea rcx,[rax+rdx]
    mov [pol_sys_cur],rcx
    push rdi
    push rax
    mov rdi,rax
    mov rcx,rdx
    shr rcx,3
    xor eax,eax
    rep stosq
    sfence
    pop rax
    pop rdi
    ret
.oom:
    xor eax,eax
    ret

; rdi = GPU VA from pol_hal_alloc -> rax = CPU address (0 if not CPU-visible)
pol_hal_cpu_ptr:
    mov rax,rdi
    cmp rdi,[pol_fb_mc]
    jb .out                             ; sysmem: identity
    sub rax,[pol_fb_mc]
    cmp rax,[pol_vram_bar_len]
    jae .no
    add rax,[pol_vram_bar]
.out:
    ret
.no:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; pol_hal_fill_launch - see the header. Clobbers rax, rcx, rdx, r11.
; ----------------------------------------------------------------------------
pol_hal_fill_launch:
    push rdi
    push rbx
    mov rbx,rcx                         ; kernarg VA
    ; RSRC1: VGPRS = ceil(v/4)-1, SGPRS = ceil(s/8)-1 (s = 0 -> 24)
    mov eax,r8d
    and eax,0xffff
    jnz .v
    mov eax,4
.v:
    add eax,3
    shr eax,2
    dec eax
    and eax,0x3f
    mov r11d,eax
    mov eax,r8d
    shr eax,16
    jnz .s
    mov eax,24
.s:
    add eax,7
    shr eax,3
    dec eax
    and eax,0xf
    shl eax,6
    or r11d,eax
    ; FLOAT_MODE 0xc0 (as LLVM): keep f16/f64 denormals, flush f32 ones.
    ; Q8_0 scales can be f16 subnormals; v_cvt_f32_f16 would zero them.
    or r11d,0xc0 << 12
    ; RSRC2: USER_SGPR=2, TGID_X/Y/Z_EN, LDS_SIZE in 512 B granules
    mov eax,r9d
    add eax,511
    shr eax,9
    and eax,0x1ff
    shl eax,15
    or eax,(2 << 1) | (1 << 7) | (1 << 8) | (1 << 9)
    mov r9d,eax
    SH_REG mmCOMPUTE_PGM_LO,2
    mov rax,rsi
    shr rax,8
    stosd
    shr rax,32
    stosd
    SH_REG mmCOMPUTE_PGM_RSRC1,2
    mov eax,r11d
    stosd
    mov eax,r9d
    stosd
    SH_REG mmCOMPUTE_TMPRING_SIZE,1
    PDW 0
    SH_REG mmCOMPUTE_RESOURCE_LIMITS,1
    PDW 0
    SH_REG mmCOMPUTE_STATIC_THREAD_MGMT_SE0,2
    PDW 0xffffffff
    PDW 0xffffffff
    SH_REG mmCOMPUTE_STATIC_THREAD_MGMT_SE0+3,2
    PDW 0xffffffff
    PDW 0xffffffff
    SH_REG mmCOMPUTE_START_X,6
    PDW 0
    PDW 0
    PDW 0
    PDW 256                             ; +27 NUM_THREAD_X
    PDW 1
    PDW 1
    SH_REG mmCOMPUTE_USER_DATA_0,2
    mov rax,rbx
    stosd
    shr rax,32
    stosd
    PDW PACKET3_COMPUTE(PACKET3_DISPATCH_DIRECT,3)
    PDW 1                               ; +35 grid X
    PDW 1
    PDW 1
    PDW 0x5                             ; COMPUTE_SHADER_EN | FORCE_START_AT_000
    pop rbx
    pop rdi
    mov eax,POL_LAUNCH_DW
    ret

; ----------------------------------------------------------------------------
; pol_hal_submit(rdi = IB GPU VA, rsi = IB dwords) -> rax = fence value, 0 err
; ----------------------------------------------------------------------------
pol_hal_submit:
    push rbx
    push rdi
    sfence                              ; drain WC writes of the IB / kernargs
    push r15
    mov r15,[pol_mmio]
    call pol_hdp_flush                  ; and CPU writes to VRAM through BAR0
    pop r15
    lea rbx,[pol_hal_pkt]
    ; The kernel code, kernargs and inputs may be new at old addresses:
    ; invalidate the scalar, instruction and vector caches first.
    mov dword [rbx+0],PACKET3(PACKET3_ACQUIRE_MEM,5)
    mov dword [rbx+4],CP_COHER_TCL1|CP_COHER_TC|CP_COHER_SH_KCACHE|CP_COHER_SH_ICACHE
    mov dword [rbx+8],0xffffffff        ; CP_COHER_SIZE
    mov dword [rbx+12],0xff             ; CP_COHER_SIZE_HI
    mov dword [rbx+16],0                ; CP_COHER_BASE
    mov dword [rbx+20],0                ; CP_COHER_BASE_HI
    mov dword [rbx+24],10               ; POLL_INTERVAL
    mov dword [rbx+28],PACKET3(PACKET3_INDIRECT_BUFFER,2)
    mov eax,edi
    and eax,~3
    mov [rbx+32],eax
    mov rax,rdi
    shr rax,32
    and eax,0xffff
    mov [rbx+36],eax
    mov eax,esi
    and eax,0xfffff
    or eax,INDIRECT_BUFFER_VALID        ; VMID 0
    mov [rbx+40],eax
    mov rax,[pol_hal_seq]
    inc rax
    mov [pol_hal_seq],rax
    mov dword [rbx+44],PACKET3_COMPUTE(PACKET3_RELEASE_MEM,5)
    mov dword [rbx+48],EOP_TCL1_ACTION_EN|EOP_TC_ACTION_EN|EOP_TC_WB_ACTION_EN|EVENT_TYPE(CACHE_FLUSH_AND_INV_TS_EVENT)|EVENT_INDEX(5)
    mov dword [rbx+52],DATA_SEL(2)|INT_SEL(0)
    mov rdx,[pol_work_mc]
    add rdx,POL_W_HAL_FENCE
    mov [rbx+56],edx
    shr rdx,32
    mov [rbx+60],edx
    mov [rbx+64],eax
    shr rax,32
    mov [rbx+68],eax
    mov rsi,rbx
    mov ecx,18
    call pol_submit_compute
    test eax,eax
    jz .bad
    mov rax,[pol_hal_seq]
    jmp .out
.bad:
    xor eax,eax
.out:
    pop rdi
    pop rbx
    ret

; ----------------------------------------------------------------------------
; pol_hal_wait_u64(rdi = CPU ptr, rsi = target) -> eax 1 / 0 after 2 s
; ----------------------------------------------------------------------------
pol_hal_wait_u64:
    push rbx
    push r12
    xor r12d,r12d
    push rdi
    push rsi
    call net_now_ms
    pop rsi
    pop rdi
    mov rbx,rax
.spin:
    mov rax,[rdi]
    cmp rax,rsi
    jae .ok
    pause
    inc r12d
    test r12d,0x3ff
    jnz .spin
    push rdi
    push rsi
    call net_now_ms
    pop rsi
    pop rdi
    sub rax,rbx
    cmp rax,2000
    jb .spin
    xor eax,eax
    jmp .out
.ok:
    mov eax,1
.out:
    pop r12
    pop rbx
    ret

; Fill pol_gpu_ops (hal/gpu_ops.inc layout) at run time: the image may be
; loaded away from its link address, so no absolute pointers in data.
pol_hal_publish:
    lea rax,[gpu_match_pci_id]
    mov [pol_gpu_ops+GPU_OPS_PROBE],rax
    lea rax,[pol_hal_init]
    mov [pol_gpu_ops+GPU_OPS_INIT],rax
    lea rax,[pol_hal_alloc]
    mov [pol_gpu_ops+GPU_OPS_ALLOC],rax
    lea rax,[pol_sdma_copy]
    mov [pol_gpu_ops+GPU_OPS_DMA_COPY],rax
    lea rax,[pol_hal_submit]
    mov [pol_gpu_ops+GPU_OPS_SUBMIT],rax
    lea rax,[pol_hal_wait_u64]
    mov [pol_gpu_ops+GPU_OPS_WAIT_U64],rax
    lea rax,[pol_hal_fill_launch]
    mov [pol_gpu_ops+GPU_OPS_FILL_LAUNCH],rax
    lea rax,[pol_query_telemetry]
    mov [pol_gpu_ops+GPU_OPS_TELEMETRY],rax
    ret

; init_hw: the boot-time probe already ran; report whether M2c passed.
pol_hal_init:
    movzx eax,byte [pol_hal_ready]
    ret

; ----------------------------------------------------------------------------
; pol_run_m2c (r15 = MMIO, after M2b) - the same smoke kernel, driven only
; through the HAL entry points: 4 workgroups x 256 threads, code in VRAM
; (uploaded by dma_copy), kernarg + IB + output in sysmem.
; ----------------------------------------------------------------------------
pol_run_m2c:
    push rbx
    push r12
    push r13
    push r14
    push rbp
    mov dword [pol_step],16
    call pol_hal_publish
    mov rax,[pol_sys_pa]
    add rax,0x400000                    ; past the M2b test buffers
    mov [pol_sys_cur],rax
    mov rax,[pol_sys_pa]
    add rax,POL_SYSPOOL_PAGES*4096
    mov [pol_sys_end],rax
    mov rax,[pol_work_cpu]
    mov qword [rax+POL_W_HAL_FENCE],0
    mov qword [pol_hal_seq],0
    call pol_hdp_flush

    ; code: stage in sysmem, dma_copy into VRAM
    mov edi,POL_KERNEL_SIZE
    xor esi,esi
    call pol_hal_alloc
    mov r12,rax                         ; code VA (VRAM)
    mov edi,4096
    mov esi,2
    call pol_hal_alloc
    mov r13,rax                         ; staging (sysmem)
    test r12,r12
    jz .err
    test r13,r13
    jz .err
    mov rdi,r13
    lea rsi,[pol_kernel]
    mov ecx,POL_KERNEL_SIZE
    rep movsb
    sfence
    mov rdi,r12
    mov rsi,r13
    mov edx,POL_KERNEL_SIZE
    call pol_sdma_copy
    test eax,eax
    jz .err

    ; output + kernarg + IB in sysmem
    mov dword [pol_step],17
    mov edi,POL_M2C_GROUPS*256*4
    mov esi,2
    call pol_hal_alloc
    mov r14,rax                         ; out
    mov edi,64
    mov esi,2
    call pol_hal_alloc
    mov rbp,rax                         ; kernarg
    mov edi,POL_LAUNCH_DW*4
    mov esi,2
    call pol_hal_alloc
    mov rbx,rax                         ; IB
    test r14,r14
    jz .err
    test rbp,rbp
    jz .err
    test rbx,rbx
    jz .err
    mov eax,r14d
    mov [rbp+0],eax                     ; V#.base_lo
    mov rax,r14
    shr rax,32
    mov [rbp+4],eax                     ; base_hi, stride 0
    mov dword [rbp+8],POL_M2C_GROUPS*256*4
    mov dword [rbp+12],0x00027fac
    mov dword [rbp+16],POL_M2C_BASE

    mov dword [pol_step],18
    mov rdi,rbx
    mov rsi,r12
    mov edx,POL_KERNEL_SIZE
    mov rcx,rbp
    mov r8d,4
    xor r9d,r9d
    call pol_hal_fill_launch
    mov dword [rbx+POL_LAUNCH_GRID_X*4],POL_M2C_GROUPS
    mov rdi,rbx
    mov esi,eax
    call pol_hal_submit
    test rax,rax
    jz .err
    mov dword [pol_step],19
    mov rsi,rax
    mov rdi,[pol_work_cpu]
    add rdi,POL_W_HAL_FENCE
    call pol_hal_wait_u64
    test eax,eax
    jz .tmo

    mov dword [pol_step],20
    xor ecx,ecx
.v:
    lea eax,[rcx+rcx*2+POL_M2C_BASE]
    cmp [r14+rcx*4],eax
    jne .bad
    inc ecx
    cmp ecx,POL_M2C_GROUPS*256
    jb .v
    mov byte [pol_hal_ready],1
    lea rdi,[k_pol_m2c_pass]
    mov esi,[r14+(POL_M2C_GROUPS*256-1)*4]
    call pol_field
    call nl
    mov eax,1
    jmp .out
.bad:
    mov ebx,ecx
    lea rdi,[k_pol_mis]
    mov esi,ebx
    call pol_field
    lea rdi,[k_pol_got]
    mov esi,[r14+rbx*4]
    call pol_field
    call nl
    jmp .err
.tmo:
    lea rdi,[k_pol_tmo]
    call puts
    lea rdi,[k_pol_hfence]
    mov rax,[pol_work_cpu]
    mov rsi,[rax+POL_W_HAL_FENCE]
    call pol_field
    call nl
    call pol_cp_dump
.err:
    lea rdi,[k_pol_err]
    mov esi,[pol_step]
    call pol_field
    call nl
    xor eax,eax
.out:
    pop rbp
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
