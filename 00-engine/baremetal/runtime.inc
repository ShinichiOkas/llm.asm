install_descriptors:
    lea rax,[gdt]
    mov [gdtr+2],rax
    lgdt [gdtr]
    push qword 8
    lea rax,[.cs]
    push rax
    retfq
.cs:
    mov eax,16
    mov ds,ax
    mov es,ax
    mov ss,ax
    lea rax,[tss]
    mov word [gdt+24],103
    mov [gdt+26],ax
    shr rax,16
    mov [gdt+28],al
    mov byte [gdt+29],0x89
    mov [gdt+31],ah
    shr rax,16
    mov [gdt+32],eax
    lea rax,[exception_top]
    mov [tss+36],rax
    mov word [tss+102],104
    mov eax,24
    ltr ax
    lea rdi,[idt]
    mov [idtr+2],rdi
    lea rsi,[vectors]
    mov ecx,256
.gate:
    mov rax,rsi
    mov [rdi],ax
    mov word [rdi+2],8
    mov word [rdi+4],0x8e01
    shr rax,16
    mov [rdi+6],ax
    shr rax,16
    mov [rdi+8],eax
    add rdi,16
    add rsi,16
    loop .gate
    lidt [idtr]
    ret
align 16
vectors:
%assign V 0
%rep 256
%if V!=8 && V!=10 && V!=11 && V!=12 && V!=13 && V!=14 && V!=17 && V!=21 && V!=29 && V!=30
    push byte 0
%endif
    push strict dword V
    jmp near exception
    align 16, db 0x90
%assign V V+1
%endrep
exception:
    cld
    push rax
    push rcx
    push rdx
    push rdi
    push rsi
    push rbx
    mov bl,[draw_enabled]
    mov byte [draw_enabled],0
    field k_vector,[rsp+48]
    field k_rip,[rsp+64]
    field k_cs,[rsp+72]
    field k_flags,[rsp+80]
    say k_cr2
    mov rax,cr2
    call hex
    field k_error,[rsp+56]
    call nl
    cmp qword [rsp+48],3
    jne halt
    mov [draw_enabled],bl
    pop rbx
    pop rsi
    pop rdi
    pop rdx
    pop rcx
    pop rax
    add rsp,16
    iretq

setup_cpu:
    mov eax,1
    cpuid
    bt edx,16
    jnc fail
%ifdef GPU_TARGET_POLARIS
    ; The Polaris driver needs no AVX: Skylake Pentium/Celeron (no XSAVE/AVX)
    ; get plain SSE (CR4.OSFXSR|OSXMMEXCPT) instead of failing.
    mov r8d,ecx
    mov rax,cr0
    and al,0xf3
    or al,2
    mov cr0,rax
    mov rax,cr4
    or eax,(1<<9)|(1<<10)
    mov cr4,rax
    bt r8d,26
    jnc .sse_only
    bt r8d,28
    jnc .sse_only
    or eax,1<<18
    mov cr4,rax
%else
    bt ecx,26
    jnc fail
    bt ecx,28
    jnc fail
    mov rax,cr0
    and al,0xf3
    or al,2
    mov cr0,rax
    mov rax,cr4
    or eax,(1<<9)|(1<<10)|(1<<18)
    mov cr4,rax
%endif
    xor ecx,ecx
    xgetbv
    or eax,7
    xsetbv
    vpxor xmm0,xmm0,xmm0
    vzeroupper
.sse_only:
    ret

; Index 0 = WB, 3 = UC, 4 = WC. Use a single BSP and clear global TLBs.
install_pat:
    mov r8,cr0
    mov r9,cr4
    mov rax,r8
    bts rax,30
    btr rax,29
    mov cr0,rax
    wbinvd
    mov rax,r9
    btr rax,7
    mov cr4,rax
    mov rax,cr3
    mov cr3,rax
    mov ecx,0x277
    mov eax,0x00070406
    mov edx,0x00070401
    wrmsr
    wbinvd
    mov rax,[pt_base]
    mov cr3,rax
    mov cr0,r8
    mov cr4,r9
    ret

pt_alloc:
    mov rax,[pt_next]
    cmp rax,[pt_limit]
    jae fail
    lea rdx,[rax+4096]
    mov [pt_next],rdx
    push rdi
    push rcx
    push rax
    mov rdi,rax
    xor eax,eax
    mov ecx,512
    rep stosq
    pop rax
    pop rcx
    pop rdi
    ret
; Find or allocate the target slot in the inactive root. ESI is preserved,
; R11D selects a 12-bit or 21-bit leaf. Split an existing 2 MiB mapping if
; firmware puts a small UC/WC resource inside a previously covered interval.
pte_slot:
    mov rax,[pt_base]
    mov ecx,39
.level:
    mov rdx,rdi
    shr rdx,cl
    and edx,511
    lea rax,[rax+rdx*8]
    cmp ecx,r11d
    je .done
    mov rdx,[rax]
    test dl,1
    jz .new
    test dl,128
    jz .linked
    cmp ecx,21
    jne fail
    push rcx
    push rdi
    push rax
    mov r10,rdx
    call pt_alloc
    mov rdi,rax
    mov rax,r10
    and rax,-0x200000
    and r10d,0x101b
    bt r10d,12
    setc cl
    movzx ecx,cl
    shl ecx,7
    and r10d,0x1b
    or r10d,ecx
    or rax,r10
    mov ecx,512
.split:
    stosq
    add rax,4096
    loop .split
    lea rdx,[rdi-4096+3]
    pop rax
    mov [rax],rdx
    pop rdi
    pop rcx
    jmp .linked
.new:
    push rax
    call pt_alloc
    mov rdx,rax
    or dl,3
    pop rax
    mov [rax],rdx
.linked:
    and rdx,-4096
    mov rax,rdx
    sub ecx,9
    jmp .level
.done:
    ret
; RDI VA, RSI PA, R8 page count, R9 cache flags. Both addresses page aligned.
map_pages:
    test r8,r8
    jz .done
    mov rax,rdi
    or rax,rsi
    test eax,4095
    jnz fail
    mov rax,r8
    shr rax,35
    jnz fail
    mov rax,r8
    shl rax,12
    lea rdx,[rdi+rax]
    cmp rdx,rdi
    jbe fail
    dec rdx
    shr rdx,47
    jnz fail
    add rax,rsi
    jc fail
.next:
    mov r11d,12
    cmp r8,512
    jb .small
    mov rax,rdi
    or rax,rsi
    test eax,0x1fffff
    jnz .small
    mov r11d,21
    call pte_slot
    mov rdx,r9
    and edx,0x18
    test r9b,WC_BITS
    jz .large
    or edx,4096
.large:
    or dl,0x83
    or rdx,rsi
    mov [rax],rdx
    add rsi,0x200000
    add rdi,0x200000
    sub r8,512
    jnz .next
    ret
.small:
    call pte_slot
    mov rdx,rsi
    or rdx,r9
    or dl,3
    mov [rax],rdx
    add rsi,4096
    add rdi,4096
    dec r8
    jnz .next
.done:
    ret
build_tables:
    mov rax,[pt_base]
    mov [pt_next],rax
    add rax,0x1000000
    mov [pt_limit],rax
    call pt_alloc
    mov r12,[map_ptr]
    mov r13,[map_len]
    cmp qword [desc_size],40
    jb fail
.desc:
    cmp r13,[desc_size]
    jb .end
    mov eax,[r12]
    test eax,eax
    jz .advance
    cmp eax,11                          ; EfiMemoryMappedIO used by runtime services
    jne .not_rt_mmio                    ; (e.g. SPI flash for SetVariable): identity UC
    test byte [r12+39],0x80             ; EFI_MEMORY_RUNTIME (attribute bit 63)
    jz .advance
    mov rdi,[r12+8]
    mov rsi,rdi
    mov r8,[r12+24]
    mov r9d,UC_BITS
    jmp .map
.not_rt_mmio:
    cmp eax,10
    ja .advance
    mov rdi,[r12+8]
    mov rsi,rdi
    mov r8,[r12+24]
    xor r9d,r9d
    test byte [r12+32],8
    jnz .map
    mov r9d,UC_BITS
.map:
    call map_pages
.advance:
    add r12,[desc_size]
    sub r13,[desc_size]
    jmp .desc
.end:
    test r13,r13
    jnz fail
    ; Map firmware-assigned memory BARs UC. Small register windows may be
    ; sub-page sized, so cover every containing CPU page.
    lea r12,[pci_list]
    lea r13,[bar_lengths]
    mov r14d,[pci_count]
.device:
    test r14d,r14d
    jz .framebuffer
    xor ebx,ebx
.bar:
    mov r8,[r13+8+rbx*8]
    test r8,r8
    jz .next_bar
    mov rdi,[r12+8+rbx*8]
    add r8,rdi
    jc fail
    add r8,4095
    jc fail
    and rdi,-4096
    sub r8,rdi
    shr r8,12
    mov rsi,rdi
    mov r9d,UC_BITS
    call map_pages
.next_bar:
    inc ebx
    cmp ebx,6
    jb .bar
    add r12,64
    add r13,64
    dec r14d
    jmp .device
.framebuffer:
    ; Map MCFG ECAM base (16 MiB UC) so PCIe config access works post-ExitBootServices
    mov rsi,[mcfg]
    mov rdi,[rsi+44]
    mov rsi,rdi
    mov r8d,4096
    mov r9d,UC_BITS
    call map_pages
    ; Also ensure GPU/NIC/xHCI ECAM pages are mapped UC even on bus >= 16
    mov rdi,[gpu_ecam]
    test rdi,rdi
    jz .no_gpu_ecam
    and rdi,-4096
    mov rsi,rdi
    mov r8d,1
    mov r9d,UC_BITS
    call map_pages
.no_gpu_ecam:
    mov rdi,[net_ecam]
    test rdi,rdi
    jz .no_net_ecam
    and rdi,-4096
    mov rsi,rdi
    mov r8d,1
    mov r9d,UC_BITS
    call map_pages
.no_net_ecam:
    xor ebx,ebx
.xhci_ecam_lp:
    cmp ebx,[xhci_count]
    jae .xhci_ecam_done
    lea rax,[xhci_ecam]
    mov rdi,[rax+rbx*8]
    test rdi,rdi
    jz .xhci_ecam_nxt
    and rdi,-4096
    mov rsi,rdi
    mov r8d,1
    mov r9d,UC_BITS
    call map_pages
.xhci_ecam_nxt:
    inc ebx
    jmp .xhci_ecam_lp
.xhci_ecam_done:
%ifdef GPU_TARGET_POLARIS
    ; Polaris reaches the sysmem pool through the MC AGP aperture, which does
    ; not snoop: keep it out of the CPU caches (WC) so both sides stay coherent.
    mov rdi,[pol_sys_pa]
    test rdi,rdi
    jz .no_pol_pool
    mov rsi,rdi
    mov r8d,POL_SYSPOOL_PAGES
    mov r9d,WC_BITS
    call map_pages
.no_pol_pool:
%endif
    mov rdi,[fb]
    mov r8,[fb_size]
    add r8,rdi
    jc fail
    add r8,4095
    jc fail
    and rdi,-4096
    sub r8,rdi
    shr r8,12
    mov rsi,rdi
    mov r9d,WC_BITS
    push r8
    push rsi
    call map_pages
    pop rsi
    mov rdi,HIGH_FB
    pop r8
    call map_pages
    mov rdi,HIGH_TEST
    mov rsi,rdi
    mov r8d,0x800000           ; 32 GiB synthetic ReBAR aperture
    mov r9d,UC_BITS
%ifdef QWEN35_ENGINE
    call map_pages
    mov rdi,0x400000           ; Map 32 MiB Qwen3.5 bare-metal engine arena at fixed 0x400000
    mov rsi,[q35_arena_pa]
    mov r8d,8192
    xor r9d,r9d
    call map_pages
    ; A PLE shard loaded in pieces (q35_alloc_ple) is mapped back to back at
    ; Q35_PLE_VA. Pieces are 2 MiB aligned, so this costs only PD entries.
    push rbx
    push r12
    xor ebx,ebx
    mov r12,Q35_PLE_VA
.ple_map:
    cmp ebx,[q35_ple_nseg]
    jae .ple_mapped
    mov eax,ebx
    shl eax,4
    lea rdx,[q35_ple_segs]
    mov rsi,[rdx+rax]
    mov r8,[rdx+rax+8]
    mov rdi,r12
    add r12,r8
    add r8,4095
    shr r8,12
    xor r9d,r9d
    call map_pages
    inc ebx
    jmp .ple_map
.ple_mapped:
    pop r12
    pop rbx
    ret
%else
    jmp map_pages
%endif

; Single-owner bump allocator across EfiConventionalMemory descriptors.
init_allocator:
    mov rax,[map_ptr]
    mov [alloc_desc],rax
    add rax,[map_len]
    mov [alloc_end],rax
    ret
frame_alloc:
    mov rax,[alloc_next]
    cmp rax,[alloc_limit]
    jb .take
    mov rdx,[alloc_desc]
.search:
    cmp rdx,[alloc_end]
    jae .empty
    mov ecx,[rdx]
    mov rax,[rdx+8]
    mov r8,[rdx+24]
    add rdx,[desc_size]
    cmp ecx,7
    jne .search
    test r8,r8
    jz .search
    mov [alloc_desc],rdx
    shl r8,12
    add r8,rax
    mov [alloc_limit],r8
    test rax,rax
    jnz .take
    mov eax,4096
    mov [alloc_next],rax
    jmp frame_alloc
.take:
%ifdef QWEN35_ENGINE
    cmp rax,0x400000
    jb .q35_ok
    cmp rax,0x2400000
    jae .q35_ok
    mov rax,0x2400000
    cmp rax,[alloc_limit]
    jae .q35_skip_desc
    mov [alloc_next],rax
    jmp frame_alloc
.q35_skip_desc:
    mov rax,[alloc_limit]
    mov [alloc_next],rax
    jmp frame_alloc
.q35_ok:
%endif
    lea rdx,[rax+4096]
    mov [alloc_next],rdx
    ret
.empty:
    xor eax,eax
    ret

; Walk active CPU mappings without mutating page tables. RAX = resolved PA,
; RDX = raw hardware leaf. Missing mappings return RDX=0.
translate_cpu:
    mov rax,cr3
    and rax,-4096
    mov ecx,39
.level:
    mov rdx,rdi
    shr rdx,cl
    and edx,511
    mov rdx,[rax+rdx*8]
    test dl,1
    jz .missing
    cmp ecx,12
    je .leaf
    test dl,128
    jnz .leaf
    mov rax,rdx
    and rax,-4096
    sub ecx,9
    jmp .level
.leaf:
    mov rax,-1
    shl rax,cl
    mov rsi,rax
    and rax,rdx
    not rsi
    and rsi,rdi
    or rax,rsi
    ret
.missing:
    xor edx,edx
    ret
