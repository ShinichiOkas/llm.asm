; Firmware configuration-table pointers are trusted physical addresses.
sum8:
    xor eax,eax
.loop:
    add al,[rdi]
    inc rdi
    dec ecx
    jnz .loop
    ret
check_sdt:
    test rsi,rsi
    jz fail
    mov ecx,[rsi+4]
    cmp ecx,36
    jb fail
    cmp ecx,0x1000000
    ja fail
    mov rdi,rsi
    add rdi,rcx
    jc fail
    mov rdi,rsi
    call sum8
    test al,al
    jnz fail
    ret

discover_acpi:
    mov rax,[system_table]
    mov rbx,[rax+104]
    mov r12,[rax+112]
.find:
    test rbx,rbx
    jz fail
    mov rax,[acpi_guid]
    cmp rax,[r12]
    jne .next
    mov rax,[acpi_guid+8]
    cmp rax,[r12+8]
    je .rsdp
.next:
    add r12,24
    dec rbx
    jmp .find
.rsdp:
    mov r12,[r12+16]
    mov rax,'RSD PTR '
    cmp [r12],rax
    jne fail
    cmp byte [r12+15],2
    jb fail
    mov rdi,r12
    mov ecx,20
    call sum8
    test al,al
    jnz fail
    mov ecx,[r12+20]
    cmp ecx,36
    jb fail
    cmp ecx,4096
    ja fail
    mov rdi,r12
    call sum8
    test al,al
    jnz fail
    mov [rsdp],r12
    mov rsi,[r12+24]
    call check_sdt
    cmp dword [rsi],'XSDT'
    jne fail
    mov [xsdt],rsi
    mov r13d,[rsi+4]
    sub r13d,36
    test r13d,7
    jnz fail
    lea r12,[rsi+36]
.table:
    test r13d,r13d
    jz .done
    mov rsi,[r12]
    test rsi,rsi
    jz .advance
    mov eax,[rsi]
    cmp eax,'MCFG'
    je .chk_used
    cmp eax,'IVRS'
    je .chk_used
    cmp eax,'DMAR'
    je .chk_used
    cmp eax,'FACP'
    jne .advance
.chk_used:
    call check_sdt
    mov eax,[rsi]
    cmp eax,'MCFG'
    jne .iommu
    mov eax,[rsi+4]
    sub eax,44
    jbe fail
    test eax,15
    jnz fail
    mov [mcfg],rsi
.iommu:
    cmp dword [rsi],'IVRS'
    jne .dmar
    mov [ivrs],rsi
.dmar:
    cmp dword [rsi],'DMAR'
    jne .fadt
    mov [dmar],rsi
.fadt:
    cmp dword [rsi],'FACP'
    jne .advance
    cmp dword [rsi+4],116
    jb fail
    cmp byte [rsi+91],4
    jne .pm1
    mov eax,[rsi+76]
    cmp eax,65535
    ja .pm1
    mov [timer_port],ax
.pm1:
    mov eax,[rsi+64]
    cmp eax,65535
    ja fail
    mov [pm1a],ax
    mov eax,[rsi+68]
    mov [pm1b],ax
    mov eax,[rsi+40]
    cmp dword [rsi+4],148
    jb .dsdt
    mov rdx,[rsi+140]
    test rdx,rdx
    cmovnz rax,rdx
.dsdt:
    mov rsi,rax
    call check_sdt
    cmp dword [rsi],'DSDT'
    jne fail
    mov ecx,[rsi+4]
    lea rdi,[rsi+36]
    lea r8,[rsi+rcx]
.s5:
    lea rax,[rdi+18]
    cmp rax,r8
    ja .advance
    cmp dword [rdi],'_S5_'
    jne .skip
    cmp byte [rdi+4],0x12
    jne .skip
    cmp byte [rdi-1],8
    je .package
    cmp word [rdi-2],0x5c08
    jne .skip
.package:
    movzx eax,byte [rdi+5]
    shr eax,6
    lea rsi,[rdi+rax+6]
    cmp byte [rsi],2
    jb .skip
    inc rsi
    call aml_small
    jc .skip
    mov [slp_a],al
    call aml_small
    jc .skip
    mov [slp_b],al
    mov byte [have_s5],1
    jmp .advance
.skip:
    inc rdi
    jmp .s5
.advance:
    add r12,8
    sub r13d,8
    jmp .table
.done:
    cmp qword [mcfg],0
    je fail
    ret
aml_small:
    lodsb
    cmp al,0x0a
    jne .valid
    lodsb
.valid:
    cmp al,7
    ja .bad
    clc
    ret
.bad:
    stc
    ret

; Validate ECAM apertures and enumerate every function pre-exit.
scan_pci:
    mov rsi,[mcfg]
    mov r12d,[rsi+4]
    add r12,rsi
    lea r13,[rsi+44]
.window:
    mov r15,[r13]
    test r15,0xfffff
    jnz fail
    movzx r14d,byte [r13+10]
    cmp r14b,[r13+11]
    ja fail
    movzx eax,byte [r13+11]
    inc eax
    shl rax,20
    add rax,r15
    jc fail
.bus:
    mov eax,r14d
    shl rax,20
    lea rsi,[r15+rax]
    xor ebx,ebx
.function:
    cmp word [rsi],-1
    je .skip
    cmp dword [pci_count],512
    jae fail
    mov eax,[pci_count]
    inc dword [pci_count]
    shl rax,6
    lea rdi,[pci_list]
    add rdi,rax
    mov eax,[rsi]
    mov [rdi+4],eax
    call gpu_match_pci_id
    test rax,rax
    jz .chk_nic
    inc dword [ga102_count]
    cmp qword [gpu_ecam],0
    jne .chk_nic
    mov [gpu_ecam],rsi
    mov [gpu_pci_record],rdi
.chk_nic:
    mov eax,[rdi+4]
    call net_match_pci_id
    test rax,rax
    jz .chk_xhci
    mov r8,[net_pci_record]
    test r8,r8
    jz .select_nic
    ; Keep the first Intel NIC if both drivers have a PCI candidate.
    cmp word [r8+4],0x10ec
    jne .chk_xhci
    cmp word [rdi+4],0x8086
    jne .chk_xhci
.select_nic:
    mov [net_ecam],rsi
    mov [net_pci_record],rdi
.chk_xhci:
    ; Detect PCI USB xHCI host controllers (class 0x0C, subclass 0x03, progIF 0x30)
    mov eax,[rsi+8]
    shr eax,8
    cmp eax,0x0c0330
    jne .record
    mov eax,[xhci_count]
    cmp eax,2
    jae .record
    lea r10,[xhci_ecam]
    mov [r10+rax*8],rsi
    ; Read 64-bit BAR0 for xHCI MMIO registers
    mov r8d,[rsi+16]
    mov r9d,r8d
    and r8d,-16
    and r9d,6
    cmp r9d,4
    jne .xhci_b32
    mov r9d,[rsi+20]
    shl r9,32
    or r8,r9
.xhci_b32:
    lea r10,[xhci_bar0]
    mov [r10+rax*8],r8
    inc dword [xhci_count]
.record:
    mov ax,[r13+8]
    mov [rdi+2],ax
    mov [rdi+1],r14b
    mov [rdi],bl
    movzx ecx,byte [rsi+14]
    and ecx,127
    mov edx,6
    test ecx,ecx
    jz .bars
    mov edx,2
    cmp ecx,1
    je .bars
    jmp .skip
.bars:
    xor ecx,ecx
.bar:
    mov eax,[rsi+rcx*4+16]
    test al,1
    jz .memory
    and eax,-4
    jmp .save
.memory:
    mov r8d,eax
    and eax,-16
    and r8d,6
    cmp r8d,4
    jne .save
    lea r8d,[rcx+1]
    cmp r8d,edx
    jae .skip
    mov r8d,[rsi+rcx*4+20]
    shl r8,32
    or rax,r8
    mov [rdi+8+rcx*8],rax
    inc ecx
    xor eax,eax
.save:
    mov [rdi+8+rcx*8],rax
    inc ecx
    cmp ecx,edx
    jb .bar
.skip:
    add rsi,4096
    inc ebx
    cmp ebx,256
    jb .function
    inc r14d
    movzx eax,byte [r13+11]
    cmp r14d,eax
    jbe .bus
    add r13,16
    cmp r13,r12
    jb .window
    ret

report_pci:
    lea r12,[pci_list]
    mov r13d,[pci_count]
    lea r15,[bar_lengths]
.loop:
    test r13d,r13d
    jz .done
    say k_bdf
    mov eax,[r12]
    call hex
    say k_id
    mov eax,[r12+4]
    call hex
    xor r14d,r14d
.bar:
    mov rax,[r12+8+r14*8]
    test rax,rax
    jz .next
    say k_bar
    mov rax,r14
    call hex
    mov al,'='
    call emit
    mov rax,[r12+8+r14*8]
    call hex
    cmp qword [r15+8+r14*8],0
    je .next
    say k_size
    mov rax,[r15+8+r14*8]
    call hex
.next:
    inc r14d
    cmp r14d,6
    jb .bar
    call nl
    add r12,64
    add r15,64
    dec r13d
    jmp .loop
.done:
    field k_ga102,[ga102_count]
    jmp nl
report_acpi:
    field k_rsdp,[rsdp]
    field k_xsdt,[xsdt]
    field k_mcfg,[mcfg]
    field k_dmar,[dmar]
    field k_ivrs,[ivrs]
    jmp nl

; Associate assigned, non-destructively queried BAR lengths with the ECAM scan.
; Memory descriptors must identify the same aperture as the PCI config BAR.
read_bar_resources:
    mov edi,2                   ; ByProtocol
    lea rsi,[pci_io_guid]
    xor edx,edx
    lea rcx,[handle_count]
    lea r8,[pci_handles]
    boot_call 312
    checked
    xor ebp,ebp
.handle:
    cmp rbp,[handle_count]
    jae .done
    mov rax,[pci_handles]
    mov rdi,[rax+rbp*8]
    lea rsi,[pci_io_guid]
    lea rdx,[protocol]
    boot_call 152
    checked
    mov rdi,[protocol]
    lea rsi,[pci_location]
    lea rdx,[pci_location+8]
    lea rcx,[pci_location+16]
    lea r8,[pci_location+24]
    mov rax,[rdi+112]
    call efi_call
    checked
    mov eax,[pci_location]
    shl eax,16
    mov edx,[pci_location+8]
    shl edx,8
    or eax,edx
    mov edx,[pci_location+16]
    shl edx,3
    or eax,edx
    or eax,[pci_location+24]
    lea r12,[pci_list]
    lea r13,[bar_lengths]
    mov ecx,[pci_count]
.search:
    test ecx,ecx
    jz .next_handle
    cmp eax,[r12]
    je .found
    add r12,64
    add r13,64
    dec ecx
    jmp .search
.found:
    xor ebx,ebx
.bar:
    mov r14,[r12+8+rbx*8]
    test r14,r14
    jz .next_bar
    mov rdi,[protocol]
    mov esi,ebx
    xor edx,edx
    lea rcx,[resources]
    mov rax,[rdi+128]
    call efi_call
    test rax,rax
    js .next_bar
    mov rsi,[resources]
    cmp byte [rsi],0x8a
    jne .release
    cmp word [rsi+1],43
    jb .release
    cmp byte [rsi+3],0          ; ACPI address space type Memory
    jne .release
    mov rax,[rsi+14]
    cmp rax,r14
    jne .release
    mov rdx,[rsi+38]
    test rdx,rdx
    jz .release
    mov rcx,rdx
    add rcx,rax
    jc fail
    mov [r13+8+rbx*8],rdx
    mov rdi,rax
    shr rdi,32
    jz .gop
    mov [high_assigned],rax
.gop:
    mov rdi,[fb]
    cmp rdi,rax
    jb .release
    add rdi,[fb_size]
    jc fail
    cmp rdi,rcx
    ja .release
    mov eax,[r12]
    mov [gop_owner],rax
.release:
    mov rdi,[resources]
    boot_call 72
    checked
.next_bar:
    inc ebx
    cmp ebx,6
    jb .bar
.next_handle:
    inc rbp
    jmp .handle
.done:
    mov rdi,[pci_handles]
    boot_call 72
    checked
    ret
