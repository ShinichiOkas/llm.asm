; BM-B GPU access: the only BAR0 read and write paths, bus-master control and
; stall helper (09-bmb-design sections 2.3 and 1.6). poll_until lives in bmb.asm.
;
; gpu_wr32 is the single MMIO write site. It checks (offset, value) against the
; read-only allow-list for this build's step and calls PciIo->Mem.Write only on
; a hit. The two flush entries (W10/W11) take no fixed value: only the matching
; half of the D11 sysmem flush page's device address passes. S2 and S3 images contain no Mem.Write call at all.

; gpu_rd32(edi = BAR0 offset) -> eax = value (0xFFFFFFFF if the read failed).
gpu_rd32:
%ifdef BMB_SIM
    jmp sim_rd32
%else
    push rdi
    mov dword [rd_value],0xffffffff
    mov ecx,edi                         ; Offset
    mov rdi,[pci_io]
    mov esi,WIDTH_UINT32
    xor edx,edx                         ; BarIndex 0
    mov r8d,1                           ; Count
    lea r9,[rd_value]
    mov rax,[rdi+PCI_IO_MEM_READ]
    call efi_call
    pop rdi
    test rax,rax
    jns .ok
    mov dword [rd_value],0xffffffff
    inc dword [rd_errors]
.ok:
    mov eax,[rd_value]
    ret
%endif

; gpu_wr32(edi = BAR0 offset, esi = value) -> eax = 1 written, 0 refused.
; Callers treat 0 as fatal.
gpu_wr32:
    push rbx
    lea rbx,[allow_list]
.scan:
    lea rax,[allow_end]
    cmp rbx,rax
    jae .deny
    cmp [rbx],edi
    jne .next
    test byte [rbx+8],ALLOW_ANY
    jnz .hit
    test byte [rbx+8],ALLOW_FLUSH_HI|ALLOW_FLUSH_LO
    jnz .flush
%if BMB_STEP >= 9
    test byte [rbx+8],ALLOW_TOKEN
    jnz .token
%endif
    cmp [rbx+4],esi
    je .hit
    jmp .next
.flush:
    ; Only the mapped D11 page: nonzero, 256-byte aligned (LO mask 0xFFFFFF00),
    ; below 2^52 (HI mask 0x000FFFFF), and value = the half this entry names.
    mov rax,[buf_dev+8*D11]
    test rax,rax
    jz .next
    test eax,0xff
    jnz .next
    mov rdx,rax
    shr rdx,52
    jnz .next
    test byte [rbx+8],ALLOW_FLUSH_HI
    jz .flush_cmp
    shr rax,32
.flush_cmp:
    cmp eax,esi
    je .hit
%if BMB_STEP >= 9
    jmp .next
.token:
    ; Only a token GSP returned for one of the two M2 channels (bmb_m2.inc).
    test esi,esi
    jz .next
    cmp esi,[m2_tok_c]
    je .hit
    cmp esi,[m2_tok_e]
    je .hit
%endif
.next:
    add rbx,ALLOW_ENTRY
    jmp .scan
.hit:
%if BMB_STEP >= 4
    inc dword [wr_count]
    mov [wr_value],esi
%ifdef BMB_SIM
    call sim_wr32
    mov eax,1
%else
    mov ecx,edi                         ; Offset
    mov rdi,[pci_io]
    mov esi,WIDTH_UINT32
    xor edx,edx                         ; BarIndex 0
    mov r8d,1                           ; Count
    lea r9,[wr_value]
    mov rax,[rdi+PCI_IO_MEM_WRITE]
    call efi_call
    shr rax,63
    xor eax,1                           ; 1 if the status was not an error
%endif
    pop rbx
    ret
%endif
.deny:
    inc dword [deny_count]
    mov [deny_off],edi
    mov [deny_val],esi
    say k_denied
    mov eax,[deny_off]
    mov ecx,6
    call print_hex
    say k_eq
    mov eax,[deny_val]
    mov ecx,8
    call print_hex
    say k_nl
    xor eax,eax
    pop rbx
    ret

; cfg_read32(edx = config offset) -> eax = dword (0xFFFFFFFF on error).
cfg_read32:
%ifdef BMB_SIM
    push rbx
    mov ebx,edx
%endif
    mov dword [cfg_value],0xffffffff
    mov rdi,[pci_io]
    mov esi,WIDTH_UINT32
    mov ecx,1
    lea r8,[cfg_value]
    mov rax,[rdi+PCI_IO_PCI_READ]
    call efi_call
    mov eax,[cfg_value]
%ifdef BMB_SIM
    mov edx,ebx
    call sim_cfg
    pop rbx
%endif
    ret

; Save the attributes firmware set (Attributes Get). Every image does this.
bm_save:
    mov rdi,[pci_io]
    mov esi,ATTR_GET
    xor edx,edx
    lea rcx,[saved_attr]
    mov rax,[rdi+PCI_IO_ATTRIBUTES]
    call efi_call
    ret

%if BMB_STEP >= 3
; Bus master on through firmware (W1): Attributes Enable BUS_MASTER.
bm_enable:
    mov rdi,[pci_io]
    mov esi,ATTR_ENABLE
    mov edx,ATTR_BUS_MASTER
    xor ecx,ecx
    mov rax,[rdi+PCI_IO_ATTRIBUTES]
    call efi_call
    ret

; Bus master back off (Attributes Disable BUS_MASTER). Set(saved 0x300) on the
; 5090's AMI firmware returned success and left the command register at 0006
; (S3 on hardware, 2026-12-06), so restore names the one bit it turns off.
bm_restore:
    mov rdi,[pci_io]
    mov esi,ATTR_DISABLE
    mov edx,ATTR_BUS_MASTER
    xor ecx,ecx
    mov rax,[rdi+PCI_IO_ATTRIBUTES]
    call efi_call
    ret
%endif

; stall_ms(edi = milliseconds)
stall_ms:
    imul edi,edi,1000
    boot_call BS_STALL
    ret
