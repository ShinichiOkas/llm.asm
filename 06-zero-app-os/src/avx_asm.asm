; ============================================================================
; src/avx_asm.asm — AVX2/OSXSAVE Enable, RDTSC & CPUID Helpers
; ============================================================================
bits 64
default rel

section .text

extern idt64_ptr
extern g_apic_base

global enable_avx2_cpu
global zapp_read_tsc
global zapp_cpuid_raw
global zapp_load_idt
global isr_ipi_wake

; void enable_avx2_cpu(void)
; Safely enables SSE + OSXSAVE + AVX/AVX2 (XCR0 |= 7) if supported by CPUID.
enable_avx2_cpu:
    push rbx

    mov rax, cr0
    and rax, ~((1 << 2) | (1 << 3))     ; clear EM, TS
    or  rax, (1 << 1)                   ; set MP
    mov cr0, rax

    mov rax, cr4
    or  rax, (1 << 9) | (1 << 10)       ; OSFXSR | OSXMMEXCPT
    mov cr4, rax

    ; Check CPUID.1:ECX.XSAVE (bit 26) and AVX (bit 28)
    mov eax, 1
    xor ecx, ecx
    cpuid
    test ecx, (1 << 26)
    jz .done
    test ecx, (1 << 28)
    jz .done

    mov rax, cr4
    or  rax, (1 << 18)                  ; OSXSAVE
    mov cr4, rax

    xor ecx, ecx
    xgetbv
    or  eax, 7                          ; x87 (1) | SSE (2) | AVX (4)
    xor edx, edx
    xsetbv

.done:
    pop rbx
    ret

; uint64_t zapp_read_tsc(void)
zapp_read_tsc:
    rdtsc
    shl rdx, 32
    or  rax, rdx
    ret

; void zapp_cpuid_raw(uint32_t leaf, uint32_t subleaf, u32 *a, u32 *b, u32 *c, u32 *d)
; rdi=leaf, rsi=subleaf, rdx=*a, rcx=*b, r8=*c, r9=*d
zapp_cpuid_raw:
    push rbx
    mov r10, rdx
    mov r11, rcx
    mov eax, edi
    mov ecx, esi
    cpuid
    test r10, r10
    jz .skip_a
    mov [r10], eax
.skip_a:
    test r11, r11
    jz .skip_b
    mov [r11], ebx
.skip_b:
    test r8, r8
    jz .skip_c
    mov [r8], ecx
.skip_c:
    test r9, r9
    jz .skip_d
    mov [r9], edx
.skip_d:
    pop rbx
    ret

; void zapp_load_idt(void) — loads BSP 64-bit IDT onto an AP before sti;hlt
zapp_load_idt:
    lidt [rel idt64_ptr]
    ret

; Lightweight LAPIC Fixed IPI wake handler (vector 0x30) — preserves all regs
isr_ipi_wake:
    push rax
    mov rax, [rel g_apic_base]
    test rax, rax
    jnz .have_apic
    mov rax, 0xFEE00000
.have_apic:
    mov dword [rax + 0xB0], 0           ; LAPIC EOI
    pop rax
    iretq
