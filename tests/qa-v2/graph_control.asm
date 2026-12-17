; Diagnostic link of the original phase 08 objects on the four-card rig.
; host_device converts PCI ordinal 3 to RM ordinal 0 before calling the
; PCI-sorted transport. Restore the assigned PCI ordinal at that call only.
bits 64
section .text
extern gpu_init
global __wrap_gpu_init
__wrap_gpu_init:
    test edi, edi
    jnz .unexpected
    mov edi, 3
    jmp __real_gpu_init
.unexpected:
    mov rax, -1
    ret
extern __real_gpu_init
