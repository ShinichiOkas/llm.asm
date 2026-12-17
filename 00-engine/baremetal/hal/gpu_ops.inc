; ============================================================================
; hal/gpu_ops.inc - Bare-Metal GPU Driver HAL Contract (Pure x86-64 NASM)
;
; Every GPU driver under baremetal/drivers/<vendor_arch>/ implements this
; stable interface so the UEFI boot layer, >4GB GGUF loader, inference engine
; bridge, and 1280x800 llm.asm TUI + nvtop HUD require ZERO vendor changes.
; ============================================================================

; PCI ID table entry layout (24 bytes per supported GPU SKU, 100% PIC-safe!):
;   +0  : dd pci_dev_vendor  (e.g. 0x220410de = vendor 10DE, device 2204; 0 = end)
;   +4  : dd flags           (bit 0 = requires GSP, bit 1 = datacenter/no-display)
;   +8  : dd name_rel_off    (offset from gpu_pci_id_table to name zstr)
;   +12 : dd arch_rel_off    (offset from gpu_pci_id_table to arch zstr)
;   +16 : dd tdp_rel_off     (offset from gpu_pci_id_table to tdp zstr)
;   +20 : dd reserved
%define GPU_PCI_ENTRY_SIZE  24
%define GPU_PCI_DEV_VENDOR  0
%define GPU_PCI_FLAGS       4
%define GPU_PCI_NAME_OFF    8
%define GPU_PCI_ARCH_OFF    12
%define GPU_PCI_TDP_OFF     16

; Unified bare-metal GPU driver vtable (64 bytes, 8 function pointers)
; Each driver populates `gpu_ops_table` at init time:
;   +0  : probe_pci(eax=dev_vendor) -> rax=pci_entry_ptr (0 if unsupported)
;   +8  : init_hw()                 -> eax=1 ok / 0 fail
;   +16 : alloc(rdi=bytes, rsi=flags) -> rax=gpu_va (flags&2 = coherent CPU+GPU)
;   +24 : dma_copy(rdi=dst_va, rsi=src_va, rdx=bytes) -> eax=1 ok
;   +32 : submit_compute(rdi=pb_va, rsi=dwords)
;   +40 : wait_u64(rdi=sem_cpu_ptr, rsi=target_val) -> eax=1 ok / 0 timeout
;   +48 : fill_launch(rdi=qmd, rsi=prog_va, rdx=prog_sz, rcx=cbuf0_va, r8d=regs, r9d=shmem, r10=cbuf0_cpu)
;   +56 : query_telemetry(rdi=flags) -> updates hud_temp_c / hud_pstate_num / vram counters
%define GPU_OPS_PROBE       0
%define GPU_OPS_INIT        8
%define GPU_OPS_ALLOC       16
%define GPU_OPS_DMA_COPY    24
%define GPU_OPS_SUBMIT      32
%define GPU_OPS_WAIT_U64    40
%define GPU_OPS_FILL_LAUNCH 48
%define GPU_OPS_TELEMETRY   56

; ----------------------------------------------------------------------------
; gpu_match_pci_id(eax = (device_id<<16)|vendor_id) -> rax = entry_ptr or 0
; Walks active driver's `gpu_pci_id_table` (terminated by dword 0).
; ----------------------------------------------------------------------------
gpu_match_pci_id:
    push rbx
    lea rbx,[gpu_pci_id_table]
.lp:
    mov edx,[rbx+GPU_PCI_DEV_VENDOR]
    test edx,edx
    jz .not_found
    cmp edx,eax
    je .found
    add rbx,GPU_PCI_ENTRY_SIZE
    jmp .lp
.found:
    mov rax,rbx
    pop rbx
    ret
.not_found:
    xor eax,eax
    pop rbx
    ret
