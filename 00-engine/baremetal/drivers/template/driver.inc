; ============================================================================
; drivers/template/driver.inc - Bare-Metal GPU Driver Skeleton for Contributors
;
; Copy this directory to drivers/<vendor_arch>/ (e.g. nvidia_ad10x, nvidia_gb20x,
; amd_rdna3, intel_xe) and implement the 8 functions below + pci_ids.inc.
; See 00-engine/PORTING_GPU.md for step-by-step bring-up instructions.
; ============================================================================

; 1. PCI Device ID table (24B PIC-safe entries matching hal/gpu_ops.inc)
align 8, db 0
gpu_pci_id_table:
    ; dd ((DEVICE_ID << 16) | VENDOR_ID), flags, (name-table), (arch-table), (tdp-table), 0
    dd 0, 0, 0, 0, 0, 0

; 2. Hardware bring-up entrypoint (called after ExitBootServices + PCI scan)
;    Must initialize VRAM, GPU MMU / page tables, compute & DMA rings,
;    and set [m1_usable_fb], [m2_vram_base], [m2_vram_cur], [m2_vram_limit].
driver_init_hw:
    xor eax,eax                         ; return 1 on success
    ret

; 3. GPU memory allocator: rdi=size_bytes, rsi=flags (bit 1 = CPU+GPU coherent)
;    Returns rax = GPU VA (identity-mapped PA when flags & 2).
driver_alloc:
    xor eax,eax
    ret

; 4. GPU DMA engine copy: rdi=dst_gpu_va, rsi=src_gpu_va, rdx=size_bytes
driver_dma_copy:
    xor eax,eax
    ret

; 5. Submit compute command buffer: rdi=cmdbuf_va, rsi=num_dwords
driver_submit_compute:
    ret

; 6. Wait for 64-bit completion fence/semaphore: rdi=sem_cpu_ptr, rsi=target_val
driver_wait_u64:
    xor eax,eax
    ret

; 7. Populate hardware kernel launch descriptor (NVIDIA QMD / AMD AQL / Intel XE)
driver_fill_launch:
    ret

; 8. Query live telemetry into [hud_temp_c] (deg C) and [hud_pstate_num]
driver_query_telemetry:
    ret
