; eh_sim: QEMU proof of the GB20x engine HAL (drivers/nvidia_gb20x/gb20x_eh.inc)
; without a GPU. Never a hardware image (no NVIDIA device is touched: the
; PciIo it allocates through is QEMU's edu device, 1234:11e8).
;
; It stands in for [bm-gsp]'s M2 with an arena holding PD4/PD3/PD2/PD1 at the
; bmb_m2.inc offsets and an m2_submit that queues the GPFIFO entry, and for
; the GPU with a model that a 1 ms UEFI timer event runs while the CPU spins:
; per-channel FIFO order, at most a few entries per tick, so submits run
; ahead of completion as on hardware. The model walks the HAL's MMU v3
; entries bit for bit (PDE 0x14, 4 KB sysmem PTE 0x60D in the PD0 small half,
; 2 MB video PTE 0x601 in the PD0 low qword) into the edu-mapped pool or a
; RAM stand-in for FB, runs host MEM_OP / semaphore methods and copy-engine
; LAUNCH_DMA, and flags: a GPFIFO deeper than 32 entries, a slot rewritten
; before the GPU read it, any VA through new tables used before that
; channel's TLB invalidate, a malformed MEM_OP.
;
; Cases (one PASS/FAIL line each, then "EHSIM PASS n/n"):
;  1 eh_init: carve from synthetic static info, pool, every mapping
;  2 eh_alloc: VRAM page size + alignment, CPU-mapped small -> pool, big -> 0
;  3 upload 40 MB + 4093 B through a 16 MB staging buffer, read back, compare
;  4 the bytes sit in the FB stand-in at the carved FB offset
;  5 300 back-to-back submits: ring depth <= 32, every slot intact
;  6 one MEM_OP per channel, PDB = our PD4, before any new-table access
;  7 AVX2 + FMA + F16C enabled
;  8 eh_gpu_init: local memory and SET_OBJECTs as nvrm.asm steps 13-15
;  9 lost copy-engine work: the wait runs out, eh_guard returns -1, fault 1
; Build: make ehsim (QEMU: tests/bmb_qemu.py build/ehsim/boot.iso LOG --edu).

%include "efi_header.inc"
%include "../kernels/sm86/dense/nvrm_consts.inc"

%define ST_CON_OUT 64
%define ST_RUNTIME_SERVICES 88
%define ST_BOOT_SERVICES 96
%define RT_RESET_SYSTEM 104
%define BS_ALLOCATE_PAGES 40
%define BS_CREATE_EVENT 80
%define BS_SET_TIMER 88
%define BS_CLOSE_EVENT 112
%define BS_HANDLE_PROTOCOL 152
%define BS_STALL 248
%define BS_SET_WATCHDOG_TIMER 256
%define BS_LOCATE_HANDLE_BUFFER 312
%define CON_OUT_OUTPUT_STRING 8
%define BY_PROTOCOL 2
%define PCI_IO_PCI_READ 48
%define PCI_IO_MAP 72
%define PCI_IO_UNMAP 80
%define PCI_IO_ALLOCATE_BUFFER 88
%define PCI_IO_FREE_BUFFER 96
%define ATTR_MEMORY_CACHED 0x0800
%define OP_BUS_MASTER_COMMON_BUFFER 2
%define ALLOCATE_ANY_PAGES 0
%define EFI_BOOT_SERVICES_DATA 4
%define EVT_TIMER_NOTIFY 0x80000200
%define TPL_CALLBACK 8
%define EDU_ID 0x11e81234
%define WIDE_CHARS 160

%define UP_BYTES ((40 << 20) + 4093)
%define EH_WAIT_MS 2000                 ; case 9 runs out in 2 s

; rax = firmware function, remaining arguments in SysV order (up to six).
efi_call:
    push rbp
    mov rbp,rsp
    and rsp,-16
    sub rsp,48
    mov [rsp+32],r8
    mov [rsp+40],r9
    mov r9,rcx
    mov r8,rdx
    mov rdx,rsi
    mov rcx,rdi
    call rax
    leave
    ret
%macro boot_call 1
    mov rax,[bs]
    mov rax,[rax+%1]
    call efi_call
%endmacro
%macro say 1
    lea rdi,[rel %1]
    call puts
%endmacro

; watchdog(edi = code): 120 s, as bmb.asm.
watchdog:
    mov esi,edi
    add esi,0x10000
    mov edi,120
    xor edx,edx
    xor ecx,ecx
    boot_call BS_SET_WATCHDOG_TIMER
    ; Model a firmware implementation using all six volatile XMM registers.
    pxor xmm0,xmm0
    pxor xmm1,xmm1
    pxor xmm2,xmm2
    pxor xmm3,xmm3
    pxor xmm4,xmm4
    pxor xmm5,xmm5
    inc dword [wd_calls]
    ret

%include "drivers/nvidia_ga10x/r610_structs.inc"
%include "tests/eh_simgpu.inc"
%include "drivers/nvidia_ga10x/r610_rpc.asm"
%include "drivers/nvidia_gb20x/gb20x_eh.inc"

; ---------------------------------------------------------------------------
entry:
    push rbx
    push rbp
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    cld
    mov [image_handle],rcx
    mov [sys_table],rdx
    mov rax,[rdx+ST_CON_OUT]
    mov [con_out],rax
    mov rax,[rdx+ST_BOOT_SERVICES]
    mov [bs],rax
    say k_banner
    lea rax,[entry]
    cmp [data_page],rax
    jne .end
    mov edi,0x45480001
    call watchdog
    mov dword [eh_wd_code],0x45480002
    call eh_cpu_avx
    test eax,eax
    jnz .cpu_ok
    say k_cpu_missing
    jmp .end
.cpu_ok:
    call find_edu
    test eax,eax
    jz .end
    call sim_setup
    test eax,eax
    jz .end
    mov dword [wd_calls],0
    pcmpeqd xmm0,xmm0
    movdqa xmm1,xmm0
    movdqa xmm2,xmm0
    movdqa xmm3,xmm0
    movdqa xmm4,xmm0
    movdqa xmm5,xmm0
    call eh_wd_kick
    mov rax,-1
    call eh_wd_due
    mov qword [eh_wd_last],0
    cmp dword [wd_calls],2
    jne .wd_failed
    pand xmm0,xmm1
    pand xmm0,xmm2
    pand xmm0,xmm3
    pand xmm0,xmm4
    pand xmm0,xmm5
    pcmpeqd xmm1,xmm1
    pcmpeqb xmm0,xmm1
    pmovmskb eax,xmm0
    cmp eax,0xffff
    je .wd_ok
.wd_failed:
    say k_wd_fail
    jmp .end
.wd_ok:
    xor edi,edi
    mov esi,EFI_BOOT_SERVICES_DATA
    mov edx,(UP_BYTES + 0xfff) >> 12
    lea rcx,[src_buf]
    boot_call BS_ALLOCATE_PAGES
    test rax,rax
    js .end

    ; 1 eh_init
    call eh_init
    mov ebx,eax
    test eax,eax
    jz .c1
    mov rax,[eh_vram_base]
    cmp rax,0x4000000
    jne .c1f
    cmp qword [eh_vram_limit],SIM_FB
    jne .c1f
    mov rax,[eh_pool_dev]
    cmp rax,[eh_raw_dev]
    jb .c1f
    lea rdx,[rax+EH_POOL]
    mov rcx,M2_VBASE
    cmp rdx,rcx                         ; pool strictly below 4 GB (PD1[8])
    ja .c1f
    cmp qword [m2_tbytes],SIM_INIT_TBYTES + 0x1000
    jne .c1f                            ; 1 VRAM PD0 added in M2_TWIN
    mov rdi,[sim_vram]
    add rdi,SIM_TBASE + A_PD1
    mov rax,SIM_TBASE + A_RPD0 + M2_PDE_VID
    cmp [rdi+8*M2_PD1_SRV],rax          ; PD1[8] preserved
    jne .c1f
    mov rax,SIM_TBASE + A_PD0 + M2_PDE_VID
    cmp [rdi+8*M2_PD1_ARENA],rax        ; PD1[129] preserved
    jne .c1f
    jmp .c1
.c1f:
    xor ebx,ebx
.c1:
    mov edi,1
    lea rsi,[k_c1]
    mov edx,ebx
    call verdict
    test ebx,ebx
    jz .summary
    call sim_start

    ; 2 eh_alloc
    mov ebx,1
    mov rdi,42 << 20
    xor esi,esi
    call eh_alloc
    mov [va_big],rax
    mov rdx,EH_VRAM_VA + 0x4000000
    cmp rax,rdx
    jne .c2f
    mov edi,3000
    xor esi,esi
    call eh_alloc
    mov rdx,EH_VRAM_VA + 0x4000000 + (42 << 20)
    cmp rax,rdx                         ; 4 KB pages after a 2 MB-page block
    jne .c2f
    mov edi,0x1000
    mov esi,6
    call eh_alloc                       ; CPU | LOW_VA: pool
    cmp rax,[eh_pool_dev]
    jb .c2f
    mov rdi,633495552
    mov esi,18                          ; CPU | WC weights ask: refused
    call eh_alloc
    test rax,rax
    jnz .c2f
    mov edi,0x1000000
    mov esi,1 | 2 | 8 | 16
    call eh_alloc
    mov [stage],rax
    test rax,rax
    jz .c2f
    mov edi,0x1000000
    mov esi,1 | 2 | 8
    call eh_alloc
    mov [stage2],rax
    test rax,rax
    jnz .c2
.c2f:
    xor ebx,ebx
.c2:
    mov edi,2
    lea rsi,[k_c2]
    mov edx,ebx
    call verdict

    ; 3 upload + read back through the stage
    lea rdi,[up_run]
    xor esi,esi
    call eh_guard
    mov ebx,eax
    cmp eax,1
    je .c3
    xor ebx,ebx
.c3:
    mov edi,3
    lea rsi,[k_c3]
    mov edx,ebx
    call verdict

    ; 4 the bytes in the FB stand-in at FB offset 64 MB
    mov ebx,1
    mov rsi,[sim_vram]
    add rsi,0x4000000
    mov rdi,[src_buf]
    mov rcx,UP_BYTES
    repe cmpsb
    je .c4
    xor ebx,ebx
.c4:
    mov edi,4
    lea rsi,[k_c4]
    mov edx,ebx
    call verdict

    ; 5 300 submits back to back, then wait for the last
    lea rdi,[burst_run]
    xor esi,esi
    call eh_guard
    mov ebx,eax
    cmp eax,1
    jne .c5f
    test dword [sim_err],ERR_DEPTH | ERR_SLOT
    jnz .c5f
    cmp qword [sim_maxdepth],16
    jae .c5
.c5f:
    xor ebx,ebx
.c5:
    mov edi,5
    lea rsi,[k_c5]
    mov edx,ebx
    call verdict
    say k_depth
    mov rax,[sim_maxdepth]
    mov ecx,4
    call print_hex
    say k_crlf

    ; 6 MEM_OP
    mov ebx,1
    cmp dword [sim_memops],1
    jne .c6f
    cmp dword [sim_memops+4],1
    jne .c6f
    test dword [sim_err],ERR_TLB | ERR_MEMOP | ERR_WALK | ERR_METHOD
    jz .c6
.c6f:
    xor ebx,ebx
.c6:
    mov edi,6
    lea rsi,[k_c6]
    mov edx,ebx
    call verdict

    ; 7 Exercise the instructions after the entry check.
    mov ebx,1
    vpxor ymm0,ymm0,ymm0
    vpaddd ymm0,ymm0,ymm0
    vfmadd132ps ymm0,ymm0,ymm0
    vzeroupper
    mov dword [half4],0x3c003c00        ; 1.0h x 2
    vcvtph2ps xmm0,[half4]
    vmovd eax,xmm0
    cmp eax,0x3f800000
    je .c7
    xor ebx,ebx
.c7:
    mov edi,7
    lea rsi,[k_c7]
    mov edx,ebx
    call verdict

    ; 8 eh_gpu_init: local memory + both SET_OBJECTs, as nvrm.asm steps 13-15
    lea rdi,[eh_gpu_init]
    xor esi,esi
    call eh_guard
    mov ebx,eax
    cmp eax,1
    jne .c8f
    cmp dword [sim_obj+4],EH_CL_COMPUTE
    jne .c8f
    cmp dword [sim_obj+16],EH_CL_DMA
    jne .c8f
    mov rax,[sim_lmem]
    cmp rax,[eh_lmem]
    jne .c8f
    mov rdx,EH_VRAM_VA
    cmp rax,rdx
    ja .c8g
.c8f:
    xor ebx,ebx
.c8g:
    mov edi,8
    lea rsi,[k_c8g]
    mov edx,ebx
    call verdict

    ; 9 copy engine stops: the wait runs out and eh_guard unwinds
    mov byte [sim_dead+1],1
    lea rdi,[lost_run]
    xor esi,esi
    call eh_guard
    xor ebx,ebx
    cmp rax,-1
    jne .c8
    cmp dword [eh_fault],1
    jne .c8
    mov ebx,1
.c8:
    mov edi,9
    lea rsi,[k_c8]
    mov edx,ebx
    call verdict

    mov rdi,[sim_event]
    boot_call BS_CLOSE_EVENT
    call eh_pool_free
.summary:
    say k_sum
    mov eax,[passed]
    mov ecx,1
    call print_hex
    say k_slash
    mov eax,[cases]
    mov ecx,1
    call print_hex
    say k_crlf
    say k_errs
    mov eax,[sim_err]
    mov ecx,2
    call print_hex
    say k_crlf
.end:
    mov rax,[sys_table]
    mov rax,[rax+ST_RUNTIME_SERVICES]
    mov rax,[rax+RT_RESET_SYSTEM]
    mov edi,2                           ; shutdown: QEMU exits
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call efi_call
    jmp $


; up_run: src pattern -> stage -> VRAM (16 MB chunks), VRAM -> stage2 ->
; compare. rax = 1 ok, 0 mismatch.
up_run:
    push rbx
    push r12
    push r13
    mov rdi,[src_buf]
    mov ecx,UP_BYTES
    mov eax,0x9e3779b9
.fill:
    imul eax,eax,1103515245
    add eax,12345
    mov edx,eax
    shr edx,16
    mov [rdi],dl
    inc rdi
    dec ecx
    jnz .fill
    xor r12d,r12d                       ; offset
.up:
    mov r13,UP_BYTES
    sub r13,r12
    jz .down0
    cmp r13,0x1000000
    jbe .ul
    mov r13d,0x1000000
.ul:
    mov rdi,[stage]
    mov rsi,[src_buf]
    add rsi,r12
    mov rcx,r13
    rep movsb
    sfence
    mov rdi,[va_big]
    add rdi,r12
    mov rsi,[stage]
    mov rdx,r13
    call eh_dma_copy
    add r12,r13
    jmp .up
.down0:
    xor r12d,r12d
.down:
    mov r13,UP_BYTES
    sub r13,r12
    jz .ok
    cmp r13,0x1000000
    jbe .dl
    mov r13d,0x1000000
.dl:
    mov rdi,[stage2]
    mov rsi,[va_big]
    add rsi,r12
    mov rdx,r13
    call eh_dma_copy
    mov rsi,[stage2]
    mov rdi,[src_buf]
    add rdi,r12
    mov rcx,r13
    repe cmpsb
    jne .bad
    add r12,r13
    jmp .down
.ok:
    mov eax,1
    jmp .out
.bad:
    xor eax,eax
.out:
    pop r13
    pop r12
    pop rbx
    ret

; burst_run: 300 compute submits of a semaphore release (value i + 1) with
; no wait between them; then wait for 300. rax = 1.
burst_run:
    push rbx
    push r12
    mov rbx,[stage2]                    ; 300 pushbuffers of 8 dwords, semaphore at +0x10000
    lea r12,[rbx+0x10000]
    mov qword [r12],0
    xor ecx,ecx
.lp:
    mov rdi,rcx
    shl rdi,5
    add rdi,rbx
    mov dword [rdi],NVM_HDR(0, NVC56F_SEM_ADDR_LO, 5)
    mov [rdi+4],r12d
    mov rax,r12
    shr rax,32
    mov [rdi+8],eax
    lea eax,[rcx+1]
    mov [rdi+12],eax
    mov dword [rdi+16],0
    mov dword [rdi+20],NVC56F_SEM_EXEC_REL64
    mov esi,6
    call eh_submit_compute
    inc ecx
    cmp ecx,300
    jb .lp
    mov rdi,r12
    mov esi,300
    call eh_wait_u64
    mov eax,1
    pop r12
    pop rbx
    ret

; lost_run: a copy the model never runs; eh_dma_copy's wait must run out.
lost_run:
    mov rdi,[va_big]
    mov rsi,[stage]
    mov edx,0x1000
    call eh_dma_copy
    mov eax,2                           ; never here
    ret

; verdict(edi = case, rsi = label, edx = 1 pass)
verdict:
    push rbx
    mov ebx,edx
    inc dword [cases]
    push rsi
    test ebx,ebx
    jz .f
    inc dword [passed]
    say k_pass
    jmp .n
.f:
    say k_fail
.n:
    pop rdi
    call puts
    say k_crlf
    pop rbx
    ret


puts:
    push rbx
    push rsi
    push rdi
    lea rbx,[wide]
.char:
    movzx eax,byte [rdi]
    inc rdi
    test eax,eax
    jz .last
    mov [rbx],ax
    add rbx,2
    lea rax,[wide+(WIDE_CHARS-2)*2]
    cmp rbx,rax
    jb .char
    call .flush
    jmp .char
.last:
    call .flush
    pop rdi
    pop rsi
    pop rbx
    ret
.flush:
    mov word [rbx],0
    push rdi
    mov rdi,[con_out]
    lea rsi,[wide]
    mov rax,[rdi+CON_OUT_OUTPUT_STRING]
    call efi_call
    pop rdi
    lea rbx,[wide]
    ret

; print_hex(rax, ecx = nibbles)
print_hex:
    push rdi
    push r8
    lea rdi,[digits+20]
    mov byte [rdi],0
    lea r8,[k_hex]
.d:
    dec rdi
    mov edx,eax
    and edx,15
    mov dl,[r8+rdx]
    mov [rdi],dl
    shr rax,4
    dec ecx
    jnz .d
    call puts
    pop r8
    pop rdi
    ret

align 4096, db 0
reloc_page:
    dd data_page-image,12
    dw 0xa000,0
align 4096, db 0
data_page:
    dq PREFERRED_BASE+entry-image
SIMGPU_DATA
k_wd_fail: db 'FAIL watchdog XMM preservation',13,10,0
k_banner: db 'eh_sim: GB20x engine HAL in QEMU (SIM, edu device, no GPU)',13,10,0
k_pass: db 'PASS ',0
k_fail: db 'FAIL ',0
k_c1: db '1 eh_init: carve 64-256 MB of a 256 MB FB, pool, every mapping',0
k_c2: db '2 eh_alloc: VRAM page size + alignment, small CPU ask -> pool, CPU-mapped weights -> 0',0
k_c3: db '3 upload 40 MB + 4093 B via 16 MB stage, read back, equal',0
k_c4: db '4 bytes at FB offset 64 MB of the FB stand-in',0
k_c5: db '5 300 back-to-back submits: ring <= 32 deep, slots intact',0
k_c6: db '6 one MEM_OP TLB invalidate per channel (our PD4) before new-table use; walks clean',0
k_cpu_missing: db 'EHSIM: unsupported engine CPU',13,10,0
k_c7: db '7 AVX2 + FMA + F16C on',0
k_c8g: db '8 eh_gpu_init: 32 MB VRAM local memory, compute + copy SET_OBJECT, semaphores',0
k_c8: db '9 lost copy work: wait runs out, eh_guard -1, fault 1',0
k_depth: db 'max ring depth seen: ',0
k_sum: db 'EHSIM PASS ',0
k_slash: db '/',0
k_errs: db 'sim errors: ',0
k_crlf: db 13,10,0
k_hex: db '0123456789ABCDEF'
align 512, db 0
data_end:
absolute data_end
%imacro reserve_align 1
    resb (-($-image)) & (%1-1)
%endmacro
image_handle: resq 1
sys_table: resq 1
con_out: resq 1
bs: resq 1
SIMGPU_BSS
wd_calls: resd 1
cases: resd 1
passed: resd 1
src_buf: resq 1
va_big: resq 1
stage: resq 1
stage2: resq 1
half4: resq 2
digits: resb 24
wide: resw WIDE_CHARS
EH_BSS
reserve_align 4096
virtual_end:
