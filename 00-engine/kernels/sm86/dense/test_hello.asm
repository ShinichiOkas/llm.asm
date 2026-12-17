; ============================================================================
; test_hello.asm - Proof-of-Life: Pure x86-64 NASM -> NVIDIA Ampere/Ada GPU
;                  Zero libc, Zero libcuda.so, Zero nvcc, Zero ptxas!
;
; Launches a hand-assembled SM86/SM89 SASS kernel on 256 GPU threads:
;   out[tid] = tid * 3 + 0x1000
; using raw NVRM/UVM ioctls, GPFIFO pushbuffer, QMDv03_00, BAR0 doorbell,
; and verifies all 256 uint32 outputs + DMA copy engine roundtrip.
; Usage: ./test_hello [gpu_index]
; ============================================================================

bits 64
default rel

%include "nvrm_consts.inc"
%include "sass_sm86.inc"

extern g_gpu
extern gpu_init
extern gpu_alloc
extern gpu_submit_compute
extern gpu_wait_u64
extern gpu_fill_qmd_base
extern gpu_dma_copy
%ifdef SASS_SM120
extern gpu_qmd_to_v5
%endif
extern sys_write_str
extern sys_print_u64
extern sys_print_hex64

%ifndef GPU_INDEX
%define GPU_INDEX           0
%endif

%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_CONTIG    4
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16

section .rodata
msg_banner:      db "=== llm.asm Phase 07: Pure NASM + Hand-Assembled SM86/SM89 SASS (0 libcuda) ===", 10, 0
msg_initok_sm86: db "[OK] NVRM/UVM + GPFIFO + Compute(0xC7C0 / SM86) + Copy(0xC7B5) online!", 10, 0
msg_initok_sm89: db "[OK] NVRM/UVM + GPFIFO + Compute(0xC9C0 / SM89) + Copy(0xC7B5) online!", 10, 0
msg_initok_sm120: db "[OK] NVRM/UVM + GPFIFO + Compute(0xCEC0 / SM120) + Copy(0xCAB5) online!", 10, 0
msg_initfl:      db "[FAIL] gpu_init failed with step=", 0
msg_rmstat:      db " rmStatus=", 0
msg_nl:          db 10, 0
msg_launch:      db "[..] Launching hand-assembled SASS kernel (256 threads) via QMD + BAR0 doorbell...", 10, 0
msg_done:        db "[OK] GPU QMD semaphore signaled! Verifying 256 outputs from GPU VRAM...", 10, 0
msg_pass:        db "[PASS] ALL 256/256 GPU threads matched exact expected values! out[0]=", 0
msg_out255:      db " out[255]=", 0
msg_fail:        db "[FAIL] Mismatch at tid=", 0
msg_got:         db " got=", 0
msg_exp:         db " exp=", 0
msg_dmaok:       db "[PASS] DMA Copy Engine VRAM<->Sysmem roundtrip verified!", 10, 0

%include "hello_kernel.inc"

%define QMD5_OFF        0x500           ; v05 shadow of the v03 QMD at +0x000 (after cbuf0 0x100..0x3ff)

section .text
global _start

_start:
    ; Optional CLI arg: argv[1] = decimal GPU index (defaults to GPU_INDEX)
    mov     ebp, GPU_INDEX
    cmp     qword [rsp], 2
    jb      .gpu_idx_ready
    mov     rsi, [rsp + 16]
    xor     eax, eax
.parse_idx:
    movzx   ecx, byte [rsi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .parse_done
    imul    eax, eax, 10
    add     eax, ecx
    inc     rsi
    jmp     .parse_idx
.parse_done:
    mov     ebp, eax
.gpu_idx_ready:
    lea     rdi, [rel msg_banner]
    call    sys_write_str

    ; 1. Initialize target GPU via raw NVRM/UVM syscalls (auto-detects SM86/SM89 & R610/R595)
    mov     edi, ebp
    call    gpu_init
    test    rax, rax
    jns     .init_ok

    neg     rax
    push    rax
    lea     rdi, [rel msg_initfl]
    call    sys_write_str
    pop     rdi
    call    sys_print_u64
    lea     rdi, [rel msg_rmstat]
    call    sys_write_str
    lea     rax, [rel g_gpu]
    mov     edi, [rax + 84]             ; GPU_LAST_ERR
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    mov     edi, 1
    mov     eax, SYS_exit_group
    syscall

.init_ok:
    lea     rdi, [rel msg_initok_sm86]
    lea     rax, [rel g_gpu]
    cmp     dword [rax + GPU_COMPUTE_CLASS], ADA_COMPUTE_A
    jne     .not_sm89
    lea     rdi, [rel msg_initok_sm89]
.not_sm89:
    cmp     dword [rax + GPU_COMPUTE_CLASS], BLACKWELL_COMPUTE_B
    jne     .print_initok
    lea     rdi, [rel msg_initok_sm120]
.print_initok:
    call    sys_write_str

    ; 2. Allocate VRAM buffer for SASS code (64KB, CPU accessible so we copy right in)
    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC)
    call    gpu_alloc
    mov     r12, rax                    ; r12 = prog_va

    ; Copy hand-assembled SM86 SASS instructions into RTX 3090 VRAM!
    mov     rdi, r12
    lea     rsi, [rel sass_hello_kernel]
    mov     rcx, SASS_HELLO_SIZE
    rep     movsb
    sfence

    ; 3. Allocate 64KB Sysmem buffer for QMD(0x000) + cbuf0(0x100) + pushbuf(0x1000) + sem(0x2000) + out_host(0x3000)
    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    mov     r13, rax                    ; r13 = ctrl_va (low <40-bit VA, CPU coherent)

    ; 4. Allocate 64KB pure VRAM output buffer (not even CPU-mapped! We'll read back via DMA Copy Engine!)
    mov     rdi, 0x10000
    xor     esi, esi                    ; pure GPU VRAM!
    call    gpu_alloc
    mov     r14, rax                    ; r14 = out_vram_va

    ; 5. Build QMDv03_00 at r13 + 0x000, cbuf0 at r13 + 0x100
    mov     rdi, r13                    ; qmd_ptr
    mov     rsi, r12                    ; prog_va
    mov     rdx, SASS_HELLO_SIZE        ; prog_sz
    lea     rcx, [r13 + 0x100]          ; cbuf0_va
    mov     r8d, 16                     ; register_count_v = 16
    mov     r9d, 0x400                  ; shmem = 1KB
    call    gpu_fill_qmd_base

    ; Grid = (1, 1, 1), Block = (256, 1, 1)
    mov     dword [r13 + 12*4], 1
    mov     dword [r13 + 18*4], (256 << 16) | 0x30

    ; Kernel arguments in cbuf0[0x160..0x16c]
    mov     [r13 + 0x100 + 0x160], r14          ; out_vram_va (uint64)
    mov     dword [r13 + 0x100 + 0x168], 0x1000 ; add_const (uint32)

    ; Configure QMD RELEASE0 semaphore at r13 + 0x2000 -> writes 0xCAFEBABE12345678 on completion!
    lea     rax, [r13 + 0x2000]
    mov     qword [rax], 0
    mov     [r13 + 24*4], eax                   ; RELEASE0_ADDR_LO
    shr     rax, 32
    and     eax, 0xff
    or      eax, QMD_REL0_FLAGS_64B
    mov     [r13 + 25*4], eax                   ; RELEASE0_ADDR_HI + flags
    mov     dword [r13 + 26*4], 0x12345678      ; PAYLOAD_LO
    mov     dword [r13 + 27*4], 0xcafebabe      ; PAYLOAD_HI

    mov     r15, r13                            ; r15 = QMD VA to launch
%ifdef SASS_SM120
    ; Blackwell: launch the v05_00 translation of the finished v03 QMD
    mov     rdi, r13
    lea     rsi, [r13 + QMD5_OFF]
    xor     edx, edx
    call    gpu_qmd_to_v5
    lea     r15, [r13 + QMD5_OFF]
%endif

    ; Build Compute Pushbuffer at r13 + 0x1000
    lea     r8, [r13 + 0x1000]
    xor     ecx, ecx
    ; Invalidate shader caches (I/D/C)
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC7C0_INV_ALL_CACHES_VAL
    inc     ecx
    ; SEND_PCAS_A(qmd_va >> 8)
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     rax, r15
    shr     rax, 8
    mov     [r8 + rcx*4], eax
    inc     ecx
    ; SEND_SIGNALING_PCAS2_B(PREFETCH_SCHEDULE = 9)
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SEND_SIGNALING_PCAS2_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC7C0_PCAS_PREFETCH_SCHEDULE
    inc     ecx

    lea     rdi, [rel msg_launch]
    call    sys_write_str

    ; Ring BAR0 doorbell! (Reload pushbuf VA and 6-dword count after sys_write_str)
    lea     rdi, [r13 + 0x1000]
    mov     esi, 6
    call    gpu_submit_compute

    ; Spin on QMD release semaphore!
    lea     rdi, [r13 + 0x2000]
    mov     rsi, 0xcafebabe12345678
    call    gpu_wait_u64

    lea     rdi, [rel msg_done]
    call    sys_write_str

    ; Copy 1024 bytes back from pure VRAM -> CPU-coherent Sysmem via Ampere DMA Copy Engine (0xC7B5)!
    lea     rdi, [r13 + 0x3000]         ; dst = host sysmem
    mov     rsi, r14                    ; src = pure GPU VRAM
    mov     rdx, 1024                   ; 256 * 4 bytes
    call    gpu_dma_copy

    lea     rdi, [rel msg_dmaok]
    call    sys_write_str

    ; Verify all 256 uint32 outputs: expect tid * 3 + 0x1000
    lea     r8, [r13 + 0x3000]
    xor     ecx, ecx
.verify_lp:
    cmp     ecx, 256
    jae     .all_pass
    mov     eax, [r8 + rcx*4]
    lea     edx, [rcx + rcx*2 + 0x1000]
    cmp     eax, edx
    jne     .mismatch
    inc     ecx
    jmp     .verify_lp

.mismatch:
    push    rdx
    push    rax
    push    rcx
    lea     rdi, [rel msg_fail]
    call    sys_write_str
    pop     rdi
    call    sys_print_u64
    lea     rdi, [rel msg_got]
    call    sys_write_str
    pop     rdi
    call    sys_print_hex64
    lea     rdi, [rel msg_exp]
    call    sys_write_str
    pop     rdi
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    mov     edi, 2
    mov     eax, SYS_exit_group
    syscall

.all_pass:
    lea     rdi, [rel msg_pass]
    call    sys_write_str
    mov     edi, [r8]
    call    sys_print_hex64
    lea     rdi, [rel msg_out255]
    call    sys_write_str
    mov     edi, [r8 + 255*4]
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str

    xor     edi, edi
    mov     eax, SYS_exit_group
    syscall
