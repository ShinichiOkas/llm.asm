; m3_sim.inc: M3 (dense engine blob on the GB20x engine HAL) in QEMU, on the
; HAL's GPU model (tests/eh_simgpu.inc). SIM only, never a hardware image:
; the "GPU" is QEMU's edu device plus a RAM stand-in for FB.
;
; Built into bmload.asm with -DBM_M3SIM (make m3sim): bmload fetches
; Qwen3-0.6B-Q8_0 over HTTP (slirp) into RAM, checks its sha256 and parses
; it, then m3sim_main sets up the model GPU, runs eh_init and m3_run
; (gb20x_m3.inc): blob load, the engine's real model load (gg_parse,
; tokenizer, gg_upload through the HAL's copy engine into the FB stand-in),
; the m3-ref self-test and the /v1/chat/completions server.
;
; What is real here: everything on the CPU (blob loader and fixups, the
; syscall emulator, GGUF parse, tokenizer, weight packing, prompt encoding,
; QMD building and v03 -> v05 conversion, the decode loop, HTTP), and every
; GPU-visible structure the model checks (MMU v3 walks, pushbuffers, MEM_OP,
; semaphores, copy-engine copies, QMD v05 chains and their releases).
; What is not: no shader runs, so logits and argmax are never computed; the
; token the engine reads back is whatever the state block holds (0), and
; the IDs printed are sim-only.

%define EH_WATCHDOG m3_wd
%ifndef SIM_FB
%define SIM_FB 0x7fe00000               ; 2046 MB FB stand-in (imm32-safe)
%endif
%define BS_CREATE_EVENT 80
%define BS_SET_TIMER 88
%define BS_HANDLE_PROTOCOL 152
%define BS_LOCATE_HANDLE_BUFFER 312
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

%include "../kernels/sm86/dense/nvrm_consts.inc"
%include "drivers/nvidia_ga10x/r610_structs.inc"
%include "tests/eh_simgpu.inc"
%include "drivers/nvidia_ga10x/r610_rpc.asm"
%include "drivers/nvidia_gb20x/gb20x_eh.inc"
%include "drivers/nvidia_gb20x/gb20x_m3.inc"

; m3sim_main: after load_all. Ends with one "M3SIM" summary line.
m3sim_main:
    push rbx
    cmp byte [load_all_ok],0
    je .out
    say m3s_k_banner
    mov dword [eh_wd_code],M3_WD_ENGINE
    call find_edu
    test eax,eax
    jz .out
    call sim_setup
    test eax,eax
    jz .out
    call eh_init
    test eax,eax
    jz .init_fail
    call sim_start
    lea rdi,[bm_models]
    call m3_run
    mov ebx,eax
    say m3s_k_sum
    mov eax,ebx
    call print_dec
    say m3s_k_errs
    mov eax,[sim_err]
    mov ecx,2
    call print_hex
    say m3s_k_qmds
    mov eax,[sim_qmds]
    call print_dec
%ifdef BM_M5
    say m3s_k_vqmd
    mov eax,[sim_vram_qmds]
    call print_dec
    say m3s_k_vcbuf
    mov eax,[sim_vram_cbufs]
    call print_dec
    say m3s_k_vprog
    mov eax,[sim_vram_progs]
    call print_dec
    say m3s_k_sqmd
    mov eax,[sim_sys_qmds]
    add eax,[sim_sys_cbufs]
    add eax,[sim_sys_progs]
    call print_dec
%endif
    say m3s_k_depth
    mov rax,[sim_maxdepth]
    call print_dec
    say k_crlf
    jmp .out
.init_fail:
    say m3s_k_init
    movzx eax,byte [eh_why]
    call print_dec
    say k_crlf
.out:
    pop rbx
    ret

; Adapters gb20x_m3.inc and gb20x_eh.inc call.
m3_say:
    jmp puts
m3_key_stop:
    jmp key_stop
m3_wd:                                  ; edi = code -> bmload's watchdog(s, code)
    mov esi,edi
    mov edi,WD_RUN_S
    jmp watchdog

%macro M3SIM_DATA 0
SIMGPU_DATA
M3_DATA
%ifdef BM_M5
m3s_k_banner: db 'M5SIM: qwen35-moe engine blob (VRAM-resident) on the GB20x HAL, QEMU GPU model (SIM, no shader runs)',13,10,0
m3s_k_init: db 'M5SIM eh_init failed, why ',0
m3s_k_sum: db 'M5SIM m3_run ',0
m3s_k_vqmd: db ' vram_qmd ',0
m3s_k_vcbuf: db ' vram_cbuf ',0
m3s_k_vprog: db ' vram_prog ',0
m3s_k_sqmd: db ' sys_nonvram ',0
%else
m3s_k_banner: db 'M3SIM: dense engine blob on the GB20x HAL, QEMU GPU model (SIM, no shader runs)',13,10,0
m3s_k_init: db 'M3SIM eh_init failed, why ',0
m3s_k_sum: db 'M3SIM m3_run ',0
%endif
m3s_k_errs: db ' sim errors ',0
m3s_k_qmds: db ' QMDs ',0
m3s_k_depth: db ' max ring depth ',0
%endmacro

%macro M3SIM_BSS 0
SIMGPU_BSS
EH_BSS
M3_BSS
%endmacro
