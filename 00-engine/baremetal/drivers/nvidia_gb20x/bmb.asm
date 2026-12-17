; BM-B: boot GSP-RM on an RTX 5090 (GB202) from a UEFI application.
;
; Design: FSP chain of trust (COT) -> GSP-FMC -> GSP-RM, all DMA buffers in
; host memory from EFI_PCI_IO_PROTOCOL AllocateBuffer + Map. The app stays in
; boot services: no ExitBootServices, no cli/hlt, no port I/O, no PCI config
; writes (bus master only through PciIo->Attributes), no fan, clock, power,
; fuse, VBIOS, SPI or InfoROM access.
;
; One image per step (BMB_STEP), each with its own compiled-in MMIO allow-list:
;   S2  B0-B2: preflight reads, blob load and hash check, buffer build. Reads only.
;   S3  + B3: bus master on, re-read, restore, re-read. Allow-list empty.
;   S4  + B4-B6: sysmem flush page (W10, W11), COT to FSP, target-mask and
;       lockdown release (W2-W6). Ends X1.
;   S6  + B7-B9: FALCON_OS, doorbell, wait for GSP_INIT_DONE. + W7, W8. Ends X1.
;   S7  + B10-B12: unload, halt, bus master off, free, return (X2).
;   S8  + M1 between B9 and B10: RM client, device, subdevice, VAS over GSP
;       RPC, RM_CONTROL readback, free (bmb_rm.inc). No new write.
;   S9  + M2 inside M1 before the free: sysmem arena + page tables, golden and
;       user GR channels, compute + copy objects, semaphores, SM120 hello
;       kernel 256/256 (bmb_m2.inc). + W12 usermode doorbell (tokens only).
;       S9c: + W13 BAR1 block = 0 (physical) after B9 and at x1: console live.
; Exits: X0 = print, return EFI_SUCCESS, no GPU state changed; X1 = hold 60 s
; for capture, then ResetSystem(EfiResetCold); X2 = clean return after unload.
;
; Build: make bmb BMB_STEP=<2|3|4|6|7|8> [BMB_FW=610|570] (from 00-engine/baremetal).
; Test seams, never in a hardware image: BMB_SIM (simulated GB202 behind a
; QEMU PCI device), BMB_FAULT=<n> (sim fault injection), BMB_DUMP (hex dump of
; every built structure), BMB_HOLD_S (shorter holds).
;
; BMB_PROBE=1 (S6 only, bmb_probe.inc): B8 outcome as reset time, for when the
; 5090 console stops updating during B8 (15-bmb-s6r3-host-hang). From the B8
; marker line to the cold reset the app makes no ConOut call except one exit
; screen; puts/status/cls/hold divert to a 64 KiB host buffer. No BAR0 access
; from the marker on (no B9, init_fail_report without dump_gsp_state). Reset
; time after the marker line, printed as a key at B0 and again before B7:
;    20 s  GSP_INIT_DONE result 0          40 s  GSP_INIT_DONE result nonzero
;    60 s  no GSP_INIT_DONE in 10 s        80 s  other failure after B8 start
;   100 s + outcome  watchdog: CPU stuck in the exit screen (120/140/160/180)
;   240 s  watchdog: CPU stuck before B8 exit (no console, no GPU access)
; BMB_PROBE=1 at S7: the same silence from the marker through B9, B10, B11 and
; B12, with the plain S7 BAR0 reads and writes (no others). init_fail_report
; still skips dump_gsp_state. X2 ends in the cold reset too (no return to
; firmware, whose console is gone). Reset time after the marker line:
;    40 s  GSP_INIT_DONE result nonzero    60 s  no GSP_INIT_DONE in 10 s
;    80 s  other failure in B8            100 s  unload ok, GSP halted, BM off
;   120 s  unload reply result nonzero    140 s  no unload reply in 10 s
;   160 s  other failure after INIT_DONE  180 s  watchdog: stuck before exit
;   160 s + outcome  watchdog: CPU stuck in the exit screen (200 to 320)
; Plain S7 (BMB_LOG, bmb_log.inc): GSP-RM takes BAR1 during B8, so the 5090
; console is dark from GSP-RM state load until GSP is unloaded (S6r3, S6 and
; S7 probes). From the B8 LOG marker line, output goes to the same 64 KiB host
; buffer. Every way out of B8 runs B10 unload, B11 (when B10 passed) and B12 bus
; master off. Then the console is used again: the buffer is replayed page by
; page, a final screen repeats the B10-B12 lines, and a cold reset follows at
; a coded time after the marker, so the outcome still reads from the reset
; time if the console stays dark. Codes (LOG_BASE_S 260 + 20 s * PC_*):
;   300 init nonzero  320 no INIT_DONE  340 other B8 failure  360 unload ok
;   380 unload nonzero  400 no unload reply  420 other failure after INIT_DONE
;   180 watchdog: stuck before the replay; code + 160: stuck in the replay.

%include "efi_header.inc"
%ifdef BMB_MAP
[map symbols BMB_MAP]
%endif

%ifndef BMB_STEP
%define BMB_STEP 2
%endif
%if BMB_STEP != 2 && BMB_STEP != 3 && BMB_STEP != 4 && BMB_STEP != 6 && BMB_STEP != 7 && BMB_STEP != 8 && BMB_STEP != 9
%error "BMB_STEP must be 2, 3, 4, 6, 7, 8 or 9"
%endif
%ifdef BMB_PROBE
%if BMB_STEP != 6 && BMB_STEP != 7
%error "BMB_PROBE is an S6 or S7 image"
%endif
%define BMB_QUIET                       ; silent from the B8 marker (bmb_probe.inc)
%elif BMB_STEP >= 7
%define BMB_LOG                         ; RAM log from the B8 marker (bmb_log.inc)
%define BMB_QUIET
%if BMB_STEP >= 9
%define PUTS_TEE                        ; S9c: console live next to the RAM log once BAR1 is physical
%endif
%endif
%ifdef BMB_QUIET
; Outcome codes: the cold reset lands PROBE_STEP_S * code seconds after the B8
; marker line (bmb_probe.inc).
%define PC_PASS 1
%define PC_NONZERO 2
%define PC_TIMEOUT 3
%define PC_OTHER 4
%define PC_UNLOAD_OK 5                  ; S7: B10 ok and bus master off (X2)
%define PC_UNLOAD_NZ 6                  ; S7: unload reply rpc_result nonzero
%define PC_UNLOAD_TO 7                  ; S7: no unload reply in 10 s
%define PC_POST_OTHER 8                 ; S7: any other way out after INIT_DONE 0
%define PC_M_FAIL 9                     ; S8: M1 failed, unload ok (bmb_rm.inc)
%endif
%ifdef BMB_LOG_BASE_S
%ifndef BMB_SIM
%error "BMB_LOG_BASE_S is a QEMU test seam and needs BMB_SIM"
%endif
%endif
%ifndef BMB_HOLD_S
%define BMB_HOLD_S 60
%endif
%ifdef BMB_SIM
%define BMB_SIM_ID 0x11e81234           ; QEMU edu device, vendor 1234 device 11e8
%endif
%ifdef BMB_DUMP
%ifndef BMB_SIM
%error "BMB_DUMP is a QEMU test seam and needs BMB_SIM"
%endif
%endif
%ifdef BMB_ENGINE
%if BMB_STEP != 9
%error "BMB_ENGINE (M3, gb20x_m3_bmb.inc) is an S9 image"
%endif
%endif

%include "drivers/nvidia_gb20x/bmb_version.inc"
%define GUEST 1
%include "drivers/nvidia_ga10x/r610_structs.inc"

; EFI_SYSTEM_TABLE, EFI_BOOT_SERVICES, EFI_RUNTIME_SERVICES and protocol
; member offsets (x64, UEFI 2.10).
%define ST_CON_IN_HANDLE 40
%define ST_CON_IN 48
%define ST_CON_OUT 64
%define ST_RUNTIME_SERVICES 88
%define ST_BOOT_SERVICES 96
%define BS_ALLOCATE_POOL 64
%define BS_FREE_POOL 72
%define BS_HANDLE_PROTOCOL 152
%define BS_STALL 248
%define BS_SET_WATCHDOG_TIMER 256
%define BS_LOCATE_HANDLE_BUFFER 312
%define RT_RESET_SYSTEM 104
%define CON_IN_READ_KEY 8
%define CON_OUT_OUTPUT_STRING 8
%define CON_OUT_CLEAR_SCREEN 48
%define CON_OUT_SET_CURSOR 56
%define CON_OUT_MODE 72
%define MODE_CURSOR_COLUMN 12
%define MODE_CURSOR_ROW 16
%define TXT_EX_SET_STATE 24
%define LOADED_IMAGE_DEVICE 24
%define SFS_OPEN_VOLUME 8
%define FILE_OPEN 8
%define FILE_CLOSE 16
%define FILE_READ 32
%define FILE_GET_INFO 64
%define FILE_MODE_READ 1
%define FILE_INFO_SIZE 8
%define PCI_IO_MEM_READ 16
%define PCI_IO_MEM_WRITE 24
%define PCI_IO_PCI_READ 48
%define PCI_IO_MAP 72
%define PCI_IO_UNMAP 80
%define PCI_IO_ALLOCATE_BUFFER 88
%define PCI_IO_FREE_BUFFER 96
%define PCI_IO_GET_LOCATION 112
%define PCI_IO_ATTRIBUTES 120
%define PCI_IO_GET_BAR_ATTRIBUTES 128
%define WIDTH_UINT32 2
%define BY_PROTOCOL 2
%define ATTR_GET 0
%define ATTR_SET 1
%define ATTR_ENABLE 2
%define ATTR_DISABLE 3
%define ATTR_BUS_MASTER 0x0400              ; EFI_PCI_IO_ATTRIBUTE_BUS_MASTER
%define ATTR_MEMORY_CACHED 0x0800           ; EFI_PCI_IO_ATTRIBUTE_MEMORY_CACHED
%define OP_BUS_MASTER_COMMON_BUFFER 2
%define ALLOCATE_ANY_PAGES 0
%define EFI_BOOT_SERVICES_DATA 4
%define RESET_COLD 0
%define TOGGLE_VALID 0x80
%define TOGGLE_SCROLL 0x01
%define TOGGLE_NUM 0x02
%define TOGGLE_CAPS 0x04
%define WIDE_CHARS 160

; GPU identity and BAR0 registers (09-bmb-design 1.1; values read by BM-A in 05).
%define NV_VENDOR 0x10de
%define GB20X_ARCH 0x1b
%define NV_PMC_BOOT_0 0x000000
%define NV_PMC_BOOT_42 0x000a00
%define NV_PBUS_SW_SCRATCH_FMC_ERROR 0x0014dc
%define NV_THERM_I2CS_SCRATCH 0xad00bc
%define NV_VRAM_MIB 0x1183a4
%define NV_PFSP_SCRATCH_GROUP_2 0x8f0320
%define NV_GFW_FSP_UCODE_VERSION 0x8f0334
%define NV_PFSP_EMEMC0 0x8f2ac0
%define NV_PFSP_EMEMD0 0x8f2ac4
%define NV_PFSP_QUEUE_HEAD0 0x8f2c00
%define NV_PFSP_QUEUE_TAIL0 0x8f2c04
%define NV_PFSP_MSGQ_HEAD0 0x8f2c80
%define NV_PFSP_MSGQ_TAIL0 0x8f2c84
%define NV_GSP_MAILBOX0 0x110040
%define NV_GSP_MAILBOX1 0x110044
%define NV_GSP_FALCON_OS 0x110080
%define NV_GSP_HWCFG2 0x1100f4
%define NV_GSP_QUEUE_HEAD0 0x110c00
%define NV_GSP_RISCV_CPUCTL 0x111388
%define NV_WPR2_HI_PFB 0x1fa828
%define NV_WPR2_HI_HUBMMU 0x88a828
; GB20x sysmem flush buffer (OG610 gb10b/dev_fbhub.h:27-34): fields 31:0, LO mask
; 0xFFFFFF00 (256-byte aligned address), HI mask 0x000FFFFF (52-bit address).
%define NV_PFB_FBHUB0_FLUSH_LO 0x8a1d58  ; NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO
%define NV_PFB_FBHUB0_FLUSH_HI 0x8a1d5c  ; NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_HI
%define HWCFG2_TARGET_MASK 0xbadf4100
%define HWCFG2_LOCKDOWN 0x2000
%define CPUCTL_HALTED 0x10
%define CPUCTL_ACTIVE 0x80
%define MAILBOX0_UNLOADED 0x80000000
%define EMEMC_AINCW 0x01000000
%define EMEMC_AINCR 0x02000000

; COT message (section 1.3) and RPC numbers (OG610 rpc_global_enums.h).
%define COT_MCTP 0xc0000000
%define COT_NVDM 0x1410de7e
%define COT_PAYLOAD_BYTES 860
%define COT_BYTES 868
%define COT_DWORDS 217
%define COT_TAIL (COT_BYTES - 4)
%define FSP_REPLY_NVDM 0x15
%define GSP_DMA_COHERENT 1
%define RPC_FN_UNLOADING_GUEST_DRIVER 47
%define RPC_FN_SET_SYSTEM_INFO 72
%define RPC_FN_SET_REGISTRY 73
%define EV_GSP_INIT_DONE 0x1001
%define EV_RUN_CPU_SEQUENCER 0x1002
%define EV_POST_EVENT 0x1003
%define EV_OS_ERROR_LOG 0x1006
%define EV_LIBOS_PRINT 0x100c
%define EV_LOCKDOWN_NOTICE 0x101c
%define EV_MMU_FAULT_QUEUED 0x1005       ; rpc_global_enums.h:258
%define EV_RC_TRIGGERED 0x1004           ; rpc_global_enums.h:257 (S9m: payload decoded)
%define EV_RECOVERY_ACTION 0x1022        ; rpc_global_enums.h:287
%define EV_PRINT_MAX 32                 ; UCODE_LIBOS_PRINT bytes shown per event
%define EV_ERRSTR_MAX 0x100             ; OS_ERROR_LOG errString[0x100]
%ifndef DUMP_MAX_PAGES
%define DUMP_MAX_PAGES 24               ; log dump page cap (test seam may lower it)
%endif
%define DUMP_LPP 20                     ; log dump lines per page: 80x25 = status, header, 20, hold
%define LOG_REC_MAX 22                  ; LIBOS_LOG_ENTRY_MAX_SIZE (liblogdecode.h:63-67)
%define LB_COLS 79                      ; log dump line width

; Buffers (section 1.2).
%define D1 0
%define D2 1
%define D3 2
%define D4 3
%define D5 4
%define D6 5
%define D7 6
%define D8 7
%define D9 8
%define D10 9
%define D11 10                          ; sysmem flush page
%define NBUF 11

; Allow-list entry: dd offset, dd value, dd flags.
%define ALLOW_ENTRY 12
%define ALLOW_ANY 1
%define ALLOW_FLUSH_HI 2                ; value must be bits 63:32 of the D11 device address
%define ALLOW_FLUSH_LO 4                ; value must be bits 31:0 of the D11 device address
%define ALLOW_TOKEN 8                   ; S9: value must be m2_tok_c or m2_tok_e (nonzero)

; LED phase codes (section 5).
%define LED_B0 1
%define LED_B3 2
%define LED_B4 3
%define LED_B5 4
%define LED_B6 5
%define LED_B8 6
%define LED_B12 7

%define LIBOS_LOG_ENTRY 12

; rax = firmware function, arguments in SysV order (rdi, rsi, rdx, rcx, r8, r9).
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
; show label, value, nibbles: print label then the value in hex.
%macro show 3
    mov eax,%2
    push rax
    say %1
    pop rax
    mov ecx,%3
    call print_hex
%endmacro
%macro show64 2
    mov rax,%2
    push rax
    say %1
    pop rax
    mov ecx,16
    call print_hex
%endmacro

; poll_until checker, ms: eax = 1 once the checker returns nonzero, 0 after the
; bound. Each turn is one checker call plus Stall(1000), so the bound does not
; depend on TSC calibration. Uses r12 (callers save it); checkers keep r12-r15.
%macro poll_until 2
    mov r12d,%2
%%turn:
    call %1
    test eax,eax
    jnz %%done
    mov edi,1000
    boot_call BS_STALL
    dec r12d
    jnz %%turn
    xor eax,eax
    jmp %%out
%%done:
    mov eax,1
%%out:
%endmacro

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
%ifdef BMB_QUIET
    mov byte [quiet],0
%endif
    mov [image_handle],rcx
    mov [sys_table],rdx
    mov rax,[rdx+ST_CON_IN]
    mov [con_in],rax
    mov rax,[rdx+ST_CON_OUT]
    mov [con_out],rax
    mov rax,[rdx+ST_BOOT_SERVICES]
    mov [bs],rax
    mov rdi,[con_out]
    mov rax,[rdi+CON_OUT_CLEAR_SCREEN]
    call efi_call
    mov byte [phase],0
    call status
    say k_nl
    say k_banner
    lea rax,[entry]
    cmp [data_page],rax
    je .relocated
    say k_reloc
    jmp x0
.relocated:
    xor edi,edi
    call watchdog
    call led_init
    call led_selftest
    call print_version
    call run
    ; run returns only through x0 / x2 below; never reached.
    jmp x0

; ---------------------------------------------------------------------------
; Step sequence.
run:
    mov byte [phase],0
    call b0_preflight
    test eax,eax
    jz x0
%ifdef BMB_ENGINE
    call bm_engine_fetch                ; M3: model into RAM while the console works
    test eax,eax
    jz x0                               ; no model: stop before any GPU step
%endif
%ifdef BMB_PROBE
    call probe_key
%elifdef BMB_LOG
    call log_key
%endif
    mov byte [led_code],LED_B0
    call led_show
    mov byte [phase],1
    call b1_load
    test eax,eax
    jz x0_free
    mov byte [phase],2
    call b2_build
    test eax,eax
    jz x0_free
%ifdef BMB_DUMP
    call dump_all
%endif
%if BMB_STEP == 2
    say k_s2_done
    jmp x0_free
%else
    mov byte [phase],3
    call b3_bus_master
    test eax,eax
    jz x0_free
%if BMB_STEP == 3
    call bm_off
    test eax,eax
    jz x1_or_hold
    say k_s3_done
    jmp x0_free
%else
    mov byte [phase],4
    call flush_program
    test eax,eax
    jz x0_flush
    call b4_cot
    test eax,eax
    jz x1
    mov byte [led_code],LED_B4
    call led_show
    mov byte [phase],5
    call b5_mask
    test eax,eax
    jz x1
    mov byte [led_code],LED_B5
    call led_show
    mov byte [phase],6
    call b6_lockdown
    test eax,eax
    jz x1
    mov byte [led_code],LED_B6
    call led_show
%if BMB_STEP == 4
    say k_s4_done
    mov byte [failed],0
    jmp x1
%else
%ifdef BMB_PROBE
    call probe_key
%elifdef BMB_LOG
    call log_key
%endif
    mov byte [phase],7
    call b7_doorbell
    test eax,eax
    jz x1
    mov byte [phase],8
    call b8_init_done
%ifdef BMB_LOG
    mov [lg_init_ok],al
    test eax,eax
    jz .log_unload                      ; init failed: unload all the same
%else
    test eax,eax
    jz x1
%endif
%ifdef BMB_PROBE
%if BMB_STEP == 6
    mov byte [probe_code],PC_PASS       ; no B9 (BAR0 reads), straight to the reset
    jmp x1
%else
    mov byte [probe_code],PC_POST_OTHER ; until B10 names the outcome
%endif
%elifdef BMB_LOG
    mov byte [probe_code],PC_POST_OTHER ; until B10 names the outcome
%endif
    mov byte [led_code],LED_B8
    call led_show
    mov byte [phase],9
    call b9_report
%if BMB_STEP >= 9
    mov edi,1
    call bar1_phys                      ; W13: BAR1 physical, console live next to the RAM log
%endif
%if BMB_STEP >= 8
    call m1_rm
%endif
%if BMB_STEP == 6
    say k_s6_done
    mov byte [failed],0
    jmp x1
%else
%ifdef BMB_LOG
.log_unload:
    movzx eax,byte [probe_code]         ; the B8 outcome, kept if B8 failed
    mov [lg_code],al
    call log_b10_start
%if BMB_STEP >= 8
    call m1_summary
%endif
%if BMB_STEP >= 9
    call m2_summary
%endif
%endif
    mov byte [phase],10
    call b10_unload
    test eax,eax
%ifdef BMB_LOG
    jz .log_b12                         ; B10 printed its state; bus master off anyway
%else
    jz x1
%endif
    mov byte [phase],11
    call b11_reads
%ifdef BMB_LOG
.log_b12:
    cmp byte [lg_init_ok],0
    jne .log_code
    mov al,[lg_code]                    ; B8 failed: its code, not B10's
    mov [probe_code],al
.log_code:
%endif
    mov byte [phase],12
    call bm_off
    test eax,eax
    jz x1
%ifdef BMB_LOG
    cmp byte [failed],0
    jne x1                              ; B8 or B10 failed: keep every buffer
%endif
    mov byte [led_code],LED_B12
    call led_show
%ifdef BMB_QUIET
    mov byte [probe_code],PC_UNLOAD_OK  ; x0 sends a silent X2 to x1 (the reset)
%if BMB_STEP >= 8
    cmp byte [m_ok],0
    jne .m_ok
    mov byte [probe_code],PC_M_FAIL
.m_ok:
%endif
%if BMB_STEP >= 9
    cmp byte [m2_ok],0
    jne .m2_ok
    mov byte [probe_code],PC_M_FAIL     ; S9: M1 or M2 failed, unload ok
.m2_ok:
%endif
%endif
    say k_x2
    mov byte [x2_done],1
    jmp x0_free
%endif
%endif
%endif
%endif

%if BMB_STEP >= 4
; The flush registers were not programmed as intended; no FSP write was made.
; Bus master off, keep every buffer (the registers may still hold the D11
; address), then X0.
x0_flush:
    call bm_off
    jmp x0
%endif

%if BMB_STEP == 3
; S3: bus master could not be turned off again. GPU has no DMA address yet,
; but the state differs from firmware's; hold for capture and return.
x1_or_hold:
    say k_s3_restore_fail
    mov byte [failed],1
    jmp x0
%endif

; ---------------------------------------------------------------------------
; B0: locate the GB202, save attributes, preflight reads. eax = 1 ok.
b0_preflight:
    push rbx
    push r12
    push r13
    mov edi,0x10
    call watchdog
    say k_b0
    call find_gpu
    test eax,eax
    jz .fail
%ifdef BMB_SIM
    call sim_setup
%endif
    call bm_save
    test rax,rax
    js .fail_attr
    ; PCI command: memory decode on (bit 1), bus master off (bit 2).
    mov edx,4
    call cfg_read32
    mov [cfg_cmd],eax
    show k_cmd,[cfg_cmd],4
    show64 k_attr,[saved_attr]
    say k_nl
    mov eax,[cfg_cmd]
    and eax,6
    cmp eax,2
    jne .fail_cmd
    call read_bars
    call find_pcie_cap
    ; Identity.
    mov edi,NV_PMC_BOOT_0
    call gpu_rd32
    mov r13d,eax
    show k_boot0,r13d,8
    mov edi,NV_PMC_BOOT_42
    call gpu_rd32
    mov [boot42],eax
    show k_boot42,[boot42],8
    mov edi,NV_VRAM_MIB
    call gpu_rd32
    mov ebx,eax
    say k_vram
    mov eax,ebx
    call print_dec
    mov edi,NV_GFW_FSP_UCODE_VERSION
    call gpu_rd32
    and eax,0xfff
    show k_fspver,eax,3
    say k_nl
    mov eax,[boot42]
    shr eax,24
    and eax,0x3f
    cmp eax,GB20X_ARCH
    jne .fail_arch
    ; FSP boot complete: poll I2CS_SCRATCH for 0xFF, at most 5 s.
    poll_until chk_fsp_ready,5000
    mov ebx,eax
    show k_i2cs,[last_rd],8
    test ebx,ebx
    jz .fail_fsp
    ; WPR2 down at both candidate offsets.
    mov edi,NV_WPR2_HI_PFB
    call gpu_rd32
    mov r12d,eax
    mov edi,NV_WPR2_HI_HUBMMU
    call gpu_rd32
    mov r13d,eax
    show k_wpr2,r12d,8
    show k_slash,r13d,8
    or r12d,r13d
    jnz .fail_wpr2
    ; HWCFG2: target mask held by FSP.
    mov edi,NV_GSP_HWCFG2
    call gpu_rd32
    mov ebx,eax
    show k_hwcfg2,ebx,8
    and ebx,0xffffff00
    cmp ebx,HWCFG2_TARGET_MASK
    jne .fail_hwcfg2
    say k_nl
    ; FSP queues idle.
    mov edi,NV_PFSP_QUEUE_HEAD0
    call gpu_rd32
    mov r12d,eax
    mov edi,NV_PFSP_QUEUE_TAIL0
    call gpu_rd32
    mov r13d,eax
    show k_fspq,r12d,8
    show k_slash,r13d,8
    cmp r12d,r13d
    jne .fail_queue
    mov edi,NV_PFSP_MSGQ_HEAD0
    call gpu_rd32
    mov r12d,eax
    mov edi,NV_PFSP_MSGQ_TAIL0
    call gpu_rd32
    mov r13d,eax
    show k_msgq,r12d,8
    show k_slash,r13d,8
    cmp r12d,r13d
    jne .fail_queue
    mov edi,NV_PBUS_SW_SCRATCH_FMC_ERROR
    call gpu_rd32
    mov ebx,eax
    show k_fmcerr,ebx,8
    say k_nl
    lea rdi,[k_flush_b0]
    call print_flush                    ; post-reset value, expected 0
    call dump_fsp_scratch               ; baseline for B6, B9 and failures
    test ebx,ebx
    jnz .fail_fmcerr
    say k_b0_ok
    mov eax,1
    jmp .out
.fail_attr:
    say k_e_attr
    jmp .fail
.fail_cmd:
    say k_e_cmd
    jmp .fail
.fail_arch:
    say k_e_arch
    jmp .fail
.fail_fsp:
    say k_e_fsp
    jmp .fail
.fail_wpr2:
    say k_e_wpr2
    jmp .fail
.fail_hwcfg2:
    say k_e_hwcfg2
    jmp .fail
.fail_queue:
    say k_e_queue
    jmp .fail
.fail_fmcerr:
    say k_e_fmcerr
.fail:
    mov byte [failed],1
    xor eax,eax
.out:
    pop r13
    pop r12
    pop rbx
    ret

chk_fsp_ready:
    mov edi,NV_THERM_I2CS_SCRATCH
    call gpu_rd32
    mov [last_rd],eax
    cmp eax,0xff
    sete al
    movzx eax,al
    ret

; find_gpu: first PCI I/O handle with vendor 10de (sim: the QEMU test device),
; display class, memory decode readable, PMC_BOOT_42 arch 0x1B. eax = 1 found.
find_gpu:
    push rbx
    mov edi,BY_PROTOCOL
    lea rsi,[pci_io_guid]
    xor edx,edx
    lea rcx,[handle_count]
    lea r8,[handles]
    boot_call BS_LOCATE_HANDLE_BUFFER
    test rax,rax
    js .none
    xor ebx,ebx
.handle:
    cmp rbx,[handle_count]
    jae .free_none
    mov rax,[handles]
    mov rdi,[rax+rbx*8]
    lea rsi,[pci_io_guid]
    lea rdx,[pci_io]
    boot_call BS_HANDLE_PROTOCOL
    test rax,rax
    js .next
    xor edx,edx
    call cfg_read32
    mov [cfg_id],eax
%ifdef BMB_SIM
    cmp eax,BMB_SIM_ID
    jne .next
%else
    cmp ax,NV_VENDOR
    jne .next
    mov edx,8
    call cfg_read32
    mov [cfg_class],eax
    shr eax,24
    cmp eax,3
    jne .next
    ; Skip non-GB202 NVIDIA display cards (e.g. Ampere/Ada enumerating earlier) so we keep scanning.
    mov dword [fg_boot42],0xffffffff
    mov edx,4
    call cfg_read32
    mov [fg_cmd0],eax
    test eax,2                          ; memory decode enabled
    jz .skip
    mov edi,NV_PMC_BOOT_42
    call gpu_rd32
    mov [fg_boot42],eax
    shr eax,24
    and eax,0x3f
    cmp eax,GB20X_ARCH
    jne .skip
%endif
    mov edx,8
    call cfg_read32
    mov [cfg_class],eax
    mov edx,0x2c
    call cfg_read32
    mov [cfg_subsys],eax
    mov rdi,[pci_io]
    lea rsi,[location]
    lea rdx,[location+8]
    lea rcx,[location+16]
    lea r8,[location+24]
    mov rax,[rdi+PCI_IO_GET_LOCATION]
    call efi_call
    say k_gpu
    mov rax,[location]
    mov ecx,4
    call print_hex
    say k_colon
    mov rax,[location+8]
    mov ecx,2
    call print_hex
    say k_colon
    mov rax,[location+16]
    mov ecx,2
    call print_hex
    say k_dot
    mov rax,[location+24]
    mov ecx,1
    call print_hex
    show k_space,[cfg_id],8
    show k_rev,[cfg_class],2
    show k_sub,[cfg_subsys],8
    say k_nl
    mov rdi,[handles]
    boot_call BS_FREE_POOL
    mov eax,1
    pop rbx
    ret
%ifndef BMB_SIM
; A 10de display device that is not taken: one line saying why.
.skip:
    show k_fg_skip,[cfg_id],8
    show k_rev,[cfg_class],8
    show k_fg_cmd,[fg_cmd0],4
    show k_fg_b42,[fg_boot42],8
    show k_fg_rderr,[rd_errors],2
    say k_nl
%endif
.next:
    inc rbx
    jmp .handle
.free_none:
    mov rdi,[handles]
    boot_call BS_FREE_POOL
.none:
    say k_no_gpu
    xor eax,eax
    pop rbx
    ret

; read_bars: the first three memory BARs (BAR0, FB, instance) from
; GetBarAttributes 0-5; firmware numbering differs (AMI counts 64-bit BARs
; once, EDK2 by register slot), so take them in order.
read_bars:
    push rbx
    push r12
    xor r12d,r12d                       ; BAR index
    xor ebx,ebx                         ; memory BARs found
.bar:
    mov rdi,[pci_io]
    mov esi,r12d
    xor edx,edx
    lea rcx,[resources]
    mov rax,[rdi+PCI_IO_GET_BAR_ATTRIBUTES]
    call efi_call
    test rax,rax
    js .next
    mov rdi,[resources]
    cmp byte [rdi],0x8a
    jne .free
    cmp byte [rdi+3],0                  ; memory resource
    jne .free
    cmp qword [rdi+38],0
    je .free
    cmp ebx,3
    jae .free
    mov rax,[rdi+14]
    lea r11,[bar_base]
    mov [r11+rbx*8],rax
    mov rax,[rdi+38]
    lea r11,[bar_len]
    mov [r11+rbx*8],rax
    inc ebx
.free:
    mov rdi,[resources]
    boot_call BS_FREE_POOL
.next:
    inc r12d
    cmp r12d,6
    jb .bar
    show64 k_bar0,[bar_base]
    show64 k_len,[bar_len]
    say k_nl
    show64 k_bar1,[bar_base+8]
    show64 k_len,[bar_len+8]
    show64 k_bar2,[bar_base+16]
    show64 k_len,[bar_len+16]
    say k_nl
    pop r12
    pop rbx
    ret

; find_pcie_cap: PCIe capability LinkCap (+0x0C) and DevCtl2 (+0x28) for
; SET_SYSTEM_INFO, read with Pci.Read (REPO M1c reads the same two).
find_pcie_cap:
    push rbx
    mov edx,0x34
    call cfg_read32
    movzx ebx,al
    and ebx,0xfc
    mov ecx,48                          ; walk bound
.cap:
    test ebx,ebx
    jz .done
    push rcx
    mov edx,ebx
    call cfg_read32
    pop rcx
    cmp al,0x10
    je .found
    shr eax,8
    movzx ebx,al
    and ebx,0xfc
    dec ecx
    jnz .cap
    jmp .done
.found:
    lea edx,[ebx+0x0c]
    call cfg_read32
    mov [pcie_linkcap],eax
    lea edx,[ebx+0x28]
    call cfg_read32
    mov [pcie_devctl2],eax
.done:
    pop rbx
    ret

; ---------------------------------------------------------------------------
; B1: allocate D1-D10, read the seven media files into place, check every
; sha256 pin and the ELF sections. No GPU access. eax = 1 ok.
b1_load:
    push rbx
    push r12
    push r13
    mov edi,0x11
    call watchdog
    say k_b1
    call alloc_all
    test eax,eax
    jz .fail
    call open_volume
    test eax,eax
    jz .fail
    ; Destinations, in pin order (tests/bmb_blobs.py PINS).
    mov rax,[buf_host+8*D4]
    add rax,ELF_SHIFT
    mov [dest+0],rax
    mov rax,[buf_host+8*D1]
    mov [dest+8],rax
    lea rax,[fmc_hash]
    mov [dest+16],rax
    lea rax,[fmc_sig]
    mov [dest+24],rax
    lea rax,[fmc_pkey]
    mov [dest+32],rax
    mov rax,[buf_host+8*D7]
    mov [dest+40],rax
    lea rax,[rm_desc]
    mov [dest+48],rax
    xor r12d,r12d
.file:
    lea rax,[image]
    lea rbx,[pin_table]
    mov rbx,[rbx+r12*8]
    add rbx,rax                         ; pin entry: dq size, db sha[32], name
    lea rdi,[dest]
    mov rdi,[rdi+r12*8]
    mov rsi,[rbx]
    lea rdx,[rbx+40]
    call load_file
    test eax,eax
    jz .fail
%ifdef BMB_SIM
    call sim_after_load
%endif
    lea rdi,[dest]
    mov rdi,[rdi+r12*8]
    mov rsi,[rbx]
    lea rdx,[digest]
    call sha256
    lea rdi,[rbx+40]
    call puts16
    say k_bytes
    mov rax,[rbx]
    call print_dec
    lea rsi,[digest]
    lea rdi,[rbx+8]
    mov ecx,32
    repe cmpsb
    jne .bad_hash
    say k_sha_ok
    inc r12d
    cmp r12d,PIN_COUNT
    jb .file
    call close_volume
    call check_elf
    test eax,eax
    jz .fail
    ; FALCON_OS must be written with the desc appVersion; the allow-list holds 0.
    cmp dword [rm_desc+DESC_APP_VERSION],0
    jne .bad_desc
    mov eax,1
    jmp .out
.bad_hash:
    say k_sha_bad
    lea rsi,[digest]
    call print_digest
    jmp .fail
.bad_desc:
    say k_e_desc
.fail:
    mov byte [failed],1
    xor eax,eax
.out:
    pop r13
    pop r12
    pop rbx
    ret

; alloc_all: PciIo->AllocateBuffer for D1-D10 (EfiBootServicesData, cached,
; no DUAL_ADDRESS_CYCLE requested). eax = 1 ok.
alloc_all:
    push rbx
    xor ebx,ebx
.buf:
    lea rax,[buf_pages_tab]
    mov rax,[rax+rbx*8]
    lea r11,[buf_pages]
    mov [r11+rbx*8],rax
    mov rdi,[pci_io]
    mov esi,ALLOCATE_ANY_PAGES
    mov edx,EFI_BOOT_SERVICES_DATA
    mov rcx,rax
    lea r8,[buf_host]
    lea r8,[r8+rbx*8]
    mov r9d,ATTR_MEMORY_CACHED
    mov rax,[rdi+PCI_IO_ALLOCATE_BUFFER]
    call efi_call
    test rax,rax
    js .fail
    inc byte [buf_allocated]
    inc ebx
    cmp ebx,NBUF
    jb .buf
    mov eax,1
    pop rbx
    ret
.fail:
    push rax
    say k_e_alloc
    mov eax,ebx
    inc eax
    call print_dec
    say k_status
    pop rax
    mov ecx,16
    call print_hex
    say k_nl
    xor eax,eax
    pop rbx
    ret

; map_all: PciIo->Map(BusMasterCommonBuffer) each buffer; the full length must
; map. eax = 1 ok.
map_all:
    push rbx
    xor ebx,ebx
.buf:
    lea rax,[buf_pages]
    mov rax,[rax+rbx*8]
    shl rax,12
    mov [map_bytes],rax
    mov rdi,[pci_io]
    mov esi,OP_BUS_MASTER_COMMON_BUFFER
    lea rdx,[buf_host]
    mov rdx,[rdx+rbx*8]
    lea rcx,[map_bytes]
    lea r8,[buf_dev]
    lea r8,[r8+rbx*8]
    lea r9,[buf_map]
    lea r9,[r9+rbx*8]
    mov rax,[rdi+PCI_IO_MAP]
    call efi_call
    test rax,rax
    js .fail
    inc byte [buf_mapped]
    lea rax,[buf_pages]
    mov rax,[rax+rbx*8]
    shl rax,12
    cmp [map_bytes],rax
    jne .short
    lea r11,[buf_dev]
    test word [r11+rbx*8],0xfff
    jnz .short
    inc ebx
    cmp ebx,NBUF
    jb .buf
    mov eax,1
    pop rbx
    ret
.short:
    say k_e_map_short
    jmp .bad
.fail:
    say k_e_map
.bad:
    mov eax,ebx
    inc eax
    call print_dec
    say k_nl
    xor eax,eax
    pop rbx
    ret

; free_all: Unmap then FreeBuffer, in reverse. Only called while bus master
; has never been on, or after it is off again.
free_all:
    push rbx
.unmap:
    movzx ebx,byte [buf_mapped]
    test ebx,ebx
    jz .free
    dec ebx
    mov [buf_mapped],bl
    mov rdi,[pci_io]
    lea rsi,[buf_map]
    mov rsi,[rsi+rbx*8]
    mov rax,[rdi+PCI_IO_UNMAP]
    call efi_call
    jmp .unmap
.free:
    movzx ebx,byte [buf_allocated]
    test ebx,ebx
    jz .done
    dec ebx
    mov [buf_allocated],bl
    mov rdi,[pci_io]
    lea rsi,[buf_pages]
    mov rsi,[rsi+rbx*8]
    lea rdx,[buf_host]
    mov rdx,[rdx+rbx*8]
    mov rax,[rdi+PCI_IO_FREE_BUFFER]
    call efi_call
    jmp .free
.done:
    pop rbx
    ret

; open_volume: the boot media's file system (LoadedImage->DeviceHandle).
open_volume:
    mov rdi,[image_handle]
    lea rsi,[loaded_image_guid]
    lea rdx,[loaded_image]
    boot_call BS_HANDLE_PROTOCOL
    test rax,rax
    js .fail
    mov rax,[loaded_image]
    mov rdi,[rax+LOADED_IMAGE_DEVICE]
    lea rsi,[sfs_guid]
    lea rdx,[sfs]
    boot_call BS_HANDLE_PROTOCOL
    test rax,rax
    js .fail
    mov rdi,[sfs]
    lea rsi,[root_dir]
    mov rax,[rdi+SFS_OPEN_VOLUME]
    call efi_call
    test rax,rax
    js .fail
    mov eax,1
    ret
.fail:
    say k_e_volume
    xor eax,eax
    ret

close_volume:
    mov rdi,[root_dir]
    mov rax,[rdi+FILE_CLOSE]
    call efi_call
    ret

; load_file(rdi = destination, rsi = expected bytes, rdx = UTF-16 path):
; open read-only, check the size, read it all. eax = 1 ok.
load_file:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov rdi,[root_dir]
    lea rsi,[file]
    mov rdx,r14
    mov ecx,FILE_MODE_READ
    xor r8d,r8d
    mov rax,[rdi+FILE_OPEN]
    call efi_call
    test rax,rax
    js .no_file
    mov qword [info_bytes],INFO_BUF
    mov rdi,[file]
    lea rsi,[file_info_guid]
    lea rdx,[info_bytes]
    lea rcx,[info_buf]
    mov rax,[rdi+FILE_GET_INFO]
    call efi_call
    test rax,rax
    js .bad_size
    cmp [info_buf+FILE_INFO_SIZE],r13
    jne .bad_size
    xor ebx,ebx                         ; bytes read
.chunk:
    cmp rbx,r13
    jae .done
    mov rax,r13
    sub rax,rbx
    mov ecx,1<<20
    cmp rax,rcx
    cmova rax,rcx
    mov [read_bytes],rax
    mov rdi,[file]
    lea rsi,[read_bytes]
    lea rdx,[r12+rbx]
    mov rax,[rdi+FILE_READ]
    call efi_call
    test rax,rax
    js .bad_read
    mov rax,[read_bytes]
    test rax,rax
    jz .bad_read
    add rbx,rax
    cmp rbx,r13
    ja .bad_read
    jmp .chunk
.done:
    call close_file
    mov eax,1
    jmp .out
.no_file:
    say k_e_open
    mov rdi,r14
    call puts16
    say k_nl
    xor eax,eax
    jmp .out
.bad_size:
    call close_file
    say k_e_size
    mov rdi,r14
    call puts16
    say k_nl
    xor eax,eax
    jmp .out
.bad_read:
    call close_file
    say k_e_read
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

close_file:
    mov rdi,[file]
    mov rax,[rdi+FILE_CLOSE]
    call efi_call
    ret

; check_elf: in GSP.ELF (D4 + ELF_SHIFT) find .fwimage at FWIMAGE_OFF with
; FWIMAGE_BYTES, .fwversion = FW_NAME, .fwsignature_gb20x of SIG_BYTES; copy
; the signature into D6. eax = 1 ok.
check_elf:
    push rbx
    mov rbx,[buf_host+8*D4]
    add rbx,ELF_SHIFT
    mov rdi,rbx
    mov rsi,GSP_ELF_BYTES
    lea rdx,[s_fwimage]
    call elf_section
    cmp rax,FWIMAGE_OFF
    jne .bad
    cmp rdx,FWIMAGE_BYTES
    jne .bad
    mov rdi,rbx
    mov rsi,GSP_ELF_BYTES
    lea rdx,[s_fwversion]
    call elf_section
    test rax,rax
    js .bad
    cmp rdx,FW_VERSION_BYTES
    jne .bad
    lea rsi,[rbx+rax]
    lea rdi,[fw_name]
    mov ecx,FW_VERSION_BYTES
    repe cmpsb
    jne .bad
    mov rdi,rbx
    mov rsi,GSP_ELF_BYTES
    lea rdx,[s_fwsig]
    call elf_section
    test rax,rax
    js .bad
    cmp rdx,SIG_BYTES
    jne .bad
    mov [sig_off],rax
    lea rsi,[rbx+rax]
    mov rdi,[buf_host+8*D6]
    mov ecx,SIG_BYTES
    rep movsb
    show64 k_elf,[sig_off]
    say k_nl
    mov eax,1
    pop rbx
    ret
.bad:
    say k_e_elf
    xor eax,eax
    pop rbx
    ret

; elf_section(rdi = ELF64, rsi = length, rdx = NUL-terminated name)
; -> rax = file offset (-1 if absent or out of bounds), rdx = size.
elf_section:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    cmp r13,64
    jb .bad
    cmp dword [r12],0x464c457f
    jne .bad
    cmp byte [r12+4],2
    jne .bad
    cmp word [r12+58],64                ; e_shentsize
    jne .bad
    mov rbx,[r12+40]                    ; e_shoff
    movzx ecx,word [r12+60]             ; e_shnum
    movzx eax,word [r12+62]             ; e_shstrndx
    cmp eax,ecx
    jae .bad
    mov r15,rcx
    shl rcx,6
    mov rdx,rbx
    add rdx,rcx
    jc .bad
    cmp rdx,r13
    ja .bad
    shl rax,6
    add rax,rbx
    mov r8,[r12+rax+24]                 ; shstrtab offset
    mov r9,[r12+rax+32]                 ; shstrtab size
    mov rdx,r8
    add rdx,r9
    jc .bad
    cmp rdx,r13
    ja .bad
    xor ecx,ecx
.sec:
    cmp rcx,r15
    jae .bad
    mov rax,rcx
    shl rax,6
    add rax,rbx
    mov edx,[r12+rax]                   ; sh_name
    cmp rdx,r9
    jae .next
    lea rsi,[r12+r8]
    add rsi,rdx                         ; candidate name
    mov rdi,r14
.cmp:
    mov dl,[rdi]
    cmp dl,[rsi]
    jne .next
    test dl,dl
    jz .match
    inc rdi
    inc rsi
    jmp .cmp
.next:
    inc rcx
    jmp .sec
.match:
    mov rdx,[r12+rax+32]                ; sh_size
    mov rax,[r12+rax+24]                ; sh_offset
    mov rsi,rax
    add rsi,rdx
    jc .bad
    cmp rsi,r13
    ja .bad
    jmp .out
.bad:
    mov rax,-1
    xor edx,edx
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; B2: map every buffer, build D2-D10 and the COT, print what a failure
; analysis needs. No GPU access. eax = 1 ok.
b2_build:
    push rbx
    mov edi,0x12
    call watchdog
    say k_b2
    call map_all
    test eax,eax
    jz .fail
    mov edi,D11                         ; sysmem flush page: zeroed, as nouveau's __GFP_ZERO
    call zero_buf
    call build_radix3
    test eax,eax
    jz .fail_radix
    call build_libos
    call build_rmargs
    call build_queues
    test eax,eax
    jz .fail_queue
    call build_wpr_meta
    call build_fmc_params
    call build_cot
    call print_buffers
    call print_structs
    mov eax,1
    pop rbx
    ret
.fail_radix:
    say k_e_radix
    jmp .fail
.fail_queue:
    say k_e_prefill
.fail:
    mov byte [failed],1
    xor eax,eax
    pop rbx
    ret

print_buffers:
    push rbx
    push r12
    push r13
    push r14
    push r15
    xor ebx,ebx
    xor r12d,r12d                       ; buffers whose device != host
    lea r13,[buf_pages]
    lea r14,[buf_host]
    lea r15,[buf_dev]
.buf:
    say k_d
    lea eax,[rbx+1]
    call print_dec
    lea rdi,[buf_names]
    lea rdi,[rdi+rbx*8]
    call puts
    show k_pages,[r13+rbx*8],5
    show64 k_host,[r14+rbx*8]
    show64 k_dev,[r15+rbx*8]
    say k_nl
    mov rax,[r14+rbx*8]
    cmp rax,[r15+rbx*8]
    je .same
    inc r12d
.same:
    inc ebx
    cmp ebx,NBUF
    jb .buf
    test r12d,r12d
    jnz .xlate
    say k_iommu_same
    jmp .out
.xlate:
    say k_iommu_diff
    mov eax,r12d
    call print_dec
    say k_nl
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

print_structs:
    show k_cot1,COT_VERSION,1
    show k_cot2,COT_PAYLOAD_BYTES,3
    show64 k_cot3,[cot_msg+12]
    show k_cot4,FRTS_VIDMEM_OFFSET,8
    show k_slash,FRTS_BYTES,6
    show64 k_cot5,[cot_msg+860]
    say k_nl
    say k_cot6
    mov eax,[fmc_hash]
    bswap eax
    mov ecx,8
    call print_hex
    say k_cot7
    mov eax,[fmc_pkey]
    bswap eax
    mov ecx,8
    call print_hex
    say k_cot8
    mov eax,[fmc_sig]
    bswap eax
    mov ecx,8
    call print_hex
    say k_nl
    mov rbx,[buf_host+8*D3]
    show64 k_wpr1,[rbx+16]
    show k_size,[rbx+24],8
    show64 k_wpr2m,[rbx+32]
    show k_size,[rbx+40],6
    say k_nl
    show k_wpr3,[rbx+48],5
    show k_wpr4,[rbx+56],5
    show k_wpr5,[rbx+64],5
    show64 k_wpr6,[rbx+72]
    say k_nl
    show k_wpr7,[rbx+104],8
    show k_wpr8,[rbx+128],8
    show k_wpr9,[rbx+160],8
    show k_wpr10,[rbx+192],8
    show k_wpr11,[rbx+244],8
    say k_nl
    mov rbx,[buf_host+8*D2]
    show k_fmc1,[rbx+8],1
    show64 k_fmc2,[rbx+16]
    show k_fmc3,[rbx+36],1
    show k_fmc4,[rbx+40],1
    show64 k_fmc5,[rbx+48]
    say k_nl
    mov rbx,[buf_host+8*D10]
    show k_q1,[rbx+0x1000+16],2
    show k_q2,[tx_seq],2
    say k_nl
    ret

; ---------------------------------------------------------------------------
%if BMB_STEP >= 3
; B3: bus master on through firmware; re-read the command register.
b3_bus_master:
    mov edi,0x13
    call watchdog
    say k_b3
    call bm_enable
    test rax,rax
    js .fail
    mov edx,4
    call cfg_read32
    mov [cfg_cmd],eax
    show k_cmd,eax,4
    say k_nl
    test byte [cfg_cmd],4
    jz .fail
    mov byte [bm_on],1
    mov byte [led_code],LED_B3
    call led_show
    mov eax,1
    ret
.fail:
    say k_e_bm
    call bm_restore
    mov byte [failed],1
    xor eax,eax
    ret

; bm_off: restore the saved attributes and require bus master off again.
bm_off:
    call bm_restore
    push rax
    show64 k_bm_off_status,rax
    say k_nl
    pop rax
    test rax,rax
    js .fail
    mov edx,4
    call cfg_read32
    mov [cfg_cmd],eax
    show k_cmd_after,eax,4
    say k_nl
    test byte [cfg_cmd],4
    jnz .fail
    mov byte [bm_on],0
    mov eax,1
    ret
.fail:
    say k_e_bm_off
    mov byte [failed],1
    xor eax,eax
    ret
%endif

%if BMB_STEP >= 4
; B4 first part: program the GB20x sysmem flush buffer before the COT (13-bmb-
; gsp-log-decode, ranked change 1). GSP-RM 610 does not program it and returns
; NV_ERR_INVALID_STATE from kmemsysStatePreLoad when LO and HI both read 0
; (kern_mem_sys.c:273-274, kern_mem_sys_gb10b.c:74-90). Same sequence as OGKM
; kmemsysProgramSysmemFlushBuffer_GB10B (kern_mem_sys_gb10b.c:39-64; GB202 binds
; it at g_kern_mem_sys_nvoc.c:545) and nouveau gb202_fb_sysmem_flush_page_init
; (fb/gb202.c:10-21): HI = bits 63:32 of the page address to 0x8A1D5C (W10),
; then LO = bits 31:0 to 0x8A1D58 (W11). No shift: both fields are 31:0, and the
; address shift (8, from the LO mask, kern_mem_sys_gb10b.c:100-108) only sets
; the 256-byte alignment. D11 is page aligned (map_all). The allow-list takes
; only these two values (gpu_wr32). Both registers are read back; any difference
; fails closed before the first FSP write. eax = 1 ok.
flush_program:
    push rbx
    push r12
    mov edi,0x14
    call watchdog
    say k_b4f
%ifdef BMB_SIM
    call sim_flush_hook
    test eax,eax
    jz .denied
%endif
    mov rbx,[buf_dev+8*D11]
    mov rsi,rbx
    shr rsi,32
    mov edi,NV_PFB_FBHUB0_FLUSH_HI
    call gpu_wr32
    test eax,eax
    jz .denied
    mov edi,NV_PFB_FBHUB0_FLUSH_LO
    mov esi,ebx
    call gpu_wr32
    test eax,eax
    jz .denied
    mov edi,NV_PFB_FBHUB0_FLUSH_HI
    call gpu_rd32
    mov r12d,eax
    shl r12,32
    mov edi,NV_PFB_FBHUB0_FLUSH_LO
    call gpu_rd32
    or r12,rax                          ; read back, HI:LO
    say k_flush_wrote
    show k_flush_lo,ebx,8
    mov rax,rbx
    shr rax,32
    show k_flush_hi,eax,8
    say k_nl
    lea rdi,[k_flush_read]
    call print_flush
    cmp r12,rbx
    jne .mismatch
    say k_flush_ok
    mov eax,1
    jmp .out
.mismatch:
    say k_e_flush_rb
    jmp .fail
.denied:
    say k_e_flush_denied
.fail:
    mov byte [failed],1
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

; B4: send the COT through FSP EMEM and wait for FSP's reply. First FSP write.
b4_cot:
    push rbx
    push r12
    push r13
    mov edi,0x14
    call watchdog
    say k_b4
%ifdef BMB_SIM
    call sim_b4
    test eax,eax
    jz .denied
%endif
    poll_until chk_fsp_queue_idle,1000
    test eax,eax
    jz .timeout_idle
    mov edi,NV_PFSP_EMEMC0
    mov esi,EMEMC_AINCW
    call gpu_wr32
    test eax,eax
    jz .denied
    lea rbx,[cot_msg]
    xor r13d,r13d
.dword:
    mov edi,NV_PFSP_EMEMD0
    mov esi,[rbx+r13*4]
    call gpu_wr32
    test eax,eax
    jz .denied
    inc r13d
    cmp r13d,COT_DWORDS
    jb .dword
    mov edi,NV_PFSP_QUEUE_TAIL0
    mov esi,COT_TAIL
    call gpu_wr32
    test eax,eax
    jz .denied
    mov edi,NV_PFSP_QUEUE_HEAD0
    xor esi,esi
    call gpu_wr32
    test eax,eax
    jz .denied
    say k_cot_sent
    poll_until chk_fsp_reply,5000
    test eax,eax
    jz .timeout_reply
    ; Reply size = MSGQ_TAIL - MSGQ_HEAD + 4; expect 20 bytes.
    mov edi,NV_PFSP_MSGQ_HEAD0
    call gpu_rd32
    mov r12d,eax
    mov edi,NV_PFSP_MSGQ_TAIL0
    call gpu_rd32
    sub eax,r12d
    add eax,4
    mov [reply_bytes],eax
    show k_reply,eax,4
    cmp dword [reply_bytes],20
    jne .bad_reply_ack
    mov edi,NV_PFSP_EMEMC0
    mov esi,EMEMC_AINCR
    call gpu_wr32
    test eax,eax
    jz .denied
    xor r13d,r13d
.rdword:
    mov edi,NV_PFSP_EMEMD0
    call gpu_rd32
    lea r11,[fsp_reply]
    mov [r11+r13*4],eax
    show k_space,eax,8
    inc r13d
    cmp r13d,5
    jb .rdword
    say k_nl
    call fsp_ack
    test eax,eax
    jz .denied
    ; SOM+EOM, NVDM type 0x15, commandNvdmType 0x14, errorCode 0.
    mov eax,[fsp_reply]
    and eax,0xc0000000
    cmp eax,0xc0000000
    jne .bad_reply
    movzx eax,byte [fsp_reply+7]           ; NVDM header type, bits 31:24
    cmp eax,FSP_REPLY_NVDM
    jne .bad_reply
    cmp dword [fsp_reply+12],0x14
    jne .bad_reply
    cmp dword [fsp_reply+16],0
    jne .bad_reply
    say k_b4_ok
    mov eax,1
    jmp .out
.timeout_idle:
    say k_e_fsp_busy
    jmp .fail
.timeout_reply:
    say k_e_fsp_noreply
    call dump_fsp_scratch
    jmp .fail
.bad_reply_ack:
    call fsp_ack
.bad_reply:
    say k_e_fsp_reply
    show k_space,[fsp_reply+16],8
    say k_nl
    call dump_fsp_scratch
    jmp .fail
.denied:
    say k_e_denied
.fail:
    mov byte [failed],1
    xor eax,eax
.out:
    pop r13
    pop r12
    pop rbx
    ret

; Ack FSP's reply the way nouveau does: MSGQ_TAIL = 0, MSGQ_HEAD = 0 (W6).
fsp_ack:
    mov edi,NV_PFSP_MSGQ_TAIL0
    xor esi,esi
    call gpu_wr32
    test eax,eax
    jz .out
    mov edi,NV_PFSP_MSGQ_HEAD0
    xor esi,esi
    call gpu_wr32
.out:
    ret

chk_fsp_queue_idle:
    mov edi,NV_PFSP_QUEUE_HEAD0
    call gpu_rd32
    push rax
    mov edi,NV_PFSP_QUEUE_TAIL0
    call gpu_rd32
    pop rdx
    cmp eax,edx
    sete al
    movzx eax,al
    ret

chk_fsp_reply:
    mov edi,NV_PFSP_MSGQ_HEAD0
    call gpu_rd32
    push rax
    mov edi,NV_PFSP_MSGQ_TAIL0
    call gpu_rd32
    pop rdx
    cmp eax,edx
    setne al
    movzx eax,al
    ret

; B5: target mask released (HWCFG2 no longer 0xBADF41xx), at most 4 s.
b5_mask:
    push r12
    mov edi,0x15
    call watchdog
    say k_b5
    poll_until chk_mask_released,4000
    test eax,eax
    jz .timeout
    show k_hwcfg2,[last_rd],8
    say k_nl
    mov eax,1
    pop r12
    ret
.timeout:
    say k_e_mask
    call dump_gsp_state
    mov byte [failed],1
    xor eax,eax
    pop r12
    ret

chk_mask_released:
    mov edi,NV_GSP_HWCFG2
    call gpu_rd32
    mov [last_rd],eax
    test eax,eax
    jz .no
    and eax,0xffffff00
    cmp eax,HWCFG2_TARGET_MASK
    je .no
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; B6: lockdown released or an FMC error, at most 4 s; then MAILBOX0 and the
; FMC error scratch must be 0. Reads both WPR2 candidates (Q3).
b6_lockdown:
    push r12
    mov edi,0x16
    call watchdog
    say k_b6
    mov byte [fmc_error],0
    poll_until chk_lockdown,4000
    test eax,eax
    jz .timeout
    cmp byte [fmc_error],0
    jne .fmc_error
    mov edi,NV_GSP_MAILBOX0
    call gpu_rd32
    mov r12d,eax
    show k_mb0,eax,8
    test r12d,r12d
    jnz .fmc_error
    mov edi,NV_PBUS_SW_SCRATCH_FMC_ERROR
    call gpu_rd32
    mov r12d,eax
    show k_fmcerr,eax,8
    say k_nl
    test r12d,r12d
    jnz .fmc_error
    call print_wpr2
    call dump_fsp_scratch               ; after FMC handoff, before GSP-RM
    say k_b6_ok
    mov eax,1
    pop r12
    ret
.timeout:
    say k_e_lockdown
    jmp .fail
.fmc_error:
    say k_e_fmc
.fail:
    call dump_gsp_state
    mov byte [failed],1
    xor eax,eax
    pop r12
    ret

; Lockdown poll: MAILBOX0 nonzero and MAILBOX1:MAILBOX0 not the D2 device
; address = FMC error; else HWCFG2 bit 13 clear = released.
chk_lockdown:
    mov edi,NV_GSP_MAILBOX0
    call gpu_rd32
    mov [last_mb0],eax
    test eax,eax
    jz .lock
    mov edi,NV_GSP_MAILBOX1
    call gpu_rd32
    shl rax,32
    mov edx,[last_mb0]
    or rax,rdx
    cmp rax,[buf_dev+8*D2]
    je .lock
    mov byte [fmc_error],1
    mov eax,1
    ret
.lock:
    mov edi,NV_GSP_HWCFG2
    call gpu_rd32
    mov [last_rd],eax
    test eax,HWCFG2_LOCKDOWN
    setz al
    movzx eax,al
    ret

print_wpr2:
    mov edi,NV_WPR2_HI_PFB
    call gpu_rd32
    show k_wpr2_pfb,eax,8
    mov edi,NV_WPR2_HI_HUBMMU
    call gpu_rd32
    show k_wpr2_hub,eax,8
    say k_nl
    ret

; dump_gsp_state: GSP and FSP state, reads only, four lines under 80 columns:
; HWCFG2 (bit 13 RISC-V BR priv lockdown, dev_falcon_v4.h:79), CPUCTL (bit 4
; halted, bit 7 active, dev_riscv_pri.h:62-70), MAILBOX0/1, FMC_ERROR, BOOT_0,
; both WPR2_HI aliases, FSP scratch group 2.
dump_gsp_state:
    mov edi,NV_GSP_HWCFG2
    call gpu_rd32
    show k_hwcfg2,eax,8
    mov edi,NV_GSP_RISCV_CPUCTL
    call gpu_rd32
    show k_cpuctl_sp,eax,8
    mov edi,NV_GSP_MAILBOX0
    call gpu_rd32
    show k_mb0,eax,8
    mov edi,NV_GSP_MAILBOX1
    call gpu_rd32
    show k_mb1,eax,8
    say k_nl
    mov edi,NV_PBUS_SW_SCRATCH_FMC_ERROR
    call gpu_rd32
    show k_fmcerr,eax,8
    mov edi,NV_PMC_BOOT_0
    call gpu_rd32
    show k_boot0_sp,eax,8
    say k_nl
    call print_wpr2
    call dump_fsp_scratch
    ret
%endif

%if BMB_STEP >= 6
; B7: FALCON_OS = appVersion (0), RISC-V active, ring the doorbell once.
b7_doorbell:
    mov edi,0x17
    call watchdog
    say k_b7
    mov edi,NV_GSP_FALCON_OS
    xor esi,esi
    call gpu_wr32
    test eax,eax
    jz .fail
    mov edi,NV_GSP_RISCV_CPUCTL
    call gpu_rd32
    mov [last_rd],eax
    show k_cpuctl,eax,8
    say k_nl
    test dword [last_rd],CPUCTL_ACTIVE
    jz .inactive
    call doorbell
    test eax,eax
    jz .fail
    mov eax,1
    ret
.inactive:
    say k_e_inactive
.fail:
    mov byte [failed],1
    xor eax,eax
    ret

doorbell:
    mfence
    mov edi,NV_GSP_QUEUE_HEAD0
    xor esi,esi
    jmp gpu_wr32

; B8: wait for GSP_INIT_DONE on the STATQ, at most 10 s. Logs OS_ERROR_LOG,
; LIBOS prints and POST_EVENT; a CPU sequencer with any write op fails.
b8_init_done:
    push rbx
    push r12
%ifdef BMB_PROBE
    call probe_b8_start                 ; watchdog 240 s, marker, console off
%elifdef BMB_LOG
    call log_b8_start                   ; watchdog 180 s, marker, RAM log on
%else
    mov edi,0x18
    call watchdog
    say k_b8
%endif
    mov byte [link_peer],1
    mov dword [want_event],EV_GSP_INIT_DONE
%ifdef BMB_QUIET
    poll_until probe_chk,10000          ; chk_statq plus the LED heartbeat
%else
    poll_until chk_statq,10000
%endif
    test eax,eax
    jz .timeout
    cmp byte [event_bad],0
    jne .bad
    show k_init_done,[rx_wire+16+16],8
    say k_nl
    ; rpc_result != 0 is a failed boot (OGKM kernel_gsp.c:6288, nouveau
    ; r535 rpc.c:469-473, tinygrad ip.py:87): no B9, no unload, X1.
    cmp dword [rx_wire+16+16],0
    jne .init_failed
    mov eax,1
    jmp .out
.init_failed:
%ifdef BMB_QUIET
    mov byte [probe_code],PC_NONZERO
%endif
    show k_e_init_fail,[rx_wire+16+16],8
    say k_nl
    mov byte [failed],1
    call init_fail_report
    jmp .bad
.timeout:
%ifdef BMB_QUIET
    mov byte [probe_code],PC_TIMEOUT
%endif
    say k_e_init_to
    mov byte [failed],1
    call init_fail_report
.bad:
    mov byte [failed],1
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

; chk_statq: pop one STATQ message if present and handle it. eax = 1 when the
; wanted event or reply arrived, or a fatal event (event_bad set).
chk_statq:
    mov byte [event_bad],0
    mov rdi,[buf_host+8*D10]
    add rdi,0x41000                     ; producer: STATQ
    lea rsi,[rdi-0x40000]               ; peer: CMDQ holds our read pointer
    lea rdx,[rx_wire]
    mov ecx,65536
    call queue_pop
    test rax,rax
    jz .none
    shl eax,12                          ; queue_pop returns 4 KiB pages copied
    mov [last_event_len],eax
    mov eax,[rx_wire+16+12]             ; RPC function
    mov [last_event],eax
    show k_event,eax,4
    show k_len,[rx_wire+16+8],8
    show k_res,[rx_wire+16+16],8
    call event_detail
    mov eax,[last_event]
    cmp eax,[want_event]
    je .yes
    cmp eax,EV_OS_ERROR_LOG
    je .fatal
    cmp eax,EV_RUN_CPU_SEQUENCER
    jne .none
    call sequencer_log
    test eax,eax
    jz .fatal
.none:
    xor eax,eax
    ret
.fatal:
    mov byte [event_bad],1
.yes:
    mov eax,1
    ret

; event_detail: end the event line with the payload of the events that carry
; one (rx_wire, host memory; payload at +48, OG610 g_rpc-structures.h):
;   GSP_LOCKDOWN_NOTICE  bLockdownEngaging (:1734-1737)
;   UCODE_LIBOS_PRINT    ucodeEngDesc, libosPrintBufSize, then up to
;                        EV_PRINT_MAX bytes as hex + ASCII (:1580-1585)
;   OS_ERROR_LOG         errString at +16, up to 0x100 characters (:1500-1506);
;                        S9m: exceptType (the Xid), previous Xid, runlistId, chid
;   RC_TRIGGERED         S9m: engine type, chid, gfid, exceptLevel, exceptType,
;                        scope, MMU fault address hi_lo and type, journal size
;                        (:1481-1496, natural alignment: +0..+20, +24 u16, +28..+44)
;   RECOVERY_ACTION      S9m: type, value (:1818-1822)
; Byte counts are also clipped to the RPC length.
event_detail:
    mov eax,[last_event]
%if BMB_STEP >= 9
    cmp eax,EV_MMU_FAULT_QUEUED
    je m2_sfb_show                      ; S9q: the shadow fault buffer packets
    cmp eax,EV_RC_TRIGGERED
    je .rc
    cmp eax,EV_RECOVERY_ACTION
    je .recovery
%endif
    cmp eax,EV_LOCKDOWN_NOTICE
    je .lockdown
    cmp eax,EV_LIBOS_PRINT
    je .print
    cmp eax,EV_OS_ERROR_LOG
    je .errlog
    say k_nl
    ret
.lockdown:
    movzx eax,byte [rx_wire+48]
    show k_lockdown,eax,2
    say k_nl
    ret
.print:
    show k_eng,[rx_wire+48],8
    show k_psize,[rx_wire+52],8
    say k_nl
    mov ecx,[rx_wire+52]
    cmp ecx,EV_PRINT_MAX
    jbe .print_len
    mov ecx,EV_PRINT_MAX
.print_len:
    mov eax,[rx_wire+16+8]              ; RPC length: 32 header + 8 + buffer
    sub eax,32+8
    jb .none
    cmp ecx,eax
    jbe .print_bytes
    mov ecx,eax
.print_bytes:
    lea rsi,[rx_wire+48+8]
    jmp print_bytes
.errlog:
%if BMB_STEP >= 9
    show k_xid,[rx_wire+48],8
    show k_xid_prev,[rx_wire+52],8
    show k_rl_id,[rx_wire+56],8
    show k_chid,[rx_wire+60],8
%endif
    say k_nl
    say k_errstr
    mov ecx,EV_ERRSTR_MAX
    mov eax,[rx_wire+16+8]              ; RPC length: 32 header + 16 + errString
    sub eax,32+16
    jb .errlog_end
    cmp ecx,eax
    jbe .errlog_text
    mov ecx,eax
.errlog_text:
    lea rsi,[rx_wire+48+16]
    call print_text
.errlog_end:
    say k_nl
.none:
    ret
%if BMB_STEP >= 9
.rc:
    cmp dword [rx_wire+16+8],32+48
    jb .short
    show k_eng,[rx_wire+48],8
    show k_chid,[rx_wire+52],8
    show k_gfid,[rx_wire+56],8
    show k_level,[rx_wire+60],8
    show k_xid,[rx_wire+64],8
    show k_scope,[rx_wire+68],8
    say k_nl
    show k_fault,[rx_wire+48+32],8
    show k_under,[rx_wire+48+28],8
    show k_ftype,[rx_wire+48+36],8
    show k_journal,[rx_wire+48+44],8
    say k_nl
    ret
.recovery:
    cmp dword [rx_wire+16+8],32+5
    jb .short
    show k_rtype,[rx_wire+48],8
    movzx eax,byte [rx_wire+52]
    show k_rvalue,eax,2
    say k_nl
    ret
.short:
    say k_ev_short
    ret
%endif

; print_bytes(rsi = bytes, ecx = count): 16 per line, hex then |ASCII| with
; '.' for anything outside 0x20-0x7E.
print_bytes:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rsi
    mov r13d,ecx
    xor ebx,ebx
.line:
    cmp ebx,r13d
    jae .done
    say k_space
    mov r14d,ebx
.hex:
    movzx eax,byte [r12+r14]
    show k_space,eax,2
    inc r14d
    cmp r14d,r13d
    jae .ascii
    lea eax,[rbx+16]
    cmp r14d,eax
    jb .hex
.ascii:
    say k_bar
    lea rdi,[text_buf]
    mov ecx,ebx
.char:
    movzx eax,byte [r12+rcx]
    call printable
    mov [rdi],al
    inc rdi
    inc ecx
    cmp ecx,r14d
    jb .char
    mov dword [rdi],0x000a7c            ; '|', LF, NUL
    lea rdi,[text_buf]
    call puts
    mov ebx,r14d
    jmp .line
.done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; print_text(rsi = chars, ecx = max): up to the first NUL or max characters,
; '.' for anything outside 0x20-0x7E.
print_text:
    lea rdi,[text_buf]
.char:
    test ecx,ecx
    jz .end
    movzx eax,byte [rsi]
    test eax,eax
    jz .end
    call printable
    mov [rdi],al
    inc rdi
    inc rsi
    dec ecx
    jmp .char
.end:
    mov byte [rdi],0
    lea rdi,[text_buf]
    jmp puts

; printable: al = al if 0x20-0x7E, else '.'.
printable:
    cmp al,0x20
    jb .dot
    cmp al,0x7e
    jbe .out
.dot:
    mov al,'.'
.out:
    ret

; sequencer_log: print every op of a RUN_CPU_SEQUENCER message using the 570
; layout (OGKM 610 removed the struct and its handler, so 610 GSP-RM is not
; expected to send one). eax = 0 if it holds any op other than REG_POLL or
; DELAY_US: BM-B executes none of them and fails the step instead.
sequencer_log:
    push rbx
    push r12
    push r13
    push r14
    say k_seq
    lea rbx,[rx_wire+48+40]             ; commandBuffer after the 40-byte header
    mov r12d,[rx_wire+48]               ; bufferSizeDWord
    cmp r12d,(65536-48-40)/4
    ja .refuse
    mov dword [seq_writes],0
.op:
    test r12d,r12d
    jz .end
    mov r13d,[rbx]                      ; opcode
    show k_space,r13d,1
    cmp r13d,8
    ja .refuse
    lea rax,[seq_payload]
    movzx r14d,byte [rax+r13]           ; payload dwords
    cmp r13d,2                          ; REG_POLL
    je .known
    cmp r13d,3                          ; DELAY_US
    je .known
    inc dword [seq_writes]
.known:
    test r14d,r14d
    jz .advance
    show k_at,[rbx+4],6
.advance:
    lea eax,[r14+1]
    cmp eax,r12d
    ja .refuse
    sub r12d,eax
    lea rbx,[rbx+rax*4]
    jmp .op
.end:
    say k_nl
    cmp dword [seq_writes],0
    jne .refuse
    mov eax,1
    jmp .out
.refuse:
    say k_nl
    say k_e_seq
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; init_fail_report: GSP-RM init failed (nonzero INIT_DONE result, or none in
; 10 s). Screen 1: the B8 lines above, GSP state, queue pointers, the put
; pointers of all eight LIBOS logs and the page count of the dump; hold. Then
; the whole used part of LOGKRNL, LOGRM and LOGINIT (13-bmb-gsp-log-decode
; ranked change 2), one record per line, DUMP_LPP lines per page so a page fits
; the 80x25 console (status row, header, DUMP_LPP lines, hold line), each page
; held like X1 (BMB_HOLD_S, any key = next page). x1 then prints Exit X1 under
; the last page and holds before the cold reset. Host memory only.
init_fail_report:
%ifndef BMB_PROBE
    call dump_gsp_state                 ; BAR0 reads; the probe makes none after B8
%endif
    call dump_queues
    call dump_logs
    mov byte [dl_print],0
    call dump_full_logs                 ; count pass: lines and pages per log
    say k_dl_sum
    mov eax,[dl_total]
    call print_dec
    say k_dl_sum_k
    mov eax,[dl_pages]
    call print_dec
    say k_dl_sum_r
    mov eax,[dl_pages+4]
    call print_dec
    say k_dl_sum_i
    mov eax,[dl_pages+8]
    call print_dec
    say k_dl_sum_e
    call hold
    mov byte [dl_print],1
    jmp dump_full_logs

; dump_full_logs: LOGKRNL, LOGRM, LOGINIT in that order (smallest and most
; decisive first). Count pass (dl_print 0) sets dl_pages/dl_skip per log under
; the DUMP_MAX_PAGES cap; print pass pages them out.
dump_full_logs:
    push rbx
    mov dword [dl_page],0
    mov dword [dl_left],DUMP_MAX_PAGES
    cmp byte [dl_print],0
    jne .go
    mov dword [dl_total],0
.go:
    xor ebx,ebx
.log:
    lea rax,[dl_order]
    movzx eax,byte [rax+rbx]
    imul eax,eax,LIBOS_LOG_ENTRY
    lea rdi,[libos_logs]
    add rdi,rax
    mov esi,ebx
    call dump_log
    inc ebx
    cmp ebx,3
    jb .log
    pop rbx
    ret

; dump_log(rdi = libos_logs entry, esi = slot 0-2). The used part is the last
; min(put, n) entries, n = bytes/8 - 1; entry k at qword 1 + k mod n
; (liblogdecode.c:1231,1279; put :2543). Records are parsed backwards from put
; as the decoder does (:1214-1217,1279-1309): timestamp, packed meta (task
; 63:56 nonzero, size 55:48 = args + 2 in 2..22, libos_log.h:61-68,
; liblogdecode.h:63-67), then size - 2 args. The first entry that does not
; parse ends the walk; everything older prints raw, four qwords per line,
; marked '?'. Lines, oldest first:
;   KKKK ? q q q q                         raw
;   KKKK arg.. | packed-meta timestamp     record; args and timestamp in
;                                          compact hex, meta in full
; KKKK = entry number k (low 16 bits, hex). A line that would pass column 79
; continues on the next, indented four.
dump_log:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov [dl_slot],esi
    lea rax,[rbx+4]
    mov [dl_tag],rax
    movzx eax,word [rbx]
    shl rax,12
    add rax,[buf_host+8*D8]
    mov [dl_buf],rax
    mov rcx,[rax]
    mov [dl_put],rcx
    movzx eax,word [rbx+2]
    shl eax,9
    dec eax
    mov [dl_n],eax
    cmp rcx,rax
    jbe .count
    mov rcx,rax
.count:
    mov [dl_count],ecx
    mov rax,[dl_put]
    sub rax,rcx
    mov [dl_base],rax
    ; Backward walk: r12d = entries not yet parsed, r13d = records found.
    mov r12d,[dl_count]
    xor r13d,r13d
.back:
    cmp r12d,2
    jb .parsed
    lea ecx,[r12-2]
    call log_ent
    mov rdx,rax
    shr rdx,56
    jz .parsed                          ; task 0
    shr rax,48
    movzx eax,al                        ; record size in qwords
    cmp eax,2
    jb .parsed
    cmp eax,LOG_REC_MAX
    ja .parsed
    cmp eax,r12d
    ja .parsed
    sub r12d,eax
    lea rdx,[rec_start]
    mov [rdx+r13*4],r12d
    inc r13d
    jmp .back
.parsed:
    mov [dl_raw],r12d
    mov [dl_recs],r13d
    mov dword [dl_lines],0
%if BMB_STEP >= 9
    mov dword [dl_mark_line],-1
%endif
    mov dword [lb_len],0
    cmp byte [dl_print],0
    je .raw_start
    mov eax,[dl_slot]
    lea rdx,[dl_pages]
    cmp dword [rdx+rax*4],0
    je .out                             ; over the page cap
    lea rdx,[dl_skip]
    mov ecx,[rdx+rax*4]
    mov [dl_skip_left],ecx
%if BMB_STEP >= 9
    lea rdx,[dl_pages]
    mov ecx,[rdx+rax*4]
    imul ecx,ecx,DUMP_LPP
    mov [dl_show_left],ecx              ; print at most the pages counted
%endif
    mov dword [dl_logpage],0
    call new_page
    cmp dword [dl_count],0
    jne .raw_start
    say k_dl_empty
.raw_start:
    xor r14d,r14d
.raw:
    cmp r14d,[dl_raw]
    jae .recs
    mov eax,r14d
    call lb_index
    lea rsi,[k_dl_raw]
    call lb_put
    xor r15d,r15d
.rawq:
    lea ecx,[r14+r15]
    cmp ecx,[dl_raw]
    jae .raw_end
    call log_ent
    mov ecx,16
    call lb_hex
    inc r15d
    cmp r15d,4
    jb .rawq
.raw_end:
    call lb_emit
    add r14d,4
    jmp .raw
.recs:
    mov r14d,r13d
.rec:
    test r14d,r14d
    jz .counted
    dec r14d
    lea rdx,[rec_start]
    mov r12d,[rdx+r14*4]                ; first entry of the record
    mov r15d,[dl_count]                 ; one past its last entry
    test r14d,r14d
    jz .rec_end
    mov r15d,[rdx+r14*4-4]
.rec_end:
%if BMB_STEP >= 9
    ; gsp_stuck's 3 s snapshot: note the first line at or after the put this
    ; log had when the stalled RPC was sent (gsp_log_mark).
    cmp byte [dl_mark_on],0
    je .no_mark
    cmp dword [dl_mark_line],-1
    jne .no_mark
    mov eax,[dl_slot]
    lea rdx,[dl_mark]
    mov rdx,[rdx+rax*8]
    mov eax,r12d
    add rax,[dl_base]
    cmp rax,rdx
    jb .no_mark
    mov eax,[dl_lines]
    mov [dl_mark_line],eax
.no_mark:
%endif
    mov eax,r12d
    call lb_index
.arg:
    lea eax,[r15-2]
    cmp r12d,eax
    jae .meta
    mov ecx,r12d
    call log_ent
    xor ecx,ecx
    call lb_hex
    inc r12d
    jmp .arg
.meta:
    lea rsi,[k_dl_pipe]
    call lb_put
    lea ecx,[r15-2]
    call log_ent
    mov ecx,16
    call lb_hex
    lea ecx,[r15-1]
    call log_ent
    xor ecx,ecx
    call lb_hex
    call lb_emit
    jmp .rec
.counted:
    cmp byte [dl_print],0
    jne .out
    ; Count pass: pages = ceil(lines / DUMP_LPP), at least 1, within the cap;
    ; lines beyond the pages kept are the oldest and are cut.
    mov eax,[dl_lines]
    add eax,DUMP_LPP-1
    xor edx,edx
    mov ecx,DUMP_LPP
    div ecx
    test eax,eax
    jnz .some
    mov eax,1
.some:
    cmp eax,[dl_left]
    jbe .fits
    mov eax,[dl_left]
.fits:
    sub [dl_left],eax
    add [dl_total],eax
    mov ecx,[dl_slot]
    lea rdx,[dl_pages]
    mov [rdx+rcx*4],eax
    imul eax,eax,DUMP_LPP
    mov edx,[dl_lines]
    sub edx,eax
    jae .cut
    xor edx,edx
.cut:
    lea rax,[dl_skip]
    mov [rax+rcx*4],edx
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; log_ent(ecx = j) -> rax = used entry j of the current log (0 = oldest).
log_ent:
    mov eax,ecx
    add rax,[dl_base]
    xor edx,edx
    mov ecx,[dl_n]
    div rcx
    mov rax,[dl_buf]
    mov rax,[rax+rdx*8+8]
    ret

; new_page: hold the previous page (none before the first), clear, header.
new_page:
    cmp dword [dl_page],0
    je .first
    call hold
.first:
    call cls
    inc dword [dl_page]
    inc dword [dl_logpage]
    mov rdi,[dl_tag]
    call puts
    say k_put
    mov rax,[dl_put]
    call print_hexc
    say k_dl_comma
    mov eax,[dl_count]
    call print_dec
    say k_dl_qwords
    mov eax,[dl_recs]
    call print_dec
    say k_dl_records
    mov eax,[dl_page]
    call print_dec
    say k_slash
    mov eax,[dl_total]
    call print_dec
    cmp dword [dl_logpage],1
    jne .nl
    mov eax,[dl_slot]
    lea rdx,[dl_skip]
    mov eax,[rdx+rax*4]
    test eax,eax
    jz .nl
    push rax
    say k_dl_cut1
    pop rax
    call print_dec
    say k_dl_cut2
.nl:
    say k_nl
    mov dword [dl_pg_line],0
    ret

; dump_line_out(rdi = line ending LF): count it; in the print pass drop the
; dl_skip oldest lines, start a new page every DUMP_LPP lines, print.
dump_line_out:
    inc dword [dl_lines]
    cmp byte [dl_print],0
    je .out
    cmp dword [dl_skip_left],0
    je .show
    dec dword [dl_skip_left]
    ret
.show:
%if BMB_STEP >= 9
    cmp dword [dl_show_left],0
    je .out
    dec dword [dl_show_left]
%endif
    cmp dword [dl_pg_line],DUMP_LPP
    jb .put
    push rdi
    call new_page
    pop rdi
.put:
    call puts
    inc dword [dl_pg_line]
.out:
    ret

; Line builder: tokens separated by one space; when the next token would pass
; column LB_COLS the line goes out and a continuation starts, indented four.
; lb_put(rsi = NUL-terminated token).
; The token is copied to lb_tok first: a page break inside lb_emit prints a
; header through the digits buffer the token may live in.
lb_put:
    push rbx
    push r12
    lea r12,[lb_tok]
    xor ecx,ecx
.len:
    mov al,[rsi+rcx]
    mov [r12+rcx],al
    test al,al
    jz .have
    inc ecx
    cmp ecx,23
    jb .len
    mov byte [r12+rcx],0
.have:
    mov ebx,[lb_len]
    test ebx,ebx
    jz .copy
    lea eax,[rbx+rcx+1]
    cmp eax,LB_COLS
    jbe .sep
    push rcx
    call lb_emit
    pop rcx
    mov dword [lb_buf],'    '
    mov ebx,4
    jmp .copy
.sep:
    lea rax,[lb_buf]
    mov byte [rax+rbx],' '
    inc ebx
.copy:
    lea rdi,[lb_buf]
    add rdi,rbx
    mov rsi,r12
    add ebx,ecx
    rep movsb
    mov [lb_len],ebx
    pop r12
    pop rbx
    ret

; lb_emit: send the line built so far (if any) to dump_line_out.
lb_emit:
    mov ecx,[lb_len]
    test ecx,ecx
    jz .out
    lea rdi,[lb_buf]
    mov word [rdi+rcx],10               ; LF, NUL
    mov dword [lb_len],0
    call dump_line_out
.out:
    ret

; lb_hex(rax, ecx = nibbles, 0 = no leading zeros) as one token.
lb_hex:
    call fmt_hex
    jmp lb_put

; lb_index(eax = j): entry number k = dl_base + j, low 16 bits, as a token.
lb_index:
    mov eax,eax
    add rax,[dl_base]
    mov ecx,4
    jmp lb_hex

; dump_logs: put pointers of all eight LIBOS logs on one line (host memory).
dump_logs:
    push rbx
    push r12
    say k_dl_puts
    lea rbx,[libos_logs]
    xor r12d,r12d
.log:
    say k_space
    lea rdi,[rbx+4+3]                   ; tag without "LOG"
    call puts
    say k_eq
    movzx eax,word [rbx]
    shl rax,12
    add rax,[buf_host+8*D8]
    mov rax,[rax]
    call print_hexc
    add rbx,LIBOS_LOG_ENTRY
    inc r12d
    cmp r12d,8
    jb .log
    say k_nl
    pop r12
    pop rbx
    ret

; dump_queues: the four queue pointers in D10 (host memory). CMDQ write
; pointer and GSP-RM's CMDQ read pointer (STATQ page RX header), STATQ write
; pointer and the CPU's STATQ read pointer (CMDQ page RX header).
dump_queues:
    push rbx
    mov rbx,[buf_host+8*D10]
    show k_q_cmdw,[rbx+0x1000+16],8
    show k_q_gspr,[rbx+0x41000+32],8
    show k_q_statw,[rbx+0x41000+16],8
    show k_q_cpur,[rbx+0x1000+32],8
    say k_nl
    pop rbx
    ret

; B9: GSP state after INIT_DONE (on a good run this settles whether WPR2
; stays up while GSP-RM runs, 11-bmb-r2 Q2).
b9_report:
    say k_b9
    call dump_gsp_state
    jmp dump_queues
%endif

%if BMB_STEP >= 7
; B10, OGKM kgspUnloadRm order (kernel_gsp.c:5211-5282): UNLOADING_GUEST_DRIVER
; and doorbell; reply (10 s) and its rpc_result; then, whatever the reply did,
; MAILBOX0 & 0x80000000 suspended (2 s, kernel_gsp_tu102.c:348) and RISC-V
; halted (4 s, kernel_falcon_ga102.c:290-291). Each outcome is printed; any
; failure ends in X1 after the state report.
b10_unload:
    push r12
    push r13
%ifndef BMB_QUIET
    mov edi,0x1a
    call watchdog
%endif                                  ; probe/log: the marker's watchdog stays armed
    say k_b10
    xor r13d,r13d                       ; 1 once any check failed
    call queue_unload
    test eax,eax
    jz .not_sent
    call doorbell
    test eax,eax
    jz .not_sent
    mov dword [want_event],RPC_FN_UNLOADING_GUEST_DRIVER
%ifdef BMB_QUIET
    poll_until probe_chk,10000          ; chk_statq plus turn count and heartbeat
%else
    poll_until chk_statq,10000
%endif
    test eax,eax
    jz .no_reply
    cmp byte [event_bad],0
    jne .bad_event
    show k_unload_res,[rx_wire+16+16],8
    say k_nl
    cmp dword [rx_wire+16+16],0
    je .suspend
%ifdef BMB_QUIET
    mov byte [probe_code],PC_UNLOAD_NZ
%endif
    mov r13d,1
    jmp .suspend
.not_sent:
    say k_e_unload_send
    mov r13d,1
    jmp .suspend
.no_reply:
%ifdef BMB_QUIET
    mov byte [probe_code],PC_UNLOAD_TO
%endif
    say k_e_unload_reply
.bad_event:
    mov r13d,1
.suspend:
    poll_until chk_unloaded,2000
    push rax
    show k_mb0_b10,[last_mb0],8
    pop rax
    lea rdi,[k_suspended]
    test eax,eax
    jnz .say_suspend
    lea rdi,[k_not_suspended]
    mov r13d,1
.say_suspend:
    call puts
    poll_until chk_halted,4000
    push rax
    show k_cpuctl,[last_rd],8
    pop rax
    lea rdi,[k_halted]
    test eax,eax
    jnz .say_halt
    lea rdi,[k_not_halted]
    mov r13d,1
.say_halt:
    call puts
    test r13d,r13d
    jnz .fail
    say k_b10_ok
    mov eax,1
    jmp .out
.fail:
    say k_e_unload
    call dump_gsp_state
    call dump_queues
    mov byte [failed],1
    xor eax,eax
.out:
    pop r13
    pop r12
    ret

chk_unloaded:
%ifdef BMB_QUIET
    call probe_tick                     ; turn count and heartbeat, no GPU access
%endif
    mov edi,NV_GSP_MAILBOX0
    call gpu_rd32
    mov [last_mb0],eax
    test eax,MAILBOX0_UNLOADED
    setnz al
    movzx eax,al
    ret

chk_halted:
%ifdef BMB_QUIET
    call probe_tick
%endif
    mov edi,NV_GSP_RISCV_CPUCTL
    call gpu_rd32
    mov [last_rd],eax
    test eax,CPUCTL_HALTED
    setnz al
    movzx eax,al
    ret

; B11: post-unload reads (Q4: does WPR2 come down after halt?).
b11_reads:
    say k_b11
    call dump_gsp_state
    jmp dump_queues
%endif

; ---------------------------------------------------------------------------
; Exits.

; X0 after B1/B2/S2-S3: free host buffers (bus master is off), then X0.
x0_free:
%if BMB_STEP >= 3
    cmp byte [bm_on],0
    jne x0
%endif
    call free_all
; X0: no GPU state changed (or, X2, all of it undone). Hold for a key or
; BMB_HOLD_S seconds, disable the watchdog, return EFI_SUCCESS.
x0:
%ifdef BMB_QUIET
%if BMB_STEP >= 7
    cmp byte [quiet],0
    jne x1                              ; silent X2: exit screen, then the reset
%endif
%endif
%ifdef BMB_ENGINE
    call m3b_net_stop                   ; SNP Shutdown/Stop if M3 started it (x1 too)
%endif
%ifdef BMB_SIM
%if BMB_STEP >= 7
    call sim_trace_report
%endif
%endif
    call status
    lea rdi,[k_x0]
    cmp byte [x2_done],0
    je .say
    lea rdi,[k_x2_exit]
.say:
    call puts
    call hold
    xor edi,edi
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    boot_call BS_SET_WATCHDOG_TIMER
    say k_return
    xor eax,eax
    add rsp,8+8                         ; entry frame + run's return address
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdi
    pop rbp
    pop rbx
    ret

%if BMB_STEP >= 4
; X1: FSP has acted. Never free memory the GPU may still DMA to. Hold for
; capture, then a cold platform reset.
x1:
%ifdef BMB_ENGINE
    call m3b_net_stop
%endif
%ifdef BMB_QUIET
    cmp byte [quiet],0
    je .loud
%ifdef BMB_PROBE
    call probe_exit                     ; exit screen, then wait for B8 + outcome s
%else
%if BMB_STEP >= 9
    xor edi,edi
    call bar1_phys                      ; W13 again: the replay shows whatever unload left
%endif
    call log_exit                       ; replay, final screen, wait for B8 + code s
%endif
    jmp .reset
.loud:
%endif
%ifdef BMB_SIM
%if BMB_STEP >= 7
    call sim_trace_report
%endif
%endif
    call status
    say k_x1
    call hold
    say k_reset
%ifdef BMB_QUIET
.reset:
%endif
    mov rax,[sys_table]
    mov rax,[rax+ST_RUNTIME_SERVICES]
    mov rax,[rax+RT_RESET_SYSTEM]
    mov edi,RESET_COLD
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    call efi_call
    ; ResetSystem does not return; keep the LED code and wait for the watchdog.
.stay:
    mov edi,1000
    call stall_ms
    jmp .stay
%endif

%if BMB_STEP >= 6
; cls: clear the console, then the status line on row 0 and the body from row 1.
cls:
%ifdef BMB_QUIET
    cmp byte [quiet],0
    jne .quiet
%endif
    mov rdi,[con_out]
    mov rax,[rdi+CON_OUT_CLEAR_SCREEN]
    call efi_call
    jmp status
%ifdef BMB_QUIET
.quiet:
%ifdef BMB_LOG
    lea rdi,[k_lg_ff]                   ; a page break for the replay
    jmp probe_append
%else
    ret
%endif
%endif
%endif

; hold: LED shows the phase code (toggling at 1 Hz if failed) for up to
; BMB_HOLD_S seconds; a key ends it early. Re-arms the watchdog.
hold:
%ifdef BMB_QUIET
    cmp byte [quiet],0
    jne .quiet                          ; no hold, no watchdog re-arm while silent
%endif
    push rbx
    mov edi,0x1f
    call watchdog
    say k_hold
    mov ebx,BMB_HOLD_S*2
.tick:
    mov rdi,[con_in]
    lea rsi,[key]
    mov rax,[rdi+CON_IN_READ_KEY]
    call efi_call
    test rax,rax
    jns .key
    cmp byte [failed],0
    je .steady
    test ebx,1
    jz .on
    xor edi,edi
    call led_set
    jmp .wait
.on:
.steady:
    call led_show
.wait:
    mov edi,500
    call stall_ms
    dec ebx
    jnz .tick
    say k_timeout
    pop rbx
    ret
.key:
    say k_key
    pop rbx
    ret
%ifdef BMB_QUIET
.quiet:
    ret
%endif

; ---------------------------------------------------------------------------
; Console, status line, LEDs, watchdog.

; watchdog(edi = phase): re-arm the firmware watchdog for 120 s with code
; 0x10000 + phase. Firmware resets the platform if it expires.
watchdog:
    mov esi,edi
    add esi,0x10000
    mov edi,120
    xor edx,edx
    xor ecx,ecx
    boot_call BS_SET_WATCHDOG_TIMER
    ret

; status: rewrite row 0 as "BMB S<step> P<phase> L<led> F<failed> W<writes> D<denied>".
status:
%ifdef BMB_QUIET
    cmp byte [quiet],0
    jne .quiet
%endif
    push rbx
    mov rax,[con_out]
    mov rbx,[rax+CON_OUT_MODE]
    mov eax,[rbx+MODE_CURSOR_COLUMN]
    mov [save_col],eax
    mov eax,[rbx+MODE_CURSOR_ROW]
    mov [save_row],eax
    mov rdi,[con_out]
    xor esi,esi
    xor edx,edx
    mov rax,[rdi+CON_OUT_SET_CURSOR]
    call efi_call
    say k_status_line
    movzx eax,byte [phase]
    mov ecx,2
    call print_hex
    say k_st_led
    movzx eax,byte [led_code]
    mov ecx,1
    call print_hex
    say k_st_fail
    movzx eax,byte [failed]
    mov ecx,1
    call print_hex
    say k_st_wr
    mov eax,[wr_count]
    mov ecx,4
    call print_hex
    say k_st_deny
    mov eax,[deny_count]
    mov ecx,2
    call print_hex
    say k_st_pad
    mov rdi,[con_out]
    mov esi,[save_col]
    mov edx,[save_row]
    test edx,edx
    jnz .restore
    mov edx,1                           ; first call: body starts on row 1
    xor esi,esi
.restore:
    mov rax,[rdi+CON_OUT_SET_CURSOR]
    call efi_call
    pop rbx
    ret
%ifdef BMB_QUIET
.quiet:
    ret
%endif

; led_init: SimpleTextInputEx on the console-in handle (ConSplitter forwards
; SetState to every keyboard). Missing protocol = no LED channel.
led_init:
    mov rax,[sys_table]
    mov rdi,[rax+ST_CON_IN_HANDLE]
    lea rsi,[text_ex_guid]
    lea rdx,[text_ex]
    boot_call BS_HANDLE_PROTOCOL
    test rax,rax
    jns .ok
    mov qword [text_ex],0
    say k_no_leds
.ok:
    ret

; led_set(edi = 3-bit code): bit 0 NumLock, bit 1 CapsLock, bit 2 ScrollLock
; (the HID LED report bits the Comet's keyboard gadget exposes at /api/hid).
led_set:
    cmp qword [text_ex],0
    je .out
    mov eax,TOGGLE_VALID
    test edi,1
    jz .caps
    or eax,TOGGLE_NUM
.caps:
    test edi,2
    jz .scroll
    or eax,TOGGLE_CAPS
.scroll:
    test edi,4
    jz .set
    or eax,TOGGLE_SCROLL
.set:
    mov [led_state],al
    mov rdi,[text_ex]
    lea rsi,[led_state]
    mov rax,[rdi+TXT_EX_SET_STATE]
    call efi_call
.out:
    ret

led_show:
    movzx edi,byte [led_code]
    call led_set
    call status
    ret

; Alive pattern: three all-on/all-off blinks of 250 ms, then (S2 only) every
; code 0-7 for 400 ms so the Mac-side log proves all three bits.
led_selftest:
    push rbx
    mov ebx,3
.blink:
    mov edi,7
    call led_set
    mov edi,250
    call stall_ms
    xor edi,edi
    call led_set
    mov edi,250
    call stall_ms
    dec ebx
    jnz .blink
%if BMB_STEP == 2
    say k_led_sweep
    xor ebx,ebx
.sweep:
    mov edi,ebx
    call led_set
    mov edi,400
    call stall_ms
    inc ebx
    cmp ebx,8
    jb .sweep
    xor edi,edi
    call led_set
%endif
    pop rbx
    ret

print_version:
    say k_fw
    say k_frts
    mov eax,FRTS_VIDMEM_OFFSET
    mov ecx,8
    call print_hex
    say k_pmu
    mov eax,PMU_RESERVED
    mov ecx,8
    call print_hex
    say k_nonwpr
    mov eax,NONWPR_HEAP
    mov ecx,8
    call print_hex
    say k_heap
    mov eax,GSP_FW_HEAP
    mov ecx,8
    call print_hex
    say k_nl
    say k_allow
    lea rbx,[allow_list]
.entry:
    lea rax,[allow_end]
    cmp rbx,rax
    jae .end
    show k_space,[rbx],6
    test byte [rbx+8],ALLOW_ANY
    jnz .any
    test byte [rbx+8],ALLOW_FLUSH_HI
    jnz .flush_hi
    test byte [rbx+8],ALLOW_FLUSH_LO
    jnz .flush_lo
    show k_eq,[rbx+4],8
    jmp .next
.any:
    say k_any
    jmp .next
.flush_hi:
    say k_allow_hi
    jmp .next
.flush_lo:
    say k_allow_lo
.next:
    add rbx,ALLOW_ENTRY
    jmp .entry
.end:
    lea rax,[allow_end]
    lea rdx,[allow_list]
    cmp rax,rdx
    jne .nl
    say k_none
.nl:
    say k_nl
    ret

; puts: NUL-terminated ASCII at rdi through ConOut, LF -> CR LF.
puts:
%ifdef BMB_QUIET
    cmp byte [quiet],0
%ifdef PUTS_TEE
    jne .tee                            ; silent: the host buffer, and the console once live
%else
    jne probe_append                    ; silent: into the host buffer
%endif
%endif
.con:
    push rbx
    push rsi
    push rdi
    lea rbx,[wide]
.char:
    movzx eax,byte [rdi]
    inc rdi
    test eax,eax
    jz .last
    cmp eax,10
    jne .store
    mov word [rbx],13
    add rbx,2
.store:
    mov [rbx],ax
    add rbx,2
    lea rax,[wide+(WIDE_CHARS-3)*2]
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
%ifdef PUTS_TEE
.tee:
    call probe_append                   ; keeps rdi: the RAM log has every line
    cmp byte [lg_live],0                ; set only by bar1_phys, BAR1 read back physical
    jne .con
    ret
%endif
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

; puts16: NUL-terminated UTF-16 at rdi through ConOut.
puts16:
%ifdef BMB_QUIET
    cmp byte [quiet],0
    jne .quiet
%endif
    push rsi
    push rdi
    mov rsi,rdi
    mov rdi,[con_out]
    mov rax,[rdi+CON_OUT_OUTPUT_STRING]
    call efi_call
    pop rdi
    pop rsi
    ret
%ifdef BMB_QUIET
.quiet:
    ret
%endif

; print_hex: the low ecx nibbles of rax.
print_hex:
    push rdi
    lea rdi,[digits+20]
    mov byte [rdi],0
    lea r8,[hex_digits]
.digit:
    dec rdi
    mov edx,eax
    and edx,15
    mov dl,[r8+rdx]
    mov [rdi],dl
    shr rax,4
    dec ecx
    jnz .digit
    call puts
    pop rdi
    ret

; fmt_hex(rax, ecx = nibbles, 0 = no leading zeros) -> rsi = NUL-terminated
; digits (in the digits buffer).
fmt_hex:
    lea rsi,[digits+20]
    mov byte [rsi],0
    lea r8,[hex_digits]
    mov r9d,ecx
.d:
    dec rsi
    mov edx,eax
    and edx,15
    mov dl,[r8+rdx]
    mov [rsi],dl
    shr rax,4
    test r9d,r9d
    jz .compact
    dec r9d
    jnz .d
    ret
.compact:
    test rax,rax
    jnz .d
    ret

; print_hexc: rax in hex without leading zeros.
print_hexc:
    push rdi
    xor ecx,ecx
    call fmt_hex
    mov rdi,rsi
    call puts
    pop rdi
    ret

; print_dec: rax as unsigned decimal.
print_dec:
    push rdi
    lea rdi,[digits+20]
    mov byte [rdi],0
    mov ecx,10
.digit:
    xor edx,edx
    div rcx
    add dl,'0'
    dec rdi
    mov [rdi],dl
    test rax,rax
    jnz .digit
    call puts
    pop rdi
    ret

; print_digest: 32 bytes at rsi as hex, then a newline.
print_digest:
    push rbx
    push rsi
    mov ebx,32
.b:
    pop rsi
    movzx eax,byte [rsi]
    inc rsi
    push rsi
    mov ecx,2
    call print_hex
    dec ebx
    jnz .b
    pop rsi
    say k_nl
    pop rbx
    ret

; dump_fsp_scratch: NV_PFSP_FALCON_COMMON_SCRATCH_GROUP_2(0..3), reads only
; (gb202 dev_fsp_pri.h:27; no decode in OG610 or nouveau). Printed at B0, after
; B6 and in every GSP state report, so a change can be placed in time.
dump_fsp_scratch:
    push rbx
    say k_scratch
    xor ebx,ebx
.r:
    lea edi,[NV_PFSP_SCRATCH_GROUP_2+rbx*4]
    call gpu_rd32
    show k_space,eax,8
    inc ebx
    cmp ebx,4
    jb .r
    say k_nl
    pop rbx
    ret

; print_flush(rdi = label): NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO and _HI,
; reads only.
print_flush:
    call puts
    mov edi,NV_PFB_FBHUB0_FLUSH_LO
    call gpu_rd32
    show k_flush_lo,eax,8
    mov edi,NV_PFB_FBHUB0_FLUSH_HI
    call gpu_rd32
    show k_flush_hi,eax,8
    say k_nl
    ret

%include "drivers/nvidia_gb20x/bmb_gpu.inc"
%include "drivers/nvidia_gb20x/bmb_build.inc"
%include "drivers/nvidia_gb20x/bmb_sha256.inc"
%if BMB_STEP >= 8
%include "drivers/nvidia_gb20x/bmb_rm.inc"
%endif
%if BMB_STEP >= 9
%include "drivers/nvidia_gb20x/bmb_m2.inc"
%endif
%ifdef BMB_SIM
%include "drivers/nvidia_gb20x/bmb_sim.inc"
%endif
%ifdef BMB_QUIET
%include "drivers/nvidia_gb20x/bmb_probe.inc"
%endif
%ifdef BMB_LOG
%include "drivers/nvidia_gb20x/bmb_log.inc"
%endif
%include "drivers/nvidia_ga10x/r610_rpc.asm"
%include "drivers/nvidia_ga10x/radix3.asm"
%ifdef BMB_ENGINE
%include "drivers/nvidia_gb20x/gb20x_m3_bmb.inc"   ; M3: net, loader, engine HAL, blob loader
%endif

; Allowed BAR0 writes for this step (section 2.1). In .text, so read-only
; at run time; sorted by offset. dd offset, dd value, dd flags (ALLOW_ANY = any
; value; ALLOW_FLUSH_HI/LO = only that half of the D11 device address, checked
; in gpu_wr32 against buf_dev, the value field unused).
align 4, db 0
allow_list:
%if BMB_STEP >= 6
    dd NV_GSP_FALCON_OS,0,0             ; W7 FALCON_OS = appVersion 0
    dd NV_GSP_QUEUE_HEAD0,0,0           ; W8 doorbell
%endif
%if BMB_STEP >= 4
    dd NV_PFB_FBHUB0_FLUSH_LO,0,ALLOW_FLUSH_LO  ; W11 flush page LO = D11 device address 31:0
    dd NV_PFB_FBHUB0_FLUSH_HI,0,ALLOW_FLUSH_HI  ; W10 flush page HI = D11 device address 63:32
    dd NV_PFSP_EMEMC0,EMEMC_AINCW,0     ; W2 EMEM write window, auto-increment
    dd NV_PFSP_EMEMC0,EMEMC_AINCR,0     ; W2 EMEM read window, auto-increment
    dd NV_PFSP_EMEMD0,0,ALLOW_ANY       ; W3 COT dwords
    dd NV_PFSP_QUEUE_HEAD0,0,0          ; W5
    dd NV_PFSP_QUEUE_TAIL0,COT_TAIL,0   ; W4
    dd NV_PFSP_MSGQ_HEAD0,0,0           ; W6
    dd NV_PFSP_MSGQ_TAIL0,0,0           ; W6
%endif
%if BMB_STEP >= 9
    dd M2_BAR1_BLOCK,0,0                ; W13 BAR1 block LOW = 0: physical mode, VID_MEM (bar1_phys)
    dd M2_DOORBELL,0,ALLOW_TOKEN        ; W12 usermode doorbell = a work-submit token GSP returned
%endif
allow_end:

; sha256 pins of the seven media files (tests/bmb_blobs.py pins), read-only.
%include "bmb-pins.inc"
PIN_COUNT equ BMB_PIN_COUNT

align 4096, db 0
; One DIR64 fixup on the first data qword, which entry checks.
reloc_page:
    dd data_page-image,12
    dw 0xa000,0
align 4096, db 0
data_page:
    dq PREFERRED_BASE+entry-image


buf_pages_tab:
    dq (FMC_BYTES+4095)/4096            ; D1 FMC image
    dq 1                                ; D2 GSP_FMC_BOOT_PARAMS
    dq 1                                ; D3 GspFwWprMeta
    dq ELF_PAGES                        ; D4 GSP.ELF, .fwimage at +0x1000
    dq RADIX_PAGES                      ; D5 radix3
    dq 1                                ; D6 signature
    dq (RMBOOT_BYTES+4095)/4096         ; D7 GspRmBoot
    dq D8_PAGES                         ; D8 LIBOS args + logs
    dq 1                                ; D9 RMARGS
    dq 129                              ; D10 queues
    dq 1                                ; D11 sysmem flush page
buf_names:
    db ' FMC   ',0,' PARAMS',0,' WPRMET',0,' GSPELF',0,' RADIX3',0
    db ' SIGN  ',0,' RMBOOT',0,' LIBOS ',0,' RMARGS',0,' QUEUES',0
    db ' FLUSH ',0

; LIBOS3 logs (REPO M1b sizes): dw first page in D8, dw pages, tag (8 bytes).
libos_logs:
    dw 1,16
    db 'LOGINIT',0
    dw 17,64
    db 'LOGINTR',0
    dw 81,64
    db 'LOGRM',0,0,0
    dw 145,16
    db 'LOGMNOC',0
    dw 161,16
    db 'LOGDBG',0,0
    dw 177,1
    db 'LOGROOT',0
    dw 178,1
    db 'LOGRMON',0
    dw 179,16
    db 'LOGKRNL',0
dl_order: db 7,2,0                      ; dump order: LOGKRNL, LOGRM, LOGINIT
k_tag_rmargs: db 'RMARGS',0

; SET_REGISTRY body: REPO data.inc gsp_reg_tbl_default, same bytes.
align 4, db 0
reg_table:
    dd reg_table_end-reg_table
    dd 3
    dd reg_s0-reg_table
    db 1,0,0,0
    dd 1,4
    dd reg_s1-reg_table
    db 1,0,0,0
    dd 1,4
    dd reg_s2-reg_table
    db 1,0,0,0
    dd 1,4
reg_s0: db 'RMSecBusResetEnable',0
reg_s1: db 'RMForcePcieConfigSave',0
reg_s2: db 'RMDevidCheckIgnore',0
reg_table_end:
REG_TABLE_BYTES equ reg_table_end-reg_table

; Payload dwords per CPU sequencer opcode (570 rmgspseq.h:92-100).
seq_payload: db 2,3,5,1,2,0,0,0,0

align 8, db 0
zero8: times 8 dq 0
fw_name: db FW_NAME,0
s_fwimage: db '.fwimage',0
s_fwversion: db '.fwversion',0
s_fwsig: db '.fwsignature_gb20x',0
pci_io_guid: dd 0x4cf5b200
    dw 0x68b8,0x4ca5
    db 0x9e,0xec,0xb2,0x3e,0x3f,0x50,0x02,0x9a
loaded_image_guid: dd 0x5b1b31a1
    dw 0x9562,0x11d2
    db 0x8e,0x3f,0x00,0xa0,0xc9,0x69,0x72,0x3b
sfs_guid: dd 0x964e5b22
    dw 0x6459,0x11d2
    db 0x8e,0x39,0x00,0xa0,0xc9,0x69,0x72,0x3b
file_info_guid: dd 0x09576e92
    dw 0x6d3f,0x11d2
    db 0x8e,0x39,0x00,0xa0,0xc9,0x69,0x72,0x3b
text_ex_guid: dd 0xdd9e7534
    dw 0x7762,0x4698
    db 0x8c,0x14,0xf5,0x85,0x17,0xa6,0x25,0xaa
hex_digits: db '0123456789ABCDEF'
align 4, db 0
sha256_init:
    dd 0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a
    dd 0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19
sha256_k:
    dd 0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5
    dd 0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174
    dd 0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da
    dd 0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967
    dd 0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85
    dd 0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070
    dd 0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3
    dd 0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2

%defstr BMB_STEP_STR BMB_STEP
k_banner:
    db 'BM-B S',BMB_STEP_STR,' fw ',FW_NAME,': GB202 GSP boot from UEFI boot services.',10
    db 'Never: ExitBootServices, cli/hlt, port I/O, PCI config writes, fan/clock/power/fuse/VBIOS.',10
%ifdef BMB_SIM
    db '*** TEST BUILD: SIMULATED GPU, NOT FOR HARDWARE ***',10
%endif
    db 0
k_reloc: db 'Image relocation mismatch; stopping.',10,0
k_fw: db 'Version table: fw ',FW_NAME,0
k_frts: db ' FRTS ',0
k_pmu: db ' pmuReserved ',0
k_nonwpr: db ' nonWprHeap ',0
k_heap: db ' gspFwHeap ',0
k_allow: db 'Allowed MMIO writes:',0
k_any: db '=any',0
k_allow_hi: db '=D11hi',0
k_allow_lo: db '=D11lo',0
k_none: db ' none',0
k_led_sweep: db 'LED self-test: alive blinks done, code sweep 0-7.',10,0
k_no_leds: db 'No SimpleTextInputEx on ConIn: LED channel off.',10,0
k_status_line: db 'BMB S',BMB_STEP_STR,' P',0
k_st_led: db ' L',0
k_st_fail: db ' F',0
k_st_wr: db ' W',0
k_st_deny: db ' D',0
k_st_pad: db '          ',0
k_b0: db 'B0 preflight (reads only)',10,0
k_gpu: db 'GPU ',0
k_rev: db ' rev ',0
k_sub: db ' sub ',0
k_no_gpu: db 'No GB202: no 10de display device with arch 0x1B.',10,0
k_fg_skip: db '10de display device not taken: ',0
k_fg_cmd: db ' cmd ',0
k_fg_b42: db ' BOOT_42 ',0
k_fg_rderr: db ' Mem.Read errors ',0
k_cmd: db 'PCI command ',0
k_cmd_after: db 'PCI command after restore ',0
k_bm_off_status: db 'Attributes Disable BUS_MASTER status ',0
k_attr: db ' attributes ',0
k_bar0: db 'BAR0 ',0
k_bar1: db 'FB ',0
k_bar2: db ' INST ',0
k_len: db ' len ',0
k_boot0: db 'BOOT_0 ',0
k_boot0_sp: db ' BOOT_0 ',0
k_boot42: db ' BOOT_42 ',0
k_vram: db ' VRAM MiB ',0
k_fspver: db ' FSP ucode ',0
k_i2cs: db 'I2CS ',0
k_wpr2: db ' WPR2 pfb/hub ',0
k_slash: db '/',0
k_hwcfg2: db ' HWCFG2 ',0
k_fspq: db 'FSP queue ',0
k_msgq: db ' msgq ',0
k_fmcerr: db ' FMC_ERROR ',0
k_b0_ok: db 'B0 ok: FSP up, WPR2 down, target mask held, queues idle.',10,0
k_e_attr: db 'X0: Attributes(Get) failed.',10,0
k_e_cmd: db 'X0: PCI command must have memory decode on and bus master off.',10,0
k_e_arch: db 'X0: PMC_BOOT_42 architecture is not 0x1B.',10,0
k_e_fsp: db 'X0: FSP boot not complete after 5 s.',10,0
k_e_wpr2: db 'X0: WPR2 already up (GSP ran since the last reset); not touching it.',10,0
k_e_hwcfg2: db 'X0: HWCFG2 is not the FSP target mask 0xBADF41xx.',10,0
k_e_queue: db 'X0: FSP queue or message queue not idle.',10,0
k_e_fmcerr: db 'X0: FMC error scratch nonzero.',10,0
k_b1: db 'B1 load and hash (no GPU access)',10,0
k_bytes: db ' bytes ',0
k_sha_ok: db ' sha256 ok',10,0
k_sha_bad: db ' sha256 MISMATCH: ',0
k_e_alloc: db 'X0: AllocateBuffer failed for D',0
k_status: db ' status ',0
k_e_map: db 'X0: Map failed for D',0
k_e_map_short: db 'X0: Map returned a short or unaligned mapping for D',0
k_e_volume: db 'X0: cannot open the boot media file system.',10,0
k_e_open: db 'X0: missing file ',0
k_e_size: db 'X0: wrong size: ',0
k_e_read: db 'X0: read failed or short.',10,0
k_elf: db 'GSP.ELF sections ok: .fwimage, .fwversion ',FW_NAME,', .fwsignature_gb20x at ',0
k_e_elf: db 'X0: GSP.ELF sections do not match the version table.',10,0
k_e_desc: db 'X0: GspRmBoot desc appVersion is not 0.',10,0
k_b2: db 'B2 map and build (no GPU access)',10,0
k_d: db 'D',0
k_pages: db ' pages ',0
k_host: db ' host ',0
k_dev: db ' dev ',0
k_iommu_same: db 'IOMMU: device address == host address for all 11 buffers.',10,0
k_iommu_diff: db 'IOMMU: device address != host address (translated) for buffers: ',0
k_e_radix: db 'X0: radix3 build failed.',10,0
k_e_prefill: db 'X0: CMDQ pre-fill failed.',10,0
k_cot1: db 'COT v',0
k_cot2: db ' size ',0
k_cot3: db ' fmc ',0
k_cot4: db ' frts vid ',0
k_cot5: db ' bootargs ',0
k_cot6: db 'COT hash ',0
k_cot7: db '.. pkey ',0
k_cot8: db '.. sig ',0
k_wpr1: db 'WprMeta radix3 ',0
k_size: db ' size ',0
k_wpr2m: db ' rmboot ',0
k_wpr3: db 'WprMeta code ',0
k_wpr4: db ' data ',0
k_wpr5: db ' manifest ',0
k_wpr6: db ' sig ',0
k_wpr7: db 'WprMeta nonWpr ',0
k_wpr8: db ' heap ',0
k_wpr9: db ' frts ',0
k_wpr10: db ' vga ',0
k_wpr11: db ' pmu ',0
k_fmc1: db 'FMC params target ',0
k_fmc2: db ' desc ',0
k_fmc3: db ' rmboot ',0
k_fmc4: db ' rm target ',0
k_fmc5: db ' bootargs ',0
k_q1: db 'CMDQ write ptr ',0
k_q2: db ' RPCs queued ',0
k_s2_done: db 'S2 dry run done: no GPU writes, bus master untouched. Freeing buffers.',10,0
k_b3: db 'B3 bus master on (PciIo Attributes Enable)',10,0
k_e_bm: db 'X0: bus master did not turn on; attributes restored.',10,0
k_e_bm_off: db 'Bus master did not turn off on restore.',10,0
k_s3_done: db 'S3 done: bus master on then off through firmware.',10,0
k_s3_restore_fail: db 'S3: restore failed; holding without freeing buffers.',10,0
k_b4: db 'B4 COT to FSP',10,0
k_b4f: db 'B4 sysmem flush page: HI 0x8A1D5C then LO 0x8A1D58 = D11 device address',10,0
k_flush_b0: db 'FLUSH B0',0
k_flush_read: db 'FLUSH read back',0
k_flush_wrote: db 'FLUSH wrote    ',0
k_flush_lo: db ' lo ',0
k_flush_hi: db ' hi ',0
k_flush_ok: db 'FLUSH ok: read-back equals the D11 device address.',10,0
k_e_flush_rb: db 'X0: sysmem flush read-back differs; no FSP write made.',10,0
k_e_flush_denied: db 'X0: sysmem flush write refused by the allow-list; no FSP write made.',10,0
k_cot_sent: db 'COT sent (217 dwords).',10,0
k_reply: db 'FSP reply bytes ',0
k_b4_ok: db 'B4 ok: FSP accepted the COT.',10,0
k_e_fsp_busy: db 'X1: FSP queue busy.',10,0
k_e_fsp_noreply: db 'X1: no FSP reply in 5 s.',10,0
k_e_fsp_reply: db 'X1: FSP reply rejected, errorCode',0
k_e_denied: db 'X1: write refused by the allow-list.',10,0
k_denied: db 'DENIED write +',0
k_scratch: db 'FSP scratch group 2:',0
k_b5: db 'B5 wait for target mask release',10,0
k_e_mask: db 'X1: target mask not released in 4 s.',10,0
k_b6: db 'B6 wait for lockdown release',10,0
k_b6_ok: db 'B6 ok: lockdown released, MAILBOX0 0, FMC_ERROR 0.',10,0
k_e_lockdown: db 'X1: lockdown not released in 4 s.',10,0
k_e_fmc: db 'X1: FMC error.',10,0
k_mb0: db ' MAILBOX0 ',0
k_mb1: db ' MAILBOX1 ',0
k_wpr2_pfb: db 'WPR2_HI pfb 0x1FA828 ',0
k_wpr2_hub: db ' hubmmu 0x88A828 ',0
k_s4_done: db 'S4 done: COT accepted, lockdown released. No doorbell, no RPC.',10,0
k_b7: db 'B7 FALCON_OS and doorbell',10,0
k_cpuctl: db 'RISC-V CPUCTL ',0
k_cpuctl_sp: db ' CPUCTL ',0
k_q_cmdw: db 'CMDQ wptr ',0
k_q_gspr: db ' GSP rptr ',0
k_q_statw: db ' STATQ wptr ',0
k_q_cpur: db ' CPU rptr ',0
k_e_inactive: db 'X1: RISC-V not active.',10,0
k_b8: db 'B8 wait for GSP_INIT_DONE',10,0
k_event: db 'event ',0
k_res: db ' result ',0
k_lockdown: db ' lockdown ',0
k_eng: db ' eng ',0
k_psize: db ' size ',0
k_bar: db '  |',0
k_errstr: db ' errString: ',0
%if BMB_STEP >= 9
k_xid: db ' Xid ',0
k_xid_prev: db ' prev ',0
k_rl_id: db ' runlist ',0
k_chid: db ' chid ',0
k_gfid: db ' gfid ',0
k_level: db ' level ',0
k_scope: db ' scope ',0
k_fault: db '  RC MMU fault address ',0
k_under: db '_',0
k_ftype: db ' type ',0
k_journal: db ' journal bytes ',0
k_rtype: db ' type ',0
k_rvalue: db ' value ',0
k_ev_short: db ' (payload short)',10,0
%endif
k_init_done: db 'GSP_INIT_DONE result ',0
k_e_init_to: db 'X1: no GSP_INIT_DONE in 10 s.',10,0
k_e_init_fail: db 'B8: GSP-RM init failed, NV_STATUS ',0
%defstr BMB_HOLD_STR BMB_HOLD_S
k_dl_puts: db 'LIBOS put:',0
k_dl_sum: db 'Log dump: ',0
k_dl_sum_k: db ' pages (KRNL ',0
k_dl_sum_r: db ' RM ',0
k_dl_sum_i: db ' INIT ',0
%ifdef BMB_QUIET
%if BMB_STEP >= 7
k_dl_sum_e: db ').',10,0                ; the probe and the log hold no page
%else
k_dl_sum_e: db '), hold ',BMB_HOLD_STR,' s each, key = next page.',10,0
%endif
%else
k_dl_sum_e: db '), hold ',BMB_HOLD_STR,' s each, key = next page.',10,0
%endif
k_put: db ' put ',0
k_dl_comma: db ', ',0
k_dl_qwords: db ' qwords, ',0
k_dl_records: db ' records, page ',0
k_dl_cut1: db ', oldest ',0
k_dl_cut2: db ' lines cut',0
k_dl_empty: db '(empty)',10,0
k_dl_raw: db '?',0
k_dl_pipe: db '|',0
k_seq: db 'RUN_CPU_SEQUENCER ops:',0
k_at: db '@',0
k_e_seq: db 'X1: CPU sequencer refused (write op or malformed).',10,0
k_b9: db 'B9 report',10,0
k_s6_done: db 'S6 done: GSP-RM INIT_DONE. No unload in S6.',10,0
k_b10: db 'B10 unload',10,0
k_b10_ok: db 'B10 ok: unload reply result 0, GSP suspended, RISC-V halted.',10,0
k_e_unload: db 'X1: unload did not complete.',10,0
k_e_unload_send: db 'B10: unload RPC not sent (CMDQ full or doorbell refused).',10,0
k_e_unload_reply: db 'B10: no unload reply in 10 s.',10,0
k_unload_res: db 'unload reply result ',0
k_mb0_b10: db 'MAILBOX0 ',0
k_suspended: db ' suspended',10,0
k_not_suspended: db ' not suspended after 2 s',10,0
k_halted: db ' halted',10,0
k_not_halted: db ' not halted after 4 s',10,0
k_b11: db 'B11 post-unload reads',10,0
k_x2: db 'X2: GSP halted, bus master off; freeing buffers.',10,0
k_x0: db 'Exit X0.',10,0
k_x2_exit: db 'Exit X2.',10,0
k_x1: db 'Exit X1: GPU state may have changed; cold reset after the hold.',10,0
k_reset: db 'ResetSystem(EfiResetCold).',10,0
k_hold: db 'Holding for capture: any key ends it early.',10,0
k_timeout: db 'Hold timed out.',10,0
k_key: db 'Key pressed.',10,0
k_return: db 'Returning EFI_SUCCESS to firmware.',10,0
k_eq: db '=',0
k_colon: db ':',0
k_dot: db '.',0
k_space: db ' ',0
k_nl: db 10,0
%ifdef BMB_SIM
%include "drivers/nvidia_gb20x/bmb_sim_data.inc"
%endif
%ifdef BMB_PROBE
BMB_PROBE_DATA
%endif
%ifdef BMB_LOG
BMB_LOG_DATA
%endif
%if BMB_STEP >= 8
BMB_RM_DATA
%endif
%if BMB_STEP >= 9
BMB_M2_DATA
%endif
%ifdef BMB_ENGINE
M3B_DATA
%endif
align 512, db 0
data_end:
absolute data_end
image_handle: resq 1
sys_table: resq 1
con_in: resq 1
con_out: resq 1
bs: resq 1
text_ex: resq 1
handle_count: resq 1
handles: resq 1
pci_io: resq 1
location: resq 4
resources: resq 1
saved_attr: resq 1
bar_base: resq 3
bar_len: resq 3
loaded_image: resq 1
sfs: resq 1
root_dir: resq 1
file: resq 1
info_bytes: resq 1
read_bytes: resq 1
map_bytes: resq 1
frame_list: resq 1
sig_off: resq 1
tx_len: resq 1
key: resq 1
dest: resq 8
buf_pages: resq NBUF
buf_host: resq NBUF
buf_dev: resq NBUF
buf_map: resq NBUF
cfg_id: resd 1
cfg_class: resd 1
cfg_subsys: resd 1
fg_cmd0: resd 1
fg_boot42: resd 1
cfg_cmd: resd 1
cfg_value: resd 1
pcie_linkcap: resd 1
pcie_devctl2: resd 1
boot42: resd 1
rd_value: resd 1
rd_errors: resd 1
wr_value: resd 1
wr_count: resd 1
deny_count: resd 1
deny_off: resd 1
deny_val: resd 1
last_rd: resd 1
last_mb0: resd 1
last_event: resd 1
last_event_len: resd 1
want_event: resd 1
reply_bytes: resd 1
seq_writes: resd 1
save_col: resd 1
save_row: resd 1
tx_seq: resd 1
rpc_seq: resd 1
fsp_reply: resd 5
phase: resb 1
led_code: resb 1
led_state: resb 1
failed: resb 1
bm_on: resb 1
link_peer: resb 1
event_bad: resb 1
fmc_error: resb 1
x2_done: resb 1
buf_allocated: resb 1
buf_mapped: resb 1
alignb 16
digest: resb 32
sha_state: resb 32
digits: resb 24
fmc_hash: resb 64
fmc_sig: resb 128
fmc_pkey: resb 128
rm_desc: resb 128
INFO_BUF equ 512
info_buf: resb INFO_BUF
cot_msg: resb 1024
sysinfo_in: resb 128
sysinfo_buf: resb 1024
wide: resw WIDE_CHARS
text_buf: resb EV_ERRSTR_MAX+16
alignb 16
tx_wire: resb 65536
rx_wire: resb 65536
; Log dump state (init_fail_report).
dl_buf: resq 1
dl_put: resq 1
dl_base: resq 1
dl_tag: resq 1
dl_n: resd 1
dl_count: resd 1
dl_raw: resd 1
dl_recs: resd 1
dl_lines: resd 1
dl_slot: resd 1
dl_page: resd 1
dl_logpage: resd 1
dl_total: resd 1
dl_left: resd 1
dl_pg_line: resd 1
dl_skip_left: resd 1
dl_pages: resd 3
dl_skip: resd 3
lb_len: resd 1
dl_print: resb 1
alignb 16
lb_buf: resb 96
lb_tok: resb 24
rec_start: resd 16384                   ; record starts; at most 32767/2 per log
%ifdef BMB_SIM
%include "drivers/nvidia_gb20x/bmb_sim_bss.inc"
%endif
%ifdef BMB_QUIET
BMB_PROBE_BSS
%endif
%ifdef BMB_LOG
BMB_LOG_BSS
%endif
%if BMB_STEP >= 8
BMB_RM_BSS
%endif
%if BMB_STEP >= 9
BMB_M2_BSS
%endif
%imacro reserve_align 1
    resb (-($-image)) & (%1-1)
%endmacro
%ifdef BMB_ENGINE
M3B_BSS
%endif
reserve_align 4096
virtual_end:
