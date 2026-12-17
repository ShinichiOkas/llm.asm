; ============================================================================
; src/sandbox.asm — Ring 3 Hardware Sandbox, 4 KiB User Paging & Trap Recovery
; Zero-App Ephemeral OS (Stage 1) — Pure x86-64 NASM
;
; Enforces strict hardware isolation:
;   - User ABI + InputState (0x10000000): 4 KiB RO + NX
;   - User Code             (0x10010000): 64 KiB RX (W^X)
;   - User Exit Trampoline  (0x10020000): 4 KiB RX (`xor edi,edi; xor eax,eax; int 0x80`)
;   - User Scratch/Heap     (0x10100000): 1 MiB RW + NX
;   - User Stack            (0x10300000): 64 KiB RW + NX (unmapped guard pages +/-4K)
;   - User Framebuffer      (0x20000000): 736 pages RW + NX -> LFB + 32*4096 (guards +/-4K)
;   - Kernel RAM, HUD rows 0..31, APIC, unmapped pages -> hardware #PF in Ring 3!
;   - Any Ring 3 fault (#PF/#UD/#DE/#GP/etc.), int 0x80, ESC, or APIC timeout
;     cleanly unwinds back to sandbox_run() in Ring 0 with full forensics.
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern pml4_table
extern pd_tables
extern tss64
extern ring0_trap_stack_top
extern g_lfb_phys
extern g_apic_base
extern g_esc_pressed
extern ps2_poll_all
extern serial_write_cstr
extern serial_write_hex64
extern serial_putc
extern fb_draw_hud_bar

global sandbox_init
global sandbox_run
global sandbox_reset_160
global sandbox_run_frame160
global g_fb160_buf
global isr_exception_handler
global isr_apic_timer
global isr_user_exit
global isr_spurious
global g_abi_page
global g_user_code_buf
global g_sandbox_active

section .text

; ----------------------------------------------------------------------------
; void sandbox_init(void)
; Builds 4 KiB user page tables, populates exit trampoline & static ABI fields,
; hooks user PTs into pd_tables[0], and flushes CR3.
; ----------------------------------------------------------------------------
sandbox_init:
    push    rbx
    push    r12

    ; Zero all 4 user page tables (4 * 4096 bytes)
    lea     rdi, [rel pt_user_main]
    xor     eax, eax
    mov     ecx, (5 * 4096) / 4
    rep     stosd

    ; --- 1. Populate pt_user_main (covers VA 0x10000000 .. 0x101FFFFF) ---
    ; Index 0 (0x10000000): g_abi_page -> P | U | NX (Read-Only + Non-Exec!)
    lea     rax, [rel g_abi_page]
    mov     rcx, PTE_P | PTE_U | PTE_NX
    or      rax, rcx
    mov     [rel pt_user_main + 0 * 8], rax

    ; Indices 16..31 (0x10010000..0x1001FFFF): g_user_code_buf -> P | U (RX only, W^X!)
    lea     rax, [rel g_user_code_buf]
    mov     rcx, PTE_P | PTE_U
    or      rax, rcx
    lea     rdi, [rel pt_user_main + 16 * 8]
    mov     ebx, USER_CODE_PAGES
.map_code:
    mov     [rdi], rax
    add     rax, 4096
    add     rdi, 8
    dec     ebx
    jnz     .map_code

    ; Index 32 (0x10020000): g_user_tramp_page -> P | U (RX only!)
    lea     rax, [rel g_user_tramp_page]
    mov     rcx, PTE_P | PTE_U
    or      rax, rcx
    mov     [rel pt_user_main + 32 * 8], rax

    ; Indices 256..511 (0x10100000..0x101FFFFF): g_user_data_buf -> P | RW | U | NX
    lea     rax, [rel g_user_data_buf]
    mov     rcx, PTE_P | PTE_RW | PTE_U | PTE_NX
    or      rax, rcx
    lea     rdi, [rel pt_user_main + 256 * 8]
    mov     ebx, USER_DATA_PAGES
.map_data:
    mov     [rdi], rax
    add     rax, 4096
    add     rdi, 8
    dec     ebx
    jnz     .map_data

    ; --- 2. Populate pt_user_stack (covers VA 0x10200000 .. 0x103FFFFF) ---
    ; Indices 256..271 (0x10300000..0x1030FFFF): g_user_stack_buf -> P | RW | U | NX
    ; Note: Index 255 (0x102FF000) and Index 272 (0x10310000) remain 0 (Guard Pages!)
    lea     rax, [rel g_user_stack_buf]
    mov     rcx, PTE_P | PTE_RW | PTE_U | PTE_NX
    or      rax, rcx
    lea     rdi, [rel pt_user_stack + 256 * 8]
    mov     ebx, USER_STACK_PAGES
.map_stack:
    mov     [rdi], rax
    add     rax, 4096
    add     rdi, 8
    dec     ebx
    jnz     .map_stack

    ; --- 3. Populate pt_user_fb0 + pt_user_fb1 (covers VA 0x20000000 .. 0x203FFFFF) ---
    ; Maps exactly 736 pages -> LFB_PHYS + 32*4096 (P | RW | U | PWT | NX)
    ; Note: 0x1FFFF000 (prev PDE) is Supervisor-only; 0x202E0000..0x203FFFFF are Unmapped (0)!
    mov     rax, [rel g_lfb_phys]
    add     rax, HUD_ROWS * FB_STRIDE
    mov     rcx, PTE_P | PTE_RW | PTE_U | PTE_NX
    or      rax, rcx
    lea     rdi, [rel pt_user_fb0]
    mov     ebx, 512
.map_fb0:
    mov     [rdi], rax
    add     rax, 4096
    add     rdi, 8
    dec     ebx
    jnz     .map_fb0

    lea     rdi, [rel pt_user_fb1]
    mov     ebx, APP_FB_PAGES - 512     ; 736 - 512 = 224 pages
.map_fb1:
    mov     [rdi], rax
    add     rax, 4096
    add     rdi, 8
    dec     ebx
    jnz     .map_fb1

    ; --- 4. Hook 4 user PTs into pd_tables[0] ---
    lea     r12, [rel pd_tables]

    lea     rax, [rel pt_user_main]
    or      rax, PTE_P | PTE_RW | PTE_U
    mov     [r12 + 128 * 8], rax        ; 0x10000000..0x101FFFFF

    lea     rax, [rel pt_user_stack]
    or      rax, PTE_P | PTE_RW | PTE_U
    mov     [r12 + 129 * 8], rax        ; 0x10200000..0x103FFFFF

    lea     rax, [rel pt_user_fb0]
    or      rax, PTE_P | PTE_RW | PTE_U
    mov     [r12 + 256 * 8], rax        ; 0x20000000..0x201FFFFF

    lea     rax, [rel pt_user_fb1]
    or      rax, PTE_P | PTE_RW | PTE_U
    mov     [r12 + 257 * 8], rax        ; 0x20200000..0x203FFFFF

    ; --- 3b. Populate pt_user_fb160 (VA 0x20400000..0x20412FFF, 19 pages RW+NX) ---
    lea     rax, [rel g_fb160_buf]
    mov     rcx, PTE_P | PTE_RW | PTE_U | PTE_NX
    or      rax, rcx
    lea     rdi, [rel pt_user_fb160]
    mov     ebx, FB160_PAGES
.map_fb160:
    mov     [rdi], rax
    add     rax, 4096
    add     rdi, 8
    dec     ebx
    jnz     .map_fb160

    lea     rax, [rel pt_user_fb160]
    or      rax, PTE_P | PTE_RW | PTE_U
    mov     [r12 + 258 * 8], rax        ; 0x20400000..0x205FFFFF

    ; --- 5. Write User Exit Trampoline at g_user_tramp_page (0x10020000) ---
    ;   31 FF       xor edi, edi
    ;   31 C0       xor eax, eax
    ;   CD 80       int 0x80
    ;   EB FE       jmp $ (unreachable safety)
    lea     rdi, [rel g_user_tramp_page]
    mov     byte [rdi + 0], 0x31
    mov     byte [rdi + 1], 0xFF
    mov     byte [rdi + 2], 0x31
    mov     byte [rdi + 3], 0xC0
    mov     byte [rdi + 4], 0xCD
    mov     byte [rdi + 5], 0x80
    mov     byte [rdi + 6], 0xEB
    mov     byte [rdi + 7], 0xFE
    ; Frame160 exit trampoline at 0x10020010 (preserves EAX=0/1!)
    mov     byte [rdi + 0x10], 0xCD
    mov     byte [rdi + 0x11], 0x80
    mov     byte [rdi + 0x12], 0xEB
    mov     byte [rdi + 0x13], 0xFE

    ; --- 6. Initialize static ZeroAppABI fields in g_abi_page ---
    lea     rdi, [rel g_abi_page]
    mov     qword [rdi + ABI_FB_PTR],    USER_FB_VA
    mov     qword [rdi + ABI_STRIDE],    FB_STRIDE
    mov     qword [rdi + ABI_TICKS_MS],  0
    mov     qword [rdi + ABI_INPUT_PTR], USER_INPUT_VA
    mov     dword [rdi + ABI_FB_WIDTH],  APP_FB_WIDTH
    mov     dword [rdi + ABI_FB_HEIGHT], APP_FB_HEIGHT

    ; Flush TLB by reloading CR3
    mov     rax, cr3
    mov     cr3, rax

    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void sandbox_run(uint64 code_len in rdi, uint64 timeout_ms in rsi,
;                  SandboxResult *out in rdx)
; Runs code already placed in g_user_code_buf at Ring 3 (VA 0x10010000).
; ALWAYS returns cleanly to caller in Ring 0 on exit, fault, ESC, or timeout.
; ----------------------------------------------------------------------------
sandbox_run:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    cli

    ; Zero SandboxResult struct
    mov     [rel g_sandbox_result_ptr], rdx
    mov     r12, rdx
    push    rdi
    push    rsi
    mov     rdi, r12
    xor     eax, eax
    mov     ecx, SBR_SIZE / 8
    rep     stosq
    pop     rsi
    pop     rdi

    ; Zero user stack (64 KiB) and first 64 KiB of user data for clean deterministic runs
    push    rsi
    lea     rdi, [rel g_user_stack_buf]
    xor     eax, eax
    mov     ecx, (USER_STACK_PAGES * 4096) / 8
    rep     stosq

    lea     rdi, [rel g_user_data_buf]
    mov     ecx, (65536) / 8
    rep     stosq
    pop     rsi

    ; Place exit trampoline return address at top of user stack (VA 0x1030FFF8)
    lea     rax, [rel g_user_stack_buf + USER_STACK_PAGES * 4096 - 8]
    mov     qword [rax], USER_TRAMP_VA

    ; Reset dynamic ABI runtime fields (preserve current mouse_x/mouse_y!)
    lea     rax, [rel g_abi_page]
    mov     qword [rax + ABI_TICKS_MS], 0
    mov     dword [rax + 0x40 + INP_LAST_KEY], 0
    mov     dword [rax + 0x40 + INP_LAST_SCANCODE], 0
    mov     byte [rel g_esc_pressed], 0

    ; Arm sandbox control state
    mov     qword [rel g_sandbox_ticks_ms], 0
    mov     [rel g_sandbox_timeout_ms], rsi
    mov     [rel g_sandbox_kernel_rsp], rsp
    mov     dword [rel g_sandbox_active], 1

    ; Ensure TSS.RSP0 points cleanly to ring0_trap_stack_top
    lea     rax, [rel ring0_trap_stack_top]
    mov     [rel tss64 + 4], rax

    ; Reload CR3 to guarantee fresh instruction fetch of newly assembled code
    mov     rax, cr3
    mov     cr3, rax

    ; Prepare Ring 3 data segments
    mov     ax, SEL_UDATA
    mov     ds, ax
    mov     es, ax
    mov     fs, ax
    mov     gs, ax

    ; Push iretq frame for Ring 3 entry:
    ;   SS = 0x1B, RSP = 0x1030FFF8, RFLAGS = 0x202 (IF=1, IOPL=0), CS = 0x23, RIP = 0x10010000
    push    qword SEL_UDATA
    push    qword (USER_STACK_TOP_VA - 8)
    push    qword 0x0000000000000202
    push    qword SEL_UCODE
    push    qword USER_CODE_VA

    ; Pass ZeroAppABI* in RDI, zero all other GPRs (zero info leak to Ring 3)
    mov     rdi, USER_ABI_VA
    xor     eax, eax
    xor     ebx, ebx
    xor     ecx, ecx
    xor     edx, edx
    xor     esi, esi
    xor     ebp, ebp
    xor     r8d, r8d
    xor     r9d, r9d
    xor     r10d, r10d
    xor     r11d, r11d
    xor     r12d, r12d
    xor     r13d, r13d
    xor     r14d, r14d
    xor     r15d, r15d
    iretq

; Shared Ring 0 unwind target reached by exception / exit / timeout / abort handlers

; ----------------------------------------------------------------------------
; void sandbox_reset_160(void)
; Zeroes 160x120 back-buffer (76,800 B) and 64 KiB Arena (0x10100000) ONCE at
; app start. Both persist across frames during a session!
; ----------------------------------------------------------------------------
sandbox_reset_160:
    lea     rdi, [rel g_fb160_buf]
    xor     eax, eax
    mov     ecx, (FB160_PAGES * 4096) / 8
    rep     stosq
    lea     rdi, [rel g_user_data_buf]
    mov     ecx, 65536 / 8
    rep     stosq
    ; Flush TLB for fresh code fetch
    mov     rax, cr3
    mov     cr3, rax
    ret

; ----------------------------------------------------------------------------
; void sandbox_run_frame160(uint32 ticks_ms in edi, uint32 input_bits in esi,
;                           uint64 timeout_ms in rdx, SandboxResult *out in rcx)
; Runs ONE frame of Ring 3 code under v1 5-primitive contract:
;   r15 = 0x20400000 (fb_ptr 160x120 XRGB8888)
;   r14 = 640        (stride bytes)
;   r13d = input_bits (bit0=L, bit1=R, bit2=U, bit3=D, bit4=Action)
;   r12d = ticks_ms
;   exit via  /  /  (eax=0 present, eax=1 end game)
; ----------------------------------------------------------------------------
sandbox_run_frame160:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    cli
    mov     r12d, edi                   ; ticks_ms
    mov     r13d, esi                   ; input_bits
    mov     r14,  rdx                   ; timeout_ms
    mov     r15,  rcx                   ; SandboxResult*

    ; Zero SandboxResult
    mov     [rel g_sandbox_result_ptr], r15
    mov     rdi, r15
    xor     eax, eax
    mov     ecx, SBR_SIZE / 8
    rep     stosq

    ; Push Frame160 exit trampoline RA at top of user stack (fast: no 64K wipe per frame!)
    lea     rax, [rel g_user_stack_buf + USER_STACK_PAGES * 4096 - 8]
    mov     qword [rax], USER_TRAMP160_VA

    ; Arm APIC timeout watchdog
    mov     qword [rel g_sandbox_ticks_ms], 0
    mov     [rel g_sandbox_timeout_ms], r14
    mov     [rel g_sandbox_kernel_rsp], rsp
    mov     byte [rel g_esc_pressed], 0
    mov     dword [rel g_sandbox_active], 1

    lea     rax, [rel ring0_trap_stack_top]
    mov     [rel tss64 + 4], rax

    mov     ax, SEL_UDATA
    mov     ds, ax
    mov     es, ax
    mov     fs, ax
    mov     gs, ax

    push    qword SEL_UDATA
    push    qword (USER_STACK_TOP_VA - 8)
    push    qword 0x0000000000000202
    push    qword SEL_UCODE
    push    qword USER_CODE_VA

    ; Load v1 5-primitive register contract; zero all other GPRs!
    mov     r15, USER_FB160_VA          ; fb_ptr
    mov     r14, FB160_STRIDE           ; stride = 640
    ; r13d already holds input_bits, r12d already holds ticks_ms
    xor     eax, eax
    xor     ebx, ebx
    xor     ecx, ecx
    xor     edx, edx
    xor     esi, esi
    xor     edi, edi
    xor     ebp, ebp
    xor     r8d, r8d
    xor     r9d, r9d
    xor     r10d, r10d
    xor     r11d, r11d
    iretq

sandbox_unwind_to_kernel:
    cli
    cld
    mov     ax, SEL_KDATA
    mov     ds, ax
    mov     es, ax
    mov     fs, ax
    mov     gs, ax
    mov     dword [rel g_sandbox_active], 0
    mov     rsp, [rel g_sandbox_kernel_rsp]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Exception Handler (Vectors 0..31)
; Stack on entry: [rsp]=vec, [rsp+8]=err, [rsp+16]=rip, [rsp+24]=cs,
;                 [rsp+32]=rflags, [rsp+40]=rsp, [rsp+48]=ss
; ============================================================================
isr_exception_handler:
    cld
    push    rax
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    rbp
    push    r8
    push    r9
    push    r10
    push    r11
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame offsets:
    ;   +0..+112  = r15..rax (r15=0, rdi=72, rsi=80, rdx=88, rcx=96, rbx=104, rax=112)
    ;   +120 = vec, +128 = err, +136 = rip, +144 = cs, +152 = rflags, +160 = ursp

    ; Restore kernel data segments immediately
    mov     ax, SEL_KDATA
    mov     ds, ax
    mov     es, ax

    ; Did this exception come from Ring 3 while sandbox is active?
    test    qword [rsp + 144], 3
    jz      .kernel_panic
    cmp     dword [rel g_sandbox_active], 0
    je      .kernel_panic

    ; Capture full Ring 3 fault forensics into SandboxResult
    mov     rdi, [rel g_sandbox_result_ptr]
    mov     qword [rdi + SBR_REASON], SB_REASON_FAULT
    mov     rax, [rsp + 120]
    mov     [rdi + SBR_VEC], rax
    mov     rax, [rsp + 128]
    mov     [rdi + SBR_ERR], rax
    mov     rax, [rsp + 136]
    mov     [rdi + SBR_RIP], rax
    mov     rax, cr2
    mov     [rdi + SBR_CR2], rax
    mov     rax, [rsp + 160]
    mov     [rdi + SBR_RSP], rax
    mov     rax, [rsp + 152]
    mov     [rdi + SBR_RFLAGS], rax
    mov     rax, [rel g_sandbox_ticks_ms]
    mov     [rdi + SBR_TICKS_MS], rax
    mov     rax, [rsp + 112]
    mov     [rdi + SBR_RAX], rax
    mov     rax, [rsp + 104]
    mov     [rdi + SBR_RBX], rax
    mov     rax, [rsp + 96]
    mov     [rdi + SBR_RCX], rax
    mov     rax, [rsp + 88]
    mov     [rdi + SBR_RDX], rax
    mov     rax, [rsp + 80]
    mov     [rdi + SBR_RSI], rax
    mov     rax, [rsp + 72]
    mov     [rdi + SBR_RDI], rax

    jmp     sandbox_unwind_to_kernel

.kernel_panic:
    ; Fatal Ring 0 kernel exception: report on COM1 + Red HUD and halt
    mov     r12, [rsp + 120]            ; vec
    mov     r13, [rsp + 128]            ; err
    mov     r14, [rsp + 136]            ; rip
    and     rsp, -16
    lea     rdi, [rel msg_kpanic]
    call    serial_write_cstr
    mov     rdi, r12
    call    serial_write_hex64
    lea     rdi, [rel msg_krip]
    call    serial_write_cstr
    mov     rdi, r14
    call    serial_write_hex64
    lea     rdi, [rel msg_kerr]
    call    serial_write_cstr
    mov     rdi, r13
    call    serial_write_hex64
    lea     rdi, [rel msg_kcr2]
    call    serial_write_cstr
    mov     rdi, cr2
    call    serial_write_hex64
    mov     al, 10
    call    serial_putc

    mov     edi, 0x00880000
    mov     esi, 0x00FFFFFF
    lea     rdx, [rel msg_kpanic_hud]
    call    fb_draw_hud_bar
.hang:
    cli
    hlt
    jmp     .hang

; ============================================================================
; Ring 3 Exit Gate (int 0x80, IDT vector 0x80, DPL=3)
; ============================================================================
isr_user_exit:
    cld
    push    rax
    push    rdi
    mov     ax, SEL_KDATA
    mov     ds, ax
    mov     es, ax

    cmp     dword [rel g_sandbox_active], 0
    je      .ignore

    ; Stack: [rsp]=rdi, [rsp+8]=rax, [rsp+16]=rip, [rsp+24]=cs, [rsp+32]=rflags, [rsp+40]=ursp
    mov     rsi, [rel g_sandbox_result_ptr]
    mov     qword [rsi + SBR_REASON], SB_REASON_EXIT
    mov     rax, [rsp + 0]              ; exit_code from RDI
    mov     [rsi + SBR_EXIT_CODE], rax
    mov     rax, [rsp + 8]              ; frame status from RAX (0=present, 1=exit)
    mov     [rsi + SBR_RAX], rax
    mov     rax, [rsp + 16]             ; RIP
    mov     [rsi + SBR_RIP], rax
    mov     rax, [rsp + 40]             ; user RSP
    mov     [rsi + SBR_RSP], rax
    mov     rax, [rel g_sandbox_ticks_ms]
    mov     [rsi + SBR_TICKS_MS], rax
    jmp     sandbox_unwind_to_kernel

.ignore:
    pop     rdi
    pop     rax
    iretq

; ============================================================================
; Local APIC Timer ISR (1000 Hz, IDT vector 0x20)
; Increments ticks_ms, polls PS/2 keyboard + mouse into ABI, checks ESC & timeout
; ============================================================================
isr_apic_timer:
    cld
    push    rax
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    rbp
    push    r8
    push    r9
    push    r10
    push    r11
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame: +0..+112 = r15..rax, +120 = rip, +128 = cs, +136 = rflags, +144 = ursp

    mov     ax, SEL_KDATA
    mov     ds, ax
    mov     es, ax

    ; Increment monotonic tick counter & publish to ABI page
    mov     rax, [rel g_sandbox_ticks_ms]
    inc     rax
    mov     [rel g_sandbox_ticks_ms], rax
    mov     [rel g_abi_page + ABI_TICKS_MS], rax

    ; Poll PS/2 keyboard & mouse (align stack 16-byte before call: 15*8=120 + 5*8=160 -> aligned!)
    mov     rbp, rsp
    and     rsp, -16
    call    ps2_poll_all
    mov     rsp, rbp

    ; Send Local APIC EOI BEFORE potential unwind!
    mov     rax, [rel g_apic_base]
    mov     dword [rax + APIC_REG_EOI], 0

    ; If sandbox is active and we interrupted Ring 3, check ESC abort and timeout
    cmp     dword [rel g_sandbox_active], 0
    je      .resume
    test    qword [rsp + 128], 3
    jz      .resume

    ; Check ESC abort
    cmp     byte [rel g_esc_pressed], 0
    jne     .do_abort

    ; Check timeout (0 = unlimited)
    mov     rax, [rel g_sandbox_timeout_ms]
    test    rax, rax
    jz      .resume
    cmp     [rel g_sandbox_ticks_ms], rax
    jb      .resume

    ; --- Preempt Ring 3 due to Timeout! ---
    mov     rdi, [rel g_sandbox_result_ptr]
    mov     qword [rdi + SBR_REASON], SB_REASON_TIMEOUT
    mov     rax, [rsp + 120]            ; interrupted RIP
    mov     [rdi + SBR_RIP], rax
    mov     rax, [rsp + 144]            ; user RSP
    mov     [rdi + SBR_RSP], rax
    mov     rax, [rel g_sandbox_ticks_ms]
    mov     [rdi + SBR_TICKS_MS], rax
    jmp     sandbox_unwind_to_kernel

.do_abort:
    mov     rdi, [rel g_sandbox_result_ptr]
    mov     qword [rdi + SBR_REASON], SB_REASON_ABORT
    mov     rax, [rsp + 120]
    mov     [rdi + SBR_RIP], rax
    mov     rax, [rsp + 144]
    mov     [rdi + SBR_RSP], rax
    mov     rax, [rel g_sandbox_ticks_ms]
    mov     [rdi + SBR_TICKS_MS], rax
    jmp     sandbox_unwind_to_kernel

.resume:
    ; Restore user data selectors if returning to Ring 3
    test    qword [rsp + 128], 3
    jz      .ret_k
    mov     ax, SEL_UDATA
    mov     ds, ax
    mov     es, ax
.ret_k:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rbp
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    pop     rax
    iretq

isr_spurious:
    iretq

; ============================================================================
; Read-only Strings
; ============================================================================
section .rodata
msg_kpanic:     db 10, "[KERNEL PANIC] Ring 0 Exception vec=0x", 0
msg_krip:       db " RIP=0x", 0
msg_kerr:       db " ERR=0x", 0
msg_kcr2:       db " CR2=0x", 0
msg_kpanic_hud: db "KERNEL PANIC (Ring 0 fault) - see COM1 serial", 0

; ============================================================================
; Sandbox Page Tables, Backing Memory & Control State (.bss)
; ============================================================================
section .bss
alignb 4096
pt_user_main:       resb 4096           ; VA 0x10000000..0x101FFFFF
pt_user_stack:      resb 4096           ; VA 0x10200000..0x103FFFFF
pt_user_fb0:        resb 4096           ; VA 0x20000000..0x201FFFFF
pt_user_fb1:        resb 4096           ; VA 0x20200000..0x203FFFFF
pt_user_fb160:      resb 4096           ; VA 0x20400000..0x205FFFFF

alignb 4096
g_abi_page:         resb 4096           ; VA 0x10000000 (ABI + InputState)
g_user_code_buf:    resb USER_CODE_MAX  ; VA 0x10010000 (64 KiB RX)
g_user_tramp_page:  resb 4096           ; VA 0x10020000 (exit trampoline)
g_user_data_buf:    resb USER_DATA_PAGES * 4096 ; VA 0x10100000 (1 MiB)
g_user_stack_buf:   resb USER_STACK_PAGES * 4096 ; VA 0x10300000 (64 KiB)

alignb 4096
g_fb160_buf:        resb FB160_PAGES * 4096      ; VA 0x20400000 (76800 B)

alignb 8
g_sandbox_kernel_rsp:   resq 1
g_sandbox_result_ptr:   resq 1
g_sandbox_ticks_ms:     resq 1
g_sandbox_timeout_ms:   resq 1
g_sandbox_active:       resd 1
