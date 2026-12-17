bits 64
default rel
%include "fb_abi.inc"

extern fb_rect, fb_badge, fb_text, fb_meter
global demo_draw

%define BG       0x111815
%define PANEL    0x1b2520
%define RULE     0x34433a
%define INK      0xe9efe4
%define MUTED    0xa8b8ac
%define MINT     0xb3ef9e
%define ORANGE   0xffa877
%define PAPER    0xe3ebdb
%define DARK     0x202d25

; Coordinates below are in a centered console. rbx = right card x-offset.
%macro RECT 5
    mov rdi, r12
    lea esi, [r13+%1]
    lea edx, [r14+%2]
    lea ecx, [abs %3]
    mov r8d, %4
    mov r9d, %5
    call fb_rect
%endmacro
%macro TEXT 5
    lea rax, [%1]
    mov ecx, %1 %+ _len
    lea esi, [r13+%2]
    lea edx, [r14+%3]
    mov r8d, %4
    mov r9d, %5
    call label
%endmacro
%macro NUMBER 5
    mov eax, %1
    lea esi, [r13+%2]
    lea edx, [r14+%3]
    mov r8d, %4
    mov r9d, %5
    call number
%endmacro
%macro BAR 7
    mov r10d, %5
    mov [rsp+Meter.value], r10d
    mov dword [rsp+Meter.max], %6
    mov dword [rsp+Meter.track], RULE
    mov dword [rsp+Meter.fill], %7
    mov rdi, r12
    lea esi, [r13+%1]
    lea edx, [r14+%2]
    lea ecx, [abs %3]
    mov r8d, %4
    mov r9, rsp
    call fb_meter
%endmacro

section .text
; demo_draw(surface,frame,mode). Inputs describe a 240-frame simulated workload.
demo_draw:
    push rbp
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp, 40
    mov [rsp+16], edx              ; firmware path
    mov r12, rdi
    mov ebp, DEMO_LAST
    cmp esi, ebp
    cmovb ebp, esi
    mov r15d, [rdi+Surface.width]
    mov r8d, [rdi+Surface.height]
    mov ecx, r15d
    xor esi, esi
    xor edx, edx
    mov r9d, BG
    call fb_rect
    mov r13d, 48
    sub r15d, 96
    mov r14d, [r12+Surface.height]
    sub r14d, 640
    sar r14d, 1
    mov ebx, r15d
    shr ebx, 1
    add ebx, 48
    ; Logotype and active output in the masthead.
    RECT 0, 12, 5, 12, MINT
    RECT 8, 6, 5, 18, MINT
    RECT 16, 0, 5, 24, MINT
    TEXT brand, 38, 5, 1, INK
    cmp dword [rsp+16], MODE_VGA
    je .vga
    cmp dword [rsp+16], MODE_GOP
    jne .linux
    TEXT gop, r15-224, 5, 1, MUTED
    jmp .resolution
.vga:
    TEXT vga, r15-224, 5, 1, MUTED
    jmp .resolution
.linux:
    TEXT linux_name, r15-224, 5, 1, MUTED
.resolution:
    NUMBER [r12+Surface.width], r15-80, 5, 1, INK
    TEXT times_sign, r15-44, 5, 1, MUTED
    NUMBER [r12+Surface.height], r15-24, 5, 1, INK
    RECT 0, 42, r15, 1, RULE

    TEXT title, 0, 71, 2, INK
    TEXT subtitle, 0, 116, 1, MUTED
    mov rdi, r12
    lea esi, [r13+r15-130]
    lea edx, [r14+73]
    mov ecx, 130
    mov r8d, 28
    mov r9d, MINT
    call fb_badge
    cmp ebp, 30
    jb .boot_badge
    cmp ebp, 120
    jb .load_badge
    TEXT generating, r15-109, 80, 1, DARK
    jmp .cards
.boot_badge:
    TEXT booting, r15-93, 80, 1, DARK
    jmp .cards
.load_badge:
    TEXT loading, r15-93, 80, 1, DARK
.cards:
    RECT 0, 162, rbx-16, 200, PANEL
    mov eax, r15d
    sub eax, ebx
    RECT rbx, 162, rax, 200, PANEL
    TEXT loader, 24, 180, 1, MINT
    TEXT telemetry, rbx+24, 180, 1, MINT
    TEXT bus, 24, 217, 1, INK
    TEXT gguf, 24, 281, 1, INK

    ; BAR opens over the first half second; model pages over the next 1.5 s.
    imul eax, ebp, 100
    xor edx, edx
    mov ecx, 29
    div ecx
    mov edx, 100
    cmp eax, edx
    cmova eax, edx
    mov [rsp+20], eax
    BAR 24, 246, rbx-64, 6, eax, 100, MINT
    NUMBER [rsp+20], rbx-74, 217, 1, MUTED
    TEXT percent, rbx-47, 217, 1, MUTED
    lea eax, [rbp-30]
    xor edx, edx
    test eax, eax
    cmovs eax, edx
    imul eax, eax, 100
    mov ecx, 89
    div ecx
    mov edx, 100
    cmp eax, edx
    cmova eax, edx
    mov [rsp+24], eax
    BAR 24, 310, rbx-64, 6, eax, 100, ORANGE
    NUMBER [rsp+24], rbx-74, 281, 1, MUTED
    TEXT percent, rbx-47, 281, 1, MUTED

    mov eax, ebp
    call sample_rate
    NUMBER eax, rbx+24, 210, 2, INK
    TEXT speed, rbx+74, 225, 1, MUTED
    ; Small columns show the last 16 sampled throughput values.
    xor r10d, r10d
.spark:
    mov r11d, 2
    lea eax, [rbp+r10*4-60]
    call sample_rate
    test eax, eax
    jz .spark_bar
    lea r11d, [rax*2-74]
.spark_bar:
    mov [rsp+32], r10d
    lea esi, [r13+r15-150]
    lea esi, [rsi+r10*8]
    lea edx, [r14+246]
    sub edx, r11d
    mov rdi, r12
    mov ecx, 5
    mov r8d, r11d
    mov r9d, MINT
    call fb_rect
    mov r10d, [rsp+32]
    inc r10d
    cmp r10d, 16
    jb .spark
    TEXT vram, rbx+24, 281, 1, INK
    mov eax, [rsp+24]
    imul eax, eax, 12
    xor edx, edx
    mov ecx, 100
    div ecx
    mov [rsp+28], eax
    NUMBER eax, r15-126, 281, 1, MUTED
    TEXT capacity, r15-104, 281, 1, MUTED
    mov eax, r15d
    sub eax, ebx
    BAR rbx+24, 310, rax-48, 6, [rsp+28], 24, MINT

    RECT 0, 384, r15, 204, PAPER
    TEXT viewport, 24, 401, 1, DARK
    TEXT prompt, 24, 436, 1, DARK
    RECT 24, 467, r15-48, 1, 0xbdcbbb
    cmp ebp, 120
    jae .stream
    TEXT waiting, 24, 490, 1, 0x526554
    jmp .footer
.stream:
    ; Replay whole scalar-aligned prefix each tick. TextBox returns the caret.
    lea ecx, [rbp-119]
    imul ecx, ecx, 2
    mov eax, response_len
    cmp ecx, eax
    cmova ecx, eax
    sub rsp, TextBox_size
    lea eax, [r13+24]
    mov [rsp+TextBox.x], eax
    lea eax, [r14+488]
    mov [rsp+TextBox.y], eax
    lea eax, [r15-48]
    shr eax, 3
    mov [rsp+TextBox.cols], eax
    mov dword [rsp+TextBox.rows], 5
    mov dword [rsp+TextBox.scale], 1
    mov dword [rsp+TextBox.ink], DARK
    mov qword [rsp+TextBox.col], 0
    mov dword [rsp+TextBox.active], 0
    mov dword [rsp+TextBox.paper], PAPER
    mov dword [rsp+TextBox.scroll], 1
    lea rdx, [response]
    mov rsi, rsp
    mov rdi, r12
    call fb_text
    mov esi, [rsp+TextBox.col]
    lea esi, [r13+rsi*8+25]
    mov edx, [rsp+TextBox.row]
    shl edx, 4
    lea edx, [r14+rdx+489]
    add rsp, TextBox_size
    mov ecx, 7
    mov r8d, 13
    mov r9d, 0x477647
    mov rdi, r12
    call fb_rect
.footer:
    RECT 0, 613, r15, 1, RULE
    TEXT simulation, 0, 627, 1, MUTED
    TEXT transport, r15-152, 627, 1, MUTED
    add rsp, 40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; Deterministic samples shared by the numeric readout and its history.
sample_rate:
    sub eax, 120
    js .idle
    shr eax, 2
    imul eax, eax, 5
    and eax, 7
    add eax, 42
    ret
.idle:
    xor eax, eax
    ret

; Draw a counted single-line label (rax/rcx) at esi,edx; r8=scale, r9=ink.
label:
    sub rsp, TextBox_size+8
    mov [rsp+TextBox.x], esi
    mov [rsp+TextBox.y], edx
    mov dword [rsp+TextBox.cols], 256
    mov dword [rsp+TextBox.rows], 1
    mov [rsp+TextBox.scale], r8d
    mov [rsp+TextBox.ink], r9d
    mov qword [rsp+TextBox.col], 0
    mov dword [rsp+TextBox.active], 0
    mov dword [rsp+TextBox.scroll], 0
    mov rdx, rax
    mov rsi, rsp
    mov rdi, r12
    call fb_text
    add rsp, TextBox_size+8
    ret

number:
    sub rsp, 24
    mov r10d, edx
    lea rdi, [rsp+16]
    xor ecx, ecx
    mov r11d, 10
.digit:
    xor edx, edx
    div r11d
    add dl, '0'
    dec rdi
    mov [rdi], dl
    inc ecx
    test eax, eax
    jnz .digit
    mov rax, rdi
    mov edx, r10d
    call label
    add rsp, 24
    ret

section .rodata
%macro STR 2+
    %1: db %2
    %1 %+ _len equ $-%1
%endmacro
STR brand, 'ASM  /  BOOT STUDIO'
STR gop, 'UEFI GOP'
STR vga, 'BIOS DISPI'
STR linux_name, 'LINUX FB'
STR times_sign, 'x'
STR title, 'Inference console'
STR subtitle, 'Device bring-up, model residency and decoder output.'
STR booting, 'BRING-UP'
STR loading, 'LOADING'
STR generating, 'GENERATING'
STR loader, 'BOOT SEQUENCE'
STR telemetry, 'RUNTIME TELEMETRY'
STR bus, 'PCIe BAR initialization'
STR gguf, 'GGUF model load'
STR percent, '%'
STR speed, 'tok/s'
STR vram, 'VRAM resident'
STR capacity, '/ 24 GiB'
STR viewport, 'TOKEN STREAM'
STR prompt, 'USER  →  What happens before the first token?'
STR waiting, 'Waiting for model residency...'
response: db 'The boot path maps the framebuffer and initializes the PCIe BAR.', 10
          db 'Once the model pages are resident, the decoder can emit its first token.'
response_len equ $-response
STR simulation, 'Workload: simulated'
STR transport, 'x86-64  /  NASM UI'

%ifidn __OUTPUT_FORMAT__,elf64
section .note.GNU-stack noalloc noexec nowrite progbits
%endif
