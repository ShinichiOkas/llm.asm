; ============================================================================
; test_q4_cpu.asm - Static CPU-only test harness for Qwen4 GGUF indexer and
;                   AVX2 CPU MoE kernels (no GPU / no /dev/kfd required)
;
; Subcommands:
;   test_q4_cpu gguf <file> <record_keys:0|1> <cap> <out_bin>
;       Runs q4_index on <file>. Exits 2 if q4_index returns < 0.
;       On success writes u64 count followed by count * 72-byte te records
;       (with te.data converted to offset from file base) to <out_bin>.
;   test_q4_cpu moe-layer <in_bin> <mask> <out_bin>
;       <in_bin> layout (all 4096-aligned):
;         [gate: 8*512*1088] [up: 8*512*1088] [down: 8*2048*288] [in: 16384]
;       Runs cm_init + cm_layer and writes 8196 bytes (y[2048] + flag u32).
;   test_q4_cpu moe-batch <in_bin> <n_tokens> <out_bin>
;       <in_bin> layout:
;         [gate: 8*512*1088] [up: 8*512*1088] [down: 8*2048*288] [in: n*16384]
;       Runs cm_init + cm_batch and writes n * 8192 bytes.
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern q4_index, cm_init, cm_layer, cm_batch
extern hc_pick, hc_learn, hc_repart, hc_slot, hc_exp, hc_score, hc_Cl, hc_Ntot, hc_qn, m_expv, m_hx, m_lw
extern sys_openat_ro, sys_fstat, sys_mmap_file, sys_mmap_anon, sys_close, sys_exit_group

%define TE_SIZE     72
%define TE_DATA     56
%define E_TEST      8
%define GATE_BYTES  (E_TEST * 512 * 1088)
%define UP_BYTES    (E_TEST * 512 * 1088)
%define DOWN_BYTES  (E_TEST * 2048 * 288)
%define IN_OFF      (GATE_BYTES + UP_BYTES + DOWN_BYTES)

section .bss
alignb 64
t_desc:     resq 3
t_hdr:      resq 1
t_stat:     resb 160

section .text

; parse_u(rdi = cstr) -> rax
parse_u:
    xor     eax, eax
.lp:
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .done
    imul    rax, rax, 10
    add     rax, rcx
    inc     rdi
    jmp     .lp
.done:
    ret

; write_file(rdi = path, rsi = buf, rdx = len) -> rax = 0 | -1
write_file:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13, rdx
    mov     rsi, rdi
    mov     rdi, AT_FDCWD
    mov     edx, O_WRONLY_CREAT_TR
    mov     r10d, MODE_0644
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .err
    mov     rbx, rax
    xor     r9d, r9d
.wlp:
    cmp     r9, r13
    jae     .wok
    mov     eax, SYS_write
    mov     edi, ebx
    lea     rsi, [r12 + r9]
    mov     rdx, r13
    sub     rdx, r9
    syscall
    test    rax, rax
    jle     .werr
    add     r9, rax
    jmp     .wlp
.wok:
    mov     rdi, rbx
    call    sys_close
    xor     eax, eax
    jmp     .out
.werr:
    mov     rdi, rbx
    call    sys_close
.err:
    mov     rax, -1
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

; map_ro(rdi = path) -> rax = base (or < 0), rdx = size
map_ro:
    push    rbx
    push    r12
    call    sys_openat_ro
    test    rax, rax
    js      .err
    mov     rbx, rax
    mov     rdi, rbx
    lea     rsi, [t_stat]
    call    sys_fstat
    test    rax, rax
    js      .errc
    mov     r12, [t_stat + STAT_ST_SIZE]
    test    r12, r12
    jnz     .do_map
    ; 0-byte file: allocate 1 anon page so base is valid, size = 0
    mov     edi, 4096
    call    sys_mmap_anon
    mov     rdi, rbx
    push    rax
    call    sys_close
    pop     rax
    xor     edx, edx
    jmp     .out
.do_map:
    mov     rdi, r12
    mov     rsi, rbx
    call    sys_mmap_file
    push    rax
    mov     rdi, rbx
    call    sys_close
    pop     rax
    mov     rdx, r12
    jmp     .out
.errc:
    mov     rdi, rbx
    call    sys_close
.err:
    mov     rax, -1
    xor     edx, edx
.out:
    pop     r12
    pop     rbx
    ret

global _start
_start:
    mov     r12, [rsp]                      ; argc
    lea     r13, [rsp + 8]                  ; argv
    cmp     r12, 3
    jb      .usage
    mov     rax, [r13 + 8]                  ; argv[1]
    movzx   ecx, byte [rax]
    cmp     cl, 'g'
    je      .do_gguf
    cmp     cl, 'h'
    je      .do_hcache
    cmp     cl, 'm'
    jne     .usage
    movzx   ecx, byte [rax + 4]             ; 'l' in moe-layer, 'b' in moe-batch
    cmp     cl, 'l'
    je      .do_moe_layer
    cmp     cl, 'b'
    je      .do_moe_batch
.usage:
    mov     edi, 1
    call    sys_exit_group

.do_gguf:
    cmp     r12, 6
    jb      .usage
    mov     rdi, [r13 + 16]                 ; file
    call    map_ro
    test    rax, rax
    js      .fail3
    mov     r14, rax                        ; base
    mov     r15, rdx                        ; size
    mov     rdi, [r13 + 24]                 ; record_keys
    call    parse_u
    mov     rbx, rax                        ; record_keys
    mov     rdi, [r13 + 32]                 ; cap
    call    parse_u
    mov     rbp, rax                        ; cap
    ; allocate output buffer: 8 + max(cap, 1) * TE_SIZE
    mov     rdi, rbp
    cmp     rdi, 1
    jae     .gcap
    mov     edi, 1
.gcap:
    imul    rdi, rdi, TE_SIZE
    add     rdi, 16
    call    sys_mmap_anon
    test    rax, rax
    js      .fail3
    mov     [t_hdr], rax
    mov     rdi, r14                        ; base
    lea     rsi, [rax + 8]                  ; table
    mov     edx, ebx                        ; record_keys
    mov     rcx, r15                        ; file bytes
    mov     r8, rbp                         ; cap
    call    q4_index
    test    rax, rax
    js      .reject
    mov     rsi, [t_hdr]
    mov     [rsi], rax                      ; count
    ; convert te.data pointers to offsets from file base
    xor     ecx, ecx
    lea     rdi, [rsi + 8]
.rel:
    cmp     rcx, rax
    jae     .gwrite
    sub     [rdi + TE_DATA], r14
    add     rdi, TE_SIZE
    inc     rcx
    jmp     .rel
.gwrite:
    imul    rdx, rax, TE_SIZE
    add     rdx, 8
    mov     rdi, [r13 + 40]                 ; out_bin
    call    write_file
    test    rax, rax
    js      .fail3
    xor     edi, edi
    call    sys_exit_group

.do_moe_layer:
    mov     rdi, [r13 + 16]                 ; in_bin
    call    map_ro
    test    rax, rax
    js      .fail3
    mov     r14, rax
    mov     [t_desc], r14
    lea     rax, [r14 + GATE_BYTES]
    mov     [t_desc + 8], rax
    lea     rax, [r14 + GATE_BYTES + UP_BYTES]
    mov     [t_desc + 16], rax
    mov     rdi, [r13 + 24]                 ; mask
    call    parse_u
    mov     rbx, rax
    call    cm_init
    test    rax, rax
    js      .fail3
    mov     edi, 12288
    call    sys_mmap_anon
    test    rax, rax
    js      .fail3
    mov     r15, rax                        ; out_buf
    mov     dword [r15 + 8192], 0x55AA55AA  ; sentinel overwritten by cm_layer
    lea     rdi, [r14 + IN_OFF]
    mov     rsi, r15
    lea     rdx, [t_desc]
    mov     ecx, ebx
    call    cm_layer
    mov     rdi, [r13 + 32]                 ; out_bin
    mov     rsi, r15
    mov     edx, 8196
    call    write_file
    test    rax, rax
    js      .fail3
    xor     edi, edi
    call    sys_exit_group

.do_moe_batch:
    mov     rdi, [r13 + 16]                 ; in_bin
    call    map_ro
    test    rax, rax
    js      .fail3
    mov     r14, rax
    mov     [t_desc], r14
    lea     rax, [r14 + GATE_BYTES]
    mov     [t_desc + 8], rax
    lea     rax, [r14 + GATE_BYTES + UP_BYTES]
    mov     [t_desc + 16], rax
    mov     rdi, [r13 + 24]                 ; n_tokens
    call    parse_u
    mov     rbx, rax
    call    cm_init
    test    rax, rax
    js      .fail3
    mov     rdi, rbx
    shl     rdi, 13                         ; n * 8192
    add     rdi, 4096
    call    sys_mmap_anon
    test    rax, rax
    js      .fail3
    mov     r15, rax
    lea     rdi, [r14 + IN_OFF]
    mov     rsi, r15
    lea     rdx, [t_desc]
    mov     ecx, ebx
    call    cm_batch
    mov     rdi, [r13 + 32]                 ; out_bin
    mov     rsi, r15
    mov     rdx, rbx
    shl     rdx, 13
    call    write_file
    test    rax, rax
    js      .fail3
    xor     edi, edi
    call    sys_exit_group

.do_hcache:
    cmp     r12, 3
    jb      .usage
    mov     edi, 12288
    call    sys_mmap_anon
    test    rax, rax
    js      .fail3
    mov     [m_hx], rax
    mov     edi, 4096
    call    sys_mmap_anon
    test    rax, rax
    js      .fail3
    lea     rdi, [m_lw]
    xor     ecx, ecx
.ltab:
    mov     [rdi + 144], rax
    add     rdi, 248
    inc     ecx
    cmp     ecx, 40
    jb      .ltab
    mov     qword [m_expv], 0
    mov     qword [hc_Ntot], 400
    lea     rdi, [hc_Cl]
    mov     qword [rdi], 4
    lea     rdi, [hc_slot]
    mov     eax, 0xffffffff
    mov     ecx, 64
    rep stosd
    lea     rdi, [hc_exp]
    mov     eax, 0x7fff7fff
    mov     ecx, 128
    rep stosd
    lea     rdi, [hc_score]
    xor     eax, eax
    mov     ecx, 40 * 256
    rep stosd
    lea     rdi, [hc_slot]
    mov     byte [rdi + 1], 0
    mov     byte [rdi + 3], 1
    mov     byte [rdi + 5], 2
    mov     byte [rdi + 7], 3
    lea     rdi, [hc_exp]
    mov     word [rdi + 0], 1
    mov     word [rdi + 2], 3
    mov     word [rdi + 4], 5
    mov     word [rdi + 6], 7
    mov     rsi, [m_hx]
    xor     ecx, ecx
.hp:
    mov     [rsi + 8192 + rcx * 4], ecx
    inc     ecx
    cmp     ecx, 8
    jb      .hp
    xor     edi, edi
    call    hc_pick
    mov     ebx, eax                        ; mask (expect 0xAA)
    lea     rdi, [hc_score]
    mov     dword [rdi], 0x40a00000         ; 5.0f on expert 0 so it beats coldest slot (1.0f)
    xor     edi, edi
    mov     esi, ebx
    call    hc_learn
    mov     r14d, [hc_qn]
    lea     rdi, [hc_slot]
    movzx   r15d, byte [rdi + 0]            ; expect HC_PEND (254)
    ; set skewed scores on layers 0..19 (experts 0..7 only) vs flat on layers 20..39 (all 256)
    lea     rdi, [hc_score]
    xor     eax, eax
    mov     ecx, 40 * 256
    rep stosd
    lea     rdi, [hc_score]
    xor     ecx, ecx
.hs_l:
    cmp     ecx, 20
    jae     .hs_flat
    mov     eax, 0x41200000                 ; 10.0f on 0..7 (peaked)
    mov     r9d, 8
    jmp     .hs_e0
.hs_flat:
    mov     eax, 0x3f800000                 ; 1.0f on 0..255 (flat)
    mov     r9d, 256
.hs_e0:
    xor     edx, edx
.hs_e:
    mov     r8, rcx
    shl     r8, 8
    add     r8, rdx
    mov     [rdi + r8 * 4], eax
    inc     edx
    cmp     edx, r9d
    jb      .hs_e
    inc     ecx
    cmp     ecx, 40
    jb      .hs_l
    call    hc_repart
    ; write [mask(u32), hc_qn(u32), slot0(u32), hc_Cl[0..39](40*u64)] = 332 bytes
    mov     edi, 4096
    call    sys_mmap_anon
    test    rax, rax
    js      .fail3
    mov     [rax + 0], ebx
    mov     [rax + 4], r14d
    mov     [rax + 8], r15d
    lea     rsi, [hc_Cl]
    lea     rdi, [rax + 12]
    mov     ecx, 40 * 2
    rep movsd
    mov     rdi, [r13 + 16]                 ; out_bin
    mov     rsi, rax
    mov     edx, 332
    call    write_file
    test    rax, rax
    js      .fail3
    xor     edi, edi
    call    sys_exit_group

.reject:
    mov     edi, 2
    call    sys_exit_group
.fail3:
    mov     edi, 3
    call    sys_exit_group
