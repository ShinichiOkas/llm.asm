; Standalone regression test for the generic Linux thread-pool callback API.
bits 64
default rel
%include "constants.inc"

%define TEST_N 4096
%define TEST_THREADS 4

extern tp_init
extern tp_run
extern tp_shutdown

global _start
global sys_detect_cpus, sys_mmap_anon, sys_openat_ro, sys_close
global parse_u64, matmul_q8_0_range_any, quantize_x_q8_0, gqa_attn_range
global q8b_n

section .text
_start:
    ; Single-thread fallback: one callback covers the complete range.
    mov     edi, 1
    call    tp_init
    cmp     rax, 1
    jne     .fail_shutdown
    mov     [rel test_threads], rax
    lea     rdi, [rel test_callback]
    mov     esi, TEST_N
    call    tp_run
    call    verify_hits
    test    eax, eax
    jnz     .fail_shutdown

    ; Empty range must be a no-op in the single-thread fallback too.
    mov     eax, [rel test_calls]
    mov     [rel test_calls_before_empty], eax
    lea     rdi, [rel test_callback]
    xor     esi, esi
    call    tp_run
    mov     eax, [rel test_calls]
    cmp     eax, [rel test_calls_before_empty]
    jne     .fail_shutdown
    call    tp_shutdown

    ; Start a real worker pool and verify exact coverage + participation.
    mov     edi, TEST_THREADS
    call    tp_init
    cmp     rax, 2
    jb      .fail_shutdown
    mov     [rel test_threads], rax

    ; Clear state before the first multi-thread generation.
    lea     rdi, [rel test_hits]
    xor     eax, eax
    mov     ecx, TEST_N
    rep     stosd
    lea     rdi, [rel test_tid_counts]
    xor     eax, eax
    mov     ecx, 32
    rep     stosd
    mov     dword [rel test_calls], 0
    mov     dword [rel test_bad], 0

    lea     rdi, [rel test_callback]
    mov     esi, TEST_N
    call    tp_run
    call    verify_hits
    test    eax, eax
    jnz     .fail_shutdown

    ; Second generation checks that the same workers can be reused.
    lea     rdi, [rel test_hits]
    xor     eax, eax
    mov     ecx, TEST_N
    rep     stosd
    lea     rdi, [rel test_tid_counts]
    xor     eax, eax
    mov     ecx, 32
    rep     stosd
    mov     dword [rel test_calls], 0
    mov     dword [rel test_bad], 0
    lea     rdi, [rel test_callback]
    mov     esi, TEST_N
    call    tp_run
    call    verify_hits
    test    eax, eax
    jnz     .fail_shutdown

    ; Empty range must not invoke the callback in the worker-pool path.
    mov     eax, [rel test_calls]
    mov     [rel test_calls_before_empty], eax
    lea     rdi, [rel test_callback]
    xor     esi, esi
    call    tp_run
    mov     eax, [rel test_calls]
    cmp     eax, [rel test_calls_before_empty]
    jne     .fail_shutdown

    call    tp_shutdown
    xor     edi, edi
    jmp     exit_process

.fail_shutdown:
    call    tp_shutdown
    mov     edi, 1
exit_process:
    mov     eax, 60
    syscall
    ud2

; Verify no gaps, duplicates, invalid ranges, or out-of-range tids.
; The callback barrier also requires every configured tid to participate.
verify_hits:
    cmp     dword [rel test_bad], 0
    jne     .bad
    cmp     dword [rel test_calls], 0
    je      .bad
    xor     ecx, ecx
.verify_tid:
    cmp     rcx, [rel test_threads]
    jae     .verify_indices
    lea     rdx, [rel test_tid_counts]
    cmp     dword [rdx + rcx*4], 0
    je      .bad
    inc     rcx
    jmp     .verify_tid
.verify_indices:
    xor     ecx, ecx
.loop:
    cmp     ecx, TEST_N
    jae     .ok
    lea     rdx, [rel test_hits]
    cmp     dword [rdx + rcx*4], 1
    jne     .bad
    inc     ecx
    jmp     .loop
.ok:
    xor     eax, eax
    ret
.bad:
    mov     eax, 1
    ret

; void test_callback(uint64 i0, uint64 i1, uint64 tid)
test_callback:
    cmp     rdx, [rel test_threads]
    jae     .invalid
    cmp     rdi, rsi
    jae     .invalid
    cmp     rsi, TEST_N
    ja      .invalid
    lock inc dword [rel test_calls]
    lea     rax, [rel test_tid_counts]
    lock inc dword [rax + rdx*4]
    ; Hold each thread at its first chunk until all tids have arrived.
    ; This makes participation deterministic instead of scheduler-dependent.
.wait_all_tids:
    mov     r11d, 100000000          ; bounded wait: a broken dispatch must fail, not hang CI
.retry_all_tids:
    xor     r9d, r9d
    lea     r10, [rel test_tid_counts]
.check_tid:
    cmp     r9, [rel test_threads]
    jae     .all_tids_ready
    cmp     dword [r10 + r9*4], 0
    je      .retry_tids
    inc     r9
    jmp     .check_tid
.retry_tids:
    dec     r11d
    jnz     .retry_all_tids
    mov     dword [rel test_bad], 1
    ret
.all_tids_ready:
    lea     rax, [rel test_hits]
    mov     r8, rdi
.loop:
    lock inc dword [rax + r8*4]
    inc     r8
    cmp     r8, rsi
    jb      .loop
    ret
.invalid:
    mov     dword [rel test_bad], 1
    ret

; Minimal dependencies needed to link the complete thread-pool object.
; The test calls tp_init with an explicit count, so cgroup helpers are unused.
sys_detect_cpus:
    mov     eax, TEST_THREADS
    ret

sys_mmap_anon:
    mov     rsi, rdi
    xor     edi, edi
    mov     edx, 3                  ; PROT_READ | PROT_WRITE
    mov     r10d, 0x22              ; MAP_PRIVATE | MAP_ANONYMOUS
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, 9                  ; SYS_mmap
    syscall
    ret

sys_openat_ro:
    mov     rax, -1
    ret
sys_close:
    xor     eax, eax
    ret
parse_u64:
    xor     eax, eax
    ret
matmul_q8_0_range_any:
    ret
quantize_x_q8_0:
    ret
gqa_attn_range:
    ret

section .data
align 8
q8b_n: dq 0

section .bss
alignb 64
test_threads: resq 1
test_calls: resd 1
test_calls_before_empty: resd 1
test_bad: resd 1
test_tid_counts: resd 32
test_hits: resd TEST_N
