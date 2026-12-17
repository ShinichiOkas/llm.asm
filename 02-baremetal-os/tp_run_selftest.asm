; UEFI-only runtime self-test for the generic tp_run callback API.
; Built only with make UEFI_TP_SELFTEST=1; never linked into production builds.
bits 64
default rel

%include "os_constants.inc"

extern tp_run
extern tp_n_threads
extern write_cstr

section .text
global tp_run_selftest

tp_run_selftest:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    mov     edi, 1
    lea     rsi, [rel msg_start]
    call    write_cstr

    ; The UEFI SMP initializer has already completed. Limit the test mask to
    ; the 64-bit bitmap used below; fail closed on an unexpected larger pool.
    mov     r14d, [rel tp_n_threads]
    test    r14d, r14d
    jz      .fail
    cmp     r14d, 64
    ja      .fail
    cmp     r14d, 64
    je      .mask_all
    mov     ecx, r14d
    mov     rax, 1
    shl     rax, cl
    dec     rax
    jmp     .mask_ready
.mask_all:
    mov     rax, -1
.mask_ready:
    mov     [rel expected_mask], rax

    ; Generation 1: every item must be covered exactly once, and the callback
    ; barrier requires every configured TID (including BSP/TID 0) to participate.
    call    reset_state
    lea     rdi, [rel tp_run_selftest_callback]
    mov     esi, 64
    call    tp_run
    call    verify_state
    test    eax, eax
    jnz     .fail

    ; Generation 2 proves the same pool can be dispatched and reused again.
    call    reset_state
    lea     rdi, [rel tp_run_selftest_callback]
    mov     esi, 64
    call    tp_run
    call    verify_state
    test    eax, eax
    jnz     .fail

    ; Empty range must be a no-op and must not invoke the callback.
    mov     eax, [rel callback_count]
    mov     r12d, eax
    lea     rdi, [rel tp_run_selftest_callback]
    xor     esi, esi
    call    tp_run
    cmp     dword [rel callback_count], r12d
    jne     .fail

    mov     edi, 1
    lea     rsi, [rel msg_pass]
    call    write_cstr
    xor     eax, eax
    jmp     .done

.fail:
    mov     edi, 1
    lea     rsi, [rel msg_fail]
    call    write_cstr
    mov     eax, -1
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Clear all per-generation observations.
reset_state:
    mov     qword [rel callback_bitmap], 0
    mov     dword [rel callback_count], 0
    mov     dword [rel selftest_error], 0
    lea     rdi, [rel item_counts]
    xor     eax, eax
    mov     ecx, 64
    rep     stosd
    ret

; Returns EAX=0 only if every TID participated and every item was seen once.
verify_state:
    cmp     dword [rel selftest_error], 0
    jne     .bad
    mov     rax, [rel callback_bitmap]
    cmp     rax, [rel expected_mask]
    jne     .bad
    lea     rdi, [rel item_counts]
    mov     ecx, 64
.check_item:
    cmp     dword [rdi], 1
    jne     .bad
    add     rdi, 4
    loop    .check_item
    xor     eax, eax
    ret
.bad:
    mov     eax, 1
    ret

; ABI: callback(i0, i1, tid). The first callback on each TID publishes its
; bit and waits until every online TID has entered the callback at least once.
tp_run_selftest_callback:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; i0
    mov     r13, rsi                    ; i1
    mov     r14, rdx                    ; tid
    cmp     r12, r13
    ja      .callback_bad
    cmp     r13, 64
    ja      .callback_bad
    cmp     r14, 64
    jae     .callback_bad

    mov     rcx, r14
    lock bts qword [rel callback_bitmap], rcx
    jc      .callback_count
.wait_all_tids:
    mov     rax, [rel callback_bitmap]
    cmp     rax, [rel expected_mask]
    jne     .wait_all_tids

.callback_count:
    lock inc dword [rel callback_count]
    lea     rbx, [rel item_counts]
    mov     r15, r12
.count_items:
    cmp     r15, r13
    jae     .callback_done
    lock inc dword [rbx + r15*4]
    inc     r15
    jmp     .count_items
.callback_bad:
    mov     dword [rel selftest_error], 1
.callback_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
msg_start: db "TP_RUN UEFI self-test: starting", 10, 0
msg_pass:  db "TP_RUN UEFI self-test: PASS (coverage, all TIDs, reuse, empty range)", 10, 0
msg_fail:  db "TP_RUN UEFI self-test: FAIL", 10, 0

section .bss
alignb 64
expected_mask:   resq 1
callback_bitmap: resq 1
callback_count:  resd 1
selftest_error:  resd 1
alignb 64
item_counts:    resd 64
