; ============================================================================
; threads.asm — Zero-libc Linux clone() + futex() thread pool for matmul_q8_0
;
; Architecture:
;   - Spawns (n_threads - 1) workers via raw SYS_clone (CLONE_VM|CLONE_FS|
;     CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD) with private mmap stacks.
;   - Lock-free cache-line-isolated completion array (tp_done_arr[tid * 64]):
;     each worker signals completion with a plain TSO release store to its own
;     64-byte cache line — eliminating cross-CCX atomic contention on EPYC!
;   - Hybrid spin-then-futex wakeup with Dekker fence: zero kernel syscalls
;     during active generation, zero idle CPU burn when paused.
;   - Deterministic 4-row-aligned static partitioning: outputs are BIT-FOR-BIT
;     identical across 1T..64T.
; ============================================================================

bits 64
default rel

%include "constants.inc"

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

%define SPIN_LIMIT_FAST     200000
%define SPIN_LIMIT_CONTEND  128
%define WAIT_SPIN_FAST      8000
%define WAIT_SPIN_CONTEND   64
%define WAIT_SPIN_RETRY     32
%define CONTEND_LATCH_YIELDS 8
%define DEFAULT_MAX_THREADS 32
%define CG_PATH_BYTES       4096
%define CG_PROC_BYTES       4096

; Base paths of the cgroup CPU quota lookup (override with -D to test)
%ifndef CGROUP_ROOT
%define CGROUP_ROOT         "/sys/fs/cgroup"
%endif
%ifndef PROC_CGROUP
%define PROC_CGROUP         "/proc/self/cgroup"
%endif

extern sys_mmap_anon
extern sys_detect_cpus
extern sys_openat_ro
extern sys_close
extern parse_u64
extern matmul_q8_0_range_any
extern q8b_n
%if FAST_Q8
extern quantize_x_q8_0
extern gqa_attn_range
%endif

; TP_CHUNKS (rbx = n_threads, tp_M set): tp_chunk = ceil(M / (4 n)) (a
; multiple of 4 rows with FAST_Q8=0: 4-row kernels), tp_next = 0.
; Clobbers rax, rcx, rdx.
%macro TP_CHUNKS 0
    mov     rax, [rel tp_M]
    lea     rcx, [rbx*4]
    add     rax, rcx
    dec     rax
    xor     edx, edx
    div     rcx
    ; matmul jobs (tp_K = K > 0): at most TP_CHUNK_BYTES of weights per chunk,
    ; so a chunk stays in L2 while the batched kernel walks its token tiles
    mov     rcx, [rel tp_K]
    test    rcx, rcx
    jle     %%nocap
    push    rax
    mov     eax, TP_CHUNK_BYTES
    xor     edx, edx
    div     rcx                         ; rows of K bytes in TP_CHUNK_BYTES
    mov     rcx, rax
    pop     rax
    cmp     rax, rcx
    cmova   rax, rcx
%%nocap:
%if FAST_Q8 == 0
    add     rax, 3
    and     rax, -4
%endif
    mov     ecx, 1
    cmp     rax, rcx
    cmovb   rax, rcx
    mov     [rel tp_chunk], rax
    mov     qword [rel tp_next], 0
%endmacro

section .text

global tp_init
global tp_shutdown
global tp_run
global tp_matmul_q8_0
%if FAST_Q8
global tp_gqa_attn
%endif

; ----------------------------------------------------------------------------
; uint64 tp_init(uint64 n_threads)
; rdi = requested total thread count (0 = auto; clamped to [1, MAX_THREADS])
; Returns actual thread count in rax.
; ----------------------------------------------------------------------------
tp_init:
    push    rbx
    push    r12
    push    r13

    mov     r12, rdi                    ; save requested n_threads (0 = auto)
    call    sys_detect_cpus
    mov     r13, rax                    ; avail_cpus

    test    r12, r12
    jnz     .chk_min
    ; Auto: cap avail_cpus by the cgroup CPU quota (docker --cpus, k8s limits)
    call    tp_cgroup_cpus
    test    rax, rax
    jz      .auto_avail
    cmp     rax, r13
    jae     .auto_avail
    mov     r13, rax
.auto_avail:
    ; Auto default: min(32, max(1, avail_cpus - 1)) to leave 1 OS headroom core
    mov     rdi, r13
    cmp     rdi, 1
    jbe     .auto_one
    dec     rdi
    jmp     .auto_cap
.auto_one:
    mov     rdi, 1
.auto_cap:
    cmp     rdi, DEFAULT_MAX_THREADS
    jle     .chk_max
    mov     rdi, DEFAULT_MAX_THREADS
    jmp     .chk_max

.chk_min:
    mov     rdi, r12
    cmp     rdi, 1
    jge     .chk_max
    mov     rdi, 1
.chk_max:
    cmp     rdi, MAX_THREADS
    jle     .store_n
    mov     rdi, MAX_THREADS
.store_n:
    mov     [rel tp_n_threads], rdi
    mov     dword [rel tp_gen], 0
    mov     dword [rel tp_stop], 0
    mov     dword [rel tp_waiters], 0
    mov     dword [rel tp_yields], 0

    ; Clear per-worker completion slots
    lea     rax, [rel tp_done_arr]
    xor     ecx, ecx
.clr_lp:
    cmp     rcx, MAX_THREADS
    jae     .clr_done
    mov     rdx, rcx
    shl     rdx, 6                      ; tid * 64 bytes
    mov     dword [rax + rdx], 0
    inc     rcx
    jmp     .clr_lp
.clr_done:

    cmp     rdi, 1
    jle     .set_spin

    mov     r12, rdi                    ; total threads
    mov     rbx, 1                      ; worker tid = 1 .. n_threads - 1
.spawn_lp:
    cmp     rbx, r12
    jae     .set_spin

    mov     rdi, WORKER_STACK_SIZE
    call    sys_mmap_anon
    test    rax, rax
    js      .spawn_fail

    lea     rsi, [rax + WORKER_STACK_SIZE - 16]
    mov     [rsi], rbx                  ; pass tid on worker's own stack

    mov     edi, CLONE_THREAD_FLAGS
    xor     edx, edx
    xor     r10d, r10d
    xor     r8d, r8d
    mov     eax, SYS_clone
    syscall

    test    rax, rax
    jz      .worker_entry
    js      .spawn_fail

    inc     rbx
    jmp     .spawn_lp

.spawn_fail:
    mov     [rel tp_n_threads], rbx
.set_spin:
    mov     rax, [rel tp_n_threads]
    cmp     rax, r13
    jb      .spin_fast
    mov     dword [rel tp_worker_spin], SPIN_LIMIT_CONTEND
    mov     dword [rel tp_wait_spin], WAIT_SPIN_CONTEND
    jmp     .done
.spin_fast:
    mov     dword [rel tp_worker_spin], SPIN_LIMIT_FAST
    mov     dword [rel tp_wait_spin], WAIT_SPIN_FAST
.done:
    mov     rax, [rel tp_n_threads]
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Worker thread entrypoint (runs on its own private mmap stack!)
; ----------------------------------------------------------------------------
.worker_entry:
    pop     r12                         ; r12 = worker tid (1 .. n_threads-1)
    and     rsp, -16
    xor     r13d, r13d                  ; r13d = my_gen = 0

.worker_wait:
    mov     ecx, [rel tp_worker_spin]
    test    ecx, ecx
    jz      .enter_futex
.spin_lp:
    mov     eax, [rel tp_gen]
    cmp     eax, r13d
    jne     .got_job
    pause
    dec     ecx
    jnz     .spin_lp

.enter_futex:
    lock inc dword [rel tp_waiters]
    mov     eax, [rel tp_gen]
    cmp     eax, r13d
    jne     .unwait

    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAIT_PRIVATE
    mov     edx, r13d
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall

.unwait:
    lock dec dword [rel tp_waiters]
    jmp     .worker_wait

.got_job:
    cmp     dword [rel tp_stop], 0
    jne     .worker_exit
    mov     r13d, eax                   ; latch new generation
    ; "started" mark next to the done slot: the main thread then tells a
    ; worker that is just slower (long prefill matmuls) from one that is not
    ; running at all (oversubscribed CPU), see tp_matmul_q8_0.yield_tid
    lea     rax, [rel tp_done_arr]
    mov     rcx, r12
    shl     rcx, 6
    mov     [rax + rcx + 4], r13d

    ; Dynamic chunks [r0, r1) of 0 .. tp_M - 1 from the shared tp_next
    ; counter: a thread that is slowed down (an SMT sibling busy, another
    ; process, an interrupt) takes fewer chunks instead of holding up all
    ; others at the barrier. Rows / items are independent, so the result does
    ; not depend on which thread computes which chunk.
.grab:
    mov     r14, [rel tp_chunk]
    lock xadd [rel tp_next], r14        ; r0
    mov     rcx, [rel tp_M]
    cmp     r14, rcx
    jae     .job_done
    mov     r15, r14
    add     r15, [rel tp_chunk]
    cmp     r15, rcx
    jbe     .run_slice
    mov     r15, rcx                    ; r1 = min(r0 + chunk, M)

.run_slice:
    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_x]
    mov     rdx, [rel tp_out]
    mov     rcx, [rel tp_K]
    cmp     rcx, TP_JOB_FN
    je      .run_fn
%if FAST_Q8
    test    rcx, rcx
    jz      .run_attn
%endif
    mov     r8,  r14                    ; r0
    mov     r9,  r15                    ; r1
    call    matmul_q8_0_range_any
    jmp     .grab
%if FAST_Q8
.run_attn:
    mov     rcx, r14                    ; h0
    mov     r8,  r15                    ; h1
    call    gqa_attn_range
    jmp     .grab
%endif
.run_fn:
    mov     rdi, r14                    ; i0
    mov     rsi, r15                    ; i1
    mov     rdx, r12                    ; tid
    call    qword [rel tp_W]
    jmp     .grab

.job_done:
    ; Lock-free TSO release store to worker's private 64B cache line!
    lea     rax, [rel tp_done_arr]
    mov     rcx, r12
    shl     rcx, 6                      ; tid * 64
    mov     [rax + rcx], r13d
    jmp     .worker_wait

.worker_exit:
    xor     edi, edi
    mov     eax, SYS_exit
    syscall
    hlt

; ----------------------------------------------------------------------------
; void tp_shutdown(void)
; ----------------------------------------------------------------------------
tp_shutdown:
    cmp     qword [rel tp_n_threads], 1
    jle     .ret
    mov     dword [rel tp_stop], 1
    lock inc dword [rel tp_gen]
    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall
.ret:
    ret

; ----------------------------------------------------------------------------
; void tp_matmul_q8_0(const void *W, const float *x, float *out, uint64 M, uint64 K)
; rdi = W, rsi = x (f32), rdx = out (f32), rcx = M, r8 = K
; ----------------------------------------------------------------------------
tp_matmul_q8_0:
%if FAST_Q8
    cmp     qword [rel q8b_n], 0     ; batched: activations already quantized
    jne     .quant_done
    ; Quantize input vector x[0..K-1] to Q8_0 ONCE for all worker threads
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    push    r8
    mov     rdi, rsi                    ; x
    mov     rsi, r8                     ; K
    call    quantize_x_q8_0
    pop     r8
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi
.quant_done:
%endif
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .single_thread

    push    rbx
    push    r12
    sub     rsp, 8                      ; 16B aligned
    mov     rbx, rax                    ; n_threads

    mov     [rel tp_W], rdi
    mov     [rel tp_x], rsi
    mov     [rel tp_out], rdx
    mov     [rel tp_M], rcx
    mov     [rel tp_K], r8
    TP_CHUNKS

    ; Release barrier: atomically increment generation and capture new gen in r12d
    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d                        ; r12d = new_gen

    cmp     dword [rel tp_waiters], 0
    je      .run_main_slice
    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall

.run_main_slice:
    ; the main thread takes chunks like the workers (tid 0)
    mov     r8, [rel tp_chunk]
    lock xadd [rel tp_next], r8         ; r0
    mov     r9, [rel tp_M]
    cmp     r8, r9
    jae     .wait_workers
    lea     rax, [r8 + 0]
    add     rax, [rel tp_chunk]
    cmp     rax, r9
    cmovb   r9, rax                     ; r1 = min(r0 + chunk, M)

    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_x]
    mov     rdx, [rel tp_out]
    mov     rcx, [rel tp_K]
    cmp     rcx, TP_JOB_FN
    je      .main_fn
%if FAST_Q8
    test    rcx, rcx
    jz      .main_attn
%endif
    call    matmul_q8_0_range_any
    jmp     .run_main_slice
%if FAST_Q8
.main_attn:
    mov     rcx, r8                     ; h0
    mov     r8,  r9                     ; h1
    call    gqa_attn_range
    jmp     .run_main_slice
%endif
.main_fn:
    mov     rdi, r8                      ; i0
    mov     rsi, r9                      ; i1
    xor     edx, edx                     ; tid 0
    call    qword [rel tp_W]
    jmp     .run_main_slice

.wait_workers:
    ; Wait for each worker tid = 1 .. n_threads-1 to store new_gen in its cache line
    lea     rdi, [rel tp_done_arr]
    mov     r8, 1
    mov     r9d, [rel tp_wait_spin]
.wait_tid:
    cmp     r8, rbx
    jae     .all_done
    mov     rdx, r8
    shl     rdx, 6                      ; tid * 64
.spin_tid:
    cmp     dword [rdi + rdx], r12d
    je      .next_tid
    test    r9d, r9d
    jz      .yield_tid
    pause
    dec     r9d
    jmp     .spin_tid
.yield_tid:
    ; Only a worker that has not even started this job counts toward the
    ; contention latch (it was not scheduled: more runnable threads than
    ; CPUs). One that is running but not done yet is plain imbalance, common
    ; with millisecond-long batched-prefill matmuls; latching on it put every
    ; worker to sleep on the futex between all later jobs.
    ; tp_yields counts consecutive jobs with such a worker (once per job,
    ; reset by a job without one): an occasional preemption on a busy
    ; desktop is not oversubscription, a run of CONTEND_LATCH_YIELDS is.
    cmp     dword [rdi + rdx + 4], r12d
    je      .do_yield
    cmp     dword [rel tp_worker_spin], SPIN_LIMIT_CONTEND
    je      .do_yield
    cmp     dword [rel tp_job_late], 0
    jne     .do_yield
    mov     dword [rel tp_job_late], 1
    inc     dword [rel tp_yields]
    cmp     dword [rel tp_yields], CONTEND_LATCH_YIELDS
    jb      .do_yield
    mov     dword [rel tp_worker_spin], SPIN_LIMIT_CONTEND
    mov     dword [rel tp_wait_spin], WAIT_SPIN_CONTEND
.do_yield:
    mov     eax, SYS_sched_yield
    syscall
    mov     r9d, WAIT_SPIN_RETRY
    jmp     .spin_tid
.next_tid:
    inc     r8
    jmp     .wait_tid

.all_done:
    cmp     dword [rel tp_job_late], 0
    jne     .late_job
    mov     dword [rel tp_yields], 0    ; a clean job ends the run
.late_job:
    mov     dword [rel tp_job_late], 0
    lfence
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

.single_thread:
    mov     r9,  rcx                    ; r1 = M
    mov     rcx, r8                     ; K
    xor     r8d, r8d                    ; r0 = 0
    jmp     matmul_q8_0_range_any

; void tp_run(void (*fn)(uint64 i0, uint64 i1, uint64 tid), uint64 n)
; SysV AMD64 callback ABI: RDI=i0, RSI=i1, RDX=tid; caller-saved regs
; are volatile and callbacks must not re-enter this same thread pool.
; Dynamic callback chunks cover [0, n); tid 0 is the calling thread.
tp_run:
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .run_single
    push    rbx
    push    r12
    sub     rsp, 8                      ; preserve 16-byte call alignment
    mov     rbx, rax                    ; n_threads
    mov     [rel tp_W], rdi              ; callback
    mov     [rel tp_M], rsi              ; n items
    mov     qword [rel tp_K], TP_JOB_FN
    TP_CHUNKS
    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d                        ; new generation
    cmp     dword [rel tp_waiters], 0
    je      tp_matmul_q8_0.run_main_slice
    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall
    jmp     tp_matmul_q8_0.run_main_slice
.run_single:
    test    rsi, rsi
    jz      .run_empty
    mov     rax, rdi
    xor     edi, edi                    ; i0 = 0
    xor     edx, edx                    ; tid = 0
    jmp     rax
.run_empty:
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void tp_gqa_attn(uint64 layer_off, uint64 pos, uint64 scale_gqa_packed,
;                  uint64 n_heads)
; Dispatches GQA attention across the thread pool (tp_K = 0 signals attn job).
; ----------------------------------------------------------------------------
tp_gqa_attn:
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .attn_single

    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rax

    mov     [rel tp_W], rdi
    mov     [rel tp_x], rsi
    mov     [rel tp_out], rdx
    mov     [rel tp_M], rcx
    mov     qword [rel tp_K], 0         ; K == 0 -> gqa_attn_range job
    TP_CHUNKS

    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d

    cmp     dword [rel tp_waiters], 0
    je      tp_matmul_q8_0.run_main_slice
    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall
    jmp     tp_matmul_q8_0.run_main_slice

.attn_single:
    mov     r8, rcx                     ; h1 = n_heads
    xor     ecx, ecx                    ; h0 = 0
    jmp     gqa_attn_range
%endif

; ----------------------------------------------------------------------------
; uint64 tp_cgroup_cpus(void)
; CPU limit from the cgroup quota, 0 = no limit. Reads cpu.max (cgroup v2:
; "max ..." = no limit, "<quota> <period>" -> ceil(quota / period)) and
; cpu.cfs_quota_us / cpu.cfs_period_us (cgroup v1 under cpu/ and cpu,cpuacct/,
; -1 = no limit) at the mount root, then in the process's own cgroup and each
; parent from /proc/self/cgroup. The smallest limit wins; an unreadable or
; malformed file is no limit. r12 holds the limit across the cg_* helpers.
; ----------------------------------------------------------------------------
tp_cgroup_cpus:
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbx
    xor     r12d, r12d

    ; Mount root (what a container with its own cgroup namespace sees)
    xor     esi, esi
    xor     edx, edx
    call    cg_v2
    xor     esi, esi
    xor     edx, edx
    call    cg_v1_both

    ; Own cgroup path from /proc/self/cgroup (at most CG_PROC_BYTES - 1 bytes)
    lea     rdi, [rel s_proc_cg]
    call    sys_openat_ro
    test    rax, rax
    js      .done
    mov     rbx, rax                    ; fd
    xor     r13d, r13d                  ; bytes read
.rd_lp:
    mov     edx, CG_PROC_BYTES - 1
    sub     rdx, r13
    jz      .rd_done
    mov     rdi, rbx
    lea     rsi, [rel tp_cg_proc]
    add     rsi, r13
    mov     eax, SYS_read
    syscall
    test    rax, rax
    jle     .rd_done
    add     r13, rax
    jmp     .rd_lp
.rd_done:
    mov     rdi, rbx
    call    sys_close
    lea     rdi, [rel tp_cg_proc]
    mov     byte [rdi + r13], 0
    call    cg_parse                    ; rax, rdx = v2 path; r8, r9 = v1 path
    mov     r14, r8
    mov     r15, r9
    test    rax, rax
    jz      .v1
    mov     rsi, rax
    xor     edi, edi
    call    cg_walk
.v1:
    test    r14, r14
    jz      .done
    mov     edi, 1
    mov     rsi, r14
    mov     rdx, r15
    call    cg_walk
.done:
    mov     rax, r12
    pop     rbx
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; ----------------------------------------------------------------------------
; cg_parse(rdi = NUL-terminated /proc/self/cgroup text)
; -> rax = v2 path (0 = none), rdx = its length,
;    r8 = v1 "cpu" path (0 = none), r9 = its length
; Lines are "<id>:<controllers>:<path>": an empty controller list is the v2
; line, a comma-separated list holding "cpu" is the v1 cpu line. Paths must
; start with '/'; the first match of each kind wins.
; ----------------------------------------------------------------------------
cg_parse:
    xor     eax, eax
    xor     edx, edx
    xor     r8d, r8d
    xor     r9d, r9d
.line:
    cmp     byte [rdi], 0
    je      .ret
    mov     rsi, rdi
.id_lp:                                 ; hierarchy id, up to ':'
    movzx   ecx, byte [rsi]
    test    ecx, ecx
    jz      .ret
    cmp     ecx, 10
    je      .next
    inc     rsi
    cmp     ecx, ':'
    jne     .id_lp
    mov     r10, rsi                    ; controllers start
.ctl_lp:
    movzx   ecx, byte [rsi]
    test    ecx, ecx
    jz      .ret
    cmp     ecx, 10
    je      .next
    cmp     ecx, ':'
    je      .ctl_end
    inc     rsi
    jmp     .ctl_lp
.ctl_end:
    mov     r11, rsi                    ; controllers end
    inc     rsi
    mov     rdi, rsi                    ; path start
.path_lp:
    movzx   ecx, byte [rsi]
    test    ecx, ecx
    jz      .path_end
    cmp     ecx, 10
    je      .path_end
    inc     rsi
    jmp     .path_lp
.path_end:
    cmp     rsi, rdi
    je      .next
    cmp     byte [rdi], '/'
    jne     .next
    cmp     r10, r11
    jne     .v1_line
    test    rax, rax                    ; v2 line
    jnz     .next
    mov     rax, rdi
    mov     rdx, rsi
    sub     rdx, rdi
    jmp     .next
.v1_line:
    test    r8, r8
    jnz     .next
.tok:                                   ; controller token [r10, rcx)
    mov     rcx, r10
.tok_end:
    cmp     rcx, r11
    jae     .tok_chk
    cmp     byte [rcx], ','
    je      .tok_chk
    inc     rcx
    jmp     .tok_end
.tok_chk:
    push    rcx
    sub     rcx, r10
    cmp     rcx, 3
    pop     rcx
    jne     .tok_next
    cmp     word [r10], 'cp'
    jne     .tok_next
    cmp     byte [r10 + 2], 'u'
    jne     .tok_next
    mov     r8, rdi
    mov     r9, rsi
    sub     r9, rdi
    jmp     .next
.tok_next:
    cmp     rcx, r11
    jae     .next
    lea     r10, [rcx + 1]
    jmp     .tok
.next:                                  ; rsi at '\n' or NUL
    cmp     byte [rsi], 0
    je      .ret
    lea     rdi, [rsi + 1]
    jmp     .line
.ret:
    ret

; ----------------------------------------------------------------------------
; cg_walk(edi = 0: v2 / 1: v1, rsi = path, rdx = length)
; Quota files of <path> and each parent, stopping before "/" (the mount root
; is read by tp_cgroup_cpus).
; ----------------------------------------------------------------------------
cg_walk:
    push    rbx
    push    r13
    push    r14
    mov     ebx, edi
    mov     r13, rsi
    mov     r14, rdx
.lp:
    cmp     r14, 1
    jbe     .done
    mov     rsi, r13
    mov     rdx, r14
    test    ebx, ebx
    jnz     .v1
    call    cg_v2
    jmp     .parent
.v1:
    call    cg_v1_both
.parent:                                ; strip the last path component
    dec     r14
    cmp     byte [r13 + r14], '/'
    je      .lp
    test    r14, r14
    jnz     .parent
.done:
    pop     r14
    pop     r13
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; cg_v2(rsi = dir, rdx = length): <root><dir>/cpu.max into r12
; ----------------------------------------------------------------------------
cg_v2:
    push    rbx
    lea     rdi, [rel s_cg_none]
    lea     rcx, [rel s_cg_v2]
    call    cg_read
    test    rax, rax
    jle     .done
    lea     rdi, [rel tp_cg_buf]
    call    parse_u64                   ; "max" -> 0; rdi = first non-digit
    mov     rbx, rax                    ; quota
    cmp     byte [rdi], ' '
    jne     .done
    inc     rdi
    call    parse_u64
    mov     rsi, rax                    ; period
    mov     rax, rbx
    call    cg_min_ceil
.done:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; cg_v1_both(rsi = dir, rdx = length): cg_v1 under <root>/cpu and
; <root>/cpu,cpuacct
; ----------------------------------------------------------------------------
cg_v1_both:
    push    r13
    push    r14
    push    rbx
    mov     r13, rsi
    mov     r14, rdx
    lea     rdi, [rel s_cg_v1a]
    call    cg_v1
    lea     rdi, [rel s_cg_v1b]
    mov     rsi, r13
    mov     rdx, r14
    call    cg_v1
    pop     rbx
    pop     r14
    pop     r13
    ret

; ----------------------------------------------------------------------------
; cg_v1(rdi = controller dir, rsi = dir, rdx = length)
; cpu.cfs_quota_us (-1 = no limit) / cpu.cfs_period_us under
; <root><controller><dir> into r12
; ----------------------------------------------------------------------------
cg_v1:
    push    rbx
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r13, rdi
    mov     r14, rsi
    mov     r15, rdx
    lea     rcx, [rel s_cg_v1q]
    call    cg_read
    test    rax, rax
    jle     .done
    lea     rdi, [rel tp_cg_buf]
    call    parse_u64                   ; "-1" -> 0
    test    rax, rax
    jz      .done
    mov     rbx, rax                    ; quota
    mov     rdi, r13
    mov     rsi, r14
    mov     rdx, r15
    lea     rcx, [rel s_cg_v1p]
    call    cg_read
    test    rax, rax
    jle     .done
    lea     rdi, [rel tp_cg_buf]
    call    parse_u64
    mov     rsi, rax                    ; period
    mov     rax, rbx
    call    cg_min_ceil
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; cg_min_ceil(rax = quota, rsi = period)
; r12 = smaller non-zero of r12 and ceil(quota / period); zero = no limit
; ----------------------------------------------------------------------------
cg_min_ceil:
    test    rax, rax
    jz      .ret
    test    rsi, rsi
    jz      .ret
    lea     rax, [rax + rsi - 1]
    xor     edx, edx
    div     rsi
    test    r12, r12
    jz      .take
    cmp     rax, r12
    jae     .ret
.take:
    mov     r12, rax
.ret:
    ret

; ----------------------------------------------------------------------------
; cg_cat: append C string r8 to tp_cg_path (r10) at index r9;
; r9 = CG_PATH_BYTES if it does not fit (r11 scratch)
; ----------------------------------------------------------------------------
cg_cat:
    movzx   r11d, byte [r8]
    test    r11d, r11d
    jz      .ret
    inc     r8
    cmp     r9, CG_PATH_BYTES - 1       ; keep room for the NUL
    jae     .full
    mov     [r10 + r9], r11b
    inc     r9
    jmp     cg_cat
.full:
    mov     r9d, CG_PATH_BYTES
.ret:
    ret

; ----------------------------------------------------------------------------
; int64 cg_read(rdi = C string, rsi = dir, rdx = dir length, rcx = C string)
; Reads <root><rdi><dir><rcx> into tp_cg_buf (at most 63 bytes, NUL-terminated)
; -> bytes read, <= 0 if unreadable, empty or the path is too long
; ----------------------------------------------------------------------------
cg_read:
    push    rbx
    lea     r10, [rel tp_cg_path]
    xor     r9d, r9d
    lea     r8, [rel s_cg_root]
    call    cg_cat
    mov     r8, rdi
    call    cg_cat
    xor     eax, eax
.dir_lp:
    cmp     rax, rdx
    jae     .dir_done
    cmp     r9, CG_PATH_BYTES - 1
    jae     .dir_full
    movzx   r11d, byte [rsi + rax]
    mov     [r10 + r9], r11b
    inc     r9
    inc     rax
    jmp     .dir_lp
.dir_full:
    mov     r9d, CG_PATH_BYTES
.dir_done:
    mov     r8, rcx
    call    cg_cat
    cmp     r9, CG_PATH_BYTES
    jae     .fail
    mov     byte [r10 + r9], 0
    mov     rdi, r10
    call    sys_openat_ro
    test    rax, rax
    js      .fail
    mov     rbx, rax                    ; fd
    mov     rdi, rax
    lea     rsi, [rel tp_cg_buf]
    mov     edx, 63
    mov     eax, SYS_read
    syscall
    push    rax
    mov     rdi, rbx
    call    sys_close
    pop     rax
    test    rax, rax
    jle     .ret
    lea     rdi, [rel tp_cg_buf]
    mov     byte [rdi + rax], 0
    jmp     .ret
.fail:
    mov     rax, -1
.ret:
    pop     rbx
    ret

section .rodata
s_cg_root:  db CGROUP_ROOT, 0
s_proc_cg:  db PROC_CGROUP, 0
s_cg_none:  db 0
s_cg_v2:    db "/cpu.max", 0
s_cg_v1a:   db "/cpu", 0
s_cg_v1b:   db "/cpu,cpuacct", 0
s_cg_v1q:   db "/cpu.cfs_quota_us", 0
s_cg_v1p:   db "/cpu.cfs_period_us", 0

section .bss
alignb 64
tp_gen:         resd 1
tp_stop:        resd 1
tp_worker_spin: resd 1
tp_wait_spin:   resd 1
tp_yields:      resd 1
tp_job_late:    resd 1                  ; this job had a worker that had not started
tp_n_threads:   resq 1
tp_W:         resq 1
tp_x:         resq 1
tp_out:       resq 1
tp_M:         resq 1
tp_K:         resq 1

alignb 64
tp_waiters:   resd 1
alignb 64
tp_next:      resq 1                    ; next unclaimed row / item (own cache line)
alignb 64
tp_chunk:     resq 1
resb 60

alignb 64
; 64-byte isolated completion slot per worker (MAX_THREADS * 64 = 4096 bytes in .bss)
tp_done_arr:  resb MAX_THREADS * 64

tp_cg_path:   resb CG_PATH_BYTES
tp_cg_proc:   resb CG_PROC_BYTES
tp_cg_buf:    resb 64
