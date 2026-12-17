; rdna2_common.inc - helpers shared by the RDNA2/RDNA3 backends (gpu_model.asm, follow-up models).
; The including module defines m_P, m_stage, m_code, m_karg, m_npk, m_pkts, rk_start,
; path_used_a, path_used_b, P_KARG_UPLOAD, STAGE_HALF, PK_SIZE, KA_SLOT, and the KD macro.

; valloc(rdi bytes, esi KA flags) -> rax VA, or jumps to the caller's error path via CF
valloc:
    call    kfd_alloc
    test    rax, rax
    ret

; stage_copy(rdi = dst VA, rsi = staging offset, rdx = bytes; multiple of 1024)
stage_copy:
    mov     rax, [m_P]
    add     rsi, [m_stage]
    mov     [rax + P_KARG_UPLOAD], rsi
    mov     [rax + P_KARG_UPLOAD + 8], rdi
    KD      rdi, copy
    lea     rsi, [rax + P_KARG_UPLOAD]
    shr     rdx, 2
    mov     ecx, 256
    xor     r8d, r8d
    call    kfd_dispatch
    test    rax, rax
    js      .out
    mov     edi, 10000
    jmp     kfd_wait
.out:
    ret

; to_vram(rdi = host data, esi = bytes, edx = KA_EXEC or 0) -> rax = VA of a copy in VRAM, or negative.
; Host buffers are uncached GTT memory: whatever a kernel reads there, its own instructions
; included, crosses PCIe every time. Data that stays the same is better off in VRAM.
to_vram:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13d, esi
    lea     edi, [rsi + 1023]
    mov     esi, edx
    call    kfd_alloc                       ; KA_VRAM = 0
    test    rax, rax
    js      .out
    mov     rbx, rax
    mov     rdi, [m_stage]
    mov     rsi, r12
    mov     ecx, r13d
    rep     movsb
    sfence
    mov     rdi, rbx
    xor     esi, esi
    lea     edx, [r13 + 1023]
    and     edx, -1024
    call    stage_copy
    test    rax, rax
    cmovns  rax, rbx
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

; kargs_to_vram() -> rax = 0 or negative. Moves the kernargs of the baked chain [0, m_npk) to
; VRAM. They never change after baking: what differs from token to token is in the P page.
kargs_to_vram:
    mov     rdi, [m_karg]
    imul    esi, [m_npk], KA_SLOT
    xor     edx, edx
    call    to_vram
    test    rax, rax
    js      .out
    sub     rax, [m_karg]
    mov     rcx, [m_npk]
    lea     rdx, [m_pkts]
.pk:
    add     [rdx + 8], rax
    add     rdx, PK_SIZE
    dec     rcx
    jnz     .pk
    xor     eax, eax
.out:
    ret

; upload_q8(rdi = dst SoA base, rsi = N rows in dst, rdx = first dst row, rcx = gt view)
; Splits GGUF {f16 d, i8 q[32]} rows into the q region (dst + r*K) and the
; scale region (dst + N*K + r*K/16), a staging-buffer chunk at a time.
upload_q8:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    mov     [rsp + 0], rdi                  ; dst
    mov     [rsp + 8], rsi                  ; N
    mov     r12, rdx                        ; dst row
    mov     rbx, rcx                        ; gt
    mov     r13, [rbx + gt.rows]            ; rows left
    mov     r14, [rbx + gt.src]             ; src row pointer
    mov     rax, STAGE_HALF
    xor     edx, edx
    div     qword [rbx + gt.cols]
    and     rax, -16                        ; rows per chunk (16 | rows keeps copies 1 KiB-granular)
    mov     [rsp + 16], rax
.chunk:
    test    r13, r13
    jz      .done
    mov     r15, [rsp + 16]
    cmp     r15, r13
    cmova   r15, r13                        ; rows this chunk
    mov     [rsp + 24], r15
    mov     rdi, [m_stage]                  ; q out
    lea     rbp, [rdi + STAGE_HALF]         ; d out
.row:
    mov     rcx, [rbx + gt.cols]
    shr     rcx, 5
    mov     rsi, r14
.blk:
    movzx   eax, word [rsi]
    mov     [rbp], ax
    add     rbp, 2
    vmovdqu ymm0, [rsi + 2]
    vmovdqu [rdi], ymm0
    add     rdi, 32
    add     rsi, 34
    dec     rcx
    jnz     .blk
    add     r14, [rbx + gt.src_stride]
    dec     r15
    jnz     .row
    sfence
    ; q chunk -> dst + row * K
    mov     rax, [rbx + gt.cols]
    mov     rdi, r12
    imul    rdi, rax
    add     rdi, [rsp + 0]
    xor     esi, esi
    mov     rdx, [rsp + 24]
    imul    rdx, rax
    call    stage_copy
    test    rax, rax
    js      .fail
    ; d chunk -> dst + N*K + row * K/16
    mov     rax, [rbx + gt.cols]
    mov     rdi, [rsp + 8]
    imul    rdi, rax
    add     rdi, [rsp + 0]
    shr     rax, 4
    mov     rcx, r12
    imul    rcx, rax
    add     rdi, rcx
    mov     esi, STAGE_HALF
    mov     rdx, [rsp + 24]
    imul    rdx, rax
    call    stage_copy
    test    rax, rax
    js      .fail
    mov     rax, [rsp + 24]
    add     r12, rax
    sub     r13, rax
    jmp     .chunk
.done:
    xor     eax, eax
.out:
    vzeroupper
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.fail:
    mov     rax, -1
    jmp     .out


; upload_mat(rdi = dst base, rsi = N rows in dst, rdx = first dst row, rcx = gt)
upload_mat:
    cmp     dword [rcx + gt.type], GGML_Q8_0
    je      upload_q8
    jmp     upload_k

; per-region row bytes = K >> shift (region order as in tools/gen_gemv_k.py)
kq_shifts_q4k: db 1, 4, 6, 0                ; Q, S, D
kq_shifts_q6k: db 1, 2, 4, 7                ; QL, QH, SC, D
kq_shifts_q5k: db 1, 3, 4, 6                ; Q, QH, S, D
kq_shifts_iq4: db 1, 5, 7, 0                ; Q, SC, D

; upload_k(rdi = dst base, rsi = N rows in dst, rdx = first dst row, rcx = gt)
; Repacks Q4_K / Q6_K rows into the kernel layout in the staging buffer, a
; chunk of rows (multiple of 128) at a time, then copies every region.
upload_k:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 200
    mov     [rsp + 0], rdi                  ; dst
    mov     [rsp + 8], rsi                  ; N
    mov     r12, rdx                        ; dst row of this chunk
    mov     rbx, rcx                        ; gt
    mov     r13, [rbx + gt.rows]            ; rows left
    mov     r14, [rbx + gt.src]             ; src row
    mov     rax, [rbx + gt.cols]
    mov     [rsp + 16], rax                 ; K
    lea     rax, [kq_shifts_q4k]
    mov     ecx, 3
    mov     edx, 144
    cmp     dword [rbx + gt.type], GGML_Q4_K
    je      .kind
    lea     rax, [kq_shifts_iq4]
    mov     edx, 136
    cmp     dword [rbx + gt.type], GGML_IQ4_XS
    je      .kind
    lea     rax, [kq_shifts_q5k]
    mov     ecx, 4
    mov     edx, 176
    cmp     dword [rbx + gt.type], GGML_Q5_K
    je      .kind
    lea     rax, [kq_shifts_q6k]
    mov     edx, 210
.kind:
    mov     r8d, [rbx + gt.type]
    mov     [rsp + 176], r8                 ; type
    mov     [rsp + 24], rax                 ; shifts
    mov     [rsp + 32], rcx                 ; region count
    mov     [rsp + 168], rdx                ; source block bytes
    ; dst region bases and the row bytes summed over regions
    mov     r8, [rsp + 0]
    mov     r10, [rsp + 8]
    imul    r10, [rsp + 16]                 ; N*K
    xor     r11d, r11d                      ; row bytes
    xor     r9d, r9d
.base:
    mov     [rsp + 40 + r9 * 8], r8
    mov     rax, [rsp + 24]
    movzx   ecx, byte [rax + r9]
    mov     rax, r10
    shr     rax, cl
    add     r8, rax
    mov     rax, [rsp + 16]
    shr     rax, cl
    add     r11, rax
    inc     r9
    cmp     r9, [rsp + 32]
    jb      .base
    mov     eax, STAGE_BYTES
    xor     edx, edx
    div     r11
    and     rax, -128
    jz      .fail                           ; 128 rows must fit in the staging buffer
    mov     [rsp + 72], rax                 ; rows per chunk
.chunk:
    test    r13, r13
    jz      .done
    mov     r15, [rsp + 72]
    cmp     r15, r13
    cmova   r15, r13
    mov     [rsp + 80], r15                 ; R
    ; staging offsets of the regions for R rows
    xor     r8d, r8d
    xor     r9d, r9d
.soff:
    mov     [rsp + 88 + r9 * 8], r8
    mov     rax, [rsp + 24]
    movzx   ecx, byte [rax + r9]
    mov     rax, r15
    imul    rax, [rsp + 16]
    shr     rax, cl
    add     r8, rax
    inc     r9
    cmp     r9, [rsp + 32]
    jb      .soff
    ; convert R rows
    xor     ebp, ebp                        ; row in chunk
.row:
    xor     r9d, r9d
.rptr:                                      ; p[r] = stage + off[r] + i * (K >> sh[r])
    mov     rax, [rsp + 24]
    movzx   ecx, byte [rax + r9]
    mov     rax, [rsp + 16]
    shr     rax, cl
    imul    rax, rbp
    add     rax, [rsp + 88 + r9 * 8]
    add     rax, [m_stage]
    mov     [rsp + 120 + r9 * 8], rax
    inc     r9
    cmp     r9, [rsp + 32]
    jb      .rptr
    mov     [rsp + 152], r14                ; source block
    mov     rax, [rsp + 16]
    shr     rax, 8
    mov     [rsp + 160], rax                ; blocks left
.blk:
    mov     rsi, [rsp + 152]
    mov     rdi, [rsp + 120]
    mov     rdx, [rsp + 128]
    mov     rcx, [rsp + 136]
    cmp     dword [rsp + 176], GGML_IQ4_XS
    jne     .b4
    call    kq_repack_iq4xs
    add     qword [rsp + 120], 128
    add     qword [rsp + 128], 8
    add     qword [rsp + 136], 2
    jmp     .bnext
.b4:
    cmp     qword [rsp + 32], 3
    jne     .b56
    call    kq_repack_q4k
    add     qword [rsp + 120], 128
    add     qword [rsp + 128], 16
    add     qword [rsp + 136], 4
    jmp     .bnext
.b56:
    cmp     dword [rsp + 176], GGML_Q5_K
    jne     .b6
    mov     r8, [rsp + 144]
    call    kq_repack_q5k
    add     qword [rsp + 120], 128
    add     qword [rsp + 128], 32
    add     qword [rsp + 136], 16
    add     qword [rsp + 144], 4
    jmp     .bnext
.b6:
    mov     r8, [rsp + 144]
    call    kq_repack_q6k
    add     qword [rsp + 120], 128
    add     qword [rsp + 128], 64
    add     qword [rsp + 136], 16
    add     qword [rsp + 144], 2
.bnext:
    mov     rax, [rsp + 168]
    add     [rsp + 152], rax
    dec     qword [rsp + 160]
    jnz     .blk
    add     r14, [rbx + gt.src_stride]
    inc     rbp
    cmp     rbp, r15
    jb      .row
    sfence
    ; copy each region chunk to dst_base[r] + row * (K >> sh[r])
    xor     ebp, ebp
.copy:
    mov     rax, [rsp + 24]
    movzx   ecx, byte [rax + rbp]
    mov     rax, [rsp + 16]
    shr     rax, cl
    mov     rdi, r12
    imul    rdi, rax
    add     rdi, [rsp + 40 + rbp * 8]
    mov     rsi, [rsp + 88 + rbp * 8]
    mov     rdx, rax
    imul    rdx, r15
    call    stage_copy
    test    rax, rax
    js      .fail
    inc     rbp
    cmp     rbp, [rsp + 32]
    jb      .copy
    add     r12, r15
    sub     r13, r15
    jmp     .chunk
.done:
    xor     eax, eax
.out:
    add     rsp, 200
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.fail:
    mov     rax, -1
    jmp     .out


; pk_add(rdi = kd VA, esi = grid, edx = wg, ecx = lds) -> rax = kernarg slot (zeroed)
pk_add:
%ifdef PK_HCC_PEND
    cmp     qword [hcc_pend], 0             ; anything else first emits a pending HCCOMB
    je      .go
    mov     qword [hcc_pend], 0
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    sub     rsp, 8
    call    pk_hccomb_now
    add     rsp, 8
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi
.go:
%endif
    mov     r8, [m_npk]
%if PK_SIZE == 32
    mov     r9, r8
    shl     r9, 5
%else
    imul    r9, r8, PK_SIZE
%endif
    lea     r10, [m_pkts]
    add     r9, r10
    mov     rax, r8
    shl     rax, 6
    add     rax, [m_karg]
    mov     [r9 + 0], rdi
    mov     [r9 + 8], rax
    mov     [r9 + 16], esi
    mov     [r9 + 20], edx
    mov     [r9 + 24], rcx
%if PK_SIZE > 32
    mov     qword [r9 + 32], 0              ; extra kfd flags | barrier kind
    mov     qword [r9 + 40], 0              ; completion / dependency signal
%endif
    inc     r8
    mov     [m_npk], r8
    vpxor   xmm0, xmm0, xmm0
    vmovdqu [rax], xmm0
    vmovdqu [rax + 16], xmm0
    vmovdqu [rax + 32], xmm0
    vmovdqu [rax + 48], xmm0
    ret


; ============================================================ CPU layers ===
; free_vram() -> rax = min(KFD AVAILABLE_MEMORY, VRAM size - device-wide used).
; The device-wide figure (sysfs mem_info_vram_used) includes other clients
; such as the desktop compositor, which KFD's own accounting does not.
free_vram:
    push    rbx
    push    r12
    sub     rsp, 136
    call    kfd_avail_vram
    mov     r12, rax
    test    r12, r12
    jns     .have_kfd
    mov     r12, [g_kfd + KFD_VRAM_SIZE]
.have_kfd:
    ; path = /sys/class/drm/renderD<minor>/device/mem_info_vram_used
    lea     rdi, [rsp]
    lea     rsi, [path_used_a]
.cpa:
    lodsb
    test    al, al
    jz      .num
    stosb
    jmp     .cpa
.num:
    mov     eax, [g_kfd + KFD_RENDER_MINOR]
    lea     rsi, [rsp + 120]
    mov     byte [rsi], 0
    mov     ecx, 10
.dig:
    xor     edx, edx
    div     ecx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    test    eax, eax
    jnz     .dig
.cpn:
    lodsb
    test    al, al
    jz      .tail
    stosb
    jmp     .cpn
.tail:
    lea     rsi, [path_used_b]
.cpb:
    lodsb
    stosb
    test    al, al
    jnz     .cpb
    lea     rdi, [rsp]
    call    sys_openat_ro
    test    rax, rax
    js      .done
    mov     rbx, rax
    mov     edi, ebx
    lea     rsi, [rsp + 64]
    mov     edx, 40
    xor     eax, eax                        ; SYS_read
    syscall
    push    rax
    mov     rdi, rbx
    call    sys_close
    pop     rax
    test    rax, rax
    jle     .done
    lea     rdi, [rsp + 64]
    call    parse_u64
    mov     rcx, [g_kfd + KFD_VRAM_SIZE]
    sub     rcx, rax
    jb      .zero
    cmp     rcx, r12
    cmovb   r12, rcx
    jmp     .done
.zero:
    xor     r12d, r12d
.done:
    mov     rax, r12
    add     rsp, 136
    pop     r12
    pop     rbx
    ret
