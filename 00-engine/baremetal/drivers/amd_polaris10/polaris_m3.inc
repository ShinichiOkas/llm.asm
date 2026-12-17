; ============================================================================
; drivers/amd_polaris10/polaris_m3.inc - M3a: gfx803 decode base kernels
;
; Uploads kernels/gfx803 (build/gfx803_kernels.bin, see tools/build_gfx803.py)
; to VRAM with the HAL and checks each kernel against a scalar SSE reference
; on the CPU, with pseudo-random inputs:
;   k_vec_add_128      n = 4100 (partial last group), exact
;   k_rmsnorm_256      2 rows x 1024, eps 1e-6
;   k_gemv_f32_4w      M0 = 96 (+ the optional W1 row), K = 1024, batch 2,
;                      W0 in VRAM via dma_copy
;   k_argmax_fast_p1/2 vocab 50000, planted max + a later tie
; Float results pass when |gpu - ref| / (|ref| + 1) <= 1e-4.
; ============================================================================

%include "build/gfx803_kernels.inc"

POL_M3_TOL      equ 0x38d1b717          ; 1e-4f
POL_M3_VA_N     equ 4100
POL_M3_RN_DIM   equ 1024
POL_M3_RN_ROWS  equ 2
POL_M3_GV_M     equ 96
POL_M3_GV_K     equ 1024
POL_M3_GV_B     equ 2
POL_M3_AM_N     equ 50000
POL_M3_AM_HIT   equ 31337

%macro M3_LAUNCH 3                      ; kernel, grid x, grid y
    mov edi,G803_%1
    mov esi,G803_%1_RES
    mov edx,G803_%1_LDS
    mov ecx,G803_%1_BLK
    mov r8d,%2
    mov r9d,%3
    call pol_m3_launch
    test eax,eax
    jz .tmo
%endmacro

%macro M3_SYS 2                         ; dst reg, bytes
    mov edi,%2
    mov esi,2
    call pol_hal_alloc
    test rax,rax
    jz .oom
    mov %1,rax
%endmacro

; xorshift32 -> eax = float bits in [-1, 1)
pol_m3_rand:
    mov eax,[pol_m3_seed]
    mov edx,eax
    shl edx,13
    xor eax,edx
    mov edx,eax
    shr edx,17
    xor eax,edx
    mov edx,eax
    shl edx,5
    xor eax,edx
    mov [pol_m3_seed],eax
    shr eax,9
    or eax,0x40000000                   ; [2, 4)
    movd xmm0,eax
    subss xmm0,[pol_m3_f3]
    movd eax,xmm0
    ret

; rdi = float array, ecx = count
pol_m3_fill:
    push rbx
    push r12
    mov rbx,rdi
    mov r12d,ecx
.l:
    test r12d,r12d
    jz .d
    call pol_m3_rand
    mov [rbx],eax
    add rbx,4
    dec r12d
    jmp .l
.d:
    sfence
    pop r12
    pop rbx
    ret

; rdi = a, rsi = b, ecx = n -> xmm0 = sequential dot product
pol_m3_dot:
    xorps xmm0,xmm0
.l:
    test ecx,ecx
    jz .d
    movss xmm1,[rdi]
    mulss xmm1,[rsi]
    addss xmm0,xmm1
    add rdi,4
    add rsi,4
    dec ecx
    jmp .l
.d:
    ret

; pol_m3_cmp(rdi = gpu, rsi = ref, ecx = n) -> eax 1 pass / 0 fail.
; [pol_m3_maxerr] = worst |g - r| / (|r| + 1), [pol_m3_bad] = first bad index
pol_m3_cmp:
    mov dword [pol_m3_maxerr],0
    mov dword [pol_m3_bad],-1
    xor edx,edx
.l:
    cmp edx,ecx
    jae .done
    movss xmm0,[rdi+rdx*4]
    ucomiss xmm0,xmm0
    jp .bad                             ; NaN
    movss xmm1,[rsi+rdx*4]
    subss xmm0,xmm1
    andps xmm0,[pol_m3_absmask]
    andps xmm1,[pol_m3_absmask]
    addss xmm1,[pol_m3_f1]
    divss xmm0,xmm1
    movd eax,xmm0
    cmp eax,[pol_m3_maxerr]
    jbe .nomax                          ; positive floats order like integers
    mov [pol_m3_maxerr],eax
.nomax:
    cmp eax,POL_M3_TOL
    jbe .next
.bad:
    cmp dword [pol_m3_bad],-1
    jne .next
    mov [pol_m3_bad],edx
.next:
    inc edx
    jmp .l
.done:
    xor eax,eax
    cmp dword [pol_m3_bad],-1
    sete al
    ret

; Print "M3 <name> OK|FAIL maxerr=<bits> [bad=<i>]" (rdi = name, eax = pass)
pol_m3_report:
    push rbx
    mov ebx,eax
    call puts
    lea rdi,[k_pol_m3_ok]
    test ebx,ebx
    jnz .p
    lea rdi,[k_pol_m3_fail]
.p:
    call puts
    lea rdi,[k_pol_m3_err]
    mov esi,[pol_m3_maxerr]
    call pol_field
    cmp dword [pol_m3_bad],-1
    je .nl
    lea rdi,[k_pol_m3_bad]
    mov esi,[pol_m3_bad]
    call pol_field
.nl:
    call nl
    mov eax,ebx
    pop rbx
    ret

; pol_m3_launch(edi = blob offset, esi = VGPRs|SGPRs<<16, edx = LDS bytes,
;               ecx = block, r8d = grid x, r9d = grid y) -> eax 1 / 0.
; Kernarg = [pol_m3_karg]; synchronous.
pol_m3_launch:
    push rbx
    push r12
    push r13
    push r14
    push rbp
    mov r12d,ecx
    mov r13d,r8d
    mov r14d,r9d
    mov ebp,edx
    mov eax,edi
    mov rbx,[pol_m3_ib]
    mov r8d,esi
    mov r9d,ebp
    mov rsi,[pol_m3_code]
    add rsi,rax
    xor edx,edx
    mov rcx,[pol_m3_karg]
    mov rdi,rbx
    call pol_hal_fill_launch
    mov [rbx+POL_LAUNCH_THREADS_X*4],r12d
    mov [rbx+POL_LAUNCH_GRID_X*4],r13d
    mov [rbx+(POL_LAUNCH_GRID_X+1)*4],r14d
    mov rdi,rbx
    mov esi,eax
    call pol_hal_submit
    test rax,rax
    jz .f
    mov rsi,rax
    mov rdi,[pol_work_cpu]
    add rdi,POL_W_HAL_FENCE
    call pol_hal_wait_u64
    jmp .o
.f:
    xor eax,eax
.o:
    pop rbp
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; pol_run_m3 (after M2c) -> eax 1 / 0
; ----------------------------------------------------------------------------
pol_run_m3:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    mov dword [pol_step],30
    mov dword [pol_m3_seed],0x2545f491
    mov byte [pol_m3_fails],0
    ; kernel blob -> VRAM
    mov edi,G803_BLOB_SIZE
    xor esi,esi
    call pol_hal_alloc
    test rax,rax
    jz .oom
    mov [pol_m3_code],rax
    M3_SYS rbx,G803_BLOB_SIZE
    mov rdi,rbx
    lea rsi,[pol_g803_blob]
    mov ecx,G803_BLOB_SIZE
    rep movsb
    sfence
    mov rdi,[pol_m3_code]
    mov rsi,rbx
    mov edx,G803_BLOB_SIZE
    call pol_sdma_copy
    test eax,eax
    jz .tmo
    M3_SYS rax,256
    mov [pol_m3_karg],rax
    M3_SYS rax,POL_LAUNCH_DW*4
    mov [pol_m3_ib],rax
    lea rdi,[k_pol_m3_up]
    mov rsi,[pol_m3_code]
    call pol_field
    call nl

    ; ---- k_vec_add_128 -------------------------------------------------------
    mov dword [pol_step],31
    M3_SYS r12,POL_M3_VA_N*4            ; a
    M3_SYS r13,POL_M3_VA_N*4            ; b
    M3_SYS r14,POL_M3_VA_N*4            ; dst
    M3_SYS r15,POL_M3_VA_N*4            ; ref
    mov rdi,r12
    mov ecx,POL_M3_VA_N
    call pol_m3_fill
    mov rdi,r13
    mov ecx,POL_M3_VA_N
    call pol_m3_fill
    mov rax,[pol_m3_karg]
    mov [rax+0x00],r12
    mov [rax+0x08],r13
    mov [rax+0x10],r14
    mov dword [rax+0x18],POL_M3_VA_N
    M3_LAUNCH k_vec_add_128,(POL_M3_VA_N+511)/512,1
    xor ecx,ecx
.va_ref:
    movss xmm0,[r12+rcx*4]
    addss xmm0,[r13+rcx*4]
    movss [r15+rcx*4],xmm0
    inc ecx
    cmp ecx,POL_M3_VA_N
    jb .va_ref
    mov rdi,r14
    mov rsi,r15
    mov ecx,POL_M3_VA_N
    call pol_m3_cmp
    lea rdi,[k_pol_m3_va]
    call pol_m3_report
    test eax,eax
    jnz .rn
    inc byte [pol_m3_fails]

    ; ---- k_rmsnorm_256 -------------------------------------------------------
.rn:
    mov dword [pol_step],32
    M3_SYS r12,POL_M3_RN_ROWS*POL_M3_RN_DIM*4      ; x
    M3_SYS r13,POL_M3_RN_DIM*4                     ; w
    M3_SYS r14,POL_M3_RN_ROWS*POL_M3_RN_DIM*4      ; y
    M3_SYS r15,POL_M3_RN_ROWS*POL_M3_RN_DIM*4      ; ref
    mov rdi,r12
    mov ecx,POL_M3_RN_ROWS*POL_M3_RN_DIM
    call pol_m3_fill
    mov rdi,r13
    mov ecx,POL_M3_RN_DIM
    call pol_m3_fill
    mov rax,[pol_m3_karg]
    mov [rax+0x00],r12
    mov [rax+0x08],r13
    mov [rax+0x10],r14
    mov dword [rax+0x18],POL_M3_RN_DIM
    mov dword [rax+0x1c],0x358637bd     ; eps 1e-6
    mov dword [rax+0x20],0x3a800000     ; 1/1024
    M3_LAUNCH k_rmsnorm_256,POL_M3_RN_ROWS,1
    xor ebx,ebx                         ; row
.rn_row:
    mov eax,ebx
    imul eax,POL_M3_RN_DIM*4
    lea rdi,[r12+rax]
    lea rbp,[r15+rax]
    mov rsi,rdi
    mov ecx,POL_M3_RN_DIM
    call pol_m3_dot                     ; sum x^2
    mulss xmm0,[pol_m3_invdim]
    addss xmm0,[pol_m3_eps]
    sqrtss xmm0,xmm0
    movss xmm2,[pol_m3_f1]
    divss xmm2,xmm0                     ; scale
    mov eax,ebx
    imul eax,POL_M3_RN_DIM*4
    xor ecx,ecx
.rn_el:
    movss xmm0,[r12+rax]
    mulss xmm0,xmm2
    mulss xmm0,[r13+rcx*4]
    movss [rbp+rcx*4],xmm0
    add eax,4
    inc ecx
    cmp ecx,POL_M3_RN_DIM
    jb .rn_el
    inc ebx
    cmp ebx,POL_M3_RN_ROWS
    jb .rn_row
    mov rdi,r14
    mov rsi,r15
    mov ecx,POL_M3_RN_ROWS*POL_M3_RN_DIM
    call pol_m3_cmp
    lea rdi,[k_pol_m3_rn]
    call pol_m3_report
    test eax,eax
    jnz .gv
    inc byte [pol_m3_fails]

    ; ---- k_gemv_f32_4w -------------------------------------------------------
.gv:
    mov dword [pol_step],33
    M3_SYS r12,POL_M3_GV_M*POL_M3_GV_K*4           ; W0 staging (sysmem)
    mov rdi,r12
    mov ecx,POL_M3_GV_M*POL_M3_GV_K
    call pol_m3_fill
    mov edi,POL_M3_GV_M*POL_M3_GV_K*4
    xor esi,esi
    call pol_hal_alloc                             ; W0 in VRAM
    test rax,rax
    jz .oom
    mov [pol_m3_w0],rax
    mov rdi,rax
    mov rsi,r12
    mov edx,POL_M3_GV_M*POL_M3_GV_K*4
    call pol_sdma_copy
    test eax,eax
    jz .tmo
    M3_SYS r13,POL_M3_GV_B*POL_M3_GV_K*4           ; x
    M3_SYS r14,POL_M3_GV_K*4                       ; w1
    M3_SYS r15,(POL_M3_GV_B*POL_M3_GV_M+POL_M3_GV_B)*4  ; y0 | y1
    M3_SYS rbp,(POL_M3_GV_B*POL_M3_GV_M+POL_M3_GV_B)*4  ; ref
    mov rdi,r13
    mov ecx,POL_M3_GV_B*POL_M3_GV_K
    call pol_m3_fill
    mov rdi,r14
    mov ecx,POL_M3_GV_K
    call pol_m3_fill
    mov rax,[pol_m3_karg]
    mov rdx,[pol_m3_w0]
    mov [rax+0x00],rdx
    mov [rax+0x08],r13
    mov [rax+0x10],r15
    mov dword [rax+0x18],POL_M3_GV_M
    mov dword [rax+0x1c],POL_M3_GV_K
    mov dword [rax+0x20],POL_M3_GV_K*4
    mov [rax+0x28],r14
    lea rdx,[r15+POL_M3_GV_B*POL_M3_GV_M*4]
    mov [rax+0x30],rdx
    M3_LAUNCH k_gemv_f32_4w,POL_M3_GV_M+1,POL_M3_GV_B
    xor ebx,ebx                         ; b*M0 + r
.gv_ref:
    mov eax,ebx
    xor edx,edx
    mov ecx,POL_M3_GV_M
    div ecx                             ; eax = b, edx = r
    imul eax,POL_M3_GV_K*4
    lea rsi,[r13+rax]
    imul edx,POL_M3_GV_K*4
    lea rdi,[r12+rdx]
    mov ecx,POL_M3_GV_K
    call pol_m3_dot
    movss [rbp+rbx*4],xmm0
    inc ebx
    cmp ebx,POL_M3_GV_B*POL_M3_GV_M
    jb .gv_ref
    xor ebx,ebx
.gv_ref1:
    mov eax,ebx
    imul eax,POL_M3_GV_K*4
    lea rsi,[r13+rax]
    mov rdi,r14
    mov ecx,POL_M3_GV_K
    call pol_m3_dot
    movss [rbp+(POL_M3_GV_B*POL_M3_GV_M)*4+rbx*4],xmm0
    inc ebx
    cmp ebx,POL_M3_GV_B
    jb .gv_ref1
    mov rdi,r15
    mov rsi,rbp
    mov ecx,POL_M3_GV_B*POL_M3_GV_M+POL_M3_GV_B
    call pol_m3_cmp
    lea rdi,[k_pol_m3_gv]
    call pol_m3_report
    test eax,eax
    jnz .am
    inc byte [pol_m3_fails]

    ; ---- k_argmax_fast_p1 + p2 -----------------------------------------------
.am:
    mov dword [pol_step],34
    M3_SYS r12,POL_M3_AM_N*4            ; logits
    M3_SYS r13,128*8                    ; scratch
    M3_SYS r14,64                       ; out id
    mov rdi,r12
    mov ecx,POL_M3_AM_N
    call pol_m3_fill
    mov dword [r12+POL_M3_AM_HIT*4],0x40a00000      ; 5.0
    mov dword [r12+40001*4],0x40a00000              ; tie, higher index
    mov dword [r12+7*4],0x409ccccd                  ; 4.9
    mov dword [r14],0xffffffff
    sfence
    mov rax,[pol_m3_karg]
    mov [rax+0x00],r12
    mov [rax+0x08],r13
    mov dword [rax+0x10],POL_M3_AM_N
    M3_LAUNCH k_argmax_fast_p1,128,1
    mov rax,[pol_m3_karg]
    mov [rax+0x00],r13
    mov [rax+0x08],r14
    mov dword [rax+0x10],128
    M3_LAUNCH k_argmax_fast_p2,1,1
    mov dword [pol_m3_maxerr],0
    mov eax,[r14]
    mov [pol_m3_bad],eax
    lea rdi,[k_pol_m3_am]
    call puts
    lea rdi,[k_pol_m3_id]
    mov esi,[r14]
    call pol_field
    call nl
    cmp dword [r14],POL_M3_AM_HIT
    je .summary
    inc byte [pol_m3_fails]

.summary:
    cmp byte [pol_m3_fails],0
    jne .err
    lea rdi,[k_pol_m3_pass]
    call puts
    call nl
    mov eax,1
    jmp .out
.oom:
    lea rdi,[k_pol_m3_oom]
    call puts
    call nl
    jmp .err
.tmo:
    lea rdi,[k_pol_tmo]
    call puts
    lea rdi,[k_pol_hfence]
    mov rax,[pol_work_cpu]
    mov rsi,[rax+POL_W_HAL_FENCE]
    call pol_field
    call nl
    mov r15,[pol_mmio]
    call pol_cp_dump
.err:
    mov qword [pol_m3_code],0           ; M3b needs a blob that passed M3a
    lea rdi,[k_pol_err]
    mov esi,[pol_step]
    call pol_field
    call nl
    xor eax,eax
.out:
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; M3b: the gfx803 kernel test pack (build/gfx803_tests.bin, generated by
; tools/gfx803_testpack.py). Each case is one launch with its own buffers;
; checked buffers are compared with the float64 Python reference.
; ============================================================================
G8TP_CASE       equ 320                 ; case record before its buffer records
G8TP_BUF        equ 24
G8TP_NONE       equ 0xffffffff
POL_M3B_MAXBUF  equ 16

; f16 bits (eax) -> f32 bits (eax); subnormals flush to zero. Clobbers ecx, edx.
pol_h2f:
    mov edx,eax
    and edx,0x8000
    shl edx,16
    mov ecx,eax
    and ecx,0x7c00
    jz .zero
    cmp ecx,0x7c00
    je .inf
    and eax,0x7fff
    shl eax,13
    add eax,0x38000000                  ; rebias 15 -> 127
    or eax,edx
    ret
.inf:
    and eax,0x3ff
    shl eax,13
    or eax,0x7f800000
    or eax,edx
    ret
.zero:
    mov eax,edx
    ret

; pol_m3b_cmp(rdi = gpu, rsi = ref, ecx = count, edx = type 0 f32 / 1 f16 /
; 2 u32, r8d = tol) -> eax 1 / 0. Raises [pol_m3_maxerr]; the first bad index
; goes to [pol_m3_bad] if it is still -1.
pol_m3b_cmp:
    push rbx
    push r12
    push r13
    push r14
    mov r12d,ecx
    mov r13d,edx
    xor ebx,ebx
    mov r14d,1
.l:
    cmp ebx,r12d
    jae .done
    cmp r13d,2
    je .u32
    cmp r13d,1
    je .half
    mov eax,[rdi+rbx*4]
    mov r9d,[rsi+rbx*4]
    jmp .flt
.half:
    movzx eax,word [rsi+rbx*2]
    call pol_h2f
    mov r9d,eax
    movzx eax,word [rdi+rbx*2]
    call pol_h2f
.flt:
    movd xmm0,eax
    ucomiss xmm0,xmm0
    jp .bad                             ; NaN
    movd xmm1,r9d
    subss xmm0,xmm1
    andps xmm0,[pol_m3_absmask]
    andps xmm1,[pol_m3_absmask]
    addss xmm1,[pol_m3_f1]
    divss xmm0,xmm1
    movd eax,xmm0
    cmp eax,[pol_m3_maxerr]
    jbe .nomax
    mov [pol_m3_maxerr],eax
.nomax:
    cmp eax,r8d
    jbe .next
    jmp .bad
.u32:
    mov eax,[rdi+rbx*4]
    cmp eax,[rsi+rbx*4]
    je .next
.bad:
    xor r14d,r14d
    cmp dword [pol_m3_bad],-1
    jne .next
    mov [pol_m3_bad],ebx
.next:
    inc ebx
    jmp .l
.done:
    mov eax,r14d
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; pol_run_m3b (after pol_run_m3 uploaded the blob) -> eax 1 / 0
; rbx = pack, r12 = cases left, r13 = case, r14 = buffer records, r15 = index
; ----------------------------------------------------------------------------
pol_run_m3b:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    mov dword [pol_step],40
    mov byte [pol_m3_fails],0
    lea rbx,[pol_g803_tests]
    cmp dword [rbx],'G8TP'
    jne .badpack
    cmp qword [pol_m3_code],0
    je .badpack
    mov r12d,[rbx+4]
    lea r13,[rbx+16]
.case:
    test r12d,r12d
    jz .summary
    inc dword [pol_step]
    lea r14,[r13+G8TP_CASE]
    cmp dword [r13+60],POL_M3B_MAXBUF
    ja .badpack
    ; buffers: allocate, fill
    xor r15d,r15d
.alloc:
    cmp r15d,[r13+60]
    jae .karg
    imul ebp,r15d,G8TP_BUF
    add rbp,r14
    mov edi,[rbp+0]
    xor esi,esi
    test dword [rbp+20],1
    jnz .va
    mov esi,2
.va:
    call pol_hal_alloc
    test rax,rax
    jz .oom
    lea rdi,[pol_m3b_va]                ; RIP-relative base, then index
    mov [rdi+r15*8],rax
    mov rdi,rax
    call pol_hal_cpu_ptr
    test rax,rax
    jz .oom
    lea rsi,[pol_m3b_cpu]
    mov [rsi+r15*8],rax
    mov esi,[rbp+4]
    cmp esi,G8TP_NONE
    je .anext
    mov rdi,rax
    add rsi,rbx
    mov ecx,[rbp+0]
    rep movsb
.anext:
    inc r15d
    jmp .alloc
.karg:
    sfence
    mov rdi,[pol_m3_karg]
    lea rsi,[r13+64]
    mov ecx,256
    rep movsb
    mov rdi,[pol_m3_karg]
    xor r15d,r15d
.patch:
    cmp r15d,[r13+60]
    jae .launch
    imul ebp,r15d,G8TP_BUF
    add rbp,r14
    lea rcx,[pol_m3b_va]
    mov rax,[rcx+r15*8]
    mov ecx,[rbp+12]
    cmp ecx,G8TP_NONE
    je .p2
    mov [rdi+rcx],rax
.p2:
    mov ecx,[rbp+16]
    cmp ecx,G8TP_NONE
    je .pnext
    mov [rdi+rcx],rax
.pnext:
    inc r15d
    jmp .patch
.launch:
    mov edi,[r13+32]
    mov esi,[r13+36]
    mov edx,[r13+40]
    mov ecx,[r13+44]
    mov r8d,[r13+48]
    mov r9d,[r13+52]
    call pol_m3_launch
    test eax,eax
    jz .tmo
    ; compare every buffer with an expected image
    mov dword [pol_m3_maxerr],0
    mov dword [pol_m3_bad],-1
    mov dword [pol_m3b_ok],1
    xor r15d,r15d
.check:
    cmp r15d,[r13+60]
    jae .report
    imul ebp,r15d,G8TP_BUF
    add rbp,r14
    mov esi,[rbp+8]
    cmp esi,G8TP_NONE
    je .cnext
    add rsi,rbx
    lea rdi,[pol_m3b_cpu]
    mov rdi,[rdi+r15*8]
    mov edx,[rbp+20]
    shr edx,4
    and edx,3
    mov ecx,[rbp+0]
    shr ecx,2
    cmp edx,1
    jne .words
    mov ecx,[rbp+0]
    shr ecx,1
.words:
    mov r8d,[r13+56]
    cmp dword [pol_m3_bad],-1
    jne .cmp
    mov [pol_m3b_badbuf],r15d
.cmp:
    call pol_m3b_cmp
    and [pol_m3b_ok],eax
.cnext:
    inc r15d
    jmp .check
.report:
    lea rdi,[k_pol_m3b]
    call puts
    mov rdi,r13
    call puts
    lea rdi,[k_pol_m3_sp]
    call puts
    lea rdi,[k_pol_m3_ok]
    cmp dword [pol_m3b_ok],0
    jne .rp
    inc byte [pol_m3_fails]
    lea rdi,[k_pol_m3_fail]
.rp:
    call puts
    lea rdi,[k_pol_m3_err]
    mov esi,[pol_m3_maxerr]
    call pol_field
    cmp dword [pol_m3_bad],-1
    je .rnl
    lea rdi,[k_pol_m3_buf]
    mov esi,[pol_m3b_badbuf]
    call pol_field
    lea rdi,[k_pol_m3_bad]
    mov esi,[pol_m3_bad]
    call pol_field
.rnl:
    call nl
    ; next case
    mov eax,[r13+60]
    imul eax,G8TP_BUF
    lea r13,[r14+rax]
    dec r12d
    jmp .case
.summary:
    cmp byte [pol_m3_fails],0
    jne .err
    lea rdi,[k_pol_m3b_pass]
    call puts
    call nl
    mov eax,1
    jmp .out
.badpack:
    lea rdi,[k_pol_m3b_pack]
    call puts
    call nl
    jmp .err
.oom:
    lea rdi,[k_pol_m3_oom]
    call puts
    call nl
    jmp .err
.tmo:
    lea rdi,[k_pol_m3b]
    call puts
    mov rdi,r13
    call puts
    call nl
    lea rdi,[k_pol_tmo]
    call puts
    lea rdi,[k_pol_hfence]
    mov rax,[pol_work_cpu]
    mov rsi,[rax+POL_W_HAL_FENCE]
    call pol_field
    call nl
    mov r15,[pol_mmio]
    call pol_cp_dump
.err:
    lea rdi,[k_pol_err]
    mov esi,[pol_step]
    call pol_field
    call nl
    xor eax,eax
.out:
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
