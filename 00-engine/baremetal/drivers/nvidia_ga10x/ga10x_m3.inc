; ============================================================================
; gpu/ga102_m3.inc - M3 Zero-Linux Bare-Metal Qwen3-0.6B Q8_0 Inference Engine
;
; Pure x86-64 NASM + Hand-Assembled Ampere SM86 (GA102) SASS.
; Runs directly on MSI RTX 3090 via M1 (GSP-RM) + M2 (GMMU v2 + 0xC7C0/0xC7B5).
; Zero Linux. Zero nvidia.ko. Zero CUDA. Zero C. Zero libc.
; ============================================================================

; GPU Virtual Addresses for M3 (49-bit Ampere GMMU v2)
%define M3_VA_CTRL          0x0000001020000000  ; 1 MiB coherent sysmem (<40-bit for RELEASE0!)
%define M3_VA_STAGE         0x0000001030000000  ; 2 MiB coherent sysmem DMA staging buffer
%define M3_VA_VRAM_START    0x0000002100000000  ; 2 MiB-aligned GDDR6X VRAM allocator base

; Offsets inside m3_ctrl_buf (1 MiB, CPU = m3_ctrl_buf+off, GPU = M3_VA_CTRL+off)
%define M3_OFF_STATE        0x00000             ; {u32 tok, u32 pos, u32 out_tok, u32 pad}
%define M3_OFF_TAIL_FLAG    0x00100             ; u64 tail QMD RELEASE0 completion flag
%define M3_OFF_PB_PREFILL   0x00200             ; 6 dwords (24B) prefill pushbuffer
%define M3_OFF_PB_DECODE    0x00300             ; 6 dwords (24B) decode pushbuffer
%define M3_OFF_QMDS         0x01000             ; 160 slots * 1024B (256B QMD + 768B cbuf0)
%define M3_OFF_CHAIN_PREF   0x40000             ; 160 * 256B packed prefill DEPENDENT_QMD0 chain
%define M3_OFF_CHAIN_DEC    0x50000             ; 160 * 256B packed decode DEPENDENT_QMD0 chain

%define M3_STAGE_BYTES      (2 * 1024 * 1024)
%define M3_MAX_SEQ          2048
%define M3_MAX_GEN          256

; ASML v2 header offsets
%define M3_HDR_MAGIC        0
%define M3_HDR_VERSION      4
%define M3_HDR_DIM          8
%define M3_HDR_HIDDEN_DIM   12
%define M3_HDR_N_LAYERS     16
%define M3_HDR_N_HEADS      20
%define M3_HDR_N_KV_HEADS   24
%define M3_HDR_HEAD_DIM     28
%define M3_HDR_VOCAB_SIZE   32
%define M3_HDR_MAX_SEQ_LEN  36
%define M3_HDR_RMS_EPS      40
%define M3_HDR_ROPE_THETA   44
%define M3_HDR_EOS_1        48
%define M3_HDR_EOS_2        52
%define M3_HDR_HT_MASK      56
%define M3_HDR_FLAGS        60
%define M3_HDR_OFF_TOK      64
%define M3_HDR_OFF_EMB      72
%define M3_HDR_OFF_LAYERS   80
%define M3_HDR_LAYER_STRIDE 88
%define M3_HDR_OFF_FNORM    96
%define M3_HDR_FILE_SIZE    104

; Qwen3 special token IDs
%define M3_TOK_ENDOFTEXT    151643
%define M3_TOK_IM_START     151644
%define M3_TOK_IM_END       151645
%define M3_TOK_THINK_START  151667
%define M3_TOK_THINK_END    151668
%define M3_TOK_USER         872
%define M3_TOK_ASSISTANT    77091
%define M3_TOK_NL           198
%define M3_TOK_NL2          271

; QMDv03_00 chaining & membar constants
%define M3_QMD_DW11_SYSMEMBAR   0x44010000
%define M3_QMD_DEP0_PTR_OFF     (15 * 4)
%define M3_QMD_DEP0_CTRL_OFF    (16 * 4)
%define M3_QMD_DEP0_LINK        0x13
%define M3_QMD_DEP0_MASK        0x1f
%define M3_NVC7C0_INV_GLOBAL    0x00000010

; Merge hash table constants (524,288 slots, 16B/entry)
%define M3_HT_EMPTY_RANK    0xFFFFFFFF
%define M3_HT_SHIFT         45
%define M3_FIB_MULT_64      0x9E3779B97F4A7C15

; ============================================================================
; Pure AVX1 FP64 RoPE Math (zero FMA, zero libm, ~1e-13 accuracy)
; ============================================================================

; xmm0 = m3_log_f64(xmm0 > 0)
m3_log_f64:
    vmovq rax,xmm0
    mov rcx,rax
    shr rcx,52
    and ecx,0x7ff
    sub rcx,1023
    mov rdx,0x000fffffffffffff
    and rax,rdx
    mov rdx,0x3ff0000000000000
    or rax,rdx
    vmovq xmm0,rax
    vucomisd xmm0,[m3_d_sqrt2]
    jb .red
    vmulsd xmm0,xmm0,[m3_d_half]
    inc rcx
.red:
    vmovsd xmm1,[m3_d_one]
    vsubsd xmm2,xmm0,xmm1
    vaddsd xmm3,xmm0,xmm1
    vdivsd xmm0,xmm2,xmm3
    vmulsd xmm2,xmm0,xmm0
    vmovsd xmm3,[m3_d_inv13]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_inv11]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_inv9]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_inv7]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_inv5]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_inv3]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_one]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,xmm3
    vcvtsi2sd xmm4,xmm4,rcx
    vmulsd xmm4,xmm4,[m3_d_ln2]
    vaddsd xmm0,xmm3,xmm4
    ret

; xmm0 = m3_exp_f64(xmm0)
m3_exp_f64:
    vmulsd xmm1,xmm0,[m3_d_log2e]
    vroundsd xmm1,xmm1,xmm1,0
    vcvtsd2si rax,xmm1
    vmulsd xmm2,xmm1,[m3_d_ln2]
    vsubsd xmm0,xmm0,xmm2
    vmovsd xmm3,[m3_d_e10]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_e9]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_e8]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_e7]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_e6]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_e5]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_e4]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_e3]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_half]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_one]
    vmulsd xmm3,xmm3,xmm0
    vaddsd xmm3,xmm3,[m3_d_one]
    add rax,1023
    shl rax,52
    vmovq xmm2,rax
    vmulsd xmm0,xmm3,xmm2
    ret

; (xmm0=sin, xmm1=cos) = m3_sincos_f64(xmm0=angle)
m3_sincos_f64:
    vmulsd xmm1,xmm0,[m3_d_inv_pio2]
    vroundsd xmm1,xmm1,xmm1,0
    vcvtsd2si rax,xmm1
    vmulsd xmm2,xmm1,[m3_d_pio2_hi]
    vsubsd xmm0,xmm0,xmm2
    vmulsd xmm2,xmm1,[m3_d_pio2_lo]
    vsubsd xmm0,xmm0,xmm2
    vmulsd xmm2,xmm0,xmm0
    vmovsd xmm3,[m3_d_sin_s5]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_sin_s4]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_sin_s3]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_sin_s2]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_sin_s1]
    vmulsd xmm3,xmm3,xmm2
    vaddsd xmm3,xmm3,[m3_d_one]
    vmulsd xmm3,xmm3,xmm0
    vmovsd xmm4,[m3_d_cos_c5]
    vmulsd xmm4,xmm4,xmm2
    vaddsd xmm4,xmm4,[m3_d_cos_c4]
    vmulsd xmm4,xmm4,xmm2
    vaddsd xmm4,xmm4,[m3_d_cos_c3]
    vmulsd xmm4,xmm4,xmm2
    vaddsd xmm4,xmm4,[m3_d_cos_c2]
    vmulsd xmm4,xmm4,xmm2
    vaddsd xmm4,xmm4,[m3_d_cos_c1]
    vmulsd xmm4,xmm4,xmm2
    vaddsd xmm4,xmm4,[m3_d_one]
    and eax,3
    jz .q0
    cmp eax,1
    je .q1
    cmp eax,2
    je .q2
    vxorpd xmm0,xmm4,[m3_d_sign]
    vmovapd xmm1,xmm3
    ret
.q0:
    vmovapd xmm0,xmm3
    vmovapd xmm1,xmm4
    ret
.q1:
    vmovapd xmm0,xmm4
    vxorpd xmm1,xmm3,[m3_d_sign]
    ret
.q2:
    vxorpd xmm0,xmm3,[m3_d_sign]
    vxorpd xmm1,xmm4,[m3_d_sign]
    ret

; m3_init_rope_freqs(rdi=out_f64, rsi=head_dim, xmm0=theta_f32)
m3_init_rope_freqs:
    push rbx
    push r12
    push r13
    sub rsp,16
    mov r12,rdi
    mov r13,rsi
    vcvtss2sd xmm0,xmm0,xmm0
    call m3_log_f64
    vcvtsi2sd xmm1,xmm1,r13
    vdivsd xmm0,xmm0,xmm1
    vxorpd xmm0,xmm0,[m3_d_sign]
    vmovsd [rsp],xmm0
    shr r13,1
    xor ebx,ebx
.lp:
    cmp rbx,r13
    jae .done
    lea rax,[rbx+rbx]
    vcvtsi2sd xmm0,xmm0,rax
    vmulsd xmm0,xmm0,[rsp]
    call m3_exp_f64
    vmovsd [r12+rbx*8],xmm0
    inc rbx
    jmp .lp
.done:
    add rsp,16
    pop r13
    pop r12
    pop rbx
    ret

; m3_compute_rope_cs(rdi=cos_out, rsi=sin_out, rdx=inv_freq, rcx=half_dim, r8=pos)
m3_compute_rope_cs:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,16
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov r15,rcx
    vcvtsi2sd xmm0,xmm0,r8
    vmovsd [rsp],xmm0
    xor ebx,ebx
.lp:
    cmp rbx,r15
    jae .done
    vmovsd xmm0,[rsp]
    vmulsd xmm0,xmm0,[r14+rbx*8]
    call m3_sincos_f64
    vcvtsd2ss xmm0,xmm0,xmm0
    vcvtsd2ss xmm1,xmm1,xmm1
    vmovss [r13+rbx*4],xmm0
    vmovss [r12+rbx*4],xmm1
    inc rbx
    jmp .lp
.done:
    add rsp,16
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Bare-Metal GDDR6X VRAM Bump Allocator & 2 MiB DMA Uploader
; ============================================================================

; m3_alloc_vram(rdi=size_bytes) -> rax=gpu_va (0 on failure), 2 MiB aligned huge pages!
m3_alloc_vram:
    push rbx
    push r12
    push r13
    lea r12,[rdi+0x1fffff]
    shr r12,21                          ; num 2 MiB pages
    test r12,r12
    jnz .nz
    mov r12d,1
.nz:
    mov rbx,[m3_vram_va_cur]
    mov r13,[m2_vram_cur]
    mov rdi,rbx
    mov rsi,r13
    mov rdx,r12
    xor ecx,ecx                         ; aperture=0 (GDDR6X VIDMEM)
    xor r8d,r8d                         ; vol=0 (L2 cacheable!)
    call m2_map_pages_2m
    test eax,eax
    jz .fail
    shl r12,21
    add [m3_vram_va_cur],r12
    add [m2_vram_cur],r12
    mov rax,rbx
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r13
    pop r12
    pop rbx
    ret

; m3_dma_upload(rdi=dst_vram_va, rsi=src_cpu_ptr, rdx=bytes) -> eax=1 ok / 0 fail
m3_dma_upload:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi                         ; dst_vram_va
    mov r13,rsi                         ; src_cpu_ptr
    mov r14,rdx                         ; remaining bytes
.lp:
    test r14,r14
    jz .ok
    mov rbx,r14
    cmp rbx,M3_STAGE_BYTES
    jbe .sz_ok
    mov rbx,M3_STAGE_BYTES
.sz_ok:
    lea rdi,[m3_stage_buf]
    mov rsi,r13
    mov rcx,rbx
    shr rcx,3
    rep movsq
    mov rcx,rbx
    and rcx,7
    rep movsb
    sfence
    mov rdi,r12
    mov rsi,M3_VA_STAGE
    mov rdx,rbx
    call m2_dma_copy
    test eax,eax
    jz .fail
    add r12,rbx
    add r13,rbx
    sub r14,rbx
    jmp .lp
.ok:
    mov eax,1
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; QMDv03_00 Slot Builder + Hardware DEPENDENT_QMD0 Chain Baker
; ============================================================================

; m3_alloc_qmd_slot(rdi=slot_idx, rsi=kernel_cpu_sym, edx=grid_x, ecx=block_x,
;                   r8d=regs, r9d=shmem) -> rax=qmd_cpu_ptr, rdx=cbuf0_cpu_ptr
m3_alloc_qmd_slot:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,edx                        ; grid_x
    mov r13d,ecx                        ; block_x
    mov r14d,r8d                        ; regs
    mov r15d,r9d                        ; shmem

    mov rbx,rdi
    shl rbx,10                          ; slot * 1024
    add rbx,M3_OFF_QMDS                 ; offset inside m3_ctrl_buf

    ; Resolve kernel GPU VRAM VA: vram_code + (kernel_sym - sass_kernels_start)
    lea rax,[sass_kernels_start]
    sub rsi,rax
    add rsi,[m3_vram_code]              ; prog_va

    lea rdi,[m3_ctrl_buf]
    add rdi,rbx                         ; qmd_cpu_ptr (RIP-relative base!)
    mov edx,8192                        ; prefetch 8 KiB
    mov rcx,M3_VA_CTRL
    add rcx,rbx
    add rcx,256                         ; cbuf0_gpu_va
    lea r10,[rdi+256]                   ; cbuf0_cpu_ptr
    mov r8d,r14d
    mov r9d,r15d
    call m2_fill_qmd_base

    lea rax,[m3_ctrl_buf]
    add rax,rbx
    mov [rax+12*4],r12d                 ; grid_x
    mov ecx,r13d
    shl ecx,16
    or ecx,0x30                         ; QMD major v3
    mov [rax+18*4],ecx
    lea rdx,[rax+256]                   ; cbuf0_cpu_ptr

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; m3_bake_chain(rdi=dst_off_in_ctrl, edx=num_qmds)
; Copies 256B QMDs from M3_OFF_QMDS.. and links parent->child via DEPENDENT_QMD0.
; Tail QMD sets RELEASE0 -> writes u64(1) to M3_VA_CTRL + M3_OFF_TAIL_FLAG.
m3_bake_chain:
    push rbx
    push r12
    push r13
    push r14
    lea r14,[m3_ctrl_buf]               ; RIP-relative CPU base!
    mov rbx,rdi                         ; cur dst offset in m3_ctrl_buf
    lea rsi,[r14+M3_OFF_QMDS]           ; src slot 0
    mov r12d,edx                        ; remaining count
.lp:
    lea rdi,[r14+rbx]
    mov ecx,32
    rep movsq                           ; copy 256B QMD
    add rsi,1024-256                    ; advance to next 1024B slot
    mov r13,rbx                         ; this QMD offset
    add rbx,256                         ; next QMD offset
    dec r12d
    jz .tail
    mov rax,M3_VA_CTRL
    add rax,rbx                         ; child_gpu_va
    shr rax,8
    lea rdi,[r14+r13]
    mov [rdi+M3_QMD_DEP0_PTR_OFF],eax
    and dword [rdi+M3_QMD_DEP0_CTRL_OFF],~M3_QMD_DEP0_MASK
    or dword [rdi+M3_QMD_DEP0_CTRL_OFF],M3_QMD_DEP0_LINK
    jmp .lp
.tail:
    lea rdi,[r14+r13]
    and dword [rdi+M3_QMD_DEP0_CTRL_OFF],~M3_QMD_DEP0_MASK
    mov rax,M3_VA_CTRL+M3_OFF_TAIL_FLAG
    mov [rdi+24*4],eax
    shr rax,32
    and eax,0xff
    or eax,M2_QMD_REL0_FLAGS_64B
    mov [rdi+25*4],eax
    mov qword [rdi+26*4],1
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; m3_build_pb(rdi=pb_cpu_ptr, rsi=chain_root_gpu_va, edx=inv_mask)
m3_build_pb:
    mov rax,rsi
    shr rax,8
    mov dword [rdi+0],  M2_NVM_HDR(1, M2_NVC7C0_INV_CACHES_NO_WFI, 1)
    mov [rdi+4],        edx
    mov dword [rdi+8],  M2_NVM_HDR(1, M2_NVC7C0_SEND_PCAS_A, 1)
    mov [rdi+12],       eax
    mov dword [rdi+16], M2_NVM_HDR(1, M2_NVC7C0_SEND_PCAS2_B, 1)
    mov dword [rdi+20], M2_NVC7C0_PCAS_PREFETCH_SCHED
    ret

; ============================================================================
; Bare-Metal BPE Tokenizer (reads directly from MODEL.DAT in payloads[0])
; ============================================================================

; m3_tok_encode_bpe(rdi=text, rsi=len, rdx=out_u32, rcx=max_toks) -> rax=n_tokens
m3_tok_encode_bpe:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    cmp rsi,rcx
    jbe .len_ok
    mov rsi,rcx
.len_ok:
    test rsi,rsi
    jz .ret_zero
    mov r8,[m3_b2t_ptr]
    mov r13,[m3_ht_ptr]
    mov r14,[m3_ht_mask]
    mov r15,rdx
    mov rbx,rsi
    xor eax,eax
.map_lp:
    cmp rax,rbx
    jae .bpe_lp
    movzx ecx,byte [rdi+rax]
    mov ecx,[r8+rcx*4]
    mov [r15+rax*4],ecx
    inc rax
    jmp .map_lp
.bpe_lp:
    cmp rbx,2
    jb .done
    mov ebp,M3_HT_EMPTY_RANK
    mov r9,-1
    xor r10d,r10d
    lea r11,[rbx-1]
    xor ecx,ecx
    mov rsi,M3_FIB_MULT_64
.scan_lp:
    cmp rcx,r11
    jae .scan_done
    mov eax,[r15+rcx*4]
    shl rax,32
    mov edx,[r15+rcx*4+4]
    or rax,rdx
    mov rdx,rax
    imul rdx,rsi
    shr rdx,M3_HT_SHIFT
.probe_lp:
    mov rdi,rdx
    shl rdi,4
    mov r8d,[r13+rdi+12]
    cmp r8d,M3_HT_EMPTY_RANK
    je .scan_next
    cmp [r13+rdi],rax
    je .found
    inc rdx
    and rdx,r14
    jmp .probe_lp
.found:
    cmp r8d,ebp
    jae .scan_next
    mov ebp,r8d
    mov r9,rcx
    mov r10d,[r13+rdi+8]
.scan_next:
    inc rcx
    jmp .scan_lp
.scan_done:
    cmp r9,0
    jl .done
    mov [r15+r9*4],r10d
    lea rcx,[r9+1]
    lea rdx,[rbx-1]
.shift_lp:
    cmp rcx,rdx
    jae .shift_done
    mov eax,[r15+rcx*4+4]
    mov [r15+rcx*4],eax
    inc rcx
    jmp .shift_lp
.shift_done:
    dec rbx
    jmp .bpe_lp
.ret_zero:
    xor eax,eax
    jmp .exit
.done:
    mov rax,rbx
.exit:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; m3_emit_token(edi=token_id) -> streams token text to GOP + COM1 serial
m3_emit_token:
    push rbx
    push r12
    push r13
    mov eax,edi
    cmp rax,[m3_vocab_size]
    jae .done
    mov rcx,[m3_tok_offs_ptr]
    mov edx,[rcx+rax*4]
    mov r12d,[rcx+rax*4+4]
    sub r12,rdx
    jbe .done
    mov r13,[m3_tok_bytes_ptr]
    add r13,rdx
    xor ebx,ebx
.lp:
    cmp rbx,r12
    jae .done
    movzx eax,byte [r13+rbx]
    cmp al,10
    jne .not_nl
    mov al,13
    call emit
    mov al,10
    call emit
    jmp .next
.not_nl:
    cmp al,9
    jne .not_tab
    mov al,' '
    call emit
    call emit
    jmp .next
.not_tab:
    ; Map common UTF-8 punctuation / emit printable ASCII cleanly
    cmp al,32
    jb .next
    cmp al,126
    jbe .raw
    ; Pass raw UTF-8 to serial, map non-ASCII silently on 8x8 ASCII GOP
    call emit_serial_only
    jmp .next
.raw:
    call emit
.next:
    inc rbx
    jmp .lp
.done:
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; m3_forward(edi=token_id, esi=pos, edx=compute_logits) -> eax=next_tok (-1 err)
; Single BAR0 doorbell kick -> Ampere CWD chains all 141/145 SM86 SASS kernels!
; ============================================================================
m3_forward:
    push rbx
    cmp rsi,[m3_max_seq]
    jae .err
    mov eax,edi
    cmp rax,[m3_vocab_size]
    jae .err

    ; Write {tok, pos} into coherent sysmem state, clear tail_flag = 0
    mov [m3_ctrl_buf+M3_OFF_STATE+0],edi
    mov [m3_ctrl_buf+M3_OFF_STATE+4],esi
    mov qword [m3_ctrl_buf+M3_OFF_TAIL_FLAG],0
    sfence

    test edx,edx
    jz .prefill
    mov rdi,M3_VA_CTRL+M3_OFF_PB_DECODE
    jmp .kick
.prefill:
    mov rdi,M3_VA_CTRL+M3_OFF_PB_PREFILL
.kick:
    mov esi,6
    call m2_submit_comp

    lea rdi,[m3_ctrl_buf+M3_OFF_TAIL_FLAG]
    mov esi,1
    call m2_wait_u64
    test eax,eax
    jz .err

    mov eax,[m3_ctrl_buf+M3_OFF_STATE+8]
    pop rbx
    ret
.err:
    mov eax,-1
    pop rbx
    ret

; ============================================================================
; m3_init() -> parses MODEL.DAT, uploads weights/SASS/RoPE to GDDR6X, bakes
;              145-QMD DEPENDENT_QMD0 chains. Returns eax=1 ok / 0 fail.
; ============================================================================
m3_init:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,64
    ; [rsp+0]  = layer_idx
    ; [rsp+8]  = qmd_slot_idx
    ; [rsp+16] = k_cache_l
    ; [rsp+24] = v_cache_l

    mov r15,[payloads+0]                ; MODEL.DAT base
    mov r14,[payloads+8]                ; MODEL.DAT size
    test r15,r15
    jz .no_model
    cmp r14,128
    jb .no_model
    cmp dword [r15+M3_HDR_MAGIC],0x4c4d5341
    jne .no_model
    cmp dword [r15+M3_HDR_VERSION],2
    jne .no_model

    say k_m3_start

    ; Zero m3_ctrl_buf (1 MiB) once so all QMDs/cbuf0s start clean
    lea rdi,[m3_ctrl_buf]
    mov rcx,1024*1024
    call m2_zero

    ; Parse ASML v2 header
    mov eax,[r15+M3_HDR_DIM]
    mov [m3_dim],rax
    mov eax,[r15+M3_HDR_HIDDEN_DIM]
    mov [m3_hidden_dim],rax
    mov eax,[r15+M3_HDR_N_LAYERS]
    mov [m3_n_layers],rax
    mov eax,[r15+M3_HDR_N_HEADS]
    mov [m3_n_heads],rax
    mov eax,[r15+M3_HDR_N_KV_HEADS]
    mov [m3_n_kv_heads],rax
    mov eax,[r15+M3_HDR_HEAD_DIM]
    mov [m3_head_dim],rax
    mov rax,[m3_n_heads]
    imul rax,[m3_head_dim]
    mov [m3_q_dim],rax
    mov rax,[m3_n_kv_heads]
    imul rax,[m3_head_dim]
    mov [m3_kv_dim],rax
    mov eax,[r15+M3_HDR_VOCAB_SIZE]
    mov [m3_vocab_size],rax
    mov eax,[r15+M3_HDR_MAX_SEQ_LEN]
    cmp rax,M3_MAX_SEQ
    jbe .seq_ok
    mov eax,M3_MAX_SEQ
.seq_ok:
    mov [m3_max_seq],rax
    mov rax,[r15+M3_HDR_LAYER_STRIDE]
    mov [m3_layer_stride],rax
    mov eax,[r15+M3_HDR_HT_MASK]
    mov [m3_ht_mask],rax
    mov eax,[r15+M3_HDR_EOS_1]
    mov [m3_eos1],rax
    mov eax,[r15+M3_HDR_EOS_2]
    mov [m3_eos2],rax
    mov eax,[r15+M3_HDR_RMS_EPS]
    mov [m3_rms_eps],eax
    mov eax,[r15+M3_HDR_ROPE_THETA]
    mov [m3_rope_theta],eax

    ; Tokenizer pointers directly into MODEL.DAT (zero copy!)
    mov rax,[r15+M3_HDR_OFF_TOK]
    add rax,r15
    mov rcx,[rax+0]
    add rcx,rax
    mov [m3_b2t_ptr],rcx
    mov rcx,[rax+8]
    add rcx,rax
    mov [m3_tok_offs_ptr],rcx
    mov rcx,[rax+16]
    add rcx,rax
    mov [m3_tok_bytes_ptr],rcx
    mov rcx,[rax+24]
    add rcx,rax
    mov [m3_ht_ptr],rcx

    ; Precompute float/GQA/KV constants
    vmovss xmm1,[m3_f_one]
    mov rax,[m3_dim]
    vcvtsi2ss xmm0,xmm0,rax
    vdivss xmm2,xmm1,xmm0
    vmovss [m3_inv_dim],xmm2

    mov rax,[m3_head_dim]
    vcvtsi2ss xmm0,xmm0,rax
    vdivss xmm2,xmm1,xmm0
    vmovss [m3_inv_hdim],xmm2
    vsqrtss xmm0,xmm0,xmm0
    vdivss xmm2,xmm1,xmm0
    vmovss [m3_att_scale],xmm2

    mov rax,[m3_n_heads]
    xor edx,edx
    div qword [m3_n_kv_heads]
    mov [m3_gqa_group],eax
    mov ecx,eax
    lea eax,[rcx+65535]
    xor edx,edx
    div ecx
    mov [m3_gqa_recip],eax

    mov rax,[m3_max_seq]
    imul rax,[m3_head_dim]
    shl rax,2
    mov [m3_kv_head_stride],eax
    imul rax,[m3_n_kv_heads]
    mov [m3_layer_kv_bytes],rax

    ; Map M3 coherent sysmem control (1 MiB) & DMA staging (2 MiB) in Ampere GMMU v2
    mov rdi,M3_VA_CTRL
    lea rsi,[m3_ctrl_buf]
    mov edx,256                         ; 1 MiB = 256 * 4 KiB
    mov ecx,2
    mov r8d,1
    call m2_map_pages_4k
    test eax,eax
    jz .err

    mov rdi,M3_VA_STAGE
    lea rsi,[m3_stage_buf]
    mov edx,512                         ; 2 MiB = 512 * 4 KiB
    mov ecx,2
    mov r8d,1
    call m2_map_pages_4k
    test eax,eax
    jz .err

    ; Initialize GDDR6X VRAM VA bump allocator at 0x21_0000_0000
    mov rax,M3_VA_VRAM_START
    mov [m3_vram_va_cur],rax

    ; Allocate GDDR6X VRAM regions (2 MiB huge pages!)
    ; 1. Weights (file_size - off_embed)
    mov r12,[r15+M3_HDR_OFF_EMB]
    mov r13,r14
    sub r13,r12                         ; weights_bytes (~604 MiB)
    mov rdi,r13
    call m3_alloc_vram
    test rax,rax
    jz .err
    mov [m3_vram_emb],rax
    mov rcx,[r15+M3_HDR_OFF_LAYERS]
    sub rcx,r12
    add rcx,rax
    mov [m3_vram_layers],rcx
    mov rcx,[r15+M3_HDR_OFF_FNORM]
    sub rcx,r12
    add rcx,rax
    mov [m3_vram_fnorm],rcx

    ; 2. SM86 SASS Decode Kernels (2 MiB page — includes >8 KiB prefetch tail!)
    mov edi,M3_SASS_CODE_SIZE + 16384
    call m3_alloc_vram
    test rax,rax
    jz .err
    mov [m3_vram_code],rax

    ; 3. RoPE cos + sin tables (max_seq * half_dim * 4 * 2 = 1 MiB -> 2 MiB page)
    mov rcx,[m3_head_dim]
    shr rcx,1
    imul rcx,[m3_max_seq]
    shl rcx,2                           ; single table bytes (512 KiB)
    mov [m3_rope_half_bytes],rcx
    lea rdi,[rcx*2]
    call m3_alloc_vram
    test rax,rax
    jz .err
    mov [m3_vram_rope_cos],rax
    add rax,[m3_rope_half_bytes]
    mov [m3_vram_rope_sin],rax

    ; 4. Activations + logits + argmax_scratch (fits easily in one 2 MiB page!)
    mov edi,2*1024*1024
    call m3_alloc_vram
    test rax,rax
    jz .err
    mov [m3_vram_acts],rax
    mov r12,rax
    mov [m3_va_x],r12
    mov rax,[m3_dim]
    shl rax,2
    add r12,rax
    add r12,255
    and r12,-256
    mov [m3_va_xb],r12
    add r12,rax
    add r12,255
    and r12,-256
    mov [m3_va_q],r12
    mov rax,[m3_q_dim]
    shl rax,2
    add r12,rax
    mov [m3_va_k],r12
    mov rax,[m3_kv_dim]
    shl rax,2
    add r12,rax
    mov [m3_va_v],r12
    add r12,rax
    add r12,255
    and r12,-256
    mov [m3_va_att_out],r12
    mov rax,[m3_q_dim]
    shl rax,2
    add r12,rax
    add r12,255
    and r12,-256
    mov [m3_va_gate],r12
    mov rax,[m3_hidden_dim]
    shl rax,2
    add r12,rax
    mov [m3_va_up],r12
    add r12,rax
    add r12,255
    and r12,-256
    mov [m3_va_logits],r12
    mov rax,[m3_vocab_size]
    lea r12,[r12+rax*4+255]
    and r12,-256
    mov [m3_va_argmax_scr],r12

    ; 5. Head-major persistent K & V caches (28 * 8 * 2048 * 128 * 4 = 224 MiB each)
    mov r12,[m3_layer_kv_bytes]
    imul r12,[m3_n_layers]
    mov rdi,r12
    call m3_alloc_vram
    test rax,rax
    jz .err
    mov [m3_vram_kcache],rax
    mov rdi,r12
    call m3_alloc_vram
    test rax,rax
    jz .err
    mov [m3_vram_vcache],rax

    ; Invalidate GPU MMU TLB once so all M3 sysmem & GDDR6X mappings are active!
    call m2_tlb_invalidate
    test eax,eax
    jz .err

    ; === DMA Upload 1: Model Weights -> GDDR6X VRAM via 0xC7B5 Copy Engine ===
    say k_m3_dma_w
    mov rdi,[m3_vram_emb]
    mov rsi,[r15+M3_HDR_OFF_EMB]
    add rsi,r15
    mov rdx,r13
    call m3_dma_upload
    test eax,eax
    jz .err

    ; === DMA Upload 2: Hand-Assembled SM86 SASS Decode Kernels -> GDDR6X ===
    mov rdi,[m3_vram_code]
    lea rsi,[sass_kernels_start]
    mov edx,M3_SASS_CODE_SIZE
    call m3_dma_upload
    test eax,eax
    jz .err

    ; === Precompute Exact FP64->FP32 RoPE Tables & DMA Upload -> GDDR6X ===
    say k_m3_rope
    lea rdi,[m3_inv_freq]
    mov rsi,[m3_head_dim]
    vmovss xmm0,[m3_rope_theta]
    call m3_init_rope_freqs

    lea r12,[m3_stage_buf]              ; cos staging base (512 KiB)
    mov r13,r12
    add r13,[m3_rope_half_bytes]        ; sin staging base (512 KiB)
    xor ebx,ebx                         ; pos = 0
.rope_lp:
    cmp rbx,[m3_max_seq]
    jae .rope_dma
    mov rcx,[m3_head_dim]
    shr rcx,1                           ; half_dim = 64
    mov rax,rbx
    imul rax,rcx
    shl rax,2                           ; pos * 64 * 4
    lea rdi,[r12+rax]
    lea rsi,[r13+rax]
    lea rdx,[m3_inv_freq]
    mov r8,rbx
    call m3_compute_rope_cs
    inc rbx
    jmp .rope_lp
.rope_dma:
    sfence
    mov rdi,[m3_vram_rope_cos]
    mov rsi,M3_VA_STAGE
    mov rdx,[m3_rope_half_bytes]
    shl rdx,1
    call m2_dma_copy
    test eax,eax
    jz .err

    ; === Bake All 145 QMDv03_00 Slots (Embed + 28x5 Layers + FinalNorm + LMHead + Argmax) ===
    say k_m3_bake
    mov qword [rsp+8],0                 ; slot = 0

    ; Row strides: stride(K) = K + (K >> 4)
    mov rax,[m3_dim]
    mov rcx,rax
    shr rcx,4
    add rax,rcx
    mov [m3_dim_stride],eax             ; 1088
    mov rax,[m3_q_dim]
    mov rcx,rax
    shr rcx,4
    add rax,rcx
    mov [m3_q_stride],eax               ; 2176
    mov rax,[m3_hidden_dim]
    mov rcx,rax
    shr rcx,4
    add rax,rcx
    mov [m3_hid_stride],eax             ; 3264

    ; Slot 0: k_embed_dequant
    xor edi,edi
    lea rsi,[k_embed_dequant]
    mov rdx,[m3_dim]
    add rdx,255
    shr rdx,8
    mov ecx,256
    mov r8d,24
    mov r9d,0x400
    call m3_alloc_qmd_slot
    mov rax,[m3_vram_emb]
    mov [rdx+0x160],rax
    mov rax,[m3_va_x]
    mov [rdx+0x168],rax
    mov rax,M3_VA_CTRL+M3_OFF_STATE
    mov [rdx+0x170],rax
    mov eax,[m3_dim]
    mov [rdx+0x178],eax
    mov eax,[m3_dim_stride]
    mov [rdx+0x17c],eax
    inc qword [rsp+8]

    ; 28 Transformer Layers (5 fused QMDs/layer = 140 QMDs!)
    mov qword [rsp+0],0
.lay_lp:
    mov r12,[rsp+0]
    cmp r12,[m3_n_layers]
    jae .lay_done

    ; Compute layer weight VAs in ASML v2 layout
    mov rax,r12
    imul rax,[m3_layer_stride]
    add rax,[m3_vram_layers]
    mov [m3_li_in_norm],rax
    mov rcx,[m3_dim]
    shl rcx,2
    add rax,rcx
    mov [m3_li_q_norm],rax
    mov rcx,[m3_head_dim]
    shl rcx,2
    add rax,rcx
    mov [m3_li_k_norm],rax
    add rax,rcx
    mov [m3_li_post_norm],rax
    mov rcx,[m3_dim]
    shl rcx,2
    add rax,rcx

    mov r8d,[m3_dim_stride]
    add rax,63
    and rax,-64
    mov [m3_li_w_q],rax
    mov rcx,[m3_q_dim]
    imul rcx,r8
    add rax,rcx
    add rax,63
    and rax,-64
    mov rcx,[m3_kv_dim]
    imul rcx,r8
    add rax,rcx
    add rax,63
    and rax,-64
    add rax,rcx

    add rax,63
    and rax,-64
    mov [m3_li_w_o],rax
    mov r9d,[m3_q_stride]
    mov rcx,[m3_dim]
    imul rcx,r9
    add rax,rcx

    add rax,63
    and rax,-64
    mov [m3_li_w_gate],rax
    mov rcx,[m3_hidden_dim]
    imul rcx,r8
    add rax,rcx
    add rax,63
    and rax,-64
    mov [m3_li_w_up],rax
    add rax,rcx

    add rax,63
    and rax,-64
    mov [m3_li_w_down],rax

    ; Layer K/V cache VAs
    mov rax,r12
    imul rax,[m3_layer_kv_bytes]
    mov rcx,[m3_vram_kcache]
    add rcx,rax
    mov [rsp+16],rcx
    mov rcx,[m3_vram_vcache]
    add rcx,rax
    mov [rsp+24],rcx

    ; (1) Fused in_norm + Q/K/V matvec: k_rmsnorm_matvec_q8_0
    mov r14,[m3_q_dim]
    add r14,[m3_kv_dim]
    add r14,[m3_kv_dim]
    mov rdi,[rsp+8]
    lea rsi,[k_rmsnorm_matvec_q8_0]
    lea rdx,[r14+3]
    shr rdx,2
    mov ecx,128
    mov r8d,40
    mov r9d,0x1200
    call m3_alloc_qmd_slot
    mov rax,[m3_va_q]
    mov [rdx+0x160],rax
    mov rax,[m3_li_w_q]
    mov [rdx+0x168],rax
    mov rax,[m3_va_x]
    mov [rdx+0x170],rax
    mov [rdx+0x178],r14d
    mov eax,[m3_dim]
    mov [rdx+0x17c],eax
    mov eax,[m3_dim_stride]
    mov [rdx+0x180],eax
    mov rax,[m3_li_in_norm]
    mov [rdx+0x190],rax
    mov eax,[m3_rms_eps]
    mov [rdx+0x198],eax
    mov eax,[m3_inv_dim]
    mov [rdx+0x19c],eax
    inc qword [rsp+8]

    ; (2) Mega-fused QK-Norm + RoPE + KV Store + 16-Warp GQA: k_fused_qk_rope_gqa
    mov rdi,[rsp+8]
    lea rsi,[k_fused_qk_rope_gqa]
    mov edx,[m3_n_heads]
    mov ecx,512
    mov r8d,48
    mov r9d,0x2800
    call m3_alloc_qmd_slot
    mov rax,[m3_va_att_out]
    mov [rdx+0x160],rax
    mov rax,[m3_va_q]
    mov [rdx+0x168],rax
    mov rax,[m3_va_k]
    mov [rdx+0x170],rax
    mov rax,[m3_va_v]
    mov [rdx+0x178],rax
    mov rax,[m3_li_q_norm]
    mov [rdx+0x180],rax
    mov rax,[m3_li_k_norm]
    mov [rdx+0x188],rax
    mov rax,[rsp+16]
    mov [rdx+0x190],rax
    mov rax,[rsp+24]
    mov [rdx+0x198],rax
    mov rax,[m3_vram_rope_cos]
    mov [rdx+0x1a0],rax
    mov rax,[m3_vram_rope_sin]
    mov [rdx+0x1a8],rax
    mov rax,M3_VA_CTRL+M3_OFF_STATE
    mov [rdx+0x1b0],rax
    mov eax,[m3_kv_head_stride]
    mov [rdx+0x1b8],eax
    mov eax,[m3_gqa_recip]
    mov [rdx+0x1bc],eax
    mov eax,[m3_att_scale]
    mov [rdx+0x1c0],eax
    mov eax,[m3_rms_eps]
    mov [rdx+0x1c4],eax
    mov eax,[m3_inv_hdim]
    mov [rdx+0x1c8],eax
    mov eax,[m3_gqa_group]
    mov [rdx+0x1cc],eax
    mov dword [rdx+0x1d0],1             ; has_qk_norm = 1
    inc qword [rsp+8]

    ; (3) O-proj: buf_x += W_o @ att_out (k_matvec_q8_0_4w, add_res=1)
    mov rdi,[rsp+8]
    lea rsi,[k_matvec_q8_0_4w]
    mov edx,[m3_dim]
    mov ecx,128
    mov r8d,40
    mov r9d,0x400
    call m3_alloc_qmd_slot
    mov rax,[m3_va_x]
    mov [rdx+0x160],rax
    mov rax,[m3_li_w_o]
    mov [rdx+0x168],rax
    mov rax,[m3_va_att_out]
    mov [rdx+0x170],rax
    mov eax,[m3_dim]
    mov [rdx+0x178],eax
    mov eax,[m3_q_dim]
    mov [rdx+0x17c],eax
    mov eax,[m3_q_stride]
    mov [rdx+0x180],eax
    mov dword [rdx+0x184],1
    inc qword [rsp+8]

    ; (4) Triple-fused post_norm + Gate + Up + SwiGLU: k_rmsnorm_matvec_swiglu_q8_0
    mov r14,[m3_hidden_dim]
    mov rdi,[rsp+8]
    lea rsi,[k_rmsnorm_matvec_swiglu_q8_0]
    lea rdx,[r14+3]
    shr rdx,2
    mov ecx,128
    mov r8d,48
    mov r9d,0x1200
    call m3_alloc_qmd_slot
    mov rax,[m3_va_gate]
    mov [rdx+0x160],rax
    mov rax,[m3_li_w_gate]
    mov [rdx+0x168],rax
    mov rax,[m3_va_x]
    mov [rdx+0x170],rax
    mov [rdx+0x178],r14d
    mov eax,[m3_dim]
    mov [rdx+0x17c],eax
    mov eax,[m3_dim_stride]
    mov [rdx+0x180],eax
    mov rax,[m3_li_w_up]
    mov [rdx+0x188],rax
    mov rax,[m3_li_post_norm]
    mov [rdx+0x190],rax
    mov eax,[m3_rms_eps]
    mov [rdx+0x198],eax
    mov eax,[m3_inv_dim]
    mov [rdx+0x19c],eax
    inc qword [rsp+8]

    ; (5) Down-proj: buf_x += W_down @ gate (k_matvec_q8_0_4w, add_res=1)
    mov rdi,[rsp+8]
    lea rsi,[k_matvec_q8_0_4w]
    mov edx,[m3_dim]
    mov ecx,128
    mov r8d,40
    mov r9d,0x400
    call m3_alloc_qmd_slot
    mov rax,[m3_va_x]
    mov [rdx+0x160],rax
    mov rax,[m3_li_w_down]
    mov [rdx+0x168],rax
    mov rax,[m3_va_gate]
    mov [rdx+0x170],rax
    mov eax,[m3_dim]
    mov [rdx+0x178],eax
    mov eax,[m3_hidden_dim]
    mov [rdx+0x17c],eax
    mov eax,[m3_hid_stride]
    mov [rdx+0x180],eax
    mov dword [rdx+0x184],1
    inc qword [rsp+8]

    inc qword [rsp+0]
    jmp .lay_lp

.lay_done:
    mov eax,[rsp+8]
    mov [m3_num_qmds_pref],eax          ; 141 QMDs

    ; Final RMSNorm: k_rmsnorm
    mov rdi,[rsp+8]
    lea rsi,[k_rmsnorm]
    mov edx,1
    mov ecx,256
    mov r8d,40
    mov r9d,0x400
    call m3_alloc_qmd_slot
    mov rax,[m3_va_xb]
    mov [rdx+0x160],rax
    mov rax,[m3_va_x]
    mov [rdx+0x168],rax
    mov rax,[m3_vram_fnorm]
    mov [rdx+0x170],rax
    mov eax,[m3_dim]
    mov [rdx+0x178],eax
    mov eax,[m3_rms_eps]
    mov [rdx+0x17c],eax
    mov eax,[m3_inv_dim]
    mov [rdx+0x180],eax
    inc qword [rsp+8]

    ; LM Head (tied to vram_emb): k_matvec_q8_0
    mov rdi,[rsp+8]
    lea rsi,[k_matvec_q8_0]
    mov rdx,[m3_vocab_size]
    add rdx,3
    shr rdx,2
    mov ecx,128
    mov r8d,40
    mov r9d,0x400
    call m3_alloc_qmd_slot
    mov rax,[m3_va_logits]
    mov [rdx+0x160],rax
    mov rax,[m3_vram_emb]
    mov [rdx+0x168],rax
    mov rax,[m3_va_xb]
    mov [rdx+0x170],rax
    mov eax,[m3_vocab_size]
    mov [rdx+0x178],eax
    mov eax,[m3_dim]
    mov [rdx+0x17c],eax
    mov eax,[m3_dim_stride]
    mov [rdx+0x180],eax
    mov dword [rdx+0x184],0
    inc qword [rsp+8]

    ; Argmax Stage 1: k_argmax_p1 (64 x 256)
    mov rdi,[rsp+8]
    lea rsi,[k_argmax_p1]
    mov edx,64
    mov ecx,256
    mov r8d,32
    mov r9d,0x400
    call m3_alloc_qmd_slot
    mov rax,[m3_va_logits]
    mov [rdx+0x160],rax
    mov rax,[m3_va_argmax_scr]
    mov [rdx+0x168],rax
    mov eax,[m3_vocab_size]
    mov [rdx+0x170],eax
    inc qword [rsp+8]

    ; Argmax Stage 2: k_argmax_p2 (1 warp -> state[+8] with SYSMEMBAR!)
    mov rdi,[rsp+8]
    lea rsi,[k_argmax_p2]
    mov edx,1
    mov ecx,32
    mov r8d,24
    mov r9d,0x400
    call m3_alloc_qmd_slot
    mov dword [rax+11*4],M3_QMD_DW11_SYSMEMBAR
    mov rax,[m3_va_argmax_scr]
    mov [rdx+0x160],rax
    mov rax,M3_VA_CTRL+M3_OFF_STATE
    mov [rdx+0x168],rax
    inc qword [rsp+8]

    mov eax,[rsp+8]
    mov [m3_num_qmds_dec],eax           ; 145 QMDs

    ; Bake packed DEPENDENT_QMD0 chains + 6-dword pushbuffers!
    mov edi,M3_OFF_CHAIN_PREF
    mov edx,[m3_num_qmds_pref]
    call m3_bake_chain

    mov edi,M3_OFF_CHAIN_DEC
    mov edx,[m3_num_qmds_dec]
    call m3_bake_chain

    ; Prefill invalidates ALL caches (ensures newly uploaded SASS code is fresh);
    ; Decode invalidates GLOBAL_DATA only for peak tok/s!
    lea rdi,[m3_ctrl_buf+M3_OFF_PB_PREFILL]
    mov rsi,M3_VA_CTRL+M3_OFF_CHAIN_PREF
    mov edx,M2_NVC7C0_INV_ALL_CACHES
    call m3_build_pb

    lea rdi,[m3_ctrl_buf+M3_OFF_PB_DECODE]
    mov rsi,M3_VA_CTRL+M3_OFF_CHAIN_DEC
    mov edx,M3_NVC7C0_INV_GLOBAL
    call m3_build_pb

    sfence
    mov dword [m3_cur_pos],0
    mov byte [m3_think_mode],0
    say k_m3_ready
    mov eax,1
    jmp .out

.no_model:
    say k_m3_nomodel
.err:
    xor eax,eax
.out:
    add rsp,64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; m3_generate_turn(rdi=user_text_zstr, esi=max_gen_tokens)
; Encodes Qwen3 chat turn, runs GPU prefill + streaming decode on RTX 3090,
; prints live tokens & ACPI-PM-timed tok/s!
; ============================================================================
m3_generate_turn:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24
    ; [rsp+0]  = max_gen
    ; [rsp+8]  = gen_ticks (u64)
    ; [rsp+16] = last_pm_tick (u32)

    mov [rsp+0],rsi
    mov r12,rdi                         ; user_text

    ; Auto-reset context if approaching max_seq - 300
    mov eax,[m3_cur_pos]
    add eax,320
    cmp rax,[m3_max_seq]
    jb .pos_ok
    mov dword [m3_cur_pos],0
.pos_ok:
    ; Compute user_text length
    xor r13d,r13d
.slen:
    cmp byte [r12+r13],0
    je .slen_done
    inc r13
    jmp .slen
.slen_done:
    ; Build Qwen3 prompt tokens in m3_prompt_toks
    lea r14,[m3_prompt_toks]
    xor ebx,ebx
    cmp dword [m3_cur_pos],0
    je .first_turn
    mov dword [r14+rbx*4],M3_TOK_NL
    inc ebx
.first_turn:
    mov dword [r14+rbx*4],M3_TOK_IM_START
    inc ebx
    mov dword [r14+rbx*4],M3_TOK_USER
    inc ebx
    mov dword [r14+rbx*4],M3_TOK_NL
    inc ebx

    mov rdi,r12
    mov rsi,r13
    lea rdx,[r14+rbx*4]
    mov ecx,1024
    call m3_tok_encode_bpe
    add rbx,rax

    mov dword [r14+rbx*4],M3_TOK_IM_END
    inc ebx
    mov dword [r14+rbx*4],M3_TOK_NL
    inc ebx
    mov dword [r14+rbx*4],M3_TOK_IM_START
    inc ebx
    mov dword [r14+rbx*4],M3_TOK_ASSISTANT
    inc ebx
    mov dword [r14+rbx*4],M3_TOK_NL
    inc ebx

    cmp byte [m3_think_mode],0
    jne .prompt_ready
    mov dword [r14+rbx*4],M3_TOK_THINK_START
    inc ebx
    mov dword [r14+rbx*4],M3_TOK_NL2
    inc ebx
    mov dword [r14+rbx*4],M3_TOK_THINK_END
    inc ebx
    mov dword [r14+rbx*4],M3_TOK_NL2
    inc ebx
.prompt_ready:
    ; rbx = n_prompt_tokens (>= 1)
    mov r15d,[m3_cur_pos]               ; pos
    xor r12d,r12d                       ; idx = 0

    ; Prefill all prompt tokens; compute logits on the last prompt token!
.pref_lp:
    lea rax,[rbx-1]
    cmp r12,rax
    je .pref_last
    mov edi,[r14+r12*4]
    mov esi,r15d
    xor edx,edx                         ; compute_logits = 0 (fast 141-QMD chain!)
    call m3_forward
    cmp eax,-1
    je .gpu_err
    inc r15d
    inc r12
    jmp .pref_lp

.pref_last:
    ; Print Qwen3> header in bright cyan before first token arrives
    mov eax,0x0038bdf8
    mov [foreground],eax
    say k_ui_qwen
    mov eax,0x00e6edf3
    mov [foreground],eax

    ; Start ACPI PM timer right before first decode logits step!
    mov qword [rsp+8],0
    mov dx,[timer_port]
    test dx,dx
    jz .no_tmr0
    in eax,dx
    mov [rsp+16],eax
.no_tmr0:
    mov edi,[r14+r12*4]
    mov esi,r15d
    mov edx,1                           ; compute_logits = 1 -> returns first generated token!
    call m3_forward
    cmp eax,-1
    je .gpu_err
    inc r15d
    mov r13d,eax                        ; next_tok
    xor r12d,r12d                       ; gen_count = 0

.gen_lp:
    ; Check EOS
    cmp r13d,[m3_eos1]
    je .gen_eos
    cmp r13d,[m3_eos2]
    je .gen_eos
    cmp r13d,M3_TOK_IM_END
    je .gen_eos
    cmp r13d,M3_TOK_ENDOFTEXT
    je .gen_eos

    ; Stream token live to GOP + COM1!
    mov edi,r13d
    call m3_emit_token
    inc r12d

    ; Accumulate ACPI PM timer ticks safely (never wraps 24-bit counter!)
    mov dx,[timer_port]
    test dx,dx
    jz .no_tmr1
    in eax,dx
    mov ecx,eax
    sub ecx,[rsp+16]
    and ecx,0xffffff
    add [rsp+8],rcx
    mov [rsp+16],eax
.no_tmr1:
    cmp r12,[rsp+0]
    jae .gen_done
    mov eax,r15d
    add eax,2
    cmp rax,[m3_max_seq]
    jae .gen_done

    ; Next autoregressive decode token (145-QMD hardware chain!)
    mov edi,r13d
    mov esi,r15d
    mov edx,1
    call m3_forward
    cmp eax,-1
    je .gpu_err
    inc r15d
    mov r13d,eax
    jmp .gen_lp

.gen_eos:
    ; Feed closing <|im_end|> into KV cache so multi-turn stays aligned
    mov eax,r15d
    add eax,2
    cmp rax,[m3_max_seq]
    jae .gen_done
    mov edi,M3_TOK_IM_END
    mov esi,r15d
    xor edx,edx
    call m3_forward
    inc r15d

.gen_done:
    mov [m3_cur_pos],r15d
    call nl
    ; Print metrics line in warm amber: [XX tok | XXX.X tok/s | ctx=YYY/2048]
    mov eax,0x00f59e0b
    mov [foreground],eax
    say k_ui_stat0
    mov rax,r12
    call print_dec
    say k_ui_stat1
    mov rcx,[rsp+8]
    test rcx,rcx
    jz .no_tps
    ; tenths = (gen_count * 35795450) / ticks
    mov rax,r12
    mov rdx,35795450
    mul rdx
    div rcx                             ; rax = tenths of tok/s
    xor edx,edx
    mov rcx,10
    div rcx                             ; rax = int, rdx = frac
    push rdx
    call print_dec
    mov al,'.'
    call emit
    pop rax
    call print_dec
    say k_ui_stat2
.no_tps:
    mov eax,[m3_cur_pos]
    call print_dec
    say k_ui_stat3
    mov eax,0x00e6edf3
    mov [foreground],eax
    call nl
    jmp .out

.gpu_err:
    mov eax,0x00f85149
    mov [foreground],eax
    say k_m3_gpu_err
    mov eax,0x00e6edf3
    mov [foreground],eax
.out:
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; ga102_run_m3() -> initializes Qwen3-0.6B Q8_0 on RTX 3090, switches to crisp
;                   1280x800 Chat UI, runs 1-prompt boot smoke test, and enters
;                   interactive PS/2 + COM1 chat loop!
; ============================================================================
ga102_run_m3:
    push rbx
    push r12
    call m3_init
    test eax,eax
    jz .ret

    ; Switch GOP to crisp 2x scaled dark-slate Bare-Metal LLM Chat UI!
    call ui_enter_chat

    ; Print boot banner inside chat area
    mov eax,0x003fb950
    mov [foreground],eax
    say k_ui_banner1
    mov eax,0x008b949e
    mov [foreground],eax
    say k_ui_banner2
    mov eax,0x00e6edf3
    mov [foreground],eax
    call nl

    ; Automatic 1-prompt boot smoke test on real MSI RTX 3090!
    mov eax,0x003fb950
    mov [foreground],eax
    say k_ui_you
    mov eax,0x00e6edf3
    mov [foreground],eax
    say k_m3_smoke_prompt
    call nl
    lea rdi,[k_m3_smoke_prompt]
    mov esi,96
    call m3_generate_turn

    ; Interactive Chat Loop (accepts BOTH PS/2 keyboard in noVNC AND COM1 serial!)
.chat_lp:
    mov eax,0x003fb950
    mov [foreground],eax
    say k_ui_you
    mov eax,0x00e6edf3
    mov [foreground],eax

    lea rdi,[m3_input_buf]
    mov esi,510
    call read_line_dual
    test rax,rax
    jz .chat_lp

    ; Check slash commands (/clear, /think, /help, /shell, /reboot, /shutdown)
    cmp byte [m3_input_buf],'/'
    jne .run_prompt

    lea rsi,[k_cmd_clear]
    lea rdi,[m3_input_buf]
    call str_eq
    test eax,eax
    jz .chk_think
    mov dword [m3_cur_pos],0
    call ui_enter_chat
    jmp .chat_lp
.chk_think:
    lea rsi,[k_cmd_think]
    lea rdi,[m3_input_buf]
    call str_eq
    test eax,eax
    jz .chk_help
    xor byte [m3_think_mode],1
    mov eax,0x008b949e
    mov [foreground],eax
    cmp byte [m3_think_mode],0
    je .th_off
    say k_ui_think_on
    jmp .chat_lp
.th_off:
    say k_ui_think_off
    jmp .chat_lp
.chk_help:
    lea rsi,[k_cmd_help]
    lea rdi,[m3_input_buf]
    call str_eq
    test eax,eax
    jz .chk_shell
    mov eax,0x008b949e
    mov [foreground],eax
    say k_ui_help
    jmp .chat_lp
.chk_shell:
    lea rsi,[k_cmd_shell]
    lea rdi,[m3_input_buf]
    call str_eq
    test eax,eax
    jz .chk_reboot
    mov byte [font_scale],1
    mov dword [scroll_top],0
    mov dword [background],0x000a0f18
    mov dword [foreground],0x00ffffff
    jmp .ret
.chk_reboot:
    lea rsi,[k_cmd_reboot]
    lea rdi,[m3_input_buf]
    call str_eq
    test eax,eax
    jz .chk_shut
    jmp reboot
.chk_shut:
    lea rsi,[k_cmd_shutdown]
    lea rdi,[m3_input_buf]
    call str_eq
    test eax,eax
    jz .run_prompt
    call poweroff
    jmp .chat_lp

.run_prompt:
    lea rdi,[m3_input_buf]
    mov esi,M3_MAX_GEN
    call m3_generate_turn
    jmp .chat_lp

.ret:
    pop r12
    pop rbx
    ret

; Helper: str_eq(rdi=a, rsi=b) -> eax=1 if equal, 0 otherwise
str_eq:
.lp:
    mov al,[rdi]
    cmp al,[rsi]
    jne .ne
    test al,al
    jz .eq
    inc rdi
    inc rsi
    jmp .lp
.eq:
    mov eax,1
    ret
.ne:
    xor eax,eax
    ret
