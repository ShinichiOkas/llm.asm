section .rodata
bad_gpu: db 'GPU selection, initialization or VRAM allocation failed',10,0
bad_seq_head: db 'VRAM allocation failed: the attention cache for --max-seq ',0
bad_seq_mid: db ' does not fit in free GPU memory. Try --max-seq ',0
bad_seq_tail: db ' or lower.',10,0
section .bss
ctrl: resq 1
qmd_pool: resq 1
dec_pool: resq 1
sequence: resq 1
pending: resq 1
dec_long: resb 1
dec_ready: resb 1
dec_linked: resb 1
dec_inv_all: resb 1
alignb 8
dec_fwd_cnt: resq 1
dec_tot_cnt: resq 1
alignb 64
qmd_host: resb 4096*1024
program: resq 1
stage: resq 1
weights: resq 1
args: resq 32
grid_y: resd 1
grid_z: resd 1
k_block_x: resd 1
k_regs: resd 1
k_shmem: resd 1
k_smem_cfg: resd 1
k_prefetch: resd 1
%ifdef SASS_SM120
; Blackwell (0xCEC0) runs QMD v05_00 (384 B). The pools keep the v03 QMDs and
; their cbuf0 at a 1024 B stride, and each pool has a v05 shadow pool at the
; same stride: shadow slot = pool slot + delta. Every upload or patch of a v03
; slot rewrites its shadow (gpu_qmd_to_v5), and submits launch the shadow root.
; Each shadow QMD's cbuf0 still points at its v03 slot.
%define QMD5_MAX_POOLS 3
qmd5_pools: resq 3*QMD5_MAX_POOLS      ; base, end, shadow - base
qmd5_npools: resq 1
alignb 64
dec_last_fwd_v3: resb 256              ; host mirror of dec_pool[dec_fwd_cnt-1] (avoids BAR readback)
dec_last_tot_v3: resb 256              ; host mirror of dec_pool[dec_tot_cnt-1] (avoids BAR readback)
%endif
section .text
; gpu_init already ranks NVRM CARD_INFO entries by PCI domain/bus/device/function.
device_init:
    call gpu_init
    test rax,rax
    js fail_gpu
    mov edi,1048576
    mov esi,1|2|8
    call alloc_checked
    mov [ctrl],rax
    mov edi,4<<20
    mov esi,2|8|16                   ; BAR-mapped VRAM for dynamic/prefill QMDs
    call alloc_checked
    mov [qmd_pool],rax
%ifdef SASS_SM120
    mov rdi,rax
    mov esi,4<<20
    call qmd5_shadow_alloc
%endif
    mov edi,2<<20
    mov esi,2|8|16                   ; BAR-mapped VRAM for persistent decode QMD graph
    call alloc_checked
    mov [dec_pool],rax
%ifdef SASS_SM120
    mov rdi,rax
    mov esi,2<<20
    call qmd5_shadow_alloc
%endif
    mov edi,sass_end
    sub edi,sass_begin
    add edi,4096
    mov esi,2|16
    call alloc_checked
    mov [program],rax
    mov rdi,rax
    mov esi,sass_begin
    mov ecx,sass_end
    sub ecx,esi
    rep movsb
    sfence
    mov edi,16<<20
    mov esi,2|16                     ; 16 MiB BAR window, then VRAM-to-VRAM DMA
    call alloc_checked
    mov [stage],rax
    mov rdi,[data_bytes]
    xor esi,esi
    call alloc_checked
    mov [weights],rax
    mov r12,rax
    mov r13,[data_base]
    mov r14,[data_bytes]
.upload:
    mov r15d,16<<20
    cmp r14,r15
    cmovb r15,r14
    mov rdi,[stage]
    mov rsi,r13
    mov rdx,r15
    call stream_to_gpu
    mov rdi,r12
    mov rsi,[stage]
    mov rdx,r15
    call gpu_dma_copy
    add r12,r15
    add r13,r15
    sub r14,r15
    jnz .upload
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],64
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov byte [dec_ready],0
    mov byte [dec_linked],0
    ret
; Copy to a CPU-visible GPU mapping. Non-temporal stores coalesce the
; write-combined PCIe transactions for both weights and QMDs.
stream_to_gpu:
    mov rcx,rdx
    shr rcx,6
    jz .tail
.stream:
    movdqu xmm0,[rsi]
    movdqu xmm1,[rsi+16]
    movdqu xmm2,[rsi+32]
    movdqu xmm3,[rsi+48]
    movntdq [rdi],xmm0
    movntdq [rdi+16],xmm1
    movntdq [rdi+32],xmm2
    movntdq [rdi+48],xmm3
    add rsi,64
    add rdi,64
    dec rcx
    jnz .stream
.tail:
    mov rcx,rdx
    and ecx,63
    rep movsb
    sfence
    ret
alloc_checked:
    call gpu_alloc
    test rax,rax
    jz fail_gpu
    ret
fail_gpu:
    lea rdi,[bad_gpu]
    jmp fatal

%ifdef SASS_SM120
; qmd5_shadow_alloc(rdi = pool base, esi = pool bytes): allocate the pool's v05
; shadow (same size and mapping) and register base, end and delta.
qmd5_shadow_alloc:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13d,esi
    mov rbx,[qmd5_npools]
    cmp rbx,QMD5_MAX_POOLS
    jae fail_gpu
    mov edi,r13d
    mov esi,2|8|16
    call alloc_checked
    lea rcx,[rbx+rbx*2]
    lea rdx,[qmd5_pools]
    lea rcx,[rdx+rcx*8]
    mov [rcx],r12
    lea rdx,[r12+r13]
    mov [rcx+8],rdx
    sub rax,r12
    mov [rcx+16],rax
    inc qword [qmd5_npools]
    pop r13
    pop r12
    pop rbx
    ret

; qmd5_delta(rdi = VA in a registered pool) -> rax = shadow - pool.
; Preserves every register but rax.
qmd5_delta:
    push rcx
    push rdx
    lea rdx,[qmd5_pools]
    mov rcx,[qmd5_npools]
.find:
    test rcx,rcx
    jz fail_gpu
    cmp rdi,[rdx]
    jb .next
    cmp rdi,[rdx+8]
    jae .next
    mov rax,[rdx+16]
    pop rdx
    pop rcx
    ret
.next:
    add rdx,24
    dec rcx
    jmp .find

; qmd5_sync(rdi = v03 source, rsi = pool slot VA it belongs at, edx = QMD count):
; write the v05 shadow of each 1024 B slot. The source is qmd_host or the pool.
; Preserves rbx, rbp, r12-r15.
qmd5_sync:
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14d,edx
    mov rdi,r13
    call qmd5_delta
    mov r15,rax
    test r14d,r14d
    jz .done
.lp:
    mov rdi,r12
    lea rsi,[r13+r15]
    mov rdx,r15
    call gpu_qmd_to_v5
    add r12,1024
    add r13,1024
    dec r14d
    jnz .lp
.done:
    sfence
    pop r15
    pop r14
    pop r13
    pop r12
    ret
%endif

; Legacy 32-thread launch wrapper (used by fallback kernels).
launch:
    mov dword [k_block_x],32
    mov dword [k_regs],64
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
; Configurable launch: EDI = linked SASS symbol, ESI = grid_x.
; Caller fills args, grid_y, grid_z, k_block_x, k_regs, k_shmem, k_smem_cfg, k_prefetch.
; Targets [qmd_pool] unless building persistent decode graph ([build_target_pool]).
launch_ex:
%ifdef PROFILE_QMD
    mov rax,[pending]
    cmp eax,4096
    jae bad_shape
    mov edx,edi
    or edx,[profile_group]
    mov [profile_ids+rax*4],edx
%endif
    push rbx
    push rsi
    sub edi,sass_begin
    mov rsi,[program]
    add rsi,rdi
    mov ebx,[pending]
    cmp ebx,4096
    jae bad_shape
    shl ebx,10
    add rbx,qmd_host
    mov rdi,rbx
    mov edx,[k_prefetch]
    lea rcx,[rbx+0x100]
    mov r8d,[k_regs]
    mov r9d,[k_shmem]
    call gpu_fill_qmd_base
%ifdef SASS_SM120
%ifndef NO_SM120_L1_NONE
    mov dword [rbx+11*4],0x44000000 ; SM120: L1 write-through, DW5 invalidates L1 on next QMD
%endif
%endif
    ; Override smem_cfg if != 9 (e.g., 17 = 64KB SMEM for HMMA prefill)
    mov eax,[k_smem_cfg]
    cmp eax,9
    je .cfg_ok
    mov ecx,[rbx+17*4]
    and ecx,~(0x3f<<18)
    mov edx,eax
    shl edx,18
    or ecx,edx
    mov [rbx+17*4],ecx
    mov ecx,[rbx+20*4]
    and ecx,~(0x3f<<17)
    shl eax,17
    or ecx,eax
    mov [rbx+20*4],ecx
.cfg_ok:
    mov rax,rbx
    sub rax,qmd_host
    add rax,[target_pool]
    cmp qword [pending],0
    je .root
    mov rdx,rax
    shr rdx,8
    mov [rbx-1024+QMD_DEP0_PTR_OFF],edx
    or dword [rbx-1024+QMD_DEP0_CTRL_OFF],QMD_DEP0_LINK
.root:
    add rax,256
    mov [rbx+32*4],eax
    shr rax,32
    or eax,(0x30<<19)
    mov rdx,[target_pool]
    cmp rdx,[qmd_pool]
    jne .cbuf_noinv
    or eax,(1<<18)
.cbuf_noinv:
    mov [rbx+33*4],eax
    pop rax
    mov [rbx+48],eax
    mov eax,[grid_y]
    mov [rbx+52],eax
    mov eax,[grid_z]
    mov [rbx+56],eax
    mov ax,[k_block_x]
    mov [rbx+74],ax
    lea rdi,[rbx+0x260]
    lea rsi,[args]
    mov ecx,32
    rep movsq
    inc qword [pending]
    pop rbx
    ret

section .bss
target_pool: resq 1
section .text

; Submit pushbuffer pointing to RDI = root QMD VRAM VA and wait for [sequence].
submit_and_wait:
    push rbx
    mov rbx,rdi
%ifdef SASS_SM120
    call qmd5_delta
    add rbx,rax
%endif
    mov rdi,[ctrl]
    add rdi,0x1000
    mov dword [rdi],NVM_HDR(1,NVC7C0_INV_SHADER_CACHES_NO_WFI,1)
    mov dword [rdi+4],NVC7C0_INV_ALL_CACHES_VAL
    mov dword [rdi+8],NVM_HDR(1,NVC7C0_INVALIDATE_SKED_CACHES,1)
    mov dword [rdi+12],0
    mov dword [rdi+16],NVM_HDR(1,NVC7C0_SEND_PCAS_A,1)
    mov rax,rbx
    shr rax,8
    mov [rdi+20],eax
    mov dword [rdi+24],NVM_HDR(1,NVC7C0_SEND_SIGNALING_PCAS2_B,1)
    mov dword [rdi+28],NVC7C0_PCAS_PREFETCH_SCHEDULE
    sfence
    mov esi,8
    call gpu_submit_compute
    mov rdi,[ctrl]
    add rdi,0x2000
    mov rsi,[sequence]
    call gpu_wait_u64
    pop rbx
    ret

; Submit a complete linked dynamic device graph from qmd_host -> qmd_pool.
flush_graph:
    push rbx
    mov rbx,[pending]
    test rbx,rbx
    jz .done
%ifdef PROFILE_QMD
    call profile_prepare
%endif
    dec rbx
    shl rbx,10
    add rbx,qmd_host
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
    inc qword [sequence]
    mov rax,[ctrl]
    add rax,0x2000
    mov [rbx+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rbx+100],eax
    mov rax,[sequence]
    mov [rbx+104],rax
    mov rdx,[pending]
    shl rdx,10
    mov rdi,[qmd_pool]
    mov esi,qmd_host
    call stream_to_gpu
%ifdef SASS_SM120
    mov edi,qmd_host
    mov rsi,[qmd_pool]
    mov edx,[pending]
    call qmd5_sync
%endif
    mov qword [pending],0
    mov rdi,[qmd_pool]
    call submit_and_wait
%ifdef PROFILE_QMD
    call profile_dump
%endif
.done:
    pop rbx
    ret

; Finalize & upload the pre-baked persistent decode QMD graph once into dec_pool.
; Expects [pending] = dec_tot_cnt and [dec_fwd_cnt] already recorded.
; Linked end-to-end by default (dec_linked = 1); slot (dec_fwd_cnt-1) has REL0_EN=0.
bake_decode_pool:
    push rbx
    mov rax,[pending]
    mov [dec_tot_cnt],rax
    mov rbx,[dec_tot_cnt]
    dec rbx
    shl rbx,10
    add rbx,qmd_host
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
    mov rax,[ctrl]
    add rax,0x2000
    mov [rbx+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rbx+100],eax
    mov qword [rbx+104],0
    ; Upload entire decode graph to BAR-mapped VRAM ONCE!
    mov rdx,[dec_tot_cnt]
    shl rdx,10
    mov rdi,[dec_pool]
    mov esi,qmd_host
    call stream_to_gpu
%ifdef SASS_SM120
    ; Mirror the two patchable v03 QMDs in cached host RAM so run_decode_pool never reads BAR VRAM.
    mov rsi,[dec_fwd_cnt]
    dec rsi
    shl rsi,10
    add rsi,qmd_host
    mov edi,dec_last_fwd_v3
    mov ecx,32
    rep movsq
    mov rsi,[dec_tot_cnt]
    dec rsi
    shl rsi,10
    add rsi,qmd_host
    mov edi,dec_last_tot_v3
    mov ecx,32
    rep movsq
    mov edi,qmd_host
    mov rsi,[dec_pool]
    mov edx,[dec_tot_cnt]
    call qmd5_sync
%ifndef NO_D8_PDL
    ; [GHI D8 PDL] Enable Blackwell QMD v5 Programmatic Dependent Launch on every
    ; dec_pool_v5 edge (i -> i+1) whose child is in the 10-kernel S_ACQBULK whitelist.
    call bake_dec_pdl
%endif
%endif
    mov qword [pending],0
    mov byte [dec_ready],1
    mov byte [dec_linked],1
    mov byte [dec_inv_all],1
    pop rbx
    ret

; Execute pre-baked persistent decode graph in ONE BAR0 doorbell ring!
; EDI = run_head (1 = full forward+head+argmax, 0 = forward only).
run_decode_pool:
    push rbx
    push r12
    mov r12d,edi
    cmp qword [position],DECODE_LONG_POSITION
    setae al
    cmp al,[dec_long]
    je .geometry_ready
    call build_decode_graph
.geometry_ready:
    inc qword [sequence]
    mov rbx,[dec_fwd_cnt]
    dec rbx
    shl rbx,10
    add rbx,[dec_pool]
    test r12d,r12d
    jz .fwd_only
    ; Full forward + head + argmax
    cmp byte [dec_linked],1
    je .patch_tot_seq
    ; Relink dec_fwd_cnt-1 -> dec_fwd_cnt and disable its release0 (DW25=0!)
%ifdef SASS_SM120
    mov dword [dec_last_fwd_v3+100],0
    mov dword [dec_last_fwd_v3+44],QMD_DW11_FLAGS
    or dword [dec_last_fwd_v3+QMD_DEP0_CTRL_OFF],QMD_DEP0_LINK
    mov byte [dec_linked],1
    mov edi,dec_last_fwd_v3
    mov rsi,rbx
    mov edx,1
    call qmd5_sync
%else
    mov dword [rbx+100],0
    mov dword [rbx+44],QMD_DW11_FLAGS
    mov eax,[rbx+QMD_DEP0_CTRL_OFF]
    or eax,QMD_DEP0_LINK
    mov [rbx+QMD_DEP0_CTRL_OFF],eax
    mov byte [dec_linked],1
%endif
.patch_tot_seq:
    mov rbx,[dec_tot_cnt]
    dec rbx
    shl rbx,10
    add rbx,[dec_pool]
    mov rax,[sequence]
%ifdef SASS_SM120
    mov [dec_last_tot_v3+104],rax
    mov edi,dec_last_tot_v3
    mov rsi,rbx
    mov edx,1
    call qmd5_sync
%else
    mov [rbx+104],rax
    sfence
%endif
    mov rdi,[dec_pool]
    call submit_decode_and_wait
    pop r12
    pop rbx
    ret
.fwd_only:
    ; Forward only: unlink dec_fwd_cnt-1 and enable its release0 (DW24..27!)
    cmp byte [dec_linked],0
    je .patch_fwd_seq
%ifdef SASS_SM120
    and dword [dec_last_fwd_v3+QMD_DEP0_CTRL_OFF],~QMD_DEP0_LINK
    mov dword [dec_last_fwd_v3+44],QMD_DW11_SYSMEMBAR
    mov rax,[ctrl]
    add rax,0x2000
    mov [dec_last_fwd_v3+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [dec_last_fwd_v3+100],eax
    mov byte [dec_linked],0
%else
    mov eax,[rbx+QMD_DEP0_CTRL_OFF]
    and eax,~QMD_DEP0_LINK
    mov [rbx+QMD_DEP0_CTRL_OFF],eax
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
    mov rax,[ctrl]
    add rax,0x2000
    mov [rbx+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rbx+100],eax
    mov byte [dec_linked],0
%endif
.patch_fwd_seq:
    mov rax,[sequence]
%ifdef SASS_SM120
    mov [dec_last_fwd_v3+104],rax
    mov edi,dec_last_fwd_v3
    mov rsi,rbx
    mov edx,1
    call qmd5_sync
%else
    mov [rbx+104],rax
    sfence
%endif
    mov rdi,[dec_pool]
    call submit_decode_and_wait
    pop r12
    pop rbx
    ret

; Bake pending QMDs in qmd_host into static BAR-mapped pool RDI. Returns RAX = QMD count.
bake_static_pool:
    push rbx
    push r12
    mov r12,rdi
    mov rax,[pending]
    mov rbx,rax
    dec rbx
    shl rbx,10
    add rbx,qmd_host
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
    mov rcx,[ctrl]
    add rcx,0x2000
    mov [rbx+96],ecx
    shr rcx,32
    or ecx,QMD_REL0_FLAGS_64B
    mov [rbx+100],ecx
    mov qword [rbx+104],0
    mov rdx,rax
    shl rdx,10
    mov rdi,r12
    mov esi,qmd_host
    push rax
    call stream_to_gpu
%ifdef SASS_SM120
    mov edi,qmd_host
    mov rsi,r12
    mov edx,[rsp]
    call qmd5_sync
%endif
    pop rax
    mov qword [pending],0
    mov byte [dec_inv_all],1
    pop r12
    pop rbx
    ret

; Execute static BAR-mapped pool RDI with QMD count RSI in ONE BAR0 doorbell ring!
run_static_pool:
    push rbx
    inc qword [sequence]
    lea rbx,[rsi-1]
    shl rbx,10
    add rbx,rdi
    mov rax,[sequence]
    mov [rbx+104],rax
    sfence
%ifdef SASS_SM120
    push rdi
    mov rdi,rbx
    mov rsi,rbx
    mov edx,1
    call qmd5_sync
    pop rdi
%endif
    call submit_decode_and_wait
    pop rbx
    ret

; Fast pushbuffer submit for persistent decode pool (INV_GLOBAL_DATA + INV_SKED)
submit_decode_and_wait:
    push rbx
    mov rbx,rdi
%ifdef SASS_SM120
    call qmd5_delta
    add rbx,rax
%endif
    mov rdi,[ctrl]
    add rdi,0x1000
    mov dword [rdi],NVM_HDR(1,NVC7C0_INV_SHADER_CACHES_NO_WFI,1)
    mov eax,NVC7C0_INV_GLOBAL_DATA_VAL
    cmp byte [dec_inv_all],0
    je .inv_ok
    mov byte [dec_inv_all],0
    mov eax,NVC7C0_INV_ALL_CACHES_VAL
.inv_ok:
    mov [rdi+4],eax
    mov dword [rdi+8],NVM_HDR(1,NVC7C0_INVALIDATE_SKED_CACHES,1)
    mov dword [rdi+12],0
    mov dword [rdi+16],NVM_HDR(1,NVC7C0_SEND_PCAS_A,1)
    mov rax,rbx
    shr rax,8
    mov [rdi+20],eax
    mov dword [rdi+24],NVM_HDR(1,NVC7C0_SEND_SIGNALING_PCAS2_B,1)
    mov dword [rdi+28],NVC7C0_PCAS_PREFETCH_SCHEDULE
    sfence
    mov esi,8
    call gpu_submit_compute
    mov rdi,[ctrl]
    add rdi,0x2000
    mov rsi,[sequence]
    call gpu_wait_u64
    pop rbx
    ret

%ifdef PROFILE_QMD
section .bss
profile_group: resd 1
profile_ids: resd 4096
profile_count: resq 1
section .text
; REL0 format 4 writes a 32-bit payload and the 64-bit GPU end timestamp.
; Append a marker to carry the normal completion semaphore.
profile_prepare:
%ifdef PROFILE_SINGLE
    cmp dword [profile_ids],k_profile_marker
    jne .skip
%else
    cmp qword [batch],1
    jbe .skip
%endif
    mov [profile_count],rbx
    mov edi,k_profile_marker
    mov esi,1
    call launch
    mov rdx,[ctrl]
    add rdx,0x10000
    mov rdi,qmd_host
    xor ecx,ecx
.stamp:
    mov rax,rdx
    mov [rdi+96],eax
    shr rax,32
    or eax,0x00880000
    mov [rdi+100],eax
    mov eax,[profile_ids+rcx*4]
    mov [rdi+104],eax
    add rdx,16
    add rdi,1024
    inc ecx
    cmp rcx,rbx
    jb .stamp
    inc rbx
.skip:
    ret
profile_dump:
    mov rdx,[profile_count]
    test rdx,rdx
    jz .done
    shl rdx,4
    mov edi,2
    mov rsi,[ctrl]
    add rsi,0x10000
    call sys_write_all
    mov qword [profile_count],0
.done:
    ret
%endif

%include "host_pdl.inc"
