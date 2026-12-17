; ============================================================================
; m5_device.asm - VRAM-resident SM120 device layer for bare-metal M5 (qwen35-moe)
;
; Drop-in replacement for kernels/sm86/qwen35-moe/host_device.asm on the GB20x
; bare-metal engine HAL (gb20x_eh.inc), keeping qwen35-moe/*.asm unmodified:
;   - program (SASS), qmd_pool + qmd_pool_v5, dec_pool + dec_pool_v5, rope_va,
;     vram_state_va, vram_token_ids_va, weights, activations, KV/DeltaNet all
;     live in L2-cached GDDR7 VRAM (gpu_alloc(..., 0), VA >= 0x20_0000_0000).
;   - ctrl (1 MiB) and stage (16 MiB) live in coherent EH_POOL sysmem.
;   - ZERO BAR1 CPU writes, ZERO uncached PCIe reads from GPU pools:
;       * host_graph.asm writes state/token_ids to ctrl+0x3000/0x3100 and
;         calls stream_to_gpu for rope_va (staged into ctrl+0x10000).
;       * launch_ex rewrites args equal to state_va / state_va-8 / token_ids_va
;         to vram_state_va / vram_state_va-8 / vram_token_ids_va, while keeping
;         state_va+12 (ctrl+0x300c) in coherent sysmem for zero-copy argmax
;         readback (flushed by QMD_DW11_SYSMEMBAR before RELEASE0).
;       * run_decode_pool patches cached host copies dec_last_fwd_v3 /
;         dec_last_tot_v3, converts to v05 into ctrl+0x4000/+0x4400, and
;         bundles (state 16 B, rope, v05 384 B) into ONE batched copy-engine
;         submit (0xCAB5) + ONE semaphore wait before the compute doorbell.
; ============================================================================

%define M5_VRAM_BASE       0x2000000000
%define M5_CTRL_PB_COMP    0x1000       ; compute pushbuffer (2 KiB)
%define M5_CTRL_PB_COPY    0x1800       ; batched copy pushbuffer (2 KiB)
%define M5_CTRL_SEM_COMP   0x2000       ; compute completion semaphore
%define M5_CTRL_SEM_COPY   0x2010       ; batched copy completion semaphore
%define M5_CTRL_STATE      0x3000       ; host shadow of state (+0x300c = argmax out)
%define M5_CTRL_TIDS       0x3100       ; host shadow of token_ids (CHUNK * 4 = 2048 B)
%define M5_CTRL_V5_TOT     0x4000       ; staged 384 B v05 QMD for dec_last_tot / static
%define M5_CTRL_V5_FWD     0x4400       ; staged 384 B v05 QMD for dec_last_fwd
%define M5_CTRL_ROPE       0x10000      ; staged RoPE table (up to CHUNK * 1024 = 512 KiB)
%define M5_COPY_PB_MAX_DW  480          ; fits in 2 KiB copy PB with semaphore trailer
%ifndef QMD5_SIZE
%define QMD5_SIZE          384
%endif

section .rodata
bad_gpu: db 'GPU selection, initialization or VRAM allocation failed',10,0

section .bss
ctrl: resq 1
qmd_pool: resq 1
dec_pool: resq 1
sequence: resq 1
copy_seq: resq 1
copy_pb_dw: resd 1
alignb 8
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
dec_last_fwd_v3: resb 256
dec_last_tot_v3: resb 256
program: resq 1
stage: resq 1
weights: resq 1
vram_state_page: resq 1
vram_state_va: resq 1
vram_token_ids_va: resq 1
rope_dirty_len: resq 1
args: resq 32
grid_y: resd 1
grid_z: resd 1
k_block_x: resd 1
k_regs: resd 1
k_shmem: resd 1
k_smem_cfg: resd 1
k_prefetch: resd 1
%define QMD5_MAX_POOLS 4
alignb 8
qmd5_pools: resq 3*QMD5_MAX_POOLS       ; base, end, shadow - base
qmd5_npools: resq 1
target_pool: resq 1

section .text

; ---------------------------------------------------------------------------
; device_init: allocate ctrl + stage in coherent sysmem, everything hot in
; L2-cached GDDR7 VRAM (program, qmd_pool/v5, dec_pool/v5, vram_state_page,
; weights), and DMA-upload SASS + weights through stage.
; ---------------------------------------------------------------------------
device_init:
    push rbx
    push r12
    push r13
    push r14
    push r15

    call gpu_init
    test rax,rax
    js fail_gpu

    ; Coherent sysmem: ctrl (1 MiB) and stage (16 MiB) from EH_POOL.
    mov edi,1048576
    mov esi,1|2|8
    call gpu_alloc
    test rax,rax
    jz fail_gpu
    mov [ctrl],rax
    mov qword [rax+M5_CTRL_SEM_COMP],0
    mov qword [rax+M5_CTRL_SEM_COPY],0
    lea rcx,[rax+M5_CTRL_STATE]
    mov [state_va],rcx                  ; pre-init before graph_alloc's prepare_imma_weights
    lea rcx,[rax+M5_CTRL_TIDS]
    mov [token_ids_va],rcx
    mov qword [sequence],0
    mov qword [copy_seq],0
    mov dword [copy_pb_dw],0
    mov qword [rope_dirty_len],0
    mov qword [qmd5_npools],0

    mov edi,16<<20
    mov esi,1|2|8
    call gpu_alloc
    test rax,rax
    jz fail_gpu
    mov [stage],rax

    ; Pure L2-cached GDDR7 VRAM: state/token_ids page, QMD pools + v05 shadows.
    mov edi,4096
    xor esi,esi
    call alloc_checked
    mov [vram_state_page],rax
    lea rcx,[rax+0x100]                 ; +0x100 so state_va - 8 stays inside the page
    mov [vram_state_va],rcx
    lea rcx,[rax+0x200]                 ; +0x200..+0xa00 holds up to CHUNK=512 u32 IDs
    mov [vram_token_ids_va],rcx

    mov edi,4<<20
    xor esi,esi
    call alloc_checked
    mov [qmd_pool],rax
    mov rdi,rax
    mov esi,4<<20
    call qmd5_shadow_alloc

    mov edi,2<<20
    xor esi,esi
    call alloc_checked
    mov [dec_pool],rax
    mov rdi,rax
    mov esi,2<<20
    call qmd5_shadow_alloc

    ; SASS program in pure VRAM, uploaded via stage + Copy Engine 0xCAB5.
    lea r13,[rel sass_begin]
    lea r14,[rel sass_end]
    sub r14,r13                         ; r14 = sass byte length
    lea rdi,[r14+4096]
    xor esi,esi
    call alloc_checked
    mov [program],rax
    mov r12,rax
.up_prog:
    test r14,r14
    jz .up_prog_done
    mov r15d,16<<20
    cmp r14,r15
    cmovb r15,r14
    mov rdi,[stage]
    mov rsi,r13
    mov rcx,r15
    rep movsb
    sfence
    mov rdi,r12
    mov rsi,[stage]
    mov rdx,r15
    call gpu_dma_copy
    add r12,r15
    add r13,r15
    sub r14,r15
    jmp .up_prog
.up_prog_done:

    ; Model weights in pure VRAM, uploaded in 16 MiB chunks via stage + DMA.
    mov rdi,[data_bytes]
    xor esi,esi
    call alloc_checked
    mov [weights],rax
    mov r12,rax
    mov r13,[data_base]
    mov r14,[data_bytes]
.upload:
    test r14,r14
    jz .upload_done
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
    jmp .upload
.upload_done:

    mov dword [grid_y],1
    mov dword [grid_z],1
    mov dword [k_block_x],32
    mov dword [k_regs],64
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov byte [dec_ready],0
    mov byte [dec_linked],0

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; alloc_checked(rdi = bytes, esi = flags) -> rax = GPU VA.
;   - esi == 0: pure L2-cached GDDR7 VRAM (weights, activations, KV/DeltaNet,
;     sk_part, sk_ctr, etc.).
;   - esi != 0 && bytes >= 64 KiB (e.g. rope_va = 512 KiB, written only via
;     stream_to_gpu): pure VRAM so GPU reads hit GDDR7 L2, never PCIe.
;   - esi != 0 && bytes < 64 KiB (e.g. state_va/token_ids_va if host_graph.asm
;     allocates them with 2|16): coherent EH_POOL sysmem (CPU-dereferenceable;
;     launch_ex rewrites GPU args to vram_state_va / vram_token_ids_va and
;     flush_graph/run_decode_pool DMA the live bytes to VRAM before launch).
; ---------------------------------------------------------------------------
alloc_checked:
    test esi,esi
    jz .vram
    cmp rdi,65536
    jae .vram
    mov esi,1|2|8
    jmp .go
.vram:
    xor esi,esi
.go:
    call gpu_alloc
    test rax,rax
    jz fail_gpu
    ret

fail_gpu:
    lea rdi,[bad_gpu]
    jmp fatal

; ---------------------------------------------------------------------------
; stream_to_gpu(rdi = dst_va, rsi = src_host, rdx = bytes):
;   - dst == [rope_va]: stage into ctrl+M5_CTRL_ROPE and defer DMA to the
;     batched copy right before compute submit (zero extra round-trip).
;   - dst >= M5_VRAM_BASE: upload to VRAM via stage + gpu_dma_copy.
;   - dst <  M5_VRAM_BASE (sysmem stage): fast CPU copy + sfence.
; ---------------------------------------------------------------------------
stream_to_gpu:
    test rdx,rdx
    jz .ret_zero
    cmp qword [rope_va],0
    je .not_rope
    cmp rdi,[rope_va]
    je .stage_rope
.not_rope:
    mov rax,M5_VRAM_BASE
    cmp rdi,rax
    jae .dma_vram
    ; Fast CPU copy to coherent sysmem (e.g., [stage]).
    cmp rdx,4096
    jbe .small_copy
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
.small_copy:
    mov rcx,rdx
    rep movsb
    sfence
.ret_zero:
    ret
.stage_rope:
    mov rax,CHUNK*1024
    cmp rdx,rax
    ja fail_gpu
    mov [rope_dirty_len],rdx
    mov rdi,[ctrl]
    add rdi,M5_CTRL_ROPE
    mov rcx,rdx
    rep movsb
    sfence
    ret
.dma_vram:
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                         ; dst VRAM VA
    mov r13,rsi                         ; src host ptr
    mov r14,rdx                         ; bytes
.v_lp:
    test r14,r14
    jz .v_done
    mov r15d,16<<20
    cmp r14,r15
    cmovb r15,r14
    mov rdi,[stage]
    mov rsi,r13
    mov rcx,r15
    rep movsb
    sfence
    mov rdi,r12
    mov rsi,[stage]
    mov rdx,r15
    call gpu_dma_copy
    add r12,r15
    add r13,r15
    sub r14,r15
    jmp .v_lp
.v_done:
    pop r15
    pop r14
    pop r13
    pop r12
    ret

; ---------------------------------------------------------------------------
; Batched Copy Engine (0xCAB5) helpers: pack multiple LAUNCH_DMA transfers
; into ONE pushbuffer at ctrl+M5_CTRL_PB_COPY, followed by ONE WFI semaphore
; release to ctrl+M5_CTRL_SEM_COPY and ONE gpu_wait_u64.
; ---------------------------------------------------------------------------
m5_copy_begin:
    mov dword [copy_pb_dw],0
    ret

; m5_copy_add(rdi = dst_va, rsi = src_va, rdx = bytes)
; Preserves rbx, rbp, r12-r15.
m5_copy_add:
    test rdx,rdx
    jz .done
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi                         ; dst
    mov r13,rsi                         ; src
    mov r14,rdx                         ; bytes
.chunk:
    test r14,r14
    jz .out
    cmp dword [copy_pb_dw],M5_COPY_PB_MAX_DW
    jb .room
    call m5_copy_flush
    mov dword [copy_pb_dw],0
.room:
    mov rax,0x40000000                  ; 1 GiB max line length
    mov rcx,r14
    cmp rcx,rax
    cmova rcx,rax
    mov rbx,[ctrl]
    add rbx,M5_CTRL_PB_COPY
    mov edx,[copy_pb_dw]
    mov dword [rbx+rdx*4],NVM_HDR(4,NVC7B5_OFFSET_IN_UPPER,4)
    mov rax,r13
    shr rax,32
    mov [rbx+rdx*4+4],eax
    mov [rbx+rdx*4+8],r13d
    mov rax,r12
    shr rax,32
    mov [rbx+rdx*4+12],eax
    mov [rbx+rdx*4+16],r12d
    mov dword [rbx+rdx*4+20],NVM_HDR(4,NVC7B5_LINE_LENGTH_IN,1)
    mov [rbx+rdx*4+24],ecx
    mov dword [rbx+rdx*4+28],NVM_HDR(4,NVC7B5_LAUNCH_DMA,1)
    mov dword [rbx+rdx*4+32],NVC7B5_DMA_COPY_PITCH_NP
    add edx,9
    mov [copy_pb_dw],edx
    add r12,rcx
    add r13,rcx
    sub r14,rcx
    jmp .chunk
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
.done:
    ret

; m5_copy_flush: submit batched copy PB + WFI semaphore + wait.
; Preserves rbx, rbp, r12-r15.
m5_copy_flush:
    mov ecx,[copy_pb_dw]
    test ecx,ecx
    jz .done
    push rbx
    inc qword [copy_seq]
    mov r8,[copy_seq]
    mov rbx,[ctrl]
    lea r9,[rbx+M5_CTRL_SEM_COPY]
    lea rdi,[rbx+M5_CTRL_PB_COPY]
    mov dword [rdi+rcx*4],NVM_HDR(0,NVC56F_SEM_ADDR_LO,5)
    mov [rdi+rcx*4+4],r9d
    mov rax,r9
    shr rax,32
    mov [rdi+rcx*4+8],eax
    mov [rdi+rcx*4+12],r8d
    mov rax,r8
    shr rax,32
    mov [rdi+rcx*4+16],eax
    mov dword [rdi+rcx*4+20],NVC56F_SEM_EXEC_REL64
    add ecx,6
    sfence
    mov esi,ecx
    call gpu_submit_copy
    mov rdi,r9
    mov rsi,r8
    call gpu_wait_u64
    mov dword [copy_pb_dw],0
    pop rbx
.done:
    ret

; ---------------------------------------------------------------------------
; QMD v05 shadow pool table (all v05 shadows allocated in pure VRAM).
; ---------------------------------------------------------------------------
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
    xor esi,esi                         ; pure VRAM!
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

; m5_convert_v5_batch(rdi = v03_src_host, rsi = v05_dst_host, edx = count, rcx = delta):
; Convert `count` 1024-byte QMD slots from cached host RAM into cached stage.
m5_convert_v5_batch:
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14d,edx
    mov r15,rcx
    test r14d,r14d
    jz .done
.lp:
    mov rdi,r12
    mov rsi,r13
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

; ---------------------------------------------------------------------------
; launch / launch_ex: identical contract to host_device.asm, plus VRAM
; translation of state_va / state_va-8 / token_ids_va in cbuf0 args.
; ---------------------------------------------------------------------------
launch:
    mov dword [k_block_x],32
    mov dword [k_regs],64
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
launch_ex:
    push rbx
    push rsi
    mov edi,edi                         ; zero-extend relocated 32-bit kernel symbol addr
    lea rax,[rel sass_begin]
    sub rdi,rax
    mov rsi,[program]
    add rsi,rdi
    mov ebx,[pending]
    cmp ebx,4096
    jae bad_shape
    shl ebx,10
    lea rax,[rel qmd_host]
    add rbx,rax
    mov rdi,rbx
    mov edx,[k_prefetch]
    lea rcx,[rbx+0x100]
    mov r8d,[k_regs]
    mov r9d,[k_shmem]
    call gpu_fill_qmd_base
%ifndef NO_SM120_L1_NONE
    mov dword [rbx+11*4],0x44000000     ; SM120: L1 write-through, DW5 invalidates L1 on next QMD
%endif
    ; Override smem_cfg if != 9 (e.g. 17 = 64 KiB SMEM for HMMA/IMMA prefill)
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
    lea rcx,[rel qmd_host]
    sub rax,rcx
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
    ; Copy 32 qword args into cbuf0+0x160. Translate sysmem shadow state_va /
    ; state_va-8 / token_ids_va (< M5_VRAM_BASE) to their L2-cached VRAM copies;
    ; if already in VRAM (>= M5_VRAM_BASE), leave them untouched to match the DMA
    ; guards in flush_graph / run_decode_pool. state_va+12 stays in sysmem.
    lea rdi,[rbx+0x260]
    lea rsi,[rel args]
    mov r11,M5_VRAM_BASE
    mov r8,[state_va]
    cmp r8,r11
    jb .st_sys
    xor r8d,r8d
.st_sys:
    lea r9,[r8-8]
    mov r10,[token_ids_va]
    cmp r10,r11
    jb .tids_sys
    xor r10d,r10d
.tids_sys:
    mov ecx,32
    mov rax,r8
    or rax,r10
    jz .arg_raw
.arg_lp:
    mov rax,[rsi]
    test r8,r8
    jz .chk_tids
    cmp rax,r8
    je .sub_state
    cmp rax,r9
    je .sub_state_m8
.chk_tids:
    test r10,r10
    jz .arg_st
    cmp rax,r10
    je .sub_tids
    jmp .arg_st
.sub_state:
    mov rax,[vram_state_va]
    jmp .arg_st
.sub_state_m8:
    mov rax,[vram_state_va]
    sub rax,8
    jmp .arg_st
.sub_tids:
    mov rax,[vram_token_ids_va]
.arg_st:
    mov [rdi],rax
    add rsi,8
    add rdi,8
    dec ecx
    jnz .arg_lp
    jmp .arg_done
.arg_raw:
    rep movsq
.arg_done:
    inc qword [pending]
    pop rbx
    ret

; ---------------------------------------------------------------------------
; submit_and_wait(rdi = root pool VRAM VA): launch v05 shadow, wait for seq.
; ---------------------------------------------------------------------------
submit_and_wait:
    push rbx
    mov rbx,rdi
    call qmd5_delta
    add rbx,rax
    mov rdi,[ctrl]
    add rdi,M5_CTRL_PB_COMP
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
    add rdi,M5_CTRL_SEM_COMP
    mov rsi,[sequence]
    call gpu_wait_u64
    pop rbx
    ret

; ---------------------------------------------------------------------------
; flush_graph: finalize qmd_host, convert v03->v05 in stage, upload state +
; token_ids + rope + qmd_pool + qmd_pool_v5 in ONE batched copy, then launch.
; ---------------------------------------------------------------------------
flush_graph:
    push rbx
    push r12
    push r13
    mov rbx,[pending]
    test rbx,rbx
    jz .done
    mov r12,rbx                         ; r12 = count
    dec rbx
    shl rbx,10
    lea rax,[rel qmd_host]
    add rbx,rax
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
    inc qword [sequence]
    mov rax,[ctrl]
    add rax,M5_CTRL_SEM_COMP
    mov [rbx+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rbx+100],eax
    mov rax,[sequence]
    mov [rbx+104],rax

    ; Copy v03/cbuf0 -> stage+0 and convert v05 -> stage+4MiB.
    mov rdi,[stage]
    lea rsi,[rel qmd_host]
    mov rcx,r12
    shl rcx,10
    rep movsb
    sfence

    mov rdi,[qmd_pool]
    call qmd5_delta
    mov r13,rax                         ; r13 = qmd5 delta
    lea rdi,[rel qmd_host]
    mov rsi,[stage]
    add rsi,4<<20
    mov edx,r12d
    mov rcx,r13
    call m5_convert_v5_batch

    ; ONE batched DMA copy: state + token_ids + rope + qmd_pool + qmd_pool_v5.
    call m5_copy_begin
    mov rsi,[state_va]
    test rsi,rsi
    jz .no_state
    mov rax,M5_VRAM_BASE
    cmp rsi,rax
    jae .no_state
    mov rdi,[vram_state_va]
    mov edx,16
    call m5_copy_add
.no_state:
    mov rsi,[token_ids_va]
    test rsi,rsi
    jz .no_tids
    mov rax,M5_VRAM_BASE
    cmp rsi,rax
    jae .no_tids
    mov rdx,[batch]
    test rdx,rdx
    jz .no_tids
    cmp rdx,CHUNK
    jbe .tids_ok
    mov edx,CHUNK
.tids_ok:
    shl rdx,2
    mov rdi,[vram_token_ids_va]
    call m5_copy_add
.no_tids:
    mov rdx,[rope_dirty_len]
    test rdx,rdx
    jz .no_rope
    mov qword [rope_dirty_len],0
    mov rdi,[rope_va]
    mov rsi,[ctrl]
    add rsi,M5_CTRL_ROPE
    call m5_copy_add
.no_rope:
    mov rdx,r12
    shl rdx,10
    mov rdi,[qmd_pool]
    mov rsi,[stage]
    call m5_copy_add

    mov rdx,r12
    shl rdx,10
    mov rdi,[qmd_pool]
    add rdi,r13
    mov rsi,[stage]
    add rsi,4<<20
    call m5_copy_add

    call m5_copy_flush
    mov qword [pending],0
    mov rdi,[qmd_pool]
    call submit_and_wait
.done:
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; bake_decode_pool: finalize persistent decode graph, save cached host copies
; of the 2 patchable v03 QMDs (dec_last_fwd_v3, dec_last_tot_v3), and DMA
; both dec_pool (cbuf0) and dec_pool_v5 (v05 QMDs) into VRAM once.
; ---------------------------------------------------------------------------
bake_decode_pool:
    push rbx
    push r12
    push r13
    mov rax,[pending]
    mov [dec_tot_cnt],rax
    mov r12,rax                         ; r12 = dec_tot_cnt
    cmp r12,2048
    ja bad_shape
    mov rbx,r12
    dec rbx
    shl rbx,10
    lea rax,[rel qmd_host]
    add rbx,rax
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
    mov rax,[ctrl]
    add rax,M5_CTRL_SEM_COMP
    mov [rbx+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rbx+100],eax
    mov qword [rbx+104],0

    ; Save cached host copies of the two patchable v03 QMDs (256 B each).
    lea rdi,[rel dec_last_tot_v3]
    mov rsi,rbx
    mov ecx,256/8
    rep movsq
    mov rax,[dec_fwd_cnt]
    dec rax
    shl rax,10
    lea rsi,[rel qmd_host]
    add rsi,rax
    lea rdi,[rel dec_last_fwd_v3]
    mov ecx,256/8
    rep movsq

    ; Stage dec_pool (v03/cbuf0) at stage+0 and dec_pool_v5 at stage+2MiB.
    mov rdi,[stage]
    lea rsi,[rel qmd_host]
    mov rcx,r12
    shl rcx,10
    rep movsb
    sfence

    mov rdi,[dec_pool]
    call qmd5_delta
    mov r13,rax                         ; r13 = dec5 delta
    lea rdi,[rel qmd_host]
    mov rsi,[stage]
    add rsi,2<<20
    mov edx,r12d
    mov rcx,r13
    call m5_convert_v5_batch
%ifndef NO_D8_PDL
    mov rdi,[stage]
    add rdi,2<<20
    call m5_bake_dec_pdl
%endif

    call m5_copy_begin
    mov rdx,r12
    shl rdx,10
    mov rdi,[dec_pool]
    mov rsi,[stage]
    call m5_copy_add

    mov rdx,r12
    shl rdx,10
    mov rdi,[dec_pool]
    add rdi,r13
    mov rsi,[stage]
    add rsi,2<<20
    call m5_copy_add
    call m5_copy_flush

    mov qword [pending],0
    mov byte [dec_ready],1
    mov byte [dec_linked],1
    mov byte [dec_inv_all],1
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; run_decode_pool(edi = run_head): per-token fast path.
; Patches cached host v03 QMD(s), converts to v05 into ctrl+0x4000/+0x4400,
; DMAs (state 16 B, rope 256 B, v05 384 B) in ONE copy doorbell, then rings
; the compute doorbell for the VRAM-resident persistent decode chain.
; ---------------------------------------------------------------------------
run_decode_pool:
    push rbx
    push r12
    push r13
    mov r12d,edi
    cmp qword [position],DECODE_LONG_POSITION
    setae al
    cmp al,[dec_long]
    je .geometry_ready
    call build_decode_graph
.geometry_ready:
    inc qword [sequence]
    mov rdi,[dec_pool]
    call qmd5_delta
    mov r13,rax                         ; r13 = dec_pool_v5 - dec_pool

    call m5_copy_begin
    ; 1. Upload 16-byte state (token_id, start_pos, batch=1, 0) to VRAM.
    mov rsi,[state_va]
    test rsi,rsi
    jz .no_state
    mov rax,M5_VRAM_BASE
    cmp rsi,rax
    jae .no_state
    mov rdi,[vram_state_va]
    mov edx,16
    call m5_copy_add
.no_state:
    ; 2. Upload staged single-token RoPE (256 B for rope_dim=64) to VRAM.
    mov rdx,[rope_dirty_len]
    test rdx,rdx
    jz .no_rope
    mov qword [rope_dirty_len],0
    mov rdi,[rope_va]
    mov rsi,[ctrl]
    add rsi,M5_CTRL_ROPE
    call m5_copy_add
.no_rope:
    test r12d,r12d
    jz .fwd_only

    ; Full forward + head + argmax.
    cmp byte [dec_linked],1
    je .patch_tot_seq
    ; Relink dec_last_fwd_v3 -> dec_fwd_cnt and disable its release0.
    lea rbx,[rel dec_last_fwd_v3]
    mov dword [rbx+100],0
%ifndef NO_SM120_L1_NONE
    mov dword [rbx+44],0x44000000
%else
    mov dword [rbx+44],QMD_DW11_FLAGS
%endif
    or dword [rbx+QMD_DEP0_CTRL_OFF],QMD_DEP0_LINK
    mov byte [dec_linked],1
    mov rdi,rbx
    mov rsi,[ctrl]
    add rsi,M5_CTRL_V5_FWD
    mov rdx,r13
    call gpu_qmd_to_v5
    mov rdi,[dec_fwd_cnt]
    dec rdi
    shl rdi,10
    add rdi,[dec_pool]
    add rdi,r13
    mov rsi,[ctrl]
    add rsi,M5_CTRL_V5_FWD
    mov edx,QMD5_SIZE
    call m5_copy_add

.patch_tot_seq:
    lea rbx,[rel dec_last_tot_v3]
    mov rax,[sequence]
    mov [rbx+104],rax
    mov rdi,rbx
    mov rsi,[ctrl]
    add rsi,M5_CTRL_V5_TOT
    mov rdx,r13
    call gpu_qmd_to_v5
    mov rdi,[dec_tot_cnt]
    dec rdi
    shl rdi,10
    add rdi,[dec_pool]
    add rdi,r13
    mov rsi,[ctrl]
    add rsi,M5_CTRL_V5_TOT
    mov edx,QMD5_SIZE
    call m5_copy_add

    call m5_copy_flush
    mov rdi,[dec_pool]
    call submit_decode_and_wait
    pop r13
    pop r12
    pop rbx
    ret

.fwd_only:
    ; Forward only: unlink dec_last_fwd_v3 and enable its release0.
    lea rbx,[rel dec_last_fwd_v3]
    cmp byte [dec_linked],0
    je .patch_fwd_seq
    and dword [rbx+QMD_DEP0_CTRL_OFF],~QMD_DEP0_LINK
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
    mov rax,[ctrl]
    add rax,M5_CTRL_SEM_COMP
    mov [rbx+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rbx+100],eax
    mov byte [dec_linked],0
.patch_fwd_seq:
    mov rax,[sequence]
    mov [rbx+104],rax
    mov rdi,rbx
    mov rsi,[ctrl]
    add rsi,M5_CTRL_V5_FWD
    mov rdx,r13
    call gpu_qmd_to_v5
    mov rdi,[dec_fwd_cnt]
    dec rdi
    shl rdi,10
    add rdi,[dec_pool]
    add rdi,r13
    mov rsi,[ctrl]
    add rsi,M5_CTRL_V5_FWD
    mov edx,QMD5_SIZE
    call m5_copy_add

    call m5_copy_flush
    mov rdi,[dec_pool]
    call submit_decode_and_wait
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; bake_static_pool / run_static_pool: unused Qwen4 MTP hooks (fail-fast stubs
; so unmodified host_qwen4.asm assembles without dead tables/DMA paths).
; ---------------------------------------------------------------------------
bake_static_pool:
run_static_pool:
    jmp fail_gpu

; ---------------------------------------------------------------------------
; submit_decode_and_wait(rdi = root pool VRAM VA): INV_GLOBAL_DATA + INV_SKED
; (or INV_ALL on first run after bake) + SEND_PCAS_A of VRAM v05 QMD.
; ---------------------------------------------------------------------------
submit_decode_and_wait:
    push rbx
    mov rbx,rdi
    call qmd5_delta
    add rbx,rax
    mov rdi,[ctrl]
    add rdi,M5_CTRL_PB_COMP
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
    add rdi,M5_CTRL_SEM_COMP
    mov rsi,[sequence]
    call gpu_wait_u64
    pop rbx
    ret

; ---------------------------------------------------------------------------
; m5_bake_dec_pdl(rdi = host v05 array at stage+2MiB):
; Mirror of host_device.asm bake_dec_pdl — enable Blackwell QMD v5 PDL on
; every dec_pool_v5 edge (i -> i+1) whose child is in the S_ACQBULK whitelist
; (skipping relink boundary dec_fwd_cnt-1 and per-token re-synced tail QMD).
; ---------------------------------------------------------------------------
%ifndef NO_D8_PDL
section .rodata
align 8
m5_pdl_child_syms:
%include "pdl_whitelist.inc"
m5_pdl_child_syms_end:
%define M5_PDL_CHILD_CNT ((m5_pdl_child_syms_end - m5_pdl_child_syms) / 8)
section .text
m5_bake_dec_pdl:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                         ; r12 = host v05 array (stage+2MiB)
    mov r13,[dec_tot_cnt]
    sub r13,2                           ; i = 0 .. dec_tot_cnt - 3 (child <= dec_tot_cnt - 2)
    jbe .done
    mov r14,[program]
    lea r15,[rel sass_begin]
    sub r14,r15                         ; r14 = program - sass_begin
    xor ecx,ecx                         ; i = 0
    xor edx,edx                         ; latch_id = 0
.lp:
    cmp rcx,r13
    jae .done
    mov rax,[dec_fwd_cnt]
    dec rax
    cmp rcx,rax                         ; skip dec_fwd_cnt - 1 (relink boundary as parent)
    je .next
    dec rax
    cmp rcx,rax                         ; skip dec_fwd_cnt - 2 (relink boundary as child)
    je .next
    lea rax,[rcx+1]
    shl rax,10
    lea rbx,[rel qmd_host]
    mov r8,[rbx+rax+48*4]               ; child PROGRAM_ADDRESS
    sub r8,r14                          ; child linked symbol address
    lea r9,[rel m5_pdl_child_syms]
    mov r10d,M5_PDL_CHILD_CNT
.chk:
    cmp r8,[r9]
    je .en
    add r9,8
    dec r10d
    jnz .chk
    jmp .next
.en:
    inc edx
    mov rax,rcx
    shl rax,10
    lea r8,[r12+rax]                    ; parent host v5 QMD[i]
    lea r9,[r8+1024]                    ; child  host v5 QMD[i+1]
    or dword [r8+19*4],0xc0030000       ; ENABLE_PROGRAM_PRE_EXIT | PRE_EXIT_AT_LAST_CTA_LAUNCH | L1_MEMBAR
    mov [r8+20*4],edx                   ; ARRIVE_AT_LATCH_ID
    or dword [r8+22*4],0x04000000       ; ARRIVE_AT_LATCH_VALID
    mov [r9+21*4],edx                   ; WAIT_ON_LATCH_ID
    or dword [r9+22*4],0x08000000       ; WAIT_ON_LATCH_VALID
    or dword [r9+14*4],0xc0000000       ; LATCH_ACQUIRE_INVALIDATE_SHADER + TEX
.next:
    inc rcx
    jmp .lp
.done:
    sfence
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%endif
