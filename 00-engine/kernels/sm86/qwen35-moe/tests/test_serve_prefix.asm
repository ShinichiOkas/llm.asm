; Run the actual checkpoint controller with a CPU copy backend.
; nasm -felf64 -I./ tests/test_serve_prefix.asm -o /tmp/p.o && ld /tmp/p.o -o /tmp/p && /tmp/p
%define QKV 16
section .data
is_qwen4: db 1
mtp_ready: db 1
nlayer: dq 3
nlinear: dq 2
conv_bytes: dq 16
ssm_bytes: dq 32
hc_dim: dq 4
prefill_limit: dq 4
abi_prompt_toks: dq 4
text_ids: dd 11,22,33,44,55,66,77
s_ple_hist: dq ple
state_ptrs: dq c0,s0,0,0,c2,s2
section .bss
layers: resb 3*320
qmd_pool: resq 1
target_pool: resq 1
position: resq 1
ple_prev: resq 1
head_in: resq 1
mtp_pos: resq 1
mtp_has_R: resb 1
mtp_verify_snap: resb 1
mtp_q_head: resd 1
mtp_q_tail: resd 1
mtp_draft_rounds: resq 1
mtp_draft_acc: resq 1
abi_ready_pay: resq 1
start_id: resd 1
live:
c0: resb 16
s0: resb 32
c2: resb 16
s2: resb 32
ple: resb 144
head: resb 16
end_live:
saved: resb end_live-live
%include "serve_prefix.inc"
gpu_alloc:
    cmp rdi,end_live-live
    jne fail
    mov eax,saved
    ret
emit_vram_copy:
    mov ecx,edx
    rep movsd
flush_graph:
    ret
clear_state:
    mov qword [position],0
    ret
prefill_ids:
    mov eax,[rsi]
    mov [start_id],eax
    add [position],rdx
    mov qword [head_in],head
    mov qword [ple_prev],0x12345678
    mov ecx,end_live-live
.fill:
    mov [live+rcx-1],cl
    loop .fill
    ret
global _start
_start:
    mov qword [layers+QKV],1
    mov qword [layers+640+QKV],1
    call prefix_init
    call prefix_prefill
    cmp dword [abi_ready_pay+4],0
    jne fail
    mov edi,live
    xor eax,eax
    mov ecx,end_live-live
    rep stosb
    mov qword [head_in],0
    mov qword [position],14
    mov qword [ple_prev],0
    mov dword [mtp_q_tail],2
    mov dword [start_id],0
    call prefix_prefill
    cmp dword [start_id],0
    jne fail
    cmp dword [abi_ready_pay+4],4
    jne fail
    cmp qword [position],4
    jne fail
    cmp qword [ple_prev],0x12345678
    jne fail
    cmp qword [head_in],head
    jne fail
    cmp qword [mtp_pos],3
    jne fail
    cmp byte [mtp_has_R],1
    jne fail
    cmp dword [mtp_q_tail],0
    jne fail
    mov ecx,end_live-live
.check:
    cmp [live+rcx-1],cl
    jne fail
    loop .check
    mov qword [abi_prompt_toks],6
    call prefix_prefill
    cmp dword [abi_ready_pay+4],4
    jne fail
    cmp dword [start_id],55
    jne fail
    cmp qword [position],6
    jne fail
    mov qword [abi_prompt_toks],7      ; partial final chunk: cold
    call prefix_prefill
    cmp dword [abi_ready_pay+4],0
    jne fail
    mov dword [text_ids+24],99         ; equal length, different last ID
    call prefix_prefill
    cmp dword [abi_ready_pay+4],0
    jne fail
    mov byte [mtp_ready],0
    mov qword [prefix_vram],0          ; allocation fallback
    call prefix_prefill
    cmp dword [abi_ready_pay+4],0
    jne fail
    xor edi,edi
    jmp exit
fail:
    mov edi,1
exit:
    mov eax,60
    syscall
