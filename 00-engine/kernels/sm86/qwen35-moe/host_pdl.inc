; ============================================================================
; SM120 Blackwell QMD v5 Programmatic Dependent Launch (PDL)
; Included by host_device.asm (and tests/native_pdl_test.asm).
; ============================================================================
%ifdef SASS_SM120
%ifndef NO_D8_PDL

; 10-kernel whitelist of default SM120 decode kernels carrying D8_ACQBULK
section .data.rel.ro
align 8
pdl_child_syms:
%include "pdl_whitelist.inc"
pdl_child_syms_end:
%define PDL_CHILD_CNT ((pdl_child_syms_end - pdl_child_syms) / 8)

section .text
bake_dec_pdl:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rdi,[dec_pool]
    call qmd5_delta
    mov r12,[dec_pool]
    add r12,rax                     ; r12 = dec_pool_v5 base
    mov r13,[dec_tot_cnt]
    sub r13,2                       ; iterate i = 0 .. dec_tot_cnt - 3 (child <= dec_tot_cnt - 2; last QMD is re-synced per token)
    jbe .done
    mov r14,[program]
    lea r15,[sass_begin]
    sub r14,r15                     ; r14 = program - sass_begin
    xor ecx,ecx                     ; i = 0
    xor edx,edx                     ; latch_id = 0
.lp:
    cmp rcx,r13
    jae .done
    ; Skip the relink boundary slot dec_fwd_cnt - 1 as BOTH parent (i == dec_fwd_cnt - 1)
    ; and child (i == dec_fwd_cnt - 2), because run_decode_pool re-syncs slot dec_fwd_cnt - 1
    ; from dec_last_fwd_v3 (wiping v5 PDL latch bits) when toggling forward-only vs full decode.
    mov rax,[dec_fwd_cnt]
    dec rax
    cmp rcx,rax
    je .next
    dec rax
    cmp rcx,rax
    je .next
    lea rax,[rcx+1]
    shl rax,10
    lea rbx,[qmd_host]
    mov r8,[rbx+rax+48*4]           ; child PROGRAM_ADDRESS
    sub r8,r14                      ; child linked symbol address
    lea r9,[pdl_child_syms]
    mov r10d,PDL_CHILD_CNT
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
    lea r8,[r12+rax]                ; parent v5 QMD[i]
    lea r9,[r8+1024]                ; child  v5 QMD[i+1]
    ; ENABLE_PROGRAM_PRE_EXIT | PRE_EXIT_AT_LAST_CTA_LAUNCH | CWD_MEMBAR_TYPE=L1_MEMBAR:
    ; L1_MEMBAR (0x00030000) is required on PDL parents so L1 stores drain to L2 before
    ; ARRIVE_AT_LATCH releases the child's ACQBULK (measured on RTX 5090 35B-A3B: dropping
    ; L1_MEMBAR to L1_NONE diverges greedy output from -DNO_D8_PDL).
    or dword [r8+19*4],0xc0030000
    mov [r8+20*4],edx               ; ARRIVE_AT_LATCH_ID
    or dword [r8+22*4],0x04000000   ; ARRIVE_AT_LATCH_VALID
    mov [r9+21*4],edx               ; WAIT_ON_LATCH_ID
    or dword [r9+22*4],0x08000000   ; WAIT_ON_LATCH_VALID
    or dword [r9+14*4],0xc0000000   ; LATCH_ACQUIRE_INVALIDATE_SHADER + TEX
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
%endif
