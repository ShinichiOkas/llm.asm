section .rodata
user_role: db 'user',10
assistant_role: db 'assistant',10
lf: db 10
double_lf: db 10,10
prompt_default: db 'Name the capital of France.',0
clear_cmd: db '/clear',0
quit_cmd: db '/quit',0
stats_cmd: db '/stats',0
stats_pos: db 'position = ',0
stats_max: db ' / ',0
stats_linear: db ', DeltaNet layers = ',0
stats_full: db ', KV layers = ',0
stats_bytes: db ', cache bytes reserved = ',0
stats_mtp: db ', mtp_acc = ',0
stats_slash: db ' / ',0
capacity_msg: db 'Context capacity reached',10,0
section .data
prefill_limit: dq 512
section .bss
ids_file: resq 1
prompt_text: resq 1
chat_mode: resb 1
raw_mode: resb 1
no_think: resb 1
encode_mode: resb 1
show_ids: resb 1
bench_mode: resb 1
dump_mode: resb 1
input_line: resb TEXT_CAP+1
remaining: resq 1
next_id: resd 1
processed: resq 1
chunk_input: resq 1
chunk_remaining: resq 1
chunk_sz: resq 1
timer: resq 1
section .text
%macro PUSH_ID 1
    mov eax,[%1]
    stosd
%endmacro
%macro LITERAL 2
    mov esi,%1
    mov edx,%2
    call encode_text
%endmacro
build_turn:
    mov rdi,[ids_file]
    test rdi,rdi
    jnz read_ids
    lea rdi,[text_ids]
    cmp byte [raw_mode],0
    jne .content
    cmp qword [position],0
    je .first
    PUSH_ID tok_end
    LITERAL lf,1
.first:
    PUSH_ID tok_start
    LITERAL user_role,5
.content:
    mov rdi,[prompt_text]
    call str_len
    cmp rax,TEXT_CAP-32
    ja bad_vocab
    mov rdx,rax
    lea rdi,[text_ids]
    cmp byte [raw_mode],0
    je .user_content
    mov rsi,[prompt_text]
    call encode_raw
    jmp .done
.user_content:
    mov rdi,[out_end]
.encode:
    mov rsi,[prompt_text]
    call encode_text
    cmp byte [raw_mode],0
    jne .done
    PUSH_ID tok_end
    LITERAL lf,1
    PUSH_ID tok_start
    LITERAL assistant_role,10
    PUSH_ID tok_think
    cmp byte [no_think],0
    je .think
    LITERAL double_lf,2
    PUSH_ID tok_think_end
    LITERAL double_lf,2
    jmp .done
.think:
    LITERAL lf,1
.done:
    sub rdi,text_ids
    shr rdi,2
    mov [processed],rdi
    ret
; Preserve the exact final state after every complete chunk.
prefill_ids:
    mov [chunk_input],rsi
    mov [chunk_remaining],rdx
.loop:
    mov rdx,[chunk_remaining]
    test rdx,rdx
    jz .done
    mov rax,[prefill_limit]
    cmp rdx,rax
    cmova rdx,rax
    mov [chunk_sz],rdx
    mov rsi,[chunk_input]
    call forward
    mov rax,[chunk_sz]
    sub [chunk_remaining],rax
    shl rax,2
    add [chunk_input],rax
    jmp .loop
.done:
    ret
run_turn:
    cmp dword [temperature],0
    jne run_sampled_turn
%macro RUN_TURN 1
    call build_turn
    mov rax,[max_seq]
    sub rax,[position]
    cmp rax,[processed]
    jb .full
    cmp qword [processed],0
    je .end
%if %1
    mov rdi,[position]
    lea rdi,[sample_history+rdi*4]
    mov rsi,text_ids
    mov rcx,[processed]
    rep movsd
%endif
    lea rsi,[text_ids]
    mov rdx,[processed]
    call prefill_ids
    mov rax,[gen_count]
    mov [remaining],rax
    test rax,rax
    jz .end
    mov rax,[position]
    cmp rax,[max_seq]
    jae .full
%if %1
    call project_head
    call flush_graph
    call sample_logits
%else
    call greedy_head
%endif
.decode_got:
    mov [next_id],eax
    cmp eax,[tok_end]
    je .end
    cmp byte [show_ids],0
    jne .id
    mov edi,eax
    call write_token
    jmp .commit
.id:
    mov edi,eax
    call sys_print_u64
    lea rdi,[newline]
    call sys_write_str
.commit:
%if %1
    mov rcx,[position]
    mov eax,[next_id]
    mov [sample_history+rcx*4],eax
%endif
    dec qword [remaining]
    jz .commit_last
    mov rax,[position]
    inc rax
    cmp rax,[max_seq]
    jae .commit_full
    mov edi,[next_id]
    call decode_step_and_head
%if %1
    call sample_logits
%endif
    jmp .decode_got
.commit_last:
    lea rsi,[next_id]
    mov edx,1
    call forward
    jmp .end
.commit_full:
    lea rsi,[next_id]
    mov edx,1
    call forward
.full:
    lea rdi,[capacity_msg]
    call sys_write_str
.end:
    lea rdi,[newline]
    jmp sys_write_str
%endmacro
    RUN_TURN 0
run_sampled_turn:
    RUN_TURN 1
chat_loop:
    mov qword [prompt_text],input_line
.read:
    xor ebx,ebx
.byte:
    xor eax,eax
    xor edi,edi
    lea rsi,[input_line+rbx]
    mov edx,1
    syscall
    cmp eax,-4
    je .byte
    test eax,eax
    js bad_vocab
    jz .eof
    cmp byte [rsi],10
    je .line
    inc ebx
    cmp ebx,TEXT_CAP-32
    jae bad_vocab
    jmp .byte
.eof:
    test ebx,ebx
    jz success
.line:
    mov byte [input_line+rbx],0
    test ebx,ebx
    jz .read
%macro COMMAND 2
    mov edi,input_line
    mov esi,%1
    call str_eq
    test eax,eax
    jnz %2
%endmacro
    COMMAND quit_cmd,success
    COMMAND clear_cmd,.clear
    COMMAND stats_cmd,.stats
    call run_turn
    jmp .read
.clear:
    call clear_state
.stats:
    lea rdi,[stats_pos]
    call sys_write_str
    mov rdi,[position]
    call sys_print_u64
    mov edi,stats_max
    call sys_write_str
    mov rdi,[max_seq]
    call sys_print_u64
    mov edi,stats_linear
    call sys_write_str
    mov rdi,[nlinear]
    call sys_print_u64
    mov edi,stats_full
    call sys_write_str
    mov r12,[nlayer]
    sub r12,[nlinear]
    mov rdi,r12
    call sys_print_u64
    mov edi,stats_bytes
    call sys_write_str
    mov rax,[kv_bytes]
    imul rax,r12
    lea r12,[rax*2]
    mov rdi,[ssm_bytes]
    add rdi,[conv_bytes]
    imul rdi,[nlinear]
    add rdi,r12
    call sys_print_u64
    cmp byte [mtp_ready],0
    je .stats_nl
    lea rdi,[stats_mtp]
    call sys_write_str
    mov rdi,[mtp_draft_acc]
    call sys_print_u64
    lea rdi,[stats_slash]
    call sys_write_str
    mov rdi,[mtp_draft_rounds]
    call sys_print_u64
.stats_nl:
    lea rdi,[newline]
    call sys_write_str
    jmp .read
tokenize_only:
    call build_turn
    xor r12d,r12d
.loop:
    cmp r12,[processed]
    je success
    mov edi,[text_ids+r12*4]
    call sys_print_u64
    lea rdi,[newline]
    call sys_write_str
    inc r12
    jmp .loop
section .rodata
test_pp128: db 'pp128 ',0
test_pp512: db 'pp512 ',0
test_tg64: db 'tg64 ',0
test_tg128: db 'tg128 ',0
elapsed_label: db ' ns, ',0
rate_label: db ' tok/s',10,0
seconds_scale: dq 1.0e9
section .text
; Separate the timed runs from model loading, cache reset and warmup.
benchmark:
    mov rdi,text_ids
    mov r8d,1
    mov ecx,512
    ; Sample the full vocabulary so prefill exercises diverse expert routes.
.random_id:
    imul r8d,r8d,1664525
    add r8d,1013904223
    mov eax,r8d
    mul dword [vocab]
    mov eax,edx
    stosd
    loop .random_id
    mov rsi,text_ids
    mov edx,1
    call forward
    call greedy_head
%macro PP 2
    call clear_state
    call sys_clock_ns
    mov [timer],rax
    mov rsi,text_ids
    mov edx,%1
    call prefill_ids
    call greedy_head
    mov edi,%2
    mov esi,%1
    call bench_elapsed
%endmacro
%macro TG 2
    call clear_state
    mov qword [remaining],%1
    call sys_clock_ns
    mov [timer],rax
%%step:
    mov eax,%1
    sub rax,[remaining]
    mov edi,[text_ids+rax*4]
    call decode_step_and_head
    dec qword [remaining]
    jnz %%step
    mov edi,%2
    mov esi,%1
    call bench_elapsed
%endmacro
    PP 128,test_pp128
    PP 512,test_pp512
    TG 64,test_tg64
    TG 128,test_tg128
    jmp success
bench_elapsed:
    mov r13,rsi
    push rdi
    call sys_clock_ns
    sub rax,[timer]
    mov r12,rax
    pop rdi
    call sys_write_str
    mov rdi,r12
    call sys_print_u64
    mov edi,elapsed_label
    call sys_write_str
    cvtsi2sd xmm0,r13
    mulsd xmm0,[seconds_scale]
    cvtsi2sd xmm1,r12
    divsd xmm0,xmm1
    mov edi,1
    call write_f64_2dp
    mov edi,rate_label
    jmp sys_write_str

; Emit the final prompt logits as little-endian FP32 for parity diagnostics.
dump_logits:
    cmp byte [token_mode],1
    jne .prompt
    lea rsi,[first_id]
    mov edx,1
    jmp .prefill
.prompt:
    call build_turn
    lea rsi,[text_ids]
    mov rdx,[processed]
    test rdx,rdx
    jz bad_vocab
.prefill:
    call prefill_ids
    call project_head
    call flush_graph
    mov rdi,[stage]
    mov rsi,[logits]
    mov rdx,[vocab]
    shl rdx,2
    call gpu_dma_copy
    mov edi,1
    mov rsi,[stage]
    mov rdx,[vocab]
    shl rdx,2
    call sys_write_all
    jmp success

; Read exact little-endian u32 token IDs for replay without retokenizing a
; previous assistant response. Validate every ID before it enters a device VA.
read_ids:
    call sys_openat_ro
    test rax,rax
    js bad_vocab
    mov r12,rax
    xor ebx,ebx
.read:
    mov edx,65536*4+1
    sub rdx,rbx
    lea rsi,[text_ids+rbx]
    mov rdi,r12
    xor eax,eax
    syscall
    cmp eax,-4
    je .read
    test rax,rax
    js bad_vocab
    jz .close
    add rbx,rax
    cmp rbx,65536*4
    ja bad_vocab
    jmp .read
.close:
    mov rdi,r12
    call sys_close
    test ebx,3
    jnz bad_vocab
    shr ebx,2
    test ebx,ebx
    jz bad_vocab
    mov [processed],rbx
    xor ecx,ecx
.validate:
    mov eax,[text_ids+rcx*4]
    cmp rax,[vsize]
    jae bad_vocab
    inc ecx
    cmp ecx,ebx
    jb .validate
    ret

detokenize_only:
    mov rdi,[ids_file]
    test rdi,rdi
    jz usage_error
    call read_ids
    xor r12d,r12d
.loop:
    mov edi,[text_ids+r12*4]
    call write_token
    inc r12
    cmp r12,[processed]
    jb .loop
    jmp success
