; Linux x86-64 facade. File descriptors 0/1/2 and envp survive backend exec.
bits 64
default rel
%include "constants.inc"

extern sys_openat_ro, sys_close, sys_fstat, sys_mmap_file, sys_mmap_anon
extern str_len, str_eq, write_cstr, write_u64, sys_write_all, sys_clock_ns
extern gg_parse, gg_weights_size, gg_norm_offset, gg_layer_tensors
%include "gguf_consts.inc"

%define RUN 0
%define CHAT 1
%define INSPECT 2
%define PLAN 3
%define BENCH 4
%define SERVE 5
%define MAX_ARGS 512
%define MAX_CARDS 64
section .rodata
commands: dq cmd_run,cmd_chat,cmd_inspect,cmd_plan,cmd_bench,cmd_serve
cmd_run: db 'run',0
cmd_chat: db 'chat',0
cmd_inspect: db 'inspect',0
cmd_plan: db 'vram-plan',0
cmd_bench: db 'bench',0
cmd_serve: db 'serve',0
usage: db 'Usage: llm-asm {run|chat|inspect|vram-plan|bench|serve} MODEL [options] [-- BACKEND_ARGS...]',10
       db '  vram-plan: --context TOKENS --cards GiB[,GiB...] --reserve-mib MiB_PER_CARD',10
       db '  run/chat/bench/serve: --backend PATH, or LLM_ASM_DENSE / LLM_ASM_HYBRID / LLM_ASM_SERVER',10
       db '  chat: /reset, /temp NUMBER, /sys TEXT, /quit (interactive terminal)',10,0
arg_m: db '-m',0
arg_backend: db '--backend',0
arg_ctx: db '--context',0
arg_cards: db '--cards',0
arg_reserve: db '--reserve-mib',0
arg_sep: db '--',0
arg_help: db '--help',0
arg_chat: db '--chat',0
arg_bench: db '--bench',0
arg_pp: db '--bench-pp',0
arg_tg: db '--bench-tg',0
arg_gpu: db '--gpu',0
arg_raw: db '--raw',0
arg_prompt: db '-p',0
arg_temp: db '--temp',0
arg_server_model: db '--model',0
arg_server_engine: db '--engine',0
arg_server_earg: db '--engine-arg',0
arg_server_mock: db '--mock',0
arg_serve_abi: db '--serve-abi',0
arg_template: db '--template',0
tmpl_llama: db 'llama3',0
tmpl_chatml: db 'chatml',0
num0: db '0',0
num32: db '32',0
num128: db '128',0
proc_exe: db '/proc/self/exe',0
env_dense: db 'LLM_ASM_DENSE=',0
env_hybrid: db 'LLM_ASM_HYBRID=',0
env_multi: db 'LLM_ASM_MULTI=',0
env_server: db 'LLM_ASM_SERVER=',0
bin_dense: db 'asm-llm-gpu',0
bin_hybrid: db 'qwen35',0
bin_multi: db 'multi-arch',0
bin_server: db 'asm-llm-server',0
tree_dense: db '../../dense/build/asm-llm-gpu',0
tree_hybrid: db '../../qwen35-moe/build/qwen35',0
tree_multi: db '../../multi-arch/build/multi-arch',0
tree_server: db '../../http-server/build/asm-llm-server',0
name_qwen3: db 'qwen3',0
name_qwen3moe: db 'qwen3moe',0
name_qwen2: db 'qwen2',0
name_llama: db 'llama',0
name_qwen35: db 'qwen35',0
name_moe: db 'qwen35moe',0
no_backend: db 'llm-asm: backend unavailable; specify --backend PATH or its LLM_ASM environment variable',10,0
bad_arch: db 'llm-asm: no built-in backend for this GGUF architecture or byte order',10,0
bad_file: db 'llm-asm: cannot open or map model read-only',10,0
bad_gguf: db 'llm-asm: invalid GGUF metadata, dimensions, alignment or tensor extent',10,0
bad_plan: db 'llm-asm: incomplete or unsupported architecture, GGML type, shard set or cache geometry for this plan',10,0
bad_args: db 'llm-asm: invalid arguments (see --help)',10,0
lf: db 10,0
section .data
server_template: dq tmpl_chatml
section .bss
model: resq 1
backend: resq 1
environ: resq 1
command: resd 1
hybrid: resb 1
multi_arch: resb 1
known_arch: resb 1
is_llama: resb 1
custom_backend: resb 1
serve_engine: resq 1
serve_engine_path: resb 4352
context: resq 1
reserve: resq 1
cards: resq MAX_CARDS
card_count: resq 1
arg_tail: resq MAX_ARGS
tail_count: resq 1
argvec: resq MAX_ARGS+16
backend_path: resb 4352
; Phase 07's CPU shape/layout entry point needs this context. Its return gives
; the actual Q8 repacking, optional norm slots and tied output allocation.
global g_ctx, gg_tokenizer_init, gpu_dma_copy
g_ctx: resb CTX_SIZE
section .text
gg_tokenizer_init:       ; the planner needs only the weight layout
    xor eax,eax
    ret
gpu_dma_copy:           ; unused relocation in gg_upload, never called by gg_parse
    ud2
global _start
_start:
    mov r12,[rsp]
    lea r13,[rsp+8]
    lea rax,[r13+r12*8+8]
    mov [environ],rax
    cmp r12,2
    jb argument_error
    mov rdi,[r13+8]
    mov rsi,arg_help
    call str_eq
    test eax,eax
    jz .command
    mov edi,1
    mov rsi,usage
    call write_cstr
    jmp success
.command:
    xor ebx,ebx
.match:
    mov rdi,[r13+8]
    mov rsi,[commands+rbx*8]
    call str_eq
    test eax,eax
    jnz .matched
    inc ebx
    cmp ebx,SERVE
    jbe .match
    jmp argument_error
.matched:
    mov [command],ebx
    sub r12,2
    add r13,16
    mov rdi,arg_m
    test r12,r12
    jz argument_error
    mov rsi,[r13]
    call str_eq
    test eax,eax
    jz .model
    call next_arg
.model:
    call next_arg
    mov [model],rdi
.options:
    test r12,r12
    jz .parsed
%macro OPT 2
    mov rdi,[r13]
    mov rsi,%1
    call str_eq
    test eax,eax
    jnz %2
%endmacro
    OPT arg_backend,.backend
    OPT arg_ctx,.context
    OPT arg_cards,.cards
    OPT arg_reserve,.reserve
    OPT arg_sep,.passthrough
    call collect_arg
    jmp .options
.backend:
    cmp dword [command],PLAN
    je argument_error
    cmp dword [command],INSPECT
    je argument_error
    call next_arg
    call next_arg
    mov [backend],rdi
    mov byte [custom_backend],1
    jmp .options
.context:
    cmp dword [command],PLAN
    jne argument_error
    call next_arg
    call next_arg
    call positive_arg
    mov [context],rax
    jmp .options
.cards:
    cmp dword [command],PLAN
    jne argument_error
    call next_arg
    call next_arg
    mov qword [card_count],0
.card:
    call decimal
    test rax,rax
    jz argument_error
    cmp rax,1048576
    ja argument_error
    shl rax,30
    mov rcx,[card_count]
    cmp rcx,MAX_CARDS
    jae argument_error
    mov [cards+rcx*8],rax
    inc qword [card_count]
    cmp byte [rdi],','
    jne .card_end
    inc rdi
    jmp .card
.card_end:
    cmp byte [rdi],0
    jne argument_error
    jmp .options
.reserve:
    cmp dword [command],PLAN
    jne argument_error
    call next_arg
    call next_arg
    call decimal
    cmp byte [rdi],0
    jne argument_error
    cmp rax,0x7fffffff
    ja argument_error
    shl rax,20
    mov [reserve],rax
    jmp .options
.passthrough:
    call next_arg
.tail:
    test r12,r12
    jz .parsed
    call collect_arg
    jmp .tail
.parsed:
    call read_gguf
    call choose_arch
    cmp dword [command],INSPECT
    je inspect
    cmp qword [shards],1
    ja plan_error
    cmp dword [command],PLAN
    je plan
    call select_backend
    cmp dword [command],CHAT
    jne .exec
    ; Pipe/script callers get the backend's ordinary line-oriented chat.
    call terminal_probe
    test eax,eax
    jnz interactive
.exec:
    call build_argv
    jmp exec_backend

next_arg:
    test r12,r12
    jz argument_error
    mov rdi,[r13]
    add r13,8
    dec r12
    ret
collect_arg:
    cmp dword [command],PLAN
    je argument_error
    cmp dword [command],INSPECT
    je argument_error
    mov rcx,[tail_count]
    cmp rcx,MAX_ARGS
    jae argument_error
    call next_arg
    mov [arg_tail+rcx*8],rdi
    inc qword [tail_count]
    ret
; Consume decimal digits, rejecting empty input and uint64 overflow.
decimal:
    cmp byte [rdi],'0'
    jb argument_error
    cmp byte [rdi],'9'
    ja argument_error
    xor eax,eax
    mov r9d,10
.loop:
    movzx ecx,byte [rdi]
    sub ecx,'0'
    cmp ecx,9
    ja .end
    mul r9
    jc argument_error
    add rax,rcx
    jc argument_error
    inc rdi
    jmp .loop
.end:
    ret
positive_arg:
    call decimal
    test rax,rax
    jz argument_error
    test rax,rax
    js argument_error
    cmp byte [rdi],0
    jne argument_error
    ret

choose_arch:
%macro ARCH_IS 2
    mov rdi,[arch_ptr]
    mov rcx,[arch_len]
    mov rsi,%1
    call slice_eq
    je %2
%endmacro
    ARCH_IS name_qwen35,.hybrid
    ARCH_IS name_moe,.hybrid
    ARCH_IS name_qwen3moe,.qwen3moe
    ARCH_IS name_llama,.llama
    ARCH_IS name_qwen3,.qwen3
    ARCH_IS name_qwen2,.known
    ret
.qwen3moe:
    mov qword [server_template],name_qwen3
    mov byte [multi_arch],1
    jmp .known
.llama:
    mov qword [server_template],tmpl_llama
    mov byte [is_llama],1
    jmp .known
.qwen3:
    mov qword [server_template],name_qwen3
    jmp .known
.hybrid:
    mov byte [hybrid],1
.known:
    mov byte [known_arch],1
    ret

; rdi/rcx slice vs ASCIIZ rsi, returns ZF (handles a prefix and embedded NUL).
slice_eq:
    xor edx,edx
.loop:
    cmp rdx,rcx
    je .end
    mov al,[rsi+rdx]
    test al,al
    jz .no
    cmp al,[rdi+rdx]
    jne .no
    inc rdx
    jmp .loop
.end:
    cmp byte [rsi+rdx],0
    ret
.no:
    or al,1
    ret

select_backend:
    cmp qword [backend],0
    jne .check
    mov r14,env_server
    mov r15,bin_server
    mov ebp,tree_server
    cmp dword [command],SERVE
    je .env
    cmp byte [known_arch],0
    je arch_error
    mov r14,env_dense
    mov r15,bin_dense
    mov ebp,tree_dense
    cmp byte [multi_arch],0
    je .chk_hybrid
    mov r14,env_multi
    mov r15,bin_multi
    mov ebp,tree_multi
    jmp .env
.chk_hybrid:
    cmp byte [hybrid],0
    je .env
    mov r14,env_hybrid
    mov r15,bin_hybrid
    mov ebp,tree_hybrid
.env:
    mov rdi,r14
    call str_len
    mov rbx,[environ]
    mov r8,rax
.env_loop:
    mov rdi,[rbx]
    test rdi,rdi
    jz .sibling
    mov rsi,r14
    mov rcx,r8
    repe cmpsb
    jne .next
    mov [backend],rdi
    mov byte [custom_backend],1
    jmp .check
.next:
    add rbx,8
    jmp .env_loop
.sibling:
    cmp byte [big_endian],0
    jne arch_error
    mov eax,89                      ; readlink
    mov edi,proc_exe
    mov esi,backend_path
    mov edx,4096
    syscall
    cmp rax,4096
    jae backend_error
    lea r12,[backend_path+rax]
.slash:
    cmp r12,backend_path
    jbe backend_error
    cmp byte [r12-1],'/'
    je .path
    dec r12
    jmp .slash
.path:
    mov rdi,r12
    mov rsi,r15
    call copy_z
    mov qword [backend],backend_path
    call executable
    test rax,rax
    jz .done
    test rbp,rbp
    jz backend_error
    mov rdi,r12
    mov rsi,rbp
    call copy_z
.check:
    call executable
    test rax,rax
    jnz backend_error
.done:
    cmp dword [command],SERVE
    je resolve_serve_engine
    ret

; In `llm-asm serve MODEL`, if the user did not specify --mock or --engine and
; a sibling GPU engine executable exists next to llm-asm (e.g. 00-engine/bin/),
; auto-wire `--engine <sibling> --engine-arg --serve-abi`.
resolve_serve_engine:
    cmp byte [known_arch],0
    je .ret
    ; Check if user already passed --mock or --engine in arg_tail
    xor ebx,ebx
.scan:
    cmp rbx,[tail_count]
    jae .find
    mov rdi,[arg_tail+rbx*8]
    mov rsi,arg_server_mock
    call str_eq
    test eax,eax
    jnz .ret
    mov rdi,[arg_tail+rbx*8]
    mov rsi,arg_server_engine
    call str_eq
    test eax,eax
    jnz .ret
    inc rbx
    jmp .scan
.find:
    mov r15,bin_dense
    cmp byte [hybrid],0
    je .chk_m
    mov r15,bin_hybrid
    jmp .try_sib
.chk_m:
    cmp byte [multi_arch],0
    je .try_sib
    mov r15,bin_multi
.try_sib:
    mov eax,89                      ; readlink(/proc/self/exe)
    mov edi,proc_exe
    mov esi,serve_engine_path
    mov edx,4096
    syscall
    cmp rax,4096
    jae .ret
    lea r12,[serve_engine_path+rax]
.sl:
    cmp r12,serve_engine_path
    jbe .ret
    cmp byte [r12-1],'/'
    je .copy
    dec r12
    jmp .sl
.copy:
    mov rdi,r12
    mov rsi,r15
    call copy_z
    mov eax,21                      ; access(X_OK)
    mov rdi,serve_engine_path
    mov esi,1
    syscall
    test rax,rax
    jnz .ret
    mov qword [serve_engine],serve_engine_path
.ret:
    ret
executable:
    mov eax,21                      ; access(X_OK)
    mov rdi,[backend]
    mov esi,1
    syscall
    ret
copy_z:
    lodsb
    stosb
    test al,al
    jnz copy_z
    ret

build_argv:
    mov edi,argvec
    mov rax,[backend]
    stosq
    cmp dword [command],SERVE
    jne .model
    mov eax,arg_server_model
    stosq
    mov rax,[model]
    stosq
    mov eax,arg_template
    stosq
    mov rax,[server_template]
    stosq
    cmp qword [serve_engine],0
    je .tail
    mov eax,arg_server_engine
    stosq
    mov rax,[serve_engine]
    stosq
    mov eax,arg_server_earg
    stosq
    mov eax,arg_serve_abi
    stosq
    jmp .tail
.model:
    mov eax,arg_m
    stosq
    mov rax,[model]
    stosq
    cmp byte [hybrid],0
    je .mode
    mov eax,arg_gpu                 ; phase 08 requires an explicit ordinal
    stosq
    mov eax,num0
    stosq
.mode:
    cmp dword [command],CHAT
    jne .bench
    cmp byte [tui_mode],0
    jne .replay
    mov eax,arg_chat
    stosq
    jmp .tail
.replay:
    ; The editor owns its role-formatted prompt and any interactive override.
    mov esi,arg_tail
    mov rcx,[tail_count]
    rep movsq
    mov eax,arg_raw
    stosq
    mov eax,arg_prompt
    stosq
    mov eax,transcript
    stosq
    cmp byte [temperature],0
    je .end
    mov eax,arg_temp
    stosq
    mov eax,temperature
    stosq
    jmp .end
.bench:
    cmp dword [command],BENCH
    jne .tail
    cmp byte [hybrid],0
    je .dense
    mov eax,arg_bench
    stosq
    jmp .tail
.dense:
    mov eax,arg_pp
    stosq
    mov eax,num128
    stosq
    mov eax,arg_tg
    stosq
    mov eax,num32
    stosq
.tail:
    mov esi,arg_tail
    mov rcx,[tail_count]
    rep movsq
.end:
    xor eax,eax
    stosq
    ret
exec_backend:
    mov rdi,[backend]
    mov esi,argvec
    mov rdx,[environ]
    mov eax,59
    syscall
backend_error:
    mov rsi,no_backend
    mov ebx,126
    jmp fatal
argument_error:
    mov rsi,bad_args
    mov ebx,2
    jmp fatal
arch_error:
    mov rsi,bad_arch
    jmp invalid
file_error:
    mov rsi,bad_file
    jmp invalid
gguf_error:
    mov rsi,bad_gguf
    jmp invalid
plan_error:
    mov rsi,bad_plan
invalid:
    mov ebx,1
fatal:
    mov edi,2
    call write_cstr
    mov edi,ebx
    jmp exit_code
success:
    xor edi,edi
exit_code:
    mov eax,231
    syscall

%include "gguf.inc"
%include "plan.inc"
%include "tui.inc"
