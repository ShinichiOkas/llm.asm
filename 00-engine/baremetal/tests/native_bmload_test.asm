; Host C-callable shim exposing load/sha256.inc, load/http_get.inc::hg_consume,
; and load/gguf_check.inc::gc_dense for automated unit tests (NIST SHA-256
; SHA-NI & scalar vectors, Content-Length/overflow refusal, two consecutive
; dense GGUF parses).
bits 64
default rel

global test_sha256_init_mode, test_sha256_run, test_hg_run, test_gc_dense_run
global hg_phase, hg_err, hg_off, hg_clen, hg_status, sha256_use_ni

%define TCPC_RANGES 16
%define GC_NO_Q35 1
%macro say 1
%endmacro
%include "net/tcp_layout.inc"
%define LOAD_FILES 1
%define PREFERRED_BASE 0x180000000
%include "constants.inc"
%include "gguf_consts.inc"
%include "nvrm_consts.inc"
%include "load/bm_model.inc"

section .text
image:
%include "load/sha256.inc"
%include "load/http_get.inc"
%include "load/gguf_check.inc"

; int test_sha256_init_mode(int force_scalar) -> returns active sha256_use_ni (0 or 1)
test_sha256_init_mode:
    push rbx
    call sha256_detect
    test edi,edi
    jz .done
    mov byte [sha256_use_ni],0
.done:
    movzx eax,byte [sha256_use_ni]
    pop rbx
    ret

; void test_sha256_run(const void *data /rdi/, uint64_t len /rsi/, uint8_t *out32 /rdx/)
test_sha256_run:
    push rbx
    push r12
    push r13
    push r14
    mov r12,rdi                         ; data
    mov r13,rsi                         ; total_len
    mov r14,rdx                         ; out32
    lea rdi,[sha256_ctx]
    call sha256_init
    mov rdx,r13
    shr rdx,6                           ; whole 64-byte blocks
    test rdx,rdx
    jz .tail
    lea rdi,[sha256_ctx]
    mov rsi,r12
    call sha256_blocks
    mov rax,r13
    and rax,-64
    add r12,rax
.tail:
    lea rdi,[sha256_ctx]
    mov rsi,r12
    mov rdx,r13
    and rdx,63
    mov rcx,r13
    mov r8,r14
    call sha256_final
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; int test_hg_run(const void *wire /rdi/, uint32_t len /esi/, void *dst /rdx/, uint64_t expect /rcx/)
; Resets hg_* state, feeds wire to hg_consume, returns eax (1 continue / 0 abort).
test_hg_run:
    mov [hg_dst],rdx
    mov [hg_expect],rcx
    mov qword [hg_off],0
    mov dword [hg_hdr_len],0
    mov dword [hg_status],0
    mov qword [hg_clen],-1
    mov byte [hg_phase],HG_HEADER
    mov byte [hg_err],0
    jmp hg_consume

; int test_gc_dense_run(const void *buf /rdi/, uint64_t size /rsi/)
test_gc_dense_run:
    jmp gc_dense

; Stubs needed by http_get.inc / gguf_check.inc (not exercised by these entry points)
tcpc_connect:
tcpc_send:
net_fmt_ip:
puts:
nl:
emit:
print_dec:
print_hex:
print_ms:
print_mbps:
print_digest:
sys_write_str:
sys_print_u64:
    xor eax,eax
    ret
sys_exit_group:
    ud2

section .rodata
k_hg_get: db 'GET /',0
k_hg_host: db ' HTTP/1.1',13,10,'Host: ',0
k_hg_tail: db 13,10,'Connection: close',13,10,13,10,0
k_hg_clen: db 'content-length:',0
k_gc_dense: db 'dense',0
k_gc_q35: db 'q35',0
k_gc_tensors: db '',0
k_gc_layers: db '',0
k_gc_dim: db '',0
k_gc_ffn: db '',0
k_gc_heads: db '',0
k_gc_kv: db '',0
k_gc_vocab: db '',0
k_gc_plan: db '',0
k_gc_bytes: db '',0
k_gc_tied: db '',0
k_gc_embt: db '',0
k_gc_qt: db '',0
k_gc_dataoff: db '',0
k_gc_databytes: db '',0
k_gc_maxend: db '',0
k_gc_largest: db '',0
k_gc_types: db '',0
k_gc_first: db '',0
k_gc_last: db '',0
%include "load/sha256_data.inc"

section .bss
%imacro reserve_align 1
    resb (-($-$$)) & (%1-1)
%endmacro
%include "load/load_bss.inc"
sha256_use_ni: resb 1
