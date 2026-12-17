%include "constants.inc"
extern tok_encode_bpe
global g_ctx
%define TEXT_CAP 262144
section .rodata
token_types_key: db 'tokenizer.ggml.token_type',0
tokens_key: db 'tokenizer.ggml.tokens',0
merges_key: db 'tokenizer.ggml.merges',0
im_start: db '<|im_start|>'
im_end: db '<|im_end|>'
think: db '<think>'
think_end: db '</think>'
tok_err: db 'Unsupported GGUF vocabulary or input length',10,0
align 4
%include "unicode.inc"
section .bss
g_ctx: resb CTX_SIZE
vstrings: resq 262144
vtable: resd 524288
mtable: resb 524288*16
byte_ids: resd 256
reverse_bytes: resb 512
merge_buf: resb 4096
text_ids: resd TEXT_CAP+32
classes: resb TEXT_CAP+1
offsets: resd TEXT_CAP+1
text_base: resq 1
nchar: resq 1
out_end: resq 1
vsize: resq 1
token_types: resq 1
tok_start: resd 1
tok_end: resd 1
tok_think: resd 1
tok_think_end: resd 1
section .text
bad_vocab:
    lea rdi,[tok_err]
    jmp fatal
; Address a vocabulary hash slot for the byte string RSI, length RDX.
; Return slot index in EAX and stored token id plus one in EDX.
vslot:
    mov eax,2166136261
    xor ecx,ecx
.hash:
    cmp rcx,rdx
    jae .probe
    movzx edi,byte [rsi+rcx]
    xor eax,edi
    imul eax,eax,16777619
    inc rcx
    jmp .hash
.probe:
    and eax,524287
    mov r8d,[vtable+rax*4]
    test r8d,r8d
    jz .done
    mov rdi,[vstrings+r8*8-8]
    cmp [rdi],rdx
    jne .next
    push rsi
    add rdi,8
    mov rcx,rdx
    repe cmpsb
    pop rsi
    je .done
.next:
    inc eax
    jmp .probe
.done:
    mov edx,r8d
    ret
vid:
    call vslot
    test edx,edx
    jz bad_vocab
    lea eax,[rdx-1]
    ret
tokenizer_init:
    lea rdi,[tokens_key]
    call gg_meta
    call string_array
    cmp r12,262144
    ja bad_vocab
    cmp qword [vocab],0
    je .size_ok
    cmp r12,[vocab]
    jne bad_vocab
.size_ok:
    mov [vsize],r12
    xor ebx,ebx
.vocab:
    mov [vstrings+rbx*8],r13
    mov rdx,[r13]
    lea rsi,[r13+8]
    lea r13,[rsi+rdx]
    call vslot
    test edx,edx
    jnz .already
    lea ecx,[rbx+1]
    mov [vtable+rax*4],ecx
.already:
    inc rbx
    cmp rbx,r12
    jb .vocab
    mov edi,mtable
    mov rcx,524288*2
    mov rax,-1
    rep stosq
    lea rdi,[merges_key]
    call gg_meta
    call string_array
    cmp r12,450000
    ja bad_vocab
    xor ebx,ebx
.merge:
    mov r15,[r13]
    cmp r15,4096
    ja bad_vocab
    lea rsi,[r13+8]
    mov rdi,rsi
    mov rcx,r15
    mov al,' '
    repne scasb
    jne bad_vocab
    mov r14,rdi
    mov rdx,rdi
    sub rdx,rsi
    dec rdx
    call vid
    shl rax,32
    push rax
    mov rsi,r14
    lea rdx,[r13+8+r15]
    sub rdx,rsi
    call vid
    pop r10
    or r10,rax
    push r10
    lea rsi,[r13+8]
    mov rcx,r14
    sub rcx,rsi
    dec rcx
    lea rdi,[merge_buf]
    rep movsb
    mov rsi,r14
    lea r13,[r13+8+r15]
    mov rcx,r13
    sub rcx,rsi
    rep movsb
    lea rdx,[r15-1]
    lea rsi,[merge_buf]
    call vid
    pop r10
    mov rdx,FIB_MULT_64
    imul rdx,r10
    shr rdx,HT_SHIFT
.probe:
    mov rcx,rdx
    shl rcx,4
    cmp dword [mtable+rcx+HT_RANK],-1
    je .insert
    inc edx
    and edx,524287
    jmp .probe
.insert:
    mov [mtable+rcx],r10
    mov [mtable+rcx+HT_RANK],ebx
    mov [mtable+rcx+HT_MERGED],eax
    inc rbx
    cmp rbx,r12
    jb .merge
    lea rdi,[token_types_key]
    call gg_meta
    test rax,rax
    jz bad_vocab
    cmp dword [rax],9
    jne bad_vocab
    cmp dword [rax+4],5
    jne bad_vocab
    mov rcx,[rax+8]
    cmp rcx,[vsize]
    jne bad_vocab
    add rax,16
    mov [token_types],rax
    xor ebx,ebx
    mov r12d,256
.bytes:
    mov eax,ebx
    cmp eax,33
    jb .remap
    cmp eax,126
    jbe .byte
    cmp eax,161
    jb .remap
    cmp eax,172
    jbe .byte
    cmp eax,174
    jae .byte
.remap:
    mov eax,r12d
    inc r12d
.byte:
    mov [reverse_bytes+rax],bl
    lea rsi,[merge_buf]
    mov edx,1
    cmp eax,128
    jb .ascii
    mov ecx,eax
    shr ecx,6
    or ecx,0xc0
    mov [rsi],cl
    and eax,63
    or eax,128
    mov edx,2
.ascii:
    mov [rsi+rdx-1],al
    call vid
    mov [byte_ids+rbx*4],eax
    inc ebx
    cmp ebx,256
    jb .bytes
    mov qword [g_ctx+CTX_B2T_PTR],byte_ids
    mov qword [g_ctx+CTX_HT_PTR],mtable
    mov qword [g_ctx+CTX_HT_MASK],524287
%macro SPECIAL_ID 3
    mov esi,%1
    mov edx,%2
    call vid
    mov [%3],eax
%endmacro
    SPECIAL_ID im_start,12,tok_start
    SPECIAL_ID im_end,10,tok_end
    SPECIAL_ID think,7,tok_think
    SPECIAL_ID think_end,8,tok_think_end
    ret
string_array:
    test rax,rax
    jz bad_vocab
    cmp dword [rax],9
    jne bad_vocab
    cmp dword [rax+4],8
    jne bad_vocab
    mov r12,[rax+8]
    test r12,r12
    jz bad_vocab
    lea r13,[rax+16]
    ret
; Decode one UTF-8 scalar. Input RSI/ RDX bound the byte range.
; Invalid sequences consume one byte, preserving the byte-level encoding.
utf8:
    movzx eax,byte [rsi]
    inc rsi
    cmp eax,128
    jb .ret
    mov edi,eax
    mov ecx,1
    and eax,31
    cmp edi,0xc2
    jb .invalid
    cmp edi,0xe0
    jb .more
    and eax,15
    inc ecx
    cmp edi,0xf0
    jb .more
    cmp edi,0xf4
    ja .invalid
    and eax,7
    inc ecx
.more:
    mov r9,rsi
.loop:
    cmp rsi,rdx
    jae .rewind
    movzx r8d,byte [rsi]
    xor r8d,128
    cmp r8d,63
    ja .rewind
    shl eax,6
    or eax,r8d
    inc rsi
    loop .loop
.ret:
    ret
.rewind:
    mov rsi,r9
.invalid:
    mov eax,0xfffd
    ret
; Encode RSI, RDX bytes to RDI (caller reserves one ID per byte).
encode_text:
    mov [text_base],rsi
    mov [out_end],rdi
    cmp rdx,TEXT_CAP
    ja bad_vocab
    add rdx,rsi
    xor ebx,ebx
.class:
    mov rax,rsi
    sub rax,[text_base]
    mov [offsets+rbx*4],eax
    cmp rsi,rdx
    jae .split
    call utf8
    shl eax,3
    or eax,7
    xor ecx,ecx
    mov edi,N_RANGES
.search:
    lea r8,[rcx+rdi]
    shr r8,1
    cmp r8,rcx
    je .found
    cmp [char_ranges+r8*4],eax
    cmovbe rcx,r8
    cmova rdi,r8
    jmp .search
.found:
    mov eax,[char_ranges+rcx*4]
    and eax,7
    mov [classes+rbx],al
    inc rbx
    jmp .class
.split:
    mov [nchar],rbx
    mov byte [classes+rbx],0
    xor r12d,r12d
.piece:
    cmp r12,[nchar]
    jae .done
    lea r13,[r12+1]
    mov rdx,[text_base]
    mov ecx,[offsets+r12*4]
    lea r14,[rdx+rcx]
    cmp byte [r14],39
    jne .word
    cmp r13,[nchar]
    jae .word
    movzx eax,byte [r14+1]
    or eax,32
    cmp al,'s'
    je .short
    cmp al,'t'
    je .short
    cmp al,'m'
    je .short
    cmp al,'d'
    je .short
    lea rcx,[r13+1]
    cmp rcx,[nchar]
    jae .word
    movzx eax,word [r14+1]
    or eax,0x2020
    cmp ax,'re'
    je .long
    cmp ax,'ve'
    je .long
    cmp ax,'ll'
    jne .word
.long:
    inc r13
.short:
    inc r13
    jmp .emit
.word:
    movzx eax,byte [classes+r12]
    cmp eax,3
    je .emit
    cmp eax,5
    je .whitespace
    movzx ecx,byte [classes+r13]
    dec ecx
    cmp ecx,1
    jbe .letters
    cmp eax,2
    jbe .emit
    cmp eax,6
    je .punct
    cmp byte [r14],32
    jne .whitespace
    cmp byte [classes+r13],6
    jne .whitespace
.punct:
    cmp byte [classes+r13],6
    jne .lineend
    inc r13
    jmp .punct
.lineend:
    cmp byte [classes+r13],5
    jne .emit
    inc r13
    jmp .lineend
.letters:
    inc r13
    movzx eax,byte [classes+r13]
    dec eax
    cmp eax,1
    jbe .letters
    jmp .emit
.whitespace:
    xor ecx,ecx
    mov r13,r12
.space_loop:
    movzx eax,byte [classes+r13]
    sub eax,4
    cmp eax,1
    ja .space_end
    inc r13
    cmp eax,1
    cmove rcx,r13
    jmp .space_loop
.space_end:
    test rcx,rcx
    jz .trailing
    mov r13,rcx
    jmp .emit
.trailing:
    cmp r13,[nchar]
    je .emit
    lea rcx,[r12+1]
    cmp r13,rcx
    jbe .emit
    dec r13
.emit:
    mov edi,[offsets+r12*4]
    mov esi,[offsets+r13*4]
    sub rsi,rdi
    add rdi,[text_base]
    mov rdx,[out_end]
    mov rcx,rsi
    call tok_encode_bpe
    shl rax,2
    add [out_end],rax
    mov r12,r13
    jmp .piece
.done:
    mov rdi,[out_end]
    ret
; Decode one token to stdout. Vocabulary symbols use the GPT byte mapping.
decode_token_piece:
    mov rax,[vstrings+rdi*8]
    lea rsi,[rax+8]
    mov rdx,[rax]
    cmp rdx,4096
    ja bad_vocab
    add rdx,rsi
    xor ebx,ebx
.loop:
    cmp rsi,rdx
    jae .done
    call utf8
    cmp eax,511
    ja bad_vocab
    mov al,[reverse_bytes+rax]
    mov [merge_buf+rbx],al
    inc ebx
    jmp .loop
.done:
    lea rsi,[merge_buf]
    mov rdx,rbx
    ret
write_token:
    call decode_token_piece
    mov edi,1
    jmp sys_write_all

section .bss
raw_cursor: resq 1
raw_start: resq 1
raw_end: resq 1
raw_out: resq 1
raw_id: resd 1
section .text
; Tokenize an explicitly formatted raw ChatML string. Chat user messages use
; encode_text directly, so literal role markers there stay ordinary text.
encode_raw:
    mov [raw_cursor],rsi
    mov [raw_start],rsi
    add rdx,rsi
    mov [raw_end],rdx
    mov [raw_out],rdi
.scan:
    mov rsi,[raw_cursor]
    cmp rsi,[raw_end]
    jae .tail
    inc qword [raw_cursor]
    cmp byte [rsi],'<'
    jne .scan
    mov rdi,rsi
    mov rcx,[raw_end]
    sub rcx,rsi
    mov eax,256
    cmp rcx,rax
    cmova rcx,rax
    mov al,'>'
    repne scasb
    jne .scan
    mov rdx,rdi
    sub rdx,rsi
    push rdi
    push rsi
    call vslot
    pop rsi
    pop rdi
    test edx,edx
    jz .scan
    dec edx
    cmp edx,[tok_think]
    je .marker
    cmp edx,[tok_think_end]
    je .marker
    mov rcx,[token_types]
    mov ecx,[rcx+rdx*4]
    sub ecx,3
    cmp ecx,1
    ja .scan
.marker:
    mov [raw_id],edx
    mov [raw_cursor],rdi
    mov rdx,rsi
    mov rsi,[raw_start]
    sub rdx,rsi
    mov rdi,[raw_out]
    call encode_text
    mov eax,[raw_id]
    stosd
    mov [raw_out],rdi
    mov rax,[raw_cursor]
    mov [raw_start],rax
    jmp .scan
.tail:
    mov rsi,[raw_start]
    mov rdx,[raw_end]
    sub rdx,rsi
    mov rdi,[raw_out]
    jmp encode_text
