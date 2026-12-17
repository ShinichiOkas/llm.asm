; IEEE CRC32 of RCX bytes at RSI, returned in EAX. The four tables fold
; four input bytes at a time without an ISA extension or a library.
crc32:
    lea r8,[.table]
    mov eax,-1
    cmp rcx,4
    jb .tail
.word:
    xor eax,[rsi]
    movzx r10d,al
    movzx edx,ah
    shr eax,16
    movzx r9d,al
    shr eax,8
    mov eax,[r8+rax*4]
    xor eax,[r8+r9*4+1024]
    xor eax,[r8+rdx*4+2048]
    xor eax,[r8+r10*4+3072]
    add rsi,4
    sub rcx,4
    cmp rcx,4
    jae .word
.tail:
    test rcx,rcx
    jz .done
.byte:
    movzx edx,byte [rsi]
    inc rsi
    xor dl,al
    shr eax,8
    xor eax,[r8+rdx*4]
    dec rcx
    jnz .byte
.done:
    not eax
    ret

align 4, db 0
.table:
%assign slice 0
%rep 4
    %assign i 0
    %rep 256
        %assign v i
        %rep 8*(slice+1)
            %assign v (v >> 1) ^ ((-(v & 1)) & 0xedb88320)
        %endrep
        dd v
        %assign i i+1
    %endrep
    %assign slice slice+1
%endrep
