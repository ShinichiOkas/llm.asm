; ============================================================================
; load/http_get.inc - GET one file over net/tcp_client.inc into memory.
;
; hg_start(rdi = path zstr without the leading '/', rsi = destination,
;          rdx = expected bytes, ecx = server IP NBO, r8d = server port)
;     -> eax = 0 request sent / HG_E* error. Then the caller runs tcpc_pump
;        until [hg_phase] is HG_DONE or HG_FAIL ([hg_err] says why).
; The response must be 200 with Content-Length equal to the expected size;
; the body is copied straight to the destination as segments arrive.
; ============================================================================

%define HG_HEADER   0
%define HG_BODY     1
%define HG_DONE     2
%define HG_FAIL     3
%define HG_HDR_CAP  4096

%define HG_E_CONNECT  1
%define HG_E_SEND     2
%define HG_E_STATUS   3
%define HG_E_LENGTH   4
%define HG_E_OVERFLOW 5
%define HG_E_HEADER   6
%define HG_E_STALL    7
%define HG_E_RESET    8
%define HG_E_ABORT    9
%define HG_E_EARLY    10

hg_start:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov [hg_dst],rsi
    mov [hg_expect],rdx
    mov [hg_srv_ip],ecx
    mov [hg_srv_port],r8d
    mov qword [hg_off],0
    mov dword [hg_hdr_len],0
    mov dword [hg_status],0
    mov qword [hg_clen],-1
    mov byte [hg_phase],HG_HEADER
    mov byte [hg_err],0
    ; request: GET /<path> HTTP/1.1, Host: <ip>:<port>, Connection: close
    lea rdi,[hg_req]
    lea rsi,[k_hg_get]
    call hg_cat
    mov rsi,r12
    call hg_cat
    lea rsi,[k_hg_host]
    call hg_cat
    mov esi,[hg_srv_ip]
    call net_fmt_ip
    mov rdi,rax                         ; -> its NUL
    mov byte [rdi],':'
    inc rdi
    mov eax,[hg_srv_port]
    call hg_fmt_dec
    lea rsi,[k_hg_tail]
    call hg_cat
    lea rbx,[hg_req]
    sub rdi,rbx
    mov r13d,edi                        ; request length
    mov edi,[hg_srv_ip]
    mov esi,[hg_srv_port]
    lea rax,[hg_place]
    mov [tcpc_place],rax
    lea rax,[hg_skip]
    mov [tcpc_skip],rax
    lea rdx,[hg_consume]
    call tcpc_connect
    test eax,eax
    mov eax,HG_E_CONNECT
    jz .ret
    lea rdi,[hg_req]
    mov esi,r13d
    call tcpc_send
    test eax,eax
    mov eax,HG_E_SEND
    jz .ret
    xor eax,eax
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; hg_cat(rdi = dst, rsi = zstr) -> rdi advanced past the copy (no NUL)
hg_cat:
    mov al,[rsi]
    test al,al
    jz .ret
    mov [rdi],al
    inc rsi
    inc rdi
    jmp hg_cat
.ret:
    ret

; hg_fmt_dec(rdi = dst, eax = value) -> rdi advanced
hg_fmt_dec:
    push rbx
    push rdx
    mov ebx,10
    xor ecx,ecx
.div:
    xor edx,edx
    div ebx
    push rdx
    inc ecx
    test eax,eax
    jnz .div
.emit:
    pop rax
    add al,'0'
    mov [rdi],al
    inc rdi
    loop .emit
    pop rdx
    pop rbx
    ret

; hg_consume(rdi = data, esi = len) -> eax = 1 continue / 0 abort
hg_consume:
    push rbx
    push r12
    mov r12,rdi
    mov ebx,esi
    cmp byte [hg_phase],HG_BODY
    je .body
    cmp byte [hg_phase],HG_HEADER
    jne .refuse
.hdr_byte:
    test ebx,ebx
    jz .ok
    mov ecx,[hg_hdr_len]
    cmp ecx,HG_HDR_CAP
    jae .too_long
    mov al,[r12]
    lea rdx,[hg_hdr]
    mov [rdx+rcx],al
    inc ecx
    mov [hg_hdr_len],ecx
    inc r12
    dec ebx
    cmp ecx,4
    jb .hdr_byte
    cmp dword [rdx+rcx-4],0x0a0d0a0d    ; CR LF CR LF
    jne .hdr_byte
    call hg_parse_header
    test eax,eax
    jz .refuse_err
    mov byte [hg_phase],HG_BODY
.body:
    test ebx,ebx
    jz .ok
    mov rax,[hg_off]
    mov rcx,rbx
    add rcx,rax
    cmp rcx,[hg_expect]
    ja .overflow
    mov rdi,[hg_dst]
    add rdi,rax
    mov rsi,r12
    mov ecx,ebx
    rep movsb
    add [hg_off],rbx
    mov rax,[hg_off]
    cmp rax,[hg_expect]
    jne .ok
    mov byte [hg_phase],HG_DONE
.ok:
    mov eax,1
    pop r12
    pop rbx
    ret
.too_long:
    mov byte [hg_err],HG_E_HEADER
    jmp .refuse_err
.overflow:
    mov byte [hg_err],HG_E_OVERFLOW
.refuse_err:
    mov byte [hg_phase],HG_FAIL
.refuse:
    xor eax,eax
    pop r12
    pop rbx
    ret

; hg_place(rdi = stream offset, rsi = data, edx = len) -> eax = 1 stored.
; Body bytes only: body offset = stream offset - header length.
hg_place:
    cmp byte [hg_phase],HG_BODY
    jne .no
    mov eax,[hg_hdr_len]
    sub rdi,rax
    jb .no
    mov eax,edx
    lea rcx,[rdi+rax]
    cmp rcx,[hg_expect]
    ja .no
    add rdi,[hg_dst]
    mov ecx,edx
    rep movsb
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; hg_skip(rdi = bytes): placed body bytes that are now in order.
hg_skip:
    add [hg_off],rdi
    mov rax,[hg_off]
    cmp rax,[hg_expect]
    jb .ret
    mov byte [hg_phase],HG_DONE
    je .ret
    mov byte [hg_err],HG_E_OVERFLOW
    mov byte [hg_phase],HG_FAIL
.ret:
    ret

; hg_parse_header: status 200 and Content-Length == expected -> eax = 1.
hg_parse_header:
    lea rsi,[hg_hdr]
    mov ecx,[hg_hdr_len]
    lea r8,[rsi+rcx]                    ; end
    cmp dword [rsi],'HTTP'
    jne .bad_status
    cmp ecx,12
    jb .bad_status
    xor eax,eax                         ; three status digits at +9
    xor edx,edx
.st:
    movzx r9d,byte [rsi+9+rdx]
    sub r9d,'0'
    cmp r9d,9
    ja .bad_status
    imul eax,eax,10
    add eax,r9d
    inc edx
    cmp edx,3
    jb .st
    mov [hg_status],eax
    cmp eax,200
    jne .bad_status
.line:                                  ; rsi -> start of a line
    cmp rsi,r8
    jae .no_length
    lea rdi,[k_hg_clen]
    mov rdx,rsi
.cmp:
    mov al,[rdi]
    test al,al
    jz .value
    cmp rdx,r8
    jae .no_length
    mov r9b,[rdx]
    cmp r9b,'A'
    jb .cmp_lc
    cmp r9b,'Z'
    ja .cmp_lc
    or r9b,0x20
.cmp_lc:
    cmp r9b,al
    jne .skip_line
    inc rdi
    inc rdx
    jmp .cmp
.skip_line:
    cmp rsi,r8
    jae .no_length
    cmp byte [rsi],10
    lea rsi,[rsi+1]
    jne .skip_line
    jmp .line
.value:
    cmp rdx,r8
    jae .no_length
    cmp byte [rdx],' '
    jne .digits
    inc rdx
    jmp .value
.digits:
    xor eax,eax
    xor ecx,ecx
.dig:
    cmp rdx,r8
    jae .got
    movzx r9d,byte [rdx]
    sub r9d,'0'
    cmp r9d,9
    ja .got
    mov r10,0x1999999999999999          ; floor((2^64 - 1) / 10)
    cmp rax,r10
    ja .no_length
    imul rax,rax,10
    add rax,r9
    jc .no_length
    inc rdx
    inc ecx
    jmp .dig
.got:
    test ecx,ecx
    jz .no_length
    mov [hg_clen],rax
    cmp rax,[hg_expect]
    jne .no_length
    mov eax,1
    ret
.bad_status:
    mov byte [hg_err],HG_E_STATUS
    xor eax,eax
    ret
.no_length:
    mov byte [hg_err],HG_E_LENGTH
    xor eax,eax
    ret
