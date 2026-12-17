; ============================================================================
; net/http_openai.inc - Pure x86-64 NASM HTTP/1.1 + OpenAI SSE Server
;
; Endpoints served directly from x86-64 Ring 0 on TCP port 8080:
;   OPTIONS *                 -> 204 No Content
;   GET / or /index.html      -> 200 OK embedded dark-mode llm.asm Web Chat UI
;   GET /health               -> 200 OK liveness JSON
;   GET /v1/models            -> 200 OK OpenAI model list JSON
;   GET /screenshot           -> 200 OK the screen as a 32-bit BMP
;   POST /v1/chat/completions -> OpenAI Chat Completions (stream: true SSE
;                                token-by-token OR stream: false JSON)
; ============================================================================

%define HTTP_MAX_MSGS       64
%define HTTP_MSG_ENTRY_SZ   24          ; { dq role; dq text_ptr; dq text_len; }
%define HTTP_MSG_TEXT_CAP   16384
%define HTTP_GEN_BUF_CAP    32768
%define HTTP_RESP_BUF_CAP   65536
%define HTTP_SSE_BUF_CAP    2048
%define HTTP_STOP_MAX       4           ; "stop" sequences per request (OpenAI's limit)
%define HTTP_STOP_CAP       64          ; each up to 63 bytes
%define HTTP_TR_PRE_LEN     16          ; strlen("<tool_response>\n")

; Request struct passed to bm_http_generate(rdi=req, rsi=out_stats):
%define HREQ_MSGS_PTR       0
%define HREQ_MSG_COUNT      8
%define HREQ_MAX_TOKENS     16
%define HREQ_STREAM_CB      24
%define HREQ_CB_CTX         32
; Sampling for this request only; fields the caller left out keep the console's setting.
%define HREQ_TEMP_MILLI     40          ; dd temperature * 1000, -1 = not given
%define HREQ_TOP_P_MILLI    44          ; dd top_p * 1000, -1 = not given
%define HREQ_TOP_K          48          ; dd top_k, 0 = not given
%define HREQ_SEED_SET       52          ; dd 1 = HREQ_SEED given
%define HREQ_SEED           56          ; dq seed

; Output stats struct filled by bm_http_generate:
%define HSTAT_PROMPT_TOKS   0
%define HSTAT_COMP_TOKS     8
%define HSTAT_TPS10         16
%define HSTAT_FINISH        24          ; 0="stop", 1="length", 2="abort", 4="tool_calls"

; ----------------------------------------------------------------------------
; http_register_engine(rdi = bm_http_generate_fn_ptr)
; ----------------------------------------------------------------------------
http_register_engine:
    mov [http_gen_fn],rdi
    ret

; ----------------------------------------------------------------------------
; http_set_model_name(rdi = NUL-terminated model name string)
; ----------------------------------------------------------------------------
http_set_model_name:
    mov [http_model_name],rdi
    ret

; ----------------------------------------------------------------------------
; http_model_ptr -> rsi = NUL-terminated model name string
; Priority: http_model_name, else llm_info_cur (QWEN35_ENGINE), else k_models_def.
; ----------------------------------------------------------------------------
http_model_ptr:
    mov rsi,[http_model_name]
    test rsi,rsi
    jnz .done
%ifdef QWEN35_ENGINE
    mov rsi,[llm_info_cur+LLM_INFO_NAME_PTR]
    test rsi,rsi
    jnz .done
%endif
    lea rsi,[k_models_def]
.done:
    ret

; ----------------------------------------------------------------------------
; Buffer append helpers (all bounds-checked against r14 = dst_end):
;   rdi = cursor, r14 = dst_end -> returns updated rdi
; ----------------------------------------------------------------------------
http_buf_puts:
    push rsi
.lp:
    mov al,[rsi]
    test al,al
    jz .done
    cmp rdi,r14
    jae .done
    mov [rdi],al
    inc rdi
    inc rsi
    jmp .lp
.done:
    pop rsi
    ret

http_buf_putn:
    push rcx
    push rsi
    mov rcx,r14
    sub rcx,rdi
    jbe .done
    cmp rdx,rcx
    cmova rdx,rcx
    mov rcx,rdx
    rep movsb
.done:
    pop rsi
    pop rcx
    ret

http_buf_u64:
    push rbx
    push rcx
    push rdx
    sub rsp,32
    lea rbx,[rsp+31]
    mov byte [rbx],0
    test rax,rax
    jnz .div
    dec rbx
    mov byte [rbx],'0'
    jmp .emit
.div:
    test rax,rax
    jz .emit
    xor edx,edx
    mov ecx,10
    div rcx
    add dl,'0'
    dec rbx
    mov [rbx],dl
    jmp .div
.emit:
    mov rsi,rbx
    call http_buf_puts
    add rsp,32
    pop rdx
    pop rcx
    pop rbx
    ret

http_buf_fixed1:
    push rbx
    push rcx
    push rdx
    xor edx,edx
    mov ecx,10
    div rcx                             ; rax=int, rdx=tenths
    mov rbx,rdx
    call http_buf_u64
    cmp rdi,r14
    jae .done
    mov byte [rdi],'.'
    inc rdi
    cmp rdi,r14
    jae .done
    add bl,'0'
    mov [rdi],bl
    inc rdi
.done:
    pop rdx
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; json_escape_append(rdi=dst, r14=dst_end, rsi=src, rdx=src_len) -> rdi
; Escapes ", \, \n, \r, \t, and control bytes < 0x20 as \u00XX.
; ----------------------------------------------------------------------------
json_escape_append:
    push rbx
    push rcx
    push rsi
    push rdx
    mov rcx,rdx
.lp:
    test rcx,rcx
    jz .done
    movzx eax,byte [rsi]
    inc rsi
    dec rcx
    cmp al,'"'
    je .esc_q
    cmp al,'\'
    je .esc_bs
    cmp al,10
    je .esc_n
    cmp al,13
    je .esc_r
    cmp al,9
    je .esc_t
    cmp al,32
    jb .esc_u
    cmp al,0xc0                         ; UTF-8 lead byte: check whole codepoint fits
    jb .raw_one
    mov ebx,2
    cmp al,0xe0
    jb .utf8_chk
    mov ebx,3
    cmp al,0xf0
    jb .utf8_chk
    mov ebx,4
.utf8_chk:
    lea rdx,[rdi+rbx]
    cmp rdx,r14
    ja .trunc
    mov [rdi],al
    inc rdi
    jmp .lp
.raw_one:
    cmp rdi,r14
    jae .trunc
    mov [rdi],al
    inc rdi
    jmp .lp
.esc_q:
    mov bl,'"'
    jmp .two
.esc_bs:
    mov bl,'\'
    jmp .two
.esc_n:
    mov bl,'n'
    jmp .two
.esc_r:
    mov bl,'r'
    jmp .two
.esc_t:
    mov bl,'t'
.two:
    lea rax,[rdi+2]
    cmp rax,r14
    ja .trunc
    mov byte [rdi],'\'
    mov [rdi+1],bl
    add rdi,2
    jmp .lp
.esc_u:
    lea rbx,[rdi+6]
    cmp rbx,r14
    ja .trunc
    mov dword [rdi],'\u00'              ; little-endian: '\','u','0','0'
    mov edx,eax
    shr edx,4
    and edx,0xf
    add dl,'0'
    cmp dl,'9'
    jbe .h1
    add dl,39                           ; lowercase a-f
.h1:
    mov [rdi+4],dl
    and eax,0xf
    add al,'0'
    cmp al,'9'
    jbe .h2
    add al,39
.h2:
    mov [rdi+5],al
    add rdi,6
    jmp .lp
.done:
    xor eax,eax
    pop rdx
    pop rsi
    pop rcx
    pop rbx
    ret
.trunc:
    mov eax,1
    pop rdx
    pop rsi
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_send_simple(rdi=tcb, rsi=status_line, rdx=content_type,
;                  rcx=body_ptr, r8d=body_len)
; Sends HTTP/1.1 response with Content-Length + Connection: close.
; ----------------------------------------------------------------------------
http_send_simple:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi                         ; tcb
    mov r12,rcx                         ; body_ptr
    mov r13d,r8d                        ; body_len

    lea rdi,[http_hdr_buf]
    lea r14,[rdi+1020]
    ; Status line (e.g. "HTTP/1.1 200 OK\r\n")
    call http_buf_puts
    ; Content-Type header
    lea rsi,[k_http_ct_hdr]
    call http_buf_puts
    mov rsi,rdx
    call http_buf_puts
    lea rsi,[k_http_crlf]
    call http_buf_puts
    ; Connection: close + Content-Length
    lea rsi,[k_http_close_cl]
    call http_buf_puts
    mov eax,r13d
    call http_buf_u64
    lea rsi,[k_http_hdr_end]
    call http_buf_puts

    ; Send headers
    lea rsi,[http_hdr_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov rdi,rbx
    call tcp_send
    test eax,eax
    jz .done
    ; Send body if any
    test r13d,r13d
    jz .done
    mov rdi,rbx
    mov rsi,r12
    mov edx,r13d
    call tcp_send
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

%ifdef HTTP_HAS_FB
; ----------------------------------------------------------------------------
; http_send_screenshot(rdi=tcb) -> eax = 1 sent / 0 no screen or connection lost
; Sends the framebuffer as a top-down 32-bit BI_RGB (B,G,R,0) BMP: a 54-byte
; header then pixel rows. Direct-copies when GOP is already BGRX (pixel_format=1
; or matching bitmasks); otherwise normalizes RGBX (pixel_format=0) or arbitrary
; PixelBitMask (pixel_format=2) chunks through http_hdr_buf.
; ----------------------------------------------------------------------------
http_send_screenshot:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    cmp qword [fb],0
    je .fail
    mov r12d,[width]
    mov r13d,[height]
    test r12d,r12d
    jz .fail
    test r13d,r13d
    jz .fail
    cmp r12d,16384
    ja .fail
    cmp r13d,16384
    ja .fail
    mov eax,[stride]
    cmp eax,r12d
    jb .fail
    imul rax,r13
    shl rax,2                           ; stride * height * 4 bytes touched
    cmp qword [fb_size],0
    je .fb_ok
    cmp rax,[fb_size]
    ja .fail
.fb_ok:
    mov eax,[pixel_format]
    cmp eax,2
    ja .fail
    mov r15,r12
    imul r15,r13
    shl r15,2                           ; pixel bytes (<= 16384*16384*4 = 1 GiB)

    lea rdi,[http_hdr_buf]
    lea r14,[rdi+900]
    lea rsi,[k_http_200]
    call http_buf_puts
    lea rsi,[k_http_ct_hdr]
    call http_buf_puts
    lea rsi,[k_ct_bmp]
    call http_buf_puts
    lea rsi,[k_http_crlf]
    call http_buf_puts
    lea rsi,[k_http_close_cl]
    call http_buf_puts
    lea eax,[r15+54]
    call http_buf_u64
    lea rsi,[k_http_hdr_end]
    call http_buf_puts
    ; BITMAPFILEHEADER (14) + BITMAPINFOHEADER (40)
    mov word [rdi],'BM'
    lea eax,[r15+54]
    mov [rdi+2],eax                     ; file size
    mov dword [rdi+6],0
    mov dword [rdi+10],54               ; pixel data offset
    mov dword [rdi+14],40               ; info header size
    mov [rdi+18],r12d                   ; width
    mov eax,r13d
    neg eax
    mov [rdi+22],eax                    ; -height: rows run top to bottom
    mov dword [rdi+26],1 | (32<<16)     ; 1 plane, 32 bits per pixel
    mov dword [rdi+30],0                ; BI_RGB
    mov [rdi+34],r15d                   ; image size
    mov dword [rdi+38],2835             ; 72 dpi
    mov dword [rdi+42],2835
    mov qword [rdi+46],0                ; no palette
    add rdi,54
    lea rsi,[http_hdr_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov rdi,rbx
    call tcp_send
    test eax,eax
    jz .done

    ; Direct copy for BGRX (pixel_format=1 or BitMask matching B,G,R,x);
    ; normalize RGBX (pixel_format=0) and other BitMask modes to BGRX.
    mov r14,[fb]
    mov eax,[pixel_format]
    cmp eax,1
    je .direct
    cmp eax,2
    jne .conv_rows
    cmp dword [masks],0x00ff0000
    jne .conv_rows
    cmp dword [masks+4],0x0000ff00
    jne .conv_rows
    cmp dword [masks+8],0x000000ff
    jne .conv_rows
.direct:
    cmp r12d,[stride]
    jne .rows
    mov rdi,rbx                         ; no padding between rows: one send
    mov rsi,r14
    mov edx,r15d
    call tcp_send
    jmp .done
.rows:
    mov rdi,rbx
    mov rsi,r14
    lea edx,[r12d*4]
    call tcp_send
    test eax,eax
    jz .done
    mov eax,[stride]
    lea r14,[r14+rax*4]
    dec r13d
    jnz .rows
    mov eax,1
    jmp .done

.conv_rows:
    mov rbp,r14                         ; current pixel ptr in row
    mov r15d,r12d                       ; pixels remaining in row
.conv_chunk:
    mov eax,256                         ; 256 pixels = 1024 B (http_hdr_buf)
    cmp r15d,eax
    cmovb eax,r15d
    push rax
    mov r9d,eax
    lea r10,[http_hdr_buf]
    cmp dword [pixel_format],0
    jne .conv_mask_lp
.conv_rgbx_lp:
    mov eax,[rbp]                       ; 0xXXBBGGRR (bytes R,G,B,X)
    mov edx,eax
    and eax,0x0000ff00                  ; keep G
    movzx ecx,dl                        ; R
    shl ecx,16
    or eax,ecx
    shr edx,16
    movzx edx,dl                        ; B
    or eax,edx                          ; 0x00RRGGBB (bytes B,G,R,0)
    mov [r10],eax
    add rbp,4
    add r10,4
    dec r9d
    jnz .conv_rgbx_lp
    jmp .conv_send
.conv_mask_lp:
    mov edi,[rbp]
    mov esi,[masks]
    call .chan8                         ; R
    mov r11d,eax
    shl r11d,16
    mov esi,[masks+4]
    call .chan8                         ; G
    shl eax,8
    or r11d,eax
    mov esi,[masks+8]
    call .chan8                         ; B
    or r11d,eax
    mov [r10],r11d
    add rbp,4
    add r10,4
    dec r9d
    jnz .conv_mask_lp
.conv_send:
    pop rax
    sub r15d,eax
    mov edx,eax
    shl edx,2
    mov rdi,rbx
    lea rsi,[http_hdr_buf]
    call tcp_send
    test eax,eax
    jz .done
    test r15d,r15d
    jnz .conv_chunk
    mov eax,[stride]
    lea r14,[r14+rax*4]
    dec r13d
    jnz .conv_rows
    mov eax,1
    jmp .done

.chan8:                                 ; edi=pixel, esi=mask -> eax=0..255 (clobbers rcx,rdx,r8)
    xor eax,eax
    test esi,esi
    jz .chan8_ret
    bsf ecx,esi
    mov eax,edi
    and eax,esi
    shr eax,cl
    mov r8d,esi
    shr r8d,cl
    cmp r8d,255
    je .chan8_ret
    imul rax,255
    xor edx,edx
    div r8
.chan8_ret:
    ret
.fail:
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
%endif

; ----------------------------------------------------------------------------
; Case-insensitive ASCII prefix match: http_istarts(rdi=hay, rsi=needle, ecx=len)
; Returns eax = 1 match / 0 mismatch.
; ----------------------------------------------------------------------------
http_istarts:
    push rdi
    push rsi
    push rcx
.lp:
    test ecx,ecx
    jz .ok
    movzx eax,byte [rdi]
    movzx edx,byte [rsi]
    cmp al,'A'
    jb .n1
    cmp al,'Z'
    ja .n1
    or al,32
.n1:
    cmp dl,'A'
    jb .n2
    cmp dl,'Z'
    ja .n2
    or dl,32
.n2:
    cmp al,dl
    jne .no
    inc rdi
    inc rsi
    dec ecx
    jmp .lp
.ok:
    mov eax,1
    pop rcx
    pop rsi
    pop rdi
    ret
.no:
    xor eax,eax
    pop rcx
    pop rsi
    pop rdi
    ret

; Exact ASCII string match against bounded slice:
; http_slice_eq(rdi=slice, esi=slice_len, rdx=zstr) -> eax = 1 / 0
http_slice_eq:
    push rdi
    push rdx
    xor ecx,ecx
.lp:
    mov al,[rdx+rcx]
    test al,al
    jz .end_z
    cmp ecx,esi
    jae .no
    cmp [rdi+rcx],al
    jne .no
    inc ecx
    jmp .lp
.end_z:
    cmp ecx,esi
    jne .no
    mov eax,1
    pop rdx
    pop rdi
    ret
.no:
    xor eax,eax
    pop rdx
    pop rdi
    ret

; ----------------------------------------------------------------------------
; JSON Parser Helpers (bounds-checked against r15 = json_end)
; ----------------------------------------------------------------------------
json_skip_ws:
.lp:
    cmp rsi,r15
    jae .done
    mov al,[rsi]
    cmp al,' '
    je .adv
    cmp al,9
    je .adv
    cmp al,10
    je .adv
    cmp al,13
    je .adv
.done:
    ret
.adv:
    inc rsi
    jmp .lp

; Parse 4 hex digits at [rsi..rsi+4) -> eax = u16 (or -1), advances rsi by 4
json_hex4:
    lea rax,[rsi+4]
    cmp rax,r15
    ja .bad
    xor eax,eax
    mov ecx,4
.lp:
    shl eax,4
    movzx edx,byte [rsi]
    inc rsi
    cmp dl,'0'
    jb .bad
    cmp dl,'9'
    jbe .dig
    or dl,32
    cmp dl,'a'
    jb .bad
    cmp dl,'f'
    ja .bad
    sub dl,'a'-10
    jmp .add
.dig:
    sub dl,'0'
.add:
    or eax,edx
    dec ecx
    jnz .lp
    ret
.bad:
    mov eax,-1
    ret

; json_parse_string(rsi=at_quote, r15=end, rdi=dst_or_0, rdx=dst_cap)
; -> rsi = byte after closing '"', rax = written_len (or -1 on syntax error)
json_parse_string:
    push rbx
    push r12
    push r13
    cmp rsi,r15
    jae .err
    cmp byte [rsi],'"'
    jne .err
    inc rsi
    mov r12,rdi                         ; dst (0 = skip mode)
    xor r13d,r13d                       ; written_len
    mov rbx,rdx                         ; dst_cap
    mov byte [http_json_trunc],0

.lp:
    cmp rsi,r15
    jae .err
    movzx eax,byte [rsi]
    inc rsi
    cmp al,'"'
    je .ok
    cmp al,'\'
    je .esc
    jmp .emit_byte

.esc:
    cmp rsi,r15
    jae .err
    movzx eax,byte [rsi]
    inc rsi
    cmp al,'"'
    je .emit_byte
    cmp al,'\'
    je .emit_byte
    cmp al,'/'
    je .emit_byte
    cmp al,'n'
    je .ch_n
    cmp al,'r'
    je .ch_r
    cmp al,'t'
    je .ch_t
    cmp al,'b'
    je .ch_b
    cmp al,'f'
    je .ch_f
    cmp al,'u'
    je .ch_u
    jmp .emit_byte
.ch_n:
    mov al,10
    jmp .emit_byte
.ch_r:
    mov al,13
    jmp .emit_byte
.ch_t:
    mov al,9
    jmp .emit_byte
.ch_b:
    mov al,8
    jmp .emit_byte
.ch_f:
    mov al,12
    jmp .emit_byte
.ch_u:
    call json_hex4
    cmp eax,-1
    je .err
    ; UTF-16 surrogate pair (\uD800..\uDBFF + \uDC00..\uDFFF) -> 4-byte UTF-8
    cmp eax,0xd800
    jb .u_bmp
    cmp eax,0xdbff
    ja .u_bmp
    lea rdx,[rsi+6]
    cmp rdx,r15
    ja .u_bmp
    cmp byte [rsi],'\'
    jne .u_bmp
    cmp byte [rsi+1],'u'
    jne .u_bmp
    push rsi
    push rax
    add rsi,2
    call json_hex4
    cmp eax,0xdc00
    jb .u_not_pair
    cmp eax,0xdfff
    ja .u_not_pair
    pop rdx
    add rsp,8
    sub edx,0xd800
    shl edx,10
    sub eax,0xdc00
    or eax,edx
    add eax,0x10000
    mov edx,eax
    shr edx,18
    or edx,0xf0
    call .put_dl
    mov edx,eax
    shr edx,12
    and edx,0x3f
    or edx,0x80
    call .put_dl
    mov edx,eax
    shr edx,6
    and edx,0x3f
    or edx,0x80
    call .put_dl
    mov edx,eax
    and edx,0x3f
    or edx,0x80
    call .put_dl
    jmp .lp
.u_not_pair:
    pop rax
    pop rsi
.u_bmp:
    ; Encode BMP scalar eax as UTF-8 (1, 2, or 3 bytes)
    cmp eax,0x80
    jb .emit_byte
    cmp eax,0x800
    jb .u2
    ; 3-byte UTF-8: 1110xxxx 10xxxxxx 10xxxxxx
    mov edx,eax
    shr edx,12
    or edx,0xe0
    call .put_dl
    mov edx,eax
    shr edx,6
    and edx,0x3f
    or edx,0x80
    call .put_dl
    mov edx,eax
    and edx,0x3f
    or edx,0x80
    call .put_dl
    jmp .lp
.u2:
    mov edx,eax
    shr edx,6
    or edx,0xc0
    call .put_dl
    mov edx,eax
    and edx,0x3f
    or edx,0x80
    call .put_dl
    jmp .lp

.emit_byte:
    mov edx,eax
    call .put_dl
    jmp .lp

.put_dl:
    test r12,r12
    jz .put_ret
    cmp r13,rbx
    jae .put_trunc
    mov [r12+r13],dl
    inc r13
.put_ret:
    ret
.put_trunc:
    mov byte [http_json_trunc],1
    ret

.ok:
    mov rax,r13
    pop r13
    pop r12
    pop rbx
    ret
.err:
    mov rax,-1
    pop r13
    pop r12
    pop rbx
    ret

; json_skip_value(rsi=ptr, r15=end) -> eax = 1 skipped / 0 invalid, rsi = after value
json_skip_value:
    call json_skip_ws
    cmp rsi,r15
    jae .bad
    mov al,[rsi]
    cmp al,'"'
    je .str
    cmp al,'{'
    je .nest
    cmp al,'['
    je .nest
    ; Primitive (number / true / false / null): advance until delimiter
    mov rdx,rsi
.prim:
    cmp rsi,r15
    jae .prim_done
    mov al,[rsi]
    cmp al,','
    je .prim_done
    cmp al,'}'
    je .prim_done
    cmp al,']'
    je .prim_done
    cmp al,' '
    je .prim_done
    cmp al,9
    je .prim_done
    cmp al,10
    je .prim_done
    cmp al,13
    je .prim_done
    inc rsi
    jmp .prim
.prim_done:
    cmp rsi,rdx
    je .bad
    mov eax,1
    ret
.str:
    xor edi,edi
    xor edx,edx
    call json_parse_string
    cmp rax,-1
    je .bad
    mov eax,1
    ret
.nest:
    push rbx
    xor ebx,ebx                         ; nesting depth
.nlp:
    cmp rsi,r15
    jae .nbad
    mov al,[rsi]
    cmp al,'"'
    jne .not_q
    xor edi,edi
    xor edx,edx
    call json_parse_string
    cmp rax,-1
    je .nbad
    jmp .nlp
.not_q:
    inc rsi
    cmp al,'{'
    je .inc
    cmp al,'['
    je .inc
    cmp al,'}'
    je .dec
    cmp al,']'
    je .dec
    jmp .nlp
.inc:
    inc ebx
    jmp .nlp
.dec:
    dec ebx
    jnz .nlp
    pop rbx
    mov eax,1
    ret
.nbad:
    pop rbx
.bad:
    xor eax,eax
    ret

; json_parse_milli(rsi=ptr, r15=end) -> eax = value * 1000 (fraction truncated to three
; places), r9d = 1 if any non-zero fractional digit was truncated beyond three places,
; rsi = after the number. eax = -1 for anything but a plain non-negative decimal
; (no sign, no exponent). The whole part saturates at 1,000,000.
json_parse_milli:
    call json_skip_ws
    xor eax,eax
    xor ecx,ecx                         ; digits seen
    xor r9d,r9d                         ; non-zero digit beyond thousandths
.whole:
    cmp rsi,r15
    jae .scaled
    movzx edx,byte [rsi]
    sub edx,'0'
    cmp edx,9
    ja .scaled
    inc ecx
    inc rsi
    cmp eax,100000                      ; saturate before *10 so *1000 never wraps 32 bits
    jae .whole_sat
    imul eax,eax,10
    add eax,edx
    jmp .whole
.whole_sat:
    mov eax,1000000
    jmp .whole
.scaled:
    imul eax,eax,1000
    cmp rsi,r15
    jae .end
    cmp byte [rsi],'.'
    jne .end
    inc rsi
    mov r8d,100
.frac:
    cmp rsi,r15
    jae .end
    movzx edx,byte [rsi]
    sub edx,'0'
    cmp edx,9
    ja .end
    inc ecx
    inc rsi
    test r8d,r8d
    jnz .frac_add
    test edx,edx
    jz .frac
    mov r9d,1                           ; non-zero digit past 3 decimal places
    jmp .frac
.frac_add:
    imul edx,r8d
    add eax,edx
    push rax
    mov eax,r8d
    xor edx,edx
    mov r8d,10
    div r8d
    mov r8d,eax
    pop rax
    jmp .frac
.end:
    test ecx,ecx
    jz .bad
    cmp rsi,r15
    jae .ret
    mov dl,[rsi]
    or dl,32
    cmp dl,'e'
    jne .ret
.bad:
    mov eax,-1
.ret:
    ret

; json_parse_int(rsi=ptr, r15=end) -> rax=val, rsi=after_digits
json_parse_int:
    call json_skip_ws
    xor eax,eax
    cmp rsi,r15
    jae .done
    cmp byte [rsi],'-'
    jne .lp
    inc rsi
.lp:
    cmp rsi,r15
    jae .done
    movzx edx,byte [rsi]
    sub edx,'0'
    cmp edx,9
    ja .done
    imul rax,10
    add rax,rdx
    inc rsi
    jmp .lp
.done:
    ret

; ----------------------------------------------------------------------------
; json_obj_key(rsi=inside an object, r15=end) -> eax = 1: the next key is in
; http_json_key, r12 = its length, rsi at its value; 0: the object ended ('}' consumed);
; -1: syntax error.
; ----------------------------------------------------------------------------
json_obj_key:
.lp:
    call json_skip_ws
    cmp rsi,r15
    jae .err
    cmp byte [rsi],'}'
    je .end
    cmp byte [rsi],','
    jne .key
    inc rsi
    jmp .lp
.key:
    cmp byte [rsi],'"'
    jne .err
    lea rdi,[http_json_key]
    mov edx,60
    call json_parse_string
    cmp rax,-1
    je .err
    mov r12,rax
    call json_skip_ws
    cmp rsi,r15
    jae .err
    cmp byte [rsi],':'
    jne .err
    inc rsi
    call json_skip_ws
    cmp rsi,r15
    jae .err
    mov eax,1
    ret
.end:
    inc rsi
    xor eax,eax
    ret
.err:
    mov eax,-1
    ret

%macro JSON_KEY_EQ 1                    ; ZF = 0 when the key json_obj_key read is %1
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[%1]
    call http_slice_eq
    pop rsi
    test eax,eax
%endmacro

; http_buf_puts_raw(rdi=dst, rsi=zstr) -> rdi after the copy. The caller has checked room.
http_buf_puts_raw:
.lp:
    lodsb
    test al,al
    jz .done
    stosb
    jmp .lp
.done:
    ret

; http_text_put(rdi=dst in http_msg_text_buf, rsi=src, rcx=len) -> rdi after, CF = no room
http_text_put:
    lea rax,[rdi+rcx]
    lea rdx,[http_msg_text_buf + HTTP_MSG_TEXT_CAP - 1]
    cmp rdx,rax
    jb .ret
    rep movsb
    clc
.ret:
    ret
; http_text_putz(rdi=dst, rsi=zstr) -> same, for a string
http_text_putz:
    push rsi
    xor ecx,ecx
.len:
    cmp byte [rsi+rcx],0
    je .go
    inc ecx
    jmp .len
.go:
    pop rsi
    jmp http_text_put

; ----------------------------------------------------------------------------
; http_parse_tool_calls(rsi=at '[', r15=end, rdx=message text so far) -> rsi after the
; array; eax = 1 ok, 0 no room, -1 syntax error.
; An assistant message's "tool_calls": each call is appended at http_msg_text_cur as
;   <tool_call>\n{"name": "<name>", "arguments": <arguments>}\n</tool_call>
; which is what the model produced when it made the call. The name and the arguments
; (a JSON string, or an object as some clients send it) are staged in http_gen_buf,
; which is not in use while a request is parsed.
; ----------------------------------------------------------------------------
%define HTTP_TC_NAME_CAP 128
http_parse_tool_calls:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov rbp,rdx                         ; nonzero: something precedes the next call
    inc rsi
.arr:
    call json_skip_ws
    cmp rsi,r15
    jae .bad
    cmp byte [rsi],']'
    je .arr_end
    cmp byte [rsi],','
    jne .elem
    inc rsi
    jmp .arr
.elem:
    cmp byte [rsi],'{'
    jne .bad
    inc rsi
    xor r13d,r13d                       ; name length
    xor r14d,r14d                       ; arguments length
.call_key:
    call json_obj_key
    test eax,eax
    js .bad
    jz .call_end
    JSON_KEY_EQ k_jk_function
    jz .skip
    cmp byte [rsi],'{'
    jne .skip
    inc rsi
.fn_key:
    call json_obj_key
    test eax,eax
    js .bad
    jz .call_key
    JSON_KEY_EQ k_jk_name
    jz .fn_args
    cmp byte [rsi],'"'
    jne .fn_skip
    lea rdi,[http_gen_buf]
    mov edx,HTTP_TC_NAME_CAP
    call json_parse_string
    cmp rax,-1
    je .bad
    cmp byte [http_json_trunc],0
    jne .full
    mov r13,rax
    jmp .fn_key
.fn_args:
    JSON_KEY_EQ k_jk_arguments
    jz .fn_skip
    cmp byte [rsi],'"'
    jne .fn_raw
    lea rdi,[http_gen_buf+HTTP_TC_NAME_CAP]
    mov edx,HTTP_GEN_BUF_CAP-HTTP_TC_NAME_CAP
    call json_parse_string
    cmp rax,-1
    je .bad
    cmp byte [http_json_trunc],0
    jne .full
    mov r14,rax
    jmp .fn_key
.fn_raw:                                ; arguments given as a JSON value, not a string
    mov rbx,rsi
    call json_skip_value
    mov r14,rsi
    sub r14,rbx
    cmp r14,HTTP_GEN_BUF_CAP-HTTP_TC_NAME_CAP
    ja .full
    push rsi
    mov rsi,rbx
    lea rdi,[http_gen_buf+HTTP_TC_NAME_CAP]
    mov rcx,r14
    rep movsb
    pop rsi
    jmp .fn_key
.fn_skip:
    call json_skip_value
    jmp .fn_key
.skip:
    call json_skip_value
    jmp .call_key
.call_end:
    test r13,r13
    jz .arr                             ; no function name: nothing to show the model
    push rsi
    mov rdi,[http_msg_text_cur]
    test rbp,rbp
    jz .first
    lea rsi,[k_cf_nl_http]
    call http_text_putz
    jc .full_pop
.first:
    lea rsi,[k_tc_hist_a]
    call http_text_putz
    jc .full_pop
    lea rsi,[http_gen_buf]
    mov rcx,r13
    call http_text_put
    jc .full_pop
    lea rsi,[k_tc_hist_b]
    call http_text_putz
    jc .full_pop
    lea rsi,[http_gen_buf+HTTP_TC_NAME_CAP]
    mov rcx,r14
    test r14,r14
    jnz .args
    lea rsi,[k_empty_obj]
    mov ecx,2
.args:
    call http_text_put
    jc .full_pop
    lea rsi,[k_tc_hist_c]
    call http_text_putz
    jc .full_pop
    mov [http_msg_text_cur],rdi
    mov ebp,1
    pop rsi
    jmp .arr
.arr_end:
    inc rsi
    mov eax,1
    jmp .out
.full_pop:
    pop rsi
.full:
    xor eax,eax
    jmp .out
.bad:
    mov eax,-1
.out:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_tools_render() -> eax = 1 ok, 0 no room. r15 = end of the request body.
; Writes the request's "tools" into the system turn, each definition on a line of its
; own between <tools> tags, with the instruction for how to call one. The caller's own
; system message stays in front; without one a system message is added. Sets
; http_req_tools. Does nothing with tool_choice "none" or an empty list.
; ----------------------------------------------------------------------------
http_tools_render:
    push rbx
    push r12
    push r13
    mov rsi,[http_req_tools_ptr]
    test rsi,rsi
    jz .ok
    cmp byte [http_req_tc_none],0
    jne .ok
    ; Empty "tools": [] is a no-op; detect before copying the system message.
    push rsi
    inc rsi
    call json_skip_ws
    cmp rsi,r15
    jae .empty_pop
    cmp byte [rsi],']'
    je .empty_pop
    pop rsi
    mov r12,[http_msg_text_cur]         ; the new system text starts here
    mov rdi,r12
    xor r13d,r13d                       ; definitions written
    cmp qword [http_msgs],0             ; is the first message a system one?
    jne .pre
    push rsi
    mov rsi,[http_msgs+8]
    mov rcx,[http_msgs+16]
    call http_text_put
    jc .full_pop
    lea rsi,[k_nl2]
    call http_text_putz
    jc .full_pop
    pop rsi
.pre:
    push rsi
    lea rsi,[k_tools_pre]
    call http_text_putz
    jc .full_pop
    pop rsi
    inc rsi                             ; past '['
.arr:
    call json_skip_ws
    cmp rsi,r15
    jae .arr_end
    cmp byte [rsi],']'
    je .arr_end
    cmp byte [rsi],','
    jne .elem
    inc rsi
    jmp .arr
.elem:
    mov rbx,rsi
    push rdi
    call json_skip_value
    pop rdi
    mov rcx,rsi
    sub rcx,rbx
    jz .arr_end                         ; no progress: malformed
    push rsi
    mov rsi,rbx
    call http_text_put
    jc .full_pop
    lea rsi,[k_cf_nl_http]
    call http_text_putz
    jc .full_pop
    pop rsi
    inc r13d
    jmp .arr
.arr_end:
    test r13d,r13d
    jz .ok                              ; "tools": []
    lea rsi,[k_tools_post]
    call http_text_putz
    jc .full
    mov [http_msg_text_cur],rdi
    sub rdi,r12
    cmp qword [http_msgs],0
    je .set
    ; no system message: make room for one in front
    mov rcx,[http_req_msg_count]
    cmp rcx,HTTP_MAX_MSGS
    jae .full
    inc qword [http_req_msg_count]
    imul rcx,rcx,HTTP_MSG_ENTRY_SZ
    push rdi
    lea rsi,[http_msgs]
    lea rsi,[rsi+rcx-1]
    lea rdi,[rsi+HTTP_MSG_ENTRY_SZ]
    std
    rep movsb
    cld
    pop rdi
    mov qword [http_msgs],0
.set:
    mov [http_msgs+8],r12
    mov [http_msgs+16],rdi
    mov byte [http_req_tools],1
.ok:
    mov eax,1
    jmp .out
.empty_pop:
    pop rsi
    jmp .ok
.full_pop:
    pop rsi
.full:
    xor eax,eax
.out:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_tc_extract() -> eax = 1 when the model's call at http_tc_ptr / http_tc_len is
; {"name": "<string>", "arguments": <value>}: the name goes to http_tc_name and the
; arguments' span to http_tc_args_ptr / _len ("{}" when left out). 0 = not usable.
; ----------------------------------------------------------------------------
http_tc_extract:
    push r12
    push r15
    mov rsi,[http_tc_ptr]
    test rsi,rsi
    jz .no
    mov r15,rsi
    add r15,[http_tc_len]
    mov dword [http_tc_name_len],0
    lea rax,[k_empty_obj]
    mov [http_tc_args_ptr],rax
    mov qword [http_tc_args_len],2
    call json_skip_ws
    cmp rsi,r15
    jae .no
    cmp byte [rsi],'{'
    jne .no
    inc rsi
.key:
    call json_obj_key
    test eax,eax
    js .end                             ; cut short: use it if the name is there
    jz .end
    JSON_KEY_EQ k_jk_name
    jz .args
    cmp byte [rsi],'"'
    jne .skip
    lea rdi,[http_tc_name]
    mov edx,127
    call json_parse_string
    cmp rax,-1
    je .no
    mov [http_tc_name_len],eax
    jmp .key
.args:
    JSON_KEY_EQ k_jk_arguments
    jz .skip
    mov r12,rsi
    call json_skip_value
    test eax,eax
    jz .no                              ; truncated argument value: fall back to text
    mov rax,rsi
    sub rax,r12
    jz .key                             ; empty span: keep default "{}"
    mov [http_tc_args_ptr],r12
    mov [http_tc_args_len],rax
    jmp .key
.skip:
    call json_skip_value
    jmp .key
.end:
    cmp dword [http_tc_name_len],0
    je .no
    mov eax,1
    jmp .out
.no:
    xor eax,eax
.out:
    pop r15
    pop r12
    ret

; http_put_tool_call(rdi=dst, r14=limit, edx=1 in a streamed delta) -> rdi
;   "tool_calls":[{"id":"call_<n>","type":"function","function":{"name":..,"arguments":".."}}]
http_put_tool_call:
    push rdx
    lea rsi,[k_tc_out_a]
    call http_buf_puts
    pop rdx
    test edx,edx
    jz .id
    lea rsi,[k_tc_out_idx]
    call http_buf_puts
.id:
    lea rsi,[k_tc_out_b]
    call http_buf_puts
    inc qword [http_tc_seq]
    mov rax,[http_tc_seq]
    call http_buf_u64
    lea rsi,[k_tc_out_c]
    call http_buf_puts
    lea rsi,[http_tc_name]
    mov edx,[http_tc_name_len]
    call json_escape_append
    lea rsi,[k_tc_out_d]
    call http_buf_puts
    mov rsi,[http_tc_args_ptr]
    mov rdx,[http_tc_args_len]
    call json_escape_append
    lea rsi,[k_tc_out_e]
    jmp http_buf_puts

; http_json_esc_len(rsi=ptr, rdx=len) -> rax = exact JSON-escaped byte count
http_json_esc_len:
    xor eax,eax
    xor ecx,ecx
.lp:
    cmp rcx,rdx
    jae .done
    movzx r8d,byte [rsi+rcx]
    inc rcx
    cmp r8b,'"'
    je .two
    cmp r8b,'\'
    je .two
    cmp r8b,0x20
    jae .one
    cmp r8b,10
    je .two
    cmp r8b,13
    je .two
    cmp r8b,9
    je .two
    add rax,6
    jmp .lp
.two:
    add rax,2
    jmp .lp
.one:
    inc rax
    jmp .lp
.done:
    ret

; http_tc_settle(r12=req): after generation. A finish of 4 (the model called one of the
; caller's tools) stands only when the call can be read and fits http_resp_buf with its
; full JSON envelope; otherwise its text is sent as ordinary content (or finish=length
; if a non-streamed reply already filled the response buffer).
http_tc_settle:
    cmp qword [http_gen_stats+HSTAT_FINISH],4
    jne .ret
    call http_tc_extract
    test eax,eax
    jz .fallback_text
    push rbx
    lea rsi,[http_tc_name]
    mov edx,[http_tc_name_len]
    call http_json_esc_len
    mov rbx,rax
    mov rsi,[http_tc_args_ptr]
    mov rdx,[http_tc_args_len]
    call http_json_esc_len
    add rbx,rax
    add rbx,384                         ; tool_calls JSON + SSE/completion envelope margin
    cmp byte [http_req_stream],0
    jne .chk_fit
    lea rsi,[http_gen_buf]
    mov edx,[http_gen_len]
    call http_json_esc_len
    add rbx,rax
.chk_fit:
    cmp rbx,HTTP_RESP_BUF_CAP
    pop rbx
    jbe .ret
    cmp byte [http_req_stream],0
    jne .fallback_text                  ; streaming: chunked plain text never overflows
    mov dword [http_gen_trunc],1        ; non-streaming: keep valid JSON with finish=length
    mov qword [http_gen_stats+HSTAT_FINISH],1
    ret
.fallback_text:
    mov qword [http_gen_stats+HSTAT_FINISH],0
    push rbx
    push r13
    mov rbx,[http_tc_ptr]
    test rbx,rbx
    jz .sent
    mov r13,[http_tc_len]
.piece:
    test r13,r13
    jz .sent
    mov esi,128
    cmp r13,rsi
    cmovb rsi,r13
    mov rdi,rbx
    add rbx,rsi
    sub r13,rsi
    mov rdx,[r12+HREQ_CB_CTX]
    call http_emit_cb
    test eax,eax
    jnz .piece
.sent:
    pop r13
    pop rbx
.ret:
    ret

; http_fin_str() -> rsi = the finish_reason for http_gen_stats
http_fin_str:
    lea rsi,[k_fin_length]
    cmp qword [http_gen_stats+HSTAT_FINISH],1
    je .ret
    lea rsi,[k_fin_tool_calls]
    cmp qword [http_gen_stats+HSTAT_FINISH],4
    je .ret
    lea rsi,[k_fin_stop]
.ret:
    ret

; ----------------------------------------------------------------------------
; http_parse_chat_json(rdi=body, rsi=body_len) -> eax = 1 ok / 0 bad
; Extracts: http_req_stream (0/1), http_req_max_tokens (1..4096),
;           http_msgs[0..http_req_msg_count) with unescaped content,
;           temperature (0..2 or null), top_p (0..1 or null), top_k (0..1000 or null),
;           seed (int or null), stop (a string or up to 4, each up to 63 bytes),
;           stream_options.include_usage, n (only 1 or null is accepted),
;           response_format (type text or json_object, or null),
;           tools (function definitions the caller runs) and tool_choice (auto / none).
; Messages may have role "tool" (a tool's result) and, for the assistant, "tool_calls";
; both are written into the text the way the model saw or produced them.
; A known field with a value out of range fails with http_req_bad_param = 1; messages
; and tools that do not fit the text buffer fail with http_req_bad_param = 2.
; ----------------------------------------------------------------------------
http_parse_chat_json:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov byte [http_req_stream],0
    mov qword [http_req_max_tokens],1024
    mov qword [http_req_msg_count],0
    mov dword [http_req_temp],-1
    mov dword [http_req_top_p],-1
    mov dword [http_req_top_k],0
    mov byte [http_req_seed_set],0
    mov byte [http_req_bad_param],0
    mov dword [http_stop_cnt],0
    mov byte [http_req_usage],0
    mov byte [http_req_json],0
    mov qword [http_req_tools_ptr],0
    mov byte [http_req_tools],0
    mov byte [http_req_tc_none],0
    lea rax,[http_msg_text_buf]
    mov [http_msg_text_cur],rax

    mov r15,rdi
    add r15,rsi                         ; r15 = json_end
    mov rsi,rdi                         ; rsi = cursor
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'{'
    jne .fail
    inc rsi

.top_lp:
    call json_skip_ws
    cmp rsi,r15
    jae .done_top
    cmp byte [rsi],'}'
    je .done_top
    cmp byte [rsi],','
    jne .top_key
    inc rsi
    jmp .top_lp

.top_key:
    lea rdi,[http_json_key]
    mov edx,60
    call json_parse_string
    cmp rax,-1
    je .fail
    mov r12,rax                         ; key_len
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],':'
    jne .fail
    inc rsi
    call json_skip_ws

    ; Match "stream"
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_stream]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .chk_maxtok
    ; Parse boolean true/false
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'t'
    jne .st_false
    mov byte [http_req_stream],1
.st_false:
    call json_skip_value
    test eax,eax
    jz .fail
    jmp .top_lp

.chk_maxtok:
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_max_tokens]
    call http_slice_eq
    test eax,eax
    jnz .is_mt
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_max_comp]
    call http_slice_eq
.is_mt:
    pop rsi
    test eax,eax
    jz .chk_temp
    call json_parse_int
    cmp rax,1
    jae .mt_lo
    mov eax,1
.mt_lo:
    cmp rax,4096
    jbe .mt_hi
    mov eax,4096
.mt_hi:
    mov [http_req_max_tokens],rax
    call json_skip_value                ; skip any fractional suffix if present
    jmp .top_lp

%macro JSON_KEY_IS 1                    ; ZF = 0 when the key just read is %1
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[%1]
    call http_slice_eq
    pop rsi
    test eax,eax
%endmacro
.chk_temp:
    JSON_KEY_IS k_jk_temperature
    jz .chk_top_p
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'n'                  ; temperature: null -> default
    jne .temp_num
    mov dword [http_req_temp],-1
    jmp .skip_null
.temp_num:
    call json_parse_milli
    cmp eax,2000                        ; 0..2 (unsigned: -1 = not a plain number)
    ja .bad_param
    jne .temp_ok
    test r9d,r9d                        ; reject 2.0001.. > 2.0
    jnz .bad_param
.temp_ok:
    mov [http_req_temp],eax
    jmp .top_lp
.chk_top_p:
    JSON_KEY_IS k_jk_top_p
    jz .chk_top_k
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'n'                  ; top_p: null -> default
    jne .top_p_num
    mov dword [http_req_top_p],-1
    jmp .skip_null
.top_p_num:
    call json_parse_milli
    cmp eax,1000                        ; 0..1
    ja .bad_param
    jne .top_p_ok
    test r9d,r9d                        ; reject 1.0001.. > 1.0
    jnz .bad_param
.top_p_ok:
    mov [http_req_top_p],eax
    jmp .top_lp
.chk_top_k:
    JSON_KEY_IS k_jk_top_k
    jz .chk_seed
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'n'                  ; top_k: null -> default
    jne .top_k_num
    mov dword [http_req_top_k],0
    jmp .skip_null
.top_k_num:
    call json_parse_milli
    cmp eax,1000*1000                   ; 0..1000, whole (0 = default)
    ja .bad_param
    test r9d,r9d                        ; reject 5.0001.. (non-integer)
    jnz .bad_param
    xor edx,edx
    mov ecx,1000
    div ecx
    test edx,edx
    jnz .bad_param
    mov [http_req_top_k],eax
    jmp .top_lp
.chk_seed:
    JSON_KEY_IS k_jk_seed
    jz .chk_stop
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'n'                  ; "seed": null -> default
    jne .seed_num
    mov byte [http_req_seed_set],0
    jmp .skip_null
.seed_num:
    xor r8d,r8d                         ; r8d = negative flag
    cmp byte [rsi],'-'
    jne .seed_dig0
    mov r8d,1
    inc rsi
    cmp rsi,r15
    jae .bad_param
.seed_dig0:
    movzx edx,byte [rsi]
    sub edx,'0'
    cmp edx,9
    ja .bad_param                       ; reject strings/booleans/objects/bare '-'
    call json_parse_int
    test r8d,r8d
    jz .seed_store
    neg rax
.seed_store:
    mov [http_req_seed],rax
    mov byte [http_req_seed_set],1
    jmp .val_delim
.chk_stop:
    JSON_KEY_IS k_jk_stop
    jz .chk_n
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'"'
    je .stop_one
    cmp byte [rsi],'['
    je .stop_arr
    cmp byte [rsi],'n'
    jne .bad_param
    jmp .skip_null
.stop_one:
    call .stop_add
    jmp .top_lp
.stop_arr:
    inc rsi
.stop_lp:
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],']'
    je .stop_end
    cmp byte [rsi],','
    jne .stop_item
    inc rsi
    jmp .stop_lp
.stop_item:
    cmp byte [rsi],'"'
    jne .bad_param
    call .stop_add
    jmp .stop_lp
.stop_end:
    inc rsi
    jmp .top_lp
.stop_add:                              ; rsi at the opening quote; returns only when it fits
    mov eax,[http_stop_cnt]
    cmp eax,HTTP_STOP_MAX
    jae .stop_bad
    shl eax,6                           ; * HTTP_STOP_CAP
    lea rdi,[http_stop_strs]
    add rdi,rax
    mov edx,HTTP_STOP_CAP
    call json_parse_string
    cmp rax,-1
    je .stop_syntax
    cmp rax,HTTP_STOP_CAP
    jae .stop_bad                       ; longer than 63 bytes
    test eax,eax
    jz .stop_ret                        ; "" stops nothing
    mov ecx,[http_stop_cnt]
    lea rdx,[http_stop_lens]
    mov [rdx+rcx*4],eax
    inc dword [http_stop_cnt]
.stop_ret:
    ret
.stop_bad:
    add rsp,8
    jmp .bad_param
.stop_syntax:
    add rsp,8
    jmp .fail
.chk_n:
    JSON_KEY_IS k_jk_n
    jz .chk_sopts
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'n'                  ; null counts as 1
    je .skip_null
    cmp byte [rsi],'1'
    jne .bad_param
    inc rsi
    cmp rsi,r15
    jae .top_lp
    cmp byte [rsi],'.'
    jne .val_delim
    inc rsi                             ; allow 1.0, 1.00, ...
    cmp rsi,r15
    jae .bad_param
    cmp byte [rsi],'0'
    jne .bad_param
.n_frac:
    inc rsi
    cmp rsi,r15
    jae .top_lp
    cmp byte [rsi],'0'
    je .n_frac
    jmp .val_delim
.skip_null:
    lea rax,[rsi+4]
    cmp rax,r15
    ja .bad_param
    cmp dword [rsi],'null'
    jne .bad_param
    add rsi,4
.val_delim:
    cmp rsi,r15
    jae .top_lp
    movzx eax,byte [rsi]
    cmp al,','
    je .top_lp
    cmp al,'}'
    je .top_lp
    cmp al,' '
    je .top_lp
    cmp al,9
    je .top_lp
    cmp al,10
    je .top_lp
    cmp al,13
    je .top_lp
    jmp .bad_param
.chk_sopts:
    JSON_KEY_IS k_jk_stream_opts
    jz .chk_rfmt
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'{'
    je .so_obj
    cmp byte [rsi],'n'
    jne .bad_param
    jmp .skip_null
.so_obj:
    inc rsi
.so_lp:
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'}'
    je .so_end
    cmp byte [rsi],','
    jne .so_key
    inc rsi
    jmp .so_lp
.so_key:
    lea rdi,[http_json_val]
    mov edx,30
    call json_parse_string
    cmp rax,-1
    je .fail
    mov r12,rax
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],':'
    jne .fail
    inc rsi
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    push rsi
    lea rdi,[http_json_val]
    mov esi,r12d
    lea rdx,[k_jk_incl_usage]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .so_val
    cmp byte [rsi],'t'
    sete byte [http_req_usage]
.so_val:
    call json_skip_value
    test eax,eax
    jz .fail
    jmp .so_lp
.so_end:
    inc rsi
    jmp .top_lp
.chk_rfmt:
    JSON_KEY_IS k_jk_resp_format
    jz .chk_tools
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'{'
    je .rf_obj
    cmp byte [rsi],'n'
    jne .bad_param
    mov byte [http_req_json],0
    jmp .skip_null
.rf_obj:
    inc rsi
.rf_lp:
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'}'
    je .rf_end
    cmp byte [rsi],','
    jne .rf_key
    inc rsi
    jmp .rf_lp
.rf_key:
    cmp byte [rsi],'"'
    jne .fail
    lea rdi,[http_json_val]
    mov edx,30
    call json_parse_string
    cmp rax,-1
    je .fail
    mov r12,rax
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],':'
    jne .fail
    inc rsi
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    push rsi
    lea rdi,[http_json_val]
    mov esi,r12d
    lea rdx,[k_jk_type]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .rf_skip
    cmp byte [rsi],'"'
    jne .bad_param
    lea rdi,[http_json_val]
    mov edx,30
    call json_parse_string
    cmp rax,-1
    je .fail
    mov r12,rax
    push rsi
    lea rdi,[http_json_val]
    mov esi,r12d
    lea rdx,[k_jv_json_object]
    call http_slice_eq
    mov [http_req_json],al
    lea rdx,[k_jv_text]
    call http_slice_eq
    pop rsi
    or al,[http_req_json]
    jz .bad_param                       ; "json_schema", etc.
    cmp byte [http_req_json],0
    je .rf_lp
%ifdef QWEN35_ENGINE
    cmp qword [llm_ops_table+LLM_OPS_SET_JSON],0
    je .bad_param                       ; engine does not implement JSON mode
%else
    jmp .bad_param                      ; target has no constrained JSON sampler
%endif
    jmp .rf_lp
.rf_skip:
    call json_skip_value
    test eax,eax
    jz .fail
    jmp .rf_lp
.rf_end:
    inc rsi
    jmp .top_lp
.chk_tools:
    JSON_KEY_IS k_jk_tools
    jz .chk_tchoice
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'['
    jne .tools_null
    mov [http_req_tools_ptr],rsi        ; rendered once the messages are known
    jmp .skip_top_val
.tools_null:
    lea rax,[rsi+4]
    cmp rax,r15
    ja .bad_param
    cmp dword [rsi],'null'
    jne .bad_param
    jmp .skip_top_val
.chk_tchoice:
    JSON_KEY_IS k_jk_tool_choice
    jz .chk_msgs
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'n'                  ; null
    jne .tc_str
    lea rax,[rsi+4]
    cmp rax,r15
    ja .bad_param
    cmp dword [rsi],'null'
    jne .bad_param
    jmp .skip_top_val
.tc_str:
    cmp byte [rsi],'"'
    jne .bad_param                      ; naming one function to force is not supported
    lea rdi,[http_json_val]
    mov edx,30
    call json_parse_string
    cmp rax,-1
    je .fail
    mov r12,rax
    push rsi
    lea rdi,[http_json_val]
    mov esi,r12d
    lea rdx,[k_jv_none]
    call http_slice_eq
    mov [http_req_tc_none],al
    lea rdx,[k_jv_auto]
    call http_slice_eq
    pop rsi
    or al,[http_req_tc_none]
    jz .bad_param                       ; "required"
    jmp .top_lp
.bad_param:
    mov byte [http_req_bad_param],1
    jmp .fail
.too_large:
    mov byte [http_req_bad_param],2
    jmp .fail

.chk_msgs:
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_messages]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .skip_top_val

    ; Parse messages array: [ { "role": "...", "content": "..." }, ... ]
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'['
    jne .fail
    inc rsi

.msg_arr_lp:
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],']'
    je .msg_arr_end
    cmp byte [rsi],','
    jne .msg_obj
    inc rsi
    jmp .msg_arr_lp

.msg_obj:
    cmp byte [rsi],'{'
    jne .fail
    inc rsi
    mov r13d,1                          ; default role = 1 (user)
    lea rax,[http_msg_text_buf + HTTP_MSG_TEXT_CAP - 1 - HTTP_TR_PRE_LEN]
    cmp [http_msg_text_cur],rax
    jae .mobj_no_tr_pre
    add qword [http_msg_text_cur],HTTP_TR_PRE_LEN   ; room for a tool result's opening tag
.mobj_no_tr_pre:
    mov r14,[http_msg_text_cur]         ; text_ptr: content and tool calls, in key order
    xor ebx,ebx                         ; text_len

.mfield_lp:
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'}'
    je .mobj_end
    cmp byte [rsi],','
    jne .mfield_key
    inc rsi
    jmp .mfield_lp

.mfield_key:
    lea rdi,[http_json_key]
    mov edx,60
    call json_parse_string
    cmp rax,-1
    je .fail
    mov r12,rax                         ; field key_len
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],':'
    jne .fail
    inc rsi
    call json_skip_ws

    ; Check "role"
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_role]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .chk_mcontent
    lea rdi,[http_json_val]
    mov edx,30
    call json_parse_string
    cmp rax,-1
    je .fail
    push rsi
    lea rdi,[http_json_val]
    mov esi,eax
    mov r13d,eax                        ; role length
    lea rdx,[k_jr_system]
    call http_slice_eq
    test eax,eax
    jnz .r_sys
    lea rdi,[http_json_val]
    mov esi,r13d
    lea rdx,[k_jr_developer]            ; newer clients' name for the system role
    call http_slice_eq
    test eax,eax
    jz .r_asst
.r_sys:
    xor r13d,r13d                       ; 0 = system
    jmp .r_done
.r_asst:
    lea rdi,[http_json_val]
    mov esi,r13d
    lea rdx,[k_jr_assistant]
    call http_slice_eq
    test eax,eax
    jz .r_tool
    mov r13d,2                          ; 2 = assistant
    jmp .r_done
.r_tool:
    lea rdi,[http_json_val]
    mov esi,r13d
    lea rdx,[k_jr_tool]
    call http_slice_eq
    test eax,eax
    jz .r_user
    mov r13d,3                          ; a tool result: becomes a user turn at .mobj_end
    jmp .r_done
.r_user:
    mov r13d,1                          ; 1 = user
.r_done:
    pop rsi
    jmp .mfield_lp

.chk_mcontent:
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_content]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .chk_mtcalls

    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'"'
    jne .chk_content_arr
    ; Plain string content: decode directly into http_msg_text_cur!
    mov rdi,[http_msg_text_cur]
    lea rdx,[http_msg_text_buf + HTTP_MSG_TEXT_CAP - 1]
    sub rdx,rdi
    jbe .too_large
    call json_parse_string
    cmp rax,-1
    je .fail
    cmp byte [http_json_trunc],0
    jne .too_large
    add rbx,rax
    add [http_msg_text_cur],rax
    jmp .mfield_lp

.chk_mtcalls:
    JSON_KEY_IS k_jk_tool_calls
    jz .skip_mval
    cmp byte [rsi],'['
    jne .skip_mval                      ; null
    mov rdx,rbx
    call http_parse_tool_calls          ; appends the calls as text
    test eax,eax
    js .fail
    jz .too_large
    mov rbx,[http_msg_text_cur]
    sub rbx,r14
    jmp .mfield_lp

.chk_content_arr:
    cmp byte [rsi],'['
    jne .skip_mval
    ; OpenAI multi-part content array: [{"type":"text","text":"..."}]
    inc rsi
.carr_lp:
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],']'
    je .carr_end
    cmp byte [rsi],','
    jne .cpart
    inc rsi
    jmp .carr_lp
.cpart:
    cmp byte [rsi],'{'
    jne .cpart_skip
    inc rsi
.cpart_f:
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],'}'
    je .cpart_done
    cmp byte [rsi],','
    jne .cpart_k
    inc rsi
    jmp .cpart_f
.cpart_k:
    lea rdi,[http_json_key]
    mov edx,60
    call json_parse_string
    cmp rax,-1
    je .fail
    mov r12,rax
    call json_skip_ws
    cmp rsi,r15
    jae .fail
    cmp byte [rsi],':'
    jne .fail
    inc rsi
    call json_skip_ws
    push rsi
    lea rdi,[http_json_key]
    mov esi,r12d
    lea rdx,[k_jk_text]
    call http_slice_eq
    pop rsi
    test eax,eax
    jz .cpart_sv
    mov rdi,[http_msg_text_cur]
    lea rdx,[http_msg_text_buf + HTTP_MSG_TEXT_CAP - 1]
    sub rdx,rdi
    jbe .too_large
    call json_parse_string
    cmp rax,-1
    je .fail
    cmp byte [http_json_trunc],0
    jne .too_large
    add [http_msg_text_cur],rax
    add rbx,rax
    jmp .cpart_f
.cpart_sv:
    call json_skip_value
    test eax,eax
    jz .fail
    jmp .cpart_f
.cpart_done:
    inc rsi
    jmp .carr_lp
.cpart_skip:
    call json_skip_value
    test eax,eax
    jz .fail
    jmp .carr_lp
.carr_end:
    inc rsi
    jmp .mfield_lp

.skip_mval:
    call json_skip_value
    test eax,eax
    jz .fail
    jmp .mfield_lp

.mobj_end:
    inc rsi                             ; consume '}'
    cmp r13d,3
    jne .m_store
    ; A tool result goes to the model as a user turn: <tool_response>\n...\n</tool_response>
    mov r13d,1
    lea rdi,[r14+rbx]
    lea rax,[rdi+20]
    lea rdx,[http_msg_text_buf + HTTP_MSG_TEXT_CAP - 1]
    cmp rax,rdx
    ja .too_large
    push rsi
    lea rsi,[k_tr_hist_b]
    call http_buf_puts_raw
    mov [http_msg_text_cur],rdi
    sub r14,HTTP_TR_PRE_LEN
    mov rdi,r14
    lea rsi,[k_tr_hist_a]
    mov ecx,HTTP_TR_PRE_LEN
    rep movsb
    pop rsi
    mov rbx,[http_msg_text_cur]
    sub rbx,r14
.m_store:
    ; Store message entry if slots remain
    mov rax,[http_req_msg_count]
    cmp rax,HTTP_MAX_MSGS
    jae .msg_arr_lp
    imul rcx,rax,HTTP_MSG_ENTRY_SZ
    lea rdi,[http_msgs]
    mov [rdi+rcx+0],r13                 ; role (0=sys, 1=user, 2=asst)
    mov [rdi+rcx+8],r14                 ; text_ptr
    mov [rdi+rcx+16],rbx                ; text_len
    inc qword [http_req_msg_count]
    jmp .msg_arr_lp

.msg_arr_end:
    inc rsi                             ; consume ']'
    jmp .top_lp

.skip_top_val:
    call json_skip_value
    test eax,eax
    jz .fail
    jmp .top_lp

.done_top:
    cmp qword [http_req_msg_count],1
    jb .fail
    call http_tools_render
    test eax,eax
    jz .too_large
    mov al,[http_req_json]              ; JSON mode leaves the model no way to call a tool
    test al,[http_req_tools]
    jnz .bad_param
    mov eax,1
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_sse_emit_bytes(rdi=tcb, rsi=bytes_ptr, edx=len) -> eax = 1 ok / 0 abort
; Formats one OpenAI chat.completion.chunk SSE event and sends over TCP!
; ----------------------------------------------------------------------------
http_sse_emit_bytes:
    test edx,edx
    jz .ok
    push rbx
    push r12
    push r13
    push r14
    mov rbx,rdi                         ; tcb
    mov r12,rsi                         ; bytes_ptr
    mov r13d,edx                        ; len

    lea rdi,[http_sse_buf]
    lea r14,[rdi+HTTP_SSE_BUF_CAP-4]
    lea rsi,[k_sse_pre_a]
    call http_buf_puts
    call http_model_ptr
    call http_buf_puts
    lea rsi,[k_sse_pre_b]
    call http_buf_puts
    mov rsi,r12
    mov edx,r13d
    call json_escape_append
    lea rsi,[k_sse_post]
    call http_buf_puts

    lea rsi,[http_sse_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov rdi,rbx
    call tcp_send
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.ok:
    mov eax,1
    ret

; ----------------------------------------------------------------------------
; http_sse_token_cb(rdi=bytes_ptr, esi=bytes_len, rdx=tcb) -> eax = 1 / 0 abort
; Buffers trailing incomplete UTF-8 lead/continuation bytes so every SSE JSON
; chunk contains strictly valid UTF-8, then flushes live over TCP!
; ----------------------------------------------------------------------------
http_sse_token_cb:
    push rbx
    push r12
    push r13
    push r14

    mov rbx,rdx                         ; tcb
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .abort

    ; Append incoming bytes to http_utf8_carry[carry_len..]
    mov r12d,[http_utf8_len]
    mov eax,256
    sub eax,r12d
    cmp esi,eax
    cmova esi,eax
    mov r13d,esi
    test r13d,r13d
    jz .poll_only

    lea r14,[http_utf8_carry]
    push rdi
    mov rsi,rdi
    lea rdi,[r14+r12]
    mov ecx,r13d
    rep movsb
    pop rdi
    add r12d,r13d                       ; r12d = total buffered bytes

    ; Inspect up to last 3 bytes for an incomplete trailing UTF-8 sequence
    mov r13d,r12d                       ; flush_len = total
    xor ecx,ecx                         ; back = 0..2
.chk_tail:
    cmp ecx,3
    jae .do_flush
    mov eax,r12d
    dec eax
    sub eax,ecx                         ; idx = total - 1 - back
    js .do_flush
    movzx edx,byte [r14+rax]
    cmp dl,0x80
    jb .do_flush                        ; ASCII byte -> complete!
    cmp dl,0xc0
    jb .is_cont                         ; continuation byte 10xxxxxx -> keep looking back
    ; Found UTF-8 lead byte at idx: compute expected sequence length (2/3/4)
    mov r8d,2
    cmp dl,0xe0
    jb .have_exp
    mov r8d,3
    cmp dl,0xf0
    jb .have_exp
    mov r8d,4
.have_exp:
    lea r9d,[ecx+1]                     ; actual bytes present from lead to end
    cmp r9d,r8d
    jae .do_flush                       ; complete multibyte sequence!
    mov r13d,eax                        ; hold back incomplete [idx .. total)
    jmp .do_flush
.is_cont:
    inc ecx
    jmp .chk_tail

.do_flush:
    ; Emit [0 .. flush_len) as SSE chunk if > 0
    test r13d,r13d
    jz .save_rem
    mov rdi,rbx
    mov rsi,r14
    mov edx,r13d
    call http_sse_emit_bytes
    test eax,eax
    jz .abort

.save_rem:
    ; Shift held-back trailing bytes [flush_len .. total) to start of carry buf
    mov ecx,r12d
    sub ecx,r13d
    mov [http_utf8_len],ecx
    test ecx,ecx
    jz .poll_only
    mov rdi,r14
    lea rsi,[r14+r13]
    rep movsb

.poll_only:
    call net_poll_rx_only
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .abort
    mov eax,1
    jmp .out
.abort:
    xor eax,eax
.out:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_stop_cb(rdi=bytes_ptr, esi=bytes_len, rdx=tcb) -> eax = 1 / 0 stop generating
; Sits in front of the stream / buffer callback when the request has "stop"
; sequences. Text goes on to http_inner_cb, except a tail that could still be the
; start of a stop sequence, which waits in http_stop_hold. When a sequence completes,
; the text before it is sent, http_stop_hit is set and generation is ended.
; ----------------------------------------------------------------------------
http_stop_cb:
    cmp byte [http_stop_hit],0
    je .go
    xor eax,eax
    ret
.go:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13d,esi
    mov r14,rdx
    mov dword [http_stop_out_len],0
.byte:
    test r13d,r13d
    jz .flush
    mov al,[r12]
    inc r12
    dec r13d
    mov r8d,[http_stop_hold_len]
    lea rdx,[http_stop_hold]
    mov [rdx+r8],al
    inc r8d                             ; r8d = held bytes
    xor ebp,ebp                         ; longest held tail that starts a sequence
    xor ebx,ebx
.seq:
    cmp ebx,[http_stop_cnt]
    jae .scanned
    lea rax,[http_stop_lens]
    mov r15d,[rax+rbx*4]                ; this sequence's length
    mov r9d,r15d
    cmp r9d,r8d
    ja .partial
    call .tail_eq                       ; the whole sequence is at the end of what is held
    je .complete
.partial:
    dec r9d
    cmp r9d,r8d
    cmova r9d,r8d                       ; then its beginnings, longest first
.tail:
    cmp r9d,ebp
    jbe .next                           ; cannot beat what another sequence holds
    call .tail_eq
    je .tail_hit
    dec r9d
    jmp .tail
.tail_hit:
    mov ebp,r9d
.next:
    inc ebx
    jmp .seq
; ZF = the last r9d held bytes equal the first r9d bytes of sequence ebx
.tail_eq:
    lea rsi,[http_stop_hold]
    add rsi,r8
    sub rsi,r9
    lea rdi,[http_stop_strs]
    mov eax,ebx
    shl eax,6
    add rdi,rax
    mov ecx,r9d
    test ecx,ecx                        ; (repe with ecx = 0 leaves flags alone)
    repe cmpsb
    ret
.complete:
    mov byte [http_stop_hit],1
    mov ebp,r15d
    call .release                       ; the text before the sequence
    mov dword [http_stop_hold_len],0
    call .send
    test eax,eax
    jz .out                             ; inner callback rejected prefix: return 0 (abort)
    mov eax,-1                          ; stop sequence hit: caller stops and counts token
    jmp .out
.scanned:
    call .release
    cmp dword [http_stop_out_len],128   ; the stream callback takes < 256 bytes a call
    jb .byte
    call .send
    test eax,eax
    jz .out
    jmp .byte
.flush:
    call .send
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
; Move held[0 .. r8d-ebp) to the out buffer and keep the last ebp bytes held.
.release:
    mov ecx,r8d
    sub ecx,ebp
    lea rsi,[http_stop_hold]
    lea rdi,[http_stop_out]
    mov eax,[http_stop_out_len]
    add rdi,rax
    add [http_stop_out_len],ecx
    rep movsb
    lea rdi,[http_stop_hold]
    mov ecx,ebp
    rep movsb
    mov [http_stop_hold_len],ebp
    ret
.send:
    mov eax,1
    mov esi,[http_stop_out_len]
    test esi,esi
    jz .sent
    mov dword [http_stop_out_len],0
    lea rdi,[http_stop_out]
    mov rdx,r14
    call http_inner_cb
    test eax,eax
    jnz .sent
    ; Inner callback rejected output: discard held suffix and block finish flush.
    mov dword [http_stop_hold_len],0
    mov byte [http_stop_hit],2
.sent:
    ret

; http_stop_finish(rdi=tcb): generation ended without a stop sequence completing:
; what was still held back is ordinary text after all.
http_stop_finish:
    mov esi,[http_stop_hold_len]
    test esi,esi
    jz .ret
    mov dword [http_stop_hold_len],0
    cmp byte [http_stop_hit],0
    jne .ret
    mov rdx,rdi
    lea rdi,[http_stop_hold]
    jmp http_inner_cb
.ret:
    ret

; http_inner_cb(rdi=bytes_ptr, esi=bytes_len, rdx=tcb) -> eax = 1 / 0 abort
; Direct dispatch to the inner output callback (no indirect branch in M3 audit).
http_inner_cb:
    cmp byte [http_req_stream],0
    jne http_sse_token_cb
    jmp http_buf_token_cb

; http_emit_cb(rdi=bytes_ptr, esi=bytes_len, rdx=tcb) -> eax = 1 / 0 / -1
; Direct dispatch matching [r12+HREQ_STREAM_CB] without an indirect call.
http_emit_cb:
    cmp dword [http_stop_cnt],0
    jne http_stop_cb
    jmp http_inner_cb

; ----------------------------------------------------------------------------
; http_buf_token_cb(rdi=bytes_ptr, esi=bytes_len, rdx=tcb) -> eax = 1 / 0 abort
; Non-streaming collector: appends tokens into http_gen_buf & keeps NIC alive.
; ----------------------------------------------------------------------------
http_buf_token_cb:
    push rbx
    mov rbx,rdx                         ; tcb
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .abort
    mov eax,[http_gen_len]
    mov ecx,HTTP_GEN_BUF_CAP
    sub ecx,eax
    jb .full
    cmp esi,ecx                         ; require whole token piece to fit (no silent drop or UTF-8 split)
    ja .full
    mov ecx,esi
    mov rsi,rdi
    lea rdi,[http_gen_buf]
    add rdi,rax
    add [http_gen_len],ecx
    rep movsb
    call net_poll_rx_only
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .abort
    mov eax,1
    pop rbx
    ret
.full:
    ; Trim any incomplete trailing UTF-8 codepoint left by an earlier BPE piece
    ; so non-streaming JSON output always ends on a valid UTF-8 boundary.
    mov ecx,[http_gen_len]
    test ecx,ecx
    jz .mark_trunc
    lea rdi,[http_gen_buf]
    mov eax,ecx
    dec eax                             ; scan index from last byte backwards
    xor edx,edx                         ; continuation bytes seen (max 3)
.utf8_back:
    movzx esi,byte [rdi+rax]
    test sil,0x80
    jz .mark_trunc                      ; ASCII byte -> already complete
    mov r8d,esi
    and r8d,0xc0
    cmp r8d,0x80
    jne .utf8_lead
    inc edx
    cmp edx,3
    ja .utf8_trim                       ; >3 continuations without lead -> trim
    test eax,eax
    jz .utf8_trim                       ; leading continuation at index 0 -> trim
    dec eax
    jmp .utf8_back
.utf8_lead:
    ; Lead byte at [rdi+rax] with (edx + 1) bytes present in buffer.
    mov r8d,esi
    and r8d,0xe0
    cmp r8d,0xc0
    je .need2
    mov r8d,esi
    and r8d,0xf0
    cmp r8d,0xe0
    je .need3
    mov r8d,esi
    and r8d,0xf8
    cmp r8d,0xf0
    je .need4
    jmp .utf8_trim                      ; invalid lead >= 0xF8
.need2:
    mov r9d,2
    jmp .utf8_cmp
.need3:
    mov r9d,3
    jmp .utf8_cmp
.need4:
    mov r9d,4
.utf8_cmp:
    inc edx                             ; have = continuations + lead
    cmp edx,r9d
    jae .mark_trunc                     ; complete codepoint
.utf8_trim:
    mov [http_gen_len],eax              ; drop incomplete trailing sequence
.mark_trunc:
    mov dword [http_gen_trunc],1
.abort:
    xor eax,eax
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_log_chat_done(edi=client_ip_nbo, rsi=comp_toks, rdx=tps10)
; Prints compact colored LAN request line in left chat pane & COM1 without
; breaking the interactive You> prompt!
; ----------------------------------------------------------------------------
http_log_chat_done:
    push rbx
    push r12
    push r13
    push r14
    mov r12d,edi                        ; client_ip
    mov r13,rsi                         ; comp_toks
    mov r14,rdx                         ; tps10
    mov ebx,[foreground]

    call nl
    mov edi,0x0022d3ee                  ; electric teal
    call ui_set_fg
    say k_lan_log0
    lea rdi,[net_fmt_buf]
    mov esi,r12d
    call net_fmt_ip
    lea rdi,[net_fmt_buf]
    call puts
    say k_lan_log1
    mov rax,r13
    call print_dec
    say k_lan_log2
    mov rax,r14
    xor edx,edx
    mov ecx,10
    div rcx
    push rdx
    call print_dec
    mov al,'.'
    call emit
    pop rax
    call print_dec
    say k_lan_log3
    call nl

    ; Re-display interactive You> prompt if TUI chat is active
    cmp byte [tui_active],0
    je .rest_fg
%ifdef QWEN35_ENGINE
    mov edi,[os_theme+TH_YOU_FG]
%else
    mov edi,0x004ade80                  ; lime green You>
%endif
    call ui_set_fg
    say k_ui_you
.rest_fg:
    mov [foreground],ebx
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; http_handle_chat(rdi=tcb, rsi=body_ptr, edx=body_len)
; Executes real bare-metal Qwen3.5 inference for POST /v1/chat/completions!
; ----------------------------------------------------------------------------
http_handle_chat:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi                         ; tcb

    ; Check inference engine callback is registered
    cmp qword [http_gen_fn],0
    jne .have_eng
    mov rdi,rbx
    lea rsi,[k_http_503]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_noeng]
    mov r8d,K_ERR_NOENG_LEN
    call http_send_simple
    jmp .done

.have_eng:
    ; Parse JSON body
    mov rdi,rsi
    mov esi,edx
    call http_parse_chat_json
    test eax,eax
    jnz .json_ok
    mov rdi,rbx
    lea rsi,[k_http_400]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_badjson]
    mov r8d,K_ERR_BADJSON_LEN
    cmp byte [http_req_bad_param],0
    je .send_400
    lea rcx,[k_err_param]
    mov r8d,K_ERR_PARAM_LEN
    cmp byte [http_req_bad_param],1
    je .send_400
    lea rcx,[k_err_nofit]
    mov r8d,K_ERR_NOFIT_LEN
.send_400:
    call http_send_simple
    jmp .done

.json_ok:
    mov byte [net_in_infer],1
    mov dword [http_utf8_len],0
    mov dword [http_gen_len],0

    ; Prepare http_gen_req struct
    lea r12,[http_gen_req]
    lea rax,[http_msgs]
    mov [r12+HREQ_MSGS_PTR],rax
    mov rax,[http_req_msg_count]
    mov [r12+HREQ_MSG_COUNT],rax
    mov rax,[http_req_max_tokens]
    mov [r12+HREQ_MAX_TOKENS],rax
    mov [r12+HREQ_CB_CTX],rbx
    mov eax,[http_req_temp]
    mov [r12+HREQ_TEMP_MILLI],eax
    mov eax,[http_req_top_p]
    mov [r12+HREQ_TOP_P_MILLI],eax
    mov eax,[http_req_top_k]
    mov [r12+HREQ_TOP_K],eax
    movzx eax,byte [http_req_seed_set]
    mov [r12+HREQ_SEED_SET],eax
    mov rax,[http_req_seed]
    mov [r12+HREQ_SEED],rax

    cmp byte [http_req_stream],0
    je .do_nonstream

    ; === STREAMING SSE MODE ("stream": true) ===
    lea rax,[http_sse_token_cb]
    call .use_cb

    ; Immediately send HTTP/1.1 200 OK SSE headers before first token!
    mov rdi,rbx
    lea rsi,[k_http_sse_hdr]
    mov edx,K_HTTP_SSE_HDR_LEN
    call tcp_send
    test eax,eax
    jz .fin_infer

    ; Invoke bare-metal Qwen3.5 engine!
    mov rdi,r12
    lea rsi,[http_gen_stats]
    call [http_gen_fn]
    call http_tc_settle
    mov rdi,rbx
    call http_stop_finish
    cmp byte [http_stop_hit],1
    jne .sse_carry
    mov qword [http_gen_stats+HSTAT_FINISH],0   ; a stop sequence: "stop"
.sse_carry:

    ; Flush any residual UTF-8 carry bytes
    mov edx,[http_utf8_len]
    test edx,edx
    jz .sse_finish
    mov rdi,rbx
    lea rsi,[http_utf8_carry]
    call http_sse_emit_bytes
    mov dword [http_utf8_len],0

.sse_finish:
    ; Emit final finish_reason chunk + data: [DONE]\n\n
    cmp byte [rbx+TCB_STATE],TCP_CLOSED
    je .log_chat
    lea rdi,[http_sse_buf]
    lea r14,[rdi+HTTP_SSE_BUF_CAP-4]
    cmp qword [http_gen_stats+HSTAT_FINISH],4
    jne .sd_fin
    ; The model called one of the caller's tools: one chunk with the whole call
    lea rdi,[http_resp_buf]
    lea r14,[rdi+HTTP_RESP_BUF_CAP-4]
    lea rsi,[k_sse_pre_a]
    call http_buf_puts
    call http_model_ptr
    call http_buf_puts
    lea rsi,[k_sse_tc_b]
    call http_buf_puts
    mov edx,1
    call http_put_tool_call
    lea rsi,[k_sse_post+1]              ; },"finish_reason":null}]} and the blank line
    call http_buf_puts
    lea rsi,[http_resp_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov rdi,rbx
    call tcp_send
    test eax,eax
    jz .log_chat
    lea rdi,[http_sse_buf]
    lea r14,[rdi+HTTP_SSE_BUF_CAP-4]
.sd_fin:
    lea rsi,[k_sse_done_a]
    call http_buf_puts
    call http_model_ptr
    call http_buf_puts
    lea rsi,[k_sse_done_b]
    call http_buf_puts
    call http_fin_str
    call http_buf_puts
    lea rsi,[k_sse_done_c]
    call http_buf_puts
    cmp byte [http_req_usage],0
    je .sd_tail
    lea rsi,[k_sse_done_a]              ; stream_options.include_usage: one more chunk
    call http_buf_puts
    call http_model_ptr
    call http_buf_puts
    lea rsi,[k_sse_usage_b]
    call http_buf_puts
    mov rax,[http_gen_stats+HSTAT_PROMPT_TOKS]
    call http_buf_u64
    lea rsi,[k_cmpl_3]
    call http_buf_puts
    mov rax,[http_gen_stats+HSTAT_COMP_TOKS]
    call http_buf_u64
    lea rsi,[k_cmpl_4]
    call http_buf_puts
    mov rax,[http_gen_stats+HSTAT_PROMPT_TOKS]
    add rax,[http_gen_stats+HSTAT_COMP_TOKS]
    call http_buf_u64
    lea rsi,[k_sse_usage_end]
    call http_buf_puts
.sd_tail:
    lea rsi,[k_sse_done_tail]
    call http_buf_puts
    lea rsi,[http_sse_buf]
    mov rdx,rdi
    sub rdx,rsi
    mov rdi,rbx
    call tcp_send
    jmp .log_chat

.do_nonstream:
    ; === NON-STREAMING JSON MODE ("stream": false) ===
    mov dword [http_gen_trunc],0
    lea rax,[http_buf_token_cb]
    call .use_cb

    mov rdi,r12
    lea rsi,[http_gen_stats]
    call [http_gen_fn]
    call http_tc_settle
    mov rdi,rbx
    call http_stop_finish
    cmp byte [http_stop_hit],1
    jne .ns_trunc
    mov qword [http_gen_stats+HSTAT_FINISH],0   ; a stop sequence: "stop"
.ns_trunc:
    cmp dword [http_gen_trunc],0
    je .ns_finish_ok
    mov qword [http_gen_stats+HSTAT_FINISH],1
.ns_finish_ok:

    ; Build OpenAI chat.completion JSON in http_resp_buf (reserve 168 B for closing envelope)
    lea rdi,[http_resp_buf]
    lea r14,[rdi+HTTP_RESP_BUF_CAP-168]
    lea rsi,[k_cmpl_0a]
    call http_buf_puts
    call http_model_ptr
    call http_buf_puts
    lea rsi,[k_cmpl_0b]
    call http_buf_puts
    lea rsi,[http_gen_buf]
    mov edx,[http_gen_len]
    call json_escape_append
    test eax,eax
    jz .ns_esc_ok
    mov qword [http_gen_stats+HSTAT_FINISH],1   ; escaped reply hit response buffer: "length"
.ns_esc_ok:
    lea r14,[http_resp_buf+HTTP_RESP_BUF_CAP-4]
    lea rsi,[k_cmpl_1]
    cmp qword [http_gen_stats+HSTAT_FINISH],4
    jne .fr_ok
    lea rsi,[k_cmpl_tc]                 ; close "content", then the call
    call http_buf_puts
    xor edx,edx
    call http_put_tool_call
    lea rsi,[k_cmpl_1+1]
.fr_ok:
    call http_buf_puts
    call http_fin_str
    call http_buf_puts
    lea rsi,[k_cmpl_2]
    call http_buf_puts
    mov rax,[http_gen_stats+HSTAT_PROMPT_TOKS]
    call http_buf_u64
    lea rsi,[k_cmpl_3]
    call http_buf_puts
    mov rax,[http_gen_stats+HSTAT_COMP_TOKS]
    call http_buf_u64
    lea rsi,[k_cmpl_4]
    call http_buf_puts
    mov rax,[http_gen_stats+HSTAT_PROMPT_TOKS]
    add rax,[http_gen_stats+HSTAT_COMP_TOKS]
    call http_buf_u64
    lea rsi,[k_cmpl_5]
    call http_buf_puts

    lea rcx,[http_resp_buf]
    mov r8,rdi
    sub r8,rcx
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_json]
    call http_send_simple

.log_chat:
    mov edi,[rbx+TCB_RIP]
    mov rsi,[http_gen_stats+HSTAT_COMP_TOKS]
    mov rdx,[http_gen_stats+HSTAT_TPS10]
    call http_log_chat_done

.fin_infer:
    mov byte [net_in_infer],0
    jmp .done
; rax = the callback for this reply; with "stop" sequences the filter goes in front
.use_cb:
    mov dword [http_stop_hold_len],0
    mov byte [http_stop_hit],0
    cmp dword [http_stop_cnt],0
    je .cb_set
    lea rax,[http_stop_cb]
.cb_set:
    mov [r12+HREQ_STREAM_CB],rax
    ret
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
%define HTTP_SEEN_HOST   1
%define HTTP_SEEN_LENGTH 2
%define HTTP_SEEN_AUTH   4
%define HTTP_AUTHORIZED  8
%define HTTP_EXPECT      16
%define HTTP_SEEN_CT     32
%define HTTP_CT_JSON     64

%ifdef QWEN35_ENGINE
; edi = caller supplied a system message. Return the HTTP tool permission.
http_tools_allowed:
    xor eax,eax
    test edi,edi
    jnz .done
    cmp byte [http_req_json],0
    jne .done
    cmp byte [http_req_tc_none],0
    jne .done
    cmp byte [agent_http_tools],1
    jne .done
    movzx eax,byte [agent_tools_on]
.done:
    ret

; ----------------------------------------------------------------------------
; http_apply_sampling(rdi=req_ptr): apply the request's temperature / top_p / top_k /
; seed to the engine. Does nothing when the request gave none of them. Sets
; agent_http_sampled so http_restore_sampling puts the console's setting back.
; ----------------------------------------------------------------------------
http_apply_sampling:
    cmp byte [http_req_json],0          ; JSON mode: see .have_p
    jne .apply
    mov eax,[rdi+HREQ_TEMP_MILLI]
    and eax,[rdi+HREQ_TOP_P_MILLI]
    cmp eax,-1
    jne .apply
    mov eax,[rdi+HREQ_TOP_K]
    or eax,[rdi+HREQ_SEED_SET]
    jz .ret
.apply:
    mov byte [agent_http_sampled],1
    mov eax,[rdi+HREQ_TEMP_MILLI]
    cmp eax,-1
    jne .have_t
    mov eax,[agent_temp_milli]
.have_t:
    xor esi,esi                         ; top-p: engine default unless given
    mov ecx,[rdi+HREQ_TOP_P_MILLI]
    cmp ecx,-1
    je .have_p
    test ecx,ecx
    jnz .p_bits
    xor eax,eax                         ; top_p 0 = only the most likely token: greedy
    jmp .have_p
.p_bits:
    cvtsi2ss xmm0,ecx
    divss xmm0,[k_net_f1000]
    movd esi,xmm0
.have_p:
    mov edx,[rdi+HREQ_TOP_K]
    cmp byte [http_req_json],0
    je .t_bits
    test eax,eax
    jnz .t_bits
    ; JSON mode works in the sampler, which greedy decoding skips: the same choice
    ; (the most likely token that is allowed) is the sampler with top-k 1.
    mov eax,1000
    mov edx,1
.t_bits:
    cvtsi2ss xmm0,eax
    divss xmm0,[k_net_f1000]
    movd eax,xmm0
    xor ecx,ecx
    cmp dword [rdi+HREQ_SEED_SET],0
    je .set
    mov rcx,0x9e3779b97f4a7c15          ; any seed, 0 included, to a nonzero RNG state
    xor rcx,[rdi+HREQ_SEED]
    jnz .set
    inc rcx
.set:
    mov edi,eax
    jmp llm_hal_set_sampling
.ret:
    ret

; http_restore_sampling(): after the request, back to the console's /temp and the
; engine's default top-p / top-k. The RNG just carries on.
http_restore_sampling:
    cmp byte [agent_http_sampled],0
    je .ret
    mov byte [agent_http_sampled],0
    cvtsi2ss xmm0,dword [agent_temp_milli]
    divss xmm0,[k_net_f1000]
    movd edi,xmm0
    xor esi,esi
    xor edx,edx
    xor ecx,ecx
    jmp llm_hal_set_sampling
.ret:
    ret
%endif

; Generate two independent hardware-random words once during NIC startup.
; Keep protected routes closed if CPUID or either RDRAND retry loop fails.
http_init_token:
    cmp byte [http_token],0             ; network reinitialization in the same boot
    jne .ready
    push rbx
    lea rdi,[http_token]
    mov eax,1
    cpuid
    bt ecx,30
    jnc .unavailable
    lea rsi,[k_hex_digits]
    mov r8d,2
.word:
    mov ecx,10
.retry:
    rdrand rax
    jc .encode
    pause
    loop .retry
    jmp .unavailable
.encode:
    mov ecx,16
.nibble:
    rol rax,4
    mov edx,eax
    and edx,15
    mov dl,[rsi+rdx]
    mov [rdi],dl
    inc rdi
    loop .nibble
    dec r8d
    jnz .word
    mov byte [rdi],0
    pop rbx
    ret
.unavailable:
    mov byte [http_token],0
    pop rbx
.ready:
    ret

; Consume a space-terminated request-line word before r15.
http_request_word:
    mov rdx,rdi
.scan:
    cmp rdi,r15
    jae .bad
    mov al,[rdi]
    inc rdi
    cmp al,' '
    je .end
    jb .bad
    cmp al,126
    ja .bad
    jmp .scan
.end:
    lea rax,[rdi-1]
    sub rax,rdx
    jz .bad
    clc
    ret
.bad:
    stc
    ret

; http_try_handle(rdi=tcb) -> eax = 1 handled (response sent + closed) / 0 wait
; ----------------------------------------------------------------------------
http_try_handle:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,80
    ; Method and path slices, body length, header end offset, formatted Host.
    mov rbx,rdi
    mov r12,[rbx+TCB_RX_PTR]
    mov r13d,[rbx+TCB_RX_LEN]
    cmp r13d,TCP_RX_BUF_CAP
    ja .too_large
    cmp r13d,4
    jb .wait
    lea r15,[r12+r13-4]
    mov rdi,r12
.find_end:
    cmp dword [rdi],0x0a0d0a0d
    je .found_hdr
    inc rdi
    cmp rdi,r15
    jbe .find_end
    cmp r13d,16384
    jb .wait
    jmp .bad_req

.found_hdr:
    lea r15,[rdi+2]                     ; first byte of terminating empty line
    lea rax,[rdi+4]
    sub rax,r12
    cmp eax,16384
    ja .bad_req
    mov [rsp+40],rax
    mov qword [rsp+32],0
    xor ebp,ebp                         ; HTTP_SEEN_* flags

    mov [rsp],r12
    mov rdi,r12
    call http_request_word
    jc .bad_req
    mov [rsp+8],rax
    mov [rsp+16],rdi
    call http_request_word
    jc .bad_req
    mov [rsp+24],rax
    ; Ignore query parameters for routing.
    mov rdx,[rsp+16]
    xor ecx,ecx
.query:
    cmp rcx,rax
    jae .version
    cmp byte [rdx+rcx],'?'
    je .end_path
    inc ecx
    jmp .query
.end_path:
    mov [rsp+24],rcx
.version:
    lea r14,[rdi+10]
    cmp r14,r15
    ja .bad_req
    mov rax,'HTTP/1.1'
    cmp [rdi],rax
    jne .bad_req
    cmp word [rdi+8],0x0a0d
    jne .bad_req

    lea rdi,[rsp+48]
    mov esi,[net_ip]
    call net_fmt_ip
    mov dword [rax],':808'
    mov word [rax+4],'0'

.header:
    cmp r14,r15
    je .headers_done
    mov r8,r14                          ; field name
.name:
    cmp r14,r15
    jae .bad_req
    mov al,[r14]
    inc r14
    cmp al,':'
    je .value
    ; HTTP field-name is a nonempty ASCII token.
    cmp al,33
    jb .bad_req
    cmp al,126
    ja .bad_req
    lea rsi,[k_hdr_separators]
    movzx edx,al
    bt dword [rsi],edx
    jc .bad_req
    jmp .name
.value:
    mov rcx,r14
    sub rcx,r8                          ; length including colon
    cmp ecx,1
    je .bad_req
    mov r10,r14
.scan_value:
    cmp r14,r15
    jae .bad_req
    mov al,[r14]
    inc r14
    cmp al,13
    je .cr
    cmp al,9
    je .scan_value
    cmp al,32
    jb .bad_req
    cmp al,127
    jne .scan_value
    jmp .bad_req
.cr:
    lea r11,[r14-1]                     ; exclusive value end
    cmp r14,r15
    jae .bad_req
    cmp byte [r14],10
    jne .bad_req
    inc r14
.trim_left:
    cmp r10,r11
    jae .classify
    cmp byte [r10],' '
    je .skip_left
    cmp byte [r10],9
    jne .trim_right
.skip_left:
    inc r10
    jmp .trim_left
.trim_right:
    cmp byte [r11-1],' '
    je .skip_right
    cmp byte [r11-1],9
    jne .classify
.skip_right:
    dec r11
    jmp .trim_right                     ; first non-OWS byte bounds this loop

.classify:
    mov rdi,r8
%macro http_field 2
    cmp ecx,%1_len
    jne %%next
    lea rsi,[%1]
    call http_istarts
    test eax,eax
    jnz %2
%%next:
%endmacro
    http_field k_hdr_host,.host
    http_field k_hdr_cl,.length
    http_field k_hdr_ct,.content_type
    http_field k_hdr_auth,.auth
    http_field k_hdr_transfer,.bad_req
    http_field k_hdr_expect,.expect
    jmp .header

.host:
    test ebp,HTTP_SEEN_HOST
    jnz .bad_req
    or ebp,HTTP_SEEN_HOST
    mov rdi,r10
    mov rsi,r11
    sub rsi,r10
    lea rdx,[rsp+48]
    call http_slice_eq
    test eax,eax
    jz .bad_req
    jmp .header
.length:
    test ebp,HTTP_SEEN_LENGTH
    jnz .bad_req
    or ebp,HTTP_SEEN_LENGTH
    cmp r10,r11
    je .bad_req
    mov ecx,TCP_RX_BUF_CAP
    sub ecx,[rsp+40]                    ; exact space after the final CRLF
    xor eax,eax
.digit:
    movzx edx,byte [r10]
    sub edx,'0'
    cmp edx,9
    ja .bad_req
    imul eax,10                         ; previous value <= TCP_RX_BUF_CAP
    add eax,edx
    cmp eax,ecx
    ja .too_large
    inc r10
    cmp r10,r11
    jb .digit
    mov [rsp+32],rax
    jmp .header
.content_type:
    test ebp,HTTP_SEEN_CT
    jnz .bad_req
    or ebp,HTTP_SEEN_CT
    mov rax,r11
    sub rax,r10
    cmp rax,16
    jb .header
    mov rdi,r10
    lea rsi,[k_ct_json]
    mov ecx,16
    call http_istarts
    test eax,eax
    jz .header
    mov rax,r11
    sub rax,r10
    cmp rax,16
    je .ct_ok
    mov al,[r10+16]
    cmp al,';'
    je .ct_ok
    cmp al,' '
    je .ct_ok
    cmp al,9
    jne .header
.ct_ok:
    or ebp,HTTP_CT_JSON
    jmp .header
.auth:
    test ebp,HTTP_SEEN_AUTH
    jnz .bad_req
    or ebp,HTTP_SEEN_AUTH
    sub r11,r10
    cmp r11,39
    jne .header
    mov rdi,r10
    lea rsi,[k_bearer]
    mov ecx,7
    call http_istarts
    test eax,eax
    jz .header
    cmp byte [http_token],0
    je .header                          ; no hardware entropy
    lea rsi,[http_token]
    xor edx,edx
    xor ecx,ecx
.compare_token:
    mov al,[r10+rcx+7]
    xor al,[rsi+rcx]
    or dl,al
    inc ecx
    cmp ecx,32
    jb .compare_token
    test dl,dl
    jnz .header
    or ebp,HTTP_AUTHORIZED
    jmp .header
.expect:
    mov rdi,r10
    mov rax,r11
    sub rax,r10
    cmp eax,12
    jne .bad_req
    lea rsi,[k_expect_100]
    mov ecx,12
    call http_istarts
    test eax,eax
    jz .bad_req
    or ebp,HTTP_EXPECT
    jmp .header

.headers_done:
    test ebp,HTTP_SEEN_HOST
    jz .bad_req
    ; OPTIONS has no cross-origin permissions.
    mov rdi,[rsp+0]
    mov esi,[rsp+8]
    lea rdx,[k_m_options]
    call http_slice_eq
    test eax,eax
    jz .chk_get
    mov rdi,rbx
    lea rsi,[k_http_204_opts]
    mov edx,K_HTTP_204_OPTS_LEN
    call tcp_send
    jmp .finish_conn

.chk_get:
    mov rdi,[rsp+0]
    mov esi,[rsp+8]
    lea rdx,[k_m_get]
    call http_slice_eq
    test eax,eax
    jz .chk_post

    ; GET /health
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_health]
    call http_slice_eq
    test eax,eax
    jz .chk_models
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_json]
    lea rcx,[k_health]
    mov r8d,K_HEALTH_LEN
    call http_send_simple
    jmp .finish_conn

.chk_models:
    ; GET /v1/models (dynamic GGUF model name when available!)
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_models]
    call http_slice_eq
    test eax,eax
    jz .chk_shot
    test ebp,HTTP_AUTHORIZED
    jz .unauthorized
    lea rdi,[http_resp_buf]
    lea r14,[rdi+512]
    lea rsi,[k_models_0]
    call http_buf_puts
    call http_model_ptr
    call http_buf_puts
    lea rsi,[k_models_1]
    call http_buf_puts
    lea rcx,[http_resp_buf]
    mov r8,rdi
    sub r8,rcx
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_json]
    call http_send_simple
    jmp .finish_conn

.chk_shot:
%ifdef HTTP_HAS_FB
    ; GET /screenshot (what is on the screen, chat included: token required)
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_shot]
    call http_slice_eq
    test eax,eax
    jz .chk_apps
    test ebp,HTTP_AUTHORIZED
    jz .unauthorized
    cmp qword [fb],0
    je .not_found
    cmp dword [width],0
    je .not_found
    cmp dword [height],0
    je .not_found
    mov rdi,rbx
    call http_send_screenshot
    jmp .finish_conn
%endif

.chk_apps:
%ifdef QWEN35_ENGINE
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_preview]
    call http_slice_eq
    test eax,eax
    jz .app_name
    test ebp,HTTP_AUTHORIZED
    jz .unauthorized
    lea rcx,[web_ui_ram_buf]
    mov r8d,[web_ui_ram_len]
    jmp .sandbox_page
.app_name:
    ; GET /apps/<name> -> serve lang="web" HTML/JS app directly from RAM-FS!
    cmp qword [rsp+24],7
    jb .chk_root
    mov rdi,[rsp+16]
    lea rsi,[k_p_apps_pre]
    mov ecx,6
    call http_istarts
    test eax,eax
    jz .chk_root
    test ebp,HTTP_AUTHORIZED
    jz .unauthorized
    mov rdi,[rsp+16]
    add rdi,6
    mov esi,[rsp+24]
    sub esi,6
    call app_fs_find_web
    test rax,rax
    jz .not_found
    mov rcx,rax
    mov r8d,edx
.sandbox_page:
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_sandbox]
    call http_send_simple
    jmp .finish_conn
%endif

.chk_root:
    ; GET / or GET /index.html
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_root]
    call http_slice_eq
    test eax,eax
    jnz .serve_ui
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_index]
    call http_slice_eq
    test eax,eax
    jz .not_found
.serve_ui:
    mov rdi,rbx
    lea rsi,[k_http_200]
    lea rdx,[k_ct_html]
    lea rcx,[k_web_ui_html]
    mov r8d,K_WEB_UI_HTML_LEN
    call http_send_simple
    jmp .finish_conn

.chk_post:
    mov rdi,[rsp+0]
    mov esi,[rsp+8]
    lea rdx,[k_m_post]
    call http_slice_eq
    test eax,eax
    jz .not_found

    ; POST /v1/chat/completions
    mov rdi,[rsp+16]
    mov esi,[rsp+24]
    lea rdx,[k_p_chat]
    call http_slice_eq
    test eax,eax
    jz .not_found

    mov rdi,rbx
    test ebp,HTTP_AUTHORIZED
    jz .unauthorized
    test ebp,HTTP_CT_JSON
    jz .unsupported_media
    test ebp,HTTP_SEEN_LENGTH
    jz .bad_req
    mov rax,[rsp+40]
    add rax,[rsp+32]
    cmp r13,rax
    jae .body_ready
    test ebp,HTTP_EXPECT
    jz .wait
    test byte [rbx+TCB_FLAGS],TCB_F_CONT_SENT
    jnz .wait
    or byte [rbx+TCB_FLAGS],TCB_F_CONT_SENT
    lea rsi,[k_http_100]
    mov edx,K_HTTP_100_LEN
    call tcp_send
    jmp .wait
.body_ready:
    or byte [rbx+TCB_FLAGS],TCB_F_HTTP_DONE
    mov rsi,r12
    add rsi,[rsp+40]                    ; body_ptr
    mov edx,[rsp+32]                    ; body_len
    call http_handle_chat
    jmp .finish_conn

.too_large:
    lea rsi,[k_http_413]
    lea rcx,[k_err_large]
    mov r8d,K_ERR_LARGE_LEN
    jmp .error
.unsupported_media:
    lea rsi,[k_http_415]
    lea rcx,[k_err_ct]
    mov r8d,K_ERR_CT_LEN
    jmp .error
.unauthorized:
    lea rsi,[k_http_401]
    lea rcx,[k_err_auth]
    mov r8d,K_ERR_AUTH_LEN
    jmp .error
.bad_req:
    lea rsi,[k_http_400]
    lea rcx,[k_err_badreq]
    mov r8d,K_ERR_BADREQ_LEN
.error:
    mov rdi,rbx
    lea rdx,[k_ct_json]
    call http_send_simple
    jmp .finish_conn

.not_found:
    mov rdi,rbx
    lea rsi,[k_http_404]
    lea rdx,[k_ct_json]
    lea rcx,[k_err_notfound]
    mov r8d,K_ERR_NOTFOUND_LEN
    call http_send_simple

.finish_conn:
    or byte [rbx+TCB_FLAGS],TCB_F_HTTP_DONE
    inc qword [http_req_count]
    mov rdi,rbx
    call tcp_flush_and_close
    mov eax,1
    jmp .out

.wait:
    xor eax,eax
.out:
    add rsp,80
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
