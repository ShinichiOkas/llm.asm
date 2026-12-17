section .bss
alignb 8
raw: resb ABI_MAX_PIECE * MAX_GEN
; JSON escapes use at most 6 bytes per input byte; malformed UTF-8 uses 3.
wire: resb ABI_MAX_PIECE * MAX_GEN * 6 + 8192
raw_len: resq 1
emitted: resq 1
safe_end: resq 1
created: resq 1
prompt_tokens: resq 1
cached_tokens: resq 1
completion_tokens: resq 1
finished: resd 1                       ; 0 generating, 1 stop, 2 length
section .rodata
hex_digits: db '0123456789abcdef'
section .text
; Copy a JSON string's contents. Input rsi..rdx, output rdi. At a streaming
; boundary r10d=0 leaves an incomplete trailing UTF-8 scalar for the next token.
escape_span:
    cmp rsi, rdx
    jae .ret
    movzx eax, byte [rsi]
    cmp eax, 128
    jae .unicode
    inc rsi
    cmp al, '"'
    je .slash
    cmp al, 92
    je .slash
    cmp al, 32
    jae .byte
    mov r11d, eax
    mov eax, 0x3030755c                ; \u00
    stosd
    mov eax, r11d
    shr eax, 4
    mov al, [hex_digits+rax]
    stosb
    and r11d, 15
    mov al, [hex_digits+r11]
    jmp .byte
.slash:
    mov byte [rdi], 92
    inc rdi
.byte:
    stosb
    jmp escape_span
.unicode:
    call utf8_width
    test eax, eax
    js .replace
    jnz .valid
    test r10d, r10d
    jz .ret
    mov rsi, rdx
    jmp .replacement
.replace:
    inc rsi
.replacement:
    mov word [rdi], 0xbfef
    mov byte [rdi+2], 0xbd
    add rdi, 3
    jmp escape_span
.valid:
    mov ecx, eax
    rep movsb
    jmp escape_span
.ret:
    ret
json_model:
    mov rsi, [model]
    mov rdx, [model_len]
    add rdx, rsi
    mov r10d, 1
    jmp escape_span
%macro http_ok 1
    put 'HTTP/1.1 200 OK',13,10,'Content-Type: ',%1,13,10
    call connection_header
    put 'Content-Length: '
    mov [rbx+Client.length_field], rdi
    put '00000000',13,10,13,10
%endmacro
connection_header:
    cmp dword [rbx+Client.keep], 0
    je .close
    put 'Connection: keep-alive',13,10
    ret
.close:
    put 'Connection: close',13,10
    ret
seal_length:
    mov rsi, [rbx+Client.length_field]
    test rsi, rsi
    jz .ret
    lea rcx, [rsi+12]
    mov rax, rdi
    sub rax, rcx
    add rsi, 8
    mov ecx, 10
.digit:
    xor edx, edx
    div rcx
    add dl, '0'
    dec rsi
    mov [rsi], dl
    test rax, rax
    jnz .digit
.ret:
    ret
get_response:
    lea rdi, [rbx+Client.small]
    cmp eax, 3
    je .metrics
    http_ok 'application/json'
    cmp qword [rbx+Client.route], 1
    je .health
    put '{"object":"list","data":[{"id":"'
    call json_model
    put '","object":"model","created":0,"owned_by":"local"}]}'
    jmp small_response
.health:
    put '{"status":"ok"}'
    jmp small_response
.metrics:
    http_ok 'text/plain; version=0.0.4'
%macro metric 2
    put %1,' '
    mov rax, [%2]
    call decimal
    mov al, 10
    stosb
%endmacro
    metric 'http_requests_total',requests
    metric 'prefix_cache_hit_tokens_total',cache_hits
    metric 'completion_tokens_total',generated
    metric 'client_aborts_total',aborted
    jmp small_response

too_large:
    mov eax, 413
    jmp http_error
bad_request:
    mov eax, 400
http_error:
    mov dword [rbx+Client.keep], 0
    mov qword [rbx+Client.length_field], 0
    lea rdi, [rbx+Client.small]
    mov ebp, eax
    put 'HTTP/1.1 '
    mov eax, ebp
    cmp eax, 1004
    jne .status
    mov eax, 404
.status:
    call decimal
    cmp ebp, 400
    jne .not_found
    put ' Bad Request'
    jmp .body
.not_found:
    cmp ebp, 1004
    je .missing
    cmp ebp, 404
    jne .method
.missing:
    put ' Not Found'
    jmp .body
.method:
    cmp ebp, 405
    jne .length
    put ' Method Not Allowed'
    put 13,10,'Allow: '
    cmp qword [rbx+Client.route], 0
    je .all_methods
    cmp qword [rbx+Client.route], 4
    jb .get_method
    put 'POST'
    jmp .body
.get_method:
    put 'GET'
    jmp .body
.all_methods:
    put 'GET, POST'
    jmp .body
.length:
    cmp ebp, 411
    jne .large
    put ' Length Required'
    jmp .body
.large:
    cmp ebp, 413
    jne .expect
    put ' Content Too Large'
    jmp .body
.expect:
    cmp ebp, 417
    jne .engine
    put ' Expectation Failed'
    jmp .body
.engine:
    put ' Bad Gateway'
.body:
    put 13,10,'Connection: close',13,10,'Content-Type: application/json',13,10,13,10
    cmp ebp, 1004
    jne .generic
    put '{"error":{"message":"Unknown model","type":"invalid_request_error","code":"model_not_found"}}'
    jmp small_response
.generic:
    cmp ebp, 502
    je .backend_error
    put '{"error":{"message":"Invalid or unsupported request","type":"invalid_request_error","code":'
    jmp .code
.backend_error:
    put '{"error":{"message":"Inference backend failed","type":"server_error","code":'
.code:
    mov eax, ebp
    call decimal
    put '}}'
small_response:
    call seal_length
    lea rsi, [rbx+Client.small]
    mov eax, SEND_FINAL
    jmp queue_bytes

; OpenAI envelope shared by text/chat, ordinary/streaming, and usage events.
envelope:
    put '{"id":"'
    cmp dword [chat], 0
    je .text_id
    put 'chat'
.text_id:
    put 'cmpl-'
    mov rax, [rbx+Client.ticket]
    call decimal
    put '","object":"'
    cmp dword [chat], 0
    je .text
    put 'chat.completion'
    cmp dword [streaming], 0
    je .metadata
    put '.chunk'
    jmp .metadata
.text:
    put 'text_completion'
.metadata:
    put '","created":'
    mov rax, [created]
    call decimal
    put ',"model":"'
    call json_model
    put '","choices":['
    ret
usage_fields:
    put '"usage":{"prompt_tokens":'
    mov rax, [prompt_tokens]
    call decimal
    put ',"completion_tokens":'
    mov rax, [completion_tokens]
    call decimal
    put ',"total_tokens":'
    mov rax, [prompt_tokens]
    add rax, [completion_tokens]
    call decimal
    put ',"prompt_tokens_details":{"cached_tokens":'
    mov rax, [cached_tokens]
    call decimal
    put '}}'
    ret
reason:
    cmp dword [finished], 2
    je .length
    put '"stop"'
    ret
.length:
    put '"length"'
    ret
start_response:
    cmp dword [streaming], 0
    je ask_token
    mov edi, wire
    put 'HTTP/1.1 200 OK',13,10,'Content-Type: text/event-stream',13,10,'Cache-Control: no-cache',13,10
    call connection_header
    cmp dword [rbx+Client.keep], 0
    je .header_end
    put 'Transfer-Encoding: chunked',13,10
.header_end:
    put 13,10
    call open_chunk
    cmp dword [chat], 0
    je stream_next
    put 'data: '
    call envelope
    put '{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]'
    call close_event
stream_next:
    call seal_chunk
    mov esi, wire
    mov eax, SEND_NEXT
    jmp queue_bytes

; Chunk framing is orthogonal to the SSE event boundaries. Reservations are
; private to the active client and remain valid across partial socket writes.
open_chunk:
    cmp dword [rbx+Client.keep], 0
    je .ret
    mov [rbx+Client.chunk_field], rdi
    add rdi, 10                        ; 8 hex digits and CRLF
.ret:
    ret
seal_chunk:
    cmp dword [rbx+Client.keep], 0
    je .ret
    mov rsi, [rbx+Client.chunk_field]
    mov rax, rdi
    sub rax, rsi
    sub rax, 10
    jz .empty
    mov ecx, 8
.hex:
    mov edx, eax
    and edx, 15
    mov dl, [hex_digits+rdx]
    mov [rsi+rcx-1], dl
    shr eax, 4
    loop .hex
    mov word [rsi+8], 0x0a0d
    put 13,10
.ret:
    ret
.empty:
    mov rdi, rsi                       ; header-only write for text streaming
    ret
last_chunk:
    call seal_chunk
    cmp dword [rbx+Client.keep], 0
    je .ret
    put '0',13,10,13,10
.ret:
    ret

close_event:
    cmp dword [include_usage], 0
    je .end
    put ',"usage":null'
.end:
    put '}',10,10
    ret

; Scan the newly available region plus any withheld partial stop/UTF-8.
; Keep the earliest matching stop. A partial stop is withheld until it can
; either be completed or disproved by the following token.
token_received:
    inc qword [completion_tokens]
    inc qword [generated]
    mov r14, [raw_len]
    lea rdi, [raw+r14]
    mov rsi, ipc_rx+ABI_HEADER
    mov ecx, [ipc_rx+4]
    add r14, rcx
    rep movsb
    mov [raw_len], r14
    mov [safe_end], r14
    mov r12, [emitted]
    cmp qword [stop_count], 0
    je .tested
.offset:
    cmp r12, r14
    jae .tested
    xor r13d, r13d
.stop:
    mov rax, [stops+r13*8]
    mov rcx, [rax+J_LEN]
    mov rsi, [rax+J_DATA]
    lea rdi, [raw+r12]
    mov rdx, r14
    sub rdx, r12
    cmp rcx, rdx
    cmova rcx, rdx
    repe cmpsb
    jne .advance
    cmp rdx, [rax+J_LEN]
    jae .matched
    cmp r12, [safe_end]
    jae .advance
    mov [safe_end], r12
.advance:
    inc r13d
    cmp r13, [stop_count]
    jb .stop
    inc r12
    jmp .offset
.matched:
    mov [raw_len], r12
    jmp finish_stop
.tested:
    mov eax, [completion_tokens]
    cmp eax, [max_tokens]
    jae finish_length
    cmp dword [streaming], 0
    jne .stream
    mov rax, [safe_end]
    mov [emitted], rax
    jmp ask_token
.stream:
    mov edi, wire
    call open_chunk
    mov r15, rdi
    call content_event
    cmp rdi, r15
    je ask_token
    jmp stream_next

; Append a data frame only if at least one complete scalar can be emitted.
content_event:
    mov rbp, rdi
    mov rax, [emitted]
    cmp rax, [safe_end]
    jae .ret
    put 'data: '
    call envelope
    cmp dword [chat], 0
    je .text
    put '{"index":0,"delta":{"content":"'
    jmp .bytes
.text:
    put '{"index":0,"logprobs":null,"text":"'
.bytes:
    mov rsi, [emitted]
    add rsi, raw
    mov rdx, [safe_end]
    add rdx, raw
    mov r10d, [finished]
    call escape_span
    sub rsi, raw
    cmp rsi, [emitted]
    je .empty
    mov [emitted], rsi
    cmp dword [chat], 0
    je .text_end
    put '"}'
    jmp .choice
.text_end:
    put '"'
.choice:
    put ',"finish_reason":null}]'
    call close_event
.ret:
    ret
.empty:
    mov rdi, rbp
    ret

finish_length:
    mov dword [finished], 2
    jmp finish_response
finish_stop:
    mov dword [finished], 1
finish_response:
    call cancel_if_idle                ; EOS already released the engine
    mov rax, [raw_len]
    mov [safe_end], rax
    mov edi, wire
    cmp dword [streaming], 0
    jne .sse
    http_ok 'application/json'
    call envelope
    cmp dword [chat], 0
    je .text
    put '{"index":0,"message":{"role":"assistant","content":"'
    jmp .body
.text:
    put '{"index":0,"logprobs":null,"text":"'
.body:
    mov esi, raw
    mov rdx, [raw_len]
    add rdx, rsi
    mov r10d, 1
    call escape_span
    put '"'
    cmp dword [chat], 0
    je .choice
    put '}'
.choice:
    put ',"finish_reason":'
    call reason
    put '}],'
    call usage_fields
    put '}'
    call seal_length
    jmp .send
.sse:
    call open_chunk
    call content_event
    put 'data: '
    call envelope
    cmp dword [chat], 0
    je .text_end
    put '{"index":0,"delta":{},"finish_reason":'
    jmp .end_reason
.text_end:
    put '{"index":0,"logprobs":null,"text":"","finish_reason":'
.end_reason:
    call reason
    put '}]'
    call close_event
    cmp dword [include_usage], 0
    je .done
    put 'data: '
    call envelope
    put '],'
    call usage_fields
    put '}',10,10
.done:
    put 'data: [DONE]',10,10
    call last_chunk
.send:
    mov esi, wire
    mov eax, SEND_FINAL
    jmp queue_bytes
