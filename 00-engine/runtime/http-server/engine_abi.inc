; Engine ABI v1. Two byte-stream pipes: child reads stdin, writes stdout.
; Little endian 16-byte header: u32 kind, u32 payload length, u64 request ID.
; Exactly one command outstanding. Each yields exactly one reply with same ID.
; BEGIN supersedes previous context; backend may reuse matching prefix KV.
; READY must report actual token counts. NEXT performs at most one decode.
; CANCEL drops transient decode state and emits ACK, including after early stop.
; Engines inherit stderr for diagnostics. Closure of stdin means shutdown.
%define ABI_HEADER 16
%define ABI_BEGIN  0x1001       ; u32 max_tokens, f32 temperature, rendered UTF-8
%define ABI_NEXT   0x1002       ; empty
%define ABI_CANCEL 0x1003       ; empty
%define ABI_READY  0x1101       ; u32 prompt_tokens, u32 cached_tokens
%define ABI_TOKEN  0x1102       ; raw bytes of exactly one token (can split UTF-8)
%define ABI_END    0x1103       ; empty (model EOS)
%define ABI_ACK    0x1104       ; empty
%define ABI_ERROR  0x1105       ; empty (recoverable request error, context closed)
%define ABI_MAX_PROMPT 131072
%define ABI_MAX_PIECE 4096
