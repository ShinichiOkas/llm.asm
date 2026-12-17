; load/load_data.inc: the strings and tables the loader, HTTP client, GGUF
; check and net stack print or read (bmload.asm and the BM-B M3 image).
; Needs manifest.inc on the include path (tests/bmload_manifest.py).

k_get: db '] GET http://',0
k_comma: db ', ',0
k_bytes_nl: db ' bytes',13,10,0
k_alloc_fail: db '  AllocatePages failed: ',0
k_buffer: db '  buffer 0x',0
k_dash: db '-0x',0
k_paren: db ' (',0
k_freed:         db '  freed (',0
k_pages_nl: db ' pages)',13,10,0
k_cr_sp: db 13,'  ',0
k_slash: db ' / ',0
k_mib: db ' MiB   ',0
k_got: db '  got ',0
k_bytes_in: db ' bytes in ',0
k_eq: db ' = ',0
k_ooo: db ' (out-of-order drops ',0
k_mbps: db ' MB/s',0
k_s: db ' s',0
k_sha: db '  sha256 ',0
k_match: db 13,10,'  sha256 MATCH (',0
k_mismatch: db 13,10,'  sha256 MISMATCH, expected ',0
k_no_parser: db '  no parser for this architecture',13,10,0
k_parse_bad: db '  parser REJECTED the file ',0
k_http_fail: db '  transfer FAILED: E',0
k_http_at: db ' at byte ',0
k_http_status: db ', HTTP status ',0
k_http_tcp: db ', tcp state ',0
k_file_fail: db '  FILE FAIL',13,10,0
k_file_pass: db '  FILE PASS',13,10,0
k_result: db 'RESULT: ',0
k_pass: db 'PASS ',0
k_fail: db 'FAIL ',0
k_files_ok: db ' files loaded and verified. q or Esc resets.',13,10,0
k_stopping: db 'Stopping: SNP Shutdown/Stop.',13,10,0
k_hold: db 'Network unavailable; holding 60 s.',13,10,0
k_reset: db 'ResetSystem(cold).',13,10,0
k_crlf: db 13,10,0
k_hex: db '0123456789ABCDEF'
k_ui_you: db 'You> ',0
k_hg_get: db 'GET /',0
k_hg_host: db ' HTTP/1.1',13,10,'Host: ',0
k_hg_tail: db 13,10,'User-Agent: llm.asm-bmload',13,10,'Connection: close',13,10,13,10,0
k_hg_clen: db 'content-length:',0
k_gc_dense: db '  dense gg_parse ok:',0
k_gc_q35: db '  qwen35 gg_open ok:',0
k_gc_tensors: db ' tensors ',0
k_gc_layers: db ' layers ',0
k_gc_dim: db ' dim ',0
k_gc_ffn: db ' ffn ',0
k_gc_heads: db ' heads ',0
k_gc_kv: db ' kv ',0
k_gc_vocab: db ' vocab ',0
k_gc_plan: db '  VRAM plan ',0
k_gc_bytes: db ' bytes',0
k_gc_tied: db ' tied ',0
k_gc_embt: db ' emb type ',0
k_gc_qt: db ' attn_q type ',0
k_gc_dataoff: db ' data offset ',0
k_gc_databytes: db ' data bytes ',0
k_gc_maxend: db '  furthest tensor end ',0
k_gc_largest: db ', largest ',0
k_gc_types: db '  ggml types t<id>:<count> ',0
k_gc_first: db '  first ',0
k_gc_last: db ', last ',0
%include "manifest.inc"
%include "load/sha256_data.inc"
%include "drivers/net_snp/snp_data.inc"
%include "net/net_data.inc"
%include "net/web_ui.inc"
