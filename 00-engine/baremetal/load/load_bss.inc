; load/load_bss.inc: the loader's, HTTP client's, GGUF check's and net
; stack's state (bmload.asm and the BM-B M3 image). Needs reserve_align and
; LOAD_FILES (manifest_defs.inc). LOAD_NO_GGUF_CHECK leaves out the GGUF
; check's state (load/gguf_check.inc not in the image).

reserve_align 16
sha256_ctx: resd 8
sha256_pad: resb 128
reserve_align 64
bm_models: resb LOAD_FILES * BM_MODEL_SIZE
tcpc_state: resb 1
tcpc_ack_due: resb 1
tcpc_rport: resw 1
tcpc_lport: resw 1
resw 1
tcpc_rip: resd 1
tcpc_snd_nxt: resd 1
tcpc_snd_una: resd 1
tcpc_rcv_nxt: resd 1
tcpc_unacked: resd 1
tcpc_delivered: resq 1
tcpc_ooo: resq 1
tcpc_consumer: resq 1
tcpc_place: resq 1
tcpc_skip: resq 1
tcpc_nranges: resd 1
resd 1
tcpc_ranges: resq 2 * TCPC_RANGES
tcpc_seg_buf: resb 2048
hg_phase: resb 1
hg_err: resb 1
resw 1
hg_srv_ip: resd 1
hg_srv_port: resd 1
hg_status: resd 1
hg_hdr_len: resd 1
resd 1
hg_dst: resq 1
hg_off: resq 1
hg_expect: resq 1
hg_clen: resq 1
hg_req: resb 512
hg_hdr: resb HG_HDR_CAP
%ifndef LOAD_NO_GGUF_CHECK                ; the M3 image parses in its engine blob
gc_base: resq 1
gc_size: resq 1
gc_saved_rsp: resq 1
gc_type_counts: resd 32
reserve_align 64
gc_dense_bss_start:
g_ctx: resb CTX_SIZE
GC_DENSE_NAMES
%include "dense_bss.inc"
GC_DENSE_UNNAMES
gc_dense_bss_end:
%ifndef GC_NO_Q35
gc_q35_bss_start:
GC_Q35_NAMES
%include "q35_bss.inc"
GC_Q35_UNNAMES
gc_q35_bss_end:
%endif
%endif
%include "drivers/net_snp/snp_state.inc"
%include "net/net_state.inc"
