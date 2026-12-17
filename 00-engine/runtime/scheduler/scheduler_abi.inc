; Linux x86-64 System V. Public integer arguments occupy the standard registers.
; One scheduler owner per arena. All offsets are byte offsets, all IDs are u32.
%ifndef SCHEDULER_ABI_INC
%define SCHEDULER_ABI_INC 1
%define BLOCK_TOKENS 16
%define NO_PARENT 0xffffffff
%define SB_INVALID -1
%define SB_FULL    -2
%define SB_RANDOM  -3
%define SB_PREFILL 1
%define SB_DECODE  2

; A is the arena pointer. Slot, count, token, position and capacity are u32.
; Integer results are signed 64-bit, with SB_INVALID / SB_FULL / SB_RANDOM
; for errors. Pointer-returning functions return NULL on failure.
;
; sb_create(blocks, slots, max_tokens, kv_bytes_per_token, cache_nodes) -> A
; sb_destroy(A)
; sb_length(A, slot), sb_free_blocks(A), sb_token(A, slot, pos) -> value
; sb_kv(A, slot, pos) -> borrowed read-only pointer to payload
; sb_extend(A, slot, u32 *ids, byte *kv_or_null, count) -> status
; sb_truncate(A, slot, len), sb_clone(A, dst, src, len) -> status
; sb_publish(A, slot), sb_match(A, empty_dst, u32 *ids, count) -> matched len
; sb_evict(A) -> number of physical pages reclaimed (0 or 1)
; sb_admit(A, slot, prompt_len, decode_steps), sb_release(A, slot) -> status
; sb_plan(A, work *out, capacity, token_budget, chunk_limit) -> row count
; sb_complete(A, work *row, u32 *ids, byte *kv_or_null) -> status
; sb_verify_tree(A, dst, base, tree_draft*, verdict*) -> status
; sb_verify_sample(A, dst, base, sample_draft*, verdict*) -> status
%ifdef SB_IMPLEMENTATION
%define SB_DECL global
%else
%define SB_DECL extern
%endif
SB_DECL sb_create, sb_destroy, sb_extend, sb_truncate, sb_clone, sb_length
SB_DECL sb_token, sb_kv, sb_free_blocks, sb_publish, sb_match, sb_evict
SB_DECL sb_admit, sb_plan, sb_complete, sb_release, sb_verify_tree, sb_verify_sample
%undef SB_DECL

struc arena
 .bytes:    resq 1
 .blocks:   resd 1
 .slots:    resd 1
 .limit:    resd 1
 .stride:   resd 1       ; opaque KV bytes per token (all layers and heads)
 .pitch:    resd 1       ; logical pages per slot
 .nfree:    resd 1
 .nodes:    resd 1       ; excludes implicit root
 .node_top: resd 1       ; first free node ID
 .node_free:resd 1
 .cursor:   resd 1
 .clock:    resq 1
 .stack:    resq 1       ; u32[blocks]
 .refs:     resq 1       ; slot refs + cache refs
 .cache_refs: resq 1
 .last_used: resq 1      ; u64[blocks], LRU across all edges referring to a page
 .tokens:   resq 1       ; u32[blocks][16]
 .kv:       resq 1       ; byte[blocks][16][stride]
 .rows:     resq 1       ; seq[slots]
 .tables:   resq 1       ; u32[slots][pitch], only entries below ceil(len/16) live
 .tree:     resq 1       ; radix[nodes+1], root=0
endstruc
struc seq
 .len:      resd 1
 .active:   resd 1
 .prompt:   resd 1       ; absolute end of prefill (exclusive)
 .end:      resd 1       ; absolute end of decode (exclusive)
 .version:  resq 1       ; invalidates outstanding plans on mutation or slot reuse
endstruc
struc radix
 .parent:   resd 1
 .child:    resd 1
 .next:     resd 1
 .depth:    resd 1       ; absolute end of compressed edge (exclusive)
 .phys:     resd 1       ; immutable backing page of this edge
 .used:     resd 1
 .touched:  resq 1
endstruc
struc work
 .slot:     resd 1
 .kind:     resd 1
 .pos:      resd 1
 .count:    resd 1
 .version:  resq 1
endstruc
struc candidate
 .parent:   resd 1       ; NO_PARENT for root children, otherwise earlier node
 .token:    resd 1
 .slot:     resd 1       ; slot materializing this path's target KV
 .next_id:  resd 1       ; authoritative greedy target after this node
endstruc
struc tree_draft
 .nodes:    resq 1       ; candidate[count], in topological order
 .count:    resd 1
 .root_next:resd 1       ; authoritative greedy target at committed prefix
endstruc
struc sample_draft
 .p:        resq 1       ; u32[count+1][vocab], final row is bonus distribution
 .q:        resq 1       ; u32[count][vocab], actual draft distributions
 .random:   resq 1       ; independent uniform u32 words
 .nrandom:  resd 1
 .vocab:    resd 1
 .count:    resd 1       ; staged suffix length
 .pad:      resd 1
endstruc
struc verdict
 .accepted: resd 1       ; committed candidate tokens
 .next_id:  resd 1       ; correction or bonus (pending its target KV)
 .draws:    resd 1       ; random words consumed, including modulo rejections
endstruc
%endif
