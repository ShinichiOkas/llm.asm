; GPU model initialization, native weight staging and QMD construction.
; Model parameters and tensor spans come from GGUF or the ASMBIN v2 header.
; Decode and batched prefill share a head-major persistent KV cache.

bits 64
default rel
%ifndef SSE2
%define SSE2 0
%endif
%if SSE2
%include "sse2_compat.inc"      ; x86-64 baseline build: VEX scalar forms -> SSE2
%endif

%include "constants.inc"
%include "gguf_consts.inc"
extern gg_parse, gg_upload, gg_layer_tensors, gg_has_norm, gg_has_bias, gg_arch
extern gg_weights_size, gg_layers_offset, gg_norm_offset, gg_output_offset
extern gg_emb, gg_out, gg_tied_embeddings
extern k_matvec_128, k_swiglu_128
extern k_matvec_swiglu_q8_0
extern k_swiglu_vec
extern k_embed_q4_k, k_embed_q6_k
extern k_matvec_q4_k, k_matvec_q4_k_4w, k_matvec_swiglu_q4_k
extern k_matvec_q6_k, k_matvec_q6_k_4w
extern k_gemm_q4_k_hmma_sm86, k_gemm_q6_k_hmma_sm86
extern k_gemm_q4_k_hmma_64x128, k_gemm_q6_k_hmma_64x128
%ifdef SASS_SM120
extern k_gemm_q4_k_hmma_sk, k_gemm_q6_k_hmma_sk
%ifdef RMS_PACK_1024
extern k_rmsnorm_q8_1_pack
%endif
%endif
extern k_swiglu_batch_outf16
extern k_quant_q8_1_vec, k_rmsnorm_q8_1
extern k_matvec_q4_k_q8_1, k_matvec_q4_k_q8_1_4w, k_matvec_swiglu_q4_k_q8_1
extern k_matvec_q6_k_q8_1, k_matvec_q6_k_q8_1_4w
extern k_mv_q4k_v4, k_mv_q4k_c4, k_mv_q6k_w4
%include "nvrm_consts.inc"

%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_CONTIG    4
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16
%define GPU_ALLOC_CACHED    32
%define GPU_ALLOC_SYS_WC    64
%ifdef SASS_SM120
; Split-KV decode attention (k_fused_qk_rope_gqa*_f16): gpu_forward picks
; splits per token, the largest power of two <= 8 with heads * splits <=
; ATT_SPLIT_CTAS (<= 256 slots in ATT_SPLIT_BYTES) and heads * splits *
; ATT_SPLIT_POS_PER_CTA <= pos. Each launched CTA costs about 28 ns on the
; RTX 5090 (512 threads, 96 registers), so splits follow the depth.
%ifndef ATT_SPLIT_CTAS
%define ATT_SPLIT_CTAS      128
%endif
%ifndef ATT_SPLIT_POS_PER_CTA
%define ATT_SPLIT_POS_PER_CTA 8
%endif
%if ATT_SPLIT_CTAS < 1 || ATT_SPLIT_CTAS > 256
%error "ATT_SPLIT_CTAS must be 1..256: ATT_SPLIT_BYTES holds 256 CTA slots"
%endif
%define ATT_SPLIT_MIN_ROWS  4
%define ATT_SPLIT_BYTES     0x22000
%define ATT_MAX_QMDS        256
%define ATT_QMD5_GRID_OFF   156     ; v05 GRID_WIDTH, bit 1248 (qmd_v5_table.inc)
; Split-K prefill GEMMs: a GEMM whose tiles at a full MAX_PREFILL_CHUNK batch
; leave SMs idle splits K, as long as tiles * splits still run in one wave on
; the RTX 5090's SPLITK_SMS SMs. Partials go to sk_part_va (SPLITK_MAX x
; MAX_PREFILL_CHUNK x SK_MAX_COLS floats at most), the per-tile arrival
; counters (tile = bm * 8 + bn) to sk_ctr_va. splitk_scratch allocates both
; when bake_bp_gemm first splits a GEMM; without them every GEMM runs unsplit.
%define SPLITK_SMS          170
%define SPLITK_MAX          2
%define SPLITK_MIN_ITERS    4       ; Q8_0: BK=64 steps per split at least
%define SPLITK_KQ_MIN_SB    2       ; Q4_K/Q6_K: super-blocks per split at least
%define SK_CTR_BYTES        0x4000
; Widest output bake_bp_gemm can split: the K-quant test (64x64 tiles at a full
; chunk, doubled, within three CTAs per SM) passes M / 64 <= 31; the Q8_0 test
; (64x128 tiles, one wave) passes M / 64 <= 21.
%define SK_MAX_COLS (((SPLITK_SMS * 3) / (2 * MAX_PREFILL_CHUNK / 64) + 1) * 64)
%endif

; --- Shared symbols (tokenizer.asm, math.asm, syscalls.asm) ---
extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_mmap_file
extern sys_mmap_anon
extern sys_munmap
extern init_rope_freqs
extern compute_rope_cs

; --- NVRM & SM86 SASS symbols ---
extern g_gpu
extern gpu_init
extern gpu_alloc
extern gpu_submit_compute
extern gpu_wait_u64
extern gpu_fill_qmd_base
%ifdef SASS_SM120
extern gpu_qmd_to_v5
%endif
extern gpu_dma_copy
extern sys_print_hex64
extern sys_write_str

extern sass_kernels_start
extern sass_kernels_end
extern k_embed_dequant
extern k_rmsnorm
extern k_matvec_q8_0
extern k_rmsnorm_matvec_q8_0
extern k_matvec_q8_0_4w
extern k_rmsnorm_matvec_swiglu_q8_0
extern k_fused_qk_rope_gqa_bias, k_fused_qk_rope_gqa_bias_f16
extern k_fused_qk_rope_gqa, k_fused_qk_rope_gqa_f16
extern k_argmax_p1
extern k_argmax_p2
extern k_sample_candidates, sample_temp, sample_penalty, sample_k
extern sample_scores, sample_masks
extern k_embed_batch
extern k_rmsnorm_quant_q8_batch
extern k_quant_q8_batch
extern k_swiglu_quant_q8_batch
extern k_gemm_imma_q8_0
extern k_gemm_imma_64x128_q8_0
%ifdef SASS_SM120
extern k_gemm_imma_64x128_sk_q8_0
%endif
extern k_gemm_imma_16x16_sk4_q8_0
extern pack_prefill_gemm_tab, pack_prefill_gemm_n
extern gpu_sm_count
extern k_qk_norm_rope_kv_batch_bias, k_qk_norm_rope_kv_batch_bias_f16
extern k_qk_norm_rope_kv_batch, k_qk_norm_rope_kv_batch_f16
extern k_causal_gqa_batch, k_causal_gqa_batch_f16
extern k_causal_gqa_hmma_batch, k_causal_gqa_hmma_batch_f16
extern k_causal_gqa_batch_outf16, k_causal_gqa_batch_f16_outf16
extern k_causal_gqa_hmma_batch_outf16, k_causal_gqa_hmma_batch_f16_outf16
extern k_embed_batch_q4_k, k_embed_batch_q6_k
extern k_rmsnorm_batch_outf16, k_swiglu_batch_f32
extern k_copy_last_x

; --- GPU Model State (g_gmod) ---
%define GMOD_VRAM_WEIGHTS   0
%define GMOD_VRAM_EMB       8
%define GMOD_VRAM_LAYERS    16
%define GMOD_VRAM_FNORM     24
%define GMOD_VRAM_CODE      32
%define GMOD_VRAM_ACTS      40
%define GMOD_VRAM_ROPE_COS  48
%define GMOD_VRAM_ROPE_SIN  56
%define GMOD_VRAM_KCACHE    64
%define GMOD_VRAM_VCACHE    72
%define GMOD_SYS_CTRL       80      ; low-VA sysmem (state, sem, pushbufs, prompt_ids, QMDs, chains)
%define GMOD_STATE_VA       88      ; +0x00000: {tok, pos, out_tok, pad, B, start_pos, B_pad}; SM120: +12 splits - 1, +28 chunk
%define GMOD_SEM_VA         96      ; +0x00100: u64 sem_done
%define GMOD_PB_PREFILL_VA  104     ; +0x00200
%define GMOD_PB_DECODE_VA   112     ; +0x00300
%define GMOD_QMDS_VA        120     ; slot i starts at base + i * 1024
%define GMOD_PB_PREF_DW     128     ; u32 dwords in pb_prefill
%define GMOD_PB_DEC_DW      132     ; u32 dwords in pb_decode
%define GMOD_PB_BP_DW       136     ; u32 dwords in pb_bp (batched prefill, no logits)
%define GMOD_PB_BPL_DW      140     ; u32 dwords in pb_bpl (batched prefill + logits)
%define GMOD_SEQ_COUNTER    144     ; u64 monotonic semaphore seq
; Activation buffer VAs (inside vram_acts)
%define GMOD_VA_X           152
%define GMOD_VA_XB          160
%define GMOD_VA_Q           168
%define GMOD_VA_K           176
%define GMOD_VA_V           184
%define GMOD_VA_ATT_OUT     192
%define GMOD_VA_GATE        200
%define GMOD_VA_UP          208
%define GMOD_VA_LOGITS      216
%define GMOD_STAGE_VA       224     ; 16 MiB sysmem staging for DMA upload / logits readback
%define GMOD_NUM_QMDS_PREF  232     ; u32
%define GMOD_NUM_QMDS_DEC   236     ; u32
%define GMOD_ATT_SCALE      240     ; f32 (1/sqrt(head_dim))
%define GMOD_GQA_RECIP      244     ; u32 ceil(65536 / query heads per KV head)
%define GMOD_INV_DIM        248     ; f32 (1/dim)
%define GMOD_INV_HDIM       252     ; f32 (1/head_dim)
%define GMOD_KV_HEAD_STRIDE 256     ; u32 (max_seq * head_dim * 4)
%define GMOD_LAYER_KV_BYTES 264     ; u64 (n_kv_heads * max_seq * head_dim * 4)
%define GMOD_TAIL_FLAG_VA   272     ; +0x00180: u64 tail completion flag for DEPENDENT_QMD0 chain
%define GMOD_CHAIN_PREF_VA  280     ; packed 256B chained QMDs for single-tok prefill
%define GMOD_CHAIN_DEC_VA   288     ; packed 256B chained QMDs for single-tok decode
; Batched Tensor Core (IMMA.16832) Prefill buffers & graphs:
%define GMOD_VRAM_PREFILL   296
%define GMOD_VA_PX          304
%define GMOD_VA_PQKV        312
%define GMOD_VA_PATT        320
%define GMOD_VA_PGU         328
%define GMOD_VA_PX_Q8       336
%define GMOD_VA_PX_SC       344
%define GMOD_PROMPT_IDS_VA  352     ; +0x01000: u32[512] prompt token IDs
%define GMOD_PB_BP_VA       360     ; +0x00400: batched prefill pb (no logits)
%define GMOD_PB_BPL_VA      368     ; +0x00500: batched prefill pb (+ logits/argmax)
%define GMOD_CHAIN_BP_VA    376     ; packed batched prefill chain (no logits)
%define GMOD_CHAIN_BPL_VA   384     ; packed batched prefill chain (+ logits)
%define GMOD_NUM_QMDS_BP    392     ; u32 (e.g. 281)
%define GMOD_NUM_QMDS_BPL   396     ; u32 (e.g. 286)
%define GMOD_CHAIN5_VA      400     ; Blackwell: v05 shadows of all packed chains, 512B stride
%define GMOD_SIZE           416

%define MAX_PREFILL_CHUNK   512
%define BATCH_PREFETCH_BYTES 16384
%ifdef SASS_SM120
%if ((SPLITK_SMS) / (2 * MAX_PREFILL_CHUNK / 128) + 1) * 64 > SK_MAX_COLS
%error "SK_MAX_COLS must cover the Q8_0 split test"
%endif
%if (SK_MAX_COLS / 64) * (MAX_PREFILL_CHUNK / 64) * 4 > SK_CTR_BYTES
%error "SK_CTR_BYTES must hold one counter per split tile"
%endif
%endif
%define QCLASS_Q8           0
%define QCLASS_Q4K          1
%define QCLASS_Q6K          2

%define BP_PATCH_GY_B        1
%define BP_PATCH_GX_BPAD     2
%define BP_PATCH_GX_B        3
%define BP_PATCH_GEMM_Q8     4
%define BP_PATCH_GEMM_KQUANT 5
%define BP_PATCH_GQA_Q8      6
%define BP_PATCH_GQA_F16     7
%define BP_PATCH_GEMM_PACK   8     ; pack prefill GEMM (flags = weight class)
; pack_prefill_gemm_tab entry fields (kernels_sm86.asm)
%define PFE_FLAGS   4
%define PFE_KERNEL  8
%define PFE_DW17    16
%define PFE_DW18    20
%define PFE_DW20    24
%define PFE_TM_SH   28
%define PFE_TN_SH   32
%define PFE_BLOCK   36
%define PFE_REGS    40
%define PFE_SMEM    44
%define PFE_PREP    48
%define PFE_POST    56
%define PFE_SK      64
%define PFE_SIZE    72
%define PF_FX_BYTES (256 * 128 * 64 * 4) ; stream-K partial tiles (<= 256 CTAs)
%define MAX_BP_PATCHES       2048

struc bp_patch
    .qmd_idx: resd 1
    .kind:    resw 1
    .flags:   resw 1
    .m_dim:   resd 1
    .k_dim:   resd 1
endstruc

section .bss
alignb 8
bp_slot_base: resq 1
output_va: resq 1
argmax_scratch: resq 1
%ifdef SASS_SM120
ffn_q8_ctr: resq 1          ; u32 per 32 hidden rows for k_matvec_swiglu_q4_k_q8_1's quantize
att_split_buf: resq 1       ; split-KV decode attention: counters, (m, l) and o per CTA
att_qmds: resq ATT_MAX_QMDS ; the attention QMD slot of each decode layer
att_patch: resq 4 * ATT_MAX_QMDS ; its grid dword in the decode and prefill chains (v03 and v05)
att_n_qmds: resd 1
att_n_patch: resd 1
att_splits: resd 1          ; most KV splits per head for k_fused_qk_rope_gqa*_f16 (1 = off)
att_grid_splits: resd 1     ; splits the attention QMD grids hold now
att_pb_pref_dw: resd 1      ; dwords in the SKED-invalidating twin of pb_prefill (at +64)
att_pb_dec_dw: resd 1       ; dwords in the SKED-invalidating twin of pb_decode (at +64)
slot_mirror: resq 1         ; VRAM copy of the QMD slots that chain QMDs take cbuf0 from
sk_part_va: resq 1          ; split-K prefill GEMM partials (0 = none)
sk_ctr_va: resq 1           ; split-K prefill GEMM tile counters
sk_tried: resd 1            ; splitk_scratch has run
global pp_serial
pp_serial: resd 1           ; main.asm --pp-serial: no batched prefill
%endif
gqa_group: resd 1
gqa_pair: resd 1
global kv_fp16
kv_fp16: resd 1
emb_qc: resd 1
emb_stride: resd 1
out_qc: resd 1
out_stride: resd 1
arg_stride: resd 1
arg_add: resd 1
arg_ldy: resd 1
arg_qc: resd 1
alignb 8
li_in_norm: resq 1
li_q_norm: resq 1
li_k_norm: resq 1
li_post_norm: resq 1
li_w_q: resq 1
li_w_k: resq 1
li_w_v: resq 1
li_w_o: resq 1
li_w_gate: resq 1
li_w_up: resq 1
li_w_down: resq 1
li_str_q: resd 1
li_str_k: resd 1
li_str_v: resd 1
li_str_o: resd 1
li_str_gate: resd 1
li_str_up: resd 1
li_str_down: resd 1
li_qc_q: resd 1
li_qc_k: resd 1
li_qc_v: resd 1
li_qc_o: resd 1
li_qc_gate: resd 1
li_qc_up: resd 1
li_qc_down: resd 1
%ifdef SASS_SM120
li_ffn_q8: resd 1           ; this layer's SwiGLU matvec writes the down-proj Q8_1 input
%endif
bp_patch_count: resd 1
; Prefill only: the weight class of a projection that a pack GEMM reads with
; Q8 activations (li_qc_* then says Q8 for the graph), else 0.
li_kc_q: resd 1
li_kc_k: resd 1
li_kc_v: resd 1
li_kc_o: resd 1
li_kc_gate: resd 1
li_kc_up: resd 1
li_kc_down: resd 1
ss_valid: resd 1           ; PX_SS holds the sums of the current PX_Q8
alignb 16
packed_f16_va: resq 1
px_ss_va: resq 1           ; Q8 block sums (scale * sum q) beside PX_SC
px_fx_va: resq 1           ; stream-K partial tiles of the pack GEMMs
bp_patches: resb MAX_BP_PATCHES * bp_patch_size
%define QMD_SLOT_BYTES      1024    ; 256B QMD + 768B cbuf0 (aligned 256B)
%define STAGE_CHUNK_BYTES   (16 << 20)
qmd_slot_end: resq 1       ; QMD slots gpu_model_init reserved
qmd_overflow: resd 1       ; alloc_qmd_slot was asked for a slot past them
alignb 256
qmd_spill: resb QMD_SLOT_BYTES ; where it bakes that QMD instead

; QMD slots per layer. Decode: at most 13 (split Q/K/V + Q8_1 quant + mixed
; Gate/Up). Batched prefill, worst case with pack GEMMs (block sums, GEMM and
; stream-K fixup; the block sums only once per Q8 input): Q8 and FP16 input
; norms with Q/K/V as three GEMMs 8, QK norm/RoPE and attention 2, O 3, FFN
; post norm, Gate and Up as two GEMMs (3 + 2), SwiGLU, its Q8 quantizer and
; Down (3) 11. SM120 has no pack GEMMs: one QMD per projection, at most 15.
; Each graph adds at most 6 (embedding, logits tail).
%define DEC_SLOTS_LAYER     14
%ifdef SASS_SM120
%define BP_SLOTS_LAYER      18
%else
%define BP_SLOTS_LAYER      24
%endif
%define GRAPH_SLOTS_FIXED   8

; Helper macro: align reg up to 64 / 256 bytes
%macro ALIGN64 1
    add     %1, 63
    and     %1, -64
%endmacro

%macro ALIGN256 1
    add     %1, 255
    and     %1, -256
%endmacro

section .bss
alignb 64
global g_ctx
g_ctx:          resb CTX_SIZE
alignb 64
global g_gmod
g_gmod:         resb GMOD_SIZE

section .rodata
align 4
f_one_const:    dd 0x3f800000           ; 1.0f

section .text
global gpu_model_init
global gpu_forward
global gpu_prefill_batch
global gpu_read_logits

; ----------------------------------------------------------------------------
; Internal helper: dma_upload_cpu_to_vram(rdi = dst_vram_va, rsi = src_cpu_ptr, rdx = bytes)
; Streams via 16 MiB sysmem staging buffer + Ampere Copy Engine (0xC7B5)
; ----------------------------------------------------------------------------
dma_upload_cpu_to_vram:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; dst_vram
    mov     r13, rsi                    ; src_cpu
    mov     r14, rdx                    ; remaining
    lea     rbx, [rel g_gmod]
    mov     r15, [rbx + GMOD_STAGE_VA]
.lp:
    test    r14, r14
    jz      .done
    mov     rax, r14
    cmp     rax, STAGE_CHUNK_BYTES
    jbe     .sz_ok
    mov     rax, STAGE_CHUNK_BYTES
.sz_ok:
    push    rax
    ; Fast qword memcpy CPU -> staging sysmem
    mov     rdi, r15
    mov     rsi, r13
    mov     rcx, rax
    shr     rcx, 3
    rep     movsq
    mov     rcx, rax
    and     rcx, 7
    rep     movsb
    sfence

    pop     rdx                         ; chunk size
    push    rdx
    mov     rdi, r12                    ; dst_vram
    mov     rsi, r15                    ; src_staging
    call    gpu_dma_copy
    pop     rax

    add     r12, rax
    add     r13, rax
    sub     r14, rax
    jmp     .lp
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal helper: get_kernel_va(rdi = kernel_sym_cpu_addr) -> rax = vram_code_va
; ----------------------------------------------------------------------------
get_kernel_va:
    lea     rcx, [rel sass_kernels_start]
    sub     rdi, rcx
    lea     rcx, [rel g_gmod]
    mov     rax, [rcx + GMOD_VRAM_CODE]
    add     rax, rdi
    ret

; ----------------------------------------------------------------------------
; Internal helper: patch_qmd_kernel(rdi = qmd_ptr, rsi = prog_va, edx = grid_x,
;                                   ecx = grid_y, r8d = dw17, r9d = dw18, r10d = dw20)
; Dynamically patches kernel VA, prefetch, grid_x/y, shmem, block_x & regs in a
; packed batched-prefill QMD. Preserves all regs except rax!
; ----------------------------------------------------------------------------
patch_qmd_kernel:
%ifdef PROFILE_QMD
    mov     eax, esi
    sub     eax, [rel g_gmod + GMOD_VRAM_CODE]
    mov     [rdi + 30*4], eax
%endif
    mov     [rdi + 48*4], esi
    mov     rax, rsi
    shr     rax, 32
    and     eax, 0x1ffff
    mov     [rdi + 49*4], eax
    mov     rax, rsi
    shr     rax, 8
    mov     [rdi + 8*4], eax
    shr     rax, 32
    and     eax, 0x1ff
    or      eax, ((BATCH_PREFETCH_BYTES >> 8) << 9)
    mov     [rdi + 51*4], eax
    mov     al, [rel g_gpu + GPU_SASS_VERSION]
    mov     [rdi + 51*4 + 3], al
    mov     [rdi + 12*4], edx
    mov     [rdi + 13*4], ecx
    mov     [rdi + 17*4], r8d
    mov     [rdi + 18*4], r9d
    mov     [rdi + 20*4], r10d
    ret

; ----------------------------------------------------------------------------
; Internal helper: alloc_qmd_slot(rdi = slot_idx, rsi = kernel_sym, rdx = grid_x,
;                                 rcx = block_x, r8d = regs, r9d = shmem)
; -> rax = qmd_ptr, rdx = cbuf0_ptr (qmd_ptr + 256)
; ----------------------------------------------------------------------------
alloc_qmd_slot:
    mov     dword [rel ss_valid], 0
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rdi                         ; save raw slot_idx for SMEM carveout check
    mov     r12, rdx                    ; grid_x
    mov     r13, rcx                    ; block_x
    mov     r14d, r8d                   ; regs
    mov     r15d, r9d                   ; shmem

    ; Compute qmd_ptr = g_gmod.qmds_va + slot_idx * 1024. A slot past the
    ; reserved ones is baked into qmd_spill instead, and gpu_model_init fails
    ; (qmd_overflow) before any chain is built from the slots.
    shl     rdi, 10
    lea     rax, [rel g_gmod]
    add     rdi, [rax + GMOD_QMDS_VA]
    mov     rbx, rdi                    ; rbx = qmd_ptr
    mov     rax, [rsp]
    cmp     rax, [rel qmd_slot_end]
    jb      .slot_in_range
    mov     dword [rel qmd_overflow], 1
    lea     rbx, [rel qmd_spill]
.slot_in_range:

    ; Resolve kernel VRAM VA
    mov     rdi, rsi
    call    get_kernel_va
    mov     rsi, rax                    ; prog_va

    ; Call gpu_fill_qmd_base(qmd_ptr, prog_va, prog_sz, cbuf0_va=qmd+256, regs, shmem)
    ; Decode prefetches 8192 bytes (covers Q4_K/Q6_K/SwiGLU kernels).
    ; Batched prefill prefetches BATCH_PREFETCH_BYTES (16384 bytes for IMMA/HMMA GEMMs).
    mov     rdx, 8192
    mov     rax, [rsp]
    cmp     rax, [bp_slot_base]
    jb      .slot_psz_ok
    mov     rdx, BATCH_PREFETCH_BYTES
.slot_psz_ok:
    mov     rdi, rbx
    lea     rcx, [rbx + 256]
    mov     r8d, r14d
    mov     r9d, r15d
    call    gpu_fill_qmd_base

    ; Set grid_x (dw12) and block_x (dw18[31:16] | 0x30)
    mov     [rbx + 12*4], r12d
    mov     eax, r13d
    shl     eax, 16
    or      eax, 0x30
    mov     [rbx + 18*4], eax

    ; Batched prefill QMDs use uniform 64KB SMEM carveout (smem_cfg=17)
    ; for 3 CTAs/SM on 64x64 GEMM & 8 CTAs/SM on 16x64 GEMM, while decode stays 96KB L1 (smem_cfg=9)!
    pop     rdi
    cmp     rdi, [bp_slot_base]
    jb      .slot_cfg_done
    mov     eax, [rbx + 17*4]
    and     eax, ~(0x3f << 18)
    or      eax, (17 << 18)
    mov     [rbx + 17*4], eax
    mov     eax, [rbx + 20*4]
    and     eax, ~(0x3f << 17)
    or      eax, (17 << 17)
    mov     [rbx + 20*4], eax
.slot_cfg_done:

    mov     rax, rbx
    lea     rdx, [rbx + 256]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Bake the last QMD for both graph entry points. The greedy graph keeps its
; original one-warp reduction and the sampled graph publishes candidate masks.
bake_selection_tail:
    cmp     dword [sample_temp], 0
    jne     .sample
    lea     rsi, [rel k_argmax_p2]
    mov     edx, 1
    mov     ecx, 32
    mov     r8d, 24
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rcx, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x168], rcx
    jmp     .publish
.sample:
    lea     rsi, [rel k_sample_candidates]
    mov     edx, [rbx + CTX_VOCAB_SIZE]
    add     edx, 1023
    shr     edx, 10
    mov     ecx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rcx, [rbp + GMOD_VA_LOGITS]
    mov     [rdx + 0x168], rcx
    mov     rcx, [sample_scores]
    mov     [rdx + 0x170], rcx
    mov     rcx, [sample_masks]
    mov     [rdx + 0x178], rcx
    mov     ecx, [rbx + CTX_VOCAB_SIZE]
    mov     [rdx + 0x180], ecx
    ; Every partition supplies one witness. For a penalty >= 1, its lowest
    ; possible adjusted score is bound/r (positive) or bound*r (negative).
    ; Round the reciprocal down to keep ties after FP32 division.
    mov     r9d, __float32__(1.0)
    mov     [rdx + 0x188], r9d
    mov     r8d, [sample_penalty]
    mov     [rdx + 0x18c], r8d
    mov     ecx, 0xff800000
    cmp     r8d, r9d
    jb      .cap
    je      .check_k
    vmovd   xmm0, r9d
    vdivss  xmm0, xmm0, [sample_penalty]
    vmovd   r9d, xmm0
    dec     r9d
    mov     [rdx + 0x188], r9d
.check_k:
    cmp     qword [sample_k], 64
    ja      .cap
    cmp     qword [sample_k], 0
    je      .cap
    ; A partial float4 at the end of the vocabulary cannot be a witness.
    test    dword [rbx + CTX_VOCAB_SIZE], 3
    jnz     .cap
    mov     ecx, 0x7f800000
.cap:
%ifdef VERIFY_DENSE_SAMPLING
    mov     ecx, 0xff800000              ; Differential test of the sparse GPU filter.
%endif
    mov     [rdx + 0x184], ecx
.publish:
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [argmax_scratch]
    mov     [rdx + 0x160], rcx
    ret

; ----------------------------------------------------------------------------
; Internal helper: bake_packed_chain(rdi = dst_chain_va, rsi = src_qmds_va,
;                                    edx = num_qmds, r8 = tail_flag_va)
; Packs 256B QMDs contiguously and links each parent -> child via Ampere
; hardware DEPENDENT_QMD0 (DW15 = child_va >> 8, DW16[4:0] = 0x13).
; Tail QMD enables RELEASE0 writing u64(1) to tail_flag_va with FE_SYSMEMBAR.
; ----------------------------------------------------------------------------
bake_packed_chain:
%ifdef PROFILE_QMD
    mov     r9, [rel g_gmod + GMOD_STAGE_VA]
    add     r9, 0x100000
%endif
.lp:
%ifdef PROFILE_QMD
    ; Four-word release1 carries the kernel offset and GPU completion timestamp.
    mov     [rsi + 28*4], r9d
    mov     rax, r9
    shr     rax, 32
    or      eax, 1 << 23
    mov     [rsi + 29*4], eax
    mov     eax, [rsi + 48*4]
    sub     eax, [rel g_gmod + GMOD_VRAM_CODE]
    mov     [rsi + 30*4], eax
    add     r9, 16
%endif
    mov     ecx, 32
    rep     movsq                       ; copy 256B QMD; rdi now points at next packed child
%ifdef SASS_SM120
    ; cbuf0 (dw32, dw33[16:0]) -> the same offset in the VRAM slot mirror
    mov     eax, [rdi - QMD_SIZE + 33*4]
    and     eax, 0x1ffff
    shl     rax, 32
    mov     ecx, [rdi - QMD_SIZE + 32*4]
    or      rax, rcx
    sub     rax, [rel g_gmod + GMOD_QMDS_VA]
    add     rax, [rel slot_mirror]
    mov     [rdi - QMD_SIZE + 32*4], eax
    shr     rax, 32
    mov     ecx, [rdi - QMD_SIZE + 33*4]
    and     ecx, ~0x1ffff
    or      ecx, eax
    mov     [rdi - QMD_SIZE + 33*4], ecx
%endif
    add     rsi, QMD_SLOT_BYTES - QMD_SIZE
    dec     edx
    jz      .tail
    mov     rax, rdi                    ; child_va
    shr     rax, 8
    mov     [rdi - QMD_SIZE + QMD_DEP0_PTR_OFF], eax
    and     dword [rdi - QMD_SIZE + QMD_DEP0_CTRL_OFF], ~QMD_DEP0_MASK
    or      dword [rdi - QMD_SIZE + QMD_DEP0_CTRL_OFF], QMD_DEP0_LINK
    jmp     .lp
.tail:
    and     dword [rdi - QMD_SIZE + QMD_DEP0_CTRL_OFF], ~QMD_DEP0_MASK
    mov     [rdi - QMD_SIZE + 24*4], r8d
    mov     rax, r8
    shr     rax, 32
    and     eax, 0xff
    or      eax, QMD_REL0_FLAGS_64B
    mov     [rdi - QMD_SIZE + 25*4], eax
    mov     qword [rdi - QMD_SIZE + 26*4], 1
    ret

; ----------------------------------------------------------------------------
; Internal helper: chain_v5_va(rsi = packed v03 chain VA) -> rsi = launch VA
; Blackwell (SASS 0xA4) only accepts QMD v05_00 (384 B), so each packed chain
; has a v05 shadow at twice the stride: CHAIN5 + 2 * (va - CHAIN_PREF).
; Other builds launch the v03 chain itself. Clobbers nothing else.
; ----------------------------------------------------------------------------
chain_v5_va:
%ifdef SASS_SM120
    sub     rsi, [rel g_gmod + GMOD_CHAIN_PREF_VA]
    add     rsi, rsi
    add     rsi, [rel g_gmod + GMOD_CHAIN5_VA]
%endif
    ret

; ----------------------------------------------------------------------------
; Internal helper: chain_to_v5(rdi = packed v03 chain VA, edx = num_qmds)
; Rewrites the chain's v05 shadow from its v03 QMDs (no-op in other builds).
; Each v03 QMD links to the next at +256; its shadow links to the next at +512.
; Preserves rbx, rbp, r12-r15.
; ----------------------------------------------------------------------------
chain_to_v5:
%ifdef SASS_SM120
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13d, edx
    mov     rsi, rdi
    call    chain_v5_va
    mov     r14, rsi
.lp:
    mov     rdi, r12
    mov     rsi, r14
    lea     rdx, [r14 + 2*QMD_SIZE]
    sub     rdx, r12
    sub     rdx, QMD_SIZE               ; child shadow - child v03 = dst - src + 256
    call    gpu_qmd_to_v5
    add     r12, QMD_SIZE
    add     r14, 2*QMD_SIZE
    dec     r13d
    jnz     .lp
    pop     r14
    pop     r13
    pop     r12
%endif
    ret

; ----------------------------------------------------------------------------
; Internal helper: build_pushbuf(rdi = pb_ptr, rsi = chain_root_va) -> eax = dwords
; 6-dword (24-byte!) pushbuffer: invalidates global L1 once, kicks root QMD 0;
; Ampere CWD hardware chains all 169/173 QMDs autonomously and tail QMD RELEASE0
; writes u64(1) to tail_flag_va with FE_SYSMEMBAR!
; ----------------------------------------------------------------------------
build_pushbuf:
    call    chain_v5_va
    mov     r8, rdi                     ; pb_ptr
    mov     rax, rsi                    ; chain_root_va
    shr     rax, 8                      ; root_va >> 8

    xor     ecx, ecx
    ; 1. Invalidate L1 global data cache once so kernels see fresh CPU-written state.{tok,pos}
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC7C0_INV_GLOBAL_DATA_VAL
    inc     ecx

    ; 2. ONE root PCAS launch -> Ampere CWD chains all 169/173 QMDs autonomously!
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SEND_SIGNALING_PCAS2_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC7C0_PCAS_PREFETCH_SCHEDULE
    inc     ecx

    mov     eax, ecx                    ; 6 dwords (24 bytes!)
    ret

; ----------------------------------------------------------------------------
; Internal helper: build_pushbuf_sked(rdi = pb_ptr, rsi = chain_root_va) -> eax = dwords
; 8-dword (32-byte) pushbuffer for dynamically-patched batched prefill QMD chains:
; invalidates L1 global data + SKED QMD cache (0x0298) before kicking root QMD 0!
; ----------------------------------------------------------------------------
build_pushbuf_sked:
    call    chain_v5_va
    mov     r8, rdi
    mov     rax, rsi
    shr     rax, 8

    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC7C0_INV_GLOBAL_DATA_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SEND_SIGNALING_PCAS2_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC7C0_PCAS_PREFETCH_SCHEDULE
    inc     ecx
    mov     eax, ecx                    ; 8 dwords (32 bytes!)
    ret

; ----------------------------------------------------------------------------
; Internal helper: quant_class(edi = ggml_type) -> eax (0=Q8, 1=Q4K, 2=Q6K)
; ----------------------------------------------------------------------------
quant_class:
    xor     eax, eax
    cmp     edi, GGML_Q4_K
    je      .q4k
    cmp     edi, GGML_Q6_K
    je      .q6k
    ret
.q4k:
    mov     eax, QCLASS_Q4K
    ret
.q6k:
    mov     eax, QCLASS_Q6K
    ret

; ----------------------------------------------------------------------------
; Internal helper: load_layer_info(rdi = layer_idx)
; Populates li_* VRAM VAs, row strides, and quant classes for layer rdi.
; Preserves rbx, rbp, r12, r13, r14, r15.
; ----------------------------------------------------------------------------
load_layer_info:
    push    rbx
    push    rbp
    lea     rbx, [rel g_ctx]
    lea     rbp, [rel g_gmod]
    cmp     qword [rel gg_arch], 0
    je      .legacy

    imul    rsi, rdi, GG_LAYER_SLOTS * gt_size
    lea     rax, [rel gg_layer_tensors]
    add     rsi, rax
    mov     r8, [rbp + GMOD_VRAM_WEIGHTS]

%macro LI_LOAD_VEC 2
    mov     rax, [rsi + (%1)*gt_size + gt.dst]
    add     rax, r8
    mov     [rel %2], rax
%endmacro
%macro LI_LOAD_MAT 4
    mov     rax, [rsi + (%1)*gt_size + gt.dst]
    add     rax, r8
    mov     [rel %2], rax
    mov     eax, [rsi + (%1)*gt_size + gt.dst_stride]
    mov     [rel %3], eax
    mov     edi, [rsi + (%1)*gt_size + gt.type]
    call    quant_class
    mov     [rel %4], eax
%endmacro
    LI_LOAD_VEC GG_IN,   li_in_norm
    LI_LOAD_VEC GG_QN,   li_q_norm
    LI_LOAD_VEC GG_KN,   li_k_norm
    LI_LOAD_VEC GG_POST, li_post_norm
    LI_LOAD_MAT GG_Q,    li_w_q,    li_str_q,    li_qc_q
    LI_LOAD_MAT GG_K,    li_w_k,    li_str_k,    li_qc_k
    LI_LOAD_MAT GG_V,    li_w_v,    li_str_v,    li_qc_v
    LI_LOAD_MAT GG_O,    li_w_o,    li_str_o,    li_qc_o
    LI_LOAD_MAT GG_GATE, li_w_gate, li_str_gate, li_qc_gate
    LI_LOAD_MAT GG_UP,   li_w_up,   li_str_up,   li_qc_up
    LI_LOAD_MAT GG_DOWN, li_w_down, li_str_down, li_qc_down
    pop     rbp
    pop     rbx
    ret

.legacy:
    mov     rax, rdi
    imul    rax, [rbx + CTX_LAYER_STRIDE]
    add     rax, [rbp + GMOD_VRAM_LAYERS]

    mov     [rel li_in_norm], rax
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rel li_q_norm], rax
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rel li_k_norm], rax
    add     rax, rcx
    mov     [rel li_post_norm], rax
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx

    ; r8 = dim_stride = dim + (dim >> 4)
    mov     r8, [rbx + CTX_DIM]
    mov     rcx, r8
    shr     rcx, 4
    add     r8, rcx

    ALIGN64 rax
    mov     [rel li_w_q], rax
    mov     rcx, [rbx + CTX_Q_DIM]
    imul    rcx, r8
    add     rax, rcx
    ALIGN64 rax
    mov     [rel li_w_k], rax
    mov     rcx, [rbx + CTX_KV_DIM]
    imul    rcx, r8
    add     rax, rcx
    ALIGN64 rax
    mov     [rel li_w_v], rax
    add     rax, rcx

    ALIGN64 rax
    mov     [rel li_w_o], rax
    mov     r9, [rbx + CTX_Q_DIM]
    mov     rcx, r9
    shr     rcx, 4
    add     r9, rcx                     ; q_dim_stride
    mov     rcx, [rbx + CTX_DIM]
    imul    rcx, r9
    add     rax, rcx

    ALIGN64 rax
    mov     [rel li_w_gate], rax
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    imul    rcx, r8
    add     rax, rcx
    ALIGN64 rax
    mov     [rel li_w_up], rax
    add     rax, rcx

    ALIGN64 rax
    mov     [rel li_w_down], rax

    mov     [rel li_str_q], r8d
    mov     [rel li_str_k], r8d
    mov     [rel li_str_v], r8d
    mov     [rel li_str_o], r9d
    mov     [rel li_str_gate], r8d
    mov     [rel li_str_up], r8d
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    mov     rax, rcx
    shr     rax, 4
    add     rcx, rax
    mov     [rel li_str_down], ecx

    xor     eax, eax
    mov     [rel li_qc_q], eax
    mov     [rel li_qc_k], eax
    mov     [rel li_qc_v], eax
    mov     [rel li_qc_o], eax
    mov     [rel li_qc_gate], eax
    mov     [rel li_qc_up], eax
    mov     [rel li_qc_down], eax
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; pf_gemm_entry(edi = weight class) -> rax = the kernel pack's prefill GEMM
; entry for that class (pack_prefill_gemm_tab), or 0. Clobbers rax, rcx.
; ----------------------------------------------------------------------------
pf_gemm_entry:
    lea     rax, [rel pack_prefill_gemm_tab]
    mov     ecx, [rel pack_prefill_gemm_n]
.lp:
    test    ecx, ecx
    jz      .none
    cmp     [rax], edi
    je      .ret
    add     rax, PFE_SIZE
    dec     ecx
    jmp     .lp
.none:
    xor     eax, eax
.ret:
    ret

; ----------------------------------------------------------------------------
; pf_retarget: after load_layer_info, for the batched prefill graph only. A
; projection whose class has a pack prefill GEMM keeps its class in li_kc_*
; and is marked Q8 in li_qc_*, so the graph feeds it Q8 activations.
; ----------------------------------------------------------------------------
%macro PF_RETARGET_ONE 1
    mov     dword [rel li_kc_%1], 0
    mov     edi, [rel li_qc_%1]
    test    edi, edi
    jz      %%skip
    call    pf_gemm_entry
    test    rax, rax
    jz      %%skip
    mov     eax, [rel li_qc_%1]
    mov     [rel li_kc_%1], eax
    mov     dword [rel li_qc_%1], QCLASS_Q8
%%skip:
%endmacro
pf_retarget:
    PF_RETARGET_ONE q
    PF_RETARGET_ONE k
    PF_RETARGET_ONE v
    PF_RETARGET_ONE o
    PF_RETARGET_ONE gate
    PF_RETARGET_ONE up
    PF_RETARGET_ONE down
    ret

; ----------------------------------------------------------------------------
; Internal helper: record_bp_patch(edi=qmd_idx, esi=kind, edx=flags, ecx=m_dim, r8d=k_dim)
; Appends a patch descriptor for gpu_prefill_batch. Preserves callee-saved regs.
; ----------------------------------------------------------------------------
record_bp_patch:
    mov     eax, [rel bp_patch_count]
    cmp     eax, MAX_BP_PATCHES
    jae     .full
    mov     r9d, eax
    inc     eax
    mov     [rel bp_patch_count], eax
    shl     r9, 4                       ; * bp_patch_size (16)
    lea     rax, [rel bp_patches]
    add     rax, r9
    mov     [rax + bp_patch.qmd_idx], edi
    mov     [rax + bp_patch.kind], si
    mov     [rax + bp_patch.flags], dx
    mov     [rax + bp_patch.m_dim], ecx
    mov     [rax + bp_patch.k_dim], r8d
.full:
    ret

; ----------------------------------------------------------------------------
; Internal helper: bake_decode_matvec(rdi=slot, rsi=y_va, rdx=w_va, rcx=x_va, r8d=M, r9d=K)
; -> rdx = cbuf0_ptr of the baked QMD
; Uses globals: arg_stride, arg_add, arg_qc.
; Dispatches native Q8_0 / Q4_K / Q6_K decode GEMV with optimal 4w vs 1w heuristic.
; ----------------------------------------------------------------------------
bake_decode_matvec:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi                    ; slot
    mov     r12, rsi                    ; y_va
    mov     r13, rdx                    ; w_va
    mov     r14, rcx                    ; x_va
    mov     r15d, r8d                   ; M
    push    r9                          ; [rsp] = K (16B aligned: 5+1 pushes + ret = 56? wait: 6*8+8=56 -> sub 8!)
    sub     rsp, 8

    mov     eax, [rel arg_qc]
    cmp     eax, QCLASS_Q4K
    je      .sel_q4k
    cmp     eax, QCLASS_Q6K
    je      .sel_q6k

    ; Q8_0 selection: use _4w when add_res!=0 and K % 1024 == 0 (matches baseline O/Down)
    cmp     dword [rel arg_add], 0
    je      .q8_1w
    test    r9d, 1023
    jnz     .q8_1w
    lea     rsi, [rel k_matvec_q8_0_4w]
    mov     edx, r15d                   ; grid_x = M
    mov     r8d, 40
    jmp     .do_alloc
.q8_1w:
    lea     rsi, [rel k_matvec_q8_0]
    lea     rax, [rel k_matvec_128]
    test    r9d, 128
    cmovnz  rsi, rax
    lea     edx, [r15d + 3]
    shr     edx, 2                      ; grid_x = (M+3)/4
    mov     r8d, 40
    jmp     .do_alloc

.sel_q4k:
%ifdef Q4K_VEC
    ; 128-bit nibble loads, eight super-blocks in flight per warp, four warps per
    ; row for every M (kernels_q4k_vec_sm86.inc).
%ifdef Q4K_COMPACT
    ; The header-plane kernel for rows of at least 16 super-blocks; shorter rows
    ; leave warps idle and run faster on k_mv_q4k_v4 (measured, A10G).
    lea     rsi, [rel k_mv_q4k_c4]
    mov     edx, r15d
    mov     r8d, 88
    cmp     dword [rsp + 8], 4096       ; K
    jae     .do_alloc_kq
    lea     rsi, [rel k_mv_q4k_v4]
    mov     r8d, 80
%else
    lea     rsi, [rel k_mv_q4k_v4]
    mov     edx, r15d
    mov     r8d, 80
%endif
    jmp     .do_alloc_kq
%endif
%ifdef Q4K_DISPATCH_BY_K
    ; Opt-in (-DQ4K_DISPATCH_BY_K): split K across four warps only for long rows with
    ; enough output rows, K >= 4096 and M >= 1536; otherwise one warp per row. Chosen on
    ; a grid of both kernels timed interleaved on GA106 (RTX 3060); not measured elsewhere.
    cmp     dword [rsp + 8], 4096       ; K
    jb      .q4k_1w
    cmp     r15d, 1536
    jb      .q4k_1w
%else
    ; Split K across four warps for projections with at most 5120 output rows.
    cmp     r15d, 5120
    ja      .q4k_1w
%endif
    lea     rsi, [rel k_matvec_q4_k_q8_1_4w]
    mov     edx, r15d
    mov     r8d, 48
    jmp     .do_alloc_kq
.q4k_1w:
    lea     rsi, [rel k_matvec_q4_k_q8_1]
    lea     edx, [r15d + 3]
    shr     edx, 2
    mov     r8d, 48
    jmp     .do_alloc_kq

.sel_q6k:
%ifdef Q4K_VEC
    ; Four warps per row for every M (the 1-warp kernel is slower on the A10G even
    ; for the LM head); 32 weights per lane per super-block when K/256 is even.
    lea     rsi, [rel k_matvec_q6_k_q8_1_4w]
    mov     edx, r15d
    mov     r8d, 48
    test    dword [rsp + 8], 256        ; K/256 odd: rows are only 2-byte aligned
    jnz     .do_alloc_kq
    lea     rsi, [rel k_mv_q6k_w4]
    mov     r8d, 72
    jmp     .do_alloc_kq
%endif
    cmp     r15d, 5120
    ja      .q6k_1w
    lea     rsi, [rel k_matvec_q6_k_q8_1_4w]
    mov     edx, r15d
    mov     r8d, 48
    jmp     .do_alloc_kq
.q6k_1w:
    lea     rsi, [rel k_matvec_q6_k_q8_1]
    lea     edx, [r15d + 3]
    shr     edx, 2
    mov     r8d, 48

.do_alloc_kq:
    mov     rdi, rbx
    mov     rcx, 128
    mov     r9d, 0x400
    call    alloc_qmd_slot              ; rdx = cbuf0
    mov     [rdx + 0x160], r12          ; y_va
    mov     [rdx + 0x168], r13          ; w_va
    lea     rax, [rel g_gmod]
    mov     rcx, [rax + GMOD_VA_PX_Q8]
    mov     [rdx + 0x170], rcx          ; xq_va
    mov     [rdx + 0x178], r15d         ; M
    mov     ecx, [rsp + 8]              ; K
    mov     [rdx + 0x17c], ecx
    mov     ecx, [rel arg_stride]
    mov     [rdx + 0x180], ecx
    mov     ecx, [rel arg_add]
    mov     [rdx + 0x184], ecx
    mov     rcx, [rax + GMOD_VA_PX_SC]
    mov     [rdx + 0x188], rcx          ; xds_va
    jmp     .done_alloc

.do_alloc:
    mov     rdi, rbx
    mov     rcx, 128
    mov     r9d, 0x400
    call    alloc_qmd_slot              ; rdx = cbuf0
    mov     [rdx + 0x160], r12          ; y_va
    mov     [rdx + 0x168], r13          ; w_va
    mov     [rdx + 0x170], r14          ; x_va
    mov     [rdx + 0x178], r15d         ; M
    mov     eax, [rsp + 8]              ; K
    mov     [rdx + 0x17c], eax
    mov     eax, [rel arg_stride]
    mov     [rdx + 0x180], eax
    mov     eax, [rel arg_add]
    mov     [rdx + 0x184], eax

.done_alloc:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%ifdef SASS_SM120
; ----------------------------------------------------------------------------
; Internal helper: splitk_scratch() -> rax = split-K partials VA, or 0 when the
; GEMM must bake unsplit. The first call allocates the partials (SPLITK_MAX x
; MAX_PREFILL_CHUNK x min(dim, SK_MAX_COLS) floats) and the tile counters in
; one VRAM buffer and zeroes the counters. It allocates nothing under
; --pp-serial or for a model gpu_prefill_batch runs serially, and a failed
; allocation leaves every split-K GEMM unsplit. -DSPLITK_FORCE_ALLOC_FAIL
; fails it on purpose (test build; make clean after).
; ----------------------------------------------------------------------------
splitk_scratch:
    mov     rax, [rel sk_part_va]
    test    rax, rax
    jnz     .ret
    cmp     dword [rel sk_tried], 0
    jne     .ret                        ; tried and failed: rax = 0
    mov     dword [rel sk_tried], 1
    cmp     dword [rel pp_serial], 0
    jne     .ret
    mov     rcx, [rel g_ctx + CTX_DIM]
    or      rcx, [rel g_ctx + CTX_HIDDEN_DIM]
    test    ecx, 128                    ; gpu_prefill_batch's serial shape
    jnz     .ret
    push    rbx
    push    r12
    push    r13
    mov     rax, [rel g_ctx + CTX_DIM]
    add     rax, 63
    and     rax, -64
    mov     ecx, SK_MAX_COLS
    cmp     rax, rcx
    cmova   rax, rcx
    imul    r12, rax, SPLITK_MAX * MAX_PREFILL_CHUNK * 4    ; partial bytes
    lea     rdi, [r12 + SK_CTR_BYTES]
    xor     esi, esi
%ifdef SPLITK_FORCE_ALLOC_FAIL
    xor     eax, eax
%else
    call    gpu_alloc
%endif
    test    rax, rax
    jz      .pop_ret
    mov     rbx, rax
    lea     r13, [rax + r12]            ; counters after the partials
    mov     rdi, [rel g_gmod + GMOD_STAGE_VA]
    mov     ecx, SK_CTR_BYTES / 8
    xor     eax, eax
    rep     stosq
    sfence
    mov     rdi, r13
    mov     rsi, [rel g_gmod + GMOD_STAGE_VA]
    mov     edx, SK_CTR_BYTES
    call    gpu_dma_copy
    mov     [rel sk_ctr_va], r13
    mov     [rel sk_part_va], rbx
    mov     rax, rbx
.pop_ret:
    pop     r13
    pop     r12
    pop     rbx
.ret:
    ret
%endif

; ----------------------------------------------------------------------------
; Internal helper: bake_bp_gemm(rdi=slot, rsi=y_va, rdx=w_va, rcx=x_va, r8d=M, r9d=K)
; Uses globals: arg_stride, arg_add, arg_ldy, arg_qc.
; Bakes either Q8_0 IMMA GEMM or Q4_K/Q6_K HMMA GEMM and records dynamic patch!
; ----------------------------------------------------------------------------
bake_bp_gemm:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; [rsp]=K, [rsp+8]=bp_qmd_idx, [rsp+16]=pack class,
                                        ; [rsp+20]=slots used, [rsp+24]=ss_valid on entry
    lea     rbp, [rel g_gmod]
    mov     rbx, rdi                    ; slot
    mov     r12, rsi                    ; y_va
    mov     r13, rdx                    ; w_va
    mov     r15d, r8d                   ; M
    mov     [rsp], r9d                  ; K
    mov     rax, rbx
    sub     rax, [rel bp_slot_base]
    mov     [rsp + 8], rax              ; bp_qmd_idx
    mov     eax, [rel ss_valid]
    mov     [rsp + 24], eax
    mov     dword [rsp + 20], 1
    ; A projection marked Q8 by pf_retarget: its own class picks a pack GEMM.
    xor     eax, eax
%macro BG_KC 1
    cmp     r13, [rel li_w_%1]
    jne     %%n
    mov     eax, [rel li_kc_%1]
%%n:
%endmacro
    BG_KC q
    BG_KC k
    BG_KC v
    BG_KC o
    BG_KC gate
    BG_KC up
    BG_KC down
    mov     [rsp + 16], eax

    mov     eax, [rel arg_qc]
    test    eax, eax
    jnz     .kquant
    cmp     dword [rsp + 16], 0
    jne     .pack

    ; Q8_0 IMMA GEMM (placeholder 64x64; dynamically switched in gpu_prefill_batch)
    mov     rdi, rbx
    lea     rsi, [rel k_gemm_imma_q8_0]
    mov     edx, 1
    mov     rcx, 256
    mov     r8d, 80
    mov     r9d, 0x4800
    call    alloc_qmd_slot
    mov     [rdx + 0x160], r12
    mov     [rdx + 0x168], r13
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x170], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x178], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x180], rax
    mov     [rdx + 0x188], r15d         ; M
    mov     eax, [rsp]
    mov     [rdx + 0x18c], eax          ; K
    mov     eax, [rel arg_stride]
    mov     [rdx + 0x190], eax
    mov     eax, [rel arg_add]
    mov     [rdx + 0x194], eax

%ifdef SASS_SM120
    ; Split-K (k_gemm_imma_64x128_sk_q8_0, two splits) for an output no wider
    ; than dim whose 64x128 tiles at a full chunk, doubled, still fit on the
    ; SMs, with an even number of BK=64 steps and >= SPLITK_MIN_ITERS per
    ; split. The patch carries the split count.
    xor     r10d, r10d                  ; splits (0 = never split)
    mov     rax, [rel g_ctx + CTX_DIM]
    cmp     r15, rax
    ja      .q8_sk_done
    mov     eax, r15d
    shr     eax, 6
    imul    eax, 2 * MAX_PREFILL_CHUNK / 128    ; 64x128 tiles at a full chunk, x 2
    cmp     eax, SPLITK_SMS
    ja      .q8_sk_done
    mov     r9d, [rsp]
    shr     r9d, 6                      ; BK=64 steps
    test    r9d, 1
    jnz     .q8_sk_done
    cmp     r9d, 2 * SPLITK_MIN_ITERS
    jb      .q8_sk_done
    push    rdx
    push    r9
    call    splitk_scratch
    pop     r9
    pop     rdx
    xor     r10d, r10d
    test    rax, rax
    jz      .q8_sk_done                 ; no scratch: unsplit
    mov     r10d, 2
    shr     r9d, 1
    mov     [rdx + 0x198], r9d          ; BK=64 steps per split
    mov     dword [rdx + 0x19c], 1      ; splits - 1
    mov     rax, [rel sk_part_va]
    mov     [rdx + 0x1a0], rax
    mov     rax, [rel sk_ctr_va]
    mov     [rdx + 0x1a8], rax
.q8_sk_done:
%endif
    mov     edi, [rsp + 8]
    mov     esi, BP_PATCH_GEMM_Q8
%ifdef SASS_SM120
    mov     edx, r10d
%else
    xor     edx, edx
%endif
    mov     ecx, r15d
    mov     r8d, [rsp]
    call    record_bp_patch
    jmp     .done

.kquant:
    lea     rsi, [rel k_gemm_q4_k_hmma_sm86]
    lea     rcx, [rel k_gemm_q6_k_hmma_sm86]
    cmp     eax, QCLASS_Q6K
    cmove   rsi, rcx
    mov     rdi, rbx
    mov     edx, 1                      ; grid_x patched to (B+63)>>6
    mov     rcx, 128
    mov     r8d, 128
    mov     r9d, 0x4000
    call    alloc_qmd_slot              ; rax = qmd, rdx = cbuf0
    mov     ecx, r15d
    shr     ecx, 6                      ; static grid_y = M / 64 (swizzled!)
    mov     [rax + 13*4], ecx
    mov     [rdx + 0x160], r12          ; Y_va
    mov     [rdx + 0x168], r13          ; W_va
    mov     rax, [rel packed_f16_va]
    mov     [rdx + 0x170], rax          ; X in HMMA B-fragment order
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x178], rax          ; state_va
    mov     [rdx + 0x180], r15d         ; M
    mov     eax, [rsp]
    mov     [rdx + 0x184], eax          ; K
    mov     eax, [rel arg_stride]
    mov     [rdx + 0x188], eax          ; W_row_stride
    mov     eax, [rel arg_add]
    mov     [rdx + 0x18c], eax          ; add_res
    mov     eax, [rel arg_ldy]
    mov     [rdx + 0x190], eax          ; ldY (0 -> M)
    mov     dword [rdx + 0x194], 1

%ifdef SASS_SM120
    ; Split-K (k_gemm_q{4,6}_k_hmma_sk, two splits) for an output no wider
    ; than dim whose 64x64 tiles at a full chunk, doubled, still run in one
    ; wave (three CTAs per SM), with an even number of super-blocks and >=
    ; SPLITK_KQ_MIN_SB per split. Three splits on Qwen3-0.6B's down projection
    ; measured slower than two. The splits go in the patch flags' high byte.
    xor     r10d, r10d                  ; splits (0 = never split)
    mov     rax, [rel g_ctx + CTX_DIM]
    cmp     r15, rax
    ja      .kq_sk_done
    mov     eax, r15d
    shr     eax, 6
    imul    eax, 2 * MAX_PREFILL_CHUNK / 64     ; 64x64 tiles at a full chunk, x 2
    cmp     eax, SPLITK_SMS * 3
    ja      .kq_sk_done
    mov     eax, [rsp]
    shr     eax, 8                      ; super-blocks
    test    eax, 1
    jnz     .kq_sk_done
    cmp     eax, 2 * SPLITK_KQ_MIN_SB
    jb      .kq_sk_done
    push    rdx
    push    rax
    call    splitk_scratch
    mov     rcx, rax
    pop     rax
    pop     rdx
    xor     r10d, r10d
    test    rcx, rcx
    jz      .kq_sk_done                 ; no scratch: unsplit
    mov     r10d, 2
    shr     eax, 1
    mov     [rdx + 0x198], eax          ; super-blocks per split
    mov     dword [rdx + 0x19c], 1      ; splits - 1
    mov     rax, [rel sk_part_va]
    mov     [rdx + 0x1a0], rax
    mov     rax, [rel sk_ctr_va]
    mov     [rdx + 0x1a8], rax
.kq_sk_done:
%endif
    mov     edi, [rsp + 8]
    mov     esi, BP_PATCH_GEMM_KQUANT
    mov     edx, [rel arg_qc]
%ifdef SASS_SM120
    shl     r10d, 8
    or      edx, r10d
%endif
    mov     ecx, r15d
    mov     r8d, [rsp]
    call    record_bp_patch

    jmp     .done

.pack:
    ; Pack GEMM on the stored K-quant weights; Q8 block sums first when the
    ; kernel needs them and PX_SS does not hold the current PX_Q8's yet.
    mov     edi, [rsp + 16]
    call    pf_gemm_entry
    mov     r14, rax
    cmp     qword [r14 + PFE_PREP], 0
    je      .pack_gemm
    cmp     dword [rsp + 24], 0
    jne     .pack_gemm
    mov     rdi, rbx
    mov     rsi, [r14 + PFE_PREP]       ; activation scales + block sums -> XS (one CTA per token row)
    mov     edx, 64                     ; grid_x patched to B_pad
    mov     ecx, 256
    mov     r8d, 64
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x180], rax          ; batch_B (XS token stride = B rounded up to 128)
    mov     rax, [rel px_ss_va]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x170], rax
    mov     eax, [rsp]
    shr     eax, 5
    mov     [rdx + 0x178], eax          ; 32-blocks per token
    mov     edi, [rsp + 8]
    mov     esi, BP_PATCH_GX_BPAD
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    record_bp_patch
    inc     rbx
    inc     qword [rsp + 8]
    mov     dword [rsp + 20], 2
    mov     dword [rsp + 24], 1
.pack_gemm:
    mov     rdi, rbx
    mov     rsi, [r14 + PFE_KERNEL]
    mov     edx, 1                      ; grid patched per chunk
    mov     ecx, [r14 + PFE_BLOCK]
    mov     r8d, [r14 + PFE_REGS]
    mov     r9d, [r14 + PFE_SMEM]
    call    alloc_qmd_slot
    mov     [rdx + 0x160], r12
    mov     [rdx + 0x168], r13
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x170], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x178], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x180], rax
    mov     eax, [rel arg_ldy]          ; Y row stride (split Q+K / V write into PQKV)
    test    eax, eax
    jnz     .pack_ldy
    mov     eax, r15d
.pack_ldy:
    mov     [rdx + 0x188], eax
    mov     eax, [rsp]
    mov     [rdx + 0x18c], eax          ; K
    mov     eax, [rel arg_stride]
    mov     [rdx + 0x190], eax
    mov     eax, [rel arg_add]
    mov     [rdx + 0x194], eax
    mov     rax, [rel px_ss_va]
    mov     [rdx + 0x198], rax
    mov     dword [rdx + 0x1a0], 0      ; stream-K CTAs (patched per chunk)
    mov     eax, r15d
    shr     eax, 6
    mov     [rdx + 0x1a4], eax          ; M / 64
    mov     rax, [rel px_fx_va]
    mov     [rdx + 0x1a8], rax
    mov     eax, [rsp + 24]
    mov     [rsp + 28], eax             ; ss_valid after this GEMM
    mov     edi, [rsp + 8]
    mov     esi, BP_PATCH_GEMM_PACK
    mov     edx, [rsp + 16]
    mov     ecx, r15d
    mov     r8d, [rsp]
    call    record_bp_patch
    ; the stream-K fixup QMD right after the GEMM (grid / CTAs patched per chunk)
    cmp     qword [r14 + PFE_POST], 0
    je      .pack_end
    inc     rbx
    inc     dword [rsp + 20]
    mov     rdi, rbx
    mov     rsi, [r14 + PFE_POST]
    mov     edx, 1
    mov     ecx, 256
    mov     r8d, 56
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     [rdx + 0x160], r12
    mov     rax, [rel px_fx_va]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x170], rax
    mov     eax, [rel arg_ldy]
    test    eax, eax
    jnz     .post_ldy
    mov     eax, r15d
.post_ldy:
    mov     [rdx + 0x178], eax
    mov     eax, [rsp]
    shr     eax, 6
    mov     [rdx + 0x17c], eax          ; K / 64
    mov     eax, r15d
    shr     eax, 6
    mov     [rdx + 0x180], eax          ; M / 64
    mov     dword [rdx + 0x184], 0
.pack_end:
    mov     eax, [rsp + 28]
    mov     [rel ss_valid], eax
    jmp     .done_pack

.done:
    mov     eax, [rsp + 24]             ; a Q8_0 / HMMA GEMM leaves PX_Q8 as it was
    mov     [rel ss_valid], eax
.done_pack:
    mov     eax, [rsp + 20]             ; QMD slots used
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal helpers: bake_bp_rmsnorm_q8(rdi=slot, rsi=norm_w_va)
;                   bake_bp_rmsnorm_f16(rdi=slot, rsi=norm_w_va)
; ----------------------------------------------------------------------------
bake_bp_rmsnorm_q8:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8                      ; 4 pushes + 8 + ret = 48 (16B aligned)
    lea     rbx, [rel g_ctx]
    lea     rbp, [rel g_gmod]
    mov     r12, rdi
    mov     r13, rsi
    lea     rsi, [rel k_rmsnorm_quant_q8_batch]
    mov     rdx, 64
    mov     rcx, 256
    mov     r8d, 40
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_PX]
    mov     [rdx + 0x170], rax
    mov     [rdx + 0x178], r13
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x180], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x188], eax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x18c], eax
    mov     eax, [rbp + GMOD_INV_DIM]
    mov     [rdx + 0x190], eax
    mov     rdi, r12
    sub     rdi, [rel bp_slot_base]
    mov     esi, BP_PATCH_GX_BPAD
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    record_bp_patch
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

bake_bp_rmsnorm_f16:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    lea     rbp, [rel g_gmod]
    mov     r12, rdi
    mov     r13, rsi
    lea     rsi, [rel k_rmsnorm_batch_outf16]
    mov     rdx, 1
    mov     rcx, 256
    mov     r8d, 64
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rel packed_f16_va]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_PX]
    mov     [rdx + 0x168], rax
    mov     [rdx + 0x170], r13
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x178], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x180], eax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x184], eax
    mov     eax, [rbp + GMOD_INV_DIM]
    mov     [rdx + 0x188], eax
    mov     rdi, r12
    sub     rdi, [rel bp_slot_base]
    mov     esi, BP_PATCH_GX_B
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    record_bp_patch
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; int64 gpu_model_init(const char *asmbin_path, uint64 max_seq_override, uint32 gpu_idx)
; rdi = path, rsi = max_seq_override (0 = default 2048), edx = gpu_idx
; Returns 0 on success, negative error code on failure.
; ============================================================================
gpu_model_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack locals: STAT_SIZE(144) + layer_ptrs(128) + align = 280 bytes (6*8 + 280 + 8 = 336, 16B aligned)
    sub     rsp, 280
    ; [rsp + 0..143] = struct stat
    ; [rsp + 144] = max_seq_override
    ; [rsp + 152] = gpu_idx
    ; [rsp + 160] = layer_idx l
    ; [rsp + 168] = qmd_slot_idx
    ; [rsp + 176] = p_in_norm (VRAM VA)
    ; [rsp + 184] = p_q_norm
    ; [rsp + 192] = p_k_norm
    ; [rsp + 200] = p_post_norm
    ; [rsp + 208] = p_qkv_proj
    ; [rsp + 216] = p_o_proj
    ; [rsp + 224] = p_gate_up_proj
    ; [rsp + 232] = p_down_proj
    ; [rsp + 240] = k_cache_l_va
    ; [rsp + 248] = v_cache_l_va

    mov     [rsp + 144], rsi
    mov     [rsp + 152], rdx

    lea     rbx, [rel g_ctx]
    lea     rbp, [rel g_gmod]

    ; 1. Open and mmap .asmbin read-only
    call    sys_openat_ro
    test    rax, rax
    js      .err_open
    mov     r13, rax                    ; fd

    mov     rdi, r13
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .err_close
    mov     r14, [rsp + STAT_ST_SIZE]   ; file_size

    mov     rdi, r14
    mov     rsi, r13
    call    sys_mmap_file
    mov     r15, rax                    ; mmap_base
    mov     rdi, r13
    call    sys_close
    test    r15, r15
    js      .err_mmap

    ; 2. Validate .asmbin v2 (FP16 scales required for our SM86 Q8_0 FP16-scale kernels!)
    cmp     r14, 24
    jb      .err_hdr
    mov     [rbx+CTX_MMAP_BASE], r15
    mov     [rbx+CTX_MMAP_SIZE], r14
    cmp     dword [r15], GGUF_MAGIC
    jne     .asmbin
    mov     rdi,r15
    mov     rsi,r14
    call    gg_parse
    cmp     eax,-2
    je      .err_type
    test    eax,eax
    jnz     .err_hdr
    mov     rax,[rbx+CTX_MAX_SEQ]
    mov     rcx,[rsp+144]
    test    rcx,rcx
    jz      .arena
    cmp     rax,rcx
    cmova   rax,rcx
    mov     [rbx+CTX_MAX_SEQ],rax
    jmp     .arena
.asmbin:
    cmp     r14,112
    jb      .err_hdr
    mov     dword [gg_has_norm],1
    cmp     dword [r15 + HDR_MAGIC], ASMBIN_MAGIC
    jne     .err_hdr
    cmp     dword [r15 + HDR_VERSION], ASMBIN_VERSION_V2
    jne     .err_hdr

    mov     [rbx + CTX_MMAP_BASE], r15
    mov     [rbx + CTX_MMAP_SIZE], r14
    mov     dword [rbx + CTX_FP16_SCALES], 1
    mov     dword [rbx + CTX_SCALE_SHIFT], 4

    ; Parse header dims into g_ctx
    mov     eax, [r15 + HDR_DIM]
    mov     [rbx + CTX_DIM], rax
    mov     eax, [r15 + HDR_HIDDEN_DIM]
    mov     [rbx + CTX_HIDDEN_DIM], rax
    mov     eax, [r15 + HDR_N_LAYERS]
    mov     [rbx + CTX_N_LAYERS], rax
    mov     eax, [r15 + HDR_N_HEADS]
    mov     [rbx + CTX_N_HEADS], rax
    mov     eax, [r15 + HDR_N_KV_HEADS]
    mov     [rbx + CTX_N_KV_HEADS], rax
    mov     eax, [r15 + HDR_HEAD_DIM]
    mov     [rbx + CTX_HEAD_DIM], rax

    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_Q_DIM], rax
    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_KV_DIM], rax

    mov     eax, [r15 + HDR_VOCAB_SIZE]
    mov     [rbx + CTX_VOCAB_SIZE], rax

    ; Cap max_seq to override (default 2048 if override == 0)
    mov     eax, [r15 + HDR_MAX_SEQ_LEN]
    mov     rcx, [rsp + 144]
    test    rcx, rcx
    jnz     .have_seq
    mov     ecx, 2048
.have_seq:
    cmp     rcx, rax
    ja      .use_hdr_seq
    mov     rax, rcx
.use_hdr_seq:
    mov     [rbx + CTX_MAX_SEQ], rax

    mov     rax, [r15 + HDR_LAYER_STRIDE]
    mov     [rbx + CTX_LAYER_STRIDE], rax
    mov     eax, [r15 + HDR_HT_MASK]
    mov     [rbx + CTX_HT_MASK], rax
    mov     eax, [r15 + HDR_EOS_1]
    mov     [rbx + CTX_EOS_1], rax
    mov     eax, [r15 + HDR_EOS_2]
    mov     [rbx + CTX_EOS_2], rax
    mov     eax, [r15 + HDR_RMS_EPS]
    mov     [rbx + CTX_RMS_EPS], eax
    mov     eax, [r15 + HDR_ROPE_THETA]
    mov     [rbx + CTX_ROPE_THETA], eax

    ; Tokenizer pointers (CPU mmap - used directly by shared/tokenizer.asm!)
    mov     rax, [r15 + HDR_OFF_TOKENIZER]
    add     rax, r15
    mov     rcx, [rax + TOKH_OFF_B2T]
    add     rcx, rax
    mov     [rbx + CTX_B2T_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_OFFSETS]
    add     rcx, rax
    mov     [rbx + CTX_TOK_OFFS_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_BYTES]
    add     rcx, rax
    mov     [rbx + CTX_TOK_BYTES_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_HT]
    add     rcx, rax
    mov     [rbx + CTX_HT_PTR], rcx

.arena:
    mov     dword [rbx+CTX_FP16_SCALES],1
    mov     dword [rbx+CTX_SCALE_SHIFT],4
    ; Allocate prompt and generation arrays from the selected context.
    mov     rdi,[rbx+CTX_MAX_SEQ]
    lea     rdi,[rdi*8+4096]
    mov     [rbx+CTX_ARENA_SIZE],rdi
    call    sys_mmap_anon
    test    rax,rax
    js      .err_arena
    mov     [rbx+CTX_ARENA_BASE],rax
    mov     [rbx+CTX_BUF_PROMPT],rax
    mov     rcx,[rbx+CTX_MAX_SEQ]
    lea     rax,[rax+rcx*4]
    mov     [rbx+CTX_BUF_GEN],rax
    lea     rax,[rax+rcx*4+63]
    and     rax,-64
    mov     [rbx+CTX_BUF_INV_FREQ],rax
    lea     rcx,[rax+1024]
    mov     [rbx+CTX_BUF_COS],rcx
    lea     rcx,[rax+2048]
    mov     [rbx+CTX_BUF_SIN],rcx

    ; Precompute scalar constants in g_gmod
    ; inv_dim = 1.0f / dim, inv_hdim = 1.0f / head_dim, att_scale = 1.0f / sqrt(head_dim)
    vmovss  xmm1, [rel f_one_const]
    mov     rax, [rbx + CTX_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vdivss  xmm2, xmm1, xmm0
    vmovss  [rbp + GMOD_INV_DIM], xmm2

    mov     rax, [rbx + CTX_HEAD_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vdivss  xmm2, xmm1, xmm0
    vmovss  [rbp + GMOD_INV_HDIM], xmm2
    vsqrtss xmm0, xmm0, xmm0
    vdivss  xmm2, xmm1, xmm0
    vmovss  [rbp + GMOD_ATT_SCALE], xmm2

    ; A pair shares its KV tile for even group sizes. For odd sizes the CTA handles one head.
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     [gqa_group],eax
    mov     ecx,2
    test    eax,1
    jz      .paired
    dec     ecx
.paired:
    mov     [gqa_pair],ecx
    mov     ecx,eax
    lea     eax,[rcx+65535]
    xor     edx,edx
    div     ecx
    mov     [rbp + GMOD_GQA_RECIP], eax

    ; kv_head_stride = max_seq * head_dim * 4
    mov     rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    cmp     dword [kv_fp16],0
    je      .kv_stride
    shr     rax,1
.kv_stride:
    mov     [rbp + GMOD_KV_HEAD_STRIDE], eax
    ; layer_kv_bytes = kv_head_stride * n_kv_heads
    imul    rax, [rbx + CTX_N_KV_HEADS]
    mov     rcx,rax
    dec     rcx
    shr     rcx,32
    jnz     .err_hdr
    mov     [rbp + GMOD_LAYER_KV_BYTES], rax

    ; 3. Initialize RTX 3090 via raw NVRM/UVM driver!
    mov     edi, [rsp + 152]
    call    gpu_init
    test    rax, rax
    js      .err_gpu

    ; 4. Allocate 16 MiB write-combined sysmem staging buffer (fast burst DMA upload!)
    mov     rdi, STAGE_CHUNK_BYTES
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rbp + GMOD_STAGE_VA], rax

    ; 5. Allocate VRAM for weights (off_embed .. file_size)
    ;    Fast path: try CPU WC mapping (ReBAR 32GB BAR1 -> ~80 ms direct memcpy!)
    ;    Fallback (256MB BAR1): pure VRAM + 16 MiB DMA Copy Engine streaming
    cmp     qword [gg_arch],0
    je      .asmbin_weights
    mov     rdi,[gg_weights_size]
    mov     esi,GPU_ALLOC_CPU | GPU_ALLOC_WC
    call    gpu_alloc
    mov     edx,1
    test    rax,rax
    jnz     .gg_vram
    xor     esi,esi
    mov     rdi,[gg_weights_size]
    call    gpu_alloc
    test    rax,rax
    jz      .err_alloc
    xor     edx,edx
.gg_vram:
    mov     [rbp+GMOD_VRAM_WEIGHTS],rax
    mov     [rbp+GMOD_VRAM_EMB],rax
    mov     rcx,[gg_layers_offset]
    add     rcx,rax
    mov     [rbp+GMOD_VRAM_LAYERS],rcx
    mov     rcx,[gg_norm_offset]
    add     rcx,rax
    mov     [rbp+GMOD_VRAM_FNORM],rcx
    mov     rcx,[gg_output_offset]
    add     rcx,rax
    mov     [output_va],rcx
    mov     rdi,rax
    mov     rsi,[rbp+GMOD_STAGE_VA]
    call    gg_upload
    jmp     .code
.asmbin_weights:
    mov     r12, [r15 + HDR_OFF_EMBED]
    mov     r13, r14
    sub     r13, r12                    ; weights_bytes = file_size - off_embed
    mov     rdi, r13
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jnz     .weights_direct_copy

    mov     rdi, r13
    xor     esi, esi                    ; pure VRAM fallback
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rbp + GMOD_VRAM_WEIGHTS], rax
    mov     [rbp + GMOD_VRAM_EMB], rax
    mov     rdi, rax
    lea     rsi, [r15 + r12]
    mov     rdx, r13
    call    dma_upload_cpu_to_vram
    mov     rax, [rbp + GMOD_VRAM_WEIGHTS]
    jmp     .weights_ptrs_done

.weights_direct_copy:
    mov     [rbp + GMOD_VRAM_WEIGHTS], rax
    mov     [rbp + GMOD_VRAM_EMB], rax
    ; Direct Write-Combining copy CPU -> GDDR6X over PCIe Gen4 ReBAR!
    mov     rdi, rax
    lea     rsi, [r15 + r12]
    mov     rcx, r13
    shr     rcx, 3
    rep     movsq
    mov     rcx, r13
    and     rcx, 7
    rep     movsb
    sfence
    mov     rax, [rbp + GMOD_VRAM_WEIGHTS]

.weights_ptrs_done:
    mov     [output_va],rax
    mov     rcx, [r15 + HDR_OFF_LAYERS]
    sub     rcx, r12
    add     rcx, rax
    mov     [rbp + GMOD_VRAM_LAYERS], rcx

    mov     rcx, [r15 + HDR_OFF_FINAL_NORM]
    sub     rcx, r12
    add     rcx, rax
    mov     [rbp + GMOD_VRAM_FNORM], rcx

.code:
    ; A QMD prefetch starts at the selected kernel, even near the end of
    ; the image. Cover the entire window across the following VRAM gap.
    lea     rdi,[rel sass_kernels_end]
    lea     rax,[rel sass_kernels_start]
    sub     rdi,rax
    add     rdi,BATCH_PREFETCH_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rbp + GMOD_VRAM_CODE], rax

    mov     rdi, rax
    lea     rsi, [rel sass_kernels_start]
    lea     rdx, [rel sass_kernels_end]
    sub     rdx, rsi
    call    dma_upload_cpu_to_vram

    ; 7. Precompute exact FP64->FP32 RoPE cos/sin tables [max_seq, head_dim/2] & upload to VRAM!
    mov     rdi, [rbx + CTX_BUF_INV_FREQ]
    mov     rsi, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_ROPE_THETA]
    call    init_rope_freqs

    mov     r12, [rbx + CTX_HEAD_DIM]
    shr     r12, 1                      ; half_dim (64)
    mov     r13, [rbx + CTX_MAX_SEQ]
    imul    r13, r12
    shl     r13, 2                      ; table_bytes = max_seq * half_dim * 4 (e.g. 512 KiB)

    mov     rdi, r13
    shl     rdi, 1                      ; cos + sin together
    xor     esi, esi                    ; VRAM
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rbp + GMOD_VRAM_ROPE_COS], rax
    lea     rcx, [rax + r13]
    mov     [rbp + GMOD_VRAM_ROPE_SIN], rcx

    ; Fill staging buffer with cos[0..max_seq-1] then sin[0..max_seq-1] using shared/math.asm!
    mov     r14, [rbp + GMOD_STAGE_VA]  ; staging cos base
    cmp     r13,STAGE_CHUNK_BYTES/2
    jbe     .rope_buffer
    lea     rdi,[r13*2]
    call    sys_mmap_anon
    test    rax,rax
    js      .err_arena
    mov     r14,rax
.rope_buffer:
    lea     r15, [r14 + r13]            ; staging sin base
    xor     r12d, r12d                  ; pos = 0
.rope_lp:
    cmp     r12, [rbx + CTX_MAX_SEQ]
    jae     .rope_upload
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1                      ; half_dim
    mov     rax, r12
    imul    rax, rcx
    shl     rax, 2                      ; pos * half_dim * 4
    lea     rdi, [r14 + rax]            ; cos_out
    lea     rsi, [r15 + rax]            ; sin_out
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     r8,  r12                    ; pos
    call    compute_rope_cs
    inc     r12
    jmp     .rope_lp

.rope_upload:
    sfence
    mov     rdi, [rbp + GMOD_VRAM_ROPE_COS]
    mov     rsi, r14
    mov     rdx, r13
    shl     rdx, 1
    cmp     r13,STAGE_CHUNK_BYTES/2
    ja      .large_rope
    call    gpu_dma_copy
    jmp     .rope_ready
.large_rope:
    call    dma_upload_cpu_to_vram
    mov     rdi,r14
    lea     rsi,[r13*2]
    call    sys_munmap
.rope_ready:

    ; Allocate activation buffers, argmax scratch and the persistent KV cache.
    mov     rdi,[rbx+CTX_DIM]
    add     rdi,[rbx+CTX_Q_DIM]
    add     rdi,[rbx+CTX_KV_DIM]
    add     rdi,[rbx+CTX_HIDDEN_DIM]
    shl     rdi,1
    add     rdi,[rbx+CTX_VOCAB_SIZE]
    lea     rdi,[rdi*4+4096]
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rbp + GMOD_VRAM_ACTS], rax

    ; Lay out activation buffers (q/k/v contiguous, gate/up contiguous!)
    mov     r12, rax
    mov     [rbp + GMOD_VA_X], r12
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    add     r12, rax
    ALIGN256 r12
    mov     [rbp + GMOD_VA_XB], r12
    add     r12, rax
    ALIGN256 r12

    ; Contiguous Q, K, V
    mov     [rbp + GMOD_VA_Q], r12
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    add     r12, rax
    mov     [rbp + GMOD_VA_K], r12
    mov     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    add     r12, rax
    mov     [rbp + GMOD_VA_V], r12
    add     r12, rax
    ALIGN256 r12

    mov     [rbp + GMOD_VA_ATT_OUT], r12
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    add     r12, rax
    ALIGN256 r12

    ; Contiguous Gate, Up
    mov     [rbp + GMOD_VA_GATE], r12
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 2
    add     r12, rax
    mov     [rbp + GMOD_VA_UP], r12
    add     r12, rax
    ALIGN256 r12

    mov     [rbp + GMOD_VA_LOGITS], r12
    mov     rax,[rbx+CTX_VOCAB_SIZE]
    lea     rax,[r12+rax*4+255]
    and     rax,-256
    mov     [argmax_scratch],rax

    cmp     dword [sample_temp], 0
    je      .sample_buffer_ready
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    lea     r12, [rcx + 1023]
    and     r12, -1024
    mov     rdi, r12
    shr     rdi, 3
    lea     rdi, [rdi + r12*4]
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [sample_scores], rax
    lea     rax, [rax + r12*4]
    mov     [sample_masks], rax
.sample_buffer_ready:

%ifdef SASS_SM120
    ; Block counters for the SwiGLU matvec's Q8_1 output, one u32 per 32 rows,
    ; then the split-KV attention buffer (u32 counter per head at +0, (m, l)
    ; per CTA at +0x1000, o per CTA at +0x2000). Zero once here; each last CTA
    ; leaves its counter at zero.
    mov     r12, [rbx + CTX_HIDDEN_DIM]
    shr     r12, 3                      ; (H / 32) * 4 bytes
    add     r12, 4095
    and     r12, -4096
    lea     rdi, [r12 + ATT_SPLIT_BYTES]
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rel ffn_q8_ctr], rax
    add     rax, r12
    mov     [rel att_split_buf], rax
    add     r12, ATT_SPLIT_BYTES
    mov     dword [rel att_n_qmds], 0
    mov     dword [rel att_n_patch], 0
    mov     dword [rel att_grid_splits], 1
    ; An .asmbin header's H is not bounded, so clear at most one staging
    ; chunk and copy it as often as the buffer needs.
    mov     rcx, r12
    cmp     rcx, STAGE_CHUNK_BYTES
    jbe     .ctr_fill
    mov     ecx, STAGE_CHUNK_BYTES
.ctr_fill:
    mov     rdi, [rbp + GMOD_STAGE_VA]
    shr     rcx, 3
    xor     eax, eax
    rep     stosq
    sfence
    mov     r13, [rel ffn_q8_ctr]
.ctr_copy:
    mov     rdx, r12
    cmp     rdx, STAGE_CHUNK_BYTES
    jbe     .ctr_chunk
    mov     edx, STAGE_CHUNK_BYTES
.ctr_chunk:
    sub     r12, rdx
    mov     rdi, r13
    add     r13, rdx
    mov     rsi, [rbp + GMOD_STAGE_VA]
    call    gpu_dma_copy
    test    r12, r12
    jnz     .ctr_copy
%endif

    ; KV-cache in GDDR6X VRAM
    mov     r12, [rbp + GMOD_LAYER_KV_BYTES]
    imul    r12, [rbx + CTX_N_LAYERS]   ; total K-cache bytes
    mov     rdi, r12
    shl     rdi, 1                      ; K + V
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rbp + GMOD_VRAM_KCACHE], rax
    add     rax, r12
    mov     [rbp + GMOD_VRAM_VCACHE], rax

    ; 8b. Allocate VRAM for Batched Tensor Core (IMMA.16832) Prefill buffers (MAX_PREFILL_CHUNK=512)
    ;     PX [512, dim] f32 + PQKV [512, q+2kv] f32 + PATT [512, q] f32 + PGU [512, 2*H] f32
    ;     + PX_Q8 [512, H] s8 + PX_SC [512, H/32] f32  (~28 MiB for Qwen3-0.6B)
    mov     r12, [rbx + CTX_DIM]
    shl     r12, 2
    imul    r12, MAX_PREFILL_CHUNK      ; PX bytes
    ALIGN256 r12
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    imul    rax, MAX_PREFILL_CHUNK      ; PQKV bytes
    ALIGN256 rax
    add     r12, rax
    mov     rax, [rbx + CTX_Q_DIM]
    cmp     rax, [rbx + CTX_DIM]
    cmovb   rax, [rbx + CTX_DIM]
    shl     rax, 2
    imul    rax, MAX_PREFILL_CHUNK      ; PATT bytes (max(q_dim, dim))
    ALIGN256 rax
    add     r12, rax
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 3                      ; 2 * hidden_dim * 4
    imul    rax, MAX_PREFILL_CHUNK      ; PGU bytes
    ALIGN256 rax
    add     r12, rax
    mov     rax, [rbx + CTX_HIDDEN_DIM] ; >= q_dim >= dim
    cmp     rax,[rbx+CTX_DIM]
    cmovb   rax,[rbx+CTX_DIM]
    cmp     rax, [rbx + CTX_Q_DIM]
    jae     .pxq8_max_ok
    mov     rax, [rbx + CTX_Q_DIM]
.pxq8_max_ok:
    mov     r13, rax                    ; max_K for PX_Q8
    imul    rax, MAX_PREFILL_CHUNK      ; PX_Q8 bytes
    ALIGN256 rax
    add     r12, rax
    mov     rax, r13
    shr     rax, 5
    shl     rax, 2
    imul    rax, MAX_PREFILL_CHUNK      ; PX_SC bytes
    ALIGN256 rax
    add     r12, rax
    add     r12, rax                    ; PX_SS: XS {sx, sx, ss, ss} per 64 (2 x PX_SC bytes)
    add     r12, rax
    add     r12, PF_FX_BYTES + 256      ; stream-K partial tiles
    add     r12, 4096

    mov     rdi, r12
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rbp + GMOD_VRAM_PREFILL], rax

    mov     r12, rax
    mov     [rbp + GMOD_VA_PX], r12
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    imul    rax, MAX_PREFILL_CHUNK
    add     r12, rax
    ALIGN256 r12

    mov     [rbp + GMOD_VA_PQKV], r12
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    imul    rax, MAX_PREFILL_CHUNK
    add     r12, rax
    ALIGN256 r12

    mov     [rbp + GMOD_VA_PATT], r12
    mov     rax, [rbx + CTX_Q_DIM]
    cmp     rax, [rbx + CTX_DIM]
    cmovb   rax, [rbx + CTX_DIM]
    shl     rax, 2
    imul    rax, MAX_PREFILL_CHUNK
    add     r12, rax
    ALIGN256 r12

    mov     [rbp + GMOD_VA_PGU], r12
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 3
    imul    rax, MAX_PREFILL_CHUNK
    add     r12, rax
    ALIGN256 r12

    mov     [rbp + GMOD_VA_PX_Q8], r12
    mov     rax, r13
    imul    rax, MAX_PREFILL_CHUNK
    add     r12, rax
    ALIGN256 r12

    mov     [rbp + GMOD_VA_PX_SC], r12
    mov     rax, r13
    shr     rax, 5
    shl     rax, 2
    imul    rax, MAX_PREFILL_CHUNK
    ALIGN256 rax
    add     rax, r12
    mov     [rel px_ss_va], rax         ; PX_SS = PX_SC + PX_SC bytes
    mov     rcx, r13
    shr     rcx, 5
    shl     rcx, 2
    imul    rcx, MAX_PREFILL_CHUNK
    ALIGN256 rcx
    add     rax, rcx
    add     rax, rcx
    mov     [rel px_fx_va], rax         ; FX after PX_SS (2 x PX_SC bytes)

    ; Scan the validated per-layer descriptors before reserving FP16 scratch.
    ; The original Q8-only allocation and command graph remain sufficient there.
    cmp     qword [rel gg_arch], 0
    je      .packed_scratch_ready
    mov     rcx, [rbx + CTX_N_LAYERS]
    imul    rcx, GG_LAYER_SLOTS
    lea     rsi, [rel gg_layer_tensors]
.scan_prefill_types:
    mov     eax, [rsi + gt.type]
    cmp     eax, GGML_Q4_K
    je      .packed_scratch_alloc
    cmp     eax, GGML_Q6_K
    je      .packed_scratch_alloc
    add     rsi, gt_size
    dec     rcx
    jnz     .scan_prefill_types
    jmp     .packed_scratch_ready
.packed_scratch_alloc:
    imul    rdi, r13, 2 * MAX_PREFILL_CHUNK
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rel packed_f16_va], rax
.packed_scratch_ready:
    ; Slot budgets: DEC_SLOTS_LAYER / BP_SLOTS_LAYER per layer (see their
    ; definitions), GRAPH_SLOTS_FIXED per graph.
    imul    r12, [rbx + CTX_N_LAYERS], DEC_SLOTS_LAYER
    add     r12, GRAPH_SLOTS_FIXED
    mov     [bp_slot_base], r12
    imul    r13, [rbx + CTX_N_LAYERS], BP_SLOTS_LAYER
    add     r13, GRAPH_SLOTS_FIXED
    lea     rdi,[r12+r13]
    mov     [rel qmd_slot_end], rdi
    mov     dword [rel qmd_overflow], 0
%ifdef SASS_SM120
    mov     eax,1024                    ; slot only: chains and shadows are separate below
%else
    mov     eax,1536                    ; slot plus two packed chain copies
%endif
    imul    rdi,rax
    add     rdi,8192
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rbp + GMOD_SYS_CTRL], rax
    mov     [rbp + GMOD_STATE_VA], rax
    lea     rcx, [rax + 0x00100]
    mov     [rbp + GMOD_SEM_VA], rcx
    mov     qword [rcx], 0
    lea     rcx, [rax + 0x00180]
    mov     [rbp + GMOD_TAIL_FLAG_VA], rcx
    mov     qword [rcx], 0
    mov     qword [rbp + GMOD_SEQ_COUNTER], 0
    lea     rcx, [rax + 0x00200]
    mov     [rbp + GMOD_PB_PREFILL_VA], rcx
    lea     rcx, [rax + 0x00300]
    mov     [rbp + GMOD_PB_DECODE_VA], rcx
    lea     rcx, [rax + 0x00400]
    mov     [rbp + GMOD_PB_BP_VA], rcx
    lea     rcx, [rax + 0x00500]
    mov     [rbp + GMOD_PB_BPL_VA], rcx
    lea     rcx, [rax + 0x01000]
    mov     [rbp + GMOD_PROMPT_IDS_VA], rcx
    lea     rcx,[rax+8192]
    mov     [rbp+GMOD_QMDS_VA],rcx
    lea     rax,[r12+r13]
    shl     rax,10
    add     rcx,rax
    shl     r12,8
    shl     r13,8
%ifdef SASS_SM120
    ; Blackwell launches the v05 shadows, so the packed v03 chains are host-side
    ; staging that gpu_prefill_batch patches and converts on every chunk. In
    ; uncached sysmem that took 0.7 ms per Qwen3-0.6B chunk. The v03 chains now
    ; sit in cached memory, and the shadows the GPU reads are written through a
    ; write-combined mapping (submits fence first). Both keep the GPU VA = CPU
    ; VA mapping that gpu_qmd_to_v5's DEPENDENT_QMD0 offset relies on.
    lea     rdi,[r12+r13]
    add     rdi,rdi                     ; four v03 chains
    mov     rsi,(GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED)
    call    gpu_alloc
    test    rax,rax
    jz      .err_alloc
    mov     rcx,rax
%endif
    mov     [rbp+GMOD_CHAIN_PREF_VA],rcx
    add     rcx,r12
    mov     [rbp+GMOD_CHAIN_DEC_VA],rcx
    add     rcx,r12
    mov     [rbp+GMOD_CHAIN_BP_VA],rcx
    add     rcx,r13
    mov     [rbp+GMOD_CHAIN_BPL_VA],rcx
    add     rcx,r13
%ifdef SASS_SM120
    lea     rdi,[r12+r13]
    shl     rdi,2                       ; four shadows at a 512 B stride
    mov     rsi,(GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_SYS_WC)
    call    gpu_alloc
    test    rax,rax
    jz      .err_alloc
    mov     rcx,rax
%endif
    mov     [rbp+GMOD_CHAIN5_VA],rcx
%ifdef SASS_SM120
    ; Kernels load state (token, pos, batch size, start_pos) from every warp.
    ; In uncached sysmem each of those loads crosses PCIe: k_rmsnorm_quant_q8_batch
    ; spent 11 of its 13 us on the batch_B load at Qwen3-0.6B pp512. On SM120 the
    ; state block lives in VRAM behind a write-combined BAR1 mapping. The host
    ; writes it before each submit (sfence first) and reads the argmax at +8 once
    ; per call. Semaphores, tail flag and pushbuffers stay in SYS_CTRL.
    mov     edi, 4096
    mov     esi, GPU_ALLOC_CPU | GPU_ALLOC_WC
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rbp + GMOD_STATE_VA], rax
    mov     rdi, rax
    xor     eax, eax
    mov     ecx, 4096 / 8
    rep     stosq
    sfence
    ; Constant bank 0 sits in each QMD slot, also uncached sysmem: one c[0x0]
    ; read cost k_rmsnorm_quant_q8_batch 5.4 us per call. The chain QMDs take
    ; cbuf0 from a VRAM copy of the slots instead (bake_packed_chain), filled
    ; once the bake has written every cbuf.
    lea     rdi, [r12 + r13]
    shl     rdi, 2                      ; (r12 + r13) slots of 1024 B
    mov     esi, GPU_ALLOC_CPU | GPU_ALLOC_WC
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rel slot_mirror], rax
%endif

    ; ========================================================================
    ; Resolve embedding & LM-head quant classes and row strides
    ; ========================================================================
    cmp     qword [rel gg_arch], 0
    jne     .init_gg_eo
    xor     eax, eax
    mov     [rel emb_qc], eax
    mov     [rel out_qc], eax
    mov     eax, [rbx + CTX_DIM]
    mov     ecx, eax
    shr     ecx, 4
    add     eax, ecx
    mov     [rel emb_stride], eax
    mov     [rel out_stride], eax
    jmp     .eo_ready
.init_gg_eo:
    mov     edi, [rel gg_emb + gt.type]
    call    quant_class
    mov     [rel emb_qc], eax
    mov     eax, [rel gg_emb + gt.dst_stride]
    mov     [rel emb_stride], eax
    cmp     dword [rel gg_tied_embeddings], 0
    jne     .eo_tied
    mov     edi, [rel gg_out + gt.type]
    call    quant_class
    mov     [rel out_qc], eax
    mov     eax, [rel gg_out + gt.dst_stride]
    mov     [rel out_stride], eax
    jmp     .eo_ready
.eo_tied:
    mov     eax, [rel emb_qc]
    mov     [rel out_qc], eax
    mov     eax, [rel emb_stride]
    mov     [rel out_stride], eax
.eo_ready:

    ; ========================================================================
    ; Bake the per-layer decode graph and its optional logits suffix.
    ; ========================================================================
    mov     qword [rsp + 168], 0        ; slot = 0

    ; --- Slot 0: k_embed_dequant / k_embed_q4_k / k_embed_q6_k ---
    mov     rdi, 0
    lea     rsi, [rel k_embed_dequant]
    mov     r8d, 24
    mov     eax, [rel emb_qc]
    cmp     eax, QCLASS_Q4K
    jne     .dec_emb_chk_q6
    lea     rsi, [rel k_embed_q4_k]
    mov     r8d, 32
    jmp     .dec_emb_alloc
.dec_emb_chk_q6:
    cmp     eax, QCLASS_Q6K
    jne     .dec_emb_alloc
    lea     rsi, [rel k_embed_q6_k]
    mov     r8d, 40                     ; max R30 -> >=33 regs for SM89/SM120 top-2 reserve
.dec_emb_alloc:
    mov     rdx, [rbx + CTX_DIM]
    add     rdx, 255
    shr     rdx, 8                      ; grid_x = dim / 256
    mov     rcx, 256                    ; block_x
    mov     r9d, 0x400                  ; shmem
    call    alloc_qmd_slot              ; rdx = cbuf0
    mov     rax, [rbp + GMOD_VRAM_EMB]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_X]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    mov     eax, [rel emb_stride]
    mov     [rdx + 0x17c], eax
    inc     qword [rsp + 168]

    ; --- Layer Loop: bake native Q8_0 / Q4_K / Q6_K decode slots per layer ---
    mov     qword [rsp + 160], 0
.bake_layer_lp:
    mov     r12, [rsp + 160]
    cmp     r12, [rbx + CTX_N_LAYERS]
    jae     .bake_layers_done

    mov     rdi, r12
    call    load_layer_info

    ; Layer K/V cache base VAs
    mov     rax, r12
    imul    rax, [rbp + GMOD_LAYER_KV_BYTES]
    mov     rcx, [rbp + GMOD_VRAM_KCACHE]
    add     rcx, rax
    mov     [rsp + 240], rcx            ; k_cache_l_va
    mov     rcx, [rbp + GMOD_VRAM_VCACHE]
    add     rcx, rax
    mov     [rsp + 248], rcx            ; v_cache_l_va

%macro BAKE_LAYER_NORM 1
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_rmsnorm]
    mov     rdx, 1
    mov     rcx, 256
    mov     r8d, 40
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_XB]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_X]
    mov     [rdx + 0x168], rax
    mov     rax, %1
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x17c], eax
    mov     eax, [rbp + GMOD_INV_DIM]
    mov     [rdx + 0x180], eax
    inc     qword [rsp + 168]
%endmacro

%macro BAKE_LAYER_NORM_Q8_1 1
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_rmsnorm_q8_1]
    mov     edx, [rbx + CTX_DIM]
    add     edx, 1023
    shr     edx, 10
    mov     rcx, 1024
%ifdef SASS_SM120
%ifdef RMS_PACK_1024
    cmp     dword [rbx + CTX_DIM], 1024
    jne     %%generic
    test    qword %1, 15
    jnz     %%generic
    lea     rsi, [rel k_rmsnorm_q8_1_pack]
    mov     ecx, 256
%%generic:
%endif
%endif
    mov     r8d, 40
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_XB]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_X]
    mov     [rdx + 0x168], rax
    mov     rax, %1
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x17c], eax
    mov     eax, [rbp + GMOD_INV_DIM]
    mov     [rdx + 0x180], eax
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x188], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x190], rax
    inc     qword [rsp + 168]
%endmacro

%macro BAKE_QUANT_Q8_1 2
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_quant_q8_1_vec]
    mov     rdx, %2
    add     rdx, 255
    shr     rdx, 8
    mov     rcx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x168], rax
    mov     rax, %1
    mov     [rdx + 0x170], rax
    mov     rax, %2
    mov     [rdx + 0x178], eax
    inc     qword [rsp + 168]
%endmacro

    ; Fast path for dim=1024 pure Q8_0: fused in_norm + QKV in 1 QMD
    cmp     qword [rbx + CTX_DIM], 1024
    jne     .dec_qkv_general
    mov     eax, [rel li_qc_q]
    or      eax, [rel li_qc_k]
    or      eax, [rel li_qc_v]
    jnz     .dec_qkv_general

    mov     r14, [rbx + CTX_Q_DIM]
    add     r14, [rbx + CTX_KV_DIM]
    add     r14, [rbx + CTX_KV_DIM]
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_rmsnorm_matvec_q8_0]
    lea     rdx, [r14 + 3]
    shr     rdx, 2
    mov     rcx, 128
    mov     r8d, 40
    mov     r9d, 0x1200
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_Q]
    mov     [rdx + 0x160], rax
    mov     rax, [rel li_w_q]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_X]
    mov     [rdx + 0x170], rax
    mov     [rdx + 0x178], r14d
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x17c], eax
    mov     eax, [rel li_str_q]
    mov     [rdx + 0x180], eax
    mov     rax, [rel li_in_norm]
    mov     [rdx + 0x190], rax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x198], eax
    mov     eax, [rbp + GMOD_INV_DIM]
    mov     [rdx + 0x19c], eax
    inc     qword [rsp + 168]
    jmp     .dec_qkv_done

.dec_qkv_general:
    mov     eax, [rel li_qc_q]
    or      eax, [rel li_qc_k]
    or      eax, [rel li_qc_v]
    jnz     .dec_in_norm_q8_1
    BAKE_LAYER_NORM [rel li_in_norm]
    jmp     .dec_qkv_disp
.dec_in_norm_q8_1:
    BAKE_LAYER_NORM_Q8_1 [rel li_in_norm]
.dec_qkv_disp:
    mov     eax, [rel li_qc_q]
    cmp     eax, [rel li_qc_k]
    jne     .dec_qkv_split3
    cmp     eax, [rel li_qc_v]
    jne     .dec_qkv_split2

    ; All Q, K, V share quant class -> fused QKV matvec
    mov     r8, [rbx + CTX_Q_DIM]
    add     r8, [rbx + CTX_KV_DIM]
    add     r8, [rbx + CTX_KV_DIM]
    mov     eax, [rel li_str_q]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     eax, [rel li_qc_q]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_Q]
    mov     rdx, [rel li_w_q]
    mov     rcx, [rbp + GMOD_VA_XB]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_decode_matvec
    inc     qword [rsp + 168]
    jmp     .dec_qkv_done

.dec_qkv_split2:
    ; Q and K share quant class (e.g. Q4_K), V differs (e.g. Q6_K) -> fused Q+K, then V
    mov     r8, [rbx + CTX_Q_DIM]
    add     r8, [rbx + CTX_KV_DIM]
    mov     eax, [rel li_str_q]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     eax, [rel li_qc_q]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_Q]
    mov     rdx, [rel li_w_q]
    mov     rcx, [rbp + GMOD_VA_XB]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_decode_matvec
    inc     qword [rsp + 168]

    mov     eax, [rel li_str_v]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     eax, [rel li_qc_v]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_V]
    mov     rdx, [rel li_w_v]
    mov     rcx, [rbp + GMOD_VA_XB]
    mov     r8d, [rbx + CTX_KV_DIM]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_decode_matvec
    inc     qword [rsp + 168]
    jmp     .dec_qkv_done

.dec_qkv_split3:
    mov     eax, [rel li_str_q]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     eax, [rel li_qc_q]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_Q]
    mov     rdx, [rel li_w_q]
    mov     rcx, [rbp + GMOD_VA_XB]
    mov     r8d, [rbx + CTX_Q_DIM]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_decode_matvec
    inc     qword [rsp + 168]

    mov     eax, [rel li_str_k]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     eax, [rel li_qc_k]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_K]
    mov     rdx, [rel li_w_k]
    mov     rcx, [rbp + GMOD_VA_XB]
    mov     r8d, [rbx + CTX_KV_DIM]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_decode_matvec
    inc     qword [rsp + 168]

    mov     eax, [rel li_str_v]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     eax, [rel li_qc_v]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_V]
    mov     rdx, [rel li_w_v]
    mov     rcx, [rbp + GMOD_VA_XB]
    mov     r8d, [rbx + CTX_KV_DIM]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_decode_matvec
    inc     qword [rsp + 168]

.dec_qkv_done:
    ; MEGA-FUSED k_fused_qk_rope_gqa (QK-Norm + RoPE + KV Store + 16-Warp GQA)
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_fused_qk_rope_gqa]
    lea     rax, [rel k_fused_qk_rope_gqa_f16]
    cmp     dword [kv_fp16], 0
    cmovne  rsi, rax
    cmp     dword [gg_has_bias], 0
    je      .k_fused_qk_rope_gqa_selected
    lea     rsi, [rel k_fused_qk_rope_gqa_bias]
    lea     rax, [rel k_fused_qk_rope_gqa_bias_f16]
    cmp     dword [kv_fp16], 0
    cmovne  rsi, rax
.k_fused_qk_rope_gqa_selected:
%ifdef SASS_SM120
    ; FP16 cache: up to 8 KV splits per head, heads * splits <= ATT_SPLIT_CTAS.
    ; The grid starts at one CTA per head; gpu_forward resizes it.
    mov     ecx, 1
    cmp     dword [kv_fp16], 0
    je      .att_splits_set
    mov     ecx, 8
.att_splits_lp:
    mov     eax, [rbx + CTX_N_HEADS]
    imul    eax, ecx
    cmp     eax, ATT_SPLIT_CTAS
    jbe     .att_splits_set
    shr     ecx, 1
    cmp     ecx, 1
    ja      .att_splits_lp
.att_splits_set:
    cmp     dword [rel att_n_qmds], ATT_MAX_QMDS
    jb      .att_splits_keep
    mov     ecx, 1
.att_splits_keep:
    mov     [rel att_splits], ecx
%endif
    mov     rdx, [rbx + CTX_N_HEADS]
    mov     rcx, 512
%ifdef SASS_SM120
    mov     r8d, 96                     ; four-timestep FP16-cache loop uses R40..R91
%else
    mov     r8d, 48
%endif
    mov     r9d, 0x2800
    call    alloc_qmd_slot
%ifdef SASS_SM120
    cmp     dword [rel att_splits], 1
    jbe     .att_qmd_kept
    mov     ecx, [rel att_n_qmds]
    lea     r10, [rel att_qmds]
    mov     [r10 + rcx*8], rax
    inc     dword [rel att_n_qmds]
.att_qmd_kept:
%endif
    mov     rax, [rbp + GMOD_VA_ATT_OUT]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_Q]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_K]
    mov     [rdx + 0x170], rax
    mov     rax, [rbp + GMOD_VA_V]
    mov     [rdx + 0x178], rax
    mov     rax, [rel li_q_norm]
    mov     [rdx + 0x180], rax
    mov     rax, [rel li_k_norm]
    mov     [rdx + 0x188], rax
    mov     rax, [rsp + 240]            ; k_cache_l
    mov     [rdx + 0x190], rax
    mov     rax, [rsp + 248]            ; v_cache_l
    mov     [rdx + 0x198], rax
    mov     rax, [rbp + GMOD_VRAM_ROPE_COS]
    mov     [rdx + 0x1a0], rax
    mov     rax, [rbp + GMOD_VRAM_ROPE_SIN]
    mov     [rdx + 0x1a8], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x1b0], rax
    mov     eax, [rbp + GMOD_KV_HEAD_STRIDE]
    mov     [rdx + 0x1b8], eax
    mov     eax, [rbp + GMOD_GQA_RECIP]
    mov     [rdx + 0x1bc], eax
    mov     eax, [rbp + GMOD_ATT_SCALE]
    mov     [rdx + 0x1c0], eax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x1c4], eax
    mov     eax, [rbp + GMOD_INV_HDIM]
    mov     [rdx + 0x1c8], eax
    mov     eax, [gqa_group]
    mov     [rdx + 0x1cc], eax
    mov     eax, [gg_has_norm]
    mov     [rdx + 0x1d0], eax
%macro BIAS_POINTERS 1
    cmp     dword [gg_has_bias], 0
    je      %%done
    imul    rax, [rsp + 160], GG_LAYER_SLOTS * gt_size
    lea     rcx, [gg_layer_tensors + GG_QBIAS * gt_size]
    add     rcx, rax
    %assign bias_i 0
    %rep 3
        mov rax, [rcx + bias_i * gt_size + gt.dst]
        add rax, [rbp + GMOD_VRAM_WEIGHTS]
        mov [rdx + %1 + 8 * bias_i], rax
        %assign bias_i bias_i + 1
    %endrep
%%done:
%endmacro
    BIAS_POINTERS 0x1d8
%ifdef SASS_SM120
    ; The FP16-cache attention kernel quantizes its output for a K-quant O-proj.
    xor     eax, eax
    cmp     dword [rel li_qc_o], 0
    je      .dec_att_q8_flag
    cmp     dword [kv_fp16], 0
    setne   al
.dec_att_q8_flag:
    mov     [rdx + 0x1d4], eax
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x1f0], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x1f8], rax
    ; Split KV (FP16-cache kernels read these, state[+12] and state[+28]).
    mov     eax, [rel att_splits]
    dec     eax
    mov     [rdx + 0x200], eax          ; most splits - 1 (slot stride - 1)
    mov     ecx, [rbx + CTX_N_HEADS]
    mov     [rdx + 0x20c], ecx          ; heads
    push    rdx
    xor     edx, edx
    mov     eax, 65535
    add     eax, ecx
    div     ecx
    pop     rdx
    mov     [rdx + 0x204], eax          ; ceil(65536 / heads)
    mov     rax, [rel att_split_buf]
    lea     rcx, [rax + 0x2000]
    mov     [rdx + 0x210], rcx          ; o per CTA
    lea     rcx, [rax + 0x1000]
    mov     [rdx + 0x218], rcx          ; (m, l) per CTA
    mov     [rdx + 0x220], rax          ; counter per head
%endif
    inc     qword [rsp + 168]

    ; O-proj: buf_x += W_o @ buf_att_out (M=dim, K=q_dim, add_res=1)
    cmp     dword [rel li_qc_o], 0
    je      .dec_o_matvec
%ifdef SASS_SM120
    cmp     dword [kv_fp16], 0
    jne     .dec_o_matvec
%endif
    BAKE_QUANT_Q8_1 [rbp + GMOD_VA_ATT_OUT], [rbx + CTX_Q_DIM]
.dec_o_matvec:
    mov     eax, [rel li_str_o]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 1
    mov     eax, [rel li_qc_o]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_X]
    mov     rdx, [rel li_w_o]
    mov     rcx, [rbp + GMOD_VA_ATT_OUT]
    mov     r8d, [rbx + CTX_DIM]
    mov     r9d, [rbx + CTX_Q_DIM]
    call    bake_decode_matvec
    inc     qword [rsp + 168]

    ; Post-norm + Gate/Up/SwiGLU
%ifdef SASS_SM120
    mov     dword [rel li_ffn_q8], 0
%endif
    cmp     qword [rbx + CTX_DIM], 1024
    jne     .dec_ffn_general
    mov     eax, [rel li_qc_gate]
    or      eax, [rel li_qc_up]
    jnz     .dec_ffn_general

    ; Triple-fused post_norm + Gate+Up + SwiGLU for dim=1024 Q8_0
    mov     r14, [rbx + CTX_HIDDEN_DIM]
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_rmsnorm_matvec_swiglu_q8_0]
    lea     rdx, [r14 + 3]
    shr     rdx, 2
    mov     rcx, 128
    mov     r8d, 48
    mov     r9d, 0x1200
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_GATE]
    mov     [rdx + 0x160], rax
    mov     rax, [rel li_w_gate]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_X]
    mov     [rdx + 0x170], rax
    mov     [rdx + 0x178], r14d
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x17c], eax
    mov     eax, [rel li_str_gate]
    mov     [rdx + 0x180], eax
    mov     rax, [rel li_w_up]
    mov     [rdx + 0x188], rax
    mov     rax, [rel li_post_norm]
    mov     [rdx + 0x190], rax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x198], eax
    mov     eax, [rbp + GMOD_INV_DIM]
    mov     [rdx + 0x19c], eax
    inc     qword [rsp + 168]
    jmp     .dec_ffn_done

.dec_ffn_general:
    mov     eax, [rel li_qc_gate]
    or      eax, [rel li_qc_up]
    jnz     .dec_post_norm_q8_1
    BAKE_LAYER_NORM [rel li_post_norm]
    jmp     .dec_ffn_disp
.dec_post_norm_q8_1:
    BAKE_LAYER_NORM_Q8_1 [rel li_post_norm]
.dec_ffn_disp:
    mov     eax, [rel li_qc_gate]
    cmp     eax, [rel li_qc_up]
    jne     .dec_ffn_split
    test    eax, eax
    jz      .dec_ffn_q8
    cmp     eax, QCLASS_Q4K
    jne     .dec_ffn_split
%ifdef Q4K_VEC
    jmp     .dec_ffn_split
%endif

    ; Fused Q4_K Gate, Up and SwiGLU. One warp handles each output row.
    mov     r14, [rbx + CTX_HIDDEN_DIM]
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_matvec_swiglu_q4_k_q8_1]
    lea     rdx, [r14 + 7]
    shr     rdx, 3
    mov     rcx, 256
    mov     r8d, 80
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_GATE]
    mov     [rdx + 0x160], rax
    mov     rax, [rel li_w_gate]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x170], rax
    mov     [rdx + 0x178], r14d
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x17c], eax
    mov     eax, [rel li_str_gate]
    mov     [rdx + 0x180], eax
    mov     dword [rdx + 0x184], 0
    mov     rax, [rel li_w_up]
    mov     [rdx + 0x188], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x190], rax
%ifdef SASS_SM120
    ; With a K-quant down projection the kernel also writes its Q8_1 input
    ; past the D-wide post-norm Q8_1 it reads (PX_Q8 + D, PX_SC + D/4): CTAs
    ; still reading the input run beside the ones writing the output. With
    ; m = max(H, D, q_dim), PX_Q8 holds 512 * m >= D + H bytes and PX_SC
    ; 64 * m >= (D + H) / 4.
    xor     eax, eax
    cmp     dword [rel li_qc_down], 0
    je      .dec_ffn_q8_flag
    test    r14d, 31
    setz    al
.dec_ffn_q8_flag:
    mov     [rdx + 0x198], eax
    mov     [rel li_ffn_q8], eax
    mov     rcx, [rbx + CTX_DIM]
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    add     rax, rcx
    mov     [rdx + 0x1a0], rax
    shr     rcx, 2
    add     rcx, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x1a8], rcx
    mov     rax, [rel ffn_q8_ctr]
    mov     [rdx + 0x1b0], rax
%endif
    inc     qword [rsp + 168]
    jmp     .dec_ffn_done

.dec_ffn_q8:
    mov     r14, [rbx + CTX_HIDDEN_DIM]
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_matvec_swiglu_q8_0]
    lea     rax, [rel k_swiglu_128]
    test    qword [rbx + CTX_DIM], 128
    cmovnz  rsi, rax
    lea     rdx, [r14 + 3]
    shr     rdx, 2
    mov     rcx, 128
    mov     r8d, 48
    mov     r9d, 0x1200
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_GATE]
    mov     [rdx + 0x160], rax
    mov     rax, [rel li_w_gate]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_XB]
    mov     [rdx + 0x170], rax
    mov     [rdx + 0x178], r14d
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x17c], eax
    mov     eax, [rel li_str_gate]
    mov     [rdx + 0x180], eax
    mov     rax, [rel li_w_up]
    mov     [rdx + 0x188], rax
    inc     qword [rsp + 168]
    jmp     .dec_ffn_done

.dec_ffn_split:
    ; General fallback: separate Gate, Up, and standalone k_swiglu_vec
    mov     eax, [rel li_str_gate]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     eax, [rel li_qc_gate]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_GATE]
    mov     rdx, [rel li_w_gate]
    mov     rcx, [rbp + GMOD_VA_XB]
    mov     r8d, [rbx + CTX_HIDDEN_DIM]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_decode_matvec
    inc     qword [rsp + 168]

    mov     eax, [rel li_str_up]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     eax, [rel li_qc_up]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_UP]
    mov     rdx, [rel li_w_up]
    mov     rcx, [rbp + GMOD_VA_XB]
    mov     r8d, [rbx + CTX_HIDDEN_DIM]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_decode_matvec
    inc     qword [rsp + 168]

    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_swiglu_vec]
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    add     rdx, 255
    shr     rdx, 8
    mov     rcx, 256
    mov     r8d, 24
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_GATE]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_UP]
    mov     [rdx + 0x168], rax
    mov     eax, [rbx + CTX_HIDDEN_DIM]
    mov     [rdx + 0x170], eax
    inc     qword [rsp + 168]

.dec_ffn_done:
    ; Down-proj: buf_x += W_down @ buf_gate (M=dim, K=hidden_dim, add_res=1)
    cmp     dword [rel li_qc_down], 0
    je      .dec_down_matvec
%ifdef SASS_SM120
    cmp     dword [rel li_ffn_q8], 0
    jne     .dec_down_matvec
%endif
    BAKE_QUANT_Q8_1 [rbp + GMOD_VA_GATE], [rbx + CTX_HIDDEN_DIM]
.dec_down_matvec:
    mov     eax, [rel li_str_down]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 1
    mov     eax, [rel li_qc_down]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_X]
    mov     rdx, [rel li_w_down]
    mov     rcx, [rbp + GMOD_VA_GATE]
    mov     r8d, [rbx + CTX_DIM]
    mov     r9d, [rbx + CTX_HIDDEN_DIM]
    call    bake_decode_matvec
%ifdef SASS_SM120
    cmp     dword [rel li_ffn_q8], 0
    je      .dec_down_baked
    mov     rcx, [rbx + CTX_DIM]        ; rdx = the down matvec's cbuf0
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    add     rax, rcx
    mov     [rdx + 0x170], rax
    shr     rcx, 2
    add     rcx, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x188], rcx
.dec_down_baked:
%endif
    inc     qword [rsp + 168]

    inc     qword [rsp + 160]
    jmp     .bake_layer_lp

.bake_layers_done:
    ; Save count of prefill QMDs (embed + all layers, before final_norm/lm_head/argmax)
    mov     eax, [rsp + 168]
    mov     [rbp + GMOD_NUM_QMDS_PREF], eax

    ; --- Final RMSNorm (fused Q8_1 when LM head is Q4_K / Q6_K) ---
    cmp     dword [rel out_qc], 0
    jne     .dec_fnorm_q8_1
    BAKE_LAYER_NORM [rbp + GMOD_VRAM_FNORM]
    jmp     .dec_lm_head
.dec_fnorm_q8_1:
    BAKE_LAYER_NORM_Q8_1 [rbp + GMOD_VRAM_FNORM]
.dec_lm_head:

    ; --- LM Head (native Q8_0 / Q4_K / Q6_K, tied or untied) ---
    mov     eax, [rel out_stride]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     eax, [rel out_qc]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_LOGITS]
    mov     rdx, [rel output_va]
    mov     rcx, [rbp + GMOD_VA_XB]
    mov     r8d, [rbx + CTX_VOCAB_SIZE]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_decode_matvec
    inc     qword [rsp + 168]

    ; --- GPU Argmax Stage 1: k_argmax_p1 (64 blocks x 256 threads, LDG.E.128) ---
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_argmax_p1]
    mov     rdx, 64
    mov     rcx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_LOGITS]
    mov     [rdx + 0x160], rax
    mov     rax,[argmax_scratch]
    mov     [rdx + 0x168], rax
    mov     eax, [rbx + CTX_VOCAB_SIZE]
    mov     [rdx + 0x170], eax
    inc     qword [rsp + 168]

    ; --- GPU Argmax Stage 2: k_argmax_p2 (1 warp, zero BAR.SYNC -> state[+8]) ---
    mov     rdi, [rsp + 168]
    call    bake_selection_tail
    inc     qword [rsp + 168]

    mov     eax, [rsp + 168]
    mov     [rbp + GMOD_NUM_QMDS_DEC], eax
    ; The decode graphs must end at the batched slots (which the bake below
    ; rewrites, so an overflow into them has not been used yet).
    mov     rax, [rsp + 168]
    cmp     rax, [bp_slot_base]
    ja      .err_slots

    ; ========================================================================
    ; 10b. BAKE BATCHED TENSOR CORE (IMMA/HMMA) PREFILL QMD GRAPH
    ; ========================================================================
    mov     rax, [bp_slot_base]
    mov     [rsp + 168], rax
    mov     dword [rel bp_patch_count], 0

    ; --- BP+0: k_embed_batch / k_embed_batch_q4_k / k_embed_batch_q6_k ---
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_embed_batch]
    mov     r8d, 24
    mov     eax, [rel emb_qc]
    cmp     eax, QCLASS_Q4K
    jne     .bp_emb_chk_q6
    lea     rsi, [rel k_embed_batch_q4_k]
    mov     r8d, 32
    jmp     .bp_emb_alloc
.bp_emb_chk_q6:
    cmp     eax, QCLASS_Q6K
    jne     .bp_emb_alloc
    lea     rsi, [rel k_embed_batch_q6_k]
    mov     r8d, 40                     ; max R30 -> >=33 regs for SM89/SM120 top-2 reserve
.bp_emb_alloc:
    mov     rdx, [rbx + CTX_DIM]
    add     rdx, 255
    shr     rdx, 8
    mov     rcx, 256
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VRAM_EMB]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_PX]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_PROMPT_IDS_VA]
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    mov     eax, [rel emb_stride]
    mov     [rdx + 0x17c], eax
    mov     rdi, [rsp + 168]
    sub     rdi, [rel bp_slot_base]
    mov     esi, BP_PATCH_GY_B
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    record_bp_patch
    inc     qword [rsp + 168]

    ; --- Batched Prefill Layer Loop (native Q8_0 / Q4_K / Q6_K mixed-quant) ---
    mov     qword [rsp + 160], 0
.bake_bp_layer_lp:
    mov     r12, [rsp + 160]
    cmp     r12, [rbx + CTX_N_LAYERS]
    jae     .bake_bp_layers_done

    mov     rdi, r12
    call    load_layer_info
    call    pf_retarget

    mov     rax, r12
    imul    rax, [rbp + GMOD_LAYER_KV_BYTES]
    mov     rcx, [rbp + GMOD_VRAM_KCACHE]
    add     rcx, rax
    mov     [rsp + 240], rcx            ; k_cache_l
    mov     rcx, [rbp + GMOD_VRAM_VCACHE]
    add     rcx, rax
    mov     [rsp + 248], rcx            ; v_cache_l

    mov     r14, [rbx + CTX_Q_DIM]
    add     r14, [rbx + CTX_KV_DIM]
    add     r14, [rbx + CTX_KV_DIM]     ; r14 = qkv_dim

    ; Input RMSNorm for Q/K/V: emit Q8 norm if any of Q,K,V is Q8; packed FP16 norm if any is Q4_K/Q6_K
    cmp     dword [rel li_qc_q], 0
    je      .bp_need_in_q8
    cmp     dword [rel li_qc_k], 0
    je      .bp_need_in_q8
    cmp     dword [rel li_qc_v], 0
    jne     .bp_chk_in_f16
.bp_need_in_q8:
    mov     rdi, [rsp + 168]
    mov     rsi, [rel li_in_norm]
    call    bake_bp_rmsnorm_q8
    inc     qword [rsp + 168]
.bp_chk_in_f16:
    mov     eax, [rel li_qc_q]
    or      eax, [rel li_qc_k]
    or      eax, [rel li_qc_v]
    jz      .bp_qkv_gemm
    mov     rdi, [rsp + 168]
    mov     rsi, [rel li_in_norm]
    call    bake_bp_rmsnorm_f16
    inc     qword [rsp + 168]

.bp_qkv_gemm:
    mov     eax, [rel li_qc_q]
    cmp     eax, [rel li_qc_k]
    jne     .bp_qkv_split3
    mov     ecx, [rel li_kc_q]
    cmp     ecx, [rel li_kc_k]
    jne     .bp_qkv_split3
    cmp     eax, [rel li_qc_v]
    jne     .bp_qkv_split2
    cmp     ecx, [rel li_kc_v]
    jne     .bp_qkv_split2

    ; Uniform Q, K, V -> single fused QKV GEMM
    mov     eax, [rel li_str_q]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     [rel arg_ldy], r14d
    mov     eax, [rel li_qc_q]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_PQKV]
    mov     rdx, [rel li_w_q]
    mov     rcx, [rbp + GMOD_VA_PATT]
    mov     r8d, r14d
    mov     r9d, [rbx + CTX_DIM]
    call    bake_bp_gemm
    add     [rsp + 168], rax
    jmp     .bp_qkv_done

.bp_qkv_split2:
    ; Q and K share quant class, V differs -> fused Q+K (ldY=qkv_dim) + separate V (ldY=qkv_dim)
    mov     r8, [rbx + CTX_Q_DIM]
    add     r8, [rbx + CTX_KV_DIM]
    mov     eax, [rel li_str_q]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     [rel arg_ldy], r14d
    mov     eax, [rel li_qc_q]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_PQKV]
    mov     rdx, [rel li_w_q]
    mov     rcx, [rbp + GMOD_VA_PATT]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_bp_gemm
    add     [rsp + 168], rax

    mov     rsi, [rbx + CTX_Q_DIM]
    add     rsi, [rbx + CTX_KV_DIM]
    shl     rsi, 2
    add     rsi, [rbp + GMOD_VA_PQKV]   ; PQKV + (q_dim + kv_dim) * 4
    mov     eax, [rel li_str_v]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     [rel arg_ldy], r14d
    mov     eax, [rel li_qc_v]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rdx, [rel li_w_v]
    mov     rcx, [rbp + GMOD_VA_PATT]
    mov     r8d, [rbx + CTX_KV_DIM]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_bp_gemm
    add     [rsp + 168], rax
    jmp     .bp_qkv_done

.bp_qkv_split3:
    mov     eax, [rel li_str_q]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     [rel arg_ldy], r14d
    mov     eax, [rel li_qc_q]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_PQKV]
    mov     rdx, [rel li_w_q]
    mov     rcx, [rbp + GMOD_VA_PATT]
    mov     r8d, [rbx + CTX_Q_DIM]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_bp_gemm
    add     [rsp + 168], rax

    mov     rsi, [rbx + CTX_Q_DIM]
    shl     rsi, 2
    add     rsi, [rbp + GMOD_VA_PQKV]
    mov     eax, [rel li_str_k]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     [rel arg_ldy], r14d
    mov     eax, [rel li_qc_k]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rdx, [rel li_w_k]
    mov     rcx, [rbp + GMOD_VA_PATT]
    mov     r8d, [rbx + CTX_KV_DIM]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_bp_gemm
    add     [rsp + 168], rax

    mov     rsi, [rbx + CTX_Q_DIM]
    add     rsi, [rbx + CTX_KV_DIM]
    shl     rsi, 2
    add     rsi, [rbp + GMOD_VA_PQKV]
    mov     eax, [rel li_str_v]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     [rel arg_ldy], r14d
    mov     eax, [rel li_qc_v]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rdx, [rel li_w_v]
    mov     rcx, [rbp + GMOD_VA_PATT]
    mov     r8d, [rbx + CTX_KV_DIM]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_bp_gemm
    add     [rsp + 168], rax

.bp_qkv_done:
    ; k_qk_norm_rope_kv_batch (grid_x = nH + nKVH, grid_y = B [patched])
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_qk_norm_rope_kv_batch]
    lea     rax, [rel k_qk_norm_rope_kv_batch_f16]
    cmp     dword [kv_fp16], 0
    cmovne  rsi, rax
    cmp     dword [gg_has_bias], 0
    je      .k_qk_norm_rope_kv_batch_selected
    lea     rsi, [rel k_qk_norm_rope_kv_batch_bias]
    lea     rax, [rel k_qk_norm_rope_kv_batch_bias_f16]
    cmp     dword [kv_fp16], 0
    cmovne  rsi, rax
.k_qk_norm_rope_kv_batch_selected:
    mov     rdx, [rbx + CTX_N_HEADS]
    add     rdx, [rbx + CTX_N_KV_HEADS]
    mov     rcx, 32
    mov     r8d, 40
    cmp     dword [gg_has_bias], 0
    je      .k_qk_norm_rope_kv_batch_selected_regs
    add     r8d, 8                      ; bias variants use R39 -> >=42 regs for SM89/SM120
.k_qk_norm_rope_kv_batch_selected_regs:
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_PQKV]
    mov     [rdx + 0x160], rax
    mov     rax, [rel li_q_norm]
    mov     [rdx + 0x168], rax
    mov     rax, [rel li_k_norm]
    mov     [rdx + 0x170], rax
    mov     rax, [rsp + 240]            ; k_cache_l
    mov     [rdx + 0x178], rax
    mov     rax, [rsp + 248]            ; v_cache_l
    mov     [rdx + 0x180], rax
    mov     rax, [rbp + GMOD_VRAM_ROPE_COS]
    mov     [rdx + 0x188], rax
    mov     rax, [rbp + GMOD_VRAM_ROPE_SIN]
    mov     [rdx + 0x190], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x198], rax
    mov     [rdx + 0x1a0], r14d         ; qkv_dim
    mov     eax, [rbx + CTX_N_HEADS]
    mov     [rdx + 0x1a4], eax
    mov     eax, [rbx + CTX_N_KV_HEADS]
    mov     [rdx + 0x1a8], eax
    mov     eax, [rbp + GMOD_KV_HEAD_STRIDE]
    mov     [rdx + 0x1ac], eax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x1b0], eax
    mov     eax, [rbp + GMOD_INV_HDIM]
    mov     [rdx + 0x1b4], eax
    mov     eax, [gg_has_norm]
    mov     [rdx + 0x1b8], eax
    BIAS_POINTERS 0x1c0
    mov     rdi, [rsp + 168]
    sub     rdi, [rel bp_slot_base]
    mov     esi, BP_PATCH_GY_B
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    record_bp_patch
    inc     qword [rsp + 168]

    ; Attention emits Q8 blocks or packed FP16 fragments for the O projection.
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_causal_gqa_batch]
    cmp     dword [rel li_qc_o], 0
    je      .bp_gqa_alloc
    lea     rsi, [rel k_causal_gqa_batch_outf16]
.bp_gqa_alloc:
    mov     eax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     dword [rel gqa_pair]
    mov     edx, eax
    mov     rcx, 256
    mov     r8d, 64
    mov     r9d, 0x4000
    call    alloc_qmd_slot
    cmp     dword [rel li_qc_o], 0
    jne     .bp_gqa_outf16
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x168], rax
    mov     esi, BP_PATCH_GQA_Q8
    jmp     .bp_gqa_common
.bp_gqa_outf16:
    mov     rax, [rel packed_f16_va]
    mov     [rdx + 0x160], rax
    mov     qword [rdx + 0x168], 0
    mov     esi, BP_PATCH_GQA_F16
.bp_gqa_common:
    mov     rax, [rbp + GMOD_VA_PQKV]
    mov     [rdx + 0x170], rax
    mov     rax, [rsp + 240]            ; k_cache_l
    mov     [rdx + 0x178], rax
    mov     rax, [rsp + 248]            ; v_cache_l
    mov     [rdx + 0x180], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x188], rax
    mov     [rdx + 0x190], r14d         ; qkv_dim
    mov     eax, [rbx + CTX_Q_DIM]
    mov     [rdx + 0x194], eax          ; q_dim
    mov     eax, [rbp + GMOD_KV_HEAD_STRIDE]
    mov     [rdx + 0x198], eax
    mov     eax, [rbp + GMOD_GQA_RECIP]
    mov     [rdx + 0x19c], eax
    mov     eax, [rbp + GMOD_ATT_SCALE]
    mov     [rdx + 0x1a0], eax
    mov     eax, [gqa_pair]
    mov     [rdx + 0x1a4], eax
    mov     rdi, [rsp + 168]
    sub     rdi, [rel bp_slot_base]
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    record_bp_patch
    inc     qword [rsp + 168]

    ; O-proj GEMM: PX += W_o @ (PX_Q8 | PATT)
    mov     eax, [rel li_str_o]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 1
    mov     dword [rel arg_ldy], 0
    mov     eax, [rel li_qc_o]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_PX]
    mov     rdx, [rel li_w_o]
    mov     rcx, [rbp + GMOD_VA_PATT]
    mov     r8d, [rbx + CTX_DIM]
    mov     r9d, [rbx + CTX_Q_DIM]
    call    bake_bp_gemm
    add     [rsp + 168], rax

    ; FFN: fast uniform Q8_0 path vs K-quant / mixed-quant path
    mov     eax, [rel li_qc_gate]
    or      eax, [rel li_qc_up]
    or      eax, [rel li_qc_down]
    jnz     .bp_ffn_kquant
    ; Pack GEMMs: Gate and Up fuse only with one stored class and contiguous rows.
    mov     eax, [rel li_kc_gate]
    cmp     eax, [rel li_kc_up]
    jne     .bp_ffn_kquant
    test    eax, eax
    jz      .bp_ffn_pure
    mov     ecx, [rel li_str_gate]
    cmp     ecx, [rel li_str_up]
    jne     .bp_ffn_kquant
    imul    rcx, [rbx + CTX_HIDDEN_DIM]
    add     rcx, [rel li_w_gate]
    cmp     rcx, [rel li_w_up]
    jne     .bp_ffn_kquant
.bp_ffn_pure:

    ; Pure Q8_0 FFN (fused Gate+Up -> PGU[B, 2*H] -> k_swiglu_quant_q8_batch -> Down)
    mov     rdi, [rsp + 168]
    mov     rsi, [rel li_post_norm]
    call    bake_bp_rmsnorm_q8
    inc     qword [rsp + 168]

    mov     r8, [rbx + CTX_HIDDEN_DIM]
    shl     r8, 1                       ; 2 * H
    mov     eax, [rel li_str_gate]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     dword [rel arg_ldy], 0
    mov     dword [rel arg_qc], QCLASS_Q8
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_PGU]
    mov     rdx, [rel li_w_gate]
    mov     rcx, [rbp + GMOD_VA_PATT]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_bp_gemm
    add     [rsp + 168], rax

    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_swiglu_quant_q8_batch]
    mov     rdx, 64
    mov     rcx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_PGU]
    mov     [rdx + 0x170], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x178], rax
    mov     eax, [rbx + CTX_HIDDEN_DIM]
    mov     [rdx + 0x180], eax
    mov     rdi, [rsp + 168]
    sub     rdi, [rel bp_slot_base]
    mov     esi, BP_PATCH_GX_BPAD
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    record_bp_patch
    inc     qword [rsp + 168]

    mov     eax, [rel li_str_down]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 1
    mov     dword [rel arg_ldy], 0
    mov     dword [rel arg_qc], QCLASS_Q8
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_PX]
    mov     rdx, [rel li_w_down]
    mov     rcx, [rbp + GMOD_VA_PGU]
    mov     r8d, [rbx + CTX_DIM]
    mov     r9d, [rbx + CTX_HIDDEN_DIM]
    call    bake_bp_gemm
    add     [rsp + 168], rax
    jmp     .bp_ffn_done

.bp_ffn_kquant:
    ; K-quant / mixed FFN: post_norm -> Gate(PGU_0), Up(PGU_1) -> in-place SwiGLU(PGU_0) -> Down
    cmp     dword [rel li_qc_gate], 0
    je      .bp_need_post_q8
    cmp     dword [rel li_qc_up], 0
    jne     .bp_chk_post_f16
.bp_need_post_q8:
    mov     rdi, [rsp + 168]
    mov     rsi, [rel li_post_norm]
    call    bake_bp_rmsnorm_q8
    inc     qword [rsp + 168]
.bp_chk_post_f16:
    mov     eax, [rel li_qc_gate]
    or      eax, [rel li_qc_up]
    jz      .bp_ffn_gu_gemm
    mov     rdi, [rsp + 168]
    mov     rsi, [rel li_post_norm]
    call    bake_bp_rmsnorm_f16
    inc     qword [rsp + 168]

.bp_ffn_gu_gemm:
    ; PGU_1 = PGU + MAX_PREFILL_CHUNK * H * 4 -> [rsp + 256]
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 2
    imul    rax, MAX_PREFILL_CHUNK
    add     rax, [rbp + GMOD_VA_PGU]
    mov     [rsp + 256], rax

    mov     eax, [rbx + CTX_HIDDEN_DIM]
    mov     [rsp + 264], eax            ; source leading dimension for SwiGLU
    cmp     dword [rel li_qc_down], 0
    je      .bp_separate_gu
    mov     eax, [rel li_qc_gate]
    test    eax, eax
    jz      .bp_separate_gu
    cmp     eax, [rel li_qc_up]
    jne     .bp_separate_gu
    mov     ecx, [rel li_str_gate]
    imul    rcx, [rbx + CTX_HIDDEN_DIM]
    add     rcx, [rel li_w_gate]
    cmp     rcx, [rel li_w_up]
    jne     .bp_separate_gu
    ; Equal-format contiguous rows form one matrix with twice the output width.
    mov     [rel arg_qc], eax
    mov     eax, [rel li_str_gate]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     dword [rel arg_ldy], 0
    mov     rsi, [rbp + GMOD_VA_PGU]
    mov     r8d, [rbx + CTX_HIDDEN_DIM]
    lea     rax, [rsi + r8*4]
    mov     [rsp + 256], rax
    add     r8d, r8d
    mov     [rsp + 264], r8d
    mov     rdi, [rsp + 168]
    mov     rdx, [rel li_w_gate]
    mov     rcx, [rbp + GMOD_VA_PATT]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_bp_gemm
    add     [rsp + 168], rax
    jmp     .bp_k_swiglu
.bp_separate_gu:
    ; Gate -> PGU_0 [B, H]
    mov     eax, [rel li_str_gate]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     dword [rel arg_ldy], 0
    mov     eax, [rel li_qc_gate]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_PGU]
    mov     rdx, [rel li_w_gate]
    mov     rcx, [rbp + GMOD_VA_PATT]
    mov     r8d, [rbx + CTX_HIDDEN_DIM]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_bp_gemm
    add     [rsp + 168], rax

    ; Up -> PGU_1 [B, H]
    mov     eax, [rel li_str_up]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     dword [rel arg_ldy], 0
    mov     eax, [rel li_qc_up]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rsp + 256]
    mov     rdx, [rel li_w_up]
    mov     rcx, [rbp + GMOD_VA_PATT]
    mov     r8d, [rbx + CTX_HIDDEN_DIM]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_bp_gemm
    add     [rsp + 168], rax

.bp_k_swiglu:
    ; In-place vectorized FP32 SwiGLU: PGU_0 = silu(PGU_0) * PGU_1
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_swiglu_batch_f32]
    lea     rax, [rel k_swiglu_batch_outf16]
    cmp     dword [rel li_qc_down], 0
    cmovne  rsi, rax
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    add     rdx, 1023
    shr     rdx, 10                     ; grid_x = (H + 1023) / 1024
    mov     rcx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_PGU]
    mov     [rdx + 0x168], rax
    cmp     dword [rel li_qc_down], 0
    cmovne  rax, [rel packed_f16_va]
    mov     [rdx + 0x160], rax
    mov     rax, [rsp + 256]
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_HIDDEN_DIM]
    mov     [rdx + 0x178], eax
    mov     eax, [rsp + 264]
    mov     [rdx + 0x17c], eax
    mov     rdi, [rsp + 168]
    sub     rdi, [rel bp_slot_base]
    mov     esi, BP_PATCH_GY_B
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    record_bp_patch
    inc     qword [rsp + 168]

    ; Hybrid fallback if Down is Q8_0 while Gate/Up were K-quant
    cmp     dword [rel li_qc_down], 0
    jne     .bp_down_gemm
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_quant_q8_batch]
    mov     rdx, 64
    mov     rcx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_PGU]
    mov     [rdx + 0x170], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x178], rax
    mov     eax, [rbx + CTX_HIDDEN_DIM]
    mov     [rdx + 0x180], eax
    mov     rdi, [rsp + 168]
    sub     rdi, [rel bp_slot_base]
    mov     esi, BP_PATCH_GX_BPAD
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    record_bp_patch
    inc     qword [rsp + 168]

.bp_down_gemm:
    mov     eax, [rel li_str_down]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 1
    mov     dword [rel arg_ldy], 0
    mov     eax, [rel li_qc_down]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_PX]
    mov     rdx, [rel li_w_down]
    mov     rcx, [rbp + GMOD_VA_PGU]
    mov     r8d, [rbx + CTX_DIM]
    mov     r9d, [rbx + CTX_HIDDEN_DIM]
    call    bake_bp_gemm
    add     [rsp + 168], rax

.bp_ffn_done:
    inc     qword [rsp + 160]
    jmp     .bake_bp_layer_lp

.bake_bp_layers_done:
    mov     eax, [rsp + 168]
    sub     eax, [bp_slot_base]
    mov     [rbp + GMOD_NUM_QMDS_BP], eax

    ; --- Tail for compute_logits=1: k_copy_last_x + final_rmsnorm + lm_head + argmax1/2 ---
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_copy_last_x]
    mov     rdx, [rbx + CTX_DIM]
    add     rdx, 255
    shr     rdx, 8
    mov     rcx, 256
    mov     r8d, 24
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_X]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_PX]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    inc     qword [rsp + 168]

    cmp     dword [rel out_qc], 0
    jne     .bp_fnorm_q8_1
    BAKE_LAYER_NORM [rbp + GMOD_VRAM_FNORM]
    jmp     .bp_lm_head
.bp_fnorm_q8_1:
    BAKE_LAYER_NORM_Q8_1 [rbp + GMOD_VRAM_FNORM]
.bp_lm_head:

    ; LM head (native Q8_0 / Q4_K / Q6_K, tied or untied)
    mov     eax, [rel out_stride]
    mov     [rel arg_stride], eax
    mov     dword [rel arg_add], 0
    mov     eax, [rel out_qc]
    mov     [rel arg_qc], eax
    mov     rdi, [rsp + 168]
    mov     rsi, [rbp + GMOD_VA_LOGITS]
    mov     rdx, [rel output_va]
    mov     rcx, [rbp + GMOD_VA_XB]
    mov     r8d, [rbx + CTX_VOCAB_SIZE]
    mov     r9d, [rbx + CTX_DIM]
    call    bake_decode_matvec
    inc     qword [rsp + 168]

    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_argmax_p1]
    mov     rdx, 64
    mov     rcx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_LOGITS]
    mov     [rdx + 0x160], rax
    mov     rax,[argmax_scratch]
    mov     [rdx + 0x168], rax
    mov     eax, [rbx + CTX_VOCAB_SIZE]
    mov     [rdx + 0x170], eax
    inc     qword [rsp + 168]

    mov     rdi, [rsp + 168]
    call    bake_selection_tail
    inc     qword [rsp + 168]

    mov     eax, [rsp + 168]
    sub     eax,[bp_slot_base]
    mov     [rbp + GMOD_NUM_QMDS_BPL], eax
    cmp     dword [rel qmd_overflow], 0
    jne     .err_slots

    ; 11. Bake packed DEPENDENT_QMD0 hardware chains + single-root-PCAS pushbuffers!
    mov     rdi, [rbp + GMOD_CHAIN_PREF_VA]
    mov     rsi, [rbp + GMOD_QMDS_VA]
    mov     edx, [rbp + GMOD_NUM_QMDS_PREF]
    mov     r8,  [rbp + GMOD_TAIL_FLAG_VA]
    call    bake_packed_chain

    mov     rdi, [rbp + GMOD_CHAIN_DEC_VA]
    mov     rsi, [rbp + GMOD_QMDS_VA]
    mov     edx, [rbp + GMOD_NUM_QMDS_DEC]
    mov     r8,  [rbp + GMOD_TAIL_FLAG_VA]
    call    bake_packed_chain

    mov     rsi, [rbp + GMOD_QMDS_VA]
    mov     rax,[bp_slot_base]
    shl     rax,10
    add     rsi,rax
    mov     rdi, [rbp + GMOD_CHAIN_BP_VA]
    mov     edx, [rbp + GMOD_NUM_QMDS_BP]
    mov     r8,  [rbp + GMOD_TAIL_FLAG_VA]
    call    bake_packed_chain

    mov     rsi, [rbp + GMOD_QMDS_VA]
    mov     rax,[bp_slot_base]
    shl     rax,10
    add     rsi,rax
    mov     rdi, [rbp + GMOD_CHAIN_BPL_VA]
    mov     edx, [rbp + GMOD_NUM_QMDS_BPL]
    mov     r8,  [rbp + GMOD_TAIL_FLAG_VA]
    call    bake_packed_chain

    mov     rdi, [rbp + GMOD_CHAIN_PREF_VA]
    mov     edx, [rbp + GMOD_NUM_QMDS_PREF]
    call    chain_to_v5
    mov     rdi, [rbp + GMOD_CHAIN_DEC_VA]
    mov     edx, [rbp + GMOD_NUM_QMDS_DEC]
    call    chain_to_v5

%ifdef SASS_SM120
    ; The GPU runs the packed copies of each QMD (and on Blackwell their v05
    ; shadows), not the slots. List the grid dword of each split attention QMD
    ; in both single-token chains for gpu_forward to rewrite.
%if QMD_SLOT_BYTES != 1024
%error "att_patch assumes 1024-byte QMD slots"
%endif
    xor     ecx, ecx
    xor     r10d, r10d
    lea     r11, [rel att_patch]
.att_patch_lp:
    cmp     ecx, [rel att_n_qmds]
    jae     .att_patch_done
    lea     rax, [rel att_qmds]
    mov     rax, [rax + rcx*8]
    sub     rax, [rbp + GMOD_QMDS_VA]
    shr     rax, 10                     ; slot index
    mov     r8, [rbp + GMOD_CHAIN_PREF_VA]
    mov     r9d, [rbp + GMOD_NUM_QMDS_PREF]
    call    .att_patch_chain
    mov     r8, [rbp + GMOD_CHAIN_DEC_VA]
    mov     r9d, [rbp + GMOD_NUM_QMDS_DEC]
    call    .att_patch_chain
    inc     ecx
    jmp     .att_patch_lp
    ; rax = slot index, r8 = chain VA, r9d = QMDs in it: append its v03 and v05
    ; grid addresses at r11 + r10 * 8.
.att_patch_chain:
    cmp     eax, r9d
    jae     .att_patch_ret
    mov     rsi, rax
    shl     rsi, 8                      ; * QMD_SIZE
    add     rsi, r8
    lea     rdx, [rsi + 12*4]
    mov     [r11 + r10*8], rdx
    inc     r10d
    cmp     byte [rel g_gpu + GPU_SASS_VERSION], QMD_SASS_SM120
    jne     .att_patch_ret
    call    chain_v5_va
    add     rsi, ATT_QMD5_GRID_OFF
    mov     [r11 + r10*8], rsi
    inc     r10d
.att_patch_ret:
    ret
.att_patch_done:
    mov     [rel att_n_patch], r10d
%endif

    mov     rdi, [rbp + GMOD_PB_PREFILL_VA]
    mov     rsi, [rbp + GMOD_CHAIN_PREF_VA]
    call    build_pushbuf
    mov     [rbp + GMOD_PB_PREF_DW], eax

    mov     rdi, [rbp + GMOD_PB_DECODE_VA]
    mov     rsi, [rbp + GMOD_CHAIN_DEC_VA]
    call    build_pushbuf
    mov     [rbp + GMOD_PB_DEC_DW], eax
%ifdef SASS_SM120
    ; Twins of both that also invalidate the SKED QMD cache, for the token
    ; after gpu_forward rewrites the attention grids (else the GPU may launch
    ; the cached QMD with the old grid).
    mov     rdi, [rbp + GMOD_PB_PREFILL_VA]
    add     rdi, 64
    mov     rsi, [rbp + GMOD_CHAIN_PREF_VA]
    call    build_pushbuf_sked
    mov     [rel att_pb_pref_dw], eax
    mov     rdi, [rbp + GMOD_PB_DECODE_VA]
    add     rdi, 64
    mov     rsi, [rbp + GMOD_CHAIN_DEC_VA]
    call    build_pushbuf_sked
    mov     [rel att_pb_dec_dw], eax
%endif

    mov     rdi, [rbp + GMOD_PB_BP_VA]
    mov     rsi, [rbp + GMOD_CHAIN_BP_VA]
    call    build_pushbuf_sked
    mov     [rbp + GMOD_PB_BP_DW], eax

    mov     rdi, [rbp + GMOD_PB_BPL_VA]
    mov     rsi, [rbp + GMOD_CHAIN_BPL_VA]
    call    build_pushbuf_sked
    mov     [rbp + GMOD_PB_BPL_DW], eax

%ifdef SASS_SM120
    ; Every cbuf is final: copy the slots into the VRAM mirror the chains use.
    mov     rsi, [rbp + GMOD_QMDS_VA]
    mov     rdi, [rel slot_mirror]
    mov     rcx, [rel qmd_slot_end]     ; slots, as allocated in gpu_model_init
    shl     ecx, 5                      ; 32-byte moves per 1024 B slot
.slot_mirror_lp:
%if SSE2
    movdqu  xmm0, [rsi]
    movdqu  xmm1, [rsi + 16]
    movdqu  [rdi], xmm0
    movdqu  [rdi + 16], xmm1
%else
    vmovdqu ymm0, [rsi]
    vmovdqu [rdi], ymm0
%endif
    add     rsi, 32
    add     rdi, 32
    dec     ecx
    jnz     .slot_mirror_lp
    vzeroupper
    sfence
%endif
    ; Flush GPU instruction, constant, and global caches ONCE after uploading code + cbufs
    mov     r8, [rbp + GMOD_STAGE_VA]
    mov     r9, [rbp + GMOD_SEM_VA]
    inc     qword [rbp + GMOD_SEQ_COUNTER]
    mov     r10, [rbp + GMOD_SEQ_COUNTER]
    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC7C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_WAIT_FOR_IDLE, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(0, NVC56F_SEM_ADDR_LO, 5)
    inc     ecx
    mov     [r8 + rcx*4], r9d
    inc     ecx
    mov     rax, r9
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     [r8 + rcx*4], r10d
    inc     ecx
    mov     rax, r10
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVC56F_SEM_EXEC_REL64
    inc     ecx
    sfence
    mov     rdi, r8
    mov     rsi, rcx
    call    gpu_submit_compute
    mov     rdi, r9
    mov     rsi, r10
    call    gpu_wait_u64

    xor     eax, eax                    ; SUCCESS!
    jmp     .ret

.err_type:  mov rax,-8
            jmp .ret
.err_open:  mov rax, -1
            jmp .ret
.err_close: mov rdi, r13
            call sys_close
            mov rax, -2
            jmp .ret
.err_mmap:  mov rax, -3
            jmp .ret
.err_hdr:   mov rax, -4
            jmp .ret
.err_arena: mov rax, -5
            jmp .ret
.err_gpu:   sub rax, 100                ; -101..-134 = gpu_init stage error
            jmp .ret
.err_slots: mov rax, -201               ; a graph needs more QMD slots than reserved
            jmp .ret
.err_alloc: mov rax, -200

.ret:
    add     rsp, 280
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; uint32 gpu_forward(uint32 token_id, uint32 pos, uint32 compute_logits)
; rdi = token_id, rsi = pos, rdx = compute_logits
; A single BAR0 doorbell write submits the complete decode graph
; + GPU argmax with ZERO intermediate CPU syncs!
; Returns the predicted ID when compute_logits != 0, or UINT32_MAX on invalid input.
; ============================================================================
gpu_forward:
    cmp     rsi,[g_ctx+CTX_MAX_SEQ]
    jae     .invalid
    cmp     edi,[g_ctx+CTX_VOCAB_SIZE]
    jae     .invalid
    push    rbx
    lea     rbx, [rel g_gmod]

    ; Write {token_id, pos} to gpu_state and reset tail completion flag to 0
    mov     r8, [rbx + GMOD_STATE_VA]
    mov     [r8 + 0], edi
    mov     [r8 + 4], esi
%ifdef SASS_SM120
    ; Split-KV attention: splits = the largest power of two <= att_splits with
    ; heads * splits * ATT_SPLIT_POS_PER_CTA <= pos. state[+12] = splits - 1;
    ; the attention QMD grids become heads * splits when that changes, and
    ; that token's pushbuffer also invalidates the SKED QMD cache (r10 = 64).
    xor     r10d, r10d
    mov     ecx, 1
    mov     r9d, [g_ctx + CTX_N_HEADS]
.split_lp:
    lea     eax, [rcx + rcx]
    cmp     eax, [rel att_splits]
    ja      .split_set
    imul    eax, r9d
    imul    eax, ATT_SPLIT_POS_PER_CTA
    cmp     eax, esi
    ja      .split_set
    add     ecx, ecx
    jmp     .split_lp
.split_set:
    lea     eax, [rcx - 1]
    mov     [r8 + 12], eax
    ; state[+28] = chunk = 16 * max(roundup4(ceil(rows / splits)),
    ; ATT_SPLIT_MIN_ROWS) past timesteps per split, rows = ceil(pos / 16).
    lea     eax, [rsi + 15]
    shr     eax, 4
    lea     eax, [rax + rcx - 1]
    push    rdx
    xor     edx, edx
    div     ecx
    pop     rdx
    add     eax, 3
    and     eax, -4
    cmp     eax, ATT_SPLIT_MIN_ROWS
    jae     .split_chunk
    mov     eax, ATT_SPLIT_MIN_ROWS
.split_chunk:
    shl     eax, 4
    mov     [r8 + 28], eax
    cmp     ecx, [rel att_grid_splits]
    je      .split_done
    mov     [rel att_grid_splits], ecx
    imul    ecx, r9d
    mov     r9d, [rel att_n_patch]
    lea     r11, [rel att_patch]
    mov     r10d, 64
.split_grid_lp:
    test    r9d, r9d
    jz      .split_done
    mov     rax, [r11]
    mov     [rax], ecx
    add     r11, 8
    dec     r9d
    jmp     .split_grid_lp
.split_done:
%endif
    mov     r8, [rbx + GMOD_TAIL_FLAG_VA]
    mov     qword [r8], 0
    sfence

    ; Select baked 6-dword pushbuffer: pb_decode if compute_logits != 0, else pb_prefill
    test    edx, edx
    jz      .use_prefill
    mov     rdi, [rbx + GMOD_PB_DECODE_VA]
    mov     esi, [rbx + GMOD_PB_DEC_DW]
%ifdef SASS_SM120
    test    r10d, r10d
    jz      .go
    add     rdi, r10
    mov     esi, [rel att_pb_dec_dw]
%endif
    jmp     .go
.use_prefill:
    mov     rdi, [rbx + GMOD_PB_PREFILL_VA]
    mov     esi, [rbx + GMOD_PB_PREF_DW]
%ifdef SASS_SM120
    test    r10d, r10d
    jz      .go
    add     rdi, r10
    mov     esi, [rel att_pb_pref_dw]
%endif

.go:
%ifdef PROFILE_QMD
    push    rdx
%endif
    ; ONE BAR0 DOORBELL WRITE -> kicks root QMD 0 -> GPU chains all 169/173 SASS kernels!
    call    gpu_submit_compute

    ; Spin directly on tail QMD RELEASE0 flag (FE_SYSMEMBAR guarantees state[+8] visible!)
    mov     rdi, [rbx + GMOD_TAIL_FLAG_VA]
    mov     esi, 1
    call    gpu_wait_u64

    ; Read GPU-computed argmax token (just 4 bytes from sysmem!)
%ifdef PROFILE_QMD
    pop     rdx
    test    edx, edx
    mov     edx, [rbx + GMOD_NUM_QMDS_DEC]
    cmovz   edx, [rbx + GMOD_NUM_QMDS_PREF]
    call    write_profile
%endif
    mov     r8, [rbx + GMOD_STATE_VA]
    mov     eax, [r8 + 8]
    pop     rbx
    ret
.invalid:
    mov     eax,-1
    ret

; ============================================================================
; uint32 gpu_prefill_batch(const uint32 *prompt_ids, uint64 n_tokens,
;                          uint64 start_pos, uint32 compute_logits)
; rdi = prompt_ids_ptr, rsi = n_tokens, rdx = start_pos, ecx = compute_logits
; Executes batched Ampere SM86 Tensor Core (IMMA.16832.S8.S8) + 16-warp tiled
; Flash-Attention prefill in chunks of up to MAX_PREFILL_CHUNK (512) tokens.
; Populates exact same KV-cache used by gpu_forward for seamless 750+ tok/s
; decode handoff. Returns argmax next_token_id in eax when compute_logits != 0.
; ============================================================================
gpu_prefill_batch:
    mov     rax,[g_ctx+CTX_MAX_SEQ]
    sub     rax,rdx
    jc      .invalid
    cmp     rsi,rax
    ja      .invalid
    test    rsi,rsi
    jz      .invalid
    mov     r8,[g_ctx+CTX_VOCAB_SIZE]
    xor     eax,eax
.check_token:
    cmp     [rdi+rax*4],r8d
    jae     .invalid
    inc     rax
    cmp     rax,rsi
    jb      .check_token
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 192                    ; local patch descriptors (16B-aligned!)
    lea     rbx, [rel g_gmod]
    lea     rbp, [rel g_ctx]
    mov     r12, rdi                    ; cur_ids_ptr
    mov     r13, rsi                    ; rem_tokens
    mov     r14, rdx                    ; cur_start_pos
    mov     r15d, ecx                   ; final_compute_logits

    ; The 256-thread quantizers require full warps across a 256-column
    ; tile. Use decode kernels for a final half tile in nonstandard models.
    mov     rax,[rbp+CTX_DIM]
    or      rax,[rbp+CTX_HIDDEN_DIM]
    test    eax,128
    jz      .batch_shapes
.serial_shape:
    test    r13,r13
    jz      .done
    mov     edi,[r12]
    mov     rsi,r14
    xor     edx,edx
    cmp     r13,1
    cmove   edx,r15d
    call    gpu_forward
    inc     r14
    add     r12,4
    dec     r13
    jmp     .serial_shape
.batch_shapes:
    ; Precompute kernel VRAM VAs once per call
    lea     rdi, [rel k_gemm_imma_q8_0]
    call    get_kernel_va
    mov     [rsp + 0], rax              ; va_64
    lea     rdi, [rel k_gemm_imma_16x16_sk4_q8_0]
    call    get_kernel_va
    mov     [rsp + 8], rax              ; va_16sk4
    lea     rdi, [rel k_gemm_imma_64x128_q8_0]
    call    get_kernel_va
    mov     [rsp + 16], rax             ; va_64x128
%ifdef SASS_SM120
    lea     rdi, [rel k_gemm_imma_64x128_sk_q8_0]
    call    get_kernel_va
    mov     [rsp + 120], rax            ; va_64x128_sk
%endif
    lea     rdi, [rel k_causal_gqa_batch]
    lea     rax, [rel k_causal_gqa_batch_f16]
    cmp     dword [kv_fp16], 0
    cmovne  rdi, rax
    call    get_kernel_va
    mov     [rsp + 24], rax             ; va_gqa_q8_fp32
    lea     rdi, [rel k_causal_gqa_hmma_batch]
    lea     rax, [rel k_causal_gqa_hmma_batch_f16]
    cmp     dword [kv_fp16], 0
    cmovne  rdi, rax
    call    get_kernel_va
    mov     [rsp + 32], rax             ; va_gqa_q8_hmma
    lea     rdi, [rel k_causal_gqa_batch_outf16]
    lea     rax, [rel k_causal_gqa_batch_f16_outf16]
    cmp     dword [kv_fp16], 0
    cmovne  rdi, rax
    call    get_kernel_va
    mov     [rsp + 40], rax             ; va_gqa_f16_fp32
    lea     rdi, [rel k_causal_gqa_hmma_batch_outf16]
    lea     rax, [rel k_causal_gqa_hmma_batch_f16_outf16]
    cmp     dword [kv_fp16], 0
    cmovne  rdi, rax
    call    get_kernel_va
    mov     [rsp + 48], rax             ; va_gqa_f16_hmma

    mov     eax, [rbp + CTX_N_HEADS]
    xor     edx, edx
    div     dword [rel gqa_pair]
    mov     [rsp + 100], eax            ; gx_gqa

.chunk_lp:
    test    r13, r13
    jz      .done

    ; B = min(rem_tokens, MAX_PREFILL_CHUNK) -> r8
    mov     r8, r13
    cmp     r8, MAX_PREFILL_CHUNK
    jbe     .chunk_sz_ok
    mov     r8, MAX_PREFILL_CHUNK
.chunk_sz_ok:
    mov     [rsp + 56], r8              ; save B

    ; Copy B u32 token IDs into sysmem prompt_ids_va
    mov     rdi, [rbx + GMOD_PROMPT_IDS_VA]
    mov     rsi, r12
    mov     rcx, r8
    rep     movsd

    ; Compute dynamic grid dims:
    ;   B_pad  = (B <= 32) ? ((B + 15) & ~15) : ((B <= 64) ? 64 : ((B + 127) & ~127))
    lea     r9d, [r8d + 127]
    and     r9d, -128
    cmp     r8, 64
    ja      .bpad_ok
    mov     r9d, 64
    cmp     r8, 32
    ja      .bpad_ok
    lea     r9d, [r8d + 15]
    and     r9d, -16
.bpad_ok:
    mov     [rsp + 64], r9d             ; B_pad
    mov     eax, r9d
    shr     eax, 6
    mov     [rsp + 68], eax             ; bn_64 (B_pad / 64)
    shr     eax, 1
    mov     [rsp + 72], eax             ; bn_128 (B_pad / 128)
    lea     eax, [r8d + 15]
    shr     eax, 4
    mov     [rsp + 76], eax             ; gy_16 = (B+15)>>4
    lea     eax, [r8d + 3]
    shr     eax, 2
    mov     [rsp + 80], eax             ; gy_gqa = (B+3)>>2
    lea     eax, [r8d + 63]
    shr     eax, 6
    mov     [rsp + 84], eax             ; bn_kq = (B+63)>>6

    ; Write batch metadata to gpu_state and clear tail_flag
    mov     rax, [rbx + GMOD_STATE_VA]
    mov     [rax + 16], r8d             ; batch_B
    mov     [rax + 20], r14d            ; start_pos
    mov     [rax + 24], r9d             ; batch_B_pad
    mov     rax, [rbx + GMOD_TAIL_FLAG_VA]
    mov     qword [rax], 0

    ; Select chain & pushbuf: use BPL only on final chunk when compute_logits != 0
    cmp     r8, r13
    jne     .use_bp
    test    r15d, r15d
    jz      .use_bp
    mov     rdi, [rbx + GMOD_CHAIN_BPL_VA]
    mov     rdx, [rbx + GMOD_PB_BPL_VA]
    mov     ecx, [rbx + GMOD_PB_BPL_DW]
    jmp     .do_patch
.use_bp:
    mov     rdi, [rbx + GMOD_CHAIN_BP_VA]
    mov     rdx, [rbx + GMOD_PB_BP_VA]
    mov     ecx, [rbx + GMOD_PB_BP_DW]

.do_patch:
    mov     [rsp + 88], rdx             ; pb_va
    mov     [rsp + 96], ecx             ; pb_dw
    mov     [rsp + 104], rdi            ; cur_chain_va

    ; Iterate recorded patch table (supports arbitrary mixed Q8_0/Q4_K/Q6_K layers!)
    lea     r11, [rel bp_patches]
    mov     ecx, [rel bp_patch_count]
    mov     [rsp + 112], rcx            ; rem_patches
.patch_lp:
    cmp     qword [rsp + 112], 0
    je      .patch_done

    mov     eax, [r11 + bp_patch.qmd_idx]
    shl     rax, 8                      ; * QMD_SIZE (256)
    mov     rdi, [rsp + 104]
    add     rdi, rax                    ; qmd_ptr
    movzx   eax, word [r11 + bp_patch.kind]

    cmp     eax, BP_PATCH_GY_B
    je      .p_gy_b
    cmp     eax, BP_PATCH_GX_BPAD
    je      .p_gx_bpad
    cmp     eax, BP_PATCH_GX_B
    je      .p_gx_b
    cmp     eax, BP_PATCH_GEMM_KQUANT
    je      .p_gemm_kq
    cmp     eax, BP_PATCH_GEMM_Q8
    je      .p_gemm_q8
    cmp     eax, BP_PATCH_GEMM_PACK
    je      .p_gemm_pack
    cmp     eax, BP_PATCH_GQA_Q8
    je      .p_gqa_q8
    cmp     eax, BP_PATCH_GQA_F16
    je      .p_gqa_f16
    jmp     .p_next

.p_gy_b:
    mov     eax, [rsp + 56]             ; B
    mov     [rdi + 13*4], eax
    jmp     .p_next

.p_gx_bpad:
    mov     eax, [rsp + 64]             ; B_pad
    mov     [rdi + 12*4], eax
    jmp     .p_next

.p_gx_b:
    mov     eax, [rsp + 56]             ; B
    mov     [rdi + 12*4], eax
    jmp     .p_next

.p_gemm_kq:
    lea     rsi, [rel k_gemm_q4_k_hmma_sm86]
    lea     rax, [rel k_gemm_q6_k_hmma_sm86]
    cmp     word [r11 + bp_patch.flags], QCLASS_Q6K
    cmove   rsi, rax
    mov     edx, [rsp + 84]
    mov     r8d, 0x34444000
    mov     r9d, 0x00800030
    cmp     qword [rsp + 56], 64
    jbe     .kq_tile
%ifdef SASS_SM120
    ; With the 2-register reserve (PORTING_SM120 3.3) the 64x64 tile fits three
    ; CTAs per SM and the 64x128 tile one. On the 170-SM GB202, 64x64 is as
    ; fast or faster for every Qwen3 GEMM shape measured except Qwen3-4B's Q+K
    ; (640 tiles, 8% slower), and the faster choice overall.
    jmp     .kq_tile
%endif
    ; Keep enough independent row tiles to fill the 82-SM device.
    mov     eax, [r11 + bp_patch.m_dim]
    imul    eax, edx
    cmp     eax, 160 * 128
    jb      .kq_tile
    lea     rsi, [rel k_gemm_q4_k_hmma_64x128]
    lea     rax, [rel k_gemm_q6_k_hmma_64x128]
    cmp     word [r11 + bp_patch.flags], QCLASS_Q6K
    cmove   rsi, rax
    inc     edx
    shr     edx, 1
    mov     r8d, 0x34448000
    mov     r9d, 0x01000030
.kq_tile:
%ifdef SASS_SM120
    ; Splits chosen at bake (patch flags high byte); a smaller chunk has no
    ; more tiles than a full one.
    movzx   eax, byte [r11 + bp_patch.flags + 1]
    mov     word [rdi + 14*4], 1
    cmp     eax, 1
    jbe     .kq_go
    mov     [rdi + 14*4], ax            ; grid depth = splits
    lea     rsi, [rel k_gemm_q4_k_hmma_sk]
    lea     rax, [rel k_gemm_q6_k_hmma_sk]
    cmp     byte [r11 + bp_patch.flags], QCLASS_Q6K
    cmove   rsi, rax
.kq_go:
%endif
    lea     rax, [rel sass_kernels_start]
    sub     rsi, rax
    add     rsi, [rbx + GMOD_VRAM_CODE]
    mov     ecx, [r11 + bp_patch.m_dim]
    shr     ecx, 6
    mov     r10d, 0x00228001
    call    patch_qmd_kernel
    jmp     .p_next

.p_gemm_pack:
    ; Pack prefill GEMM: tiles = ceil(B / tile_n) x M / tile_m. Stream-K over the
    ; pack's CTA count when whole-tile waves would use < 90% of it (llama.cpp's
    ; rule); then the fixup QMD after the GEMM runs with the same CTA count.
    mov     r10, rdi
    movzx   edi, word [r11 + bp_patch.flags]
    call    pf_gemm_entry
    mov     rdi, r10
    push    r12
    push    r13
    mov     r12, rax                    ; entry
    mov     ecx, [r12 + PFE_TN_SH]
    mov     edx, 1
    shl     edx, cl
    dec     edx
    add     edx, [rsp + 16 + 56]        ; B + tile_n - 1
    shr     edx, cl                     ; tiles_n
    mov     ecx, [r12 + PFE_TM_SH]
    mov     r8d, [r11 + bp_patch.m_dim]
    shr     r8d, cl                     ; tiles_m
    mov     r13d, r8d
    imul    r13d, edx                   ; tiles
    xor     r9d, r9d                    ; stream-K CTAs (0: whole tiles)
    mov     r10d, [r12 + PFE_SK]        ; CTAs per SM x the GPU's SMs
    mov     eax, [rel gpu_sm_count]
    test    eax, eax
    jnz     .pk_sms
    mov     eax, 80
.pk_sms:
    imul    r10d, eax
    cmp     r10d, 256
    jbe     .pk_ctas
    mov     r10d, 256
.pk_ctas:
    test    r10d, r10d
    jz      .pk_grid
    lea     eax, [r13d + r10d - 1]
    push    rdx
    xor     edx, edx
    div     r10d                        ; waves
    pop     rdx
    imul    eax, r10d                   ; CTA slots used by whole tiles
    imul    ecx, r13d, 100
    push    rdx
    mov     r9d, eax
    mov     eax, ecx
    xor     edx, edx
    div     r9d                         ; efficiency %
    pop     rdx
    xor     r9d, r9d
    cmp     eax, 90
    jae     .pk_grid
    ; two or more whole waves: the tail is small next to the fixup's cost
    ; (A10G, B=512: QKV's 384 tiles are 10% faster without stream-K)
    lea     eax, [r10d + r10d]
    cmp     r13d, eax
    jae     .pk_grid
    mov     r9d, r10d
    ; no empty CTAs: at most one per 64-deep k step
    mov     eax, [r11 + bp_patch.k_dim]
    shr     eax, 6
    imul    eax, r13d
    cmp     r9d, eax
    cmova   r9d, eax
.pk_grid:
    ; GEMM cbuf (dw32/33 of the QMD point at it): stream-K CTAs
    mov     eax, [rdi + 32*4]
    mov     r10d, [rdi + 33*4]
    and     r10d, 0x1ffff
    shl     r10, 32
    or      rax, r10
    mov     [rax + 0x1a0], r9d
    cmp     qword [r12 + PFE_POST], 0
    je      .pk_nopost
    mov     eax, [rdi + 256 + 32*4]
    mov     r10d, [rdi + 256 + 33*4]
    and     r10d, 0x1ffff
    shl     r10, 32
    or      rax, r10
    mov     [rax + 0x184], r9d
    mov     eax, r9d
    test    eax, eax
    jnz     .pk_post_g
    inc     eax
.pk_post_g:
    mov     [rdi + 256 + 12*4], eax
    mov     dword [rdi + 256 + 13*4], 1
.pk_nopost:
    mov     ecx, r8d                    ; grid_y = tiles_m
    test    r9d, r9d
    jz      .pk_launch
    mov     edx, r9d                    ; stream-K: grid (CTAs, 1)
    mov     ecx, 1
.pk_launch:
    mov     rsi, [r12 + PFE_KERNEL]
    lea     rax, [rel sass_kernels_start]
    sub     rsi, rax
    add     rsi, [rbx + GMOD_VRAM_CODE]
    mov     r8d, [r12 + PFE_DW17]
    mov     r9d, [r12 + PFE_DW18]
    mov     r10d, [r12 + PFE_DW20]
    pop     r13
    pop     r12
    call    patch_qmd_kernel
    jmp     .p_next

.p_gemm_q8:
    ; Unified Q8_0 IMMA tile selector:
    ;   B <= 32, or (M <= 1024 && B <= 192): 16x16_sk4
    ;   B > 64 && (M/64)*(B_pad/128) >= 40: 64x128
    ;   otherwise: 64x64
    mov     eax, [r11 + bp_patch.m_dim]
    mov     rdx, [rsp + 56]             ; B
    cmp     rdx, 32
    jbe     .pg8_16
    cmp     eax, 1024
    ja      .pg8_chk128
    cmp     rdx, 192
    jbe     .pg8_16
.pg8_chk128:
    cmp     rdx, 64
    jbe     .pg8_64
    mov     ecx, eax
    shr     ecx, 6                      ; M / 64
    imul    ecx, [rsp + 72]             ; * bn_128
    cmp     ecx, 40
    jae     .pg8_128
.pg8_64:
%ifdef SASS_SM120
    mov     word [rdi + 14*4], 1        ; grid depth (a split chunk may have set it)
%endif
    mov     rsi, [rsp + 0]              ; va_64
    mov     edx, [rsp + 68]             ; gx = bn_64
    mov     ecx, eax
    shr     ecx, 6                      ; gy = M / 64
    mov     r8d, 0x34444800
    mov     r9d, 0x01000030
    mov     r10d, 0x00225001
    call    patch_qmd_kernel
    jmp     .p_next
.pg8_128:
    mov     rsi, [rsp + 16]             ; va_64x128
%ifdef SASS_SM120
    ; Splits chosen at bake (patch flags): every smaller chunk has no more
    ; tiles than a full one, so tiles * splits still fit on the SMs.
    movzx   r10d, word [r11 + bp_patch.flags]
    mov     word [rdi + 14*4], 1
    cmp     r10d, 1
    jbe     .pg8_128_go
    mov     rsi, [rsp + 120]            ; va_64x128_sk
    mov     [rdi + 14*4], r10w          ; grid depth = splits
.pg8_128_go:
%endif
    mov     edx, [rsp + 72]             ; gx = bn_128
    mov     ecx, eax
    shr     ecx, 6                      ; gy = M / 64
    mov     r8d, 0x34447800
    mov     r9d, 0x01000030
    mov     r10d, 0x00228001
    call    patch_qmd_kernel
    jmp     .p_next
.pg8_16:
%ifdef SASS_SM120
    mov     word [rdi + 14*4], 1
%endif
    mov     rsi, [rsp + 8]              ; va_16sk4
    mov     edx, eax
    shr     edx, 4                      ; gx = M / 16
    mov     ecx, [rsp + 76]             ; gy = gy_16
    mov     r8d, 0x34442400
    mov     r9d, 0x00800030
    mov     r10d, 0x00224001
    call    patch_qmd_kernel
    jmp     .p_next

.p_gqa_q8:
    mov     rdx, [rsp + 56]
    cmp     rdx, 32
    ja      .pgqa_q8_hmma
    mov     rsi, [rsp + 24]             ; va_gqa_q8_fp32
    mov     edx, [rsp + 100]            ; gx_gqa
    mov     ecx, [rsp + 80]             ; gy_gqa
    mov     r8d, 0x34444000
    mov     r9d, 0x01000030
    mov     r10d, 0x00224001
    call    patch_qmd_kernel
    jmp     .p_next
.pgqa_q8_hmma:
    mov     rsi, [rsp + 32]             ; va_gqa_q8_hmma
    mov     edx, [rsp + 100]
    mov     ecx, [rsp + 76]             ; gy_16
    mov     r8d, 0x34444000
    mov     r9d, 0x00400030
    mov     r10d, 0x00228001
%ifdef SASS_SM120
%ifdef KV_TILE_AHEAD
    cmp     dword [kv_fp16], 0
    je      .pgqa_q8_hmma_ready
    mov     r10d, 0x0022a001           ; DW20: 160 registers for the staged tile
.pgqa_q8_hmma_ready:
%endif
%endif
    call    patch_qmd_kernel
    jmp     .p_next

.p_gqa_f16:
    mov     rdx, [rsp + 56]
    cmp     rdx, 32
    ja      .pgqa_f16_hmma
    mov     rsi, [rsp + 40]             ; va_gqa_f16_fp32
    mov     edx, [rsp + 100]
    mov     ecx, [rsp + 80]             ; gy_gqa
    mov     r8d, 0x34444000
    mov     r9d, 0x01000030
    mov     r10d, 0x00224001
    call    patch_qmd_kernel
    jmp     .p_next
.pgqa_f16_hmma:
    mov     rsi, [rsp + 48]             ; va_gqa_f16_hmma
    mov     edx, [rsp + 100]
    mov     ecx, [rsp + 76]             ; gy_16
    mov     r8d, 0x34444000
    mov     r9d, 0x00400030
    mov     r10d, 0x00228001
%ifdef SASS_SM120
%ifdef KV_TILE_AHEAD
    cmp     dword [kv_fp16], 0
    je      .pgqa_f16_hmma_ready
    mov     r10d, 0x0022a001           ; DW20: 160 registers for the staged tile
.pgqa_f16_hmma_ready:
%endif
%endif
    call    patch_qmd_kernel

.p_next:
    add     r11, bp_patch_size
    dec     qword [rsp + 112]
    jmp     .patch_lp

.patch_done:
    mov     rdi, [rsp + 104]            ; cur_chain_va: refresh its v05 shadow
    mov     edx, [rbx + GMOD_NUM_QMDS_BP]
    cmp     rdi, [rbx + GMOD_CHAIN_BPL_VA]
    cmove   edx, [rbx + GMOD_NUM_QMDS_BPL]
    call    chain_to_v5
    sfence
    mov     rdi, [rsp + 88]             ; pb_va
    mov     esi, [rsp + 96]             ; pb_dw
    call    gpu_submit_compute

    mov     rdi, [rbx + GMOD_TAIL_FLAG_VA]
    mov     esi, 1
    call    gpu_wait_u64

    mov     r8, [rsp + 56]              ; restore B
%ifdef PROFILE_QMD
    mov     edx, [rbx + GMOD_NUM_QMDS_BP]
    mov     rax, [rsp + 88]
    cmp     rax, [rbx + GMOD_PB_BPL_VA]
    cmove   edx, [rbx + GMOD_NUM_QMDS_BPL]
    call    write_profile
%endif
    lea     r12, [r12 + r8*4]
    add     r14, r8
    sub     r13, r8
    jmp     .chunk_lp

.done:
    mov     rax, [rbx + GMOD_STATE_VA]
    mov     eax, [rax + 8]
    add     rsp, 192
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.invalid:
    mov     eax,-1
    ret

; ============================================================================
; void gpu_read_logits(float *dst_cpu)
; Optional helper to DMA-read all vocab_size logits back to CPU for parity check
; ============================================================================
%ifdef PROFILE_QMD
write_profile:
    shl     edx, 4
    mov     rsi, [rbx + GMOD_STAGE_VA]
    add     rsi, 0x100000
    mov     edi, 3
    mov     eax, 1
    syscall
    ret
%endif
gpu_read_logits:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    lea     rbx, [rel g_gmod]
    lea     rax, [rel g_ctx]
    mov     r13, [rax + CTX_VOCAB_SIZE]
    shl     r13, 2                      ; vocab * 4 bytes

    mov     rdi, [rbx + GMOD_STAGE_VA]
    mov     rsi, [rbx + GMOD_VA_LOGITS]
    mov     rdx, r13
    call    gpu_dma_copy

    mov     rdi, r12
    mov     rsi, [rbx + GMOD_STAGE_VA]
    mov     rcx, r13
    shr     rcx, 3
    rep     movsq
    pop     r13
    pop     r12
    pop     rbx
    ret
