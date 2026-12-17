%ifndef GGUF_CONSTS_INC
%define GGUF_CONSTS_INC
%define GGUF_MAGIC 0x46554747
%define GGML_F32 0
%define GGML_F16 1
%define GGML_Q8_0 8
%define GGML_Q4_K 12
%define GGML_Q6_K 14

; Native tensor view. ne[0] is the contiguous dimension.
struc gt
 .src: resq 1
 .cols: resq 1
 .rows: resq 1
 .type: resd 1
 .rank: resd 1
 .dst: resq 1
 .bytes: resq 1
 .src_stride: resq 1
 .dst_stride: resq 1
endstruc

; One entry in gg_matrix_formats per GGML type.
struc gf
 .src_elems: resd 1
 .src_bytes: resd 1
 .dst_elems: resd 1
 .dst_bytes: resd 1
 .pack: resq 1
 .reserved: resq 1
endstruc
%define GG_MAX_LAYERS 128
%define GG_LAYER_SLOTS 18
%define GG_IN 0
%define GG_QN 1
%define GG_KN 2
%define GG_POST 3
%define GG_Q 4
%define GG_K 5
%define GG_V 6
%define GG_O 7
%define GG_GATE 8
%define GG_UP 9
%define GG_DOWN 10
%define GG_QBIAS 11
%define GG_KBIAS 12
%define GG_VBIAS 13
%define GG_ROUTER 14
%define GG_EG 15
%define GG_EU 16
%define GG_ED 17
%define ARCH_MOE 4
%endif
