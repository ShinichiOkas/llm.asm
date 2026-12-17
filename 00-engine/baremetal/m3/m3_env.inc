; m3_env.inc: the table the M3 image hands the dense engine blob (rdi at
; bm_dense_entry), and the blob header. Shared by m3/bm_dense_main.asm and
; drivers/nvidia_gb20x/gb20x_m3.inc.
;
; Every function pointer follows the nvrm.asm contract of its name; the
; image fills them with the GB20x engine HAL (gb20x_eh.inc).

%define M3E_GGUF_BASE     0     ; the model [bm-load] fetched into RAM
%define M3E_GGUF_SIZE     8
%define M3E_ALLOC         16    ; gpu_alloc(rdi = bytes, rsi = flags) -> rax = VA
%define M3E_DMA_COPY      24    ; gpu_dma_copy(rdi = dst, rsi = src, rdx = bytes)
%define M3E_SUBMIT_COMP   32    ; gpu_submit_compute(rdi = pushbuffer, rsi = dwords)
%define M3E_SUBMIT_COPY   40    ; gpu_submit_copy(rdi = pushbuffer, rsi = dwords)
%define M3E_WAIT_U64      48    ; gpu_wait_u64(rdi = pointer, rsi = target)
%define M3E_GPU_INIT      56    ; eh_gpu_init -> eax = 1 ok
%define M3E_WRITE         64    ; write(rdi = bytes, rsi = length) to the console/log
%define M3E_PAGES         72    ; rdi = bytes -> rax = zeroed 4 KB pages, 0 on failure
%define M3E_FREE          80    ; rdi = address, rsi = bytes
%define M3E_TSC_MS        88    ; TSC ticks per ms (qword)
%define M3E_GENERATE      96    ; out: bm_http_generate(rdi = request, rsi = stats)
%define M3E_SIZE          104

; Blob file (m3/m3_blob.py): header, the image bytes from the link base,
; then one (offset, width) qword pair per absolute reference; the loader
; adds (load address - link base) at each.
%define M3B_MAGIC         0     ; 'BMDENSE1'
%define M3B_FILE_BYTES    8     ; image bytes stored (text + data)
%define M3B_MEM_BYTES     16    ; bytes to map (with bss)
%define M3B_ENTRY         24    ; entry offset
%define M3B_NRELOC        32    ; fixup pairs (offset, width 8 or 4)
%define M3B_LINK_BASE     40    ; the address the blob was linked at
%define M3B_HDR           64
