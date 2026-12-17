idt: resb 4096
tss: resb 104
handle: resq 1
system_table: resq 1
bs: resq 1
protocol: resq 1
volume: resq 1
file_handle: resq 1
io_len: resq 1
requested: resq 1
fb: resq 1
fb_size: resq 1
rsdp: resq 1
xsdt: resq 1
mcfg: resq 1
ivrs: resq 1
dmar: resq 1
map_ptr: resq 1
map_len: resq 1
map_capacity: resq 1
map_key: resq 1
desc_size: resq 1
pt_base: resq 1
pt_next: resq 1
pt_limit: resq 1
alloc_desc: resq 1
alloc_end: resq 1
alloc_next: resq 1
alloc_limit: resq 1
retry_seen: resq 1
ga102_count: resq 1
width: resd 1
height: resd 1
pixel_format: resd 1
stride: resd 1
desc_version: resd 1
pci_count: resd 1
cursor_x: resd 1
cursor_y: resd 1
foreground: resd 1
masks: resd 4
timer_port: resw 1
pm1a: resw 1
pm1b: resw 1
slp_a: resb 1
slp_b: resb 1
have_s5: resb 1
draw_enabled: resb 1
probe_frame: resq 1
fw_frame_count: resq 1
fw_ranges: resq 6
file_info: resb 512
payloads: resq 4
pci_list: resb 512*64
bar_lengths: resb 512*64
handle_count: resq 1
pci_handles: resq 1
resources: resq 1
pci_location: resq 4
gop_owner: resq 1
high_assigned: resq 1
cmdline: resb 64
reserve_align 16
resb 16384
exception_top:
resb 65536
stack_top:
reserve_align 4096
guest_workspace: resb 32*4096
fw_tables: resb 43*4096
fw_frames: resq 20563
gpu_ecam: resq 1
gpu_pci_record: resq 1
gpu_bar0: resq 1
gpu_bar1: resq 1
gpu_bar3: resq 1
gpu_pci_id: resd 1
bar1_saved_vreg: resd 1
bar1_saved_pbus: resd 1
bar1_restore_cnt: resd 1
bar1_watch_en: resb 1
resb 7
gpu_name_ptr: resq 1
gpu_arch_ptr: resq 1
gpu_tdp_ptr: resq 1
vbios_rom_off: resq 1
vbios_out: resq 5
fs_count: resq 1
fs_handles: resq 1
m1_usable_fb: resq 1
m1_vga_ws: resq 1
m1_mmu_lock: resq 1
m1_frts_off: resq 1
m1_fuse_ver: resq 1
m1_sig_off: resq 1
wpr_in: resq 8
wpr_out: resq 8
m1_hs_params: resb 64
gsp_wpr_pack: resb 200
gsp_sysinfo_in: resb 128
gsp_sysinfo_buf: resb 960
gsp_reg_tbl: resd 2
gsp_zero8: resq 8
gsp_tx_seq: resd 1
gsp_rpc_seq: resd 1
gsp_hs_ev: resb 80
reserve_align 4096
vbios_buf: resb 1048576
reserve_align 4096
fwsec_dma_buf: resb 262144
reserve_align 4096
gsp_sig_buf: resb 16384
reserve_align 4096
gsp_wpr_meta: resb 4096
reserve_align 4096
gsp_args_cached: resb 4096
reserve_align 4096
gsp_libos_args: resb 4096
reserve_align 4096
gsp_mq_buf: resb 129*4096
reserve_align 4096
gsp_log_init: resb 65536
reserve_align 4096
gsp_log_intr: resb 262144
reserve_align 4096
gsp_log_rm: resb 262144
reserve_align 4096
gsp_log_mnoc: resb 65536
reserve_align 4096
gsp_log_dbg: resb 65536
reserve_align 4096
gsp_log_root: resb 4096
reserve_align 4096
gsp_log_rmon: resb 4096
reserve_align 4096
gsp_log_krnl: resb 65536
reserve_align 4096
gsp_rm_mon_buf: resb 4096
reserve_align 4096
gsp_crashcat_buf: resb 4096
reserve_align 4096
gsp_notify_buf: resb 4096
reserve_align 4096
gsp_tx_wire: resb 65536
reserve_align 4096
gsp_rx_wire: resb 65536
; --- M2: Bare-Metal R610 RM + Ampere GMMU v2 + GPFIFO + Compute/Copy State ---
m2_static_info: resb 1600
m2_static_sum:  resq 8
m2_gmmu_ctx:    resq 6
m2_rpc_body:    resb 4096
m2_params:      resb 2048
m2_grctx_info:  resb 2048
m2_mthdbuf_size: resd 1
m2_tok_comp:    resd 1
m2_tok_copy:    resd 1
m2_comp_put:    resq 1
m2_copy_put:    resq 1
m2_sem_seq:     resq 1
m2_vram_base:   resq 1
m2_vram_cur:    resq 1
m2_vram_limit:  resq 1
m2_low_va_cur:  resq 1
m2_high_va_cur: resq 1
reserve_align 4096
m2_gmmu_arena:  resb 512*4096
reserve_align 4096
m2_mthdbuf:     resb 131072
reserve_align 4096
m2_inst_comp:   resb 4096
reserve_align 4096
m2_inst_copy:   resb 4096
reserve_align 4096
m2_userd_comp:  resb 4096
reserve_align 4096
m2_userd_copy:  resb 4096
reserve_align 4096
m2_gpfifo_comp: resb 32768
reserve_align 4096
m2_gpfifo_copy: resb 32768
reserve_align 4096
m2_pb_buf:      resb 65536
reserve_align 4096
m2_qmd_buf:     resb 65536
reserve_align 4096
m2_code_buf:    resb 65536
reserve_align 4096
m2_lmem_buf:    resb 65536
reserve_align 4096
%ifdef GPU_TARGET_AD10X
M2_GRCTX_MEM_BYTES equ 64*1024*1024     ; AD102 GR ctx buffers total ~41 MiB (ATTRIBUTE_CB alone ~34 MiB)
%else
M2_GRCTX_MEM_BYTES equ 24*1024*1024
%endif
m2_grctx_mem:   resb M2_GRCTX_MEM_BYTES
; --- UI & M3 Bare-Metal Qwen3-0.6B Q8_0 Inference State ---
background:     resd 1
scroll_top:     resd 1
font_scale:     resb 1
chat_font:      resb 1                  ; CHAT_FONT_* (console.inc), 0 = small
ps2_shift:      resb 1
m3_think_mode:  resb 1
ps2_e0:         resb 1
ps2_ctrl:       resb 1
key_nonblock:   resb 1
resb 2
m3_dim:         resq 1
m3_hidden_dim:  resq 1
m3_n_layers:    resq 1
m3_n_heads:     resq 1
m3_n_kv_heads:  resq 1
m3_head_dim:    resq 1
m3_q_dim:       resq 1
m3_kv_dim:      resq 1
m3_vocab_size:  resq 1
m3_max_seq:     resq 1
m3_layer_stride: resq 1
m3_ht_mask:     resq 1
m3_eos1:        resq 1
m3_eos2:        resq 1
m3_b2t_ptr:     resq 1
m3_tok_offs_ptr: resq 1
m3_tok_bytes_ptr: resq 1
m3_ht_ptr:      resq 1
m3_vram_va_cur: resq 1
m3_vram_emb:    resq 1
m3_vram_layers: resq 1
m3_vram_fnorm:  resq 1
m3_vram_code:   resq 1
m3_vram_rope_cos: resq 1
m3_vram_rope_sin: resq 1
m3_rope_half_bytes: resq 1
m3_vram_acts:   resq 1
m3_va_x:        resq 1
m3_va_xb:       resq 1
m3_va_q:        resq 1
m3_va_k:        resq 1
m3_va_v:        resq 1
m3_va_att_out:  resq 1
m3_va_gate:     resq 1
m3_va_up:       resq 1
m3_va_logits:   resq 1
m3_va_argmax_scr: resq 1
m3_vram_kcache: resq 1
m3_vram_vcache: resq 1
m3_layer_kv_bytes: resq 1
m3_li_in_norm:  resq 1
m3_li_q_norm:   resq 1
m3_li_k_norm:   resq 1
m3_li_post_norm: resq 1
m3_li_w_q:      resq 1
m3_li_w_o:      resq 1
m3_li_w_gate:   resq 1
m3_li_w_up:     resq 1
m3_li_w_down:   resq 1
m3_rms_eps:     resd 1
m3_rope_theta:  resd 1
m3_inv_dim:     resd 1
m3_inv_hdim:    resd 1
m3_att_scale:   resd 1
m3_gqa_group:   resd 1
m3_gqa_recip:   resd 1
m3_kv_head_stride: resd 1
m3_dim_stride:  resd 1
m3_q_stride:    resd 1
m3_hid_stride:  resd 1
m3_num_qmds_pref: resd 1
m3_num_qmds_dec: resd 1
m3_cur_pos:     resd 1
reserve_align 64
m3_inv_freq:    resq 128
m3_prompt_toks: resd 2048
m3_input_buf:   resb 512
reserve_align 4096
m3_ctrl_buf:    resb 1024*1024
reserve_align 4096
m3_stage_buf:   resb 2*1024*1024
; --- Qwen3.5 Bare-Metal Engine Bridge State ---
q35_arena_pa:   resq 1
q35_syspool_pa: resq 1
q35_bio_cnt:    resq 1
q35_bio_handles: resq 1
q35_gguf_pa:    resq 1
q35_gguf_size:  resq 1
q35_gguf_off:   resq 1
Q35_MODEL_NAME_MAX equ 63
q35_model_name: resb Q35_MODEL_NAME_MAX+1   ; general.name of the loaded GGUF, for /v1/models
q35_ple_pa:     resq 1
q35_ple_size:   resq 1
q35_ple_off:    resq 1
q35_ple_va:     resq 1                  ; address the engine reads the PLE table at
q35_ple_tmp:    resq 1
q35_ple_rsv_pa: resq 1
q35_ple_nseg:   resq 1                  ; pieces (low dword); 0 = one contiguous block at q35_ple_pa
Q35_PLE_MAX_SEGS equ 512
q35_ple_segs:   resq 2*Q35_PLE_MAX_SEGS ; pieces: {2 MiB-aligned PA, bytes}
q35_mm_len:     resq 1                  ; memory-map snapshot for the out-of-RAM report
q35_mm_key:     resq 1
q35_mm_dsize:   resq 1
q35_mm_dver:    resq 1
Q35_MM_BUF_SIZE equ 65536
q35_mm_buf:     resb Q35_MM_BUF_SIZE
q35_cur_lba:    resq 1
q35_done_mb:    resq 1
q35_chunk_act:  resq 1
q35_chunk_blks: resq 1
bm_sys_cur:     resq 1
bm_sys_end:     resq 1
bm_vram_va_cur: resq 1
bm_vram_va_mapped: resq 1
q35_env:        resq 32
; --- llm.asm Split-Pane TUI & Live nvtop GPU HUD State ---
vp_x0:          resd 1
vp_x1:          resd 1
vp_y1:          resd 1
tui_active:     resb 1
hud_cur_gpu_pct: resb 1
hud_idle_cnt:   resb 1
resb 1
hud_pcie_gen:   resd 1
hud_pcie_width: resd 1
hud_pstate_num: resd 1
hud_temp_c:     resd 1
hud_pm_last:    resd 1
hud_idle_pm:    resd 1
hud_uptime_ticks: resq 1
hud_wait_busy:  resq 1
hud_wait_tot:   resq 1
hud_gpu_hist:   resb 40
hud_tps_hist:   resb 32
hud_str_buf:    resb 32
reserve_align 64
q35_hud_metrics: resb 128
q35_menu_key:   resq 1
reserve_align 4096
q35_sb_buf:     resb 4096
%include "net/net_state.inc"
; --- Real-Hardware Boot & USB xHCI Keyboard State ---
serial_present:     resb 1
efi_conout_en:      resb 1
is_hypervisor:      resb 1
xhci_active:        resb 1
xhci_count:         resd 1
xhci_ecam:          resq 2
xhci_bar0:          resq 2
xhci_dma_pa:        resq 1
xhci_kbuf_head:     resd 1
xhci_kbuf_tail:     resd 1
xhci_kbuf:          resb 64
xhci_prev_rep:      resb 8
xhci_mods:          resb 1
xhci_mouse:         resb 1              ; a HID boot mouse is live
xhci_mouse_btn:     resb 1              ; buttons now (bit 0 left, 1 right, 2 middle)
xhci_mouse_press:   resb 1              ; buttons that went down since last read
xhci_mouse_dx:      resd 1              ; movement and wheel since last read
xhci_mouse_dy:      resd 1
xhci_mouse_wheel:   resd 1
; mouse.inc
mouse_ready:        resb 1
mouse_drawn:        resb 1              ; the arrow is on screen at (mouse_x, mouse_y)
mouse_idle:         resb 1
mouse_btn:          resb 1              ; buttons as of the last event
mouse_ev_press:     resb 1              ; last event: buttons that went down
mouse_ev_prev:      resb 1              ; last event: buttons before it
wm_mouse_grab:      resb 1              ; the running app got a press and is owed the release
resb 1
mouse_ev_wheel:     resd 1              ; last event: wheel steps (+ = away from the user)
mouse_x:            resd 1              ; pointer, screen pixels
mouse_y:            resd 1
mouse_save:         resd 12*19          ; pixels under the arrow
resb 4
%ifdef QWEN35_ENGINE
; --- Self-Evolving Bare-Metal OS V1 State (HAL + Theme + WM + AppFS + Agent + TinyC) ---
reserve_align 64
llm_ops_table:      resq 11               ; LLM_OPS_TABLE_SIZE / 8 (hal/llm_ops.inc)
llm_info_cur:       resb 128
os_theme:           resb 96
wm_last_tick_ms:    resq 1
wm_last_hud_ms:     resq 1
wm_active_app:      resd 1
wm_apps_sel:        resd 1
chat_log_head:      resd 1
chat_log_count:     resd 1
wm_focus:           resb 1
wm_right_mode:      resb 1
wm_cur_ctag:        resb 1
agent_no_think:     resb 1
agent_tools_on:     resb 1
agent_kv_started:   resb 1
agent_need_im_end:  resb 1
ag_step_tools:      resb 1
ag_tc_state:        resb 1
ag_tc_found:        resb 1
ag_one_ch:          resb 1
agent_effort:       resb 1
ag_in_think:        resb 1
ag_stop_req:        resb 1                ; Esc pressed during generation
ag_coding_shown:    resb 1
ag_step_http:       resb 1
agent_http_tools:   resb 1
agent_http_sampled: resb 1                ; this API request changed the sampler; restore after
ag_tc_passthru:     resb 1                ; this API request's tool calls go back to the caller
wm_str_buf:         resb 128
agent_fam_ptr:      resq 1
agent_temp_milli:   resd 1                ; sampling temperature x1000 (/temp)
ag_out_cb:          resq 1
ag_out_ctx:         resq 1
ag_tc_open_ptr:     resq 1
ag_tc_close_ptr:    resq 1
ag_tot_prompt_toks: resq 1
ag_tot_comp_toks:   resq 1
ag_final_tps10:     resq 1
ag_finish_reason:   resq 1
ag_tc_open_len:     resd 1
ag_tc_close_len:    resd 1
ag_tag_len:         resd 1
agent_tc_len:       resd 1
ag_tool_name_len:   resd 1
ag_arg_name_len:    resd 1
ag_arg_key_len:     resd 1
ag_arg_val_len:     resd 1
ag_arg_lang_len:    resd 1
ag_arg_open:        resd 1
ag_arg_code_len:    resd 1
ag_arg_find_len:    resd 1
ag_kv_cnt:          resd 1
web_ui_ram_len:     resd 1
ag_tag_buf:         resb 32
ag_tool_name:       resb 64
ag_arg_name:        resb 64
ag_arg_key:         resb 64
ag_arg_val:         resb 256
ag_arg_lang:        resb 16
ag_tmp_key:         resb 64
ag_kv_keys:         resb 16 * 32
ag_kv_vals:         resb 16 * 64
agent_input_buf:    resb 1024
app_last_err:       resb 128
app_tmp_meta:       resb 64
reserve_align 64
%include "os/tiny_c_state.inc"
reserve_align 4096
chat_log_buf:       resb (1<<20) * 2      ; CHAT_LOG_CAP entries (os/wm_split.inc)
chat_view_off:      resd 1                ; scrollback: 0 = live, nonzero = scrolled
chat_sb_line:       resd 1                ; scratch for wm_chat_render_view / replay
chat_sb_col:        resd 1
chat_sb_saved:      resd 1                ; scratch: anchor captured flag
chat_log_seq:       resq 1                ; monotonic count of chars pushed to chat_log_buf
chat_view_anchor:   resq 1                ; seq of first char on top visible scrolled line
reserve_align 4096
web_ui_ram_buf:     resb 65536
reserve_align 4096
app_meta:           resb 16 * 256
reserve_align 4096
app_tmp_code:       resb 32768
reserve_align 4096
app_tmp_data:       resb 32768
reserve_align 4096
app_src_pool:       resb 16 * 16384
reserve_align 4096
app_code_pool:      resb 16 * 32768
reserve_align 4096
app_data_pool:      resb 16 * 32768
reserve_align 4096
agent_tok_ids:      resd 16384
reserve_align 4096
agent_tc_buf:       resb 32768
reserve_align 4096
agent_tool_resp:    resb 16384
reserve_align 4096
ag_arg_code:        resb 16384
reserve_align 4096
ag_arg_find:        resb 4096
reserve_align 4096
ag_tmp_val:         resb 16384
%endif
