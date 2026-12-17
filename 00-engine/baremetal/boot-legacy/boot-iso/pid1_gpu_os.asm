; ============================================================================
; pid1_gpu_os.asm - Pure x86-64 NASM Zero-Userspace Linux PID 1 + Multi-Turn
;                   Interactive SM86 SASS GPU LLM Appliance v2 (GGUF + ASMBIN)
;
; Zero libc. Zero systemd. Zero bash. Zero busybox. Zero udev. Zero modprobe.
; Zero libcuda.so. Static x86-64 ELF built ONLY with nasm + ld.
;
; Dual-mode execution:
;   - When PID == 1 (booted from USB / UEFI ISO):
;       1. Mounts devtmpfs (/dev), proc (/proc), sysfs (/sys).
;       2. Opens /dev/console (with optional non-blocking /dev/ttyS0 mirror
;          for dual monitor+USB-keyboard and serial console support).
;       3. Loads USB HID keyboard, storage/ISO9660, and NVIDIA kernel modules
;          via SYS_finit_module in dependency order from /modules/base.list
;          (plus optional KMS fbdev stack when asmllm.fbdev=1).
;       4. Creates /dev/nvidiactl, /dev/nvidia0..7, and dynamic-major
;          /dev/nvidia-uvm from /proc/devices via SYS_mknodat.
;       5. Auto-discovers native .gguf (v2/v3) or .asmbin (v2) models strictly
;          read-only (MS_RDONLY) across initramfs / ISO9660 / USB media, with
;          interactive multi-model selection when >1 model is present.
;       6. Probes PCI-ordered GPU VRAM (12 GB RTX 3080 Ti / 24 GB RTX 3090),
;          enables FP16 KV-cache by default, auto-caps max_seq safely, and
;          uploads weights + SM86 SASS kernels into GDDR6X VRAM.
;       7. Runs multi-turn interactive chat with persistent FP16 KV-cache
;          (/bench, /clear, /stats, /think, /dmesg, /lspci, /lsmod, /mem,
;           /reboot, /poweroff).
;       8. Never exits PID 1: drops to safe diagnostic shell on no-GPU boot.
;
;   - When PID != 1 (standalone Linux executable for rig testing & benchmarks):
;       Runs interactive multi-turn chat or single-shot benchmark on --gpu N
;       (with optional --kv-fp32 and --sim-vram-mb N) without modifying mounts
;       or kernel modules, and with /reboot /poweroff guarded.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "nvrm_consts.inc"
%include "gguf_consts.inc"
%include "os_consts.inc"

; --- Engine & Shared Symbols (linked unmodified from 07-gpu-sass & shared) ---
extern g_ctx
extern g_gpu
extern g_gmod
extern kv_fp16
%ifdef SASS_SM120
extern pp_serial
%endif
extern gg_arch
extern gg_im_end
extern gg_newline
extern gg_weights_size
extern gg_encode_prompt
extern gpu_model_init
extern gpu_forward
extern gpu_prefill_batch
extern tok_build_chat_prompt
extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_mmap_file
extern sys_mmap_anon
extern sys_munmap
extern sys_write_all
extern sys_clock_ns
extern sys_exit_group
extern str_len
extern str_eq
extern parse_u64

; ============================================================================
; Read-only strings & constants
; ============================================================================
section .rodata

; CLI flags
opt_m:              db "-m", 0
opt_p:              db "-p", 0
opt_n:              db "-n", 0
opt_gpu:            db "--gpu", 0
opt_maxseq:         db "--max-seq", 0
opt_kv_fp16:        db "--kv-fp16", 0
opt_kv_fp32:        db "--kv-fp32", 0
opt_sim_vram:       db "--sim-vram-mb", 0
opt_raw:            db "--raw", 0
opt_think:          db "--think", 0
opt_tokens:         db "--tokens", 0
opt_serial:         db "--pp-serial", 0
opt_bench_pp:       db "--bench-pp", 0
opt_help:           db "-h", 0
opt_help2:          db "--help", 0

; Kernel cmdline option prefixes
cmd_fbdev_on:       db "asmllm.fbdev=1", 0
cmd_think_on:       db "asmllm.think=1", 0
cmd_kv_fp32_on:     db "asmllm.kv_fp32=1", 0
cmd_gpu_pfx:        db "asmllm.gpu=", 0
cmd_maxseq_pfx:     db "asmllm.max_seq=", 0
cmd_model_pfx:      db "asmllm.model=", 0
cmd_cons_ttys0:     db "console=ttyS0", 0
cmd_cons_tty0:      db "console=tty0", 0

; Filesystem paths & types
path_dev:           db "/dev", 0
path_proc:          db "/proc", 0
path_sys:           db "/sys", 0
path_mnt:           db "/mnt", 0
path_mnt_models:    db "/mnt/models", 0
fs_devtmpfs:        db "devtmpfs", 0
fs_proc:            db "proc", 0
fs_sysfs:           db "sysfs", 0
fs_iso9660:         db "iso9660", 0
fs_vfat:            db "vfat", 0
fs_exfat:           db "exfat", 0

path_console:       db "/dev/console", 0
path_tty0:          db "/dev/tty0", 0
path_ttys0:         db "/dev/ttyS0", 0
path_self_exe:      db "/proc/self/exe", 0
path_init_exe:      db "/init", 0
path_cmdline:       db "/proc/cmdline", 0
path_devices:       db "/proc/devices", 0
path_modules:       db "/proc/modules", 0
path_meminfo:       db "/proc/meminfo", 0
path_partitions:    db "/proc/partitions", 0
path_pci_dir:       db "/sys/bus/pci/devices", 0
path_nv_gpus_dir:   db "/proc/driver/nvidia/gpus", 0

path_mod_dir:       db "/modules/", 0
path_base_list:     db "/modules/base.list", 0
path_fbdev_list:    db "/modules/fbdev.list", 0

path_nvidiactl:     db "/dev/nvidiactl", 0
path_nv_modeset:    db "/dev/nvidia-modeset", 0
path_nvidia_uvm:    db "/dev/nvidia-uvm", 0
path_nvidia_pfx:    db "/dev/nvidia", 0
str_nvidia_uvm_tok: db "nvidia-uvm", 0

path_initrd_gguf:   db "/model.gguf", 0
path_initrd_model:  db "/model.asmbin", 0
path_mnt_gguf:      db "/mnt/model.gguf", 0
path_mnt_model1:    db "/mnt/model.asmbin", 0
path_dev_sr0:       db "/dev/sr0", 0
path_dev_sr1:       db "/dev/sr1", 0
path_dev_slash:     db "/dev/", 0
ext_gguf:           db ".gguf", 0
ext_asmbin:         db ".asmbin", 0

; GGUF read-only metadata pre-scanner tables
gg_widths:          db 1,1,2,2,4,4,4,1,0,0,8,8,8
gk_gen_arch:        db "general.architecture"
gk_gen_ftype:       db "general.file_type"
gk_blk_cnt:         db "block_count"
gk_emb_len:         db "embedding_length"
gk_ffn_len:         db "feed_forward_length"
gk_n_heads:         db "attention.head_count"
gk_n_kv:            db "attention.head_count_kv"
gk_key_len:         db "attention.key_length"
gk_ctx_len:         db "context_length"

; PCI sysfs subfiles
sub_vendor:         db "/vendor", 0
sub_device:         db "/device", 0
sub_class:          db "/class", 0
sub_info:           db "/information", 0
key_model:          db "Model:", 0
key_fw:             db "GPU Firmware:", 0
key_minor:          db "Device Minor:", 0
key_busloc:         db "Bus Location:", 0

; Fallback module list if /modules/base.list is absent
fb_mod_xhci_ren:    db "xhci-pci-renesas.ko", 0
fb_mod_xhci:        db "xhci-pci.ko", 0
fb_mod_hid:         db "hid.ko", 0
fb_mod_usbhid:      db "usbhid.ko", 0
fb_mod_hidgen:      db "hid-generic.ko", 0
fb_mod_libahci:     db "libahci.ko", 0
fb_mod_ahci:        db "ahci.ko", 0
fb_mod_usbstor:     db "usb-storage.ko", 0
fb_mod_uas:         db "uas.ko", 0
fb_mod_nls1:        db "nls_iso8859-1.ko", 0
fb_mod_isofs:       db "isofs.ko", 0
fb_mod_drm:         db "drm.ko", 0
fb_mod_nv:          db "nvidia.ko", 0
fb_mod_nvuvm:       db "nvidia-uvm.ko", 0
fb_nv_params:       db "NVreg_EnableGpuFirmware=1 NVreg_OpenRmEnableUnsupportedGpus=1", 0
str_empty:          db 0

align 8
fallback_mods:
    dq fb_mod_xhci_ren, str_empty
    dq fb_mod_xhci,     str_empty
    dq fb_mod_hid,      str_empty
    dq fb_mod_usbhid,   str_empty
    dq fb_mod_hidgen,   str_empty
    dq fb_mod_libahci,  str_empty
    dq fb_mod_ahci,     str_empty
    dq fb_mod_usbstor,  str_empty
    dq fb_mod_uas,      str_empty
    dq fb_mod_nls1,     str_empty
    dq fb_mod_isofs,    str_empty
    dq fb_mod_drm,      str_empty
    dq fb_mod_nv,       fb_nv_params
    dq fb_mod_nvuvm,    str_empty
    dq 0, 0

; Interactive commands
cmd_bench:          db "/bench", 0
cmd_clear:          db "/clear", 0
cmd_stats:          db "/stats", 0
cmd_think:          db "/think", 0
cmd_dmesg:          db "/dmesg", 0
cmd_lspci:          db "/lspci", 0
cmd_lsmod:          db "/lsmod", 0
cmd_mem:            db "/mem", 0
cmd_retry:          db "/retry", 0
cmd_help:           db "/help", 0
cmd_reboot:         db "/reboot", 0
cmd_poweroff:       db "/poweroff", 0
cmd_quit:           db "/quit", 0
cmd_exit:           db "/exit", 0

; ANSI color escapes (VT100 / Linux fbcon / serial safe)
ansi_clear:         db 27, "[2J", 27, "[H", 0
ansi_reset:         db 27, "[0m", 0
ansi_dim:           db 27, "[2m", 0
ansi_bold:          db 27, "[1m", 0
ansi_cyan:          db 27, "[1;36m", 0
ansi_green:         db 27, "[1;32m", 0
ansi_yellow:        db 27, "[1;33m", 0
ansi_white:         db 27, "[1;37m", 0

msg_usage:
    db "Usage: asm-llm-gpu-os -m <model.gguf|model.asmbin> [--gpu 0] [--max-seq N]", 10
    db "       [--kv-fp16|--kv-fp32] [--sim-vram-mb N] [-n 512] [-p prompt]", 10
    db "       [--think] [--raw] [--tokens] [--pp-serial] [--bench-pp N]", 10, 0

msg_banner_pid1:
    db 27, "[1;36m========================================================================", 10
    db "  asm-llm GPU OS v2  |  Pure x86-64 NASM PID 1 + Ampere SM86 SASS", 10
    db "  Native GGUF + ASMBIN | 0 libs / 0 CUDA / PID 1 | FP16 KV-Cache", 10
    db "========================================================================", 27, "[0m", 10, 0

msg_banner_cli:
    db 27, "[1;36m=== asm-llm GPU OS v2 (Standalone) | Pure NASM + SM86 SASS | 0 libs / 0 CUDA ===", 27, "[0m", 10, 0

msg_rdy_top:        db 27, "[1;36m========================================================================", 10, 0
msg_rdy_title:      db "  asm-llm GPU OS v2  |  ", 27, "[1;37m", 0
msg_rdy_kb:         db " KB static ELF  |  0 libs / 0 CUDA / ", 0
msg_rdy_pid1:       db "PID 1", 27, "[0m", 10, 0
msg_rdy_std:        db "Standalone", 27, "[0m", 10, 0
msg_rdy_sep:        db 27, "[1;36m------------------------------------------------------------------------", 27, "[0m", 10, 0
msg_rdy_gpu:        db "  ", 27, "[1;32mGPU:   ", 27, "[1;37m", 0
msg_rdy_lbr:        db " [", 0
msg_rdy_rbr:        db "]", 27, "[0m | ", 0
msg_rdy_vram_gsp:   db " MiB | GSP ", 0
msg_rdy_mod:        db "  ", 27, "[1;32mModel: ", 27, "[1;37m", 0
msg_rdy_lp:         db 27, "[0m (", 0
msg_rdy_comma:      db ", ", 0
msg_rdy_rp_pipe:    db " MiB) | ", 0
msg_rdy_L:          db "L / ", 0
msg_rdy_d:          db "d / ", 0
msg_rdy_q:          db "Q:", 0
msg_rdy_kv_nl:      db "KV", 10, 0
msg_rdy_eng:        db "  ", 27, "[1;32mKV:    ", 27, "[1;37m", 0
msg_rdy_qmds_sep:   db ") ", 27, "[0m| ", 0
msg_rdy_qmds_mid:   db " dec / ", 0
msg_rdy_qmds_end:   db " prefill QMDs | load ", 0
msg_rdy_bot:        db 27, "[1;36m========================================================================", 27, "[0m", 10, 0

str_fmt_gguf_q8:    db "GGUF Q8_0", 0
str_fmt_gguf_f16:   db "GGUF F16", 0
str_fmt_gguf_f32:   db "GGUF F32", 0
str_fmt_gguf:       db "GGUF", 0
str_fmt_asmbin:     db "ASMBIN v2", 0
str_kv_fp16:        db "FP16 (", 0
str_kv_fp32:        db "FP32 (", 0
str_kv_fp16_lbl:    db "FP16", 0
str_kv_fp32_lbl:    db "FP32", 0

msg_kernel:         db "[OK] Linux kernel ", 0
msg_pid1_mode:      db " | PID 1 userspace: 1 static NASM ELF (", 0
msg_pid1_bytes:     db " bytes)", 10, 0
msg_vfs_ok:         db "[OK] Mounted /dev (devtmpfs), /proc (proc), /sys (sysfs)", 10, 0
msg_disp_efifb:     db "[OK] Display mode: preserved UEFI efifb console (zero modeset flicker)", 10, 0
msg_disp_kms:       db "[OK] Display mode: NVIDIA KMS fbdev (nvidia-modeset + nvidia-drm fbdev=1)", 10, 0
msg_serial_ok:      db "[OK] Dual console active: /dev/console + /dev/ttyS0 mirror", 10, 0
msg_kmod_ok:        db "[OK] finit_module: ", 0
msg_kmod_exist:     db "[OK] built-in/loaded: ", 0
msg_kmod_warn:      db "[WARN] finit_module ", 0
msg_err_eq:         db " err=-", 0
msg_uvm_ok:         db "[OK] /dev/nvidia-uvm created (major=", 0
msg_uvm_end:        db ", minor=0)", 10, 0
msg_uvm_miss:       db "[WARN] nvidia-uvm not found in /proc/devices (no GPU or module absent)", 10, 0
msg_dev_ok:         db "[OK] NVIDIA device nodes ready (/dev/nvidiactl, /dev/nvidia0..7)", 10, 0

msg_model_scan:     db "[..] Scanning for .gguf / .asmbin models (initramfs / USB / ISO9660 RO)...", 10, 0
msg_model_found:    db "[OK] Model ready: ", 0
msg_model_from:     db " via ", 0
msg_model_mib1:     db " (", 0
msg_model_mib_b:    db " MiB, ", 0
msg_model_bytes:    db " B, ", 0
msg_model_ver_v:    db " v", 0
msg_model_mib2:     db ")", 10, 0
msg_model_none:     db "[WARN] No valid .gguf or .asmbin model found on initramfs or boot media.", 10, 0
msg_model_bad:      db "[FAIL] Invalid model header (expected GGUF v2/v3 or ASMBIN v2).", 10, 0

msg_menu_hdr:       db 10, 27, "[1;36m[OK] Multiple models found on boot media:", 27, "[0m", 10, 0
msg_menu_item1:     db "  [", 0
msg_menu_item2:     db "] ", 0
msg_menu_prompt:    db 27, "[1;33mSelect model [1-", 0
msg_menu_prompt2:   db "] (Enter for 1): ", 27, "[0m", 0
msg_menu_invalid:   db "[WARN] Invalid selection. Enter a number from the list.", 10, 0

msg_gpu_info:       db "[OK] GPU ", 0
msg_gpu_colon:      db ": ", 0
msg_gpu_vram:       db " | VRAM: ", 0
msg_gpu_mib:        db " MiB | GSP: ", 0
msg_gpu_bar1:       db " | BAR1: ", 0
msg_mib_nl:         db " MiB", 10, 0
msg_gpu_unknown:    db "NVIDIA Ampere GPU", 0
msg_fw_unknown:     db "GSP-RM", 0
msg_sim_vram:       db "[INFO] Simulating VRAM limit: ", 0
msg_sim_vram2:      db " MiB (physical: ", 0
msg_sim_vram3:      db " MiB)", 10, 0
msg_cap_seq:        db "[OK] Smart KV budget: max_seq=", 0
msg_cap_seq_kv:     db " (KV=", 0
msg_cap_seq_vram:   db ", eff_vram=", 0
msg_cap_seq_wt:     db " MiB, weights=", 0
msg_cap_seq2:       db " MiB)", 10, 0

msg_load_ok:        db "[OK] Model loaded to GDDR6X VRAM | ", 0
msg_load_qmds:      db " decode QMDs, ", 0
msg_load_bpq:       db " prefill QMDs (", 0
msg_ms_end:         db " ms)", 10, 0
msg_ms_nl:          db " ms", 10, 0
msg_boot_ready:     db "[OK] Boot-to-prompt ready in ", 0
msg_load_err:       db "[FAIL] gpu_model_init failed: err=-", 0
msg_rm_err:         db " rmStatus=", 0
msg_no_gpu:         db "[INFO] No NVIDIA GPU detected on PCIe bus (expected in QEMU without passthrough).", 10, 0

msg_chat_help:
    db 27, "[2mCommands: /bench  /clear  /stats  /think  /dmesg  /lspci  /lsmod  /mem  /reboot  /poweroff", 27, "[0m", 10, 0
msg_cli_help:
    db 27, "[2mCommands: /bench  /clear  /stats  /think  /dmesg  /lspci  /lsmod  /mem  /quit", 27, "[0m", 10, 0
msg_diag_banner:
    db 10, "--- Safe PID 1 Diagnostic Console (kernel will not panic) ---", 10
    db "Commands: /dmesg  /lspci  /lsmod  /mem  /retry  /help  /reboot  /poweroff", 10, 0

msg_you_p1:         db 10, 27, "[1;33mYou [kv=", 0
msg_you_p2:         db "/", 0
msg_you_p3:         db "]> ", 27, "[0m", 0
msg_asst:           db 27, "[1;36mAssistant> ", 27, "[0m", 0
msg_diag_prompt:    db 10, "diag> ", 0

msg_footer_pp:      db 10, 27, "[2m[prefill: ", 0
msg_footer_at:      db " tok @ ", 0
msg_footer_dec:     db " tok/s | decode: ", 0
msg_footer_kv:      db " tok/s | kv: ", 0
msg_footer_end:     db "]", 27, "[0m", 10, 0

msg_bench_hdr:      db 10, 27, "[1;36m--- Live GPU Benchmark (pp128 + tg64 | KV=", 0
msg_bench_hdr2:     db ") ---", 27, "[0m", 10, 0
msg_bench_pp:       db "  Prefill (pp128): ", 0
msg_bench_tg:       db "  Decode  (tg64):  ", 0
msg_bench_done:     db "[OK] Benchmark complete (KV-cache reset to 0).", 10, 0
msg_bench_short:    db "[WARN] max_seq too small for built-in benchmark (need >= 256).", 10, 0

msg_cleared:        db "[OK] KV-cache cleared (kv_pos = 0).", 10, 0
msg_think_on:       db "[OK] Qwen3 thinking mode: ON", 10, 0
msg_think_off:      db "[OK] Qwen3 thinking mode: OFF", 10, 0
msg_ctx_full:       db "[WARN] Context limit reached. Type /clear to reset KV-cache.", 10, 0
msg_os_ctx_full:    db "[FAIL] Prompt exceeds context limit (--max-seq).", 10, 0
msg_pref_err:       db "[FAIL] GPU prefill rejected (invalid token or sequence length).", 10, 0
msg_no_exit_pid1:   db "[INFO] Cannot exit PID 1. Use /reboot or /poweroff.", 10, 0
msg_not_pid1_reb:   db "[GUARD] Not running as PID 1; skipping host reboot/poweroff and exiting.", 10, 0
msg_rebooting:      db "[..] Syncing filesystems and rebooting...", 10, 0
msg_powering_off:   db "[..] Syncing filesystems and powering off...", 10, 0
msg_unknown_cmd:    db "[WARN] Unknown command. Type /help for available commands.", 10, 0

msg_stats_hdr:      db "--- asm-llm GPU OS v2 Stats ---", 10, 0
msg_stats_gpu:      db "  GPU:        ", 0
msg_stats_mod:      db "  Model:      ", 0
msg_stats_kv:       db "  KV-cache:   ", 0
msg_stats_turns:    db " tokens (", 0
msg_stats_turns2:   db " turns) | think=", 0
msg_stats_last_pp:  db "  Last pp:    ", 0
msg_stats_last_dec: db "  Last dec:   ", 0
msg_stats_tot_dec:  db "  Total dec:  ", 0
msg_stats_in:       db " tok in ", 0
msg_stats_ms:       db " ms (", 0
msg_stats_tps:      db " tok/s)", 10, 0
msg_stats_bin:      db "  Userspace:  Pure x86-64 NASM + SM86 SASS (0 libs, 0 CUDA, ", 0
msg_stats_bin_end:  db " KB static ELF)", 10, 0

msg_lspci_hdr:      db "--- PCI Devices (/sys/bus/pci/devices) ---", 10, 0
msg_lsmod_hdr:      db "--- Loaded Kernel Modules (/proc/modules) ---", 10, 0
msg_dmesg_hdr:      db "--- Kernel Ring Buffer (dmesg) ---", 10, 0
msg_mem_hdr:        db "--- Memory (/proc/meminfo) ---", 10, 0
msg_pci_class:      db "  class=", 0
msg_on:             db "ON", 10, 0
msg_off:            db "OFF", 10, 0

; One-shot benchmark messages (compatible with 07-gpu-sass)
msg_prompt_tok:     db "[..] Prompt tokens: ", 0
msg_sep:            db 10, "--- Output ---", 10, 0
msg_os_stats1:      db 10, "--- Perf (Pure NASM + SM86 SASS, 0 libs, 0 CUDA) ---", 10, "Prefill: ", 0
msg_os_dec_hdr:     db "Decode:  ", 0
msg_tok_hdr:        db "Gen token IDs: ", 0

msg_ts_l:           db "[", 0
msg_ts_r:           db " ms] ", 0
msg_colon:          db ":", 0
msg_sp:             db " ", 0
msg_sp2:            db "  ", 0
msg_nl:             db 10, 0
msg_0x:             db "0x", 0
hex_chars:          db "0123456789abcdef"

align 8
d_1e6:              dq 1000000.0
d_1e9:              dq 1000000000.0
d_100:              dq 100.0
d_half:             dq 0.5

; ============================================================================
; Uninitialized BSS state
; ============================================================================
section .bss
alignb 8
g_is_pid1:          resq 1
g_t_boot_0:         resq 1
g_serial_fd:        resq 1              ; -1 if disabled, else fd for /dev/ttyS0 mirror
g_gpu_ready:        resq 1
g_bin_size:         resq 1

; Runtime configuration
cfg_model:          resq 1
cfg_prompt:         resq 1
cfg_max_gen:        resq 1
cfg_gpu_idx:        resq 1
cfg_max_seq:        resq 1
cfg_max_seq_set:    resq 1              ; 1 if user explicitly set --max-seq
cfg_sim_vram_mb:    resq 1              ; standalone-only VRAM simulation (MiB)
cfg_raw:            resq 1
cfg_think:          resq 1
cfg_print_toks:     resq 1
cfg_pp_serial:      resq 1
cfg_bench_pp:       resq 1
cfg_fbdev_kms:      resq 1

; Multi-turn KV-cache & performance counters
g_kv_pos:           resq 1
g_turns:            resq 1
g_last_pref_tok:    resq 1
g_last_pref_ns:     resq 1
g_last_dec_tok:     resq 1
g_last_dec_ns:      resq 1
g_total_dec_tok:    resq 1
g_total_dec_ns:     resq 1
g_gpu_vram_mib:     resq 1
g_eff_vram_mib:     resq 1
g_model_size:       resq 1
g_model_fmt:        resq 1              ; MODEL_FMT_ASMBIN or MODEL_FMT_GGUF
g_model_ver:        resq 1              ; GGUF v2/v3 or ASMBIN v2
g_load_ns:          resq 1

; Pre-scanned model metadata (populated cleanly before gpu_model_init)
g_meta_arch:        resq 1
g_meta_n_layers:    resq 1
g_meta_dim:         resq 1
g_meta_hidden_dim:  resq 1
g_meta_n_heads:     resq 1
g_meta_n_kv_heads:  resq 1
g_meta_head_dim:    resq 1
g_meta_ctx_len:     resq 1
g_meta_ftype:       resq 1
g_meta_weights:     resq 1

; Multi-model discovery candidate table
g_cand_count:       resq 1
g_cand_sizes:       resq MAX_CAND_MODELS
g_cand_fmts:        resq MAX_CAND_MODELS
g_cand_vers:        resq MAX_CAND_MODELS
g_cand_paths:       resb MAX_CAND_MODELS * CAND_PATH_STRIDE

; String & I/O buffers
alignb 16
g_model_path_buf:   resb 256
g_model_dev_buf:    resb 64
g_model_fs_buf:     resb 32
g_gpu_name_buf:     resb 128
g_gpu_fw_buf:       resb 64
g_gpu_bus_buf:      resb 64
g_cmdline_buf:      resb 4096
g_input_buf:        resb 4096
g_line_tmp:         resb 512
g_path_tmp:         resb 256
g_path_tmp2:        resb 256
g_read_small:       resb 128
g_utsname:          resb 512
g_hdr_buf:          resb 128
g_stat_buf:         resb STAT_SIZE
g_probe_cards:      resb CARDINFO_SIZE * 64
g_probe_tmp:        resb 256
g_dents_buf:        resb 8192
g_scan_dents:       resb 8192
g_part_buf:         resb 16384
g_io_buf:           resb 65536

; ============================================================================
; Code
; ============================================================================
section .text
global _start

; ----------------------------------------------------------------------------
; Console Output Layer (writes to fd 1 + mirrors to g_serial_fd if active)
; ----------------------------------------------------------------------------

; con_write(rdi = buf, rsi = len)
con_write:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    test    r13, r13
    jz      .done

    mov     edi, 1
    mov     rsi, r12
    mov     rdx, r13
    call    sys_write_all

    mov     rbx, [rel g_serial_fd]
    test    rbx, rbx
    js      .done

    ; Best-effort non-blocking mirror write to /dev/ttyS0
    mov     r8, r12
    mov     r9, r13
.ser_lp:
    test    r9, r9
    jz      .done
    mov     edi, ebx
    mov     rsi, r8
    mov     rdx, r9
    mov     eax, SYS_write
    syscall
    cmp     rax, ERR_EINTR
    je      .ser_lp
    cmp     rax, ERR_EAGAIN
    je      .done                       ; UART TX buffer full -> never hang real PC
    test    rax, rax
    jle     .ser_disable                ; real error -> disable serial mirror
    add     r8, rax
    sub     r9, rax
    jmp     .ser_lp
.ser_disable:
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
    mov     qword [rel g_serial_fd], -1
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; con_cstr(rdi = nul-terminated string)
con_cstr:
    push    rbx
    mov     rbx, rdi
    call    str_len
    mov     rdi, rbx
    mov     rsi, rax
    call    con_write
    pop     rbx
    ret

; con_u64(rdi = val)
con_u64:
    sub     rsp, 40                     ; 16B aligned after call
    mov     rax, rdi
    lea     rcx, [rsp + 32]
    mov     r8, rcx
    mov     r9d, 10
    test    rax, rax
    jnz     .lp
    dec     rcx
    mov     byte [rcx], '0'
    jmp     .emit
.lp:
    xor     edx, edx
    div     r9
    add     dl, '0'
    dec     rcx
    mov     [rcx], dl
    test    rax, rax
    jnz     .lp
.emit:
    mov     rdi, rcx
    mov     rsi, r8
    sub     rsi, rcx
    call    con_write
    add     rsp, 40
    ret

; con_hex64(rdi = val)
con_hex64:
    push    rbx
    sub     rsp, 32
    mov     rbx, rdi
    lea     rdi, [rel msg_0x]
    call    con_cstr
    lea     r8, [rel hex_chars]
    mov     rcx, 16
    lea     rdi, [rsp]
.lp:
    rol     rbx, 4
    mov     eax, ebx
    and     eax, 0xf
    mov     al, [r8 + rax]
    mov     [rdi], al
    inc     rdi
    dec     rcx
    jnz     .lp
    mov     rdi, rsp
    mov     rsi, 16
    call    con_write
    add     rsp, 32
    pop     rbx
    ret

; con_f64_2dp(xmm0 = val)
con_f64_2dp:
    push    rbx
    sub     rsp, 32
    vmulsd  xmm0, xmm0, [rel d_100]
    vaddsd  xmm0, xmm0, [rel d_half]
    vcvttsd2si rax, xmm0
    test    rax, rax
    jns     .pos
    xor     eax, eax
.pos:
    xor     edx, edx
    mov     rcx, 100
    div     rcx
    mov     rbx, rdx                    ; frac 0..99
    mov     rdi, rax
    call    con_u64
    mov     byte [rsp], '.'
    mov     rax, rbx
    xor     edx, edx
    mov     rcx, 10
    div     rcx
    add     al, '0'
    add     dl, '0'
    mov     [rsp + 1], al
    mov     [rsp + 2], dl
    mov     rdi, rsp
    mov     rsi, 3
    call    con_write
    add     rsp, 32
    pop     rbx
    ret

; con_write_tok(edi = token_id) -> writes UTF-8 token bytes to console + serial mirror
con_write_tok:
    lea     rax, [rel g_ctx]
    mov     edi, edi
    cmp     rdi, [rax + CTX_VOCAB_SIZE]
    jae     .ret
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rdi*4]
    mov     r8d, [rcx + rdi*4 + 4]
    sub     r8, rdx
    jz      .ret
    mov     rsi, [rax + CTX_TOK_BYTES_PTR]
    add     rsi, rdx
    mov     rdi, rsi
    mov     rsi, r8
    jmp     con_write
.ret:
    ret

; log_ts() -> prints "[NNNN ms] " when in PID 1 mode
log_ts:
    cmp     qword [rel g_is_pid1], 0
    je      .ret
    push    rbx
    call    sys_clock_ns
    sub     rax, [rel g_t_boot_0]
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx
    mov     rbx, rax
    lea     rdi, [rel msg_ts_l]
    call    con_cstr
    mov     rdi, rbx
    call    con_u64
    lea     rdi, [rel msg_ts_r]
    call    con_cstr
    pop     rbx
.ret:
    ret

; ----------------------------------------------------------------------------
; String & System Utility Helpers
; ----------------------------------------------------------------------------

; str_starts_with(rdi = str, rsi = prefix) -> eax = 1 if match, else 0
str_starts_with:
.lp:
    movzx   eax, byte [rsi]
    test    al, al
    jz      .yes
    cmp     al, [rdi]
    jne     .no
    inc     rdi
    inc     rsi
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; str_copy(rdi = dst, rsi = src, rdx = max_bytes) -> rax = copied len (excl NUL)
str_copy:
    xor     ecx, ecx
    dec     rdx
    js      .done
.lp:
    cmp     rcx, rdx
    jae     .term
    movzx   eax, byte [rsi + rcx]
    test    al, al
    jz      .term
    mov     [rdi + rcx], al
    inc     rcx
    jmp     .lp
.term:
    mov     byte [rdi + rcx], 0
.done:
    mov     rax, rcx
    ret

; str_cat(rdi = dst, rsi = src, rdx = total_max)
str_cat:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    call    str_len
    cmp     rax, r13
    jae     .done
    lea     rdi, [rbx + rax]
    mov     rsi, r12
    mov     rdx, r13
    sub     rdx, rax
    call    str_copy
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; str_contains(rdi = haystack, rsi = needle) -> rax = ptr to match or 0
str_contains:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
.outer:
    cmp     byte [rbx], 0
    je      .not_found
    mov     rdi, rbx
    mov     rsi, r12
    call    str_starts_with
    test    eax, eax
    jnz     .found
    inc     rbx
    jmp     .outer
.found:
    mov     rax, rbx
    pop     r12
    pop     rbx
    ret
.not_found:
    xor     eax, eax
    pop     r12
    pop     rbx
    ret

; str_ends_with_ci(rdi = str, rsi = suffix_lower) -> eax = 1 if match, else 0
str_ends_with_ci:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    call    str_len
    mov     r13, rax                    ; len(str)
    mov     rdi, r12
    call    str_len                     ; rax = len(suffix)
    cmp     r13, rax
    jb      .no
    sub     r13, rax
    lea     rdi, [rbx + r13]            ; tail of str
    mov     rsi, r12
    mov     rcx, rax
.lp:
    test    rcx, rcx
    jz      .yes
    movzx   eax, byte [rdi]
    cmp     al, 'A'
    jb      .no_fold
    cmp     al, 'Z'
    ja      .no_fold
    or      al, 0x20
.no_fold:
    cmp     al, [rsi]
    jne     .no
    inc     rdi
    inc     rsi
    dec     rcx
    jmp     .lp
.yes:
    mov     eax, 1
    pop     r13
    pop     r12
    pop     rbx
    ret
.no:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret

; str_basename(rdi = path) -> rax = pointer to filename component
str_basename:
    mov     rax, rdi
.lp:
    movzx   ecx, byte [rdi]
    test    cl, cl
    jz      .done
    inc     rdi
    cmp     cl, '/'
    jne     .lp
    cmp     byte [rdi], 0
    je      .lp
    mov     rax, rdi
    jmp     .lp
.done:
    ret

; mem_eq_slice(rdi = a, rsi = b, rcx = len) -> eax = 1 if equal, 0 otherwise
mem_eq_slice:
    test    rcx, rcx
    jz      .yes
    repe    cmpsb
    je      .yes
    xor     eax, eax
    ret
.yes:
    mov     eax, 1
    ret

; get_model_fmt_cstr() -> rax = human-readable format string ("GGUF Q8_0", "ASMBIN v2", etc.)
get_model_fmt_cstr:
    cmp     qword [rel g_model_fmt], MODEL_FMT_ASMBIN
    je      .is_asm
    mov     rax, [rel g_meta_ftype]
    cmp     rax, 7
    je      .is_q8
    cmp     rax, 1
    je      .is_f16
    test    rax, rax
    jz      .is_f32
    lea     rax, [rel str_fmt_gguf]
    ret
.is_q8:
    lea     rax, [rel str_fmt_gguf_q8]
    ret
.is_f16:
    lea     rax, [rel str_fmt_gguf_f16]
    ret
.is_f32:
    lea     rax, [rel str_fmt_gguf_f32]
    ret
.is_asm:
    lea     rax, [rel str_fmt_asmbin]
    ret

; query_self_binary_size() - Populates g_bin_size via /proc/self/exe (fallback /init)
query_self_binary_size:
    push    rbx
    lea     rdi, [rel path_self_exe]
    call    sys_openat_ro
    test    rax, rax
    jns     .got_fd
    lea     rdi, [rel path_init_exe]
    call    sys_openat_ro
    test    rax, rax
    js      .done
.got_fd:
    mov     rbx, rax
    mov     rdi, rbx
    lea     rsi, [rel g_stat_buf]
    call    sys_fstat
    test    rax, rax
    js      .close
    mov     rax, [rel g_stat_buf + STAT_ST_SIZE]
    mov     [rel g_bin_size], rax
.close:
    mov     rdi, rbx
    call    sys_close
.done:
    pop     rbx
    ret

; read_file_to_buf(rdi = path, rsi = buf, rdx = max_bytes) -> rax = bytes read (NUL-term) or <0
read_file_to_buf:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rsi
    mov     r13, rdx
    dec     r13                         ; leave room for NUL
    call    sys_openat_ro
    test    rax, rax
    js      .err
    mov     rbx, rax                    ; fd
    xor     r14d, r14d                  ; total read
.rd_lp:
    cmp     r14, r13
    jae     .close_ok
    mov     edi, ebx
    lea     rsi, [r12 + r14]
    mov     rdx, r13
    sub     rdx, r14
    mov     eax, SYS_read
    syscall
    cmp     rax, ERR_EINTR
    je      .rd_lp
    test    rax, rax
    jle     .close_ok
    add     r14, rax
    jmp     .rd_lp
.close_ok:
    mov     byte [r12 + r14], 0
    mov     rdi, rbx
    call    sys_close
    mov     rax, r14
    jmp     .ret
.err:
    mov     byte [r12], 0
.ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; sleep_ms(rdi = milliseconds)
sleep_ms:
    sub     rsp, 24                     ; struct timespec + align
    mov     rax, rdi
    xor     edx, edx
    mov     rcx, 1000
    div     rcx                         ; rax = sec, rdx = rem ms
    mov     [rsp], rax
    imul    rdx, rdx, 1000000
    mov     [rsp + 8], rdx
    mov     rdi, rsp
    xor     esi, esi
    mov     eax, SYS_nanosleep
    syscall
    add     rsp, 24
    ret

; makedev_linux(rdi = major, rsi = minor) -> rax = dev_t
makedev_linux:
    mov     rax, rsi
    and     rax, 0xff                   ; minor & 0xff
    mov     rcx, rdi
    and     rcx, 0xfff
    shl     rcx, 8
    or      rax, rcx                    ; | ((major & 0xfff) << 8)
    mov     rcx, rsi
    and     rcx, ~0xff
    shl     rcx, 12
    or      rax, rcx                    ; | ((minor & ~0xff) << 12)
    mov     rcx, rdi
    and     rcx, ~0xfff
    shl     rcx, 32
    or      rax, rcx                    ; | ((major & ~0xfff) << 32)
    ret

; configure_tty(edi = fd, esi = disable_isig) -> eax = 0 on success, <0 on error
configure_tty:
    push    rbx
    push    r12
    sub     rsp, 40                     ; 36B kernel termios + align
    mov     ebx, edi
    mov     r12d, esi
    mov     edi, ebx
    mov     esi, TCGETS
    mov     rdx, rsp
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .done

    or      dword [rsp + TERMIOS_IFLAG], ICRNL
    or      dword [rsp + TERMIOS_OFLAG], (OPOST | ONLCR)
    or      dword [rsp + TERMIOS_LFLAG], (ICANON | ECHO | ECHOE | ECHOK)
    test    r12d, r12d
    jz      .keep_isig
    and     dword [rsp + TERMIOS_LFLAG], ~ISIG
.keep_isig:
    mov     edi, ebx
    mov     esi, TCSETS
    mov     rdx, rsp
    mov     eax, SYS_ioctl
    syscall
.done:
    add     rsp, 40
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Interactive Dual-Console Line Reader (fd 0 + optional g_serial_fd via poll)
; con_read_line(rdi = buf, rsi = max_len) -> rax = line_len (>=0), or -1 on EOF
; ----------------------------------------------------------------------------
con_read_line:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 32                     ; pollfd[2] (16B) + char buf + align
    mov     r12, rdi                    ; dst buf
    lea     r13, [rsi - 1]              ; max chars (reserve NUL)
    xor     r14d, r14d                  ; cur len

    ; Fast path when no serial mirror: read 1 byte at a time from fd 0
    cmp     qword [rel g_serial_fd], 0
    jl      .fd0_only_lp

.poll_lp:
    mov     rbx, [rel g_serial_fd]
    test    rbx, rbx
    js      .fd0_only_lp

    mov     dword [rsp + 0], 0          ; pollfd[0].fd = 0
    mov     word  [rsp + 4], POLLIN
    mov     word  [rsp + 6], 0
    mov     dword [rsp + 8], ebx        ; pollfd[1].fd = g_serial_fd
    mov     word  [rsp + 12], POLLIN
    mov     word  [rsp + 14], 0

    mov     rdi, rsp
    mov     esi, 2
    mov     edx, -1                     ; infinite timeout
    mov     eax, SYS_poll
    syscall
    cmp     rax, ERR_EINTR
    je      .poll_lp
    test    rax, rax
    jle     .poll_lp

    ; Check serial errors first so we never spin on absent UART
    movzx   eax, word [rsp + 14]
    test    eax, (POLLERR | POLLHUP | POLLNVAL)
    jz      .chk_fd0_poll
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
    mov     qword [rel g_serial_fd], -1
    jmp     .chk_fd0_poll

.chk_fd0_poll:
    movzx   eax, word [rsp + 6]
    test    eax, POLLIN
    jz      .chk_ser_poll
    mov     ebp, 0                      ; read from fd 0
    jmp     .drain_one

.chk_ser_poll:
    cmp     qword [rel g_serial_fd], 0
    jl      .poll_lp
    movzx   eax, word [rsp + 14]
    test    eax, POLLIN
    jz      .poll_lp
    mov     ebp, [rel g_serial_fd]      ; read from serial fd

.drain_one:
    mov     edi, ebp
    lea     rsi, [rsp + 24]
    mov     edx, 1
    mov     eax, SYS_read
    syscall
    cmp     rax, ERR_EINTR
    je      .drain_one
    cmp     rax, ERR_EAGAIN
    je      .poll_lp
    test    rax, rax
    js      .drain_err
    jz      .drain_eof
    movzx   eax, byte [rsp + 24]
    cmp     al, 10                      ; '\n'
    je      .finish_line
    cmp     al, 13                      ; '\r'
    je      .finish_line
    cmp     r14, r13
    jae     .drain_one
    mov     [r12 + r14], al
    inc     r14
    jmp     .drain_one

.drain_err:
    cmp     ebp, 0
    je      .eof_or_sleep
    mov     edi, ebp
    mov     eax, SYS_close
    syscall
    mov     qword [rel g_serial_fd], -1
    jmp     .poll_lp

.drain_eof:
    cmp     ebp, 0
    jne     .poll_lp
    jmp     .eof_or_sleep

.fd0_only_lp:
    mov     edi, 0
    lea     rsi, [rsp + 24]
    mov     edx, 1
    mov     eax, SYS_read
    syscall
    cmp     rax, ERR_EINTR
    je      .fd0_only_lp
    test    rax, rax
    jle     .eof_or_sleep
    movzx   eax, byte [rsp + 24]
    cmp     al, 10                      ; '\n'
    je      .finish_line
    cmp     al, 13                      ; '\r'
    je      .fd0_only_lp
    cmp     r14, r13
    jae     .fd0_only_lp
    mov     [r12 + r14], al
    inc     r14
    jmp     .fd0_only_lp

.eof_or_sleep:
    test    r14, r14
    jnz     .finish_line
    cmp     qword [rel g_is_pid1], 0
    je      .ret_eof
    ; Never exit PID 1 on EOF
    mov     rdi, 100
    call    sleep_ms
    jmp     .fd0_only_lp

.finish_line:
    ; Strip trailing spaces/CR
.trim_lp:
    test    r14, r14
    jz      .term
    movzx   eax, byte [r12 + r14 - 1]
    cmp     al, 13
    je      .trim_dec
    cmp     al, 10
    je      .trim_dec
    jmp     .term
.trim_dec:
    dec     r14
    jmp     .trim_lp
.term:
    mov     byte [r12 + r14], 0
    mov     rax, r14
    jmp     .ret
.ret_eof:
    mov     byte [r12], 0
    mov     rax, -1
.ret:
    add     rsp, 32
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; PID 1 Mount, Console, Cmdline, Module Loader, Devnodes & Model Discovery
; ----------------------------------------------------------------------------

; mount_vfs(rdi = target, rsi = fstype)
mount_vfs:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
    ; mkdirat(AT_FDCWD, target, 0755)
    mov     rdi, AT_FDCWD
    mov     rsi, rbx
    mov     edx, MODE_DIR_0755
    mov     eax, SYS_mkdirat
    syscall
    ; mount(fstype, target, fstype, 0, NULL)
    mov     rdi, r12
    mov     rsi, rbx
    mov     rdx, r12
    xor     r10d, r10d
    xor     r8d, r8d
    mov     eax, SYS_mount
    syscall
    pop     r12
    pop     rbx
    ret

; setup_console() - Opens /dev/console for fds 0/1/2 + optional /dev/ttyS0 mirror
setup_console:
    push    rbx
    ; Create new session
    mov     eax, SYS_setsid
    syscall

    ; Open /dev/console, fallback /dev/tty0, fallback /dev/ttyS0
    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_console]
    mov     edx, O_RDWR
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    jns     .got_con

    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_tty0]
    mov     edx, O_RDWR
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    jns     .got_con

    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_ttys0]
    mov     edx, O_RDWR
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .con_done

.got_con:
    mov     rbx, rax
    mov     edi, ebx
    mov     esi, TIOCSCTTY
    xor     edx, edx
    mov     eax, SYS_ioctl
    syscall

    mov     edi, ebx
    xor     esi, esi
    mov     eax, SYS_dup2
    syscall
    mov     edi, ebx
    mov     esi, 1
    mov     eax, SYS_dup2
    syscall
    mov     edi, ebx
    mov     esi, 2
    mov     eax, SYS_dup2
    syscall
    cmp     rbx, 2
    jbe     .cfg_fd0
    mov     rdi, rbx
    call    sys_close

.cfg_fd0:
    xor     edi, edi
    mov     esi, 1                      ; disable ISIG in PID 1
    call    configure_tty

    ; Read /proc/cmdline early to check whether /dev/console is already ttyS0
    lea     rdi, [rel path_cmdline]
    lea     rsi, [rel g_cmdline_buf]
    mov     rdx, 4096
    call    read_file_to_buf

    ; Check if console=ttyS0 appears AFTER console=tty0 (or without console=tty0)
    lea     rdi, [rel g_cmdline_buf]
    lea     rsi, [rel cmd_cons_ttys0]
    call    str_contains
    mov     rbx, rax                    ; ptr to console=ttyS0 (or 0)
    lea     rdi, [rel g_cmdline_buf]
    lea     rsi, [rel cmd_cons_tty0]
    call    str_contains                ; rax = ptr to console=tty0 (or 0)
    ; If ttyS0 is active AND (no tty0 OR ttyS0 appears after tty0), /dev/console IS ttyS0 -> no mirror needed
    test    rbx, rbx
    jz      .try_serial_mirror
    test    rax, rax
    jz      .con_done
    cmp     rbx, rax
    ja      .con_done

.try_serial_mirror:
    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_ttys0]
    mov     edx, O_RDWR_NOCTTY_NONBLOCK
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .con_done
    mov     rbx, rax
    mov     edi, ebx
    mov     esi, 1
    call    configure_tty
    test    rax, rax
    js      .close_ser
    mov     [rel g_serial_fd], rbx
    jmp     .con_done
.close_ser:
    mov     rdi, rbx
    call    sys_close
.con_done:
    pop     rbx
    ret

; parse_proc_cmdline() - Parses asmllm.* parameters from g_cmdline_buf
parse_proc_cmdline:
    push    rbx
    push    r12
    lea     rbx, [rel g_cmdline_buf]
.tok_lp:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .done
    cmp     al, ' '
    je      .skip_ws
    cmp     al, 10
    je      .skip_ws
    cmp     al, 9
    je      .skip_ws

    ; Find end of token -> r12
    mov     r12, rbx
.end_lp:
    movzx   eax, byte [r12]
    test    al, al
    jz      .have_tok
    cmp     al, ' '
    je      .have_tok
    cmp     al, 10
    je      .have_tok
    cmp     al, 9
    je      .have_tok
    inc     r12
    jmp     .end_lp

.have_tok:
    ; Temporarily NUL-terminate token (save byte on stack)
    movzx   eax, byte [r12]
    push    rax
    mov     byte [r12], 0

    mov     rdi, rbx
    lea     rsi, [rel cmd_fbdev_on]
    call    str_eq
    test    eax, eax
    jz      .chk_think
    mov     qword [rel cfg_fbdev_kms], 1
    jmp     .next_tok

.chk_think:
    mov     rdi, rbx
    lea     rsi, [rel cmd_think_on]
    call    str_eq
    test    eax, eax
    jz      .chk_kv32
    mov     qword [rel cfg_think], 1
    jmp     .next_tok

.chk_kv32:
    mov     rdi, rbx
    lea     rsi, [rel cmd_kv_fp32_on]
    call    str_eq
    test    eax, eax
    jz      .chk_gpu
    mov     dword [rel kv_fp16], 0
    jmp     .next_tok

.chk_gpu:
    mov     rdi, rbx
    lea     rsi, [rel cmd_gpu_pfx]
    call    str_starts_with
    test    eax, eax
    jz      .chk_maxseq
    lea     rdi, [rbx + 11]
    call    parse_u64
    mov     [rel cfg_gpu_idx], rax
    jmp     .next_tok

.chk_maxseq:
    mov     rdi, rbx
    lea     rsi, [rel cmd_maxseq_pfx]
    call    str_starts_with
    test    eax, eax
    jz      .chk_model
    lea     rdi, [rbx + 15]
    call    parse_u64
    mov     [rel cfg_max_seq], rax
    mov     qword [rel cfg_max_seq_set], 1
    jmp     .next_tok

.chk_model:
    mov     rdi, rbx
    lea     rsi, [rel cmd_model_pfx]
    call    str_starts_with
    test    eax, eax
    jz      .next_tok
    lea     rdi, [rel g_model_path_buf]
    lea     rsi, [rbx + 13]
    mov     rdx, 256
    call    str_copy
    lea     rax, [rel g_model_path_buf]
    mov     [rel cfg_model], rax

.next_tok:
    pop     rax
    mov     [r12], al
    mov     rbx, r12
    jmp     .tok_lp

.skip_ws:
    inc     rbx
    jmp     .tok_lp
.done:
    pop     r12
    pop     rbx
    ret

; load_one_kmod(rdi = filename, rsi = params_str) -> rax = 0 on ok/skip, <0 on err
load_one_kmod:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi                    ; filename (e.g. "nvidia.ko")
    mov     r13, rsi                    ; params

    ; Build "/modules/<filename>" in g_path_tmp
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel path_mod_dir]
    mov     rdx, 256
    call    str_copy
    lea     rdi, [rel g_path_tmp]
    mov     rsi, r12
    mov     rdx, 256
    call    str_cat

    ; Open .ko read-only
    mov     rdi, AT_FDCWD
    lea     rsi, [rel g_path_tmp]
    mov     edx, O_RDONLY_CLOEXEC
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .missing                    ; optional or built-in -> skip cleanly
    mov     rbx, rax                    ; fd

    ; finit_module(fd, params, 0)
    mov     edi, ebx
    mov     rsi, r13
    xor     edx, edx
    mov     eax, SYS_finit_module
    syscall
    push    rax
    mov     rdi, rbx
    call    sys_close
    pop     rax

    test    rax, rax
    jz      .ok
    cmp     rax, ERR_EEXIST
    je      .exists

    ; Print warning with negated errno
    push    rax
    call    log_ts
    lea     rdi, [rel msg_kmod_warn]
    call    con_cstr
    mov     rdi, r12
    call    con_cstr
    lea     rdi, [rel msg_err_eq]
    call    con_cstr
    pop     rax
    push    rax
    neg     rax
    mov     rdi, rax
    call    con_u64
    lea     rdi, [rel msg_nl]
    call    con_cstr
    pop     rax
    jmp     .ret

.exists:
    call    log_ts
    lea     rdi, [rel msg_kmod_exist]
    call    con_cstr
    mov     rdi, r12
    call    con_cstr
    lea     rdi, [rel msg_nl]
    call    con_cstr
    xor     eax, eax
    jmp     .ret

.ok:
    call    log_ts
    lea     rdi, [rel msg_kmod_ok]
    call    con_cstr
    mov     rdi, r12
    call    con_cstr
    lea     rdi, [rel msg_nl]
    call    con_cstr
    xor     eax, eax
    jmp     .ret

.missing:
    xor     eax, eax
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; load_kmod_manifest(rdi = manifest_path) -> eax = 1 if manifest existed, 0 if not
load_kmod_manifest:
    push    rbx
    push    r12
    push    r13
    lea     rsi, [rel g_io_buf]
    mov     rdx, 65536
    call    read_file_to_buf
    test    rax, rax
    js      .not_found

    lea     rbx, [rel g_io_buf]
.line_lp:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .done_ok
    cmp     al, 10
    je      .skip_nl
    cmp     al, '#'
    je      .skip_comment

    ; Parse line: <filename.ko>|<params>\n (or <filename.ko>\n)
    mov     r12, rbx                    ; start of filename
    xor     r13d, r13d                  ; ptr to params (or 0)
.scan_line:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .line_end
    cmp     al, 10
    je      .line_end
    cmp     al, 13
    je      .line_cr
    cmp     al, '|'
    jne     .scan_next
    test    r13, r13
    jnz     .scan_next
    mov     byte [rbx], 0
    lea     r13, [rbx + 1]
    jmp     .scan_next
.line_cr:
    mov     byte [rbx], 0
.scan_next:
    inc     rbx
    jmp     .scan_line

.line_end:
    movzx   ecx, byte [rbx]
    mov     byte [rbx], 0
    test    ecx, ecx
    jz      .do_load
    inc     rbx                         ; advance past '\n'
.do_load:
    cmp     byte [r12], 0
    je      .line_lp
    mov     rdi, r12
    mov     rsi, r13
    test    rsi, rsi
    jnz     .call_ld
    lea     rsi, [rel str_empty]
.call_ld:
    call    load_one_kmod
    jmp     .line_lp

.skip_comment:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .done_ok
    inc     rbx
    cmp     al, 10
    jne     .skip_comment
    jmp     .line_lp

.skip_nl:
    inc     rbx
    jmp     .line_lp

.done_ok:
    mov     eax, 1
    pop     r13
    pop     r12
    pop     rbx
    ret
.not_found:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret

; load_all_kmods()
load_all_kmods:
    push    rbx
    lea     rdi, [rel path_base_list]
    call    load_kmod_manifest
    test    eax, eax
    jnz     .chk_fbdev

    ; Fallback static module list
    lea     rbx, [rel fallback_mods]
.fb_lp:
    mov     rdi, [rbx]
    test    rdi, rdi
    jz      .chk_fbdev
    mov     rsi, [rbx + 8]
    call    load_one_kmod
    add     rbx, 16
    jmp     .fb_lp

.chk_fbdev:
    cmp     qword [rel cfg_fbdev_kms], 0
    je      .done
    lea     rdi, [rel path_fbdev_list]
    call    load_kmod_manifest
.done:
    pop     rbx
    ret

; setup_nvidia_devnodes() - Creates /dev/nvidiactl, /dev/nvidia0..7, /dev/nvidia-uvm
setup_nvidia_devnodes:
    push    rbx
    push    r12
    push    r13

    ; /dev/nvidiactl (195, 255)
    mov     rdi, 195
    mov     rsi, 255
    call    makedev_linux
    mov     r10, rax
    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_nvidiactl]
    mov     edx, MODE_CHR_0666
    mov     eax, SYS_mknodat
    syscall

    ; /dev/nvidia0 .. /dev/nvidia7 (195, 0..7)
    xor     ebx, ebx
.nv_dev_lp:
    cmp     ebx, 8
    jae     .nv_devs_done
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel path_nvidia_pfx]
    mov     rdx, 32
    call    str_copy
    lea     rcx, [rel g_path_tmp]
    lea     eax, [ebx + '0']
    mov     [rcx + 11], al
    mov     byte [rcx + 12], 0
    mov     rdi, 195
    mov     rsi, rbx
    call    makedev_linux
    mov     r10, rax
    mov     rdi, AT_FDCWD
    lea     rsi, [rel g_path_tmp]
    mov     edx, MODE_CHR_0666
    mov     eax, SYS_mknodat
    syscall
    inc     ebx
    jmp     .nv_dev_lp

.nv_devs_done:
    cmp     qword [rel cfg_fbdev_kms], 0
    je      .dev_log
    mov     rdi, 195
    mov     rsi, 254
    call    makedev_linux
    mov     r10, rax
    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_nv_modeset]
    mov     edx, MODE_CHR_0666
    mov     eax, SYS_mknodat
    syscall

.dev_log:
    call    log_ts
    lea     rdi, [rel msg_dev_ok]
    call    con_cstr

    ; Parse /proc/devices for dynamic nvidia-uvm major
    lea     rdi, [rel path_devices]
    lea     rsi, [rel g_io_buf]
    mov     rdx, 16384
    call    read_file_to_buf
    test    rax, rax
    jle     .uvm_missing

    lea     rbx, [rel g_io_buf]
.dev_line_lp:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .uvm_missing
    ; Skip leading spaces
.sp_lp:
    movzx   eax, byte [rbx]
    cmp     al, ' '
    jne     .chk_digit
    inc     rbx
    jmp     .sp_lp
.chk_digit:
    sub     eax, '0'
    cmp     eax, 9
    ja      .next_dev_line
    mov     rdi, rbx
    call    parse_u64
    mov     r12, rax                    ; candidate major
    ; Advance past digits & spaces to device name
.adv_dig:
    movzx   eax, byte [rbx]
    sub     eax, '0'
    cmp     eax, 9
    ja      .adv_sp
    inc     rbx
    jmp     .adv_dig
.adv_sp:
    movzx   eax, byte [rbx]
    cmp     al, ' '
    je      .adv_sp_inc
    cmp     al, 9
    je      .adv_sp_inc
    jmp     .cmp_uvm
.adv_sp_inc:
    inc     rbx
    jmp     .adv_sp
.cmp_uvm:
    mov     rdi, rbx
    lea     rsi, [rel str_nvidia_uvm_tok]
    call    str_starts_with
    test    eax, eax
    jz      .next_dev_line
    ; Verify exact word end (newline or NUL or space after "nvidia-uvm", not "nvidia-uvm-tools")
    movzx   eax, byte [rbx + 10]
    cmp     al, 10
    je      .found_uvm
    cmp     al, 13
    je      .found_uvm
    test    al, al
    jz      .found_uvm
    cmp     al, ' '
    je      .found_uvm

.next_dev_line:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .uvm_missing
    inc     rbx
    cmp     al, 10
    jne     .next_dev_line
    jmp     .dev_line_lp

.found_uvm:
    mov     rdi, r12
    xor     esi, esi                    ; minor 0
    call    makedev_linux
    mov     r10, rax
    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_nvidia_uvm]
    mov     edx, MODE_CHR_0666
    mov     eax, SYS_mknodat
    syscall

    call    log_ts
    lea     rdi, [rel msg_uvm_ok]
    call    con_cstr
    mov     rdi, r12
    call    con_u64
    lea     rdi, [rel msg_uvm_end]
    call    con_cstr
    jmp     .done

.uvm_missing:
    call    log_ts
    lea     rdi, [rel msg_uvm_miss]
    call    con_cstr
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; check_model_file(rdi = path) -> rax = file_size (>0) if valid GGUF v2/v3 or ASML v2, else 0
; Also returns edx = MODEL_FMT_GGUF / MODEL_FMT_ASMBIN / MODEL_FMT_NONE and leaves header in g_hdr_buf.
check_model_file:
    push    rbx
    push    r12
    push    r13
    call    sys_openat_ro
    test    rax, rax
    js      .bad
    mov     rbx, rax
    mov     rdi, rbx
    lea     rsi, [rel g_stat_buf]
    call    sys_fstat
    test    rax, rax
    js      .bad_close
    mov     r12, [rel g_stat_buf + STAT_ST_SIZE]
    cmp     r12, 24
    jb      .bad_close
    mov     edi, ebx
    lea     rsi, [rel g_hdr_buf]
    mov     edx, 128
    mov     eax, SYS_read
    syscall
    mov     r13, rax                    ; bytes read
    mov     rdi, rbx
    call    sys_close
    cmp     r13, 24
    jl      .bad

    ; Check GGUF magic (0x46554747) + version 2 or 3
    cmp     dword [rel g_hdr_buf], GGUF_MAGIC
    jne     .chk_asmbin
    mov     eax, [rel g_hdr_buf + 4]
    sub     eax, 2
    cmp     eax, 1
    ja      .bad
    mov     rax, r12
    mov     edx, MODEL_FMT_GGUF
    pop     r13
    pop     r12
    pop     rbx
    ret

.chk_asmbin:
    cmp     r12, 128
    jb      .bad
    cmp     r13, 128
    jl      .bad
    cmp     dword [rel g_hdr_buf + HDR_MAGIC], ASMBIN_MAGIC
    jne     .bad
    cmp     dword [rel g_hdr_buf + HDR_VERSION], ASMBIN_VERSION_V2
    jne     .bad
    mov     rax, r12
    mov     edx, MODEL_FMT_ASMBIN
    pop     r13
    pop     r12
    pop     rbx
    ret

.bad_close:
    mov     rdi, rbx
    call    sys_close
.bad:
    xor     eax, eax
    xor     edx, edx
    pop     r13
    pop     r12
    pop     rbx
    ret

; gg_meta_take(rax = n, rbx = cur, r15 = end) -> CF=0, rdx=old_cur, rbx+=n; CF=1 on OOB
gg_meta_take:
    mov     rdx, r15
    sub     rdx, rbx
    cmp     rax, rdx
    ja      .oob
    mov     rdx, rbx
    add     rbx, rax
    clc
    ret
.oob:
    stc
    ret

; gg_meta_skip_val(r8d = type, r14d = depth, rbx = cur, r15 = end) -> CF=0 ok, CF=1 err
; Preserves rbp, r9, r12, r13, r14, r15.
gg_meta_skip_val:
    cmp     r8d, 8
    je      .skip_str
    cmp     r8d, 9
    je      .skip_arr
    cmp     r8d, 12
    ja      .err
    lea     rdx, [rel gg_widths]
    movzx   eax, byte [rdx + r8]
    jmp     gg_meta_take
.skip_str:
    mov     eax, 8
    call    gg_meta_take
    jc      .err
    mov     rax, [rdx]
    jmp     gg_meta_take
.skip_arr:
    mov     eax, 12
    call    gg_meta_take
    jc      .err
    mov     r8d, [rdx]                  ; elem type
    mov     rcx, [rdx + 4]              ; elem count
    cmp     r8d, 12
    ja      .err
    cmp     r8d, 8
    je      .arr_str
    cmp     r8d, 9
    je      .arr_nest
    lea     rdx, [rel gg_widths]
    movzx   eax, byte [rdx + r8]
    mul     rcx
    test    rdx, rdx
    jnz     .err
    jmp     gg_meta_take
.arr_str:
    test    rcx, rcx
    jz      .ok
.arr_str_lp:
    mov     eax, 8
    call    gg_meta_take
    jc      .err
    mov     rax, [rdx]
    call    gg_meta_take
    jc      .err
    dec     rcx
    jnz     .arr_str_lp
.ok:
    clc
    ret
.arr_nest:
    test    rcx, rcx
    jz      .ok
    test    r14d, r14d
    jz      .err
    dec     r14d
.arr_nest_lp:
    push    rcx
    mov     r8d, 9
    call    gg_meta_skip_val
    pop     rcx
    jc      .nest_err
    dec     rcx
    jnz     .arr_nest_lp
    inc     r14d
    clc
    ret
.nest_err:
    inc     r14d
.err:
    stc
    ret

; gg_meta_read_int(rdi = val_ptr, esi = val_type) -> CF=0, rax=val; CF=1 if unsupported
gg_meta_read_int:
    cmp     esi, 4                      ; UINT32
    je      .u32
    cmp     esi, 5                      ; INT32
    je      .i32
    cmp     esi, 10                     ; UINT64
    je      .u64
    cmp     esi, 11                     ; INT64
    je      .i64
    stc
    ret
.u32:
    mov     eax, [rdi]
    clc
    ret
.i32:
    movsxd  rax, dword [rdi]
    test    rax, rax
    js      .neg
    clc
    ret
.u64:
    mov     rax, [rdi]
    clc
    ret
.i64:
    mov     rax, [rdi]
    test    rax, rax
    js      .neg
    clc
    ret
.neg:
    stc
    ret

; inspect_model_meta(rdi = path) -> eax = 1 on success, 0 on error
; Read-only pre-scanner for both GGUF v2/v3 and ASMBIN v2. Does not touch gguf_loader BSS.
inspect_model_meta:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; 6*8 + 40 + 8 = 96 (16B aligned)
    ; [rsp + 0]  = mmap_base
    ; [rsp + 8]  = mmap_size
    ; [rsp + 16] = key_ptr
    ; [rsp + 24] = key_len

    mov     r12, rdi                    ; path
    mov     qword [rel g_meta_arch], 0
    mov     qword [rel g_meta_n_layers], 0
    mov     qword [rel g_meta_dim], 0
    mov     qword [rel g_meta_hidden_dim], 0
    mov     qword [rel g_meta_n_heads], 0
    mov     qword [rel g_meta_n_kv_heads], 0
    mov     qword [rel g_meta_head_dim], 0
    mov     qword [rel g_meta_ctx_len], 0
    mov     qword [rel g_meta_ftype], -1
    mov     qword [rel g_meta_weights], 0

    mov     rdi, r12
    call    check_model_file
    test    rax, rax
    jz      .fail
    mov     [rsp + 8], rax              ; file_size
    mov     [rel g_model_size], rax
    mov     [rel g_model_fmt], rdx
    mov     ecx, [rel g_hdr_buf + 4]
    mov     [rel g_model_ver], rcx

    cmp     edx, MODEL_FMT_ASMBIN
    jne     .scan_gguf

    ; ASMBIN v2 header is already in g_hdr_buf
    mov     qword [rel g_meta_arch], 3
    mov     qword [rel g_meta_ftype], 7
    mov     ecx, [rel g_hdr_buf + HDR_DIM]
    mov     [rel g_meta_dim], rcx
    mov     ecx, [rel g_hdr_buf + HDR_HIDDEN_DIM]
    mov     [rel g_meta_hidden_dim], rcx
    mov     ecx, [rel g_hdr_buf + HDR_N_LAYERS]
    mov     [rel g_meta_n_layers], rcx
    mov     ecx, [rel g_hdr_buf + HDR_N_HEADS]
    mov     [rel g_meta_n_heads], rcx
    mov     ecx, [rel g_hdr_buf + HDR_N_KV_HEADS]
    mov     [rel g_meta_n_kv_heads], rcx
    mov     ecx, [rel g_hdr_buf + HDR_HEAD_DIM]
    mov     [rel g_meta_head_dim], rcx
    mov     ecx, [rel g_hdr_buf + HDR_MAX_SEQ_LEN]
    mov     [rel g_meta_ctx_len], rcx
    sub     rax, [rel g_hdr_buf + HDR_OFF_EMBED]
    mov     [rel g_meta_weights], rax
    mov     eax, 1
    jmp     .ret

.scan_gguf:
    ; Default weights estimate = full file size (refined after KV scan)
    mov     [rel g_meta_weights], rax

    mov     rdi, r12
    call    sys_openat_ro
    test    rax, rax
    js      .fail
    mov     rbx, rax
    mov     rdi, [rsp + 8]
    mov     rsi, rbx
    call    sys_mmap_file
    mov     [rsp + 0], rax              ; mmap_base
    mov     rdi, rbx
    call    sys_close
    mov     rax, [rsp + 0]
    test    rax, rax
    js      .fail

    mov     rbx, rax
    mov     r15, rax
    add     r15, [rsp + 8]              ; mmap_end
    mov     eax, 24
    call    gg_meta_take
    jc      .gg_unmap_fail
    mov     r13, [rdx + 16]             ; kv_count
    cmp     r13, 65536
    ja      .gg_unmap_fail

.kv_lp:
    test    r13, r13
    jz      .kv_done
    ; Read key string
    mov     eax, 8
    call    gg_meta_take
    jc      .gg_unmap_fail
    mov     rax, [rdx]                  ; key_len
    mov     [rsp + 24], rax
    call    gg_meta_take
    jc      .gg_unmap_fail
    mov     [rsp + 16], rdx             ; key_ptr

    ; Read value type
    mov     eax, 4
    call    gg_meta_take
    jc      .gg_unmap_fail
    mov     ebp, [rdx]                  ; val_type
    cmp     ebp, 12
    ja      .gg_unmap_fail
    mov     r9, rbx                     ; val_ptr (start of value payload)

    ; Advance cursor past value safely
    mov     r8d, ebp
    mov     r14d, 64
    call    gg_meta_skip_val
    jc      .gg_unmap_fail

    ; Match key_ptr / key_len
    mov     rsi, [rsp + 16]
    mov     rcx, [rsp + 24]

    ; 1. "general.architecture" (20)
    cmp     rcx, 20
    jne     .chk_ftype
    mov     rdi, rsi
    push    rsi
    push    rcx
    lea     rsi, [rel gk_gen_arch]
    call    mem_eq_slice
    pop     rcx
    pop     rsi
    test    eax, eax
    jz      .chk_ftype
    cmp     ebp, 8
    jne     .next_kv
    cmp     qword [r9], 5
    jne     .next_kv
    cmp     dword [r9 + 8], 'qwen'
    jne     .chk_arch_ll
    cmp     byte [r9 + 12], '3'
    jne     .chk_arch_q2
    mov     qword [rel g_meta_arch], 3
    jmp     .next_kv
.chk_arch_q2:
    cmp     byte [r9 + 12], '2'
    jne     .next_kv
    mov     qword [rel g_meta_arch], 2
    jmp     .next_kv
.chk_arch_ll:
    cmp     dword [r9 + 8], 'llam'
    jne     .next_kv
    cmp     byte [r9 + 12], 'a'
    jne     .next_kv
    mov     qword [rel g_meta_arch], 1
    jmp     .next_kv

.chk_ftype:
    ; 2. "general.file_type" (17)
    cmp     rcx, 17
    jne     .strip_arch
    mov     rdi, rsi
    push    rsi
    push    rcx
    lea     rsi, [rel gk_gen_ftype]
    call    mem_eq_slice
    pop     rcx
    pop     rsi
    test    eax, eax
    jz      .strip_arch
    mov     rdi, r9
    mov     esi, ebp
    call    gg_meta_read_int
    jc      .next_kv
    mov     [rel g_meta_ftype], rax
    jmp     .next_kv

.strip_arch:
    ; Skip general.* and tokenizer.* before stripping <arch>. prefix
    cmp     rcx, 8
    jb      .next_kv
    cmp     dword [rsi], 'gene'
    je      .next_kv
    cmp     dword [rsi], 'toke'
    je      .next_kv
    ; Find first '.' within first 16 chars
    xor     eax, eax
.dot_lp:
    cmp     rax, rcx
    jae     .next_kv
    cmp     rax, 16
    jae     .next_kv
    cmp     byte [rsi + rax], '.'
    je      .got_dot
    inc     rax
    jmp     .dot_lp
.got_dot:
    inc     rax
    add     rsi, rax
    sub     rcx, rax

%macro CHECK_GG_INT 3
    cmp     rcx, %2
    jne     %%skip
    mov     rdi, rsi
    push    rsi
    push    rcx
    lea     rsi, [rel %1]
    call    mem_eq_slice
    pop     rcx
    pop     rsi
    test    eax, eax
    jz      %%skip
    mov     rdi, r9
    mov     esi, ebp
    call    gg_meta_read_int
    jc      .next_kv
    mov     [rel %3], rax
    jmp     .next_kv
%%skip:
%endmacro

    CHECK_GG_INT gk_blk_cnt, 11, g_meta_n_layers
    CHECK_GG_INT gk_emb_len, 16, g_meta_dim
    CHECK_GG_INT gk_ffn_len, 19, g_meta_hidden_dim
    CHECK_GG_INT gk_n_heads, 20, g_meta_n_heads
    CHECK_GG_INT gk_n_kv,    23, g_meta_n_kv_heads
    CHECK_GG_INT gk_key_len, 20, g_meta_head_dim
    CHECK_GG_INT gk_ctx_len, 14, g_meta_ctx_len

.next_kv:
    dec     r13
    jmp     .kv_lp

.kv_done:
    ; Fallback head_dim = dim / n_heads if attention.key_length omitted
    cmp     qword [rel g_meta_head_dim], 0
    jne     .hd_ok
    mov     rcx, [rel g_meta_n_heads]
    test    rcx, rcx
    jz      .hd_ok
    mov     rax, [rel g_meta_dim]
    xor     edx, edx
    div     rcx
    mov     [rel g_meta_head_dim], rax
.hd_ok:
    ; Refined weights size = file_end - metadata_end
    mov     rax, r15
    sub     rax, rbx
    mov     [rel g_meta_weights], rax

    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    call    sys_munmap
    mov     eax, 1
    jmp     .ret

.gg_unmap_fail:
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    call    sys_munmap
.fail:
    xor     eax, eax
.ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; add_model_candidate(rdi = path) -> eax = 1 if added, 0 otherwise
add_model_candidate:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi

    mov     r13, [rel g_cand_count]
    cmp     r13, MAX_CAND_MODELS
    jae     .no

    ; Check duplicate path
    xor     ebx, ebx
.dup_lp:
    cmp     rbx, r13
    jae     .chk_magic
    mov     rax, rbx
    shl     rax, 8                      ; * 256
    lea     rsi, [rel g_cand_paths]
    add     rsi, rax
    mov     rdi, r12
    call    str_eq
    test    eax, eax
    jnz     .no
    inc     rbx
    jmp     .dup_lp

.chk_magic:
    mov     rdi, r12
    call    check_model_file
    test    rax, rax
    jz      .no
    mov     r14, rax                    ; file_size
    mov     r15, rdx                    ; fmt

    mov     rax, r13
    shl     rax, 8
    lea     rdi, [rel g_cand_paths]
    add     rdi, rax
    mov     rsi, r12
    mov     rdx, CAND_PATH_STRIDE
    call    str_copy

    lea     rcx, [rel g_cand_sizes]
    mov     [rcx + r13*8], r14
    lea     rcx, [rel g_cand_fmts]
    mov     [rcx + r13*8], r15
    mov     eax, [rel g_hdr_buf + 4]
    lea     rcx, [rel g_cand_vers]
    mov     [rcx + r13*8], rax
    inc     qword [rel g_cand_count]
    mov     eax, 1
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

.no:
    xor     eax, eax
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; scan_dir_for_models(rdi = dir_path) - Scans directory for *.gguf and *.asmbin candidates
scan_dir_for_models:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r12, rdi

    mov     rdi, AT_FDCWD
    mov     rsi, r12
    mov     edx, O_RDONLY_DIR_CLOEXEC
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .done
    mov     r13, rax                    ; dir fd

.dents_lp:
    mov     edi, r13d
    lea     rsi, [rel g_scan_dents]
    mov     edx, 8192
    mov     eax, SYS_getdents64
    syscall
    test    rax, rax
    jle     .close_dir
    mov     r14, rax
    xor     ebx, ebx
.ent_lp:
    cmp     rbx, r14
    jae     .dents_lp
    lea     rbp, [rel g_scan_dents]
    add     rbp, rbx
    movzx   eax, word [rbp + DIRENT_RECLEN]
    add     rbx, rax
    lea     rdi, [rbp + DIRENT_NAME]
    cmp     byte [rdi], '.'
    je      .ent_lp

    ; Check .gguf or .asmbin suffix (case-insensitive)
    lea     rsi, [rel ext_gguf]
    call    str_ends_with_ci
    test    eax, eax
    jnz     .try_add
    lea     rdi, [rbp + DIRENT_NAME]
    lea     rsi, [rel ext_asmbin]
    call    str_ends_with_ci
    test    eax, eax
    jz      .ent_lp

.try_add:
    lea     rdi, [rel g_path_tmp2]
    mov     rsi, r12
    mov     rdx, 256
    call    str_copy
    lea     rdi, [rel g_path_tmp2]
    lea     rsi, [rel path_dev_slash + 4] ; "/"
    mov     rdx, 256
    call    str_cat
    lea     rdi, [rel g_path_tmp2]
    lea     rsi, [rbp + DIRENT_NAME]
    mov     rdx, 256
    call    str_cat
    lea     rdi, [rel g_path_tmp2]
    call    add_model_candidate
    jmp     .ent_lp

.close_dir:
    mov     rdi, r13
    call    sys_close
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; try_mount_and_find_models(rdi = dev_path) -> rax = candidate count (>0 keeps /mnt mounted RO!), else 0
try_mount_and_find_models:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi                    ; dev_path

    ; Quick access check on device node
    mov     rdi, r12
    xor     esi, esi                    ; F_OK
    mov     eax, SYS_access
    syscall
    test    rax, rax
    js      .fail

    ; Try 3 read-only filesystems: iso9660, vfat, exfat
    xor     ebx, ebx
.fs_lp:
    cmp     ebx, 0
    je      .fs0
    cmp     ebx, 1
    je      .fs1
    cmp     ebx, 2
    je      .fs2
    jmp     .fail
.fs0:
    lea     r13, [rel fs_iso9660]
    jmp     .do_mnt
.fs1:
    lea     r13, [rel fs_vfat]
    jmp     .do_mnt
.fs2:
    lea     r13, [rel fs_exfat]

.do_mnt:
    mov     rdi, r12                    ; source
    lea     rsi, [rel path_mnt]         ; target
    mov     rdx, r13                    ; fstype
    mov     r10, MS_RDONLY              ; strictly read-only!
    xor     r8d, r8d                    ; data = NULL
    mov     eax, SYS_mount
    syscall
    test    rax, rax
    js      .next_fs

    ; Mounted RO! Probe priority paths then scan /mnt and /mnt/models
    mov     qword [rel g_cand_count], 0
    lea     rdi, [rel path_mnt_gguf]
    call    add_model_candidate
    lea     rdi, [rel path_mnt_model1]
    call    add_model_candidate
    lea     rdi, [rel path_mnt]
    call    scan_dir_for_models
    lea     rdi, [rel path_mnt_models]
    call    scan_dir_for_models

    mov     rax, [rel g_cand_count]
    test    rax, rax
    jz      .unmount_next

    lea     rdi, [rel g_model_dev_buf]
    mov     rsi, r12
    mov     rdx, 64
    call    str_copy
    lea     rdi, [rel g_model_fs_buf]
    mov     rsi, r13
    mov     rdx, 32
    call    str_copy
    mov     rax, [rel g_cand_count]
    pop     r13
    pop     r12
    pop     rbx
    ret

.unmount_next:
    lea     rdi, [rel path_mnt]
    xor     esi, esi
    mov     eax, SYS_umount2
    syscall

.next_fs:
    inc     ebx
    jmp     .fs_lp

.fail:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret

; select_discovered_model() - Auto-selects when 1 model found; shows interactive menu when >1
; Returns rax = chosen file_size
select_discovered_model:
    push    rbx
    push    r12
    push    r13

    mov     r12, [rel g_cand_count]
    xor     r13d, r13d                  ; chosen index = 0
    cmp     r12, 1
    jbe     .apply_choice

    ; Multi-model selection menu
    lea     rdi, [rel msg_menu_hdr]
    call    con_cstr

    xor     ebx, ebx
.menu_lp:
    cmp     rbx, r12
    jae     .ask_choice
    lea     rdi, [rel msg_menu_item1]
    call    con_cstr
    lea     rdi, [rbx + 1]
    call    con_u64
    lea     rdi, [rel msg_menu_item2]
    call    con_cstr
    mov     rax, rbx
    shl     rax, 8
    lea     rdi, [rel g_cand_paths]
    add     rdi, rax
    call    con_cstr
    lea     rdi, [rel msg_model_mib1]
    call    con_cstr
    lea     rcx, [rel g_cand_sizes]
    mov     rdi, [rcx + rbx*8]
    shr     rdi, 20
    call    con_u64
    lea     rdi, [rel msg_model_mib_b]
    call    con_cstr
    lea     rcx, [rel g_cand_fmts]
    cmp     qword [rcx + rbx*8], MODEL_FMT_ASMBIN
    je      .m_asm
    lea     rdi, [rel str_fmt_gguf]
    jmp     .m_fmt
.m_asm:
    lea     rdi, [rel str_fmt_asmbin]
.m_fmt:
    call    con_cstr
    lea     rdi, [rel msg_model_mib2]
    call    con_cstr
    inc     rbx
    jmp     .menu_lp

.ask_choice:
    lea     rdi, [rel msg_menu_prompt]
    call    con_cstr
    mov     rdi, r12
    call    con_u64
    lea     rdi, [rel msg_menu_prompt2]
    call    con_cstr

    lea     rdi, [rel g_input_buf]
    mov     rsi, 64
    call    con_read_line
    test    rax, rax
    jle     .apply_choice               ; Enter or EOF -> default 1 (index 0)
    lea     rdi, [rel g_input_buf]
    call    parse_u64
    test    rax, rax
    jz      .bad_choice
    cmp     rax, r12
    ja      .bad_choice
    lea     r13, [rax - 1]
    jmp     .apply_choice

.bad_choice:
    lea     rdi, [rel msg_menu_invalid]
    call    con_cstr
    jmp     .ask_choice

.apply_choice:
    mov     rax, r13
    shl     rax, 8
    lea     rsi, [rel g_cand_paths]
    add     rsi, rax
    lea     rdi, [rel g_model_path_buf]
    mov     rdx, 256
    call    str_copy
    lea     rax, [rel g_model_path_buf]
    mov     [rel cfg_model], rax

    lea     rcx, [rel g_cand_sizes]
    mov     rax, [rcx + r13*8]
    mov     [rel g_model_size], rax
    lea     rcx, [rel g_cand_fmts]
    mov     rdx, [rcx + r13*8]
    mov     [rel g_model_fmt], rdx
    lea     rcx, [rel g_cand_vers]
    mov     rdx, [rcx + r13*8]
    mov     [rel g_model_ver], rdx

    pop     r13
    pop     r12
    pop     rbx
    ret

; print_model_size_fmt() - Prints " (<MiB> MiB, <exact> B, GGUF|ASMBIN vN)\n"
print_model_size_fmt:
    lea     rdi, [rel msg_model_mib1]
    call    con_cstr
    mov     rdi, [rel g_model_size]
    shr     rdi, 20
    call    con_u64
    lea     rdi, [rel msg_model_mib_b]
    call    con_cstr
    mov     rdi, [rel g_model_size]
    call    con_u64
    lea     rdi, [rel msg_model_bytes]
    call    con_cstr
    cmp     qword [rel g_model_fmt], MODEL_FMT_ASMBIN
    je      .pm_asm
    lea     rdi, [rel str_fmt_gguf]
    jmp     .pm_ver
.pm_asm:
    lea     rdi, [rel str_fmt_asmbin]
    call    con_cstr
    lea     rdi, [rel msg_model_mib2]
    jmp     con_cstr
.pm_ver:
    call    con_cstr
    lea     rdi, [rel msg_model_ver_v]
    call    con_cstr
    mov     rdi, [rel g_model_ver]
    call    con_u64
    lea     rdi, [rel msg_model_mib2]
    jmp     con_cstr

; discover_model() -> rax = file_size (>0) if found, else 0
discover_model:
    push    rbx
    push    r12
    push    r13

    ; 1. Explicit path already configured (asmllm.model=...)?
    mov     rdi, [rel cfg_model]
    test    rdi, rdi
    jz      .chk_initrd
    call    check_model_file
    test    rax, rax
    jz      .chk_initrd
    mov     [rel g_model_size], rax
    mov     [rel g_model_fmt], rdx
    mov     ecx, [rel g_hdr_buf + 4]
    mov     [rel g_model_ver], rcx
    jmp     .log_found_direct

.chk_initrd:
    ; 2. Embedded /model.gguf or /model.asmbin in initramfs?
    mov     qword [rel g_cand_count], 0
    lea     rdi, [rel path_initrd_gguf]
    call    add_model_candidate
    lea     rdi, [rel path_initrd_model]
    call    add_model_candidate
    cmp     qword [rel g_cand_count], 0
    je      .scan_media
    call    select_discovered_model
    jmp     .log_found_direct

.scan_media:
    call    log_ts
    lea     rdi, [rel msg_model_scan]
    call    con_cstr

    ; Up to 8 passes (4 seconds max) to allow USB 3.0 flash drive enumeration
    xor     r12d, r12d
.pass_lp:
    cmp     r12d, 8
    jae     .not_found

    ; Try optical / QEMU CD-ROM first
    lea     rdi, [rel path_dev_sr0]
    call    try_mount_and_find_models
    test    rax, rax
    jnz     .found_on_mnt

    lea     rdi, [rel path_dev_sr1]
    call    try_mount_and_find_models
    test    rax, rax
    jnz     .found_on_mnt

    ; Parse /proc/partitions into dedicated g_part_buf and probe every device read-only
    lea     rdi, [rel path_partitions]
    lea     rsi, [rel g_part_buf]
    mov     rdx, 16384
    call    read_file_to_buf
    test    rax, rax
    jle     .pass_sleep

    lea     rbx, [rel g_part_buf]
    ; Skip 2 header lines
    xor     ecx, ecx
.hdr_skip:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .pass_sleep
    inc     rbx
    cmp     al, 10
    jne     .hdr_skip
    inc     ecx
    cmp     ecx, 2
    jb      .hdr_skip

.part_line_lp:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .pass_sleep
    cmp     al, 10
    je      .part_next_char

    ; Line format: "   8        0  31266816 sda\n" -> extract 4th column (name)
    xor     r13d, r13d
.fld_lp:
.fws:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .pass_sleep
    cmp     al, 10
    je      .part_next_char
    cmp     al, ' '
    je      .fws_inc
    cmp     al, 9
    je      .fws_inc
    jmp     .f_start
.fws_inc:
    inc     rbx
    jmp     .fws

.f_start:
    cmp     r13d, 3
    je      .extract_name
.f_skip:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .pass_sleep
    cmp     al, 10
    je      .part_next_char
    cmp     al, ' '
    je      .f_next
    cmp     al, 9
    je      .f_next
    inc     rbx
    jmp     .f_skip
.f_next:
    inc     r13d
    jmp     .fld_lp

.extract_name:
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel path_dev_slash]
    mov     rdx, 64
    call    str_copy
    lea     rdi, [rel g_path_tmp + 5]
    xor     ecx, ecx
.nm_lp:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .nm_done
    cmp     al, 10
    je      .nm_done
    cmp     al, 13
    je      .nm_done
    cmp     al, ' '
    je      .nm_done
    cmp     ecx, 40
    jae     .nm_adv
    mov     [rdi + rcx], al
    inc     ecx
.nm_adv:
    inc     rbx
    jmp     .nm_lp
.nm_done:
    mov     byte [rdi + rcx], 0
.eol_lp:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .probe_part
    inc     rbx
    cmp     al, 10
    jne     .eol_lp

.probe_part:
    test    ecx, ecx
    jz      .part_line_lp
    push    rbx
    lea     rdi, [rel g_path_tmp]
    call    try_mount_and_find_models
    pop     rbx
    test    rax, rax
    jnz     .found_on_mnt
    jmp     .part_line_lp

.part_next_char:
    inc     rbx
    jmp     .part_line_lp

.pass_sleep:
    inc     r12d
    cmp     r12d, 8
    jae     .not_found
    mov     rdi, 500
    call    sleep_ms
    jmp     .pass_lp

.found_on_mnt:
    call    select_discovered_model
    jmp     .log_found_mnt

.log_found_direct:
    call    log_ts
    lea     rdi, [rel msg_model_found]
    call    con_cstr
    mov     rdi, [rel cfg_model]
    call    con_cstr
    call    print_model_size_fmt
    mov     rax, [rel g_model_size]
    jmp     .ret

.log_found_mnt:
    call    log_ts
    lea     rdi, [rel msg_model_found]
    call    con_cstr
    mov     rdi, [rel cfg_model]
    call    con_cstr
    lea     rdi, [rel msg_model_from]
    call    con_cstr
    lea     rdi, [rel g_model_dev_buf]
    call    con_cstr
    call    print_model_size_fmt
    mov     rax, [rel g_model_size]
    jmp     .ret

.not_found:
    call    log_ts
    lea     rdi, [rel msg_model_none]
    call    con_cstr
    xor     eax, eax
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; GPU Introspection: procfs name/firmware + NVRM exact VRAM probe (12G/24G)
; ----------------------------------------------------------------------------

; extract_kv_value(rdi = buf, rsi = key, rdx = dst, rcx = dst_max) -> eax = 1 if found
extract_kv_value:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdx
    mov     r13, rcx
    push    rsi
    call    str_contains
    pop     rsi
    test    rax, rax
    jz      .not_found
    mov     rbx, rax
    mov     rdi, rsi
    call    str_len
    add     rbx, rax
.skip_ws:
    movzx   eax, byte [rbx]
    cmp     al, ' '
    je      .ws_inc
    cmp     al, 9
    je      .ws_inc
    jmp     .copy_val
.ws_inc:
    inc     rbx
    jmp     .skip_ws
.copy_val:
    xor     ecx, ecx
    dec     r13
.cp_lp:
    cmp     rcx, r13
    jae     .cp_done
    movzx   eax, byte [rbx + rcx]
    test    al, al
    jz      .cp_done
    cmp     al, 10
    je      .cp_done
    cmp     al, 13
    je      .cp_done
    mov     [r12 + rcx], al
    inc     rcx
    jmp     .cp_lp
.cp_done:
    mov     byte [r12 + rcx], 0
    mov     eax, 1
    pop     r13
    pop     r12
    pop     rbx
    ret
.not_found:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret

; inspect_gpu_procfs(edi = target_minor) - Populates g_gpu_name_buf & g_gpu_fw_buf
inspect_gpu_procfs:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r12d, edi                   ; target minor

    ; Defaults
    lea     rdi, [rel g_gpu_name_buf]
    lea     rsi, [rel msg_gpu_unknown]
    mov     rdx, 128
    call    str_copy
    lea     rdi, [rel g_gpu_fw_buf]
    lea     rsi, [rel msg_fw_unknown]
    mov     rdx, 64
    call    str_copy

    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_nv_gpus_dir]
    mov     edx, O_RDONLY_DIR_CLOEXEC
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .done
    mov     r13, rax                    ; dir fd

.dents_lp:
    mov     edi, r13d
    lea     rsi, [rel g_dents_buf]
    mov     edx, 8192
    mov     eax, SYS_getdents64
    syscall
    test    rax, rax
    jle     .close_dir
    mov     r14, rax                    ; nread
    xor     ebx, ebx                    ; pos
.ent_lp:
    cmp     rbx, r14
    jae     .dents_lp
    lea     rbp, [rel g_dents_buf]
    add     rbp, rbx
    movzx   eax, word [rbp + DIRENT_RECLEN]
    add     rbx, rax
    lea     rsi, [rbp + DIRENT_NAME]
    cmp     byte [rsi], '.'
    je      .ent_lp

    ; Read /proc/driver/nvidia/gpus/<bdf>/information
    push    rsi
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel path_nv_gpus_dir]
    mov     rdx, 256
    call    str_copy
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel path_dev_slash + 4] ; "/"
    mov     rdx, 256
    call    str_cat
    pop     rsi
    lea     rdi, [rel g_path_tmp]
    mov     rdx, 256
    call    str_cat
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel sub_info]
    mov     rdx, 256
    call    str_cat

    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel g_io_buf]
    mov     rdx, 4096
    call    read_file_to_buf
    test    rax, rax
    jle     .ent_lp

    ; Check Device Minor matches r12d
    lea     rdi, [rel g_io_buf]
    lea     rsi, [rel key_minor]
    lea     rdx, [rel g_read_small]
    mov     rcx, 32
    call    extract_kv_value
    test    eax, eax
    jz      .ent_lp
    lea     rdi, [rel g_read_small]
    call    parse_u64
    cmp     eax, r12d
    jne     .ent_lp

    ; Match! Extract Model, GPU Firmware, Bus Location
    lea     rdi, [rel g_io_buf]
    lea     rsi, [rel key_model]
    lea     rdx, [rel g_gpu_name_buf]
    mov     rcx, 128
    call    extract_kv_value

    lea     rdi, [rel g_io_buf]
    lea     rsi, [rel key_fw]
    lea     rdx, [rel g_gpu_fw_buf]
    mov     rcx, 64
    call    extract_kv_value

    lea     rdi, [rel g_io_buf]
    lea     rsi, [rel key_busloc]
    lea     rdx, [rel g_gpu_bus_buf]
    mov     rcx, 64
    call    extract_kv_value

.close_dir:
    mov     rdi, r13
    call    sys_close
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; probe_gpu_vram(edi = gpu_idx) -> rax = vram_mib (>=0 if GPU present; 0 if unknown size), or -1 if no GPU
; Uses lightweight temporary NVRM session and closes all fds cleanly before gpu_model_init!
probe_gpu_vram:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 104                    ; stack locals (16B aligned: 6*8 + 104 + 8 = 160)
    ; [rsp+0..31]  = NVOS21 / NVOS54
    ; [rsp+32..47] = NV2080_CTRL_FB_GET_INFO_PARAMS (16B)
    ; [rsp+48..55] = NV2080_CTRL_FB_INFO entry (8B)
    ; [rsp+56]     = minor
    ; [rsp+64]     = gpu_id
    ; [rsp+72]     = hRoot
    ; [rsp+80]     = hDev
    ; [rsp+88]     = hSubdev
    ; [rsp+96]     = fd_dev (-1)

    mov     r12d, edi                   ; target gpu_idx
    mov     qword [rsp + 96], -1
    mov     qword [rel g_gpu_vram_mib], 0

    ; Open /dev/nvidiactl
    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_nvidiactl]
    mov     edx, O_RDWR_CLOEXEC
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .no_gpu
    mov     rbx, rax                    ; rbx = fd_ctl

    ; NV_ESC_CARD_INFO
    lea     rdi, [rel g_probe_cards]
    xor     eax, eax
    mov     rcx, CARDINFO_SIZE * 64
    rep     stosb
    mov     edi, ebx
    mov     rsi, IOCTL_NV_CARD_INFO
    lea     rdx, [rel g_probe_cards]
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .close_no_gpu

    ; PCI-sorted selection (matches 07-gpu-sass/nvrm.asm gpu_init exactly!)
    mov     r13d, r12d                  ; remaining steps = gpu_idx
.select_card:
    lea     rsi, [rel g_probe_cards]
    mov     ecx, 64
    mov     r8, -1                      ; lowest remaining PCI address
    xor     edi, edi                    ; selected record ptr
.scan:
    cmp     byte [rsi + CARDINFO_VALID], 0
    je      .next_c
    mov     eax, [rsi + CARDINFO_PCI_DOMAIN]
    shl     rax, 24
    mov     edx, [rsi + CARDINFO_PCI_BUS]
    bswap   edx
    shr     edx, 8
    or      rax, rdx
    cmp     rax, r8
    cmovb   rdi, rsi
    cmovb   r8, rax
.next_c:
    add     rsi, CARDINFO_SIZE
    dec     ecx
    jnz     .scan
    test    rdi, rdi
    jz      .close_no_gpu
    mov     rsi, rdi
    test    r13d, r13d
    jz      .got_c
    mov     byte [rdi + CARDINFO_VALID], 0
    dec     r13d
    jmp     .select_card

.got_c:
    mov     eax, [rsi + CARDINFO_GPU_ID]
    mov     [rsp + 64], eax
    mov     eax, [rsi + CARDINFO_MINOR]
    mov     [rsp + 56], eax

    ; Format fallback PCI BDF "DDDD:BB:SS.F" from CARDINFO into g_gpu_bus_buf
    lea     rdi, [rel g_gpu_bus_buf]
    lea     r9, [rel hex_chars]
    mov     eax, [rsi + CARDINFO_PCI_DOMAIN]
    mov     ecx, eax
    shr     ecx, 12
    and     ecx, 15
    mov     dl, [r9 + rcx]
    mov     [rdi + 0], dl
    mov     ecx, eax
    shr     ecx, 8
    and     ecx, 15
    mov     dl, [r9 + rcx]
    mov     [rdi + 1], dl
    mov     ecx, eax
    shr     ecx, 4
    and     ecx, 15
    mov     dl, [r9 + rcx]
    mov     [rdi + 2], dl
    and     eax, 15
    mov     dl, [r9 + rax]
    mov     [rdi + 3], dl
    mov     byte [rdi + 4], ':'
    movzx   eax, byte [rsi + CARDINFO_PCI_BUS + 0]
    mov     ecx, eax
    shr     ecx, 4
    mov     dl, [r9 + rcx]
    mov     [rdi + 5], dl
    and     eax, 15
    mov     dl, [r9 + rax]
    mov     [rdi + 6], dl
    mov     byte [rdi + 7], ':'
    movzx   eax, byte [rsi + CARDINFO_PCI_BUS + 1]
    mov     ecx, eax
    shr     ecx, 4
    mov     dl, [r9 + rcx]
    mov     [rdi + 8], dl
    and     eax, 15
    mov     dl, [r9 + rax]
    mov     [rdi + 9], dl
    mov     byte [rdi + 10], '.'
    movzx   eax, byte [rsi + CARDINFO_PCI_BUS + 2]
    and     eax, 7
    add     al, '0'
    mov     [rdi + 11], al
    mov     byte [rdi + 12], 0

    ; Populate GPU name, firmware & Bus Location from /proc/driver/nvidia/gpus
    mov     edi, [rsp + 56]
    call    inspect_gpu_procfs

    ; Open /dev/nvidia<minor> + REGISTER_FD
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel path_nvidia_pfx]
    mov     rdx, 32
    call    str_copy
    mov     eax, [rsp + 56]
    lea     rdi, [rel g_path_tmp + 11]
    cmp     eax, 10
    jb      .m1d
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    mov     [rdi], al
    inc     rdi
    mov     al, dl
.m1d:
    add     al, '0'
    mov     [rdi], al
    mov     byte [rdi + 1], 0

    mov     rdi, AT_FDCWD
    lea     rsi, [rel g_path_tmp]
    mov     edx, O_RDWR_CLOEXEC
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .gpu_ok_unknown_vram
    mov     [rsp + 96], rax
    mov     [rsp + 48], ebx
    mov     edi, eax
    mov     rsi, IOCTL_NV_REGISTER_FD
    lea     rdx, [rsp + 48]
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .gpu_ok_unknown_vram

    ; RM_ALLOC(NV01_ROOT_CLIENT)
    mov     rdi, rsp
    xor     eax, eax
    mov     rcx, NVOS21_SIZE
    rep     stosb
    mov     dword [rsp + NVOS21_HCLASS], NV01_ROOT_CLIENT
    mov     edi, ebx
    mov     rsi, IOCTL_NV_RM_ALLOC
    mov     rdx, rsp
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .gpu_ok_unknown_vram
    cmp     dword [rsp + NVOS21_STATUS], 0
    jne     .gpu_ok_unknown_vram
    mov     eax, [rsp + NVOS21_HNEW]
    mov     [rsp + 72], eax             ; hRoot

    ; NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2 -> deviceInstance
    lea     rdi, [rel g_probe_tmp]
    xor     eax, eax
    mov     rcx, CTRL_IDINFO_SIZE
    rep     stosb
    mov     eax, [rsp + 64]
    mov     [rel g_probe_tmp + CTRL_IDINFO_GPUID], eax
    mov     eax, [rsp + 72]
    mov     [rsp + NVOS54_HCLIENT], eax
    mov     [rsp + NVOS54_HOBJECT], eax
    mov     dword [rsp + NVOS54_CMD], NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2
    mov     dword [rsp + NVOS54_FLAGS], 0
    lea     rax, [rel g_probe_tmp]
    mov     [rsp + NVOS54_PARAMS], rax
    mov     dword [rsp + NVOS54_PARAMSSIZE], CTRL_IDINFO_SIZE
    mov     dword [rsp + NVOS54_STATUS], 0
    mov     edi, ebx
    mov     rsi, IOCTL_NV_RM_CONTROL
    mov     rdx, rsp
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .gpu_ok_unknown_vram
    cmp     dword [rsp + NVOS54_STATUS], 0
    jne     .gpu_ok_unknown_vram
    mov     r14d, [rel g_probe_tmp + CTRL_IDINFO_DEVINST]

    ; RM_ALLOC(NV01_DEVICE_0)
    lea     rdi, [rel g_probe_tmp]
    xor     eax, eax
    mov     rcx, NV0080_SIZE
    rep     stosb
    mov     [rel g_probe_tmp + NV0080_DEVICE_ID], r14d
    mov     eax, [rsp + 72]
    mov     [rel g_probe_tmp + NV0080_HCLIENT_SHARE], eax
    mov     [rsp + NVOS21_HROOT], eax
    mov     [rsp + NVOS21_HPARENT], eax
    mov     dword [rsp + NVOS21_HNEW], 0
    mov     dword [rsp + NVOS21_HCLASS], NV01_DEVICE_0
    lea     rax, [rel g_probe_tmp]
    mov     [rsp + NVOS21_PPARMS], rax
    mov     dword [rsp + NVOS21_PARMSSIZE], NV0080_SIZE
    mov     dword [rsp + NVOS21_STATUS], 0
    mov     edi, ebx
    mov     rsi, IOCTL_NV_RM_ALLOC
    mov     rdx, rsp
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .gpu_ok_unknown_vram
    cmp     dword [rsp + NVOS21_STATUS], 0
    jne     .gpu_ok_unknown_vram
    mov     eax, [rsp + NVOS21_HNEW]
    mov     [rsp + 80], eax             ; hDev

    ; RM_ALLOC(NV20_SUBDEVICE_0)
    mov     dword [rel g_probe_tmp], 0
    mov     eax, [rsp + 72]
    mov     [rsp + NVOS21_HROOT], eax
    mov     eax, [rsp + 80]
    mov     [rsp + NVOS21_HPARENT], eax
    mov     dword [rsp + NVOS21_HNEW], 0
    mov     dword [rsp + NVOS21_HCLASS], NV20_SUBDEVICE_0
    lea     rax, [rel g_probe_tmp]
    mov     [rsp + NVOS21_PPARMS], rax
    mov     dword [rsp + NVOS21_PARMSSIZE], NV2080_SIZE
    mov     dword [rsp + NVOS21_STATUS], 0
    mov     edi, ebx
    mov     rsi, IOCTL_NV_RM_ALLOC
    mov     rdx, rsp
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .gpu_ok_unknown_vram
    cmp     dword [rsp + NVOS21_STATUS], 0
    jne     .gpu_ok_unknown_vram
    mov     eax, [rsp + NVOS21_HNEW]
    mov     [rsp + 88], eax             ; hSubdev

    ; NV2080_CTRL_CMD_FB_GET_INFO (index = RAM_SIZE in KiB)
    mov     dword [rsp + 48], NV2080_CTRL_FB_INFO_RAM_SIZE
    mov     dword [rsp + 52], 0
    mov     dword [rsp + 32], 1         ; fbInfoListSize = 1
    mov     dword [rsp + 36], 0
    lea     rax, [rsp + 48]
    mov     [rsp + 40], rax             ; fbInfoList ptr

    mov     eax, [rsp + 72]
    mov     [rsp + NVOS54_HCLIENT], eax
    mov     eax, [rsp + 88]
    mov     [rsp + NVOS54_HOBJECT], eax
    mov     dword [rsp + NVOS54_CMD], NV2080_CTRL_CMD_FB_GET_INFO
    mov     dword [rsp + NVOS54_FLAGS], 0
    lea     rax, [rsp + 32]
    mov     [rsp + NVOS54_PARAMS], rax
    mov     dword [rsp + NVOS54_PARAMSSIZE], 16
    mov     dword [rsp + NVOS54_STATUS], 0
    mov     edi, ebx
    mov     rsi, IOCTL_NV_RM_CONTROL
    mov     rdx, rsp
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .gpu_ok_unknown_vram
    cmp     dword [rsp + NVOS54_STATUS], 0
    jne     .gpu_ok_unknown_vram

    mov     eax, [rsp + 52]             ; RAM size in KiB
    shr     eax, 10                     ; MiB!
    mov     [rel g_gpu_vram_mib], rax

.gpu_ok_unknown_vram:
    mov     rdi, [rsp + 96]
    test    rdi, rdi
    js      .close_ctl_ok
    call    sys_close
.close_ctl_ok:
    mov     rdi, rbx
    call    sys_close
    mov     rax, [rel g_gpu_vram_mib]
    jmp     .ret

.close_no_gpu:
    mov     rdi, rbx
    call    sys_close
.no_gpu:
    mov     rax, -1
.ret:
    add     rsp, 104
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; auto_cap_max_seq() - Smart dynamic max_seq budget for 12 GB RTX 3080 Ti / 24 GB RTX 3090
; Supports native GGUF v2/v3 & ASMBIN v2, FP16/FP32 KV-cache, and standalone --sim-vram-mb.
auto_cap_max_seq:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    ; 1. Resolve effective VRAM budget (honor --sim-vram-mb in standalone mode only)
    mov     rax, [rel g_gpu_vram_mib]
    cmp     qword [rel g_is_pid1], 0
    jne     .no_sim
    mov     rcx, [rel cfg_sim_vram_mb]
    test    rcx, rcx
    jz      .no_sim
    mov     rax, rcx
    mov     [rel g_eff_vram_mib], rax
    call    log_ts
    lea     rdi, [rel msg_sim_vram]
    call    con_cstr
    mov     rdi, [rel g_eff_vram_mib]
    call    con_u64
    lea     rdi, [rel msg_sim_vram2]
    call    con_cstr
    mov     rdi, [rel g_gpu_vram_mib]
    call    con_u64
    lea     rdi, [rel msg_sim_vram3]
    call    con_cstr
    jmp     .vram_ready
.no_sim:
    test    rax, rax
    jnz     .store_vram
    mov     rax, 12288                  ; conservative 12 GB assumption if NVRM query failed
.store_vram:
    mov     [rel g_eff_vram_mib], rax
.vram_ready:

    ; 2. Always pre-scan model metadata (for banner file_type & smart VRAM math)
    mov     rdi, [rel cfg_model]
    call    inspect_model_meta
    test    eax, eax
    jz      .done

    ; Honor explicit --max-seq if user passed it
    cmp     qword [rel cfg_max_seq_set], 0
    jne     .done

    ; Compute kv_per_tok = 2 * n_layers * n_kv_heads * head_dim * (kv_fp16 ? 2 : 4)
    mov     rax, [rel g_meta_n_layers]
    imul    rax, [rel g_meta_n_kv_heads]
    imul    rax, [rel g_meta_head_dim]
    test    rax, rax
    jz      .done
    cmp     dword [rel kv_fp16], 0
    jne     .kv_half
    shl     rax, 3                      ; * 8 (K+V * f32)
    jmp     .kv_ready
.kv_half:
    shl     rax, 2                      ; * 4 (K+V * f16)
.kv_ready:
    mov     r12, rax                    ; r12 = kv_per_tok

    ; usable_vram = (eff_vram_mib - VRAM_SAFETY_MIB) << 20
    mov     rbx, [rel g_eff_vram_mib]
    cmp     rbx, (VRAM_SAFETY_MIB + 512)
    jbe     .cap_min
    sub     rbx, VRAM_SAFETY_MIB
    shl     rbx, 20                     ; usable bytes

    ; raw_avail = usable_vram - model_weights_bytes
    mov     rcx, [rel g_meta_weights]
    cmp     rbx, rcx
    jbe     .cap_min
    sub     rbx, rcx                    ; rbx = raw_avail bytes

    ; hard_max = raw_avail / kv_per_tok -> r13
    mov     rax, rbx
    xor     edx, edx
    div     r12
    mov     r13, rax

    ; Target 25% of remaining free VRAM for KV-cache (leaves generous headroom & hits 16K/8K/4K tiers)
    mov     rax, rbx
    shr     rax, 2
    xor     edx, edx
    div     r12
    mov     r14, rax                    ; budget_toks
    cmp     r14, 1024
    jae     .budget_ok
    ; On very tight VRAM, allow up to 50% of remaining free VRAM so context stays usable
    mov     rax, rbx
    shr     rax, 1
    xor     edx, edx
    div     r12
    mov     r14, rax
.budget_ok:
    mov     rax, r14
    cmp     rax, r13
    jbe     .cand_ok
    mov     rax, r13
.cand_ok:
    ; Cap to DEFAULT_MAX_SEQ_CAP (16384) and model context_length
    cmp     rax, DEFAULT_MAX_SEQ_CAP
    jbe     .cap_ctx
    mov     rax, DEFAULT_MAX_SEQ_CAP
.cap_ctx:
    mov     rcx, [rel g_meta_ctx_len]
    test    rcx, rcx
    jz      .pow2_tier
    cmp     rax, rcx
    jbe     .pow2_tier
    mov     rax, rcx

.pow2_tier:
    cmp     rax, 16384
    jae     .t_16k
    cmp     rax, 8192
    jae     .t_8k
    cmp     rax, 4096
    jae     .t_4k
    cmp     rax, 2048
    jae     .t_2k
    cmp     rax, 1024
    jae     .t_1k
    cmp     r13, 512
    jae     .cap_min
    mov     rax, r13
    and     rax, -64
    cmp     rax, 256
    jae     .store_seq
    mov     eax, 256
    jmp     .store_seq
.t_16k:
    mov     eax, 16384
    jmp     .store_seq
.t_8k:
    mov     eax, 8192
    jmp     .store_seq
.t_4k:
    mov     eax, 4096
    jmp     .store_seq
.t_2k:
    mov     eax, 2048
    jmp     .store_seq
.t_1k:
    mov     eax, 1024
    jmp     .store_seq
.cap_min:
    mov     eax, 512

.store_seq:
    mov     [rel cfg_max_seq], rax
    call    log_ts
    lea     rdi, [rel msg_cap_seq]
    call    con_cstr
    mov     rdi, [rel cfg_max_seq]
    call    con_u64
    lea     rdi, [rel msg_cap_seq_kv]
    call    con_cstr
    cmp     dword [rel kv_fp16], 0
    jne     .log_f16
    lea     rdi, [rel str_kv_fp32_lbl]
    jmp     .log_kv
.log_f16:
    lea     rdi, [rel str_kv_fp16_lbl]
.log_kv:
    call    con_cstr
    lea     rdi, [rel msg_cap_seq_vram]
    call    con_cstr
    mov     rdi, [rel g_eff_vram_mib]
    call    con_u64
    lea     rdi, [rel msg_cap_seq_wt]
    call    con_cstr
    mov     rdi, [rel g_meta_weights]
    shr     rdi, 20
    call    con_u64
    lea     rdi, [rel msg_cap_seq2]
    call    con_cstr

.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Built-in Diagnostic & Appliance Commands
; ----------------------------------------------------------------------------

; cmd_do_dmesg()
cmd_do_dmesg:
    push    rbx
    lea     rdi, [rel msg_dmesg_hdr]
    call    con_cstr
    mov     edi, SYSLOG_ACTION_READ_ALL
    lea     rsi, [rel g_io_buf]
    mov     edx, 65535
    mov     eax, SYS_syslog
    syscall
    test    rax, rax
    jle     .done
    mov     rbx, rax
    ; Print tail (up to 8192 bytes) so serial/console stays crisp
    lea     rdi, [rel g_io_buf]
    cmp     rbx, 8192
    jbe     .wr
    add     rdi, rbx
    sub     rdi, 8192
    mov     rbx, 8192
.wr:
    mov     rsi, rbx
    call    con_write
    lea     rdi, [rel msg_nl]
    call    con_cstr
.done:
    pop     rbx
    ret

; cmd_do_lsmod()
cmd_do_lsmod:
    lea     rdi, [rel msg_lsmod_hdr]
    call    con_cstr
    lea     rdi, [rel path_modules]
    lea     rsi, [rel g_io_buf]
    mov     rdx, 32768
    call    read_file_to_buf
    test    rax, rax
    jle     .done
    lea     rdi, [rel g_io_buf]
    mov     rsi, rax
    call    con_write
.done:
    ret

; cmd_do_meminfo()
cmd_do_meminfo:
    push    rbx
    lea     rdi, [rel msg_mem_hdr]
    call    con_cstr
    lea     rdi, [rel path_meminfo]
    lea     rsi, [rel g_io_buf]
    mov     rdx, 2048
    call    read_file_to_buf
    test    rax, rax
    jle     .done
    ; Print first 6 lines
    lea     rbx, [rel g_io_buf]
    xor     ecx, ecx
    xor     edx, edx
.ln_lp:
    cmp     rdx, rax
    jae     .wr
    cmp     byte [rbx + rdx], 10
    jne     .ln_next
    inc     ecx
    cmp     ecx, 6
    jae     .wr_inc
.ln_next:
    inc     rdx
    jmp     .ln_lp
.wr_inc:
    inc     rdx
.wr:
    mov     rdi, rbx
    mov     rsi, rdx
    call    con_write
.done:
    pop     rbx
    ret

; strip_nl_inplace(rdi = str)
strip_nl_inplace:
.lp:
    movzx   eax, byte [rdi]
    test    al, al
    jz      .ret
    cmp     al, 10
    je      .zero
    cmp     al, 13
    je      .zero
    inc     rdi
    jmp     .lp
.zero:
    mov     byte [rdi], 0
.ret:
    ret

; cmd_do_lspci() - Enumerates PCI devices from /sys/bus/pci/devices/
cmd_do_lspci:
    push    rbx
    push    rbp
    push    r12
    push    r13
    lea     rdi, [rel msg_lspci_hdr]
    call    con_cstr

    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_pci_dir]
    mov     edx, O_RDONLY_DIR_CLOEXEC
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .done
    mov     r12, rax

.dents_lp:
    mov     edi, r12d
    lea     rsi, [rel g_dents_buf]
    mov     edx, 8192
    mov     eax, SYS_getdents64
    syscall
    test    rax, rax
    jle     .close_dir
    mov     r13, rax
    xor     ebx, ebx
.ent_lp:
    cmp     rbx, r13
    jae     .dents_lp
    lea     rbp, [rel g_dents_buf]
    add     rbp, rbx
    movzx   eax, word [rbp + DIRENT_RECLEN]
    add     rbx, rax
    lea     rsi, [rbp + DIRENT_NAME]
    cmp     byte [rsi], '.'
    je      .ent_lp

    ; Print BDF
    push    rsi
    mov     rdi, rsi
    call    con_cstr
    lea     rdi, [rel msg_sp2]
    call    con_cstr

    ; Build base path "/sys/bus/pci/devices/<bdf>" in g_path_tmp2
    lea     rdi, [rel g_path_tmp2]
    lea     rsi, [rel path_pci_dir]
    mov     rdx, 256
    call    str_copy
    lea     rdi, [rel g_path_tmp2]
    lea     rsi, [rel path_dev_slash + 4] ; "/"
    mov     rdx, 256
    call    str_cat
    pop     rsi
    lea     rdi, [rel g_path_tmp2]
    mov     rdx, 256
    call    str_cat

    ; Read vendor
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel g_path_tmp2]
    mov     rdx, 256
    call    str_copy
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel sub_vendor]
    mov     rdx, 256
    call    str_cat
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel g_read_small]
    mov     rdx, 32
    call    read_file_to_buf
    lea     rdi, [rel g_read_small]
    call    strip_nl_inplace
    lea     rdi, [rel g_read_small]
    call    con_cstr
    lea     rdi, [rel msg_colon]
    call    con_cstr

    ; Read device
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel g_path_tmp2]
    mov     rdx, 256
    call    str_copy
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel sub_device]
    mov     rdx, 256
    call    str_cat
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel g_read_small]
    mov     rdx, 32
    call    read_file_to_buf
    lea     rdi, [rel g_read_small]
    call    strip_nl_inplace
    ; Skip "0x" prefix if present for clean 0x10de:2204 look
    lea     rdi, [rel g_read_small]
    cmp     word [rdi], '0x'
    jne     .pr_dev
    add     rdi, 2
.pr_dev:
    call    con_cstr

    ; Read class
    lea     rdi, [rel msg_pci_class]
    call    con_cstr
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel g_path_tmp2]
    mov     rdx, 256
    call    str_copy
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel sub_class]
    mov     rdx, 256
    call    str_cat
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel g_read_small]
    mov     rdx, 32
    call    read_file_to_buf
    lea     rdi, [rel g_read_small]
    call    strip_nl_inplace
    lea     rdi, [rel g_read_small]
    call    con_cstr
    lea     rdi, [rel msg_nl]
    call    con_cstr
    jmp     .ent_lp

.close_dir:
    mov     rdi, r12
    call    sys_close
.done:
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cmd_do_reboot(edi = reboot_cmd: RESTART or POWER_OFF)
cmd_do_reboot:
    push    rbx
    mov     ebx, edi
    ; Safety guard: NEVER reboot/poweroff host when running as non-PID-1!
    cmp     qword [rel g_is_pid1], 0
    jne     .real_reboot
    lea     rdi, [rel msg_not_pid1_reb]
    call    con_cstr
    xor     edi, edi
    call    sys_exit_group

.real_reboot:
    cmp     ebx, LINUX_REBOOT_CMD_POWER_OFF
    je      .msg_po
    lea     rdi, [rel msg_rebooting]
    call    con_cstr
    jmp     .do_sync
.msg_po:
    lea     rdi, [rel msg_powering_off]
    call    con_cstr
.do_sync:
    ; Unmount read-only /mnt cleanly if mounted
    lea     rdi, [rel path_mnt]
    xor     esi, esi
    mov     eax, SYS_umount2
    syscall
    mov     eax, SYS_sync
    syscall
    mov     rdi, 100
    call    sleep_ms
    mov     edi, LINUX_REBOOT_MAGIC1
    mov     esi, LINUX_REBOOT_MAGIC2
    mov     edx, ebx
    xor     r10d, r10d
    mov     eax, SYS_reboot
    syscall
    ; Never return from PID 1
.halt_lp:
    mov     rdi, 1000
    call    sleep_ms
    jmp     .halt_lp

; cmd_do_stats()
cmd_do_stats:
    push    rbx
    lea     rdi, [rel msg_stats_hdr]
    call    con_cstr

    ; GPU line (Name [PCI BDF] | VRAM | GSP)
    lea     rdi, [rel msg_stats_gpu]
    call    con_cstr
    lea     rdi, [rel g_gpu_name_buf]
    call    con_cstr
    cmp     byte [rel g_gpu_bus_buf], 0
    je      .st_no_bdf
    lea     rdi, [rel msg_rdy_lbr]
    call    con_cstr
    lea     rdi, [rel g_gpu_bus_buf]
    call    con_cstr
    lea     rdi, [rel msg_rdy_rbr]
    call    con_cstr
    jmp     .st_vram
.st_no_bdf:
    lea     rdi, [rel msg_gpu_vram]
    call    con_cstr
.st_vram:
    mov     rdi, [rel g_gpu_vram_mib]
    call    con_u64
    lea     rdi, [rel msg_gpu_mib]
    call    con_cstr
    lea     rdi, [rel g_gpu_fw_buf]
    call    con_cstr
    lea     rdi, [rel msg_nl]
    call    con_cstr

    ; Model line (filename, format, dims)
    lea     rdi, [rel msg_stats_mod]
    call    con_cstr
    mov     rdi, [rel cfg_model]
    call    str_basename
    mov     rdi, rax
    call    con_cstr
    lea     rdi, [rel msg_model_mib1]
    call    con_cstr
    call    get_model_fmt_cstr
    mov     rdi, rax
    call    con_cstr
    lea     rdi, [rel msg_rdy_comma]
    call    con_cstr
    mov     rdi, [rel g_model_size]
    shr     rdi, 20
    call    con_u64
    lea     rdi, [rel msg_rdy_rp_pipe]
    call    con_cstr
    lea     rbx, [rel g_ctx]
    mov     rdi, [rbx + CTX_N_LAYERS]
    call    con_u64
    lea     rdi, [rel msg_rdy_L]
    call    con_cstr
    mov     rdi, [rbx + CTX_DIM]
    call    con_u64
    lea     rdi, [rel msg_rdy_d]
    call    con_cstr
    mov     rdi, [rbx + CTX_N_HEADS]
    call    con_u64
    lea     rdi, [rel msg_rdy_q]
    call    con_cstr
    mov     rdi, [rbx + CTX_N_KV_HEADS]
    call    con_u64
    lea     rdi, [rel msg_rdy_kv_nl]
    call    con_cstr

    ; KV-cache line
    lea     rdi, [rel msg_stats_kv]
    call    con_cstr
    cmp     dword [rel kv_fp16], 0
    jne     .st_f16
    lea     rdi, [rel str_kv_fp32_lbl]
    jmp     .st_kv_lbl
.st_f16:
    lea     rdi, [rel str_kv_fp16_lbl]
.st_kv_lbl:
    call    con_cstr
    lea     rdi, [rel msg_sp]
    call    con_cstr
    mov     rdi, [rel g_kv_pos]
    call    con_u64
    lea     rdi, [rel msg_you_p2]
    call    con_cstr
    mov     rdi, [rbx + CTX_MAX_SEQ]
    call    con_u64
    lea     rdi, [rel msg_stats_turns]
    call    con_cstr
    mov     rdi, [rel g_turns]
    call    con_u64
    lea     rdi, [rel msg_stats_turns2]
    call    con_cstr
    cmp     qword [rel cfg_think], 0
    je      .st_th_off
    lea     rdi, [rel msg_on]
    jmp     .st_th_pr
.st_th_off:
    lea     rdi, [rel msg_off]
.st_th_pr:
    call    con_cstr

    ; Last prefill
    lea     rdi, [rel msg_stats_last_pp]
    call    con_cstr
    mov     rdi, [rel g_last_pref_tok]
    mov     rsi, [rel g_last_pref_ns]
    call    print_rate_line

    ; Last decode
    lea     rdi, [rel msg_stats_last_dec]
    call    con_cstr
    mov     rdi, [rel g_last_dec_tok]
    mov     rsi, [rel g_last_dec_ns]
    call    print_rate_line

    ; Total decode
    lea     rdi, [rel msg_stats_tot_dec]
    call    con_cstr
    mov     rdi, [rel g_total_dec_tok]
    mov     rsi, [rel g_total_dec_ns]
    call    print_rate_line

    lea     rdi, [rel msg_stats_bin]
    call    con_cstr
    mov     rdi, [rel g_bin_size]
    add     rdi, 1023
    shr     rdi, 10
    call    con_u64
    lea     rdi, [rel msg_stats_bin_end]
    call    con_cstr
    pop     rbx
    ret

; cmd_do_bench() - Built-in live console benchmark (128-tok prefill + 64-tok decode)
cmd_do_bench:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6*8 + 8 + 8 = 64 (16B aligned)

    lea     rbx, [rel g_ctx]
    cmp     qword [rbx + CTX_MAX_SEQ], (BENCH_PP_TOKS + BENCH_TG_TOKS + 4)
    jae     .len_ok
    lea     rdi, [rel msg_bench_short]
    call    con_cstr
    jmp     .done

.len_ok:
    lea     rdi, [rel msg_bench_hdr]
    call    con_cstr
    cmp     dword [rel kv_fp16], 0
    jne     .b_f16
    lea     rdi, [rel str_kv_fp32_lbl]
    jmp     .b_hdr2
.b_f16:
    lea     rdi, [rel str_kv_fp16_lbl]
.b_hdr2:
    call    con_cstr
    lea     rdi, [rel msg_bench_hdr2]
    call    con_cstr

    ; Quick 1-token warmup (overwritten by pos=0 prefill below)
    mov     edi, 100
    xor     esi, esi
    mov     edx, 1
    call    gpu_forward

    ; Fill 128 valid token IDs in CTX_BUF_PROMPT
    mov     rbp, [rbx + CTX_BUF_PROMPT]
    xor     ecx, ecx
.fill_lp:
    cmp     rcx, BENCH_PP_TOKS
    jae     .run_pp
    lea     eax, [ecx + 100]
    and     eax, 0x3fff
    cmp     rax, [rbx + CTX_VOCAB_SIZE]
    jb      .store_id
    xor     edx, edx
    div     qword [rbx + CTX_VOCAB_SIZE]
    mov     eax, edx
.store_id:
    mov     [rbp + rcx*4], eax
    inc     rcx
    jmp     .fill_lp

.run_pp:
    call    sys_clock_ns
    mov     r14, rax                    ; t0
    mov     rdi, rbp
    mov     rsi, BENCH_PP_TOKS
    xor     edx, edx                    ; start_pos = 0
    mov     ecx, 1                      ; compute_logits = 1
    call    gpu_prefill_batch
    cmp     eax, -1
    je      .bench_err
    mov     r15d, eax                   ; first generated token
    call    sys_clock_ns
    sub     rax, r14
    mov     r12, rax                    ; pp_ns

    ; Run 64 decode steps ignoring EOS for exact tg64 measurement
    call    sys_clock_ns
    mov     r14, rax                    ; t0
    mov     r13, BENCH_PP_TOKS
    xor     ebp, ebp
.dec_lp:
    cmp     rbp, BENCH_TG_TOKS
    jae     .dec_done
    mov     eax, r15d
    cmp     rax, [rbx + CTX_VOCAB_SIZE]
    jb      .tok_ok
    mov     r15d, 100
.tok_ok:
    mov     edi, r15d
    mov     rsi, r13
    mov     edx, 1
    call    gpu_forward
    cmp     eax, -1
    je      .bench_err
    mov     r15d, eax
    inc     r13
    inc     rbp
    jmp     .dec_lp

.dec_done:
    call    sys_clock_ns
    sub     rax, r14
    mov     r13, rax                    ; dec_ns

    ; Update stats and reset KV-cache cleanly
    mov     qword [rel g_last_pref_tok], BENCH_PP_TOKS
    mov     [rel g_last_pref_ns], r12
    mov     qword [rel g_last_dec_tok], BENCH_TG_TOKS
    mov     [rel g_last_dec_ns], r13
    mov     qword [rel g_kv_pos], 0
    mov     qword [rel g_turns], 0

    lea     rdi, [rel msg_bench_pp]
    call    con_cstr
    mov     rdi, BENCH_PP_TOKS
    mov     rsi, r12
    call    print_rate_line

    lea     rdi, [rel msg_bench_tg]
    call    con_cstr
    mov     rdi, BENCH_TG_TOKS
    mov     rsi, r13
    call    print_rate_line

    lea     rdi, [rel msg_bench_done]
    call    con_cstr
    jmp     .done

.bench_err:
    mov     qword [rel g_kv_pos], 0
    mov     qword [rel g_turns], 0
    lea     rdi, [rel msg_pref_err]
    call    con_cstr

.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; print_ready_banner() - Crisp ANSI colorized v2 status banner after model load
print_ready_banner:
    push    rbx
    lea     rbx, [rel g_ctx]

    lea     rdi, [rel msg_rdy_top]
    call    con_cstr

    ; Title + static binary size + 0 libs / 0 CUDA / PID 1 (or Standalone)
    lea     rdi, [rel msg_rdy_title]
    call    con_cstr
    mov     rdi, [rel g_bin_size]
    add     rdi, 1023
    shr     rdi, 10
    call    con_u64
    lea     rdi, [rel msg_rdy_kb]
    call    con_cstr
    cmp     qword [rel g_is_pid1], 0
    je      .is_std
    lea     rdi, [rel msg_rdy_pid1]
    jmp     .pr_mode
.is_std:
    lea     rdi, [rel msg_rdy_std]
.pr_mode:
    call    con_cstr

    lea     rdi, [rel msg_rdy_sep]
    call    con_cstr

    ; GPU line: Name [PCI BDF] | VRAM MiB | GSP version
    lea     rdi, [rel msg_rdy_gpu]
    call    con_cstr
    lea     rdi, [rel g_gpu_name_buf]
    call    con_cstr
    lea     rdi, [rel msg_rdy_lbr]
    call    con_cstr
    lea     rdi, [rel g_gpu_bus_buf]
    call    con_cstr
    lea     rdi, [rel msg_rdy_rbr]
    call    con_cstr
    mov     rdi, [rel g_gpu_vram_mib]
    call    con_u64
    lea     rdi, [rel msg_rdy_vram_gsp]
    call    con_cstr
    lea     rdi, [rel g_gpu_fw_buf]
    call    con_cstr
    lea     rdi, [rel msg_nl]
    call    con_cstr

    ; Model line: filename (format, MiB) | layersL / dimd / nHeadsQ:nKVHeadsKV
    lea     rdi, [rel msg_rdy_mod]
    call    con_cstr
    mov     rdi, [rel cfg_model]
    call    str_basename
    mov     rdi, rax
    call    con_cstr
    lea     rdi, [rel msg_rdy_lp]
    call    con_cstr
    call    get_model_fmt_cstr
    mov     rdi, rax
    call    con_cstr
    lea     rdi, [rel msg_rdy_comma]
    call    con_cstr
    mov     rdi, [rel g_model_size]
    shr     rdi, 20
    call    con_u64
    lea     rdi, [rel msg_rdy_rp_pipe]
    call    con_cstr
    mov     rdi, [rbx + CTX_N_LAYERS]
    call    con_u64
    lea     rdi, [rel msg_rdy_L]
    call    con_cstr
    mov     rdi, [rbx + CTX_DIM]
    call    con_u64
    lea     rdi, [rel msg_rdy_d]
    call    con_cstr
    mov     rdi, [rbx + CTX_N_HEADS]
    call    con_u64
    lea     rdi, [rel msg_rdy_q]
    call    con_cstr
    mov     rdi, [rbx + CTX_N_KV_HEADS]
    call    con_u64
    lea     rdi, [rel msg_rdy_kv_nl]
    call    con_cstr

    ; KV + QMD + load time line
    lea     rdi, [rel msg_rdy_eng]
    call    con_cstr
    cmp     dword [rel kv_fp16], 0
    jne     .b_kv16
    lea     rdi, [rel str_kv_fp32]
    jmp     .b_kv_pr
.b_kv16:
    lea     rdi, [rel str_kv_fp16]
.b_kv_pr:
    call    con_cstr
    mov     rdi, [rbx + CTX_MAX_SEQ]
    call    con_u64
    lea     rdi, [rel msg_rdy_qmds_sep]
    call    con_cstr
    lea     rax, [rel g_gmod]
    mov     edi, [rax + GMOD_NUM_QMDS_DEC]
    call    con_u64
    lea     rdi, [rel msg_rdy_qmds_mid]
    call    con_cstr
    lea     rax, [rel g_gmod]
    mov     edi, [rax + GMOD_NUM_QMDS_BPL]
    call    con_u64
    lea     rdi, [rel msg_rdy_qmds_end]
    call    con_cstr
    vcvtsi2sd xmm0, xmm0, qword [rel g_load_ns]
    vdivsd  xmm0, xmm0, [rel d_1e6]
    call    con_f64_2dp
    lea     rdi, [rel msg_ms_nl]
    call    con_cstr

    lea     rdi, [rel msg_rdy_bot]
    call    con_cstr
    pop     rbx
    ret

; print_rate_line(rdi = tokens, rsi = elapsed_ns) -> prints "N tok in X.XX ms (Y.YY tok/s)\n"
print_rate_line:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
    mov     rdi, rbx
    call    con_u64
    lea     rdi, [rel msg_stats_in]
    call    con_cstr
    vcvtsi2sd xmm0, xmm0, r12
    vdivsd  xmm0, xmm0, [rel d_1e6]
    call    con_f64_2dp
    lea     rdi, [rel msg_stats_ms]
    call    con_cstr
    test    r12, r12
    jz      .zero_tps
    vcvtsi2sd xmm0, xmm0, rbx
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vcvtsi2sd xmm1, xmm1, r12
    vdivsd  xmm0, xmm0, xmm1
    jmp     .pr_tps
.zero_tps:
    vxorpd  xmm0, xmm0, xmm0
.pr_tps:
    call    con_f64_2dp
    lea     rdi, [rel msg_stats_tps]
    call    con_cstr
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Unified Dual-Format Prompt Encoder (GGUF BPE+Pretokenizer vs ASMBIN BPE)
; encode_chat_prompt(rdi = text, rsi = out_toks, rdx = max_toks,
;                    rcx = raw_mode, r8 = think_mode, r9 = is_first_turn)
; -> rax = n_toks (>= 0), or -1 on insufficient capacity (zero truncation!)
; ----------------------------------------------------------------------------
encode_chat_prompt:
    cmp     qword [rel gg_arch], 0
    jne     gg_encode_prompt            ; exact GGUF pretokenizer + special tokens + BPE!
    ; Legacy ASMBIN v2 tokenizer path: encode into an untruncated temporary buffer
    ; first (matching 07-gpu-sass/main.asm) so overlong prompts are strictly rejected
    ; rather than silently truncated or overflowing CTX_BUF_PROMPT.
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6*8 + 8 + 8 = 64 (16B aligned)

    mov     rbx, rdi                    ; text
    mov     r12, rsi                    ; out_toks
    mov     r13, rdx                    ; max_toks (caller's actual capacity)
    mov     r14, rcx                    ; raw_mode
    mov     r15, r8                     ; think_mode

    mov     rdi, rbx
    call    str_len
    lea     rbp, [rax + 16]             ; tmp_cap >= len + 12 framing tokens
    lea     rdi, [rbp * 4]
    call    sys_mmap_anon
    test    rax, rax
    js      .asm_overflow
    push    rax                         ; [rsp] = tmp_buf (aligned after sub rsp, 8 below? keep balanced)
    sub     rsp, 8                      ; restore 16B alignment before call

    mov     rdi, rbx                    ; text
    mov     rsi, rax                    ; tmp_buf
    mov     rdx, rbp                    ; tmp_cap
    mov     rcx, r14                    ; raw_mode
    mov     r8,  r15                    ; think_mode
    call    tok_build_chat_prompt
    mov     r14, rax                    ; r14 = exact encoded token count

    add     rsp, 8
    pop     r15                         ; r15 = tmp_buf

    cmp     r14, r13                    ; exact n_toks > max_toks?
    ja      .asm_unmap_overflow

    ; Fits cleanly inside caller's allocated out_toks[0..max_toks-1]
    mov     rdi, r12
    mov     rsi, r15
    mov     rcx, r14
    rep     movsd

    mov     rdi, r15
    lea     rsi, [rbp * 4]
    call    sys_munmap
    mov     rax, r14
    jmp     .asm_ret

.asm_unmap_overflow:
    mov     rdi, r15
    lea     rsi, [rbp * 4]
    call    sys_munmap
.asm_overflow:
    mov     rax, -1
.asm_ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; GPU + Model Init Wrapper (called on boot & /retry)
; try_init_gpu_engine() -> eax = 1 on success, 0 on failure
; ----------------------------------------------------------------------------
try_init_gpu_engine:
    push    rbx
    push    r12
    push    r13

    mov     qword [rel g_gpu_ready], 0

    ; Ensure model exists and header magic is valid (GGUF v2/v3 or ASMBIN v2)
    cmp     qword [rel cfg_model], 0
    jne     .verify_explicit_model
    call    discover_model
    test    rax, rax
    jz      .fail
    jmp     .have_model_path

.verify_explicit_model:
    mov     rdi, [rel cfg_model]
    call    check_model_file
    test    rax, rax
    jnz     .explicit_ok
    call    log_ts
    lea     rdi, [rel msg_model_bad]
    call    con_cstr
    jmp     .fail
.explicit_ok:
    mov     [rel g_model_size], rax
    mov     [rel g_model_fmt], rdx
    mov     ecx, [rel g_hdr_buf + 4]
    mov     [rel g_model_ver], rcx

.have_model_path:
    ; Probe PCI-ordered GPU presence & exact VRAM (12 GB RTX 3080 Ti vs 24 GB RTX 3090)
    mov     edi, [rel cfg_gpu_idx]
    call    probe_gpu_vram
    test    rax, rax
    js      .no_gpu_found

    ; Smart dynamic max_seq budget for detected (or simulated) VRAM & FP16/FP32 KV-cache
    call    auto_cap_max_seq

    ; Load model weights into GDDR6X VRAM + bake SM86 QMD graphs
    call    sys_clock_ns
    mov     r12, rax                    ; t0

    mov     rdi, [rel cfg_model]
    mov     rsi, [rel cfg_max_seq]
    mov     edx, [rel cfg_gpu_idx]
    call    gpu_model_init
    test    rax, rax
    jns     .init_ok

    neg     rax
    push    rax
    call    log_ts
    lea     rdi, [rel msg_load_err]
    call    con_cstr
    pop     rdi
    call    con_u64
    lea     rdi, [rel msg_rm_err]
    call    con_cstr
    lea     rax, [rel g_gpu]
    mov     edi, [rax + GPU_LAST_ERR]
    call    con_u64
    lea     rdi, [rel msg_nl]
    call    con_cstr
    jmp     .fail

.no_gpu_found:
    call    log_ts
    lea     rdi, [rel msg_no_gpu]
    call    con_cstr
    jmp     .fail

.init_ok:
    call    sys_clock_ns
    sub     rax, r12
    mov     r13, rax                    ; load_ns
    mov     [rel g_load_ns], r13
    mov     qword [rel g_gpu_ready], 1
    mov     qword [rel g_kv_pos], 0
    mov     qword [rel g_turns], 0

    ; Print crisp ANSI v2 system card
    call    print_ready_banner

    mov     eax, 1
    pop     r13
    pop     r12
    pop     rbx
    ret

.fail:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Interactive Multi-Turn Chat Loop (Persistent FP16/FP32 KV-Cache!)
; ----------------------------------------------------------------------------
run_interactive_chat:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 6*8 + 24 + 8 = 80 (16B aligned); [rsp+0] = turn_limit

    cmp     qword [rel g_is_pid1], 0
    je      .show_cli_help
    call    log_ts
    lea     rdi, [rel msg_boot_ready]
    call    con_cstr
    call    sys_clock_ns
    sub     rax, [rel g_t_boot_0]
    vcvtsi2sd xmm0, xmm0, rax
    vdivsd  xmm0, xmm0, [rel d_1e6]
    call    con_f64_2dp
    lea     rdi, [rel msg_ms_nl]
    call    con_cstr
    lea     rdi, [rel msg_chat_help]
    call    con_cstr
    jmp     .chat_lp

.show_cli_help:
    lea     rdi, [rel msg_cli_help]
    call    con_cstr

.chat_lp:
    ; Print "You [kv=X/Y]> "
    lea     rdi, [rel msg_you_p1]
    call    con_cstr
    mov     rdi, [rel g_kv_pos]
    call    con_u64
    lea     rdi, [rel msg_you_p2]
    call    con_cstr
    lea     rax, [rel g_ctx]
    mov     rdi, [rax + CTX_MAX_SEQ]
    call    con_u64
    lea     rdi, [rel msg_you_p3]
    call    con_cstr

    lea     rdi, [rel g_input_buf]
    mov     rsi, 4096
    call    con_read_line
    test    rax, rax
    js      .chat_eof
    jz      .chat_lp                    ; empty line -> reprompt

    ; Check slash commands
    cmp     byte [rel g_input_buf], '/'
    jne     .do_turn

    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_bench]
    call    str_eq
    test    eax, eax
    jz      .chk_c_clear
    call    cmd_do_bench
    jmp     .chat_lp

.chk_c_clear:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_clear]
    call    str_eq
    test    eax, eax
    jz      .chk_c_stats
    mov     qword [rel g_kv_pos], 0
    mov     qword [rel g_turns], 0
    cmp     qword [rel g_is_pid1], 0
    je      .cl_msg
    lea     rdi, [rel ansi_clear]
    call    con_cstr
    call    print_ready_banner
.cl_msg:
    lea     rdi, [rel msg_cleared]
    call    con_cstr
    jmp     .chat_lp

.chk_c_stats:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_stats]
    call    str_eq
    test    eax, eax
    jz      .chk_c_think
    call    cmd_do_stats
    jmp     .chat_lp

.chk_c_think:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_think]
    call    str_eq
    test    eax, eax
    jz      .chk_c_dmesg
    xor     qword [rel cfg_think], 1
    cmp     qword [rel cfg_think], 0
    je      .th_off_msg
    lea     rdi, [rel msg_think_on]
    jmp     .th_pr
.th_off_msg:
    lea     rdi, [rel msg_think_off]
.th_pr:
    call    con_cstr
    jmp     .chat_lp

.chk_c_dmesg:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_dmesg]
    call    str_eq
    test    eax, eax
    jz      .chk_c_lspci
    call    cmd_do_dmesg
    jmp     .chat_lp

.chk_c_lspci:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_lspci]
    call    str_eq
    test    eax, eax
    jz      .chk_c_lsmod
    call    cmd_do_lspci
    jmp     .chat_lp

.chk_c_lsmod:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_lsmod]
    call    str_eq
    test    eax, eax
    jz      .chk_c_mem
    call    cmd_do_lsmod
    jmp     .chat_lp

.chk_c_mem:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_mem]
    call    str_eq
    test    eax, eax
    jz      .chk_c_help
    call    cmd_do_meminfo
    jmp     .chat_lp

.chk_c_help:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_help]
    call    str_eq
    test    eax, eax
    jz      .chk_c_reboot
    cmp     qword [rel g_is_pid1], 0
    je      .h_cli
    lea     rdi, [rel msg_chat_help]
    jmp     .h_pr
.h_cli:
    lea     rdi, [rel msg_cli_help]
.h_pr:
    call    con_cstr
    jmp     .chat_lp

.chk_c_reboot:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_reboot]
    call    str_eq
    test    eax, eax
    jz      .chk_c_poweroff
    mov     edi, LINUX_REBOOT_CMD_RESTART
    call    cmd_do_reboot
    jmp     .chat_lp

.chk_c_poweroff:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_poweroff]
    call    str_eq
    test    eax, eax
    jz      .chk_c_quit
    mov     edi, LINUX_REBOOT_CMD_POWER_OFF
    call    cmd_do_reboot
    jmp     .chat_lp

.chk_c_quit:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_quit]
    call    str_eq
    test    eax, eax
    jnz     .do_quit
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_exit]
    call    str_eq
    test    eax, eax
    jz      .bad_cmd
.do_quit:
    cmp     qword [rel g_is_pid1], 0
    je      .chat_eof
    lea     rdi, [rel msg_no_exit_pid1]
    call    con_cstr
    jmp     .chat_lp

.bad_cmd:
    lea     rdi, [rel msg_unknown_cmd]
    call    con_cstr
    jmp     .chat_lp

; --- Execute Multi-Turn Inference with Persistent KV-Cache ---
.do_turn:
    lea     rbx, [rel g_ctx]
    ; Reserve 3 slots (2 for llama) for last-token KV sync + closing <|im_end|> + \n
    mov     rax, [rbx + CTX_MAX_SEQ]
    mov     edx, 3
    cmp     qword [rel gg_arch], 1
    jne     .tl_sub
    mov     edx, 2
.tl_sub:
    sub     rax, rdx
    jc      .ctx_full
    mov     [rsp + 0], rax              ; turn_limit

    ; Remaining prompt token budget = turn_limit - kv_pos (uses actual CTX_MAX_SEQ minus reserve)
    sub     rax, [rel g_kv_pos]
    jbe     .ctx_full

    ; Unified GGUF / ASMBIN ChatML encoder
    lea     rdi, [rel g_input_buf]
    mov     rsi, [rbx + CTX_BUF_PROMPT]
    mov     rdx, rax                    ; remaining capacity (<= CTX_MAX_SEQ - reserve)
    xor     ecx, ecx                    ; raw = 0
    mov     r8,  [rel cfg_think]
    xor     r9d, r9d
    cmp     qword [rel g_kv_pos], 0
    sete    r9b                         ; is_first_turn = (kv_pos == 0)
    call    encode_chat_prompt
    test    rax, rax
    jle     .ctx_full
    mov     r12, rax                    ; r12 = n_new_tokens

    ; Verify room for prompt + at least 1 generated token
    mov     rax, [rel g_kv_pos]
    add     rax, r12
    cmp     rax, [rsp + 0]
    jb      .kv_room_ok
.ctx_full:
    lea     rdi, [rel msg_ctx_full]
    call    con_cstr
    jmp     .chat_lp

.kv_room_ok:
    ; Incremental Batched Tensor Core Prefill from start_pos = g_kv_pos!
    call    sys_clock_ns
    mov     r14, rax                    ; t_pref_0

    mov     rdi, [rbx + CTX_BUF_PROMPT]
    mov     rsi, r12                    ; n_new_tokens
    mov     rdx, [rel g_kv_pos]         ; start_pos = persistent kv_pos!
    mov     ecx, 1                      ; compute_logits = 1
    call    gpu_prefill_batch
    cmp     eax, -1
    je      .chat_pref_err
    mov     r15d, eax                   ; r15d = first generated token

    call    sys_clock_ns
    sub     rax, r14
    mov     [rel g_last_pref_tok], r12
    mov     [rel g_last_pref_ns], rax

    add     [rel g_kv_pos], r12
    mov     r13, [rel g_kv_pos]         ; r13 = live kv_pos

    ; Stream Assistant reply token-by-token
    lea     rdi, [rel msg_asst]
    call    con_cstr

    call    sys_clock_ns
    mov     r14, rax                    ; t_dec_0
    xor     ebp, ebp                    ; n_gen = 0
    xor     r12d, r12d                  ; hit_eos = 0

.dec_lp:
    cmp     rbp, [rel cfg_max_gen]
    jae     .dec_done
    cmp     r13, [rsp + 0]
    jae     .dec_done

    ; Check GGUF im_end / Llama eot_id + model EOS tokens
    cmp     qword [rel gg_arch], 0
    je      .dec_ctx_eos
    cmp     r15d, [rel gg_im_end]
    je      .hit_eos
.dec_ctx_eos:
    cmp     r15, [rbx + CTX_EOS_1]
    je      .hit_eos
    cmp     r15, [rbx + CTX_EOS_2]
    je      .hit_eos

    inc     rbp
    mov     edi, r15d
    call    con_write_tok

    cmp     rbp, [rel cfg_max_gen]
    jae     .dec_done
    cmp     r13, [rsp + 0]
    jae     .dec_done

    ; Single BAR0 doorbell -> chained SM86 SASS decode graph
    mov     edi, r15d
    mov     rsi, r13
    mov     edx, 1
    call    gpu_forward
    cmp     eax, -1
    je      .dec_done
    mov     r15d, eax
    inc     r13
    jmp     .dec_lp

.chat_pref_err:
    lea     rdi, [rel msg_pref_err]
    call    con_cstr
    jmp     .chat_lp

.hit_eos:
    mov     r12d, 1

.dec_done:
    call    sys_clock_ns
    sub     rax, r14                    ; rax = dec_ns
    mov     r14, rax

    ; Sync trailing token + close assistant turn in KV-cache (exact parity with 07-gpu-sass!)
    test    r12d, r12d
    jnz     .close_turn_eos
    test    rbp, rbp
    jz      .kv_synced
    cmp     r13, [rbx + CTX_MAX_SEQ]
    jae     .kv_synced
    mov     edi, r15d
    mov     rsi, r13
    xor     edx, edx                    ; compute_logits = 0
    call    gpu_forward
    inc     r13

.close_turn_eos:
    cmp     r13, [rbx + CTX_MAX_SEQ]
    jae     .kv_synced
    mov     edi, TOK_IM_END
    cmp     qword [rel gg_arch], 0
    je      .feed_end
    mov     edi, [rel gg_im_end]
    test    edi, edi
    jns     .feed_end
    mov     edi, [rbx + CTX_EOS_1]
.feed_end:
    mov     rsi, r13
    xor     edx, edx
    call    gpu_forward
    inc     r13

    cmp     qword [rel gg_arch], 1      ; Llama uses <|eot_id|> without extra \n
    je      .kv_synced
    cmp     r13, [rbx + CTX_MAX_SEQ]
    jae     .kv_synced
    mov     edi, TOK_NL
    cmp     qword [rel gg_arch], 0
    je      .feed_nl
    mov     edi, [rel gg_newline]
.feed_nl:
    mov     rsi, r13
    xor     edx, edx
    call    gpu_forward
    inc     r13

.kv_synced:
    mov     [rel g_kv_pos], r13
    inc     qword [rel g_turns]

    ; Exact decode step count: rbp if EOS ended the loop (last emitted tok ran forward),
    ; else max(0, rbp - 1) when max_gen/limit stopped before the final forward.
    mov     rax, rbp
    test    r12d, r12d
    jnz     .dec_save
    cmp     rax, 1
    jbe     .dec_z
    dec     rax
    jmp     .dec_save
.dec_z:
    xor     eax, eax
.dec_save:
    mov     [rel g_last_dec_tok], rax
    mov     [rel g_last_dec_ns], r14
    add     [rel g_total_dec_tok], rax
    add     [rel g_total_dec_ns], r14

    ; Print clean muted dim status line:
    ; [prefill: X tok @ Y tok/s | decode: A tok @ B tok/s | kv: pos/max]
    lea     rdi, [rel msg_footer_pp]
    call    con_cstr
    mov     rdi, [rel g_last_pref_tok]
    call    con_u64
    lea     rdi, [rel msg_footer_at]
    call    con_cstr
    mov     rax, [rel g_last_pref_ns]
    test    rax, rax
    jz      .pp_z
    vcvtsi2sd xmm0, xmm0, qword [rel g_last_pref_tok]
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vcvtsi2sd xmm1, xmm1, rax
    vdivsd  xmm0, xmm0, xmm1
    jmp     .pp_pr
.pp_z:
    vxorpd  xmm0, xmm0, xmm0
.pp_pr:
    call    con_f64_2dp

    lea     rdi, [rel msg_footer_dec]
    call    con_cstr
    mov     rdi, [rel g_last_dec_tok]
    call    con_u64
    lea     rdi, [rel msg_footer_at]
    call    con_cstr
    mov     rax, [rel g_last_dec_ns]
    test    rax, rax
    jz      .dc_z
    vcvtsi2sd xmm0, xmm0, qword [rel g_last_dec_tok]
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vcvtsi2sd xmm1, xmm1, rax
    vdivsd  xmm0, xmm0, xmm1
    jmp     .dc_pr
.dc_z:
    vxorpd  xmm0, xmm0, xmm0
.dc_pr:
    call    con_f64_2dp

    lea     rdi, [rel msg_footer_kv]
    call    con_cstr
    mov     rdi, [rel g_kv_pos]
    call    con_u64
    lea     rdi, [rel msg_you_p2]
    call    con_cstr
    mov     rdi, [rbx + CTX_MAX_SEQ]
    call    con_u64
    lea     rdi, [rel msg_footer_end]
    call    con_cstr
    jmp     .chat_lp

.chat_eof:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Safe PID 1 Diagnostic Shell (when no GPU is present, e.g. QEMU+OVMF test)
; NEVER returns or exits PID 1!
; ----------------------------------------------------------------------------
run_diag_shell:
    call    cmd_do_lspci
    lea     rdi, [rel msg_diag_banner]
    call    con_cstr
    call    log_ts
    lea     rdi, [rel msg_boot_ready]
    call    con_cstr
    call    sys_clock_ns
    sub     rax, [rel g_t_boot_0]
    vcvtsi2sd xmm0, xmm0, rax
    vdivsd  xmm0, xmm0, [rel d_1e6]
    call    con_f64_2dp
    lea     rdi, [rel msg_ms_nl]
    call    con_cstr

.diag_lp:
    lea     rdi, [rel msg_diag_prompt]
    call    con_cstr
    lea     rdi, [rel g_input_buf]
    mov     rsi, 4096
    call    con_read_line
    test    rax, rax
    jle     .diag_lp

    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_dmesg]
    call    str_eq
    test    eax, eax
    jz      .d_lspci
    call    cmd_do_dmesg
    jmp     .diag_lp

.d_lspci:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_lspci]
    call    str_eq
    test    eax, eax
    jz      .d_lsmod
    call    cmd_do_lspci
    jmp     .diag_lp

.d_lsmod:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_lsmod]
    call    str_eq
    test    eax, eax
    jz      .d_mem
    call    cmd_do_lsmod
    jmp     .diag_lp

.d_mem:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_mem]
    call    str_eq
    test    eax, eax
    jz      .d_retry
    call    cmd_do_meminfo
    jmp     .diag_lp

.d_retry:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_retry]
    call    str_eq
    test    eax, eax
    jz      .d_help
    call    try_init_gpu_engine
    test    eax, eax
    jz      .diag_lp
    call    run_interactive_chat
    jmp     .diag_lp

.d_help:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_help]
    call    str_eq
    test    eax, eax
    jz      .d_reboot
    lea     rdi, [rel msg_diag_banner]
    call    con_cstr
    jmp     .diag_lp

.d_reboot:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_reboot]
    call    str_eq
    test    eax, eax
    jz      .d_poweroff
    mov     edi, LINUX_REBOOT_CMD_RESTART
    call    cmd_do_reboot
    jmp     .diag_lp

.d_poweroff:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_poweroff]
    call    str_eq
    test    eax, eax
    jz      .d_unknown
    mov     edi, LINUX_REBOOT_CMD_POWER_OFF
    call    cmd_do_reboot
    jmp     .diag_lp

.d_unknown:
    lea     rdi, [rel msg_unknown_cmd]
    call    con_cstr
    jmp     .diag_lp

; ----------------------------------------------------------------------------
; One-Shot Benchmark / Prompt Mode (for CLI -p / --bench-pp verification)
; ----------------------------------------------------------------------------
run_oneshot_mode:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 16B aligned: [rsp+0]=pref_ns, [rsp+8]=dec_ns, [rsp+16]=hit_eos

    lea     rbx, [rel g_ctx]
    mov     r12, [rel cfg_bench_pp]
    test    r12, r12
    jz      .os_tok
    cmp     r12, [rbx + CTX_MAX_SEQ]
    jbe     .os_bp_ok
    mov     r12, [rbx + CTX_MAX_SEQ]
.os_bp_ok:
    mov     rbp, [rbx + CTX_BUF_PROMPT]
    xor     ecx, ecx
.os_bp_lp:
    cmp     rcx, r12
    jae     .os_ready
    lea     eax, [ecx + 100]
    and     eax, 0x3fff
    cmp     rax, [rbx + CTX_VOCAB_SIZE]
    jb      .os_bp_store
    xor     edx, edx
    div     qword [rbx + CTX_VOCAB_SIZE]
    mov     eax, edx
.os_bp_store:
    mov     [rbp + rcx*4], eax
    inc     rcx
    jmp     .os_bp_lp

.os_tok:
    mov     rdi, [rel cfg_prompt]
    mov     rsi, [rbx + CTX_BUF_PROMPT]
    mov     rdx, [rbx + CTX_MAX_SEQ]
    mov     rcx, [rel cfg_raw]
    mov     r8,  [rel cfg_think]
    mov     r9d, 1                      ; first turn (adds BOS if GGUF requires it)
    call    encode_chat_prompt
    test    rax, rax
    js      .os_ctx_err
    jz      .os_done_ok
    mov     r12, rax

.os_ready:
    test    r12, r12
    jz      .os_done_ok

    call    sys_clock_ns
    mov     r14, rax
    xor     r13d, r13d
    mov     rbp, [rbx + CTX_BUF_PROMPT]
    xor     r15d, r15d

    cmp     qword [rel cfg_pp_serial], 0
    jne     .os_pref_ser
    cmp     r12, 2
    jb      .os_pref_ser

    mov     rdi, rbp
    mov     rsi, r12
    xor     edx, edx
    mov     ecx, 1
    cmp     qword [rel cfg_max_gen], 0
    jne     .os_do_bp
    xor     ecx, ecx
.os_do_bp:
    call    gpu_prefill_batch
    cmp     eax, -1
    je      .os_pref_err
    mov     r15d, eax
    mov     r13, r12
    jmp     .os_pref_done

.os_pref_ser:
    cmp     r13, r12
    jae     .os_pref_done
    mov     edi, [rbp + r13*4]
    mov     rsi, r13
    xor     edx, edx
    lea     rax, [r13 + 1]
    cmp     rax, r12
    jne     .os_pf_call
    cmp     qword [rel cfg_max_gen], 0
    je      .os_pf_call
    mov     edx, 1
.os_pf_call:
    call    gpu_forward
    cmp     eax, -1
    je      .os_pref_err
    mov     r15d, eax
    inc     r13
    jmp     .os_pref_ser

.os_pref_done:
    call    sys_clock_ns
    sub     rax, r14
    mov     [rsp + 0], rax              ; pref_ns
    mov     qword [rsp + 16], 0         ; hit_eos = 0

    ; Prefill succeeded; now print prompt token count & output banner before decoding
    lea     rdi, [rel msg_prompt_tok]
    call    con_cstr
    mov     rdi, r12
    call    con_u64
    lea     rdi, [rel msg_sep]
    call    con_cstr

    call    sys_clock_ns
    mov     r14, rax
    xor     ebp, ebp
.os_dec_lp:
    cmp     rbp, [rel cfg_max_gen]
    jae     .os_dec_done
    cmp     r13, [rbx + CTX_MAX_SEQ]
    jae     .os_dec_done
    cmp     qword [rel gg_arch], 0
    je      .os_ctx_eos
    cmp     r15d, [rel gg_im_end]
    je      .os_hit_eos
.os_ctx_eos:
    cmp     r15, [rbx + CTX_EOS_1]
    je      .os_hit_eos
    cmp     r15, [rbx + CTX_EOS_2]
    je      .os_hit_eos

    mov     rax, [rbx + CTX_BUF_GEN]
    mov     [rax + rbp*4], r15d
    inc     rbp
    mov     edi, r15d
    call    con_write_tok

    cmp     rbp, [rel cfg_max_gen]
    jae     .os_dec_done
    cmp     r13, [rbx + CTX_MAX_SEQ]
    jae     .os_dec_done

    mov     edi, r15d
    mov     rsi, r13
    mov     edx, 1
    call    gpu_forward
    cmp     eax, -1
    je      .os_dec_done
    mov     r15d, eax
    inc     r13
    jmp     .os_dec_lp

.os_hit_eos:
    mov     qword [rsp + 16], 1

.os_dec_done:
    call    sys_clock_ns
    sub     rax, r14
    mov     [rsp + 8], rax              ; dec_ns

    cmp     qword [rel cfg_print_toks], 0
    je      .os_stats
    lea     rdi, [rel msg_nl]
    call    con_cstr
    lea     rdi, [rel msg_tok_hdr]
    call    con_cstr
    xor     r13d, r13d
.os_pt_lp:
    cmp     r13, rbp
    jae     .os_pt_done
    mov     rax, [rbx + CTX_BUF_GEN]
    mov     edi, [rax + r13*4]
    call    con_u64
    lea     rdi, [rel msg_sp]
    call    con_cstr
    inc     r13
    jmp     .os_pt_lp
.os_pt_done:
    lea     rdi, [rel msg_nl]
    call    con_cstr

.os_stats:
    lea     rdi, [rel msg_os_stats1]
    call    con_cstr
    mov     rdi, r12
    mov     rsi, [rsp + 0]
    call    print_rate_line

    mov     rax, rbp
    cmp     qword [rsp + 16], 0
    jne     .os_dpr
    cmp     rax, 1
    jbe     .os_dz
    dec     rax
    jmp     .os_dpr
.os_dz:
    xor     eax, eax
.os_dpr:
    mov     r13, rax
    lea     rdi, [rel msg_os_dec_hdr]
    call    con_cstr
    mov     rdi, r13
    mov     rsi, [rsp + 8]
    call    print_rate_line

.os_done_ok:
    xor     eax, eax
    jmp     .os_ret

.os_ctx_err:
    lea     rdi, [rel msg_os_ctx_full]
    call    con_cstr
    mov     eax, -1
    jmp     .os_ret

.os_pref_err:
    lea     rdi, [rel msg_pref_err]
    call    con_cstr
    mov     eax, -1

.os_ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Program Entry Point (_start)
; ============================================================================
_start:
    mov     r12, [rsp]                  ; argc
    lea     r13, [rsp + 8]              ; argv
    and     rsp, -16                    ; strict 16-byte stack alignment

    ; Initialize runtime globals (FP16 KV-cache enabled by default for 12 GB RTX 3080 Ti!)
    mov     qword [rel g_serial_fd], -1
    mov     dword [rel kv_fp16], 1
    mov     qword [rel cfg_model], 0
    mov     qword [rel cfg_prompt], 0
    mov     qword [rel cfg_max_gen], 512
    mov     qword [rel cfg_gpu_idx], 0
    mov     qword [rel cfg_max_seq], DEFAULT_MAX_SEQ_CAP
    mov     qword [rel cfg_max_seq_set], 0
    mov     qword [rel cfg_sim_vram_mb], 0
    mov     qword [rel cfg_raw], 0
    mov     qword [rel cfg_think], 0
    mov     qword [rel cfg_print_toks], 0
    mov     qword [rel cfg_pp_serial], 0
    mov     qword [rel cfg_bench_pp], 0
    mov     qword [rel cfg_fbdev_kms], 0

    call    sys_clock_ns
    mov     [rel g_t_boot_0], rax

    ; Detect PID 1 vs standalone Linux CLI
    mov     eax, SYS_getpid
    syscall
    cmp     rax, 1
    sete    al
    movzx   eax, al
    mov     [rel g_is_pid1], rax

    ; Parse CLI arguments (when argc > 1)
    mov     rbx, 1
.arg_lp:
    cmp     rbx, r12
    jae     .args_done
    mov     r14, [r13 + rbx*8]

    mov     rdi, r14
    lea     rsi, [rel opt_m]
    call    str_eq
    test    eax, eax
    jnz     .set_m

    mov     rdi, r14
    lea     rsi, [rel opt_p]
    call    str_eq
    test    eax, eax
    jnz     .set_p

    mov     rdi, r14
    lea     rsi, [rel opt_n]
    call    str_eq
    test    eax, eax
    jnz     .set_n

    mov     rdi, r14
    lea     rsi, [rel opt_gpu]
    call    str_eq
    test    eax, eax
    jnz     .set_gpu

    mov     rdi, r14
    lea     rsi, [rel opt_maxseq]
    call    str_eq
    test    eax, eax
    jnz     .set_maxseq

    mov     rdi, r14
    lea     rsi, [rel opt_kv_fp16]
    call    str_eq
    test    eax, eax
    jnz     .set_kv_fp16

    mov     rdi, r14
    lea     rsi, [rel opt_kv_fp32]
    call    str_eq
    test    eax, eax
    jnz     .set_kv_fp32

    mov     rdi, r14
    lea     rsi, [rel opt_sim_vram]
    call    str_eq
    test    eax, eax
    jnz     .set_sim_vram

    mov     rdi, r14
    lea     rsi, [rel opt_raw]
    call    str_eq
    test    eax, eax
    jnz     .set_raw

    mov     rdi, r14
    lea     rsi, [rel opt_think]
    call    str_eq
    test    eax, eax
    jnz     .set_think

    mov     rdi, r14
    lea     rsi, [rel opt_tokens]
    call    str_eq
    test    eax, eax
    jnz     .set_tokens

    mov     rdi, r14
    lea     rsi, [rel opt_serial]
    call    str_eq
    test    eax, eax
    jnz     .set_serial

    mov     rdi, r14
    lea     rsi, [rel opt_bench_pp]
    call    str_eq
    test    eax, eax
    jnz     .set_bench_pp

    mov     rdi, r14
    lea     rsi, [rel opt_help]
    call    str_eq
    test    eax, eax
    jnz     .show_usage

    mov     rdi, r14
    lea     rsi, [rel opt_help2]
    call    str_eq
    test    eax, eax
    jnz     .show_usage

    inc     rbx
    jmp     .arg_lp

.set_m:
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_model], rax
    inc     rbx
    jmp     .arg_lp
.set_p:
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_prompt], rax
    inc     rbx
    jmp     .arg_lp
.set_n:
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_max_gen], rax
    inc     rbx
    jmp     .arg_lp
.set_gpu:
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_gpu_idx], rax
    inc     rbx
    jmp     .arg_lp
.set_maxseq:
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_max_seq], rax
    mov     qword [rel cfg_max_seq_set], 1
    inc     rbx
    jmp     .arg_lp
.set_kv_fp16:
    mov     dword [rel kv_fp16], 1
    inc     rbx
    jmp     .arg_lp
.set_kv_fp32:
    mov     dword [rel kv_fp16], 0
    inc     rbx
    jmp     .arg_lp
.set_sim_vram:
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_sim_vram_mb], rax
    inc     rbx
    jmp     .arg_lp
.set_raw:
    mov     qword [rel cfg_raw], 1
    inc     rbx
    jmp     .arg_lp
.set_think:
    mov     qword [rel cfg_think], 1
    inc     rbx
    jmp     .arg_lp
.set_tokens:
    mov     qword [rel cfg_print_toks], 1
    inc     rbx
    jmp     .arg_lp
.set_serial:
    mov     qword [rel cfg_pp_serial], 1
%ifdef SASS_SM120
    mov     dword [rel pp_serial], 1    ; gpu_model_init: no split-K scratch
%endif
    inc     rbx
    jmp     .arg_lp
.set_bench_pp:
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_bench_pp], rax
    inc     rbx
    jmp     .arg_lp

.show_usage:
    cmp     qword [rel g_is_pid1], 0
    jne     .args_done
    lea     rdi, [rel msg_usage]
    call    con_cstr
    mov     edi, 1
    call    sys_exit_group

.args_done:
    cmp     qword [rel g_is_pid1], 0
    je      .standalone_entry

    ; ========================================================================
    ; PID 1 ZERO-USERSPACE LINUX BOOT SEQUENCE
    ; ========================================================================
    xor     edi, edi
    mov     eax, SYS_umask
    syscall

    ; 1. Mount /dev, /proc, /sys and prepare /mnt
    lea     rdi, [rel path_dev]
    lea     rsi, [rel fs_devtmpfs]
    call    mount_vfs
    lea     rdi, [rel path_proc]
    lea     rsi, [rel fs_proc]
    call    mount_vfs
    lea     rdi, [rel path_sys]
    lea     rsi, [rel fs_sysfs]
    call    mount_vfs
    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_mnt]
    mov     edx, MODE_DIR_0755
    mov     eax, SYS_mkdirat
    syscall

    call    query_self_binary_size

    ; 2. Open & configure console (monitor + USB keyboard + optional serial mirror)
    call    setup_console
    call    parse_proc_cmdline

    ; 3. Clear screen and print PID 1 banner + kernel release
    lea     rdi, [rel ansi_clear]
    call    con_cstr
    lea     rdi, [rel msg_banner_pid1]
    call    con_cstr

    lea     rdi, [rel g_utsname]
    mov     eax, SYS_uname
    syscall
    call    log_ts
    lea     rdi, [rel msg_kernel]
    call    con_cstr
    lea     rdi, [rel g_utsname + UTSNAME_RELEASE]
    call    con_cstr
    lea     rdi, [rel msg_pid1_mode]
    call    con_cstr
    mov     rdi, [rel g_bin_size]
    call    con_u64
    lea     rdi, [rel msg_pid1_bytes]
    call    con_cstr

    call    log_ts
    lea     rdi, [rel msg_vfs_ok]
    call    con_cstr

    cmp     qword [rel g_serial_fd], 0
    jl      .log_disp_mode
    call    log_ts
    lea     rdi, [rel msg_serial_ok]
    call    con_cstr

.log_disp_mode:
    call    log_ts
    cmp     qword [rel cfg_fbdev_kms], 0
    jne     .log_kms
    lea     rdi, [rel msg_disp_efifb]
    jmp     .pr_disp
.log_kms:
    lea     rdi, [rel msg_disp_kms]
.pr_disp:
    call    con_cstr

    ; 4. Load kernel modules in dependency order via SYS_finit_module
    call    load_all_kmods

    ; 5. Create / verify NVIDIA device nodes
    call    setup_nvidia_devnodes

    ; 6. Auto-discover .gguf / .asmbin model + initialize GPU engine
    call    try_init_gpu_engine
    test    eax, eax
    jz      .pid1_diag

    call    run_interactive_chat
    ; If interactive chat ever returned in PID 1, drop to safe diag shell
.pid1_diag:
    call    run_diag_shell
    jmp     .pid1_diag

    ; ========================================================================
    ; STANDALONE LINUX CLI ENTRY (for rig GPU 2 testing & benchmarks)
    ; ========================================================================
.standalone_entry:
    cmp     qword [rel cfg_model], 0
    je      .show_usage

    call    query_self_binary_size

    lea     rdi, [rel msg_banner_cli]
    call    con_cstr

    call    try_init_gpu_engine
    test    eax, eax
    jz      .cli_fail

    ; One-shot mode if -p or --bench-pp specified, else interactive multi-turn chat!
    cmp     qword [rel cfg_prompt], 0
    jne     .do_oneshot
    cmp     qword [rel cfg_bench_pp], 0
    jne     .do_oneshot

    call    run_interactive_chat
    xor     edi, edi
    call    sys_exit_group

.do_oneshot:
    call    run_oneshot_mode
    test    eax, eax
    js      .cli_fail
    xor     edi, edi
    call    sys_exit_group

.cli_fail:
    mov     edi, 1
    call    sys_exit_group
