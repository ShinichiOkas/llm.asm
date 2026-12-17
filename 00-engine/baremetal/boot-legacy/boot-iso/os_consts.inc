; ============================================================================
; os_consts.inc - Linux x86-64 PID 1 Syscall, Termios, Mount, Reboot, Poll,
;                 Dirent, and NVRM Introspection Constants
; Pure x86-64 NASM (zero libc, zero external dependencies)
; ============================================================================

; --- Additional Linux x86-64 syscall numbers ---
%define SYS_poll                7
%define SYS_access              21
%define SYS_dup2                33
%define SYS_nanosleep           35
%define SYS_getpid              39
%define SYS_uname               63
%define SYS_umask               95
%define SYS_syslog              103
%define SYS_setsid              112
%define SYS_sync                162
%define SYS_mount               165
%define SYS_umount2             166
%define SYS_reboot              169
%define SYS_getdents64          217
%define SYS_mkdirat             258
%define SYS_mknodat             259
%define SYS_finit_module        313

; --- Open / Access / File Mode flags ---
%define O_NOCTTY                0x100
%define O_NONBLOCK              0x800
%define O_DIRECTORY             0x10000
%define O_RDONLY_CLOEXEC        0x80000
%define O_RDONLY_DIR_CLOEXEC    0x90000
%define O_RDWR_NOCTTY_NONBLOCK  0x902
%define R_OK                    4
%define S_IFCHR                 0x2000
%define MODE_CHR_0666           0x21b6          ; S_IFCHR | 0666
%define MODE_DIR_0755           0o755

; --- Mount / Reboot constants ---
%define MS_RDONLY               1
%define LINUX_REBOOT_MAGIC1     0xfee1dead
%define LINUX_REBOOT_MAGIC2     0x28121969
%define LINUX_REBOOT_CMD_RESTART    0x01234567
%define LINUX_REBOOT_CMD_POWER_OFF  0x4321fedc

; --- Kernel termios (asm/termbits.h: 36 bytes) & ioctls ---
%define TCGETS                  0x5401
%define TCSETS                  0x5402
%define TIOCSCTTY               0x540e
%define TERMIOS_SIZE            36
%define TERMIOS_IFLAG           0
%define TERMIOS_OFLAG           4
%define TERMIOS_CFLAG           8
%define TERMIOS_LFLAG           12

%define ICRNL                   0x0100
%define OPOST                   0x0001
%define ONLCR                   0x0004
%define ISIG                    0x0001
%define ICANON                  0x0002
%define ECHO                    0x0008
%define ECHOE                   0x0010
%define ECHOK                   0x0020

; --- poll(2) struct pollfd (8 bytes) ---
%define POLLFD_SIZE             8
%define POLLFD_FD               0
%define POLLFD_EVENTS           4
%define POLLFD_REVENTS          6
%define POLLIN                  0x0001
%define POLLERR                 0x0008
%define POLLHUP                 0x0010
%define POLLNVAL                0x0020

; --- syslog(2) ---
%define SYSLOG_ACTION_READ_ALL  3

; --- utsname (390 bytes) ---
%define UTSNAME_SIZE            390
%define UTSNAME_RELEASE         130

; --- linux_dirent64 offsets ---
%define DIRENT_RECLEN           16
%define DIRENT_NAME             19

; --- Error codes (negated) ---
%define ERR_EINTR               -4
%define ERR_EAGAIN              -11
%define ERR_EBUSY               -16
%define ERR_EEXIST              -17

; --- NVRM FB Info Introspection (NV2080_CTRL_CMD_FB_GET_INFO) ---
%define NV2080_CTRL_CMD_FB_GET_INFO     0x20801301
%define NV2080_CTRL_FB_INFO_RAM_SIZE    0x00000007      ; Total VRAM in KiB
%define NV2080_CTRL_FB_INFO_HEAP_SIZE   0x00000009      ; Usable VRAM heap in KiB

; --- g_gpu struct offsets (must match ../07-gpu-sass/nvrm.asm) ---
%define GPU_FD_CTL              0
%define GPU_HROOT               16
%define GPU_HSUBDEV             24
%define GPU_MINOR               72
%define GPU_LAST_ERR            84
%define GPU_FB_SIZE             184

; --- g_gmod struct offsets (must match ../07-gpu-sass/gpu_model.asm) ---
%define GMOD_NUM_QMDS_DEC       236
%define GMOD_NUM_QMDS_BPL       396

; --- Model Format & Smart Memory Constants (v2) ---
%define MODEL_FMT_NONE          0
%define MODEL_FMT_ASMBIN        1
%define MODEL_FMT_GGUF          2
%define MAX_CAND_MODELS         16
%define CAND_PATH_STRIDE        256
%define VRAM_SAFETY_MIB         1536
%define DEFAULT_MAX_SEQ_CAP     16384
%define BENCH_PP_TOKS           128
%define BENCH_TG_TOKS           64
