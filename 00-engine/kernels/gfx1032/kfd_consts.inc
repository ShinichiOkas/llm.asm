; kfd_consts.inc - Linux amdkfd ABI (include/uapi/linux/kfd_ioctl.h, v1.x)
; Ioctl numbers and struct offsets checked against the installed header.

%ifndef KFD_CONSTS_INC
%define KFD_CONSTS_INC

%define SYS_read        0
%define SYS_write       1
%define SYS_close       3
%define SYS_mmap        9
%define SYS_ioctl       16
%define SYS_clock_gettime 228
%define SYS_exit_group  231
%define SYS_openat      257
%define AT_FDCWD        -100
%define O_RDONLY        0
%define O_RDWR          2
%define O_CLOEXEC       0x80000
%define PROT_NONE       0
%define PROT_RW         3
%define MAP_SHARED      0x01
%define MAP_PRIVATE     0x02
%define MAP_FIXED       0x10
%define MAP_ANONYMOUS   0x20
%define MAP_NORESERVE   0x4000
%define EINTR           4
%define EAGAIN          11

%define AMDKFD_IOC_GET_VERSION              0x80084B01
%define AMDKFD_IOC_CREATE_QUEUE             0xC0604B02
%define AMDKFD_IOC_DESTROY_QUEUE            0xC0084B03
%define AMDKFD_IOC_GET_PROCESS_APERTURES_NEW 0xC0104B14
%define AMDKFD_IOC_ACQUIRE_VM               0x40084B15
%define AMDKFD_IOC_ALLOC_MEMORY_OF_GPU      0xC0284B16
%define AMDKFD_IOC_FREE_MEMORY_OF_GPU       0x40084B17
%define AMDKFD_IOC_MAP_MEMORY_TO_GPU        0xC0184B18
%define AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU    0xC0184B19
%define AMDKFD_IOC_SET_MEMORY_POLICY        0x40204B04
%define AMDKFD_IOC_SET_XNACK_MODE           0xC0044B21
%define AMDKFD_IOC_RUNTIME_ENABLE           0xC0104B25
%define AMDKFD_IOC_AVAILABLE_MEMORY         0xC0104B23
%define KFD_CACHE_POLICY_COHERENT           0
%define KFD_CACHE_POLICY_NONCOHERENT        1

%define KFD_ALLOC_VRAM          (1 << 0)
%define KFD_ALLOC_GTT           (1 << 1)
%define KFD_ALLOC_USERPTR       (1 << 2)
%define KFD_ALLOC_WRITABLE      (1 << 31)
%define KFD_ALLOC_EXECUTABLE    (1 << 30)
%define KFD_ALLOC_PUBLIC        (1 << 29)
%define KFD_ALLOC_NO_SUBSTITUTE (1 << 28)
%define KFD_ALLOC_COHERENT      (1 << 26)
%define KFD_ALLOC_UNCACHED      (1 << 25)

%define KFD_QUEUE_TYPE_COMPUTE_AQL  2

; amdgpu DRM (render node)
%define DRM_IOCTL_AMDGPU_INFO       0x40206445
%define AMDGPU_INFO_DEV_INFO        0x16

; struct kfd_ioctl_create_queue_args (96 B)
%define CQ_RING_BASE        0
%define CQ_WPTR             8
%define CQ_RPTR             16
%define CQ_DOORBELL_OFF     24
%define CQ_RING_SIZE        32
%define CQ_GPU_ID           36
%define CQ_TYPE             40
%define CQ_PERCENT          44
%define CQ_PRIORITY         48
%define CQ_QUEUE_ID         52
%define CQ_EOP_ADDR         56
%define CQ_EOP_SIZE         64
%define CQ_CTX_ADDR         72
%define CQ_CTX_SIZE         80
%define CQ_CTL_STACK        84
%define CQ_SIZE             96

; struct kfd_ioctl_alloc_memory_of_gpu_args (40 B)
%define AM_VA               0
%define AM_SIZE             8
%define AM_HANDLE           16
%define AM_MMAP_OFF         24
%define AM_GPU_ID           32
%define AM_FLAGS            36
%define AM_SIZEOF           40

; struct kfd_ioctl_map_memory_to_gpu_args (24 B)
%define MM_HANDLE           0
%define MM_DEV_PTR          8
%define MM_N_DEV            16
%define MM_N_SUCCESS        20

; struct kfd_process_device_apertures (56 B)
%define AP_LDS_BASE         0
%define AP_SCRATCH_BASE     16
%define AP_GPUVM_BASE       32
%define AP_GPUVM_LIMIT      40
%define AP_GPU_ID           48
%define AP_SIZEOF           56
%define KFD_MAX_APERTURES   8

; ---- AQL (HSA) packet + amd_signal_t ---------------------------------------
%define AQL_PKT_SIZE        64
%define AQL_TYPE_INVALID    1
%define AQL_TYPE_DISPATCH   2
%define AQL_BARRIER         (1 << 8)
%define AQL_ACQ_SYSTEM      (2 << 9)
%define AQL_REL_SYSTEM      (2 << 11)
%define AQL_ACQ_AGENT       (1 << 9)
%define AQL_REL_AGENT       (1 << 11)
%define AQL_DISPATCH_HDR    (AQL_TYPE_DISPATCH | AQL_BARRIER | AQL_ACQ_SYSTEM | AQL_REL_SYSTEM)
; inside a batch: ordered by the barrier bit, caches kept (agent scope)
%define AQL_DISPATCH_HDR_AGENT (AQL_TYPE_DISPATCH | AQL_BARRIER | AQL_ACQ_AGENT | AQL_REL_AGENT)
; kfd_enqueue r9 flags
%define KQ_SIGNAL           1       ; attach the completion signal (set it to 1 first)
%define KQ_SYSTEM           2       ; system-scope acquire + release (host-visible edges)
%ifdef QWEN4
%define KQ_CSIG             4       ; completion signal = [kfd_csig] (caller sets it to 1 first)
%define KQ_NOBAR            8       ; no barrier bit: needs nothing from the packets before it
%define AQL_TYPE_BARRIER_AND 3
%endif
%define AQLQ_WPTR           0x38    ; amd_queue_t.write_dispatch_id
%define AQLQ_RPTR           0x80    ; amd_queue_t.read_dispatch_id
; amd_queue_t fields the CP microcode reads (it locates the struct from the
; rptr address through read_dispatch_id_field_base_byte_offset)
%define AQLQ_TYPE           0x00
%define AQLQ_FEATURES       0x04
%define AQLQ_BASE           0x08
%define AQLQ_SIZE           0x18
%define AQLQ_ID             0x20
%define AQLQ_LDS_HI         0x40    ; group_segment_aperture_base_hi
%define AQLQ_SCRATCH_HI     0x44    ; private_segment_aperture_base_hi
%define AQLQ_MAX_CU         0x48
%define AQLQ_MAX_WAVE       0x4C
%define AQLQ_RPTR_OFF       0x88    ; read_dispatch_id_field_base_byte_offset
%define AQLQ_PROPS          0xB4    ; queue_properties (bit1 = IS_PTR64)
%define SIG_KIND            0
%define SIG_VALUE           8

; ---- g_kfd: driver state -----------------------------------------------------
%define KFD_FD              0
%define KFD_DRM_FD          4
%define KFD_GPU_ID          8       ; also the 1-entry device id array for MAP
%define KFD_GFXV            12      ; gfx_target_version, e.g. 100302
%define KFD_VA_CUR          16
%define KFD_VA_END          24
%define KFD_RING            32
%define KFD_PTRS            40      ; amd_queue_t page: wptr +0x38, rptr +0x80
%define KFD_DOORBELL        48
%define KFD_SIGNAL          56
%define KFD_WPTR            64      ; next AQL packet index
%define KFD_QUEUE_ID        72
%define KFD_LAST_ERR        76      ; last -errno
%define KFD_CWSR_SIZE       80
%define KFD_CTL_STACK       84
%define KFD_CU_NUM          88
%define KFD_RENDER_MINOR    92
%define KFD_VRAM_SIZE       96
%define KFD_SIG_TARGET      104
%define KFD_LDS_BASE        112
%define KFD_SCRATCH_BASE    120
%define KFD_STATE_SIZE      128

%ifdef QWEN4
%define KFD_RING_BYTES      0x40000         ; 4096 AQL packets (Q4TS doubles the 1.1K chain)
%else
%define KFD_RING_BYTES      0x10000         ; 1024 AQL packets (a decode step is ~260)
%endif
%define KFD_EOP_BYTES       0x1000
%define KFD_VA_RESERVE      0x1000000000      ; 64 GiB shared CPU/GPU VA window

; kfd_alloc flags
%define KA_VRAM             0
%define KA_HOST             1       ; GTT, CPU-mapped at the same VA
%define KA_EXEC             2
%define KA_USERPTR          4       ; anonymous host pages, CPU VA == GPU VA
%define KA_PUBLIC           8       ; VRAM, also CPU-mapped (BAR) at the same VA

%endif
