; On drivers predating Linux 53d9ef2f518a, ACQUIRE_VM can switch to CPU
; page table writes while the render node's initial SDMA clears are still
; pending. On a cold R9700 the CP then faults on the queue pointer page.
; Map and unmap a temporary GTT page in this fresh DRM VM. Wait on the
; final VM update fence before handing the VM to KFD. No timed sleep.
;
; drm.h and amdgpu_drm.h, x86-64. The shared 128-byte args buffer holds
; GEM_CREATE / GEM_VA at 0, the syncobj handle at 64 and WAIT at 72.
%define DRM_IOCTL_AMDGPU_GEM_CREATE 0xC0206440
%define DRM_IOCTL_AMDGPU_GEM_VA     0x40406448
%define DRM_IOCTL_GEM_CLOSE         0x40086409
%define DRM_IOCTL_SYNCOBJ_CREATE    0xC00864BF
%define DRM_IOCTL_SYNCOBJ_DESTROY   0xC00864C0
%define DRM_IOCTL_SYNCOBJ_WAIT      0xC02864C3

%macro VM_IOCTL 3                   ; init step, request, args offset
    mov     r13d, %1
    mov     edi, [g_kfd + KFD_DRM_FD]
    mov     esi, %2
    lea     rdx, [args + %3]
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .done
%endmacro

gfx1201_sync_vm:
    lea     rdi, [args]
    xor     eax, eax
    mov     ecx, 128 / 8
    rep     stosq
    VM_IOCTL 20, DRM_IOCTL_SYNCOBJ_CREATE, 64
    mov     qword [args], 4096          ; bo_size
    mov     qword [args + 8], 4096      ; alignment
    mov     qword [args + 16], 2        ; AMDGPU_GEM_DOMAIN_GTT
    VM_IOCTL 21, DRM_IOCTL_AMDGPU_GEM_CREATE, 0

    ; GEM_CREATE left the handle at +0. MAP uses a free VA in our private
    ; render VM and completes before the UNMAP on the same VM timeline.
    mov     dword [args + 8], 1         ; AMDGPU_VA_OP_MAP
    mov     dword [args + 12], 2        ; AMDGPU_VM_PAGE_READABLE
    mov     qword [args + 16], 0x4000000
    mov     qword [args + 32], 4096
    VM_IOCTL 22, DRM_IOCTL_AMDGPU_GEM_VA, 0
    mov     dword [args + 8], 2         ; AMDGPU_VA_OP_UNMAP
    mov     dword [args + 12], 0
    mov     eax, [args + 64]
    mov     [args + 48], eax            ; vm_timeline_syncobj_out, point 0
    VM_IOCTL 23, DRM_IOCTL_AMDGPU_GEM_VA, 0

    call    now_ns
    add     rax, 2000000000             ; absolute CLOCK_MONOTONIC deadline
    lea     rcx, [args + 64]
    mov     [args + 72], rcx
    mov     [args + 80], rax
    mov     dword [args + 88], 1        ; count_handles
    VM_IOCTL 24, DRM_IOCTL_SYNCOBJ_WAIT, 72
    VM_IOCTL 25, DRM_IOCTL_SYNCOBJ_DESTROY, 64
    VM_IOCTL 26, DRM_IOCTL_GEM_CLOSE, 0
.done:
    ret
%unmacro VM_IOCTL 3
