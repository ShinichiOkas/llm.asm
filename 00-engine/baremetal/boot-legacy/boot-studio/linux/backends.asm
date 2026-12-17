bits 64
default rel
%include "fb_abi.inc"
global fbdev_view, dumb_create, dumb_release
extern fb_validate
section .text
; fbdev_view(surface, mmap_base, mmap_length, fb_fix_screeninfo*, fb_var_screeninfo*).
; Linux x86-64 UAPI. Respect the pan origin and the actual visible last byte.
fbdev_view:
    mov eax, -1
    cmp dword [rcx+28], 0           ; FB_TYPE_PACKED_PIXELS
    jne .end
    cmp dword [rcx+36], 2           ; FB_VISUAL_TRUECOLOR
    jne .end
    cmp dword [r8+24], 32
    jne .end
    cmp dword [r8+28], 0            ; grayscale
    jne .end
    cmp dword [r8+80], 0            ; nonstd
    jne .end
    cmp qword [r8+36], 8            ; red.length, red.msb_right
    jne .end
    cmp qword [r8+48], 8
    jne .end
    cmp qword [r8+60], 8
    jne .end
    cmp dword [r8+44], 8            ; green.offset
    jne .end
    mov r9d, [r8+32]
    mov r10d, [r8+56]
    xor r11d, r11d
    cmp r9d, 16
    jne .rgb
    test r10d, r10d
    jnz .end
    jmp .geometry
.rgb:
    test r9d, r9d
    jnz .end
    cmp r10d, 16
    jne .end
    inc r11d
.geometry:
    mov [rdi+Surface.format], r11d
    mov r9d, [rcx+48]               ; line_length
    mov [rdi+Surface.pitch], r9d
    mov r10d, [r8+16]               ; xoffset
    lea r10, [r10*4]
    mov r11d, [r8]
    mov [rdi+Surface.width], r11d
    lea r11, [r10+r11*4]
    cmp r11, r9
    ja .end
    mov r11d, [r8+20]               ; yoffset
    imul r11, r9
    add r11, r10
    jc .end
    cmp r11, rdx
    jae .end
    sub rdx, r11
    add rsi, r11
    jc .end
    mov [rdi+Surface.pixels], rsi
    mov [rdi+Surface.bytes], rdx
    mov r9d, [r8+4]
    mov [rdi+Surface.height], r9d
    jmp fb_validate
.end:
    ret

; dumb_create(surface, DRM primary fd, width, height, uint32_t *handle).
; Caller owns modesetting, fd, and on success the mapping + GEM handle.
dumb_create:
    push rbp
    push rbx
    push r12
    push r13
    sub rsp, 56
    mov rbp, rdi
    mov ebx, esi
    mov r12, r8
    mov dword [r12], 0
    mov [rsp], ecx                  ; drm_mode_create_dumb.height
    mov [rsp+4], edx
    mov qword [rsp+8], 32           ; bpp, flags
    xor eax, eax
    mov [rsp+16], rax               ; handle, pitch
    mov [rsp+24], rax               ; size
    mov edi, ebx
    mov esi, 0xc02064b2             ; DRM_IOCTL_MODE_CREATE_DUMB
    mov rdx, rsp
    mov eax, 16
    syscall
    test rax, rax
    js .end
    mov eax, [rsp+16]
    mov [rsp+32], rax               ; drm_mode_map_dumb.handle + pad
    mov qword [rsp+40], 0
    mov esi, 0xc01064b3             ; DRM_IOCTL_MODE_MAP_DUMB
    lea rdx, [rsp+32]
    mov eax, 16
    syscall
    test rax, rax
    js .destroy
    xor edi, edi
    mov rsi, [rsp+24]
    mov edx, 3
    mov r10d, 1
    mov r8d, ebx
    mov r9, [rsp+40]
    mov eax, 9
    syscall
    cmp rax, -4095
    jae .destroy
    mov [rbp+Surface.pixels], rax
    mov rax, [rsp+24]
    mov [rbp+Surface.bytes], rax
    mov eax, [rsp+4]
    mov [rbp+Surface.width], eax
    mov eax, [rsp]
    mov [rbp+Surface.height], eax
    mov eax, [rsp+20]
    mov [rbp+Surface.pitch], eax
    mov dword [rbp+Surface.format], FB_BGRX  ; DRM_FORMAT_XRGB8888
    mov rdi, rbp
    call fb_validate
    test eax, eax
    jnz .unmap
    mov edx, [rsp+16]
    mov [r12], edx
    jmp .end
.unmap:
    mov rdi, [rbp+Surface.pixels]
    mov rsi, [rbp+Surface.bytes]
    mov eax, 11
    syscall
    mov rax, -22
.destroy:
    mov r13, rax
    mov edi, ebx
    mov esi, 0xc00464b4             ; DRM_IOCTL_MODE_DESTROY_DUMB
    lea rdx, [rsp+16]
    mov eax, 16
    syscall
    mov rax, r13
.end:
    add rsp, 56
    pop r13
    pop r12
    pop rbx
    pop rbp
    ret

; dumb_release(surface, fd, handle), after detaching from any caller-owned CRTC.
dumb_release:
    push rsi
    push rdx
    mov rsi, [rdi+Surface.bytes]
    mov rdi, [rdi+Surface.pixels]
    mov eax, 11
    syscall
    mov edi, [rsp+8]
    mov esi, 0xc00464b4
    mov rdx, rsp
    mov eax, 16
    syscall
    add rsp, 16
    ret
section .note.GNU-stack noalloc noexec nowrite progbits
