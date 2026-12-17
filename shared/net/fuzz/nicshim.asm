; nicshim.asm - the card, for fuzz_net.py: nic_send and nic_recv call the two Python callbacks
; whose addresses the script stores in cb_send and cb_recv; nic_mac is the card's address.
; The kernel code does not keep the stack 16-byte aligned at a call, and C code (here the
; ctypes callback) may assume it does, so the shim aligns the stack first.
global nic_send, nic_recv, nic_mac, cb_send, cb_recv

section .text
%macro CALLBACK 1
    push    rbp
    mov     rbp, rsp
    and     rsp, -16
    call    [rel %1]
    mov     rsp, rbp
    pop     rbp
    ret
%endmacro

nic_send:   CALLBACK cb_send
nic_recv:   CALLBACK cb_recv

section .data
nic_mac:    db      0x52, 0x54, 0, 0x12, 0x34, 0x56, 0, 0
cb_send:    dq      0
cb_recv:    dq      0

section .note.GNU-stack noalloc noexec nowrite progbits
