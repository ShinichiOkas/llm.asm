; xhci_drivers_hid.asm - the class driver table for a HID-only consumer (keyboard,
; mouse). See xhci.inc. A consumer with more drivers links its own table instead.
bits 64
default rel
global xhci_drivers
extern hid_probe
extern hid_start

section .rodata
align 16
xhci_drivers:
    dq      hid_probe, hid_start
    dq      0, 0
