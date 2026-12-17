; xhci_drivers_net.asm - class driver table for a consumer with a USB keyboard / mouse
; and a USB Ethernet adapter (CDC-ECM). See shared/usb/xhci.inc.
bits 64
default rel
global xhci_drivers
extern hid_probe
extern hid_start
extern ecm_probe
extern ecm_start

section .rodata
align 16
xhci_drivers:
    dq      hid_probe, hid_start
    dq      ecm_probe, ecm_start
    dq      0, 0
