; ============================================================================
; xhci.inc - what a USB class driver sees of shared/usb/xhci.asm
;
; A class driver is two functions listed in the table the consumer links in as
; `xhci_drivers` (16 bytes per entry, 0-terminated), e.g. xhci_drivers_hid.asm:
;     dq probe, start        ; ... ; dq 0, 0
;   int  probe(dev /*rdi*/)  called once per enumerated device, descriptors read.
;                            0 = claimed, 1 = not mine (touch nothing), -1 = mine but failed
;   void start(dev /*rdi*/)  called for each claimed device after the controller's
;                            ports are all enumerated: queue the first transfers
;
; A driver gets everything through these calls (System V, callee-saved rbx rbp
; r12-r15 preserved; `dev` is the device-state pointer probe/start/callback receive):
;   void *xhci_cfgdesc(dev)  rax = configuration descriptor (all of it), edx = length
;   int  xhci_ctrl(dev, uint64 setup /*rsi*/, void *buf /*rdx*/, uint32 len /*ecx*/,
;                  uint32 in /*r8d*/)             control transfer on endpoint 0; 0 = ok
;   int  xhci_configure(dev, eps /*rsi*/, count /*edx, 1..MAXEP*/, cfgval /*ecx*/)
;                            sets up the endpoints (EPT_* entries), the Configure
;                            Endpoint command and SET_CONFIGURATION; 0 = ok
;   void xhci_submit(dev, ep /*esi, index into the eps table*/, buf /*rdx*/, len /*ecx*/)
;                            queue one transfer (IN or OUT by the endpoint's direction)
;   void xhci_kick(dev, ep /*esi*/)
;                            ring the endpoint's doorbell again (nothing new queued)
;   int  xhci_abort(dev, ep /*esi*/)
;                            stop the endpoint and drop what is queued on it; 0 = done, -1 = busy or failed
;   void xhci_udelay(us /*edi, > 0*/)
;                            busy wait, for a driver that waits on its own transfer
; and set `[dev + D_CB]` to a callback
;   void cb(dev /*rdi*/, ep /*esi*/, cc /*edx: xHCI completion code, 1 / 13 = ok*/,
;           bytes /*ecx: bytes transferred*/, buf /*r8: the transfer's buffer, 0 if unknown*/)
; which xhci calls from xhci_poll when a transfer on that device completes. After an
; error xhci has already recovered the endpoint; the driver re-arms it itself.
; ============================================================================

; ---- device state (one per claimed device, DEVSZ bytes) -------------------
%define D_SLOT          0x00
%define D_SPEED         0x04
%define D_PORT          0x08
%define D_CFGVAL        0x0C
%define D_CFGLEN        0x10
%define D_VIDPID        0x14            ; idVendor | idProduct << 16
%define D_CLASS         0x18            ; bDeviceClass | SubClass << 8 | Protocol << 16
%define D_NEPS          0x1C
%define D_CB            0x20            ; qword: class driver transfer callback
%define D_CTRL          0x28            ; qword: owning controller block
%define D_DMA           0x30            ; qword: this device's DMA region
%define D_DRV           0x38            ; qword: the claiming driver's table entry
%define D_EP0R          0x40            ; EP0 ring state (16 bytes)
%define D_EP            0x50            ; MAXEP endpoint entries of EPSZ bytes
%define D_PRIV          0x110           ; 0x70 bytes private to the class driver
%define DEVSZ           0x180

%define MAXEP           4
%define EPSZ            0x30
%define EP_DCI          0x00
%define EP_MPS          0x04
%define EP_INTV         0x08
%define EP_LEN          0x0C            ; length of the transfer last submitted
%define EP_RING         0x10            ; ring state (16 bytes)

; ---- endpoint table entry for xhci_configure ------------------------------
%define EPT_ADDR        0               ; byte: endpoint address (bit 7 = IN)
%define EPT_TYPE        1               ; byte: 2 = bulk, 3 = interrupt
%define EPT_MPS         2               ; word: max packet size
%define EPT_INTV        4               ; byte: bInterval
%define EPT_SIZE        8

; ---- per-device DMA region -------------------------------------------------
; +0 output context, +0x1000 EP0 ring, +0x2000.. one 4 KiB ring per endpoint,
; +0x6000 device descriptor, +0x6100 configuration descriptor (up to 512 bytes),
; +0x6400 DV_RPT: 0x100 bytes a class driver may use for small buffers
%define DV_EP0          0x1000
%define DV_RING0        0x2000
%define DV_DEVD         0x6000
%define DV_BUF          0x6100
%define DV_RPT          0x6400
%define DEV_STRIDE      0x7000
