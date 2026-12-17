; ============================================================================
; xhci.asm - xHCI host controller driver (polled), generic USB device bring-up
;
; The controller half of the old usb2ps2.asm. It finds every xHCI controller
; (PCI class 0C/03/30), takes it over from the firmware, resets it, runs the ports,
; addresses each device and reads its descriptors, then offers the device to the
; class drivers in `xhci_drivers` (see xhci.inc). Class drivers set up their
; endpoints through xhci_configure and move data with xhci_ctrl / xhci_submit;
; completions come back through a callback from xhci_poll.
;
; Public API:
;   int  xhci_start(uint32 tsc_mhz /*edi, 0 = unknown*/)
;                        bring up all controllers and enumerate; eax = devices claimed.
;                        Only the first call does the work (every driver's init may call it).
;   void xhci_poll(void) drain xHCI events and call the drivers' callbacks;
;                        safe from a timer ISR (re-entrancy guard inside)
;   plus the driver calls listed in xhci.inc
;   void xhci_udelay(uint32 us)   busy wait, for a driver that waits on its own transfer
;
; Consumer must export pml4_table: the kernel's identity-mapped, writable PML4.
; Slot 3 must be free; the module uses it for an uncached window onto the xHCI
; registers (the BAR may be above the identity map), and must link a table
; `xhci_drivers` (e.g. xhci_drivers_hid.asm).
;
; Assumptions: kernel image virtual address == physical address (the bss blocks
; below are used for DMA, so they must be below 4 GiB); no hubs; no hotplug.
; ============================================================================

bits 64
default rel

%include "xhci.inc"

%define MAXCTRL         2
%define MAXDEV          4

; ---- controller block layout (4 KiB aligned, one per controller) ----------
%define CB_DCBAA        0x00000
%define CB_ERST         0x00800
%define CB_SPAD         0x00840
%define CB_CMD          0x01000
%define CB_EVT          0x02000
%define CB_INCTX        0x03000
%define CB_SPPAGES      0x04000         ; 16 scratchpad pages
%define CB_DEV          0x14000         ; MAXDEV * DEV_STRIDE
%define CB_STATE        0x30000
%define CB_SIZE         0x31000

; ---- controller state (relative to block base) ----------------------------
%define S_MMIO          (CB_STATE+0x00)
%define S_OP            (CB_STATE+0x08)
%define S_RT            (CB_STATE+0x10)
%define S_DB            (CB_STATE+0x18)
%define S_CSZ           (CB_STATE+0x20)
%define S_MAXSLOTS      (CB_STATE+0x24)
%define S_MAXPORTS      (CB_STATE+0x28)
%define S_NDEV          (CB_STATE+0x2C)
%define S_BARHI         (CB_STATE+0x58)
%define S_CMDR          (CB_STATE+0x30)         ; ring state (16)
%define S_ETRB          (CB_STATE+0x40)         ; last event TRB (16)
%define S_EVTIDX        (CB_STATE+0x50)
%define S_EVTCYC        (CB_STATE+0x54)
%define S_DEVS          (CB_STATE+0x100)        ; MAXDEV device states of DEVSZ bytes
%define S_PHEAD         (CB_STATE+0x60)         ; transfer events set aside while a command or control
%define S_PTAIL         (CB_STATE+0x64)         ;   transfer waits: ring of 32 at S_PEND, run by xhci_poll
%define S_PEND          (CB_STATE+0x800)

; ring state
%define R_IDX           0
%define R_CYC           4
%define R_BASE          8

; PORTSC bits to keep when writing (RO/RWS), everything RW1C written as 0
%define PORTSC_KEEP     ((1<<0)|(1<<9)|(0xF<<10)|(7<<25))
%define PORTSC_CLRCHG   (0x7F<<17)

global xhci_start
global xhci_poll
global xhci_ctrl
global xhci_configure
global xhci_submit
global xhci_kick
global xhci_abort
global xhci_udelay
global xhci_cfgdesc
extern pml4_table
extern xhci_drivers

section .text

; ---------------------------------------------------------------------------
; delays: busy-wait on the TSC when the consumer passes its calibrated rate to
; xhci_start, else on port 0x80 reads (~1 us on real hardware, but a VM exit
; under a hypervisor, so several times longer there)
; ---------------------------------------------------------------------------
usb_udelay:                             ; ecx = us (>0); clobbers eax, ecx
    mov     eax, [rel g_tscmhz]
    test    eax, eax
    jz      .io
    imul    rcx, rax                    ; us * TSC cycles per us
    push    rdx
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    add     rcx, rax                    ; deadline
.w: pause
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    cmp     rax, rcx
    jb      .w
    pop     rdx
    ret
.io:                                    ; no TSC rate known: port 0x80 read ~ 1 us on real hardware
    in      al, 0x80
    dec     ecx
    jnz     .io
    ret

xhci_udelay:                            ; edi = us (>0): usb_udelay for a class driver
    mov     ecx, edi
    jmp     usb_udelay

usb_mdelay:                             ; ecx = ms (>0); clobbers eax, ecx, edx
    mov     edx, ecx
.m: mov     ecx, 1000
    call    usb_udelay
    dec     edx
    jnz     .m
    ret

; mmio_wait: rdi=addr esi=mask edx=value ecx=timeout ms -> eax 0 ok / 1 timeout
mmio_wait:
    imul    r8d, ecx, 10                ; units of 100 us
.l: mov     eax, [rdi]
    and     eax, esi
    cmp     eax, edx
    je      .ok
    mov     ecx, 100
    call    usb_udelay
    dec     r8d
    jnz     .l
    mov     eax, 1
    ret
.ok:
    xor     eax, eax
    ret

; ---------------------------------------------------------------------------
; PCI config (mechanism 1). edi = bus<<16|dev<<11|fn<<8, esi = offset
; ---------------------------------------------------------------------------
pcfg_rd:                                ; -> eax ; clobbers ecx, edx
    mov     eax, edi
    or      eax, 0x80000000
    mov     ecx, esi
    and     ecx, 0xFC
    or      eax, ecx
    mov     dx, 0xCF8
    out     dx, eax
    mov     dx, 0xCFC
    in      eax, dx
    ret

pcfg_wr:                                ; r8d = value ; clobbers eax, ecx, edx
    mov     eax, edi
    or      eax, 0x80000000
    mov     ecx, esi
    and     ecx, 0xFC
    or      eax, ecx
    mov     dx, 0xCF8
    out     dx, eax
    mov     eax, r8d
    mov     dx, 0xCFC
    out     dx, eax
    ret

; ---------------------------------------------------------------------------
; TRB rings (256 TRBs, last one is a link). ring state: idx, cyc, base
; ---------------------------------------------------------------------------
ring_init:                              ; rdi=state, rsi=base (4 KiB)
    mov     [rdi + R_BASE], rsi
    mov     dword [rdi + R_IDX], 0
    mov     dword [rdi + R_CYC], 1
    push    rdi
    mov     rdi, rsi
    xor     eax, eax
    mov     ecx, 512
    rep     stosq
    pop     rdi
    ret

; ring_enq: rdi=state rsi=dw0/1 edx=dw2 ecx=dw3 (no cycle) -> rax = TRB addr
ring_enq:
    mov     r8, [rdi + R_BASE]
    mov     eax, [rdi + R_IDX]
    mov     r9d, eax
    shl     rax, 4
    add     r8, rax
    mov     [r8], rsi
    mov     [r8 + 8], edx
    or      ecx, [rdi + R_CYC]
    mov     [r8 + 12], ecx
    mov     rax, r8
    inc     r9d
    cmp     r9d, 255
    jb      .st
    mov     r10, [rdi + R_BASE]
    mov     [r10 + 255*16], r10
    mov     dword [r10 + 255*16 + 8], 0
    mov     ecx, (6 << 10) | 2          ; Link TRB, Toggle Cycle
    or      ecx, [rdi + R_CYC]
    mov     [r10 + 255*16 + 12], ecx
    xor     dword [rdi + R_CYC], 1
    xor     r9d, r9d
.st:
    mov     [rdi + R_IDX], r9d
    ret

; ---------------------------------------------------------------------------
; event ring (rbx = controller block)
; ---------------------------------------------------------------------------
evt_next:                               ; -> eax 1 if event copied to S_ETRB
    mov     eax, [rbx + S_EVTIDX]
    mov     edx, eax
    shl     rax, 4
    lea     rcx, [rbx + CB_EVT]
    add     rcx, rax
    mov     eax, [rcx + 12]
    and     eax, 1
    cmp     eax, [rbx + S_EVTCYC]
    jne     .none
    mov     rax, [rcx]
    mov     [rbx + S_ETRB], rax
    mov     rax, [rcx + 8]
    mov     [rbx + S_ETRB + 8], rax
    inc     edx
    cmp     edx, 256
    jb      .nw
    xor     edx, edx
    xor     dword [rbx + S_EVTCYC], 1
.nw:
    mov     [rbx + S_EVTIDX], edx
    mov     eax, edx
    shl     rax, 4
    lea     rcx, [rbx + CB_EVT]
    add     rax, rcx
    or      rax, 8                      ; EHB
    mov     rcx, [rbx + S_RT]
    mov     [rcx + 0x38], eax
    mov     dword [rcx + 0x3C], 0
    mov     eax, 1
    ret
.none:
    xor     eax, eax
    ret

; evt_keep: the event in S_ETRB is not the one a command or control transfer waits for. A
; transfer event is queued for xhci_poll: another device's keyboard report must not be lost,
; or its endpoint is never re-armed. A Stopped event (26-28) is the answer to our own Stop
; Endpoint and is dropped: handled as an error it would stop the endpoint again, forever.
; Anything else is dropped too, as is an event over 31 queued.
evt_keep:
    mov     eax, [rbx + S_ETRB + 12]
    shr     eax, 10
    and     eax, 0x3F
    cmp     eax, 32                     ; Transfer
    jne     .r
    mov     eax, [rbx + S_ETRB + 8]
    shr     eax, 24                     ; completion code
    sub     eax, 26                     ; Stopped, - Length Invalid, - Short Packet
    cmp     eax, 2
    jbe     .r
    mov     eax, [rbx + S_PHEAD]
    lea     ecx, [rax + 1]
    and     ecx, 31
    cmp     ecx, [rbx + S_PTAIL]
    je      .r
    shl     eax, 4
    lea     rdx, [rbx + S_PEND]
    add     rdx, rax
    mov     rax, [rbx + S_ETRB]
    mov     [rdx], rax
    mov     rax, [rbx + S_ETRB + 8]
    mov     [rdx + 8], rax
    mov     [rbx + S_PHEAD], ecx
.r: ret

; wait_evt: edi = event type, esi = slot id (0 = any), edx = endpoint id (0 = any)
; -> eax 1 / 0 timeout. Other transfer events that arrive meanwhile are kept (evt_keep).
wait_evt:
    push    r11                         ; ep_recover keeps its slot/endpoint bits in r11
    mov     r8d, edi
    mov     r9d, esi
    mov     r11d, edx
    mov     r10d, 2000000
.lp:
    call    evt_next
    test    eax, eax
    jz      .idle
    mov     eax, [rbx + S_ETRB + 12]
    mov     edx, eax
    shr     eax, 10
    and     eax, 0x3F
    cmp     eax, r8d
    jne     .other
    test    r9d, r9d
    jz      .ok
    shr     edx, 24
    cmp     edx, r9d
    jne     .other
    test    r11d, r11d
    jz      .ok
    mov     eax, [rbx + S_ETRB + 12]
    shr     eax, 16
    and     eax, 0x1F
    cmp     eax, r11d
    jne     .other
.ok:
    mov     eax, 1
    pop     r11
    ret
.other:
    call    evt_keep
    jmp     .lp
.idle:
    mov     ecx, 1
    call    usb_udelay
    dec     r10d
    jnz     .lp
    xor     eax, eax
    pop     r11
    ret

; cmd_submit: rsi=param edx=status ecx=control -> eax=completion code, edx=slot
cmd_submit:
    lea     rdi, [rbx + S_CMDR]
    call    ring_enq
    mov     rax, [rbx + S_DB]
    mov     dword [rax], 0
    mov     edi, 33
    xor     esi, esi
    xor     edx, edx
    call    wait_evt
    test    eax, eax
    jz      .to
    mov     eax, [rbx + S_ETRB + 8]
    mov     edx, [rbx + S_ETRB + 12]
    shr     eax, 24
    shr     edx, 24
    ret
.to:
    mov     eax, 0xFF
    xor     edx, edx
    ret

; ctrl_xfer: rdi=dev state, rsi=setup qword, rdx=buf, ecx=len, r8d=1 if IN
; -> eax 0 ok, else completion code
ctrl_xfer:
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rdx
    mov     r14d, ecx
    mov     r15d, r8d
    lea     rdi, [r12 + D_EP0R]
    mov     edx, 8
    mov     ecx, (2 << 10) | (1 << 6)   ; Setup Stage, IDT
    test    r14d, r14d
    jz      .nd
    mov     eax, 2
    test    r15d, r15d
    jz      .t
    mov     eax, 3
.t: shl     eax, 16
    or      ecx, eax
.nd:
    call    ring_enq
    test    r14d, r14d
    jz      .status
    lea     rdi, [r12 + D_EP0R]
    mov     rsi, r13
    mov     edx, r14d
    mov     ecx, 3 << 10                ; Data Stage
    test    r15d, r15d
    jz      .d1
    or      ecx, 1 << 16
.d1:
    call    ring_enq
.status:
    lea     rdi, [r12 + D_EP0R]
    xor     esi, esi
    xor     edx, edx
    mov     ecx, (4 << 10) | (1 << 5)   ; Status Stage, IOC
    test    r14d, r14d
    jz      .sin
    test    r15d, r15d
    jnz     .sdone                      ; IN data -> status OUT
.sin:
    or      ecx, 1 << 16
.sdone:
    call    ring_enq
    mov     rax, [rbx + S_DB]
    mov     edx, [r12 + D_SLOT]
    mov     dword [rax + rdx*4], 1
    mov     edi, 32
    mov     esi, [r12 + D_SLOT]
    mov     edx, 1                      ; endpoint 0
    call    wait_evt
    test    eax, eax
    jz      .to
    mov     eax, [rbx + S_ETRB + 8]
    shr     eax, 24
    cmp     eax, 1
    je      .ok
    cmp     eax, 13
    je      .ok
    jmp     .ret
.ok:
    xor     eax, eax
    jmp     .ret
.to:
    mov     eax, 0xFF
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; arm_ep: rdi=ring state, rsi=buffer, edx=len, ecx=dci, r14=dev state
arm_ep:
    push    rcx
    mov     ecx, (1 << 10) | (1 << 5) | (1 << 2)   ; Normal, IOC, ISP
    call    ring_enq
    pop     rcx
    mov     rax, [rbx + S_DB]
    mov     edx, [r14 + D_SLOT]
    mov     [rax + rdx*4], ecx
    ret

; cfg_ep: edi=dci esi=mps edx=bInterval rcx=ring base r8=ring state
;         r10d = xHCI endpoint type (2 bulk OUT, 3 int OUT, 6 bulk IN, 7 int IN)
;         (uses rbx, r13d = speed) fills input context endpoint entry
cfg_ep:
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    mov     rdi, r8
    mov     rsi, rcx
    call    ring_init
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi
    mov     eax, [rbx + S_CSZ]
    mov     r9d, edi
    inc     r9d
    imul    r9, rax
    lea     r9, [rbx + CB_INCTX + r9]
    xor     eax, eax                    ; bulk endpoints: no interval
    cmp     r10d, 2
    je      .set
    cmp     r10d, 6
    je      .set
    mov     eax, edx
    test    eax, eax
    jnz     .iv
    mov     eax, 1
.iv:
    cmp     r13d, 3
    jae     .hs
    shl     eax, 3                      ; LS/FS: frames -> 125 us units
    bsr     eax, eax
    cmp     eax, 3
    jae     .c1
    mov     eax, 3
.c1:
    cmp     eax, 10
    jbe     .set
    mov     eax, 10
    jmp     .set
.hs:
    dec     eax
    cmp     eax, 15
    jbe     .set
    mov     eax, 15
.set:
    shl     eax, 16
    mov     [r9], eax
    mov     eax, esi
    shl     eax, 16
    mov     r11d, r10d
    shl     r11d, 3
    or      eax, r11d
    or      eax, 3 << 1                 ; CErr=3
    mov     [r9 + 4], eax
    mov     rax, rcx
    or      rax, 1                      ; DCS
    mov     [r9 + 8], rax
    mov     eax, esi                    ; average TRB length = max packet size
    cmp     r10d, 2
    je      .bk
    cmp     r10d, 6
    je      .bk
    shl     eax, 16                     ; interrupt: max ESIT payload = max packet size
    or      eax, esi
.bk:
    mov     [r9 + 16], eax
    ret

; ---------------------------------------------------------------------------
; enum_dev: edi = root port (1-based), esi = port speed id, rbx = controller
; -> eax 0 claimed by a class driver, 1 no driver wanted it, -1 error
; ---------------------------------------------------------------------------
enum_dev:
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi
    mov     r13d, esi
    mov     eax, [rbx + S_NDEV]
    cmp     eax, MAXDEV
    jae     .fail0
    imul    edx, eax, DEVSZ
    lea     r14, [rbx + S_DEVS]
    add     r14, rdx
    imul    edx, eax, DEV_STRIDE
    lea     r15, [rbx + CB_DEV]
    add     r15, rdx
    mov     rdi, r14
    xor     eax, eax
    mov     ecx, DEVSZ / 8
    rep     stosq
    mov     [r14 + D_CTRL], rbx
    mov     [r14 + D_DMA], r15
    ; Enable Slot
    xor     esi, esi
    xor     edx, edx
    mov     ecx, 9 << 10
    call    cmd_submit
    cmp     eax, 1
    jne     .fail0
    test    edx, edx
    jz      .fail0
    cmp     edx, [rbx + S_MAXSLOTS]
    ja      .fail0
    mov     [r14 + D_SLOT], edx
    mov     [r14 + D_SPEED], r13d
    mov     [r14 + D_PORT], r12d
    mov     rdi, r15                    ; zero output context
    xor     eax, eax
    mov     ecx, 512
    rep     stosq
    mov     edx, [r14 + D_SLOT]
    mov     [rbx + CB_DCBAA + rdx*8], r15
    lea     rdi, [r14 + D_EP0R]
    lea     rsi, [r15 + DV_EP0]
    call    ring_init
    ; input context: slot + EP0
    lea     rdi, [rbx + CB_INCTX]
    xor     eax, eax
    mov     ecx, 512
    rep     stosq
    lea     rdi, [rbx + CB_INCTX]
    mov     dword [rdi + 4], 3          ; add A0 | A1
    mov     eax, [rbx + S_CSZ]
    mov     ecx, r13d
    shl     ecx, 20
    or      ecx, 1 << 27
    mov     [rdi + rax], ecx
    mov     ecx, r12d
    shl     ecx, 16
    mov     [rdi + rax + 4], ecx
    lea     rdx, [rdi + rax*2]
    mov     ecx, 8
    cmp     r13d, 3
    jne     .nh
    mov     ecx, 64
.nh:
    cmp     r13d, 4
    jb      .mok
    mov     ecx, 512
.mok:
    shl     ecx, 16
    or      ecx, (4 << 3) | (3 << 1)    ; Control, CErr=3
    mov     [rdx + 4], ecx
    lea     rax, [r15 + DV_EP0]
    or      rax, 1
    mov     [rdx + 8], rax
    mov     dword [rdx + 16], 8
    lea     rsi, [rbx + CB_INCTX]
    xor     edx, edx
    mov     ecx, 11 << 10               ; Address Device
    mov     eax, [r14 + D_SLOT]
    shl     eax, 24
    or      ecx, eax
    call    cmd_submit
    cmp     eax, 1
    jne     .fail
    mov     ecx, 5
    call    usb_mdelay
    ; device descriptor (first 8 bytes) -> bMaxPacketSize0
    mov     rdi, r14
    mov     rsi, 0x0008000001000680
    lea     rdx, [r15 + DV_BUF]
    mov     ecx, 8
    mov     r8d, 1
    call    ctrl_xfer
    test    eax, eax
    jnz     .fail
    cmp     r13d, 1                     ; full speed: fix EP0 max packet size
    jne     .cfg
    movzx   ebp, byte [r15 + DV_BUF + 7]
    cmp     ebp, 8
    je      .cfg
    lea     rdi, [rbx + CB_INCTX]
    xor     eax, eax
    mov     ecx, 512
    rep     stosq
    lea     rdx, [rbx + CB_INCTX]
    mov     dword [rdx + 4], 2          ; add A1
    mov     eax, [rbx + S_CSZ]
    lea     rsi, [r15 + rax]            ; output EP0 context
    lea     rdx, [rdx + rax*2]
    mov     rdi, rdx
    mov     ecx, 8
    rep     movsd
    and     dword [rdx + 4], 0xFFFF
    mov     ecx, ebp
    shl     ecx, 16
    or      [rdx + 4], ecx
    lea     rsi, [rbx + CB_INCTX]
    xor     edx, edx
    mov     ecx, 13 << 10               ; Evaluate Context
    mov     eax, [r14 + D_SLOT]
    shl     eax, 24
    or      ecx, eax
    call    cmd_submit
    cmp     eax, 1
    jne     .fail
.cfg:
    ; full device descriptor: vendor, product, class (a failure here is tolerated)
    mov     rdi, r14
    mov     rsi, 0x0012000001000680
    lea     rdx, [r15 + DV_DEVD]
    mov     ecx, 18
    mov     r8d, 1
    call    ctrl_xfer
    test    eax, eax
    jnz     .nodd
    movzx   eax, word [r15 + DV_DEVD + 8]
    movzx   ecx, word [r15 + DV_DEVD + 10]
    shl     ecx, 16
    or      eax, ecx
    mov     [r14 + D_VIDPID], eax
    movzx   eax, byte [r15 + DV_DEVD + 4]
    movzx   ecx, byte [r15 + DV_DEVD + 5]
    shl     ecx, 8
    or      eax, ecx
    movzx   ecx, byte [r15 + DV_DEVD + 6]
    shl     ecx, 16
    or      eax, ecx
    mov     [r14 + D_CLASS], eax
.nodd:
    ; configuration descriptor: header, then full
    mov     rdi, r14
    mov     rsi, 0x0009000002000680
    lea     rdx, [r15 + DV_BUF]
    mov     ecx, 9
    mov     r8d, 1
    call    ctrl_xfer
    test    eax, eax
    jnz     .fail
    movzx   ecx, word [r15 + DV_BUF + 2]
    cmp     ecx, 9
    jb      .fail
    cmp     ecx, 512
    jbe     .tl
    mov     ecx, 512
.tl:
    mov     [r14 + D_CFGLEN], ecx
    lea     rdi, [r15 + DV_BUF]         ; zero the buffer: after a short read the rest
    xor     eax, eax                    ; has bLength 0, not an older descriptor
    push    rcx
    mov     ecx, 512 / 8
    rep     stosq
    pop     rcx
    mov     rsi, 0x02000680
    mov     rax, rcx
    shl     rax, 48
    or      rsi, rax
    mov     rdi, r14
    lea     rdx, [r15 + DV_BUF]
    mov     r8d, 1
    call    ctrl_xfer
    test    eax, eax
    jnz     .fail
    ; descriptors are in place: offer the device to the class drivers
    lea     rsi, [rel xhci_drivers]
.dl:
    mov     rax, [rsi]
    test    rax, rax
    jz      .nothid
    push    rsi
    mov     rdi, r14
    call    rax
    pop     rsi
    test    eax, eax
    jz      .claimed
    cmp     eax, 1
    jne     .fail                       ; a driver took it but could not set it up
    add     rsi, 16
    jmp     .dl
.claimed:
    mov     [r14 + D_DRV], rsi
    inc     dword [rbx + S_NDEV]
    xor     eax, eax
    jmp     .out
.nothid:                                ; no class driver wanted it
    call    disable_slot
    mov     eax, 1
    jmp     .out
.fail:
    call    disable_slot
.fail0:
    mov     eax, -1
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    ret

; disable_slot: r14 = dev state (slot may be 0)
disable_slot:
    mov     edx, [r14 + D_SLOT]
    test    edx, edx
    jz      .r
    mov     qword [rbx + CB_DCBAA + rdx*8], 0
    xor     esi, esi
    xor     edx, edx
    mov     ecx, 10 << 10
    mov     eax, [r14 + D_SLOT]
    shl     eax, 24
    or      ecx, eax
    call    cmd_submit
.r: ret

; ---------------------------------------------------------------------------
; ctrl_bringup: rbx = controller block, edi = PCI bdf -> eax = devices claimed
; ---------------------------------------------------------------------------
ctrl_bringup:
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r15d, edi
    ; zero state, DCBAA, ERST/SPAD, event ring
    lea     rdi, [rbx + CB_STATE]
    xor     eax, eax
    mov     ecx, 512
    rep     stosq
    mov     rdi, rbx
    mov     ecx, 0x1000 / 8
    rep     stosq
    lea     rdi, [rbx + CB_EVT]
    mov     ecx, 512
    rep     stosq
    ; ---- PCI: Intel port routing, BAR, decode ----
    mov     edi, r15d
    xor     esi, esi
    call    pcfg_rd
    cmp     ax, 0x8086
    jne     .noint
    shr     eax, 16
    cmp     ax, 0x1E31
    je      .intel
    cmp     ax, 0x8C31
    je      .intel
    cmp     ax, 0x9C31
    je      .intel
    cmp     ax, 0x8CB1
    je      .intel
    cmp     ax, 0x9CB1
    jne     .noint
.intel:
    mov     edi, r15d
    mov     esi, 0xDC                   ; USB3 port routing mask
    call    pcfg_rd
    mov     r8d, eax
    mov     edi, r15d
    mov     esi, 0xD8                   ; USB3 SuperSpeed enable
    call    pcfg_wr
    mov     edi, r15d
    mov     esi, 0xD4                   ; USB2 port routing mask
    call    pcfg_rd
    mov     r8d, eax
    mov     edi, r15d
    mov     esi, 0xD0                   ; XUSB2PR: route USB2 ports to xHCI
    call    pcfg_wr
.noint:
    mov     edi, r15d
    mov     esi, 4
    call    pcfg_rd
    mov     r12d, eax                   ; command register
    mov     edi, r15d
    mov     esi, 0x10
    call    pcfg_rd
    test    eax, 1
    jnz     .bad
    mov     r13d, eax                   ; raw BAR0
    mov     ecx, eax
    shr     ecx, 1
    and     ecx, 3
    cmp     ecx, 2
    jne     .b32
    mov     edi, r15d
    mov     esi, 0x14
    call    pcfg_rd
    mov     [rbx + S_BARHI], eax
.b32:
    and     r13d, 0xFFFFFFF0
    mov     eax, r13d
    or      eax, [rbx + S_BARHI]
    jz      .bad
    ; size the BAR (decode off while probing)
    mov     r8d, r12d
    and     r8d, ~7
    mov     edi, r15d
    mov     esi, 4
    call    pcfg_wr
    mov     r8d, 0xFFFFFFFF
    mov     edi, r15d
    mov     esi, 0x10
    call    pcfg_wr
    mov     edi, r15d
    mov     esi, 0x10
    call    pcfg_rd
    and     eax, 0xFFFFFFF0
    not     eax
    inc     eax
    mov     r14d, eax                   ; BAR size
    mov     edi, r15d
    mov     esi, 0x10
    mov     r8d, r13d
    call    pcfg_wr
    mov     r8d, r12d
    or      r8d, 6                      ; memory space + bus master
    mov     edi, r15d
    mov     esi, 4
    call    pcfg_wr
    test    r14d, r14d
    jz      .sz
    cmp     r14d, 0x100000
    jbe     .szok
.sz:
    mov     r14d, 0x10000
.szok:
    mov     edi, [rbx + S_BARHI]
    shl     rdi, 32
    mov     eax, r13d
    or      rdi, rax
    mov     esi, r14d
    call    usb_map_mmio
    test    rax, rax
    jz      .bad
    mov     r13, rax                    ; virtual address of the registers
    mov     [rbx + S_MMIO], r13
    ; ---- capability registers ----
    movzx   eax, byte [r13]
    lea     rax, [r13 + rax]
    mov     [rbx + S_OP], rax
    mov     eax, [r13 + 4]              ; HCSPARAMS1
    mov     ecx, eax
    and     ecx, 0xFF
    mov     [rbx + S_MAXSLOTS], ecx
    shr     eax, 24
    mov     [rbx + S_MAXPORTS], eax
    mov     eax, [r13 + 8]              ; HCSPARAMS2: scratchpad count
    mov     ecx, eax
    shr     ecx, 21
    and     ecx, 0x1F
    shl     ecx, 5
    shr     eax, 27
    or      ecx, eax
    mov     r14d, ecx                   ; scratchpad buffers
    cmp     r14d, 16
    ja      .bad
    mov     eax, [r13 + 0x10]           ; HCCPARAMS1
    mov     r12d, eax
    mov     ecx, 32
    test    eax, 4
    jz      .csz
    mov     ecx, 64
.csz:
    mov     [rbx + S_CSZ], ecx
    mov     eax, [r13 + 0x14]
    and     eax, ~3
    lea     rax, [r13 + rax]
    mov     [rbx + S_DB], rax
    mov     eax, [r13 + 0x18]
    and     eax, ~0x1F
    lea     rax, [r13 + rax]
    mov     [rbx + S_RT], rax
    ; ---- BIOS -> OS handoff (USB Legacy Support capability) ----
    mov     eax, r12d
    shr     eax, 16
    jz      .nohand
    lea     rdx, [r13 + rax*4]
.xc:
    mov     eax, [rdx]
    cmp     al, 1
    jne     .xn
    or      dword [rdx], 1 << 24        ; OS owned semaphore
    mov     rdi, rdx
    mov     esi, 1 << 16
    xor     edx, edx
    mov     ecx, 1000
    call    mmio_wait                   ; BIOS owned bit clears
    ; (timeout: continue anyway, force-clear the BIOS bit below)
    mov     rdx, rdi
    and     dword [rdx], ~(1 << 16)
    mov     eax, [rdx + 4]              ; USBLEGCTLSTS: SMI off, ack events
    and     eax, (1 << 3) | (0xFF << 5) | (7 << 17)
    or      eax, 7 << 29
    mov     [rdx + 4], eax
    jmp     .nohand
.xn:
    movzx   eax, ah
    test    eax, eax
    jz      .nohand
    lea     rdx, [rdx + rax*4]
    jmp     .xc
.nohand:
    ; ---- halt + reset ----
    mov     rdi, [rbx + S_OP]
    mov     eax, [rdi]
    test    al, 1
    jz      .halted
    and     eax, ~1
    mov     [rdi], eax
    lea     rdi, [rdi + 4]
    mov     esi, 1
    mov     edx, 1
    mov     ecx, 200
    call    mmio_wait
.halted:
    mov     rdi, [rbx + S_OP]
    mov     dword [rdi], 2              ; HCRST
    mov     ecx, 2
    call    usb_mdelay
    mov     rdi, [rbx + S_OP]
    mov     esi, 2
    xor     edx, edx
    mov     ecx, 1000
    call    mmio_wait
    test    eax, eax
    jnz     .bad
    mov     rdi, [rbx + S_OP]
    add     rdi, 4
    mov     esi, 1 << 11                ; CNR
    xor     edx, edx
    mov     ecx, 1000
    call    mmio_wait
    test    eax, eax
    jnz     .bad
    ; ---- program structures ----
    mov     rdi, [rbx + S_OP]
    mov     eax, [rbx + S_MAXSLOTS]
    mov     [rdi + 0x38], eax           ; CONFIG
    test    r14d, r14d
    jz      .nsp
    xor     ecx, ecx
.spl:
    lea     rax, [rbx + CB_SPPAGES]
    mov     edx, ecx
    shl     edx, 12
    add     rax, rdx
    mov     [rbx + CB_SPAD + rcx*8], rax
    inc     ecx
    cmp     ecx, r14d
    jb      .spl
    lea     rax, [rbx + CB_SPAD]
    mov     [rbx + CB_DCBAA], rax
    ; scratchpad pages must be zero
    lea     rdi, [rbx + CB_SPPAGES]
    mov     eax, r14d
    shl     eax, 9
    mov     ecx, eax
    xor     eax, eax
    rep     stosq
.nsp:
    mov     rdi, [rbx + S_OP]
    lea     rax, [rbx + CB_DCBAA]
    mov     [rdi + 0x30], eax
    mov     dword [rdi + 0x34], 0
    lea     rdi, [rbx + S_CMDR]
    lea     rsi, [rbx + CB_CMD]
    call    ring_init
    mov     rdi, [rbx + S_OP]
    lea     rax, [rbx + CB_CMD]
    or      eax, 1                      ; RCS
    mov     [rdi + 0x18], eax
    mov     dword [rdi + 0x1C], 0
    ; event ring
    mov     dword [rbx + S_EVTIDX], 0
    mov     dword [rbx + S_EVTCYC], 1
    lea     rax, [rbx + CB_EVT]
    mov     [rbx + CB_ERST], rax
    mov     dword [rbx + CB_ERST + 8], 256
    mov     rcx, [rbx + S_RT]
    mov     dword [rcx + 0x28], 1       ; ERSTSZ
    mov     [rcx + 0x38], eax           ; ERDP
    mov     dword [rcx + 0x3C], 0
    lea     rax, [rbx + CB_ERST]
    mov     [rcx + 0x30], eax           ; ERSTBA (last)
    mov     dword [rcx + 0x34], 0
    ; run
    mov     rdi, [rbx + S_OP]
    mov     dword [rdi], 1              ; RS, interrupts stay off (polled)
    mov     rdi, [rbx + S_OP]
    add     rdi, 4
    mov     esi, 1
    xor     edx, edx
    mov     ecx, 200
    call    mmio_wait
    test    eax, eax
    jnz     .bad
    ; ---- ports: power, settle, reset, enumerate ----
    mov     r12d, 1
.pp:
    cmp     r12d, [rbx + S_MAXPORTS]
    ja      .ppd
    mov     eax, r12d
    call    port_addr
    mov     ecx, [rax]
    test    ecx, 0x200
    jnz     .ppn
    and     ecx, PORTSC_KEEP
    or      ecx, 0x200
    mov     [rax], ecx
.ppn:
    inc     r12d
    jmp     .pp
.ppd:
    mov     ecx, 300
    call    usb_mdelay
    mov     r12d, 1
.sc:
    cmp     r12d, [rbx + S_MAXPORTS]
    ja      .scd
    mov     eax, r12d
    call    port_addr
    mov     r13, rax
    mov     ecx, [r13]
    test    ecx, 1                      ; CCS
    jz      .scn
    test    ecx, 2                      ; already enabled (USB3)
    jnz     .en
    and     ecx, PORTSC_KEEP
    or      ecx, 0x10                   ; PR
    mov     [r13], ecx
    mov     rdi, r13
    mov     esi, 1 << 21                ; PRC
    mov     edx, 1 << 21
    mov     ecx, 500
    call    mmio_wait
    mov     ecx, [r13]
    and     ecx, PORTSC_KEEP
    or      ecx, PORTSC_CLRCHG
    mov     [r13], ecx
    mov     ecx, 10
    call    usb_mdelay
    mov     ecx, [r13]
    test    ecx, 2
    jz      .scn
.en:
    mov     ecx, [r13]
    shr     ecx, 10
    and     ecx, 0xF
    jz      .scn
    mov     edi, r12d
    mov     esi, ecx
    call    enum_dev
.scn:
    inc     r12d
    jmp     .sc
.scd:
    ; ---- let each class driver queue its first transfers ----
    xor     r12d, r12d
.ar:
    cmp     r12d, [rbx + S_NDEV]
    jae     .ard
    imul    eax, r12d, DEVSZ
    lea     r14, [rbx + S_DEVS]
    add     r14, rax
    mov     rax, [r14 + D_DRV]
    mov     rax, [rax + 8]              ; start
    test    rax, rax
    jz      .an
    mov     rdi, r14
    call    rax
.an:
    inc     r12d
    jmp     .ar
.ard:
    mov     eax, [rbx + S_NDEV]
    jmp     .ret
.bad:
    xor     eax, eax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    ret

port_addr:                              ; eax = port (1-based) -> rax = PORTSC addr
    dec     eax
    shl     eax, 4
    add     rax, [rbx + S_OP]
    add     rax, 0x400
    ret

; ---------------------------------------------------------------------------
; xhci_start: scan PCI for xHCI (class 0C/03/30), bring up each
; ---------------------------------------------------------------------------
xhci_start:
    cmp     byte [rel g_started], 0
    jne     .have                       ; already running: keep the rate the first call gave
    mov     [rel g_tscmhz], edi         ; TSC cycles per us (0 = unknown: port 0x80 delays)
.have:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    cld
    cmp     byte [rel g_started], 0     ; a second call (another class driver's init): nothing to redo
    jne     .done
    mov     dword [rel g_nctrl], 0
    xor     r12d, r12d                  ; bus
.bus:
    xor     r13d, r13d                  ; device
.dev:
    xor     r14d, r14d                  ; function
.fn:
    mov     r15d, r12d
    shl     r15d, 16
    mov     eax, r13d
    shl     eax, 11
    or      r15d, eax
    mov     eax, r14d
    shl     eax, 8
    or      r15d, eax
    mov     edi, r15d
    xor     esi, esi
    call    pcfg_rd
    cmp     ax, 0xFFFF
    jne     .present
    test    r14d, r14d
    jz      .nextdev
    jmp     .nextfn
.present:
    mov     edi, r15d
    mov     esi, 8
    call    pcfg_rd
    shr     eax, 8
    cmp     eax, 0x0C0330
    jne     .notx
    mov     eax, [rel g_nctrl]
    cmp     eax, MAXCTRL
    jae     .done
    imul    rax, rax, CB_SIZE
    lea     rbx, [rel g_cb]
    add     rbx, rax
    mov     edi, r15d
    call    ctrl_bringup
    test    eax, eax
    jz      .unused
    inc     dword [rel g_nctrl]
    jmp     .notx
.unused:                                ; the next controller reuses this block: stop this one
    mov     rdi, [rbx + S_OP]           ; first, or it goes on writing events into it
    test    rdi, rdi                    ; (0: it failed before its registers were mapped)
    jz      .notx
    and     dword [rdi], ~1             ; Run/Stop
    add     rdi, 4
    mov     esi, 1                      ; wait for HCHalted
    mov     edx, 1
    mov     ecx, 200
    call    mmio_wait
.notx:
    test    r14d, r14d
    jnz     .nextfn
    mov     edi, r15d
    mov     esi, 0x0C
    call    pcfg_rd
    test    eax, 0x00800000
    jz      .nextdev
.nextfn:
    inc     r14d
    cmp     r14d, 8
    jb      .fn
.nextdev:
    inc     r13d
    cmp     r13d, 32
    jb      .dev
    inc     r12d
    cmp     r12d, 256
    jb      .bus
.done:
    mov     byte [rel g_started], 1
    xor     r12d, r12d
    xor     eax, eax
.cnt:
    cmp     r12d, [rel g_nctrl]
    jae     .ret
    imul    rdx, r12, CB_SIZE
    lea     rcx, [rel g_cb]
    add     eax, [rcx + rdx + S_NDEV]
    inc     r12d
    jmp     .cnt
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ---------------------------------------------------------------------------
; xhci_poll: drain events (bounded), run the class drivers' completion callbacks
; ---------------------------------------------------------------------------
xhci_poll:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    cld
    mov     al, 1
    xchg    [rel g_busy], al
    test    al, al
    jnz     .out
    xor     r12d, r12d
.cl:
    cmp     r12d, [rel g_nctrl]
    jae     .done
    imul    rax, r12, CB_SIZE
    lea     rbx, [rel g_cb]
    add     rbx, rax
    mov     r14d, 32                    ; first the transfer events a command wait set aside
.pq:
    mov     eax, [rbx + S_PTAIL]
    cmp     eax, [rbx + S_PHEAD]
    je      .pqd
    shl     eax, 4
    lea     rdx, [rbx + S_PEND]
    add     rdx, rax
    mov     rax, [rdx]
    mov     [rbx + S_ETRB], rax
    mov     rax, [rdx + 8]
    mov     [rbx + S_ETRB + 8], rax
    mov     eax, [rbx + S_PTAIL]
    inc     eax
    and     eax, 31
    mov     [rbx + S_PTAIL], eax
    call    handle_xfer
    dec     r14d
    jnz     .pq
.pqd:
    mov     r13d, 16
.ev:
    mov     eax, [rbx + S_PTAIL]        ; events were set aside (by a recovery above, or more than
    cmp     eax, [rbx + S_PHEAD]        ; the loop above takes): they are older than what is in the
    jne     .nc                         ; ring, so they go first, in the next poll
    call    evt_next
    test    eax, eax
    jz      .nc
    mov     eax, [rbx + S_ETRB + 12]
    shr     eax, 10
    and     eax, 0x3F
    cmp     eax, 32
    jne     .evn
    call    handle_xfer
.evn:
    dec     r13d
    jnz     .ev
.nc:
    inc     r12d
    jmp     .cl
.done:
    mov     byte [rel g_busy], 0
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

handle_xfer:                            ; rbx = controller, event in S_ETRB
    push    r12
    push    r13
    push    r14
    push    r15
    mov     eax, [rbx + S_ETRB + 12]
    mov     edx, eax
    shr     edx, 24                     ; slot
    shr     eax, 16
    and     eax, 0x1F
    mov     r8d, eax                    ; endpoint id (DCI)
    mov     ecx, [rbx + S_ETRB + 8]
    shr     ecx, 24                     ; completion code
    xor     r9d, r9d
.dl:
    cmp     r9d, [rbx + S_NDEV]
    jae     .out
    imul    r10d, r9d, DEVSZ
    lea     r14, [rbx + S_DEVS]
    add     r14, r10
    cmp     edx, [r14 + D_SLOT]
    je      .found
    inc     r9d
    jmp     .dl
.found:
    xor     r12d, r12d                  ; endpoint index
.fe:
    cmp     r12d, [r14 + D_NEPS]
    jae     .out
    imul    eax, r12d, EPSZ
    lea     r9, [r14 + D_EP]
    add     r9, rax
    cmp     r8d, [r9 + EP_DCI]
    je      .gotep
    inc     r12d
    jmp     .fe
.gotep:
    mov     r13d, ecx                   ; completion code for the callback
    xor     r15d, r15d                  ; r15 = buffer of the TRB the event is for, 0 if the
    mov     rax, [rbx + S_ETRB]         ; event does not point into this endpoint's ring
    mov     rdx, rax
    sub     rdx, [r9 + EP_RING + R_BASE]
    cmp     rdx, 255 * 16
    jae     .nobuf
    test    edx, 15
    jnz     .nobuf
    mov     r15, [rax]                  ; read before a recovery can queue anything
.nobuf:
    cmp     ecx, 1
    je      .okc
    cmp     ecx, 13
    je      .okc
    mov     r11d, ecx                   ; transfer error: recover the endpoint
    lea     rdi, [r9 + EP_RING]
    mov     ecx, [r9 + EP_DCI]
    call    ep_recover
    xor     ecx, ecx                    ; nothing transferred
    jmp     .cb
.okc:
    mov     ecx, [r9 + EP_LEN]
    mov     eax, [rbx + S_ETRB + 8]
    and     eax, 0xFFFFFF               ; residual
    sub     ecx, eax
    jae     .cb
    xor     ecx, ecx
.cb:
    mov     rax, [r14 + D_CB]
    test    rax, rax
    jz      .out
    mov     rdi, r14
    mov     esi, r12d
    mov     edx, r13d
    mov     r8, r15
    call    rax
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; ---------------------------------------------------------------------------
; ep_recover: a Transfer Event ended in an error. Data Buffer Error (2) leaves
; the endpoint running, so it is only re-armed. Anything else halts it: Reset
; Endpoint (Stop Endpoint if it was not halted), Set TR Dequeue Pointer past
; the failed TRB; the class driver then re-arms. edi = ring state, ecx = dci,
; r14 = dev state, rbx = controller, r11d = completion code.
; -> eax 0 if the endpoint is usable again (Set TR Dequeue Pointer only succeeds on a
; stopped endpoint, so nothing queued before is still owned by the controller), else -1.
ep_recover:
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    xor     eax, eax
    cmp     r11d, 2
    je      .arm
    mov     ecx, [r14 + D_SLOT]
    shl     ecx, 24
    mov     eax, [rsp]                  ; dci
    shl     eax, 16
    or      ecx, eax
    mov     r11d, ecx                   ; slot/dci bits for the commands
    or      ecx, 14 << 10               ; Reset Endpoint
    xor     esi, esi
    xor     edx, edx
    call    cmd_submit
    cmp     eax, 0xFF
    je      .bad                        ; controller not answering
    cmp     eax, 1
    je      .dq
    mov     ecx, r11d
    or      ecx, 15 << 10               ; Stop Endpoint
    xor     esi, esi
    xor     edx, edx
    call    cmd_submit
.dq:
    mov     rdi, [rsp + 24]
    mov     rsi, [rdi + R_BASE]
    mov     eax, [rdi + R_IDX]
    shl     rax, 4
    add     rsi, rax
    mov     eax, [rdi + R_CYC]
    or      rsi, rax                    ; DCS
    xor     edx, edx
    mov     ecx, r11d
    or      ecx, 16 << 10               ; Set TR Dequeue Pointer
    call    cmd_submit
    cmp     eax, 1
    jne     .bad
    xor     eax, eax
    jmp     .arm
.bad:
    mov     eax, -1
.arm:
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi
    ret


; ---------------------------------------------------------------------------
; driver API (see xhci.inc). Each wrapper loads rbx = the device's controller and
; keeps the internal register conventions (rbx controller, r14 device state).
; ---------------------------------------------------------------------------
xhci_cfgdesc:                           ; rdi = dev -> rax = descriptors, edx = length
    mov     rax, [rdi + D_DMA]
    add     rax, DV_BUF
    mov     edx, [rdi + D_CFGLEN]
    ret

xhci_ctrl:                              ; rdi = dev, rsi = setup, rdx = buf, ecx = len, r8d = in
    push    rbx
    push    r14
    mov     r14, rdi
    mov     rbx, [rdi + D_CTRL]
    call    ctrl_xfer
    test    eax, eax
    jz      .r
    cmp     eax, 0xFF                   ; no answer at all: nothing to recover
    je      .r
    push    rax                         ; the request failed (a STALL halts endpoint 0 until it is
    mov     r11d, eax                   ; reset): put the control ring back in working order
    lea     rdi, [r14 + D_EP0R]
    mov     ecx, 1
    call    ep_recover
    pop     rax
.r: pop     r14
    pop     rbx
    ret

; xhci_abort: rdi = dev, esi = ep index. Stop the endpoint and drop every transfer queued
; on it, for a class driver whose transfer never completed. -> eax 0 done, -1 xhci is busy.
xhci_abort:
    mov     al, 1
    xchg    [rel g_busy], al
    test    al, al
    jnz     .busy
    push    rbx
    push    r14
    mov     r14, rdi
    mov     rbx, [rdi + D_CTRL]
    imul    eax, esi, EPSZ
    lea     rdi, [r14 + D_EP + rax]
    mov     ecx, [rdi + EP_DCI]
    lea     rdi, [rdi + EP_RING]
    mov     r11d, 0xFF                  ; anything but Data Buffer Error: reset or stop
    call    ep_recover
    pop     r14
    pop     rbx
    mov     byte [rel g_busy], 0
    ret
.busy:
    mov     eax, -1
    ret

; xhci_kick: rdi = dev, esi = ep index. Ring the endpoint's doorbell again without queuing
; anything. A real controller keeps polling an endpoint whose transfer the device NAKed;
; QEMU's xHCI model parks it until the next doorbell.
xhci_kick:
    imul    eax, esi, EPSZ
    mov     ecx, [rdi + D_EP + rax + EP_DCI]
    mov     rax, [rdi + D_CTRL]
    mov     rax, [rax + S_DB]
    mov     edx, [rdi + D_SLOT]
    mov     [rax + rdx*4], ecx
    ret

xhci_submit:                            ; rdi = dev, esi = ep index, rdx = buf, ecx = len
    push    rbx
    push    r14
    mov     r14, rdi
    mov     rbx, [rdi + D_CTRL]
    imul    eax, esi, EPSZ
    lea     r8, [r14 + D_EP]
    add     r8, rax
    mov     [r8 + EP_LEN], ecx
    lea     rdi, [r8 + EP_RING]
    mov     rsi, rdx
    mov     edx, ecx
    mov     ecx, [r8 + EP_DCI]
    call    arm_ep
    pop     r14
    pop     rbx
    ret

; xhci_configure: rdi = dev, rsi = endpoint table (EPT_*), edx = count, ecx = cfgval
;   -> eax 0 / -1. Sets up the transfer rings, issues Configure Endpoint, then
;   SET_CONFIGURATION (the order the HID driver always used).
xhci_configure:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r14, rdi
    mov     rbx, [rdi + D_CTRL]
    mov     r15, [rdi + D_DMA]
    mov     r12, rsi
    mov     ebp, edx
    mov     [r14 + D_CFGVAL], ecx
    mov     r13d, [r14 + D_SPEED]
    test    ebp, ebp
    jz      .fail
    cmp     ebp, MAXEP
    ja      .fail
    xor     r9d, r9d                    ; i
    mov     r11d, 1                     ; add flags: slot context
    xor     r10d, r10d                  ; highest DCI
.fe:
    movzx   eax, byte [r12 + r9*8 + EPT_ADDR]
    mov     ecx, eax
    and     ecx, 15
    shl     ecx, 1
    test    al, 0x80
    jz      .o
    inc     ecx                         ; IN: DCI = 2n + 1
.o:
    cmp     ecx, 2                      ; endpoint 0 here would overwrite the slot / EP0 context
    jb      .fail
    imul    edx, r9d, EPSZ
    lea     r8, [r14 + D_EP]
    add     r8, rdx
    mov     [r8 + EP_DCI], ecx
    movzx   eax, word [r12 + r9*8 + EPT_MPS]
    and     eax, 0x7FF
    jz      .fail
    mov     [r8 + EP_MPS], eax
    movzx   eax, byte [r12 + r9*8 + EPT_INTV]
    mov     [r8 + EP_INTV], eax
    mov     dword [r8 + EP_LEN], 0
    mov     eax, 1
    shl     eax, cl
    or      r11d, eax
    cmp     ecx, r10d
    cmova   r10d, ecx
    inc     r9d
    cmp     r9d, ebp
    jb      .fe
    mov     [r14 + D_NEPS], ebp
    lea     rdi, [rbx + CB_INCTX]       ; input context
    xor     eax, eax
    mov     ecx, 512
    rep     stosq
    lea     rdi, [rbx + CB_INCTX]
    mov     [rdi + 4], r11d
    mov     eax, [rbx + S_CSZ]
    lea     rdi, [rdi + rax]            ; slot context <- output slot context
    mov     rsi, r15
    mov     ecx, 8
    rep     movsd
    lea     rdi, [rbx + CB_INCTX]
    mov     eax, [rbx + S_CSZ]
    mov     ecx, [rdi + rax]
    and     ecx, 0x07FFFFFF
    mov     edx, r10d
    shl     edx, 27                     ; context entries = highest DCI
    or      ecx, edx
    mov     [rdi + rax], ecx
    mov     dword [rsp], 0
.ce:
    mov     eax, [rsp]
    imul    edx, eax, EPSZ
    lea     r8, [r14 + D_EP]
    add     r8, rdx                     ; endpoint entry
    mov     edi, [r8 + EP_DCI]
    mov     esi, [r8 + EP_MPS]
    mov     edx, [r8 + EP_INTV]
    shl     eax, 12
    lea     rcx, [r15 + DV_RING0 + rax]
    mov     eax, [rsp]
    movzx   r10d, byte [r12 + rax*8 + EPT_TYPE]
    mov     r9d, edi
    and     r9d, 1                      ; direction: IN endpoints have an odd DCI
    cmp     r10d, 2
    jne     .xi
    lea     r10d, [r9*4 + 2]            ; bulk: OUT 2, IN 6
    jmp     .xt
.xi:
    lea     r10d, [r9*4 + 3]            ; interrupt: OUT 3, IN 7
.xt:
    lea     r8, [r8 + EP_RING]
    call    cfg_ep
    inc     dword [rsp]
    mov     eax, [rsp]
    cmp     eax, ebp
    jb      .ce
    lea     rsi, [rbx + CB_INCTX]
    xor     edx, edx
    mov     ecx, 12 << 10               ; Configure Endpoint
    mov     eax, [r14 + D_SLOT]
    shl     eax, 24
    or      ecx, eax
    call    cmd_submit
    cmp     eax, 1
    jne     .fail
    mov     rdi, r14                    ; SET_CONFIGURATION
    mov     esi, [r14 + D_CFGVAL]
    shl     esi, 16
    or      esi, 0x0900
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    xhci_ctrl                   ; recovers endpoint 0 on failure
    test    eax, eax
    jnz     .fail
    jmp     .ret                        ; eax = 0
.fail:
    mov     eax, -1
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ---------------------------------------------------------------------------
; usb_map_mmio: rdi = phys, rsi = len -> rax = uncached virtual address (0 = fail)
; Maps the range with 2 MiB pages (P|RW|PS|PWT|PCD) in a private window at
; PML4[3] = 0x180_0000_0000, so a BAR above the kernel's identity map (OVMF
; puts 64-bit BARs there) is reachable. Needs the consumer's pml4_table.
; ---------------------------------------------------------------------------
usb_map_mmio:
    push    rbx
    lea     rbx, [rel usbmmio_pd]
    cmp     byte [rel usbmmio_ready], 0
    jne     .ready
    lea     rax, [rel usbmmio_pdpt]
    or      rax, 0x03
    lea     rcx, [rel pml4_table]
    mov     [rcx + 3*8], rax
    mov     rax, rbx
    or      rax, 0x03
    lea     rcx, [rel usbmmio_pdpt]
    mov     [rcx], rax
    mov     byte [rel usbmmio_ready], 1
.ready:
    mov     rcx, rdi
    and     rcx, ~0x1FFFFF              ; base of the first 2 MiB page
    lea     rax, [rdi + rsi + 0x1FFFFF]
    sub     rax, rcx
    shr     rax, 21                     ; number of pages
    mov     rdx, [rel usbmmio_next]
    lea     r8, [rdx + rax]
    cmp     r8, 512
    ja      .fail
    mov     [rel usbmmio_next], r8
    mov     r9, rdx
.lp:
    mov     r8, rcx
    or      r8, 0x9B
    mov     [rbx + rdx*8], r8
    add     rcx, 0x200000
    inc     rdx
    dec     rax
    jnz     .lp
    mov     rax, cr3
    mov     cr3, rax
    mov     rax, 0x18000000000
    shl     r9, 21
    add     rax, r9
    mov     rcx, rdi
    and     ecx, 0x1FFFFF
    add     rax, rcx
    pop     rbx
    ret
.fail:
    xor     eax, eax
    pop     rbx
    ret


section .bss
alignb 4096
g_cb:           resb CB_SIZE * MAXCTRL
alignb 8
g_nctrl:        resd 1
g_busy:         resb 1
g_started:      resb 1
alignb 4096
usbmmio_pdpt:   resb 4096
usbmmio_pd:     resb 4096
usbmmio_next:   resq 1
usbmmio_ready:  resb 1
alignb 4
g_tscmhz:       resd 1
