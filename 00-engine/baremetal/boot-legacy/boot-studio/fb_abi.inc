; System V AMD64, caller-owned structures, byte offsets. See README.md.
%ifndef FB_ABI_INC
%define FB_ABI_INC
struc Surface
    .pixels: resq 1
    .bytes:  resq 1
    .width:  resd 1
    .height: resd 1
    .pitch:  resd 1
    .format: resd 1
endstruc
%define FB_BGRX 0
%define FB_RGBX 1
struc TextBox
    .x:      resd 1
    .y:      resd 1
    .cols:   resd 1
    .rows:   resd 1
    .scale:  resd 1     ; 1 = 8x16, 2 = 16x32
    .ink:    resd 1     ; default 0x00RRGGBB
    .col:    resd 1     ; updated on return
    .row:    resd 1
    .active: resd 1     ; internal SGR state, initially zero
    .paper:  resd 1     ; background for vacated rows
    .scroll: resd 1     ; 1 to scroll a fully visible box, 0 to stop when full
             resd 1
endstruc
struc Meter
    .value:  resd 1
    .max:    resd 1
    .track:  resd 1
    .fill:   resd 1
endstruc
%define DEMO_LAST 239
%define MODE_VGA 0
%define MODE_GOP 1
%define MODE_LINUX 2
%endif
