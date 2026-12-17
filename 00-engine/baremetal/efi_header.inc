bits 64
default rel
org 0
%define PREFERRED_BASE 0x180000000
image:
    db 'MZ'
    times 0x3c-($-$$) db 0
    dd pe-image
pe: db 'PE',0,0
    dw 0x8664,3
    dd 0,0,0
    dw opt_end-opt,0x22
opt: dw 0x20b
    db 0,0
    dd reloc_page-code_page, data_end-reloc_page, virtual_end-data_end
    dd entry-image,code_page-image
    dq PREFERRED_BASE
    dd 4096,512
    dw 0,0,0,0,2,0
    dd 0,virtual_end-image,code_page-image,0
    dw 10,0x140
    dq 0x100000,0x1000,0x100000,0x1000
    dd 0,16
    times 5 dq 0
    dd reloc_page-image,12
    times 10 dq 0
opt_end:
; Section names are eight bytes including NUL padding.
%macro pe_section 5
%%name: db %1
    times 8-($-%%name) db 0
    dd %3-%2,%2-image,%4-%2,%2-image,0,0
    dw 0,0
    dd %5
%endmacro
pe_section '.text',code_page,reloc_page,reloc_page,0x60000020
pe_section '.reloc',reloc_page,data_page,data_page,0x42000040
pe_section '.data',data_page,virtual_end,data_end,0xc0000040
align 4096, db 0
code_page:
