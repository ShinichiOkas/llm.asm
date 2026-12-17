; drivers/net_snp/snp_data.inc - read-only data for drivers/net_snp/snp.inc
%macro ns_guid 11
    dd %1
    dw %2,%3
    db %4,%5,%6,%7,%8,%9,%10,%11
%endmacro
ns_pci_io_guid:       ns_guid 0x4cf5b200,0x68b8,0x4ca5,0x9e,0xec,0xb2,0x3e,0x3f,0x50,0x02,0x9a
ns_snp_guid:          ns_guid 0xa19832b9,0xac25,0x11d3,0x9a,0x2d,0x00,0x90,0x27,0x3f,0xc1,0x4d
ns_device_path_guid:  ns_guid 0x09576e91,0x6d3f,0x11d2,0x8e,0x39,0x00,0xa0,0xc9,0x69,0x72,0x3b
ns_loaded_image_guid: ns_guid 0x5b1b31a1,0x9562,0x11d2,0x8e,0x3f,0x00,0xa0,0xc9,0x69,0x72,0x3b
; MEDIA_FILEPATH_DP node for \EFI\NET\IPXE.EFI, then the end node.
ns_ipxe_node:
    db 4,4
    dw ns_ipxe_path_end-ns_ipxe_node
    dw __utf16__('\EFI\NET\IPXE.EFI'),0
ns_ipxe_path_end:
    db 0x7f,0xff,4,0
NS_IPXE_NODE_LEN equ $-ns_ipxe_node
k_ns_use:       db 'NET: using ',0
k_ns_at:        db ' at ',0
k_ns_state:     db 'NET: SNP Start/Initialize failed, state ',0
k_ns_link_up:   db 'NET: link up after ',0
k_ns_ms:        db ' ms',13,10,0
k_ns_link_down: db 'NET: no link in 25 s',13,10,0
k_ns_ipxe:      db 'NET: iPXE driver \EFI\NET\IPXE.EFI ',0
k_ns_bind:      db 'NET: iPXE -> ',0
k_ns_none:      db 'NET: no SNP on a supported NIC',13,10,0
k_ns_ok:        db 'ok',0
k_ns_e:         db 'E',0
k_ns_hex:       db '0123456789ABCDEF'
