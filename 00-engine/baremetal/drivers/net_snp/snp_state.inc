; drivers/net_snp/snp_state.inc - BSS for drivers/net_snp/snp.inc
; (TX slots reuse net_tx_bufs and net_tx_cur from net/net_state.inc).
reserve_align 64
net_snp_image:  resq 1                  ; set by the app before net_init
net_snp_bs:     resq 1                  ; set by the app before net_init
net_snp:        resq 1
net_snp_mode:   resq 1
net_snp_ipxe:   resq 2                  ; iPXE image handle, NULL (driver list)
net_snp_count:  resq 1
net_snp_buf:    resq 1
net_snp_dp:     resq 1
net_snp_pcih:   resq 1
net_snp_pciio:  resq 1
net_snp_li:     resq 1
net_snp_tmp:    resq 1
net_snp_loc:    resq 4
net_snp_rxlen:  resq 1
net_snp_txdone: resq 1
net_snp_irq:    resq 1
net_snp_ids:    resd 16
net_snp_bdfs:   resd 16
net_snp_cfg:    resd 1
net_snp_bdf:    resd 1
net_snp_busy:   resb 32
net_snp_hexbuf: resb 16
net_snp_path:   resb 1024
net_snp_ready:  resb 1
