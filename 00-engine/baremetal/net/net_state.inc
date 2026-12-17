; --- Bare-Metal Network Stack (NIC HAL + ARP/IPv4/ICMP/DHCP/TCP/HTTP) ---
%include "hal/net_layout.inc"
reserve_align 64
net_ops:            resq 1
net_ecam:           resq 1
net_pci_record:     resq 1
net_mmio:           resq 1
net_name_ptr:       resq 1
net_pci_id:         resd 1
net_rx_cur:         resd 1
net_tx_cur:         resd 1
net_rx_cur_len:     resd 1
net_up:             resb 1
net_pci_flags:      resb 1              ; NET_PCI_FLAGS of the selected NIC
net_dhcp_ok:        resb 1
net_in_infer:       resb 1
dhcp_state:         resb 1
dhcp_bcast:         resb 1
reserve_align 8
net_mac:            resb 8
net_ip:             resd 1
net_mask:           resd 1
net_gw:             resd 1
net_pm_last:        resd 1
net_ip_id:          resw 1
resw 1
dhcp_xid:           resd 1
dhcp_offered_ip:    resd 1
dhcp_server_ip:     resd 1
dhcp_offered_mask:  resd 1
dhcp_offered_gw:    resd 1
resd 1
net_pm_ticks:       resq 1
net_tsc_base:       resq 1
net_tsc_per_ms:     resq 1
hud_idle_skip:      resd 1
resd 1
net_rx_pkts:        resq 1
net_tx_pkts:        resq 1
http_req_count:     resq 1
http_gen_fn:        resq 1
http_model_name:    resq 1
http_req_max_tokens: resq 1
http_req_msg_count: resq 1
http_msg_text_cur:  resq 1
http_req_stream:    resb 1
resb 3
http_utf8_len:      resd 1
http_gen_len:       resd 1
http_gen_trunc:     resd 1
http_gen_req:       resq 8
http_gen_stats:     resq 4
http_req_temp:      resd 1              ; temperature * 1000, -1 = not given
http_req_top_p:     resd 1              ; top_p * 1000, -1 = not given
http_req_top_k:     resd 1              ; 0 = not given
http_req_seed_set:  resb 1
http_req_bad_param: resb 1              ; parse failed on a known field's value
http_stop_hit:      resb 1
http_req_usage:     resb 1              ; stream_options.include_usage
http_req_seed:      resq 1
; "stop" sequences: output is held back while it could still be the start of one
%ifndef HTTP_STOP_MAX
%define HTTP_STOP_MAX 4
%endif
%ifndef HTTP_STOP_CAP
%define HTTP_STOP_CAP 64
%endif
http_stop_cnt:      resd 1
http_stop_hold_len: resd 1
http_stop_out_len:  resd 1
http_req_json:      resb 1              ; response_format json_object
resb 3
http_stop_lens:     resd HTTP_STOP_MAX
http_stop_strs:     resb HTTP_STOP_MAX * HTTP_STOP_CAP
http_stop_hold:     resb HTTP_STOP_CAP
http_stop_out:      resb 256
; Caller-defined tools ("tools" in the request)
http_req_tools_ptr: resq 1              ; the raw "tools" array in the request body, 0 = none
http_tc_ptr:        resq 1              ; set by the engine with finish 4: the model's call,
http_tc_len:        resq 1              ;   {"name": ..., "arguments": {...}}
http_tc_args_ptr:   resq 1
http_tc_args_len:   resq 1
http_tc_seq:        resq 1              ; numbers the call ids
http_tc_name_len:   resd 1
http_req_tools:     resb 1              ; this request carries tools the caller runs
http_req_tc_none:   resb 1              ; tool_choice "none"
http_json_trunc:    resb 1              ; json_parse_string dropped bytes at dst_cap
resb 1
http_tc_name:       resb 128
net_fmt_buf:        resb 64
http_json_key:      resb 64
http_json_val:      resb 64
net_arp_table:      resb 16 * 16
net_tcp_conns:      resb 32 * 64
net_arp_tx_buf:     resb 64
net_dhcp_buf:       resb 512
http_utf8_carry:    resb 512
http_hdr_buf:       resb 1024
http_sse_buf:       resb 2048
net_rx_frame_buf:   resb 2048
net_tx_frame_buf:   resb 2048
net_ip_tx_buf:      resb 2048
net_udp_tx_buf:     resb 2048
net_icmp_buf:       resb 2048
net_tcp_seg_buf:    resb 2048
http_msgs:          resb 64 * 24
http_msg_text_buf:  resb 16384
http_gen_buf:       resb 32768
http_resp_buf:      resb 65536
http_token:         resb 33             ; 32 hex digits + NUL, empty on entropy failure
reserve_align 4096
net_rx_ring:        resb NET_RX_DESC_CNT * 16
reserve_align 4096
net_tx_ring:        resb NET_TX_DESC_CNT * 16
reserve_align 4096
net_rx_bufs:        resb NET_RX_DESC_CNT * NET_PKT_BUF_STRIDE
reserve_align 4096
net_tx_bufs:        resb NET_TX_DESC_CNT * NET_PKT_BUF_STRIDE
reserve_align 4096
net_tcp_rx_bufs:    resb TCP_MAX_CONNS * TCP_RX_BUF_CAP
reserve_align 4096
net_tcp_tx_bufs:    resb 32 * 16384
