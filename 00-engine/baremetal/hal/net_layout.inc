%ifndef NET_LAYOUT_INC
%define NET_LAYOUT_INC

; One active NIC owns the identity-mapped DMA rings. Both counts are
; powers of two and both controllers use 16-byte descriptors.
%define NET_RX_DESC_CNT     128
%define NET_RX_DESC_MASK    (NET_RX_DESC_CNT - 1)
%define NET_TX_DESC_CNT     32
%define NET_TX_DESC_MASK    (NET_TX_DESC_CNT - 1)
%define NET_PKT_BUF_SHIFT   11
%define NET_PKT_BUF_STRIDE  (1 << NET_PKT_BUF_SHIFT)

%endif
