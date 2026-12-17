%define TCP_LISTEN_PORT     8080
%define TCP_MAX_CONNS       32
%define TCP_TCB_SIZE        64
%define TCP_RX_BUF_CAP      24576       ; 24 KiB per connection (fits multi-turn JSON)
%define TCP_TX_BUF_CAP      16384       ; 16 KiB sliding TX retransmit window
%define TCP_MSS             1400        ; safe max payload per TX segment

; TCP states
%define TCP_CLOSED          0
%define TCP_SYN_RCVD        1
%define TCP_ESTABLISHED     2
%define TCP_CLOSE_WAIT      3
%define TCP_FIN_WAIT_1      4
%define TCP_FIN_WAIT_2      5
%define TCP_LAST_ACK        6

; TCP wire flag bits
%define TCP_FIN             0x01
%define TCP_SYN             0x02
%define TCP_RST             0x04
%define TCP_PSH             0x08
%define TCP_ACK             0x10

; TCB internal flags (offset +1)
%define TCB_F_HTTP_DONE     0x01
%define TCB_F_FIN_SENT      0x02
%define TCB_F_CONT_SENT     0x04

; TCB struct layout (64 bytes per slot):
%define TCB_STATE           0           ; db
%define TCB_FLAGS           1           ; db
%define TCB_RPORT           2           ; dw (HBO)
%define TCB_RIP             4           ; dd (NBO)
%define TCB_SND_UNA         8           ; dd (HBO)
%define TCB_SND_NXT         12          ; dd (HBO)
%define TCB_RCV_NXT         16          ; dd (HBO)
%define TCB_SND_WND         20          ; dd (HBO)
%define TCB_RX_LEN          24          ; dd
%define TCB_LAST_MS         28          ; dd
%define TCB_TX_UNACKED      32          ; dd
%define TCB_RTX_MS          36          ; dd
%define TCB_RTX_CNT         40          ; dd
%define TCB_FIN_MS          44          ; dd
%define TCB_RX_PTR          48          ; dq
%define TCB_TX_PTR          56          ; dq
