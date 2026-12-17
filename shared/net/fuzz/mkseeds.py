#!/usr/bin/env python3
"""Write the replay seeds for fuzz_net.py into corpus/ (run from this directory).

Each file is: mode byte, size byte for net_udp_recv's buffer, then the message
(see the top of fuzz_net.py). The files are committed; this script says what each is."""
import os, struct

OUT = "corpus"
ME_MAC = bytes([0x52, 0x54, 0, 0x12, 0x34, 0x56])
SRV_MAC = bytes([2, 0, 0, 0, 0, 1])
ME, SRV = bytes([10, 9, 9, 50]), bytes([10, 9, 9, 1])


def csum(b):
    if len(b) & 1:
        b += b"\0"
    s = sum(struct.unpack(">%dH" % (len(b) // 2), b))
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    return ~s & 0xFFFF


def eth(typ, dst=ME_MAC):
    return dst + SRV_MAC + struct.pack(">H", typ)


def ip(proto, payload, src=SRV, dst=ME, ihl=5, total=None, flags_frag=0):
    hdr = bytearray(ihl * 4)
    hdr[0] = 0x40 | ihl
    struct.pack_into(">H", hdr, 2, total if total is not None else len(hdr) + len(payload))
    struct.pack_into(">H", hdr, 6, flags_frag)
    hdr[8], hdr[9] = 64, proto
    hdr[12:16], hdr[16:20] = src, dst
    if ihl >= 5:
        struct.pack_into(">H", hdr, 10, csum(bytes(hdr[:ihl * 4])))
    return bytes(hdr) + payload


def udp(sport, dport, data, length=None):
    return struct.pack(">HHHH", sport, dport, length if length is not None else 8 + len(data), 0) + data


def icmp_echo(data):
    h = struct.pack(">BBHHH", 8, 0, 0, 1, 1) + data
    return h[:2] + struct.pack(">H", csum(h)) + h[4:]


def arp(op=1, target=ME):
    return eth(0x0806, b"\xff" * 6) + struct.pack(">HHBBH", 1, 0x0800, 6, 4, op) + SRV_MAC + SRV + b"\0" * 6 + target


def dhcp(opts, mask=bytes([255, 255, 255, 0]), gw=SRV, yi=ME, server=SRV, lease=3600, cookie=True, pad=0):
    d = bytearray(240)
    d[0], d[1], d[2] = 2, 1, 6
    d[16:20] = yi
    d[28:34] = ME_MAC
    if cookie:
        d[236:240] = b"\x63\x82\x53\x63"
    return bytes(d) + opts + b"\0" * pad


def opts(typ=2, server=SRV, mask=bytes([255, 255, 255, 0]), gw=SRV, lease=3600, tail=b"\xff"):
    o = bytes([53, 1, typ])
    if server is not None:
        o += bytes([54, 4]) + server
    if mask is not None:
        o += bytes([1, 4]) + mask
    if gw is not None:
        o += bytes([3, 4]) + gw
    if lease is not None:
        o += bytes([51, 4]) + struct.pack(">I", lease)
    return o + tail


def tkxf(typ=3, total=100, n=100, data=None, magic=b"TKXF", tid=b"\0\0\0"):
    data = bytes(range(256)) * 5 if data is None else data
    return magic + bytes([typ]) + tid + struct.pack("<IIII", 0, 0, total, n) + data[:n if n < 1500 else 1500]


seeds = {
    # ---- mode 0: Ethernet frames for net_poll ----
    "frame_zero_len": b"",
    "frame_runt": eth(0x0800)[:13],
    "frame_arp_request": arp(),
    "frame_arp_short": arp()[:30],
    "frame_echo": eth(0x0800) + ip(1, icmp_echo(b"abcdefgh")),
    "frame_ihl_lt_5": eth(0x0800) + ip(1, icmp_echo(b"abcdefgh"), ihl=4),
    "frame_ihl_15_cut": (eth(0x0800) + ip(1, icmp_echo(b"abcd"), ihl=15))[:40],
    "frame_total_gt_frame": eth(0x0800) + ip(1, icmp_echo(b"abcdefgh"), total=1400),
    "frame_total_lt_hdr": eth(0x0800) + ip(1, icmp_echo(b"abcdefgh"), total=12),
    "frame_fragment": eth(0x0800) + ip(1, icmp_echo(b"abcdefgh"), flags_frag=0x2000),
    "frame_udp_ok": eth(0x0800) + ip(17, udp(5555, 5556, b"hello")),
    "frame_udp_len_lt_8": eth(0x0800) + ip(17, udp(5555, 5556, b"hello", length=4)),
    "frame_udp_len_gt_ip": eth(0x0800) + ip(17, udp(5555, 5556, b"hello", length=900)),
    "frame_udp_truncated": (eth(0x0800) + ip(17, udp(5555, 5556, bytes(100))))[:14 + 20 + 8 + 10],
    "frame_udp_big": eth(0x0800) + ip(17, udp(5555, 5556, bytes(1472))),
    "frame_ethertype_other": eth(0x86DD) + bytes(40),
    # ---- mode 1: a DHCP message, patched to answer our DISCOVER, then our REQUEST ----
    "dhcp_good": b"\x01\0" + dhcp(opts()),
    "dhcp_no_server_id": b"\x01\0" + dhcp(opts(server=None)),
    "dhcp_opt54_mismatch": b"\x01\0" + dhcp(opts(server=bytes([10, 9, 9, 99]))),
    "dhcp_opt_len_past_end": b"\x01\0" + dhcp(bytes([53, 1, 2, 3, 200, 10, 9, 9, 1])),
    "dhcp_opt_code_at_end": b"\x01\0" + dhcp(bytes([53, 1, 2, 54])),
    "dhcp_opt_len_zero": b"\x01\0" + dhcp(bytes([53, 1, 2, 3, 0, 255])),
    "dhcp_no_end_option": b"\x01\0" + dhcp(opts(tail=b"")),
    "dhcp_pad_only": b"\x01\0" + dhcp(b"", pad=60),
    "dhcp_runt": b"\x01\0" + dhcp(b"")[:200],
    "dhcp_no_cookie": b"\x01\0" + dhcp(opts(), cookie=False),
    "dhcp_mask_hole": b"\x01\0" + dhcp(opts(mask=bytes([255, 0, 255, 0]))),
    "dhcp_mask_32": b"\x01\0" + dhcp(opts(mask=bytes([255, 255, 255, 255]))),
    "dhcp_mask_none": b"\x01\0" + dhcp(opts(mask=None)),
    "dhcp_gw_off_net": b"\x01\0" + dhcp(opts(gw=bytes([192, 168, 5, 1]))),
    "dhcp_gw_is_us": b"\x01\0" + dhcp(opts(gw=ME)),
    "dhcp_gw_multicast": b"\x01\0" + dhcp(opts(gw=bytes([224, 0, 0, 1]))),
    "dhcp_ip_zero": b"\x01\0" + dhcp(opts(), yi=bytes(4)),
    "dhcp_ip_broadcast": b"\x01\0" + dhcp(opts(), yi=b"\xff" * 4),
    "dhcp_ip_loopback": b"\x01\0" + dhcp(opts(), yi=bytes([127, 0, 0, 5])),
    "dhcp_ip_multicast": b"\x01\0" + dhcp(opts(), yi=bytes([239, 1, 1, 1])),
    "dhcp_lease_huge": b"\x01\0" + dhcp(opts(lease=0xFFFFFFF0)),
    "dhcp_lease_zero": b"\x01\0" + dhcp(opts(lease=0)),
    # ---- mode 2: the same message with nothing patched (wrong transaction id and address) ----
    "dhcp_raw_good": b"\x02\0" + dhcp(opts()),
    # ---- mode 3: tokxfer fetching a blob; mode 4: tokxfer storing one (byte 1 sets the buffer size) ----
    "tok_fetch_one_chunk": b"\x03\x7f" + tkxf(),
    "tok_fetch_two_chunks": b"\x03\x7f" + tkxf(total=2048, n=1024),
    "tok_fetch_none": b"\x03\x7f" + tkxf(typ=4),
    "tok_fetch_total_zero": b"\x03\x7f" + tkxf(total=0, n=0),
    "tok_fetch_len_past_datagram": b"\x03\x7f" + tkxf(total=100, n=1000, data=bytes(10)),
    "tok_fetch_len_past_datagram_in_total": b"\x03\x7f" + tkxf(total=2000, n=1000, data=bytes(10)),
    "tok_fetch_second_chunk_past_total": b"\x03\x25" + tkxf(total=1481, n=1024),
    "tok_fetch_chunk_over_1024": b"\x03\x7f" + tkxf(total=2800, n=1400, data=bytes(range(256)) * 6),
    "tok_fetch_total_over_buffer": b"\x03\x01" + tkxf(total=6000, n=1024),
    "tok_fetch_total_huge": b"\x03\x7f" + tkxf(total=0xFFFFFFF0, n=100),
    "tok_fetch_len_huge": b"\x03\x7f" + tkxf(total=100, n=0xFFFFFFFF, data=bytes(8)),
    "tok_fetch_bad_magic": b"\x03\x7f" + tkxf(magic=b"TKXG"),
    "tok_fetch_runt": b"\x03\x7f" + tkxf()[:10],
    # a reply that carries another transfer's id (the fuzzer leaves a nonzero id as it is): not an answer
    "tok_fetch_stale_id": b"\x03\x7f" + tkxf(tid=b"\x01\x02\x03"),
    "tok_fetch_stale_id_none": b"\x03\x7f" + tkxf(typ=4, tid=b"\x01\0\0"),
    "tok_store_stale_id": b"\x04\x01" + tkxf(typ=5, total=0, n=0, tid=b"\0\0\x80"),
    "tok_store_small": b"\x04\x01" + tkxf(typ=5, total=0, n=0),
    "tok_store_five_chunks": b"\x04\x7f" + tkxf(typ=5, total=0, n=0),
    "tok_store_runt": b"\x04\x7f" + tkxf()[:6],
}

os.makedirs(OUT, exist_ok=True)
for name, body in seeds.items():
    mode = 0 if name.startswith("frame_") else None
    data = b"\0\x40" + body if mode == 0 else body
    open(os.path.join(OUT, name), "wb").write(data)
print(len(seeds), "seeds in", OUT)
