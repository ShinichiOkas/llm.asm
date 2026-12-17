#!/usr/bin/env python3
"""Fuzz the real netstack.asm, dhcp.asm and tokxfer.asm with hostile frames (no C compiler needed).

The NASM modules are linked unchanged into a shared object (nicshim.asm stands in for the card and
calls back into this script); ctypes drives them. An input is one mode byte, one size byte, then
the message:

  mode 0  an Ethernet frame, delivered to net_poll (ARP, ICMP echo, UDP to the bound port)
  mode 1  a DHCP message wrapped in Ethernet/IPv4/UDP 67->68, with the transaction id and client
          address patched to ours so the options reach the parser; it answers our DISCOVER as the
          offer and our REQUEST as the ACK
  mode 2  the same, but the transaction id and address are not patched: nothing may come of it
  mode 3  tokxfer fetching a blob: the message is the host's reply (24-byte header, data), repeated
          for every request with our key and offset patched in
  mode 4  tokxfer storing a blob: every PUT is acknowledged
  (the size byte: the buffer given to net_udp_recv / tok_fetch / tok_store)

The NASM code cannot be seen by a Python or ASan oracle, so the checks are: a guard page after every
buffer handed out (a read or write past it kills the process with SIGSEGV), a 0xff-filled receive
buffer, a hang (SIGALRM), and a strict reading of each input written here from the documented rules:
a frame must give exactly the reply or the queued datagram that reading allows, a lease must have
the address, mask, gateway and lease time that the ACK's options give, a fetch must give the total
the host named and the data it sent, a store must have sent chunks that cover the blob.

  fuzz_net.py replay FILE...             run the inputs once (FUZZ_NET_VERBOSE=1 shows what each did)
  fuzz_net.py run [--seconds N] [--seed S] [--dir D] [FILE...]
                                          mutate the seeds for N seconds; a failing input is saved in D
"""
import ctypes
import mmap
import os
import random
import signal
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.environ.get("NETFUZZ_SO", "build/netfuzz/libnetfuzz.so")
ME_IP, SRV_IP = bytes([10, 9, 9, 50]), bytes([10, 9, 9, 1])
ME_MAC = bytes([0x52, 0x54, 0, 0x12, 0x34, 0x56])
SRV_MAC = bytes([2, 0, 0, 0, 0, 1])
COOKIE = b"\x63\x82\x53\x63"

lib = ctypes.CDLL(os.path.abspath(LIB))
libc = ctypes.CDLL(None, use_errno=True)
libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
HAVE_TOK = hasattr(lib, "tok_fetch")
for name in ("net_init", "net_udp_bind", "net_poll", "net_udp_recv", "dhcp_acquire"):
    getattr(lib, name).restype = ctypes.c_int
lib.net_init.argtypes = [ctypes.c_uint32] * 4
lib.net_udp_bind.argtypes = [ctypes.c_uint32]
lib.net_udp_recv.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
lib.dhcp_acquire.argtypes = [ctypes.c_uint32]
if HAVE_TOK:
    lib.tokxfer_init.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    lib.tok_fetch.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.tok_store.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]


def sym(name):
    return ctypes.c_uint32.in_dll(lib, name).value


class Bad(Exception):
    pass


def bad(what, *vals):
    raise Bad(what + " (" + ", ".join(str(v) for v in vals) + ")")


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


class Guarded:
    """n usable bytes that end exactly at an inaccessible page."""

    def __init__(self, n):
        n = max(n, 1)
        self.n = n
        pages = (n + 4095) // 4096
        self.map = mmap.mmap(-1, (pages + 1) * 4096)
        base = ctypes.addressof(ctypes.c_char.from_buffer(self.map))
        if libc.mprotect(base + pages * 4096, 4096, 0):
            raise OSError("mprotect")
        self.addr = base + pages * 4096 - n

    def read(self, n=None):
        return ctypes.string_at(self.addr, self.n if n is None else n)

    def fill(self, b):
        ctypes.memset(self.addr, b, self.n)

    def close(self):
        del self.addr
        try:
            self.map.close()
        except BufferError:
            pass


# ---- the fake card -------------------------------------------------------------------------
class Card:
    def __init__(self):
        self.send_cb = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32)(self.nic_send)
        self.recv_cb = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32)(self.nic_recv)
        ctypes.c_void_p.in_dll(lib, "cb_send").value = ctypes.cast(self.send_cb, ctypes.c_void_p).value
        ctypes.c_void_p.in_dll(lib, "cb_recv").value = ctypes.cast(self.recv_cb, ctypes.c_void_p).value
        self.reset(0, b"")

    def reset(self, mode, msg):
        self.mode, self.msg = mode, msg
        self.answered = False
        self.dirtied = False
        self.matched = False
        self.sent = 0
        self.last_tx = b""
        self.cur_rx = b""
        self.ack = b""
        self.put_end = 0
        self.error = None
        self.stale = False

    def nic_send(self, frame, n):
        try:
            f = ctypes.string_at(frame, n)
            if n < 1 or n > 1514:
                bad("nic_send length", n)
            self.sent += 1
            if self.mode == 4 and n >= 66 and f[12:14] == b"\x08\x00" and f[23] == 17 and f[42:46] == b"TKXF" and f[46] == 2:
                off, ln = u32(f, 54), u32(f, 62)
                if ln > 1024 or n != 66 + ln:
                    bad("PUT chunk longer than 1024 bytes or not as long as it says", ln, n)
                if off == self.put_end:
                    self.put_end += ln                      # in order, as stop-and-wait sends them
            if n >= 42 and f[12:14] == b"\x08\x00" and f[23] == 1:
                hl = (f[14] & 15) * 4
                if f[14 + hl] == 0 and self.mode == 0:      # an echo reply holds only bytes of its request
                    if n > len(self.cur_rx):
                        bad("echo reply longer than the request", n, len(self.cur_rx))
                    if f[14 + hl + 4:n] != self.cur_rx[14 + hl + 4:n]:
                        bad("echo reply carries bytes that were not in the request", n)
            self.last_tx = f
            if self.mode:
                self.answered = False                       # the next message of ours is answered too
            return 0
        except Exception as e:                              # an exception cannot cross the asm frames
            self.error = self.error or e
            return -1

    def nic_recv(self, buf, mx):
        try:
            f = self._next()
            if f is None:
                return 0
            f = f[:mx]                                      # a driver truncates to its buffer
            ctypes.memmove(buf, f, len(f))
            return len(f)
        except Exception as e:
            self.error = self.error or e
            return 0

    def _next(self):
        m, msg = self.mode, self.msg
        if m == 0:
            if self.answered:
                return None
            self.answered = True
            self.cur_rx = msg
            return msg
        if m >= 3:
            return self._next_tok()
        t = self.last_tx
        if self.answered or len(t) < 285:
            return None
        self.answered = True
        d = bytearray(msg[:1472])
        if not self.dirtied:       # first fill the stack's receive buffer with 0xff, so that a read past the
            self.dirtied = True    # end of a later, shorter message sees data and not zeros
            return frame_udp(True, 67, 68, b"\0" + b"\xff" * 1471)
        n = len(d)
        if m == 1:
            if n >= 8:
                d[4:8] = t[46:50]                           # our transaction id
            if n >= 34:
                d[28:34] = ME_MAC                           # our hardware address
        if n > 242 and d[240] == 53 and t[284] == 3:
            d[242] = 5                                      # answer a REQUEST with an ACK
        if t[284] == 3:
            self.ack = bytes(d)
        if n >= 240 and d[0] == 2 and d[4:8] == t[46:50] and d[28:34] == ME_MAC and d[236:240] == COOKIE:
            self.matched = True                             # a message that is ours
        return frame_udp(True, 67, 68, bytes(d))

    def _next_tok(self):
        t = self.last_tx
        if self.answered or len(t) < 42:
            return None
        if t[12:14] == b"\x08\x06" and t[21] == 1:          # who has the host's address: it does
            self.answered = True
            return (ME_MAC + SRV_MAC + b"\x08\x06" + b"\0\1\x08\0\6\4\0\2" + SRV_MAC + SRV_IP + ME_MAC + ME_IP).ljust(60, b"\0")
        if len(t) >= 66 and t[12:14] == b"\x08\x00" and t[23] == 17 and t[42:46] == b"TKXF":
            d = bytearray(self.msg[:1472])
            if len(d) >= 16:
                d[8:16] = t[50:58]                          # our key and offset
                if d[5:8] == b"\0\0\0":
                    d[5:8] = t[47:50]                       # and the id of this transfer
                else:
                    self.stale = True                       # a seed that carries another id: a late reply
            if self.mode == 4 and len(d) >= 5:
                d[4] = 5                                    # every PUT is acknowledged
            self.answered = True
            return frame_udp(False, 5555, 5556, bytes(d))
        return None


def csum16(b):
    if len(b) & 1:
        b += b"\0"
    s = sum(struct.unpack(">%dH" % (len(b) // 2), b))
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    return s


def frame_udp(bcast, sport, dport, d):
    n = len(d)
    ip = bytearray(20)
    ip[0] = 0x45
    struct.pack_into(">H", ip, 2, 28 + n)
    ip[8], ip[9] = 64, 17
    ip[12:16] = SRV_IP
    ip[16:20] = b"\xff" * 4 if bcast else ME_IP
    struct.pack_into(">H", ip, 10, (~csum16(bytes(ip))) & 0xFFFF)
    return (b"\xff" * 6 if bcast else ME_MAC) + SRV_MAC + b"\x08\x00" + bytes(ip) + struct.pack(">HHHH", sport, dport, 8 + n, 0) + d


# ---- a strict reading of each input, from the rules in the headers of the modules ----------------
def expect(f):
    """What must come out of this frame: 0 nothing, 1 an ARP reply, 2 an echo reply, (3, payload) a datagram."""
    if len(f) < 42 or f[6] & 1:
        return 0
    if f[12:14] == b"\x08\x06":                              # an ARP request for us
        return int(f[14:22] == b"\0\1\x08\0\6\4\0\1" and f[38:42] == ME_IP)
    if f[12:14] != b"\x08\x00" or f[14] >> 4 != 4:
        return 0
    ihl = (f[14] & 15) * 4
    if ihl < 20 or f[20] & 0x3F or f[21]:                    # options trimmed; fragments dropped
        return 0
    total = f[16] << 8 | f[17]
    if total < ihl + 8 or total + 14 > len(f):
        return 0
    if csum16(f[14:14 + ihl]) != 0xFFFF:                     # header checksum
        return 0
    dst = f[30:34]
    if dst not in (ME_IP, b"\xff" * 4, b"\x0a\x09\x09\xff"):
        return 0
    t = f[14 + ihl:]
    if f[23] == 1:                                           # an echo request, unicast only
        return 2 if dst == ME_IP and t[0] == 8 and csum16(t[:total - ihl]) == 0xFFFF else 0
    if f[23] != 17 or (t[2] << 8 | t[3]) != 5556:
        return 0
    ul = (t[4] << 8 | t[5]) - 8
    if ul < 0 or ul + 8 + ihl > total or ul > 1500:
        return 0
    return (3, t[8:8 + ul])


def addr_ok(a):
    return a and a != 0xFFFFFFFF and (a & 255) != 127 and (a & 255) < 224


def check_lease():
    ip, gw, mask = sym("dhcp_ip"), sym("dhcp_gw"), sym("dhcp_mask")
    if not addr_ok(ip):
        bad("lease address is not a host address", ip)
    host = ~int.from_bytes(mask.to_bytes(4, "little"), "big") & 0xFFFFFFFF
    if host < 3 or host & (host + 1):
        bad("lease mask is not contiguous with >= 2 host bits", mask)
    if gw and (not addr_ok(gw) or (gw ^ ip) & mask or gw == ip):
        bad("lease gateway is not usable", gw, ip)


def check_options(ack):
    """Compare the lease with a strict reading of the ACK: an option counts only if all of it lies inside
    the datagram (a read past the end, which the guard page cannot see, shows up as a difference)."""
    mask = gw = lease = 0
    n, c = len(ack), 240
    while c < n:
        code = ack[c]
        if code == 0:
            c += 1
            continue
        if code == 255 or c + 2 > n:
            break
        ln = ack[c + 1]
        nxt = c + 2 + ln
        if nxt > n:
            break
        if code != 53 and ln >= 4:
            v = u32(ack, c + 2)
            if code == 1:
                mask = v
            elif code == 3:
                gw = v
            elif code == 51:
                lease = int.from_bytes(ack[c + 2:c + 6], "big")
        c = nxt
    ip = u32(ack, 16)
    mask = mask or 0x00FFFFFF
    if sym("dhcp_ip") != ip:
        bad("lease address differs from the ACK's yiaddr", sym("dhcp_ip"), ip)
    if sym("dhcp_mask") != mask:
        bad("lease mask differs from the ACK's option 1", sym("dhcp_mask"), mask)
    g = sym("dhcp_gw")
    if gw and g not in (gw, 0):
        bad("lease gateway differs from the ACK's option 3", g, gw)
    if not gw and g:
        bad("lease has a gateway the ACK did not give", g)
    want = lease if lease else 0xFFFFFFFF
    if sym("dhcp_lease") != want:
        bad("lease time differs from the ACK's option 51", sym("dhcp_lease"), want)


# ---- one input -----------------------------------------------------------------------------------
card = Card()
result = sent = 0


def run_one(data):
    global result, sent
    if len(data) < 2:
        return
    mode = data[0] % (5 if HAVE_TOK else 3)
    msg = data[2:2 + 1600]
    card.reset(mode, msg)
    signal.alarm(10)                                         # a hang is a failure too
    try:
        if mode == 0:
            lib.net_init(0x3209090A, 0x0109090A, 0x00FFFFFF, 1)
            lib.net_udp_bind(5556)
            for _ in range(3):
                lib.net_poll()
            mx = (data[1] & 0x7F) * 12
            g = Guarded(mx or 1)
            r = result = lib.net_udp_recv(g.addr, mx)
            if r > mx:
                bad("net_udp_recv returned more than the buffer", r, mx)
            want = expect(card.cur_rx)
            if isinstance(want, tuple):
                e = min(len(want[1]), mx)
                if r != e or g.read(e) != want[1][:e]:
                    bad("the datagram for the bound port was lost or changed", r, e)
            elif r != -1:
                bad("a datagram came out of a frame that is not for the bound port", r, want)
            if card.sent != (1 if want in (1, 2) else 0):
                bad("wrong number of replies to the frame", card.sent, want if not isinstance(want, tuple) else 3)
            g.close()
        elif mode in (1, 2):
            ctypes.c_uint32.in_dll(lib, "dhcp_ip").value = 0
            r = result = lib.dhcp_acquire(1)
            if r == 0:
                if not card.matched:
                    bad("a lease was taken from a message that is not a reply to ours")
                check_lease()
                if mode == 1:
                    if len(card.ack) < 240:
                        bad("a lease was taken from an ACK shorter than a BOOTP message", len(card.ack))
                    check_options(card.ack)
        else:
            lib.net_init(0x3209090A, 0x0109090A, 0x00FFFFFF, 1)
            lib.tokxfer_init(0x0109090A, 5555)
            size = (data[1] & 0x7F) * 40 + 1
            g = Guarded(size)
            if mode == 3:
                r = result = lib.tok_fetch(g.addr, size, 0x544C0000)
                if r > size:
                    bad("tok_fetch returned more than the buffer", r, size)
                if card.stale and r >= 0:
                    bad("tok_fetch took a reply that carries another transfer's id", r)
                if r > 0:
                    total = u32(msg, 16) if len(msg) >= 24 else -1
                    if r != total:
                        bad("tok_fetch's length is not the total the host gave", r, total)
                    ln = u32(msg, 20)
                    if ln == 0 or ln > len(msg) - 24:
                        bad("tok_fetch took a chunk the reply did not hold", ln, len(msg))
                    got = g.read(r)
                    if got != (msg[24:24 + ln] * (r // ln + 1))[:r]:
                        bad("tok_fetch stored bytes that are not the host's data", r)
            else:
                ctypes.memset(g.addr, 7, size)
                r = result = lib.tok_store(g.addr, size, 0x544C0000)
                if card.stale and r == 0:
                    bad("tok_store took an ACK that carries another transfer's id")
                if r == 0 and card.put_end != size:
                    bad("tok_store said stored, but the chunks sent do not cover the blob", card.put_end, size)
            g.close()
        sent = card.sent
    finally:
        signal.alarm(0)
    if card.error:
        raise Bad(str(card.error))


def describe(data):
    mode = data[0] % (5 if HAVE_TOK else 3) if len(data) > 1 else 0
    if mode >= 3:
        return "mode %d: result %d, sent %d" % (mode, result, sent)
    if mode:
        if result:
            return "mode %d: refused (%d), sent %d" % (mode, result, sent)
        a = lambda v: ".".join(str(x) for x in v.to_bytes(4, "little"))
        return "mode %d: lease %s mask %s gw %s" % (mode, a(sym("dhcp_ip")), a(sym("dhcp_mask")), a(sym("dhcp_gw")))
    return "mode 0: replies sent %d, udp datagram bytes %d" % (sent, result)


def mutate(rng, b):
    b = bytearray(b)
    for _ in range(rng.randint(1, 6)):
        if not b:
            break
        k = rng.randrange(6)
        if k == 0:
            b[rng.randrange(len(b))] = rng.randrange(256)
        elif k == 1:
            b[rng.randrange(len(b))] ^= 1 << rng.randrange(8)
        elif k == 2:
            del b[rng.randint(1, len(b)):]
        elif k == 3 and len(b) < 1500:
            b.append(rng.randrange(256))
        elif k == 4:
            b[rng.randrange(len(b))] = rng.choice((0, 255))
        elif k == 5 and len(b) < 1400:                       # repeat a stretch: long messages and options
            a = rng.randrange(len(b))
            b[a:a] = b[a:a + rng.randint(1, 64)]
    return bytes(b)


def main(argv):
    if len(argv) < 2 or argv[1] not in ("replay", "run"):
        print(__doc__)
        return 2
    verbose = bool(os.environ.get("FUZZ_NET_VERBOSE"))
    if argv[1] == "replay":
        for p in argv[2:]:
            data = open(p, "rb").read()
            try:
                run_one(data)
            except Bad as e:
                print("FAIL %s: %s" % (p, e), file=sys.stderr)
                return 1
            if verbose:
                print("%-40s %s" % (os.path.basename(p), describe(data)))
        print("fuzz_net: replayed %d input(s) clean" % len(argv[2:]))
        return 0
    seconds, seed, outdir, files = 30, 1, "build/netfuzz", []
    a = argv[2:]
    while a:
        if a[0] == "--seconds":
            seconds = float(a[1]); a = a[2:]
        elif a[0] == "--seed":
            seed = int(a[1]); a = a[2:]
        elif a[0] == "--dir":
            outdir = a[1]; a = a[2:]
        else:
            files.append(a[0]); a = a[1:]
    corpus = [open(p, "rb").read() for p in files]
    rng = random.Random(seed)
    cur = os.path.join(outdir, "current-input")
    os.makedirs(outdir, exist_ok=True)
    end, runs = time.time() + seconds, 0
    while time.time() < end:
        data = mutate(rng, rng.choice(corpus))
        with open(cur, "wb") as f:                           # a crash kills this process: the file is the input
            f.write(data)
        try:
            run_one(data)
        except Bad as e:
            keep = os.path.join(outdir, "crash-%d-%d" % (seed, runs))
            open(keep, "wb").write(data)
            print("FAIL: %s\ninput saved in %s" % (e, keep), file=sys.stderr)
            return 1
        runs += 1
    os.remove(cur)
    print("fuzz_net: %d mutated inputs in %.0f s (seed %d): clean" % (runs, seconds, seed))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
