#!/usr/bin/env python3
"""Host side of shared/net/tokxfer.asm: keeps one blob per 32-bit key as DIR/<key>.tok.

    tools/tokhost.py [--dir DIR] [--bind ADDR] [--port 5555] [--allow ADDR]... [--drop P]

--bind is the address of this machine to listen on (default 127.0.0.1, so by default
only this machine can talk to it). For a board on the LAN give this machine's LAN
address and the board's address: --bind 192.168.1.10 --allow 192.168.1.200.
Listening on all interfaces (--bind 0.0.0.0) is refused unless --allow is given.

--drop P discards a fraction P of the datagrams in each direction, to exercise
the guest's retries. A new upload replaces the stored blob only when it is complete.
There is no authentication and nothing is encrypted: anyone who can reach the port
can read or replace the stored logs. Run it on a trusted network only, and use
--allow with the guest's address to ignore everyone else (an address can be forged).
"""
import argparse, os, random, socket, struct, time

MAGIC = b"TKXF"
GET, PUT, DATA, NONE, ACK = 1, 2, 3, 4, 5
HDR = struct.Struct("<4sB3sIIII")  # magic, type, transfer id, key, offset, total, len
MAX_BLOB = 64 << 20  # largest upload accepted
STALE = 300  # seconds after which an unfinished upload of another transfer is dropped
done = {}  # key -> ids of the last uploads that completed, newest last (a repeated chunk is not stored again)


def drop_stale(directory, key):
    """Remove the unfinished uploads of this key that nobody has touched for STALE seconds."""
    now = time.time()
    for name in os.listdir(directory):
        if name.startswith(f"{key:08x}.tok.") and name.endswith(".part"):
            p = os.path.join(directory, name)
            try:
                if now - os.path.getmtime(p) > STALE:
                    os.remove(p)
            except OSError:
                pass


def handle(pkt, directory, log=print):
    """One request datagram -> reply datagram (bytes) or None."""
    if len(pkt) < HDR.size:
        return None
    magic, typ, tid, key, off, total, n = HDR.unpack_from(pkt)
    if magic != MAGIC:
        return None
    path = os.path.join(directory, f"{key:08x}.tok")

    def reply(rtyp, rtotal, data=b""):
        return HDR.pack(MAGIC, rtyp, tid, key, off, rtotal, len(data)) + data

    if typ == GET:
        if not os.path.exists(path):
            log(f"GET {key:08x} -> none")
            return reply(NONE, 0)
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            f.seek(off)
            chunk = f.read(min(n, 1024))
        log(f"GET {key:08x} off {off} -> {len(chunk)}/{size}")
        return reply(DATA, size, chunk)
    if typ == PUT:
        data = pkt[HDR.size:HDR.size + n]
        if len(data) != n or total > MAX_BLOB or off + n > total:
            return None
        # An upload is staged under its own transfer id, so two clients (or an old and a new
        # upload of one client) never mix their chunks, and a repeated chunk is answered only
        # for the transfer that sent it.
        part = f"{path}.{tid.hex()}.part"
        have = os.path.getsize(part) if os.path.exists(part) else None
        if have is None:
            if tid in done.get(key, ()):
                # a chunk of an upload that is complete (its ACK was lost): never store it again,
                # and acknowledge it only while that upload is the stored blob
                if done[key][-1] != tid or not os.path.exists(path) or os.path.getsize(path) != total:
                    return None
                with open(path, "rb") as f:
                    f.seek(off)
                    return reply(ACK, total) if f.read(n) == data else None
            if off != 0:
                return None
            drop_stale(directory, key)
            open(part, "wb").close()
            have = 0
        elif off + n <= have:
            # a chunk that is already stored (its ACK was lost): same bytes, same ACK
            with open(part, "rb") as f:
                f.seek(off)
                return reply(ACK, total) if f.read(n) == data else None
        if off > have:
            return None  # a gap: stop-and-wait never skips ahead
        with open(part, "r+b") as f:
            f.seek(off)
            f.write(data)
        if off + n == total:
            os.replace(part, path)
            done[key] = (done.get(key, []) + [tid])[-16:]
        log(f"PUT {key:08x} off {off} len {n}/{total}")
        return reply(ACK, total)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--bind", default="127.0.0.1", metavar="ADDR",
                    help="this machine's address to listen on (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--allow", action="append", metavar="ADDR",
                    help="answer only this client address (repeatable; default: anyone who can reach --bind)")
    a = ap.parse_args()
    if a.bind in ("0.0.0.0", "") and not a.allow:
        ap.error("--bind 0.0.0.0 listens on every interface: give --allow ADDR too, or a --bind address")
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind((a.bind, a.port))
    print(f"tokhost: udp/{a.bind}:{a.port}, blobs in {os.path.abspath(a.dir)}", flush=True)
    while True:
        pkt, addr = s.recvfrom(2048)
        if a.allow and addr[0] not in a.allow:
            continue
        if random.random() < a.drop:
            continue
        rep = handle(pkt, a.dir, lambda m: print(m, flush=True))
        if rep is None or random.random() < a.drop:
            continue
        s.sendto(rep, addr)


if __name__ == "__main__":
    main()
