#!/usr/bin/env python3
"""Independent ABI v1 peer used only by test_server.py (no model or GPU)."""
import os
from pathlib import Path
import struct
import sys
import time

header = struct.Struct("<IIQ")
source = sys.stdin.buffer
control = Path(os.environ["ASM_TEST_CONTROL"])
assert sys.argv[1:] == ["--model", "external"]
pieces = iter(())
request_id = None


def reply(kind, data=b""):
    # Deliver the header and payload through several distinct pipe writes.
    packet = header.pack(kind, len(data), request_id) + data
    os.write(1, packet[:5])
    os.write(1, packet[5:13])
    os.write(1, packet[13:])


while raw_header := source.read(header.size):
    kind, size, incoming = header.unpack(raw_header)
    payload = source.read(size)
    if kind == 0x1001:
        assert request_id is None
        request_id = incoming
        maximum, temperature = struct.unpack_from("<If", payload)
        prompt = payload[8:]
        assert 0 < maximum <= 2048 and 0 <= temperature <= 2
        if prompt == b"before-error":
            reply(0x1105)
            request_id = None
            continue
        if prompt == b"temperature":
            pieces = iter([str(temperature).encode()])
        elif prompt == b"large":
            pieces = iter([b"X" * 4096] * maximum)
        elif prompt == b"partial":
            pieces = iter([b"one", None, b"two"])
        elif prompt == b"bad-utf8":
            pieces = iter([b"\xff\xf0", b"\x9f", b"\x98\x80\xc2"])
        elif prompt == b"during-error":
            pieces = iter([b"first", False])
        else:
            pieces = iter([prompt[-3:]])
        reply(0x1101, struct.pack("<II", len(prompt), 0))
    elif kind == 0x1003:
        assert incoming == request_id and not payload
        reply(0x1104)
        request_id = None
        (control / "cancelled").touch()
    else:
        assert kind == 0x1002 and incoming == request_id and not payload
        piece = next(pieces, b"")
        if piece is None:
            (control / "waiting").touch()
            deadline = time.monotonic() + 5
            while not (control / "release").exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("test did not release backend")
                time.sleep(0.005)
            piece = b"middle"
        if piece is False:
            reply(0x1105)
            request_id = None
        elif piece:
            reply(0x1102, piece)
        else:
            reply(0x1103)
            request_id = None
