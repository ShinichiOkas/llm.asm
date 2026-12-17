#!/usr/bin/env python3
"""Turn a 02 token log into text, using the tokenizer inside the model's .asmbin.

    tools/tlog2txt.py MODEL.asmbin LOG [-o OUT.txt] [--raw]

LOG is a file stored by tools/tokhost.py (/tlog send), or a text file holding the
comma separated ids printed by /tlog dump ("-" reads that from stdin). Use the
model the log was recorded with: the log holds ids only.

The log does not store the token that closes a reply, so a newline is added
before a <|im_start|> that would otherwise run on; --raw writes the exact bytes.
On a terminal, control bytes are shown as \\xNN (a reply could contain escape sequences);
with -o or a pipe the text is written as it is.
"""
import argparse
import os
import re
import struct
import sys

IM_START = b"<|im_start|>"
MAX_VOCAB = 1 << 22  # far above any model here (about 150,000)


def load_tokenizer(path):
    """Return the list of byte strings, one per token id."""
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        head = f.read(72)
        if len(head) < 72 or head[:4] != b"ASML":
            sys.exit(f"{path}: not an .asmbin model")
        vocab = struct.unpack_from("<I", head, 32)[0]
        blob = struct.unpack_from("<Q", head, 64)[0]
        # the header is read from a file, so check every size against the file before reading
        if blob + 32 > size:
            sys.exit(f"{path}: tokenizer section is outside the file")
        f.seek(blob)
        _, off_offsets, off_bytes, _ = struct.unpack("<QQQQ", f.read(32))
        if not 0 < vocab <= MAX_VOCAB or blob + off_offsets + 4 * (vocab + 1) > size:
            sys.exit(f"{path}: bad vocabulary table")
        f.seek(blob + off_offsets)
        offs = struct.unpack(f"<{vocab + 1}I", f.read(4 * (vocab + 1)))
        if blob + off_bytes + offs[-1] > size or any(a > b for a, b in zip(offs, offs[1:])):
            sys.exit(f"{path}: bad token offsets")
        f.seek(blob + off_bytes)
        data = f.read(offs[-1])
    return [data[offs[i]:offs[i + 1]] for i in range(vocab)]


def load_ids(path):
    """Return the token ids of a tokhost blob or of a /tlog dump line."""
    raw = sys.stdin.buffer.read() if path == "-" else open(path, "rb").read()
    if raw[:4] == b"TLG1":  # magic, u32 session, u32 count, u32 recorded, u32 ids[count]
        if len(raw) < 16:
            sys.exit(f"{path}: truncated header")
        session, count, recorded = struct.unpack_from("<III", raw, 4)
        if len(raw) != 16 + 4 * count:
            sys.exit(f"{path}: says {count} tokens but holds {(len(raw) - 16) / 4:g}")
        note = f"session {session}: {count} tokens"
        if recorded > count:
            note += f" ({recorded} recorded, the oldest {recorded - count} were overwritten)"
        print(note, file=sys.stderr)
        return list(struct.unpack_from(f"<{count}I", raw, 16))
    text = raw.decode("ascii", "replace").strip()
    # /tlog dump prints only a newline when the ring has no kept tokens.
    if not text:
        return []
    if not re.fullmatch(r"\d+(\s*,\s*\d+)*,?", text):
        sys.exit(f"{path}: neither a token log file nor a comma separated id list")
    return [int(x) for x in text.split(",") if x.strip()]


def decode(ids, tokens, raw=False):
    out = bytearray()
    for i in ids:
        if i >= len(tokens):
            sys.exit(f"token id {i} is outside the model's vocabulary ({len(tokens)}): wrong model?")
        piece = tokens[i]
        if not raw and piece == IM_START and out and not out.endswith(b"\n"):
            out += b"\n"
        out += piece
    return bytes(out)


def printable(text):
    """For a terminal: show control bytes (escape sequences, backspace, bell, ...) as \\xNN
    instead of letting the conversation drive the terminal. Newline and tab stay."""
    return re.sub(rb"[\x00-\x08\x0b-\x1f\x7f]", lambda m: b"\\x%02x" % m.group()[0], text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("log")
    ap.add_argument("-o", "--out", help="output file (default: standard output)")
    ap.add_argument("--raw", action="store_true", help="add nothing between tokens")
    a = ap.parse_args()
    text = decode(load_ids(a.log), load_tokenizer(a.model), a.raw)
    if not a.raw and not text.endswith(b"\n"):
        text += b"\n"
    if a.out:
        with open(a.out, "wb") as f:
            f.write(text)
    else:
        if sys.stdout.isatty():
            text = printable(text)
        sys.stdout.buffer.write(text)


if __name__ == "__main__":
    main()
