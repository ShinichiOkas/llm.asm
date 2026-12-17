#!/usr/bin/env python3
"""Engine ABI v1 adapter: serves build/asm-llm (CPU Qwen3) to asm-llm-server.

00-engine/runtime/http-server/build/asm-llm-server --engine THIS --template qwen3
starts this program as `openai_adapter.py --model ID` and talks to it over
stdin/stdout with the framed protocol in 00-engine/runtime/http-server/README.md.

Each request runs one asm-llm process:
  * the rendered chat prompt is split at the Qwen3 control tokens; the text in
    between is tokenized by `asm-llm --raw --pretok --tokenize` (no inference),
    so the IDs match the stock Qwen tokenizer with special tokens split out;
  * `asm-llm --tokens IDS` then prefills and decodes, and every chunk it writes
    to stdout is sent back as one TOKEN. EOS is END; when asm-llm stops at
    max_tokens instead, empty TOKENs follow until the server's own count
    reaches the limit, so the response ends with finish_reason "length".
Standard library only. Settings come from the environment:
  ASM_LLM_BIN      engine binary            (default build/asm-llm)
  ASM_LLM_MODEL    .asmbin model            (default models/qwen3-0.6b-q8_0.asmbin)
  ASM_LLM_THREADS  threads, empty = auto
  ASM_LLM_CTX      context length           (default 4096)
"""
import os
import re
import signal
import struct
import subprocess
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = os.environ.get("ASM_LLM_BIN") or str(ROOT / "build/asm-llm")
MODEL = os.environ.get("ASM_LLM_MODEL") or str(ROOT / "models/qwen3-0.6b-q8_0.asmbin")
THREADS = os.environ.get("ASM_LLM_THREADS", "")
CTX = int(os.environ.get("ASM_LLM_CTX") or 4096)

BEGIN, NEXT, CANCEL = 0x1001, 0x1002, 0x1003
READY, TOKEN, END, ACK, ERROR = 0x1101, 0x1102, 0x1103, 0x1104, 0x1105
HEADER = struct.Struct("<IIQ")

# Qwen3 control tokens the server's qwen3 template writes as literal text.
SPECIAL = {b"<|im_start|>": 151644, b"<|im_end|>": 151645,
           b"<think>": 151667, b"</think>": 151668}
SPLIT = re.compile(b"(" + b"|".join(re.escape(k) for k in SPECIAL) + b")")


def log(msg):
    print(f"[openai_adapter] {msg}", file=sys.stderr, flush=True)


def read_exact(n):
    buf = b""
    while len(buf) < n:
        chunk = os.read(0, n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def send(kind, rid, payload=b""):
    data = HEADER.pack(kind, len(payload), rid) + payload
    while data:
        data = data[os.write(1, data):]


_cache = OrderedDict()  # text segment -> token IDs; chat history repeats every turn


def tokenize_text(seg):
    ids = _cache.get(seg)
    if ids is not None:
        _cache.move_to_end(seg)
        return ids
    r = subprocess.run([BIN, "-m", MODEL, "--raw", "--pretok", "-c", "8192",
                        "--tokenize", "-p", seg],
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True)
    line = next(l for l in r.stderr.splitlines() if l.startswith(b"PROMPT_TOKENS:"))
    csv = line.split(b":", 1)[1].strip()
    ids = [int(x) for x in csv.split(b",")] if csv else []
    _cache[seg] = ids
    if len(_cache) > 512:
        _cache.popitem(last=False)
    return ids


def tokenize(prompt):
    ids = []
    for part in SPLIT.split(prompt):
        if part in SPECIAL:
            ids.append(SPECIAL[part])
        elif part:
            ids.extend(tokenize_text(part))
    return ids


class Request:
    def __init__(self, ids, max_tokens, temperature):
        self.max_tokens = max_tokens
        cmd = [BIN, "-m", MODEL, "--tokens", ",".join(map(str, ids)),
               "-n", str(max_tokens), "-c", str(CTX), "--print-tokens"]
        if THREADS:
            cmd += ["-t", THREADS]
        if temperature >= 0.01:
            cmd += ["--temp", f"{temperature:.4f}"]
        self.log = tempfile.TemporaryFile()  # GEN_TOKENS: tells EOS from the length limit
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=self.log)
        self.held = b""  # a trailing newline: asm-llm ends its output with one
        self.at_limit = False

    def next_piece(self):
        """Bytes for one TOKEN reply, or None at the end of generation."""
        if self.at_limit:
            return b""
        while True:
            chunk = os.read(self.proc.stdout.fileno(), 4096)
            if not chunk:
                self.close()
                self.at_limit = self.generated() >= self.max_tokens
                return b"" if self.at_limit else None
            data = self.held + chunk
            self.held = b""
            if data.endswith(b"\n"):
                data, self.held = data[:-1], b"\n"
            if data:
                return data

    def generated(self):
        """Tokens asm-llm generated (GEN_TOKENS lists them, EOS excluded)."""
        self.log.seek(0)
        for line in self.log.read().splitlines():
            if line.startswith(b"GEN_TOKENS:"):
                csv = line.split(b":", 1)[1].strip()
                return len(csv.split(b",")) if csv else 0
        return 0

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        self.proc.stdout.close()


def main():
    if not (os.access(BIN, os.X_OK) and os.path.isfile(MODEL)):
        log(f"missing {BIN} or {MODEL}: run scripts/install_linux.sh")
        return 1
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the server owns shutdown
    req = None
    while (head := read_exact(HEADER.size)) is not None:
        kind, size, rid = HEADER.unpack(head)
        payload = read_exact(size) if size else b""
        if payload is None:
            break
        try:
            if kind == BEGIN:
                if req:
                    req.close()
                    req = None
                max_tokens, temperature = struct.unpack_from("<If", payload)
                prompt = payload[8:]
                if b"\0" in prompt:
                    raise ValueError("prompt contains a NUL byte")
                ids = tokenize(prompt)
                if not ids or len(ids) + 1 > CTX:
                    raise ValueError(f"prompt is {len(ids)} tokens, context is {CTX}")
                req = Request(ids, min(max_tokens, CTX - len(ids)), temperature)
                send(READY, rid, struct.pack("<II", len(ids), 0))
            elif kind == NEXT:
                piece = req.next_piece() if req else None
                if piece is None:
                    req = None
                    send(END, rid)
                else:
                    send(TOKEN, rid, piece)
            elif kind == CANCEL:
                if req:
                    req.close()
                    req = None
                send(ACK, rid)
            else:
                raise ValueError(f"unknown command 0x{kind:x}")
        except BrokenPipeError:  # the server has gone away: shut down quietly
            break
        except Exception as exc:  # one failed request must not stop the server
            log(f"request failed: {exc}")
            if req:
                req.close()
                req = None
            try:
                send(ERROR, rid)
            except BrokenPipeError:
                break
    if req:
        req.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
