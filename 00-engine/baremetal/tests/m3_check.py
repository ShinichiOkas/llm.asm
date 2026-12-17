"""Ask the M3 image's /v1/chat/completions one question and check the answer.

usage: m3_check.py URL (--token T | --log LOG) [--host H] [--max-tokens N] [--expect TEXT]

URL is the server root (http://<ip>:8080). With --log, the token and the Host
the server accepts (<ip>:8080, its DNS-rebinding guard) are read from the
image's console transcript ("NET: Bearer <token>", "NET: http://<ip>:8080/"). Sends "What is the
capital of France?" twice, non-streaming and streaming, and prints both. PASS
needs HTTP 200, an assistant message, completion_tokens <= max_tokens, the
streamed text equal to the non-streamed text (greedy is deterministic), and
TEXT in it when --expect is given (hardware: Paris; the QEMU sim has no
shader results, so it checks the plumbing only).
"""
import argparse
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("--token")
ap.add_argument("--log")
ap.add_argument("--host")
ap.add_argument("--max-tokens", type=int, default=16)
ap.add_argument("--expect")
a = ap.parse_args()
token, host = a.token, a.host
if a.log:
    text = re.sub(rb"\x1b\[[0-9;?]*[A-Za-z]", b"", open(a.log, "rb").read()).decode("latin-1")
    found = re.findall(r"NET: Bearer ([A-Za-z0-9]+)", text)
    token = token or (found[-1] if found else None)
    ip = re.findall(r"NET: http://([0-9.]+):8080/", text)
    host = host or (ip[-1] + ":8080" if ip else None)
host = host or urllib.parse.urlparse(a.url).netloc
if not token:
    sys.exit("no token")


def post(stream):
    body = {"model": "llm.asm", "max_tokens": a.max_tokens, "stream": stream,
            "messages": [{"role": "user", "content": "What is the capital of France?"}]}
    req = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Host": host, "Content-Type": "application/json",
                                          "Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        sys.exit(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')}\nM3 CHECK FAIL")


fails = []
status, raw = post(False)
print(f"non-stream HTTP {status}: {raw}")
msg = json.loads(raw)
content = msg["choices"][0]["message"]["content"]
comp = msg["usage"]["completion_tokens"]
if status != 200 or msg["choices"][0]["message"]["role"] != "assistant":
    fails.append("non-stream response")
if not 0 < comp <= a.max_tokens:
    fails.append(f"completion_tokens {comp}")
status, raw = post(True)
pieces = []
for line in raw.splitlines():
    if line.startswith("data: ") and line != "data: [DONE]":
        delta = json.loads(line[6:])["choices"][0].get("delta", {})
        pieces.append(delta.get("content") or "")
streamed = "".join(pieces)
print(f"stream HTTP {status}: {len(pieces)} chunks, text {streamed!r}, done={'data: [DONE]' in raw}")
if status != 200 or "data: [DONE]" not in raw:
    fails.append("stream response")
if streamed != content:
    fails.append("stream text differs from non-stream text")
if a.expect and a.expect not in content:
    fails.append(f"{a.expect!r} not in {content!r}")
print("M3 CHECK " + ("PASS" if not fails else "FAIL: " + "; ".join(fails)))
sys.exit(1 if fails else 0)
