"""Check a running bmnet LAN API from the host: /health, /v1/models (with and
without the bearer token) and /v1/chat/completions against the mock engine,
as JSON and as SSE.

usage: bmnet_check.py BASE_URL (--token HEX | --log SERIAL_LOG) [--host HOST]

BASE_URL  e.g. http://192.0.2.10:8080, or http://127.0.0.1:18080 for QEMU
--token   the 32-hex boot token shown on the console after "NET: Bearer"
--log     a serial transcript to take the token and the guest address from
--host    Host header (default: the address and port of BASE_URL, or from
          --log the "NET: http://IP:8080/" line); the server checks it
Prints one line per check; exit status 1 if any check fails.
"""
import argparse
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("--token")
ap.add_argument("--log")
ap.add_argument("--host")
a = ap.parse_args()
token, host = a.token, a.host
if a.log:
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", open(a.log, "rb").read().decode("latin-1"))
    token = token or re.search(r"NET: Bearer ([0-9a-f]{32})", text).group(1)
    host = host or re.search(r"NET: http://([0-9.]+):8080/", text).group(1) + ":8080"
host = host or urllib.parse.urlparse(a.base).netloc
failed = 0


def call(method, path, body=None, auth=True):
    headers = {"Host": host}
    if auth:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(a.base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def check(name, ok, detail):
    global failed
    failed += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")


prompt = "What is the capital of France?"
st, body = call("GET", "/health", auth=False)
check("GET /health", st == 200 and json.loads(body) == {"status": "ok"}, f"{st} {body}")
st, body = call("GET", "/v1/models", auth=False)
check("GET /v1/models without token", st == 401, f"{st}")
st, body = call("GET", "/v1/models")
ids = [m["id"] for m in json.loads(body)["data"]] if st == 200 else []
check("GET /v1/models", st == 200 and len(ids) == 1, f"{st} {ids}")
st, body = call("POST", "/v1/chat/completions",
                {"messages": [{"role": "user", "content": prompt}], "max_tokens": 64})
r = json.loads(body) if st == 200 else {}
content = r.get("choices", [{}])[0].get("message", {}).get("content")
finish = r.get("choices", [{}])[0].get("finish_reason")
check("POST /v1/chat/completions", st == 200 and content == f"[mock] {prompt}" and finish == "stop",
      f"{st} content={content!r} finish={finish} usage={r.get('usage')}")
st, body = call("POST", "/v1/chat/completions",
                {"messages": [{"role": "user", "content": prompt}], "max_tokens": 3})
r = json.loads(body) if st == 200 else {}
content = r.get("choices", [{}])[0].get("message", {}).get("content")
finish = r.get("choices", [{}])[0].get("finish_reason")
check("POST max_tokens=3", st == 200 and content == "[mock] What is " and finish == "length",
      f"{st} content={content!r} finish={finish}")
st, body = call("POST", "/v1/chat/completions",
                {"messages": [{"role": "system", "content": "Be brief."},
                              {"role": "user", "content": prompt}], "stream": True})
deltas, done = [], False
for line in body.splitlines():
    if line == "data: [DONE]":
        done = True
    elif line.startswith("data: "):
        deltas.append(json.loads(line[6:])["choices"][0]["delta"].get("content", ""))
check("POST stream=true", st == 200 and done and "".join(deltas) == f"[mock] {prompt}",
      f"{st} chunks={len(deltas)} text={''.join(deltas)!r} done={done}")
sys.exit(1 if failed else 0)
