#!/usr/bin/env python3
"""Loopback integration tests. Runs only CPU processes and reaps each server."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import select
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BINARY = Path(sys.argv[1]).resolve()
HERE = Path(__file__).resolve().parent
TEXT = "/v1/completions"
CHAT = "/v1/chat/completions"


def until(predicate):
    deadline = time.monotonic() + 5
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError(predicate)
        time.sleep(.005)


@contextmanager
def server(*args, env=None):
    proc = subprocess.Popen([str(BINARY), "--host", "127.0.0.1", "--port", "0", *args],
                            stderr=subprocess.PIPE, env=env)
    port = None
    children = []
    try:
        assert select.select([proc.stderr], [], [], 5)[0], "no listen announcement"
        line = proc.stderr.readline()
        match = re.fullmatch(rb"Listening on port (\d+)\n", line)
        assert match, line
        port = int(match[1])
        children = Path(f"/proc/{proc.pid}/task/{proc.pid}/children").read_text().split()
        assert len(children) == 1
        for pid in [proc.pid, *children]:
            for fd in Path(f"/proc/{pid}/fd").iterdir():
                try:
                    target = os.readlink(fd)
                except FileNotFoundError:  # interpreter bootstrap closed this fd
                    continue
                assert "/dev/nvidia" not in target, target
        yield Service(proc.pid, port)
    finally:
        proc.terminate()
        try:
            proc.wait(3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
        diagnostic = proc.stderr.read()
        proc.stderr.close()
        assert proc.returncode == 0, (proc.returncode, diagnostic)
        assert all(not Path(f"/proc/{pid}").exists() for pid in children)
        if port is not None:
            with socket.socket() as check:
                assert check.connect_ex(("127.0.0.1", port)) != 0


class Service:
    def __init__(self, pid, port):
        self.pid = pid
        self.port = port
        self.base = f"http://127.0.0.1:{port}"

    def open(self, path, data=None):
        if isinstance(data, dict):
            data = json.dumps(data).encode()
        request = Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        return urlopen(request, timeout=5)

    def json(self, path, data=None):
        with self.open(path, data) as response:
            return json.load(response)

    def frames(self, path, data):
        with self.open(path, {**data, "stream": True, "stream_options": {"include_usage": True}}) as res:
            assert res.headers.get_content_type() == "text/event-stream"
            chunks = []
            while True:
                line = res.readline()
                assert line.startswith(b"data: "), line
                assert res.readline() == b"\n"
                if line == b"data: [DONE]\n":
                    break
                chunks.append(json.loads(line[6:]))
            assert res.read() == b""
        assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]
        assert len({c["id"] for c in chunks}) == 1
        assert all(c["usage"] is None for c in chunks[:-1])
        choices = [c["choices"][0] for c in chunks[:-1]]
        if path == CHAT:
            assert all(c["object"] == "chat.completion.chunk" for c in chunks)
            assert choices[0]["delta"]["role"] == "assistant"
            result = "".join(c["delta"].get("content", "") for c in choices)
        else:
            result = "".join(c["text"] for c in choices)
        return result, choices[-1]["finish_reason"], chunks[-1]["usage"]

    def raw(self, request, fragment=False):
        with socket.create_connection(("127.0.0.1", self.port), timeout=3) as sock:
            if fragment:
                for i in range(0, len(request), 7):
                    sock.sendall(request[i:i+7])
            else:
                sock.sendall(request)
            sock.shutdown(socket.SHUT_WR)
            with sock.makefile("rb") as file:
                return file.read()

    def metrics(self):
        with self.open("/metrics") as response:
            return {key: int(value) for key, value in
                    (line.split() for line in response.read().decode().splitlines())}


def text(result):
    return result["choices"][0]["text"]


def check_elf():
    program = subprocess.check_output(["readelf", "-lW", BINARY], text=True)
    assert "INTERP" not in program and "DYNAMIC" not in program
    stack = next(line for line in program.splitlines() if "GNU_STACK" in line)
    assert stack.split()[-2] == "RW", stack
    assert not subprocess.check_output(["nm", "-u", BINARY])
    for args in [[], ["--mock", "--port", "65536"], ["--mock", "--host", "1.2.3"],
                 ["--mock", "--engine", "/example"]]:
        assert subprocess.run([BINARY, *args], stderr=subprocess.DEVNULL).returncode == 1


def check_chat(s, template):
    messages = [{"role": "system", "content": "\u3000  rules\u00a0"},
                {"role": "assistant", "content": "prior"},
                {"role": "user", "content": '  a"\\\t\n\x00雪🚀  '}]
    if template == "llama3":
        expected = "<|begin_of_text|>" + "".join(
            f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content'].strip()}<|eot_id|>"
            for m in messages) + "<|start_header_id|>assistant<|end_header_id|>\n\n"
    else:
        expected = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
                           for m in messages) + "<|im_start|>assistant\n"
        if template == "qwen3":
            expected += "<think>\n\n</think>\n\n"
    body = {"model": "mock", "messages": messages, "max_tokens": 1024}
    before = s.metrics()
    ordinary = s.json(CHAT, body)
    choice = ordinary["choices"][0]
    assert choice["message"] == {"role": "assistant", "content": expected}
    assert choice["finish_reason"] == "stop"
    value, finish, usage = s.frames(CHAT, body)
    assert value == expected and finish == "stop"
    size = len(expected.encode())
    assert usage == {"prompt_tokens": size, "completion_tokens": size, "total_tokens": 2*size,
                     "prompt_tokens_details": {"cached_tokens": size}}
    assert s.metrics()["prefix_cache_hit_tokens_total"] >= before["prefix_cache_hit_tokens_total"] + size
    if template == "qwen3":
        messages[1]["content"] = "<think>prior reasoning</think>\n\nprior"
        messages.append({"role": "assistant", "content": "trailing", "reasoning_content": "reason"})
        rendered = s.json(CHAT, body)["choices"][0]["message"]["content"]
        assert "prior reasoning" not in rendered
        assert "<|im_start|>assistant\nprior<|im_end|>" in rendered
        assert "<|im_start|>assistant\n<think>\nreason\n</think>\n\ntrailing<|im_end|>" in rendered


def check_protocol(s):
    assert json.loads(subprocess.check_output(
        ["curl", "--fail", "--silent", "--max-time", "3", s.base + "/health"])) == {"status": "ok"}
    curl_chat = subprocess.check_output(["curl", "--fail", "--silent", "--no-buffer", "--max-time", "3",
                                         "-H", "Content-Type: application/json", "-d",
                                         '{"messages":[{"role":"user","content":"hi"}],"stream":true,"max_tokens":2}',
                                         s.base + CHAT])
    assert b'"object":"chat.completion.chunk"' in curl_chat and curl_chat.endswith(b"data: [DONE]\n\n")
    assert s.json("/v1/models")["data"][0]["id"] == "mock"
    escaped = "\b\f\t\r\n/\x00\"\\\u0800🐈"
    assert text(s.json(TEXT, {"prompt": escaped})) == escaped
    assert text(s.json(TEXT, json.dumps({"prompt": escaped}, ensure_ascii=False).encode())) == escaped
    for prompt, stop, limit, expected, finish in [
        ("abcSTOPdef", ["xyz", "STOP"], 100, "abc", "stop"),
        ("abcST", "STOP", 100, "abcST", "stop"),
        ("abcSTOP", "STOP", 5, "abcST", "length"),
        ("abcXY", ["XYZ", "Y"], 100, "abcX", "stop"),
        ("🚀🚀", "🚀", 16, "", "stop"),
        ("🚀", None, 1, "\ufffd", "length"),
    ]:
        body = {"prompt": prompt, "stop": stop, "max_tokens": limit}
        result = s.json(TEXT, body)
        assert (text(result), result["choices"][0]["finish_reason"]) == (expected, finish)
        assert s.frames(TEXT, body)[:2] == (expected, finish)

    host = b" HTTP/1.1\r\nHost: localhost\r\n"
    post = b"POST /v1/completions" + host
    body = b'{"prompt":"chunked"}'
    chunks = b"".join(b"1;tag=a\r\n" + bytes([b]) + b"\r\n" for b in body)
    response = s.raw(post + b"Transfer-Encoding: Chunked\r\n\r\n" +
                     chunks + b"0\r\nX-End: yes\r\n\r\n", fragment=True)
    assert text(json.loads(response.split(b"\r\n\r\n", 1)[1])) == "chunked"
    # A full TCP write-half close still permits the response to drain.
    response = s.raw(post + b"cOnTeNt-LeNgTh: 20\r\n\r\n" + body, True)
    assert response.startswith(b"HTTP/1.1 200")
    with socket.create_connection(("127.0.0.1", s.port), timeout=3) as sock:
        sock.sendall(post + b"Content-Length: 20\r\nExpect: 100-continue\r\n\r\n")
        with sock.makefile("rb") as file:
            assert file.readline() == b"HTTP/1.1 100 Continue\r\n" and file.readline() == b"\r\n"
            sock.sendall(body)
            sock.shutdown(socket.SHUT_WR)
            assert file.read().startswith(b"HTTP/1.1 200")

    # Reuse the very same connection for normal, streamed, and GET responses.
    conn = HTTPConnection("127.0.0.1", s.port, timeout=3)
    try:
        conn.connect()
        original_socket = conn.sock
        for path, payload in [(TEXT, {"prompt": "a"}), (TEXT, {"prompt": "ab", "stream": True}),
                              ("/health", None)]:
            conn.request("POST" if payload else "GET", path, json.dumps(payload) if payload else None)
            res = conn.getresponse()
            assert res.status == 200 and res.getheader("Connection") == "keep-alive"
            if payload and payload.get("stream"):
                assert res.chunked and res.read().endswith(b"data: [DONE]\n\n")
            else:
                assert res.getheader("Content-Length") and json.loads(res.read())
            assert conn.sock is original_socket
    finally:
        conn.close()
    pipelined = s.raw(post + b"Transfer-Encoding: chunked\r\n\r\n" +
                      chunks + b"0\r\n\r\nGET /health" + host + b"\r\n")
    assert pipelined.count(b"HTTP/1.1 200 OK") == 2 and pipelined.endswith(b'{"status":"ok"}')

    for data, status in [
        (b"GET /health HTTP/1.1\r\n\r\n", 400),
        (b"GET /metrics" + host + b"Host: other\r\n\r\n", 400),
        (b"GET /missing" + host + b"\r\n", 404),
        (b"GET /v1/completions" + host + b"\r\n", 405),
        (post + b"\r\n", 411),
        (post + b"Content-Length: 999999\r\n\r\n", 413),
        (post + b"Content-Length: 1\r\nContent-Length: 1\r\n\r\nx", 400),
        (post + b"Transfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n{}", 400),
        (post + b"Transfer-Encoding: chunked\r\n\r\nZ\r\n", 400),
        (post + b"Expect: invalid\r\nContent-Length: 1\r\n\r\n", 417),
        (post + b"Content-Length: 20\r\n\r\n{}", 400),
    ]:
        assert s.raw(data).startswith(f"HTTP/1.1 {status}".encode()), data

    for data in [b'{}', b'{"prompt":1}', b'{"prompt":"\x01"}', b'{"prompt":"\xff"}',
                 b'{"prompt":"\\ud800"}', b'{"prompt":"\\udc00"}', b'{"prompt":"x",}',
                 b'{"prompt":"x", "a": [01]}', b'{"prompt":"x", "a": true}x',
                 b'{"prompt":"x","temperature":3}', b'{"prompt":"x","temperature":-0.1}',
                 b'{"prompt":"x","temperature":1e}', b'{"prompt":"x","max_tokens":2049}',
                 b'{"prompt":"x","stop":[""]}', b'{"prompt":"x","stream":"true"}',
                 b'{"prompt":"x","a":' + b"[" * 30 + b"0" + b"]" * 30 + b"}"]:
        try:
            s.json(TEXT, data)
        except HTTPError as error:
            assert error.code == 400 and json.load(error)["error"]
        else:
            raise AssertionError(data)
    try:
        s.json(TEXT, {"prompt": "x", "model": "absent"})
    except HTTPError as error:
        assert error.code == 404 and json.load(error)["error"]["code"] == "model_not_found"
    else:
        raise AssertionError("unknown model accepted")
    assert text(s.json(TEXT, {"prompt": "healthy"})) == "healthy"


def check_overload(s):
    fd_dir = Path(f"/proc/{s.pid}/fd")
    baseline = len(list(fd_dir.iterdir()))
    body = json.dumps({"prompt": "x" * 60000}).encode()
    headers = (b"POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Length: " +
               str(len(body)).encode() + b"\r\n\r\n")

    def rejected(response):
        head, payload = response.split(b"\r\n\r\n", 1)
        lines = head.split(b"\r\n")
        assert lines[0] == b"HTTP/1.1 503 Service Unavailable", head
        assert b"Retry-After: 1" in lines and b"Connection: close" in lines
        assert f"Content-Length: {len(payload)}".encode() in lines
        assert json.loads(payload)["error"]["code"] == 503

    with ExitStack() as stack:
        for _ in range(48):
            conn = HTTPConnection("127.0.0.1", s.port, timeout=3)
            stack.callback(conn.close)
            conn.request("GET", "/health")
            res = conn.getresponse()
            assert res.status == 200 and json.load(res) == {"status": "ok"}
            assert conn.sock is not None

        with ThreadPoolExecutor(max_workers=8) as pool:
            for response in pool.map(s.raw, [headers + body] * 24):
                rejected(response)

        for _ in range(8):
            slow = stack.enter_context(socket.create_connection(("127.0.0.1", s.port), timeout=3))
            slow.sendall(headers)
            with slow.makefile("rb") as file:
                rejected(file.read())

        with socket.create_connection(("127.0.0.1", s.port), timeout=5) as pending:
            pending.sendall(headers + body)
            conn.request("GET", "/health")
            assert json.load(conn.getresponse()) == {"status": "ok"}
            with pending.makefile("rb") as file:
                rejected(file.read())

        conn.close()
        until(lambda: len(list(fd_dir.iterdir())) == baseline + 47)
        assert text(s.json(TEXT, {"prompt": "recovered"})) == "recovered"
    until(lambda: len(list(fd_dir.iterdir())) == baseline)
    print("48 occupied slots: 25 large POSTs and 8 stalled uploads got 503 + Retry-After; "
          "completion recovered with one slot free")


def stress(s):
    fd_dir = Path(f"/proc/{s.pid}/fd")
    baseline = len(list(fd_dir.iterdir()))

    def completion(i):
        value = f"request {i} 🧪"
        if i % 2:
            assert s.frames(TEXT, {"prompt": value})[0] == value
        else:
            assert text(s.json(TEXT, {"prompt": value})) == value

    for i in range(25):
        completion(i)
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(completion, range(96)))
    until(lambda: len(list(fd_dir.iterdir())) == baseline)
    headers = []
    ttft = []
    rates = []
    for _ in range(5):
        start = time.perf_counter()
        with s.open(TEXT, {"prompt": "a" * 256, "max_tokens": 256, "stream": True}) as res:
            headers.append((time.perf_counter()-start)*1000)
            first = res.readline()
            assert json.loads(first[6:])["choices"][0]["text"] == "a"
            arrival = time.perf_counter()
            rest = res.read()
            end = time.perf_counter()
            assert rest.count(b'"text":"a"') == 255 and rest.endswith(b"data: [DONE]\n\n")
            ttft.append((arrival-start)*1000)
            rates.append(255/(end-arrival))
    until(lambda: len(list(fd_dir.iterdir())) == baseline)
    print(f"25 sequential + 96 mixed concurrent completions (16 clients); "
          f"fds {baseline}->{len(list(fd_dir.iterdir()))}; "
          f"CPU mock median headers {statistics.median(headers):.3f} ms, "
          f"first content {statistics.median(ttft):.3f} ms, "
          f"{statistics.median(rates):.0f} byte tokens/s")


def external_cases(control):
    env = {**os.environ, "ASM_TEST_CONTROL": str(control)}
    with server("--engine", str(HERE / "test_adapter.py"), "--model", "external", env=env) as s:
        for number, expected in [("6.25e-1", "0.625"), ("-0.0", "0.0"), ("1e-500", "0.0"), ("2", "2.0")]:
            assert text(s.json(TEXT, ('{"prompt":"temperature","temperature":' + number + '}').encode())) == expected
        assert text(s.json(TEXT, {"prompt": "A" * 60000 + "END"})) == "END"
        assert s.frames(TEXT, {"prompt": "bad-utf8"})[0] == "\ufffd😀\ufffd"
        try:
            s.json(TEXT, {"prompt": "before-error"})
        except HTTPError as error:
            assert error.code == 502 and json.load(error)["error"]["type"] == "server_error"
        else:
            raise AssertionError("missing pre-stream engine error")
        with s.open(TEXT, {"prompt": "during-error", "stream": True}) as res:
            data = res.read()
            assert b'data: {"error":' in data and data.endswith(b"data: [DONE]\n\n")
        # The backend cannot produce its second token until this client has
        # actually received its first, and a separate /health client completes.
        with s.open(TEXT, {"prompt": "partial", "stream": True}) as res:
            assert json.loads(res.readline()[6:])["choices"][0]["text"] == "one"
            until((control / "waiting").exists)
            assert s.json("/health") == {"status": "ok"}
            (control / "release").touch()
            assert b'"text":"middle"' in res.read()
        # A large non-streaming response exercises short writes while another
        # client uses a different slot. Abort an SSE stream while NEXT is pending.
        assert len(text(s.json(TEXT, {"prompt": "large", "max_tokens": 800}))) == 4096*800
        with socket.socket() as slow:
            slow.settimeout(3)
            slow.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            slow.connect(("127.0.0.1", s.port))
            body = b'{"prompt":"large","max_tokens":1024}'
            slow.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Length: " +
                         str(len(body)).encode() + b"\r\n\r\n" + body)
            assert slow.recv(12) == b"HTTP/1.1 200"
            assert s.json("/health") == {"status": "ok"}
        for name in ("waiting", "release", "cancelled"):
            (control / name).unlink(missing_ok=True)
        before = s.metrics()["client_aborts_total"]
        data = json.dumps({"prompt": "partial", "stream": True}).encode()
        sock = socket.create_connection(("127.0.0.1", s.port), timeout=3)
        with sock:
            sock.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: local\r\nContent-Length: " +
                         str(len(data)).encode() + b"\r\n\r\n" + data)
            until((control / "waiting").exists)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        until(lambda: s.metrics()["client_aborts_total"] == before+1)
        (control / "release").touch()
        until((control / "cancelled").exists)
        assert text(s.json(TEXT, {"prompt": "ok"})) == "ok"


if __name__ == "__main__":
    check_elf()
    with server("--mock") as app:
        check_protocol(app)
        check_chat(app, "chatml")
        stress(app)
    with server("--mock") as app:
        check_overload(app)
    for name in ("qwen3", "llama3"):
        with server("--mock", "--template", name) as app:
            check_chat(app, name)
    with tempfile.TemporaryDirectory(dir=HERE / "build") as temp:
        external_cases(Path(temp))
    print("PASS: HTTP, templates, JSON, SSE, IPC, concurrency, abort recovery; all servers and children reaped.")
