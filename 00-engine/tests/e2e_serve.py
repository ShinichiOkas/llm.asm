#!/usr/bin/env python3
"""End-to-end live GPU HTTP/SSE verification for 00-engine (`llm-asm serve`)."""
import json
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request


def http_json(url, payload=None, timeout=120):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def http_sse(url, payload, timeout=120):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks = []
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200, f"SSE status {resp.status}"
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices and choices[0].get("delta", {}).get("content"):
                chunks.append(choices[0]["delta"]["content"])
    return "".join(chunks), usage


def test_model(cli_path, model_path, gpu_idx=0, expect_cache=True, temp=0.0, template=None):
    cmd = [
        cli_path,
        "serve",
        model_path,
        "--",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--engine-arg",
        "--gpu",
        "--engine-arg",
        str(gpu_idx),
    ]
    if template:
        cmd.extend(["--template", template])
    print(f"\n=== E2E LIVE GPU SERVE: {model_path} (GPU {gpu_idx}, temp={temp}) ===")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    port = None
    port_evt = threading.Event()
    def _drain():
        nonlocal port
        for line in proc.stderr:
            sys.stderr.write("  [srv] " + line)
            sys.stderr.flush()
            if port is None:
                m = re.search(r"Listening on port (\d+)", line)
                if m:
                    port = int(m.group(1))
                    port_evt.set()
    t_drain = threading.Thread(target=_drain, daemon=True)
    t_drain.start()
    try:
        if not port_evt.wait(timeout=120):
            raise RuntimeError(f"Timed out waiting for Listening on port (rc={proc.poll()})")

        base = f"http://127.0.0.1:{port}"
        st, health = http_json(f"{base}/health")
        assert st == 200, f"/health failed: {st} {health}"
        st, models = http_json(f"{base}/v1/models")
        assert st == 200 and models["data"][0]["id"] == model_path
        print(f"  [OK] /health + /v1/models verified on 127.0.0.1:{port}")

        # 1. Non-streaming chat completion
        t_req = time.time()
        st, r1 = http_json(
            f"{base}/v1/chat/completions",
            {
                "model": model_path,
                "messages": [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}],
                "max_tokens": 32,
                "temperature": temp,
            },
        )
        dt1 = time.time() - t_req
        assert st == 200
        ans1 = r1["choices"][0]["message"]["content"]
        u1 = r1["usage"]
        print(f"  [OK] Turn 1 (JSON, {dt1:.2f}s): {ans1!r} | usage={u1}")
        assert "Paris" in ans1 or "paris" in ans1.lower(), f"Unexpected answer: {ans1!r}"

        # 2. Streaming SSE multi-turn (tests SSE + prefix KV-cache reuse on dense/multi-arch)
        t_req = time.time()
        ans2, u2 = http_sse(
            f"{base}/v1/chat/completions",
            {
                "model": model_path,
                "messages": [
                    {"role": "user", "content": "What is the capital of France? Answer in one short sentence."},
                    {"role": "assistant", "content": ans1},
                    {"role": "user", "content": "And what is the capital of Japan? One short sentence."},
                ],
                "max_tokens": 32,
                "temperature": temp,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        dt2 = time.time() - t_req
        print(f"  [OK] Turn 2 (SSE,  {dt2:.2f}s): {ans2!r} | usage={u2}")
        assert "Tokyo" in ans2 or "tokyo" in ans2.lower(), f"Unexpected answer: {ans2!r}"
        if expect_cache and u2:
            cached = u2.get("prompt_tokens_details", {}).get("cached_tokens", 0)
            print(f"  [OK] Multi-turn KV prefix cache hit: {cached} cached tokens!")
            assert cached > 0, f"Expected cached_tokens > 0, got {u2}"

        with urllib.request.urlopen(f"{base}/metrics", timeout=10) as resp:
            metrics = resp.read().decode("utf-8")
            assert "http_requests_total" in metrics or "tokens" in metrics
            print("  [OK] /metrics Prometheus endpoint verified")
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    print(f"=== PASS: {model_path} ===")


if __name__ == "__main__":
    cli = sys.argv[1]
    gpu = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    models = sys.argv[3:]
    for spec in models:
        parts = spec.split("|")
        path = parts[0]
        cache = (parts[1] != "nocache") if len(parts) > 1 else True
        temp = float(parts[2]) if len(parts) > 2 else 0.0
        tmpl = parts[3] if len(parts) > 3 else None
        test_model(cli, path, gpu_idx=gpu, expect_cache=cache, temp=temp, template=tmpl)
