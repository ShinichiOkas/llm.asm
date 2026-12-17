"""End-to-end QEMU/OVMF CI test for M5 (qwen35-moe VRAM-resident engine on GB20x HAL GPU model).

Serves the synthetic 2-layer hybrid qwen35moe GGUF (tests/mk_synth_qwen35.py) from a local host
HTTP server over QEMU slirp (10.0.2.2) into the M5 simulator UEFI image (e1000 firmware SNP +
edu stand-in GPU), exercises /health, /v1/models (auth), and POST /v1/chat/completions, stops
cleanly via 'q', and asserts:
  - sim errors == 00
  - vram_qmd == QMDs, vram_cbuf == QMDs, vram_prog == QMDs, sys_nonvram == 0
  - HTTP 200 completion response with valid OpenAI JSON structure.
"""
import http.server
import json
from pathlib import Path
import re
import socketserver
import subprocess
import sys
import threading
import urllib.error
import urllib.request

BM_DIR = Path(__file__).resolve().parents[1]


class _ReusableTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def start_gguf_server(gguf_bytes: bytes):
    hits = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", str(len(gguf_bytes)))
            self.end_headers()
            self.wfile.write(gguf_bytes)

        def log_message(self, fmt, *args):
            pass

    srv = _ReusableTCPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port, hits


def clean_log(path: Path) -> str:
    raw = path.read_bytes().decode("latin-1")
    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", raw).replace("\r", "")


def check_http(base_url: str, log_path: Path):
    txt = clean_log(log_path)
    tok = re.search(r"NET: Bearer ([0-9a-f]{32})", txt).group(1)
    host = re.search(r"NET: http://([0-9.]+):8080/", txt).group(1) + ":8080"

    def req(method, path, body=None, auth=True):
        headers = {"Host": host}
        if auth:
            headers["Authorization"] = f"Bearer {tok}"
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        r = urllib.request.Request(base_url + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(r, timeout=60) as resp:
                return resp.status, resp.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", "replace")

    st, body = req("GET", "/health", auth=False)
    assert st == 200 and json.loads(body) == {"status": "ok"}, f"/health failed: {st} {body}"
    st, _ = req("GET", "/v1/models", auth=False)
    assert st == 401, f"/v1/models unauth expected 401, got {st}"
    st, body = req("GET", "/v1/models")
    assert st == 200 and len(json.loads(body)["data"]) == 1, f"/v1/models failed: {st} {body}"
    st, body = req("POST", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4,
    })
    assert st == 200, f"/v1/chat/completions failed: {st} {body}"
    data = json.loads(body)
    assert data["choices"][0]["finish_reason"] in ("stop", "length"), data
    assert data["usage"]["completion_tokens"] >= 1, data
    print(f"PASS M5SIM HTTP: /health 200, /v1/models 401+200, /v1/chat/completions 200 "
          f"(finish={data['choices'][0]['finish_reason']}, comp_toks={data['usage']['completion_tokens']})")


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--check-http":
        check_http(sys.argv[2], Path(sys.argv[3]))
        return

    synth_gguf = BM_DIR / "build/m5sim/synth-qwen35-moe.gguf"
    subprocess.check_call([sys.executable, str(BM_DIR / "tests/mk_synth_qwen35.py"), str(synth_gguf)])
    gguf_bytes = synth_gguf.read_bytes()

    srv, port, hits = start_gguf_server(gguf_bytes)
    try:
        subprocess.check_call([
            "make", "-C", str(BM_DIR),
            "bmload",
            "BMLOAD_TAG=-m5sim",
            f"BMLOAD_SERVER=10.0.2.2:{port}",
            f"BMLOAD_FILES={synth_gguf}",
            "BMLOAD_DEFS=-DBM_M3SIM -DBM_M5 -DSIM_FB=0x20000000 -DWD_RUN_S=1800",
        ])
        iso = BM_DIR / "build/bmload-m5sim/boot.iso"
        log = BM_DIR / "build/bmload-m5sim/qemu.log"
        fwd_port = 18082
        http_cmd = f"{sys.executable} {BM_DIR / 'tests/m5sim_qemu_test.py'} --check-http http://127.0.0.1:{fwd_port} {log}"
        subprocess.check_call([
            sys.executable, str(BM_DIR / "tests/net_qemu.py"),
            str(iso), str(log),
            "--nic", "e1000", "--rom", "--edu", "--mem", "2G", "--fwd", str(fwd_port),
            "--on", "M5 SERVING /v1/chat/completions",
            "--run", http_cmd,
            "--send", "q",
            "--until", "ResetSystem(cold)",
            "--timeout", "180",
        ])
        txt = clean_log(log)
        assert hits, "host GGUF server received no GET request"
        m = re.search(
            r"M5SIM m3_run (\d+) sim errors ([0-9A-Fa-f]{2}) QMDs (\d+) "
            r"vram_qmd (\d+) vram_cbuf (\d+) vram_prog (\d+) sys_nonvram (\d+)",
            txt,
        )
        assert m, f"missing M5SIM summary line in log:\n{txt[-2000:]}"
        rc_val, errs, qmds, vqmd, vcbuf, vprog, sys_nv = (
            int(m[1]), m[2], int(m[3]), int(m[4]), int(m[5]), int(m[6]), int(m[7])
        )
        assert rc_val == 1, f"expected m3_run=1 (clean key stop), got {rc_val}\n{txt[-1500:]}"
        assert errs == "00", f"expected sim errors 00, got {errs}\n{txt[-1500:]}"
        assert qmds > 0 and vqmd == qmds and vcbuf == qmds and vprog == qmds, (
            f"VRAM QMD counter mismatch: QMDs={qmds} vram_qmd={vqmd} vram_cbuf={vcbuf} vram_prog={vprog}"
        )
        assert sys_nv == 0, f"expected sys_nonvram 0, got {sys_nv}"
        print(f"PASS M5SIM QEMU e2e: m3_run={rc_val}, sim errors {errs}, "
              f"VRAM QMDs={vqmd}/{qmds}, cbuf={vcbuf}/{qmds}, prog={vprog}/{qmds}, sys_nonvram={sys_nv}")
    finally:
        srv.shutdown()


if __name__ == "__main__":
    main()
