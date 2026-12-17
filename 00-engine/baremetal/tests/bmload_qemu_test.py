"""End-to-end QEMU/OVMF test of bmload over real TCP/HTTP (net/tcp_client.inc + firmware SNP e1000).

Exercises two full boots against a local host HTTP server reachable at 10.0.2.2:
  1. Valid synthetic Qwen3 GGUF: fetched over TCP, SHA-256 verified, parsed by gguf_loader.asm -> PASS 1/1.
  2. Corrupted GGUF (1 byte flipped, same length): SHA-256 mismatch detected, UEFI pages freed,
     parser never invoked -> FAIL 0/1.
"""
import http.server
from pathlib import Path
import re
import socketserver
import subprocess
import sys
import tempfile
import threading

TESTS_DIR = Path(__file__).resolve().parent
BM_DIR = TESTS_DIR.parent
sys.path.insert(0, str(TESTS_DIR))
from test_bmload import make_min_dense_gguf as build_tiny_dense_gguf


class _ReusableTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def start_server(payload_box):
    hits = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            data = payload_box[0]
            hits.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt, *args):
            pass

    srv = _ReusableTCPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port, hits


def clean_log(path: Path) -> str:
    raw = path.read_bytes().decode("latin-1")
    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", raw).replace("\r", "")


def main():
    good = build_tiny_dense_gguf()
    bad = bytearray(good)
    bad[-1] ^= 0xFF
    bad = bytes(bad)

    payload_box = [good]
    srv, port, hits = start_server(payload_box)
    try:
        with tempfile.TemporaryDirectory(prefix="bmload-ci-") as td:
            gguf_path = Path(td) / "tiny.gguf"
            gguf_path.write_bytes(good)

            out_tag = "-ci"
            iso = BM_DIR / f"build/bmload{out_tag}/boot.iso"
            subprocess.check_call([
                "make", "-C", str(BM_DIR),
                f"BMLOAD_TAG={out_tag}",
                f"BMLOAD_SERVER=10.0.2.2:{port}",
                f"BMLOAD_FILES={gguf_path}",
                "BMLOAD_DEFS=-DHOLD_S=2",
                f"build/bmload{out_tag}/boot.iso",
            ])

            # Case 1: valid GGUF -> TCP GET, SHA-256 match, dense GGUF parse, PASS 1/1
            log_ok = BM_DIR / f"build/bmload{out_tag}/qemu-ok.log"
            subprocess.check_call([
                sys.executable, str(BM_DIR / "tests/net_qemu.py"),
                str(iso), str(log_ok),
                "--nic", "e1000", "--rom",
                "--until", "ResetSystem(cold)", "--timeout", "180",
            ])
            txt_ok = clean_log(log_ok)
            assert len(hits) >= 1 and hits[-1] == "/tiny.gguf", f"host HTTP server not hit: {hits}"
            assert "NET: using e1000 (SNP)" in txt_ok, txt_ok
            assert "sha256 MATCH" in txt_ok, txt_ok
            assert "FILE PASS" in txt_ok, txt_ok
            assert "RESULT: PASS 1/1" in txt_ok, txt_ok
            print("PASS bmload QEMU e2e (valid GGUF): TCP GET + sha256 MATCH + GGUF parse + RESULT: PASS 1/1")

            # Case 2: corrupted GGUF -> SHA-256 mismatch, UEFI pages freed, parser never runs, FAIL 0/1
            hits.clear()
            payload_box[0] = bad
            log_bad = BM_DIR / f"build/bmload{out_tag}/qemu-bad.log"
            subprocess.check_call([
                sys.executable, str(BM_DIR / "tests/net_qemu.py"),
                str(iso), str(log_bad),
                "--nic", "e1000", "--rom",
                "--until", "ResetSystem(cold)", "--timeout", "180",
            ])
            txt_bad = clean_log(log_bad)
            assert len(hits) >= 1 and hits[-1] == "/tiny.gguf", f"host HTTP server not hit: {hits}"
            assert "mismatch" in txt_bad.lower(), txt_bad
            assert re.search(r"freed \(\d+ pages\)", txt_bad), f"expected UEFI FreePages confirmation:\n{txt_bad}"
            assert "FILE PASS" not in txt_bad and "parser REJECTED" not in txt_bad, f"parser ran despite SHA-256 mismatch:\n{txt_bad}"
            assert "RESULT: FAIL 0/1" in txt_bad, txt_bad
            print("PASS bmload QEMU e2e (SHA-256 mismatch): mismatch detected + pages freed + parser skipped + RESULT: FAIL 0/1")
    finally:
        srv.shutdown()


if __name__ == "__main__":
    main()
