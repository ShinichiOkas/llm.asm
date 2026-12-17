"""Compare Phase 2 /tokens previews with the token IDs actually sent to prefill."""
import argparse
import re
import time

from os_status import query, read_prompt
from test_os_status import boot_console


def command(sock, text):
    sock.sendall(text.encode("utf-8") + b"\n")
    return read_prompt(sock, time.monotonic() + 30)


def count(sock, text):
    reply = command(sock, "/tokens  " + text)
    match = re.search(rb"^Prompt tokens: (\d+)\r?$", reply, re.M)
    assert match and b"[asm-llm-os] decode" not in reply, reply
    return int(match[1])


def check_mode(qemu, kernel, raw):
    with boot_console(qemu, kernel, f"ctx=64 max_tokens=1 print_tokens=1 raw={int(raw)}") as sock:
        initial = query(sock, 5)
        assert b"Usage: /tokens <text>" in command(sock, "/tokens")
        for think in (False, True):
            command(sock, "/think" if think else "/nothink")
            text = "caf\u00e9"
            expected = len(text.encode()) + (0 if raw else 8 if think else 12)
            preview = count(sock, text)
            assert preview == expected, (preview, expected)
            assert query(sock, 5) == initial
            reply = command(sock, text)
            ids = re.search(rb"^PROMPT_TOKENS:([\d,]+)\r?$", reply, re.M)
            assert ids and len(ids[1].split(b",")) == preview, reply
            used = query(sock, 5)
            assert count(sock, "x" * 70) > used["context_capacity"]
            assert query(sock, 5) == used
            if not raw:
                assert b"[asm-llm-os] decode" in command(sock, "/more")
            command(sock, "/clear")
            print(f"PASS raw={int(raw)} think={int(think)}: {preview} preview and prefill tokens")
        assert b"[asm-llm-os] decode" in command(sock, "/tokensXYZ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qemu", default="qemu-system-x86_64")
    parser.add_argument("--kernel", default="build/asm-llm-os.elf")
    args = parser.parse_args()
    for raw in (False, True):
        check_mode(args.qemu, args.kernel, raw)
