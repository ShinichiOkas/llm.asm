"""Verify Phase 2 kernel command-line max_tokens clamping under QEMU TCG."""
import argparse
import re
import time

from os_status import read_prompt
from test_os_status import boot_console

MAX_GEN_TOKENS = 8192


def query_max_tokens(sock):
    sock.sendall(b"/max\n")
    reply = read_prompt(sock, time.monotonic() + 10)
    match = re.search(rb"\[samp\][^\r\n]*\bmax=(\d+)\b", reply)
    assert match, f"missing [samp] max=... in reply: {reply!r}"
    return int(match[1])


def check_cmdline_max_tokens(qemu, kernel, arg_val, expected):
    with boot_console(qemu, kernel, f"ctx=64 max_tokens={arg_val}") as sock:
        actual = query_max_tokens(sock)
        assert actual == expected, f"max_tokens={arg_val}: expected {expected}, got {actual}"
        print(f"PASS cmdline max_tokens={arg_val} -> clamped to {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qemu", default="qemu-system-x86_64")
    parser.add_argument("--kernel", default="build/asm-llm-os.elf")
    args = parser.parse_args()
    check_cmdline_max_tokens(args.qemu, args.kernel, 99999, MAX_GEN_TOKENS)
    check_cmdline_max_tokens(args.qemu, args.kernel, 0, 1)
    check_cmdline_max_tokens(args.qemu, args.kernel, 42, 42)


if __name__ == "__main__":
    main()
