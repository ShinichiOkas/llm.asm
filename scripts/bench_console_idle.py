"""Measure Phase 2 idle CPU and serial latency on a dedicated Linux QEMU host."""
import argparse
import json
import os
from pathlib import Path
import socket
import statistics
import time

from os_status import query, read_prompt


def cpu_seconds(pid):
    # /proc fields 14 and 15 after pid and the (possibly space-containing) comm.
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def summary(samples):
    return dict(p50=statistics.median(samples), p95=sorted(samples)[94], worst=max(samples))


def measure(sock, pid, repeats):
    status = query(sock, 5)
    print(json.dumps(status), flush=True)
    start = time.monotonic()
    cpu = cpu_seconds(pid)
    time.sleep(10)
    percent = 100 * (cpu_seconds(pid) - cpu) / (time.monotonic() - start)

    # Time the first echo independently of printing the entire status record.
    echoes, replies = [], []
    for i in range(100):
        time.sleep(0.010 + (i % 7) * 0.001)
        sock.settimeout(5)
        then = time.monotonic()
        sock.sendall(b"/status\n")
        if sock.recv(1) != b"/":
            raise ValueError("missing first echo")
        echoes.append((time.monotonic() - then) * 1000)
        reply = read_prompt(sock, then + 5)
        replies.append((time.monotonic() - then) * 1000)
        if i == 0:
            expected = reply
        if reply != expected or b"LLM_STATUS " not in reply:
            raise ValueError("inconsistent status reply")
    print(json.dumps(dict(idle_cpu_pct=percent, echo_ms=summary(echoes),
                          status_ms=summary(replies))), flush=True)

    short = b"Say hi in 5 words."
    long = b"List the integers from 1 to 100, separated by commas."
    for prompt in [short] + [long] * repeats:
        time.sleep(0.25)
        sock.sendall(prompt + b"\n")
        reply = read_prompt(sock, time.monotonic() + 120)
        print(reply.decode(errors="replace"), flush=True)
        if b"GEN_TOKENS:" not in reply or query(sock, 5) != status:
            raise ValueError("expected print_tokens=1 and single_turn=1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int, help="QEMU process ID")
    parser.add_argument("serial", help="exclusive COM1 Unix socket, already at the prompt")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(5)
        sock.connect(args.serial)
        measure(sock, args.pid, args.repeats)
