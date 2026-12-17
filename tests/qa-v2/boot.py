"""Boot the existing optical ISO with private OVMF variables and a writable GPT disk."""
import hashlib
import json
import os
from pathlib import Path
import selectors
import shutil
import socket
import subprocess
import tempfile
import time

from rig import HERE, MODELS, run

ISOS = {model: Path(f"/mnt/nvme2/scratch/asm-llm-iso/asm-llm-gpu-qwen3-{model}-gguf.iso")
        for model in ("0.6b", "4b")}


def disk_stats_and_quit(path):
    """Read final backend counters while QEMU is stopped at guest shutdown."""
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(5)
        sock.connect(str(path))
        with sock.makefile("rwb", buffering=0) as stream:
            def command(name):
                stream.write((json.dumps({"execute": name}) + "\n").encode())
                while True:
                    data = json.loads(stream.readline())
                    if "error" in data:
                        raise RuntimeError(f"QMP {name}: {data['error']}")
                    if "return" in data:
                        return data["return"]
            json.loads(stream.readline())["QMP"]
            command("qmp_capabilities")
            deadline = time.monotonic() + 5
            while command("query-status")["status"] != "shutdown":
                if time.monotonic() >= deadline:
                    raise TimeoutError("guest did not stop after reboot")
                time.sleep(0.05)
            stats = next(row["stats"] for row in command("query-blockstats") if row["device"] == "win")
            command("quit")
            return {key: stats[key] for key in ("wr_operations", "wr_bytes", "unmap_operations")}


def boot(model):
    iso = ISOS[model]
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        disk = Path(folder) / "dummy_win.img"
        with disk.open("xb") as f:
            f.truncate(80 << 20)
        run(["sfdisk", disk], "label: gpt\nstart=2048,size=131072,type=U\n")
        run(["mkfs.vfat", "-F", "32", "-n", "QA_ESP", "--offset=2048", disk, "65536"])
        before = hashlib.sha256(disk.read_bytes()).hexdigest()
        firmware = Path("/usr/share/OVMF")
        variables = shutil.copy(firmware / "OVMF_VARS_4M.fd", folder)
        qmp = Path(folder) / "qmp.sock"
        args = ["qemu-system-x86_64", "-machine", "q35,accel=kvm", "-cpu", "host",
                "-m", "2048", "-smp", "2", "-nodefaults", "-device", "ich9-ahci,id=qa",
                "-drive", f"if=pflash,unit=0,format=raw,readonly=on,file={firmware}/OVMF_CODE_4M.fd",
                "-drive", f"if=pflash,unit=1,format=raw,file={variables}",
                "-drive", f"if=none,id=iso,format=raw,media=cdrom,readonly=on,file={iso}",
                "-device", "ide-cd,drive=iso,bus=qa.0,bootindex=1",
                "-drive", f"if=none,id=win,format=raw,file={disk}",
                "-device", "ide-hd,drive=win,bus=qa.1", "-vga", "std", "-display", "none",
                "-serial", "stdio", "-monitor", "none", "-no-reboot", "-no-shutdown",
                "-qmp", f"unix:{qmp},server=on,wait=off"]
        log = bytearray()
        commands = [b"/unknown-qa\n", b"\x03\n", b"/mem\n", b"/reboot\n"]
        sent = 0
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as guest:
            try:
                with selectors.DefaultSelector() as events:
                    events.register(guest.stdout, selectors.EVENT_READ)
                    deadline = time.monotonic() + 100
                    while time.monotonic() < deadline:
                        if not events.select(1):
                            continue
                        block = os.read(guest.stdout.fileno(), 65536)
                        if not block:
                            break
                        log.extend(block)
                        if b"reboot: Restarting system" in log:
                            break
                        if sent < len(commands) and log.count(b"diag> ") > sent:
                            guest.stdin.write(commands[sent])
                            guest.stdin.flush()
                            sent += 1
                    stats = disk_stats_and_quit(qmp)
                    rc = guest.wait(timeout=5)
            finally:
                if guest.poll() is None:
                    guest.kill()
                    guest.wait()
        after = hashlib.sha256(disk.read_bytes()).hexdigest()
        transcript = log.decode(errors="replace")
        model_line = next((line for line in transcript.splitlines() if "Model ready:" in line), "")
        size = MODELS[model.upper()].stat().st_size
        ok = (f"{size} B, GGUF v3" in model_line and ".gguf" in model_line.lower() and rc == 0 and sent == 4 and "MemTotal" in transcript and
              "Model ready:" in transcript and "via /dev/sr0" in transcript and
              "reboot: Restarting system" in transcript and before == after and not any(stats.values()))
        return ok, dict(before=before, after=after, rc=rc, disk_stats=stats, serial_commands=sent,
                        model_line=model_line, serial_tail=transcript[-2200:], iso_bytes=iso.stat().st_size)
