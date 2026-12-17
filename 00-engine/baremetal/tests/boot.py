"""Drive a CPU-only Q35 guest over its serial port and retain the full transcript."""
from pathlib import Path
import os
import re
import selectors
import shutil
import subprocess
import struct
import sys
import tempfile
import time

kind = sys.argv[1]
assert kind in ("iso", "img")
scenario = sys.argv[2] if len(sys.argv) > 2 else "console"
assert scenario in ("console", "reboot", "corrupt")
assert scenario == "console" or kind == "img"
build = Path("build")
vars_path = build / f"private-{kind}-vars.fd"
shutil.copyfile("/usr/share/OVMF/OVMF_VARS_4M.fd", vars_path)
args = ["qemu-system-x86_64", "-machine", "q35,accel=kvm", "-cpu", "host", "-m", "4G",
        "-vga", "std", "-display", "none", "-serial", "stdio", "-monitor", "none", "-net", "none",
        "-drive", "if=pflash,unit=0,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd",
        "-drive", f"if=pflash,unit=1,format=raw,file={vars_path}"]
image = build / f"baremetal-m0.{kind}"
temporary = None
if scenario == "corrupt":
    temporary = tempfile.TemporaryDirectory(dir=build)
    altered = Path(temporary.name) / "corrupt.img"
    shutil.copyfile(image, altered)
    # The GPT ESP made by media.sh starts at sector 2048. Locate the first
    # model cluster using mtools, then flip a payload byte past the ASML header.
    start = 2048 * 512
    allocation = subprocess.check_output(
        ["mshowfat", "-i", f"{altered}@@{start}", "::/MODEL.DAT"], text=True)
    first = int(re.search(r"<(\d+)", allocation)[1])
    with altered.open("r+b") as writable:
        writable.seek(start)
        bpb = writable.read(512)
        sector_size = struct.unpack_from("<H", bpb, 11)[0]
        reserved = struct.unpack_from("<H", bpb, 14)[0]
        fat_size = struct.unpack_from("<I", bpb, 36)[0]
        data_sector = reserved + bpb[16] * fat_size + (first-2) * bpb[13]
        position = start + data_sector * sector_size + 256
        writable.seek(position)
        original = writable.read(1)[0]
        writable.seek(position)
        writable.write(bytes([original ^ 1]))
    image = altered
if kind == "iso":
    args += ["-cdrom", str(image), "-boot", "order=d"]
else:
    args += ["-device", "qemu-xhci", "-drive", f"if=none,id=usb,format=raw,snapshot=on,file={image}",
             "-device", "usb-storage,drive=usb,bootindex=1"]
commands = ["help", "payload", "acpi", "pci", "pat", "memmap", "selftest", "shutdown"]
if scenario == "reboot":
    commands = ["reboot", "shutdown"]
log = bytearray()
proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
try:
    selector = selectors.DefaultSelector()
    selector.register(proc.stdout, selectors.EVENT_READ)
    start = time.monotonic()
    prompts = 0
    while time.monotonic() - start < 150:
        if not selector.select(1):
            continue
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            break
        log.extend(chunk)
        if scenario == "corrupt" and re.search(rb"expected=[0-9A-F]{16}\r?\n", log):
            break
        if log.count(b"m0> ") > prompts and prompts < len(commands):
            proc.stdin.write(commands[prompts].encode() + b"\r")
            proc.stdin.flush()
            prompts += 1
    if scenario == "corrupt":
        assert b"Payload CRC32 mismatch" in log and b"expected=000000002E1495B4" in log
        assert b"ExitBootServices OK" not in log and prompts == 0
    else:
        assert proc.wait(timeout=1) == 0, "QEMU exit"
        assert prompts == len(commands), "missing guest prompt"
        assert b"ACPI S5 shutdown" in log
        if scenario == "reboot":
            assert log.count(b"M0 EFI x64") == 2
        else:
            for marker in (b"stale-key retries=0000000000000001", b"exception vector=0000000000000003",
                           b"selftest PASS", b"GOP high-alias glyph", b"ACPI PM timer advancing",
                           b"verified CRC32=000000000DEF2D78", b"verified CRC32=000000002E1495B4",
                           b"84226048 image bytes matched", b"IA32_PAT=0007040100070406"):
                assert marker in log, marker
            if kind == "img":
                assert b"High assigned BAR PTE=" in log
finally:
    if proc.poll() is None:
        proc.terminate()
        proc.wait(timeout=5)
    # Strip terminal control sequences emitted by OVMF for a legible transcript.
    clean = re.sub(rb"\x1b\[[0-?]*[ -/]*[@-~]", b"", bytes(log)).replace(b"\r", b"")
    label = kind if scenario == "console" else scenario
    (Path("evidence") / f"boot-{label}.txt").write_bytes(clean)
    if temporary is not None:
        temporary.cleanup()
    print(clean[-2500:].decode(errors="replace"))
