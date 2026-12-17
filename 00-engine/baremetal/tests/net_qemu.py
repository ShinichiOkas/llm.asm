"""Boot a bare-metal network image in QEMU/OVMF (x86_64 q35, TCG) with one NIC.

usage: net_qemu.py MEDIA LOG [--nic MODEL] [--rom] [--fwd PORT] [--until TEXT]
                   [--on TEXT --run CMD] [--timeout S]

MEDIA is a .iso (virtual optical drive, as on the Comet) or a .img (USB disk).
--nic    QEMU NIC model (e1000, e1000e, igb); repeat for more NICs; default e1000
--rom    keep QEMU's iPXE option ROM on the NIC (default: romfile="", so the
         firmware has no driver for it, like a bare-metal host with its network stack off)
--fwd    host TCP port forwarded to guest port 8080 (slirp hostfwd)
--send   after --run finishes, type TEXT on the serial console
--until  stop when the serial output holds TEXT (after --run has finished)
--on/--run  when the serial output holds TEXT, run CMD in a shell on the host,
         print its output and keep it in LOG (LOG is written as output arrives,
         so CMD can read it)
The run also ends when the guest resets (-no-reboot) or at --timeout.
Prints the exit kind; writes the serial transcript (ANSI escapes kept) to LOG.
"""
import argparse
import os
import selectors
import shutil
import subprocess
import sys
import tempfile
import threading
import time

OVMF_PAIRS = [
    ("/usr/share/OVMF/OVMF_CODE_4M.fd", "/usr/share/OVMF/OVMF_VARS_4M.fd"),
    ("/usr/share/OVMF/OVMF_CODE.fd", "/usr/share/OVMF/OVMF_VARS.fd"),
    ("/usr/share/edk2/x64/OVMF_CODE.4m.fd", "/usr/share/edk2/x64/OVMF_VARS.4m.fd"),
    ("/usr/share/edk2/x64/OVMF_CODE.fd", "/usr/share/edk2/x64/OVMF_VARS.fd"),
    ("/usr/share/qemu/OVMF.fd", "/usr/share/qemu/OVMF_VARS.fd"),
    ("/opt/homebrew/share/qemu/edk2-x86_64-code.fd", "/opt/homebrew/share/qemu/edk2-i386-vars.fd"),
    ("/usr/local/share/qemu/edk2-x86_64-code.fd", "/usr/local/share/qemu/edk2-i386-vars.fd"),
]


def resolve_ovmf(code_arg, vars_arg):
    code = code_arg or os.environ.get("OVMF_CODE")
    vsrc = vars_arg or os.environ.get("OVMF_VARS")
    if code and vsrc:
        return code, vsrc
    if code or vsrc:
        target = os.path.realpath(code or vsrc)
        for c, v in OVMF_PAIRS:
            if code and os.path.exists(c) and os.path.realpath(c) == target and os.path.exists(v):
                return code, v
            if vsrc and os.path.exists(v) and os.path.realpath(v) == target and os.path.exists(c):
                return c, vsrc
        raise FileNotFoundError(
            "partial OVMF override has no matching pair; pass both --ovmf-code and --ovmf-vars (or OVMF_CODE and OVMF_VARS)"
        )
    for c, v in OVMF_PAIRS:
        if os.path.exists(c) and os.path.exists(v):
            return c, v
    raise FileNotFoundError("OVMF firmware not found; pass --ovmf-code/--ovmf-vars or set OVMF_CODE/OVMF_VARS")


ap = argparse.ArgumentParser()
ap.add_argument("media")
ap.add_argument("log")
ap.add_argument("--nic", action="append")
ap.add_argument("--rom", action="store_true")
ap.add_argument("--edu", action="store_true")
ap.add_argument("--fwd", type=int)
ap.add_argument("--until")
ap.add_argument("--on")
ap.add_argument("--run")
ap.add_argument("--send")
ap.add_argument("--timeout", type=float, default=240)
ap.add_argument("--mem", default="2G")
ap.add_argument("--pcap")
ap.add_argument("--ovmf-code", help="path to OVMF code pflash image (or OVMF_CODE env)")
ap.add_argument("--ovmf-vars", help="path to OVMF vars pflash template (or OVMF_VARS env)")
a = ap.parse_args()

ovmf_code, ovmf_vars = resolve_ovmf(a.ovmf_code, a.ovmf_vars)
work = tempfile.mkdtemp(prefix="net-qemu-", dir=os.environ.get("TMPDIR"))
vars_path = os.path.join(work, "vars.fd")
shutil.copyfile(ovmf_vars, vars_path)
net = []
for i, model in enumerate(a.nic or ["e1000"]):
    fwd = f",hostfwd=tcp:127.0.0.1:{a.fwd}-:8080" if a.fwd and i == 0 else ""
    net += ["-netdev", f"user,id=n{i}{fwd}",
            "-device", f"{model},netdev=n{i},mac=52:54:00:12:34:5{6 + i}" + ("" if a.rom else ",romfile=")]
args = ["qemu-system-x86_64", "-machine", "q35,accel=tcg", "-cpu", "max", "-m", a.mem, "-smp", "1",
        "-display", "none", "-vga", "std", "-serial", "stdio", "-monitor", "none", "-no-reboot",
        *net,
        *(["-object", f"filter-dump,id=pcap0,netdev=n0,file={a.pcap}"] if a.pcap else []),
        "-drive", f"if=pflash,unit=0,format=raw,readonly=on,file={ovmf_code}",
        "-drive", f"if=pflash,unit=1,format=raw,file={vars_path}"]
if a.edu:
    args += ["-device", "edu"]
if a.media.endswith(".iso"):
    args += ["-drive", f"if=none,id=cd,format=raw,readonly=on,media=cdrom,file={a.media}",
             "-device", "ide-cd,drive=cd,bootindex=1"]
else:
    args += ["-device", "qemu-xhci", "-drive", f"if=none,id=usb,format=raw,snapshot=on,file={a.media}",
             "-device", "usb-storage,drive=usb,bootindex=1"]

log = bytearray()
logf = open(a.log, "wb")
lock = threading.Lock()
start = time.monotonic()
proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
sel = selectors.DefaultSelector()
sel.register(proc.stdout, selectors.EVENT_READ)
kind = "timeout"
host_done = threading.Event()
host_rc = [None]


def run_host():
    out = subprocess.run(a.run, shell=True, capture_output=True, text=True, timeout=600)
    host_rc[0] = out.returncode
    text = f"\n=== host: {a.run}\n{out.stdout}{out.stderr}=== host exit {out.returncode}\n"
    print(text, end="", flush=True)
    with lock:
        log.extend(text.encode())
        logf.write(text.encode())
        logf.flush()
    host_done.set()


started = False
sent = False
try:
    while time.monotonic() - start < a.timeout:
        if a.until and a.until.encode() in log and (not a.run or host_done.is_set()):
            kind = "until"
            break
        if a.send and not sent and host_done.is_set():
            proc.stdin.write(a.send.encode())
            proc.stdin.flush()
            sent = True
        if not sel.select(0.5):
            if proc.poll() is not None:
                kind = "qemu-exit"
                break
            continue
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            kind = "qemu-exit"
            break
        with lock:
            log.extend(chunk)
            logf.write(chunk)
            logf.flush()
        if a.run and not started and a.on.encode() in log:
            started = True
            threading.Thread(target=run_host, daemon=True).start()
finally:
    end = time.monotonic()
    if proc.poll() is None:
        proc.kill()
    proc.wait()
    shutil.rmtree(work, ignore_errors=True)
logf.close()
print(f"{kind} after {end - start:.0f} s, bytes={len(log)}, rc={proc.returncode}")
if kind == "timeout" or (a.run and host_rc[0] != 0):
    sys.exit(1)
