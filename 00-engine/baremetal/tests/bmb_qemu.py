"""Boot a BM-B image in QEMU/OVMF (x86_64 q35, TCG) and keep the serial transcript.

usage: bmb_qemu.py MEDIA LOG [--edu] [--iommu] [--leds] [--timeout S] [--key] [--mark TEXT]

MEDIA is bmb.iso (virtual optical drive, as on the Comet) or bmb.img (USB disk).
--edu    add QEMU's edu PCI device (1234:11e8), the stand-in GPU for BMB_SIM builds
--iommu  add intel-iommu (q35 VT-d) in front of it
--leds   trace PS/2 keyboard LED state changes (ps2_set_ledstate) into the log
--key    press Enter on the serial console when the app starts its capture hold
--mark   report the seconds from the first serial output holding TEXT to the end
         (BMB_PROBE: the B8 marker line to the guest reset)
The run ends when the app returns to firmware, when the guest resets
(-no-reboot turns BM-B's X1 ResetSystem into a QEMU exit), or at --timeout.
Prints the exit kind and writes the full transcript (ANSI escapes kept) to LOG.
"""
import argparse
import os
import re
import selectors
import shutil
import subprocess
import sys
import tempfile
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
ap.add_argument("--cpu", default="max", help="QEMU CPU model and feature flags")
ap.add_argument("--edu", action="store_true")
ap.add_argument("--iommu", action="store_true")
ap.add_argument("--leds", action="store_true")
ap.add_argument("--key", action="store_true")
ap.add_argument("--timeout", type=float, default=240)
ap.add_argument("--mark")
ap.add_argument("--ovmf-code", help="path to OVMF code pflash image (or OVMF_CODE env)")
ap.add_argument("--ovmf-vars", help="path to OVMF vars pflash template (or OVMF_VARS env)")
a = ap.parse_args()

ovmf_code, ovmf_vars = resolve_ovmf(a.ovmf_code, a.ovmf_vars)
work = tempfile.mkdtemp(prefix="bmb-qemu-", dir=os.environ.get("TMPDIR"))
vars_path = os.path.join(work, "vars.fd")
shutil.copyfile(ovmf_vars, vars_path)
machine = "q35,accel=tcg" + (",kernel-irqchip=split" if a.iommu else "")
args = ["qemu-system-x86_64", "-machine", machine, "-cpu", a.cpu, "-m", "2G", "-smp", "1",
        "-display", "none", "-vga", "std", "-serial", "stdio", "-monitor", "none", "-net", "none",
        "-no-reboot",
        "-drive", f"if=pflash,unit=0,format=raw,readonly=on,file={ovmf_code}",
        "-drive", f"if=pflash,unit=1,format=raw,file={vars_path}"]
if a.iommu:
    args += ["-device", "intel-iommu,intremap=on,caching-mode=on"]
if a.edu:
    args += ["-device", "edu"]
if a.media.endswith(".iso"):
    args += ["-drive", f"if=none,id=cd,format=raw,readonly=on,media=cdrom,file={a.media}",
             "-device", "ide-cd,drive=cd,bootindex=1"]
else:
    args += ["-device", "qemu-xhci", "-drive", f"if=none,id=usb,format=raw,snapshot=on,file={a.media}",
             "-device", "usb-storage,drive=usb,bootindex=1"]
if a.leds:
    args += ["-trace", "ps2_set_ledstate"]
if a.iommu:
    args += ["-trace", "vtd_dmar_enable"]

log = bytearray()
start = time.monotonic()
proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
sel = selectors.DefaultSelector()
sel.register(proc.stdout, selectors.EVENT_READ)
kind = "timeout"
pressed = False
returned_at = None
marked_at = None
try:
    while time.monotonic() - start < a.timeout:
        if returned_at and time.monotonic() - returned_at > 3:
            kind = "returned"
            break
        if not sel.select(0.5):
            if proc.poll() is not None:
                kind = "qemu-exit"
                break
            continue
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            kind = "qemu-exit"
            break
        log += chunk
        if a.mark and marked_at is None and a.mark.encode() in log:
            marked_at = time.monotonic()
        if a.key and not pressed and b"Holding for capture" in log:
            time.sleep(1)
            proc.stdin.write(b"\r")
            proc.stdin.flush()
            pressed = True
        if returned_at is None and b"Returning EFI_SUCCESS" in log:
            returned_at = time.monotonic()
finally:
    end = time.monotonic()
    if proc.poll() is None:
        proc.kill()
    proc.wait()
    shutil.rmtree(work, ignore_errors=True)
with open(a.log, "wb") as f:
    f.write(log)
text = re.sub(rb"\x1b\[[0-9;?]*[A-Za-z]", b"", bytes(log)).decode("latin-1")
exits = re.findall(r"Exit (X[012])", text)
mark = f", mark->end {end - marked_at:.1f} s" if marked_at else ""
print(f"{kind} after {end - start:.0f} s, exits={exits}, bytes={len(log)}, rc={proc.returncode}{mark}")
