"""Exercise the two Linux kernel backends inside an isolated QEMU standard VGA VM."""
import argparse
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path, required=True, help="readable guest bzImage")
    parser.add_argument("--release", default=platform.release(), help="matching installed module tree")
    parser.add_argument("--busybox", default="/usr/bin/busybox", help="statically linked BusyBox")
    parser.add_argument("--accel", choices=["tcg", "kvm"], default="tcg")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as work:
        work = Path(work)
        root = work / "root"
        root.mkdir()
        for name in ("bin", "dev", "sys", "proc", "modules"):
            (root / name).mkdir()
        shutil.copy2(args.busybox, root / "bin/busybox")
        shutil.copy2(ROOT / "build/boot_ui_demo", root / "demo")
        listing = subprocess.check_output(["modprobe", "-S", args.release, "-D", "bochs"], text=True)
        init = ["#!/bin/busybox sh", "set -eux", "b=/bin/busybox",
                "$b mount -t devtmpfs devtmpfs /dev", "$b mount -t sysfs sysfs /sys",
                "$b mount -t proc proc /proc"]
        for line in listing.splitlines():
            if line.startswith("insmod "):
                module = Path(line.split()[1])
                shutil.copy2(module, root / "modules" / module.name)
                init.append(f"$b insmod /modules/{module.name}")
        init += [
            "test -c /dev/fb0", "/demo --fb0",
            "color=$($b od -An -N4 -tx4 /dev/fb0 | $b tr -d ' ')",
            "test \"$color\" = 00111815", "echo GUEST-FBDEV-PASS",
            "test -c /dev/dri/card0", "/demo --drm /dev/dri/card0",
            "echo GUEST-DUMB-PASS", "$b poweroff -f",
        ]
        (root / "init").write_text("\n".join(init) + "\n")
        (root / "init").chmod(0o755)
        archive = work / "initramfs"
        names = [str(p.relative_to(root)) for p in sorted(root.rglob("*"))]
        with archive.open("wb") as output:
            subprocess.run(["cpio", "-o", "-H", "newc", "--quiet"], cwd=root,
                           input=("\n".join(names)+"\n").encode(), stdout=output, check=True)
        command = [
            "qemu-system-x86_64", "-machine", "pc", "-accel", args.accel,
            "-smp", "1", "-m", "256M", "-display", "none", "-vga", "std",
            "-nic", "none", "-monitor", "none", "-serial", "stdio", "-no-reboot",
            "-kernel", str(args.kernel), "-initrd", str(archive),
            "-append", "console=ttyS0 quiet panic=-1 video=Virtual-1:1024x768",
        ]
        vm = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=75)
        log = vm.stdout.decode(errors="replace")
        lines = log.splitlines()
        if vm.returncode or not all(mark in lines for mark in ("GUEST-FBDEV-PASS", "GUEST-DUMB-PASS")):
            raise RuntimeError(log[-4000:])
        print("Linux fbdev visible-pixel readback and DRM dumb-buffer lifecycle passed; QEMU exit 0")


if __name__ == "__main__":
    main()
