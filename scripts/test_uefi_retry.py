#!/usr/bin/env python3
"""Exercise UEFI loader cleanup when OVMF retries a failed boot option.

Builds a tiny valid .asmbin ESP, removes only MODEL.000 from its FAT32 directory,
then boots the same EFI image under OVMF. The loader must release the kernel's
fixed physical range before returning EFI_LOAD_ERROR, allowing OVMF's retry to
reach the expected missing-model diagnostic again instead of failing with
"kernel physical range (1 MiB) is not free".
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from test_model_check import make_asmbin  # noqa: E402

PARTITION_OFFSET = 1 << 20
EXPECTED_ERROR = "MODEL.000 not found"
STALE_RANGE_ERROR = "kernel physical range (1 MiB) is not free"


def ovmf_pair() -> tuple[Path, Path]:
    pairs = (
        ("/usr/share/OVMF/OVMF_CODE_4M.fd", "/usr/share/OVMF/OVMF_VARS_4M.fd"),
        ("/usr/share/OVMF/OVMF_CODE.fd", "/usr/share/OVMF/OVMF_VARS.fd"),
        ("/usr/share/ovmf/OVMF_CODE.fd", "/usr/share/ovmf/OVMF_VARS.fd"),
        ("/usr/share/ovmf/OVMF.fd", "/usr/share/ovmf/OVMF_VARS.fd"),
    )
    for code, vars_ in pairs:
        if Path(code).is_file() and Path(vars_).is_file():
            return Path(code), Path(vars_)
    raise SystemExit("OVMF CODE/VARS pair not found; install the ovmf package")


def run(args: argparse.Namespace) -> None:
    code, vars_template = ovmf_pair()
    qemu = shutil.which(args.qemu)
    mdel = shutil.which("mdel")
    nasm = shutil.which("nasm")
    if not qemu or not mdel or not nasm:
        raise SystemExit("required tools missing: qemu-system-x86_64, mdel (mtools), nasm")

    kernel = ROOT / "build/os/asm-llm-os.elf64"
    if not kernel.is_file():
        subprocess.run(["make", "os"], cwd=ROOT, check=True)
    if not kernel.is_file():
        raise SystemExit(f"kernel build did not produce {kernel}")

    with tempfile.TemporaryDirectory(prefix="uefi-retry-") as tmp:
        work = Path(tmp)
        loader = work / "BOOTX64.EFI"
        model = work / "tiny.asmbin"
        image = work / "retry.img"
        vars_copy = work / "OVMF_VARS.fd"
        serial = work / "serial.log"

        model.write_bytes(make_asmbin(2))
        subprocess.run(
            [
                nasm, "-f", "bin", "-w+all",
                "-I02-baremetal-os/", "-Ishared/",
                "02-baremetal-os/uefi_loader.asm", "-o", str(loader),
            ],
            cwd=ROOT, check=True,
        )
        subprocess.run(
            [
                sys.executable, "scripts/mkuefi_img.py",
                "--loader", str(loader),
                "--kernel", str(kernel),
                "--model", str(model),
                "--out", str(image),
                "--cmdline", "ctx=64 threads=1",
            ],
            cwd=ROOT, check=True,
        )

        # Keep the FAT32 volume and kernel intact; remove only the first model
        # directory entry so the loader fails after claiming the kernel range.
        subprocess.run(
            [mdel, "-i", f"{image}@@{PARTITION_OFFSET}", "::/LLM/MODEL.000"],
            check=True,
        )
        shutil.copyfile(vars_template, vars_copy)

        cmd = [
            qemu, "-machine", "q35", "-accel", "tcg", "-cpu", "max",
            "-m", "512M", "-smp", "1", "-display", "none",
            "-serial", f"file:{serial}", "-monitor", "none", "-nic", "none",
            "-no-reboot",
            "-drive", f"if=pflash,format=raw,unit=0,readonly=on,file={code}",
            "-drive", f"if=pflash,format=raw,unit=1,file={vars_copy}",
            "-drive", f"if=virtio,format=raw,file={image}",
        ]
        vm = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL,
                              stderr=subprocess.STDOUT)
        try:
            vm.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            vm.terminate()
            try:
                vm.wait(timeout=3)
            except subprocess.TimeoutExpired:
                vm.kill()
                vm.wait()

        output = serial.read_text(encoding="latin-1", errors="replace") if serial.exists() else ""
        output = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", output).replace("\r", "")
        attempts = output.count(EXPECTED_ERROR)
        if STALE_RANGE_ERROR in output:
            raise SystemExit(
                "FAIL: firmware retry reused the kernel physical range:\n" + output[-6000:]
            )
        if attempts < 2:
            raise SystemExit(
                f"FAIL: expected at least two '{EXPECTED_ERROR}' diagnostics, got {attempts}.\n"
                + output[-6000:]
            )
        print(f"PASS: OVMF reached the expected missing-model failure {attempts} times.")
        print("PASS: no stale 1 MiB kernel-range allocation blocked the firmware retry.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--qemu", default="qemu-system-x86_64")
    ap.add_argument("--timeout", type=float, default=45)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
