#!/usr/bin/env python3
"""Boot valid and malformed V4 fixtures through BOOTX64.EFI under OVMF."""

import argparse
import os
from pathlib import Path
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import time

from test_model_check import HDR, get, make_asmbin, make_asmbin_v4
from test_q4_forward import make_forward_model


HERE = Path(__file__).resolve().parent
REPL = b"asm-llm> "
BAD_HEADER = b"[loader] FATAL: model is not a valid .asmbin"


def boot(args, path, image):
    vars_file = image.with_suffix(".vars.fd")
    shutil.copyfile(args.ovmf_vars, vars_file)
    cmd = [
        args.qemu, "-machine", "q35", "-accel", "tcg", "-cpu", "max",
        "-m", "512M", "-smp", "1", "-display", "none", "-serial", "stdio",
        "-monitor", "none", "-nic", "none", "-no-reboot",
        "-drive", f"if=pflash,format=raw,unit=0,readonly=on,file={args.ovmf_code}",
        "-drive", f"if=pflash,format=raw,unit=1,file={vars_file}",
        "-drive", f"if=virtio,format=raw,file={image}",
    ]
    subprocess.run(
        [sys.executable, str(HERE / "mkuefi_img.py"), "--loader", args.loader,
         "--kernel", args.kernel, "--model", str(path), "--out", str(image),
         "--cmdline", "ctx=64 threads=1"],
        check=True,
    )
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT) as vm:
        output = bytearray()
        try:
            deadline = time.monotonic() + args.timeout
            while (remaining := deadline - time.monotonic()) > 0:
                ready, _, _ = select.select([vm.stdout], [], [], remaining)
                chunk = os.read(vm.stdout.fileno(), 4096) if ready else b""
                output.extend(chunk)
                if not chunk or REPL in output or BAD_HEADER in output:
                    break
        finally:
            if vm.poll() is None:
                vm.kill()
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--loader", required=True)
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--ovmf-code", required=True)
    ap.add_argument("--ovmf-vars", required=True)
    ap.add_argument("--qemu", default="qemu-system-x86_64")
    ap.add_argument("--timeout", type=float, default=35)
    args = ap.parse_args()

    model = make_forward_model(0x7F)
    cases = [
        ("valid-v2", make_asmbin(2), None, 0, b"Q8_0"),
        ("valid-q4", model, None, 0, b"Q4_0-all"),
        ("valid-q4k", make_asmbin_v4(q4k=True, q4_embed=True), None, 0, b"Q4_K-all"),
        ("partial-qkv-mask", model, "q4_mask", 1, None),
        ("reserved-mask-bit", model, "q4_mask", 0x80, None),
        ("non-fp16-q4", model, "flags", get(model, *HDR["flags"]) & ~4, None),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, fixture, field, value, quant in cases:
            data = bytearray(fixture)
            if field:
                offset, fmt = HDR[field]
                struct.pack_into(fmt, data, offset, value)
            model_path = root / f"{name}.asmbin"
            model_path.write_bytes(data)
            output = boot(args, model_path, root / f"{name}.img")
            if quant is not None:
                good = REPL in output and quant in output
                outcome = f"{quant.decode()} reached the kernel prompt"
            else:
                good = BAD_HEADER in output and REPL not in output and b"[loader] Reading" not in output
                outcome = "invalid header refused before loading the model"
            if not good:
                raise SystemExit(f"{name} failed:\n{output.decode(errors='replace')}")
            print(f"PASS: {name}: {outcome}", flush=True)


if __name__ == "__main__":
    main()
