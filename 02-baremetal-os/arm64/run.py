"""Boot one Phase 2 request on QEMU virt and collect the PL011 output."""
import argparse
from pathlib import Path
import struct
import subprocess
import tempfile

KERNEL = Path(__file__).resolve().parent / "build/kernel.elf"
REQUEST = 0x40400000
MODEL = 0x48000000
MODEL_LIMIT = 0x80000000 - MODEL


def request(size, tokens, count, cpus):
    payload = struct.pack("<QII", size, count, cpus) + tokens.encode("ascii") + b"\0"
    if len(payload) > 65536 or "\0" in tokens:
        raise ValueError("invalid token CSV length or embedded NUL")
    return payload


def loader(path, addr):
    # Escape commas in QEMU's option syntax. Never interpret guest data as ELF.
    name = str(path.resolve()).replace(",", ",,")
    return ["-device", f"loader,file={name},addr={addr:#x},force-raw=on"]


def boot(model, payload, cpus, timeout=120, *, kernel=KERNEL):
    if not 0 < model.stat().st_size <= MODEL_LIMIT or len(payload) > 65536:
        raise ValueError("input exceeds the guest memory map")
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / "request.bin"
        config.write_bytes(payload)
        cmd = ["qemu-system-aarch64", "-machine", "virt,virtualization=off",
               "-cpu", "cortex-a72", "-m", "1G", "-smp", str(cpus),
               "-nodefaults", "-display", "none", "-serial", "stdio",
               "-kernel", kernel, *loader(config, REQUEST), *loader(model, MODEL)]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL,
                                text=True, check=True, timeout=timeout)
        return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--cpus", type=int, choices=(1, 2), default=1)
    parser.add_argument("--tokens", default="1,2")
    parser.add_argument("-n", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.n <= 8192:
        parser.error("generation count must be between 1 and 8192")
    payload = request(args.model.stat().st_size, args.tokens, args.n, args.cpus)
    output = boot(args.model, payload, args.cpus)
    print(output, end="")
    if not output.endswith("DONE\n"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
