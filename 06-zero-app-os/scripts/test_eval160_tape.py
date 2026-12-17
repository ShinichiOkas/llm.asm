#!/usr/bin/env python3
"""Verify full eval160 input tapes and recovery from an overlong shell line."""

import argparse
import subprocess

from smoke_qemu import PROMPT, read_until


PROGRAM = b"""xor eax,eax
cmp r13d,0xa5
jne draw
mov eax,0x00ff00
draw:
mov [r15],eax
xor eax,eax
jmp exit
END
"""


def check_eval(vm, pending, name, command, pixels):
    vm.stdin.write(command + b"\n")
    read_until(vm.stdout, pending, b"EVAL_READY\n")
    vm.stdin.write(PROGRAM)
    out = read_until(vm.stdout, pending, PROMPT)
    result = next(line for line in out.splitlines() if line.startswith(b"EVAL_OK "))
    fields = dict(x.split(b"=") for x in result.split()[1:])
    assert fields[b"frames"] == b"256", (name, result)
    assert int(fields[b"nonbg_last"]) == pixels, (name, result)
    print(f"PASS {name}: {result.decode()}", flush=True)


def check_overlong(vm, pending, full_line):
    vm.stdin.write(full_line + b"xy\x7f\r\nhelp\n")
    read_until(vm.stdout, pending, b"\n")
    diagnostic = read_until(vm.stdout, pending, b"\n")
    assert diagnostic == b"Command line too long.", diagnostic
    read_until(vm.stdout, pending, PROMPT)
    out = read_until(vm.stdout, pending, PROMPT)
    assert b"Commands:" in out.splitlines(), out
    print(f"PASS overlong line and next command: {diagnostic.decode()} Commands:", flush=True)


def check(kernel):
    cmd = [
        "qemu-system-x86_64", "-machine", "pc", "-accel", "tcg", "-cpu", "max",
        "-m", "256M", "-smp", "1", "-vga", "std", "-display", "none",
        "-monitor", "none", "-serial", "stdio", "-nic", "none", "-no-reboot",
        "-kernel", kernel,
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as vm:
        pending = bytearray()
        try:
            read_until(vm.stdout, pending, PROMPT)
            tape = b"00" * 255 + b"a5"
            check_eval(vm, pending, "zero input", b"eval160 256 0 " + b"00" * 256, 0)
            check_eval(vm, pending, "canonical", b"eval160 256 0 " + tape, 1)
            check_eval(vm, pending, "extra space", b"eval160  256 0 " + tape, 1)
            check_eval(vm, pending, "leading zero", b"eval160 0256 0 " + tape, 1)
            full_line = b"eval160  0256  0 ".ljust(1023 - len(tape)) + tape
            check_eval(vm, pending, "exact fit", full_line, 1)
            check_overlong(vm, pending, full_line)
            edited = full_line[:-1] + b"0xy\x08\x7f\x08" + full_line[-1:]
            check_eval(vm, pending, "edited to fit", edited, 1)
            vm.stdin.write(b"halt\n")
            if vm.wait(timeout=5):
                raise RuntimeError("QEMU failed to shut down normally")
        finally:
            if vm.poll() is None:
                vm.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", default="build/zero-app-os.elf")
    check(parser.parse_args().kernel)
