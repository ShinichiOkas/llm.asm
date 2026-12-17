"""Compare QEMU virt against the Phase 1 ARM64 executable on Linux."""
from pathlib import Path
import os
import platform
import shutil
import subprocess
import sys
import tempfile

from run import KERNEL, MODEL_LIMIT, boot, request

PHASE1 = Path("01-qwen3-inference/arm64")
sys.path.insert(0, str(PHASE1.resolve()))
from test_parity import HD128_REFERENCE, REFERENCE, edit, make_model, tokens

LINUX = [] if platform.machine() == "aarch64" else ["qemu-aarch64", "-cpu", "cortex-a72"]
LINUX.append(PHASE1 / "build/asm-llm")


def compare(model, prompt, count=8, expected=None):
    ids = tokens(LINUX, model, prompt, count, None if expected is None else len(expected))
    if expected is not None and ids != expected:
        raise AssertionError((model, prompt, ids, expected))
    for cpus in (1, 2):
        payload = request(model.stat().st_size, prompt, count, cpus)
        output = boot(model, payload, cpus)
        lines = ["ARM64 EL1 Q8_0"]
        if cpus == 2:
            lines.append("CPU1 MATMUL")
        lines.extend(["GEN_TOKENS:" + ",".join(map(str, ids)), "DONE"])
        if output.splitlines() != lines:
            raise AssertionError((model, cpus, prompt[:40], lines, output))
    print("PASS", model.name, "1/2 vCPUs", len(prompt.split(",")), "input IDs ->", ids)


def reject(model, payload, reason):
    output = boot(model, payload, 1)
    if (reason not in output or not output.endswith("FAILED\n")
            or "GEN_TOKENS:" in output or "FAULT" in output):
        raise AssertionError((model, reason, output))


def check(tmp):
    tiny = make_model(tmp, "tiny")
    # Exercise the wait after a successful CPU_ON, not a missing vCPU.
    payload = request(tiny.stat().st_size, "1,2", 1, 2)
    for name in ("stalled.elf", "zero-stalled.elf"):
        output = boot(tiny, payload, 2, timeout=10, kernel=KERNEL.with_name(name))
        if output.splitlines() != ["ARM64 EL1 Q8_0", "CPU1 PARKED",
                                   "error: invalid boot request or CPU unavailable", "FAILED"]:
            raise AssertionError((name, "worker startup timeout", output))
    output = boot(tiny, payload, 2, timeout=10, kernel=KERNEL.with_name("zero.elf"))
    if output.splitlines() != ["ARM64 EL1 Q8_0", "CPU1 MATMUL",
                               f"GEN_TOKENS:{REFERENCE['1,2'][0]}", "DONE"]:
        raise AssertionError(("zero-frequency worker", output))
    print("PASS bounded CPU1 startup with and without CNTFRQ_EL0")

    fault = KERNEL.with_name("fault.elf")
    symbols = subprocess.check_output([os.environ.get("NM", "nm"), fault], text=True)
    pc = next(int(row.split()[0], 16) for row in symbols.splitlines()
              if row.endswith(" __wrap_kernel_main"))
    output = boot(tiny, request(tiny.stat().st_size, "1", 1, 1), 1, timeout=10, kernel=fault)
    if output != f"FAULT ESR=0x00000000f200abcd ELR=0x{pc:016x}\nFAILED\n":
        raise AssertionError(("BRK syndrome and address", output))
    print("PASS BRK syndrome and linked fault PC in hex")

    wide = make_model(tmp, "hd128")
    for model, cases in ((tiny, REFERENCE), (wide, HD128_REFERENCE)):
        for prompt, expected in cases.items():
            compare(model, prompt, expected=expected)

    # Also exercise v1 FP32 scales and the separate output matrix.
    hf = tmp / "untied"
    v1 = tmp / "untied-fp32.asmbin"
    subprocess.run([sys.executable, "scripts/make_synth_hf.py", "--out", hf,
                    "--shape", "tiny", "--untied"], check=True)
    subprocess.run([sys.executable, "scripts/export_weights.py", "--model-dir", hf,
                    "--scale-dtype", "fp32", "--out", v1], check=True)
    compare(v1, "23,42,151935,7,9")

    edited = tmp / "edited.asmbin"
    size = tiny.stat().st_size
    ids = REFERENCE["1,2"]
    for offset, index in ((48, 0), (52, 2)):
        shutil.copyfile(tiny, edited)
        edit(edited, offset, ids[index])
        compare(edited, "1,2", expected=ids[:index])
    shutil.copyfile(tiny, edited)
    edit(edited, 36, 9)
    compare(edited, "1,2", expected=ids)
    reject(edited, request(size, "1,2", 9, 1), "context outside")
    reject(tiny, request(size, "151936", 1, 1), "token or context")
    reject(tiny, request(size, "0", 0, 1), "invalid token CSV")
    reject(tiny, request(size, "0", 8193, 1), "invalid token CSV")
    reject(tiny, request(size, "1,,2", 1, 1), "invalid token CSV")
    reject(tiny, request(size, "1", 1, 2), "CPU unavailable")
    reject(tiny, request(MODEL_LIMIT + 1, "0", 1, 1), "invalid boot request")
    reject(tiny, request(size, "", 1, 1)[:16] + b"1" * 65520, "invalid boot request")
    edit(edited, 80, size, "Q")
    reject(edited, request(size, "0", 1, 1), "invalid tensor range")
    with edited.open("r+b") as dst:
        dst.truncate(128)
    reject(edited, request(128, "0", 1, 1), "shorter than its header")
    reject(edited, request(127, "0", 1, 1), "shorter than the 128-byte")
    # 8192 positions x 2 layers x 1024 KV entries x 2 caches x 4 bytes
    # need 128 MiB before scratch buffers. The arena only has 122 MiB.
    edit(wide, 36, 8192)
    reject(wide, request(wide.stat().st_size, "0", 8192, 1), "failed to load")
    print("PASS boot request, CPU, model, token, context and arena bounds")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check(Path(directory))
