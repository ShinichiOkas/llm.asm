"""Check the --max-seq hint printed when the attention cache does not fit in VRAM.

Asks for the largest cache (--max-seq 65536 with FP32 KV). If that fits, the GPU is too large
to exercise the hint and the check is skipped. Otherwise the error must name a smaller
--max-seq, and a run with that value must start and generate.

    python3 tests/test_max_seq_hint.py ../../../bin/qwen35 MODEL.gguf --gpu 0 [--ple-gguf PLE.gguf]
"""
import argparse
import re
import subprocess

MAX_SEQ = 65536
HINT = re.compile(rb"--max-seq (\d+) does not fit in free GPU memory\. Try --max-seq (\d+) or lower\.")


def run(executable, model, gpu, max_seq, extra):
    cmd = [executable, "-m", model, "--gpu", str(gpu), "--max-seq", str(max_seq), "--kv-fp32",
           "--no-think", "-p", "Say hi.", "-n", "4", *extra]
    return subprocess.run(cmd, capture_output=True, timeout=600)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("executable")
    ap.add_argument("model")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--ple-gguf")
    args = ap.parse_args()
    extra = ["--ple-gguf", args.ple_gguf] if args.ple_gguf else []

    big = run(args.executable, args.model, args.gpu, MAX_SEQ, extra)
    if big.returncode == 0:
        print(f"SKIP: --max-seq {MAX_SEQ} --kv-fp32 fits on this GPU")
        return
    match = HINT.search(big.stdout + big.stderr)
    if not match or int(match.group(1)) != MAX_SEQ:
        raise SystemExit(f"FAIL: no --max-seq hint in: {(big.stdout + big.stderr).decode(errors='replace')!r}")
    hint = int(match.group(2))
    if not 0 < hint < MAX_SEQ:
        raise SystemExit(f"FAIL: hint {hint} out of range")

    small = run(args.executable, args.model, args.gpu, hint, extra)
    if small.returncode != 0 or not small.stdout.strip():
        raise SystemExit(f"FAIL: --max-seq {hint} did not run (rc {small.returncode})")
    print(f"PASS: --max-seq {MAX_SEQ} -> hint {hint}, which runs")


if __name__ == "__main__":
    main()
