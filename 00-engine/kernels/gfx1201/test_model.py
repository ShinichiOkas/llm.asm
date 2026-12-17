"""Compare greedy Qwen3-0.6B token IDs on gfx1201 with the shared GGUF reference."""

import argparse
from pathlib import Path
import subprocess
import sys


def token_ids(output, prefix, expected):
    rows = [line[len(prefix):] for line in output.splitlines() if line.startswith(prefix)]
    if len(rows) != 1 or len(rows[0].split()) != expected:
        raise SystemExit(f"Expected one {prefix} line with {expected} IDs\n{output}")
    return list(map(int, rows[0].split()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("model", type=Path)
    parser.add_argument("--gpu", type=int, choices=range(64), required=True)
    parser.add_argument("--long", action="store_true")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error("set MODEL to a Qwen3-0.6B GGUF file")

    if args.long:
        prompt = ["-p", "The quick brown fox jumps over the lazy dog. " * 100]
        n_in, n_out = 1013, 16
    else:
        prompt = ["--raw", "-p", "The capital of France is"]
        n_in, n_out = 5, 32

    cmd = [args.engine, "--gpu", str(args.gpu), "-m", args.model, "--tokens", "-n", str(n_out)]
    run = subprocess.run(cmd + prompt, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors="replace", timeout=120)
    if run.returncode:
        raise SystemExit(f"Engine exited with {run.returncode}\n{run.stdout}")
    tokens = token_ids(run.stdout, "Prompt token IDs:", n_in)
    got = token_ids(run.stdout, "Gen token IDs:", n_out)
    ref = Path(__file__).resolve().parents[1] / "gfx1032/tools/qwen3_ref.py"
    output = subprocess.check_output([sys.executable, ref, args.model, ",".join(map(str, tokens)),
                                      str(n_out), "--cache"], text=True)
    expected = token_ids(output, "ref ids:", n_out)
    if got != expected:
        raise SystemExit(f"Token mismatch\nGPU {got}\n{output}")
    print(f"[PASS] {args.model.name} after {n_in} input tokens, {n_out}/{n_out} greedy IDs match NumPy")


if __name__ == "__main__":
    main()
