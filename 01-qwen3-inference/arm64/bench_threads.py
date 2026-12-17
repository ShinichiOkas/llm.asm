"""Measure end-to-end Linux worker scaling and verify identical output."""
import argparse
import re
import statistics
import subprocess
import time


def measure(binary, model, threads, count):
    args = [binary, "-m", model, "--tokens", "9707", "-t", str(threads),
            "-n", str(count), "--print-tokens"]
    start = time.perf_counter()
    result = subprocess.run(args, check=True, capture_output=True)
    elapsed = time.perf_counter() - start
    ids = result.stderr.strip()
    if not re.fullmatch(rb"GEN_TOKENS:[0-9]+(,[0-9]+)*", ids):
        raise SystemExit(f"unexpected engine output: {ids[:128]!r}")
    if ids.count(b",") + 1 != count:
        raise SystemExit("early EOS, try a smaller --tokens value")
    return ids, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("model")
    parser.add_argument("--tokens", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    if not 1 <= args.tokens <= 8192 or args.rounds < 1:
        parser.error("require 1..8192 tokens and at least one round")

    samples = {1: [], 2: [], 4: []}
    reference = None
    for i in range(args.rounds + 1):
        for threads in (reversed(samples) if i % 2 else samples):
            ids, seconds = measure(args.binary, args.model, threads, args.tokens)
            if reference is None:
                reference = ids
            if ids != reference:
                raise SystemExit(f"output changed with {threads} threads")
            if i:  # discard one warm-up per setting
                samples[threads].append(seconds)
    for threads, times in samples.items():
        median = statistics.median(times)
        print(f"threads={threads}: {median:.3f} s, {args.tokens/median:.2f} tok/s "
              f"(end-to-end, median of {args.rounds})")


if __name__ == "__main__":
    main()
