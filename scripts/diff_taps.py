#!/usr/bin/env python3
"""Diff the kernel's per-layer taps (cmdline taps=1, qwen35 kernel only) against reference taps.
usage: diff_taps.py <serial.log> <reference_taps.json> [--tol 5e-3]
reference_taps.json: {"taps": [{"pos": int, "embed": S, "layers": [S x 24], "final_norm": S}, ...]} with
S = {"sum": f, "abs": f, "sq": f, "first8": [f x 8]} (sum, sum|x|, sum x^2 and the first 8 values of the activation
vector at that point, from a float32 reference run over the same token sequence).
asm line: TAP l=<E|F|n> p=<pos> t=<tok> sum=<hex f64 bits> abs=<..> sq=<..> f8=<8 hex f32 bits, comma sep>
Reports, per (pos, layer), max relative error over sum/abs/sq and first8; prints the first (pos, layer) over tol
and a per-layer summary (worst over positions)."""
import argparse
import json
import math
import re
import struct
import sys

f64 = lambda h: struct.unpack("<d", struct.pack("<Q", int(h, 16)))[0]
f32 = lambda h: struct.unpack("<f", struct.pack("<I", int(h, 16)))[0]


def error(actual, expected):
    if len(actual["first8"]) != 8 or len(expected["first8"]) != 8:
        return math.inf
    for stats in (actual, expected):
        values = [stats["sum"], stats["abs"], stats["sq"], *stats["first8"]]
        if not all(math.isfinite(v) for v in values):
            return math.inf
    relative = lambda x, y: abs(x - y) / max(abs(y), 1e-6)
    errors = [relative(actual["abs"], expected["abs"]), relative(actual["sq"], expected["sq"]),
              abs(actual["sum"] - expected["sum"]) / max(expected["abs"], 1e-6)]
    scale = max(abs(v) for v in expected["first8"]) or 1.0
    errors.append(max(abs(x - y) for x, y in zip(actual["first8"], expected["first8"])) / scale)
    return max(errors)


def order(layer):
    return -1 if layer == "E" else (math.inf if layer == "F" else layer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial_log")
    parser.add_argument("reference_taps")
    parser.add_argument("--tol", type=float, default=5e-3)
    args = parser.parse_args()
    if not math.isfinite(args.tol) or args.tol < 0:
        parser.error("--tol must be finite and nonnegative")
    with open(args.serial_log, errors="replace") as f:
        log = f.read().replace("\r", "")
    asm = {}
    pattern = (r"TAP l=(E|F|\d+) p=(\d+) t=(\d+) sum=([0-9a-fA-F]+) "
               r"abs=([0-9a-fA-F]+) sq=([0-9a-fA-F]+) f8=((?:[0-9a-fA-F]{8},){7}[0-9a-fA-F]{8})")
    for match in re.finditer(pattern, log):
        layer = match[1] if match[1] in "EF" else int(match[1])
        asm[(int(match[2]), layer)] = dict(sum=f64(match[4]), abs=f64(match[5]), sq=f64(match[6]),
                                          first8=[f32(h) for h in match[7].split(",")])
    gold = {}
    with open(args.reference_taps) as f:
        reference = json.load(f)["taps"]
    for tap in reference:
        gold[(tap["pos"], "E")] = tap["embed"]
        for i, layer in enumerate(tap["layers"]):
            gold[(tap["pos"], i)] = layer
        if "final_norm" in tap:
            gold[(tap["pos"], "F")] = tap["final_norm"]
    keys = sorted(gold.keys() & asm.keys(), key=lambda k: (k[0], order(k[1])))
    missing = gold.keys() - asm.keys()
    print(f"asm taps {len(asm)}  golden {len(gold)}  common {len(keys)}")
    if missing:
        print(f"missing {len(missing)} reference taps")
    if not gold:
        print("no reference taps to verify")
    first, worst = None, {}
    for key in keys:
        value = error(asm[key], gold[key])
        worst[key[1]] = max(worst.get(key[1], 0), value)
        if value > args.tol and first is None:
            first = (key, value)
    print(f"first over tol {args.tol:g}:", first)
    for layer in sorted(worst, key=order):
        print(f"  layer {layer!s:>2} worst rel err {worst[layer]:.2e}")
    return int(not gold or bool(missing) or first is not None)


if __name__ == "__main__":
    sys.exit(main())
