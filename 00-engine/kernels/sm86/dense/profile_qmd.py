"""Summarize the per-QMD completion records from a PROFILE_QMD build."""
import argparse
import collections
import statistics
import struct
import subprocess
from pathlib import Path


def summarize(symbol_file, trace, layers):
    names = {}
    for line in subprocess.check_output(["nm", "-n", symbol_file], text=True).splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[1] == "R" and fields[2].startswith("k_"):
            names[int(fields[0], 16)] = fields[2]
    graphs = []
    previous = None
    for symbol, _, stamp in struct.iter_unpack("<IIQ", trace.read_bytes()):
        if not stamp or (previous is not None and stamp < previous):
            raise ValueError("incomplete or unordered QMD timestamps")
        name = names[symbol]
        if name.startswith("k_embed"):
            graphs.append(collections.Counter())
            norms = 0
            attention = swiglu = False
            previous = stamp
            continue
        if previous is None:
            raise ValueError("trace starts after the embedding QMD")
        if "rmsnorm" in name:
            norms += 1
            stage = "RMSNorm"
            attention = swiglu = False
        elif "argmax" in name or "sample_candidates" in name:
            stage = "Select token"
        elif norms > 2 * layers:
            stage = "LM head"
        elif "rope" in name or "gqa" in name:
            stage = "Attention and RoPE"
            attention = True
        elif "quant" in name or "pack_f16" in name:
            stage = "Activation packing"
        elif norms % 2:
            stage = "O projection" if attention else "Q, K and V"
        elif swiglu:
            stage = "Down projection"
        else:
            stage = "Gate, Up and SwiGLU"
            swiglu = "swiglu" in name
        graphs[-1][stage] += (stamp - previous) / 1e6
        previous = stamp
    if not graphs:
        raise ValueError("empty trace")
    return {stage: statistics.mean(graph[stage] for graph in graphs)
            for stage in dict.fromkeys(stage for graph in graphs for stage in graph)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object", type=Path, help="matching kernels_sm86.o")
    parser.add_argument("trace", type=Path, help="binary records written to fd 3")
    parser.add_argument("--layers", required=True, type=int)
    args = parser.parse_args()
    for name, milliseconds in summarize(args.object, args.trace, args.layers).items():
        print(f"{name:24s} {milliseconds:8.3f} ms")
