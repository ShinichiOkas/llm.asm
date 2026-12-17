"""Summarize the binary stderr stream of a PROFILE_QMD benchmark build."""
import argparse
import collections
import struct
import subprocess
from pathlib import Path


def stage(name):
    if name.startswith("shared/"):
        return "Shared expert"
    if name.startswith("k_moe_grouped_q4"):
        return "Grouped Q4_K Gate and Up"
    if name.startswith("k_moe_grouped_q5"):
        return "Grouped Q5_K Down"
    if name.startswith("k_moe_bucket"):
        return "Expert bucketing"
    if name == "k_moe_scatter_add":
        return "Expert scatter and residual"
    if name.startswith(("k_gemm_f32", "k_gemv_f32", "k_moe_router")):
        return "Router projection and top-k"
    if name.startswith(("k_attn_gate", "k_qk_norm", "k_flash")):
        return "Full attention and KV"
    if name.startswith("k_delta"):
        return "DeltaNet recurrence and gates"
    if name.startswith("k_conv4"):
        return "Conv4 and Q/K normalization"
    if name.startswith(("k_gemm", "k_quant_q8", "k_gemv_q8")):
        return "Dense Q8 projections and packing"
    if name.startswith(("k_embed", "k_rmsnorm", "k_swiglu", "k_vec_add")):
        return "Embedding, norms and elementwise"
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("trace", type=Path)
    parser.add_argument("--stages", action="store_true", help="sum kernel times by operation")
    args = parser.parse_args()
    symbols = {int(row[0], 16): row[2] for line in
               subprocess.check_output(["nm", args.binary], text=True).splitlines()
               if len(row := line.split()) == 3 and row[2].startswith("k_")
               and "." not in row[2]}
    chunks = []
    records = list(struct.iter_unpack("<IIQ", args.trace.read_bytes()))
    tagged = any(address >> 31 for address, _, _ in records)
    in_shared = False
    previous = 0
    for address, _, end in records:
        name = symbols[address & 0x7fffffff]
        if name in {"k_rmsnorm_256", "k_profile_marker"}:
            in_shared = False
        # Wave 2 dispatched the shared expert after the routed residual.
        if address >> 31 or (args.stages and not tagged and in_shared):
            name = "shared/" + name
        if name == "k_moe_scatter_add":
            in_shared = True
        if name == "k_profile_marker":
            chunks.append(collections.Counter())
        else:
            assert end >= previous
            chunks[-1][stage(name) if args.stages else name] += end - previous
        previous = end
    for index, totals in enumerate(chunks):
        print(f"Chunk {index + 1}, GPU duration {sum(totals.values()) / 1e6:.3f} ms")
        for name, ns in totals.most_common():
            print(f"{name:36} {ns / 1e6:9.3f}")


if __name__ == "__main__":
    main()
