"""RTX 3090 dense linear-weight sweep. All rates and latencies are estimates."""
import argparse
from math import isfinite

from quant import FORMATS

MODEL_BILLIONS = (0.6, 1.7, 4, 8, 14, 32, 35)


def ceildiv(n, d):
    return (n + d - 1) // d


def occupancy(threads, regs, smem):
    """SM86 with maximum SMEM carveout and 1 KiB driver reservation per CTA."""
    if not 1 <= threads <= 1024 or not 1 <= regs <= 255 or not 0 <= smem <= 99*1024:
        raise ValueError("threads must be 1..1024, registers 1..255, SMEM 0..101376 bytes")
    warps = ceildiv(threads, 32)
    alloc = ceildiv(regs * 32, 256) * 256
    if alloc * ceildiv(warps, 4) * 4 > 65536:
        raise ValueError("CTA cannot fit its register allocation on SM86")
    limits = {"CTA slots": 16, "warp slots": 48 // warps,
              "registers": ((16384 // alloc) * 4) // warps,
              "SMEM": (100*1024) // (ceildiv(smem + 1024, 128) * 128)}
    blocks = min(limits.values())
    return blocks, blocks * warps, "+".join(k for k, v in limits.items() if v == blocks)


def estimate(params, fmt, tokens, tile, warps, saturation, dram_gbps, l2_tbps,
             tops, repeat_hit):
    if min(params, tokens, tile, warps, saturation) < 1:
        raise ValueError("work size, tile width and warp counts must be positive")
    if not all(isfinite(v) and v > 0 for v in (dram_gbps, l2_tbps, tops)):
        raise ValueError("bandwidth and compute rates must be positive and finite")
    if repeat_hit is not None and not 0 <= repeat_hit <= 1:
        raise ValueError("repeat hit fraction must be in [0,1]")
    block, size = FORMATS[fmt]
    weights = ceildiv(params, block) * size
    passes = ceildiv(tokens, tile)
    # Cold first pass. Default repeat policy is sequential whole-model scans.
    hit = float(weights <= 6*1024**2) if repeat_hit is None else repeat_hit
    l2_bytes = weights * passes
    dram_bytes = weights * (1 + (passes - 1) * (1-hit))
    utilization = min(1, warps / saturation)
    # A partially occupied final tensor tile still issues all 8 output columns.
    scheduled_ops = 2 * params * tile * passes
    ms = {"DRAM": dram_bytes / (utilization * dram_gbps * 1e6),
          "L2": l2_bytes / (utilization * l2_tbps * 1e9),
          "math": scheduled_ops / (utilization * tops * 1e9)}
    return weights, max(ms, key=ms.get), ms


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--billions", nargs="+", type=float, default=MODEL_BILLIONS)
    p.add_argument("--format", choices=FORMATS, default="Q3_K")
    p.add_argument("--mode", choices=("gemv", "gemm"), default="gemv")
    p.add_argument("--tokens", type=int, default=1, help="tokens in one forward")
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--registers", type=int, help="registers per thread; default matches selected tile")
    p.add_argument("--smem", type=int, default=0, help="application shared bytes per CTA")
    p.add_argument("--saturation-warps", type=int, default=16,
                   help="assumed active warps/SM needed for specified peak rates")
    p.add_argument("--dram-gbps", type=float, default=936, help="decimal GB/s")
    p.add_argument("--l2-tbps", type=float, default=3, help="assumed decimal TB/s")
    p.add_argument("--tops", type=float, help="effective math ceiling in 10^12 scalar ops/s")
    p.add_argument("--repeat-hit", type=float, help="assumed L2 hit fraction on repeated scans")
    a = p.parse_args()
    tile = 8 if a.mode == "gemm" else 1
    regs = (56 if a.format == "IQ4_XS" else (52 if tile == 8 else 47))
    if a.registers is not None:
        regs = a.registers
    # Assumed DP4A issue rate of 32 lane instructions/SM/cycle, 8 ops each.
    tops = a.tops if a.tops is not None else (71 if tile == 8 else 82*32*1.695*8/1000)
    try:
        blocks, warps, limit = occupancy(a.threads, regs, a.smem)
        print(f"{a.format} {a.mode} tokens={a.tokens} registers={regs} SMEM={a.smem} B/CTA")
        print(f"{blocks} CTAs/SM, {warps}/48 warps ({warps/48:.1%}), limited by {limit}")
        print("params(B)  weight(GiB)   DRAM ms     L2 ms   math ms  forward ms  limit")
        for b in a.billions:
            if not isfinite(b) or b <= 0:
                raise ValueError("model sizes must be positive and finite")
            weights, roof, ms = estimate(round(b*1e9), a.format, a.tokens, tile, warps,
                                         a.saturation_warps, a.dram_gbps, a.l2_tbps, tops,
                                         a.repeat_hit)
            cap = "  exceeds 24 GiB" if weights > 24*1024**3 else ""
            print(f"{b:9g}  {weights/1024**3:11.3f}  {ms['DRAM']:8.3f}  {ms['L2']:8.3f}"
                  f"  {ms['math']:8.3f}  {ms[roof]:10.3f}  {roof}{cap}")
    except ValueError as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
