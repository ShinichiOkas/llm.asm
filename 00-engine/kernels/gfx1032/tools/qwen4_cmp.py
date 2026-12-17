#!/usr/bin/env python3
"""Compare a Q4DBG run (q4dbg.bin) with tools/qwen4_ref.py --dump output.

  tools/qwen4_cmp.py q4dbg.bin DUMPDIR

q4dbg.bin holds one record per decode step: for each of the 40 layers, res
(f32[8192]) then 1024 floats whose first 8 are the expert ids (u32) and
[64:73] the routing weights. The first record is compared with DUMPDIR's
res00.npy .. res39.npy and sel00.npy .. sel39.npy (the reference's first step).
"""
import os
import sys

import numpy as np

NL, HCD, PAD = 40, 8192, 8192


def main():
    raw = np.fromfile(sys.argv[1], dtype=np.float32)
    rec = NL * (HCD + PAD)
    print(f"{raw.size // rec} step record(s)")
    r = raw[:rec].reshape(NL, HCD + PAD)
    for l in range(NL):
        g = r[l, :HCD]
        ids = r[l, HCD:HCD + 8].view(np.uint32)
        f = os.path.join(sys.argv[2], f"res{l:02d}.npy")
        if not os.path.exists(f):
            break
        ref = np.load(f)
        rel = np.linalg.norm(g - ref) / max(np.linalg.norm(ref), 1e-30)
        sel = np.load(os.path.join(sys.argv[2], f"sel{l:02d}.npy"))
        same = len(set(ids.tolist()) & set(np.asarray(sel).ravel().tolist()))
        ext = r[l, HCD:]
        parts = []
        for nm, a, b in (("oa", 1024, 3072), ("xf", 3072, 5120), ("of", 5120, 7168), ("ia", 7424, 7428)):
            fp = os.path.join(sys.argv[2], f"{nm}{l:02d}.npy")
            if os.path.exists(fp):
                rr = np.load(fp).ravel()
                gg = ext[a:b] / (4.0 if nm == "ia" else 1.0)
                parts.append(f"{nm} {np.linalg.norm(gg - rr) / max(np.linalg.norm(rr), 1e-30):.1e}")
        print(f"layer {l:2d}: res {rel:.2e}  |ref| {np.linalg.norm(ref):8.3f}  experts {same}/8  "
              + "  ".join(parts) + f"  nan {int(np.isnan(g).sum())}")


if __name__ == "__main__":
    main()
