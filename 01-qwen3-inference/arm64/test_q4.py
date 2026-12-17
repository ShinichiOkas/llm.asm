"""ARM64 Qwen3 .asmbin v4 token, logits and bounds checks."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from test_parity import check_logits, compare, edit, reject, tokens


def check(arm, tmp, smoke):
    # K=192 exercises the four-block loop and its two-block tail together.
    hf = tmp / "q4"
    subprocess.run([sys.executable, "scripts/make_synth_hf.py", "--out", hf,
                    "--shape", "q4test"], check=True)

    def export(name, *options):
        model = tmp / (name + ".asmbin")
        subprocess.run([sys.executable, "scripts/export_weights.py", "--model-dir", hf,
                        "--out", model, "--q4-search", "none", *options], check=True)
        if not smoke:
            check_logits(arm, model, tmp)
            compare(arm, model, "1,2,3,7", 5)
        return model

    full = export("all", "--quant", "q4_0", "--embed-quant", "q4_0")
    if smoke:
        # Recorded on Linux AArch64 with the same fixture as the x86 parity run.
        ids = tokens(arm, full, "1,2,3,7", 5)
        if ids != [25020, 87217, 141376, 84391, 7462]:
            raise AssertionError(ids)
        edit(full, 120, 128)
        reject(arm, full)
        print("PASS Q4_0 embeddings, projections and invalid mask")
        return
    edit(full, 120, 0)  # legacy mask
    check_logits(arm, full, tmp)
    with full.open("rb") as f:
        header = f.read(128)
    stride = struct.unpack_from("<Q", header, 88)[0]
    for off, value, fmt in ((60, 31 | 32, "I"), (60, 31 & ~4, "I"), (60, 7, "I"),
                            (60, 30, "I"), (120, 1, "I"), (120, 16, "I"),
                            (120, 128, "I"), (88, stride - 64, "Q"),
                            (12, 160, "I"), (72, full.stat().st_size - 64, "Q")):
        edit(full, off, value, fmt)
        reject(arm, full)
        with full.open("r+b") as f:
            f.write(header)
    export("embed", "--embed-quant", "q4_0")
    export("mixed", "--quant", "q4_0", "--q8-keep", "qkv,down")
    hf = tmp / "untied"
    subprocess.run([sys.executable, "scripts/make_synth_hf.py", "--out", hf,
                    "--shape", "tiny", "--untied"], check=True)
    untied = export("untied", "--quant", "q4_0", "--q8-keep", "o,down")
    with untied.open("rb") as f:
        flags = struct.unpack_from("<I", f.read(64), 60)[0]
    edit(untied, 60, flags | 16)  # separate LM head cannot use Q4 embedding
    reject(arm, untied)
    print("PASS Q4_0 masks, FP16 scales, widths and tensor bounds")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        smoke = sys.argv[1:2] == ["--smoke"]
        check(sys.argv[2:] if smoke else sys.argv[1:], Path(tmp), smoke)
