"""Compare full-vocabulary logits on formatted prompts and requested raw prefixes."""
import argparse
import array
import math
import os
import subprocess
import tempfile
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable")
    p.add_argument("reference")
    p.add_argument("model")
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--prefix", action="append", type=int, default=[], metavar="N",
                   help="also compare the first N IDs of the 835-token input")
    cfg = p.parse_args()
    failures = []
    native = [cfg.executable, "-m", cfg.model, "--gpu", str(cfg.gpu), "--kv-fp16"]
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(cfg.gpu))
    prompt = " List the prime numbers below twenty and explain your method."
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "ids.u32"
        for repeat in (1, 17, 75):
            ids = array.array("I", map(int, subprocess.check_output(
                native + ["--tokenize", "-p", prompt * repeat], timeout=30).split()))
            cases = [("formatted", ids)]
            if repeat == 75:
                for size in cfg.prefix:
                    if not 0 < size < len(ids):
                        p.error(f"--prefix must be between 1 and {len(ids)-1}")
                    cases.append(("prefix", ids[:size]))
            for label, sequence in cases:
                raw_ids = sequence.tobytes()
                path.write_bytes(raw_ids)
                output = subprocess.check_output(native + ["--input-ids", str(path), "--dump-logits"], timeout=90)
                actual = array.array("f", output)
                ref = subprocess.check_output([cfg.reference, cfg.model], input=raw_ids, env=env, timeout=180)
                expected = array.array("f", ref)
                assert actual and len(actual) == len(expected)
                cosine = (sum(x*y for x, y in zip(actual, expected)) /
                          math.sqrt(sum(x*x for x in actual) * sum(y*y for y in expected)))
                print(f"{label}, {len(sequence)} tokens, {len(actual)} logits, cosine {cosine:.8f}", flush=True)
                if not cosine >= 0.998:
                    failures.append((label, len(sequence), cosine))
    assert not failures, failures


if __name__ == "__main__":
    main()
