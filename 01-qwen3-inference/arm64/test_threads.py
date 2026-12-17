"""Exercise the Linux worker pool using the same fixtures as test_parity."""
from pathlib import Path
import subprocess
import sys
import tempfile

from test_parity import HD128_REFERENCE, REFERENCE, make_model, reject, run, tokens


def check(arm, directory):
    probe = [*arm[:-1], Path(arm[-1]).with_name("test_logits")]
    for shape, references in (("tiny", REFERENCE), ("hd128", HD128_REFERENCE)):
        model = make_model(directory, shape)
        if shape == "tiny":
            for value in ("0", "17", "-1", "3a", "4294967297", ""):
                reject([*arm, "-t", value], model)
            reject([*arm, "-t", "1", "-t", "2"], model)
            reject([*arm, "-t"], model)
        prompt, expected = next(iter(references.items()))
        reference = run(probe, model, prompt, 1)
        reference.check_returncode()
        assert len(reference.stdout) == 151936 * 4
        for n in ("1", "2", "3", "4", "16"):
            # Three threads force a remainder. Sixteen exercise serial
            # fallback on small projections and oversubscription on CI.
            got = run([*probe, "-t", n], model, prompt, 1)
            got.check_returncode()
            assert got.stdout == reference.stdout, (shape, n)
            assert tokens([*arm, "-t", n], model, prompt, len(expected)) == expected
        print("PASS", shape, "1/2/3/4/16 threads, exact logits and token IDs")

    fp32 = directory / "fp32.asmbin"
    subprocess.run([sys.executable, "scripts/export_weights.py", "--model-dir",
                    directory / "tiny", "--scale-dtype", "fp32", "--out", fp32], check=True)
    for n in ("1", "3"):
        result = run([*probe, "-t", n], fp32, "1,2", 1)
        result.check_returncode()
        if n == "1":
            baseline = result.stdout
        else:
            assert len(baseline) == 151936 * 4 and result.stdout == baseline
    print("PASS FP32 scales")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(sys.argv[1:], Path(tmp))
