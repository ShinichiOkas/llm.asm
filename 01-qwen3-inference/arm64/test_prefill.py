"""Compare complete prefill logits and subsequent token IDs for every tail."""
from pathlib import Path
import sys
import tempfile

from test_parity import make_model, run, tokens


def check(runner, serial, tiled, tmp):
    for shape in ("tiny", "hd128"):
        model = make_model(tmp, shape)
        for length in (1, 2, 3, 4, 5, 6, 7, 8, 17, 65):
            prompt = ",".join(str(i * 37 + 1) for i in range(length))
            results = []
            for directory in (serial, tiled):
                probe = run([*runner, directory / "test_logits"], model, prompt, 1)
                probe.check_returncode()
                assert len(probe.stdout) == 151936 * 4
                ids = tokens([*runner, directory / "asm-llm"], model, prompt, 3)
                results.append((probe.stdout, ids))
            assert results[0] == results[1], (shape, length)
        print("PASS", shape, "serial vs tiled logits and decode, all four tails")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(sys.argv[1:-2], Path(sys.argv[-2]), Path(sys.argv[-1]), Path(tmp))
