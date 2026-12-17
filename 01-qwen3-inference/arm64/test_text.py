"""Verify whole-prompt BPE and UTF-8 output against explicit ARM token IDs."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from test_parity import edit, make_model, run, tokens


def encode(spec, text):
    # Independent reference, using the synthetic tokenizer's JSON vocabulary.
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    glyphs = {b: chr(b) for b in bs}
    for b in range(256):
        if b not in glyphs:
            glyphs[b] = chr(256 + len(glyphs) - len(bs))
    parts = [glyphs[b] for b in text.encode()]
    ranks = {tuple(m.split()): i for i, m in enumerate(spec["merges"])}
    while True:
        candidates = ((ranks[p], i) for i, p in enumerate(zip(parts, parts[1:])) if p in ranks)
        best = min(candidates, default=None)
        if best is None:
            return [spec["vocab"][p] for p in parts]
        i = best[1]
        parts[i:i+2] = [parts[i] + parts[i+1]]


def check(arm, directory):
    model = make_model(directory, "tiny")
    spec = json.loads((directory / "tiny/tokenizer.json").read_text())["model"]
    probe = [*arm[:-1], Path(arm[-1]).with_name("test_logits")]
    for prompt in ("Hello, world!", "Привет! 猫 😀", "assistant user\n\n" * 4):
        for raw in (False, True):
            ids = encode(spec, prompt)
            if not raw:
                ids = [151644, 872, 198, *ids, 151645, 198, 151644, 77091, 198,
                       151667, 271, 151668, 271]
            ref = run(probe, model, ",".join(map(str, ids)), 1)
            ref.check_returncode()
            args = ["-m", model, "-p", prompt, "-n", "1"]
            if raw:
                args.append("--raw")
            got = subprocess.run([*probe, *args], capture_output=True, check=True, timeout=60)
            assert len(got.stdout) == 151936 * 4 and got.stdout == ref.stdout

    # Place a UTF-8 piece at the generated ID, which is empty in this fixture.
    tid = tokens(arm, model, "0", 1)[0]
    with model.open("r+b") as f:
        f.seek(64)
        base, = struct.unpack("<Q", f.read(8))
        f.seek(base)
        b2t, offsets, raw, _ = struct.unpack("<4Q", f.read(32))
        f.seek(base + offsets)
        f.write(b"\0\0\0\0" * (tid + 1))
        f.write(struct.pack("<I", 3) * (151936 - tid))
        f.seek(base + raw)
        f.write("猫".encode())
    args = [*arm, "-m", model, "-n", "1", "--raw", "-p"]
    output = subprocess.run([*args, "!"], check=True, capture_output=True, timeout=60)
    assert output.stdout == "猫\n".encode() and not output.stderr
    for extra in ([""], ["!" * 8193], ["!", "--tokens", "0"], ["!", "--raw"]):
        assert subprocess.run([*args, *extra], capture_output=True, timeout=10).returncode == 2
    edit(model, base + b2t + ord("!") * 4, 151936)
    assert subprocess.run([*args, "!"], capture_output=True, timeout=10).returncode == 2
    print("PASS raw and chat prompts, UTF-8, bounds and invalid byte ID")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(sys.argv[1:], Path(tmp))
