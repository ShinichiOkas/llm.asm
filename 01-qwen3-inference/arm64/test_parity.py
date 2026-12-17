"""Check Qwen3 token IDs against live or recorded x86-64 results."""
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

FIXTURES = Path("build/export-test")
X86 = ["build/asm-llm", "-t", "1"]

# Single-threaded x86-64 results for the default-seed BF16 fixtures.
# Check these against a live x86-64 run in CI and reuse them on the Pi.
REFERENCE = {
    "1,2": [83171, 83171, 115621, 115621, 115621, 70712, 112405, 112405],
    "0": [132502, 78881, 78881, 77219, 65799, 67888, 77219, 52031],
    "23,42,151935,7,9": [19850, 39906, 147983, 136155, 80821, 9203, 75346, 43952],
    ",".join(map(str, range(40))): [44364, 113223, 104104, 12523, 80071, 114607, 32937, 24807],
    ",".join(map(str, range(257))): [125765, 46477, 99054, 54238, 26484, 94519, 128254, 149321],
}

HD128_REFERENCE = {
    ",".join(map(str, range(32))): [90036, 53980, 139699, 25425, 78681, 106877, 23653, 128402],
    ",".join(map(str, range(65))): [65410, 82263, 80479, 55871, 135950, 12815, 138415, 135211],
}


def run(command, model, prompt, count):
    return subprocess.run(
        [*command, "-m", model, "--tokens", prompt, "-n", str(count), "--print-tokens"],
        capture_output=True, timeout=60,
    )


def tokens(command, model, prompt, count, expected_length=None):
    result = run(command, model, prompt, count)
    lines = re.findall(rb"^GEN_TOKENS:(.*)$", result.stderr, re.M)
    length = count if expected_length is None else expected_length
    if result.returncode or len(lines) != 1 or not re.fullmatch(rb"(?:\d+(?:,\d+)*)?", lines[0]):
        raise AssertionError((command, model, result.returncode, result.stderr[-500:]))
    ids = list(map(int, lines[0].split(b","))) if lines[0] else []
    if len(ids) != length:
        raise AssertionError((command, model, prompt, ids, length))
    return ids


def compare(arm, model, prompt="1,2", count=8, expected_length=None):
    ref = tokens(X86, model, prompt, count, expected_length)
    got = tokens(arm, model, prompt, count, expected_length)
    if got != ref:
        raise AssertionError((model, prompt, ref, got))
    print("PASS", model.name, prompt, got)
    return ref


def reject(arm, model, prompt="1,2", count=1):
    result = run(arm, model, prompt, count)
    if (result.returncode != 2 or b"GEN_TOKENS:" in result.stderr
            or not result.stderr.startswith((b"error:", b"usage:"))):
        raise AssertionError((model, prompt[:32], count, result.returncode, result.stderr[-500:]))


def edit(path, offset, value, fmt="I"):
    with path.open("r+b") as output:
        output.seek(offset)
        output.write(struct.pack("<" + fmt, value))


def make_model(tmp, shape):
    hf = tmp / shape
    model = tmp / (shape + ".asmbin")
    subprocess.run([sys.executable, "scripts/make_synth_hf.py", "--out", hf,
                    "--shape", shape], check=True)
    subprocess.run([sys.executable, "scripts/export_weights.py", "--model-dir", hf,
                    "--scale-dtype", "fp16", "--out", model], check=True)
    return model


def check_logits(arm, model, tmp):
    # Cover complete eight-lane softmax groups and a scalar tail.
    prompt = ",".join(map(str, range(17)))
    reference = tmp / "logits.f32"
    reference.unlink(missing_ok=True)
    ref = run([*X86, "--dump-logits", reference], model, prompt, 1)
    ref.check_returncode()
    expected = reference.read_bytes()
    probe = [*arm[:-1], Path(arm[-1]).with_name("test_logits")]
    got = run(probe, model, prompt, 1)
    got.check_returncode()
    if len(expected) != 151936 * 4 or got.stdout != expected:
        raise AssertionError(("prefill logits", model, len(expected), len(got.stdout)))
    print("PASS", model.name, "151936 bit-exact prefill logits")


def check_argmax(arm, tmp, base, *, live):
    # The tiny model ties its FP16-scale embedding to the output head.
    # Only change rows outside the prompt so prefill is unaffected.
    model = tmp / "argmax.asmbin"
    with base.open("rb") as source:
        header = source.read(128)
    dim = struct.unpack_from("<I", header, 8)[0]
    vocab = struct.unpack_from("<I", header, 32)[0]
    embed = struct.unpack_from("<Q", header, 72)[0]
    stride = dim + dim // 16
    # A trailing NaN cannot win. If the initial best is NaN, no
    # comparison is ordered and the first index survives on x86-64.
    for row, expected in ((vocab - 1, REFERENCE["1,2"][0]), (0, 0)):
        shutil.copyfile(base, model)
        edit(model, embed + row * stride + dim, 0x7e00, "H")  # FP16 quiet NaN
        for command in (X86, arm) if live else (arm,):
            got = tokens(command, model, "1,2", 1)
            if got != [expected]:
                raise AssertionError(("argmax NaN", command, row, expected, got))
    print("PASS argmax with trailing and leading NaN logits")


def check_references(arm, tmp, base, *, live):
    check_argmax(arm, tmp, base, live=live)
    wide = make_model(tmp, "hd128")
    # Verify the exported Q/KV head counts and head width before decoding.
    with wide.open("rb") as source:
        geometry = struct.unpack_from("<III", source.read(32), 20)
    if geometry != (16, 8, 128):
        raise AssertionError((wide, geometry))

    if live:
        for model in (wide, FIXTURES / "new-fp32.asmbin", FIXTURES / "s4a.asmbin"):
            check_logits(arm, model, tmp)

    prompts = total = 0
    for model, cases in ((base, REFERENCE), (wide, HD128_REFERENCE)):
        for prompt, expected in cases.items():
            if live:
                got = compare(arm, model, prompt, len(expected))
            else:
                got = tokens(arm, model, prompt, len(expected))
            if got != expected:
                raise AssertionError((model, prompt, expected, got))
            prompts += 1
            total += len(got)
    print(f"PASS {prompts} prompts / {total} token IDs")


def smoke(arm, tmp):
    base = make_model(tmp, "tiny")
    check_bounds(arm, base, tmp)
    check_references(arm, tmp, base, live=False)


def check(arm, tmp):
    base = FIXTURES / "new-fp16.asmbin"
    check_references(arm, tmp, base, live=True)

    for name in ("new-fp32", "s4a", "untied"):
        model = FIXTURES / (name + ".asmbin")
        for prompt in ("1,2", "0", "23,42,151935,7,9"):
            compare(arm, model, prompt)

    variant = tmp / "v2-no-flag.asmbin"
    shutil.copyfile(base, variant)
    edit(variant, 60, 3)  # v2 still implies FP16
    compare(arm, variant)
    variant = tmp / "v1-with-fp16.asmbin"
    shutil.copyfile(base, variant)
    edit(variant, 4, 1)
    compare(arm, variant)

    # Force EOS at the first prediction. Only this case permits zero tokens.
    variant = tmp / "eos.asmbin"
    shutil.copyfile(base, variant)
    first = tokens(X86, base, "1,2", 1)[0]
    edit(variant, 48, first)
    compare(arm, variant, expected_length=0)

    check_bounds(arm, base, tmp)


def check_bounds(arm, base, tmp):
    """Run the same input and loader checks on the Pi and in cross CI."""
    for bad in ("", "1,", ",1", "1,,2", "-1", "3x", "151936", "4294967296",
                "18446744073709551616", "1," * 8192 + "1"):
        reject(arm, base, bad)
    for bad in (0, -1, 8193, 4294967297, "1x"):
        reject(arm, base, count=bad)
    print("PASS prompt and generation bounds")

    model = tmp / "edited.asmbin"
    shutil.copyfile(base, model)
    with model.open("rb") as source:
        header = source.read(128)
    # The final prediction needs no extra KV slot. Exercise the last
    # valid position and reject one extra token before printing any IDs.
    prompt = max(REFERENCE, key=lambda text: text.count(","))
    expected = REFERENCE[prompt]
    limit = prompt.count(",") + len(expected)
    edit(model, 36, limit)
    got = tokens(arm, model, prompt, len(expected))
    if got != expected:
        raise AssertionError(("exact context", limit, expected, got))
    reject(arm, model, prompt, len(expected) + 1)
    with model.open("r+b") as output:
        output.write(header)
    print("PASS exact context and one-token overflow")

    # Stop before either EOS, including when the first token was emitted.
    for field, index in ((48, 0), (52, 2)):
        expected = REFERENCE["1,2"]
        edit(model, field, expected[index])
        got = tokens(arm, model, "1,2", 8, expected_length=index)
        if got != expected[:index]:
            raise AssertionError((field, got))
        with model.open("r+b") as output:
            output.write(header)
    print("PASS both EOS tokens")
    embed = struct.unpack_from("<Q", header, 72)[0]
    # An untied head must not alias the embedding, even with a 64-byte shift.
    edit(model, 60, struct.unpack_from("<I", header, 60)[0] & ~1)
    for offset in (1, 129, 2**64 - 64, embed, embed - 64, embed + 64):
        edit(model, 112, offset, "Q")
        reject(arm, model)
    with model.open("r+b") as output:
        output.write(header)
    vocab = struct.unpack_from("<I", header, 32)[0]
    # Both parameters must be positive and finite. Infinity is the exact
    # boundary between valid positive encodings and non-finite values.
    for field in (40, 44):
        for bits in (0, 0x7f800000, 0x7fc00000, 0xbf800000):
            edit(model, field, bits)
            reject(arm, model)
        with model.open("r+b") as output:
            output.write(header)
    # The final norm must fit the declared extent even if extra bytes
    # follow it in the mapping. Padding alone is harmless.
    dim = struct.unpack_from("<I", header, 8)[0]
    norm_end = struct.unpack_from("<Q", header, 96)[0] + dim * 4
    with model.open("ab") as output:
        output.write(bytes(64))
    edit(model, 104, norm_end, "Q")
    if tokens(arm, model, "1,2", 1) != REFERENCE["1,2"][:1]:
        raise AssertionError("declared end at the final norm")
    edit(model, 104, norm_end - 1, "Q")
    reject(arm, model)
    with model.open("r+b") as output:
        output.write(header)
        output.truncate(base.stat().st_size)
    layers = struct.unpack_from("<Q", header, 80)[0]
    for offset, fmt, value in (
        (0, "I", 0), (4, "I", 4), (60, "I", 15), (60, "I", 6), (60, "I", 5),
        (8, "I", 0), (12, "I", 33), (16, "I", 256), (20, "I", 3), (24, "I", 0),
        (28, "I", 17), (32, "I", 32), (36, "I", 1), (64, "Q", 2**64 - 1),
        (48, "I", vocab), (52, "I", vocab),
        (72, "Q", 64), (80, "Q", 64), (96, "Q", 64),
        (72, "Q", 2**64 - 1), (80, "Q", layers + 1), (88, "Q", 64),
        (104, "Q", 0), (104, "Q", 128), (104, "Q", model.stat().st_size + 1),
        (96, "Q", 2**64 - 1), (112, "Q", 128),
    ):
        edit(model, offset, value, fmt)
        reject(arm, model)
        with model.open("r+b") as output:
            output.write(header)
    shutil.copyfile(base, model)
    tok = struct.unpack_from("<Q", header, 64)[0]
    with model.open("rb") as source:
        source.seek(tok)
        tables = struct.unpack("<4Q", source.read(32))
    for index, original in enumerate(tables):
        field = tok + index * 8
        edit(model, field, 63, "Q")  # last byte of the tokenizer header
        reject(arm, model)
        edit(model, field, original, "Q")
    offsets = tables[1]
    edit(model, tok + offsets, 0xffffffff)
    reject(arm, model)
    edit(model, tok + offsets, 0)
    edit(model, tok + offsets + 4 * struct.unpack_from("<I", header, 32)[0], 0xffffffff)
    reject(arm, model)
    shutil.copyfile(base, model)
    edit(model, tok + 8, 2**64 - 8, "Q")
    reject(arm, model)
    for length in (127, 1, 0):
        model.write_bytes(header[:length])
        reject(arm, model)
    print("PASS malformed headers, tensor ranges, context and truncated files")


if __name__ == "__main__":
    args = sys.argv[1:]
    test = check
    if args[:1] == ["--smoke"]:
        test = smoke
        args = args[1:]
    if not args:
        sys.exit("usage: test_parity.py [--smoke] [runner ...] arm64-binary")
    with tempfile.TemporaryDirectory() as directory:
        test(args, Path(directory))
