"""Bounded format-conformance corpus for the three model entry points.

All encoded lengths are the actual lengths of their payloads. The corpus
exercises routine rejection, including model formats the engines do not support.
"""
from pathlib import Path
import re
import struct
import tempfile

from rig import HERE, MODELS, guarded, run


def string(value):
    return struct.pack("<Q", len(value)) + value


def container(version=3, metadata=(), tensors=()):
    out = struct.pack("<4sIQQ", b"GGUF", version, len(tensors), len(metadata))
    for name, kind, value in metadata:
        out += string(name.encode()) + struct.pack("<I", kind) + value
    for name, kind, width in tensors:
        out += string(name.encode()) + struct.pack("<IQIQ", 1, width, kind, 0)
    return out + bytes(-len(out) % 32)


def fixtures():
    yield "missing-path", None
    yield "empty", b""
    yield "3-byte-header", b"GGU"
    yield "magic-only", b"GGUF"
    yield "version-only", b"GGUF\x03\0\0\0"
    yield "header-only", struct.pack("<4sIQQ", b"GGUF", 3, 0, 0)
    yield "wrong-magic", b"FILE" + bytes(28)
    for version in (0, 1, 99):
        yield f"version-{version}", container(version)
    yield "v2-no-weights", container(2)
    yield "v3-no-weights", container(3)
    for arch in ("bert", "mamba", "clip", ""):
        yield f"arch-{arch or 'empty'}", container(metadata=[
            ("general.architecture", 8, string(arch.encode()))])
    for name, kind, data in [("general.name", 8, string(b"metadata only")),
                             ("general.file_type", 4, struct.pack("<I", 1)),
                             ("general.quantization_version", 4, struct.pack("<I", 2)),
                             ("tokenizer.ggml.model", 8, string(b"gpt2"))]:
        yield name, container(metadata=[(name, kind, data)])
    yield "qwen3-missing-tensors", container(metadata=[
        ("general.architecture", 8, string(b"qwen3"))])
    yield "qwen35-missing-tensors", container(metadata=[
        ("general.architecture", 8, string(b"qwen35"))])
    yield "valid-single-f32", container(tensors=[("qa.weight", 0, 1)]) + struct.pack("<f", 1.0)
    yield "valid-single-f16", container(tensors=[("qa.weight", 1, 1)]) + struct.pack("<e", 1.0)


def check(module, data):
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        path = Path(folder) / "fixture.gguf"
        if isinstance(data, Path):
            # Preserve the real metadata, dimensions, tensor directory and file size.
            # Inference must reject the missing embedding before uploading any weights.
            with data.open("rb") as source:
                prefix = source.read(32 << 20)
            name = string(b"token_embd.weight") + struct.pack("<I", 2)
            if prefix.count(name) != 1:
                raise ValueError("expected one rank-two embedding entry in the model prefix")
            with path.open("xb") as fixture:
                fixture.write(prefix.replace(name, string(b"qa_missing.weight") + struct.pack("<I", 2)))
                fixture.truncate(data.stat().st_size)
        elif data is not None:
            path.write_bytes(data)
        p = run(guarded(module, "-m", path, "-p", "test", "-n", "0"), timeout=10, check=False)
    msg = (p.stdout + p.stderr).strip()
    diagnostic = re.search(r"(?:fail|error|invalid|unsupported|malformed|cannot|missing|truncated|bad GGUF|cannot open)", msg, re.I)
    ok = 0 < p.returncode < 128 and diagnostic and "GPU selection" not in msg and "bwrap:" not in msg
    return bool(ok), dict(rc=p.returncode, diagnostic=msg.splitlines()[-1:] or [])


def formats():
    for module in ("07", "08", "09"):
        for name, data in fixtures():
            yield f"{module}/{name}", check, (module, data)
        yield f"{module}/missing-embedding", check, (module, MODELS["0.8B" if module == "08" else "0.6B"])


if __name__ == "__main__":
    import sys
    from rig import preflight
    preflight()
    failed = False
    for name, fn, args in formats():
        ok, evidence = fn(*args)
        print(name, ok, evidence)
        failed |= not ok
    sys.exit(int(failed))
