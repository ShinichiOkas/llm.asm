#!/usr/bin/env python3
"""Merge sharded .safetensors files into one file.

scripts/export_weights.py reads a single model.safetensors. Qwen3-1.7B and
larger ship as several shards, so merge them first:

    python3 scripts/merge_safetensors.py OUT.safetensors SHARD1 SHARD2 ...

Tensors are copied byte-for-byte in chunks (low RAM); the header is rebuilt with
fresh data offsets. On success, the output file is replaced atomically. An
output symlink is followed to its target.
"""
from itertools import groupby
import json
import math
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile

CHUNK = 1 << 24

# Preserve pass-through for future dtypes whose storage layout we do not know.
ELEMENT_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8, "C64": 8,
}


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    out_path, shards = sys.argv[1], sys.argv[2:]
    target = out_path
    try:
        existing = os.stat(out_path)
    except FileNotFoundError:
        existing = None
    if existing is not None:
        if not stat.S_ISREG(existing.st_mode):
            print("output must be a regular file", file=sys.stderr)
            return 2
        if any(os.path.samestat(existing, os.stat(shard)) for shard in shards):
            print("output must not be an input shard", file=sys.stderr)
            return 2
        # Replacing a directory entry does not check write access to the file.
        os.close(os.open(out_path, os.O_WRONLY | getattr(os, "O_NONBLOCK", 0)))
        target = os.path.realpath(out_path)
    else:
        while os.path.islink(target):
            target = os.path.join(os.path.dirname(target), os.readlink(target))

    # Resolve the real parent before tempfile can normalize away a symlink/..
    # combination. strict=True also rejects a missing directory before "..".
    parent, name = os.path.split(target)
    out_dir = Path(parent or ".").resolve(strict=True)
    target = os.path.join(out_dir, name)

    tensors = []  # (name, meta, shard_path, shard_data_base)
    tensor_sources = {}
    layouts = {}  # shard path -> (payload size, tensor ranges)
    for path in shards:
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            prefix = f.read(8)
            n = int.from_bytes(prefix, "little")
            if len(prefix) != 8 or n > size - 8:
                print(f"truncated shard header in {path!r}", file=sys.stderr)
                return 2
            # Keep duplicate names visible and distinguish objects from JSON arrays.
            try:
                header = json.loads(f.read(n), object_pairs_hook=tuple)
            except ValueError as exc:
                print(f"invalid shard header in {path!r}: {exc}", file=sys.stderr)
                return 2
            layouts[path] = (size - (8 + n), [])
        if not isinstance(header, tuple):
            print(f"expected a header object in {path!r}", file=sys.stderr)
            return 2
        for name, meta in header:
            if name != "__metadata__":
                if name in tensor_sources:
                    print(f"duplicate tensor {name!r} in {tensor_sources[name]!r} and {path!r}",
                          file=sys.stderr)
                    return 2
                if not isinstance(meta, tuple):
                    print(f"expected an object for tensor {name!r} in {path!r}", file=sys.stderr)
                    return 2
                fields = {}
                for field, value in meta:
                    if field in fields:
                        print(f"duplicate field {field!r} in tensor {name!r} in {path!r}",
                              file=sys.stderr)
                        return 2
                    fields[field] = value
                tensor_sources[name] = path
                tensors.append((name, fields, path, 8 + n))

    out_header, off = {}, 0
    for name, meta, path, _ in tensors:
        offsets = meta.get("data_offsets")
        if not (isinstance(offsets, list) and len(offsets) == 2
                and all(type(v) is int for v in offsets) and 0 <= offsets[0] <= offsets[1]):
            print(f"invalid data_offsets for tensor {name!r} in {path!r}", file=sys.stderr)
            return 2
        start, end = offsets
        data_size, ranges = layouts[path]
        if end > data_size:
            print(f"truncated shard: {path!r} (tensor {name!r} data_offsets)", file=sys.stderr)
            return 2
        dtype, shape = meta.get("dtype"), meta.get("shape")
        if not (isinstance(dtype, str) and dtype and isinstance(shape, list)
                and all(type(d) is int and d >= 0 for d in shape)):
            print(f"invalid dtype or shape for tensor {name!r} in {path!r}", file=sys.stderr)
            return 2
        width = ELEMENT_BYTES.get(dtype)
        if width is not None and math.prod(shape) * width != end - start:
            print(f"data_offsets disagree with {dtype} shape {shape} for tensor {name!r} in {path!r}",
                  file=sys.stderr)
            return 2
        ranges.append((start, end, name))
        out_header[name] = {
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "data_offsets": [off, off + end - start],
        }
        off += end - start

    # Validate in byte order without changing the order used to write the merge.
    # Sorting by end as well puts empty tensors before data at the same offset.
    for path, (data_size, ranges) in layouts.items():
        ranges.sort()
        cursor = 0
        for start, end, name in ranges:
            if start != cursor:
                print(f"invalid data_offsets for tensor {name!r} in {path!r}: "
                      f"expected start {cursor}, got {start}", file=sys.stderr)
                return 2
            cursor = end
        if cursor != data_size:
            print(f"data_offsets do not cover the full payload in {path!r}", file=sys.stderr)
            return 2

    hb = json.dumps(out_header).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)

    with tempfile.TemporaryDirectory(dir=out_dir) as tmp_dir:
        tmp_path = os.path.join(tmp_dir, "merged")
        with open(tmp_path, "wb") as out:
            out.write(struct.pack("<Q", len(hb)))
            out.write(hb)
            buf = memoryview(bytearray(min(off, CHUNK)))
            for path, group in groupby(tensors, key=lambda entry: entry[2]):
                with open(path, "rb") as f:
                    for _, meta, _, base in group:
                        start, end = meta["data_offsets"]
                        f.seek(base + start)
                        left = end - start
                        while left:
                            count = f.readinto(buf[:left])
                            if not count:
                                raise EOFError(f"truncated shard: {path}")
                            out.write(buf[:count])
                            left -= count
            if existing is not None:
                os.chmod(tmp_path, existing.st_mode & 0o777)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp_path, target)
    print(f"merged {len(tensors)} tensors, {off} bytes -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
