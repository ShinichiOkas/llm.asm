"""Pin media payloads and emit an independently computed CRC32 manifest."""
import hashlib
from pathlib import Path
import sys
import zlib

out = Path("build")
out.mkdir(exist_ok=True)
manifest = []
for path, name, magic, expected in [
    (sys.argv[1], "MODEL.DAT", b"ASML", "14dc92c18dfd4182be6627558f716b9e7c5ebf9bc657b0ff700304e5a6502796"),
    (sys.argv[2], "GSP.DAT", b"\x7fELF", "00da3fd9b41db8afd661c9dcec2a32a31d3c14b93e6d7112d4fb3f46876525ce")
]:
    source = Path(path).resolve()
    digest = hashlib.sha256()
    crc = length = 0
    with source.open("rb") as f:
        assert f.read(4) == magic
        f.seek(0)
        while block := f.read(1024 * 1024):
            digest.update(block)
            crc = zlib.crc32(block, crc)
            length += len(block)
    assert digest.hexdigest() == expected, f"unexpected {source} release"
    payload = out / name
    payload.unlink(missing_ok=True)
    payload.symlink_to(source)
    manifest.append(f"    dd 0x{int.from_bytes(magic, 'little'):08x}, 0x{crc:08x}\n"
                    f"    dq {length}\n    dw __utf16__(`{name}`),0\n    align 8, db 0")
    print(f"{name} {length} bytes sha256={expected} CRC32={crc:08x}")
(out / "manifest.inc").write_text("\n".join(manifest) + "\n")
