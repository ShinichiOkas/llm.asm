#!/usr/bin/env python3
"""Verify Unicode rendering on VGA and UEFI framebuffer consoles."""

import argparse
import json
import re
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image
from test_qemu_boot import PipeReader


PROMPT = b"asm-llm> "
ROOT = Path(__file__).resolve().parents[1]
FONT = ROOT / "02-baremetal-os/font8x8.inc"

LATIN1 = "".join(chr(cp) for cp in range(0xA0, 0x100))
EXTRA = "€œŒŸ"


def load_font():
    """Read glyph bitmaps and their documented Unicode associations."""
    glyphs = {}
    unicode_glyphs = {}

    for line in FONT.read_text().splitlines():
        if not re.match(r"\s*db\s", line):
            continue

        values, _, comment = line.partition(";")
        bitmap = bytes(
            int(v, 16)
            for v in re.findall(r"0x([0-9A-Fa-f]{2})", values)
        )

        assert len(bitmap) == 8, line

        slot = 0x20 + len(glyphs)
        glyphs[slot] = bitmap

        if slot <= 0x7E:
            unicode_glyphs[chr(slot)] = bitmap
        else:
            match = re.search(r"U\+([0-9A-Fa-f]+)", comment)
            if match:
                unicode_glyphs[chr(int(match[1], 16))] = bitmap

    assert len(glyphs) == 224
    assert all(c in unicode_glyphs for c in LATIN1 + EXTRA)

    return unicode_glyphs


class QMP:
    def __init__(self, path):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(10)
        self.sock.connect(str(path))
        self.stream = self.sock.makefile("rwb")

        greeting = json.loads(self.stream.readline())
        assert "QMP" in greeting

        self.execute("qmp_capabilities")

    def execute(self, command, **arguments):
        request = {"execute": command}
        if arguments:
            request["arguments"] = arguments

        self.stream.write(json.dumps(request).encode() + b"\n")
        self.stream.flush()

        while True:
            line = self.stream.readline()
            if not line:
                raise RuntimeError("QMP connection closed")

            response = json.loads(line)

            if "error" in response:
                raise RuntimeError(response["error"])

            if "return" in response:
                return response["return"]

    def close(self):
        self.stream.close()
        self.sock.close()


# Existing console transliteration policy.
CYRILLIC = "".join(chr(cp) for cp in range(0x410, 0x450))

CYRILLIC_ASCII = (
    "ABVGDEZZIYKLMNOP"
    "RSTUFHCCSS'Y'EUA"
    "abvgdezziyklmnop"
    "rstufhccss'y'eua"
)

assert len(CYRILLIC) == len(CYRILLIC_ASCII) == 64

TRANSLITERATION = dict(zip(CYRILLIC, CYRILLIC_ASCII))

TRANSLITERATION.update({
    "Ё": "E",
    "ё": "e",
    "–": "-",
    "—": "-",
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "•": "*",
})


def display_char(char):
    return TRANSLITERATION.get(char, char)


def vga_expected(char):
    char = display_char(char)

    if ord(char) < 0x80 or 0xA0 <= ord(char) <= 0xFF:
        return char.encode("cp437", errors="replace")[0]

    return ord("?")


def verify_vga(qmp, directory, text):
    path = directory / "vga.bin"

    qmp.execute(
        "pmemsave",
        val=0xB8000,
        size=4000,
        filename=str(path),
    )

    data = path.read_bytes()
    assert len(data) == 4000

    expected = bytes(vga_expected(c) for c in text)

    for row in range(25):
        cells = data[row * 160:(row + 1) * 160:2]
        start = cells.find(b"BEGIN:")

        if start >= 0:
            actual = cells[start:start + len(expected)]

            if actual != expected:
                raise AssertionError(
                    f"VGA mismatch\n"
                    f"Expected: {expected.hex(' ')}\n"
                    f"Actual:   {actual.hex(' ')}"
                )
            return

    raise AssertionError("VGA marker not found")


def framebuffer_cells(image):
    """Extract 8x8 glyph bitmaps from the centred GOP text grid."""
    image = image.convert("RGB")
    w, h = image.size

    scale = min(w // 640, h // 400, 2)
    assert scale >= 1

    ox = (w - 640 * scale) // 2
    oy = (h - 400 * scale) // 2

    pixels = image.load()

    for row in range(25):
        cells = []

        for col in range(80):
            x0 = ox + col * 8 * scale
            y0 = oy + row * 16 * scale

            bitmap = bytearray()

            for y in range(8):
                bits = 0

                for x in range(8):
                    pixel = pixels[
                        x0 + x * scale,
                        y0 + y * 2 * scale
                    ]

                    # Verify every pixel in the scaled glyph block.
                    for dy in range(2 * scale):
                        for dx in range(scale):
                            actual = pixels[
                                x0 + x * scale + dx,
                                y0 + y * 2 * scale + dy
                            ]

                            if actual != pixel:
                                raise AssertionError(
                                    f"Inconsistent scaled pixel block: "
                                    f"row={row}, col={col}, "
                                    f"glyph_x={x}, glyph_y={y}"
                                )

                    if max(pixel) > 0:
                        bits |= 1 << x

                bitmap.append(bits)

            cells.append(bytes(bitmap))

        yield cells


def verify_framebuffer(qmp, directory, text, font):
    path = directory / "framebuffer.ppm"

    qmp.execute("screendump", filename=str(path))

    marker = [font[c] for c in "BEGIN:"]
    expected = [
        font.get(display_char(c), font["?"])
        for c in text
    ]

    with Image.open(path) as image:
        for cells in framebuffer_cells(image):
            for start in range(80 - len(expected) + 1):
                if cells[start:start + len(marker)] != marker:
                    continue

                actual = cells[start:start + len(expected)]

                for char, got, want in zip(text, actual, expected):
                    if got != want:
                        raise AssertionError(
                            f"Framebuffer mismatch U+{ord(char):04X}\n"
                            f"Expected: {want.hex(' ')}\n"
                            f"Actual:   {got.hex(' ')}"
                        )
                return

    raise AssertionError("Framebuffer marker not found")


def run_case(args, mode, payload, font):
    text = "BEGIN:" + payload + ":END"
    encoded = text.encode("utf-8")

    with tempfile.TemporaryDirectory(prefix="asm-unicode-") as tmp:
        directory = Path(tmp)
        sock = directory / "qmp.sock"

        cmd = [
            "qemu-system-x86_64",
            "-enable-kvm", "-cpu", "host",
            "-m", "2G", "-smp", str(args.smp),
            "-nic", "none",
            "-vga", "std",
            "-display", "none",
            "-monitor", "none",
            "-serial", "stdio",
            "-qmp", f"unix:{sock},server=on,wait=off",
        ]

        if mode == "vga":
            cmd += [
                "-kernel", str(args.kernel),
                "-initrd", str(args.model),
            ]
        else:
            cmd += [
                "-bios", str(args.ovmf),
                "-drive",
                f"file={args.iso},format=raw,if=virtio,snapshot=on",
                "-boot", "c",
            ]

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )

        reader = PipeReader(proc.stdout)
        qmp = None

        try:
            if not reader.wait(
                lambda b: PROMPT in b,
                time.time() + args.timeout,
            ):
                raise TimeoutError("Boot prompt not found")

            qmp = QMP(sock)

            start = reader.size()
            proc.stdin.write(encoded)
            proc.stdin.flush()

            if not reader.wait(
                lambda b: encoded in b[start:],
                time.time() + args.timeout,
            ):
                raise AssertionError("UTF-8 serial echo mismatch")

            # Serial output precedes graphical rendering.
            time.sleep(0.3)

            if mode == "vga":
                verify_vga(qmp, directory, text)
            else:
                verify_framebuffer(qmp, directory, text, font)

        except Exception:
            print(reader.data().decode("utf-8", errors="replace"))
            raise

        finally:
            if qmp is not None:
                qmp.close()

            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

            reader.join()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--kernel", type=Path,
        default=ROOT / "build/asm-llm-os.elf",
    )
    parser.add_argument(
        "--iso", type=Path,
        default=ROOT / "build/asm-llm-os.iso",
    )
    parser.add_argument(
        "--ovmf", type=Path,
        default=Path("/usr/share/ovmf/OVMF.fd"),
    )
    parser.add_argument(
        "--mode", choices=["vga", "uefi", "both"],
        default="both",
    )
    parser.add_argument("--smp", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=30)

    args = parser.parse_args()
    font = load_font()

    cases = [
        ("ASCII", "Hello 123 !?"),
    ]

    for offset in range(0, len(LATIN1), 20):
        payload = LATIN1[offset:offset + 20]
        label = f"U+{ord(payload[0]):04X}-U+{ord(payload[-1]):04X}"
        cases.append((label, payload))

    cases += [
        ("Extended Unicode", EXTRA),
        ("Unsupported Unicode", "漢字"),
    ]

    # Preserve all existing printable ASCII characters.
    ascii_chars = "".join(chr(cp) for cp in range(0x20, 0x7F))

    for offset in range(0, len(ascii_chars), 20):
        payload = ascii_chars[offset:offset + 20]
        cases.append((
            f"ASCII U+{ord(payload[0]):04X}-U+{ord(payload[-1]):04X}",
            payload,
        ))

    # Preserve the existing Cyrillic transliteration.
    for offset in range(0, len(CYRILLIC), 16):
        payload = CYRILLIC[offset:offset + 16]
        cases.append((
            f"Cyrillic U+{ord(payload[0]):04X}-U+{ord(payload[-1]):04X}",
            payload,
        ))

    cases += [
        ("Cyrillic Yo", "Ёё"),
        ("Unicode punctuation", "–—‘’“”•"),
        ("Mixed UTF-8", "AéB€CœDЖE😀F"),
        ("Four-byte UTF-8", "A😀B🚀C"),
        ("Unsupported CP437 symbols", "αΩπ∞"),
    ]

    modes = ["vga", "uefi"] if args.mode == "both" else [args.mode]

    passed = 0

    for mode in modes:
        for label, payload in cases:
            run_case(args, mode, payload, font)
            passed += 1
            print(f"[PASS] {mode.upper():4s} {label}", flush=True)

    print(f"\n{passed}/{len(modes) * len(cases)} cases passed")


if __name__ == "__main__":
    main()
