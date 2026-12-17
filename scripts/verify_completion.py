#!/usr/bin/env python3
"""Verify bare-metal Tab completion via serial and PS/2, with optional VGA/GOP checks."""
import argparse
import os
import re
import subprocess
import time
import tempfile
from pathlib import Path
from test_qemu_boot import PipeReader
import json
import socket


# QMP helper from verify_console_unicode.py.
# Kept independent of Pillow and framebuffer tests.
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

PROMPT = b'asm-llm> '
BS = b'\x08 \x08'
UP, DOWN = b'\x1b[A', b'\x1b[B'
COMMANDS = '/bench /clear /clock /ctx /greedy /halt /help /keymap /max /more /new /nothink /pci /quit /reboot /reset /seed /stats /status /system /temp /think /tokens /top_k /top_p /turbo'.split()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--accel", choices=["kvm", "tcg"],
                    default="kvm",
                    help="QEMU accelerator (default: kvm)")
    ap.add_argument('--kernel', default='build/asm-llm-os.elf')
    ap.add_argument('--model', required=True)
    ap.add_argument('--sessions', type=int, choices=range(1, 5), default=1)
    ap.add_argument('--net', action='store_true')
    ap.add_argument('--tlog', action='store_true')
    ap.add_argument('--timeout', type=int, default=30)
    ap.add_argument('--log', default='completion-serial.raw')
    ap.add_argument('--qwen35', action='store_true')
    ap.add_argument('--input', choices=['serial', 'ps2'],
                    default='serial')
    ap.add_argument('--key-delay', type=float, default=0.03)
    ap.add_argument('--vga-colors', action='store_true')
    ap.add_argument('--boot',
                    choices=['bios', 'uefi'],
                    default='bios')
    ap.add_argument('--iso',
                    default='build/asm-llm-os.iso')
    ap.add_argument('--ovmf',
                    default='/usr/share/ovmf/OVMF.fd')
    ap.add_argument('--fb-colors', action='store_true')
    a = ap.parse_args()
    if a.accel == "kvm" and not os.access(
        "/dev/kvm", os.R_OK | os.W_OK
    ):
        ap.error("--accel kvm but /dev/kvm is not accessible")

    if a.accel == "kvm":
        accel = ["-enable-kvm", "-cpu", "host"]
    else:
        accel = ["-accel", "tcg,thread=multi", "-cpu", "max"]
    if a.fb_colors and a.boot != 'uefi':
        ap.error('--fb-colors requires UEFI boot')

    if a.boot == 'uefi':
        if a.vga_colors:
            ap.error('--vga-colors requires BIOS boot')
        if not Path(a.iso).is_file():
            ap.error(f'ISO not found: {a.iso}')
        if not Path(a.ovmf).is_file():
            ap.error(f'OVMF not found: {a.ovmf}')
    commands = COMMANDS.copy()
    if a.qwen35:
        commands.remove('/system')
    if a.sessions > 1:
        commands.insert(commands.index('/stats'), '/sessions')
        commands.append('/use')
    if a.net:
        commands.append('/net')
    if a.tlog:
        commands.append('/tlog')
    cmd = ['qemu-system-x86_64', *accel, '-m', '2G', '-smp', '4', '-nic', 'none', '-vga', 'std', '-display', 'none', '-monitor', 'none', '-serial', 'stdio', '-no-reboot']

    if a.boot == 'uefi':
        cmd += [
            '-bios', a.ovmf,
            '-drive',
            f'file={a.iso},format=raw,if=virtio,snapshot=on',
            '-boot', 'c',
        ]
    else:
        cmd += ['-kernel', a.kernel, '-initrd', a.model]

    directory = tempfile.TemporaryDirectory(
        prefix='completion-')
    sock = Path(directory.name) / 'qmp.sock'
    qmp = None

    if a.input == 'ps2' or a.vga_colors or a.fb_colors:
        cmd += ['-qmp', f'unix:{sock},server=on,wait=off']

    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
    reader = PipeReader(p.stdout)
    passed = 0

    def wait(pred, label):
        if not reader.wait(pred, time.time() + a.timeout):
            raise AssertionError(f'{label}: timeout/EOF; tail={reader.data()[-500:]!r}')

    def send(data):
        if a.input == 'serial':
            p.stdin.write(data)
            p.stdin.flush()
            return

        special = {
            8: ['backspace'],
            9: ['tab'],
            10: ['ret'],
            32: ['spc'],
            33: ['shift', '1'],
            47: ['slash'],
            95: ['shift', 'minus'],
        }

        def key(names):
            qmp.execute(
                'send-key',
                keys=[{'type': 'qcode', 'data': n}
                      for n in names],
                **{"hold-time": 10},
            )
            time.sleep(a.key_delay)

        i = 0
        while i < len(data):
            if data[i:i+3] == UP:
                key(['up'])
                i += 3
                continue
            if data[i:i+3] == DOWN:
                key(['down'])
                i += 3
                continue

            c = data[i]
            if c in special:
                names = special[c]
            elif 97 <= c <= 122 or 48 <= c <= 57:
                names = [chr(c)]
            elif 65 <= c <= 90:
                names = ['shift', chr(c).lower()]
            else:
                raise ValueError(f'Unsupported PS/2 byte: {c}')

            key(names)
            i += 1



    def load_fb_font():
        font_path = (
            Path(__file__).resolve().parents[1]
            / '02-baremetal-os/font8x8.inc'
        )

        glyphs = []

        for line in font_path.read_text().splitlines():
            if not re.match(r'\s*db\s', line):
                continue

            values = line.split(';', 1)[0]
            bitmap = bytes(
                int(v, 16)
                for v in re.findall(
                    r'0x([0-9A-Fa-f]{2})', values
                )
            )

            assert len(bitmap) == 8, line
            glyphs.append(bitmap)

        assert len(glyphs) == 224

        return {
            c: glyphs[c - 0x20]
            for c in range(0x20, 0x7F)
        }

    def read_ppm(path):
        raw = path.read_bytes()

        header = re.match(
            rb'P6\s+(\d+)\s+(\d+)\s+255(?:\r\n|\s)',
            raw
        )

        if not header:
            raise AssertionError(
                f'Unsupported PPM header: {raw[:80]!r}'
            )

        w, h = map(int, header.groups())
        pixels = raw[header.end():]

        assert len(pixels) == w * h * 3

        return w, h, pixels

    def verify_snapshot(capture, backend, proposals=None, draft=b''):
        nonlocal passed

        deadline = time.monotonic() + 2.0

        while True:
            try:
                labels = capture(proposals, draft)
                break
            except AssertionError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.02)

        for label in labels:
            passed += 1
            print(f'[PASS] {backend} {label}', flush=True)

    font = load_fb_font() if a.fb_colors else None

    def capture_fb(proposals=None, draft=b''):
        labels = []

        path = Path(directory.name) / 'framebuffer.ppm'

        qmp.execute('screendump', filename=str(path))

        w, h, pixels = read_ppm(path)

        scale = min(w // 640, h // 400, 2)
        assert scale >= 1

        ox = (w - 640 * scale) // 2
        oy = (h - 400 * scale) // 2

        black = bytes((0, 0, 0))
        green = bytes((85, 255, 85))
        white = bytes((255, 255, 255))

        def pixel(x, y):
            pos = (y * w + x) * 3
            return pixels[pos:pos + 3]

        def glyph_matches(row, col, char, fg=None):
            if not (0 <= row < 25 and 0 <= col < 80):
                return False

            x0 = ox + col * 8 * scale
            y0 = oy + row * 16 * scale
            bitmap = font[char]

            for y in range(8):
                for x in range(8):
                    on = bool(bitmap[y] & (1 << x))

                    for dy in range(2 * scale):
                        for dx in range(scale):
                            got = pixel(
                                x0 + x * scale + dx,
                                y0 + y * 2 * scale + dy
                            )

                            if not on:
                                if got != black:
                                    return False
                            elif fg is None:
                                if got == black:
                                    return False
                            elif got != fg:
                                return False

            return True

        def matches(row, col, text, fg=None):
            return all(
                glyph_matches(row, col + i, c, fg)
                for i, c in enumerate(text)
            )

        def check(ok, label):
            if not ok:
                raise AssertionError(
                    f'Framebuffer mismatch: {label}'
                )
            labels.append(label)

        # Locate the newest prompt by shape, independently
        # of its colour, so an incorrect colour cannot hide it.
        row = next(
            (
                r for r in range(24, -1, -1)
                if matches(r, 0, PROMPT)
            ),
            None
        )

        if row is None:
            raise AssertionError(
                'Framebuffer prompt not found'
            )

        if proposals is None:
            check(
                matches(row, 0, PROMPT, green),
                f'initial prompt ({w}x{h}, scale={scale})'
            )
            return labels

        check(
            matches(row - 1, 0, proposals, white),
            f'proposals {proposals!r}'
        )

        check(
            matches(row, 0, PROMPT, green),
            'redisplayed prompt'
        )

        check(
            matches(row, len(PROMPT), draft, white),
            f'restored draft {draft!r}'
        )

        check(
            matches(
                row, len(PROMPT) + len(draft),
                b'!', white
            ),
            'continued input'
        )

        return labels

    def capture_vga(proposals=None, draft=b''):
        path = Path(directory.name) / 'vga.bin'

        qmp.execute(
            'pmemsave',
            val=0xB8000,
            size=4000,
            filename=str(path),
        )

        raw = path.read_bytes()
        assert len(raw) == 4000, f'VGA dump size: {len(raw)}'

        chars = raw[0::2]
        attrs = raw[1::2]
        labels = []

        def matches(row, col, text, attr=None):
            if not (0 <= row < 25 and
                    0 <= col and col + len(text) <= 80):
                return False

            pos = row * 80 + col

            if chars[pos:pos + len(text)] != text:
                return False

            return (
                attr is None or
                attrs[pos:pos + len(text)] ==
                bytes([attr]) * len(text)
            )

        def check(ok, label):
            if not ok:
                raise AssertionError(f'VGA mismatch: {label}')
            labels.append(label)

        row = next(
            (r for r in range(24, -1, -1)
             if matches(r, 0, PROMPT)),
            None
        )

        assert row is not None, 'VGA prompt not found'

        if proposals is None:
            check(
                matches(row, 0, PROMPT, 0x0A),
                'initial prompt'
            )
            return labels

        check(
            matches(row - 1, 0, proposals, 0x0F),
            f'proposals {proposals!r}'
        )

        check(
            matches(row, 0, PROMPT, 0x0A),
            'redisplayed prompt'
        )

        check(
            matches(row, len(PROMPT), draft, 0x0F),
            f'restored draft {draft!r}'
        )

        check(
            matches(row, len(PROMPT) + len(draft),
                    b'!', 0x0F),
            'continued input'
        )

        return labels

    def step(data, expected, label):
        nonlocal passed
        start = reader.size()
        send(data)
        # A following printable marker acknowledges even a silent Tab.
        send(b'!')
        wait(lambda b: b'!' in b[start:], label)
        got = reader.data(start).split(b'!', 1)[0].replace(b'\r', b'')
        if got != expected:
            raise AssertionError(f'{label}: expected {expected!r}, got {got!r}')
        if a.fb_colors and label.startswith('list '):
            proposals, restored = expected.strip(b'\n').split(b'\n')
            draft = restored[len(PROMPT):]
            verify_snapshot(
                capture_fb, 'FB', proposals, draft
            )

        if a.vga_colors and label.startswith('list '):
            proposals, restored = expected.strip(b'\n').split(b'\n')
            draft = restored[len(PROMPT):]
            verify_snapshot(
                capture_vga, 'VGA', proposals, draft
            )

        start = reader.size()
        send(b'\x08')
        wait(lambda b: BS in b[start:], 'erase marker')
        passed += 1
        print(f'[PASS] {label}', flush=True)

    def erase(n):
        if not n:
            return
        start = reader.size()
        send(b'\x08' * n)
        wait(lambda b: b[start:].count(BS) >= n, 'erase input')

    def submit(expected):
        start = reader.size()
        send(b'\n')
        wait(lambda b: PROMPT in b[start:], 'submit')
        got = reader.data(start)
        if expected not in got:
            raise AssertionError(f'command result: {got!r}')

    def listing(prefix, choices):
        return b'\n' + b'  '.join(c.encode() for c in choices) + b'\n' + PROMPT + prefix

    try:
        wait(lambda b: PROMPT in b, 'boot')

        if a.input == 'ps2' or a.vga_colors or a.fb_colors:
            qmp = QMP(sock)

        print(f'BOOT: {a.boot}', flush=True)
        print(f'INPUT: {a.input}', flush=True)
        if a.vga_colors:
            verify_snapshot(capture_vga, 'VGA')
        if a.fb_colors:
            verify_snapshot(capture_fb, 'FB')
        for prefix, full in [(b'/statu', b'/status'), (b'/gre', b'/greedy'), (b'/hel', b'/help'), (b'/key', b'/keymap'), (b'/b', b'/bench'), (b'/ma', b'/max'), (b'/pc', b'/pci')]:
            step(prefix + b'\t', full, f'unique {prefix!r}')
            step(b'\t', b'', f'exact {full!r}')
            erase(len(full))
        for prefix, common, choices in [(b'/st', b'/stat', ['/stats', '/status']), (b'/top', b'/top_', ['/top_k', '/top_p'])]:
            step(prefix + b'\t', common, f'common prefix {prefix!r}')
            step(b'\t', listing(common, choices), f'list {common!r}')
            erase(len(common))
        step(b'/cl\t', b'/cl' + listing(b'/cl', ['/clear', '/clock']), 'ambiguous without extension')
        erase(3)
        step(b'/\t', b'/' + listing(b'/', commands), 'all compiled commands')
        erase(1)
        for text in (b'', b'Hello', b'/xyz', b'/max 32', b' /st'):
            step(text + b'\t\t', text, f'unchanged {text!r}')
            erase(len(text))

        # Individually verify conditional commands.
        optional = [
            (b'/sess', b'/sessions', a.sessions > 1),
            (b'/u', b'/use', a.sessions > 1),
            (b'/tl', b'/tlog', a.tlog),
            (b'/sys', b'/system', not a.qwen35),
        ]

        for prefix, full, enabled in optional:
            expected = full if enabled else prefix
            step(prefix + b'\t', expected,
                 f'conditional {full!r} enabled={enabled}')
            erase(len(expected))

        # /new and /net share the same prefix.
        if a.net:
            step(b'/ne\t',
                 b'/ne' + listing(b'/ne', ['/new', '/net']),
                 'ambiguous /ne with NET')
            erase(3)
            step(b'/net\t', b'/net', 'exact /net')
            erase(4)
        else:
            step(b'/ne\t', b'/new', 'unique /ne without NET')
            erase(4)
            step(b'/net\t', b'/net', 'absent /net')
            erase(4)

        step(b'/statu\t\x08', b'/status' + BS, 'backspace after completion')
        step(b'\t', b's', 'complete again after backspace')
        submit(b'LLM_STATUS')
        step(UP, b'/status', 'recall completed command')
        step(DOWN, BS * 7, 'restore empty draft')
        step(b'/gre\t', b'/greedy', 'completed draft')
        step(UP, BS * 7 + b'/status', 'recall over completed draft')
        step(DOWN, BS * 7 + b'/greedy', 'restore completed draft')
        erase(7)
        # Fill to 1023 bytes. Use an erase/replace sentinel instead of the
        # normal marker, which cannot be inserted into a full buffer.
        full = b'/' + b'x' * 1022
        start = reader.size()
        send(full)
        wait(lambda b: full in b[start:], 'fill input buffer')
        start = reader.size()
        send(b'\t\x08!')
        wait(lambda b: b'!' in b[start:], 'full buffer sentinel')
        got = reader.data(start)
        if got != BS + b'!':
            raise AssertionError(f'full buffer: {got!r}')
        erase(1023)
        passed += 1
        print('[PASS] full input buffer', flush=True)
        send(b'/halt\n')
        p.wait(timeout=a.timeout)
        reader.join()
        if p.returncode != 0:
            raise AssertionError(f'QEMU exit {p.returncode}')
        print(f'RESULT: {passed} checks passed')
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
        reader.join()
        Path(a.log).write_bytes(reader.data())
        if qmp is not None:
            qmp.close()
        directory.cleanup()


if __name__ == '__main__':
    main()
