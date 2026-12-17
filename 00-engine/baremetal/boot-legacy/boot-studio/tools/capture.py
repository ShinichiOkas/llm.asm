"""Boot each firmware/mode pair and capture completed guest frames through QMP."""
import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LAST = 239
CHECKPOINTS = (0, 29, 86, 119, 120, 155, LAST)
FONT = (ROOT / "fonts/8x16.fnt").read_bytes()


def exact(sock, size):
    result = bytearray()
    while len(result) < size:
        chunk = sock.recv(size - len(result))
        if not chunk:
            raise EOFError("QEMU closed the guest serial port")
        result.extend(chunk)
    return bytes(result)


class Monitor:
    def __init__(self, sock, stack):
        self.sock = sock
        self.reader = stack.enter_context(sock.makefile("rb"))
        if "QMP" not in self.read():
            raise RuntimeError("Missing QMP greeting")
        self.command("qmp_capabilities")

    def read(self):
        line = self.reader.readline()
        if not line:
            raise EOFError("QMP disconnected")
        return json.loads(line)

    def command(self, name, **arguments):
        self.sock.sendall(json.dumps({"execute": name, "arguments": arguments}).encode() + b"\n")
        while True:
            answer = self.read()
            if "event" in answer:
                continue
            if "error" in answer:
                raise RuntimeError(f"{name}: {answer['error']}")
            return answer["return"]


@contextmanager
def machine(iso, firmware, args, tmp, driven=True):
    with ExitStack() as stack:
        monitor, qmp_guest = socket.socketpair()
        serial, uart_guest = socket.socketpair()
        for channel in (monitor, qmp_guest, serial, uart_guest):
            stack.enter_context(channel)
            channel.settimeout(30)
        command = [
            "qemu-system-x86_64", "-machine", "pc", "-accel", args.accel,
            "-smp", "1", "-m", "128M", "-vga", "std", "-display", "none",
            "-nic", "none", "-no-reboot", "-boot", "d", "-cdrom", str(iso), "-S",
            "-chardev", f"socket,id=qmp,fd={qmp_guest.fileno()}", "-mon", "chardev=qmp,mode=control",
            "-chardev", f"socket,id=uart,fd={uart_guest.fileno()}", "-serial", "chardev:uart",
        ]
        if firmware == "uefi":
            variables = tmp / "vars.fd"
            shutil.copyfile(args.ovmf_vars, variables)
            command += ["-drive", f"if=pflash,format=raw,readonly=on,file={args.ovmf_code}",
                        "-drive", f"if=pflash,format=raw,file={variables}"]
        vm = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              pass_fds=(qmp_guest.fileno(), uart_guest.fileno()))
        qmp_guest.close()
        uart_guest.close()
        try:
            qmp = Monitor(monitor, stack)
            qmp.command("cont")
            greeting = b"BOOT-STUDIO/1\n"
            tail = b""
            deadline = time.monotonic() + 30
            while greeting not in tail:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{firmware}: guest did not announce itself")
                tail = tail[-len(greeting):] + exact(serial, 1)
            if driven:
                serial.sendall(b"S")
            yield serial, qmp
            qmp.command("quit")
            if vm.wait(timeout=10) != 0:
                raise RuntimeError(f"QEMU exited {vm.returncode}")
        finally:
            if vm.poll() is None:
                vm.terminate()
                try:
                    vm.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    vm.kill()
                    vm.wait()


@contextmanager
def movie(path, width, height):
    args = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-framerate", "60", "-i", "-", "-an",
            "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "15",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    encoder = subprocess.Popen(args, stdin=subprocess.PIPE)
    try:
        yield encoder.stdin
    finally:
        try:
            encoder.stdin.close()
        finally:
            if encoder.wait() != 0:
                raise RuntimeError("ffmpeg did not finish encoding")


def check_label(image, x, y, label, ink, paper):
    """Decode the expected ASCII cells independently of the guest renderer."""
    strip = image.crop((x, y, x+8*len(label), y+16)).tobytes()
    colors = [paper.to_bytes(3, "big"), ink.to_bytes(3, "big")]
    for row in range(16):
        expected = bytearray()
        for char in label:
            bits = FONT[(ord(char)-32)*16 + row]
            for shift in range(7, -1, -1):
                expected.extend(colors[(bits >> shift) & 1])
        offset = row*len(expected)
        if strip[offset:offset+len(expected)] != expected:
            raise ValueError(f"Unexpected glyph pixels in {label!r} at {(x, y)}")


def check_image(image, width, height, frame, firmware):
    if image.size != (width, height):
        raise ValueError(f"Unexpected resolution {image.size}, expected {width}x{height}")
    top = (height - 640) // 2
    left = 48
    card = (width - 96) // 2 + 48
    length = card - 64
    samples = {
        (0, 0): 0x111815, (left, top+22): 0xb3ef9e,
        (left+2, top+163): 0x1b2520, (left+2, top+385): 0xe3ebdb,
    }
    for y, fraction, color in [(246, min(100, frame*100//29), 0xb3ef9e),
                               (310, min(100, max(0, frame-30)*100//89), 0xffa877)]:
        filled = length * fraction // 100
        for x in {0, length-1, filled-1, filled}:
            if 0 <= x < length:
                samples[left+24+x, top+y] = color if x < filled else 0x34433a
    for point, color in samples.items():
        if bytes(image.getpixel(point)) != color.to_bytes(3, "big"):
            raise ValueError(f"Frame {frame}: wrong RGB at {point}, got {image.getpixel(point)}")
    if frame in CHECKPOINTS:
        right = width-left
        label = "BIOS DISPI" if firmware == "vga" else "UEFI GOP"
        check_label(image, right-224, top+5, label, 0xa8b8ac, 0x111815)
        badge = "BRING-UP" if frame < 30 else "LOADING" if frame < 120 else "GENERATING"
        check_label(image, right-(109 if frame >= 120 else 93), top+80, badge, 0x202d25, 0xb3ef9e)
        if frame < 120:
            check_label(image, left+24, top+490, "Waiting for model residency...", 0x526554, 0xe3ebdb)
        elif frame == LAST:
            check_label(image, left+24, top+504, "Once the model pages are resident,", 0x202d25, 0xe3ebdb)


def run_mode(firmware, width, height, args, tmp):
    iso = ROOT / "build" / f"{width}x{height}" / "boot_ui_demo.iso"
    is_preview = firmware == "uefi" and width == 1280
    with ExitStack() as stack:
        serial, qmp = stack.enter_context(machine(iso, firmware, args, tmp))
        stream = None
        if is_preview and not args.stills_only:
            stream = stack.enter_context(movie(tmp / "boot_ui_preview.mp4", width, height))
        if is_preview and args.frames:
            args.frames.mkdir(parents=True, exist_ok=True)
        count = 0
        for frame in range(LAST+1):
            if frame:
                serial.sendall(b"N")
            try:
                acknowledgement = exact(serial, 2)
            except TimeoutError as error:
                raise TimeoutError(f"{firmware} {width}x{height}: no acknowledgement for frame {frame}") from error
            if acknowledgement != bytes((ord("F"), frame)):
                raise RuntimeError(f"{firmware}: guest frame sequence broke at {frame}")
            if frame not in CHECKPOINTS and stream is None and not (is_preview and args.frames):
                continue
            ppm = tmp / "screen.ppm"
            qmp.command("screendump", filename=str(ppm))
            with Image.open(ppm) as image:
                check_image(image, width, height, frame, firmware)
                if firmware == "vga" and width == 1024 and frame == 86:
                    image.save(tmp / "boot_ui_vga.png")
                if is_preview:
                    if frame == LAST:
                        image.save(tmp / "boot_ui_uefi.png")
                    if stream is not None:
                        stream.write(image.tobytes())
                    if args.frames:
                        image.save(args.frames / f"frame-{frame:04}.png")
                count += 1
    print(f"{firmware} {width}x{height}: 240 acknowledged frames, {count} verified captures, QEMU exit 0",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accel", choices=["tcg", "kvm"], default="tcg")
    parser.add_argument("--ovmf-code", type=Path, default=Path("/usr/share/OVMF/OVMF_CODE_4M.fd"))
    parser.add_argument("--ovmf-vars", type=Path, default=Path("/usr/share/OVMF/OVMF_VARS_4M.fd"))
    parser.add_argument("--out", type=Path, default=ROOT / "proof")
    parser.add_argument("--frames", type=Path, help="keep all 240 UEFI 720p PNG frames")
    parser.add_argument("--stills-only", action="store_true", help="skip encoding the preview")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out, prefix=".capture-") as work:
        tmp = Path(work).resolve()
        for firmware in ("vga", "uefi"):
            for width, height in ((1024, 768), (1280, 720)):
                run_mode(firmware, width, height, args, tmp)
        if not args.stills_only:
            path = tmp / "boot_ui_preview.mp4"
            cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                   "stream=width,height,avg_frame_rate,nb_frames", "-of", "json", str(path)]
            video, = json.loads(subprocess.check_output(cmd))["streams"]
            if video != dict(width=1280, height=720, avg_frame_rate="60/1", nb_frames="240"):
                raise RuntimeError(f"Unexpected preview properties: {video}")
            os.replace(path, args.out / path.name)
        for name in ("boot_ui_vga.png", "boot_ui_uefi.png"):
            os.replace(tmp / name, args.out / name)


if __name__ == "__main__":
    main()
