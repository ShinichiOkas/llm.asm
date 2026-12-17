"""Check that each standalone ISO advances to a completed stream without a driver."""
import argparse
from pathlib import Path
import sys
import tempfile
import time

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from capture import check_image, machine, LAST


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accel", choices=["kvm", "tcg"], default="tcg")
    parser.add_argument("--ovmf-code", type=Path, default=Path("/usr/share/OVMF/OVMF_CODE_4M.fd"))
    parser.add_argument("--ovmf-vars", type=Path, default=Path("/usr/share/OVMF/OVMF_VARS_4M.fd"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as work:
        tmp = Path(work).resolve()
        for firmware in ("vga", "uefi"):
            iso = ROOT / "build/1024x768/boot_ui_demo.iso"
            with machine(iso, firmware, args, tmp, driven=False) as (_, qmp):
                deadline = time.monotonic() + 40
                while True:
                    path = tmp / "autoplay.ppm"
                    qmp.command("screendump", filename=str(path))
                    try:
                        with Image.open(path) as frame:
                            check_image(frame, 1024, 768, LAST, firmware)
                            # The final caret is two pixels beyond the last word.
                            x = 48 + 25 + 8*len("Once the model pages are resident, the decoder can emit its first token.")
                            if frame.getpixel((x, 64+489+16)) != (0x47, 0x76, 0x47):
                                raise ValueError("Final token has not arrived")
                        break
                    except ValueError:
                        if time.monotonic() >= deadline:
                            raise
                    time.sleep(0.25)
            print(f"{firmware}: unattended playback reached final token, QEMU exit 0", flush=True)


if __name__ == "__main__":
    main()
