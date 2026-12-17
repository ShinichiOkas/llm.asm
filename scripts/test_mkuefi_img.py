"""Test raw UEFI image publication without a privileged mount."""

import io
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import mkuefi_img


class ImageOutputTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(os.umask, os.umask(0o022))
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.loader = self.root / "BOOTX64.EFI"
        self.kernel = self.root / "kernel.elf"
        self.model = self.root / "model.asmbin"
        self.image = self.root / "disk.img"
        self.loader.write_bytes(b"loader")
        self.kernel.write_bytes(b"kernel")
        data = bytearray(40 << 10)
        data[:4] = b"ASML"
        struct.pack_into("<Q", data, 104, len(data))
        data[-5:] = b"tail!"
        self.model.write_bytes(data)
        self.argv = [mkuefi_img.__file__, "--loader", str(self.loader), "--kernel",
                     str(self.kernel), "--model", str(self.model), "--out", str(self.image),
                     "--chunk-size", "32768"]

    def test_alias_output_refused_without_replacing_model(self):
        original = self.model.read_bytes()
        os.link(self.model, self.image)
        result = subprocess.run([sys.executable, *self.argv], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.model.read_bytes(), original)
        self.assertTrue(self.image.samefile(self.model))

    def test_short_read_leaves_previous_image_and_no_partial_file(self):
        self.image.write_bytes(b"previous image")
        self.image.chmod(0o600)
        paths = set(self.root.iterdir())
        real_open = open

        # The model header and first chunk are readable. Fail during the second
        # chunk, after the image already contains the boot files and first chunk.
        model_reads = 0
        partial_modes = []

        def open_input(path, mode):
            nonlocal model_reads
            if path == str(self.model) and mode == "rb":
                model_reads += 1
                if model_reads == 3:
                    partial_modes.extend(stat.S_IMODE(p.stat().st_mode)
                                         for p in self.root.iterdir() if p not in paths)
                    return io.BytesIO()
            return real_open(path, mode)

        with patch.object(sys, "argv", self.argv), patch.object(mkuefi_img, "open", open_input, create=True):
            with self.assertRaisesRegex(SystemExit, "short read"):
                mkuefi_img.main()
        self.assertEqual(self.image.read_bytes(), b"previous image")
        self.assertEqual(stat.S_IMODE(self.image.stat().st_mode), 0o600)
        self.assertEqual(set(self.root.iterdir()), paths)
        for mode in partial_modes:
            self.assertEqual(mode & 0o077, 0, f"partial image had mode {mode:04o}")

    def test_read_only_image_refused(self):
        self.image.write_bytes(b"previous image")
        self.image.chmod(0o444)
        paths = set(self.root.iterdir())
        result = subprocess.run([sys.executable, *self.argv], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("image destination is not writable", result.stderr)
        self.assertEqual(self.image.read_bytes(), b"previous image")
        self.assertEqual(stat.S_IMODE(self.image.stat().st_mode), 0o444)
        self.assertEqual(set(self.root.iterdir()), paths)

    def test_success_replaces_image_and_emits_both_model_chunks(self):
        self.image.write_bytes(b"previous image")
        self.image.chmod(0o600)
        entries = set(self.root.iterdir())
        result = subprocess.run([sys.executable, *self.argv], capture_output=True, text=True, check=True)
        self.assertIn("2 chunk(s)", result.stdout)
        with self.image.open("rb") as f:
            mbr = f.read(512)
            self.assertEqual((mbr[450], mbr[510:]), (0xef, b"\x55\xaa"))
            partition, = struct.unpack_from("<I", mbr, 454)
            f.seek(partition * 512)
            bpb = f.read(512)
            sectors_per_cluster = bpb[13]
            reserved, = struct.unpack_from("<H", bpb, 14)
            fat_sectors, = struct.unpack_from("<I", bpb, 36)
            data = (partition + reserved + bpb[16] * fat_sectors) * 512
            payloads = {}
            for cluster in range(2, 12):
                off = data + (cluster - 2) * sectors_per_cluster * 512
                f.seek(off)
                block = f.read(sectors_per_cluster * 512)
                for name in (b"MODEL   000", b"MODEL   001"):
                    entry = block.find(name)
                    if entry >= 0:
                        lo, size = struct.unpack_from("<HI", block, entry + 26)
                        f.seek(data + (lo - 2) * sectors_per_cluster * 512)
                        payloads[name] = f.read(size)
        self.assertEqual(b"".join(payloads[k] for k in sorted(payloads)), self.model.read_bytes())
        self.assertEqual(stat.S_IMODE(self.image.stat().st_mode), 0o600)
        self.assertEqual(set(self.root.iterdir()), entries)


if __name__ == "__main__":
    unittest.main()
