import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("merge_safetensors.py")


def make_shard(path, name, data):
    header = json.dumps({name: {"dtype": "U8", "shape": [len(data)],
                                "data_offsets": [0, len(data)]}}).encode()
    write_shard(path, header, data)


def write_shard(path, header, data):
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + data)


class MergeSafetensorsTests(unittest.TestCase):
    def test_rejects_output_aliases_without_changing_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "shard.safetensors"
            make_shard(shard, "x", b"abc")
            original = shard.read_bytes()
            symlink = Path(tmp) / "symlink"
            symlink.symlink_to(shard)
            hardlink = Path(tmp) / "hardlink"
            os.link(shard, hardlink)
            for output in (shard, symlink, hardlink):
                with self.subTest(output=output):
                    result = subprocess.run([sys.executable, SCRIPT, output, shard],
                                            capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("output must not be an input shard", result.stderr)
                    self.assertEqual(shard.read_bytes(), original)

    def test_rejects_duplicate_tensors_without_replacing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second, output = (Path(tmp) / name for name in ("a", "b", "out"))
            make_shard(first, "x", b"abc")
            make_shard(second, "x", b"def")
            duplicate = Path(tmp) / "duplicate"
            # A dict would discard the first "x" before we even write the shard.
            write_shard(duplicate,
                        b'{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},'
                        b'"x":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}', b"ab")
            for inputs in ((first, second), (first, first), (duplicate,)):
                originals = [path.read_bytes() for path in inputs]
                for previous in (None, b"previous good output"):
                    with self.subTest(inputs=inputs, previous=previous):
                        if previous is None:
                            output.unlink(missing_ok=True)
                        else:
                            output.write_bytes(previous)
                        entries = set(Path(tmp).iterdir())
                        result = subprocess.run([sys.executable, SCRIPT, output, *inputs],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 2)
                        self.assertIn("duplicate tensor 'x'", result.stderr)
                        self.assertEqual(output.read_bytes() if output.exists() else None, previous)
                        self.assertEqual([path.read_bytes() for path in inputs], originals)
                        self.assertEqual(set(Path(tmp).iterdir()), entries)

    def test_rejects_duplicate_tensor_fields_without_replacing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard, output = Path(tmp) / "shard", Path(tmp) / "out"
            # Both occurrences are valid on their own, even when the values agree.
            for field, value in (("data_offsets", "[0,1]"), ("dtype", '"I8"'), ("shape", "[]")):
                header = ('{"x":{"%s":%s,"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'
                          % (field, value))
                write_shard(shard, header.encode(), b"a")
                original = shard.read_bytes()
                for previous in (None, b"previous good output"):
                    with self.subTest(field=field, previous=previous):
                        if previous is None:
                            output.unlink(missing_ok=True)
                        else:
                            output.write_bytes(previous)
                        result = subprocess.run([sys.executable, SCRIPT, output, shard],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 2)
                        self.assertIn(f"duplicate field {field!r} in tensor 'x'", result.stderr)
                        self.assertIn(str(shard), result.stderr)
                        self.assertEqual(output.read_bytes() if output.exists() else None, previous)
                        self.assertEqual(shard.read_bytes(), original)

    def test_rejects_arrays_in_place_of_header_objects(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard, output = Path(tmp) / "shard", Path(tmp) / "out"
            for header in (b'[]', b'{"x":[["dtype","U8"],["shape",[1]],["data_offsets",[0,1]]]}'):
                with self.subTest(header=header):
                    write_shard(shard, header, b"a")
                    result = subprocess.run([sys.executable, SCRIPT, output, shard],
                                            capture_output=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertFalse(output.exists())

    def test_shape_must_describe_the_indexed_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard, output = Path(tmp) / "shard", Path(tmp) / "out"
            for dtype, shape in (("F32", [2]), ("BF16", [2, 2]), ("I8", [0]), ("F16", [-2]),
                                 ("U8", [True, 4]), ("F32", {}), (None, [4])):
                with self.subTest(dtype=dtype, shape=shape):
                    header = {"x": {"dtype": dtype, "shape": shape, "data_offsets": [0, 4]}}
                    write_shard(shard, json.dumps(header).encode(), b"data")
                    output.write_bytes(b"previous")
                    result = subprocess.run([sys.executable, SCRIPT, output, shard], capture_output=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(b"tensor 'x'", result.stderr)
                    self.assertEqual(output.read_bytes(), b"previous")

            header = {"scalar": {"dtype": "F32", "shape": [], "data_offsets": [0, 4]},
                      "empty": {"dtype": "BF16", "shape": [2, 0], "data_offsets": [4, 4]}}
            write_shard(shard, json.dumps(header).encode(), b"data")
            subprocess.run([sys.executable, SCRIPT, output, shard], check=True, capture_output=True)
            self.assertTrue(output.read_bytes().endswith(b"data"))

    def test_rejects_invalid_data_offsets(self):
        for offsets in ([-1, 0], [1, 0], [1, 2], [False, 1], [0, 1.0], [0], [0, 1, 2], "01", None):
            with self.subTest(offsets=offsets):
                self.assert_rejected_layout({"x": offsets}, b"a")

    def test_rejects_overlaps_and_unindexed_bytes(self):
        self.assert_rejected_layout({"x": [0, 1], "y": [0, 1]}, b"a")
        self.assert_rejected_layout({"x": [0, 1], "y": [2, 3]}, b"abc")
        self.assert_rejected_layout({"x": [1, 2]}, b"ab")
        self.assert_rejected_layout({"x": [0, 1]}, b"ab")
        self.assert_rejected_layout({}, b"a")

    def assert_rejected_layout(self, offsets, data):
        header = {name: {"dtype": "U8", "shape": [1], "data_offsets": pair}
                  for name, pair in offsets.items()}
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            shard, output = directory / "shard", directory / "out"
            write_shard(shard, json.dumps(header).encode(), data)
            original = shard.read_bytes()
            for previous in (None, b"previous good output"):
                with self.subTest(previous=previous):
                    if previous is None:
                        output.unlink(missing_ok=True)
                    else:
                        output.write_bytes(previous)
                    entries = set(directory.iterdir())
                    result = subprocess.run([sys.executable, SCRIPT, output, shard],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("data_offsets", result.stderr)
                    self.assertIn(str(shard), result.stderr)
                    self.assertEqual(output.read_bytes() if output.exists() else None, previous)
                    self.assertEqual(shard.read_bytes(), original)
                    self.assertEqual(set(directory.iterdir()), entries)

    def test_preserves_header_order_with_empty_and_unsorted_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard, output = Path(tmp) / "shard", Path(tmp) / "out"
            header = {
                "y": {"dtype": "U8", "shape": [1], "data_offsets": [1, 2]},
                "x": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
                "empty": {"dtype": "U8", "shape": [0], "data_offsets": [1, 1]},
            }
            write_shard(shard, json.dumps(header).encode(), b"ab")
            subprocess.run([sys.executable, SCRIPT, output, shard], check=True, capture_output=True)
            merged = output.read_bytes()
            n = struct.unpack("<Q", merged[:8])[0]
            result = json.loads(merged[8:8 + n])
            self.assertEqual(result["y"]["data_offsets"], [0, 1])
            self.assertEqual(result["x"]["data_offsets"], [1, 2])
            self.assertEqual(result["empty"]["data_offsets"], [2, 2])
            self.assertEqual(merged[8 + n:], b"ba")

    def test_merges_distinct_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second, output = (Path(tmp) / name for name in ("a", "b", "out"))
            make_shard(first, "x", b"abc")
            make_shard(second, "y", b"de")
            subprocess.run([sys.executable, SCRIPT, output, first, second], check=True,
                           capture_output=True)
            merged = output.read_bytes()
            length = struct.unpack("<Q", merged[:8])[0]
            header = json.loads(merged[8:8 + length])
            self.assertEqual(header["x"]["data_offsets"], [0, 3])
            self.assertEqual(header["y"]["data_offsets"], [3, 5])
            self.assertEqual(merged[8 + length:], b"abcde")

    def test_truncated_shard_leaves_output_unchanged(self):
        for previous in (None, b"previous output"):
            with self.subTest(replace=previous is not None), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                shard, output = directory / "shard", directory / "out"
                make_shard(shard, "x", b"abc")
                complete_shard = shard.read_bytes()
                shard.write_bytes(complete_shard[:-1])
                if previous is not None:
                    output.write_bytes(previous)
                    output.chmod(0o640)
                expected_mode = (output if previous is not None else shard).stat().st_mode & 0o777
                entries = set(directory.iterdir())

                command = [sys.executable, SCRIPT, output, shard]
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("truncated shard:", result.stderr)
                self.assertEqual(output.read_bytes() if output.exists() else None, previous)
                self.assertEqual(set(directory.iterdir()), entries)

                shard.write_bytes(complete_shard)
                subprocess.run(command, check=True, capture_output=True)
                merged = output.read_bytes()
                length = struct.unpack("<Q", merged[:8])[0]
                self.assertEqual(json.loads(merged[8:8 + length]),
                                 {"x": {"dtype": "U8", "shape": [3], "data_offsets": [0, 3]}})
                self.assertEqual(merged[8 + length:], b"abc")
                self.assertEqual(output.stat().st_mode & 0o777, expected_mode)

    def test_replaces_distinct_output_through_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard, target, output = (Path(tmp) / name for name in ("shard", "target", "out"))
            make_shard(shard, "x", b"abc")
            target.write_bytes(b"previous output")
            output.symlink_to(target.name)

            subprocess.run([sys.executable, SCRIPT, output, shard], check=True,
                           capture_output=True)

            self.assertEqual(os.readlink(output), target.name)
            self.assertEqual(target.read_bytes(), shard.read_bytes())

    def test_new_output_after_symlink_parent_component(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            release = root / "release"
            (release / "current").mkdir(parents=True)
            (root / "active").symlink_to("release/current", target_is_directory=True)
            shard = root / "shard"
            make_shard(shard, "x", b"abc")

            result = subprocess.run([sys.executable, SCRIPT, root / "active/../out", shard],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((release / "out").read_bytes(), shard.read_bytes())
            self.assertEqual(set(release.iterdir()), {release / "current", release / "out"})
            self.assertFalse((root / "out").exists())

    def test_read_only_output_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard, output, link = (Path(tmp) / name for name in ("shard", "out", "link"))
            make_shard(shard, "x", b"abc")
            output.write_bytes(b"previous output")
            output.chmod(0o444)
            if os.access(output, os.W_OK):
                self.skipTest("current user has write access to mode 0444")
            link.symlink_to(output.name)

            for dest in (output, link):
                with self.subTest(dest=dest):
                    result = subprocess.run([sys.executable, SCRIPT, dest, shard],
                                            capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(output.read_bytes(), b"previous output")
                    self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o444)
                    self.assertEqual(os.readlink(link), output.name)

    def test_rejects_output_symlink_through_missing_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard, target, output = (Path(tmp) / name for name in ("shard", "target", "out"))
            make_shard(shard, "x", b"abc")
            target.write_bytes(b"previous output")
            link = Path("missing") / ".." / target.name
            output.symlink_to(link)

            result = subprocess.run([sys.executable, SCRIPT, output, shard],
                                    capture_output=True, text=True)

            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(os.readlink(output), str(link))
            self.assertEqual(target.read_bytes(), b"previous output")

    def test_rejects_fifo_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard, fifo = (Path(tmp) / name for name in ("shard", "fifo"))
            make_shard(shard, "x", b"abc")
            os.mkfifo(fifo)

            result = subprocess.run([sys.executable, SCRIPT, fifo, shard],
                                    capture_output=True, text=True, timeout=5)

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("output must be a regular file", result.stderr)
            self.assertTrue(stat.S_ISFIFO(fifo.stat().st_mode))


if __name__ == "__main__":
    unittest.main()
