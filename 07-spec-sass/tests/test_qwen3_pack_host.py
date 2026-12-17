"""CPU regression tests for packs built from small Qwen3 checkpoints."""

import ctypes
import json
import os
import shutil
import stat
import struct
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier

import numpy as np

from spec_sass.qwen3_q4k import prepare_or_load_qwen3_q4k, upload_qwen3_to_gpu


def _half(shape, value):
    return np.full(shape, value, dtype="<f2")


def _write_safetensors(path, tensors):
    index = {}
    payload = bytearray()
    for name, tensor in tensors.items():
        start = len(payload)
        payload.extend(tensor.tobytes())
        index[name] = {"dtype": "F16", "shape": list(tensor.shape), "data_offsets": [start, len(payload)]}
    header = json.dumps(index).encode("utf-8")
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)


def _write_model(path, embed_value, *, sharded=False, untied=False, intermediate_size=256):
    path.mkdir()
    cfg = {
        "model_type": "qwen3", "hidden_size": 256, "intermediate_size": intermediate_size,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128,
        "vocab_size": 8, "num_hidden_layers": 1, "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0, "tie_word_embeddings": not untied,
    }
    (path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    embedding = {"model.embed_tokens.weight": _half((8, 256), embed_value)}
    remaining = {"model.norm.weight": _half((256,), 1)}
    if untied:
        remaining["lm_head.weight"] = _half((8, 256), -embed_value)
    for name, shape in {
        "self_attn.q_proj": (256, 256), "self_attn.k_proj": (128, 256),
        "self_attn.v_proj": (128, 256), "self_attn.o_proj": (256, 256),
        "mlp.gate_proj": (intermediate_size, 256), "mlp.up_proj": (intermediate_size, 256),
        "mlp.down_proj": (256, intermediate_size),
        "input_layernorm": (256,), "post_attention_layernorm": (256,),
        "self_attn.q_norm": (128,), "self_attn.k_norm": (128,),
    }.items():
        remaining[f"model.layers.0.{name}.weight"] = _half(shape, 1)
    if not sharded:
        _write_safetensors(path / "model.safetensors", {**embedding, **remaining})
        return
    shards = {"model-00001-of-00002.safetensors": embedding, "model-00002-of-00002.safetensors": remaining}
    for name, tensors in shards.items():
        _write_safetensors(path / name, tensors)
    weight_map = {key: name for name, tensors in shards.items() for key in tensors}
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")


def _overwrite_weight(path, name, value):
    before = path.stat()
    with path.open("r+b") as f:
        size, = struct.unpack("<Q", f.read(8))
        meta = json.loads(f.read(size))[name]
        f.seek(8 + size + meta["data_offsets"][0])
        f.write(_half(meta["shape"], value).tobytes())
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def _update_pack_header(path, update):
    with path.open("r+b") as f:
        size, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
        update(header)
        f.seek(8)
        f.write(json.dumps(header).encode("utf-8").ljust(size, b" "))


def _read_packed_tensor(f, name):
    f.seek(0)
    size, = struct.unpack("<Q", f.read(8))
    offset, nbytes, dtype, shape = json.loads(f.read(size))[name]
    f.seek(8 + size + offset)
    return np.frombuffer(f.read(nbytes), dtype={"f16": "<f2", "q4k": "u1"}[dtype]).reshape(shape)


class _RecordingRuntime:
    handle = 1

    def __init__(self):
        self.lib = self
        self.globals = None

    def qwen3_init_model_h(self, *args):
        return 0

    def qwen3_upload_globals_h(self, _handle, embedding, lm_head, _norm):
        self.globals = tuple(np.frombuffer(ctypes.string_at(ptr, 2), dtype="<f2")[0]
                             for ptr in (embedding, lm_head))
        return 0

    def qwen3_upload_layer_h(self, *args):
        return 0


class TestQwen3PackHost(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "shared.pack"

    def test_cache_destination_cannot_replace_model_inputs(self):
        cases = (
            ("single", "model.safetensors", False, None),
            ("shard", "model-00002-of-00002.safetensors", True, None),
            ("index", "model.safetensors.index.json", True, None),
            ("absent index", "model.safetensors.index.json", False, None),
            ("config", "config.json", False, None),
            ("tokenizer", "tokenizer.json", False, None),
            ("hardlink", "model.safetensors", False, os.link),
            ("symlink", "model.safetensors", False, os.symlink),
        )
        for i, (name, filename, sharded, link) in enumerate(cases):
            with self.subTest(name=name):
                model = self.root / f"model-{i}"
                _write_model(model, 2, sharded=sharded)
                source = model / filename
                if name == "tokenizer":
                    source.write_text('{"model": {"vocab": {}, "merges": []}}', encoding="utf-8")
                before = source.read_bytes() if source.exists() else None
                destination = source
                if link is not None:
                    destination = self.root / f"alias-{i}.pack"
                    link(source, destination)

                with self.assertRaisesRegex(ValueError, "cache path.*model input"):
                    with prepare_or_load_qwen3_q4k(model, destination, progress_cb=self.fail):
                        self.fail("Accepted a model input as a cache destination")
                if before is None:
                    self.assertFalse(source.exists())
                else:
                    self.assertEqual(source.read_bytes(), before)
                    self.assertTrue(destination.samefile(source))

    def test_reuses_pack_for_unchanged_checkpoint(self):
        model = self.root / "model"
        _write_model(model, 2)
        with prepare_or_load_qwen3_q4k(model, self.cache) as (_, original):
            written = os.fstat(original.fileno())

        with prepare_or_load_qwen3_q4k(model, self.cache, progress_cb=self.fail) as (_, existing):
            cached = os.fstat(existing.fileno())
            self.assertEqual((cached.st_ino, cached.st_mtime_ns), (written.st_ino, written.st_mtime_ns))
            np.testing.assert_array_equal(_read_packed_tensor(existing, "embed_tokens"), _half((8, 256), 2))
            np.testing.assert_array_equal(_read_packed_tensor(existing, "lm_head"), _half((8, 256), 2))

    def test_reuses_pack_for_copied_shards_with_different_metadata(self):
        model, copy = self.root / "model", self.root / "copy"
        _write_model(model, 2, sharded=True)
        shutil.copytree(model, copy)
        for shard in model.glob("*.safetensors"):
            copied = copy / shard.name
            old = shard.stat()
            os.utime(copied, ns=(old.st_atime_ns, old.st_mtime_ns - 4_000_000_000))
            self.assertNotEqual(copied.stat().st_ino, old.st_ino)
            self.assertNotEqual(copied.stat().st_mtime_ns, old.st_mtime_ns)

        with prepare_or_load_qwen3_q4k(model, self.cache) as (_, original):
            with prepare_or_load_qwen3_q4k(copy, self.cache, progress_cb=self.fail) as (_, reused):
                self.assertEqual(os.fstat(reused.fileno()).st_ino, os.fstat(original.fileno()).st_ino)
                np.testing.assert_array_equal(_read_packed_tensor(reused, "embed_tokens"), _half((8, 256), 2))

    def test_changed_sampled_weights_invalidate_pack_at_same_size_and_mtime(self):
        model = self.root / "model"
        _write_model(model, 2)
        source = model / "model.safetensors"
        before = source.stat()
        with prepare_or_load_qwen3_q4k(model, self.cache) as (_, original):
            _overwrite_weight(source, "model.embed_tokens.weight", 4)
            after = source.stat()
            self.assertEqual((before.st_size, before.st_mtime_ns), (after.st_size, after.st_mtime_ns))
            with prepare_or_load_qwen3_q4k(model, self.cache) as (_, updated):
                self.assertNotEqual(os.fstat(updated.fileno()).st_ino, os.fstat(original.fileno()).st_ino)
                np.testing.assert_array_equal(_read_packed_tensor(updated, "embed_tokens"), _half((8, 256), 4))

    def test_full_hash_detects_unsampled_weight_change(self):
        model = self.root / "model"
        _write_model(model, 2, intermediate_size=2048)
        with prepare_or_load_qwen3_q4k(model, self.cache, full_hash=True) as (_, f):
            previous = _read_packed_tensor(f, "L0.mlp.up_proj")

        _overwrite_weight(model / "model.safetensors", "model.layers.0.mlp.up_proj.weight", 4)
        with prepare_or_load_qwen3_q4k(model, self.cache, progress_cb=self.fail) as (_, f):
            np.testing.assert_array_equal(_read_packed_tensor(f, "L0.mlp.up_proj"), previous)
        with prepare_or_load_qwen3_q4k(model, self.cache, full_hash=True) as (_, f):
            self.assertFalse(np.array_equal(_read_packed_tensor(f, "L0.mlp.up_proj"), previous))

    def test_pack_only_reuses_identified_pack_and_reports_unverified_binding(self):
        model = self.root / "model"
        _write_model(model, 2, untied=True)
        with prepare_or_load_qwen3_q4k(model, self.cache) as (_, original):
            (model / "model.safetensors").unlink()
            stderr = StringIO()
            with redirect_stderr(stderr), prepare_or_load_qwen3_q4k(model, self.cache) as (cfg, reused):
                self.assertEqual(os.fstat(reused.fileno()).st_ino, os.fstat(original.fileno()).st_ino)
                rt = _RecordingRuntime()
                upload_qwen3_to_gpu(rt, cfg, reused)
                self.assertEqual(rt.globals, (2, -2))
            self.assertIn("binding was not re-verified", stderr.getvalue())
        with self.assertRaises(FileNotFoundError), prepare_or_load_qwen3_q4k(model, self.cache, full_hash=True):
            self.fail("Full hashing ran without the source")

    def test_missing_indexed_shard_allows_pack_but_malformed_source_does_not(self):
        model = self.root / "model"
        _write_model(model, 2, sharded=True)
        with prepare_or_load_qwen3_q4k(model, self.cache):
            pass
        shard = model / "model-00001-of-00002.safetensors"
        shard.unlink()
        notices = []
        with prepare_or_load_qwen3_q4k(model, self.cache, progress_cb=notices.append) as (_, f):
            np.testing.assert_array_equal(_read_packed_tensor(f, "embed_tokens"), _half((8, 256), 2))
        self.assertIn("binding was not re-verified", "".join(notices))
        shard.write_bytes(b"invalid")
        with self.assertRaises(ValueError), prepare_or_load_qwen3_q4k(model, self.cache):
            self.fail("Reused pack despite a malformed source")

    def test_legacy_pack_only_still_works_and_is_upgraded_with_weights(self):
        model = self.root / "model"
        _write_model(model, 2)
        source = model / "model.safetensors"
        detached = self.root / "detached"
        with prepare_or_load_qwen3_q4k(model, self.cache):
            pass
        _update_pack_header(self.cache, lambda header: header.pop("__source__"))
        source.rename(detached)
        stderr = StringIO()
        with redirect_stderr(stderr), prepare_or_load_qwen3_q4k(model, self.cache) as (cfg, f):
            rt = _RecordingRuntime()
            upload_qwen3_to_gpu(rt, cfg, f)
            self.assertEqual(rt.globals, (2, 2))
        self.assertIn("binding was not re-verified", stderr.getvalue())
        detached.rename(source)
        with self.cache.open("rb") as legacy:
            with prepare_or_load_qwen3_q4k(model, self.cache) as (_, rebuilt):
                self.assertNotEqual(os.fstat(rebuilt.fileno()).st_ino, os.fstat(legacy.fileno()).st_ino)

    def test_invalid_pack_requires_source_to_rebuild(self):
        model = self.root / "model"
        _write_model(model, 2)
        source = model / "model.safetensors"
        detached = self.root / "detached"
        cases = {
            "unidentified": lambda h: h["__source__"].pop("fingerprint"),
            "wrong tensor length": lambda h: h["final_norm"].__setitem__(1, 4),
            "out of bounds": lambda h: h["lm_head"].__setitem__(0, 1 << 32),
        }
        for name, damage in cases.items():
            with self.subTest(name=name):
                with prepare_or_load_qwen3_q4k(model, self.cache):
                    pass
                _update_pack_header(self.cache, damage)
                source.rename(detached)
                with self.assertRaises(FileNotFoundError), prepare_or_load_qwen3_q4k(model, self.cache):
                    self.fail("Reused an invalid pack")
                detached.rename(source)
                with self.cache.open("rb") as damaged:
                    with prepare_or_load_qwen3_q4k(model, self.cache) as (cfg, f):
                        self.assertNotEqual(os.fstat(f.fileno()).st_ino, os.fstat(damaged.fileno()).st_ino)
                        rt = _RecordingRuntime()
                        upload_qwen3_to_gpu(rt, cfg, f)
                        self.assertEqual(rt.globals, (2, 2))

    def test_pack_only_rejects_mismatched_config_even_with_same_geometry(self):
        model = self.root / "model"
        _write_model(model, 2)
        with prepare_or_load_qwen3_q4k(model, self.cache) as (cfg, _):
            cfg["rope_theta"] *= 2
        (model / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (model / "model.safetensors").unlink()
        with self.assertRaises(FileNotFoundError), prepare_or_load_qwen3_q4k(model, self.cache):
            self.fail("Reused pack with a different config")

    def test_upload_keeps_its_verified_pack_when_path_is_replaced(self):
        first, second = self.root / "first", self.root / "second"
        _write_model(first, 2, untied=True)
        _write_model(second, 4, untied=True)
        with prepare_or_load_qwen3_q4k(first, self.cache):
            pass
        with prepare_or_load_qwen3_q4k(first, self.cache, progress_cb=self.fail) as (first_cfg, first_pack):
            with prepare_or_load_qwen3_q4k(second, self.cache) as (second_cfg, second_pack):
                for cfg, pack, value in ((first_cfg, first_pack, 2), (second_cfg, second_pack, 4)):
                    rt = _RecordingRuntime()
                    upload_qwen3_to_gpu(rt, cfg, pack)
                    self.assertEqual(rt.globals, (value, -value))

    def test_concurrent_writes_publish_complete_packs(self):
        first, second = self.root / "first", self.root / "second"
        _write_model(first, 2)
        _write_model(second, 4)
        writers = Barrier(2, timeout=5)

        def pack(model):
            def progress(message):
                if message.startswith("Quantizing globals"):
                    writers.wait()
            with prepare_or_load_qwen3_q4k(model, self.cache, progress_cb=progress) as (_, f):
                return _read_packed_tensor(f, "embed_tokens")

        with ThreadPoolExecutor(2) as pool:
            a = pool.submit(pack, first)
            b = pool.submit(pack, second)
            np.testing.assert_array_equal(a.result(), _half((8, 256), 2))
            np.testing.assert_array_equal(b.result(), _half((8, 256), 4))
        self.assertEqual(list(self.root.glob("*.tmp")), [])
        with self.cache.open("rb") as f:
            remaining = _read_packed_tensor(f, "embed_tokens")
        self.assertTrue(any(np.array_equal(remaining, _half((8, 256), value)) for value in (2, 4)))

    def test_repacking_uses_normal_file_creation_permissions(self):
        first, second = self.root / "first", self.root / "second"
        _write_model(first, 2)
        _write_model(second, 4)
        previous = os.umask(0o022)
        try:
            for source in (first, second):
                with prepare_or_load_qwen3_q4k(source, self.cache):
                    self.assertEqual(stat.S_IMODE(self.cache.stat().st_mode), 0o644)
        finally:
            os.umask(previous)

    def test_replacement_shard_changes_weights_and_keeps_other_packed_tensors(self):
        model = self.root / "sharded"
        _write_model(model, 2, sharded=True)
        with prepare_or_load_qwen3_q4k(model, self.cache) as (_, f):
            projection = _read_packed_tensor(f, "L0.self_attn.q_proj")

        replacement = self.root / "replacement.safetensors"
        _write_safetensors(replacement, {"model.embed_tokens.weight": _half((8, 256), 8)})
        replacement.replace(model / "model-00001-of-00002.safetensors")
        with prepare_or_load_qwen3_q4k(model, self.cache) as (_, result):
            np.testing.assert_array_equal(_read_packed_tensor(result, "embed_tokens"), _half((8, 256), 8))
            np.testing.assert_array_equal(_read_packed_tensor(result, "L0.self_attn.q_proj"), projection)


if __name__ == "__main__":
    unittest.main()
