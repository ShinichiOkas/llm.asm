#!/usr/bin/env python3
"""Bound checkpoint reads while preserving every Qwen3.5 projection's row order."""
import contextlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import export_weights as ew
import test_verify_export_qwen35 as fixture


def compact_tokenizer():
    vocab = {symbol: i for i, symbol in enumerate(ew.bytes_to_unicode().values())}
    vocab.update({"user": 256, "assistant": 257, "\u010a\u010a": 258})
    added = [{"content": token, "id": 259 + i} for i, token in enumerate(
        ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"))]
    return {"model": {"vocab": vocab, "merges": []}, "added_tokens": added}


def make_checkpoint(root, tied, gate):
    with patch.object(fixture.ms, "VOCAB_SIZE", 512), \
            patch.object(fixture.ms, "make_tokenizer", compact_tokenizer):
        fixture.make(str(root), 1, 2, tied)
    config = json.loads((root / "config.json").read_text())
    config["text_config"]["attn_output_gate"] = gate
    (root / "config.json").write_text(json.dumps(config))
    ck = ew.Checkpoint(str(root))
    tensors = {name: ck.read_f32(name) for name in ck.tensors}
    ck.close()
    prefix = "model.language_model."
    if tied:
        tensors["lm_head.weight"] = tensors[prefix + "embed_tokens.weight"].copy()
    if not gate:
        name = prefix + "layers.3.self_attn.q_proj.weight"
        tensors[name] = tensors[name].reshape(fixture.NH, 2, fixture.HD, fixture.D)[:, 0].reshape(-1, fixture.D)
    header, parts, offset = {}, [], 0
    for name, tensor in tensors.items():
        raw = tensor.astype("<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(tensor.shape), "data_offsets": [offset, offset + len(raw)]}
        parts.append(raw)
        offset += len(raw)
    data = json.dumps(header).encode()
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(data)) + data + b"".join(parts))
    return config, tensors


class StreamingExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def check_export(self, quant, scale_dtype, tied, gate, keep=()):
        model = self.root / "checkpoint"
        config, tensors = make_checkpoint(model, tied, gate)
        output = self.root / "model.asmbin"
        budget = fixture.D * 13  # crosses head boundaries and gives wide rows fewer rows per read
        reads = []
        read_rows = ew.Checkpoint.read_rows_f32

        def bounded_read(ck, name, start, end):
            shape = ck.shape(name)
            if len(shape) == 2:
                elements = (end - start) * shape[1]
                self.assertLessEqual(elements, max(budget, shape[1]), name)
                reads.append((name, elements))
            return read_rows(ck, name, start, end)

        with patch.object(ew, "CHUNK_ELEMS", budget), \
                patch.object(ew.Checkpoint, "read_rows_f32", bounded_read), contextlib.redirect_stdout(io.StringIO()):
            ew.export_model_v3(str(model), str(output), quant=quant, scale_dtype=scale_dtype, q8_keep=keep)
        blob = output.read_bytes()
        prefix = "model.language_model."
        slot_groups = {2: "qkv", 3: "o", 4: "gate_up", 5: "down"}

        def encoded(matrices, slot=None):
            if quant == "q4_0" and slot is not None and slot_groups[slot] not in keep:
                return b"".join(ew.quantize_matrix_q4_0_row_split(m) for m in matrices)
            return b"".join(ew.quantize_matrix_q8_0_row_split(m, scale_dtype) for m in matrices)

        def check_bytes(offset, expected):
            self.assertEqual(blob[offset:offset + len(expected)], expected)

        off_embed, = struct.unpack_from("<Q", blob, 72)
        check_bytes(off_embed, encoded([tensors[prefix + "embed_tokens.weight"]]))
        if not tied:
            off_head, = struct.unpack_from("<Q", blob, 112)
            check_bytes(off_head, encoded([tensors["lm_head.weight"]]))
        table, = struct.unpack_from("<Q", blob, 128)
        for layer, kind in enumerate(config["text_config"]["layer_types"]):
            slots = struct.unpack_from("<16Q", blob, table + layer * ew.DESC_STRIDE + 8)
            p = prefix + f"layers.{layer}."
            if kind == "full_attention":
                a = p + "self_attn."
                q = tensors[a + "q_proj.weight"]
                if gate:
                    q = q.reshape(fixture.NH, 2, fixture.HD, fixture.D)
                    q, g = q[:, 0].reshape(-1, fixture.D), q[:, 1].reshape(-1, fixture.D)
                qkv = [q, tensors[a + "k_proj.weight"], tensors[a + "v_proj.weight"]] + ([g] if gate else [])
                out = tensors[a + "o_proj.weight"]
            else:
                a = p + "linear_attn."
                qkv = [tensors[a + "in_proj_qkv.weight"], tensors[a + "in_proj_z.weight"]]
                out = tensors[a + "out_proj.weight"]
            check_bytes(slots[2], encoded(qkv, 2))
            check_bytes(slots[3], encoded([out], 3))
            check_bytes(slots[4], encoded([tensors[p + "mlp.gate_proj.weight"], tensors[p + "mlp.up_proj.weight"]], 4))
            check_bytes(slots[5], encoded([tensors[p + "mlp.down_proj.weight"]], 5))
        self.assertTrue(any("q_proj.weight" in name for name, _ in reads))
        return model, output

    def test_q8_fp16_gated_tied_with_explicit_head(self):
        self.check_export("q8_0", "fp16", True, True)

    def test_q8_fp32_ungated_untied(self):
        self.check_export("q8_0", "fp32", False, False)

    def test_q4_gated_tied_with_explicit_head(self):
        self.check_export("q4_0", "fp16", True, True)

    def test_mixed_q4_ungated_untied(self):
        self.check_export("q4_0", "fp16", False, False, keep=("qkv", "down"))

    def test_tied_comparison_checks_last_chunk(self):
        model = self.root / "checkpoint"
        make_checkpoint(model, True, True)
        ck = ew.Checkpoint(str(model))
        end = ck._get("lm_head.weight")[-1]
        ck.close()
        with (model / "model.safetensors").open("r+b") as file:
            file.seek(end - 4)
            file.write(struct.pack("<f", 100.0))
        output = self.root / "model.asmbin"
        with patch.object(ew, "CHUNK_ELEMS", fixture.D * 13), contextlib.redirect_stdout(io.StringIO()), \
                self.assertRaisesRegex(AssertionError, "tie_word_embeddings=True but diff="):
            ew.export_model_v3(str(model), str(output))
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
