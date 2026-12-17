#!/usr/bin/env python3
"""Exercise offline checkpoint evaluation through the trainer CLI."""

import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest


BINARY = Path(__file__).resolve().parents[1] / "build/asm-gpt-train"


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / "data"
        self.checkpoint = self.root / "checkpoint"

    def cli(self, *args, rc=0):
        result = subprocess.run([BINARY, *args], capture_output=True, timeout=15)
        self.assertEqual(result.returncode, rc, (args, result.stderr, result.stdout))
        return result

    def train(self, corpus, layers):
        source = self.root / "training"
        source.write_bytes(corpus)
        self.cli("--data", source, "--layers", str(layers), "--dim", "16", "--heads", "1",
                 "--hidden", "16", "--seq", "4", "--steps", "1", "--batch", "1", "-t", "1",
                 "--eval-every", "0", "--sample-every", "0", "--plain", "--save-state",
                 "--save", self.checkpoint)

    def evaluate(self, corpus, *args):
        self.data.write_bytes(corpus)
        output = self.cli("--load", self.checkpoint, "--eval-file", self.data, "-t", "1", *args)
        result = re.fullmatch(rb"eval_loss=(\d+\.\d+) \| targets=(\d+)\n", output.stdout)
        self.assertIsNotNone(result, output.stdout)
        return float(result[1]), int(result[2])

    def test_every_target_has_equal_weight_including_the_short_final_chunk(self):
        self.train(b"ababbaab" * 32, layers=0)
        checkpoint = bytearray(self.checkpoint.read_bytes())
        # With unit embeddings and final RMS weights, every input gives the
        # same two logits (+1, -1) scaled by the RMS epsilon.
        weights = [1.] * 48 + [1.] + [0.] * 15 + [-1.] + [0.] * 15
        struct.pack_into("<80f", checkpoint, 576, *weights)
        eps, = struct.unpack_from("<f", checkpoint, 48)
        delta = 2 / math.sqrt(1 + eps)
        corpus = b"aaabaababb"  # 4 + 4 + 1 targets, with different first and last bytes
        expected = sum(math.log1p(math.exp(delta if byte == ord("b") else -delta))
                       for byte in corpus[1:]) / 9

        for data in (checkpoint, checkpoint[:576 + 4 * len(weights)]):
            self.checkpoint.write_bytes(data)
            loss, targets = self.evaluate(corpus)
            self.assertEqual(targets, 9)
            self.assertAlmostEqual(loss, expected, delta=2e-5)
            self.assertEqual(self.checkpoint.read_bytes(), data)
            self.assertEqual(self.data.read_bytes(), corpus)

    def test_real_transformer_matches_weighted_context_chunks(self):
        self.train(bytes(range(256)) * 2, layers=1)
        corpus = bytes([1, 2, 100, 20, 2, 37, 110, 2, 3, 255])
        chunks = [self.evaluate(corpus[i:i + 5]) for i in range(0, len(corpus) - 1, 4)]
        loss, targets = self.evaluate(corpus, "-t", "2")
        self.assertEqual(targets, len(corpus) - 1)
        self.assertAlmostEqual(loss, sum(loss * n for loss, n in chunks) / targets, delta=2e-6)

    def test_sliding_windows_score_only_new_targets(self):
        self.train(bytes(range(32)) * 16, layers=1)
        corpus = bytes([1, 7, 3, 4, 8, 2, 17, 15, 29, 30, 9, 20])
        baseline = self.evaluate(corpus)
        for stride in (1, 2, 3, 4):
            with self.subTest(stride=stride):
                total = 0
                for start in range(0, len(corpus) - 1, stride):
                    window = corpus[start:start + 5]
                    loss, n = self.evaluate(window)
                    total += loss * n
                    if start and stride < 4:
                        # Subtract the prefix already scored in the previous window.
                        prefix, count = self.evaluate(window[:5 - stride])
                        total -= prefix * count
                    if start + 5 >= len(corpus):
                        break
                loss, n = self.evaluate(corpus, "--eval-stride", str(stride), "-t", "2")
                self.assertEqual(n, len(corpus) - 1)
                self.assertAlmostEqual(loss, total / n, delta=3e-6)
                if stride == 4:
                    self.assertEqual((loss, n), baseline)

    def test_eval_stride_bounds(self):
        self.train(b"ab" * 128, layers=1)
        self.assertEqual(self.evaluate(b"aba", "--eval-stride", "1"), self.evaluate(b"aba"))
        for value in ("0", "5", "-1", "1x", "18446744073709551616"):
            result = self.cli("--load", self.checkpoint, "--eval-file", self.data,
                              "--eval-stride", value, rc=2)
            self.assertIn(b"stride", result.stderr)
            self.assertEqual(result.stdout, b"")
        self.cli("--data", self.data, "--eval-stride", "1", rc=2)

    def test_cross_entropy_keeps_log_partition_at_large_common_offset(self):
        for vocab in (2, 9):  # scalar only, then a vector and a scalar tail
            corpus = bytes(range(65, 65 + vocab)) * 32
            self.train(corpus, layers=0)
            checkpoint = bytearray(self.checkpoint.read_bytes())
            for offset in (0, 2**55):
                with self.subTest(vocab=vocab, offset=offset):
                    # Unit embeddings and RMS weights give every class the same
                    # logit for every input, so cross entropy is always ln(V).
                    weights = [1.] * ((vocab + 1) * 16) + ([offset] + [0.] * 15) * vocab
                    struct.pack_into(f"<{len(weights)}f", checkpoint, 576, *weights)
                    self.checkpoint.write_bytes(checkpoint)
                    loss, targets = self.evaluate(corpus[:13])
                    self.assertEqual(targets, 12)
                    self.assertAlmostEqual(loss, math.log(vocab), delta=1e-6)

                    self.data.write_bytes(corpus)
                    result = self.cli("--data", self.data, "--load", self.checkpoint,
                                      "--steps", "1", "--batch", "2", "--lr", "0", "-t", "1",
                                      "--eval-every", "1", "--eval-batches", "2",
                                      "--sample-every", "0", "--plain")
                    losses = re.findall(rb"(?:train|val)_loss=(\d+\.\d+)", result.stdout)
                    self.assertEqual(len(losses), 3, result.stdout)
                    for logged_loss in losses:
                        self.assertAlmostEqual(float(logged_loss), math.log(vocab), delta=5e-5)

    def test_out_of_range_loss_cannot_be_mistaken_for_zero(self):
        self.train(b"ab" * 128, layers=0)
        checkpoint = bytearray(self.checkpoint.read_bytes())
        weights = [1.] * 48 + [1e13] + [0.] * 15 + [-1e13] + [0.] * 15
        struct.pack_into("<80f", checkpoint, 576, *weights)
        self.checkpoint.write_bytes(checkpoint)
        self.data.write_bytes(b"ab")
        result = self.cli("--load", self.checkpoint, "--eval-file", self.data, "-t", "1", rc=3)
        self.assertIn(b"out of range", result.stderr)
        self.assertEqual(result.stdout, b"")

    def test_bad_eval_inputs_are_rejected_without_a_score(self):
        self.train(b"ab" * 128, layers=1)
        args = ("--load", self.checkpoint, "--eval-file", self.data, "-t", "1")
        for corpus, error in ((b"a", b"at least two bytes"), (b"abababbac", b"absent")):
            with self.subTest(corpus=corpus):
                self.data.write_bytes(corpus)
                result = self.cli(*args, rc=3)
                self.assertIn(error, result.stderr)
                self.assertEqual(result.stdout, b"")
        self.data.write_bytes(b"abababbac")
        result = self.cli(*args, "--eval-stride", "2", rc=3)
        self.assertIn(b"absent", result.stderr)
        self.assertEqual(result.stdout, b"")
        self.data.write_bytes(b"abba")
        for conflicting in (("--sample-only",), ("--data", self.data), ("--save", self.data)):
            self.cli(*args, *conflicting, rc=2)
        self.cli("--eval-file", self.data, rc=2)


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        BINARY = Path(sys.argv.pop(1)).resolve()
    unittest.main()
