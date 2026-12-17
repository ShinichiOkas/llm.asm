#!/usr/bin/env python3
"""Compare real Mini-GPT training runs across checkpoint boundaries."""

from pathlib import Path
import random
import re
import resource
import select
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest


BINARY = Path(__file__).resolve().parents[1] / "build/asm-gpt-train"
MODEL = ("--layers", "1", "--dim", "32", "--heads", "2", "--hidden", "48",
         "--seq", "9", "--batch", "2", "--lr", "0.003", "--wd", "0.2",
         "--grad-clip", "0.05", "--seed", "71", "-t", "1")
TRACE = ("--plain", "--log-every", "1", "--eval-every", "2", "--eval-batches", "2",
         "--sample-every", "3", "--sample-tokens", "8", "--prompt", "am")
STEP = re.compile(rb"^step (\d+)/(\d+) \| (.+) \| [^\n|]+ ms \(", re.M)
SAMPLE = re.compile(rb"^--- sample @ step (\d+) ---\n(.*?)\n--- end sample ---$", re.M | re.S)
STATE = struct.Struct("<4sIQQQddQQQIfffQ")


def v1_size(blob):
    n_params, = struct.unpack_from("<Q", blob, 40)
    return 64 + 512 + 4 * n_params


def advance_rng(rng, draws):
    for _ in range(draws):
        rng ^= rng >> 12
        rng ^= (rng << 25) & ((1 << 64) - 1)
        rng ^= rng >> 27
    return rng


class ResumeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / "corpus"
        self.write_corpus(71)

    def write_corpus(self, seed):
        self.data.write_text("".join(random.Random(seed).choices("and roses bloom\n!?", k=2048)),
                             encoding="ascii")

    def cli(self, *args, rc=0, **kwargs):
        result = subprocess.run([BINARY, *args], capture_output=True, timeout=30, **kwargs)
        self.assertEqual(result.returncode, rc, (args, result.stderr, result.stdout[-1000:]))
        return result.stdout

    def train(self, output, *args, state=True):
        path = self.root / output
        save = ["--save", path]
        if state:
            save.append("--save-state")
        log = self.cli("--data", self.data, *TRACE, *args, *save)
        return log, path.read_bytes()

    def check_state(self, blob, step, total, warmup, batch):
        self.assertEqual(struct.unpack_from("<4sI", blob), (b"AGPT", 1))
        self.assertEqual(struct.unpack_from("<Q", blob, 32), (step,))
        end = v1_size(blob)
        tag, version, size, _, rng, b1, b2, n, w, b, threads, *_, completed = STATE.unpack_from(blob, end)
        self.assertEqual((tag, version, size, n, w, b, threads, completed),
                         (b"TRNS", 2, self.data.stat().st_size, total, warmup, batch, 1, step))
        power1, power2 = 1.0, 1.0
        for _ in range(step):
            power1 *= 0.9
            power2 *= 0.999
        self.assertEqual((b1, b2), (power1, power2))
        self.assertNotEqual(rng, 0)
        moments = end + STATE.size
        vector_bytes = end - 576
        self.assertEqual(len(blob), moments + 2 * vector_bytes)
        self.assertTrue(any(blob[moments:moments + vector_bytes]), "first moment is all zero")
        self.assertTrue(any(blob[moments + vector_bytes:]), "second moment is all zero")
        return rng

    def compare_split(self, config, cuts, total, warmup, batch):
        direct_log, direct = self.train("direct", *config)
        split_log = b""
        previous, prev_step, prev_rng = None, 0, None
        for step in (*cuts, total):
            name = f"split-{step}"
            stop = () if step == total else ("--stop-after", str(step))
            args = config if previous is None else ("--resume", previous)
            log, split = self.train(name, *args, *stop)
            split_log += log
            rng = self.check_state(split, step, total, warmup, batch)
            if prev_rng is not None:
                self.assertEqual(rng, advance_rng(prev_rng, batch * (step - prev_step)))
            if prev_step != 0 and step != total:
                _, prefix = self.train("prefix", *config, *stop)
                self.assertTrue(split == prefix, f"checkpoint differs at step {step}")
            prev_step, prev_rng, previous = step, rng, self.root / name

        steps = STEP.findall(direct_log)
        self.assertEqual([(int(i), int(n)) for i, n, _ in steps],
                         [(i, total) for i in range(1, total + 1)])
        self.assertTrue(any(b"val_loss=" in metrics for _, _, metrics in steps))
        self.assertEqual(STEP.findall(split_log), steps)
        samples = SAMPLE.findall(direct_log)
        self.assertEqual([int(i) for i, _ in samples], [0, *range(3, total, 3), total])
        self.assertEqual(SAMPLE.findall(split_log), samples)
        self.assertTrue(split == direct, "final weights or optimizer state differ")

    def test_split_during_warmup_and_decay(self):
        self.compare_split((*MODEL, "--steps", "9", "--warmup", "3"), (2, 3, 5), 9, 3, 2)

    def test_holdout_nonperiodic_corpus_and_auto_warmup(self):
        self.write_corpus(2039)
        config = (*MODEL, "--dim", "16", "--heads", "1", "--hidden", "32",
                  "--seq", "7", "--batch", "1", "--seed", "114", "--steps", "11",
                  "--grad-clip", "0")
        self.compare_split(config, (1, 7), 11, 1, 1)

    def test_load_and_sample_legacy_and_extended_files(self):
        config = (*MODEL, "--steps", "2", "--warmup", "1")
        _, legacy = self.train("old", *config, state=False)
        _, full = self.train("full", *config)
        self.assertTrue(full[:v1_size(full)] == legacy, "v1 prefix changed")
        outputs = []
        for name in ("old", "full"):
            path = self.root / name
            sample = self.cli("--load", path, "--sample-only", "-t", "1", "--seed", "9",
                              "--sample-tokens", "8", "--prompt", "am")
            log, warm = self.train(f"warm-{name}", *config, "--load", path)
            self.check_state(warm, 2, 2, 1, 2)
            outputs.append((sample, STEP.findall(log), warm))
        self.assertEqual(outputs[0][0], outputs[1][0])
        self.assertEqual(outputs[0][1], outputs[1][1])
        self.assertTrue(outputs[0][2] == outputs[1][2], "--load restored training state")

    def test_periodic_checkpoint_survives_interruption(self):
        config = (*MODEL, "--steps", "7", "--warmup", "1")
        _, direct = self.train("direct", *config)
        self.train("rolling", *config, "--stop-after", "1")
        path = self.root / "rolling"
        cmd = [BINARY, "--data", self.data, *TRACE, "--resume", path,
               "--save-state", "--save", path, "--save-every", "2",
               "--sample-every", "2", "--sample-tokens", "0", "--prompt", "a" * 16384]
        # Backpressure during step 2's sample gives the test time to observe and
        # interrupt a running trainer before it starts step 3.
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              pipesize=4096) as proc:
            try:
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline and proc.poll() is None:
                    checkpoint = path.read_bytes()
                    if struct.unpack_from("<Q", checkpoint, 32) == (2,):
                        self.check_state(checkpoint, 2, 7, 1, 2)
                        break
                    time.sleep(0.01)
                else:
                    self.fail("no step 2 checkpoint while training was still running")
                self.assertIsNone(proc.poll())
                proc.terminate()
                self.assertEqual(proc.wait(timeout=10), -signal.SIGTERM)
                self.assertEqual(path.read_bytes(), checkpoint)
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.communicate(timeout=10)

        log, resumed = self.train("rolling", "--resume", path, "--save-every", "2")
        self.assertIn(b"done: 5 steps in", log)
        self.check_state(resumed, 7, 7, 1, 2)
        self.assertTrue(resumed == direct, "rolling checkpoint changed the training trajectory")

    def test_last_periodic_checkpoint_is_published_before_final_sample(self):
        for total, every in ((2, 2), (4, 3)):
            with self.subTest(total=total, every=every):
                config = (*MODEL, "--steps", str(total), "--warmup", "1")
                _, expected = self.train("expected", *config, "--stop-after", "2")
                self.train("rolling", *config, "--stop-after", "1")
                path = self.root / "rolling"
                cmd = [BINARY, "--data", self.data, *TRACE, "--resume", path,
                       "--stop-after", "2", "--save-state", "--save", path,
                       "--save-every", str(every), "--sample-every", "2",
                       "--sample-tokens", "0", "--prompt", "a" * 16384]
                marker = b"--- sample @ step 2 ---\n"
                with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      pipesize=4096, bufsize=0) as proc:
                    try:
                        # Read up to the header, then let the long prompt block the writer.
                        output = bytearray()
                        deadline = time.monotonic() + 10
                        while marker not in output:
                            ready, _, _ = select.select([proc.stdout], [], [],
                                                        max(0, deadline - time.monotonic()))
                            self.assertTrue(ready, output)
                            chunk = proc.stdout.read(4096)
                            self.assertTrue(chunk, output)
                            output.extend(chunk)
                        self.assertIsNone(proc.poll())
                        actual = path.read_bytes()
                        self.assertEqual(struct.unpack_from("<Q", actual, 32), (2,))
                        self.assertTrue(actual == expected, "last checkpoint changed the trajectory")
                        proc.terminate()
                        self.assertEqual(proc.wait(timeout=10), -signal.SIGTERM)
                        self.assertTrue(path.read_bytes() == expected)
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                        proc.communicate(timeout=10)

    def test_periodic_checkpoint_requires_state_and_positive_interval(self):
        path = self.root / "rolling"
        args = ("--data", self.data, *TRACE, *MODEL, "--steps", "2")
        self.cli(*args, "--save", path, "--save-every", "1", rc=9)
        for value in ("0", "-1", "2steps", "9223372036854775808"):
            with self.subTest(interval=value):
                self.cli(*args, "--save", path, "--save-state", "--save-every", value, rc=9)
        self.assertFalse(path.exists())

    def test_failed_write_preserves_in_place_checkpoint(self):
        directory = self.root / "nested"
        directory.mkdir()
        target = Path("nested") / ("c" * 255)
        _, original = self.train(target, *MODEL, "--steps", "8", "--warmup", "1",
                                 "--stop-after", "2")
        path = self.root / target

        def limit_save():
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            limit = len(original) - 1
            resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))

        args = ("--data", self.data, *TRACE, "--resume", target, "--save-state", "--save", target)
        for option in ("--stop-after", "--save-every"):
            with self.subTest(option=option):
                log = self.cli(*args, option, "3", cwd=self.root, preexec_fn=limit_save, rc=5)
                if option == "--save-every":
                    self.assertNotIn(b"step 4/8", log)
                self.assertTrue(path.read_bytes() == original, "failed save damaged the resume checkpoint")
                self.assertEqual(list(directory.iterdir()), [path])

        self.cli(*args, "--stop-after", "3", cwd=self.root)
        self.check_state(path.read_bytes(), 3, 8, 1, 2)
        self.assertEqual(list(directory.iterdir()), [path])

    def test_failed_replacement_removes_staged_checkpoint(self):
        self.train("split", *MODEL, "--steps", "8", "--stop-after", "2")
        target = self.root / "occupied"
        target.mkdir()
        marker = target / "keep"
        marker.write_bytes(b"existing data")
        entries = set(self.root.iterdir())
        self.cli("--data", self.data, *TRACE, "--resume", self.root / "split",
                 "--save-state", "--save", target, "--stop-after", "3", rc=5)
        self.assertEqual(marker.read_bytes(), b"existing data")
        self.assertEqual(set(self.root.iterdir()), entries)

    def test_reject_completed_step_that_disagrees_with_state(self):
        _, blob = self.train("split", *MODEL, "--steps", "8", "--stop-after", "2")
        altered = bytearray(blob)
        struct.pack_into("<Q", altered, 32, 3)
        path = self.root / "split"
        path.write_bytes(altered)
        self.cli("--data", self.data, *TRACE, "--resume", path, rc=4)

    def test_resume_only_checks_validation_length_when_scheduled(self):
        self.data.write_bytes(b"abcm" * 16)
        self.train("split", *MODEL, "--steps", "8", "--stop-after", "2", "--eval-every", "0")
        args = ("--data", self.data, *TRACE, "--resume", self.root / "split",
                "--save-state", "--save", self.root / "next")
        log = self.cli(*args, "--stop-after", "3")
        self.assertEqual([int(step) for step, _, _ in STEP.findall(log)], [3])
        for stop, every in [(4, 2), (5, 2), (8, 100)]:
            with self.subTest(stop=stop, every=every):
                self.cli(*args, "--stop-after", str(stop), "--eval-every", str(every), rc=3)

    def test_tui_plots_resumed_loss_at_high_global_step(self):
        _, blob = self.train("split", *MODEL, "--steps", "16386", "--stop-after", "1")
        # Place the display test at a late step without running 16K optimizer updates.
        checkpoint = bytearray(blob)
        struct.pack_into("<Q", checkpoint, 32, 16384)
        struct.pack_into("<Q", checkpoint, v1_size(blob) + STATE.size - 8, 16384)
        path = self.root / "split"
        path.write_bytes(checkpoint)
        log = self.cli("--data", self.data, "--resume", path, "--tui",
                       "--eval-every", "16385", "--eval-batches", "1", "--sample-every", "0")
        frame = log.rsplit(b"\x1b[H", 1)[-1]
        rows = re.sub(rb"\x1b\[[0-9;?]*[A-Za-z]", b"", frame).decode("utf-8").splitlines()
        self.assertIn("Loss Curve (16384..16386)", rows[4])
        self.assertRegex(rows[14], r"step 16384 .* 16385 .* 16386")
        self.assertIn("Step 16386/16386", rows[16])
        plot = "".join(rows[5:14])
        self.assertRegex(plot, r"[\u2801-\u28ff]")
        self.assertEqual(plot.count("◆"), 2)

    def test_float_arguments_when_resuming(self):
        self.train("split", *MODEL, "--steps", "3", "--stop-after", "2")
        target = self.root / "next"
        args = ("--data", self.data, *TRACE, "--resume", self.root / "split",
                "--save-state", "--save", target)
        training_options = ("--lr", "--wd", "--grad-clip")
        for option in (*training_options, "--temp", "--topp"):
            for value in ((), ("0.5oops",), ("1e39",)):
                with self.subTest(option=option, value=value):
                    result = subprocess.run([BINARY, *args, option, *value],
                                            capture_output=True, timeout=30)
                    self.assertIn(b"expected a finite decimal or scientific number for " + option.encode(),
                                  result.stderr)
                    self.assertEqual(result.returncode, 9)
                    self.assertFalse(target.exists())
        for option in training_options:
            with self.subTest(option=option):
                result = subprocess.run([BINARY, *args, option, "+2.5e-1"],
                                        capture_output=True, timeout=30)
                self.assertIn(b"--resume restores training settings", result.stderr)
                self.assertEqual(result.returncode, 9)
                self.assertFalse(target.exists())

        self.cli(*args, "--temp", "+0e0", "--topp", ".95")
        self.check_state(target.read_bytes(), 3, 3, 0, 2)

    def test_invalid_state_and_incompatible_resume(self):
        _, blob = self.train("split", *MODEL, "--steps", "8", "--stop-after", "2")
        path = self.root / "split"
        end = v1_size(blob)
        bad = self.root / "bad"
        changes = [blob[:end], blob[:end + STATE.size - 1], blob[:-1], blob + b"\0"]
        for offset, fmt, value in [(end, "<4s", b"FAIL"), (end + 4, "<I", 0),
                                   (end + 24, "<Q", 0), (end + 32, "<d", 1.0),
                                   (end + 64, "<Q", 0), (32, "<Q", 9)]:
            changed = bytearray(blob)
            struct.pack_into(fmt, changed, offset, value)
            changes.append(changed)
        for i, damaged in enumerate(changes):
            with self.subTest(damage=i):
                bad.write_bytes(damaged)
                self.cli("--data", self.data, "--resume", bad, rc=4)

        for flag in [("--steps", "9"), ("--batch", "1"), ("--lr", "0.1"), ("-t", "2"),
                     ("--load", path), ("--sample-only",), ("--dump-debug", self.root / "dbg"),
                     ("--stop-after", "3"), ("--save-state",)]:
            with self.subTest(flag=flag):
                self.cli("--data", self.data, "--resume", path, *flag, rc=9)
        for stop in ("2", "9", "3x", "18446744073709551619"):
            with self.subTest(stop=stop):
                self.cli("--data", self.data, "--resume", path, "--stop-after", stop,
                         "--save-state", "--save", bad, rc=9)

        # Same size and vocabulary, with a change in the held-out validation split.
        corpus = self.data.read_bytes()
        self.data.write_bytes(corpus[:-1] + (b"a" if corpus[-1:] != b"a" else b"m"))
        self.cli("--data", self.data, "--resume", path, rc=9)


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        BINARY = Path(sys.argv.pop(1)).resolve()
    unittest.main()
