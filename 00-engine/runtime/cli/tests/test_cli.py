"""CPU-only Linux integration tests. Real GGUF checks use gguf-py's independent reader."""
import argparse
import importlib.util
import http.client
import json
import os
from pathlib import Path
import pty
import re
import select
import signal
import struct
import subprocess
import tempfile
import termios
import time
import unittest


def synthetic(arch="qwen3", *, order="<", version=3, extra=None, tensors=None):
    """Small metadata-heavy GGUF with a non-monotone tensor directory."""
    def u32(n):
        return struct.pack(order + "I", n)

    def u64(n):
        return struct.pack(order + "Q", n)

    def string(s):
        s = s.encode()
        return u64(len(s)) + s

    def value(v):
        if isinstance(v, str):
            return u32(8) + string(v)
        if isinstance(v, list):
            subtype = 7 if isinstance(v[0], bool) else 4
            raw = bytes(v) if subtype == 7 else b"".join(map(u32, v))
            return u32(9) + u32(subtype) + u64(len(v)) + raw
        return u32(4) + u32(v)

    meta = {f"{arch}.block_count": 4, f"{arch}.context_length": 10000000,
            f"{arch}.embedding_length": 256, f"{arch}.attention.head_count": 4,
            f"{arch}.attention.head_count_kv": 2, "other.block_count": 999,
            "general.alignment": 64, "general.architecture": arch}
    if extra:
        meta.update(extra)
    if tensors is None:
        tensors = [(f"blk.{i}.sample", [64], 0, 256*(i+1)) for i in reversed(range(4))]
        tensors += [("token_embd.weight", [32], 8, 0)]
    header = b"GGUF" + u32(version) + u64(len(tensors)) + u64(len(meta))
    header += b"".join(string(k) + value(v) for k, v in meta.items())
    for name, shape, kind, offset in tensors:
        header += string(name) + u32(len(shape)) + b"".join(map(u64, shape))
        header += u32(kind) + u64(offset)
    return header + bytes(-len(header) % 64) + bytes(1280)


def fields(text):
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


FAKE = """#!/usr/bin/env python3
import json, os, sys, time
args = sys.argv[1:]
with open(os.environ['FAKE_LOG'], 'a') as f:
    f.write(json.dumps(args) + '\\n')
if '--status' in args:
    sys.exit(int(args[args.index('--status') + 1]))
if '--chat' in args:
    sys.stdout.buffer.write(sys.stdin.buffer.read())
elif '--raw' in args and '-p' in args:
    prompt = args[args.index('-p')+1]
    if 'FAIL_THIS_TURN' in prompt:
        sys.exit(37)
    for word in (b'CPU', b' reply', b'.'):
        os.write(1, word)
        time.sleep(float(os.environ.get('FAKE_DELAY', '0.005')))
    if os.environ.get('FAKE_HYBRID'):
        os.write(1, b'\\n')
else:
    print(json.dumps(args))
"""


class CliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / "a model.gguf"
        self.model.write_bytes(synthetic())
        self.fake = self.root / "test backend"
        self.fake.write_text(FAKE)
        self.fake.chmod(0o755)
        self.log = self.root / "argv.jsonl"
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("LLM_ASM_")}
        self.env["FAKE_LOG"] = str(self.log)

    def cli(self, *args, good=True, stdin="", env=None):
        p = subprocess.run([EXE, *map(str, args)], text=True, capture_output=True,
                           input=stdin, timeout=8, env=env or self.env)
        if good:
            self.assertEqual(p.returncode, 0, (p.stdout, p.stderr))
        else:
            self.assertGreater(p.returncode, 0, (p.stdout, p.stderr))
        return p

    def test_static_elf(self):
        h = subprocess.check_output(["readelf", "-lW", EXE], text=True)
        self.assertNotIn("INTERP", h)
        self.assertRegex(h, r"GNU_STACK[^\n]* RW +0x")
        self.assertNotIn("NEEDED", subprocess.check_output(["readelf", "-dW", EXE], text=True))
        self.assertIn("X86-64", subprocess.check_output(["readelf", "-h", EXE], text=True))

    def test_endian_version_architecture_and_weights(self):
        for arch in ("qwen3", "qwen2", "llama", "qwen35moe", "qwen35", "future"):
            for version, order in [(2, "<"), (2, ">"), (3, "<"), (3, ">")]:
                with self.subTest(arch=arch, version=version, byte_order=order):
                    self.model.write_bytes(synthetic(arch, order=order, version=version))
                    info = fields(self.cli("inspect", self.model).stdout)
                    self.assertEqual(info["architecture"], arch)
                    self.assertEqual(int(info["gguf_version"]), version)
                    self.assertEqual(int(info["tensor_bytes"]), 4*256+34)
                    self.assertEqual(int(info["data_region_bytes"]), 1280)

    def test_reject_truncation_and_malformed_extents(self):
        valid = synthetic()
        cases = [b"", b"nope" + valid[4:], valid[:4]+(4).to_bytes(4, "little")+valid[8:],
                 valid[:16], valid[:35], valid[:75], valid[:-1],
                 valid[:8]+bytes([255])*8+valid[16:],
                 synthetic(tensors=[("a", [64], 0, 0), ("b", [64], 0, 64)]),
                 synthetic(tensors=[("a", [64], 0, 31)]),
                 synthetic(tensors=[("a", [33], 8, 0)]),
                 synthetic(tensors=[("a", [1 << 62, 4], 0, 0)]),
                 synthetic(tensors=[("a", [], 0, 0)]),
                 synthetic(extra={"general.alignment": 3})]
        for i, malformed in enumerate(cases):
            with self.subTest(case=i):
                self.model.write_bytes(malformed)
                self.cli("inspect", self.model, good=False)

    def test_forward_compatible_inspection(self):
        self.model.write_bytes(synthetic("future", tensors=[("x", [16], 500, 0)]))
        self.assertEqual(fields(self.cli("inspect", self.model).stdout)["tensor_bytes"], "unknown")
        self.cli("vram-plan", self.model, good=False)
        self.cli("run", self.model, good=False)
        self.model.write_bytes(synthetic(extra={"split.count": 2}))
        self.assertEqual(fields(self.cli("inspect", self.model).stdout)["shard_count"], "2")
        self.cli("vram-plan", self.model, good=False)

    def test_native_dense_repacked_weights(self):
        spec = importlib.util.spec_from_file_location("dense_fixture", DENSE_FIXTURE)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for arch in ("qwen2", "qwen3", "llama"):
            with self.subTest(arch=arch):
                content, device_image = mod.fixture(2, arch)
                self.model.write_bytes(content)
                plan = fields(self.cli("vram-plan", self.model, "--cards", "12").stdout)
                self.assertEqual(plan["weight_layout"], "phase07-native")
                self.assertEqual(int(plan["weight_bytes"]), len(device_image))
                on_disk = fields(self.cli("inspect", self.model).stdout)
                self.assertNotEqual(int(on_disk["tensor_bytes"]), len(device_image))
                self.assertEqual(int(plan["kv_fp16_bytes_per_token"]), 512)

    def test_per_device_and_context_limits(self):
        out = self.cli("vram-plan", self.model, "--context", "4096",
                       "--reserve-mib", "10", "--cards", "1,2").stdout
        info = fields(out)
        self.assertEqual(info["kv_fp16_bytes_per_token"], "2048")
        self.assertEqual(info["kv_fp32_bytes"], str(4096*4096))
        # First device holds embeddings and two layers. A pooled sum would overpromise.
        first = 34+512+10*(1 << 20)
        second = 512+10*(1 << 20)
        self.assertEqual(re.findall(r"weights_state_reserve_bytes=(\d+)", out),
                         list(map(str, (first, second))))
        self.assertEqual(int(info["max_context_fp16"]), ((1 << 30)-first)//1024)
        self.assertEqual(int(info["max_context_fp32"]), ((1 << 30)-first)//2048)
        self.assertEqual(info["fits_fp16"], "1")
        out = self.cli("vram-plan", self.model).stdout
        self.assertEqual(re.findall(r"plan_cards=(\d+)", out), ["1", "1", "2"])
        tight = fields(self.cli("vram-plan", self.model, "--reserve-mib", "1024",
                                "--cards", "1,24").stdout)
        self.assertEqual(tight["max_context_fp16"], "0")
        self.assertEqual(tight["fits_fp16"], "0")

    def test_asymmetric_per_layer_geometry(self):
        arch = "llama"
        extra = {f"{arch}.attention.key_length": 32, f"{arch}.attention.value_length": 64,
                 f"{arch}.attention.head_count_kv": [1, 2, 3, 4]}
        self.model.write_bytes(synthetic(arch, order=">", extra=extra))
        got = fields(self.cli("vram-plan", self.model, "--cards", "24").stdout)
        self.assertEqual(int(got["kv_fp16_bytes_per_token"]), (32+64)*2*(1+2+3+4))
        extra[f"{arch}.attention.head_count_kv"] = [2]
        self.model.write_bytes(synthetic(arch, extra=extra))
        self.cli("vram-plan", self.model, good=False)

    def test_hybrid_padded_and_recurrent(self):
        arch = "qwen35moe"
        extra = {f"{arch}.ssm.state_size": 128, f"{arch}.ssm.group_count": 2,
                 f"{arch}.ssm.time_step_rank": 3, f"{arch}.ssm.conv_kernel": 4,
                 f"{arch}.attention.recurrent_layers": [True, False, True, False]}
        for with_flags in (True, False):
            if not with_flags:
                del extra[f"{arch}.attention.recurrent_layers"]
            self.model.write_bytes(synthetic(arch, extra=extra))
            info = fields(self.cli("vram-plan", self.model, "--cards", "24").stdout)
            full = 2 if with_flags else 1
            recurrent = (4-full)*(128*128*3 + (4-1)*(2*2+3)*128)*4
            self.assertEqual(int(info["recurrent_state_bytes"]), recurrent)
            self.assertEqual(int(info["kv_fp16_bytes_per_token"]), full*2*(64+64)*2)
            self.assertEqual(int(info["weight_bytes"]), 1280)
            self.assertEqual(info["native_context_ceiling_fp32"], "32768")

    def test_argument_errors(self):
        for flag, value in [("--cards", "0"), ("--cards", "24,"), ("--cards", "-1"),
                            ("--cards", "1,"*64+"1"), ("--context", "0"), ("--context", "3x"),
                            ("--reserve-mib", str(1 << 64)), ("--context", str(1 << 63))]:
            with self.subTest(flag=flag, value=value):
                self.cli("vram-plan", self.model, flag, value, good=False)
        self.cli("inspect", self.root / "absent", good=False)
        self.cli("inspect", self.model, "--", "bad", good=False)
        self.cli("other", self.model, good=False)
        self.cli("--help")

    def test_all_dispatch_paths_and_status(self):
        for arch, envname in [("qwen3", "DENSE"), ("qwen35moe", "HYBRID")]:
            self.model.write_bytes(synthetic(arch))
            prefix = ["-m", str(self.model)] + (["--gpu", "0"] if envname == "HYBRID" else [])
            args = ["-p", "$(touch never); a b", "--gpu", "3"]
            p = self.cli("run", "-m", self.model, "--", *args,
                         env={**self.env, "LLM_ASM_"+envname: str(self.fake)})
            self.assertEqual(json.loads(p.stdout), prefix+args)
            p = self.cli("bench", self.model, "--backend", self.fake)
            bench_args = ["--bench"] if envname == "HYBRID" else ["--bench-pp","128","--bench-tg","32"]
            self.assertEqual(json.loads(p.stdout), prefix+bench_args)
            p = self.cli("chat", self.model, "--backend", self.fake, stdin="hello\n/quit\n")
            self.assertEqual(p.stdout, "hello\n/quit\n")
        p = self.cli("serve", self.model, "--", "--port", "19090",
                     env={**self.env, "LLM_ASM_SERVER": str(self.fake)})
        self.assertEqual(json.loads(p.stdout), ["--model", str(self.model), "--template",
                                               "chatml", "--port", "19090"])
        p = self.cli("run", self.model, "--backend", self.fake, "--", "--status", "42", good=False)
        self.assertEqual(p.returncode, 42)
        p = self.cli("run", self.model, "--backend", self.root / "missing", good=False)
        self.assertEqual(p.returncode, 126)
        p = self.cli("run", self.model, "-n", "4", "--backend", self.fake)
        self.assertEqual(json.loads(p.stdout)[-2:], ["-n", "4"])

    def test_installed_sibling_dispatch(self):
        # Exercise the actual /proc/self/exe lookup with harmless adjacent executables.
        import shutil
        installed = self.root / "llm-asm"
        shutil.copy2(EXE, installed)
        for arch, mode, sibling in [("qwen3", "run", "asm-llm-gpu"),
                                    ("qwen35moe", "bench", "qwen35"),
                                    ("llama", "serve", "asm-llm-server")]:
            self.model.write_bytes(synthetic(arch))
            (self.root/sibling).symlink_to(self.fake)
            p = subprocess.run([installed, mode, self.model], capture_output=True,
                               text=True, env=self.env, timeout=3, check=True)
            args = json.loads(p.stdout)
            if mode == "serve":
                self.assertEqual(args, ["--model", str(self.model), "--template", "llama3",
                                        "--engine", str(self.root / "asm-llm-gpu"),
                                        "--engine-arg", "--serve-abi"])
            else:
                self.assertEqual(args[:2], ["-m", str(self.model)])

    def test_phase12_mock_http(self):
        if not SERVER:
            self.skipTest("pass --server PATH for phase 12 CPU HTTP integration")
        proc = subprocess.Popen([EXE, "serve", self.model, "--backend", SERVER, "--",
                                 "--mock", "--host", "127.0.0.1", "--port", "0"],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE)
        try:
            self.assertTrue(select.select([proc.stderr], [], [], 3)[0])
            match = re.fullmatch(rb"Listening on port (\d+)\n", proc.stderr.readline())
            self.assertIsNotNone(match)
            client = http.client.HTTPConnection("127.0.0.1", int(match[1]), timeout=3)
            try:
                client.request("GET", "/v1/models")
                response = client.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(json.load(response)["data"][0]["id"], str(self.model))
                req = {"model": str(self.model), "prompt": "cpu", "max_tokens": 3}
                client.request("POST", "/v1/completions", json.dumps(req),
                               {"Content-Type": "application/json"})
                response = client.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(json.load(response)["choices"][0]["text"], "cpu")
            finally:
                client.close()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            finally:
                proc.stderr.close()

    def pty_session(self):
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        original = termios.tcgetattr(slave)
        proc = subprocess.Popen([EXE, "chat", self.model, "--backend", self.fake],
                                stdin=slave, stdout=slave, stderr=slave, env=self.env)
        def cleanup():
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=2)
        self.addCleanup(cleanup)
        read_until(master, b"\x1b[36m> ")
        self.assertFalse(termios.tcgetattr(slave)[3] & (termios.ICANON | termios.ECHO))
        return master, slave, original, proc

    def test_pty_editor_commands_history_and_meter(self):
        m, s, original, proc = self.pty_session()
        def send(data, expected):
            os.write(m, data + b"\r")
            output = read_until(m, expected)
            if b"\x1b[36m> " not in output.split(expected, 1)[1]:
                output += read_until(m, b"\x1b[36m> ")
            return output
        send(b"/sys concise", b"System prompt: concise")
        send(b"/temp .7", b"Temperature: .7")
        send(b"/temp NaN", b"nonnegative decimal")
        # Home/end, UTF-8 backspace, left and forward delete.
        display = send(b"xBC\x01\x1b[3~A\x05"+ "é".encode()+b"\x7f\x1b[D!\x05", b"tok/s  ")
        self.assertIn(b"CPU reply.", display)
        read_until_prompt_if_needed(m, display)
        reply = send(b"second", b"tok/s  ")
        read_until_prompt_if_needed(m, reply)
        send(b"FAIL_THIS_TURN", b"status 37")
        third = send(b"recovered", b"tok/s  ")
        read_until_prompt_if_needed(m, third)
        send(b"/reset", b"Conversation reset")
        final = send(b"fresh", b"tok/s  ")
        read_until_prompt_if_needed(m, final)
        os.write(m, b"/quit\r")
        self.assertEqual(proc.wait(timeout=3), 0)
        self.assertEqual(termios.tcgetattr(s), original)
        calls = [json.loads(x) for x in self.log.read_text().splitlines()]
        prompts = [args[args.index("-p")+1] for args in calls]
        self.assertIn("<|im_start|>system\nconcise", prompts[0])
        self.assertIn("AB!C", prompts[0])
        self.assertIn("CPU reply.<|im_end|>", prompts[1])
        self.assertNotIn("FAIL_THIS_TURN", prompts[3])
        self.assertNotIn("recovered", prompts[4])
        self.assertIn("concise", prompts[4])
        self.assertTrue(all(args[args.index("--temp")+1] == ".7" for args in calls))

    def test_terminal_restoration(self):
        for event, code in [(b"\x03", 130), (b"\x04", 0), (signal.SIGTERM, 143)]:
            with self.subTest(event=event):
                m, s, original, p = self.pty_session()
                if isinstance(event, bytes):
                    os.write(m, event)
                else:
                    p.send_signal(event)
                self.assertEqual(p.wait(timeout=2), code)
                self.assertEqual(termios.tcgetattr(s), original)

    def test_suspend_resume_preserves_line_and_terminal(self):
        m, s, original, p = self.pty_session()
        os.write(m, b"keep")
        read_until(m, b"keep")
        p.send_signal(signal.SIGTSTP)
        deadline = time.monotonic()+2
        while time.monotonic() < deadline:
            pid, status = os.waitpid(p.pid, os.WUNTRACED | os.WNOHANG)
            if pid and os.WIFSTOPPED(status):
                break
            time.sleep(0.01)
        else:
            self.fail("editor did not suspend")
        self.assertEqual(termios.tcgetattr(s), original)
        p.send_signal(signal.SIGCONT)
        os.write(m, b"\r")
        read_turn(m)
        os.write(m, b"/quit\r")
        self.assertEqual(p.wait(timeout=3), 0)
        self.assertIn("keep", self.log.read_text())

    def test_live_meter_and_hybrid_newline(self):
        self.model.write_bytes(synthetic("qwen35"))
        self.env.update(FAKE_DELAY="0.12", FAKE_HYBRID="1")
        m, s, original, p = self.pty_session()
        os.write(m, b"first\r")
        output = read_until(m, b"\x1b[?7l")
        if b"\x1b[36m> " not in output.split(b"\x1b[?7l", 1)[1]:
            output += read_until(m, b"\x1b[36m> ")
        self.assertIn(b"\x1b[?7h", output)
        self.assertGreaterEqual(output.count(b"tok/s  "), 2)
        os.write(m, b"second\r")
        read_turn(m)
        os.write(m, b"/quit\r")
        self.assertEqual(p.wait(timeout=3), 0)
        args = json.loads(self.log.read_text().splitlines()[1])
        self.assertIn("CPU reply.<|im_end|>", args[args.index("-p")+1])
        self.assertEqual(termios.tcgetattr(s), original)

    def test_real_model_reference(self):
        if not REAL:
            self.skipTest("pass --real FILE... to compare with gguf-py")
        from gguf import GGUFReader
        for path in REAL:
            with self.subTest(path=path):
                reader = GGUFReader(str(path), mode="r")
                get = lambda key: reader.fields[key].contents()
                arch = get("general.architecture")
                info = fields(self.cli("inspect", path).stdout)
                self.assertEqual(info["architecture"], arch)
                self.assertEqual(int(info["tensors"]), len(reader.tensors))
                self.assertEqual(int(info["tensor_bytes"]), sum(t.n_bytes for t in reader.tensors))
                plan = fields(self.cli("vram-plan", path, "--context", "8192", "--cards", "24").stdout)
                n = get(arch+".block_count")
                heads = get(arch+".attention.head_count_kv")
                key = (get(arch+".attention.key_length") if arch+".attention.key_length" in reader.fields
                       else get(arch+".embedding_length")//get(arch+".attention.head_count"))
                val = get(arch+".attention.value_length") if arch+".attention.value_length" in reader.fields else key
                # Derive hybrid membership independently from actual tensor names.
                recur = sum(t.name.endswith(".ssm_conv1d.weight") for t in reader.tensors)
                self.assertEqual(int(plan["kv_fp16_bytes"]), (n-recur)*heads*(key+val)*2*8192)
                self.assertEqual(int(plan["kv_fp32_bytes"]), (n-recur)*heads*(key+val)*4*8192)
                if arch in ("qwen35", "qwen35moe"):
                    self.assertEqual(int(plan["weight_bytes"]), path.stat().st_size-reader.data_offset)
                    d, hk, hv, conv = (get(arch+".ssm."+k) for k in
                                       ("state_size", "group_count", "time_step_rank", "conv_kernel"))
                    state = recur*(hv*d*d + (conv-1)*(hv+2*hk)*d)*4
                    self.assertEqual(int(plan["recurrent_state_bytes"]), state)
                else:
                    self.assertEqual(plan["weight_layout"], "phase07-native")
                    # These dense test models are native Q8/K-quant files with FP32 norms.
                    self.assertEqual(int(plan["weight_bytes"]), int(info["tensor_bytes"]))
                print(f"{path.name}: {info['tensors']} tensors, {plan['weight_bytes']} weight bytes, "
                      f"{plan['kv_fp16_bytes_per_token']} FP16 KV bytes/token")


def read_until(fd, marker, timeout=5):
    output = bytearray()
    deadline = time.monotonic()+timeout
    while marker not in output:
        left = deadline-time.monotonic()
        if left <= 0 or not select.select([fd], [], [], left)[0]:
            raise AssertionError(f"PTY never produced {marker!r}, tail={output[-500:]!r}")
        output.extend(os.read(fd, 65536))
    return bytes(output)


def read_until_prompt_if_needed(fd, output):
    after_speed = output.split(b"tok/s  ", 1)[1]
    if b"\x1b[36m> " not in after_speed:
        after_speed += read_until(fd, b"\x1b[36m> ")
    assert re.search("[▁▂▃▄▅▆▇█]", after_speed.decode())


def read_turn(fd):
    output = read_until(fd, b"CPU reply.")
    if b"\x1b[36m> " not in output.split(b"CPU reply.", 1)[1]:
        read_until(fd, b"\x1b[36m> ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("executable", type=Path)
    parser.add_argument("--real", type=Path, nargs="+", default=[])
    parser.add_argument("--server", type=Path)
    opts = parser.parse_args()
    EXE = opts.executable.resolve()
    REAL = opts.real
    SERVER = opts.server.resolve() if opts.server else None
    DENSE_FIXTURE = Path(__file__).resolve().parents[3] / "kernels/sm86/dense/test_gguf_loader.py"
    unittest.main(argv=["test_cli"], verbosity=2)
