"""Compare native prompt IDs, generation, recall and timings on the selected GPU."""
import argparse
import ast
import datetime
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import time

QUESTION = "Count from one to twenty."
SAMPLES = ["Hello, world!", "Привет, мир! café 世界 🌟", "def fib(n=1234567):\n    return n**2",
           "  1234567890\n\nI'm WHY'RE x!\r\n", "x\tαβ 日本語🌟 １２٣٤"]
TESTS = ("tokenizer", "generation", "recall", "sampling", "native-bench", "cuda-bench")


def run(command, stdin=None):
    uses_gpu = (str(command[0]) == args.engine and "--tokenize-only" not in command
                or Path(command[0]).name in {"llama-bench", "llama-cli"})
    if uses_gpu:
        while subprocess.check_output(["nvidia-smi", "-i", str(args.gpu), "--query-compute-apps=pid",
                                       "--format=csv,noheader"], text=True).strip():
            time.sleep(5)
    completed = subprocess.run(list(map(str, command)), input=stdin, capture_output=True,
                               text=True, errors="replace", timeout=180, check=False)
    if completed.returncode:
        raise RuntimeError(f"{command[0]} exited {completed.returncode}: {completed.stderr[-800:]}")
    return completed.stdout, completed.stderr


def native(*flags, stdin=None):
    return run([args.engine, "--gpu", args.gpu, "-m", model, *flags], stdin)


def reference(name, *flags, stdin=None):
    return run([args.llama_bin / name, "-m", model, *flags], stdin)


def ids(prompt, add_bos=True):
    flags = [] if add_bos else ["--no-bos"]
    out, _ = reference("llama-tokenize", "--ids", "--stdin", "--no-escape",
                       "--log-disable", *flags, stdin=prompt)
    return ast.literal_eval(out.strip())


def token_lists(log, what):
    return [list(map(int, x.split())) for x in re.findall(what + r" token IDs: ([0-9 ]*)", log)]


def rendered(question, thinking=False):
    # Render the checkpoint's own no-tools, one-user-turn Jinja for an independent oracle.
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    with model.open("rb") as f:
        def scalar(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def string():
            return f.read(scalar("Q")).decode()

        def value(t, keep=False):
            if t == 8:
                return string()
            if t == 9:
                elem, count = scalar("I"), scalar("Q")
                if elem == 8 and keep:
                    return [string() for _ in range(count)]
                for _ in range(count):
                    value(elem)
                return
            return scalar(["B", "b", "H", "h", "I", "i", "f", "?", "", "", "Q", "q", "d"][t])

        magic, version, _, nkeys = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and version in (2, 3)
        fields = {}
        for _ in range(nkeys):
            k = string()
            fields[k] = value(scalar("I"), k == "tokenizer.ggml.tokens")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    template = env.from_string(fields["tokenizer.chat_template"])
    bos = fields.get("tokenizer.ggml.bos_token_id")
    return template.render(messages=[{"role": "user", "content": question}],
                           add_generation_prompt=True, enable_thinking=thinking,
                           bos_token="" if bos is None else fields["tokenizer.ggml.tokens"][bos],
                           strftime_now=datetime.datetime.utcnow().strftime)


def tokenizer():
    results = []
    for text in SAMPLES:
        _, log = native("--tokenize-only", "--raw", "-p", text)
        expected = ids(text)
        results.append({"text": text, "native": token_lists(log, "Prompt")[0], "reference": expected})
    for question, thinking in ((QUESTION, False), ("  " + QUESTION + " \t", True)):
        mode = ["--think"] if thinking else []
        _, log = native("--tokenize-only", *mode, "-p", question)
        formatted = rendered(question, thinking)
        results.append({"text": formatted, "native": token_lists(log, "Prompt")[0],
                        "reference": ids(formatted, add_bos=False)})
    return {"ok": all(r["native"] == r["reference"] for r in results), "cases": results}


def generation():
    out, _ = reference("llama-cli", "-ngl", 99, "-c", 4096, "-p", QUESTION,
                       "-st", "-rea", "off", "--temp", 0, "--seed", 42, "-n", 32,
                       "--simple-io", "--color", "off", "--no-show-timings", "--no-warmup", stdin="")
    body = out.split("> " + QUESTION + "\n\n", 1)[1].rsplit("\n\nExiting...", 1)[0]
    expected = ids(body, add_bos=False)
    results = []
    for flags in ([], ["--pp-serial"]):
        answer, log = native("--tokens", "-p", QUESTION, "-n", 32, *flags)
        actual = token_lists(log, "Gen")[0]
        prefix = next((i for i, pair in enumerate(zip(actual, expected)) if pair[0] != pair[1]),
                      min(len(actual), len(expected)))
        results.append({"prefill": "serial" if flags else "batch", "answer": answer, "ids": actual,
                        "matching_prefix": prefix, "ok": answer == body and actual == expected})
    return {"ok": all(r["ok"] for r in results), "question": QUESTION, "llama_cli_answer": body,
            "reference_ids": expected, "cases": results}


def recall():
    filler = " The archive has an ordinary entry."
    first = ("Remember the lighthouse access code 7349 for later. " +
             filler * args.filler_sentences + " Acknowledge with OK only.")
    second = "What was the lighthouse access code? Answer with digits only."
    answer, log = native("--chat", "--tokens", "--max-seq", args.context, "-n", 32,
                          stdin=f"{first}\n/stats\n{second}\n/stats\n/clear\n/stats\n/quit\n")
    positions = [int(s) for s in re.findall(r"KV (\d+)/", log)]
    generations = token_lists(log, "Gen")
    _, marker = native("--tokenize-only", "--raw", "-p", "7349")
    code_ids = token_lists(marker, "Prompt")[0]
    # BOS is assigned at the start of a raw Llama document only.
    if "llama" in model.name.lower():
        code_ids = code_ids[1:]
    last = generations[-1]
    found = any(last[i:i+len(code_ids)] == code_ids for i in range(len(last)))
    return {"ok": len(positions) == 3 and positions[0] >= 4096 and positions[1] > positions[0]
            and positions[2] == 0 and found, "positions": positions, "answers": answer,
            "tokens": generations, "capacity": args.context}


def sampling():
    common = ["--tokens", "-p", QUESTION, "-n", 24]
    def sample(*options):
        return token_lists(native(*common, *options)[1], "Gen")[0]
    greedy = sample("--temp", 0)
    single = sample("--temp", 1, "--top-k", 1)
    def seeded(seed):
        return sample("--temp", 1, "--top-k", 30, "--top-p", ".9", "--seed", seed)
    first, second, other = seeded(0), seeded(0), seeded(1)
    return {"ok": greedy == single and first == second and first != other,
            "greedy": greedy, "seed0": first, "seed1": other}


def native_bench():
    result = {}
    for phase, size in (("pp", 128), ("pp", 512), ("tg", 64), ("tg", 128)):
        flags = ["--bench-pp", size, "-n", 0] if phase == "pp" else ["--bench-pp", 1, "--bench-tg", size]
        label = "Prefill" if phase == "pp" else "Decode"
        samples = []
        for _ in range(3):
            _, log = native(*flags)
            pattern = rf"{label}:\s+{size} tok in [\d.]+ ms \(([\d.]+) tok/s\)"
            samples.append(float(re.search(pattern, log)[1]))
        result[f"{phase}{size}"] = samples
    return result


def cuda_bench():
    out, _ = reference("llama-bench", "-ngl", 99, "-p", "128,512", "-n", "64,128",
                       "-r", 3, "-o", "json")
    return json.loads(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", choices=TESTS)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--engine", default="build/multi-arch")
    parser.add_argument("--llama-bin", type=Path, required=True)
    parser.add_argument("--question", default=QUESTION)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--filler-sentences", type=int, default=700)
    args = parser.parse_args()
    QUESTION = args.question
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(args.gpu))
    failed = False
    for model in args.models:
        try:
            result = globals()[args.test.replace("-", "_")]()
        except Exception as error:
            result = {"ok": False, "error": str(error)}
        if isinstance(result, dict) and result.get("ok") is False:
            failed = True
        print(json.dumps({"model": model.name, "test": args.test, "result": result},
                         ensure_ascii=False), flush=True)
    raise SystemExit(int(failed))
