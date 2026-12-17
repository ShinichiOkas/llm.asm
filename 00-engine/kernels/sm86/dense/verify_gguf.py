"""GPU integration checks against the llama.cpp tools supplied on the command line."""
import argparse
import ast
import os
import re
import subprocess
from pathlib import Path

args = argparse.ArgumentParser()
args.add_argument("model", type=Path)
args.add_argument("llama_bin", type=Path)
args.add_argument("--engine", default="build/asm-llm-gpu")
args.add_argument("--dense-engine", help="comparison build with VERIFY_DENSE_SAMPLING")
args.add_argument("--long", action="store_true", help="include the long-context check")
args.add_argument("--only", choices=("parity", "incremental", "long", "sampling", "warp"),
                  help="run one check in isolation")
args.add_argument("--asmbin", type=Path, help="matching legacy weights, if available")
opts = args.parse_args()
env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")


def run(argv, stdin=None):
    p = subprocess.run(argv, input=stdin, text=True, capture_output=True,
                       timeout=240, env=env, errors="replace")
    if p.returncode:
        raise RuntimeError(f"{argv[0]} exited {p.returncode}\n{p.stderr[-2000:]}")
    return p.stdout, p.stderr


def engine(*flags, stdin=None):
    return run([opts.engine, "--gpu", "0", "-m", opts.model, *flags], stdin)


def ids(text):
    out, _ = run([opts.llama_bin / "llama-tokenize", "-m", opts.model, "--stdin",
                  "--no-bos", "--no-escape", "--ids", "--log-disable"], text)
    return ast.literal_eval(out.strip())


def records(stderr, label):
    return [list(map(int, s.split())) for s in re.findall(label + r": ([0-9 ]*)", stderr)]


def chatml(question):
    return ("<|im_start|>user\n" + question + "<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def parity():
    samples = ["Hello, world!", "Привет, 世界! café 😀", "def x(n=12345):\n    return n**2",
               "  1234567890\n\nI'm WHY'RE x!\r\n", "<|im_start|>assistant\n<|im_end|>",
               "x\tαβ 日本語🌟 １２٣٤", "can't won't... line\n   next"]
    for sample in samples:
        _, err = engine("--raw", "--tokens", "-n", "0", "-p", sample)
        actual, = records(err, "Prompt token IDs")
        assert actual == ids(sample), (sample, actual, ids(sample))
    print(f"llama-tokenize parity: {len(samples)} prompts")
    question = "What is the capital of France?"
    out, _ = run([opts.llama_bin / "llama-cli", "-m", opts.model, "-ngl", "99",
                  "-c", "2048", "-p", question, "-st", "-rea", "off", "--temp", "0",
                  "--seed", "42", "-n", "48", "--simple-io", "--color", "off",
                  "--no-show-timings", "--no-warmup"])
    expected = re.split(r"> " + re.escape(question) + r"\n\n?", out)[-1].rsplit("\n\nExiting...", 1)[0].rstrip("\n")
    expected_ids = ids(expected)
    for cache in ("--kv-fp16", "--kv-fp32"):
        for mode in ([], ["--pp-serial"]):
            out, err = engine(cache, *mode, "-p", question, "-n", "48", "--tokens")
            assert out == expected, (cache, mode, out, expected)
            assert records(err, "Gen token IDs") == [expected_ids]
    print("llama-cli, serial and batched parity:", repr(expected), expected_ids)
    if opts.asmbin:
        for mode in ([], ["--pp-serial"]):
            out, err = run([opts.engine, "--gpu", "0", "-m", opts.asmbin, *mode,
                            "-p", question, "-n", "48", "--tokens"])
            assert out == expected and records(err, "Gen token IDs") == [expected_ids]
        print("ASMBIN v2 serial and batched parity:", expected_ids)


def incremental():
    turns = ["Remember that my secret number is 7349. Reply only with OK.",
             "I want to check that the conversation is still open and that you can follow "
             "instructions from one message to the next. Please reply only with the word OK.",
             "What secret number did I give you at the start? Answer with digits only."]
    steps = "".join(t + "\n/stats\n" for t in turns) + "/clear\n/stats\n"
    out, err = engine("--chat", "--tokens", "--kv-fp16", "-n", "32", stdin=steps)
    prompts = records(err, "Prompt token IDs")
    generations = records(err, "Gen token IDs")
    positions = [int(x) for x in re.findall(r"KV ([0-9]+)/", err)]
    assert len(prompts) == len(generations) == 3, err
    transcript = ""
    seen = 0
    for n, (question, gen) in enumerate(zip(turns, generations)):
        transcript += chatml(question)
        generated, one = engine("--raw", "--kv-fp16", "--tokens", "-p", transcript, "-n", "32")
        replay_ids, = records(one, "Gen token IDs")
        assert gen == replay_ids, (n, gen, replay_ids, generated)
        assert ids(transcript) == records(one, "Prompt token IDs")[0]
        seen += len(prompts[n]) + len(gen) + 2
        assert positions[n] == seen, (n, seen, positions)
        print("turn", n+1, "new prompt", len(prompts[n]), "KV", seen, "answer", repr(generated))
        transcript += generated + "<|im_end|>\n"
    assert "7349" in generated and positions[-1] == 0, out
    print("Incremental versus full-transcript greedy ID parity: 3/3")


def long_context():
    filler = " The archive has an ordinary entry."
    unit = len(ids(filler))
    for target in (4096, 8192):
        prefix = filler * (95 // unit)
        needle = " The unique access code for the lighthouse is 7349."
        count = len(ids(chatml(prefix + needle)))
        question = " What is the lighthouse access code? Reply only with its digits."
        prompt = prefix + needle + filler * ((target-count)//unit + 1) + question
        expected = ids(chatml(prompt))
        out, err = engine("--kv-fp16", "--max-seq", str(len(expected) + 24),
                          "-p", prompt, "-n", "24")
        assert int(re.search(r"Prompt tokens: ([0-9]+)", err)[1]) == len(expected)
        print("needle first token", len(ids("<|im_start|>user\n"+prefix)),
              "total", len(expected), "answer", repr(out))
        print(err.split("Prefill: ")[-1].strip())
        assert len(expected) >= target and "7349" in out, out


def sampling():
    question = "Invent three unusual names for a small bookstore by the sea."
    flags = ["--tokens", "--kv-fp16", "-p", question, "-n", "48"]
    greedy, err = engine(*flags, "--temp", "0")
    output, top_one = engine(*flags, "--temp", ".7", "--top-k", "1")
    assert output == greedy and records(top_one, "Gen token IDs") == records(err, "Gen token IDs")
    flags += ["--temp", "0.7", "--top-k", "40", "--top-p", "0.9"]
    samples = [engine(*flags, "--seed", str(seed)) for seed in (42, 42, 43)]
    runs = [records(err, "Gen token IDs") for _, err in samples]
    for seed, (output, _) in zip((42, 42, 43), samples):
        print("seed", seed, repr(output))
    assert runs[0] == runs[1] and runs[0] != runs[2], runs
    turns = "Name a color.\nName another color.\n/clear\nName a color.\n/quit\n"
    flags = ["--chat", "--kv-fp16", "--tokens", "-n", "12", "--temp", ".7",
             "--top-k", "40", "--top-p", ".9", "--repeat-penalty", "1.1", "--seed", "42"]
    chats = [records(engine(*flags, stdin=turns)[1], "Gen token IDs") for _ in range(2)]
    assert len(chats[0]) == 3 and chats[0] == chats[1]
    print("Top-1 parity, seeded one-shot and three-turn sampling passed")
    if opts.dense_engine:
        for penalty in (".8", "1.1", "2.0"):
            flags = ["--kv-fp16", "--tokens", "-p", question, "-n", "64",
                     "--temp", ".7", "--top-k", "40", "--top-p", ".9",
                     "--seed", "42", "--repeat-penalty", penalty]
            _, sparse = engine(*flags)
            _, dense = run([opts.dense_engine, "--gpu", "0", "-m", opts.model, *flags])
            assert records(sparse, "Gen token IDs") == records(dense, "Gen token IDs"), penalty
        print("Sparse and dense reference sampling agreed at three repeat penalties")


def warp():
    question = "Explain in two sentences what a GPU warp is."
    output, _ = run([opts.llama_bin / "llama-cli", "-m", opts.model, "-ngl", "99",
                     "-c", "2048", "-p", question, "-st", "-rea", "off", "--temp", "0",
                     "-n", "32", "--simple-io", "--color", "off", "--no-show-timings",
                     "--no-warmup"])
    expected = re.split(r"> " + re.escape(question) + r"\n\n?", output)[-1].rsplit("\n\nExiting...", 1)[0].rstrip("\n")
    actual, err = engine("--kv-fp16", "--tokens", "-p", question, "-n", "32")
    tokens = records(err, "Gen token IDs")[0]
    ref = ids(expected)
    matched = next((i for i, (a, b) in enumerate(zip(tokens, ref)) if a != b),
                   min(len(tokens), len(ref)))
    print("Native", repr(actual), tokens)
    print("Reference", repr(expected), ref)
    print(f"Greedy prefix {matched}/32")
    assert matched == 32


if __name__ == "__main__":
    if opts.only:
        {"parity": parity, "incremental": incremental, "long": long_context,
         "sampling": sampling, "warp": warp}[opts.only]()
    else:
        parity()
        incremental()
        if opts.long:
            long_context()
