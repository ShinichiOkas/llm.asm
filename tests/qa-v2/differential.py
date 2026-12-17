"""Compare tokenizer, greedy samples, persistent conversations and sequence limits."""
from functools import lru_cache
from pathlib import Path
import re
import subprocess
import tempfile

from rig import ENV, HERE, HYBRID, LLAMA, MODELS, PINNED, preflight, telemetry, guarded, id_line, native, run, tokens

PROMPTS = {
    "factual": "Which ocean borders the west coast of Chile? Give its name.",
    "math": "A train covers 84 km in 72 minutes. Explain how to calculate its speed in km/h.",
    "code": "Write a Python function that finds the first repeated item in a list. Include one example.",
    "russian": "Почему вода в открытой кастрюле закипает при меньшей температуре в горах?",
    "paragraphs": "A library lends maps for three days. A reader picks one up on Tuesday.\n\nThursday is a holiday and the return slot stays open. Explain when it is due.",
}
SAMPLES = {
    "english": "A quiet library opens at nine.",
    "whitespace": "  \t \n\n  end  \n",
    "chatml": "<|im_start|>user\nHello!<|im_end|>",
    "cyrillic": "Привет, как разогнать RTX 3090 на ассемблере?",
    "mixed": "Тест GPU: naïve café, 日本語 and a delta Δ",
    "emoji": "🚀🔥🧠",
    "python": "def echo(x):\n\treturn f'{x!r}'\n",
    "c": 'int main(void) {\n\tputs("hi");\n}',
    "nasm": 'section .data\n\tmsg db "ok", 10, 0\n',
    "decimal": "3.141592653589793", "empty": "", "space": " ",
    "special": "print <|im_end|> literally",
}


def chatml(text, thinking=False):
    if thinking:
        return "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n"
    return "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def tokenizer(module, model, sample, policy=None):
    text = SAMPLES[sample]
    flags = [] if policy else ["--raw"]
    if module == "08":
        out = native(module, model, "--no-think", "--tokenize", *flags, "-p", text)
        actual = list(map(int, out.stdout.split()))
    else:
        out = native(module, model, "--tokens", "-n", "0", *flags, "-p", text)
        if not text and not policy and "Prompt token IDs:" not in out.stderr:
            expected = tokens(model, text)
            return expected == [] and not out.stdout, dict(
                actual=[], expected=expected, id_record=False, rc=out.returncode)
        actual = id_line(out.stderr, "Prompt token IDs")
    if policy:
        prefix, suffix = chatml("{}").split("{}")
        literal_ids = tokens(model, prefix) + tokens(model, text, literal=True) + tokens(model, suffix)
        parsed_ids = tokens(model, chatml(text))
        _, cli_length = reference(model, text, "f32")
        candidates = [ids for ids in (literal_ids, parsed_ids) if len(ids) == cli_length]
        if len(candidates) != 1:
            raise ValueError("llama-cli prompt length does not distinguish the two tokenizations")
        expected = literal_ids if policy == "literal" else candidates[0]
        return actual == expected, dict(actual=actual, expected=expected, cli_prompt_tokens=cli_length,
                                       literal_ids=literal_ids, parse_special_ids=parsed_ids)
    expected = tokens(model, text)
    return actual == expected, dict(actual=actual, expected=expected)


@lru_cache(maxsize=32)
def reference(model, prompt, precision, thinking=False):
    exe = (PINNED if model in HYBRID else LLAMA) / "llama-cli"
    args = [exe, "-m", MODELS[model], "-ngl", "99", "-c", "2048", "-p", prompt,
            "-st", "-rea", "on" if thinking else "off", "--temp", "0", "--seed", "42", "-n", "32",
            "--simple-io", "--color", "off", "--no-show-timings", "--no-warmup",
            "--offline", "--no-escape", "-lv", "5", "-ctk", precision, "-ctv", precision]
    result = run(args)
    ids = list(map(int, re.findall(r"(?:n_decoded|n_gen) = \d+,[^\n]*?next token:\s+(\d+)", result.stderr)))
    eos = set(map(int, re.findall(r"EOG token\s*=\s*(\d+)", result.stderr)))
    if not ids or not re.search(r"offloaded [1-9]\d*/\d+ layers to GPU", result.stderr):
        raise ValueError("missing CUDA offload or llama-cli sampled IDs")
    if "0000:c5:00.0" not in result.stderr.lower():
        raise ValueError("llama-cli did not identify the assigned PCI address")
    if ids[-1] in eos:
        ids.pop()
    count = re.search(r"task.n_tokens = (\d+)", result.stderr)
    if not count:
        raise ValueError("missing llama-cli input length")
    return ids, int(count[1])


def generation(module, model, key, precision, thinking=False):
    expected, length = reference(model, PROMPTS[key], precision, thinking)
    flags = ([] if thinking else ["--no-think"]) if module == "08" else ["--kv-fp" + precision[1:]]
    result = native(module, model, *flags, "-p", PROMPTS[key], "--tokens", "-n", "32", check=False)
    if result.returncode:
        return False, dict(rc=result.returncode, diagnostic=(result.stdout + result.stderr)[-300:],
                           reference=expected, reference_prompt_tokens=length)
    if module == "08":
        actual = list(map(int, result.stdout.split()))
        tok = native(module, model, *flags, "-p", PROMPTS[key], "--tokenize")
        input_ids = list(map(int, tok.stdout.split()))
    else:
        actual = id_line(result.stderr, "Gen token IDs")
        input_ids = id_line(result.stderr, "Prompt token IDs")
    template_ids = tokens(model, chatml(PROMPTS[key], thinking))
    same_input = input_ids == template_ids and len(input_ids) == length
    def prefix(ids):
        return next((i for i, (a, b) in enumerate(zip(ids, expected)) if a != b),
                    min(len(ids), len(expected)))

    evidence = dict(actual=actual, reference=expected, equal_prefix=prefix(actual),
                    native_prompt_tokens=len(input_ids), reference_prompt_tokens=length,
                    template_ids_match=input_ids == template_ids)
    if module == "07" and same_input and actual != expected:
        serial = native(module, model, *flags, "--pp-serial", "-p", PROMPTS[key], "--tokens", "-n", "32")
        ids = id_line(serial.stderr, "Gen token IDs")
        evidence.update(serial_ids=ids, serial_equal_prefix=prefix(ids))
    if module == "08" and same_input and actual != expected:
        serial = native(module, model, *flags, "--prefill-chunk", "1", "-p", PROMPTS[key], "--tokens", "-n", "32")
        ids = list(map(int, serial.stdout.split()))
        evidence.update(serial_ids=ids, serial_equal_prefix=prefix(ids))
    return actual == expected and same_input, evidence


def needle(module, model, target, where):
    needle_text = " The lighthouse access code is 7349."
    question = " What is the lighthouse access code? Reply only with its digits."
    # Each filler phrase starts with whitespace and is cut only at token boundaries.
    phrase = " The archive has an ordinary entry."
    base = len(tokens(model, chatml(needle_text + question)))
    per = len(tokens(model, phrase))
    quotient, remainder = divmod(target - base, per)
    split = {"begin": 0, "middle": quotient // 2, "end": quotient}[where]
    text = phrase * split + needle_text + phrase * (quotient - split) + " x" * remainder + question
    measured = len(tokens(model, chatml(text)))
    if measured != target:
        raise ValueError(f"fixture has {measured} tokens, expected {target}")
    if module == "08":
        encoded = native(module, model, "--no-think", "--tokenize", "-p", text)
        native_length = len(encoded.stdout.split())
        flags = ["--no-think"]
    else:
        flags = ["--kv-fp16"]
    with telemetry() as board:
        result = native(module, model, *flags, "-p", text, "--max-seq", str(target + 64),
                        "-n", "32", timeout=1500)
    if module != "08":
        native_length = int(re.search(r"Prompt tokens: (\d+)", result.stderr)[1])
    answer = result.stdout.strip()
    return native_length == target and answer == "7349", dict(
        prompt_tokens=native_length, needle_prefix_tokens=len(tokens(model, "<|im_start|>user\n" + phrase * split)),
        answer=answer, board=board, timing=result.stderr[-170:])


def boundary(module, model, remaining):
    text = "List numbers starting at one, using words."
    n_input = len(tokens("0.6B" if module == "09" else model, chatml(text)))
    cap = n_input + remaining
    flags = {"07": ["--kv-fp16"], "08": ["--no-think"], "09": []}[module]
    if remaining < 0:
        extra = [] if module == "09" else ["-p", text]
        result = native(module, model, *flags, "--tokens", "--max-seq", str(cap), "-n", "32",
                        *extra, stdin=text + "\n/quit\n" if module == "09" else "", check=False)
        msg = result.stdout + result.stderr
        limit = re.search(r"Context (?:limit|capacity) reached[^\n]*", msg)
        return bool(result.returncode in (0, 1) and limit and "Gen token IDs:" not in msg), dict(
            cap=cap, prompt=n_input, rc=result.returncode, diagnostic=limit[0] if limit else msg[-160:])
    result = native(module, model, *flags, "--tokens", "--max-seq", str(cap), "-n", "32", "-p", text)
    if module == "07":
        ids = id_line(result.stderr, "Gen token IDs")
        observed = len(id_line(result.stderr, "Prompt token IDs"))
    elif module == "08":
        ids = list(map(int, re.findall(r"^([0-9]+)$", result.stdout, re.M)))
        observed = len(native(module, model, "--tokenize", "--no-think", "-p", text).stdout.split())
    else:
        ids = id_line(result.stdout, "Gen token IDs")
        observed = int(re.search(r"Prompt tokens: (\d+)", result.stdout)[1])
    return observed == n_input and len(ids) == remaining, dict(cap=cap, prompt=observed, generated=ids)


def chat(module, model):
    turns = ["Remember that the port is Lima. Reply OK.", "Remember that the bird is an ibis. Reply OK.",
             "Remember that the metal is tin. Reply OK.",
             "List the port, bird and metal I gave you. Give just their three names.",
             "Which bird did I give you? Give only its name."]
    after = ["What port did I give you? If none, say unknown. Now remember the new port is Oslo.",
             "Which new port did I give you? Give only its name."]

    def script(messages):
        return "".join(t + "\n/stats\n" for t in messages)

    def session(commands):
        flags = {"07": ["--chat", "--kv-fp16"], "08": ["--chat", "--no-think"], "09": []}[module]
        output = native(module, model, *flags, "-n", "48", stdin=commands + "/quit\n", merged=True).stdout
        if module == "07":
            positions = re.findall(r"KV (\d+)/", output)
            answers = re.findall(r"--- Output ---\n(.*?)\n--- Perf \(", output, re.S)
        elif module == "08":
            pattern = r"position = (\d+) /[^\n]*\n"
            parts = re.split(pattern, output)
            positions = parts[1::2]
            answers = [part.strip() for part in parts[::2] if part.strip()]
        else:
            output = re.sub(r"\x1b\[[\d;]*m", "", output)
            positions = re.findall(r"KV-cache:\s+(?:FP16 )?(\d+)/", output)
            answers = re.findall(r"Assistant> (.*?)\r?\n\[(?:pp|prefill):", output, re.S)
        return list(map(int, positions)), answers

    # Module 08's /clear itself prints stats.
    reset = "/clear\n" + ("" if module == "08" else "/stats\n")
    positions, answers = session(script(turns) + reset + script(after))
    clean_positions, clean_answers = session(script(after))
    n = len(turns)
    pos_ok = (len(positions) == n + 3 and 0 < positions[0] and
              all(x < y for x, y in zip(positions[:n-1], positions[1:n])) and
              positions[n] == 0 and 0 < positions[-2] < positions[-1])
    replay = (len(clean_answers) == 2 and answers[n:] == clean_answers and
              positions[n+1:] == clean_positions)
    recall = (len(answers) == n + 2 and
              all(re.search(r"\b" + w + r"\b", answers[3], re.I) for w in ["lima", "ibis", "tin"]) and
              "ibis" in answers[4].lower())
    new_fact = len(answers) == n + 2 and "oslo" in answers[-1].lower()
    return bool(pos_ok and recall and replay and new_fact), dict(positions=positions,
        recall=bool(recall), reset_replay=replay, new_fact=new_fact, responses=answers,
        clean_positions=clean_positions, clean_responses=clean_answers)


def traced(module, model):
    flags = (["--gguf", MODELS[model]] if module == "q4k" else
             ["-m", MODELS[model], "-p", "Test", "-n", "1"])
    cmd = guarded(module, *flags)
    idx = cmd.index(next(x for x in cmd if isinstance(x, Path)))
    result = run(cmd[:idx] + ["strace", "-qq", "-e", "open,openat", *cmd[idx:]],
                 check=False, timeout=360)
    matches = re.findall(r'open(?:at)?\([^"\n]*"(/dev/nvidia\d+)",\s*O_[^\n]*?= (-?\d+)', result.stderr)
    opened = sorted({d for d, rc in matches if int(rc) >= 0})
    denied = sorted({d for d, rc in matches if int(rc) < 0})
    out = result.stdout
    ok = result.returncode == 0 and opened == ["/dev/nvidia0"] and not denied
    if module == "09":
        ok &= (len(matches) >= 2 and "24576 MiB" in out and "Prompt tokens:" in out and "Decode:" in out)
    if module == "q4k":
        ok &= (bool(re.search(r"\b31 passed, 0 failed", out)) and "[FAIL]" not in out
               and all(f"Found real {kind} tensor:" in out for kind in ("Q4_K", "Q6_K")))
        out = "\n".join(line for line in out.splitlines() if "GGUF real" in line or
                        "Found real " in line or "PARITY SUMMARY" in line or "[FAIL]" in line)
    return bool(ok), dict(opened=opened, open_calls=matches, denied=denied, rc=result.returncode,
                          output=out[-2000:] or result.stderr.splitlines()[-1:])


@lru_cache(maxsize=1)
def logit_helper(directory):
    root = PINNED.parents[1]
    exe = Path(directory).resolve() / "reference-logits"
    run(["c++", "-O2", "-std=c++17", "-I" + str(root / "include"),
         "-I" + str(root / "ggml/include"), HERE / "reference_logits.cpp",
         "-L" + str(PINNED), "-Wl,-rpath," + str(PINNED),
         "-lllama", "-lggml", "-lggml-base", "-o", exe])
    return exe


def logit_cosine(model, key, thinking):
    import numpy as np
    text = PROMPTS[key]
    ids = tokens(model, chatml(text, thinking))
    with tempfile.NamedTemporaryFile(dir=ENV["TMPDIR"]) as fixture:
        fixture.write(np.asarray(ids, dtype="<u4").tobytes())
        fixture.flush()
        args = guarded("08", "-m", MODELS[model], "--input-ids", fixture.name,
                       "--max-seq", "2048", "--dump-logits")
        preflight()
        native_out = subprocess.run(args, env=ENV, capture_output=True, check=True, timeout=300)
    preflight()
    ref = subprocess.run([logit_helper(ENV["TMPDIR"]), MODELS[model]], env=ENV,
                         input=" ".join(map(str, ids)).encode(), capture_output=True, check=True, timeout=300)
    log = ref.stderr.decode(errors="replace").lower()
    if "0000:c5:00.0" not in log or not re.search(r"offloaded [1-9]\d*/\d+ layers to gpu", log):
        raise ValueError("full-logit reference did not confirm the assigned GPU")
    a, b = [np.frombuffer(x.stdout, dtype="<f4").astype(np.float64) for x in (native_out, ref)]
    if a.shape != b.shape or len(a) != 248320 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("invalid full-vocabulary logit vectors")
    cosine = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    top = [int(np.argmax(v)) for v in (a, b)]
    return cosine >= 0.99, dict(cosine=cosine, logits=len(a), native_reference_top1=top,
                                prompt_tokens=len(ids))


def simulated(model):
    flags = ["--sim-vram-mb", "12288"]
    commands = "Reply OK.\n/stats\n/clear\n/stats\n/bench\n/stats\n/quit\n"
    with telemetry() as board:
        out = native("09", model, *flags, "-n", "4", stdin=commands, merged=True).stdout
    out = re.sub(r"\x1b\[[\d;]*m", "", out)
    budget = re.search(r"Smart KV budget: max_seq=(\d+) \(KV=FP16, eff_vram=12288 MiB", out)
    if not budget:
        return False, dict(log=out[-1200:], board=board)
    cap = int(budget[1])
    expected_cap = {"0.6B": 16384, "4B": 8192, "8B": 4096, "14B": 2048}[model]
    # Use the actual automatically selected capacity for the one-shot admission test.
    prompt = " x" * (cap + 1)
    ids = tokens(model, prompt)
    over = native("09", model, *flags, "--raw", "-p", prompt, "-n", "1", check=False, merged=True)
    rejected = ("Prompt exceeds context limit" in over.stdout and over.returncode == 1
                and "--- Output ---" not in over.stdout and len(ids) == cap + 1)
    positions = [int(p) for p in re.findall(r"KV-cache:\s+FP16 (\d+)/", out)]
    rates = re.findall(r"\((\d+\.\d+) tok/s\)", out.split("--- Live GPU Benchmark")[-1].split("[OK] Benchmark")[0])
    ok = (len(positions) == 3 and positions[0] > 0 and positions[1:] == [0, 0]
          and "Benchmark complete" in out and len(rates) == 2 and min(map(float, rates)) > 0
          and cap == expected_cap and rejected and board["peak_mib"] <= 12288)
    return ok, dict(cap=cap, expected_cap=expected_cap, board=board, positions=positions, bench_rates=rates,
                    overlong_tokens=len(ids), rejection_rc=over.returncode, rejected=rejected,
                    diagnostic=over.stdout.splitlines()[-1:])
