#!/usr/bin/env python3
"""Prompts of more bytes than the token buffer (MAX_PROMPT_TOKENS, 8192).

    make inference
    python3 scripts/test_long_prompt.py [build/asm-llm] [--model FILE.asmbin]

BPE starts with one token per byte, and tok_bpe_piece used to cut a piece of
text to the room left for its tokens. Without --pretok the whole prompt is
one piece, so everything past byte 8192 (8176 with the chat template) was
dropped without a word; with --pretok, one long word was. The engine's
PROMPT_TOKENS (--print-tokens) must be the reference's ids for texts of more
than 8192 bytes, and a prompt of more than 8192 tokens must be refused (exit
status 3, "prompt too long") rather than cut.

The reference reads the model file's own byte map and merge table
(verify_ref.AsmBinModel) and merges the lowest-ranked pair, the leftmost of
equal ones, as the engine does, with a heap instead of a scan (checked
against verify_ref's scan on short texts). For --pretok the texts are ASCII,
where Qwen's pre-tokenizer expression is Python's `re` with ASCII classes.
The model needs a context of more than 8192 tokens, since PROMPT_TOKENS shows
the prompt as cut to the context: without --model one is fabricated
(scripts/make_synth_hf.py, scripts/export_weights.py --max-seq-len 8448;
numpy, no real weights). The engine is stopped once it has printed
PROMPT_TOKENS: the ids are the test, not the prefill.
"""
import argparse
import heapq
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from verify_ref import AsmBinModel  # noqa: E402

MAX_PROMPT_TOKENS = 8192
# QWEN_RE of test_pretok.py with \p{L} = [A-Za-z], \p{N} = [0-9]: exact for ASCII text
ASCII_RE = re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]+[\r\n]*"
                      r"|\s*[\r\n]+|\s+(?!\S)|\s+")


class Reference:
    def __init__(self, path):
        m = AsmBinModel(path)
        self.b2t = [int(x) for x in m.byte_to_tok]
        live = m.ht_rank != 0xFFFFFFFF
        self.pairs = {(int(k) >> 32, int(k) & 0xFFFFFFFF): (int(r), int(c))
                      for k, r, c in zip(m.ht_keys[live], m.ht_rank[live], m.ht_merged[live])}
        self.slow = m

    def bpe(self, data):
        """Lowest rank first, the leftmost of equal ranks: the engine's scan, as a heap over a linked list."""
        tok = [self.b2t[b] for b in data]
        n = len(tok)
        nxt = list(range(1, n + 1))
        prv = list(range(-1, n - 1))
        alive = [True] * n
        heap = []

        def push(i):
            j = nxt[i]
            if j < n:
                hit = self.pairs.get((tok[i], tok[j]))
                if hit:
                    heapq.heappush(heap, (hit[0], i, j, tok[i], tok[j], hit[1]))
        for i in range(n - 1):
            push(i)
        while heap:
            _, i, j, a, b, c = heapq.heappop(heap)
            if not (alive[i] and alive[j] and nxt[i] == j and tok[i] == a and tok[j] == b):
                continue
            tok[i] = c
            alive[j] = False
            nxt[i] = nxt[j]
            if nxt[j] < n:
                prv[nxt[j]] = i
            if prv[i] >= 0:
                push(prv[i])
            push(i)
        return [tok[i] for i in range(n) if alive[i]]

    def pretok(self, text):
        assert text.isascii()
        out, pos = [], 0
        while pos < len(text):
            piece = ASCII_RE.match(text, pos).group(0)
            out += self.bpe(piece.encode())
            pos += len(piece)
        return out


def corpus(n_bytes):
    """ASCII text of n_bytes from scripts/eval_texts, repeated."""
    d = os.path.join(HERE, "eval_texts")
    text = "".join(open(os.path.join(d, f), encoding="utf-8").read() for f in sorted(os.listdir(d)))
    assert text.isascii()
    return (text * (n_bytes // len(text) + 1))[:n_bytes]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin", nargs="?", default=os.path.join(HERE, "..", "build", "asm-llm"))
    ap.add_argument("--model", help="a model with a context of more than 8192 tokens (default: fabricated)")
    a = ap.parse_args()
    if a.model is None:
        tmp = tempfile.TemporaryDirectory()
        a.model = os.path.join(tmp.name, "model.asmbin")
        for cmd in ([os.path.join(HERE, "make_synth_hf.py"), "--out", os.path.join(tmp.name, "hf"), "--shape", "tiny"],
                    [os.path.join(HERE, "export_weights.py"), "--model-dir", os.path.join(tmp.name, "hf"),
                     "--out", a.model, "--max-seq-len", "8448"]):
            subprocess.run([sys.executable, *cmd], check=True, capture_output=True)
    ref = Reference(a.model)
    fails = 0

    def check(name, ok, detail=""):
        nonlocal fails
        fails += not ok
        print("%s  %s%s" % ("ok  " if ok else "FAIL", name, (": " + detail) if detail and not ok else ""))

    def run(text, *flags, chat=False):
        """(exit status, PROMPT_TOKENS ids or None, stderr); the engine is stopped once it printed the ids"""
        cmd = [a.bin, "-m", a.model, "-p", text, "-n", "1", "-t", "2", "-c", "8448", "--print-tokens"] + \
            ([] if chat else ["--raw"]) + list(flags)
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        err, ids = b"", None
        for line in p.stderr:
            err += line
            if line.startswith(b"PROMPT_TOKENS:"):
                ids = [int(x) for x in line[14:].split(b",")]
                p.kill()
                break
        p.stderr.close()
        rc = p.wait(timeout=3600)
        return (0 if ids is not None else rc), ids, err

    def same(name, text, want, *flags, chat=False):
        rc, got, err = run(text, *flags, chat=chat)
        if got is None:
            return check(name, False, "exit %d, %r" % (rc, err[-200:]))
        i = next((k for k in range(min(len(want), len(got))) if want[k] != got[k]), min(len(want), len(got)))
        check(name, got == want,
              "%d reference ids, %d from the engine, first difference at %d" % (len(want), len(got), i))

    def refused(name, text, *flags, chat=False):
        rc, got, err = run(text, *flags, chat=chat)
        check(name, rc == 3 and got is None and b"prompt too long" in err, "exit %d, %r" % (rc, err[-200:]))

    # Feed several turns in one write. An unread tail must not become a command.
    def interactive(data, turns, errors=0):
        p = subprocess.run([a.bin, "-m", a.model, "--chat", "--raw", "-n", "1", "-t", "1",
                            "-c", "64", "--print-tokens"], input=data, capture_output=True, timeout=30)
        actual = re.findall(rb"PROMPT_TOKENS: *([0-9,]+)", p.stderr)
        want = [",".join(map(str, ref.bpe(text))).encode() for text in turns]
        check("chat: %d input bytes, %d rejected turns" % (len(data), errors),
              p.returncode == 0 and actual == want and p.stderr.count(b"too long") == errors,
              repr(p.stderr[-300:]))

    interactive(b" " * 4095 + b"first\r\nsecond", [b"first", b"second"])
    interactive(b" " * 65534 + b"x\n/quit\n", [b"x"])
    interactive(b"a\n" + b" " * 65535 + b"/quit\nb\n", [b"a", b"b"], 1)
    interactive(b"a\n" + b" " * 65536, [b"a"], 1)
    interactive(b"/quit\x00suffix\nok\n", [b"ok"], 1)
    interactive(b"0123456789" * 100 + b"\nok\n", [b"ok"], 1)

    p = subprocess.run([a.bin, "-m", a.model, "--chat", "--raw", "-c", "64", "-t", "1",
                        "-p", "0123456789" * 100, "--print-tokens"], input=b"", capture_output=True, timeout=30)
    check("chat: oversized initial -p", p.returncode == 3 and b"prompt too long" in p.stderr
          and b"PROMPT_TOKENS:" not in p.stderr, repr(p.stderr[-300:]))

    # the heap against verify_ref's scan
    for t in ["hello world", corpus(700), "a" * 300, "ab" * 150 + "abab", "The capital of France is Paris."]:
        check("reference heap == scan, %d bytes" % len(t), ref.bpe(t.encode()) == ref.slow.encode_bpe(t))

    # Repeated pairs exercise the leftmost tie at the scan/tree boundary and
    # when the tree has to pad a piece to the next power of two.
    for n in (31, 32, 33, 63, 64, 65):
        tied = ("abab" * n)[:n]
        want = ref.slow.encode_bpe(tied)
        same("plain, repeated pairs at %d bytes" % n, tied, want)
        same("--pretok, repeated pairs at %d bytes" % n, tied, want, "--pretok")

    long_text = corpus(9918)                                    # one piece without the pre-tokenizer
    word = "".join(c for c in corpus(30000) if c.isalpha())[:9000]  # one piece with it
    plain = ref.bpe(long_text.encode())
    print("%d bytes: %d ids without the pre-tokenizer, %d with it; a word of %d letters: %d ids"
          % (len(long_text), len(plain), len(ref.pretok(long_text)), len(word), len(ref.bpe(word.encode()))))
    same("plain, %d bytes" % len(long_text), long_text, plain)
    same("--pretok, %d bytes" % len(long_text), long_text, ref.pretok(long_text), "--pretok")
    same("--pretok, one word of %d bytes" % len(word), word, ref.bpe(word.encode()), "--pretok")
    same("plain, one word of %d bytes" % len(word), word, ref.bpe(word.encode()))
    same("--pretok, the word after 2000 bytes of text", corpus(2000) + " " + word,
         ref.pretok(corpus(2000) + " " + word), "--pretok")
    # chat template: 3 ids before the text, 9 after it (think off)
    rc, got, err = run(long_text, chat=True)
    check("plain, chat template, %d bytes" % len(long_text),
          got is not None and len(got) == len(plain) + 12 and got[3:-9] == plain,
          "exit %d, %s ids" % (rc, len(got) if got else None))
    # more than 8192 tokens: refused, in both modes and with the template
    big = corpus(20000)
    n_big = len(ref.pretok(big))
    assert n_big > MAX_PROMPT_TOKENS and len(ref.bpe(big.encode())) > MAX_PROMPT_TOKENS
    refused("--pretok, %d bytes (%d ids)" % (len(big), n_big), big, "--pretok")
    refused("plain, %d bytes" % len(big), big)
    refused("chat template, %d bytes" % len(big), big, chat=True)
    # at the limit: the most whole pieces that fit in 8192 ids, then one piece more
    pieces, pos = [], 0
    while pos < len(big):
        pieces.append(ASCII_RE.match(big, pos).group(0))
        pos += len(pieces[-1])
    n = k = 0
    while n + len(ref.bpe(pieces[k].encode())) <= MAX_PROMPT_TOKENS:
        n += len(ref.bpe(pieces[k].encode()))
        k += 1
    edge = "".join(pieces[:k])
    same("--pretok, %d bytes, %d ids (the most whole pieces that fit)" % (len(edge), n), edge,
         ref.pretok(edge), "--pretok")
    refused("--pretok, %d bytes, one piece more" % (len(edge) + len(pieces[k])), edge + pieces[k], "--pretok")
    print("test_long_prompt: %d failure(s)" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
