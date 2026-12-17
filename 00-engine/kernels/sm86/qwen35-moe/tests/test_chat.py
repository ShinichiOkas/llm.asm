"""Replay a three-turn session and test retrieval from a long text prompt."""
import argparse
from pathlib import Path
import re
import struct
import subprocess
import tempfile


def main():
    p = argparse.ArgumentParser()
    p.add_argument("executable")
    p.add_argument("model")
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--long-tokens", type=int, default=2048)
    p.add_argument("--kv-fp16", action="store_true")
    cfg = p.parse_args()
    base = [cfg.executable, "-m", cfg.model, "--gpu", str(cfg.gpu), "--no-think"]
    if cfg.kv_fp16:
        base.append("--kv-fp16")
    def call(*args, stdin=None):
        return subprocess.check_output(base + list(args), input=stdin, timeout=180)
    def ids(*args):
        return list(map(int, call(*args).split()))
    prompts = [
        "Remember my access phrase: cobalt orchid. Reply only OK.",
        "What is two plus three? Reply with one word.",
        "What access phrase did I give you? Reply with the exact two words.",
    ]
    max_gen = "32"
    script = "".join(prompt+"\n/stats\n" for prompt in prompts)
    script += "/clear\n"+prompts[0]+"\n/stats\n/quit\n"
    out = call("--chat", "--tokens", "-n", max_gen, stdin=script.encode()).decode()
    segments = re.split(r"position = (\d+) / [^\n]*\n", out)
    assert len(segments) == 11, out
    replies = [list(map(int, segments[i].split())) for i in [0,2,4]]
    positions = [int(segments[i]) for i in [1,3,5,7]]
    assert positions[-1] == 0, positions
    assert list(map(int, segments[8].split())) == replies[0], out
    assert int(segments[9]) == positions[0], out
    sep = ids("--tokenize", "--raw", "-p", "<|im_end|>\n")
    history = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"history.u32"
        def write(seq):
            path.write_bytes(struct.pack(f"<{len(seq)}I", *seq))
        for i,prompt in enumerate(prompts):
            if i: history += sep
            history += ids("--tokenize", "-p", prompt)
            assert positions[i] == len(history)+len(replies[i]), (i, positions[i],len(history),replies[i])
            if i<2: history += replies[i]
        write(history)
        replay = ids("--input-ids",str(path),"--tokens","-n",max_gen)
        assert replay == replies[-1], (replies[-1],replay)
        write(replies[-1])
        answer = call("--input-ids",str(path),"--detokenize").decode()
        print(f"Three-turn replay matched {len(replay)} tokens, positions {positions}. Answer {answer!r}.",flush=True)
        assert "cobalt orchid" in answer.lower(), answer
        filler = " The inventory record is complete."
        count = len(ids("--raw","--tokenize","-p",filler))
        pieces = (cfg.long_tokens + count - 1) // count
        for name, before in [("beginning", 0), ("middle", pieces // 2), ("end", pieces)]:
            text = (filler * before + " Memorize the access phrase cobalt orchid." +
                    filler * (pieces - before) +
                    " What access phrase was given? Reply with the exact two words.")
            length = len(ids("--tokenize", "-p", text))
            assert length >= cfg.long_tokens
            answer = call("--max-seq", str(max(32768, length + 32)),
                          "-p", text, "-n", max_gen).decode()
            print(f"{name}, {length} tokens, answer {answer.strip()!r}", flush=True)
            assert "cobalt orchid" in answer.lower(), answer
        if cfg.kv_fp16:
            status = call("--chat", "--max-seq", "65536", stdin=b"/stats\n/quit\n").decode()
            assert "position = 0 / 65536" in status, status
            print(status.strip(), flush=True)


if __name__ == "__main__":
    main()
