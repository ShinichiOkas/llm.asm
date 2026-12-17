"""Check that a long prompt gives the same next-token logits in large and small prefill chunks.

Prefill chunks above 192 tokens take the SM120 IMMA GEMM paths (P20-P23); 64-token
chunks do not. Both runs must agree: cosine >= MIN_COSINE and each run's top token among
the other's TOP_K. Qwen4's top logits sit close together, so the argmax alone can differ
between chunk sizes (cosine 0.98-0.99 on a sound build, 0.979 with PLE). The P21 quantizer input
bug fixed in #316 gave 0.80 on Qwen4 with PLE and 0.31 on Qwen3.5-0.8B.

    python3 tests/test_long_prefill.py ../../../bin/qwen35 MODEL.gguf --gpu 0 [--ple-gguf PLE.gguf]
"""
import argparse
import array
import math
import os
import subprocess

MIN_COSINE = 0.95
TOP_K = 5
SMALL_CHUNK = 64
SENTENCE = ("Sentence {i}: the engine reads the model weights from VRAM, multiplies them by the "
            "activations of each token, and writes the result for the next layer to read. ")
SENTENCES = 40  # about 1,000 tokens: several large chunks, each above the 192-token IMMA cut


def logits(executable, model, gpu, prompt, options=()):
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu))
    cmd = [executable, "-m", model, "--gpu", str(gpu), "--raw", "--no-mtp", "-p", prompt,
           "--dump-logits", *options]
    out = subprocess.run(cmd, check=True, capture_output=True, env=env, timeout=600).stdout
    if not out or len(out) % 4:
        raise SystemExit(f"{' '.join(options) or 'default chunk'}: bad --dump-logits output ({len(out)} bytes)")
    return array.array("f", out)


def compare(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    cosine = dot / norm if norm else 0.0
    top = lambda v: sorted(range(len(v)), key=v.__getitem__, reverse=True)[:TOP_K]
    return cosine, top(a), top(b)


def main():
    parser = argparse.ArgumentParser(description="long-prompt logits: large vs small prefill chunks")
    parser.add_argument("executable")
    parser.add_argument("model")
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--ple-gguf", help="Qwen4 per-layer embedding GGUF (the second shard)")
    args = parser.parse_args()
    prompt = "".join(SENTENCE.format(i=i) for i in range(SENTENCES))
    ple = ("--ple-gguf", args.ple_gguf) if args.ple_gguf else ()
    large = logits(args.executable, args.model, args.gpu, prompt, ple)
    small = logits(args.executable, args.model, args.gpu, prompt, (*ple, "--prefill-chunk", str(SMALL_CHUNK)))
    if len(large) != len(small):
        raise SystemExit(f"logit counts differ: {len(large)} vs {len(small)}")
    cosine, top_large, top_small = compare(large, small)
    name = os.path.basename(args.model)
    print(f"{name}: cosine {cosine:.5f}, top {top_large} (default chunk) vs {top_small} (chunk {SMALL_CHUNK})")
    if cosine < MIN_COSINE or top_large[0] not in top_small or top_small[0] not in top_large:
        raise SystemExit(f"{name}: long-prompt logits differ between prefill chunk sizes")


if __name__ == "__main__":
    main()
