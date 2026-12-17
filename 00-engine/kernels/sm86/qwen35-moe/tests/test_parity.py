"""Check the pinned 35B and optional 0.8B GGUF against llama.cpp golden IDs."""
import argparse
import array
import os
from pathlib import Path
import subprocess


PROMPT = "Name the capital of France."
INPUT = [248045, 846, 198, 657, 279, 6511, 314, 9338,
         13, 248046, 198, 248045, 74455, 198, 248068, 198]
MOE = [90700, 8340, 25, 271, 16, 13, 220, 2972,
       27382, 1386, 279, 6007, 3296, 64700, 561, 1156]
DENSE = [90700, 8340, 25, 271, 16, 13, 220, 2972,
         2014, 53983, 279, 5952, 64700, 561, 1156, 369]
MOE_NO_THINK = [760, 6511, 314, 9338, 369, 2972, 57590, 159034,
                271, 46162, 303, 279, 9897, 81183, 919, 314]


MOON = "Give ten numbered facts about the Moon, with a sentence for each point."
MOON_INPUT = [248045, 846, 198, 33963, 5600, 47193, 12688, 883, 279, 16820, 11, 440,
              264, 11316, 364, 1754, 1406, 13, 248046, 198, 248045, 74455, 198, 248068,
              271, 248069, 271]
DENSE_NO_THINK = [16, 13, 561, 16820, 369, 279, 1132, 5629, 22486, 25659, 286, 279,
                  8964, 13, 198, 17]


def check(executable, model, gpu, expected, expected_input=INPUT, options=(), reference=None, prompt=PROMPT):
    cmd = [executable, "-m", str(model), "-p", prompt, *options]

    def ids(*args):
        return list(map(int, subprocess.check_output(cmd + list(args), timeout=120).split()))

    inputs = ids("--tokenize")
    assert inputs == expected_input, (inputs, expected_input)
    output = ids("--gpu", str(gpu), "--tokens", "-n", str(len(expected)))
    assert output == expected, (output, expected)
    if reference:
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu))
        raw = subprocess.check_output([reference, str(model), "--greedy16"],
                                      input=array.array("I", inputs).tobytes(), env=env, timeout=180)
        live = list(map(int, raw.split()))
        assert output == live, (output, live)
    print(f"{model.name}: matched {len(inputs)} input and {len(output)} output IDs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable")
    parser.add_argument("moe", type=Path)
    parser.add_argument("--dense", type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--reference", help="optional pinned llama.cpp test adapter")
    parser.add_argument("--kv-fp16", action="store_true")
    cfg = parser.parse_args()
    mode = ("--kv-fp16",) if cfg.kv_fp16 else ("--kv-fp32",)
    check(cfg.executable, cfg.moe, cfg.gpu, MOE, options=mode, reference=cfg.reference)
    check(cfg.executable, cfg.moe, cfg.gpu, MOE_NO_THINK,
          INPUT[:-1] + [271, 248069, 271], ("--no-think", *mode), cfg.reference)
    if cfg.dense is not None:
        check(cfg.executable, cfg.dense, cfg.gpu, DENSE, options=mode, reference=cfg.reference)
        check(cfg.executable, cfg.dense, cfg.gpu, DENSE_NO_THINK, MOON_INPUT,
              ("--no-think", *mode), cfg.reference, MOON)
