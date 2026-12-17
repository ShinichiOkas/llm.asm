"""Exercise the public sampling flags and compare repeated seeded runs."""
import argparse
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable")
    parser.add_argument("model")
    parser.add_argument("--gpu", type=int, required=True)
    cfg = parser.parse_args()
    command = [cfg.executable, "-m", cfg.model, "--gpu", str(cfg.gpu), "--kv-fp16",
               "-p", "Invent a name for an unusual flower.", "--tokens", "-n", "20"]

    def tokens(*args):
        result = subprocess.check_output(command + list(args), timeout=90)
        ids = list(map(int, result.split()))
        assert ids
        return ids

    distribution = ["--temp", "0.7", "--top-k", "40", "--top-p", "0.9"]
    initial = tokens(*distribution, "--seed", "42")
    assert tokens(*distribution, "--seed", "42") == initial
    assert tokens(*distribution, "--seed", "43") != initial
    greedy = tokens("--temp", "0")
    assert tokens("--temp", "0.7", "--top-k", "1", "--seed", "4294967295") == greedy
    assert tokens("--temp", "0", "--top-k", "0", "--top-p", "0.01",
                  "--repeat-penalty", "10", "--seed", "1") == greedy
    assert tokens(*distribution, "--seed", "42", "--repeat-penalty", "2") != initial
    assert tokens("--temp", "0.7", "--top-k", "0", "--top-p", "0", "--seed", "0") == greedy
    for option, value in [("--top-p", "1.1"), ("--seed", "4294967296"),
                          ("--temp", "-1"), ("--repeat-penalty", "0")]:
        bad = subprocess.run(command + [option, value], capture_output=True, timeout=10)
        assert bad.returncode != 0
    print(f"Seed 42 reproduced {len(initial)} IDs: {initial}")
    print("Seed variation, nucleus, greedy, repetition penalty and parameter limits passed.")


if __name__ == "__main__":
    main()
