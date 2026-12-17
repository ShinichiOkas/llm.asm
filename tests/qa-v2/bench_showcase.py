"""Measure prompt processing and decode on physical GPU 3 and print the comparison table."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
import tempfile
import time

from rig import BUS, ENV, HERE, HYBRID, LLAMA, MODELS, PINNED, TARGETS, exclusive_samples, native, preflight, run, telemetry

ORDER = ("0.6B", "4B", "8B", "14B", "32B", "0.8B", "35B")
METRICS = ("pp128", "pp512", "tg64", "tg128")
REPS = 5


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def condition(target):
    """Start each backend block at the same reported board temperature."""
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        preflight()
        raw = run(["nvidia-smi", "-i", "3", "--query-gpu=temperature.gpu",
                   "--format=csv,noheader,nounits"]).stdout
        temp = int(raw)
        if temp == target:
            return temp
        if temp > target:
            time.sleep(0.35 if temp - target <= 2 else 2)
        else:
            native("07", "0.6B", "--kv-fp16", "--bench-pp", "1", "--bench-tg", "512")
    raise RuntimeError(f"GPU did not reach {target} C in four minutes")


def native_block(model):
    samples = {key: [] for key in METRICS}
    for _ in range(REPS):
        if model in HYBRID:
            out = native("08", model, "--max-seq", "512", "--bench").stdout
            for key in METRICS:
                ns = int(re.search(r"^" + key + r" (\d+) ns,", out, re.M)[1])
                samples[key].append(int(key[2:]) * 1e9 / ns)
        else:
            for key in METRICS:
                length = key[2:]
                if key.startswith("pp"):
                    direction = "Prefill"
                    flags = ["--bench-pp", length, "-n", "1"]
                else:
                    direction = "Decode"
                    flags = ["--bench-pp", "1", "--bench-tg", length]
                out = native("07", model, "--kv-fp16", "--max-seq", "512", *flags).stderr
                match = re.search(direction + r":\s+(\d+) tok in [\d.]+ ms \(([\d.]+) tok/s\)", out)
                if not match or int(match[1]) != int(key[2:]):
                    raise ValueError(f"wrong token count for {key}: {out[-300:]}")
                samples[key].append(float(match[2]))
    return {"samples_ts": samples}


def reference_block(model, binary=None, kv="f16"):
    if binary is None:
        binary = (PINNED if model in HYBRID else LLAMA) / "llama-bench"
    args = [binary, "-m", MODELS[model], "-ngl", "99", "-r", str(REPS),
            "-p", "128,512", "-n", "64,128", "-ctk", kv, "-ctv", kv, "-dev", "CUDA0", "-o", "json", "-v"]
    result = run(args, timeout=600)
    offload = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", result.stderr)
    if BUS not in result.stderr.lower() or not offload or any(int(n) == 0 or n != total for n, total in offload):
        raise RuntimeError("reference missing GPU identity or layer offload")
    rows = json.loads(result.stdout)
    samples = {}
    for row in rows:
        key = f"pp{row['n_prompt']}" if row["n_prompt"] else f"tg{row['n_gen']}"
        if (row["n_gpu_layers"] != 99 or len(row["samples_ts"]) != REPS or
                row["type_k"] != kv or row["type_v"] != kv):
            raise ValueError("incomplete reference run")
        samples[key] = row["samples_ts"]
    if set(samples) != set(METRICS):
        raise ValueError("missing reference metric")
    return dict(argv=list(map(str, args)), rows=rows, samples_ts=samples)


def fp32_reference(work):
    """Enable the pinned benchmark's missing FP32 CLI spelling in a private build."""
    root = PINNED.parents[1]
    source_dir = root / "tools/llama-bench"
    source = (source_dir / "llama-bench.cpp").read_text()
    entry = "static ggml_type ggml_type_from_name(const std::string & s) {"
    if source.count(entry) != 1:
        raise ValueError("pinned benchmark argument parser changed")
    candidate = work / "llama-bench.cpp"
    candidate.write_text(source.replace(entry, entry + '\n    if (s == "f32") return GGML_TYPE_F32;'))
    binary = work / "llama-bench"
    run(["c++", "-O3", "-DNDEBUG", "-std=c++17", "-fPIC", "-DGGML_BACKEND_SHARED",
         "-DGGML_SHARED", "-DGGML_USE_CPU", "-DGGML_USE_CUDA", "-DLLAMA_SHARED",
         "-DLLAMA_SUBPROCESS", *["-I" + str(root / folder) for folder in
                                ("tools/llama-bench", "common", "vendor", "include", "ggml/include")],
         candidate, source_dir / "main.cpp", "-L" + str(PINNED), "-Wl,-rpath," + str(PINNED),
         "-lllama-common", "-lllama", "-lggml", "-lggml-cpu", "-lggml-cuda", "-lggml-base",
         PINNED.parent / "common/libllama-common-base.a", "-o", binary], timeout=150)
    return binary


def matched_control(model, binary, target_c):
    start = condition(target_c)
    utc = datetime.now(timezone.utc).isoformat()
    with exclusive_samples(), telemetry() as counters:
        data = reference_block(model, binary=binary, kv="f32")
    data.update(telemetry=counters, conditioned_start_c=start, started_utc=utc,
                finished_utc=datetime.now(timezone.utc).isoformat(),
                executable_sha256=file_sha256(binary),
                source_sha256=file_sha256(PINNED.parents[1] / "tools/llama-bench/llama-bench.cpp"),
                control_source_sha256=file_sha256(binary.with_suffix(".cpp")))
    return data


def summary(rates):
    return f"{statistics.mean(rates):,.1f} ± {statistics.stdev(rates):,.1f}"


def table(models):
    for short, long in (("pp128", "pp512"), ("tg64", "tg128")):
        print(f"| Model | Native {short} | CUDA {short} | Native/CUDA | Native {long} | CUDA {long} | Native/CUDA |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for model in ORDER:
            if model not in models:
                continue
            row = [MODELS[model].stem]
            for key in (short, long):
                native_rates = models[model]["native"]["samples_ts"][key]
                cuda_rates = models[model]["reference"]["samples_ts"][key]
                row += [summary(native_rates), summary(cuda_rates),
                        f"{statistics.mean(native_rates) / statistics.mean(cuda_rates):.2f}x"]
            print("| " + " | ".join(row) + " |")
        print()

    if any("reference_fp32_control" in row for row in models.values()):
        print("| Qwen3.5 FP32 CUDA control | pp128 | pp512 | tg64 | tg128 |")
        print("|---|---:|---:|---:|---:|")
        for model in HYBRID:
            if model in models and "reference_fp32_control" in models[model]:
                samples = models[model]["reference_fp32_control"]["samples_ts"]
                rates = [summary(samples[key]) for key in METRICS]
                print("| " + " | ".join([MODELS[model].stem, *rates]) + " |")
        print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=ORDER, action="append")
    parser.add_argument("--start-c", type=int, default=60)
    parser.add_argument("--output", type=Path, default=HERE / "showcase_benchmarks.json")
    cfg = parser.parse_args()
    preflight()
    board = run(["nvidia-smi", "-i", "3", "--query-gpu=name,uuid,pci.bus_id,driver_version,power.limit",
                 "--format=csv,noheader"]).stdout.strip()
    result = dict(utc=datetime.now(timezone.utc).isoformat(), gpu=board, start_target_c=cfg.start_c,
                  repetitions=REPS, models={}, executable_sha256={
                      str(exe): file_sha256(exe)
                      for exe in [TARGETS["07"], TARGETS["08"], LLAMA / "llama-bench", PINNED / "llama-bench",
                                  PINNED / "libllama-bench-impl.so", PINNED / "libllama.so",
                                  PINNED / "libggml-cuda.so"]})
    with tempfile.TemporaryDirectory(dir=HERE) as scratch:
        ENV.update(TMPDIR=scratch, XDG_CACHE_HOME=scratch, XDG_STATE_HOME=scratch, CUDA_CACHE_DISABLE="1")
        control_binary = None
        for index, model in enumerate(ORDER):
            if cfg.model and model not in cfg.model:
                continue
            print(f"Measuring {model}", file=sys.stderr, flush=True)
            blocks = [("native", native_block), ("reference", reference_block)]
            if index % 2:
                blocks.reverse()
            data = dict(gguf=str(MODELS[model]), gguf_sha256=file_sha256(MODELS[model]),
                        native_kv="f32" if model in HYBRID else "f16", reference_kv="f16",
                        order=[name for name, _ in blocks])
            for name, measure in blocks:
                start = condition(cfg.start_c)
                utc = datetime.now(timezone.utc).isoformat()
                with exclusive_samples(), telemetry() as counters:
                    data[name] = measure(model)
                data[name].update(telemetry=counters, conditioned_start_c=start, started_utc=utc,
                                  finished_utc=datetime.now(timezone.utc).isoformat())
            limits = [data[name]["telemetry"]["limits_w"] for name, _ in blocks]
            if len(limits[0]) != 1 or limits[0] != limits[1]:
                raise RuntimeError("board power cap changed across measurements")
            if model in HYBRID:
                if control_binary is None:
                    control_binary = fp32_reference(Path(scratch))
                data["reference_fp32_control"] = matched_control(model, control_binary, cfg.start_c)
                if data["reference_fp32_control"]["telemetry"]["limits_w"] != limits[0]:
                    raise RuntimeError("board power cap changed for the FP32 control")
            result["models"][model] = data
            tmp = cfg.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=2) + "\n")
            tmp.replace(cfg.output)
    table(result["models"])


if __name__ == "__main__":
    main()
