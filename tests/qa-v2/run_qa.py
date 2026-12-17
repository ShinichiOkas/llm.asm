"""Verify the four existing binaries on the assigned rig. JSON lines go to stdout."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

from boot import ISOS, boot
from differential import PROMPTS, SAMPLES, boundary, chat, generation, logit_cosine, needle, simulated, tokenizer, traced
from rig import ENV, GPUInUse, HERE, HYBRID, TARGETS, preflight, run

SECTIONS = ("static", "formats", "devices", "q4k", "tokenizer", "generation",
            "boundary", "chat", "needle", "boot", "logits", "simulation")


def cases(section):
    if section == "static":
        from audit_binaries import audits
        yield from audits()
    elif section == "formats":
        from fuzz_gguf import formats
        yield from formats()
    elif section == "boot":
        for model in ISOS:
            yield model, boot, (model,)
    elif section == "devices":
        for mod, model in (("07", "0.6B"), ("08", "0.8B"), ("09", "asmbin")):
            yield mod, traced, (mod, model)
    elif section == "q4k":
        for model in ("MiniCPM", "Qwen-VL"):
            yield model, traced, ("q4k", model)
    elif section == "tokenizer":
        for mod, model in (("07", "0.6B"), ("08", "0.8B")):
            for sample in SAMPLES:
                yield f"{mod}/{sample}", tokenizer, (mod, model, sample)
            for policy in ("literal", "cli"):
                yield f"{mod}/{policy}-in-user-turn", tokenizer, (mod, model, "special", policy)
    elif section == "generation":
        for model in ("0.6B", "4B", "8B", "14B", "32B", *HYBRID):
            mod = "08" if model in HYBRID else "07"
            for key in PROMPTS:
                if mod == "08" and key == "paragraphs":
                    continue
                if mod == "08":
                    for thinking in (False, True):
                        mode = "think" if thinking else "no-think"
                        yield f"{model}/{key}/{mode}", generation, (mod, model, key, "f32", thinking)
                else:
                    for precision in ("f16", "f32"):
                        yield f"{model}/{key}/{precision}", generation, (mod, model, key, precision)
    elif section == "logits":
        for model in HYBRID:
            for key in ("factual", "math", "code", "russian"):
                for thinking in (False, True):
                    mode = "think" if thinking else "no-think"
                    yield f"{model}/{key}/{mode}", logit_cosine, (model, key, thinking)
    elif section == "simulation":
        for model in ("0.6B", "4B", "8B", "14B"):
            yield model, simulated, (model,)
    elif section == "boundary":
        for mod, model in (("07", "0.6B"), ("08", "0.8B"), ("09", "asmbin")):
            for remaining in (-1, 0, 3):
                name = "chat-overlong" if mod == "09" and remaining < 0 else f"space-{remaining}"
                yield f"{mod}/{name}", boundary, (mod, model, remaining)
    elif section == "chat":
        for mod, model in (("07", "8B"), ("07", "14B"), ("07", "32B"), ("08", "35B"), ("09", "asmbin")):
            yield f"{mod}/{model}", chat, (mod, model)
    elif section == "needle":
        for mod, model, lengths in (("07", "8B", (8192, 16384)), ("07", "14B", (8192,)),
                                    ("07", "32B", (4096,)), ("08", "35B", (8192,))):
            for size in lengths:
                for where in ("begin", "middle", "end"):
                    yield f"{model}/{size}/{where}", needle, (mod, model, size, where)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=SECTIONS, action="append")
    parser.add_argument("--no-build", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--graph-control", action="store_true",
                        help="phase 08 diagnostic relink for the known ordinal mismatch")
    parser.add_argument("--match", default="", help="substring of section/case")
    args = parser.parse_args()
    if args.graph_control and args.section and any(s not in ("generation", "chat", "needle", "boundary", "devices") for s in args.section):
        parser.error("graph control supports devices, generation, chat, needle and boundary")
    sections = args.section or (("devices", "generation", "chat", "boundary", "needle") if args.graph_control else SECTIONS)
    if any(s not in ("static", "boot") for s in sections):
        preflight()
    with tempfile.TemporaryDirectory(dir=HERE) as dirname:
        folder = Path(dirname)
        ENV.update(TMPDIR=str(folder), XDG_CACHE_HOME=str(folder), XDG_STATE_HOME=str(folder),
                   CUDA_CACHE_DISABLE="1")
        if args.graph_control:
            ok, device = traced("08", "0.8B")
            if ok or device["opened"] or device["denied"] != ["/dev/nvidia3"]:
                parser.error("graph control requires the confirmed baseline device mapping failure")
            obj = folder / "graph_control.o"
            run(["nasm", "-f", "elf64", HERE / "graph_control.asm", "-o", obj])
            build = TARGETS["08"].parent
            out = folder / "qwen35-graph-control"
            run(["ld", "-static", "-nostdlib", "-z", "noexecstack", "--wrap=gpu_init",
                 "-o", out, *[build / (o + ".o") for o in ("main", "kernels", "nvrm", "syscalls", "tokenizer")], obj])
            TARGETS["08"] = out
        return execute(args, sections, parser)


def execute(args, sections, parser):
    failed = total = 0
    for section in sections:
        for name, fn, params in cases(section):
            case = section + "/" + name
            if args.graph_control:
                if params[0] != "08":
                    continue
                case = "control/" + case
            if args.match not in case:
                continue
            started = time.monotonic()
            try:
                ok, evidence = fn(*params)
            except GPUInUse:
                raise
            except Exception as e:
                ok, evidence = False, {"error": str(e)[:750]}
            failed += not ok
            total += 1
            print(json.dumps(dict(case=case, ok=ok, seconds=round(time.monotonic()-started, 2),
                                  evidence=evidence), ensure_ascii=False), flush=True)
    if not total:
        parser.error("no cases matched")
    print(f"{total-failed}/{total} passed", file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
