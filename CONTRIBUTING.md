# Contributing to llm.asm

Thank you for checking out **llm.asm**. This repository explores how far pure low-level AI can go without runtime bloat: hand-assembled x86-64 NASM and GPU SASS, zero libc, zero libcuda, zero nvcc/ptxas, deterministic math, and hard hardware verification.

To keep `main` fast, reviewable, and maintainable, we enforce strict pull request rules.

## Strict PR Policy: One PR = One Feature

- **One PR = One focused feature, bug fix, or hardware slice.** Do not bundle unrelated changes (for example, thread-pool changes + SIMD kernels + attention changes, or toolchain + single-GPU + dual-GPU + vision in one PR).
- **Oversized or bundled PRs will be closed without merge** with a request to split and resubmit cleanly.
- **No parallel research tracks or experimental variants in `main`.** Ship one clean, verified code path; keep experimental tracks (`track*`, benchmarks of alternative prototypes, etc.) in your own fork.
- **Reuse shared code — do not fork-copy directories.** Pull shared modules via `BASE` / `shared/` includes rather than duplicating entire `dense/` or driver trees.
- **Keep history linear on latest `main`.** Rebase onto current `origin/main` (no merge commits inside PR branches) and keep stacked PRs cleanly separated.
- **Zero regressions on untouched targets.** Hardware-specific additions (SM120, SM70, AMD, Windows/macOS scripts) must not break default builds or change untouched target binaries unintentionally.

## Project Ethos

Every component in this repository follows four core rules:

- **Zero runtime bloat:** Core binaries must ship with zero dynamic libraries (`readelf -d` reports no dynamic section), zero `libc`, zero `libcuda.so`, and zero `nvcc`/`ptxas`.
- **Core engines (`00-engine`, Phases `01–03`, `shared/`):** Pure x86-64 NASM + hand-assembled GPU SASS. No C, C++, Rust, or external runtime dependencies inside core inference binaries.
- **Kernel, hypervisor & bare-metal OS phases (`00-engine/baremetal`, `02`, `04–06`):** Minimal, auditable, bounded code with explicit trust boundaries (see [`SECURITY.md`](SECURITY.md)).
- **Hard verification:** Every math kernel, binary format change, GPU backend, and performance claim must be backed by reproducible parity and hardware/CI evidence.

## What Belongs Upstream (In Scope)

- **Bug fixes & safety:** Bounds checks, ABI/register/stack-alignment fixes, memory ordering fixes, parser hardening, and crash/leak fixes.
- **Pure x86-64 NASM & GPU SASS kernels/backends:** Focused, incremental additions (e.g., 1 PR for toolchain ISA support, 1 PR for single-GPU backend, 1 PR for multi-GPU, 1 PR per kernel optimization) preserving bit-exactness or documented tolerances.
- **Model format & hardware bring-up fixes:** Clean `.asmbin` / GGUF loader improvements, bare-metal UEFI/GSP/USB/NIC fixes, and verified parity checks.
- **CI, tooling & accurate docs:** Deterministic verification harnesses, static SASS/ELF checks, and strictly factual binary size / benchmark documentation.

## What Belongs in Your Own Fork / Repo (Out of Scope for `main`)

- **Rewrites in other languages or frameworks:** C++, Rust, Metal, CUDA, or WebGPU rewrites.
- **Heavy host-side wrappers:** External API proxies, agent framework glue, desktop GUIs, or package managers.
- **Unfocused mega-PRs or multi-track research dumps.**

## Pull Request Checklist

Before opening a PR, confirm all of the following:

1. **Single cohesive change:** One feature or fix per PR, linearly rebased on `main`.
2. **Zero new runtime dependencies** in core binaries.
3. **No copy-pasted directory trees or leftover debug/diagnostic overrides** (including temporary CI edits).
4. **Reproducible verification:** Include exact commands and observed outputs (parity checks, tests, and hardware details when claiming hardware results).

```bash
# 00-engine static ELF, SASS verification, and bare-metal host tests
make -C 00-engine verify-static verify-sass
python3 -B -m unittest discover -s 00-engine/tools/sass-toolchain
make -C 00-engine/baremetal build/test_tiny_c build/native_http_sec
python3 00-engine/baremetal/tests/test_tiny_c.py 00-engine/baremetal/build/test_tiny_c
python3 00-engine/baremetal/tests/test_http_security.py 00-engine/baremetal/build/native_http_sec

# Phases 1–3 build, ELF inspection, and assembly math kernel tests
make all && make check-all
python3 scripts/test_math.py build/test_math
```
