#!/usr/bin/env python3
"""Exercise the persistent Zero-App validator with a software-emulated guest."""

import argparse
import os
from pathlib import Path

from qemu_validator import QemuValidatorPool


def check(kernel):
    os.environ["ZERO_APP_QEMU_ACCEL"] = "tcg"
    source = (Path(__file__).resolve().parents[1] / "apps160/arkanoid.uasm").read_text()
    pool = QemuValidatorPool(kernel, n_workers=1, enable_qmp=True)
    try:
        items = [{"src": source, "n_frames": 60, "active_tape": "02" * 20 + "01" * 20 + "02" * 20}] * 2
        first, second = pool.evaluate_batch(items)
        assert first.status == second.status == "ok", (first, second)
        assert first.passed and second.passed, (first, second)
        assert first.frames == second.frames == 60, (first, second)
        assert first.hlast_idle == second.hlast_idle, (first, second)
        assert first.hlast_active == second.hlast_active, (first, second)
        assert first.hlast_idle != first.hlast_active, first
        print(f"PASS TCG: two Arkanoid evaluations, idle={first.hlast_idle}, active={first.hlast_active}")
    finally:
        pool.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", default="build/zero-app-os.elf")
    check(parser.parse_args().kernel)
