"""Check scheduler control words on every SM86 slot and direct control-flow edge."""
import argparse
import collections
from pathlib import Path
import re
import struct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("disassembly", type=Path)
    args = parser.parse_args()
    words = list(struct.iter_unpack("<QQ", args.image.read_bytes()))
    insns = re.findall(r"/\*([a-fA-F0-9]+)\*/\s+(@!?P\w+\s+)?([.\w]+)\s*([^;]*);",
                       args.disassembly.read_text())
    if [int(pc, 16) for pc, *_ in insns] != list(range(0, len(words)*16, 16)):
        raise ValueError("disassembly does not cover every instruction slot")
    incoming = [0] * len(words)
    todo = collections.deque(range(len(words)))
    faults = set()
    while todo:
        idx = todo.popleft()
        pc, guard, opcode, operands = insns[idx]
        ctrl = words[idx][1]
        live = incoming[idx] & ~((ctrl >> 52) & 63)
        if (ctrl >> 41) & 15 >= 12 and (ctrl >> 45) & 1:
            faults.add((pc, "illegal stall and yield combination"))
        wr = (ctrl >> 46) & 7
        if wr < 6 and guard.strip() != "@!PT":
            if live & (1 << wr):
                faults.add((pc, f"unwaited XU/SFU barrier {wr}"))
            if opcode.split(".")[0] in {"F2I", "I2FP", "I2IP", "F2FP", "MUFU", "POPC"}:
                live |= 1 << wr
        dest = []
        if opcode == "BRA" and guard.strip() != "@!PT":
            dest.append(int(operands.strip(), 16) // 16)
        if guard or opcode not in {"BRA", "EXIT"}:
            if idx + 1 < len(words):
                dest.append(idx + 1)
        for target in dest:
            if incoming[target] | live != incoming[target]:
                incoming[target] |= live
                todo.append(target)
    for pc, reason in sorted(faults):
        print(f"{pc} {reason}")
    print(f"{len(words)} instruction slots, {len(faults)} scheduler violations")
    return bool(faults)


if __name__ == "__main__":
    raise SystemExit(main())
