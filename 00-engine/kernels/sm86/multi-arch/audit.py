"""Audit the executable and every reachable scoreboard state in both SASS images."""
from collections import deque
from pathlib import Path
import re
import subprocess


def output(*argv):
    return subprocess.check_output(argv, text=True)


def control(raw, pc):
    hi = int.from_bytes(raw[pc+8:pc+16], "little")
    return ((hi >> 41) & 15, (hi >> 45) & 1, (hi >> 46) & 7, (hi >> 49) & 7, (hi >> 52) & 63)


def hazards(inst, raw, start, end):
    # May-analysis across direct branches and loop backedges. Each bit is an
    # outstanding XU producer on the corresponding scoreboard barrier.
    queue = deque([start])
    incoming = {start: 0}
    collisions = set()
    while queue:
        pc = queue.popleft()
        op = inst[pc]
        _, _, wr, _, wait = control(raw, pc)
        live = incoming[pc] & ~wait
        if wr < 6:
            bit = 1 << wr
            if live & bit:
                collisions.add((hex(pc), wr))
            if re.search(r"\b(?:F2I|I2FP?|F2FP?|MUFU)\.", op):
                live |= bit
        branch = re.search(r"\bBRA\s+(0x[\da-f]+)", op)
        successors = [int(branch[1], 16)] if branch else []
        if op.startswith("@") or (not branch and not op.startswith("EXIT")):
            successors.append(pc + 16)
        for nxt in successors:
            if start <= nxt < end and (nxt not in incoming or live & ~incoming[nxt]):
                incoming[nxt] = incoming.get(nxt, 0) | live
                queue.append(nxt)
    return sorted(collisions)



def verify_object(obj):
    names = output("nm", "-ng", "--defined-only", obj)
    starts = [int(addr, 16) for addr in re.findall(r"^([\da-f]+) R k_\w+$", names, re.M)]
    binary = obj.with_suffix(".sm86")
    subprocess.run(["objcopy", "-O", "binary", "-j", ".rodata", obj, binary], check=True)
    raw = binary.read_bytes()
    decoded = output("nvdisasm", "-b", "SM86", binary)
    inst = {int(addr, 16): op.strip() for addr, op in
            re.findall(r"/\*([0-9a-f]+)\*/\s*([^;\n]+);", decoded)}
    assert starts and starts[0] == 0 and set(inst) == set(range(0, len(raw), 16))
    illegal = [pc for pc in inst if control(raw, pc)[0] >= 12 and control(raw, pc)[1]]
    collisions = []
    for start, end in zip(starts, starts[1:] + [len(raw)]):
        collisions.extend(hazards(inst, raw, start, end))
    print(f"{obj}: {len(starts)} kernels, {len(inst)} slots, "
          f"{len(illegal)} illegal slots, {len(collisions)} XU barrier reuses")
    if illegal or collisions:
        raise ValueError((illegal, collisions))
    return raw


if __name__ == "__main__":
    binary = Path("build/multi-arch")
    sections = output("readelf", "-lW", binary)
    assert not re.search(r"^\s*INTERP\b", sections, re.M)
    assert re.search(r"^\s*GNU_STACK\s+.*?\sRW\s+", sections, re.M)
    assert "(NEEDED)" not in output("readelf", "-dW", binary)
    print(f"{binary}: {binary.stat().st_size} bytes, static ELF, GNU_STACK RW")
    dense, sparse = [verify_object(Path("build") / obj)
                     for obj in ("kernels_sm86.o", "kernels_moe.o")]
    assert (dense + sparse) in binary.read_bytes(), "linked SASS differs from the audited image"
