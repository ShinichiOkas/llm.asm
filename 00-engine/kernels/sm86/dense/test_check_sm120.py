"""check_sm120.py latency checks on hand-written SASS lines."""
from check_sm120 import Pack, check_latency

NONE = 7


def pack(name, *lines):
    """lines: (text, stall) in pc order, one kernel."""
    p = object.__new__(Pack)
    p.ins, raw = {}, bytearray()
    for pc, (text, stall) in enumerate(lines):
        p.ins[pc * 16] = text
        high = NONE << 46 | NONE << 49 | stall << 41
        raw += bytes(8) + high.to_bytes(8, "little")
    p.raw, p.kernels = bytes(raw), {name: (0, len(raw))}
    return p


def flags(*lines, name="k"):
    return check_latency(pack(name, *lines))


# SM120 ALU -> ALU needs 5 cycles (PORTING_SM120 3.2): the PLE clamp bug was this at 4.
alu = ("IMAD.MOV.U32 R28, RZ, RZ, 0x358637bd", "FMNMX R28, R27, R28, !PT", "EXIT")
assert len(flags((alu[0], 4), (alu[1], 1), (alu[2], 1))) == 1
assert flags((alu[0], 5), (alu[1], 1), (alu[2], 1)) == []
# FMA -> FMA needs 4.
assert flags(("FMUL R2, R3, R4", 4), ("FFMA R5, R2, R6, R7", 1), ("EXIT", 1)) == []
assert len(flags(("FMUL R2, R3, R4", 3), ("FFMA R5, R2, R6, R7", 1), ("EXIT", 1))) == 1
# UMOV writes only a uniform register: no register to track, and no stop.
assert flags(("UMOV UR4, 0x0", 1), ("IADD3 R1, PT, PT, R2, 0x1, RZ", 1), ("EXIT", 1)) == []
# Any other opcode the audit_sass decoder does not know stops the check with its pc.
try:
    flags(("FOO R1, R2", 1), ("EXIT", 1))
    raise AssertionError("unknown opcode accepted")
except ValueError as error:
    assert "k 0x0" in str(error), error
# P2 and P3 are exclusive in the IMMA tiles, so the pair under them is not a read.
wide = (("@P2 IMAD.WIDE.U32 R102, R115, 0x4, R102", 1),
        ("@P3 IMAD.WIDE.U32 R102, R115, 0x8, R102", 1), ("EXIT", 1))
assert len(flags(*wide)) == 1
assert flags(*wide, name="k_gemm_imma_64x128_sk_q8_0") == []
# A guard reads its predicate 13 cycles after the ISETP (3.9).
guard = ("ISETP.GE.U32.AND P0, PT, R0, 0x80, PT", "@P0 IADD3 R1, PT, PT, R2, 0x1, RZ", "EXIT")
assert any("guard P0" in f for f in flags((guard[0], 12), (guard[1], 1), (guard[2], 1)))
assert flags((guard[0], 13), (guard[1], 1), (guard[2], 1)) == []
print("check_sm120 latency tests passed")
