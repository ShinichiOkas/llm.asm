"""audit_sass.py --sm120 decoder, late-read and guard-distance checks on hand-written SASS lines."""
import audit_sass
from audit_sass import check_late_reads, check_scoreboards, decode, parse_disassembly, successors

NONE = 7


def stream(*lines):
    """lines: (text, write barrier, read barrier, wait mask[, stall]) in pc order."""
    instructions, raw = {}, bytearray()
    for pc, (text, write, read, wait, *stall) in enumerate(lines):
        instructions[pc * 16] = text
        high = write << 46 | read << 49 | wait << 52 | (stall[0] if stall else 0) << 41
        raw += bytes(8) + high.to_bytes(8, "little")
    return instructions, bytes(raw)


def guards(*lines):
    """lines: (text, stall). Returns {(writer pc, predicate, guarded pc): (cycles, path)}."""
    instructions, raw = stream(*((text, NONE, NONE, 0, stall) for text, stall in lines))
    return audit_sass.guard_distances(instructions, raw, 0, len(raw))


def late_reads(*lines):
    instructions, raw = stream(*lines)
    return check_late_reads(instructions, raw, 0, len(raw))


def rejects(text, fragment):
    try:
        decode(text)
    except ValueError as error:
        assert fragment in str(error), (text, str(error))
        return
    raise AssertionError(f"accepted {text!r}")


def test_atomg_predicate_destination():
    op, dests, sources, written = decode("@P0 ATOMG.E.INC.STRONG.GPU PT, R85, desc[UR4][R76.64], R84")
    assert (op, dests, sources, written) == ("ATOMG.E.INC.STRONG.GPU", [85], [76, 77, 84], set())
    assert decode("ATOMG.E.ADD.64.STRONG.GPU P1, R4, [R2.64+0x10], R6")[1:] == ([4, 5], [2, 3, 6, 7], {"P1"})
    assert decode("ATOMG.E.CAS.STRONG.GPU PT, R8, [R2.64], R4, R5")[1:3] == ([8], [2, 3, 4, 5])
    assert decode("ATOMS.ADD R3, [R2+0x40], R4")[1:3] == ([3], [2, 4])
    assert decode("REDG.E.ADD.F32.FTZ.RN.STRONG.GPU desc[UR4][R2.64], R5")[1:3] == ([], [2, 3, 5])
    assert decode("SHFL.IDX PT, R86, R85, RZ, 0x1f")[1:3] == ([86], [85])
    assert decode("LOP3.LUT P0, R5, R2, 0x1, RZ, 0xc0, !PT")[1:4] == ([5], [2], {"P0"})
    assert decode("LOP3.LUT P1, RZ, R2, 0x1, RZ, 0xc0, !PT")[1:4] == ([], [2], {"P1"})
    assert decode("ISETP.GE.U32.AND P0, P1, R2, 0x3, PT")[1:4] == ([], [2], {"P0", "P1"})


def test_atomg_operands_are_late_reads():
    # The atomic's address and data stay pending until its write barrier (sb0).
    atomg = ("ATOMG.E.INC.STRONG.GPU PT, R85, desc[UR4][R76.64], R84", 0, NONE, 0)
    hazard = late_reads(atomg, ("MOV R84, RZ", NONE, NONE, 0), ("EXIT", NONE, NONE, 0))
    assert hazard == [(0x0, 0x10, 84)], hazard
    assert late_reads(atomg, ("MOV R84, RZ", NONE, NONE, 1), ("EXIT", NONE, NONE, 0)) == []
    # The destination is a write: overwriting a register a pending STG still reads.
    store = ("STG.E desc[UR4][R2.64], R85", NONE, 1, 0)
    hazard = late_reads(store, atomg, ("EXIT", NONE, NONE, 0))
    assert hazard == [(0x0, 0x10, 85)], hazard
    assert late_reads(store, (atomg[0], 0, NONE, 2), ("EXIT", NONE, NONE, 0)) == []


def test_same_pc_loop_carried_reuse():
    # 0x10 reads R4 as its address and writes R4 when it returns; the back edge
    # brings the previous iteration's pending read of R4 back to the same pc.
    loop = (("MOV R4, RZ", NONE, NONE, 0),
            ("LDS R4, [R4]", 0, NONE, 0),
            ("@P0 BRA 0x10", NONE, NONE, 0),
            ("EXIT", NONE, NONE, 0))
    assert late_reads(*loop) == [(0x10, 0x10, 4)], late_reads(*loop)
    waited = list(loop)
    waited[1] = ("LDS R4, [R4]", 0, NONE, 1)
    assert late_reads(*waited) == []
    # A same-pc pair that only exists on the first pass is not loop-carried.
    straight = (("LDS R4, [R4]", 0, NONE, 0), ("EXIT", NONE, NONE, 0))
    assert late_reads(*straight) == []


def test_unrecognised_syntax_fails():
    rejects("MOV R1, {R2}", "unrecognised operand '{R2}'")
    rejects("FOO.BAR R1, R2", "FOO.BAR: unsupported opcode")
    rejects("LDG.E R2, desc[UR4][R4.64*2]", "unrecognised operand")
    rejects("IADD3 R2, R3, %r4, RZ", "unrecognised operand '%r4'")
    rejects("FMUL P0, R2, R3", "unrecognised leading predicate operand 'P0'")
    rejects("LDGSTS.E [R2], desc[UR4][R4.64]", "unsupported opcode")
    rejects("ATOMG.E.ADD.STRONG.GPU PT, UR4, [R2.64], R5", "unrecognised destination 'UR4'")
    rejects("BRA `(.L_x_1)", "unrecognised operand")
    rejects("BRX R2 -0x10", "unsupported opcode")
    rejects("RET.REL.NODEC R20 0x0", "unsupported opcode")
    # Uniform registers are not tracked, so nothing may write one.
    rejects("R2UR UR4, R2", "unsupported opcode")
    rejects("LDCU.64 UR4, c[0x0][0x358]", "unsupported opcode")
    instructions, raw = stream(("MOV R1, RZ", NONE, NONE, 0), ("IADD3 R2, R3, %r4, RZ", NONE, NONE, 0),
                               ("EXIT", NONE, NONE, 0))
    try:
        check_late_reads(instructions, raw, 0, len(raw))
    except ValueError as error:
        assert str(error).startswith("0x10: IADD3 R2, R3, %r4, RZ: IADD3: unrecognised operand"), error
    else:
        raise AssertionError("check_late_reads accepted %r4")


def test_known_syntax_passes():
    for text in ("LDC R1, c[0x0][0x37c]", "S2R R11, SR_TID.X", "LDC.64 R2, c[0x0][0x388]",
                 "IMAD.WIDE.U32 R4, R11.reuse, 0x4, R4",
                 "LDG.E.128.CONSTANT R8, desc[UR4][R2.64+0x100]", "STS.128 [R3+UR5+0x40], R8",
                 "HFMA2.MMA R2, -RZ, RZ, 0, 0", "FFMA R2, |R3|, -0.5, R4", "FMUL R2, R3, 1.4426950216293334961",
                 "FSEL R2, R3, +INF, !P0", "FMNMX R2, R3, -QNAN, PT", "MUFU.EX2 R2, R3",
                 "F2FP.F16.F32.PACK_AB R2, R3, R2", "HMMA.16816.F32 R4, R8, R12, R4",
                 "LDSM.16.M88.4 R8, [R2+0x200]", "BAR.SYNC.DEFER_BLOCKING 0x0", "DEPBAR.LE SB0, 0x0",
                 "BSSY B0, 0x120", "BSYNC B0", "WARPSYNC 0xffffffff", "@!P1 BRA 0x80", "NOP", "EXIT",
                 "CCTL.IVALL", "MEMBAR.ALL.GPU", "ERRBAR", "PLOP3.LUT P0, PT, PT, PT, PT, 0x80, 0x0",
                 "VOTE.ANY R2, PT, P0", "IADD3 R2, P0, PT, R3, R4, RZ", "CS2R R4, SRZ",
                 "P2R R2, PR, RZ, 0x7f", "FADD R2, R3, 1e-05", "IMAD.X R5, RZ, RZ, R7, P0"):
        decode(text)
    assert decode("IMAD.WIDE.U32 R4, R11.reuse, 0x4, R4")[1:3] == ([4, 5], [11, 4, 5])
    assert decode("STS.128 [R3+UR5+0x40], R8")[1:3] == ([], [3, 8, 9, 10, 11])


def test_global_addresses_and_wide_data_are_pairs():
    # .E is a 64-bit address: [R2] reads R2 and R3 (nvdisasm prints the 64-bit CAS this way).
    assert decode("ATOMG.E.CAS.64.STRONG.GPU PT, R4, [R2], R4, R6")[1:] == ([4, 5], [2, 3, 4, 5, 6, 7], set())
    assert decode("ATOMG.E.CAS.STRONG.GPU PT, R8, [R2], R4, R5")[1:3] == ([8], [2, 3, 4, 5])
    assert decode("ATOM.E.ADD.64.STRONG.GPU PT, R4, desc[UR4][R2.64], R6")[1:3] == ([4, 5], [2, 3, 6, 7])
    assert decode("ATOMG.E.EXCH.128.STRONG.GPU PT, R4, [R2.64], R8")[1:3] == ([4, 5, 6, 7], [2, 3, 8, 9, 10, 11])
    assert decode("REDG.E.ADD.F64.RN.STRONG.GPU [R2], R4")[1:3] == ([], [2, 3, 4, 5])
    assert decode("REDG.E.ADD.F32x2.RN [R6.64+URZ], R28")[1:3] == ([], [6, 7, 28, 29])
    assert decode("REDG.E.ADD.F32x4.RN [R6.U32+URZ], R28")[1:3] == ([], [6, 28, 29, 30, 31])
    assert decode("REDG.E.ADD.F16x2.RN.STRONG.GPU desc[UR4][R2.64], R5")[1:3] == ([], [2, 3, 5])
    assert decode("LD.E.64 R12, desc[URZ][R14.64]")[1:3] == ([12, 13], [14, 15])
    assert decode("ST.E.64 desc[URZ][R6.64], R28")[1:3] == ([], [6, 7, 28, 29])
    assert decode("LDG.E.64 R4, [R2]")[1:3] == ([4, 5], [2, 3])
    assert decode("LDG.E.128 R16, [R14.64+URZ]")[1:3] == ([16, 17, 18, 19], [14, 15])
    assert decode("LDG.E R4, [R6.U32+UR4]")[1:3] == ([4], [6])
    assert decode("LDG.E.128 P6, R16, desc[URZ][R14.64], P5")[1:] == ([16, 17, 18, 19], [14, 15], {"P6"})
    assert decode("STG.E.64 [R2+0x8], R4")[1:3] == ([], [2, 3, 4, 5])
    assert decode("STG.E.128 desc[UR4][R2.64], R8")[1:3] == ([], [2, 3, 8, 9, 10, 11])
    # Shared and constant addresses are 32-bit.
    assert decode("LDS.64 R4, [R2]")[1:3] == ([4, 5], [2])
    assert decode("ATOMS.CAS.64 R2, [R3], R4, R6")[1:3] == ([2, 3], [3, 4, 5, 6, 7])
    assert decode("LDC.64 R2, c[0x0][R5+0x10]")[1:3] == ([2, 3], [5])
    # CS2R writes a pair unless .32.
    assert decode("CS2R R4, SRZ")[1] == [4, 5]
    assert decode("CS2R.32 R4, SR_CLOCKLO")[1] == [4]
    rejects("LDG.128 R16, [R14.U32+URZ]", "without .E")
    rejects("ATOMG.E.CAS.STRONG.GPU PT, R8, [R2.64], R4", "expected an address and 2 data operands")
    rejects("ATOMG.E.ADD.STRONG.GPU PT, R4, [R2.64], R5, R6", "expected an address and 1 data operands")
    rejects("STG.E [R2.64]", "expected an address and 1 data operands")
    rejects("LDG.E R4, [R2.64], R5", "expected an address and 0 data operands")
    rejects("LDS.U8 R4, [R2.X16+URZ]", "unrecognised operand")
    rejects("MOV.64 R2, R4", "unsupported width modifier")
    rejects("FADD.F32x2 R2, R4, R6", "unsupported width modifier")
    rejects("ATOMG.CAS.64.STRONG.GPU PT, R4, [R2], R4, R6", "without .E")
    rejects("ISETP.GE.U64.AND P0, PT, R2, R4, PT", "unsupported width modifier")
    rejects("IMNMX.U64 PT, PT, R2, R2, R4, !PT, !PT", "unsupported opcode")


def test_wide_operand_upper_halves_are_late_reads():
    cas = ("ATOMG.E.CAS.64.STRONG.GPU PT, R4, [R2], R4, R6", 0, NONE, 0)
    for reg in (3, 7):
        hazard = late_reads(cas, (f"MOV R{reg}, RZ", NONE, NONE, 0), ("EXIT", NONE, NONE, 0))
        assert hazard == [(0x0, 0x10, reg)], hazard
        assert late_reads(cas, (f"MOV R{reg}, RZ", NONE, NONE, 1), ("EXIT", NONE, NONE, 0)) == []
    store = ("STG.E.64 [R2], R4", NONE, 0, 0)
    assert late_reads(store, ("MOV R5, RZ", NONE, NONE, 0), ("EXIT", NONE, NONE, 0)) == [(0x0, 0x10, 5)]


def test_predicates_written_after_the_destination():
    assert decode("IADD3 R5, P0, PT, R6, R7, RZ")[1:] == ([5], [6, 7], {"P0"})
    assert decode("IADD3 R5, P0, P1, R6, R7, RZ")[3] == {"P0", "P1"}
    assert decode("IADD3.X R5, PT, PT, R6, R7, RZ, P0, !PT")[3] == set()
    assert decode("IMAD.WIDE.U32 R4, P0, R2, R3, R4")[1:] == ([4, 5], [2, 3, 4, 5], {"P0"})
    assert decode("IMAD.X R5, RZ, RZ, R7, P0")[3] == set()
    assert decode("LEA.HI R3, P6, R3, R4, RZ, 0x1c")[3] == {"P6"}
    assert decode("LEA.HI.X R3, R3, R4, RZ, 0x1c, !P6")[3] == set()
    assert decode("VOTE.ANY R3, P0, P1")[3] == {"P0"}
    assert decode("VOTE.ANY R18, PT, P1")[3] == set()
    assert decode("FMNMX.NAN.XORSIGN.IS_A R3, P2, R3, R4, !PT")[1:] == ([3], [3, 4], {"P2"})
    assert decode("ISETP.GE.U32.AND P1, P0, R2, R3, PT")[3] == {"P0", "P1"}
    assert decode("PLOP3.LUT P0, P1, P2, PT, PT, 0x80, 0x0")[3] == {"P0", "P1"}
    rejects("FADD R2, P0, R3, R4", "unrecognised predicate 'P0' after the destination")
    rejects("IADD3 R5, !P0, PT, R6, R7, RZ", "negated predicate destination")
    rejects("ISETP.GE.AND P0, R2, R3, PT", "expected two predicate destinations")


def test_carry_out_ends_guard_exclusivity():
    # @P0 STS reads R9 late; IADD3 rewrites P0, so @!P0 no longer excludes it.
    reader = ("@P0 STS [R2], R9", NONE, 0, 0)
    write = ("@!P0 MOV R9, RZ", NONE, NONE, 0)
    end = ("EXIT", NONE, NONE, 0)
    for flip in ("IADD3 R5, P0, PT, R6, R7, RZ", "IADD3 R5, PT, P0, R6, R7, RZ",
                 "IMAD.WIDE.U32 R4, P0, R6, R7, R4", "LEA.HI R3, P0, R3, R4, RZ, 0x1c",
                 "VOTE.ANY R3, P0, P1", "ISETP.GE.U32.AND P1, P0, R2, R3, PT",
                 "LOP3.LUT P0, R5, R2, 0x1, RZ, 0xc0, !PT"):
        hazard = late_reads(reader, (flip, NONE, NONE, 0), write, end)
        assert hazard == [(0x0, 0x20, 9)], (flip, hazard)
    for keep in ("IADD3 R5, PT, PT, R6, R7, RZ", "IADD3.X R5, PT, PT, R6, R7, RZ, P0, !PT",
                 "VOTE.ANY R3, PT, P0", "ISETP.GE.U32.AND P1, PT, R2, R3, P0"):
        assert late_reads(reader, (keep, NONE, NONE, 0), write, end) == [], keep
    # An instruction's own guard is read at issue, before it writes that predicate.
    assert late_reads(reader, ("@!P0 IADD3 R9, P0, PT, R6, R7, RZ", NONE, NONE, 0), end) == []
    assert late_reads(reader, ("@!P0 IADD3 R9, P0, PT, R6, R7, RZ", NONE, NONE, 0), write, end) \
        == [(0x0, 0x20, 9)]


def test_strict_operand_grammar():
    for text, fragment in (
            ("MOV R2, R3.unknown", "unrecognised operand 'R3.unknown'"),
            ("MOV R2, R3.64", "unrecognised operand 'R3.64'"),
            ("MOV R2, R3.reuse.reuse", "unrecognised operand"),
            ("MOV R2, R3.H0_H0.reuse", "unrecognised operand"),
            ("FADD R2, |R3, R4", "unrecognised operand '|R3'"),
            ("FADD R2, R3|, R4", "unrecognised operand 'R3|'"),
            ("FADD R2, ||R3||, R4", "unrecognised operand"),
            ("MOV R2, !R3", "unrecognised operand '!R3'"),
            ("SEL R2, R3, R4, -P0", "unrecognised operand '-P0'"),
            ("SEL R2, R3, R4, P7", "unrecognised operand 'P7'"),
            ("MOV R2, R3,", "unrecognised operand ''"),
            ("MOV R2, , R3", "unrecognised operand ''"),
            ("MOV R2, R3 R4", "unrecognised operand 'R3 R4'"),
            ("LDG.E R2, desc[UR4][R4.64", "unclosed '['"),
            ("LDG.E R2, desc[UR4]R4.64]", "unbalanced ']'"),
            ("LDG.E R2, desc[R4][R6.64]", "unrecognised operand"),
            ("LDG.E R2, [R4.64+R6.64+]", "unrecognised operand"),
            ("LDC R2, c[0x0]", "unrecognised operand"),
            ("LDC R2, c[R1][0x10]", "unrecognised operand"),
            ("LDG.E.INVALID7 R2, [R4.64]", "unsupported opcode"),
            ("FMUL..FTZ R2, R3, R4", "unsupported opcode"),
            ("@!P7 MOV R2, R3", "unrecognised instruction"),
            ("@UP0 MOV R2, R3", "unrecognised instruction"),
            ("BRA 0x10, 0x20", "unrecognised branch target"),
            ("HMMA.1684.F32 R4, R8, R12, R4", "unsupported shape")):
        rejects(text, fragment)
    for text in ("HADD2.F32 R1, -RZ, R1.reuse.H0_H0", "IMMA.16832.S8.S8 R20, R0.ROW, R8.reuse.COL, RZ",
                 "FMNMX R50, RZ, |R24|.reuse, !PT", "FFMA R2, -|R3|, R4, -R5", "LOP3.LUT R2, R3, ~R4, RZ, 0xc0, !PT",
                 "LDG.E R2, desc[URZ][R76.64+-0x400000]", "IADD3 R3, PT, PT, R3, 0x400, RZ.reuse",
                 "S2R R0, SR_CTAID.Y", "@PT MOV R2, R3", "ERRBAR"):
        decode(text)


def test_modified_branches_have_targets():
    # A pending STS read of R9, a branch over EXIT, an unwaited MOV R9 at the
    # target: every BRA form reaches the MOV, not only the bare one.
    for branch in ("BRA", "BRA.INC", "BRA.DEC"):
        hazard = late_reads(("STS [R2], R9", NONE, 1, 0), (f"{branch} 0x30", NONE, NONE, 0),
                            ("EXIT", NONE, NONE, 0), ("MOV R9, RZ", NONE, NONE, 0),
                            ("EXIT", NONE, NONE, 0))
        assert hazard == [(0x0, 0x30, 9)], (branch, hazard)
        # The XU write-barrier check follows the same edges.
        instructions, raw = stream(("MUFU.RCP R3, R2", 0, NONE, 0), (f"{branch} 0x30", NONE, NONE, 0),
                                   ("EXIT", NONE, NONE, 0), ("MUFU.RCP R4, R2", 0, NONE, 0),
                                   ("EXIT", NONE, NONE, 0))
        assert check_scoreboards(instructions, raw, 0, len(raw)) == [(0x30, 0)], branch
    # Constant guards: @PT always branches, @!PT never does, @P0 may do either.
    assert successors(0x10, "@PT BRA.INC 0x40") == [0x40]
    assert successors(0x10, "@!PT BRA 0x40") == [0x20]
    assert successors(0x10, "@!P0 BRA.DEC 0x40") == [0x40, 0x20]
    assert successors(0x10, "@PT EXIT") == [] and successors(0x10, "@!PT EXIT") == [0x20]
    assert successors(0x10, "@P0 EXIT") == [0x20] and successors(0x10, "EXIT") == []


def test_pre_12_9_annotations_are_dropped():
    # nvdisasm 12.8 appends control-bit annotations; 12.9 and later do not.
    old = ("        /*0000*/                   S2R R0, SR_TID.X                     &wr=0x0                ?trans4;\n"
           "        /*0010*/                   @!P0 BRA.INC 0x30         &req={0,1}     ?WAIT13_END_GROUP;\n"
           "        /*0020*/                   LDS R4, [R4]                &rd=0x1      ?trans1;\n")
    new = ("        /*0000*/                   S2R R0, SR_TID.X ;\n"
           "        /*0010*/                   @!P0 BRA.INC 0x30 ;\n"
           "        /*0020*/                   LDS R4, [R4] ;\n")
    assert parse_disassembly(old) == parse_disassembly(new) == {
        0x0: "S2R R0, SR_TID.X", 0x10: "@!P0 BRA.INC 0x30", 0x20: "LDS R4, [R4]"}


def test_guard_at_12_cycles_is_short_and_13_is_not():
    for gap, cycles, short in ((6, 12, True), (7, 13, False)):
        sites = guards(("ISETP.GE.AND P0, PT, R2, R3, PT", 6), ("IADD3 R4, R4, 0x1, RZ", gap),
                       ("@P0 MOV R5, RZ", 1), ("EXIT", 1))
        assert sites == {(0x0, "P0", 0x20): (cycles, [0x0, 0x10, 0x20])}, sites
        assert audit_sass.short_guards(sites) == (sorted(sites.items()) if short else []), sites


def test_writer_own_stall_counts():
    # ptxas's own pattern: ISETP with stall 13, guard in the next slot.
    for stall in (13, 12):
        sites = guards(("ISETP.GE.AND P0, PT, R2, R3, PT", stall), ("@P0 BRA 0x0", 1), ("EXIT", 1))
        assert sites == {(0x0, "P0", 0x10): (stall, [0x0, 0x10])}, sites
        assert len(audit_sass.short_guards(sites)) == (stall < 13), sites
    assert guards(("ISETP.GE.AND P0, PT, R2, R3, PT", 14), ("@P0 BRA 0x0", 1), ("EXIT", 1)) == {}


def test_negated_guard():
    sites = guards(("FSETP.GT.AND P2, PT, R2, R3, PT", 5), ("@!P2 EXIT", 1), ("EXIT", 1))
    assert sites == {(0x0, "P2", 0x10): (5, [0x0, 0x10])}, sites


def test_distance_across_a_taken_branch():
    # 0x20 sits after an unconditional branch: no path reaches it. The guarded
    # branch at 0x50 reaches 0x70 both ways; the taken side is shorter.
    sites = guards(("ISETP.GE.AND P1, PT, R2, R3, PT", 4),   # 0x00
                   ("BRA 0x40", 5),                          # 0x10
                   ("@P1 MOV R5, RZ", 1),                    # 0x20
                   ("EXIT", 1),                              # 0x30
                   ("IADD3 R4, R4, 0x1, RZ", 1),             # 0x40
                   ("@P3 BRA 0x70", 1),                      # 0x50
                   ("IADD3 R4, R4, 0x1, RZ", 4),             # 0x60
                   ("@!P1 MOV R5, RZ", 1),                   # 0x70
                   ("EXIT", 1))
    assert sites == {(0x0, "P1", 0x70): (11, [0x0, 0x10, 0x40, 0x50, 0x70])}, sites


def test_distance_across_a_loop_back_edge():
    # The loop head reads P0 that the tail of the previous iteration wrote.
    for gap, cycles in ((3, 8), (8, 13)):
        sites = guards(("MOV R2, RZ", 1),                          # 0x00
                       ("@P0 IADD3 R2, R2, 0x1, RZ", 4),           # 0x10
                       ("ISETP.LT.AND P0, PT, R2, R3, PT", 5),     # 0x20
                       ("@P1 BRA 0x10", gap),                      # 0x30
                       ("EXIT", 1))
        assert sites == {(0x20, "P0", 0x10): (cycles, [0x20, 0x30, 0x10])}, sites


def test_rewritten_predicate_ends_the_walk():
    # The second ISETP owns the guard; the first is not reported through it.
    sites = guards(("ISETP.GE.AND P0, PT, R2, R3, PT", 1), ("ISETP.LT.AND P0, PT, R2, R4, PT", 4),
                   ("@P0 MOV R5, RZ", 1), ("EXIT", 1))
    assert sites == {(0x10, "P0", 0x20): (4, [0x10, 0x20])}, sites
    # A load that writes P0 rewrites it too (its guard waits on its scoreboard, not checked here).
    sites = guards(("ISETP.GE.AND P0, PT, R2, R3, PT", 2), ("LDG.E.64 P0, R4, desc[UR4][R6.64]", 2),
                   ("@P0 MOV R5, RZ", 1), ("EXIT", 1))
    assert sites == {}, sites
    # A guarded rewrite may not happen, so the first write still reaches the guard.
    sites = guards(("ISETP.GE.AND P0, PT, R2, R3, PT", 1), ("@P3 ISETP.LT.AND P0, PT, R2, R4, PT", 4),
                   ("@P0 MOV R5, RZ", 1), ("EXIT", 1))
    assert sites == {(0x0, "P0", 0x20): (5, [0x0, 0x10, 0x20]),
                     (0x10, "P0", 0x20): (4, [0x10, 0x20])}, sites


def test_guard_walk_fails_closed():
    for lines, fragment in (
            ((("ISETP.GE.AND P0, PT, R2, R3, PT", 1), ("BRA 0x400", 1), ("EXIT", 1)),
             "0x10: BRA 0x400: control leaves the kernel at 0x400"),
            ((("ISETP.GE.AND P0, PT, R2, R3, PT", 1), ("@P0 BRA 0x0", 1)),
             "0x10: @P0 BRA 0x0: control leaves the kernel at 0x20"),
            ((("ISETP.GE.AND P0, PT, R2, R3, PT", 1), ("BRA 0x8", 1), ("EXIT", 1)),
             "control leaves the kernel at 0x8"),
            ((("ISETP.GE.AND P0, PT, R2, R3, PT", 1), ("BRX R2 -0x10", 1), ("EXIT", 1)),
             "unsupported opcode")):
        try:
            guards(*lines)
        except ValueError as error:
            assert fragment in str(error), (lines, str(error))
        else:
            raise AssertionError(f"accepted {lines}")


def test_guard_walk_follows_every_branch_form():
    # ISETP -> BRA.INC/BRA.DEC over EXIT -> @P0 MOV: 5 cycles on every BRA form.
    for branch in ("BRA", "BRA.INC", "BRA.DEC"):
        sites = guards(("ISETP.GE.AND P0, PT, R2, R3, PT", 1), (f"{branch} 0x30", 4),
                       ("EXIT", 1), ("@P0 MOV R5, RZ", 1), ("EXIT", 1))
        assert sites == {(0x0, "P0", 0x30): (5, [0x0, 0x10, 0x30])}, (branch, sites)
        assert len(audit_sass.short_guards(sites)) == 1, branch


def test_constant_guards():
    # An ISETP under @!PT never writes P0; one under @PT always does.
    lines = [("@!PT ISETP.GE.AND P0, PT, R2, R3, PT", 1), ("@P0 MOV R5, RZ", 1), ("EXIT", 1)]
    assert guards(*lines) == {}, guards(*lines)
    lines[0] = ("@PT ISETP.GE.AND P0, PT, R2, R3, PT", 1)
    assert guards(*lines) == {(0x0, "P0", 0x10): (1, [0x0, 0x10])}, guards(*lines)
    # An @!PT branch is never taken and an @PT one always is.
    sites = guards(("ISETP.GE.AND P0, PT, R2, R3, PT", 1), ("@!PT BRA 0x30", 4), ("EXIT", 1),
                   ("@P0 MOV R5, RZ", 1), ("EXIT", 1))
    assert sites == {}, sites
    sites = guards(("ISETP.GE.AND P0, PT, R2, R3, PT", 1), ("@PT BRA 0x30", 4), ("@P0 MOV R5, RZ", 1),
                   ("@P0 MOV R6, RZ", 1), ("EXIT", 1))
    assert sites == {(0x0, "P0", 0x30): (5, [0x0, 0x10, 0x30])}, sites



def test_ldg_256_two_quad_destinations():
    """SM120 LDG.E...256 writes two 4-register groups and reads only the 64-bit address pair."""
    op, dests, sources, written = decode("LDG.E.EF.EFL2.LTC256B.256 R8, R4, desc[UR8][R2.64]")
    assert op == "LDG.E.EF.EFL2.LTC256B.256"
    assert dests == [8, 9, 10, 11, 4, 5, 6, 7], dests
    assert sources == [2, 3], sources
    assert written == set(), written
    _, dests2, sources2, _ = decode("LDG.E.256 R12, R16, desc[UR4][R6.64]")
    assert dests2 == [12, 13, 14, 15, 16, 17, 18, 19], dests2
    assert sources2 == [6, 7], sources2
    try:
        decode("LDG.E.256 R8, desc[UR4][R2.64]")
        raise AssertionError("missing second destination must raise ValueError")
    except ValueError:
        pass




def test_sm120_pdl_and_umov_decode():
    """SM120 PREEXIT, ACQBULK, and UMOV decode cleanly with zero R* register operands."""
    for text in ("PREEXIT", "ACQBULK", "UMOV UR8, 0x12f00000"):
        op, dests, sources, written = decode(text)
        assert op in ("PREEXIT", "ACQBULK", "UMOV"), op
        assert dests == [] and sources == [] and written == set()


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok {name}")
    print(f"{len(tests)} tests passed")
