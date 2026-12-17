"""QEMU proofs for BM-B without a GPU. Run from 00-engine/baremetal.

usage: bmb_sim_suite.py [--fw 610] [--only NAME ...]

Builds each case with make (test seams via BMB_DEFS, separate BMB_TAG
directories), boots it with tests/bmb_qemu.py and checks the exit kind and
one transcript line per case. Transcripts: build/qemu/<case>.log.
  nogpu-iso, nogpu-img  hardware S2 image, no NVIDIA device: X0
  s2 ... s7             SIM images (edu device), each step's normal end
  iommu-s3              SIM S3 behind intel-iommu (VT-d)
  fault-N               SIM S7 with BMB_FAULT=N: the matching exit path
  s7, fault-8..11/16-18 SIM plain S7 = RAM log (BMB_LOG, BMB_LOG_BASE_S=0, so
                        the codes are the probe7 ones): no console output from
                        the B8 LOG marker to the replay; every way out of B8
                        unloads (B10) and turns bus master off (B12); the
                        replay shows every page of the buffer, then the final
                        screen holds B10 on (unload reply, MAILBOX0, CPUCTL,
                        WPR2, FSP scratch, queues, PCI command) and the buffer
                        summary; the guest resets at the outcome's time.
  log-overflow          fault 17 with an 8 KiB buffer (4 KiB kept for B10 on):
                        the head is kept, the drop is counted, B10-B12 survive,
                        and kept + dropped bytes equal the fault-17 run's
  log-stuck-*           watchdog codes: stuck in the replay (pass 100 + 160),
                        stuck in B8 or in B10 (180)
  s8, s8-fault-24/25    SIM plain S8 (M1, RAM log): RM objects over GSP RPC after
                        INIT_DONE (static info, client, device, subdevice, name and
                        arch readback, device info runlists, external VAS, free),
                        then the S7 unload; a failed alloc (24) or a missing
                        control reply (25) still frees the client and unloads,
                        and resets at the M1-failed code (180 with base 0)
  s9, s9-fault-26..36  SIM plain S9 (M2 inside M1): arena + MMU v3 tables, golden
                        and user GR channels, objects, promotes, TSG schedule,
                        tokens; the sim runs each W12 doorbell's GPFIFO through
                        those tables, host semaphores, the QMD v05 launch (read at
                        clcec0qmd.h positions) and the copy; hello 256/256 and
                        copy 256/256. GRCTX refused (26), doorbell ignored (27,
                        semaphore timeout) and a wrong thread result (28) each
                        stop M2, free the client and the arena, unload, and reset
                        at the M1-or-M2-failed code (180). The default sim
                        refuses sysmem instance blocks (S9 HW RESULT), so the
                        golden and user channels land on their FB shape (2);
                        29 takes sysmem too (shape 1 throughout, PASS); 30
                        refuses golden shapes 4 and 3 (step 05, 0x1F).
                        S9c: W13 after B9 puts BAR1 back to physical, and the
                        console runs live from the BAR1 block line on (every
                        replay and final line shows live too); REPLAY START is
                        the last line before the first page; 31 ignores W13, so
                        nothing shows until REPLAY START (PASS).
                        S9d: GR ctx buffers on the FB slab (VID PTEs, physAttr
                        VIDMEM), page walk again after RESERVED_PDES and the
                        golden promote. S9e: the S9 client is internal
                        (C1E00004). 32: GSP takes the golden CEC0 alloc and
                        never answers again (S9c on HW): S9f read-only dumps at
                        3 s and at 10 s (MMU fault registers, logs), free and
                        unload time out (140). 33: VIDMEM
                        promote refused, RTV CB absent: promote again in
                        sysmem, PASS. S9l: page tables in the FB slab, written
                        through BAR1 (fb_page) and read back; the sim GPU walks
                        that FB copy. 31 (BAR1 never physical) now stops M2 at
                        step 02, as do 34 (WPR2 over the table window) and 35
                        (a BAR1 write lost: read-back differs)
                        S9m: 36 = S9l on HW: the golden CAB5 alloc draws
                        MMU_FAULT_QUEUED, OS_ERROR_LOG (FECS UCODE Fatal Error),
                        RECOVERY_ACTION, RC_TRIGGERED: M2 stops at step 08 with
                        the read-only event dump; the free decodes the payloads.
                        S9n: no golden CAB5 (CPU-RM's one GR object), so 36
                        fires at the copy channel's CAB5 and M2 stops at step 18
                        S9o: golden object 3D CE97 and CPU-RM's 3D promote set
                        (adds GFXP pool and control block)
                        S9p: the table check also runs after the golden object
                        S9q: a client shadow fault buffer is registered after
                        step 02 (a multi-slot control); 36 also writes one
                        fault packet, shown on event 1005; unregistered before
                        the client free
                        S9r: the shadow buffer takes the arena's last 2 MB
                        (arena 0x800000 -> 0xA00000 in the sim)
  probe-*               SIM S6 BMB_PROBE=1: no console output from the B8 marker
                        to the exit screen and after it, no BAR0 access while
                        silent, and the guest reset at the outcome's time after
                        the marker (pass 20, nonzero 40, timeout 60, error
                        event 80; watchdog 120 when stuck before the exit
                        screen, 240 when stuck in B8)
  probe7-*              SIM S7 BMB_PROBE=1: the same checks over B8 to X2, with
                        the S7 codes (init nonzero 40, timeout 60, error event
                        80, unload ok 100, unload reply nonzero 120, no unload
                        reply 140, not halted 160; watchdog 180 when stuck in B8
                        or in B10, 260 when stuck before the pass exit screen).
                        The BAR0 accesses from B8 on (count and hash) equal the
                        plain S7 run of the same fault, and are all made while
                        silent; init failures make none. --only adds the twins.
"""
import concurrent.futures
import os
import threading
import re
import shutil
import subprocess
import sys
from pathlib import Path

fw = sys.argv[sys.argv.index("--fw") + 1] if "--fw" in sys.argv else "610"
synth = "--synth" in sys.argv
jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 1
if "--only" in sys.argv:
    idx = sys.argv.index("--only") + 1
    only = [x for x in sys.argv[idx:] if not x.startswith("--")]
else:
    only = None
SIM = "-DBMB_SIM -DBMB_HOLD_S=2"
SIM7 = SIM + " -DBMB_LOG_BASE_S=0"     # plain S7 is the RAM log image; probe7 code times
cases = [
    ("nogpu-iso", 2, "", "", "bmb.iso", [], "X0", "No GB202"),
    ("nogpu-img", 2, "", "", "bmb.img", [], "X0", "No GB202"),
    ("s2", 2, "-sim", SIM, "bmb.iso", ["--edu"], "X0", "S2 dry run done"),
    ("s3", 3, "-sim", SIM, "bmb.iso", ["--edu"], "X0", "PCI command after restore 0003"),
    ("s4", 4, "-sim", SIM, "bmb.iso", ["--edu"], "X1", "S4 done"),
    ("s6", 6, "-sim", SIM, "bmb.iso", ["--edu"], "X1", "S6 done"),
    ("iommu-s3", 3, "-sim", SIM, "bmb.iso", ["--edu", "--iommu"], "X0", "PCI command after restore 0003"),
]
faults = {
    1: ("X0", "FSP boot not complete after 5 s"), 2: ("X0", "WPR2 already up"),
    3: ("X1", "no FSP reply in 5 s"), 4: ("X1", "FSP reply rejected"),
    5: ("X1", "target mask not released in 4 s"), 6: ("X1", "lockdown not released in 4 s"),
    7: ("X1", "X1: FMC error"),
    12: ("X0", "sha256 MISMATCH"), 13: ("X0", "memory decode on and bus master off"),
    14: ("X0", "architecture is not 0x1B"), 15: ("X1", "write refused by the allow-list"),
    19: ("X0", "X0: sysmem flush read-back differs; no FSP write made."),
    20: ("X0", "X0: sysmem flush write refused by the allow-list; no FSP write made."),
}
# Flush page (13-bmb-gsp-log-decode change 1): B0 value, HI then LO before the first FSP write, read-back.
FLUSH_OK = ["FLUSH B0 lo 00000000 hi 00000000",
            "B4 sysmem flush page: HI 0x8A1D5C then LO 0x8A1D58 = D11 device address",
            "FLUSH ok: read-back equals the D11 device address.",
            "SIM: flush page programmed HI then LO with the D11 device address before the first FSP write.",
            "8A1D58=D11lo 8A1D5C=D11hi", "IOMMU: device address == host address for all 11 buffers."]
NO_FSP = ["B4 COT to FSP", "COT sent", "SIM: FSP took", "SIM: flush page"]
# Fault 17 full log dump (13-bmb-gsp-log-decode change 2): every page, in order, one record per line.
DUMP_HEAD = ["LIBOS put: INIT=C8 INTR=0 RM=16 MNOC=0 DBG=0 ROOT=0 RMON=0 KRNL=26"]
DUMP_KRNL = ["LOGKRNL put 26, 38 qwords, 7 records, page 1/{t}",
             "0000 3 3 134909A 134909A | 0106000000001D60 C0C4F6D00000",
             "0006 3 3 1959974 1959974 | 0106000000001D60 C0C4F6DF5520",
             "001E 3 3 14253EC 14253EC | 0106000000001D60 C0C4F767EA20",
             "0024 | 0102000000001C70 C0C4F783D7A0"]
DUMP_RM = ["LOGRM put 16, 22 qwords, 4 records, page 2/{t}",
           "0000 ? DEADBEEF00000001 7FAD000000000002 7FAD000000000003",
           "0003 40 | 03030000002BAA48 C0C4F6D00100",
           "0006 123456789ABCDEF FEDCBA9876543210 1111111111111111 2222222222222222",
           "    3333333333333333 4444444444444444 | 0308000000388400 C0C4F6D00200",
           "000E 1A43 C97758 C7D328 1A430 | 0306000000388308 C0C4F7827960",
           "0014 | 0302000000388200 C0C4F7827A20"]
DUMP17 = DUMP_HEAD + ["Log dump: 5 pages (KRNL 1 RM 1 INIT 3), hold 2 s each, key = next page."] + \
    [l.format(t=5) for l in DUMP_KRNL + DUMP_RM] + \
    ["LOGINIT put C8, 200 qwords, 50 records, page 3/5", "0000 1AEA000 1AEA000 | 0204000000003F68 C0C4F76B0000",
     "004C 1AEA130 1AEA130 | 0204000000003F68 C0C4F76B0E40", "page 4/5",
     "0050 1AEA140 1AEA140 | 0204000000003F68 C0C4F76B0F00", "page 5/5",
     "00C4 1AEA310 1AEA310 | 0204000000003F68 C0C4F76B24C0"]
DUMP17_CAP = DUMP_HEAD + ["Log dump: 3 pages (KRNL 1 RM 1 INIT 1), hold 2 s each, key = next page."] + \
    [l.format(t=3) for l in DUMP_KRNL + DUMP_RM] + \
    ["LOGINIT put C8, 200 qwords, 50 records, page 3/3, oldest 30 lines cut",
     "0078 1AEA1E0 1AEA1E0 | 0204000000003F68 C0C4F76B1680", "00C4 1AEA310 1AEA310 | 0204000000003F68 C0C4F76B24C0"]
# Extra transcript checks per case: (lines that must appear, lines that must not).
extra = {
    "s4": (FLUSH_OK, ["SIM: flush page not programmed"]),
    "s6": (FLUSH_OK + ["B0 ok", "B6 ok", "FSP scratch group 2: 00000000 00000000 00000000 00000000","event 101C len 00000021 result 00000000 lockdown 01",
            "event 101C len 00000021 result 00000000 lockdown 00",
            "event 100C len 00000038 result 00000000 eng 00000000 size 00000010",
            " 50 4D 55 20 69 6E 69 74 3A 20 73 69 6D 20 6F 6B  |PMU init: sim ok|",
            " HWCFG2 00000000 CPUCTL 00000080 MAILBOX0 00000000 MAILBOX1 00000000",
            "WPR2_HI pfb 0x1FA828 00000000 hubmmu 0x88A828 0001FFE0",
            "CMDQ wptr 00000002 GSP rptr 00000002 STATQ wptr 00000004 CPU rptr 00000004"], []),
    "fault-19": (["FLUSH B0 lo 00000000 hi 00000000", "FLUSH read back lo", "W0002 D00",
                  "Attributes Disable BUS_MASTER status 0000000000000000", "PCI command after restore 0003"],
                 NO_FSP + ["FLUSH ok"]),
    "fault-20": (["DENIED write +8A1D58=", "W0000 D01", "PCI command after restore 0003"],
                 NO_FSP + ["FLUSH wrote", "FLUSH ok"]),
}
for n, (ex, text) in faults.items():
    cases.append((f"fault-{n}", 7, f"-sim-f{n}", f"{SIM7} -DBMB_FAULT={n}", "bmb.iso", ["--edu"], ex, text))
# Plain S7 = RAM log: (name, extra defs, outcome or None, reset s, replay lines, final screen lines, never).
B11_HALTED = [" HWCFG2 00000000 CPUCTL 00000010 MAILBOX0 80000000 MAILBOX1 00000000"]
LOG_MARK = "B8 LOG: console unused from here until GSP is unloaded."
LOG_KEY = ["S7 RAM log: from the B8 LOG line to the GSP unload the console is not used;",
           "  40 GSP_INIT_DONE result nonzero   60 no GSP_INIT_DONE in 10 s",
           "  80 other failure in B8            100 unload ok, GSP halted, BM off",
           "  120 unload reply result nonzero    140 no unload reply in 10 s",
           "  160 other failure after INIT_DONE  180 watchdog: stuck before replay",
           "  200-320 watchdog: stuck in the replay (T + 160). Codes 20 s apart:"]
B10_OK = ["B10 unload", "SIM: doorbell 2 (unload path).", "unload reply result 00000000", "MAILBOX0 80000000 suspended",
          "RISC-V CPUCTL 00000010 halted", "B10 ok: unload reply result 0, GSP suspended, RISC-V halted.",
          "B11 post-unload reads"]
B12 = ["Attributes Disable BUS_MASTER status 0000000000000000", "PCI command after restore 0003"]
B10_FAIL = ["X1: unload did not complete."] + B12
DUMP17_LOG = [l.replace(", hold 2 s each, key = next page.", ".") for l in DUMP17]
DUMP17_CAP_LOG = [l.replace(", hold 2 s each, key = next page.", ".") for l in DUMP17_CAP]
log_cases = [
    ("s7", "", "unload ok, GSP halted, bus master off", 100,
     FLUSH_OK + ["B0 ok", "B6 ok", "event 101C len 00000021 result 00000000 lockdown 01",
                 " 50 4D 55 20 69 6E 69 74 3A 20 73 69 6D 20 6F 6B  |PMU init: sim ok|",
                 "GSP_INIT_DONE result 00000000", "B9 report",
                 "CMDQ wptr 00000002 GSP rptr 00000002 STATQ wptr 00000004 CPU rptr 00000004"],
     B10_OK + B11_HALTED + ["CMDQ wptr 00000003 GSP rptr 00000003 STATQ wptr 00000005 CPU rptr 00000005"] + B12 +
     ["X2: GSP halted, bus master off; freeing buffers."], ["X1: unload did not complete."]),
    ("fault-8", "-DBMB_FAULT=8", "no GSP_INIT_DONE in 10 s", 60,
     ["X1: no GSP_INIT_DONE in 10 s.", "LIBOS put: INIT=0 INTR=0 RM=0 MNOC=0 DBG=0 ROOT=0 RMON=0 KRNL=0",
      "Log dump: 3 pages (KRNL 1 RM 1 INIT 1).", "LOGKRNL put 0, 0 qwords, 0 records, page 1/3",
      "LOGRM put 0, 0 qwords, 0 records, page 2/3", "LOGINIT put 0, 0 qwords, 0 records, page 3/3", "(empty)"],
     B10_OK + B12, ["B9 report", "X2:"]),
    ("fault-9", "-DBMB_FAULT=9", "other failure in B8", 80, ["CPU sequencer refused"], ["B10 unload"] + B12,
     ["B9 report", "X2:"]),
    ("fault-16", "-DBMB_FAULT=16", "other failure in B8", 80, ["event 1006", " errString: sim os error log"],
     ["B10 unload"] + B12, ["B9 report", "X2:"]),
    ("fault-17", "-DBMB_FAULT=17", "GSP_INIT_DONE result nonzero", 40,
     ["GSP_INIT_DONE result 00000040", " HWCFG2 8187A7F7 CPUCTL 00000010 MAILBOX0 80000000 MAILBOX1 00000000",
      "WPR2_HI pfb 0x1FA828 00000000 hubmmu 0x88A828 00000000",
      "CMDQ wptr 00000002 GSP rptr 00000002 STATQ wptr 00000005 CPU rptr 00000005", "eng 00000000 size 00000028",
      "|ABCDEFGHIJKLMNOP|", "|QRSTUVWXYZabcdef|"] + DUMP17_LOG,
     B10_OK + B12, ["B9 report", "ghij", "lines cut", "X2:", "RAM log full"]),
    ("fault-17-cap", "-DBMB_FAULT=17 -DDUMP_MAX_PAGES=3", "GSP_INIT_DONE result nonzero", 40, DUMP17_CAP_LOG,
     B10_OK + B12, ["0074 1AEA1D0", "records, page 4/", "X2:"]),
    ("log-overflow", "-DBMB_FAULT=17 -DPROBE_BUF=8192", "GSP_INIT_DONE result nonzero", 40,
     DUMP17_LOG[:-3] + ["RAM log full before B10: "], B10_OK + B12, ["00C4 1AEA310", "X2:"]),
    ("fault-10", "-DBMB_FAULT=10", "no unload reply in 10 s", 140, ["GSP_INIT_DONE result 00000000", "B9 report"],
     ["B10: no unload reply in 10 s.", "MAILBOX0 80000000 suspended", "RISC-V CPUCTL 00000010 halted",
      "CMDQ wptr 00000003 GSP rptr 00000003 STATQ wptr 00000004 CPU rptr 00000004"] + B10_FAIL,
     ["B10 ok", "B11 post-unload reads", "X2:"]),
    ("fault-11", "-DBMB_FAULT=11", "other failure after GSP_INIT_DONE 0", 160, ["B9 report"],
     ["unload reply result 00000000", "MAILBOX0 80000000 suspended", "RISC-V CPUCTL 00000080 not halted after 4 s"]
     + B10_FAIL, ["B10 ok", "B11 post-unload reads", "X2:"]),
    ("fault-18", "-DBMB_FAULT=18", "unload reply result nonzero", 120, ["B9 report"],
     ["unload reply result 00000065", "MAILBOX0 80000000 suspended", "RISC-V CPUCTL 00000010 halted"] + B10_FAIL,
     ["B10 ok", "B11 post-unload reads", "X2:"]),
    ("log-stuck-exit", "-DBMB_FAULT=21", None, 260, [], [], []),
    ("log-stuck-b8", "-DBMB_FAULT=22", None, 180, [], [], []),
    ("log-stuck-b10", "-DBMB_FAULT=23", None, 180, [], [], []),
]
LOG_KEY8 = [LOG_KEY[0].replace("S7 RAM log", "S8 RAM log")] + LOG_KEY[1:5] + [
    "  180 M1 RM objects failed (unload ok; M1 PASS shows as 100)",
    "  200-340 watchdog: stuck in the replay (T + 160). Codes 20 s apart:"]
M1_START = ["M1 RM objects over GSP RPC", "FB length 0000000800000000", "name NVIDIA GeForce RTX 5090",
            "internal client C1D00001 device C1D00002 subdevice C1D00003",
            "FB region 0 base 0000000000000000 limit 00000007BFFFFFFF reserved 0000000000000000 prot 0",
            "FB region 1 base 00000007C0000000 limit 00000007FFFFFFFF reserved 0000000000000000 prot 1",
            "alloc class 0000 handle C1000001", "alloc class 0080 handle C1000002"]
M1_PASS = M1_START + ["alloc class 2080 handle C1000003", "control 20800110",
                      "name NVIDIA GeForce RTX 5090 (static info: same)", "arch 01B0 impl 02 rev A1",
                      "engine type 13 runlist 04 NVDEC0", "engine type 01 runlist 01 GR0", "engine type 09 runlist 02 CE0",
                      " runlist GR0 00000001 COPY0 00000002", "alloc class 90F1 handle C1000004", "client freed.",
                      "M1 ok: client, device, subdevice, VAS allocated; name and arch read back; client freed."]
# S9e: the S9 client is an internal one (C1E00004); S8 keeps C1000001.
M1_PASS9 = [l.replace("handle C1000001", "handle C1E00004") for l in M1_PASS]
M1_NEVER = ["SIM: unload with RM objects still allocated.", "SIM: RPC function not modelled"]
M1_FAIL_OUT = "M1 failed; unload ok, GSP halted, bus master off"
LOG_KEY9 = [LOG_KEY[0].replace("S7 RAM log", "S9 RAM log")] + LOG_KEY[1:5] + [
    "  180 M1 or M2 failed (unload ok; M2 PASS shows as 100)",
    "  200-340 watchdog: stuck in the replay (T + 160). Codes 20 s apart:"]
# S9t gr_regs: GR interrupt state, reads only (the sim reads them as 0); S9u adds GPC 6..10 at
# stride 0x10000 and three earlier blocks (M2 start, after the golden channel, after the promote).
GR_ZERO = ["GR 400100 400108 400118 FECS 409C18 4096E4:" + " 00000000" * 5,
           "FECS mailbox 409800..83C:" + " 00000000" * 16,
           "GPC0..10 exception 2C90:" + " 00000000" * 11, "GPC0..10 2C98:" + " 00000000" * 11,
           "GPC6..10 at stride 10000, 2C90 2C98 pairs:" + " 00000000" * 10]
M2_START = ["M2 channels and the SM120 hello kernel", "GR state at M2 start, before any M2 RPC (reads only):"] + GR_ZERO + [
    "control 20800A32 handle C1000003"]
# S9d: ctx buffers on the FB slab (VID PTEs); the walk reruns after RESERVED_PDES and after the promote.
WALK_OK = "page walk ok: every fixed page and buffer edge maps as built."
# S9l: page tables in the FB slab at +0x100000 through BAR1 (fb_page), read back; the sim GSP puts its
# server-reserved PDE in our empty PD1[128] at RESERVED_PDES, and every later check shows it.
# S9s: the server range moves to 4 GB (PD1[8] -> its own PD0 at A_RPD0 0x5000, page tables from 0x6000) and
# RESERVED_PDES hands over PD4..PD0 with a 2 MB page size (CPU-RM 610); the sim GSP fills the first PD0 entry.
FB_SLAB = "FB slab (CPU writes only its page tables) 0000000010000000"
VRAM_OK = "page tables in FB 0000000010100000 bytes 0000B000, written through BAR1 and read back."
GSP_FILL = "FB table qword 00005008 filled by GSP 00000007BFE00012"
VRAM_REFUSED = "M2: BAR1 page refused or failed at FB 0000000010100000"
# S9q: client shadow fault buffer registered after step 02 (sim GMMU info as HW: 0x1E12C0, no metadata).
SFB_REG = ["control 20800A59 handle C1000003", "shadow fault buffer bytes 001E12C0 metadata 00000000",
           "control 20800A9D handle C1000003",
           "shadow fault buffer registered (non-replayable): 1005 packets will show."]
M2_PRE = [
    "ctx buf 00 at 00200000 size 00043000", "ctx buf 04 at 00400000 size 00200000", "arena bytes 00A00000",
    FB_SLAB, VRAM_OK, WALK_OK] + SFB_REG + [
    "alloc class 90F1 handle C1000005", "control 90F10106 handle C1000005", GSP_FILL, WALK_OK]
M2_STEP02 = lambda line: (M2_START + ["arena bytes 00A00000", FB_SLAB, line, "M2 FAIL at step 02"] + M2_END
                          + ["arena freed."])
# Default sim (S9 HW RESULT 22:51:15Z): sysmem instance blocks refused with rpc_result 0x1F, FB accepted.
M2_REFUSED = "event 0067 len 000001B8 result 0000001F"
# S9k: golden shape 4 (sysmem, flags 0) first, then 3 (FB slab). The default sim refuses sysmem
# instance blocks (as HW did shape 1), so 4 is refused and 3 kept; fault 29 accepts sysmem, so 4 is kept.
M2_GOLD_FB = ["golden channel shape 4", "alloc class C96F handle C1000006", M2_REFUSED,
              "golden channel shape 3", "alloc class C96F handle C1000006", "golden channel accepted, shape 3"]
M2_GOLD_SYS = ["golden channel shape 4", "alloc class C96F handle C1000006", "golden channel accepted, shape 4"]
M2_USER_FB = [["user channel shape 1", f"alloc class C96F handle {h}", M2_REFUSED, "user channel shape 2",
               f"alloc class C96F handle {h}"] for h in ("C100000C", "C100000E")]
M2_USER_SYS = [["user channel shape 1", f"alloc class C96F handle {h}"] for h in ("C100000C", "C100000E")]
def m2_rm(gold, user):
    return M2_START + M2_PRE + gold + ["GR state after the golden channel, before the promote:"] + GR_ZERO + [
        "control 2080012B handle C1000003", WALK_OK, "GR state after the promote, before CE97:"] + GR_ZERO + [
        "alloc class CE97 handle C1000007", GSP_FILL, WALK_OK,
        "alloc class 90F1 handle C1000009", "set page directory (RPC 0036)", "event 0036 len 00000050 result 00000000",
        "alloc class A06C handle C100000A", "alloc class 9067 handle C100000B"] + user[0] + [
        "alloc class CEC0 handle C100000D"] + user[1] + [
        "alloc class CAB5 handle C100000F", "control A06C0101 handle C100000A",
        "control C36F0108 handle C100000C", "control C36F0108 handle C100000E",
        "token compute 40010021 copy 40010022", "compute SET_OBJECT + semaphore"]
M2_RM = m2_rm(M2_GOLD_FB, M2_USER_FB)
M2_SIM_BAD = ["SIM: page directory root", "SIM: W12 doorbell", "SIM: GPU access", "SIM: pushbuffer header",
              "SIM: method not modelled", "SIM: QMD refused", "arena kept"]
M2_FAIL_OUT = "M1 or M2 failed; unload ok, GSP halted, bus master off"
M2_END = ["client freed.", "M1 ok: client, device, subdevice, VAS allocated; name and arch read back; client freed."]
M2_FINAL = ["M1 PASS (RM objects, readback, free). runlist GR0 00000001 COPY0 00000002"]
# S9c W13: BAR1 bound virtual at INIT_DONE (sim 7FFE0200), back to physical after B9 and again at x1.
S9_LIVE = "BAR1 block 7FFE0200 -> 00000000 physical: console live from here; the RAM log replays after unload."
S9_EXIT = "BAR1 block 00000000 -> 00000000 physical at exit."
S9_DARK = ("s9-fault-31",)
def gold(n):
    return f"M2 golden channel shape kept (0: none) {n}"
X2 = ["X2: GSP halted, bus master off; freeing buffers."]
# S9f stuck dumps: the MMU's latched fault registers and fault buffers 0/1 (the sim reads them as 0).
ST_MMU = "MMU fault addr lo hi inst lo hi info status; buf0 lo hi get put size; buf1 lo hi get put size:"
ST_MMU_ZERO = " 00000000" * 16
ST_FL = "Falcon regs at offsets 100 700 604 380 384 390 144:"
ST_FL_ZERO = "%s:" + " 00000000" * 7
GR_GOLD = ["GR state after the golden object (reads only):"] + GR_ZERO + ["GR state 200 ms later:"]
GR_DUMP = ["GR state in this dump (reads only):"] + GR_ZERO
log_cases += [
    ("s9", "", "unload ok, GSP halted, bus master off", 100,
     M1_PASS9[:-2] + M2_RM + GR_GOLD + ["copy SET_OBJECT + semaphore", "launch hello kernel (QMD v05, 256 threads)",
                             "out[0] 00001000 out[255] 000012FD 256/256 ok", "copy engine out -> out2 + semaphore",
                             "M2 ok: compute and copy channels, semaphores seen, hello kernel 256/256, copy 256/256."]
     + M2_END + ["arena freed."],
     M2_FINAL + [gold(3), "M2 PASS (channels, semaphores, SM120 hello 256/256, copy 256/256)."] + B10_OK + B12
     + [S9_EXIT] + X2,
     M1_NEVER + M2_SIM_BAD + ["M2 FAIL", "M1 FAIL", "NOT physical", "golden channel shape 1", "golden channel shape 2"]),
    ("s9-fault-26", "-DBMB_FAULT=26", M2_FAIL_OUT, 180,
     M2_START + [" status 00000056", "M2 FAIL at step 01"] + M2_END,
     M2_FINAL + [gold(0), "M2 FAIL step 01 status 00000056"] + B10_OK + B12 + [S9_EXIT] + X2,
     M1_NEVER + M2_SIM_BAD + ["M2 ok", "ctx buf", "alloc class 90F1 handle C1000005"]),
    ("s9-fault-27", "-DBMB_FAULT=27", M2_FAIL_OUT, 180,
     M2_RM + ["semaphore at 0011A000 holds 0000000000000000 want 0000000000000001", "status queue for 1 s:",
              "M2 FAIL at step 22"] + M2_END + ["arena freed."],
     M2_FINAL + [gold(3), "M2 FAIL step 22 status 00000000"] + B10_OK + B12 + [S9_EXIT] + X2,
     M1_NEVER + M2_SIM_BAD + ["M2 ok", "copy SET_OBJECT"]),
    ("s9-fault-28", "-DBMB_FAULT=28", M2_FAIL_OUT, 180,
     M2_RM + ["launch hello kernel (QMD v05, 256 threads)", "mismatch tid 004D got 000010E8 want 000010E7",
              "M2 FAIL at step 25"] + M2_END + ["arena freed."],
     M2_FINAL + [gold(3), "M2 FAIL step 25 status 00000000"] + B10_OK + B12 + [S9_EXIT] + X2,
     M1_NEVER + M2_SIM_BAD + ["M2 ok", "copy engine out"]),
    ("s9-fault-29", "-DBMB_FAULT=29", "unload ok, GSP halted, bus master off", 100,
     M1_PASS9[:-2] + m2_rm(M2_GOLD_SYS, M2_USER_SYS) + ["out[0] 00001000 out[255] 000012FD 256/256 ok",
     "M2 ok: compute and copy channels, semaphores seen, hello kernel 256/256, copy 256/256."] + M2_END
     + ["arena freed."],
     M2_FINAL + [gold(4), "M2 PASS (channels, semaphores, SM120 hello 256/256, copy 256/256)."] + B10_OK + B12
     + [S9_EXIT] + X2,
     M1_NEVER + M2_SIM_BAD + ["M2 FAIL", "M1 FAIL", "result 0000001F", "shape 2"]),
    ("s9-fault-30", "-DBMB_FAULT=30", M2_FAIL_OUT, 180,
     M2_START + M2_PRE + [x for n in "43" for x in (f"golden channel shape {n}", "alloc class C96F handle C1000006",
                                                   M2_REFUSED)] + ["M2 FAIL at step 05"] + M2_END
     + ["arena freed."],
     M2_FINAL + [gold(0), "M2 FAIL step 05 status 0000001F"] + B10_OK + B12 + [S9_EXIT] + X2,
     M1_NEVER + M2_SIM_BAD + ["M2 ok", "golden channel accepted", "control 2080012B", "shape 5",
                              "GR state after the golden channel"]),
    ("s9-fault-31", "-DBMB_FAULT=31", M2_FAIL_OUT, 180,
     ["BAR1 block 7FFE0200 -> 7FFE0200 NOT physical: console stays dark."] + M2_STEP02(VRAM_REFUSED),
     M2_FINAL + [gold(0), "M2 FAIL step 02 status 00000000", "BAR1 block 7FFE0000 -> 7FFE0000 physical at exit."]
     + B10_OK + B12 + X2,
     M1_NEVER + M2_SIM_BAD + ["M2 ok", "page tables in FB", "console live"]),
    ("s9-fault-34", "-DBMB_FAULT=34", M2_FAIL_OUT, 180, M2_STEP02(VRAM_REFUSED),
     M2_FINAL + [gold(0), "M2 FAIL step 02 status 00000000"] + B10_OK + B12 + [S9_EXIT] + X2,
     M1_NEVER + M2_SIM_BAD + ["M2 ok", "page tables in FB"]),
    ("s9-fault-35", "-DBMB_FAULT=35", M2_FAIL_OUT, 180,
     M2_STEP02("M2: FB page table differs at 00000000 FB 0000000000000000 host 0000000010101012"),
     M2_FINAL + [gold(0), "M2 FAIL step 02 status 00000000"] + B10_OK + B12 + [S9_EXIT] + X2,
     M1_NEVER + M2_SIM_BAD + ["M2 ok", "page tables in FB"]),
    ("s9-fault-36", "-DBMB_FAULT=36", M2_FAIL_OUT, 180,
     ["alloc class CE97 handle C1000007", "alloc class 90F1 handle C1000009", "alloc class CAB5 handle C100000F",
      "event 1005 len 00000020 result 00000000  shadow fault queue get 00000000 put 00000001",
      "  MMU fault packet: 00101000 00000000 00200000 00000010 11223344 00000055 00000040 80002002",
      "event 1006 len 0000005B result 00000000 Xid 00000045 prev 00000000 runlist 00000001 chid 00000003",
      " errString: Graphics FECS Exception: UCODE Fatal Error",
      "GSP error event during M2: reads only from here (RISC-V state, MMU fault, queues, LIBOS logs).",
      ST_MMU, ST_MMU_ZERO] + GR_GOLD + GR_DUMP + ["GSP stuck: end of state dump.", "M2 FAIL at step 18",
      "control 20800A9E handle C1000003", "event 1022 len 00000028 result 00000000 type 00000001 value 00",
      "event 1004 len 00000050 result 00000000 eng 00000001 chid 00000003 gfid 00000000 level 00000001"
      " Xid 00000045 scope 00000000",
      "  RC MMU fault address 00000010_00200000 type 00000002 journal bytes 00000000"] + M2_END + ["arena freed."],
     M2_FINAL + [gold(3), "M2 FAIL step 18 status 00000000"] + B10_OK + B12 + [S9_EXIT] + X2,
     M1_NEVER + M2_SIM_BAD + ["M2 ok", "GSP slow", "handle C1000008"]),
    ("s9-fault-32", "-DBMB_FAULT=32", "no unload reply in 10 s", 140,
     ["alloc class CE97 handle C1000007",
      "GSP slow (no reply in 3 s): reads only from here (RISC-V state, MMU fault, queues, LIBOS logs).",
      "RISC-V PC x4 (250 ms): 0135A7C4 0135A7C4 0135A7C4 0135A7C4",
      "RISC-V PRIV_ERR stat 00000000 info 00000000 addr 00000000 00000000 HUB_ERR stat 00000000",
      ST_MMU, ST_MMU_ZERO, ST_FL, ST_FL_ZERO % "FECS  409000", ST_FL_ZERO % "GPCCS 41A000",
      ST_FL_ZERO % "SEC2  840000"] + GR_DUMP + ["GSP stuck: end of state dump.", "M1: no reply in 10 s, function 0067",
      "GSP stuck: reads only from here (RISC-V state, queues, LIBOS logs).", ST_MMU, ST_MMU_ZERO,
      "GSP stuck: end of state dump.", "M2 FAIL at step 07", "M1: no reply in 10 s, function 000A"],
     ["M2 FAIL step 07 status 00000000", "RISC-V CPUCTL 00000080 not halted after 4 s", "X1: unload did not complete."],
     M1_NEVER + ["M2 ok", "alloc class 90F1 handle C1000009"]),
    ("s9-fault-33", "-DBMB_FAULT=33", "unload ok, GSP halted, bus master off", 100,
     M2_START + M2_PRE + M2_GOLD_FB + ["control 2080012B handle C1000003",
     "GSP refused the FB context buffers; promote again with them in sysmem.", "control 2080012B handle C1000003",
     WALK_OK, "GR state after the promote, before CE97:"] + GR_ZERO + [
     "alloc class CE97 handle C1000007", "alloc class 90F1 handle C1000009",
     "M2 ok: compute and copy channels, semaphores seen, hello kernel 256/256, copy 256/256."] + M2_END,
     M2_FINAL + [gold(3), "M2 PASS (channels, semaphores, SM120 hello 256/256, copy 256/256)."] + B10_OK + B12 + X2,
     M1_NEVER + M2_SIM_BAD + ["M2 FAIL", "M1 FAIL"]),
]
log_cases += [
    ("s8", "", "unload ok, GSP halted, bus master off", 100, M1_PASS,
     ["M1 PASS (RM objects, readback, free). runlist GR0 00000001 COPY0 00000002"] + B10_OK + B12 +
     ["X2: GSP halted, bus master off; freeing buffers."], M1_NEVER + ["M1 FAIL"]),
    ("s8-fault-24", "-DBMB_FAULT=24", M1_FAIL_OUT, 180, M1_START + [" status 00000022", "M1 FAIL at step 3", "client freed."],
     ["M1 FAIL step 3 status 00000022"] + B10_OK + B12 + ["X2: GSP halted, bus master off; freeing buffers."],
     M1_NEVER + ["M1 ok", "alloc class 2080"]),
    ("s8-fault-25", "-DBMB_FAULT=25", M1_FAIL_OUT, 180,
     M1_START + ["control 20801112", "M1: no reply in 10 s, function 004C", "M1 FAIL at step 7", "client freed."],
     ["M1 FAIL step 7 status 00000000"] + B10_OK + B12 + ["X2: GSP halted, bus master off; freeing buffers."],
     M1_NEVER + ["M1 ok", "alloc class 90F1"]),
    ("s8-fault-26", "-DBMB_FAULT=26", M1_FAIL_OUT, 180,
     M1_START + ["M1 FAIL at step 3", "client freed."],
     ["M1 FAIL step 3 status 00000000"] + B10_OK + B12 + ["X2: GSP halted, bus master off; freeing buffers."],
     M1_NEVER + ["M1 ok", "alloc class 2080"]),
]
LOG_NEVER = ["Exit X1", "Exit X2", "ResetSystem(EfiResetCold)", "Holding for capture", "Returning EFI_SUCCESS",
             "hold 2 s each"]
for name, defs, _, reset_s, *_ in log_cases:
    tag = "-sim" if name in ("s7", "s8", "s9") else f"-sim-log-{name}"
    cases.append((name, 9 if name.startswith("s9") else 8 if name.startswith("s8") else 7, tag,
                  f"{SIM7} {defs}".strip(), "bmb.iso",
                  ["--edu", "--leds", "--mark", LOG_MARK, "--timeout", str(reset_s + 60)], "log", ""))
# BMB_PROBE=1 cases: (name, BMB_FAULT, exit screen outcome or None, reset s after the marker, buffer lines).
PROBE_MARK = "B8 PROBE: console silent from here to the cold reset."
PROBE_KEY = ["PROBE image: no console output from the B8 PROBE line to the cold reset.",
             "   20 GSP_INIT_DONE result 0         40 GSP_INIT_DONE result nonzero",
             "   60 no GSP_INIT_DONE in 10 s       80 other failure after B8 start",
             "  120/140/160/180 watchdog: CPU stuck in the exit screen (outcome + 100)",
             "  240 watchdog: CPU stuck before B8 exit (no console, no GPU access)"]
PROBE_EVENTS = ["event 101C len 00000021 result 00000000 lockdown 01",
                "event 100C len 00000038 result 00000000 eng 00000000 size 00000010",
                " 50 4D 55 20 69 6E 69 74 3A 20 73 69 6D 20 6F 6B  |PMU init: sim ok|"]
probe_cases = [
    ("probe-pass", 0, "GSP_INIT_DONE result 0", 20, PROBE_EVENTS + ["GSP_INIT_DONE result 00000000"]),
    ("probe-nonzero", 17, "GSP_INIT_DONE result nonzero", 40,
     PROBE_EVENTS + ["B8: GSP-RM init failed, NV_STATUS 00000040",
                     "CMDQ wptr 00000002 GSP rptr 00000002 STATQ wptr 00000005 CPU rptr 00000005",
                     "LIBOS put: INIT=C8 INTR=0 RM=16 MNOC=0 DBG=0 ROOT=0 RMON=0 KRNL=26",
                     "Log dump: 5 pages (KRNL 1 RM 1 INIT 3), hold 2 s each, key = next page.",
                     "LOGKRNL put 26, 38 qwords, 7 records, page 1/5"]),
    ("probe-timeout", 8, "no GSP_INIT_DONE in 10 s", 60,
     ["X1: no GSP_INIT_DONE in 10 s.", "LIBOS put: INIT=0 INTR=0 RM=0 MNOC=0 DBG=0 ROOT=0 RMON=0 KRNL=0",
      "LOGKRNL put 0, 0 qwords, 0 records, page 1/3", "(empty)"]),
    ("probe-errlog", 16, "other failure after B8 start", 80, ["event 1006", " errString: sim os error log"]),
    ("probe-stuck-exit", 21, None, 120, []),
    ("probe-stuck-b8", 22, None, 240, []),
]
PROBE_TOL_LO = 3                        # s, strict lower bound (early reset is a real bug)
PROBE_TOL_HI = 15                       # s, upper bound (< 20 s code spacing; absorbs TCG jitter on busy CI hosts)
# Never on the console after the marker (and never in the buffer: no hold, no B9, no BAR0 state dump).
PROBE_NEVER = ["Exit X1", "ResetSystem(EfiResetCold)", "Holding for capture", "B9 report", "HWCFG2", "MAILBOX0"]
# S7 probe: (name, BMB_FAULT, outcome or None, reset s, lines on the exit screen (the buffer's last 18), plain twin).
PROBE7_KEY = ["PROBE image: no console output from the B8 PROBE line to the cold reset.",
              "S7 seconds from the B8 PROBE line to the reset (picture lost, then POST):",
              "   40 GSP_INIT_DONE result nonzero    60 no GSP_INIT_DONE in 10 s",
              "   80 other failure in B8            100 unload ok, GSP halted, BM off",
              "  120 unload reply result nonzero    140 no unload reply in 10 s",
              "  160 other failure after INIT_DONE  180 watchdog: CPU stuck before exit",
              "  200-320 watchdog: CPU stuck in the exit screen (outcome + 160)"]
probe7_cases = [
    ("probe7-pass", 0, "unload ok, GSP halted, bus master off", 100,
     ["unload reply result 00000000", "MAILBOX0 80000000 suspended", "RISC-V CPUCTL 00000010 halted",
      "B10 ok: unload reply result 0, GSP suspended, RISC-V halted.", "B11 post-unload reads"] + B11_HALTED +
     ["CMDQ wptr 00000003 GSP rptr 00000003 STATQ wptr 00000005 CPU rptr 00000005",
      "PCI command after restore 0003", "X2: GSP halted, bus master off; freeing buffers."], "s7"),
    ("probe7-nonzero", 17, "GSP_INIT_DONE result nonzero", 40, ["LOGINIT put C8, 200 qwords, 50 records, page 5/5",
     "00C4 1AEA310 1AEA310 | 0204000000003F68 C0C4F76B24C0"], None),
    ("probe7-timeout", 8, "no GSP_INIT_DONE in 10 s", 60,
     ["X1: no GSP_INIT_DONE in 10 s.", "LIBOS put: INIT=0 INTR=0 RM=0 MNOC=0 DBG=0 ROOT=0 RMON=0 KRNL=0",
      "Log dump: 3 pages (KRNL 1 RM 1 INIT 1).", "LOGKRNL put 0, 0 qwords, 0 records, page 1/3", "(empty)"], None),
    ("probe7-errlog", 16, "other failure in B8", 80, ["event 1006", " errString: sim os error log"], None),
    ("probe7-unload-nz", 18, "unload reply result nonzero", 120,
     ["unload reply result 00000065", "MAILBOX0 80000000 suspended", "RISC-V CPUCTL 00000010 halted",
      "X1: unload did not complete."], "fault-18"),
    ("probe7-unload-to", 10, "no unload reply in 10 s", 140,
     ["B10: no unload reply in 10 s.", "MAILBOX0 80000000 suspended", "RISC-V CPUCTL 00000010 halted",
      "X1: unload did not complete."], "fault-10"),
    ("probe7-not-halted", 11, "other failure after GSP_INIT_DONE 0", 160,
     ["unload reply result 00000000", "MAILBOX0 80000000 suspended",
      "RISC-V CPUCTL 00000080 not halted after 4 s", "X1: unload did not complete."], "fault-11"),
    ("probe7-stuck-exit", 21, None, 260, [], None),
    ("probe7-stuck-b8", 22, None, 180, [], None),
    ("probe7-stuck-b10", 23, None, 180, [], None),
]
PROBE7_NEVER = ["Exit X1", "Exit X2", "ResetSystem(EfiResetCold)", "Holding for capture", "Returning EFI_SUCCESS",
                "hold 2 s each"]
for name, fault, *_ in probe_cases:
    cases.append((name, 6, f"-sim-probe-f{fault}", f"{SIM} -DBMB_PROBE=1 -DBMB_FAULT={fault}", "bmb.iso",
                  ["--edu", "--mark", PROBE_MARK, "--timeout", "330"], "probe", ""))
for name, fault, _, reset_s, _, _ in probe7_cases:
    cases.append((name, 7, f"-sim-probe-f{fault}", f"{SIM} -DBMB_PROBE=1 -DBMB_FAULT={fault}", "bmb.iso",
                  ["--edu", "--mark", PROBE_MARK, "--timeout", str(reset_s + 60)], "probe", ""))
if only:
    only += [c[5] for c in probe7_cases if c[0] in only and c[5]]
if fw == "570":
    cases = [c for c in cases if c[1] <= 4 and not c[0].startswith("fault")]


def trace_line(text):
    m = re.search(r"SIM: BAR0 from B8: (\d+) accesses, hash ([0-9A-F]{8})", text)
    return (int(m[1]), m[2]) if m else None


def probe_check(name, raw, qout):
    """BMB_PROBE case: returns the list of failed checks."""
    s7 = name.startswith("probe7-")
    if s7:
        _, fault, outcome, reset_s, lines, twin = next(c for c in probe7_cases if c[0] == name)
    else:
        _, fault, outcome, reset_s, lines = next(c for c in probe_cases if c[0] == name)
    bad = []
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "\n", raw).replace("\r", "")
    bad += [f"key line missing: {k!r}" for k in (PROBE7_KEY if s7 else PROBE_KEY) if text.count(k) != 2]
    i = raw.find(PROBE_MARK)
    if i < 0:
        return bad + ["no B8 marker"]
    after = raw[raw.index("\n", i) + 1:]
    cls = after.find("\x1b[2J")        # the exit screen starts with ClearScreen
    silent = after if outcome is None else after[:cls]
    if outcome is not None and cls < 0:
        bad.append("no exit screen")
    if silent.strip():
        bad.append(f"console output between the marker and the exit screen: {silent[:120]!r}")
    m = re.search(r"mark->end ([0-9.]+) s", qout)
    if not m or not (reset_s - PROBE_TOL_LO <= float(m[1]) <= reset_s + PROBE_TOL_HI):
        bad.append(f"reset {m[1] if m else '?'} s after the marker, want [{reset_s - PROBE_TOL_LO}, {reset_s + PROBE_TOL_HI}]")
    if not qout.startswith("qemu-exit"):
        bad.append("guest did not reset")
    shown = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "\n", after).replace("\r", "")
    never = PROBE7_NEVER if s7 else PROBE_NEVER
    if s7 and not twin:                 # init failed: no B9, no BAR0 state dump
        never = never + ["B9 report", "B10 unload", "HWCFG2", "MAILBOX0"]
    bad += [f"after the marker: {n!r}" for n in never if n in shown]
    if outcome is None:
        return bad
    h = re.search(r"PROBE exit: (.*); B8(?:-B10)? wait (\d+) ms; reset at B8\+(\d+) s", shown)
    if not h or h[1] != outcome or int(h[3]) != reset_s:
        bad.append(f"exit line {h[0] if h else None!r}, want {outcome!r} at B8+{reset_s}")
    q = re.search(r"SIM: BAR0 reads and writes while silent: (\d+)\n", shown)
    if not s7 and (not q or q[1] != "0"):
        bad.append("BAR0 access while silent")
    if s7:
        mine = trace_line(shown)
        want = (0, "00000000") if not twin else None
        if twin:
            tlog = Path(f"build/qemu/{fw}-{twin}.log")
            want = trace_line(re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "\n", tlog.read_bytes().decode("latin-1"))) \
                if tlog.exists() else None
        if mine is None or mine != want:
            bad.append(f"BAR0 from B8 {mine}, want {want} (plain twin {twin})")
        if not q or not mine or int(q[1]) != mine[0]:
            bad.append(f"BAR0 while silent {q[1] if q else None} != BAR0 from B8 {mine}")
    f = re.search(r"PROBE buffer (\d+) B, (\d+) lines, (\d+) shown(?: \(the last\))?(, \d+ B dropped)?; reset in (\d+) ms\.",
                  shown)
    if not f or not h or int(f[5]) != reset_s * 1000 - int(h[2]):
        bad.append(f"summary {f[0] if f else None!r}: reset in must be {reset_s}000 - B8 wait")
    tail = after[after.index(f[0]) + len(f[0]):] if f else ""
    if tail.strip():
        bad.append(f"console output after the exit screen: {tail[:120]!r}")
    bad += [f"exit screen missing {l!r}" for l in lines if l not in shown]
    return bad

def log_check(name, raw, qout):
    """Plain S7 (RAM log) case: returns the list of failed checks."""
    _, defs, outcome, reset_s, replay, final, never = next(c for c in log_cases if c[0] == name)
    bad = []
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "\n", raw).replace("\r", "")
    key = LOG_KEY9 if name.startswith("s9") else LOG_KEY8 if name.startswith("s8") else LOG_KEY
    bad += [f"key line missing: {k!r}" for k in key if text.count(k) != 2]
    i = raw.find(LOG_MARK)
    if i < 0:
        return bad + ["no B8 LOG marker"]
    before = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "\n", raw[:i]).replace("\r", "")
    after = re.sub(r"ps2_set_ledstate [^\n]*\n", "", raw[raw.index("\n", i) + 1:])   # --leds trace (heartbeat)
    cls = after.find("\x1b[2J")        # the replay starts with ClearScreen
    silent = after if outcome is None else after[:cls]
    if outcome is not None and cls < 0:
        bad.append("no replay")
    live = ""
    if name.startswith("s9"):
        # S9c: once W13 reads back physical, the console runs live next to the RAM log, starting with
        # the BAR1 block line (nothing before it). REPLAY START is the last line before the first page.
        sl = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "\n", silent).replace("\r", "")
        r = re.search(r"REPLAY START: RAM log from B8, (\d+) pages; reset at B8\+(\d+) s\n\s*$", sl)
        if not r or int(r[2]) != reset_s:
            bad.append(f"REPLAY START line {r[0] if r else None!r}, want reset at B8+{reset_s}")
        live = sl[:r.start()] if r else sl
        silent = ""
        if name in S9_DARK:
            if live.strip():
                bad.append(f"console output with BAR1 still virtual: {live[:120]!r}")
        elif not live.lstrip().startswith(S9_LIVE):
            bad.append(f"live console does not start with the BAR1 block line: {live.lstrip()[:120]!r}")
    if silent.strip():
        bad.append(f"console output between the marker and the replay: {silent[:120]!r}")
    m = re.search(r"mark->end ([0-9.]+) s", qout)
    if not m or not (reset_s - PROBE_TOL_LO <= float(m[1]) <= reset_s + PROBE_TOL_HI):
        bad.append(f"reset {m[1] if m else '?'} s after the marker, want [{reset_s - PROBE_TOL_LO}, {reset_s + PROBE_TOL_HI}]")
    if not qout.startswith("qemu-exit"):
        bad.append("guest did not reset")
    shown = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "\n", after).replace("\r", "")
    bad += [f"after the marker: {n!r}" for n in LOG_NEVER if n in shown]
    if outcome is None:
        return bad
    # Replay pages 1..N in order, each with its footer, then the final screen.
    pages = re.findall(r"RAM log from B8, page (\d+)/(\d+); reset at B8\+(\d+) s", shown)
    n = int(pages[0][1]) if pages else 0
    if [(int(a), int(b), int(c)) for a, b, c in pages] != [(k, n, reset_s) for k in range(1, n + 1)] or not n:
        bad.append(f"replay page headers {pages}")
    if shown.count("Any key: next page; else in ") != n:
        bad.append("one footer per replay page")
    x = shown.find("LOG exit: ")
    if x < 0:
        return bad + ["no final screen"]
    play, fin = shown[:x], shown[x:]
    h = re.match(r"LOG exit: (.*); wait (\d+) ms; reset B8\+(\d+) s\n", fin)
    if not h or h[1] != outcome or int(h[3]) != reset_s:
        bad.append(f"exit line {fin[:90]!r}, want {outcome!r} at B8+{reset_s}")
    f = re.search(r"RAM log (\d+) B, (\d+) lines, (\d+) pages, (\d+) B dropped\.\nCold reset in (\d+) s; "
                  r"any key resets now\.", fin)
    if not f or int(f[3]) != n:
        bad.append(f"summary {f[0] if f else None!r} (pages {n})")
    if f and fin[f.end():].strip():
        bad.append(f"console output after the final screen: {fin[f.end():][:120]!r}")
    if not trace_line(fin):
        bad.append("no BAR0 trace line on the final screen")
    bad += [f"replay missing {l!r}" for l in replay if l not in play and l not in before]
    if name.startswith("s9") and name not in S9_DARK:
        bad += [f"live console missing {l!r}" for l in replay + final if l not in live]
    bad += [f"final screen missing {l!r}" for l in final if l not in fin]
    bad += [f"replay missing final line {l!r}" for l in final if l not in play]
    bad += [f"after the marker: {l!r}" for l in never if l in shown]
    if name == "s9-fault-32":
        # S9g: the 3 s snapshot prints LOGRM from the put saved at the CEC0 send (sim: three records per
        # RPC, then at CEC0 3 records and 250 dump records), 10 pages; the 10 s dump the newest page.
        g = play.find("GSP slow (no reply in 3 s)")
        e = play.find("GSP stuck: end of state dump.", g)
        snap, late = play[g:e], play[e + 1:]
        rm = snap[snap.find("LOGRM"):]
        # S9h: printed from one page (20 lines) before the mark: 20 older records, the CEC0 RPC's own 3,
        # then its 3 + 250; the oldest of the 3 records per earlier RPC are cut.
        if "0302000000A11CE0" not in rm or "0302000000D0D0D0" not in rm or rm.count("03020000000BEF00") != 23 \
                or "03020000000BEF00" not in rm.split("\n")[1] \
                or not re.search(r"LOGRM put [0-9A-F_]+, .*, oldest \d+ lines cut", rm):
            bad.append("3 s LOGRM not printed from the saved put")
        if rm.count("0302000000D0D0D0") >= 250:
            bad.append("3 s LOGRM not cut at its page budget")
        late = late[:late.find("GSP stuck: end of state dump.")]
        lrm = late[late.find("LOGRM put"):]
        if "0302000000D0D0D0" not in lrm or "0302000000A11CE0" in lrm:
            bad.append("10 s LOGRM not the newest page")
    if name == "log-overflow" and f:
        # Head kept (first replay page as in fault-17), drop counted, kept + dropped = fault-17's bytes.
        full = Path(f"build/qemu/{fw}-fault-17.log")
        ft = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "\n", full.read_bytes().decode("latin-1")).replace("\r", "") \
            if full.exists() else ""
        g = re.search(r"RAM log (\d+) B, (\d+) lines, (\d+) pages, (\d+) B dropped\.", ft)
        cut = re.search(r"\nRAM log full before B10: (\d+) B dropped\.\n", play)
        if not g or not cut or int(f[4]) != int(cut[1]) or int(f[4]) == 0 or g[4] != "0" \
                or int(f[1]) - len(cut[0]) + int(f[4]) != int(g[1]):
            bad.append(f"overflow arithmetic: kept {f[1]} dropped {f[4]} cut {cut[0] if cut else None!r} "
                       f"vs fault-17 {g[0] if g else None!r}")
        p1 = lambda t: t[t.find("page 1/"):t.find("Any key: next page")]
        if not ft or p1(play)[p1(play).find("\n"):] != p1(ft[ft.find(LOG_MARK):])[p1(ft[ft.find(LOG_MARK):]).find("\n"):]:
            bad.append("first replay page differs from fault-17's (head not kept)")
    return bad


Path("build/qemu").mkdir(parents=True, exist_ok=True)
selected = [c for c in cases if not only or c[0] in only]
build_lock = threading.Lock()
print_lock = threading.Lock()


def run_case(case):
    name, step, tag, defs, media, flags, want_exit, want_text = case
    out = f"build/bmb-{fw}-s{step}{tag}"
    target = f"{out}/{media}"
    mk = ["make", "-s", "TARGET=nvidia-gb20x", f"BMB_FW={fw}", f"BMB_STEP={step}", f"BMB_TAG={tag}"]
    if synth:
        use_defs = (defs + " -DBMB_SIM_BLOBS").strip() if "-DBMB_SIM" in defs else defs
        mk += [f"BMB_DEFS={use_defs}", "BMB_MEDIA=build/bmb-media-sim"]
        if "-DBMB_SIM" in defs:
            mk += ["BMB_PINS_DIR=build/bmb-fw-sim"]
    else:
        mk += [f"BMB_DEFS={defs}"]
    mk.append(target)
    with build_lock:
        r = subprocess.run(mk, capture_output=True, text=True)
    if r.returncode:
        res = (name, False, "build failed: " + r.stderr[-300:])
        with print_lock:
            print("FAIL " + name + ": " + res[2], flush=True)
        return res
    log = f"build/qemu/{fw}-{name}.log"
    env = dict(os.environ)
    env["TMPDIR"] = str(Path("build").resolve())
    q = subprocess.run([sys.executable, "tests/bmb_qemu.py", target, log, "--timeout", "300", *flags],
                       capture_output=True, text=True, env=env)
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "\n", Path(log).read_bytes().decode("latin-1")).replace("\r", "")
    exits = re.findall(r"Exit (X[012])", text)
    if want_exit in ("probe", "log"):
        check = probe_check if want_exit == "probe" else log_check
        missing = check(name, Path(log).read_bytes().decode("latin-1"), q.stdout)
        ok = not missing
        res = (name, ok, q.stdout.strip() + (f" MISSED {missing}" if missing else ""))
        with print_lock:
            print(("PASS " if ok else "FAIL ") + name + ": " + res[2], flush=True)
        if tag != "-sim":
            shutil.rmtree(out, ignore_errors=True)
        return res
    ok = exits == [want_exit] and want_text in text
    must, never = extra.get(name, ([], []))
    missing = [m for m in must if m not in text] + [f"not {n}" for n in never if n in text]
    ok &= not missing
    if want_exit == "X1":
        ok &= "ResetSystem(EfiResetCold)" in text and q.stdout.startswith("qemu-exit")
    else:
        ok &= "Returning EFI_SUCCESS" in text
    note = ""
    if "--iommu" in flags:  # reported, not asserted: OVMF leaves DMA remapping off
        note = f", vtd_dmar_enable events={text.count('vtd_dmar_enable')}"
    if must or never:
        note += f", extra {len(must)}+{len(never)}" + (f" MISSED {missing}" if missing else "")
    res = (name, ok, f"{q.stdout.strip()} want {want_exit} + '{want_text}'{note}")
    with print_lock:
        print(("PASS " if ok else "FAIL ") + name + ": " + res[2], flush=True)
    if tag.startswith("-sim-f"):
        shutil.rmtree(out, ignore_errors=True)
    return res


if jobs > 1:
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(run_case, selected))
else:
    results = [run_case(c) for c in selected]
fails = [r for r in results if not r[1]]
print(f"{'PASS' if not fails else 'FAIL'}: {len(results)} cases, {len(fails)} failures (fw {fw})")
sys.exit(1 if fails else 0)
