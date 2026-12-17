"""Binary audit of a BM-B image (09-bmb-design 2.3), extending the BM-A nvprobe audit.

usage: bmb_audit.py STEP EFI [--fw 610|570] [--probe] [--engine MANIFEST_DIR]

Re-assembles the image with a NASM symbol map (same bytes, checked), then
disassembles .text with two disassemblers and checks:
  - no port I/O and no privileged instructions;
  - the only indirect call is efi_call's `call rax`, and there are no indirect jumps;
  - every efi_call site, by object and slot, against the per-object allow-list
    (PciIo Mem.Write only inside gpu_wr32 and only from S4; no Pci.Write, Io.*,
    CopyMem, SetBarAttributes; Attributes only in bm_save (Get), bm_enable
    (Enable BUS_MASTER), bm_restore (Disable BUS_MASTER); File.Open read-only; no
    ExitBootServices; RuntimeServices only ResetSystem, only from S4);
  - every gpu_wr32 call site with its offset and value against this step's
    allow-list, and the allow-list table bytes against the step inventory and
    the design 2.2 deny ranges;
  - the sysmem flush entries (W10 HI 0x8A1D5C, W11 LO 0x8A1D58, S4+) carry no
    fixed value: gpu_wr32 must compare them against the D11 device address
    (buf_dev + 8*D11), and only flush_program may write them, with a computed
    (never a constant) value;
  - no test seam (SIM banner, edu id, DUMP strings) in the image;
  - protocol GUIDs present and absent;
  - --probe (BMB_PROBE=1 S6 or S7 image), against the plain image of the same
    step re-assembled from the same source: the same gpu_rd32 and gpu_wr32
    call sites (function, offset, value) and PciIo call sites, so no new GPU
    access; init_fail_report without dump_gsp_state; probe_* functions call no
    GPU path and no firmware service but SetWatchdogTimer; ConOut only in
    entry, status, cls, puts and puts16, and status, cls, puts, puts16 and hold
    start with the quiet test (S7: x0 too, sending a silent X2 to x1); no 120 s
    watchdog re-arm from any function that runs after the marker; watchdog at
    the marker and at the exit screen (S6 240 s and outcome + 100 s, S7 180 s
    and outcome + 160 s); S7: the B10 polls count turns (probe_chk,
    probe_tick); the code key in the image. Without --probe: no probe code in
    the image.
  - --engine (S9 + M3, bmb.asm -DBMB_ENGINE, drivers/nvidia_gb20x/gb20x_m3_bmb.inc):
    re-assembled with the M3 manifest; the plain S9 image of the same source is
    the reference. Each exception the engine needs is pinned to one function:
    CR4 |= OSFXSR|OSXMMEXCPT|OSXSAVE and XCR0 |= 7 in eh_cpu_avx; indirect calls
    in net_snp_efi (the SNP driver gateway), eh_guard, the TCP client's
    consumer pointers and http_handle_chat's engine pointer; indirect jumps in
    m3_enter (blob entry) and m3_gen (blob generate); AllocatePages/FreePages in
    load_one and the M3 blob loader; firmware through net_snp_efi only from
    net_snp_* (LoadImage/StartImage only in net_snp_load_ipxe). Beyond the
    plain image: gpu_rd32/gpu_wr32 sites and PciIo Mem.Read/Write sites
    unchanged; m2_submit gains only eh_submit; fb_page gains only eh_fb_page;
    the embedded blob equals build/m3blob/m3_blob.bin and its code has no
    syscall, int, port I/O or privileged instruction.
  - plain S7 (the RAM log image, BMB_LOG): the marker and code key in the
    image; status, cls, puts, puts16, hold and x0 start with the quiet test,
    x0 sends a silent X2 to x1 and x1 calls log_exit; in run every way out of
    b8_init_done reaches b10_unload and bm_off (no jump to x0/x1 between them);
    B8 and B10 poll through probe_chk/probe_tick; no 120 s watchdog re-arm
    after the marker; the log and shared probe functions call no GPU path and
    no firmware service but SetWatchdogTimer (probe_watchdog) and ConIn
    ReadKey (log_wait, log_exit); watchdog 180 s at the marker and outcome +
    160 s at the replay; ConOut only in entry, status, cls, puts and puts16;
    no probe-only function in the image.
Prints every finding; exit status 0 only if all checks pass.
"""
import hashlib
import re
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

BASE = 0x180000000
step = int(sys.argv[1])
efi = Path(sys.argv[2])
fw = sys.argv[sys.argv.index("--fw") + 1] if "--fw" in sys.argv else re.search(r"bmb-(\d+)-", str(efi))[1]
probe = "--probe" in sys.argv
# --engine DIR: an M3/M5 image (bmb.asm -DBMB_ENGINE, gb20x_m3_bmb.inc); DIR holds
# its manifest (make m3hw: build/bmload-m3hw; make m5hw: build/bmload-m5hw).
# --blob BIN ELF ENTRY_SYM: override embedded engine blob (defaults to M3's dense blob).
if "--blob" in sys.argv:
    bi = sys.argv.index("--blob")
    blob_bin, blob_elf, blob_entry = sys.argv[bi + 1], sys.argv[bi + 2], sys.argv[bi + 3]
else:
    blob_bin, blob_elf, blob_entry = "build/m3blob/m3_blob.bin", "build/m3blob/m3_blob.elf", "bm_dense_entry"
m5_def = ["-DBM_M5"] if blob_entry == "bm_qwen35_entry" else []
serve_s = [f"-DM3_SERVE_S={sys.argv[sys.argv.index('--serve-s') + 1]}"] if "--serve-s" in sys.argv else []
engine = ["-DBMB_ENGINE", *m5_def, f"-I{Path(sys.argv[sys.argv.index('--engine') + 1]).resolve()}/", *serve_s] if "--engine" in sys.argv else []
root = Path(__file__).resolve().parent.parent
fails = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        fails.append(what)


img = efi.read_bytes()
print(f"$ shasum -a 256 {efi}\n{hashlib.sha256(img).hexdigest()}  {efi}  ({len(img)} bytes)")
for extra in ("bmb.iso", "bmb.img"):
    p = efi.parent / extra
    if p.exists():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        print(f"{h}  {p}  ({p.stat().st_size} bytes)")
print("$ nasm -v\n" + subprocess.run(["nasm", "-v"], capture_output=True, text=True).stdout.strip())

def assemble(tmp, defs):
    """Assemble bmb.asm with a symbol map: (image bytes or None, {symbol: address})."""
    out, mapf = Path(tmp) / "m.efi", Path(tmp) / "m.map"
    r = subprocess.run(["nasm", "-Werror", f"-Ibuild/bmb-fw-{fw}/", f"-DBMB_STEP={step}",
                        f"-DBMB_FW={fw}", *engine, *defs, f"-DBMB_MAP={mapf}", "-f", "bin",
                        "drivers/nvidia_gb20x/bmb.asm", "-o", str(out)], cwd=root, capture_output=True, text=True)
    if r.returncode:
        return None, {}
    sym = {}
    for line in mapf.read_text().split("-- Symbols")[1].splitlines():
        m = re.fullmatch(r"\s*([0-9A-F]+)\s+([0-9A-F]+)\s+(\S+)", line)
        if m:
            sym[m[3]] = BASE + int(m[1], 16)
    return out.read_bytes(), sym


def make_func_of(addr):
    funcs = sorted((v, k) for k, v in addr.items() if "." not in k and addr["efi_call"] <= v < addr["reloc_page"])

    def func_of(a):
        best = None
        for v, k in funcs:
            if v <= a:
                best = k
            else:
                break
        return best
    return func_of


with tempfile.TemporaryDirectory() as tmp:
    mapped, addr = assemble(tmp, ["-DBMB_PROBE=1"] if probe else [])
    check(mapped == img, f"image re-assembles byte-identical from source at BMB_STEP={step} BMB_FW={fw}"
          + (" BMB_PROBE=1" if probe else "") + " (no test seams)")
    if probe:
        plain_img, plain_addr = assemble(tmp, [])
    if engine:
        eng_flags, engine[:] = engine[:], []
        plain_img, plain_addr = assemble(tmp, [])   # the plain S9 image, same source
        engine[:] = eng_flags
        check(plain_img is not None, "plain S9 image re-assembles from the same source (engine reference)")
func_of = make_func_of(addr)


print("$ objdump -p (header)")
hdr = subprocess.run(["objdump", "-p", str(efi)], capture_output=True, text=True).stdout
for line in hdr.splitlines():
    if re.search(r"AddressOfEntryPoint|ImageBase|SizeOfImage|^Subsystem|DllCharacteristics", line):
        print("  " + line.strip())


def disasm(path):
    _ov = subprocess.run(["objdump", "--version"], capture_output=True, text=True).stdout
    _llvm = "LLVM" in _ov or "Apple" in _ov
    _intel = ["--x86-asm-syntax=intel"] if _llvm else ["-M", "intel"]
    dis = subprocess.run(["objdump", "-d", *_intel, str(path)], capture_output=True, text=True).stdout
    out = []
    for line in dis.splitlines():
        m = re.match(r"\s*([0-9a-f]+):\s+(?:[0-9a-f]{2} )+\s*\t?(.*)$", line)
        if m:
            t = re.sub(r"\s+", " ", m[2].strip())
            if not _llvm:
                t = re.sub(r"\b(BYTE|WORD|DWORD|QWORD|XMMWORD|YMMWORD) PTR\b", lambda k: k[0].lower(), t)
                t = re.sub(r",(?=\S)", ", ", t)
                t = re.sub(r"([+-])(?=0x)", r" \1 ", t)
                t = re.sub(r"\s*<[^>]+>$", "", t)
                t = re.sub(r"^(call|jmp|je|jne|ja|jb|jae|jbe|jg|jl|jge|jle|js|jns) ([0-9a-f]{6,})$", r"\1 0x\2", t)
            out.append((int(m[1], 16), t))
    return out


ins = disasm(efi)
print(f"{len(ins)} instructions in .text")
code = [(a, t) for a, t in ins if a < addr["reloc_page"]]

pio = re.compile(r"^(in|out|insb|insw|insd|outsb|outsw|outsd)\b")
priv = re.compile(r"^(cli|sti|hlt|wrmsr|rdmsr|int|int3|into|lgdt|lidt|lldt|ltr|invlpg|wbinvd|invd|clts|sysret|iretq?|swapgs|"
                  r"xsetbv|rdpmc|wrfsbase|wrgsbase)\b|^mov (cr|dr)[0-9]")
# Data (tables, strings) shares .text; only flag instructions that execution can reach: anything
# objdump decodes between efi_call and the first data label (allow_list) is code.
code_end = min(addr[k] for k in ("allow_list",))
# radix3.asm keeps its section-name strings (fw_names) between two functions.
data_in_text = [(addr["fw_names"], addr["radix3_build"])]
reach = [(a, t) for a, t in code if a < code_end and not any(lo <= a < hi for lo, hi in data_in_text)]
check(not [t for a, t in reach if pio.match(t)], "no IN/OUT/INS/OUTS in code (objdump)")
nd_ins = []
for lo, hi in [(BASE + 0x1000, data_in_text[0][0]), (data_in_text[0][1], code_end)]:
    nd = subprocess.run(["ndisasm", "-b", "64", "-o", hex(lo), "-"], input=img[lo - BASE:hi - BASE],
                        capture_output=True).stdout.decode()
    nd_ins += [re.sub(r"\s+", " ", l.split(None, 2)[2]) for l in nd.splitlines() if len(l.split(None, 2)) == 3]
check(not [t for t in nd_ins if pio.match(t)], f"no IN/OUT/INS/OUTS in code (ndisasm, {len(nd_ins)} instructions)")
bad_priv = [(hex(a), t) for a, t in reach if priv.match(t)]
if engine:
    avx = [(func_of(int(a, 16)), t) for a, t in bad_priv]
    bad_priv = [(a, t) for a, t in bad_priv if (func_of(int(a, 16)), t) not in (("eh_cpu_avx", "mov cr4, rax"),
                                                                              ("eh_cpu_avx", "xsetbv"))]
    av = [t for a, t in reach if func_of(a) == "eh_cpu_avx"]
    check(avx == [("eh_cpu_avx", "mov cr4, rax"), ("eh_cpu_avx", "xsetbv")]
          and "or eax, 0x40600" in av and "or eax, 0x7" in av,
          f"engine: CR4 |= 0x40600 (OSFXSR, OSXMMEXCPT, OSXSAVE) and XCR0 |= 7 (x87, SSE, AVX), in eh_cpu_avx only {avx}")
check(not bad_priv, f"no privileged instructions in code {bad_priv[:4]}")
ind = [(hex(a), t) for a, t in reach if re.match(r"^call (r\w+|qword ptr)", t)]
ijmp = [(hex(a), t) for a, t in reach if re.match(r"^jmp (r\w+|qword ptr)", t)]
if engine:
    def ptr(t):
        m = re.search(r"# 0x([0-9a-f]+)$", t)
        return int(m[1], 16) if m else None
    gen = addr["m3_env"] + 96                       # m3/m3_env.inc M3E_GENERATE
    ok_call = lambda f, t: ((f in ("efi_call", "net_snp_efi", "eh_guard") and t == "call rax")
                            or ptr(t) in (addr["tcpc_place"], addr["tcpc_consumer"], addr["tcpc_skip"])
                            or (f == "http_handle_chat" and ptr(t) == addr["http_gen_fn"]))
    ok_jmp = lambda f, t: (f == "m3_enter" and t == "jmp rax") or (f == "m3_gen" and ptr(t) == gen)
    eind = sorted({(func_of(int(a, 16)), t.split(" #")[0]) for a, t in ind})
    check(all(ok_call(func_of(int(a, 16)), t) for a, t in ind),
          f"engine: indirect calls only in efi_call, net_snp_efi, eh_guard, the TCP consumer and engine pointers {eind}")
    ejmp = [(func_of(int(a, 16)), t) for a, t in ijmp]
    check(all(ok_jmp(func_of(int(a, 16)), t) for a, t in ijmp) and len(ijmp) == 2,
          f"engine: indirect jumps only into the blob (m3_enter, m3_gen) {ejmp}")
else:
    check(ind == [(hex(addr["efi_call"] + 0x1e), "call rax")] or (len(ind) == 1 and func_of(int(ind[0][0], 16)) == "efi_call"),
          f"single indirect call, inside efi_call: {ind}")
    check(not ijmp, f"no indirect jumps {ijmp}")

# efi_call slot map.
def efi_sites(reach, addr, func_of):
    glob = {addr[k]: n for k, n in [("bs", "BootServices"), ("pci_io", "PciIo"), ("con_out", "ConOut"),
                                    ("con_in", "ConIn"), ("text_ex", "TextInputEx"), ("sfs", "SFS"),
                                    ("root_dir", "File"), ("file", "File"), ("sys_table", "SystemTable")]}
    regsrc, sites = {}, []
    for i, (a, t) in enumerate(reach):
        m = re.match(r"mov (rdi|rax), qword ptr \[rip \+ 0x[0-9a-f]+\] # 0x([0-9a-f]+)", t)
        if m:
            regsrc[m[1]] = glob.get(int(m[2], 16), "?" + m[2])
            continue
        m = re.match(r"mov rax, qword ptr \[(rdi|rax) \+ 0x([0-9a-f]+)\]", t)
        if m:
            base, slot = regsrc.get(m[1], "?"), int(m[2], 16)
            if base == "SystemTable" and slot == 0x58:
                regsrc["rax"] = "RuntimeServices"
                continue
            regsrc["rax"] = f"{base}+{slot}"
            continue
        if re.match(rf"(call|jmp) 0x{addr['efi_call']:x}\b", t):
            target = regsrc.get("rax", "?")
            window = [x for _, x in reach[max(0, i - 12):i]]
            sites.append((a, func_of(a), target, window))
    return sites


sites = efi_sites(reach, addr, func_of)
print("efi_call sites by object+slot (count):")
for k, v in sorted(Counter(s[2] for s in sites).items()):
    print(f"  {v:3d} {k}")
allowed = {
    "BootServices": {64, 72, 152, 248, 256, 312},       # pools, HandleProtocol, Stall, watchdog, LocateHandleBuffer
    # Mem.Read, Pci.Read, Map, Unmap, Alloc/FreeBuffer, GetLocation, Attributes, GetBarAttributes;
    # Mem.Write (24) from S4, checked below to sit in gpu_wr32 alone.
    "PciIo": {16, 48, 72, 80, 88, 96, 112, 120, 128} | ({24} if step >= 4 else set()),
    "ConOut": {8, 48, 56}, "ConIn": {8}, "TextInputEx": {24}, "SFS": {8}, "File": {8, 16, 32, 64},
    "RuntimeServices": {104} if step >= 4 else set(),
}
if engine:
    pages = sorted({(f, t) for _, f, t, _ in sites if t in ("BootServices+40", "BootServices+48")})
    check(pages and {f for f, _ in pages} <= {"load_one", "m3_blob_load", "m3_env_pages", "m3_env_free"},
          f"engine: AllocatePages/FreePages only in load_one and the M3 blob loader {pages}")
    sites = [x for x in sites if x[2] not in ("BootServices+40", "BootServices+48")]
unknown = [(hex(a), f, t) for a, f, t, _ in sites if "+" not in t or t.split("+")[0] not in allowed]
check(not unknown, f"every efi_call resolves to a known object {unknown}")
bad = [(hex(a), f, t) for a, f, t, _ in sites if "+" in t and int(t.split("+")[1]) not in allowed.get(t.split("+")[0], set())]
check(not bad, f"no efi_call outside the slot allow-list {bad}")
memw = [(hex(a), f) for a, f, t, _ in sites if t == "PciIo+24"]
want_memw = [] if step < 4 else ["gpu_wr32"] + (["fb_page"] if step >= 9 else [])
check(sorted(f for _, f in memw) == sorted(want_memw),
      f"PciIo Mem.Write sites: {memw} (S2/S3: none; S4+: one, in gpu_wr32; S9: and one in fb_page, BAR1)")
attr = [(f, w) for a, f, t, w in sites if t == "PciIo+120"]
want_attr = {"bm_save": "mov esi, 0x0", "bm_enable": "mov esi, 0x2", "bm_restore": "mov esi, 0x3"}
attr_ok = all(f in want_attr and any(x.replace("xor esi, esi", "mov esi, 0x0") == want_attr[f] for x in w) for f, w in attr)
check(attr_ok and Counter(f for f, _ in attr) == Counter(["bm_save"] + (["bm_enable", "bm_restore"] if step >= 3 else [])),
      f"Attributes only in {sorted(Counter(f for f, _ in attr))} with Get/Enable/Disable")
bm = [w for a, f, t, w in sites if f == "bm_enable"]
check(all(any("mov edx, 0x400" == x for x in w) for w in bm), "bm_enable enables EFI_PCI_IO_ATTRIBUTE_BUS_MASTER (0x400) only")
bmr = [w for a, f, t, w in sites if f == "bm_restore"]
check(all(any("mov edx, 0x400" == x for x in w) for w in bmr), "bm_restore disables EFI_PCI_IO_ATTRIBUTE_BUS_MASTER (0x400) only")
opens = [w for a, f, t, w in sites if t == "File+8"]
check(opens and all(any(x == "mov ecx, 0x1" for x in w) for w in opens), f"File.Open read-only ({len(opens)} sites)")
rt = [(hex(a), f) for a, f, t, _ in sites if t.startswith("RuntimeServices")]
check(len(rt) == (1 if step >= 4 else 0) and all(f == "x1" for _, f in rt), f"RuntimeServices sites {rt} (ResetSystem in x1, S4+)")
stores_rt = [(hex(a), t) for a, t in reach if "ptr [rdx + 0x58]" in t or "ptr [rcx + 0x58]" in t]
check(not stores_rt, f"no other RuntimeServices access {stores_rt}")
eb = [s for s in sites if s[2] in ("BootServices+232", "BootServices+200", "BootServices+208", "BootServices+216")]
check(not eb, "no ExitBootServices, LoadImage, StartImage or Exit")

# Allow-list table and gpu_wr32 call sites.
# Flags: 1 = any value, 2 = D11 device address bits 63:32 only, 4 = bits 31:0 only.
FLUSH = {0x8A1D58: 4, 0x8A1D5C: 2}      # W11 LO, W10 HI (OG610 gb10b/dev_fbhub.h:27,31)
INV = {
    4: [(0x8A1D58, 0, 4), (0x8A1D5C, 0, 2),
        (0x8F2AC0, 0x01000000, 0), (0x8F2AC0, 0x02000000, 0), (0x8F2AC4, 0, 1), (0x8F2C00, 0, 0),
        (0x8F2C04, 0x360, 0), (0x8F2C80, 0, 0), (0x8F2C84, 0, 0)],
}
INV[6] = [(0x110080, 0, 0), (0x110C00, 0, 0)] + INV[4]
INV[7] = INV[6]
INV[8] = INV[7]   # M1: RM objects ride the W8 doorbell, no new BAR0 write
DOORBELL = 0xBB0090   # W12 usermode work-submit doorbell (OG610 gb100/dev_vm.h:39 + gb202/dev_vm.h:27)
BAR1_BLOCK = 0xB80F60   # W13 PRIV_FUNC_BAR1_BLOCK_LOW_ADDR (OG610 gb100/dev_vm.h:39 + gh100/dev_vm.h:68)
# M2: W13 = 0 (BAR1 physical, VID_MEM: kern_bus_gh100.c:81-105), W12 = a work-submit token GSP returned
INV[9] = INV[8] + [(BAR1_BLOCK, 0, 0), (DOORBELL, 0, 8)]
tab = img[addr["allow_list"] - BASE:addr["allow_end"] - BASE]
entries = [struct.unpack_from("<III", tab, i) for i in range(0, len(tab), 12)]
print("allow-list table (.text, read-only):", [(hex(o), hex(v), f) for o, v, f in entries] or "empty")
check(entries == INV.get(step, []), f"allow-list equals the S{step} inventory ({len(entries)} entries)")
check(entries == sorted(entries), "allow-list sorted by offset")
deny = [(0x300000, 0x3FFFFF), (0x823800, 0x823FFF), (0xAD0000, 0xAD0FFF), (0x118000, 0x118FFF),
        (0x840000, 0x843FFF), (0x001400, 0x0015FF), (0x880000, 0x88FFFF)]
ok = all(not (lo <= o <= hi) for o, _, _ in entries for lo, hi in deny)
ok &= all(o in (0x110080, 0x110C00) for o, _, _ in entries if 0x110000 <= o <= 0x113FFF)
ok &= all(o in (0x8F2AC0, 0x8F2AC4, 0x8F2C00, 0x8F2C04, 0x8F2C80, 0x8F2C84) for o, _, _ in entries if 0x8F0000 <= o <= 0x8F3FFF)
check(ok, "no allow-list entry in a design 2.2 deny range")
for o, f in FLUSH.items():
    if step >= 4:
        hits = [(hex(lo), hex(hi)) for lo, hi in deny + [(0x110000, 0x113FFF), (0x8F0000, 0x8F3FFF)] if lo <= o <= hi]
        check(not hits, f"flush register {o:#x} outside every design 2.2 deny range {hits}")
check(all(FLUSH.get(o) == f for o, _, f in entries if f & 6) and all(f == FLUSH[o] for o, _, f in entries if o in FLUSH),
      "flush flags (2 HI, 4 LO) only on 0x8A1D5C / 0x8A1D58, and those offsets only with them")
check(all(o == DOORBELL and f == 8 for o, _, f in entries if f & 8) and all(f == 8 for o, _, f in entries if o == DOORBELL),
      "token flag (8) only on the W12 doorbell 0xBB0090, and that offset only with it")
gw = [t for a, t in reach if func_of(a) == "gpu_wr32"]
d11 = addr["buf_dev"] + 8 * 10
check(step < 4 or any(re.search(rf"# 0x{d11:x}$", t) for t in gw),
      f"gpu_wr32 reads the D11 device address (buf_dev+8*D11 = {d11:#x}) for the flush entries")
if step >= 9:
    tok = [k for k in ("m2_tok_c", "m2_tok_e") if not any(re.search(rf"^cmp esi, dword ptr .*# 0x{addr[k]:x}$", t) for t in gw)]
    check(not tok, f"gpu_wr32 compares the W12 value with both GSP work-submit tokens (m2_tok_c, m2_tok_e) {tok}")
def gpu_sites(reach, addr, func_of, target):
    """Call sites of gpu_rd32/gpu_wr32: (address, function, offset, value)."""
    out = []
    for i, (a, t) in enumerate(reach):
        if re.match(rf"(call|jmp) 0x{addr[target]:x}\b", t):
            off = val = None
            for _, x in reversed(reach[max(0, i - 8):i]):
                m = re.match(r"mov edi, 0x([0-9a-f]+)$", x)
                if off is None and m:
                    off = int(m[1], 16)
                m = re.match(r"mov esi, 0x([0-9a-f]+)$", x)
                if val is None and m:
                    val = int(m[1], 16)
                if val is None and x == "xor esi, esi":
                    val = 0
                if val is None and re.match(r"mov esi, dword ptr", x):
                    val = "data"
            out.append((hex(a), func_of(a), off, val))
    return out


wr_sites = gpu_sites(reach, addr, func_of, "gpu_wr32")
print("gpu_wr32 call sites (address, function, offset, value):")
for s in wr_sites:
    print("  ", s[0], s[1], hex(s[2]) if s[2] is not None else None, hex(s[3]) if isinstance(s[3], int) else s[3])


def allowed_write(o, v):
    return any(o == eo and (ef & 1 or (not ef & 6 and v == ev)) for eo, ev, ef in entries)


def allowed_site(f, o, v):
    if o in FLUSH:   # value computed from buf_dev at run time; gpu_wr32 refuses anything else
        return f in ("flush_program", "sim_flush_hook") and not isinstance(v, int) and any(o == eo for eo, _, _ in entries)
    if o == DOORBELL:   # value = a token GSP returned at run time; gpu_wr32 refuses anything else
        return f == "m2_submit" and not isinstance(v, int) and any(o == eo and ef & 8 for eo, _, ef in entries)
    return allowed_write(o, v) if isinstance(v, int) else any(o == eo and ef & 1 for eo, _, ef in entries)


site_ok = all(o is not None and allowed_site(f, o, v) for _, f, o, v in wr_sites)
check(site_ok, f"every gpu_wr32 call site is on the S{step} allow-list ({len(wr_sites)} sites)")
w13 = [(f, v) for _, f, o, v in wr_sites if o == BAR1_BLOCK]
check(w13 == ([("bar1_phys", 0)] if step >= 9 else []), f"W13 BAR1 block written once, value 0, in bar1_phys (S9) {w13}")
b1ref = sorted({func_of(a) for a, t in reach if re.search(rf"\b0x{BAR1_BLOCK:x}\b", t)})
check(b1ref == (["bar1_phys", "fb_page"] if step >= 9 else []),
      f"BAR1 block offset used only in bar1_phys (write) and fb_page (read) {b1ref}")
check(step >= 4 or not wr_sites, "S2/S3: no gpu_wr32 call sites")

# Test seams and GUIDs.
for needle, what in [(b"TEST BUILD", "SIM banner"), (b"DUMPB", "DUMP strings"), (b"SIM:", "SIM messages"),
                     (struct.pack("<I", 0x11e81234), "edu device id")]:
    check(needle not in img, f"no {what} in the image")
hexs = img.hex()
for name, g, want in [("EFI_PCI_IO_PROTOCOL", "00b2f54cb868a54c9eecb23e3f50029a", True),
                      ("EFI_LOADED_IMAGE_PROTOCOL", "a1311b5b6295d2118e3f00a0c969723b", True),
                      ("EFI_SIMPLE_FILE_SYSTEM_PROTOCOL", "225b4e965964d2118e3900a0c969723b", True),
                      ("EFI_FILE_INFO", "926e57093f6dd2118e3900a0c969723b", True),
                      ("EFI_SIMPLE_TEXT_INPUT_EX_PROTOCOL", "34759edd62779846 8c14f58517a625aa".replace(" ", ""), True),
                      ("EFI_BLOCK_IO_PROTOCOL", "215b4e965964d2118e3900a0c969723b", False),
                      ("EFI_DISK_IO_PROTOCOL", "715134ce0bbad2118e4f00a0c969723b", False),
                      ("EFI_GLOBAL_VARIABLE", "61dfe48bca93d211aa0d00e098032b8c", False)]:
    check((g in hexs) == want, f"{name} {'present' if want else 'absent'}")

# BMB_PROBE: no new GPU access, silent from the B8 marker, watchdog values.
check(probe or b"B8 PROBE:" not in img, "no probe code in the image" if not probe else "probe image (--probe)")
log = step >= 7 and not probe
check(log == (b"B8 LOG: console unused" in img), "RAM log marker in the image iff plain S7+")


def calls_in(fname):
    targets = {v: k for k, v in addr.items() if "." not in k}
    out = set()
    for a, t in reach:
        m = re.match(r"(call|jmp) 0x([0-9a-f]+)\b", t)
        if m and func_of(a) == fname and int(m[2], 16) in targets and func_of(int(m[2], 16)) != fname:
            out.add(targets[int(m[2], 16)])
    return out


def before_call(fname, callee, n=6):
    for i, (a, t) in enumerate(reach):
        if func_of(a) == fname and re.match(rf"call 0x{addr[callee]:x}\b", t):
            return [x for _, x in reach[max(0, i - n):i]]
    return []


GPU_PATHS = {"gpu_rd32", "gpu_wr32", "dump_gsp_state", "b9_report", "bm_off", "bm_enable", "bm_restore",
             "print_wpr2", "dump_fsp_scratch", "print_flush", "doorbell", "chk_unloaded", "chk_halted",
             "b10_unload", "b11_reads", "queue_unload", "fb_page"}
# Everything that can run between the marker and the exit screen or replay.
AFTER = ["b8_init_done", "chk_statq", "event_detail", "print_bytes", "print_text", "sequencer_log",
         "init_fail_report", "dump_queues", "dump_logs", "dump_full_logs", "dump_gsp_state", "b9_report",
         "b10_unload", "chk_unloaded", "chk_halted", "b11_reads", "bm_off", "bm_restore", "free_all", "x0", "x1",
         "probe_chk", "probe_tick", "led_show", "status"]


def quiet_gates(gated):
    gate = rf"cmp byte ptr \[rip \+ 0x[0-9a-f]+\], 0x0 # 0x{addr['quiet']:x}$"
    first = {f: [t for a, t in reach if func_of(a) == f][:2] for f in gated}
    ungated = [f for f, t in first.items() if not (re.match(gate, t[0]) and t[1].startswith("jne"))]
    check(not ungated, f"{', '.join(gated)} start with the quiet test {ungated}")
    return first


if probe:
    def code_of(image, a):
        lo, hi = a["efi_call"], min(a["allow_list"], a["reloc_page"])
        skip = (a["fw_names"], a["radix3_build"])
        return [(x, t) for x, t in disasm_bytes(image) if lo <= x < hi and not skip[0] <= x < skip[1]]

    def disasm_bytes(image):
        with tempfile.NamedTemporaryFile(suffix=".efi") as f:
            f.write(image)
            f.flush()
            return disasm(f.name)

    p_func = make_func_of(plain_addr)
    p_reach = code_of(plain_img, plain_addr)
    for target in ("gpu_rd32", "gpu_wr32"):
        mine = Counter((f, o, v) for _, f, o, v in gpu_sites(reach, addr, func_of, target))
        plain = Counter((f, o, v) for _, f, o, v in gpu_sites(p_reach, plain_addr, p_func, target))
        check(mine == plain, f"{target} call sites equal the plain S{step} image's ({sum(mine.values())} sites)"
              + ("" if mine == plain else f" extra {mine - plain} missing {plain - mine}"))
    mine = Counter((f, t) for _, f, t, _ in sites if t.startswith("PciIo"))
    plain = Counter((f, t) for _, f, t, _ in efi_sites(p_reach, plain_addr, p_func) if t.startswith("PciIo"))
    check(mine == plain, f"PciIo call sites equal the plain S{step} image's ({sum(mine.values())} sites)")

    check("dump_gsp_state" not in calls_in("init_fail_report"), "init_fail_report does not call dump_gsp_state")
    gpu_paths = GPU_PATHS
    pfuncs = sorted(k for k, v in addr.items() if k.startswith("probe_") and "." not in k
                    and addr["efi_call"] <= v < addr["allow_list"])
    bad = {f: sorted(calls_in(f) & gpu_paths) for f in pfuncs if calls_in(f) & gpu_paths}
    check(pfuncs and not bad, f"probe functions {pfuncs} call no GPU path {bad}")
    print("  probe_exit calls:", sorted(calls_in("probe_exit")), "probe_chk calls:", sorted(calls_in("probe_chk")))
    pe = [(f, t) for _, f, t, _ in sites if f in pfuncs]
    check(pe == [("probe_watchdog", "BootServices+256")], f"probe functions call firmware only for SetWatchdogTimer {pe}")
    con = sorted({f for _, f, t, _ in sites if t.startswith("ConOut")})
    check(set(con) <= {"entry", "status", "cls", "puts", "puts16"}, f"ConOut call sites only in {con}")
    first = quiet_gates(("status", "cls", "puts", "puts16", "hold") + (("x0",) if step == 7 else ()))
    if step == 7:
        check(re.match(rf"jne 0x{addr['x1']:x}\b", first["x0"][1]) is not None, f"x0 sends a silent X2 to x1 {first['x0']}")
    # Everything that can run between the marker and probe_exit: none may re-arm the 120 s watchdog
    # (hold does, but returns at once while silent: the quiet test above).
    rearm = sorted(f for f in AFTER if f in addr and "watchdog" in calls_in(f))
    check(not rearm, f"no 120 s watchdog re-arm after the marker {rearm}")
    if step == 7:
        polls = {"b10_unload": "probe_chk", "chk_unloaded": "probe_tick", "chk_halted": "probe_tick"}
        miss = [f for f, c in polls.items() if c not in calls_in(f)]
        check(not miss, f"B10 polls count turns and keep the heartbeat (b10_unload -> probe_chk, chk_* -> probe_tick) {miss}")
        check("chk_statq" not in calls_in("b10_unload"), "b10_unload polls through probe_chk only")

    wd_mark, wd_hang = (240, 100) if step == 6 else (180, 160)
    check(f"mov edi, {wd_mark:#x}" in before_call("probe_b8_start", "probe_watchdog"),
          f"watchdog {wd_mark} s at the B8 marker")
    check(f"add edi, {wd_hang:#x}" in before_call("probe_exit", "probe_watchdog", 4),
          f"exit-screen watchdog = outcome + {wd_hang} s, less the counted wait")
    key = {6: b"   20 GSP_INIT_DONE result 0         40 GSP_INIT_DONE result nonzero",
           7: b"  120 unload reply result nonzero    140 no unload reply in 10 s"}.get(step)
    check(key is not None and key in img, "code key in the image")

if log:
    hang = b"  460-600 watchdog" if step >= 8 else b"  460-580 watchdog"
    check(b"  360 unload ok, GSP halted, BM off" in img and hang + b": stuck in the replay" in img,
          "RAM log code key in the image (LOG_BASE_S 260)")
    if step >= 9:
        check(b"  440 M1 or M2 failed" in img, "S9 code key names 440 = M1 or M2 failed, unload ok")
    elif step >= 8:
        check(b"  440 M1 RM objects failed" in img, "S8 code key names 440 = M1 failed, unload ok")
    absent = [f for f in ("probe_exit", "probe_b8_start", "probe_key") if f in addr]
    check(not absent, f"no probe-only function in the log image {absent}")
    first = quiet_gates(("status", "cls", "puts", "puts16", "hold", "x0"))
    check(re.match(rf"jne 0x{addr['x1']:x}\b", first["x0"][1]) is not None, f"x0 sends a silent X2 to x1 {first['x0']}")
    check("log_exit" in calls_in("x1"), "x1 calls log_exit while silent")
    # run: from the call to b8_init_done to the call to bm_off, no way out but through B10 and B12.
    run_ins = [(a, t) for a, t in reach if func_of(a) == "run"]
    idx = {k: next((i for i, (a, t) in enumerate(run_ins) if re.match(rf"call 0x{addr[k]:x}\b", t)), None)
           for k in ("b8_init_done", "log_b10_start", "b10_unload", "b11_reads", "bm_off")
           + (("b9_report", "m1_rm", "m1_summary") if step >= 8 else ()) + (("m2_summary",) if step >= 9 else ())}
    exits = {addr[k]: k for k in ("x0", "x1", "x0_free", "x0_flush") if k in addr}
    leave = [(hex(a), t) for a, t in run_ins[idx["b8_init_done"]:idx["bm_off"]]
             if (m := re.match(r"j\w+ 0x([0-9a-f]+)\b", t)) and int(m[1], 16) in exits] \
        if None not in idx.values() else ["missing call"]
    check(None not in idx.values() and idx["b8_init_done"] < idx["log_b10_start"] < idx["b10_unload"]
          < idx["b11_reads"] < idx["bm_off"] and not leave,
          f"run: every way out of b8_init_done reaches b10_unload and bm_off {idx} {leave}")
    if step >= 8:
        check(None not in idx.values() and idx["b9_report"] < idx["m1_rm"] < idx["log_b10_start"]
              < idx["m1_summary"] < idx["b10_unload"],
              f"run: m1_rm after B9, before log_b10_start; m1_summary on the final screen {idx}")
        mfuncs = sorted(k for k, v in addr.items() if (k.startswith("m_") or k.startswith("m1_")) and "." not in k
                        and addr["efi_call"] <= v < addr["allow_list"])
        gpu = {f: sorted(calls_in(f) & (GPU_PATHS - {"doorbell"})) for f in mfuncs if calls_in(f) & (GPU_PATHS - {"doorbell"})}
        check(mfuncs and not gpu and "doorbell" in calls_in("m_rpc"),
              f"M1 functions {mfuncs} reach the GPU only through the W8 doorbell {gpu}")
        check("probe_chk" in calls_in("m_rpc") and "chk_statq" not in calls_in("m_rpc"),
              "M1 replies polled through probe_chk (turn count, heartbeat)")
        mfw = sorted({(f, t) for _, f, t, _ in sites if f in mfuncs})
        check(all(t == "BootServices+248" for _, t in mfw), f"M1 functions call firmware only for Stall {mfw}")
        AFTER = AFTER + mfuncs
    if step >= 9:
        check(None not in idx.values() and idx["m1_summary"] < idx["m2_summary"] < idx["b10_unload"],
              f"run: m2_summary after m1_summary, before b10_unload {idx}")
        # S9c: bar1_phys after B9 (edi 1: may go live) and in x1 before log_exit (edi 0); nowhere else.
        callers = sorted(func_of(a) for a, t in reach if re.match(rf"call 0x{addr['bar1_phys']:x}\b", t))
        check(callers == ["run", "x1"], f"bar1_phys called once from run and once from x1 {callers}")
        b1 = [i for i, (a, t) in enumerate(run_ins) if re.match(rf"call 0x{addr['bar1_phys']:x}\b", t)]
        check(b1 and idx["b9_report"] < b1[0] < idx["m1_rm"] and run_ins[b1[0] - 1][1] == "mov edi, 0x1",
              f"run: bar1_phys(1) after b9_report, before m1_rm {b1}")
        x1_ins = [t for a, t in reach if func_of(a) == "x1"]
        xb = [i for i, t in enumerate(x1_ins) if re.match(rf"call 0x{addr['bar1_phys']:x}\b", t)]
        xl = [i for i, t in enumerate(x1_ins) if re.match(rf"call 0x{addr['log_exit']:x}\b", t)]
        check(xb and xl and xb[0] + 1 == xl[0] and x1_ins[xb[0] - 1] == "xor edi, edi",
              f"x1: bar1_phys(0) right before log_exit {xb} {xl}")
        bp = [t for a, t in reach if func_of(a) == "bar1_phys"]
        gp = sorted(calls_in("bar1_phys") & GPU_PATHS)
        check(gp == ["gpu_rd32", "gpu_wr32"], f"bar1_phys reaches the GPU only through gpu_rd32/gpu_wr32 {gp}")
        live = addr["lg_live"]
        sets = [(func_of(a), t.split(", ")[-1].split(" #")[0]) for a, t in reach
                if re.search(rf"# 0x{live:x}$", t) and t.startswith("mov byte ptr")]
        gate = next((i for i, t in enumerate(bp) if t == "test eax, 0xe00"), None)
        lset = next((i for i, t in enumerate(bp) if re.search(rf"# 0x{live:x}$", t)), None)
        check(sets == [("bar1_phys", "0x1")], f"lg_live set (to 1) only in bar1_phys {sets}")
        check(gate is not None and lset is not None and gate < lset and bp[gate + 1].startswith("jne"),
              "bar1_phys sets lg_live only past the read-back test (MODE and TARGET bits 0xE00 clear)")
        pt = [t for a, t in reach if func_of(a) == "puts"]
        tee = [i for i, t in enumerate(pt) if re.search(rf"# 0x{live:x}$", t)]
        check(len(tee) == 1 and pt[tee[0] - 1].startswith(f"call 0x{addr['probe_append']:x}")
              and pt[tee[0] + 1].startswith("jne") and pt[tee[0] + 2] == "ret",
              f"puts while quiet: probe_append always, ConOut only when lg_live {tee}")
        check({"m2_run", "m2_release"} <= calls_in("m1_rm"), "m1_rm calls m2_run (client up) and m2_release")
        m2funcs = sorted(k for k, v in addr.items() if k.startswith("m2_") and "." not in k
                         and addr["efi_call"] <= v < addr["allow_list"])
        gpu = {f: sorted(calls_in(f) & GPU_PATHS) for f in m2funcs if calls_in(f) & GPU_PATHS}
        check(m2funcs and gpu == {"m2_submit": ["gpu_wr32"], "m2_vram": ["fb_page"]},
              f"M2 functions {len(m2funcs)} reach BAR0 only through m2_submit's W12 write, BAR1 only through "
              f"m2_vram's fb_page {gpu}")
        # S9l: fb_page, the one BAR1 access (ledger 08:12Z: VRAM RM gave our client only). Every bound and
        # guard sits before its first firmware call; both PciIo calls take BarIndex 1 and the checked address.
        fbp = [t for a, t in reach if func_of(a) == "fb_page"]
        fcall = next((i for i, t in enumerate(fbp) if re.match(rf"call 0x{addr['efi_call']:x}\b", t)), len(fbp))
        pre = fbp[:fcall]
        def ref(sym, off=0):
            return any(re.search(rf"# 0x{addr[sym] + off:x}$", t) for t in pre)
        rd = [o for _, f, o, _ in gpu_sites(reach, addr, func_of, "gpu_rd32") if f == "fb_page"]
        gate = next((i for i, t in enumerate(pre) if t == "test eax, 0xe00"), None)
        guards = {"4 KB aligned": "test ebx, 0xfff" in pre, "m2_fb": ref("m2_fb"), "m2_tbase": ref("m2_tbase"),
                  "m2_tbytes": ref("m2_tbytes"), "F_PT 0x100000": "add rax, 0x100000" in pre,
                  "M2_TWIN 0x85000": "cmp rcx, 0x85000" in pre, "FB BAR length (bar_len+8)": ref("bar_len", 8),
                  "WPR2 LO/HI then BAR1 block read": rd == [0x1fa824, 0x1fa828, BAR1_BLOCK],
                  "BAR1 physical gate": gate is not None and pre[gate + 1].startswith("jne")}
        check(all(guards.values()), f"fb_page checks bounds, WPR2 and BAR1 physical before any BAR1 access "
              f"{[k for k, v in guards.items() if not v]}")
        check(0x100000 + 0x85000 <= 0x200000, "fb_page table window [F_PT, F_PT + M2_TWIN) below A_CTX")
        fsites = [(t, w) for _, f, t, w in sites if f == "fb_page"]
        check(sorted(t for t, _ in fsites) == ["PciIo+16", "PciIo+24"]
              and all("mov edx, 0x1" in w and "mov rcx, rbx" in w for _, w in fsites),
              f"fb_page: one Mem.Write and one Mem.Read, BarIndex 1, offset the checked FB address {fsites}")
        check(calls_in("fb_page") == {"gpu_rd32", "efi_call"}, f"fb_page calls only gpu_rd32 and efi_call "
              f"{sorted(calls_in('fb_page'))}")
        fcallers = sorted({func_of(a) for a, t in reach if re.match(rf"(call|jmp) 0x{addr['fb_page']:x}\b", t)})
        vcallers = sorted({func_of(a) for a, t in reach if re.match(rf"(call|jmp) 0x{addr['m2_vram']:x}\b", t)})
        want_fb = ["eh_fb_page", "m2_vram"] if engine else ["m2_vram"]
        check(fcallers == want_fb and vcallers == ["m2_check", "m2_tables"],
              f"fb_page called only from {want_fb}, m2_vram only from m2_tables and m2_check {fcallers} {vcallers}")
        rpc = sorted(f for f in m2funcs if calls_in(f) & {"m_rpc", "m_alloc", "m_ctl"})
        check(rpc, f"M2 RPCs ride M1's m_rpc/m_alloc/m_ctl (W8 doorbell, probe_chk polls) {rpc}")
        m2fw = sorted({(f, t) for _, f, t, _ in sites if f in m2funcs})
        okfw = {"BootServices+248", "PciIo+72", "PciIo+80", "PciIo+88", "PciIo+96"}
        check(m2fw and all(t in okfw for _, t in m2fw),
              f"M2 functions call firmware only for Stall and PciIo Map/Unmap/AllocateBuffer/FreeBuffer {m2fw}")
        AFTER = AFTER + m2funcs
        # S9d: gsp_stuck (m_rpc timeout path, once per boot) only reads.
        seen, todo = set(), ["gsp_stuck"]
        while todo:
            f = todo.pop()
            if f not in seen:
                seen.add(f)
                todo += sorted(calls_in(f) - {"gpu_rd32", "gpu_wr32"})
        wr = sorted(f for f in seen if "gpu_wr32" in calls_in(f))
        check("gsp_stuck" in addr and "gsp_stuck" in calls_in("m_rpc") and not wr,
              f"gsp_stuck: called from m_rpc, no gpu_wr32 anywhere below it ({len(seen)} functions) {wr}")
        AFTER = AFTER + ["gsp_stuck"]
        # S9g: gsp_log_mark (every m_rpc send) reads host memory only: no calls, so no GPU access.
        check("gsp_log_mark" in addr and "gsp_log_mark" in calls_in("m_rpc") and not calls_in("gsp_log_mark"),
              f"gsp_log_mark: called from m_rpc, calls nothing {sorted(calls_in('gsp_log_mark'))}")
        AFTER = AFTER + ["gsp_log_mark"]
        # S9t: gr_regs (after the golden object in m2_run, and in gsp_stuck) only reads.
        seen, todo = set(), ["gr_regs"]
        while todo:
            f = todo.pop()
            if f not in seen:
                seen.add(f)
                todo += sorted(calls_in(f) - {"gpu_rd32", "gpu_wr32"})
        wr = sorted(f for f in seen if "gpu_wr32" in calls_in(f))
        gcallers = sorted({func_of(a) for a, t in reach
                           if "gr_regs" in addr and re.match(rf"(call|jmp) 0x{addr['gr_regs']:x}\b", t)})
        check("gr_regs" in addr and "gpu_rd32" in calls_in("gr_regs") and not wr
              and gcallers == ["gsp_stuck", "m2_run"],
              f"gr_regs: called from gsp_stuck and m2_run only, no gpu_wr32 anywhere below it {gcallers} {wr}")
        AFTER = AFTER + ["gr_regs"]
    check("probe_chk" in calls_in("b8_init_done") and "chk_statq" not in calls_in("b8_init_done"),
          "B8 polls through probe_chk (turn count, heartbeat)")
    polls = {"b10_unload": "probe_chk", "chk_unloaded": "probe_tick", "chk_halted": "probe_tick"}
    miss = [f for f, c in polls.items() if c not in calls_in(f)]
    check(not miss and "chk_statq" not in calls_in("b10_unload"), f"B10 polls count turns {miss}")
    lfuncs = sorted(k for k, v in addr.items() if (k.startswith("log_") or k.startswith("probe_")) and "." not in k
                    and addr["efi_call"] <= v < addr["allow_list"])
    rearm = sorted(f for f in AFTER + lfuncs if f in addr and "watchdog" in calls_in(f))
    check(not rearm, f"no 120 s watchdog re-arm after the marker {rearm}")
    bad = {f: sorted(calls_in(f) & GPU_PATHS) for f in lfuncs if calls_in(f) & GPU_PATHS}
    check(lfuncs and not bad, f"log functions {lfuncs} call no GPU path {bad}")
    fw_calls = sorted({(f, t) for _, f, t, _ in sites if f in lfuncs})
    check(fw_calls == [("log_exit", "ConIn+8"), ("log_wait", "ConIn+8"), ("probe_watchdog", "BootServices+256")],
          f"log functions call firmware only for SetWatchdogTimer and ReadKey {fw_calls}")
    con = sorted({f for _, f, t, _ in sites if t.startswith("ConOut")})
    check(set(con) <= {"entry", "status", "cls", "puts", "puts16"}, f"ConOut call sites only in {con}")
    check("mov edi, 0xb4" in before_call("log_b8_start", "probe_watchdog"), "watchdog 180 s at the B8 marker")
    check("add edi, 0xa0" in before_call("log_exit", "probe_watchdog", 4),
          "replay watchdog = outcome + 160 s, less the counted wait")
    check("add eax, 0x104" in [t for a, t in reach if func_of(a) == "log_exit"][:8],
          "reset at LOG_BASE_S 260 + 20 s * code")
if engine:
    # Firmware through the SNP driver gateway (drivers/net_snp/snp.inc ns_boot/ns_snp -> net_snp_efi).
    nglob = {addr["net_snp_bs"]: "BootServices", addr["net_snp"]: "SNP"}
    regsrc, ns = {}, []
    for a, t in reach:
        m = re.match(r"mov (rdi|rax), qword ptr \[rip \+ 0x[0-9a-f]+\] # 0x([0-9a-f]+)", t)
        if m:
            regsrc[m[1]] = nglob.get(int(m[2], 16), "?")
            continue
        m = re.match(r"mov rax, qword ptr \[(rdi|rax) \+ 0x([0-9a-f]+)\]", t)
        if m:
            regsrc["rax"] = f"{regsrc.get(m[1], '?')}+{int(m[2], 16)}"
            continue
        if re.match(rf"(call|jmp) 0x{addr['net_snp_efi']:x}\b", t):
            ns.append((hex(a), func_of(a), regsrc.get("rax", "?")))
    print("engine: net_snp_efi sites by object+slot (count):")
    for k, v in sorted(Counter(x[2] for x in ns).items()):
        print(f"  {v:3d} {k}")
    # FreePool, HandleProtocol, LocateDevicePath, LoadImage, StartImage, Stall, Connect/DisconnectController,
    # LocateHandleBuffer; SNP Start, Stop, Initialize, Shutdown, ReceiveFilters, GetStatus, Transmit, Receive.
    ok_ns = {"BootServices": {72, 152, 184, 200, 208, 248, 264, 272, 312}, "SNP": {8, 16, 24, 40, 48, 88, 96, 104}}
    # The NIC's own PciIo (a HandleProtocol result, not [pci_io]): Pci.Read and GetLocation in net_snp_pci_id.
    nic_pci = {("net_snp_pci_id", "?+48"), ("net_snp_pci_id", "?+112")}
    snp_funcs = set(re.findall(r"^([A-Za-z_]\w*):", (root / "drivers/net_snp/snp.inc").read_text(), re.M))
    bad_ns = [x for x in ns if x[1] not in snp_funcs or not ((x[1], x[2]) in nic_pci or ("+" in x[2]
              and int(x[2].split("+")[1]) in ok_ns.get(x[2].split("+")[0], set())))]
    check(ns and not bad_ns, f"engine: net_snp_efi only from drivers/net_snp/snp.inc, BootServices/SNP slots in its "
          f"allow-list, NIC PciIo Pci.Read/GetLocation only in net_snp_pci_id {bad_ns}")
    li = sorted({x[1] for x in ns if x[2] in ("BootServices+200", "BootServices+208")})
    check(li == ["net_snp_load_ipxe"], f"engine: LoadImage/StartImage only in net_snp_load_ipxe (iPXE NIC driver) {li}")
    # GPU access against the plain S9 image of the same source.
    with tempfile.NamedTemporaryFile(suffix=".efi") as f:
        f.write(plain_img)
        f.flush()
        pins = disasm(f.name)
    pfunc = make_func_of(plain_addr)
    preach = [(a, t) for a, t in pins if a < plain_addr["allow_list"]
              and not plain_addr["fw_names"] <= a < plain_addr["radix3_build"]]
    for tgt in ("gpu_wr32", "gpu_rd32"):
        e = Counter(x[1:] for x in gpu_sites(reach, addr, func_of, tgt))
        p = Counter(x[1:] for x in gpu_sites(preach, plain_addr, pfunc, tgt))
        check(e == p, f"engine: {tgt} call sites equal the plain S9 image's ({sum(p.values())}) {sorted((e - p).items())}")
    callers = lambda rch, ad, fo: Counter(fo(a) for a, t in rch if re.match(rf"(call|jmp) 0x{ad['m2_submit']:x}\b", t))
    extra = callers(reach, addr, func_of) - callers(preach, plain_addr, pfunc)
    check(set(extra) == {"eh_submit"}, f"engine: m2_submit (the only W12 writer) gains callers only in eh_submit {dict(extra)}")
    mem = lambda ss: Counter((f, t) for _, f, t, _ in ss if t in ("PciIo+16", "PciIo+24"))
    psites = efi_sites(preach, plain_addr, pfunc)
    check(mem(sites) == mem(psites), f"engine: PciIo Mem.Read/Mem.Write sites equal the plain S9 image's {sorted(mem(sites))}")
    # The engine blob (m3/ dense or m5/ qwen35-moe linked for bare metal).
    blob = (root / blob_bin).read_bytes()
    check(img.count(blob) == 1, f"engine: the image embeds {blob_bin} once ({len(blob)} bytes)")
    with tempfile.TemporaryDirectory() as btmp:
        repacked_path = Path(btmp) / "repacked.bin"
        rp = subprocess.run([sys.executable, str(root / "m3/m3_blob.py"), str(root / blob_elf), str(repacked_path)],
                            capture_output=True, text=True)
        repacked = repacked_path.read_bytes() if rp.returncode == 0 and repacked_path.exists() else None
    check(repacked == blob, f"engine: {blob_elf} repacks via m3/m3_blob.py byte-identical to {blob_bin} ({len(blob)} bytes)")
    _bi = ["--x86-asm-syntax=intel"] if ("LLVM" in subprocess.run(["objdump", "--version"], capture_output=True, text=True).stdout or "Apple" in subprocess.run(["objdump", "--version"], capture_output=True, text=True).stdout) else ["-M", "intel"]
    bdis = subprocess.run(["objdump", "-d", "-j", ".text", *_bi, str(root / blob_elf)],
                          capture_output=True, text=True).stdout
    btxt, bfn, prev = [], None, ""
    for line in bdis.splitlines():
        m = re.match(r"^[0-9a-f]+ <([^>]+)>:", line)
        if m:
            bfn = m[1].split(".")[0]
            continue
        m = re.match(r"^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2} )+\s*\t?(.*)$", line)
        if m:
            t = re.sub(r"\s+", " ", m[1].strip())
            btxt.append((bfn, prev, t))
            prev = t
    # shared/syscalls.asm sys_exit_group: hlt after the exit call, which bm_linux_syscall never returns from.
    dead_hlt = lambda f, pv, t: t == "hlt" and f == "sys_exit_group" and pv.startswith("call") and "bm_linux_syscall" in pv
    bbad = [(f, t) for f, pv, t in btxt if (re.match(r"^(syscall|sysenter|int\b|int3|into)", t) or pio.match(t)
                                            or priv.match(t)) and not dead_hlt(f, pv, t)]
    check(any(f == blob_entry for f, _, _ in btxt) and not bbad,
          f"engine: blob code ({blob_entry}, {len(btxt)} instructions) has no syscall, int, port I/O "
          f"or privileged instruction {bbad[:4]}")
print(f"{'PASS' if not fails else 'FAIL'}: S{step} fw {fw}{' probe' if probe else ''}, {len(fails)} failures")
sys.exit(1 if fails else 0)
