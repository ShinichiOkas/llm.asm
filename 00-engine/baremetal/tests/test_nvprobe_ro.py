"""Build-time read-only contract check for build/nvprobe/BOOTX64.EFI.

Re-assembles tests/nvprobe.asm with a NASM symbol map (verifying byte-identity
against the built image under the same flags), disassembles .text, and fails if
any forbidden UEFI protocol member (PciIo Mem.Write, Io.Read/Write, Pci.Write,
CopyMem, Attributes, SetBarAttributes), port I/O, privileged instruction, extra
indirect call/jump, or storage protocol GUID appears in the image.
"""
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

BASE = 0x180000000
FORBIDDEN_GUIDS = {
    "EFI_BLOCK_IO_PROTOCOL": bytes.fromhex("215b4e965964d2118e3900a0c969723b"),
    "EFI_DISK_IO_PROTOCOL": bytes.fromhex("89f334ce14bad2118e3900a0c969723b"),
    "EFI_SIMPLE_FILE_SYSTEM_PROTOCOL": bytes.fromhex("225b4e965964d2118e3900a0c969723b"),
    "EFI_GLOBAL_VARIABLE": bytes.fromhex("61df4e8bfa95d211938a00a0c969723b"),
}
ALLOWED_SLOTS = {
    "BootServices": {72, 80, 88, 96, 112, 152, 248, 312},  # FreePool, CreateEvent, SetTimer, WaitForEvent, CloseEvent, HandleProtocol, Stall, LocateHandleBuffer
    "PciIo": {16, 48, 112, 128},               # Mem.Read, Pci.Read, GetLocation, GetBarAttributes ONLY
    "ConOut": {8, 48},                         # OutputString, ClearScreen
    "ConIn": {8},                              # ReadKeyStroke
}


def disasm(path):
    ov = subprocess.run(["objdump", "--version"], capture_output=True, text=True).stdout
    llvm = "LLVM" in ov or "Apple" in ov
    intel = ["--x86-asm-syntax=intel"] if llvm else ["-M", "intel"]
    dis = subprocess.run(["objdump", "-d", *intel, str(path)], capture_output=True, text=True).stdout
    out = []
    for line in dis.splitlines():
        m = re.match(r"\s*([0-9a-f]+):\s+(?:[0-9a-f]{2} )+\s*\t?(.*)$", line)
        if m:
            t = re.sub(r"\s+", " ", m[2].strip())
            if not llvm:
                t = re.sub(r"\b(BYTE|WORD|DWORD|QWORD|XMMWORD|YMMWORD) PTR\b", lambda k: k[0].lower(), t)
                t = re.sub(r",(?=\S)", ", ", t)
                t = re.sub(r"([+-])(?=0x)", r" \1 ", t)
                t = re.sub(r"\s*<[^>]+>$", "", t)
                t = re.sub(r"^(call|jmp|je|jne|ja|jb|jae|jbe|jg|jl|jge|jle|js|jns) ([0-9a-f]{6,})$", r"\1 0x\2", t)
            out.append((int(m[1], 16), t))
    return out


def main():
    efi = Path(sys.argv[1]).resolve()
    extra_flags = sys.argv[2].split() if len(sys.argv) > 2 and sys.argv[2].strip() else []
    root = Path(__file__).resolve().parent.parent
    img = efi.read_bytes()
    fails = []

    def check(ok, msg):
        print(("PASS " if ok else "FAIL ") + msg)
        if not ok:
            fails.append(msg)

    with tempfile.TemporaryDirectory() as tmp:
        out, mapf = Path(tmp) / "m.efi", Path(tmp) / "m.map"
        src = (root / "tests/nvprobe.asm").read_text()
        wrapped = Path(tmp) / "nvprobe_map.asm"
        wrapped.write_text(f"[map symbols {mapf}]\n" + src)
        r = subprocess.run(
            ["nasm", "-Werror", "-I", str(root) + "/", *extra_flags, "-f", "bin", str(wrapped), "-o", str(out)],
            cwd=root, capture_output=True, text=True
        )
        check(r.returncode == 0 and out.read_bytes() == img, "image re-assembles byte-identical with symbol map")
        addr = {}
        if r.returncode == 0:
            for line in mapf.read_text().split("-- Symbols")[1].splitlines():
                m = re.fullmatch(r"\s*([0-9A-F]+)\s+([0-9A-F]+)\s+(\S+)", line)
                if m:
                    addr[m[3]] = BASE + int(m[1], 16)

    ins = disasm(efi)
    code_end = min(v for k, v in addr.items() if k in ("pci_io_guid", "reg_table", "reloc_page"))
    reach = [(a, t) for a, t in ins if addr["efi_call"] <= a < code_end]
    check(len(reach) > 100, f"disassembled {len(reach)} reachable instructions")

    pio = re.compile(r"^(in|out|insb|insw|insd|outsb|outsw|outsd)\b")
    priv = re.compile(r"^(cli|sti|hlt|wrmsr|rdmsr|int|int3|into|lgdt|lidt|lldt|ltr|invlpg|wbinvd|invd|clts|sysret|iretq?|swapgs|"
                      r"xsetbv|rdpmc|wrfsbase|wrgsbase)\b|^mov (cr|dr)[0-9]")
    bad_pio = [(hex(a), t) for a, t in reach if pio.match(t)]
    bad_priv = [(hex(a), t) for a, t in reach if priv.match(t)]
    check(not bad_pio, f"no port I/O instructions {bad_pio[:4]}")
    check(not bad_priv, f"no privileged instructions {bad_priv[:4]}")

    ind_calls = [(hex(a), t) for a, t in reach if re.match(r"^(call|jmp) (r\w+|qword ptr)", t)]
    check(len(ind_calls) == 1 and ind_calls[0][1] == "call rax" and addr["efi_call"] <= int(ind_calls[0][0], 16) < addr["entry"],
          f"single indirect call inside efi_call only: {ind_calls}")

    glob = {addr[k]: n for k, n in [("bs", "BootServices"), ("pci_io", "PciIo"), ("con_out", "ConOut"), ("con_in", "ConIn")] if k in addr}
    regsrc, sites = {}, []
    for a, t in reach:
        m = re.match(r"mov (rdi|rax), qword ptr \[rip \+ 0x[0-9a-f]+\] # 0x([0-9a-f]+)", t)
        if m:
            regsrc[m[1]] = glob.get(int(m[2], 16), "?" + m[2])
            continue
        m = re.match(r"mov rax, qword ptr \[(rdi|rax) \+ 0x([0-9a-f]+)\]", t)
        if m:
            regsrc["rax"] = f"{regsrc.get(m[1], '?')}+{int(m[2], 16)}"
            continue
        if re.match(rf"(call|jmp) 0x{addr['efi_call']:x}\b", t):
            sites.append((hex(a), regsrc.get("rax", "?")))

    counts = Counter(s[1] for s in sites)
    bad_sites = [(a, s) for a, s in sites if "+" not in s or s.split("+")[0] not in ALLOWED_SLOTS
                 or int(s.split("+")[1]) not in ALLOWED_SLOTS[s.split("+")[0]]]
    check(len(sites) >= 8 and not bad_sites, f"all efi_call sites within strict read-only allow-list: {dict(sorted(counts.items()))} bad={bad_sites}")

    for name, guid in FORBIDDEN_GUIDS.items():
        check(guid not in img, f"{name} absent")

    print(f"{'PASS' if not fails else 'FAIL'}: nvprobe read-only audit, {len(fails)} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
