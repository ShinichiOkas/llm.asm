"""Rebuild every BM-B structure from the Clang ABI oracle and compare bytes.

usage: bmb_reference.py FW OGKM_TREE MEDIA_DIR TRANSCRIPT

FW          610 or 570 (selects drivers/nvidia_gb20x/bmb_version.inc values)
OGKM_TREE   open-gpu-kernel-modules at the firmware tag (layouts and enum values
            come from it through clang, cross-targeted to x86_64 Linux)
MEDIA_DIR   build/bmb-media-<FW>/BMB (the files the app loaded)
TRANSCRIPT  serial log of a BMB_SIM + BMB_DUMP run (tests/bmb_qemu.py)

The app prints DUMPV (device addresses and B0 facts) and DUMPB (structure
bytes). This script takes the addresses and facts as inputs, builds each
structure by field name from the oracle offsets, and compares every dumped byte.
Exit status 0 only if every region matches.
"""
import re
import struct
import subprocess
import sys
import tempfile
from functools import reduce
from operator import xor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import oracle as O  # noqa: E402  repo oracle: include list and Makefile flags

FIELDS = {
    "GspFwWprMeta": "magic revision sysmemAddrOfRadix3Elf sizeOfRadix3Elf sysmemAddrOfBootloader "
                    "sizeOfBootloader bootloaderCodeOffset bootloaderDataOffset bootloaderManifestOffset "
                    "sysmemAddrOfSignature sizeOfSignature nonWprHeapSize gspFwHeapSize frtsSize "
                    "vgaWorkspaceSize pmuReservedSize",
    "LibosMemoryRegionInitArgument": "id8 pa size kind loc",
    "GSP_ARGUMENTS_CACHED": "messageQueueInitArguments.sharedMemPhysAddr "
                            "messageQueueInitArguments.pageTableEntryCount "
                            "messageQueueInitArguments.cmdQueueOffset messageQueueInitArguments.statQueueOffset "
                            "bDmemStack",
    "GspSystemInfo": "gpuPhysAddr gpuPhysFbAddr gpuPhysInstAddr nvDomainBusDeviceFunc "
                     "notifyOpSharedSurfacePhysAddr maxUserVa pciConfigMirrorBase pciConfigMirrorSize "
                     "PCIDeviceID PCISubDeviceID PCIRevisionID bFlrSupported hypervisorType hostPageSize",
    "GSP_MSG_QUEUE_ELEMENT": "mctpHeader nvdmHeader checkSum seqNum",
    "rpc_message_header_v": "header_version signature length function rpc_result rpc_result_private sequence",
    "msgqTxHeader": "version size msgSize msgCount writePtr flags rxHdrOff entryOff",
    "GSP_FMC_BOOT_PARAMS": "bootGspRmParams.target bootGspRmParams.gspRmDescSize "
                           "bootGspRmParams.gspRmDescOffset bootGspRmParams.bIsGspRmBoot "
                           "gspRmParams.target gspRmParams.bootArgsOffset",
    "RM_RISCV_UCODE_DESC": "appVersion manifestOffset monitorDataOffset monitorCodeOffset",
    "NVDM_PAYLOAD_COT": "version size gspFmcSysmemOffset frtsSysmemOffset frtsSysmemSize "
                        "frtsVidmemOffset frtsVidmemSize hash384 publicKey signature gspBootArgsSysmemOffset",
    "PACKED_REGISTRY_TABLE": "size numEntries",
    "PACKED_REGISTRY_ENTRY": "nameOffset type data length",
}
OPTIONAL = {  # present in 610 only (570 builds send no SET_SYSTEM_INFO)
    "GspSystemInfo": "clPdbProperties pcieConfigReg.linkCap pf0DeviceControl2Reg",
    "GSP_ARGUMENTS_CACHED": "messageQueueInitArguments.queueElementHdrSize "
                            "messageQueueInitArguments.queueElementSizeMin "
                            "messageQueueInitArguments.queueElementSizeMax "
                            "messageQueueInitArguments.queueHeaderAlign "
                            "messageQueueInitArguments.queueElementAlign rmStateMonitorBufferArgs",
}
CONSTANTS = {  # name: C expression; the message-queue values are message_queue_cpu.c:82-91
    "GSP_DMA_TARGET_COHERENT_SYSTEM": "GSP_DMA_TARGET_COHERENT_SYSTEM",
    "LIBOS_MEMORY_REGION_CONTIGUOUS": "LIBOS_MEMORY_REGION_CONTIGUOUS",
    "LIBOS_MEMORY_REGION_LOC_SYSMEM": "LIBOS_MEMORY_REGION_LOC_SYSMEM",
    "OS_HYPERVISOR_UNKNOWN": "OS_HYPERVISOR_UNKNOWN",
    "REGISTRY_TABLE_ENTRY_TYPE_DWORD": "REGISTRY_TABLE_ENTRY_TYPE_DWORD",
    "QUEUE_HDR": "__builtin_offsetof(GSP_MSG_QUEUE_ELEMENT, payload)",
    "QUEUE_MIN": "RM_PAGE_SIZE",
    "QUEUE_MAX": "RM_PAGE_SIZE * 16",
    "QUEUE_ELEMENT_ALIGN": "RM_PAGE_SHIFT",
    "NV_VGPU_MSG_FUNCTION_SET_SYSTEM_INFO": "NV_VGPU_MSG_FUNCTION_GSP_SET_SYSTEM_INFO",
    "NV_VGPU_MSG_FUNCTION_SET_REGISTRY": "NV_VGPU_MSG_FUNCTION_SET_REGISTRY",
}
EXTRA_INC = ('#include "rmRiscvUcode.h"\n#include "gsp/gspifpub.h"\n'
             '#include "gpu/fsp/kern_fsp_cot_payload.h"\n#include "nvos.h"\n#include "nv-hypervisor.h"\n')


def compile_unit(root, labels, values, extra):
    nv = root / "src/nvidia"
    flags = ["-target", "x86_64-unknown-linux-gnu", "-ffreestanding", "-w", "-include",
             str(root / "src/common/sdk/nvidia/inc/cpuopsys.h"), "-I" + str(root / "kernel-open/nvidia-uvm")]
    for line in (nv / "Makefile").read_text().splitlines():
        m = re.fullmatch(r"CFLAGS \+= -I (\S+)", line)
        if m and "$(MBEDTLS_VERSION)" not in line:
            flags.append("-I" + str(nv / m[1].replace("$(SRC_COMMON)", "../common")))
        m = re.fullmatch(r"CFLAGS \+= (-D[A-Za-z_][\w=]*)", line)
        if m:
            flags.append(m[1])
    unit = extra + '\n__attribute__((section(".oracle"))) const unsigned long long layout[] = {\n' + \
        ",\n".join(values) + "\n};\n"
    with tempfile.TemporaryDirectory() as tmp:
        obj = Path(tmp) / "layout.o"
        r = subprocess.run(["clang", *flags, "-O2", "-x", "c", "-", "-c", "-o", str(obj)],
                           input=unit, text=True, capture_output=True)
        if r.returncode:
            return None, r.stderr[-2000:]
        b = obj.read_bytes()
    shoff, = struct.unpack_from("<Q", b, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", b, 0x3a)
    secs = [struct.unpack_from("<IIQQQQ", b, shoff + i * shentsize) for i in range(shnum)]
    stro = secs[shstrndx][4]
    for name, _t, _f, _a, off, size in secs:
        if b[stro + name:b.index(b"\0", stro + name)] == b".oracle":
            nums = [v[0] for v in struct.iter_unpack("<Q", b[off:off + size])]
            return dict(zip(labels, zip(nums[0::2], nums[1::2]))), None
    return None, "no .oracle section"


# Only the CMDQ pre-fill (610) needs these; a 570 tree may lack or reshape them.
PREFILL = {"GspSystemInfo", "GSP_MSG_QUEUE_ELEMENT", "rpc_message_header_v", "PACKED_REGISTRY_TABLE",
           "PACKED_REGISTRY_ENTRY", "OS_HYPERVISOR_UNKNOWN", "REGISTRY_TABLE_ENTRY_TYPE_DWORD", "QUEUE_HDR",
           "NV_VGPU_MSG_FUNCTION_SET_SYSTEM_INFO", "NV_VGPU_MSG_FUNCTION_SET_REGISTRY"}


def oracle_layout(root, prefill):
    includes = O.INCLUDES
    for _ in range(10):  # drop includes this tree lacks, as the design's oracle run did
        lay, err = compile_unit(root, ["x"], ["0", "0"], includes + EXTRA_INC)
        m = re.search(r"fatal error: '([^']+)' file not found", err or "")
        if not m:
            break
        includes = "\n".join(l for l in includes.splitlines() if m[1] not in l) + "\n"
    if lay is None:
        sys.exit("oracle compile failed:\n" + err)
    out = {}
    for typ, fl in FIELDS.items():
        groups = [fl] + ([OPTIONAL[typ]] if typ in OPTIONAL else [])
        for g in groups:
            labels, values = [typ], [f"sizeof({typ})", "0"]
            for f in g.split():
                labels.append(typ + "." + f)
                values += [f"__builtin_offsetof({typ},{f})", f"sizeof((({typ} *)0)->{f})"]
            lay, err = compile_unit(root, labels, values, includes + EXTRA_INC)
            if lay is None:
                if g is fl and (prefill or typ not in PREFILL):
                    sys.exit(f"oracle: {typ}: {err}")
                continue
            out.update(lay)
    for name, expr in CONSTANTS.items():
        lay, err = compile_unit(root, [name], [f"(unsigned long long)({expr})", "0"], includes + EXTRA_INC)
        if lay is None:
            if prefill or name not in PREFILL:
                sys.exit(f"oracle: constant {name} ({expr}): {err}")
            continue
        out[name] = lay[name][0]
    return out


def version_table(fw):
    text = Path(__file__).parent.parent.joinpath("drivers/nvidia_gb20x/bmb_version.inc").read_text()
    vals, active = {}, True
    for line in text.splitlines():
        if line.startswith("%if BMB_FW == "):
            active = line.split()[-1] == str(fw)
        elif line.startswith("%elif BMB_FW == "):
            active = line.split()[-1] == str(fw)
        elif line.startswith("%else") or line.startswith("%endif"):
            active = True
        m = re.match(r"%define (\w+) (\S+)", line)
        if m and active and m[1] not in vals:
            v = m[2]
            vals[m[1]] = int(v, 0) if re.fullmatch(r"0x[0-9a-fA-F]+|\d+", v) else v
    return vals


def elf_section(b, name):
    shoff, = struct.unpack_from("<Q", b, 40)
    shnum, shstrndx = struct.unpack_from("<HH", b, 60)
    sh = [struct.unpack_from("<IIQQQQIIQQ", b, shoff + 64 * i) for i in range(shnum)]
    stro = sh[shstrndx][4]
    for s in sh:
        if b[stro + s[0]:b.index(b"\0", stro + s[0])] == name.encode():
            return s[4], s[5]
    raise KeyError(name)


def parse(transcript):
    text = re.sub(rb"\x1b\[[0-9;?]*[A-Za-z]", b"\n", Path(transcript).read_bytes()).decode("latin-1")
    vals, regions = {}, {}
    for line in text.replace("\r", "").splitlines():
        m = re.fullmatch(r"DUMPV (\S+) ([0-9A-F]{16})", line.strip())
        if m:
            vals[m[1]] = int(m[2], 16)
        m = re.fullmatch(r"DUMPB (\S+) ([0-9A-F]{4}) ([0-9A-F]+)", line.strip())
        if m:
            r = regions.setdefault(m[1], bytearray())
            assert int(m[2], 16) == len(r), f"{m[1]} out of order"
            r += bytes.fromhex(m[3])
    assert "DUMPEND" in text, "transcript has no DUMPEND"
    return vals, regions


class Builder:
    def __init__(self, lay, typ):
        self.lay, self.typ = lay, typ
        self.buf = bytearray(lay[typ][0])

    def set(self, field, value):
        off, size = self.lay[f"{self.typ}.{field}"]
        data = value if isinstance(value, (bytes, bytearray)) else value.to_bytes(size, "little")
        assert len(data) <= size, (field, len(data), size)
        self.buf[off:off + len(data)] = data
        return self

    def has(self, field):
        return f"{self.typ}.{field}" in self.lay


def main():
    fw, root, media, transcript = int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    V = version_table(fw)
    lay = oracle_layout(root, V["QUEUE_PREFILL"])
    vals, regions = parse(transcript)
    D = [vals[f"D{i}"] for i in range(10)]
    elf = (media / "GSP.ELF").read_bytes()
    img_off, img_size = elf_section(elf, ".fwimage")
    sig_off, sig_size = elf_section(elf, ".fwsignature_gb20x")
    rmboot = (media / "RMBOOT.BIN").read_bytes()
    rmdesc = (media / "RMDESC.BIN").read_bytes()
    desc = {f: struct.unpack_from("<I", rmdesc, lay[f"RM_RISCV_UCODE_DESC.{f}"][0])[0]
            for f in ("appVersion", "manifestOffset", "monitorDataOffset", "monitorCodeOffset")}
    frames = (img_size + 4095) // 4096
    leaves = (frames + 511) // 512
    coherent = lay["GSP_DMA_TARGET_COHERENT_SYSTEM"]
    expect = {}

    w = Builder(lay, "GspFwWprMeta")
    w.set("magic", 0xdc3aae21371a60b3).set("revision", 1).set("sysmemAddrOfRadix3Elf", D[4])
    w.set("sizeOfRadix3Elf", img_size).set("sysmemAddrOfBootloader", D[6]).set("sizeOfBootloader", len(rmboot))
    w.set("bootloaderCodeOffset", desc["monitorCodeOffset"]).set("bootloaderDataOffset", desc["monitorDataOffset"])
    w.set("bootloaderManifestOffset", desc["manifestOffset"]).set("sysmemAddrOfSignature", D[5])
    w.set("sizeOfSignature", sig_size).set("nonWprHeapSize", V["NONWPR_HEAP"]).set("gspFwHeapSize", V["GSP_FW_HEAP"])
    w.set("frtsSize", V["FRTS_BYTES"]).set("vgaWorkspaceSize", V["VGA_WORKSPACE"])
    w.set("pmuReservedSize", V["PMU_RESERVED"])
    expect["WPRMETA"] = w.buf

    f = Builder(lay, "GSP_FMC_BOOT_PARAMS")
    f.set("bootGspRmParams.target", coherent).set("bootGspRmParams.gspRmDescSize", lay["GspFwWprMeta"][0])
    f.set("bootGspRmParams.gspRmDescOffset", D[2]).set("bootGspRmParams.bIsGspRmBoot", 1)
    f.set("gspRmParams.target", coherent).set("gspRmParams.bootArgsOffset", D[7])
    expect["FMCPARAMS"] = f.buf

    a = Builder(lay, "GSP_ARGUMENTS_CACHED")
    a.set("messageQueueInitArguments.sharedMemPhysAddr", D[9])
    a.set("messageQueueInitArguments.pageTableEntryCount", 129)
    a.set("messageQueueInitArguments.cmdQueueOffset", 0x1000)
    a.set("messageQueueInitArguments.statQueueOffset", 0x41000)
    a.set("bDmemStack", 1)
    if a.has("messageQueueInitArguments.queueElementHdrSize") and "QUEUE_HDR" in lay:
        a.set("messageQueueInitArguments.queueElementHdrSize", lay["QUEUE_HDR"])
        a.set("messageQueueInitArguments.queueElementSizeMin", lay["QUEUE_MIN"])
        a.set("messageQueueInitArguments.queueElementSizeMax", lay["QUEUE_MAX"])
        a.set("messageQueueInitArguments.queueHeaderAlign", 4)
        a.set("messageQueueInitArguments.queueElementAlign", lay["QUEUE_ELEMENT_ALIGN"])
    if a.has("rmStateMonitorBufferArgs"):
        a.set("rmStateMonitorBufferArgs", struct.pack("<QQ", D[7] + 195 * 4096, 4096))
    expect["RMARGS"] = a.buf

    logs = [("LOGINIT", 1, 16), ("LOGINTR", 17, 64), ("LOGRM", 81, 64), ("LOGMNOC", 145, 16),
            ("LOGDBG", 161, 16), ("LOGROOT", 177, 1), ("LOGRMON", 178, 1), ("LOGKRNL", 179, 16)]
    args = bytearray()
    kind, loc = lay["LIBOS_MEMORY_REGION_CONTIGUOUS"], lay["LIBOS_MEMORY_REGION_LOC_SYSMEM"]
    for tag, first, pages in logs + [("RMARGS", None, 1)]:
        r = Builder(lay, "LibosMemoryRegionInitArgument")
        pa = D[7] + first * 4096 if first is not None else D[8]
        r.set("id8", int.from_bytes(tag.encode(), "big")).set("pa", pa).set("size", pages * 4096)
        r.set("kind", kind).set("loc", loc)
        args += r.buf
    expect["LIBOSARGS"] = args
    for i, (tag, first, pages) in enumerate(logs):
        pa = D[7] + first * 4096
        expect[f"LOG{i}"] = struct.pack("<3Q", 0, pa, pa + 4096 if pages > 1 else 0)
        expect[f"END{i}"] = struct.pack("<Q", pa + (pages - 1) * 4096)

    expect["RADIXROOT"] = struct.pack("<2Q", D[4] + 4096, 0)
    expect["RADIXMID"] = b"".join(struct.pack("<Q", D[4] + 8192 + i * 4096) for i in range(leaves))
    expect["RADIXLEAF0"] = struct.pack("<2Q", D[3] + 4096, D[3] + 8192)
    expect["RADIXLAST"] = struct.pack("<Q", D[3] + 4096 * frames)
    expect["SIG"] = elf[sig_off:sig_off + 32]
    expect["QPTE"] = struct.pack("<2Q", D[9], D[9] + 4096)
    expect["QPTELAST"] = struct.pack("<Q", D[9] + 128 * 4096)

    prefill = V["QUEUE_PREFILL"]
    t = Builder(lay, "msgqTxHeader")
    t.set("version", 0).set("size", 0x40000).set("msgSize", 4096).set("msgCount", 63)
    t.set("writePtr", 2 if prefill else 0).set("flags", 1).set("rxHdrOff", 32).set("entryOff", 4096)
    expect["CMDQHDR"] = bytes(t.buf) + bytes(32)

    def wire(body, func, seq):
        e = Builder(lay, "GSP_MSG_QUEUE_ELEMENT")
        e.set("mctpHeader", 0xc0000001).set("nvdmHeader", 0x2510de7e).set("seqNum", seq)
        h = Builder(lay, "rpc_message_header_v")
        h.set("header_version", 0x03000000).set("signature", 0x43505256).set("length", len(h.buf) + len(body))
        h.set("function", func).set("rpc_result", 0xffffffff).set("rpc_result_private", 0xffffffff).set("sequence", seq)
        data = bytearray(e.buf + h.buf + body)
        data += bytes(-len(data) % 8)
        struct.pack_into("<I", data, lay["GSP_MSG_QUEUE_ELEMENT.checkSum"][0],
                         reduce(xor, (v[0] for v in struct.iter_unpack("<I", data)), 0))
        return bytes(data)

    if prefill:
        s = Builder(lay, "GspSystemInfo")
        s.set("gpuPhysAddr", vals["BAR0"]).set("gpuPhysFbAddr", vals["BAR1"]).set("gpuPhysInstAddr", vals["BAR2"])
        s.set("nvDomainBusDeviceFunc", vals["SEG"] << 32 | vals["BUS"] << 8 | vals["DEV"])
        s.set("notifyOpSharedSurfacePhysAddr", D[7] + 196 * 4096).set("maxUserVa", 0x7ffffffff000)
        s.set("pciConfigMirrorBase", 0x92000).set("pciConfigMirrorSize", 0x1000)
        s.set("PCIDeviceID", vals["CFGID"]).set("PCISubDeviceID", vals["CFGSUB"])
        s.set("PCIRevisionID", vals["CFGCLASS"] & 0xff).set("bFlrSupported", 1)
        s.set("hypervisorType", lay["OS_HYPERVISOR_UNKNOWN"]).set("hostPageSize", 4096)
        s.set("clPdbProperties", 1).set("pcieConfigReg.linkCap", vals["LINKCAP"])
        s.set("pf0DeviceControl2Reg", vals["DEVCTL2"])
        regs = [("RMSecBusResetEnable", 1), ("RMForcePcieConfigSave", 1), ("RMDevidCheckIgnore", 1)]
        head = lay["PACKED_REGISTRY_TABLE"][0]
        esz = lay["PACKED_REGISTRY_ENTRY"][0]
        names = b"".join(n.encode() + b"\0" for n, _ in regs)
        table = bytearray(head + esz * len(regs)) + names
        tb = Builder(lay, "PACKED_REGISTRY_TABLE")
        tb.buf = table
        tb.set("size", len(table)).set("numEntries", len(regs))
        noff = head + esz * len(regs)
        for i, (n, v) in enumerate(regs):
            e = Builder(lay, "PACKED_REGISTRY_ENTRY")
            e.set("nameOffset", noff).set("type", lay["REGISTRY_TABLE_ENTRY_TYPE_DWORD"]).set("data", v).set("length", 4)
            table[head + i * esz:head + (i + 1) * esz] = e.buf
            noff += len(n) + 1
        fn_sys, fn_reg = lay["NV_VGPU_MSG_FUNCTION_SET_SYSTEM_INFO"], lay["NV_VGPU_MSG_FUNCTION_SET_REGISTRY"]
        m0, m1 = wire(bytes(s.buf), fn_sys, 0), wire(bytes(table), fn_reg, 1)
        expect["CMDQ0"] = (m0 + bytes(1024))[:1024]
        expect["CMDQ1"] = (m1 + bytes(256))[:256]

    c = Builder(lay, "NVDM_PAYLOAD_COT")
    c.set("version", V["COT_VERSION"]).set("size", lay["NVDM_PAYLOAD_COT"][0]).set("gspFmcSysmemOffset", D[0])
    c.set("frtsVidmemOffset", V["FRTS_VIDMEM_OFFSET"]).set("frtsVidmemSize", V["FRTS_BYTES"])
    c.set("hash384", (media / "FMCHASH.BIN").read_bytes()).set("publicKey", (media / "FMCPKEY.BIN").read_bytes())
    c.set("signature", (media / "FMCSIG.BIN").read_bytes()).set("gspBootArgsSysmemOffset", D[1])
    # MCTP SOM|EOM, NVDM type 0x14 (COT), vendor 0x10de, MCTP type 0x7e (09-bmb-design 1.3).
    expect["COT"] = struct.pack("<II", 0xc0000000, 0x14 << 24 | 0x10de << 8 | 0x7e) + bytes(c.buf)

    fails = 0
    checks = {
        "fwimage": (img_size == V["FWIMAGE_BYTES"] and img_off == V["FWIMAGE_OFF"], f"{img_off:#x}+{img_size}"),
        "rmboot": (len(rmboot) == V["RMBOOT_BYTES"], len(rmboot)),
        "rmdesc": (len(rmdesc) == lay["RM_RISCV_UCODE_DESC"][0] == V["RMDESC_BYTES"], len(rmdesc)),
        "fmcparams": (lay["GSP_FMC_BOOT_PARAMS"][0] == V["FMC_PARAMS_BYTES"], lay["GSP_FMC_BOOT_PARAMS"][0]),
        "rmargs": (lay["GSP_ARGUMENTS_CACHED"][0] == V["RMARGS_BYTES"], lay["GSP_ARGUMENTS_CACHED"][0]),
        "appVersion": (desc["appVersion"] == 0, desc["appVersion"]),
        "cot size": (lay["NVDM_PAYLOAD_COT"][0] == 860, lay["NVDM_PAYLOAD_COT"][0]),
    }
    for name, (ok, shown) in checks.items():
        print(f"{'PASS' if ok else 'FAIL'} version table {name}: {shown}")
        fails += not ok
    for name, exp in expect.items():
        got = regions.get(name)
        if got is None:
            print(f"FAIL {name}: not in transcript")
            fails += 1
            continue
        if bytes(got) == bytes(exp[:len(got)]) and len(got) == len(exp):
            print(f"PASS {name}: {len(got)} bytes")
        else:
            n = min(len(got), len(exp))
            bad = next((i for i in range(n) if got[i] != exp[i]), n)
            print(f"FAIL {name}: first difference at {bad:#x} (got {bytes(got[bad:bad+8]).hex()} "
                  f"want {bytes(exp[bad:bad+8]).hex()}), lengths {len(got)}/{len(exp)}")
            fails += 1
    extra = sorted(set(regions) - set(expect))
    if extra:
        print("FAIL regions without a reference:", extra)
        fails += 1
    print(f"{'PASS' if not fails else 'FAIL'}: {len(expect)} regions, {fails} failures, fw {fw}")
    sys.exit(1 if fails else 0)


main()
