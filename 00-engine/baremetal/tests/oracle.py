"""Ask Clang and the actual R610 headers for host ABI field offsets and sizes."""
import ctypes
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess

FIELDS = {
    "GspFwWprMeta": """magic revision sysmemAddrOfRadix3Elf sizeOfRadix3Elf sysmemAddrOfBootloader
        sizeOfBootloader bootloaderCodeOffset bootloaderDataOffset bootloaderManifestOffset
        sysmemAddrOfSignature sizeOfSignature gspFwRsvdStart nonWprHeapOffset nonWprHeapSize
        gspFwWprStart gspFwHeapOffset gspFwHeapSize gspFwOffset bootBinOffset frtsOffset
        frtsSize gspFwWprEnd fbSize vgaWorkspaceOffset vgaWorkspaceSize bootCount
        gspFwHeapVfPartitionCount flags pmuReservedSize verified""",
    "LibosMemoryRegionInitArgument": "id8 pa size kind loc",
    "GSP_ARGUMENTS_CACHED": """messageQueueInitArguments.sharedMemPhysAddr
        messageQueueInitArguments.pageTableEntryCount messageQueueInitArguments.cmdQueueOffset
        messageQueueInitArguments.statQueueOffset messageQueueInitArguments.queueElementHdrSize
        messageQueueInitArguments.queueElementSizeMin messageQueueInitArguments.queueElementSizeMax
        messageQueueInitArguments.queueHeaderAlign messageQueueInitArguments.queueElementAlign
        srInitArguments gpuInstance bDmemStack profilerArgs sysmemHeapArgs rmStateMonitorBufferArgs bindataArgs""",
    "GspSystemInfo": """gpuPhysAddr gpuPhysFbAddr gpuPhysInstAddr gpuPhysIoAddr nvDomainBusDeviceFunc
        simAccessBufPhysAddr notifyOpSharedSurfacePhysAddr pcieAtomicsOpMask consoleMemSize maxUserVa
        pciConfigMirrorBase pciConfigMirrorSize PCIDeviceID PCISubDeviceID PCIRevisionID bGpuBehindBridge
        bFlrSupported bIsPrimary bIsPassthru hypervisorType hostPageSize acpiMethodData""",
    "GspStaticConfigInfo": """fbRegionInfoParams.numFBRegions fbRegionInfoParams.fbRegion fb_length
        bar1PdeBase bar2PdeBase hInternalClient hInternalDevice hInternalSubdevice fwWprLayoutOffset""",
    "NV2080_CTRL_CMD_FB_GET_FB_REGION_FB_REGION_INFO": "base limit reserved performance supportCompressed supportISO bProtected blackList regionTag",
    "NV_CHANNEL_ALLOC_PARAMS": """hObjectError hObjectBuffer gpFifoOffset gpFifoEntries flags hContextShare
        hVASpace hHandleVASpace hUserdMemory userdOffset engineType cid subDeviceId hObjectEccError
        instanceMem userdMem ramfcMem mthdbufMem hPhysChannelGroup internalFlags errorNotifierMem
        eccErrorNotifierMem ProcessID SubProcessID encryptIv decryptIv hmacNonce tpcConfigID""",
    "NV_MEMORY_DESC_PARAMS": "base size addressSpace cacheAttrib",
    "rpc_gsp_rm_alloc_v": "hClient hParent hObject hClass status paramsSize flags reserved",
    "rpc_gsp_rm_control_v": "hClient hObject cmd status paramsSize rmapiRpcFlags rmctrlFlags rmctrlAccessRight reserved0",
    "NV2080_CTRL_INTERNAL_PERF_BOOST_SET_PARAMS_2X": "flags duration",
    "rpc_set_page_directory_v": "hClient hDevice pasid params.physAddress params.numEntries params.flags params.hVASpace params.chId params.subDeviceId params.pasid",
    "GspLoadExecHsBinaryParams": "imemPhysAddr dmemPhysAddr reserved64 ucodeImemVA ucodeImemPA ucodeImemSize ucodeDmemVA ucodeDmemPA ucodeDmemSize hsSigDmemAddr engineIdMask ucodeId reserved32",
    "GSP_MSG_QUEUE_ELEMENT": "mctpHeader nvdmHeader checkSum seqNum",
    "rpc_message_header_v": "header_version signature length function rpc_result rpc_result_private sequence u",
    "msgqTxHeader": "version size msgSize msgCount writePtr flags rxHdrOff entryOff",
    "msgqRxHeader": "readPtr",
    "FALCON_APPLICATION_INTERFACE_HEADER_V1": "version headerSize entrySize entryCount",
    "FALCON_APPLICATION_INTERFACE_ENTRY_V1": "id dmemOffset",
    "FALCON_APPLICATION_INTERFACE_DMEM_MAPPER_V3": "version size cmd_in_buffer_offset cmd_in_buffer_size init_cmd",
    "FWSECLIC_READ_VBIOS_DESC": "version size gfwImageOffset gfwImageSize flags",
    "FWSECLIC_FRTS_REGION_DESC": "version size frtsRegionOffset4K frtsRegionSize frtsRegionMediaType",
    "FWSECLIC_FRTS_CMD": "readVbiosDesc frtsRegionDesc",
}

INCLUDES = """
#include "core/core.h"
#include "core/thread_state.h"
#include "os/os.h"
#include "vgpu/rpc_headers.h"
#include "gpu/mem_mgr/virt_mem_allocator_common.h"
#define RPC_STRUCTURES
#define RPC_GENERIC_UNION
#include "g_rpc-structures.h"
#undef RPC_STRUCTURES
#undef RPC_GENERIC_UNION
#define RPC_MESSAGE_STRUCTURES
#define RPC_MESSAGE_GENERIC_UNION
#include "g_rpc-message-header.h"
#include "gpu/gsp/message_queue.h"
#include "gpu/gsp/message_queue_priv.h"
#include "msgq/msgq_priv.h"
#include "mctp_format.h"
#include "nvdm_format.h"
#include "gpu/gsp/gsp_static_config.h"
#include "gpu/gsp/gsp_init_args.h"
#include "gsp_fw_wpr_meta.h"
#include "rmgspseq.h"
#include "libos_init_args.h"
#include "alloc/alloc_channel.h"
#include "hwref/turing/tu102/dev_mmu.h"
"""

def oracle(source):
    compiler = os.getenv("CLANG") or shutil.which("clang-19") or "clang"
    root = Path(source).resolve()
    nv = root / "src/nvidia"
    flags = ["-ffreestanding", "-w", "-include", str(root / "src/common/sdk/nvidia/inc/cpuopsys.h"),
             "-I" + str(root / "kernel-open/nvidia-uvm")]
    for line in (nv / "Makefile").read_text().splitlines():
        match = re.fullmatch(r"CFLAGS \+= -I (\S+)", line)
        if match and "$(MBEDTLS_VERSION)" not in line:
            flags.append("-I" + str(nv / match[1].replace("$(SRC_COMMON)", "../common")))
        match = re.fullmatch(r"CFLAGS \+= (-D[A-Za-z_][\w=]*)", line)
        if match:
            flags.append(match[1])
    private = (nv / "src/kernel/gpu/gsp/arch/turing/kernel_gsp_frts_tu102.c").read_text()
    start = private.index("typedef struct", private.index("Structures and defines for FWSEC commands"))
    private = private[start:private.index("} FWSECLIC_FRTS_CMD;", start) + len("} FWSECLIC_FRTS_CMD;")]
    labels, values = [], []
    for typ, fields in FIELDS.items():
        labels.append(typ)
        values.extend([f"sizeof({typ})", "0"])
        for field in fields.split():
            labels.append(typ + "." + field)
            values.extend([f"__builtin_offsetof({typ},{field})", f"sizeof((({typ} *)0)->{field})"])
    constants = {
        "ALLOC": "NV_VGPU_MSG_FUNCTION_GSP_RM_ALLOC",
        "CONTROL": "NV_VGPU_MSG_FUNCTION_GSP_RM_CONTROL",
        "SET_PD": "NV_VGPU_MSG_FUNCTION_SET_PAGE_DIRECTORY",
        "CONTINUATION": "NV_VGPU_MSG_FUNCTION_CONTINUATION_RECORD",
        "HS_EVENT": "NV_VGPU_MSG_EVENT_GSP_LOAD_EXEC_HS_BINARY",
        "BOOST": "NV2080_CTRL_CMD_INTERNAL_PERF_BOOST_SET_2X",
        "PTE_FB": "NV_MMU_VER2_PTE_APERTURE_VIDEO_MEMORY",
        "PTE_SYS": "NV_MMU_VER2_PTE_APERTURE_SYSTEM_COHERENT_MEMORY",
        "PDE_FB": "NV_MMU_VER2_PDE_APERTURE_VIDEO_MEMORY",
        "PDE_SYS": "NV_MMU_VER2_PDE_APERTURE_SYSTEM_COHERENT_MEMORY",
        "WPR_MAGIC_LO": "(NvU32)GSP_FW_WPR_META_MAGIC",
        "WPR_MAGIC_HI": "(NvU32)(GSP_FW_WPR_META_MAGIC >> 32)",
        "WPR_REV": "GSP_FW_WPR_META_REVISION",
        "FRTS_CMD": "FALCON_APPLICATION_INTERFACE_DMEM_MAPPER_V3_CMD_FRTS",
        "FRTS_FLAGS": "FWSECLIC_READ_VBIOS_STRUCT_FLAGS",
        "FRTS_PAGES": "FWSECLIC_FRTS_REGION_SIZE_1MB_IN_4K",
        "FRTS_MEDIA": "FWSECLIC_FRTS_REGION_MEDIA_FB",
        "SHIFT": "NV_MMU_VER2_PTE_ADDRESS_SHIFT",
    }
    for name, expr in constants.items():
        labels.append(name)
        values.extend([expr, "0"])
    build = Path("build")
    unit = INCLUDES + private + '\n__attribute__((section(".oracle"))) const unsigned int layout[] = {\n' + ",\n".join(values) + "\n};\n"
    unit += """
NvU32 reference_mctp(void) { return mctpCreateTransportHeader(1,1,0,0,0); }
NvU32 reference_nvdm(void) { return mctpCreateNvdmHeader(NVDM_TYPE_RM_RPC); }
NvU32 reference_checksum(void *bytes, NvU32 size) { return _checkSum32(bytes,size); }
"""
    obj = build / "layout.o"
    subprocess.run([compiler, *flags, "-O2", "-fPIC", "-x", "c", "-", "-c", "-o", obj], input=unit, text=True, check=True)
    reference = build / "transport-reference.so"
    subprocess.run(["ld", "-shared", "-o", reference, obj], check=True)
    native = ctypes.CDLL(str(reference))
    native.reference_mctp.restype = native.reference_nvdm.restype = ctypes.c_uint32
    native.reference_checksum.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    native.reference_checksum.restype = ctypes.c_uint32
    raw = build / "layout.dat"
    subprocess.run(["objcopy", "-O", "binary", "--only-section=.oracle", obj, raw], check=True)
    pairs = list(struct.iter_unpack("<II", raw.read_bytes()))
    assert len(pairs) == len(labels)
    layout = dict(zip(labels, pairs))
    print(subprocess.check_output([compiler, "--version"], text=True).splitlines()[0])
    for typ, fields in FIELDS.items():
        print(f"{typ} [{layout[typ][0]} bytes] " + " ".join(
            f"{f}@{layout[typ+'.'+f][0]}+{layout[typ+'.'+f][1]}" for f in fields.split()))
    print("R610 constants", {name: hex(layout[name][0]) for name in constants})
    print(f'R610 inline helpers MCTP={native.reference_mctp():08x} NVDM={native.reference_nvdm():08x}')
    return layout, native
