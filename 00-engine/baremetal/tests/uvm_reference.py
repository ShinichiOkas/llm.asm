"""Compile the pinned UVM entry encoders for offline CPU comparisons."""
import ctypes
from pathlib import Path
import os
import shutil
import subprocess


def function(source, name):
    start = source.rindex("\nstatic ", 0, source.index(name + "("))
    return source[start:source.index("\n}", start) + 2]


def compile_reference(root):
    root = Path(root)
    uvm = root / "kernel-open/nvidia-uvm"
    ampere = (uvm / "uvm_ampere_mmu.c").read_text()
    turing = (uvm / "uvm_turing_mmu.c").read_text()
    assert "*turing_mmu_mode_hal" in ampere
    macros = (uvm / "uvm_push_macros.h").read_text()
    definitions = """
#include "nvtypes.h"
#include "nvmisc.h"
#include "hwref/turing/tu102/dev_mmu.h"
#include <stddef.h>
typedef int uvm_aperture_t;
typedef int uvm_prot_t;
enum { UVM_APERTURE_SYS, UVM_APERTURE_VID, UVM_APERTURE_PEER_0, UVM_APERTURE_PEER_7=9 };
enum { UVM_PROT_NONE, UVM_PROT_READ_ONLY, UVM_PROT_READ_WRITE_ATOMIC };
#define UVM_MMU_PTE_FLAGS_CACHED 1
#define UVM_MMU_PTE_FLAGS_MASK 1
#define UVM_APERTURE_PEER_ID(a) ((a)-UVM_APERTURE_PEER_0)
#define UVM_ASSERT(x) do { if (!(x)) __builtin_trap(); } while (0)
#define UVM_ASSERT_MSG(x,...) UVM_ASSERT(x)
#define UVM_PAGE_SIZE_2M (1UL<<21)
#define UVM_PAGE_SIZE_512M (1UL<<29)
typedef struct { struct { NvU64 address; uvm_aperture_t aperture; } addr; } uvm_mmu_page_table_alloc_t;
"""
    definitions += macros[macros.index("#define HWSIZE("):macros.index("#define HWMASK_MW(")]
    definitions += function(ampere, "page_table_depth_ampere")
    for name in ("single_pde_turing", "small_half_pde_turing", "make_pte_turing"):
        definitions += function(turing, name)
    definitions += """
NvU64 ref_pte(NvU64 pa,unsigned sys,unsigned vol) {
    return make_pte_turing(sys ? UVM_APERTURE_SYS : UVM_APERTURE_VID,pa,
                           UVM_PROT_READ_WRITE_ATOMIC,vol ? 0 : UVM_MMU_PTE_FLAGS_CACHED);
}
NvU64 ref_pde(NvU64 pa,unsigned sys,unsigned small) {
    uvm_mmu_page_table_alloc_t allocation = {{pa,sys ? UVM_APERTURE_SYS : UVM_APERTURE_VID}};
    return small ? small_half_pde_turing(&allocation) : single_pde_turing(&allocation);
}
unsigned ref_depth(NvU64 page_size) { return page_table_depth_ampere(page_size); }
"""
    out = Path("build/uvm-reference.so")
    compiler = os.getenv("CLANG") or shutil.which("clang-19") or "clang"
    subprocess.run([compiler, "-shared", "-fPIC", "-x", "c", "-", "-o", out, "-I", str(uvm),
                    "-I", str(root / "src/common/sdk/nvidia/inc")],
                   input=definitions, text=True, check=True)
    lib = ctypes.CDLL(str(out))
    for func in (lib.ref_pte, lib.ref_pde):
        func.argtypes = [ctypes.c_uint64, ctypes.c_uint, ctypes.c_uint]
        func.restype = ctypes.c_uint64
    return lib
