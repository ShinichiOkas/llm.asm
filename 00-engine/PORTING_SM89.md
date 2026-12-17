# NVIDIA Ada Lovelace (`sm89` / L40S `10de:26b9`, L4 `10de:27b8`) Linux-Static Port

Validated end-to-end on an NVIDIA L40S (`AD102GL [10de:26b9]`, driver `595.91.07`, CUDA `13.2`) and an NVIDIA L4 (`AD104GL [10de:27b8]`, driver `580.82.07`, CUDA `13.0`) with zero `libc`, zero `libcuda.so`, zero `nvcc`, and zero `ptxas`. A **single unified static binary** (no compile-time target or driver flags) runs on both Ampere (`sm86`) and Ada (`sm89`), across NVIDIA R610, R595, and R580 drivers.

---

## 1. Exact `sm86 -> sm89` Hardware & Driver Delta

Testing on live L40S (`AD102`) hardware confirmed that Ada Lovelace is closer to Ampere than initially assumed (`0xC8B5` copy class and QMD `v04_00` are Hopper `sm90` deltas, not Ada):

| Component | Ampere (`sm86` / GA10x) | Ada (`sm89` / AD10x) | Status |
|---|---|---|---|
| GPFIFO channel class | `0xC56F` (`AMPERE_CHANNEL_GPFIFO_A`) | `0xC56F` (unchanged) | Verified |
| Usermode BAR0 doorbell class | `0xC461` (`TURING_USERMODE_A`) | `0xC461` (unchanged) | Verified |
| Compute class | `0xC7C0` (`AMPERE_COMPUTE_B`) | **`0xC9C0` (`ADA_COMPUTE_A`)** | Auto-detected at runtime |
| DMA Copy class | `0xC7B5` (`AMPERE_DMA_COPY_B`) | **`0xC7B5` (`AMPERE_DMA_COPY_B`)** | Verified (`0xC8B5` rejected with `0x56`) |
| Pushbuffer method offsets | `NVC7C0_*` / `NVC7B5_*` | Identical (`NVC9C0` inherits `NVC7C0`) | Verified |
| QMD descriptor version & size | QMD v03_00 (256 B, `QMD_MAJOR_VERSION=3`) | QMD v03_00 (256 B, zero offset changes) | Verified (v04_00 is Hopper 512 B) |
| QMD DW51 `SASS_VERSION[31:24]` | `0x86` | **`0x89`** | Auto-detected at runtime |
| SASS 128-bit ISA encoding | `SM86` | 100% binary-compatible (158 kernels) | Verified (`nvdisasm -b SM89`, 0 errors) |

### Driver ABI Delta: R610 (`610.x`) vs R595 (`595.x`) vs R580 (`580.x`)
- All UVM ioctl structs are identical across R580, R595, and R610.
- `NV_CHANNEL_ALLOC_PARAMS` grew from **368 B** (R580/R595: `hUserdMemory@32`, `userdOffset@64`, `engineType@128`) to **376 B** (R610: `hHandleVASpace@32` shifts those fields to `36 / 72 / 136`).
- R580 (`580.82.07`) ignores `NVOS21.paramsSize` in `serverAllocApiCopyIn` and predates NVIDIA Bug 3874640's `"Client must allocate USERD"` rejection. Passing the R610 376 B layout to R580 therefore leaves `hUserdMemory[0]@32 == 0`, which R580 silently accepts as an RM-internal USERD (returning `NV_OK`), causing GPU submissions written to our mapped USERD to hang.
- `kernels/sm86/dense/nvrm.asm` tries the R580/R595 **368 B** layout first (caching `GPU_CHAN_R595 = 1`). On R610+, offset `36` (`hUserdMemory[0]`) is `0`, so RM rejects it with `NV_ERR_INVALID_ARGUMENT` (`0x1f`) / `NV_ERR_INVALID_PARAM_STRUCT` (`0x20`) and `nvrm.asm` falls back to the R610 **376 B** layout (caching `GPU_CHAN_R595 = 2`).

---

## 2. Runtime Auto-Detection Design (`nvrm.asm`)

1. **Driver ABI (`alloc_gpfifo_channel`):** Tries R580/R595 368 B `NV_CHANNEL_ALLOC_PARAMS` first (caches `GPU_CHAN_R595 = 1`); on `0x1f`/`0x20`, retries with R610 376 B and caches `GPU_CHAN_R595 = 2`.
2. **Compute Class & SASS Version (`gpu_init`):** Tries `rm_alloc(ADA_COMPUTE_A = 0xC9C0)` first (sets `GPU_COMPUTE_CLASS = 0xC9C0`, `GPU_SASS_VERSION = 0x89`); on failure falls back to `rm_alloc(AMPERE_COMPUTE_B = 0xC7C0)` (sets `GPU_COMPUTE_CLASS = 0xC7C0`, `GPU_SASS_VERSION = 0x86`).
3. **Dynamic QMD & Pushbuffer Setup:** `gpu_init` emits `SET_OBJECT([g_gpu + GPU_COMPUTE_CLASS])`, and `gpu_fill_qmd_base` + `patch_qmd_kernel` (in both `dense/gpu_model.asm` and `multi-arch/gpu_model.asm`) stamp `[g_gpu + GPU_SASS_VERSION]` into QMD DW51 `[31:24]`.

---

## 3. Build & Verification Commands

```sh
cd 00-engine
make TARGET=nvidia-ad10x
make verify-static TARGET=nvidia-ad10x
make verify-sass TARGET=nvidia-ad10x NVDISASM=/usr/local/cuda/bin/nvdisasm
make verify-sass TARGET=nvidia-ga10x NVDISASM=/usr/local/cuda/bin/nvdisasm
```

### Live L40S (`AD102GL [10de:26b9]`, driver `595.91.07`) Results (Unified Binary)
- **Static binary verification (`readelf` / `file`):** All 5 built Linux-static binaries (`asm-llm-gpu`, `qwen35`, `multi-arch`, `asm-llm-server`, `llm-asm`, plus `test_hello`) have 0 dynamic libs (`INTERP`-free) and non-executable `RW` `GNU_STACK`. (Note: `asm-llm-gpu-os` had a NASM 2.16 `-Werror` RIP-relative error in `pid1_gpu_os.asm`, fixed in #136.)
- **`sass.py verify --arch SM89` & `--arch SM86`:** 0 encoding errors across `kernels_sm86.o` (62 entries, 16,048 insns) and `qwen35-moe/build/kernels.o` (95 entries, 19,778 insns), plus `test_hello.o` (1 entry, 17 insns).
- **`test_hello` (unified binary, GPU 1):** Auto-detected `Compute(0xC9C0 / SM89)` + `Copy(0xC7B5)` + R595 ABI, passed 256/256 threads + DMA roundtrip (`out[0]=0x1000`, `out[255]=0x12fd`).
- **`qwen35-moe/tests/test_model.py` (unified binary, GPU 1):** Passed all synthetic GGUF FP32 logit parity checks (max error `1.45e-06`) and BPE/control token tests.
- **`Qwen3.5-4B-Q4_K_M.gguf` (unified binary, GPU 1):** Generated `"The capital of France is **Paris**."` cleanly; `--bench` measured ~359 tok/s (`pp128`) and ~131 tok/s (`tg128`).

### Live L4 (`AD104GL [10de:27b8]`, driver `580.82.07`, CUDA `13.0`) Results (Unified Binary)
- **Static binary verification (`make verify-static TARGET=nvidia-ad10x`):** All 6 built Linux-static binaries (`asm-llm-gpu`, `qwen35`, `multi-arch`, `asm-llm-server`, `llm-asm`, `asm-llm-gpu-os`) have 0 dynamic libs (`INTERP`-free) and non-executable `RW` `GNU_STACK`.
- **`sass.py verify --arch SM89` & `--arch SM86` (`nvdisasm V13.0.85`):** 0 encoding errors across `kernels_sm86.o` (62 entries, 16,048 insns) and `qwen35-moe/build/kernels.o` (127 entries, 26,641 insns) — 189 kernels / 42,689 slots total.
- **`test_hello` (unified binary, GPU 0):** Auto-detected `Compute(0xC9C0 / SM89)` + `Copy(0xC7B5)` + R580/R595 368 B ABI, passed 256/256 threads + DMA roundtrip (`out[0]=0x1000`, `out[255]=0x12fd`).
- **`qwen35-moe/tests/test_model.py bin/qwen35 --gpu 0`:** Passed all synthetic GGUF FP32 logit parity checks (max error `1.45e-06` across `(12,12,13)`, `(14,8,14)`, `(0,0,1)`, `(1,1,8)`) and BPE/control token tests.
- **`Qwen3.5-4B-Q4_K_M.gguf` (unified binary, GPU 0):** Generated `"The capital of France is Paris."` cleanly; `--bench` measured **306.55 tok/s** (`pp128`), **304.84 tok/s** (`pp512`), **72.80 tok/s** (`tg64`), and **72.60 tok/s** (`tg128`).

---

## 4. Bare-Metal UEFI (`TARGET=nvidia-ad10x`, verified on RTX 4090 `10de:2684`)

`TARGET=nvidia-ad10x` builds the shared `baremetal/drivers/nvidia_ga10x/` sources with `-DGPU_TARGET_AD10X`; only the PCI table lives in `baremetal/drivers/nvidia_ad10x/pci_ids.inc`. The `nvidia-ga10x` EFI is byte-identical with and without these changes. The complete bare-metal `GA102 -> AD102` delta, each item found by a failing boot on a real RTX 4090:

| # | Symptom on AD102 with the GA102 value | Change |
|---|---|---|
| 1 | `BooterLoad failed` | Use NVIDIA's `BooterLoadUcode_AD102` / `GspRmBoot_AD102` bindata (`GSP_CHIP := AD102`). |
| 2 | SEC2 stops with `MB0=0xB` | Take signatures from the `.fwsignature_ad10x` section of the same `gsp_ga10x.bin`. |
| 3 | `RPC_ALLOC` returns `NV_ERR_NOT_SUPPORTED` (`0x56`) | Compute `0xC7C0 -> 0xC9C0`, **and 3D `0xC797 -> 0xC997`** (`ADA_A`, needed for the golden GR context); QMD DW51 `0x86 -> 0x89`. |
| 4 | GR context buffer mapping fails (`gmmu_map` overlap) | `ATTRIBUTE_CB` is `0x2201200` bytes (~34 MiB): advance the buffer VA by the mapped size instead of a fixed 16 MiB, and grow `m2_grctx_mem` from 24 MiB to 64 MiB. |
| 5 | First GR method never completes; FECS `CTXSW_MAILBOX(0)=2`, `MAILBOX(6)=0x15`, no GSP event | Promote `MAIN` as kernel RM does: `ALIGN_UP(size, 4K) + 64 * 4K` per-subcontext headers. |

Unchanged: `0xC56F`, `0xC7B5`, QMD v03_00, `gsp_ga10x.bin`, GMMU v2, the doorbell, and the whole SM86 kernel pack.

Not yet done: other AD10x SKUs (4080 Super `2702`, 4080 `2704`, 4070 Ti `2782`, L40S `26B9`, L40 `26B5`, L4 `27B8`, RTX 6000 Ada `26B1`) are untested on bare metal and are not in the PCI table; console/HUD/`/health` strings still say "RTX 3090 GA102" in places.
