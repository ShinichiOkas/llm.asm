# AMD Polaris (RX 580, gfx803) — Bare-Metal UEFI Bring-Up

Status: **M2 PASS on real hardware** (RX 580 8 GB, `1002:67df` rev `e7`, Z170 +
Pentium G4400, UEFI GOP, no Linux running). The 256-thread gfx803 smoke kernel
dispatched and checked out: `out[0]=0x1000 out[255]=0x12FD`. **M2b PASS** as well:
SDMA0 copies sysmem↔VRAM, and the same kernel writes straight into system RAM
(`out[255]=0x22FD`). **M2c PASS**: the HAL entry points (`hal/gpu_ops.inc`)
alone run a 4×256-thread dispatch (`out[1023]=0x3BFD`). **M3a PASS**: the first
five gfx803 decode kernels match a CPU reference on the card. **M3b PASS**: the
Qwen3.5 decode kernels match a Python reference on the card. Each hardware step prints
its own result, so a failed boot log tells you which step to fix next.

| | |
|---|---|
| Target | `make TARGET=amd-polaris10` ([`targets/amd-polaris10.mk`](targets/amd-polaris10.mk)) |
| Driver | [`baremetal/drivers/amd_polaris10/`](baremetal/drivers/amd_polaris10/) |
| SKUs | `1002:67df` RX 470/480/570/580/590, `1002:6fdf` RX 580 2048SP, `1002:67c4` WX 7100, `1002:67c7` WX 5100 |
| Firmware | `polaris10_{smc,smc_sk,k_smc,k2_smc,rlc,ce,pfp,me,mec,sdma,sdma1}.bin` from linux-firmware, linked into the EFI image (~950 KiB) |
| Not covered | Polaris 11/12 (RX 460/550/560: different firmware), SDMA1, a snooped GART, most of the LLM kernel pack (see M3) |

## How it works

The UEFI GOP option ROM has already posted the ASIC: the memory controller is trained
and the display is running. The driver skips the VBIOS ATOM interpreter and power
management, but it **does** need the SMU, because that is the only way to load
microcode on Polaris:

1. **Probe**: match the PCI ID, enable MEM+BusMaster, then take BAR0 (VRAM, 64-bit), BAR2 (doorbells) and BAR5 (MMIO, 256 KiB). It prints `CONFIG_MEMSIZE`, `MC_VM_FB_LOCATION`, `GRBM/SRBM_STATUS` and the SMC die temperature.
2. **VRAM window**: the 64 KiB work area sits on the first 16 MiB boundary past the GOP scanout buffer, inside BAR0. Writing through BAR0 and reading back through `MM_INDEX/MM_DATA` proves that the BAR offset equals the VRAM offset.
3. **SMC** ([`polaris_smu.inc`](baremetal/drivers/amd_polaris10/polaris_smu.inc), from `polaris10_smumgr.c`): after the GOP the SMC RAM firmware is *not* running (`SMC_PC` is around `0x2A44`, below `0x20100`). `SMU_FIRMWARE.SMU_SEL` and the PCI revision pick the image, the same way `amdgpu_cgs_get_firmware_info` does (rev `e7` uses `polaris10_k_smc.bin`). The image is uploaded to SMC SRAM `0x20000` with auto-increment, and the SMC is started in protection mode (`SMU_MODE=1`: `PPSMC_MSG_Test`, then `SMU_STATUS` DONE|PASS) or in non-protection mode.
4. **LoadUcodes** (`smu7_request_smu_load_fw`): RLC, CE, PFP, ME, MEC (and the MEC jump table at `ALIGN(ucode_size, 4K)`), SDMA0 and SDMA1 are copied into VRAM, and a 9-entry `SMU_DRAMData_TOC` is built. The driver sends `SMU_DRAM_ADDR_HI/LO` (scratch), `DRV_DRAM_ADDR_HI/LO` (TOC) and `LoadUcodes(0x47E)`, then waits until `UcodeLoadStatus` (soft regs) contains the mask. On hardware it reads `0x5FE`.
5. **RLC + MEC up**: stop the RLC, soft-reset it, turn CGCG/CGLS and PG off, start F32, then `CP_MEC_CNTL=0`.
6. **HQD**: program ME1/pipe0/queue0 directly through `SRBM_GFX_CNTL` (no KIQ, no HWS, VMID 0). The wptr is rung through the **BAR2 doorbell** (`BIF_DOORBELL_APER_EN`, `CP_MEC_DOORBELL_RANGE`, `CP_HQD_PQ_DOORBELL_CONTROL`). This is the pre-KIQ `gfx_v8_0_cp_compute_resume` sequence.
7. **Dispatch**: send PM4 `SET_SH_REG` (PGM, RSRC, thread mgmt, user data), then `DISPATCH_DIRECT 1x1x1` and `RELEASE_MEM` (TC writeback + fence).
8. **Verify**: check `out[tid] == tid*3 + 0x1000` for all 256 threads. The kernel is 11 hand-encoded GCN3 instructions (14 dwords) that use `s_load` and a raw `buffer_store_dword` with a V#. It uses no FLAT, so the `SH_MEM_BASES` apertures don't matter.

Every buffer the GPU touches (ring, EOP, MQD, writeback, kernarg, code, output, ucode
images, SMU TOC and scratch) is in a 3 MiB VRAM work window.
VMID 0 runs with `VM_CONTEXT0` off, so GPU addresses are plain MC addresses
(`FB_LOCATION.BASE<<24 + offset`). No GART or page tables are needed for M2.

## M2b: SDMA and system memory

Source: [`polaris_sdma.inc`](baremetal/drivers/amd_polaris10/polaris_sdma.inc). It runs right after M2 passes.

1. **Sysmem pool**: the loader allocates 32 MiB (`EfiLoaderData`) before `ExitBootServices`, and `build_tables` maps it **write-combining**.
2. **SDMA0** (`sdma_v3_0_start`): the Polaris10 golden registers, a 4 KiB ring in VRAM, rptr writeback, and doorbell `0x1E0` through BAR2 (with an MMIO `RB_WPTR` fallback). A `WRITE_LINEAR` self-test runs first.
3. **GPU view of the pool**: the MC **AGP aperture** with `AGP_BASE=BOT=0`, so an MC address below the FB equals the physical address (GPU VA == PA). AGP accesses are not snooped. That is why the pool is WC: neither side caches it, so it stays coherent without flushes.
4. **`pol_sdma_copy(dst, src, bytes)`** splits a copy into `COPY_LINEAR` chunks of at most `0x3fffe0` bytes, up to 64 per batch, and waits on a `FENCE` in VRAM after each batch.
5. **Checks**: 1 MiB sysmem→VRAM, 1 MiB VRAM→sysmem, then the M2 kernel with its V# pointing into sysmem.

## M2c: the HAL (`hal/gpu_ops.inc`)

Source: [`polaris_hal.inc`](baremetal/drivers/amd_polaris10/polaris_hal.inc). `pol_hal_publish` fills `pol_gpu_ops` at run time.

| Entry | Polaris meaning |
|---|---|
| `probe_pci` | `gpu_match_pci_id` |
| `init_hw` | 1 if M2 to M2c passed at boot |
| `alloc(bytes, flags)` | `flags & 2`: zeroed WC sysmem, GPU VA == PA. Otherwise: VRAM MC address, 256 B aligned, inside the CPU-visible BAR0 window (`pol_hal_cpu_ptr` gives the CPU address) |
| `dma_copy(dst, src, bytes)` | `pol_sdma_copy` (SDMA0, synchronous) |
| `submit_compute(ib_va, dwords)` | PM4 `ACQUIRE_MEM` (invalidates the scalar, instruction and vector caches), `INDIRECT_BUFFER` on the MEC queue, then a 64-bit `RELEASE_MEM` to `pol_hal_fence_cpu`. Returns the fence value |
| `wait_u64(ptr, target)` | spins until `*ptr >= target`, with a 2 s timeout |
| `fill_launch(ib, code_va, code_bytes, kernarg_va, VGPRs\|SGPRs<<16, LDS bytes)` | writes 39 dwords of PM4 dispatch (block 256×1×1, grid 1×1×1). Patch `POL_LAUNCH_THREADS_X` (+27..29) and `POL_LAUNCH_GRID_X` (+35..37) for other shapes. The kernarg pointer arrives in `s[0:1]` and the workgroup IDs in `s2..s4` |
| `query_telemetry` | `pol_query_telemetry` (SMC die temperature, GUI busy) |

The M2 dispatch itself is built with `fill_launch`. The M2c check uses only these entry points: it uploads the code to VRAM with `dma_copy`, puts the kernarg, IB and output in sysmem, and launches 4 workgroups × 256 threads.

Expected log on this board:

```
M2b SDMA0 ring alive (WRITE_LINEAR) via doorbell 0x1E0
M2b AGP identity aperture, WC sysmem pool PA=...7230E000 AGP_TOP=...1D1
M2b SDMA sysmem->VRAM 1 MiB OK last=...12D6864F
M2b SDMA VRAM->sysmem 1 MiB OK first=...5A5A0000
*** M2b PASS: SDMA sysmem<->VRAM + compute->sysmem (256/256) *** out[255]=22FD
*** M2c PASS: HAL alloc/dma_copy/fill_launch/submit/wait_u64 - 1024 gfx803 threads *** out[1023]=3BFD
```

## M3: gfx803 kernel pack

The kernels live in [`kernels/gfx803/`](kernels/gfx803/) as LLVM AMDGPU assembly. [`tools/build_gfx803.py`](tools/build_gfx803.py) assembles them with `llvm-mc -mcpu=gfx803`, extracts `.text` into `build/gfx803_kernels.bin`, and writes `build/gfx803_kernels.inc` (blob offset, VGPRs|SGPRs, LDS bytes and block size per kernel) from the `// @k` lines. The Makefile runs it, and the blob is linked into the EFI image.

**Same arguments as the SASS kernels.** Kernarg byte `N` is SASS `c0[0x160 + N]`, so the host graph's `args` block can be passed unchanged. Each kernel builds raw buffer descriptors from its 64-bit pointers (stride 0, `num_records 0xffffffff`, `dword3 0x27fac`) and never uses FLAT. DS instructions need `m0 = -1` on gfx8. Reductions go through LDS for now (no DPP yet).

M3a, checked on the card by `polaris_m3.inc` against a scalar SSE reference:

| Kernel | Test | Result |
|---|---|---|
| `k_vec_add_128` | n = 4100 | exact |
| `k_rmsnorm_256` | 2 × 1024, eps 1e-6 | max rel. err ≈ 1e-7 |
| `k_gemv_f32_4w` | M0 = 96 (+ W1 row), K = 1024, batch 2, W0 in VRAM | max rel. err ≈ 7.6e-6 |
| `k_argmax_fast_p1` + `p2` | vocab 50000, planted max + later tie | id 31337 (lowest index wins) |

```
M3 k_vec_add_128    OK   maxerr=...0
M3 k_rmsnorm_256    OK   maxerr=...33CEC2BF
M3 k_gemv_f32_4w    OK   maxerr=...37003794
M3 k_argmax_fast_p1+p2 id=...7A69
*** M3a PASS: 5 gfx803 decode kernels match the CPU reference on Polaris ***
```

### M3b: Qwen3.5 decode kernels

[`decode_qwen35.s`](kernels/gfx803/decode_qwen35.s) has the kernels of the bare-metal decode path for a dense Q8_0 model (`use_imma = 0`, `batch = 1`, f16 KV cache):
- `k_embed_q8_fast`
- `k_gemv_q8_1w`: up to 4 fused projections, residual add, sigmoid gate
- `k_gemv_q8_swiglu_1w`
- `k_rmsnorm_swiglu_heads`
- `k_conv4_l2_fused`
- `k_delta128_fast`
- `k_qk_norm_rope_kv` and `_half`
- `k_attn_gate_128`, `k_attn_gate_256` and their `_half` variants

Each SASS warp becomes one 32-lane half of a wave64 (thread `t` is warp `t >> 5`, lane `t & 31`), so the grids and block sizes are unchanged. Warp reductions are `ds_swizzle` butterflies (`SWAP` 16 to 1). Data written by an earlier dispatch is read with `glc`. Q8_0 quants at any alignment are read with `buffer_load_dwordx3` plus `v_alignbyte_b32`.

There is no readable reference for these kernels besides the SASS, so [`tools/gfx803_testpack.py`](tools/gfx803_testpack.py) implements one in float64 Python. It writes `build/gfx803_tests.bin`: 13 cases with deterministic inputs and expected outputs. The runner in `polaris_m3.inc` allocates each case's buffers (weights and KV caches in VRAM), launches it, and compares every checked buffer:

```
M3b k_embed_q8_fast  OK   maxerr=...0
M3b k_gemv_q8_1w res+sig  OK   maxerr=...35A3A044
M3b k_gemv_q8_1w multi4  OK   maxerr=...3597DDE1
M3b k_gemv_q8_swiglu_1w  OK   maxerr=...35A3AFAB
M3b k_rmsnorm_swiglu_heads  OK   maxerr=...341A1BC6
M3b k_conv4_l2_fused T=1  OK   maxerr=...33F07F29
M3b k_conv4_l2_fused T=20  OK   maxerr=...342AA275
M3b k_delta128_fast  OK   maxerr=...334BB3C6
M3b k_qk_norm_rope_kv_half hd=256  OK   maxerr=...33D05A73
M3b k_qk_norm_rope_kv hd=128  OK   maxerr=...33A88F02
M3b k_attn_gate_256_half pos=300  OK   maxerr=...32B4356C
M3b k_attn_gate_128 pos=2  OK   maxerr=...33351BD0
*** M3b PASS: gfx803 Qwen3.5 decode kernels match the Python reference ***
```

The cases cover:
- GEMV rows that do not fill the last group;
- projection bounds that split the two halves of one wave;
- conv4 over two 16-token chunks;
- 3 delta tokens with the state update;
- attention over 302 f16 cache positions;
- an attention warp with no tokens.

Still to do for Qwen3.5 decode:
- **M3c**: a `launch_ex` adapter (args → kernarg, `fill_launch`, a barrier between dependent dispatches) in place of QMD building.
- **M3d**: end-to-end token generation on the card.

## Build and boot (Linux host)

```sh
sudo apt install nasm make zstd llvm        # llvm only for the ISA check
cd 00-engine
python3 tools/check_polaris.py isa                       # gfx803 encodings vs llvm-mc
python3 tools/check_polaris.py regs --linux /usr/src/linux-source-*   # offsets/masks vs amdgpu headers
make TARGET=amd-polaris10                                # -> bin/BOOTX64.EFI
```

Firmware is read from `/lib/firmware/amdgpu` (`.bin`, `.bin.zst` or `.bin.xz`).
To use another directory, pass `AMD_FW_DIR=/path`.

Boot the image on the RX 580 machine:

1. Copy `bin/BOOTX64.EFI` to a FAT32 USB stick as `EFI/BOOT/BOOTX64.EFI`.
2. In the firmware setup, turn off CSM (the card has to come up through its **UEFI GOP**) and turn off Secure Boot. Above-4G decoding can stay on or off.
3. Boot the stick. Output goes to the screen and to COM1 at 115200 baud. Type `gpu` at the `m0>` prompt to run the probe again.

On success the log ends with:

```
SMC_PC=...2A44 SMC_CLK0=...1000000 SMU_FIRMWARE=...30006
SMC: uploading polaris10_k_smc.bin (P20 kicker)
SMU_STATUS=...3
SMC started PC=...39834 FW_FLAGS=...1
SMU soft_regs_start=...3FA24
SMU_DRAM_ADDR resp=...1
SMU TOC entries=...9 TOC MC=...F4012D0000
LoadUcodes resp=...1 UcodeLoadStatus=...5FE
M2 SMU loaded ucodes, RLC restarted, MEC enabled. MEC ver=...2C1
M2 HQD ME1/P0/Q0 VMID0 CP_HQD_ACTIVE=1
M2 Launching 256-thread gfx803 kernel on REAL Polaris (ZERO LINUX) PM4 dwords=...
M2 RELEASE_MEM fence signaled rptr=...
*** M2 PASS: 256/256 gfx803 THREADS VERIFIED ON POLARIS (ZERO LINUX!) *** out[0]=1000 out[255]=12FD
```

## Reading a failure (`POLARIS M2 ERR step=N`)

| step | Meaning | First thing to check |
|---|---|---|
| 1 | `MC_VM_FB_LOCATION` reads `0xffffffff`, or `CONFIG_MEMSIZE` is 0 | BAR5 not decoded: PCI_CMD, BAR5 address and length in the log |
| 2 | BAR0 too small for GOP fb + 16 MiB | BAR0 `len=`; turn on Above-4G / ReBAR |
| 3 | BAR0 offset does not match the VRAM offset | `HDP_NONSURFACE_BASE` was programmed by the VBIOS; the window needs an offset |
| 4 | SMC did not start (`SMU_STATUS` without PASS, or `FW_FLAGS.INTERRUPTS_ENABLED` never set) | Wrong SMC image for `SMU_SEL`/revision, or the image is truncated |
| 5 | `soft_regs_start=0`, a bad firmware header, or `UcodeLoadStatus` missing bits | Missing bit = that image (`0x400` RLC, `0x40` MEC, `0x8/0x10/0x20` CE/PFP/ME, `0x2/0x4` SDMA); check the TOC MC address is in VRAM |
| 6 | HQD stuck active, or `CP_HQD_ACTIVE` never reads 1 | MEC not running: `CP_MEC_CNTL`, RLC state |
| 8 | Fence timeout (registers are dumped) | `PQ_RPTR == PQ_WPTR`: the CP consumed the PM4, so check the kernel/V#. `PQ_RPTR = 0` with `DB_CONTROL` HIT: the MEC is not running its microcode (step 5) |
| 9 | Wrong `out[]` | ISA encoding or V# `dword3` (`0x27fac`) |
| 10 | SDMA0 self-test timed out on both the doorbell and MMIO `RB_WPTR` | `SDMA F32_CNTL` (HALT bit), `STATUS`, `RPTR/WPTR`, SDMA bits in `UcodeLoadStatus` |
| 12 | No sysmem pool below the FB MC range | `pol_sys_pa` in the log; the loader's `AllocatePages` |
| 13 / 14 | Copy mismatch or SDMA fence timeout | AGP registers in the log, pool PA below the FB MC base, the SDMA dump |
| 15 | Compute to sysmem failed | Same as 8/9, with the V# base in sysmem |
| 16 / 17 | HAL `alloc` or `dma_copy` of the code failed | `m2_vram_cur/limit`, sysmem pool size |
| 19 | HAL fence timeout (`HAL fence=` is printed) | IB address or size (`INDIRECT_BUFFER`), CP dump |
| 20 | Wrong output in the HAL run | Grid patch (`POL_LAUNCH_GRID_X`), V# `num_records` |
| 30 | Could not upload the gfx803 blob | HAL memory (`M3 out of HAL memory`), SDMA |
| 31 to 34 | A kernel check failed or timed out | The `M3 <kernel> FAIL maxerr= bad=` line: first wrong index and worst error |
| 40 | Test pack missing or bad | `M3b test pack missing or bad`: rebuild `build/gfx803_tests.bin` |
| 41 and up | Test case `step - 40` failed or timed out | The `M3b <case> FAIL maxerr= buf= bad=` line: the buffer (in the order of the case in `gfx803_testpack.py`) and the first wrong element |

## What hardware bring-up showed

1. **Direct microcode load does not work on Polaris.** The `RLC_GPM_UCODE_ADDR/DATA` and `CP_MEC_ME1_UCODE_ADDR/DATA` writes are silently dropped: readback is 0/8 and the queue never advances (`PQ_RPTR=0`). That is why amdgpu forces `AMDGPU_FW_LOAD_SMU` for Polaris. The driver now loads through the SMU only.
2. **The SMC firmware is not left running by the GOP**, so the driver uploads and starts it itself, and the card is in protection mode (`SMU_FIRMWARE=0x30006`).
3. **The MEC needs the doorbell.** MMIO `CP_HQD_PQ_WPTR` and the wptr-poll slot alone did not wake the queue. The BAR2 doorbell did.
4. **The firmware may not report BAR2/BAR5 sizes** in the UEFI PCI list. `pol_fixup_bar_lengths` assumes 2 MiB and 256 KiB.
5. **No AVX is required.** `setup_cpu` turns on AVX only when it is present (tested on a Pentium G4400).
6. `CP_MEC_ME1_HEADER_DUMP` reads `DEADBEEF` even when the MEC runs correctly, so it is not a health signal on Polaris.
7. **AGP aperture accesses are not snooped.** The routing is correct (data matches after `WBINVD`), but the GPU misses dirty CPU lines, and the CPU keeps stale lines after GPU writes. Mapping the pool WC fixes this with no flushes.
8. **The context-0 GART is open.** The PTE reads back correctly, there is no protection fault, and yet SDMA reads a constant (`0x69329800`) that is neither the pool data nor VRAM at that offset. Suspects: the VBIOS left `SYSTEM_APERTURE_LOW=HIGH=0`, `VM_L2` state, or the snoop/system path in BIF. The attempt (with diagnostics) is in commit `870e795`. A working snooped GART would let the CPU keep the pool cached (faster CPU reads).
9. **Dispatches need f16 denormals.** With `FLOAT_MODE = 0` in `COMPUTE_PGM_RSRC1`, `v_cvt_f32_f16` flushes subnormal halfs to zero. Q8_0 block scales can be subnormal, so the GEMV rows holding one came out slightly wrong. `fill_launch` now sets `FLOAT_MODE = 0xC0` (keep f16/f64 denormals, flush f32 ones), as LLVM does for gfx8. The test pack case `k_gemv_q8_1w f16 denorm` pins this: all its block scales are f16 subnormals, so with FTZ every row comes out 0.
10. **Caches between submits.** A kernel at a reused address, kernargs rewritten at the same VA, or inputs written by the CPU can be stale in the scalar (K$), instruction or vector L1 caches. Each HAL submit starts with `ACQUIRE_MEM` (`TCL1 | TC | SH_KCACHE | SH_ICACHE`), as Linux's `gfx_v8_0_emit_mem_sync_compute` does. Inside a kernel, a VGPR that a pending `buffer_store` reads needs `s_waitcnt expcnt(0)` before it is overwritten.

## Next milestones

- **Optional**: a snooped GART (finding 8) for cached CPU access to the pool, and a larger pool or 64-bit `AllocatePages` placement for model staging.
- **M3c**: run the qwen35 engine's decode graph on the card. A `launch_ex` adapter copies `args` into a kernarg slot and emits `fill_launch` into one IB, with a barrier (`CS_PARTIAL_FLUSH` + `ACQUIRE_MEM`) between dependent dispatches. It runs with `use_imma = 0`.
- **M3d**: end-to-end token generation, then prefill (`batch > 1` kernels) and speed work (DPP reductions, wider loads).
