# Phase 2 on ARMv8-A

The kernel boots at EL1 on QEMU `virt` with one or two Cortex-A72 vCPUs,
runs one greedy Qwen3 Q8_0 request, prints token IDs on PL011 and powers
off through PSCI. It takes the same token CSV and generation limit as
[Phase 1](../../01-qwen3-inference/arm64/README.md). This baseline covers
`.asmbin` v1 and v2, including untied heads. It targets QEMU's memory
map and HVC conduit. A Raspberry Pi boot image, interactive text input,
Q4 and optional ISA extensions are outside this target.

## Build and test

On an x86-64 Ubuntu host, run these commands from the repository root.

```sh
sudo apt-get update
sudo apt-get install -y --no-install-recommends make binutils-aarch64-linux-gnu qemu-system-arm qemu-user python3-numpy
make -C 02-baremetal-os/arm64 test
aarch64-linux-gnu-readelf -d 02-baremetal-os/arm64/build/kernel.elf
```

The test generates synthetic weights locally. It boots a fresh guest for
each request, checks the complete serial output against Phase 1 Linux and
requires a successful PSCI shutdown. Seven prompts also use the recorded
x86-64 reference IDs. The two-vCPU case requires a message from CPU1 after
its first matrix multiply. A separate test parks CPU1 before it signals
readiness and checks that the guest reports CPU unavailability and shuts
down before the host timeout. Test kernels also exercise both outcomes
with a zero counter frequency and check a deliberate BRK against its
linked address and expected hexadecimal syndrome.

Entry requires the MMU and data cache off, a clean image and inputs at
the point of coherency, and zeroed RAM for the arena. CPU0 invalidates the
BSS and table pages it initialized before enabling caching. Both CPUs
invalidate their instruction caches. Firmware remains responsible for
the rest of RAM and any warm-reset cache state. QEMU does not validate
physical cache coherency.

To run a local model, set `MODEL` to an absolute path or a path relative
to the ARM64 Makefile directory.

```sh
make -C 02-baremetal-os/arm64 run MODEL="$PWD/models/qwen3-0.6b-q8_0.asmbin" CPUS=2 TOKENS=1,2 COUNT=8
```

## Boot contract

The launcher owns the fixed 1 GiB RAM layout and passes the actual model
file length separately from the model header. QEMU loads both inputs as
raw bytes. The guest checks the length, prompt termination and CPU count
before entering the Phase 1 parser. Phase 1 validates tensor ranges,
context, token IDs and both EOS fields. Its single arena allocation must
fit before any forward pass.

| Physical start | Use | EL1 permissions |
| --- | --- | --- |
| `0x40000000` | First 2 MiB, kernel entry at `0x40080000` | RX |
| `0x40200000` | BSS, page tables and two 64 KiB stacks | RW |
| `0x40400000` | Request, up to 64 KiB | R |
| `0x40600000` | 122 MiB scratch and KV arena | RW |
| `0x48000000` | Model, up to 896 MiB | R |

The request starts with a little-endian uint64 byte count, uint32
generation limit and uint32 CPU count, followed by a NUL-terminated
ASCII token CSV. Both CPUs install the same page tables, vectors and
baseline FP/NEON configuration. CPU0 quantizes each activation once.
The linker wraps the shared matrix kernel to split its row range across
the two CPUs. Release stores and acquire loads publish the arguments
and completed rows in each direction.

After PSCI accepts CPU_ON, CPU0 waits up to one second on the virtual
counter for CPU1 to signal readiness. If firmware leaves CNTFRQ_EL0
at zero, the fallback polls at most 2^24 times with no wall-clock
guarantee. If the worker fails to start, the guest rejects the two-CPU
request before assigning any rows. The startup deadline does not apply
to matrix jobs already in progress.

## Local verification

On Ubuntu 24.04 x86-64 under WSL2 with QEMU 8.2.2, GNU binutils 2.42
and Python 3.12.3, all 11 requests matched Phase 1 on both CPU counts
(74 generated IDs per configuration). All 12 rejection cases passed,
including a missing CPU, a truncated model, one-token context overflow
and a KV cache larger than the arena. The ELF had no dynamic section.

For a separate real-model check, Qwen3-0.6B Q8_0 v1 (680,718,528 bytes)
and v2 (643,469,504 bytes) produced the same eight IDs for prompt
`1,2` on x86-64 Linux, ARM64 Linux under qemu-user, and the one- and
two-vCPU guests.

```text
ARM64 EL1 Q8_0
CPU1 MATMUL
GEN_TOKENS:1096,374,264,13027,5316,429,15804,504
DONE
```
