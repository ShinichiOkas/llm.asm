# 09 - Bootable Zero-Userspace GPU ISO v2 (Pure x86-64 NASM PID 1 + Native GGUF + SM86 SASS)

A bootable hybrid UEFI + USB ISO that turns a bare PC with an NVIDIA Ampere GA102 GPU (**RTX 3080 Ti 12 GB** or **RTX 3090 24 GB**) into an instant-boot fullscreen LLM chat appliance running native `.gguf` (v2/v3) or legacy `.asmbin` (v2) models directly on the attached monitor and USB keyboard, without touching the installed OS on disk.

- **Zero general-purpose userspace:** No Ubuntu, no `systemd`, no `bash`, no `busybox`, no `udev`, no `modprobe`, no `libc`, no `libcuda.so`.
- **Single static pure-NASM ELF as Linux `PID 1` (`/init`):** `172,368` bytes (`169 KB`) assembled strictly with `nasm` + `ld -static -nostdlib -z noexecstack` (`PT_GNU_STACK` explicit `RW`).
- **Native GGUF v2/v3 + legacy ASMBIN v2:** Loads stock `Qwen3-0.6B-Q8_0.gguf`, `Qwen3-4B-Q8_0.gguf` (`4.0 GiB`), `Qwen3-8B-Q8_0.gguf` (`8.2 GiB`), or `qwen3-0.6b-q8_0-fp16s.asmbin` directly using the unified GGUF BPE/pretokenizer and SM86 SASS engine from `07-gpu-sass/` (`108,288` bytes SASS payload, `nvdisasm -b SM86` 0 errors).
- **Default FP16 KV-cache with RTX 3080 Ti 12 GB smart VRAM budgeting:** Automatically probes PCI-ordered GPU VRAM and model metadata before allocation, selecting `max_seq = 16384` (0.6B), `8192` (4B), or `4096` (8B) on 12 GB VRAM (`16384` across all three on 24 GB VRAM) with zero OOM.
- **Demo-grade ANSI console + live `/bench`:** Colorized system summary card (binary size, GPU name + PCI BDF + VRAM + GSP version, model format/dimensions, KV precision/context), muted per-turn performance footer, and a built-in `pp128 + tg64` live GPU benchmark command.

---

## Architecture

### 1. Zero-Userspace Initramfs Layout (`initramfs.cpio.zst`, `99.3 MiB`)

```text
/init                                          # 172,368 B static NASM ELF (ONLY executable in userspace)
/dev/  /proc/  /sys/  /mnt/                    # Empty mountpoints populated by PID 1
/modules/base.list                             # Topologically sorted module manifest (resolved by modinfo)
/modules/fbdev.list                            # Optional KMS fbdev manifest (loaded only with asmllm.fbdev=1)
/modules/*.ko                                  # USB xHCI/HID, AHCI/USB-storage/ISO9660/exFAT, drm, nvidia, nvidia-uvm
/lib/firmware/nvidia/<ver>/gsp_ga10x.bin       # Matched signed GA10x GSP firmware
```

`build_iso.sh` audits the initramfs before packing and aborts if any shared library (`*.so*`) or any executable other than `/init` is present.

### 2. Dual-Format Model Storage & Multi-Model Menu (ISO9660 Level-3, >4 GiB Safe)

By default, `build_iso.sh` grafts models directly onto the **ISO9660 Level-3** filesystem via zero-copy `xorriso -graft-points` (pass `--embed-model` only for single models <= 1 GiB):

- **Fast UEFI load:** GRUB only reads `vmlinuz` (`11.7 MiB`) + `initramfs.cpio.zst` (`99.3 MiB`) through UEFI firmware Disk I/O (~111 MiB total), keeping boot time around 10 seconds regardless of model size (0.6B vs 4B).
- **Supports 4B and 8B models (>4 GiB):** ISO9660 Level-3 supports multi-extent files past 4 GiB with exact 64-bit `st_size` preservation (unlike FAT32).
- **Strict read-only Windows disk safety:** `PID 1` checks `/model.gguf` and `/model.asmbin` in initramfs first, then probes `/dev/sr*` and `/proc/partitions` strictly with `MS_RDONLY`. For each partition it validates binary magic (`GGUF` v2/v3 or `ASML` v2) across `/mnt/model.gguf`, `/mnt/model.asmbin`, `/mnt/*.gguf|*.asmbin`, and `/mnt/models/*.gguf|*.asmbin`. Non-matching partitions are unmounted immediately; local disks are never written to, and `nvme.ko` is not bundled.
- **Zero-keypress single-model boot or multi-model menu:** When 1 valid model is present, `PID 1` boots straight into inference automatically. When multiple `--model` files are bundled under `/models/`, `PID 1` displays an interactive selection menu (`Select model [1-N] (Enter for 1):`).

### 3. Primary Monitor Display Preservation (RTX 3080 Ti / 3090)

Two GRUB boot entries keep the monitor attached to the RTX 3080 Ti sharp and readable:

1. **Default (`Preserved UEFI efifb`):** Uses GRUB `set gfxmode=auto` + `set gfxpayload=keep` and kernel flags `fbcon=nodefer fbcon=font:TER16x32` while loading ONLY `drm.ko`, `nvidia.ko`, and `nvidia-uvm.ko`. `nvidia.ko` preserves the UEFI GOP framebuffer mapping at BAR1 offset 0 without modeset flicker.
2. **Alternate (`NVIDIA KMS fbdev`, `asmllm.fbdev=1`):** If a specific AIB VBIOS or DisplayPort/HDMI link blanks `efifb` during GSP bring-up, selecting GRUB Entry 2 loads `drm_kms_helper.ko`, `nvidia-modeset.ko`, and `nvidia-drm.ko` (`modeset=1 fbdev=1`) to hand console scanout to NVIDIA atomic KMS fbdev.

### 4. Dual-Mode Binary (`PID 1` vs Standalone Linux)

`pid1_gpu_os.asm` checks `SYS_getpid`:

- **`PID == 1`:** Executes the full Linux boot sequence (`umask(0)`, `mount` devtmpfs/proc/sysfs, `/proc/self/exe` size check, `setsid`, `/dev/console` + non-blocking `/dev/ttyS0` mirror via `SYS_poll`, `SYS_finit_module`, dynamic `/proc/devices` `nvidia-uvm` `SYS_mknodat`, read-only GGUF/ASMBIN discovery, PCI-ordered NVRM VRAM probing, FP16 KV-cache auto-budgeting, and interactive chat). Never exits `PID 1`: if no NVIDIA GPU is present, prints PCI diagnostics and enters the safe `diag>` shell.
- **`PID != 1`:** Runs directly on a normal Linux host (`--gpu N -m <model.gguf|model.asmbin>`) with optional `--kv-fp16` (default), `--kv-fp32`, `--sim-vram-mb <N>` (for testing 12 GB RTX 3080 Ti budgeting on a 24 GB GPU), `--max-seq <N>`, `-p <prompt>`, and `--bench-pp <N>`. `/reboot` and `/poweroff` are guarded when `PID != 1`.

### 5. Interactive Appliance Commands

| Command | Action |
|---|---|
| `/bench` | Run built-in `pp128 + tg64` live GPU benchmark and reset KV-cache |
| `/clear` | Reset KV-cache (`kv_pos = 0`) and refresh console banner |
| `/stats` | Show GPU + PCI BDF + VRAM + GSP, model format/dims, FP16/FP32 KV depth, prefill/decode tok/s, static binary size |
| `/think` | Toggle Qwen3 thinking mode (`ON` / `OFF`) |
| `/dmesg` | Print tail of kernel ring buffer (`SYS_syslog`) |
| `/lspci` | Enumerate PCIe devices from `/sys/bus/pci/devices/` |
| `/lsmod` | Print loaded kernel modules from `/proc/modules` |
| `/mem` | Print summary from `/proc/meminfo` |
| `/reboot` | Unmount `/mnt`, `sync()`, clean hardware restart (`LINUX_REBOOT_CMD_RESTART`) |
| `/poweroff` | Unmount `/mnt`, `sync()`, clean ACPI power off (`LINUX_REBOOT_CMD_POWER_OFF`) |

---

## Build From Source

Requires `nasm`, GNU `ld`, `modinfo`, `cpio`, `zstd`, `grub-mkstandalone`, `mkfs.vfat`, `mtools` (`mmd`, `mcopy`), `xorriso`, `od`, and matched Linux kernel + NVIDIA kernel modules + GSP firmware on the build host.

```bash
cd 09-gpu-boot-iso

# 1. Assemble 169 KB pure-NASM static binary and verify static ELF + SM86 SASS
make clean && make
make verify-static
make verify-sass

# 2. Build Qwen3-0.6B native GGUF hybrid UEFI ISO (~738 MiB)
./build_iso.sh \
  --binary ./build/asm-llm-gpu-os \
  --model /mnt/ssd/models/qwen3-0.6b/gguf/Qwen3-0.6B-Q8_0.gguf \
  --output /mnt/nvme2/scratch/asm-llm-iso/asm-llm-gpu-qwen3-0.6b-gguf.iso

# 3. Build Qwen3-4B native GGUF hybrid UEFI ISO (~4.11 GiB, ISO9660 Level-3)
./build_iso.sh \
  --binary ./build/asm-llm-gpu-os \
  --model /mnt/ssd2/models/asm-llm-bench/qwen3-4b/Qwen3-4B-Q8_0.gguf \
  --output /mnt/nvme2/scratch/asm-llm-iso/asm-llm-gpu-qwen3-4b-gguf.iso

# Optional: Multi-model USB image (repeat --model for interactive boot menu)
./build_iso.sh \
  --binary ./build/asm-llm-gpu-os \
  --model /mnt/ssd/models/qwen3-0.6b/gguf/Qwen3-0.6B-Q8_0.gguf \
  --model /mnt/ssd2/models/asm-llm-bench/qwen3-4b/Qwen3-4B-Q8_0.gguf \
  --output /mnt/nvme2/scratch/asm-llm-iso/asm-llm-gpu-multi.iso
```

---

## Verified v2 Test Results

All tests were executed on Linux `5.15.0-185-generic` with NVIDIA Open Kernel Modules `610.43.02` on dedicated GPU 2 (`PCI 0000:81:00.0`, RTX 3090 24 GB) and QEMU+OVMF (plain emulated `-vga std -serial stdio`, no VFIO).

### Built ISO Artifacts (`/mnt/nvme2/scratch/asm-llm-iso/`)

| Artifact | Size | Model Payload | SHA-256 |
|---|---|---|---|
| Static PID 1 binary (`build/asm-llm-gpu-os`) | `172,368` B (`169 KB`) | `ldd` -> `not a dynamic executable`, `0` `PT_INTERP`, `PT_GNU_STACK RW` | Built from source |
| SM86 SASS kernel payload | `108,288` B | `nvdisasm -b SM86` -> `0` errors | Built from source |
| Compressed initramfs (`initramfs.cpio.zst`) | `104,145,780` B (`99.3 MiB`) | `0` `.so` files, `1` executable (`/init`), `0` shells | Inside ISO |
| `asm-llm-gpu-qwen3-0.6b-gguf.iso` | `773,816,320` B (`738.0 MiB`) | `/model.gguf` = `639,446,688` B (`Qwen3-0.6B-Q8_0.gguf`) | `fc54ed3845be6ded954d06cf306e6de392f65e1073f933f6c30718c5cc08c67c` |
| `asm-llm-gpu-qwen3-4b-gguf.iso` | `4,414,775,296` B (`4.11 GiB`) | `/model.gguf` = `4,280,404,704` B (`Qwen3-4B-Q8_0.gguf`) | `ef73d44a55f18a8c4f7670f282c14e8c570dc183b376d0285f1d5ac9f8d72eff` |
| `asm-llm-gpu-qwen3-0.6b.iso` (v1 preserved) | `777,885,696` B (`741.8 MiB`) | `/model.asmbin` = `643,469,504` B (untouched) | Preserved v1 baseline |

ISO GPT layout (`asm-llm-gpu-qwen3-4b-gguf.iso`): Part 1 `4.1 GiB` ISO9660 Level-3 (`Microsoft basic data`), Part 2 `12 MiB` EFI System Partition (`EF00`) + El Torito UEFI.

### Live GPU 2 Silicon Verification (RTX 3090, `--gpu 2`, `PCI 0000:81:00.0`)

| Model | Format & Dims | Auto `max_seq` (24 GB / 12 GB Sim) | Load Time | `pp512` (FP16 KV) | `tg64` (FP16 KV) |
|---|---|---|---|---|---|
| `Qwen3-0.6B-Q8_0.gguf` | `GGUF Q8_0`, `28L / 1024d / 16Q:8KV` | `16384` / `16384` | `540-620 ms` | **`33,015.18 tok/s`** (`15.51 ms`) | **`728.07 tok/s`** (`86.53 ms`) |
| `Qwen3-4B-Q8_0.gguf` | `GGUF Q8_0`, `36L / 2560d / 32Q:8KV` | `16384` / `8192` | `1,182-1,348 ms` | **`4,985.67 tok/s`** (`102.69 ms`) | **`167.00 tok/s`** (`377.25 ms`) |
| `Qwen3-8B-Q8_0.gguf` | `GGUF Q8_0`, `36L / 4096d / 32Q:8KV` | `16384` / `4096` | `1,992-2,477 ms` | **`2,424.13 tok/s`** (`211.21 ms`) | **`97.82 tok/s`** (`644.05 ms`) |
| `qwen3-0.6b-q8_0-fp16s.asmbin` | `ASMBIN v2`, `28L / 1024d / 16Q:8KV` | `4096` (header cap) | `396.72 ms` | `6,761.08 tok/s` (26-tok) | **`751.72 tok/s`** (56-tok) |

Additional silicon checks on GPU 2:

- **RTX 3080 Ti 12 GB simulation (`--sim-vram-mb 12288`):**
  - Default FP16 KV: `0.6B -> max_seq=16384`, `4B -> max_seq=8192`, `8B -> max_seq=4096` (zero OOM across all three).
  - `--kv-fp32` override on `4B`: automatically capped to `max_seq=4096` (`168.54 tok/s`).
- **3-turn persistent FP16 KV-cache chat on `Qwen3-4B-Q8_0.gguf` (`--sim-vram-mb 12288`, `max_seq=8192`):**
  - Turn 1 (`kv 0->40`, `168.50 tok/s`): Stored name `Alexey` and codename `ORION-7`.
  - Turn 2 (`kv 40->73`, `167.71 tok/s`): Recalled `ORION-7.`.
  - Turn 3 (`kv 73->107`, `166.49 tok/s`): Combined both facts (`Alexey Orion-7.`).
  - `/stats`: Confirmed GPU `[0000:81:00.0]`, model dims, `FP16 107/8192 tokens (3 turns)`, `167.35 tok/s` avg decode, `169 KB static ELF`.
  - `/clear`: Reset `kv_pos=0`; follow-up query confirmed `ORION-7` was no longer recalled.
  - `/think`: Toggled ON and generated live `<think>` reasoning block (`163.26 tok/s`).
  - `/bench`: Executed live `pp128` (`3,497.56 tok/s`, `36.60 ms`) + `tg64` (`164.23 tok/s`, `389.70 ms`) and cleanly reset KV-cache to `0`.
- **Exact GGUF tokenizer & output parity vs `07-gpu-sass` (`asm-llm-gpu`):** Bit-for-bit identical 32 generated token IDs on mixed UTF-8 Cyrillic + Python code + ChatML prompt.

### QEMU + OVMF UEFI End-to-End Boot Verification (Emulated VGA + Serial, No VFIO)

| Boot Path | ISO Image | Wall Time to Prompt | `/init` Time | Model Discovery (Exact `st_size` & Magic) | Commands & Exit |
|---|---|---|---|---|---|
| Optical UEFI CD-ROM | `asm-llm-gpu-qwen3-0.6b-gguf.iso` | `9.73 s` | `1,420.05 ms` | `/mnt/model.gguf` via `/dev/sr0` (`609 MiB`, `639446688 B`, `GGUF v3`) | `/lsmod`, `/mem`, `/poweroff` -> `rc=0` |
| xHCI USB 3.0 + USB Keyboard | `asm-llm-gpu-qwen3-0.6b-gguf.iso` | `9.44 s` | `1,968.79 ms` | `/mnt/model.gguf` via `/dev/sda` (`609 MiB`, `639446688 B`, `GGUF v3`) | `/lspci`, `/reboot` -> `rc=0` |
| Optical UEFI CD-ROM (>4 GiB ISO) | `asm-llm-gpu-qwen3-4b-gguf.iso` | `10.08 s` | `1,391.50 ms` | `/mnt/model.gguf` via `/dev/sr0` (`4082 MiB`, `4280404704 B`, `GGUF v3`) | `/poweroff` -> `rc=0` |
| xHCI USB 3.0 + USB Keyboard (>4 GiB ISO) | `asm-llm-gpu-qwen3-4b-gguf.iso` | `9.36 s` | `1,898.99 ms` | `/mnt/model.gguf` via `/dev/sda` (`4082 MiB`, `4280404704 B`, `GGUF v3`) | `/poweroff` -> `rc=0` |
| Optical UEFI CD-ROM (Multi-Model Menu) | Ephemeral 2-model ISO (`0.6B GGUF` + `0.6B ASMBIN`) | `12.63 s` (total) | `1,549.43 ms` | Prompted `[1]`/`[2]`, selected `2`, loaded `/mnt/models/qwen3-0.6b-q8_0-fp16s.asmbin` | `/poweroff` -> `rc=0` |

Example QEMU + OVMF xHCI USB 3.0 boot command (4.11 GiB ISO):

```bash
cp /usr/share/OVMF/OVMF_VARS_4M.fd ./ovmf_vars.fd
qemu-system-x86_64 \
  -machine q35,accel=kvm -cpu host -m 2G -smp 2 \
  -drive if=pflash,unit=0,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive if=pflash,unit=1,format=raw,file=./ovmf_vars.fd \
  -device qemu-xhci,id=xhci \
  -drive if=none,id=usbstick,format=raw,readonly=on,file=/mnt/nvme2/scratch/asm-llm-iso/asm-llm-gpu-qwen3-4b-gguf.iso \
  -device usb-storage,bus=xhci.0,drive=usbstick,bootindex=1 \
  -device usb-kbd,bus=xhci.0 \
  -vga std -display none -serial stdio -monitor none -no-reboot
```

---

## Flashing and Booting on a Windows PC with RTX 3080 Ti (Live Demo Checklist)

1. **Choose and copy an ISO from the rig (`/mnt/nvme2/scratch/asm-llm-iso/`):**
   - **Smart 4B demo (recommended for RTX 3080 Ti 12 GB):** `asm-llm-gpu-qwen3-4b-gguf.iso` (`4.11 GiB`, ~167 tok/s, `8192`-tok FP16 KV-cache).
   - **Ultra-fast 0.6B demo:** `asm-llm-gpu-qwen3-0.6b-gguf.iso` (`738 MiB`, ~730+ tok/s, `16384`-tok FP16 KV-cache).
2. **Flash a USB 3.0 flash drive (>= 8 GB for 4B ISO, >= 2 GB for 0.6B ISO):**
   - **Recommended (balenaEtcher):** Select the `.iso`, select the USB drive, click **Flash** (raw GPT + ISO9660 Level-3 write, supports >4 GiB models cleanly).
   - **Alternative (Rufus):** Select the `.iso`, click **START**, and choose **Write in DD Image mode** (required for the 4.11 GiB `4b-gguf` ISO since FAT32 ISO-extraction mode cannot store files >= 4 GiB; for `0.6b-gguf`, both DD mode and ISO mode work).
   - **macOS / Linux:** `sudo dd if=asm-llm-gpu-qwen3-4b-gguf.iso of=/dev/sdX bs=4M status=progress oflag=sync`.
3. **Disable Secure Boot in UEFI BIOS (one-time for demo):**
   - Reboot into motherboard BIOS (`Del` or `F2`), set **Secure Boot = Disabled** (the bundled kernel and DKMS `nvidia.ko` are unsigned for Microsoft Secure Boot keys).
   - Ensure **Above 4G Decoding** is enabled (Resizable BAR can be enabled or disabled; both paths work automatically).
4. **Boot from USB without touching Windows:**
   - Plug the USB stick into a USB 3.0 port and plug a wired USB keyboard into the PC.
   - Power on and open the one-time **UEFI Boot Menu** (`F8` ASUS, `F11` MSI/ASRock, `F12` Gigabyte).
   - Select **UEFI: <Your USB Drive>**.
5. **Run the live demo:**
   - GRUB auto-boots Entry 1 (`Monitor + USB Keyboard`) after 2 seconds (or press `Enter` immediately).
   - If your specific monitor/DisplayPort ever blanks during GPU init, reboot and select GRUB Entry 2 (`NVIDIA KMS fbdev Console`).
   - Within ~10-15 seconds, the fullscreen console displays the ANSI colorized `asm-llm GPU OS v2` card showing `169 KB static ELF | 0 libs / 0 CUDA / PID 1`, `NVIDIA GeForce RTX 3080 Ti [PCI BDF] | 12288 MiB | GSP 610.43.02`, `Qwen3-4B-Q8_0.gguf (GGUF Q8_0, 4082 MiB)`, and `KV: FP16 (8192)`.
   - Chat across multiple turns, type `/bench` for an instant live `pp128 + tg64` speed flex, `/stats` for hardware and KV telemetry, `/think` to toggle reasoning, `/clear` to reset context.
6. **Return cleanly to Windows:**
   - Type `/reboot`, unplug the USB stick during POST, and Windows boots untouched (local disks are never mounted writable).
