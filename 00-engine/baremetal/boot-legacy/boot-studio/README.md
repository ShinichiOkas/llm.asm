# Boot Studio

Boot Studio boots a simulated inference console from a dual-entry El Torito CD. SeaBIOS starts a 64-bit payload that programs QEMU standard VGA through DISPI. OVMF starts an x64 EFI application that selects a GOP mode and reads its linear framebuffer. Both call the same NASM drawing code as the Linux demo.

[BIOS loading screenshot](proof/boot_ui_vga.png) · [UEFI streaming screenshot](proof/boot_ui_uefi.png) · [Four-second 60 fps preview](proof/boot_ui_preview.mp4)

## Build and capture

Run these commands from this directory on x86-64 Linux. Building requires NASM, GNU make, GNU binutils with the `i386pep` linker target, xorriso, dosfstools and mtools. The capture driver uses Python 3, Pillow, QEMU, SeaBIOS, OVMF, FFmpeg with libx264, and ffprobe. The guest and static demo use zero runtime libraries.

```sh
make -j2
make test
python3 tools/capture.py
```

Each `build/<resolution>/boot_ui_demo.iso` boots both firmware paths at its designated size. The two sizes are 1024×768 and 1280×720. This command starts an automatically advancing BIOS demo in a QEMU window.

```sh
qemu-system-x86_64 -accel tcg -m 128 -vga std -nic none -boot d \
    -cdrom build/1024x768/boot_ui_demo.iso
```

The capture driver uses a headless software display and one virtual CPU. Use `--accel kvm` for CPU virtualization on Linux, or use the default TCG. Override `--ovmf-code` and `--ovmf-vars` together if the matching firmware pair lives elsewhere. Each VM gets a temporary copy of the variable store. No models, network interfaces, or host display devices are required.

```sh
python3 tools/capture.py --accel kvm --out proof
python3 tools/capture.py --frames build/frames --out build/capture
python3 tools/capture.py --stills-only --out build/stills
```

The camera takes a QMP screendump after the guest acknowledges a completed frame over its virtual serial port. The first 30 frames initialize the simulated PCIe BAR, the next 90 load GGUF pages, and the last 120 stream the response. The preview contains 240 guest frames played at 60 fps. Wall-clock capture time depends on the emulator and encoder. Other firmware/mode pairs retain seven checkpoints each, with pixel checks for dimensions, firmware text, stage, bar endpoints and token output. The driver verifies the encoded frame count, rate, and dimensions. It sends QMP `quit` and waits for each child to exit. Unattended boot uses the emulated PIT to pace playback.

## Using the library

Link `build/libfb_ui.a` or assemble `fb_ui.asm` for ELF64 or Win64. The renderer uses the System V AMD64 integer calling convention for both object formats. The GOP entry in `boot/gop.asm` bridges the firmware calling convention. The renderer has no firmware calls, global writable state or system calls. Its public layout is in [fb_abi.inc](fb_abi.inc).

Populate a `Surface` with the mapped address, accessible byte count, visible width and height, **pitch in bytes**, and pixel format. Validate it once with `fb_validate` before drawing. The surface remains caller-owned. Dimensions are 1–32767. Colors are supplied as `0x00RRGGBB`. BGRX stores blue in the first byte and RGBX stores red in the first byte. The unused byte is zero when painting an opaque pixel.

| Routine | Arguments after the surface pointer | Behavior |
| --- | --- | --- |
| `fb_validate` | none | Returns zero for a supported mapping with enough bytes through the last visible pixel |
| `fb_rect` | x, y, width, height, color | Fills a clipped rectangle with signed coordinates |
| `fb_badge` | x, y, width, height, color | Blends eight-pixel-radius corners against existing pixels using 4×4 subpixel coverage |
| `fb_meter` | x, y, width, height, Meter* | Fills a track to the saturated value/capacity ratio |
| `fb_glyph` | x, y, atlas index, scale, color | Paints an 8×16 or 16×32 transparent bitmap glyph |
| `fb_text` | TextBox*, bytes, byte count | Updates the cursor and returns the number of bytes consumed |

`TextBox` holds a pixel origin, column and row counts (1–4096), scale (1 or 2), ink, and persistent cursor/SGR state. Zero-initialize it first. UTF-8 wraps at whole character cells. ASCII, →, — and • have embedded glyphs. Other valid Unicode scalars take one replacement cell. Malformed bytes are replaced and incomplete UTF-8 or CSI tails are left for the next call. Prepend the unconsumed suffix to the next chunk. LF, CR and four-column tabs are supported. SGR foreground colors 30–37 and 90–97 use the console palette, with 0 and 39 restoring the default. Other CSI sequences are consumed. Set `scroll=1` and `paper` to roll a fully visible viewport as new lines arrive. A fixed viewport stops on the first glyph that will not fit.

For GOP, translate `PixelBlueGreenRedReserved8BitPerColor` to `FB_BGRX` and `PixelRedGreenBlueReserved8BitPerColor` to `FB_RGBX`. Multiply `PixelsPerScanLine` by four and pass `FrameBufferSize`. The OVMF harness uses the boot-services phase for mode selection and then takes over the emulated UART for the demo. A bootloader can provide its own mapped framebuffer and call the library directly.

## Linux entry points

- `build/boot_ui_demo --raw > build/demo.bgrx` writes the final 1024×768 image in packed BGRX to standard output.
- `build/boot_ui_demo --fb0` queries and maps the visible window of a 32-bit packed truecolor framebuffer, then plays the simulation. The adapter respects the reported channel offsets, pan origin and line length.
- `build/boot_ui_demo --drm /dev/dri/cardN` creates a 32-bpp XRGB8888 dumb buffer, maps it, paints the final frame and releases it. The caller owns connector, framebuffer registration and CRTC selection for scanout. `linux/backends.asm` exports `dumb_create`, `dumb_release` and `fbdev_view` for embedding.

The built-in atlases derive from DejaVu Sans Mono 2.37. Their license is in [fonts/LICENSE](fonts/LICENSE). Regeneration with Pillow and the Debian DejaVu fonts is optional.

## Verification

```sh
make test
python3 tools/capture.py
python3 tests/autoplay.py
python3 tests/linux_guest.py --kernel /path/to/readable/bzImage --release "$(uname -r)"
readelf -lW build/boot_ui_demo
readelf -d build/boot_ui_demo
```

The Linux guest check needs static BusyBox, cpio, modprobe and a matching installed kernel module tree with the Bochs DRM driver. It builds a temporary initramfs, loads Bochs inside QEMU, checks a read-back pixel from `/dev/fb0` and exercises the DRM dumb-buffer lifecycle. The host's display devices remain outside the VM.

The build fixes FAT and ISO dates, disables PE timestamps, and embeds the font bytes. Two clean builds with NASM 2.15.05 and GNU binutils 2.38 produced byte-identical static ELFs and dual-boot ISOs. The static ELF and BIOS kernel both have a read/write GNU stack and no dynamic section.
