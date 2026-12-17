# Bare-Metal GPU Driver Template

Copy this folder to `baremetal/drivers/<vendor_arch>/` to add a new GPU family to `llm.asm` without modifying the UEFI boot loader, BlockIO >4 GiB GGUF streamer, engine bridge, or `1280x800` TUI + `nvtop` HUD.

See [../../PORTING_GPU.md](../../PORTING_GPU.md) for the full 1-page porting guide.
