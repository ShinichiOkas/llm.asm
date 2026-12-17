# shared/pci - PCI and PCIe configuration space

One file, `pci.asm`, for any driver of a PCI or PCIe device. It reaches the first 256 bytes of
configuration space through ports 0xCF8 / 0xCFC (the same registers on PCIe), needs nothing from the
kernel and keeps one dword of state. The header of the file lists each call and what it clobbers.

| Calls | |
|---|---|
| `pci_cfg_rd`, `pci_cfg_wr`, `pci_enable`, `pci_class` | registers, the command bits, the class code |
| `pci_scan_start`, `pci_scan_next` | every present function: cfg address and vendor / device id |
| `pci_bar`, `pci_bar_io` | a memory BAR (32 or 64 bit) or an I/O BAR |
| `pci_cap_find`, `pci_cap_next` | the capability list (MSI, MSI-X, PCIe, vendor-specific) |

Not here: the extended configuration space (offset 256 and up, which needs ACPI's ECAM table), MSI
setup, bus numbering, BAR sizing, and mapping a BAR into the address space (that depends on the kernel's
page tables; `shared/net/nicutil.asm` has one way).

Users: the drivers in `shared/net/drivers/`. `shared/usb/xhci.asm` still has its own copy.
