#!/usr/bin/env bash
set -euo pipefail
cd build
populate() {
    mmd -i "$1" ::/EFI ::/EFI/BOOT
    mcopy -i "$1" BOOTX64.EFI ::/EFI/BOOT/
    mcopy -i "$1" MODEL.DAT GSP.DAT ::/
}
mkdir -p optical
truncate -s 768M optical/esp.img
mkfs.fat -F 32 -n M0OPTICAL optical/esp.img
populate optical/esp.img
xorriso -as mkisofs -quiet -V M0OPTICAL -e esp.img -no-emul-boot -o baremetal-m0.iso optical
cp -f baremetal-m0.iso baremetal-llm.iso
truncate -s 768M esp-usb.img
mkfs.fat -F 32 -n M0USB esp-usb.img
populate esp-usb.img
truncate -s 772M baremetal-m0.img
sgdisk -o -n 1:2048:+768M -t 1:ef00 -c 1:M0ESP baremetal-m0.img >/dev/null
dd if=esp-usb.img of=baremetal-m0.img bs=1M seek=1 conv=notrunc status=none
