#!/bin/bash
# Integration branch check: every hardware-proven EFI image rebuilds
# byte-identical from this tree. Run from 00-engine/baremetal.
#   tests/int_identity.sh            build into build/int-id-*, compare
# The bmload manifest hashes the model files named by BMLOAD_FILES
# (default ~/models), as the proven image did.
set -euo pipefail
cd "$(dirname "$0")/.."

# image  make-target-EFI  extra make variables  sha256 of the proven EFI
# (ledger 20-baremetal-run-ledger.md HW RESULT lines)
check() {
	local name=$1 efi=$2 want=$3; shift 3
	make -s "$@" "$efi" >/dev/null
	local got
	got=$(shasum -a 256 "$efi" | cut -d' ' -f1)
	if [ "$got" = "$want" ]; then
		echo "PASS $name ${got:0:8}"
	else
		echo "FAIL $name got ${got:0:8} want ${want:0:8}"
		fail=1
	fi
}

fail=0
check S7 build/bmb-610-s7-intid/BOOTX64.EFI \
	ceeee0a4ede974d3aee9e021677049e3420eac2174300cea8487a6fc14cda37d \
	BMB_STEP=7 BMB_FW=610 BMB_TAG=-intid
check S8 build/bmb-610-s8-intid/BOOTX64.EFI \
	af94443ce20e2e6a925f9f4f161580be898d8827dd1effd46b3d888e3058efac \
	BMB_STEP=8 BMB_FW=610 BMB_TAG=-intid
check S9 build/bmb-610-s9-intid/BOOTX64.EFI \
	1cc93c0c5a68328a778bf8a1b354e71abb830860e39bbd11350f988eedb8ae03 \
	BMB_STEP=9 BMB_FW=610 BMB_TAG=-intid
check bmnet build/bmnet-intid/BOOTX64.EFI \
	dd187fb37ef3e4f6420cdc0f3ea65b48b9d3b1e52d0507f6df827ec419bf4ae1 \
	BMNET_TAG=-intid
# bmload: sm120-bm-load head 65e16ad. The HW image (b4a5f01, b59636d4) differs
# from it only by the dense gf.pack rebase (65e16ad, QEMU 0.6B PASS).
check bmload build/bmload-intid/BOOTX64.EFI \
	e498e87f6b0ab017519864d246e8fd2e8f81ad76194ad432d772a9f2d06c0ea3 \
	BMLOAD_TAG=-intid
[ $fail = 0 ] && echo "PASS: 5 images byte-identical" || { echo "FAIL"; exit 1; }
