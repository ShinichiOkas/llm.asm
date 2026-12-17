#!/bin/sh
# All products, JSONL evidence and temporary files go into a new output dir.
set -eu
if [ "$#" -ne 2 ]; then
    echo "usage: sh verify_repo.sh ENGINE_CHECKOUT NEW_OUTPUT_DIR" >&2
    exit 2
fi
src=$(cd "$1" && pwd)
tool=$(cd "$(dirname "$0")" && pwd)
mkdir "$2"
out=$(cd "$2" && pwd)
mkdir -p "$out/tmp" "$out/07" "$out/q4k" "$out/08"
export TMPDIR="$out/tmp" PYTHONDONTWRITEBYTECODE=1
NVDISASM=$(command -v "${NVDISASM:-nvdisasm}")
export NVDISASM

(cd "$tool" && python3 -B -m unittest -v)
make -C "$src/07-gpu-sass" BUILD="$out/07" all "$out/07/test_gguf_loader"
# 'make test-hello' would launch the kernel. Assemble just the host object.
nasm -Werror -f elf64 -I"$src/07-gpu-sass/" "$src/07-gpu-sass/test_hello.asm" -o "$out/07/test_hello.o"
make -C "$src/07-gpu-sass/q4k" BUILD="$out/q4k" all
make -C "$src/08-qwen35-moe" BUILD="$out/08" all

status=0
for arch in SM86 SM89; do
    python3 -B "$tool/sass.py" verify --arch "$arch" --nvdisasm "$NVDISASM" --json \
        "$out/07" "$out/q4k" "$out/08" > "$out/$arch.jsonl" || status=$?
    tail -n 1 "$out/$arch.jsonl"
    [ "$status" -lt 2 ] || exit "$status"
done
exit "$status"
