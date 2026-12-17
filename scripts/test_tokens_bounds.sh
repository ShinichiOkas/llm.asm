#!/usr/bin/env bash
# Regression test for the --tokens bounds check.
#
# ids >= n_vocab used to index embed_tokens out of bounds and segfault.
# Builds a synthetic tiny checkpoint (no HF access, ~seconds), exports it,
# and asserts: out-of-range ids exit 5 with the message; the last valid id
# still runs; the -p text path is unaffected.
#
# Needs: make all (binary present), python3 + numpy, nasm/ld if the binary
# is missing. Safe to run repeatedly.
set -u
cd "$(dirname "$0")/.."

BUILD=${BUILD:-build}
BIN="$BUILD/asm-llm"
if [ ! -x "$BIN" ]; then
    echo "test_tokens_bounds: building $BIN first"
    make inference >/dev/null 2>&1 || { echo "FAIL: cannot build asm-llm"; exit 1; }
fi

DIR=build/ci/test-tokens
SRC="$DIR/synth-tiny"
ASMBIN="$DIR/tiny-q8_0.asmbin"

python3 scripts/make_synth_hf.py --out "$SRC" --shape tiny >/dev/null || {
    echo "FAIL: make_synth_hf.py exited nonzero"; exit 1; }
python3 scripts/export_weights.py --model-dir "$SRC" --out "$ASMBIN" \
    --max-seq-len 512 >/dev/null || { echo "FAIL: export_weights.py exited nonzero"; exit 1; }

fail=0
check() { # check <label> <exit-expected> <grep-pattern|->
    local label="$1" want="$2" pat="$3"
    out=$("$BIN" -m "$ASMBIN" "${@:4}" 2>&1); rc=$?
    ok=1
    [ "$rc" -eq "$want" ] || { ok=0; echo "FAIL $label: exit $rc, want $want"; }
    [ "$pat" = "-" ] || echo "$out" | grep -q "$pat" || { ok=0; echo "FAIL $label: message mismatch"; }
    [ "$ok" = 1 ] && echo "PASS $label: exit $rc"
    [ "$ok" = 1 ] || { echo "$out" | head -2 | sed 's/^/     /'; fail=1; }
}

# ids past n_vocab reject with exit 5 before any embedding lookup
check "id past n_vocab (999999)"    5 "out of range: 999999"        --tokens 5,999999 -n 4 -t 1
check "huge id (5000000000)"        5 "out of range: 5000000000"    --tokens 5000000000 -n 4 -t 1
check "last valid id (151935) runs" 0 "-"                           --tokens 0,151935 -n 4 -t 1
check "-p text path unchanged"      0 "-"                           -p hi -n 4 -t 1

[ "$fail" = 0 ] || { echo "test_tokens_bounds: FAILURES"; exit 1; }
echo "test_tokens_bounds: all passed"
