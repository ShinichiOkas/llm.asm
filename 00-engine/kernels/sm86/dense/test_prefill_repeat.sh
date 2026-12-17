#!/usr/bin/env bash
# Smoke test: repeats the prompts that exposed the SM120 batched-prefill races in
# PORTING_SM120.md 3.4, 3.6 and 3.7. They showed only on Qwen3-4B-Q4_K_M, as a changed
# token stream or an Xid 13 in 1 of 5 to 1 of 780 prefills, so one run proves nothing.
# A PASS means these RUNS + TURNS prefills did not reproduce them, not that the races
# are gone: other prompts, models and chunk shapes are not covered.
#
# usage: test_prefill_repeat.sh ENGINE MODEL [RUNS] [TURNS]
#   1. RUNS greedy 64-token runs of the 25-sentence prompt (one prefill chunk):
#      every run must print the same token IDs.
#   2. One --chat process with TURNS prefills of the 30-sentence prompt (429 tokens,
#      one chunk), one token each: every turn must finish with the same token.
#   3. No new "NVRM: Xid" line in dmesg. Set DMESG="sudo -n dmesg" when dmesg needs
#      root; without a readable dmesg this check is skipped with a note.
# RUNS=40 and TURNS=1000 (the defaults) take about 80 seconds on an RTX 5090. A run that
# faults hangs in its GPU wait until the timeout (60 s per run, 300 s for the chat process).
set -u
usage="usage: test_prefill_repeat.sh ENGINE MODEL [RUNS] [TURNS]"
E=${1:?$usage}
M=${2:?$usage}
RUNS=${3:-40}
TURNS=${4:-1000}
DMESG=${DMESG:-dmesg}
tmp=$(mktemp -d) || exit 2
trap 'rm -rf "$tmp"' EXIT

prompt() {  # the S-sentence prompt PORTING_SM120.md uses
    local s="" i
    for ((i = 0; i < $1; i++)); do s+="The quick brown fox jumps over the lazy dog number $i. "; done
    echo "${s}Summarize the text above."
}
streams() {  # one line per distinct token stream: count x checksum
    sort "$1" | uniq -c | while read -r c line; do
        case $line in
            Gen*) echo "    $c x $(printf %s "$line" | cksum | cut -d' ' -f1)" ;;
            *) echo "    $c x $line" ;;
        esac
    done
}
t0=$($DMESG 2>/dev/null | awk -F'[][]' 'END { printf "%.6f\n", $2 }')  # time of the last kernel log line
fail=0

p=$(prompt 25)
for ((r = 0; r < RUNS; r++)); do
    timeout 60 "$E" -m "$M" --kv-fp16 --tokens --temp 0 -n 64 -p "$p" 2>&1 >/dev/null |
        grep -a "Gen token IDs" || echo "run $r printed no token IDs"
done > "$tmp/runs"
n=$(sort -u "$tmp/runs" | wc -l)
echo "25-sentence prompt, $RUNS runs, $n distinct stream(s):"
streams "$tmp/runs"
[ "$n" -eq 1 ] || fail=1

p=$(prompt 30)
for ((t = 0; t < TURNS; t++)); do printf '%s\n/clear\n' "$p"; done > "$tmp/chat"
echo /quit >> "$tmp/chat"
timeout 300 "$E" -m "$M" --kv-fp16 --chat --tokens -n 1 < "$tmp/chat" 2>&1 |
    grep -a "Gen token IDs" > "$tmp/turns"
got=$(wc -l < "$tmp/turns")
n=$(sort -u "$tmp/turns" | wc -l)
echo "30-sentence prompt, $got/$TURNS turns, $n distinct token(s):"
streams "$tmp/turns"
[ "$got" -eq "$TURNS" ] && [ "$n" -eq 1 ] || fail=1

if $DMESG >/dev/null 2>&1; then
    $DMESG | awk -F'[][]' -v t0="$t0" '/NVRM: Xid/ && $2 + 0 > t0' > "$tmp/xid"
    echo "new Xid lines: $(wc -l < "$tmp/xid")"
    cat "$tmp/xid"
    [ -s "$tmp/xid" ] && fail=1
else
    echo "Xid check skipped: '$DMESG' cannot read the kernel log (try DMESG=\"sudo -n dmesg\")"
fi

if [ "$fail" -eq 0 ]; then echo "[PASS] test_prefill_repeat (smoke test)"; else echo "[FAIL] test_prefill_repeat"; fi
exit "$fail"
