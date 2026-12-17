#!/usr/bin/env bash
# ============================================================================
# scripts/fetch_qwen4.sh - fetch every input the bare-metal Qwen4-35B-A3B ISO
# build needs and is not in the repo, each pinned and SHA-256 verified:
#
#   1. Qwen4 main GGUF   unsloth/Qwen4-35B-A3B-GGUF UD-IQ4_XS shard 1 (20.5 GB) -> GGUF=
#   2. Qwen4 PLE shard   UD-IQ4_XS shard 2 (11.5 GB), byte-identical to alesha-pro's
#                        ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf (reused when cached) -> PLE_GGUF=
#   3. GSP firmware      gsp_ga10x.bin 610.43.02, extracted from NVIDIA's
#                        NVIDIA-Linux-x86_64-610.43.02.run (pins: tests/bmb_blobs.py,
#                        tests/fixtures.py) -> FIRMWARE=
#   4. NVIDIA OGKM src   open-gpu-kernel-modules 610.43.02 (GA102/AD102 booter bindata)
#                        -> 00-engine/baremetal/build/open-gpu-kernel-modules-610.43.02
#   5. MODEL.DAT         Qwen3-0.6B Q8_0 .asmbin built by scripts/ci_fetch_model.sh
#                        (pin: tests/fixtures.py) -> MODEL=
#
# GGUFs go to the Hugging Face cache (hub layout, so hf/llama.cpp see them).
# The .run and firmware go to $LLMASM_CACHE (default ~/.cache/llm.asm).
#
# usage: scripts/fetch_qwen4.sh            # fetch what is missing
#        VERIFY=1 scripts/fetch_qwen4.sh   # also re-hash the large files already present
#        SKIP="model ogkm" scripts/fetch_qwen4.sh   # skip steps: gguf firmware ogkm model
#        TARGET=nvidia-ad10x scripts/fetch_qwen4.sh # RTX 4090 build line (default nvidia-ga10x, RTX 3090)
#
# Needs bash, curl, sha256sum, tar, python3 (venv for numpy when step 5 runs).
# Optional: HF_TOKEN to avoid anonymous Hugging Face rate limits.
# ============================================================================
set -euo pipefail
shopt -s inherit_errexit   # fetch_hf() runs inside $(...)

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BAREMETAL="$ROOT/00-engine/baremetal"
VERIFY="${VERIFY:-0}"
SKIP=" ${SKIP:-} "
HUB="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
CACHE="${LLMASM_CACHE:-$HOME/.cache/llm.asm}"
TARGET="${TARGET:-nvidia-ga10x}"

# --- pins ---------------------------------------------------------------------
REPO=unsloth/Qwen4-35B-A3B-GGUF
REV=3260a77d6f04ad2a5b227b1915b6a1d148140fad
MAIN_PATH=UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
MAIN_SHA=9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832
MAIN_SIZE=20516282464
PLE_PATH=UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
PLE_SHA=419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
PLE_SIZE=11520258240
ALT_PLE_REPO=alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF
ALT_PLE_PATH=ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf

NV_VER=610.43.02
RUN_NAME=NVIDIA-Linux-x86_64-$NV_VER.run
RUN_URL=https://download.nvidia.com/XFree86/Linux-x86_64/$NV_VER/$RUN_NAME
RUN_SIZE=461616501
RUN_SHA=3034a054bb4cdf7752ff8dc272564cb105513804bff53538945901b16ca77463
GSP_SIZE=84277400
GSP_SHA=00da3fd9b41db8afd661c9dcec2a32a31d3c14b93e6d7112d4fb3f46876525ce

OGKM_DIR="$BAREMETAL/build/open-gpu-kernel-modules-$NV_VER"
OGKM_URL=https://codeload.github.com/NVIDIA/open-gpu-kernel-modules/tar.gz/refs/tags/$NV_VER

ASMBIN="$ROOT/models/qwen3-0.6b-q8_0.asmbin"
ASMBIN_SHA=14dc92c18dfd4182be6627558f716b9e7c5ebf9bc657b0ff700304e5a6502796

# --- helpers --------------------------------------------------------------------
log()  { echo "$*" >&2; }
die()  { echo "error: $*" >&2; exit 1; }
skip() { [[ "$SKIP" == *" $1 "* ]]; }
sha_of() { sha256sum "$1" | cut -c1-64; }

# is_good FILE SHA SIZE [force]: size must match; the hash too with VERIFY=1 or force.
is_good() {
    local f="$1" sha="$2" size="$3" force="${4:-0}"
    [[ -f "$f" ]] || return 1
    [[ "$(stat -L -c%s "$f")" == "$size" ]] || return 1
    if [[ "$VERIFY" == 1 || "$force" == 1 ]]; then
        log "  hashing $(basename "$f") ..."
        [[ "$(sha_of "$f")" == "$sha" ]] || return 1
    fi
    return 0
}

need_space() {  # need_space DIR BYTES
    local free; free=$(( $(df -B1 --output=avail "$1" | tail -1) ))
    (( $2 <= free )) || die "need $(( $2 / 1024**3 )) GiB free in $1, have $(( free / 1024**3 )) GiB"
}

# download URL OUT SHA SIZE: resumable curl into OUT.incomplete, verified, then renamed.
download() {
    local url="$1" out="$2" sha="$3" size="$4" part="$2.incomplete" have=0
    shift 4
    [[ -f "$part" ]] && have=$(stat -c%s "$part")
    need_space "$(dirname "$out")" $(( size - have ))
    log "fetch   $url ($(( size / 1000**2 )) MB, resuming at $have bytes)"
    curl -L --fail --retry 10 --retry-delay 5 --retry-all-errors -C - "$@" -o "$part" "$url" ||
        die "download failed; rerun to resume from $part"
    log "  verifying sha256 ..."
    local got; got="$(sha_of "$part")"
    [[ "$got" == "$sha" ]] || die "sha256 mismatch for $url: got $got, want $sha (left as $part; delete it to restart)"
    mv "$part" "$out"
}

repo_dir() { echo "$HUB/models--${1//\//--}"; }

# fetch_hf REPO REV PATH SHA SIZE -> prints the snapshot path of the verified file.
fetch_hf() {
    local repo="$1" rev="$2" path="$3" sha="$4" size="$5"
    local dir; dir="$(repo_dir "$repo")"
    local blob="$dir/blobs/$sha" snap="$dir/snapshots/$rev/$path"
    if is_good "$snap" "$sha" "$size"; then
        log "ok      $repo/$path (cached)"; echo "$snap"; return 0
    fi
    mkdir -p "$dir/blobs" "$dir/refs" "$(dirname "$snap")"
    if ! is_good "$blob" "$sha" "$size"; then
        local auth=()
        [[ -n "${HF_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer $HF_TOKEN")
        download "https://huggingface.co/$repo/resolve/$rev/$path" "$blob" "$sha" "$size" "${auth[@]}"
    fi
    ln -sfn "$(realpath --relative-to="$(dirname "$snap")" "$blob")" "$snap"
    [[ -f "$dir/refs/main" ]] || printf '%s' "$rev" > "$dir/refs/main"
    log "ok      $repo/$path"
    echo "$snap"
}

command -v curl >/dev/null || die "curl not found"
MAIN_FILE="" PLE_FILE="" GSP_FILE="" MODEL_FILE=""

# --- 1+2. Qwen4 GGUFs -------------------------------------------------------------
if ! skip gguf; then
    log "== Qwen4 GGUF"
    for alt in "$(repo_dir "$ALT_PLE_REPO")"/snapshots/*/"$ALT_PLE_PATH"; do
        if is_good "$alt" "$PLE_SHA" "$PLE_SIZE"; then
            log "ok      PLE shard: reusing $ALT_PLE_REPO/$ALT_PLE_PATH (identical to $PLE_PATH)"
            PLE_FILE="$alt"; break
        fi
    done
    [[ -n "$PLE_FILE" ]] || PLE_FILE="$(fetch_hf "$REPO" "$REV" "$PLE_PATH" "$PLE_SHA" "$PLE_SIZE")"
    MAIN_FILE="$(fetch_hf "$REPO" "$REV" "$MAIN_PATH" "$MAIN_SHA" "$MAIN_SIZE")"
fi

# --- 3. GSP firmware 610.43.02 ------------------------------------------------------
if ! skip firmware; then
    log "== GSP firmware $NV_VER"
    GSP_FILE="$CACHE/firmware/$NV_VER/gsp_ga10x.bin"
    if is_good "$GSP_FILE" "$GSP_SHA" "$GSP_SIZE" 1; then
        log "ok      $GSP_FILE (cached)"
    elif is_good "/lib/firmware/nvidia/$NV_VER/gsp_ga10x.bin" "$GSP_SHA" "$GSP_SIZE" 1; then
        GSP_FILE="/lib/firmware/nvidia/$NV_VER/gsp_ga10x.bin"
        log "ok      $GSP_FILE (system)"
    else
        mkdir -p "$CACHE" "$(dirname "$GSP_FILE")"
        RUN="$CACHE/$RUN_NAME"
        is_good "$RUN" "$RUN_SHA" "$RUN_SIZE" 1 || download "$RUN_URL" "$RUN" "$RUN_SHA" "$RUN_SIZE"
        # Only after the pinned hash matched: NVIDIA's own extract-only mode (installs nothing).
        tmp="$(mktemp -d "$CACHE/extract.XXXXXX")"
        trap 'rm -rf "$tmp"' EXIT
        need_space "$CACHE" $(( 2 * 1024**3 ))
        log "  extracting $RUN_NAME (extract only) ..."
        sh "$RUN" --extract-only --target "$tmp/x" >/dev/null || die "extracting $RUN_NAME failed"
        src="$tmp/x/firmware/gsp_ga10x.bin"
        is_good "$src" "$GSP_SHA" "$GSP_SIZE" 1 || die "extracted gsp_ga10x.bin does not match the pin"
        cp "$src" "$GSP_FILE"
        rm -rf "$tmp"; trap - EXIT
        log "ok      $GSP_FILE"
    fi
fi

# --- 4. NVIDIA open-gpu-kernel-modules source (booter bindata) ----------------------
if ! skip ogkm; then
    log "== open-gpu-kernel-modules $NV_VER"
    gen="$OGKM_DIR/src/nvidia/generated"
    want=()
    for chip in GA102 AD102; do
        want+=("$gen/g_bindata_kgspGetBinArchiveBooterLoadUcode_$chip.c"
               "$gen/g_bindata_kgspGetBinArchiveGspRmBoot_$chip.c")
    done
    missing=0
    for f in "${want[@]}"; do [[ -f "$f" ]] || missing=1; done
    if (( missing )); then
        mkdir -p "$BAREMETAL/build"
        need_space "$BAREMETAL/build" $(( 3 * 1024**3 ))
        tgz="$BAREMETAL/build/open-gpu-kernel-modules-$NV_VER.tar.gz"
        log "fetch   $OGKM_URL"
        curl -fL --retry 5 --retry-all-errors -o "$tgz.incomplete" "$OGKM_URL" || die "download failed: $OGKM_URL"
        mv "$tgz.incomplete" "$tgz"
        log "  sha256 $(sha_of "$tgz") (tag $NV_VER; not pinned in the repo)"
        rm -rf "$OGKM_DIR"
        tar -xzf "$tgz" -C "$BAREMETAL/build"
        rm -f "$tgz"
        for f in "${want[@]}"; do [[ -f "$f" ]] || die "missing after extract: $f"; done
    fi
    log "ok      $OGKM_DIR"
fi

# --- 5. MODEL.DAT: Qwen3-0.6B Q8_0 .asmbin ---------------------------------------------
if ! skip model; then
    log "== MODEL.DAT (Qwen3-0.6B Q8_0 .asmbin)"
    MODEL_FILE="$ASMBIN"
    if [[ -f "$ASMBIN" && "$(sha_of "$ASMBIN")" == "$ASMBIN_SHA" ]]; then
        log "ok      $ASMBIN (cached)"
    else
        py=python3
        if ! python3 -c 'import numpy' 2>/dev/null; then
            venv="$ROOT/scratch/venv"
            [[ -x "$venv/bin/python3" ]] || { log "  creating $venv for numpy"; python3 -m venv "$venv"; }
            "$venv/bin/python3" -c 'import numpy' 2>/dev/null || "$venv/bin/pip" install -q numpy
            py="$venv/bin/python3"
        fi
        log "  running scripts/ci_fetch_model.sh 0.6b q8_0"
        ( cd "$ROOT" && PATH="$(dirname "$("$py" -c 'import sys; print(sys.executable)')"):$PATH" \
            bash scripts/ci_fetch_model.sh 0.6b q8_0 ) || die "scripts/ci_fetch_model.sh failed"
        got="$(sha_of "$ASMBIN")"
        [[ "$got" == "$ASMBIN_SHA" ]] || die "$ASMBIN sha256 $got does not match the tests/fixtures.py pin $ASMBIN_SHA; the build's manifest step will reject it"
        log "ok      $ASMBIN"
    fi
fi

# --- summary --------------------------------------------------------------------------
cat <<EOF

All inputs present. Build the ISO (RTX 3090: TARGET=nvidia-ga10x, RTX 4090: TARGET=nvidia-ad10x):

  make -C 00-engine/baremetal iso TARGET=$TARGET \\
    GGUF="${MAIN_FILE:-<skipped>}" \\
    PLE_GGUF="${PLE_FILE:-<skipped>}" \\
    FIRMWARE="${GSP_FILE:-<skipped>}" GSP_FIRMWARE="${GSP_FILE:-<skipped>}" \\
    MODEL="${MODEL_FILE:-<skipped>}" \\
    ISO_OUT=llm-asm-qwen4-$TARGET.iso
EOF
