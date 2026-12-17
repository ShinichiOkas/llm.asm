#!/usr/bin/env bash
# ============================================================================
# run_cpu.sh — Qwen3-0.6B on this machine's CPU as an OpenAI-compatible server.
#
# usage: ./run_cpu.sh [options]
#   (no options)   serve http://127.0.0.1:8080/v1 (chat/completions, completions, models)
#   --host IP      bind address        (default 127.0.0.1; 0.0.0.0 = whole LAN)
#   --port N       port                (default 8080, or the next free one)
#   -t N           CPU threads         (default: auto)
#   --chat         chat in this terminal instead of serving (quit with Ctrl-D)
#   -h             this help
#
# The first run installs what is missing (scripts/install_linux.sh: apt
# packages, the ~610 MB model, the build). Stop the server with Ctrl-C.
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD

HOST=127.0.0.1 PORT=8080 PORT_SET=0 THREADS= CHAT=0
MODEL_ID=qwen3-0.6b
export ASM_LLM_MODEL=$ROOT/models/qwen3-0.6b-q8_0.asmbin
export ASM_LLM_BIN=$ROOT/build/asm-llm
SERVER_DIR=00-engine/runtime/http-server
SERVER=$SERVER_DIR/build/asm-llm-server

usage() { sed -n '/^# usage/,/^# The first/p' "$0" | sed 's/^# \{0,1\}//' | sed '$d'; }
while (($#)); do
  case $1 in
    --host) HOST=${2:?--host needs a value}; shift 2 ;;
    --port) PORT=${2:?--port needs a value}; PORT_SET=1; shift 2 ;;
    -t)     THREADS=${2:?-t needs a value}; shift 2 ;;
    --chat) CHAT=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# First run (or a missing piece): packages, model, build.
if [[ ! -f $ASM_LLM_MODEL ]] || ! command -v nasm >/dev/null; then
  scripts/install_linux.sh
fi

# Rebuild only what changed (quiet when everything is up to date).
isa=()
grep -qw avx2 /proc/cpuinfo || isa=(SSE2=1)
make -s "${isa[@]}" inference >/dev/null

if ((CHAT)); then
  echo "chat with $MODEL_ID: type a message and press Enter. Quit with Ctrl-D."
  exec "$ASM_LLM_BIN" -m "$ASM_LLM_MODEL" --pretok --chat ${THREADS:+-t "$THREADS"}
fi

make -s -C "$SERVER_DIR" >/dev/null

# Something already listening on the port? Take the next free one, unless --port was given.
port_busy() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
if port_busy "$PORT"; then
  ((PORT_SET)) && { echo "port $PORT is already in use: pick another with --port" >&2; exit 1; }
  echo "port $PORT is already in use, looking for a free one" >&2
  while port_busy "$PORT"; do PORT=$((PORT + 1)); done
fi
export ASM_LLM_THREADS=$THREADS
url_host=$HOST; [[ $HOST == 0.0.0.0 ]] && url_host=$(hostname -I | awk '{print $1}')
cat <<EOF
OpenAI-compatible server: http://$url_host:$PORT/v1   (model "$MODEL_ID", Ctrl-C to stop)
  curl http://$url_host:$PORT/v1/chat/completions -H 'Content-Type: application/json' \\
    -d '{"model":"$MODEL_ID","messages":[{"role":"user","content":"Hello!"}]}'
EOF
exec "$SERVER" --engine "$ROOT/01-qwen3-inference/openai_adapter.py" --model "$MODEL_ID" \
  --template qwen3 --host "$HOST" --port "$PORT"
