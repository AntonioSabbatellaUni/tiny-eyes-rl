#!/usr/bin/env bash
# vLLM OpenAI-compatible server on the GPU box for screening and frozen eval. Loopback only (127.0.0.1).
#   box_vllm.sh start <model_dir> <served_name> [gpu_util]     start (idempotent for the same name)
#   box_vllm.sh serve <model_dir> <served_name> [gpu_util]     foreground (Modal)
#   box_vllm.sh wait                                           block until /v1/models answers (max 20 min)
#   box_vllm.sh stop                                           stop the server this script started
#   box_vllm.sh status
#
# Decoding contract (frozen v2 prompt/parser, same as the MiniWoB screen): the checkpoint's config.json
# EOS is <|endoftext|> only, so the chat turn terminator <|im_end|> is added to eos_token_id here
# (--override-generation-config). Without it the model writes a fake next turn into its reply.
# The ids are read from the model's own tokenizer (EOS_IDS=a,b overrides, for tests).
#
# Env: PORT (18010; 8000 is taken by the vast template caddy proxy), MAX_LEN (8192), MM_IMAGES (8, screenshot policy initial+on_demand needs >= 5),
#      VLLM (/venv/main/bin/vllm), PY (/venv/main/bin/python), STATE (/workspace/vllm), LOGS (/workspace/logs),
#      PRINT_ONLY=1 prints the command and starts nothing.
set -euo pipefail
PORT=${PORT:-18010}
host=127.0.0.1
MAX_LEN=${MAX_LEN:-8192}
MM_IMAGES=${MM_IMAGES:-8}
VLLM=${VLLM:-/venv/main/bin/vllm}
PY=${PY:-/venv/main/bin/python}
STATE=${STATE:-/workspace/vllm}
LOGS=${LOGS:-/workspace/logs}
PID_FILE=$STATE/server.pid
NAME_FILE=$STATE/served_name
cmd=${1:-status}

say() { echo "$(date +%T) $*"; }

eos_ids() {  # <|endoftext|>,<|im_end|> ids from the model's tokenizer
  if [ -n "${EOS_IDS:-}" ]; then echo "$EOS_IDS"; return; fi
  "$PY" -c '
import sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)
ids = [tok.convert_tokens_to_ids(t) for t in ("<|endoftext|>", "<|im_end|>")]
assert all(isinstance(i, int) and i > 0 for i in ids), ids
print(",".join(str(i) for i in ids))' "$1"
}

serve() {
  local model=$1 name=$2 util=$3 ids=$4
  shift 4
  exec "$@" "$VLLM" serve "$model" --served-model-name "$name" --host "$host" --port "$PORT" \
    --max-model-len "$MAX_LEN" --gpu-memory-utilization "$util" --dtype bfloat16 \
    --limit-mm-per-prompt "{\"image\": $MM_IMAGES}" \
    --override-generation-config "{\"eos_token_id\": [$ids]}"
}

alive() { [ -s "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }

case "$cmd" in
  serve)
    model=${2:?model dir}; name=${3:?served name}; util=${4:-0.85}
    ids=$(eos_ids "$model")
    host=${VLLM_HOST:-127.0.0.1}
    serve "$model" "$name" "$util" "$ids"
    ;;
  start)
    model=${2:?model dir}; name=${3:?served name}; util=${4:-0.85}
    [ -d "$model" ] || [ "${PRINT_ONLY:-0}" = 1 ] || { say "model dir missing: $model"; exit 1; }
    if [ "${PRINT_ONLY:-0}" = 1 ]; then
      ids=${EOS_IDS:-"<eos ids from tokenizer>"}
      printf 'setsid %q serve %q --served-model-name %q --host 127.0.0.1 --port %q --max-model-len %q' \
        "$VLLM" "$model" "$name" "$PORT" "$MAX_LEN"
      printf ' --gpu-memory-utilization %q --dtype bfloat16 --limit-mm-per-prompt %q' "$util" "{\"image\": $MM_IMAGES}"
      printf ' --override-generation-config %q > %q 2>&1 &\n' "{\"eos_token_id\": [$ids]}" "$LOGS/vllm_$name.log"
      exit 0
    fi
    mkdir -p "$STATE" "$LOGS"
    if alive && [ "$(cat "$NAME_FILE" 2>/dev/null)" = "$name" ]; then say "vLLM already serving $name on :$PORT"; exit 0; fi
    if alive; then say "another vLLM is running ($(cat "$NAME_FILE")): stop it first"; exit 1; fi
    ids=$(eos_ids "$model")
    say "vLLM $name from $model on 127.0.0.1:$PORT (eos ids $ids, gpu util $util)"
    serve "$model" "$name" "$util" "$ids" setsid \
      > "$LOGS/vllm_$name.log" 2>&1 < /dev/null &
    echo $! > "$PID_FILE"
    echo "$name" > "$NAME_FILE"
    ;;
  wait)
    for _ in $(seq 120); do
      if curl -sf -m 5 "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then
        say "vLLM up: $(curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" | "$PY" -c 'import json,sys; print([m["id"] for m in json.load(sys.stdin)["data"]])')"
        exit 0
      fi
      alive || { say "vLLM exited (see $LOGS/vllm_$(cat "$NAME_FILE" 2>/dev/null).log)"; exit 1; }
      sleep 10
    done
    say "vLLM not up after 20 min"; exit 1
    ;;
  stop)
    if alive; then
      pid=$(cat "$PID_FILE")
      kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
      for _ in $(seq 30); do kill -0 "$pid" 2>/dev/null || break; sleep 2; done
      kill -0 "$pid" 2>/dev/null && kill -KILL -- "-$pid" 2>/dev/null || true
      say "vLLM $(cat "$NAME_FILE" 2>/dev/null) stopped"
    else
      say "no vLLM started by this script"
    fi
    rm -f "$PID_FILE" "$NAME_FILE"
    ;;
  status)
    if alive; then say "vLLM running: $(cat "$NAME_FILE") pid $(cat "$PID_FILE")"; else say "vLLM not running"; fi
    ;;
  *) echo "usage: box_vllm.sh {start|serve} <model_dir> <served_name> [gpu_util] | wait | stop | status" >&2; exit 2 ;;
esac
