#!/usr/bin/env bash
# The one model process on this M5: the v2 model server, plus the ssh reverse tunnel that lets the
# 2019 Mac reach it. Full notes: docs/V2_MODEL_SERVER.md.
#
#   scripts/v2/model_server_up.sh [up|status]     (down: scripts/v2/model_server_down.sh)
#
# Environment (all optional):
#   CHECKPOINT=runs/v2-smoke/hf   HF checkpoint dir (restart with another one to switch)
#   ENGINE=mlx                    mlx (default: mlx-vlm on runs/v2-mlx/models/<name>-bf16, see the doc)
#                                 or hf (transformers on MPS, the slow reference path)
#   MLX_PATH=...                  the MLX conversion (default derived from CHECKPOINT)
#   MODEL_NAME=...                id clients see in /v1/models (default: last two path parts)
#   PORT=8100                     server port on this M5 (bound 0.0.0.0)
#   MAC=100.82.143.17             the 2019 Mac (ssh)
#   MAC_PORT=8100                 port the tunnel opens on the Mac's loopback
#   NO_TUNNEL=1                   start the server only
#   NO_TOKEN=1                    no bearer token (default: token required, see below)
#   ALLOW_OTHER_MODELS=1          start even though another model process is running (do not, by default)
#
# Token: ~/.config/tiny-eyes/model_server_token (created on first start, chmod 600, outside the repo).
#   The server reads it with --token-file; clients take it from TINY_EYES_MODEL_TOKEN. It never
#   appears on a command line: the Mac side gets it through an env file, as env_service_mac2019.sh does.
#
# Only the pids this script recorded in runs/v2-model-server/ are ever stopped. Nothing is matched
# by name for killing; other people's model processes are reported, never touched.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
CHECKPOINT=${CHECKPOINT:-runs/v2-smoke/hf}
MODEL_NAME=${MODEL_NAME:-}
PORT=${PORT:-8100}
MAC=${MAC:-100.82.143.17}
MAC_PORT=${MAC_PORT:-8100}
ENGINE=${ENGINE:-mlx}
if [ "$ENGINE" = hf ]; then DEFAULT_PY=runs/v2-smoke/venv/bin/python; else DEFAULT_PY=runs/v2-mlx/venv/bin/python; fi
PY=${PY:-$DEFAULT_PY}
MLX_PATH=${MLX_PATH:-}
STATE=runs/v2-model-server
SERVER_PID=$STATE/server.pid
TUNNEL_PID=$STATE/tunnel.pid
TOKEN_FILE=${TINY_EYES_MODEL_TOKEN_FILE:-$HOME/.config/tiny-eyes/model_server_token}
cmd=${1:-up}

mkdir -p "$STATE"

alive() { local f=$1; [ -s "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null; }

# Processes that hold a model: python or llama-server with one of our model entry points. Shell
# wrappers that merely mention these strings are not counted.
other_models() {
  ps -axo pid=,command= | awk -v self="$$" -v server="$(cat "$SERVER_PID" 2>/dev/null || echo 0)" '
    $1 != self && $1 != server && $0 ~ /(python[0-9.]*|llama-server)/ &&
    $0 ~ /(runs\/v2-smoke\/hf|runs\/weights|miniwob_screen|webarena_rollouts|webshop_rollouts|daytoday_bench|rollout_model|v2_model_server|tiny_eyes\.v2_demo|vllm serve|run_grpo)/ &&
    $0 !~ /model_server_(up|down)/ { print }'
}

health() {
  # the token goes through a curl config on a file descriptor: never in argv
  if [ -r "$TOKEN_FILE" ] && [ -z "${NO_TOKEN:-}" ]; then
    curl -sf -m 5 --config <(printf 'header = "Authorization: Bearer %s"\n' "$(cat "$TOKEN_FILE")") \
      "http://127.0.0.1:$PORT/health" || return 1
  else
    curl -sf -m 5 "http://127.0.0.1:$PORT/health" || return 1
  fi
}

status() {
  if alive "$SERVER_PID"; then echo "server: up (pid $(cat "$SERVER_PID"), port $PORT)"; else echo "server: down"; fi
  if alive "$TUNNEL_PID"; then echo "tunnel: up (pid $(cat "$TUNNEL_PID"), $MAC:$MAC_PORT -> M5:$PORT)"; else echo "tunnel: down"; fi
  printf 'health: '; health || echo "DOWN"
  echo
  local others; others=$(other_models || true)
  if [ -n "$others" ]; then echo "other model processes on this M5 (not ours, left alone):"; echo "$others" | cut -c1-160; fi
}

case "$cmd" in
  status) status; exit 0 ;;
  up) ;;
  *) echo "usage: $0 [up|status]   (stop: scripts/v2/model_server_down.sh)" >&2; exit 2 ;;
esac

if alive "$SERVER_PID"; then
  echo "server already running (pid $(cat "$SERVER_PID"))"
else
  others=$(other_models || true)
  if [ -n "$others" ] && [ -z "${ALLOW_OTHER_MODELS:-}" ]; then
    echo "refusing to start: another model process is running on this M5 (one MPS model at a time):" >&2
    echo "$others" | cut -c1-160 >&2
    echo "wait for it to finish, or rerun with ALLOW_OTHER_MODELS=1 on purpose." >&2
    exit 3
  fi
  [ -x "$PY" ] || { echo "venv python not found: $PY" >&2; exit 1; }
  [ -d "$CHECKPOINT" ] || { echo "checkpoint not found: $CHECKPOINT" >&2; exit 1; }

  token_args=()
  if [ -z "${NO_TOKEN:-}" ]; then
    if [ ! -s "$TOKEN_FILE" ]; then
      mkdir -p "$(dirname "$TOKEN_FILE")"
      umask 077
      openssl rand -hex 24 > "$TOKEN_FILE"
      echo "created token $TOKEN_FILE"
    fi
    token_args=(--token-file "$TOKEN_FILE")
  fi
  name_args=()
  if [ -n "$MODEL_NAME" ]; then name_args=(--model-name "$MODEL_NAME"); fi

  echo "starting model server: $CHECKPOINT ($ENGINE) on 0.0.0.0:$PORT (log $STATE/server.log)"
  engine_args=(--engine "$ENGINE")
  if [ -n "$MLX_PATH" ]; then engine_args+=(--mlx-path "$MLX_PATH"); fi
  env HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=src \
    nohup "$PY" -m tiny_eyes.v2_model_server --checkpoint "$CHECKPOINT" --port "$PORT" \
    --host 0.0.0.0 "${engine_args[@]}" ${name_args[@]+"${name_args[@]}"} ${token_args[@]+"${token_args[@]}"} \
    >> "$STATE/server.log" 2>&1 &
  echo $! > "$SERVER_PID"

  # load can take minutes; wait for /health or for the process to die
  for _ in $(seq 1 180); do
    if health >/dev/null 2>&1; then break; fi
    if ! alive "$SERVER_PID"; then
      echo "server exited during start; last log lines:" >&2
      tail -20 "$STATE/server.log" >&2
      rm -f "$SERVER_PID"
      exit 1
    fi
    sleep 5
  done
  health >/dev/null 2>&1 || { echo "server did not answer /health in 15 min; see $STATE/server.log" >&2; exit 1; }
  echo "server healthy: $(health)"
fi

if [ -z "${NO_TUNNEL:-}" ]; then
  if alive "$TUNNEL_PID"; then
    echo "tunnel already up (pid $(cat "$TUNNEL_PID"))"
  else
    # -R: the Mac's 127.0.0.1:MAC_PORT now lands on this M5's 127.0.0.1:PORT
    nohup ssh -N -o ExitOnForwardFailure=yes -o BatchMode=yes -o ServerAliveInterval=30 \
      -o ServerAliveCountMax=3 -R "127.0.0.1:${MAC_PORT}:127.0.0.1:${PORT}" "$MAC" \
      >> "$STATE/tunnel.log" 2>&1 &
    echo $! > "$TUNNEL_PID"
    sleep 3
    if ! alive "$TUNNEL_PID"; then
      echo "tunnel failed; see $STATE/tunnel.log" >&2
      rm -f "$TUNNEL_PID"
      exit 1
    fi
    echo "tunnel up: $MAC 127.0.0.1:$MAC_PORT -> M5 127.0.0.1:$PORT (pid $(cat "$TUNNEL_PID"))"
  fi
  printf 'from the Mac (loopback, via tunnel): '
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$MAC" \
    "curl -s -o /dev/null -m 5 -w 'HTTP %{http_code}\n' http://127.0.0.1:${MAC_PORT}/health" || echo "unreachable"
fi
status
