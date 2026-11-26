#!/usr/bin/env bash
# The one model process on this M5: the v2 model server, plus the ssh reverse tunnel that lets the
# 2019 Mac reach it. Full notes: docs/V2_MODEL_SERVER.md.
#
#   scripts/v2/model_server_up.sh [up|keep|status]   (stop everything: scripts/v2/model_server_down.sh)
#
#   up      start the server and the tunnel once (refuses if another model process is running)
#   keep    start a supervisor that restarts the server and the tunnel whenever they die (and the
#           server when it stops answering /health). Starts the server and tunnel too if they are down.
#           Its restarts do not apply the "another model is running" refusal: this server is the
#           shared model, and a restart must not leave every client without it. A warning is logged.
#   status  pids, health, tunnel, supervisor, other model processes (left alone, never touched)
#
# Environment (all optional):
#   CHECKPOINT=runs/v2-smoke/hf   HF checkpoint dir (restart with another one to switch)
#   ENGINE=mlx                    mlx (default: mlx-vlm on runs/v2-mlx/models/<name>-bf16, see the doc)
#                                 or hf (transformers on MPS, the slow reference path)
#   MLX_PATH=...                  the MLX conversion (default derived from CHECKPOINT)
#   MODEL_NAME=...                id clients see in /v1/models (default: last two path parts)
#   PORT=8100                     server port on this M5 (bound 0.0.0.0)
#   MAC=mac2019             the 2019 Mac (ssh)
#   MAC_PORT=8100                 port the tunnel opens on the Mac's loopback
#   NO_TUNNEL=1                   server only (no tunnel, no tunnel checks)
#   NO_TOKEN=1                    no bearer token (default: token required, see below)
#   ALLOW_OTHER_MODELS=1          `up` only: start even though another model process is running
#   KEEP_INTERVAL=15              seconds between supervisor checks
#
# Token: ~/.config/tiny-eyes/model_server_token (created on first start, chmod 600, outside the repo).
#   The server reads it with --token-file; clients take it from TINY_EYES_MODEL_TOKEN. It never
#   appears on a command line: the Mac side gets it through an env file, as env_service_mac2019.sh does.
#
# Only pids this script recorded in runs/v2-model-server/ are ever signalled, and each is checked
# against its expected command line first. Nothing is matched by name for killing.
set -euo pipefail

SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
CHECKPOINT=${CHECKPOINT:-runs/v2-smoke/hf}
MODEL_NAME=${MODEL_NAME:-}
PORT=${PORT:-8100}
MAC=${MAC:-mac2019}  # ssh alias (~/.ssh/config: Host mac2019)
MAC_PORT=${MAC_PORT:-8100}
ENGINE=${ENGINE:-mlx}
if [ "$ENGINE" = hf ]; then DEFAULT_PY=runs/v2-smoke/venv/bin/python; else DEFAULT_PY=runs/v2-mlx/venv/bin/python; fi
PY=${PY:-$DEFAULT_PY}
MLX_PATH=${MLX_PATH:-}
KEEP_INTERVAL=${KEEP_INTERVAL:-15}
STATE=runs/v2-model-server
SERVER_PID=$STATE/server.pid
TUNNEL_PID=$STATE/tunnel.pid
KEEP_PID=$STATE/keep.pid
KEEP_LOG=$STATE/keep.log
TOKEN_FILE=${TINY_EYES_MODEL_TOKEN_FILE:-$HOME/.config/tiny-eyes/model_server_token}
cmd=${1:-up}

mkdir -p "$STATE"

alive() { local f=$1; [ -s "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null; }
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }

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

mac_ok() {
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$MAC" \
    "curl -sf -m 5 -o /dev/null http://127.0.0.1:${MAC_PORT}/health" >/dev/null 2>&1
}

# stop_ours FILE PATTERN: TERM, 15 s, then KILL; only if the recorded pid still has our command line
stop_ours() {
  local file=$1 pattern=$2 pid
  [ -s "$file" ] || return 0
  pid=$(cat "$file")
  if kill -0 "$pid" 2>/dev/null && ps -o command= -p "$pid" | grep -q -- "$pattern"; then
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 15); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null || true
  fi
  rm -f "$file"
}

status() {
  if alive "$KEEP_PID"; then echo "supervisor: running (pid $(cat "$KEEP_PID"), log $KEEP_LOG)"; else echo "supervisor: not running"; fi
  if alive "$SERVER_PID"; then echo "server: up (pid $(cat "$SERVER_PID"), port $PORT)"; else echo "server: down"; fi
  if alive "$TUNNEL_PID"; then echo "tunnel: up (pid $(cat "$TUNNEL_PID"), $MAC:$MAC_PORT -> M5:$PORT)"; else echo "tunnel: down"; fi
  printf 'health: '; health || echo "DOWN"
  if [ -z "${NO_TUNNEL:-}" ]; then printf 'from the Mac: '; mac_ok && echo "HTTP 200 via tunnel" || echo "unreachable"; fi
  echo
  local others; others=$(other_models || true)
  if [ -n "$others" ]; then echo "other model processes on this M5 (not ours, left alone):"; echo "$others" | cut -c1-160; fi
}

# start_server [force]: 0 healthy, 1 failed, 3 refused (another model running and not forced)
start_server() {
  local force=${1:-}
  if alive "$SERVER_PID"; then echo "server already running (pid $(cat "$SERVER_PID"))"; return 0; fi
  local others; others=$(other_models || true)
  if [ -n "$others" ]; then
    if [ -z "$force" ] && [ -z "${ALLOW_OTHER_MODELS:-}" ]; then
      log "refusing to start: another model process is running on this M5 (one MPS model at a time):" >&2
      echo "$others" | cut -c1-160 >&2
      log "wait for it to finish, or rerun with ALLOW_OTHER_MODELS=1 on purpose." >&2
      return 3
    fi
    log "warning: starting the server while another model process runs: $(echo "$others" | head -1 | cut -c1-100)"
  fi
  [ -x "$PY" ] || { log "venv python not found: $PY" >&2; return 1; }
  [ -d "$CHECKPOINT" ] || { log "checkpoint not found: $CHECKPOINT" >&2; return 1; }

  local token_args=()
  if [ -z "${NO_TOKEN:-}" ]; then
    if [ ! -s "$TOKEN_FILE" ]; then
      mkdir -p "$(dirname "$TOKEN_FILE")"
      (umask 077; openssl rand -hex 24 > "$TOKEN_FILE")
      log "created token $TOKEN_FILE"
    fi
    token_args=(--token-file "$TOKEN_FILE")
  fi
  local name_args=()
  if [ -n "$MODEL_NAME" ]; then name_args=(--model-name "$MODEL_NAME"); fi
  local engine_args=(--engine "$ENGINE")
  if [ -n "$MLX_PATH" ]; then engine_args+=(--mlx-path "$MLX_PATH"); fi

  log "starting model server: $CHECKPOINT ($ENGINE) on 0.0.0.0:$PORT (log $STATE/server.log)"
  env HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH=src \
    nohup "$PY" -m tiny_eyes.v2_model_server --checkpoint "$CHECKPOINT" --port "$PORT" \
    --host 0.0.0.0 "${engine_args[@]}" ${name_args[@]+"${name_args[@]}"} ${token_args[@]+"${token_args[@]}"} \
    >> "$STATE/server.log" 2>&1 &
  echo $! > "$SERVER_PID"

  # load can take minutes; wait for /health or for the process to die
  local _
  for _ in $(seq 1 180); do
    if health >/dev/null 2>&1; then break; fi
    if ! alive "$SERVER_PID"; then
      log "server exited during start; last log lines:" >&2
      tail -20 "$STATE/server.log" >&2
      rm -f "$SERVER_PID"
      return 1
    fi
    sleep 5
  done
  if ! health >/dev/null 2>&1; then
    log "server did not answer /health in 15 min; see $STATE/server.log" >&2
    return 1
  fi
  log "server healthy: $(health)"
  return 0
}

# start_tunnel: 0 up, 1 failed
start_tunnel() {
  if alive "$TUNNEL_PID"; then echo "tunnel already up (pid $(cat "$TUNNEL_PID"))"; return 0; fi
  # -R: the Mac's 127.0.0.1:MAC_PORT now lands on this M5's 127.0.0.1:PORT
  nohup ssh -N -o ExitOnForwardFailure=yes -o BatchMode=yes -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=3 -R "127.0.0.1:${MAC_PORT}:127.0.0.1:${PORT}" "$MAC" \
    >> "$STATE/tunnel.log" 2>&1 &
  echo $! > "$TUNNEL_PID"
  sleep 3
  if ! alive "$TUNNEL_PID"; then
    log "tunnel failed; see $STATE/tunnel.log" >&2
    rm -f "$TUNNEL_PID"
    return 1
  fi
  log "tunnel up: $MAC 127.0.0.1:$MAC_PORT -> M5 127.0.0.1:$PORT (pid $(cat "$TUNNEL_PID"))"
  return 0
}

keep_loop() {
  # runs detached as `model_server_up.sh _keep_loop`; logs to keep.log
  local server_fail=0 tunnel_fail=0 tick=0
  trap 'log "supervisor: stop signal, exiting"; exit 0' TERM INT
  log "supervisor: started (pid $$, every ${KEEP_INTERVAL}s)"
  while true; do
    if ! alive "$SERVER_PID"; then
      log "supervisor: server not running, restarting"
      start_server force || log "supervisor: server start failed, retrying in ${KEEP_INTERVAL}s"
      server_fail=0
    elif ! health >/dev/null 2>&1; then
      server_fail=$((server_fail + 1))
      log "supervisor: server alive but /health failed ($server_fail/3)"
      if [ "$server_fail" -ge 3 ]; then
        log "supervisor: server hung, stopping it and restarting"
        stop_ours "$SERVER_PID" "v2_model_server"
        start_server force || true
        server_fail=0
      fi
    else
      server_fail=0
    fi

    if [ -z "${NO_TUNNEL:-}" ]; then
      if ! alive "$TUNNEL_PID"; then
        log "supervisor: tunnel not running, restarting"
        start_tunnel || log "supervisor: tunnel start failed, retrying"
        tunnel_fail=0
      elif [ $((tick % 4)) -eq 0 ]; then
        # every ~minute: the Mac must see the server through the tunnel
        if mac_ok; then
          tunnel_fail=0
        else
          tunnel_fail=$((tunnel_fail + 1))
          log "supervisor: Mac cannot reach the server through the tunnel ($tunnel_fail/2)"
          if [ "$tunnel_fail" -ge 2 ]; then
            log "supervisor: restarting the tunnel"
            stop_ours "$TUNNEL_PID" "ssh -N"
            start_tunnel || true
            tunnel_fail=0
          fi
        fi
      fi
    fi
    tick=$((tick + 1))
    sleep "$KEEP_INTERVAL"
  done
}

case "$cmd" in
  status) status; exit 0 ;;
  _keep_loop) keep_loop; exit 0 ;;
  keep)
    if alive "$KEEP_PID"; then echo "supervisor already running (pid $(cat "$KEEP_PID"))"; status; exit 0; fi
    nohup bash "$SELF" _keep_loop >> "$KEEP_LOG" 2>&1 &
    echo $! > "$KEEP_PID"
    sleep 1
    alive "$KEEP_PID" || { echo "supervisor failed to start; see $KEEP_LOG" >&2; exit 1; }
    # bring up what is down right now, then leave the rest to the loop
    start_server force || true
    [ -n "${NO_TUNNEL:-}" ] || start_tunnel || true
    status
    exit 0
    ;;
  up)
    start_server || exit $?
    if [ -z "${NO_TUNNEL:-}" ]; then start_tunnel || exit 1; fi
    status
    ;;
  *) echo "usage: $0 [up|keep|status]   (stop: scripts/v2/model_server_down.sh)" >&2; exit 2 ;;
esac
