#!/usr/bin/env bash
# Stop the v2 model server and its tunnel, the two pids that scripts/v2/model_server_up.sh recorded.
#
#   scripts/v2/model_server_down.sh
#
# Each recorded pid is checked against its expected command line before a signal is sent, so a
# reused pid is never killed. The server gets SIGTERM and 30 s to exit (the MPS memory is freed by
# process exit), then SIGKILL only if it is still there. Nothing is matched by name.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
STATE=runs/v2-model-server
MAC_PORT=${MAC_PORT:-8100}

stop_pid() {  # stop_pid FILE PATTERN LABEL
  local file=$1 pattern=$2 label=$3
  if [ ! -s "$file" ]; then echo "$label: no pid file"; return 0; fi
  local pid; pid=$(cat "$file")
  if ! kill -0 "$pid" 2>/dev/null; then echo "$label: pid $pid not running"; rm -f "$file"; return 0; fi
  if ! ps -o command= -p "$pid" | grep -q -- "$pattern"; then
    echo "$label: pid $pid is not ours any more ($(ps -o command= -p "$pid" | cut -c1-80)); not touched" >&2
    rm -f "$file"
    return 1
  fi
  kill -TERM "$pid"
  for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  if kill -0 "$pid" 2>/dev/null; then
    echo "$label: pid $pid still alive after 30 s, SIGKILL"
    kill -KILL "$pid" 2>/dev/null || true
  fi
  rm -f "$file"
  echo "$label: stopped (pid $pid)"
}

# the supervisor first, or it would restart what is stopped next
stop_pid "$STATE/keep.pid" "model_server_up.sh _keep_loop" "supervisor"
stop_pid "$STATE/tunnel.pid" "ssh -N .*-R 127.0.0.1:${MAC_PORT}:" "tunnel"
stop_pid "$STATE/server.pid" "tiny_eyes.v2_model_server" "server"
