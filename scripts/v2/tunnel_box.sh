#!/usr/bin/env bash
# SSH tunnels between this M5 and the GPU box. The M5 is the only hop: the box never gets a route or a key
# to the 2019 Mac, and the Mac never gets one to the box.
#
#   scripts/v2/tunnel_box.sh up <box_host> <box_ssh_port>      |  down  |  status
#
# One ssh process to the box (key ~/.ssh/vast_ai_ed25519, BatchMode, ServerAlive*):
#   box 127.0.0.1:19201  -R->  M5 127.0.0.1:19201  -L->  2019 Mac tey-env-server (MiniWoB env pool, bearer token)
#   M5  127.0.0.1:18000  -L->  box 127.0.0.1:8000  (vLLM, scripts/v2/box_vllm.sh)
# The M5-side ends of the Mac forwards come from scripts/v2/tunnel_mac2019.sh (ensured here first).
# Extra Mac forwards, each only when the M5 port has no listener yet (ssh -L to the Mac):
#   M5 7780  -> Mac 7780  WebArena shopping_admin (eval)
#   M5 3311  -> Mac 3301  WebShop synthetic goals (screening pool; held-out WebShop is the human set on 3310)
# Nothing listens on a public interface: every forward binds 127.0.0.1.
# ENV_HOST=box (PILOT_ENV_HOST=box): the env pool and WebShop run on the box itself, so no Mac forward at
# all; the one ssh carries the vLLM forward and M5 3311 -L-> box 127.0.0.1:3301 (WebShop screen).
#
# Env: ENV_HOST (mac2019|box), MAC (mac2019), SSH_KEY (~/.ssh/vast_ai_ed25519), ENV_PORT (19201), VLLM_FWD (18000),
#      PRINT_ONLY=1 prints what would run.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
MAC=${MAC:-mac2019}  # ssh alias (~/.ssh/config: Host mac2019)
SSH_KEY=${SSH_KEY:-$HOME/.ssh/vast_ai_ed25519}
ENV_PORT=${ENV_PORT:-19201}
VLLM_FWD=${VLLM_FWD:-18000}
VLLM_BOX=${VLLM_BOX:-18010}
WA_PORT=${WA_PORT:-7780}
WS_TRAIN_PORT=${WS_TRAIN_PORT:-3311}
WS_TRAIN_REMOTE=${WS_TRAIN_REMOTE:-3301}
ENV_HOST=${ENV_HOST:-mac2019}
cmd=${1:-status}
HOST=${2:-}; SSH_PORT=${3:-}

mark() { echo "^ssh -f -N .*-L 127[.]0[.]0[.]1:${VLLM_FWD}:127[.]0[.]0[.]1:${VLLM_BOX} .*root@${HOST//./[.]}$"; }
running() { [ -n "$HOST" ] && pgrep -f "$(mark)" >/dev/null 2>&1; }
listening() { lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1; }

case "$cmd" in
  up)
    [ -n "$HOST" ] && [ -n "$SSH_PORT" ] || { echo "usage: $0 up <box_host> <box_ssh_port>" >&2; exit 2; }
    box_ssh=(-o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=15
             -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -i "$SSH_KEY" -p "$SSH_PORT")
    cmd_ssh=(ssh -f -N "${box_ssh[@]}" -o ExitOnForwardFailure=yes
             -o ServerAliveInterval=5 -o TCPKeepAlive=yes -o ServerAliveCountMax=6
             -R "127.0.0.1:${ENV_PORT}:127.0.0.1:${ENV_PORT}"
             -L "127.0.0.1:${VLLM_FWD}:127.0.0.1:${VLLM_BOX}"
             "root@${HOST}")
    if [ "$ENV_HOST" = box ]; then
      cmd_ssh=(ssh -f -N "${box_ssh[@]}" -o ExitOnForwardFailure=yes
               -o ServerAliveInterval=5 -o TCPKeepAlive=yes -o ServerAliveCountMax=6
               -L "127.0.0.1:${VLLM_FWD}:127.0.0.1:${VLLM_BOX}"
               -L "127.0.0.1:${WS_TRAIN_PORT}:127.0.0.1:${WS_TRAIN_REMOTE}"
               "root@${HOST}")
    fi
    if [ "${PRINT_ONLY:-0}" = 1 ]; then
      [ "$ENV_HOST" = box ] && { printf '%q ' "${cmd_ssh[@]}"; echo; exit 0; }
      echo "$REPO/scripts/v2/tunnel_mac2019.sh up   # M5 -> Mac: $ENV_PORT and 3310 (existing)"
      echo "ssh -L 7780:127.0.0.1:7780 $MAC   # only if M5 has no 7780 listener (WebArena)"
      echo "ssh -L 3311:127.0.0.1:3301 $MAC   # only if M5 has no 3311 listener (WebShop synthetic)"
      printf '%q ' "${cmd_ssh[@]}"; echo
      exit 0
    fi
    [ "$ENV_HOST" = box ] || "$REPO/scripts/v2/tunnel_mac2019.sh" up > /dev/null
    if [ "$ENV_HOST" = box ] && ! running && listening "$WS_TRAIN_PORT"; then
      echo "M5 port $WS_TRAIN_PORT is already in use (a stale Mac WebShop forward?); close it before a box-mode run" >&2; exit 1
    fi
    if [ "$ENV_HOST" != box ] && ! listening "$WA_PORT"; then
      ssh -f -N -o ExitOnForwardFailure=yes -o BatchMode=yes -o ServerAliveInterval=5 -o TCPKeepAlive=yes \
          -L "$WA_PORT:127.0.0.1:$WA_PORT" "$MAC" && echo "WebArena: M5 $WA_PORT -> Mac $WA_PORT"
    fi
    if [ "$ENV_HOST" != box ] && ! listening "$WS_TRAIN_PORT"; then
      ssh -f -N -o ExitOnForwardFailure=yes -o BatchMode=yes -o ServerAliveInterval=5 -o TCPKeepAlive=yes \
          -L "$WS_TRAIN_PORT:127.0.0.1:$WS_TRAIN_REMOTE" "$MAC" && echo "WebShop synthetic: M5 $WS_TRAIN_PORT -> Mac $WS_TRAIN_REMOTE"
    fi
    if running; then
      # /health may require authentication. A 401 still proves the reverse forward reaches the pool.
      code=$(ssh "${box_ssh[@]}" "root@$HOST" \
        "curl -sS --max-time 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:$ENV_PORT/health" </dev/null) || code=
      case "$code" in 200|401) echo "box tunnel already up"; exit 0 ;; esac
      pkill -f "$(mark)" || true
      for _ in 1 2 3 4 5; do
        running || break
        sleep 1
      done
    fi
    "${cmd_ssh[@]}"
    echo "box tunnel up: box $ENV_PORT -> M5 $ENV_PORT -> Mac env; M5 $VLLM_FWD -> box vLLM"
    ;;
  down)
    if [ -n "$HOST" ] && running; then pkill -f "$(mark)" && echo "box tunnel down"; else echo "box tunnel not running"; fi
    ;;
  status)
    if [ -n "$HOST" ] && running; then echo "box tunnel: up"; else echo "box tunnel: down"; fi
    listening "$ENV_PORT" && echo "M5 $ENV_PORT (Mac env): listening" || echo "M5 $ENV_PORT (Mac env): DOWN"
    listening "$VLLM_FWD" && echo "M5 $VLLM_FWD (box vLLM): listening" || echo "M5 $VLLM_FWD (box vLLM): down (ok before vllm starts)"
    ;;
  *) echo "usage: $0 up <host> <port> | down <host> | status <host>" >&2; exit 2 ;;
esac
