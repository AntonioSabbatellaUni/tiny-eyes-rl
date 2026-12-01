#!/usr/bin/env bash
# SSH tunnels from this M5 to the env services on the 2019 Intel Mac (OrbStack). The Mac binds
# both services to 127.0.0.1 only, so this tunnel is the only way in.
#
#   scripts/v2/tunnel_mac2019.sh up|down|status
#
# Fixed local ports:
#   127.0.0.1:19201  -> tey-env-server      MiniWoB env pool (lease API, bearer token)
#   127.0.0.1:3310   -> tey-webshop-server  human WebShop eval (Mac side 127.0.0.1:3300)
#   127.0.0.1:3311   -> tey-webshop-synth  synthetic training WebShop (Mac side 127.0.0.1:3301)
#
# The bearer token is read from TINY_EYES_POOL_TOKEN_FILE (default ~/.config/tiny-eyes/env_pool_token,
# outside the repo). It is only used for the health check and is never printed.
# `down` kills only the SSH processes carrying these three service forwards.
set -euo pipefail

MAC=${MAC:-mac2019}  # ssh alias (~/.ssh/config: Host mac2019)
ENV_PORT=19201          # local and Mac side
WEB_PORT=3310          # local port (3300 is taken on this M5 by OrbStack)
WEB_REMOTE=3300        # tey-webshop-server port on the Mac
SYNTH_PORT=3311
SYNTH_REMOTE=3301
TOKEN_FILE=${TINY_EYES_POOL_TOKEN_FILE:-$HOME/.config/tiny-eyes/env_pool_token}
MARK="ssh .*-L ${ENV_PORT}:127.0.0.1:${ENV_PORT} .*-L ${WEB_PORT}:127.0.0.1:${WEB_REMOTE}"
SYNTH_MARK="ssh .*-L ${SYNTH_PORT}:127.0.0.1:${SYNTH_REMOTE}"
cmd=${1:-status}

running() { pgrep -f "$MARK" >/dev/null 2>&1; }

health() {
  local auth=()
  if [ -r "$TOKEN_FILE" ]; then auth=(-H "Authorization: Bearer $(cat "$TOKEN_FILE")"); fi
  printf 'env-server  http://127.0.0.1:%s/health  ' "$ENV_PORT"
  curl -sf -m 5 "${auth[@]}" "http://127.0.0.1:$ENV_PORT/health" || echo "DOWN"
  echo
  printf 'webshop     http://127.0.0.1:%s/         ' "$WEB_PORT"
  curl -s -o /dev/null -m 5 -w 'HTTP %{http_code}\n' "http://127.0.0.1:$WEB_PORT/" || echo "DOWN"
  printf 'synthetic   http://127.0.0.1:%s/         ' "$SYNTH_PORT"
  curl -s -o /dev/null -m 5 -w 'HTTP %{http_code}\n' "http://127.0.0.1:$SYNTH_PORT/" || echo "DOWN"
}

case "$cmd" in
  up)
    if running; then
      echo "tunnel already up"
    else
      ssh -f -N -o ExitOnForwardFailure=yes -o BatchMode=yes -o ServerAliveInterval=5 -o TCPKeepAlive=yes \
        -o ServerAliveCountMax=3 -L "$ENV_PORT:127.0.0.1:$ENV_PORT" \
        -L "$WEB_PORT:127.0.0.1:$WEB_REMOTE" "$MAC"
      echo "tunnel up: 127.0.0.1:$ENV_PORT -> $MAC tey-env-server, 127.0.0.1:$WEB_PORT -> $MAC tey-webshop-server:$WEB_REMOTE"
    fi
    if ! pgrep -f "$SYNTH_MARK" >/dev/null 2>&1; then
      ssh -f -N -o ExitOnForwardFailure=yes -o BatchMode=yes -o ServerAliveInterval=5 -o TCPKeepAlive=yes \
        -o ServerAliveCountMax=3 -L "$SYNTH_PORT:127.0.0.1:$SYNTH_REMOTE" "$MAC"
      echo "synthetic tunnel up: 127.0.0.1:$SYNTH_PORT -> $MAC tey-webshop-synth:$SYNTH_REMOTE"
    fi
    health
    ;;
  down)
    if running; then pkill -f "$MARK"; fi
    if pgrep -f "$SYNTH_MARK" >/dev/null 2>&1; then pkill -f "$SYNTH_MARK"; fi
    echo "tunnel down"
    ;;
  status)
    if running; then echo "tunnel: up (pid $(pgrep -f "$MARK" | head -1))"; else echo "tunnel: down"; fi
    health
    ;;
  *)
    echo "usage: $0 up|down|status" >&2
    exit 2
    ;;
esac
