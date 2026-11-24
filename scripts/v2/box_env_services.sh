#!/usr/bin/env bash
# Box-local env services. Run after scripts/vast/setup.sh and WebShop Small provisioning.
set -euo pipefail
REPO=${REPO:-/workspace/tiny-eyes-rl}
STATE=${STATE:-/workspace/env-services}
LOGS=${LOGS:-/workspace/logs}
PY=${PY:-/venv/env/bin/python}
WEB_PY=${WEB_PY:-/venv/webshop/bin/python}
WEB_ROOT=${WEB_ROOT:-/opt/webshop}
WEBSHOP_MODE=${WEBSHOP_MODE:-auto}
WEBSHOP_IMAGE=${WEBSHOP_IMAGE:-tiny-eyes-webshop-small}
WEBSHOP_CONTAINER=${WEBSHOP_CONTAINER:-tey-v2-webshop-small}
PORT=${PORT:-19201}
WORKERS=${WORKERS:-8}
CONTEXTS=${CONTEXTS:-4}
WEB_PORT=${WEB_PORT:-3000}
cmd=${1:-status}
POOL_TOKEN=${TINY_EYES_POOL_TOKEN:-${TINY_EYES_V2_ENV_TOKEN:-}}

alive() { [ -s "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }
stop_pid() { local f=$1; if alive "$f"; then kill -TERM "$(cat "$f")"; for _ in $(seq 20); do alive "$f" || break; sleep 1; done; alive "$f" && kill -KILL "$(cat "$f")" || true; fi; rm -f "$f"; }
case "$cmd" in
  start)
    : "${POOL_TOKEN:?TINY_EYES_V2_ENV_TOKEN or TINY_EYES_POOL_TOKEN is required}"
    mkdir -p "$STATE" "$LOGS"
    mode=$WEBSHOP_MODE
    if [ "$mode" = auto ]; then
      if command -v docker >/dev/null && docker image inspect "$WEBSHOP_IMAGE" >/dev/null 2>&1; then mode=docker; else mode=venv; fi
    fi
    if [ "$mode" = docker ]; then
      command -v docker >/dev/null || { echo 'WEBSHOP_MODE=docker requires Docker' >&2; exit 1; }
      if ! docker container inspect "$WEBSHOP_CONTAINER" >/dev/null 2>&1; then
        docker run -d --name "$WEBSHOP_CONTAINER" -p "127.0.0.1:$WEB_PORT:3000" "$WEBSHOP_IMAGE" >/dev/null
      elif [ "$(docker inspect -f '{{.State.Running}}' "$WEBSHOP_CONTAINER")" != true ]; then
        docker start "$WEBSHOP_CONTAINER" >/dev/null
      fi
      echo docker > "$STATE/webshop.mode"
    elif [ "$mode" = venv ]; then
      [ -x "$WEB_PY" ] && [ -f "$WEB_ROOT/web_agent_site/app.py" ] || { echo "WebShop venv/app missing; run scripts/v2/setup_box_webshop_venv.sh or set WEB_PY and WEB_ROOT" >&2; exit 1; }
      if ! alive "$STATE/webshop.pid"; then
        (cd "$WEB_ROOT" && nohup "$WEB_PY" -c 'import random, runpy; random.seed(233); runpy.run_module("web_agent_site.app", run_name="__main__")' >> "$LOGS/webshop-small.log" 2>&1 < /dev/null & echo $! > "$STATE/webshop.pid")
      fi
      echo venv > "$STATE/webshop.mode"
    else echo "unknown WEBSHOP_MODE: $mode" >&2; exit 2; fi
    if ! alive "$STATE/env.pid"; then
      nohup env TINY_EYES_POOL_TOKEN="$POOL_TOKEN" TINY_EYES_V2_WEBSHOP_URL="http://127.0.0.1:$WEB_PORT" PYTHONPATH="$REPO/src" \
        "$PY" -m tiny_eyes.v2_env_server --host 127.0.0.1 --port "$PORT" --workers "$WORKERS" \
        --contexts-per-worker "$CONTEXTS" >> "$LOGS/env-pool.log" 2>&1 < /dev/null & echo $! > "$STATE/env.pid"
    fi
    ready=0
    for _ in $(seq 1 90); do
      web_status=$(curl -sS --max-time 3 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$WEB_PORT/" 2>/dev/null || true)
      if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && [ -n "$web_status" ] && [ "$web_status" != 000 ]; then ready=1; break; fi
      sleep 2
    done
    [ "$ready" = 1 ] || { echo "env pool or WebShop did not become ready; see $LOGS/env-pool.log and $LOGS/webshop-small.log" >&2; exit 1; }
    echo "started box env pool ($WORKERS workers x $CONTEXTS contexts) and WebShop on loopback"
    ;;
  stop)
    stop_pid "$STATE/env.pid"
    stop_pid "$STATE/webshop.pid"
    if [ "$(cat "$STATE/webshop.mode" 2>/dev/null || true)" = docker ]; then docker stop "$WEBSHOP_CONTAINER" >/dev/null 2>&1 || true; fi
    rm -f "$STATE/webshop.mode"
    ;;
  status)
    alive "$STATE/env.pid" && echo 'env pool: running' || echo 'env pool: stopped'
    if [ "$(cat "$STATE/webshop.mode" 2>/dev/null || true)" = docker ]; then
      docker container inspect "$WEBSHOP_CONTAINER" >/dev/null 2>&1 && echo 'WebShop (Docker): present' || echo 'WebShop: stopped'
    else alive "$STATE/webshop.pid" && echo 'WebShop (venv): running' || echo 'WebShop: stopped'; fi
    ;;
  *) echo "usage: $0 start|stop|status" >&2; exit 2 ;;
esac
