#!/usr/bin/env bash
# Env pool + WebShop Small replicas on the GPU box itself, loopback only (PILOT_ENV_HOST=box).
# Same services as scripts/v2/env_service_mac2019.sh, without Docker (Vast boxes are containers):
#   python -m tiny_eyes.v2_env_server  (/venv/env, after scripts/vast/setup.sh)   127.0.0.1:$PORT
#   WebShop Small x SYNTH_REPLICAS     (/venv/webshop, setup_box_webshop_venv.sh) 127.0.0.1:3301..
#
#   scripts/v2/box_env_services.sh start|stop|status
#
# Token: TINY_EYES_V2_ENV_TOKEN from the environment (the protected run env file); never on a command line.
set -euo pipefail
REPO=${REPO:-/workspace/tiny-eyes-rl}
STATE=/workspace/env-services
LOGS=/workspace/logs
WEB_ROOT=/opt/webshop
WEB_PY=/venv/webshop/bin/python
PORT=${PILOT_ENV_PORT:-19201}
# 8 x 8 = 64 contexts, as on the Mac (a full 8x8 GRPO step runs 64 episodes at once; the client waits on
# pool_exhausted, so fewer contexts only slow rollouts). PILOT_ENV_WORKERS (run env file) shrinks it on small boxes.
WORKERS=${PILOT_ENV_WORKERS:-${ENV_WORKERS:-8}}
CONTEXTS=${ENV_CONTEXTS:-8}
SYNTH_REPLICAS=${SYNTH_REPLICAS:-3}
cmd=${1:-status}
# spawn <pidfile> <cmd...>: new session (setsid may fork, so the service writes its own pid, then execs)
spawn() { local f=$1; shift; nohup setsid bash -c 'echo $$ > "$0" && exec "$@"' "$f" "$@" & }
# setup.sh puts MINIWOB_URL in /etc/environment; a non-login ssh shell does not load it.
MINIWOB_URL=${MINIWOB_URL:-$(sed -n 's/^MINIWOB_URL=//p' /etc/environment 2>/dev/null)}
export MINIWOB_URL
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-$(dpkg --print-architecture)   # pyserini (WebShop search) needs the JVM

alive() { [ -s "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }
# Each service is started with setsid, so its pid is also its process group (Chromium, Flask children).
stop_pid() { local f=$1 p; [ -s "$f" ] || { rm -f "$f"; return 0; }; p=$(cat "$f"); kill -TERM -- "-$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null || true; for _ in $(seq 20); do kill -0 -- "-$p" 2>/dev/null || break; sleep 1; done; kill -KILL -- "-$p" 2>/dev/null || true; rm -f "$f"; }
case "$cmd" in
  start)
    : "${TINY_EYES_V2_ENV_TOKEN:?TINY_EYES_V2_ENV_TOKEN is required}"
    [ -x "$WEB_PY" ] && [ -f "$WEB_ROOT/web_agent_site/app.py" ] || { echo "WebShop missing; run scripts/v2/setup_box_webshop_venv.sh" >&2; exit 1; }
    mkdir -p "$STATE" "$LOGS"
    urls=""
    for i in $(seq 1 "$SYNTH_REPLICAS"); do
      wp=$((3300 + i)); urls+="${urls:+,}http://127.0.0.1:$wp"
      alive "$STATE/webshop$i.pid" && continue
      # Synthetic goals (6910, the training/validation split; human_goals=False as the Mac's deleted
      # docker/env/Dockerfile.webshop-synth did with sed, git show ec7dad3), seeded before the app as in the
      # Docker image; force loopback and the replica port.
      (cd "$WEB_ROOT" && WS_PORT=$wp spawn "$STATE/webshop$i.pid" "$WEB_PY" -c 'import flask, functools, os, random, runpy
import web_agent_site.engine.goal as g, web_agent_site.engine.engine as e
g.get_goals = functools.partial(g.get_goals, human_goals=False)
e.load_products = functools.partial(e.load_products, human_goals=False)
run = flask.Flask.run
flask.Flask.run = lambda self, *a, **k: run(self, host="127.0.0.1", port=int(os.environ["WS_PORT"]))
random.seed(233); runpy.run_module("web_agent_site.app", run_name="__main__")' \
        >> "$LOGS/webshop-synth$i.log" 2>&1 < /dev/null)
    done
    if ! alive "$STATE/env.pid"; then
      (cd "$REPO" && TINY_EYES_POOL_TOKEN=$TINY_EYES_V2_ENV_TOKEN TINY_EYES_V2_WEBSHOP_URL=$urls PYTHONPATH=src \
        spawn "$STATE/env.pid" /venv/env/bin/python -m tiny_eyes.v2_env_server --host 127.0.0.1 --port "$PORT" \
          --workers "$WORKERS" --contexts-per-worker "$CONTEXTS" >> "$LOGS/env-pool.log" 2>&1 < /dev/null)
    fi
    for _ in $(seq 1 300); do   # cold box: 3 WebShop replicas load spaCy + Lucene together
      ok=1
      # with the token: a stale pool from another run (other token) answers 401 and is not "up"
      printf 'header = "Authorization: Bearer %s"\n' "$TINY_EYES_V2_ENV_TOKEN" | curl -fs -o /dev/null --max-time 3 --config - "http://127.0.0.1:$PORT/health" || ok=0
      # goal 6900 exists only in the synthetic set: a human-goal replica answers 500 and is not "up"
      for i in $(seq 1 "$SYNTH_REPLICAS"); do curl -fs -o /dev/null --max-time 3 "http://127.0.0.1:$((3300 + i))/fixed_ready_6900" || ok=0; done
      [ "$ok" = 1 ] && { echo "box env pool up: $WORKERS workers x $CONTEXTS contexts, $SYNTH_REPLICAS WebShop replicas (loopback)"; exit 0; }
      sleep 2
    done
    echo "env pool or WebShop not ready; see $LOGS/env-pool.log and $LOGS/webshop-synth*.log" >&2; exit 1
    ;;
  stop)
    stop_pid "$STATE/env.pid"
    for f in "$STATE"/webshop*.pid; do [ -e "$f" ] && stop_pid "$f"; done; true
    ;;
  status)
    alive "$STATE/env.pid" && echo 'env pool: running' || echo 'env pool: stopped'
    for f in "$STATE"/webshop*.pid; do [ -e "$f" ] && { alive "$f" && echo "$(basename "$f" .pid): running" || echo "$(basename "$f" .pid): stopped"; }; done
    ;;
  *) echo "usage: $0 start|stop|status" >&2; exit 2 ;;
esac
