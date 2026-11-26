#!/usr/bin/env bash
# Long-running env services on the 2019 Intel Mac (OrbStack). Run from the M5.
#
#   scripts/v2/env_service_mac2019.sh deploy    # sync server code, create/refresh both containers, start
#   scripts/v2/env_service_mac2019.sh start|stop|status|logs [env|webshop|all]
#
# Containers (only these two names are ever created, started, stopped or removed here):
#   tey-env-server      tiny-eyes-env image, tiny_eyes.v2_env_server: 2 Chromium workers x 8 contexts
#                       (N=16, the best level in results/v2/env_pool_bench/summary), 127.0.0.1:19201
#   tey-webshop-server  tiny-eyes-webshop-small (WebShop Small), 127.0.0.1:3300
# Both: --restart unless-stopped. Reach them from the M5 with scripts/v2/tunnel_mac2019.sh
# (local WebShop port 3310; local 3300 is used by OrbStack on the M5).
#
# Token: the M5 keeps it in ~/.config/tiny-eyes/env_pool_token (created on first deploy, chmod 600).
# It is copied to ~/tey-env-server/env on the Mac (chmod 600) and passed with --env-file, so it never
# appears in a command line. Override the defaults below with environment variables.
set -euo pipefail

MAC=${MAC:-mac2019}  # ssh alias (~/.ssh/config: Host mac2019)
DOCKER=/usr/local/bin/docker
ENV_WORKERS=${ENV_WORKERS:-8}
ENV_CONTEXTS=${ENV_CONTEXTS:-8}          # per worker; 8 x 8 = 64 contexts (results/v2/env_pool_bench/oversub)
ENV_CPUS=${ENV_CPUS:-3}                  # the OrbStack VM has 4 CPUs shared with llama-server (live demo)
ENV_MEM=${ENV_MEM:-8g}
WEB_CPUS=${WEB_CPUS:-1}
WEB_MEM=${WEB_MEM:-2g}
SYNTH_REPLICAS=${SYNTH_REPLICAS:-3}     # tey-webshop-synth{,2,3} on 3301.. (native amd64 image; one per worker group)
ENV_PORT=19201
WEB_PORT=3300
REPO=$(cd "$(dirname "$0")/../.." && pwd)
TOKEN_FILE=${TINY_EYES_POOL_TOKEN_FILE:-$HOME/.config/tiny-eyes/env_pool_token}

ENV_NAME=tey-env-server
WEB_NAME=tey-webshop-server

cmd=${1:-status}
target=${2:-all}
case "$target" in env|webshop|all) ;; *) echo "target must be env|webshop|all" >&2; exit 2 ;; esac
want() { [ "$target" = all ] || [ "$target" = "$1" ]; }

ensure_token() {
  if [ ! -s "$TOKEN_FILE" ]; then
    mkdir -p "$(dirname "$TOKEN_FILE")"
    umask 077
    openssl rand -hex 16 > "$TOKEN_FILE"
    echo "created token $TOKEN_FILE"
  fi
}

check_live_workloads() {
  # Refuse to deploy if the live v1 demo or the WebArena site is not up. Never stops anything.
  ssh -o BatchMode=yes "$MAC" "$DOCKER ps --format '{{.Names}}' | grep -qx tey-demo-app && \
    $DOCKER ps --format '{{.Names}}' | grep -qx tey-wa-shopping-admin && pgrep -x llama-server >/dev/null" \
    || { echo "live workloads (tey-demo-app, tey-wa-shopping-admin, llama-server) are not all up; not deploying" >&2; exit 1; }
  echo "live workloads up: tey-demo-app, tey-wa-shopping-admin, llama-server x2"
}

sync_server() {
  ssh -o BatchMode=yes "$MAC" 'mkdir -p ~/tey-env-server/src/tiny_eyes ~/tey-env-server/manifests'
  rsync -a "$REPO/src/tiny_eyes/" "$MAC":tey-env-server/src/tiny_eyes/
  rsync -a "$REPO/manifests/v2_webshop_tasks.json" "$MAC":tey-env-server/manifests/
  echo "synced v2_env_server.py (sha256 $(shasum -a 256 "$REPO/src/tiny_eyes/v2_env_server.py" | cut -c1-16)…)"
}

push_env_file() {
  # token travels over the ssh stdin, never as an argument
  ssh -o BatchMode=yes "$MAC" 'umask 077; mkdir -p ~/tey-env-server; cat > ~/tey-env-server/env' \
    < <(printf 'TINY_EYES_POOL_TOKEN=%s\n' "$(cat "$TOKEN_FILE")")
}

start_env() {
  ssh -o BatchMode=yes "$MAC" "$DOCKER inspect $ENV_NAME >/dev/null 2>&1 && $DOCKER start $ENV_NAME >/dev/null || \
    $DOCKER run -d --name $ENV_NAME --init --restart unless-stopped \
      --cpus $ENV_CPUS --memory $ENV_MEM --memory-swap $ENV_MEM --pids-limit ${ENV_PIDS:-8192} --shm-size ${ENV_SHM:-2g} \
      -p 127.0.0.1:$ENV_PORT:9000 --env-file \$HOME/tey-env-server/env \
      -e TINY_EYES_V2_WEBSHOP_URL=$(synth_urls) \
      -v \$HOME/tey-env-server/src:/pool/src:ro -v \$HOME/tey-env-server/manifests:/pool/manifests:ro \
      -w /pool --entrypoint sh tiny-eyes-env \
      -c 'PYTHONPATH=/pool/src exec python -m tiny_eyes.v2_env_server --host 0.0.0.0 --port 9000 --workers $ENV_WORKERS --contexts-per-worker $ENV_CONTEXTS' >/dev/null"
  echo "$ENV_NAME: started (${ENV_WORKERS} workers x ${ENV_CONTEXTS} contexts, cpus $ENV_CPUS, mem $ENV_MEM)"
}

synth_urls() { local i u=""; for i in $(seq 1 "$SYNTH_REPLICAS"); do u+="${u:+,}http://host.docker.internal:$((3300 + i))"; done; echo "${ENV_WEBSHOP_URLS:-$u}"; }

start_synth() {  # every replica the pool will be pointed at (synth_urls) must be up before the pool
  local i name
  for i in $(seq 1 "$SYNTH_REPLICAS"); do
    name=tey-webshop-synth$([ "$i" = 1 ] || echo "$i")
    ssh -o BatchMode=yes "$MAC" "$DOCKER inspect $name >/dev/null 2>&1 && $DOCKER start $name >/dev/null || \
      $DOCKER run -d --name $name --init --restart unless-stopped --cpus 1 --memory 2g \
        -p 127.0.0.1:$((3300 + i)):3000 tiny-eyes-webshop-synth >/dev/null"
    ssh -o BatchMode=yes "$MAC" "for t in \$(seq 1 60); do curl -sf -o /dev/null -m 5 http://127.0.0.1:$((3300 + i))/fixed_health_1 && exit 0; sleep 3; done; exit 1" \
      && echo "$name: up on :$((3300 + i))" || { echo "$name: NOT answering on :$((3300 + i))" >&2; return 1; }
  done
}

start_web() {
  ssh -o BatchMode=yes "$MAC" "$DOCKER inspect $WEB_NAME >/dev/null 2>&1 && $DOCKER start $WEB_NAME >/dev/null || \
    $DOCKER run -d --name $WEB_NAME --init --restart unless-stopped \
      --cpus $WEB_CPUS --memory $WEB_MEM --memory-swap $WEB_MEM --pids-limit 256 \
      -p 127.0.0.1:$WEB_PORT:3000 tiny-eyes-webshop-small >/dev/null"
  echo "$WEB_NAME: started (cpus $WEB_CPUS, mem $WEB_MEM)"
}

case "$cmd" in
  deploy)
    ensure_token
    check_live_workloads
    if want env; then
      sync_server
      push_env_file
      start_synth
      # recreate only our container so a config change (workers, contexts) takes effect
      ssh -o BatchMode=yes "$MAC" "$DOCKER rm -f $ENV_NAME >/dev/null 2>&1 || true"
      start_env
    fi
    if want webshop; then
      ssh -o BatchMode=yes "$MAC" "$DOCKER rm -f $WEB_NAME >/dev/null 2>&1 || true"
      start_web
    fi
    ;;
  start)
    want env && start_env || true
    want webshop && start_web || true
    ;;
  stop)
    names=()
    want env && names+=("$ENV_NAME")
    want webshop && names+=("$WEB_NAME")
    ssh -o BatchMode=yes "$MAC" "$DOCKER stop ${names[*]} >/dev/null && echo stopped: ${names[*]}"
    ;;
  status)
    names=()
    want env && names+=("$ENV_NAME")
    want webshop && names+=("$WEB_NAME")
    ssh -o BatchMode=yes "$MAC" "$DOCKER ps -a --filter name=^tey-env-server\$ --filter name=^tey-webshop-server\$ \
      --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}'; echo; \
      $DOCKER stats --no-stream --format 'table {{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}' ${names[*]} tey-demo-app tey-wa-shopping-admin 2>/dev/null || true; echo; \
      uptime; \
      . \$HOME/tey-env-server/env 2>/dev/null; \
      curl -sf -m 5 -H \"Authorization: Bearer \$TINY_EYES_POOL_TOKEN\" http://127.0.0.1:$ENV_PORT/health && echo; \
      curl -s -o /dev/null -m 5 -w 'webshop HTTP %{http_code}\n' http://127.0.0.1:$WEB_PORT/ || true"
    ;;
  logs)
    names=()
    want env && names+=("$ENV_NAME")
    want webshop && names+=("$WEB_NAME")
    for n in "${names[@]}"; do
      echo "== $n"
      ssh -o BatchMode=yes "$MAC" "$DOCKER logs --tail 40 $n 2>&1"
    done
    ;;
  *)
    echo "usage: $0 deploy|start|stop|status|logs [env|webshop|all]" >&2
    exit 2
    ;;
esac
