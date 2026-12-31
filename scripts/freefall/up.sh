#!/usr/bin/env bash
# up.sh KEY_FILE: starts the recorder (has internet and the OpenRouter key) and the Freefall container (has neither), next to apps_up.sh.
# They share one volume: model calls cross it on a unix socket. Then, for example:
#   docker exec -u u tey-freefall-play python3 /shared/play.py RUN 3 1            (train tasks, 3 at a time, one try)
# Our own model instead of the teacher: MODEL=agent UPSTREAM=<host printed by modal_serve.py>, KEY_FILE = its token.
# Costs money: the recorder stops at BUDGET dollars (default 0.9), counted over all calls saved in the volume.
set -euo pipefail
KEY_FILE=$(realpath "$1"); P=${PREFIX:-tey}; cd "$(dirname "$0")"
docker volume create "$P-ff-shared" >/dev/null
docker run -d --name "$P-freefall-play" --init --user root --network "container:${APPS:-tey-hub-apps}" --cpus 4 --memory 7g --memory-swap 7g \
  --shm-size 1g --pids-limit 4096 --security-opt no-new-privileges -v "$P-ff-shared:/shared" "${IMAGE:-tiny-eyes-freefall}" sleep infinity >/dev/null
tar cf - tasks.py play.py relay.py episode.sh ff.toml | docker exec -i "$P-freefall-play" tar xf - -C /shared
docker exec "$P-freefall-play" bash -c 'mkdir -p /shared/out; chown -R u:u /shared; chmod 777 /shared; chmod 755 /shared/episode.sh'
docker run -d --name "$P-recorder" --init --memory 512m --cpus 1 --security-opt no-new-privileges -e KEY_FILE=/key -e BUDGET="${BUDGET:-0.9}" \
  -e UPSTREAM="${UPSTREAM:-}" -e MODEL="${MODEL:-deepseek/deepseek-v4.1-flash-1214}" \
  -v "$KEY_FILE:/key:ro" -v "$PWD/recorder.py:/recorder.py:ro" -v "$P-ff-shared:/shared" node:24-bookworm python3 -I -u /recorder.py >/dev/null
docker exec -d -u u "$P-freefall-play" python3 /shared/relay.py
sleep 2; docker exec -u u "$P-freefall-play" curl -sf -m 5 localhost:8000/check/v1/models | grep '"spent"' \
  || { echo "port 8000 does not reach our recorder: another container on the same app network uses it"; exit 1; }
