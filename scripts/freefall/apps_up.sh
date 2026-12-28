#!/usr/bin/env bash
# apps_up.sh: one container with nine CUA-Gym-Hub mock apps on localhost:8001-8009, cut off from the internet once built.
# Each app keeps its state per ?sid=; GET /go?sid= returns it. Upstream asks for research use only (trademarks).
set -euo pipefail
NAME=${NAME:-tey-hub-apps} SHA=3b1ab93b141bd2fd141ea30a2fb7f6a5bf5012b1
# Order gives the port: keep it equal to PORT in tasks.py.
APPS="Zendesk trello asana google_calendar airtable hubspot quickbooks bamboohr greenhouse"
docker inspect "$NAME" >/dev/null 2>&1 && { echo "$NAME already exists"; exit 1; }
docker run -d --name "$NAME" --init --cpus 2 --memory 4g --memory-swap 4g --pids-limit 1024 --cap-drop ALL \
  --security-opt no-new-privileges --user node -w /home/node node:24-bookworm sleep infinity >/dev/null
docker exec -i -e APPS="$APPS" -e SHA="$SHA" "$NAME" bash -s <<'IN'
set -euo pipefail
mkdir hub logs; cd hub
curl -fsSL --retry 3 https://codeload.github.com/xlang-ai/CUA-Gym-Hub/tar.gz/$SHA | tar xz --strip-components=1
build(){ cd "/home/node/hub/websites/${1}_mock"
  { npm install --ignore-scripts --no-audit --no-fund --silent && npm run build --silent; } >"/home/node/logs/$1.log" 2>&1 \
    && echo "built $1" || { echo "FAILED $1"; tail -5 "/home/node/logs/$1.log"; exit 1; }; }
export -f build; echo $APPS | tr ' ' '\n' | xargs -P 3 -I{} bash -c 'build {}'
IN
docker network disconnect bridge "$NAME"
docker exec -d -e APPS="$APPS" "$NAME" bash -c 'p=8000; for a in $APPS; do p=$((p+1))
  (cd "/home/node/hub/websites/${a}_mock" && exec node node_modules/vite/bin/vite.js preview --host 127.0.0.1 --port $p --strictPort >"/home/node/logs/$a.serve" 2>&1) &
done; wait'
sleep 8
docker exec "$NAME" bash -c 'for p in $(seq 8001 8009); do curl -sf -m 5 -o /dev/null "localhost:$p/go?sid=check" && echo "$p ok" || { echo "$p FAILED"; bad=1; }; done; exit ${bad:-0}'
