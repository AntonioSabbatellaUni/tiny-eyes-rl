#!/bin/bash
set -eu
cd "$HOME/tiny-eyes-demo"
mkdir -p logs pids
for spec in original:8091:qwen3.5-0.8b-base-q8_0.gguf trained:8092:qwen3.5-0.8b-tiny-eyes-step40-q8_0.gguf; do
  IFS=: read -r name port model <<< "$spec"
  file="$HOME/models/tiny-eyes-rl/$model"
  [ -f "$file" ] || { echo "Missing $file"; exit 1; }
  pidfile="pids/$name.pid"
  if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null && ps -p "$(cat "$pidfile")" -o command= | grep -F -- "$file" >/dev/null; then
    echo "$name already running"
  else
    if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
      echo "Port $port occupied; leaving its owner alone"; exit 1
    fi
    nohup llama-server -m "$file" --port "$port" --host 0.0.0.0 -t 4 -c 8192 --poll 0 > "logs/$name.log" 2>&1 < /dev/null &
    echo $! > "$pidfile"
  fi
done
if docker container inspect tey-demo-app >/dev/null 2>&1; then
  docker start tey-demo-app >/dev/null
else
  if lsof -nP -iTCP:8090 -sTCP:LISTEN >/dev/null 2>&1; then
    echo 'Port 8090 occupied; leaving its owner alone'; exit 1
  fi
  docker run -d --name tey-demo-app --cpus 3 --memory 4g --shm-size 1g \
    -p 0.0.0.0:8090:8090 -e PYTHONPATH=/app/src -e MIRAGE_THREADS=1 \
    -e TINY_EYES_MERGE_PX=8 -v "$PWD/repo:/app" -v "$PWD/logs:/logs" -w /app \
    tiny-eyes-env:latest python -m tiny_eyes.demo.server
fi
echo 'Demo: http://<this Mac on Tailscale>:8090 (models may need a few seconds to load)'
