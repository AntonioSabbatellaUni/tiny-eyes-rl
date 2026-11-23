#!/bin/bash
set -eu
cd "$HOME/tiny-eyes-demo"
# Only containers created by this demo, always addressed by name.
for name in tey-demo-app tey-demo-convert tey-demo-test; do
  if docker container inspect "$name" >/dev/null 2>&1; then docker stop "$name" >/dev/null; fi
done
for spec in original:8091:qwen3.5-0.8b-base-q8_0.gguf trained:8092:qwen3.5-0.8b-tiny-eyes-step40-q8_0.gguf; do
  IFS=: read -r name port model <<< "$spec"
  file="$HOME/models/tiny-eyes-rl/$model"
  pidfile="pids/$name.pid"
  [ -f "$pidfile" ] || continue
  pid=$(cat "$pidfile")
  case "$pid" in ''|*[!0-9]*) echo "Invalid pid file: $pidfile"; continue;; esac
  command=$(ps -p "$pid" -o command= 2>/dev/null || true)
  if [[ "$command" == *llama-server* && "$command" == *"$file"* && "$command" == *"--port $port "* ]]; then
    kill "$pid" 2>/dev/null || true
  fi
  rm -f "$pidfile"
done
echo 'Demo stopped'
