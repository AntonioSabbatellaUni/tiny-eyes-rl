#!/usr/bin/env bash
# Start/stop the v2 side-by-side demo on this M5 (one model resident at a time).
#   scripts/v2/demo.sh start [TRAINED_CKPT]   default runs/weights/hf_v2pilot2_step20 -> http://127.0.0.1:8093
#   scripts/v2/demo.sh stop | status
set -euo pipefail
cd "$(dirname "$0")/../.."
PORT=${PORT:-8093}
PID=runs/v2-demo/server.pid
LOG=runs/v2-demo/server.log
mkdir -p runs/v2-demo
alive() { [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; }

case "${1:-status}" in
  start)
    alive && { echo "already running (pid $(cat "$PID")) on http://127.0.0.1:$PORT"; exit 0; }
    scripts/v2/tunnel_mac2019.sh up > /dev/null  # MiniWoB pool + WebShop on the 2019 Mac
    TOKEN=$(cat "$HOME/.config/tiny-eyes/env_pool_token")
    TINY_EYES_V2_ENV_URL=http://127.0.0.1:19201 TINY_EYES_V2_ENV_TOKEN=$TOKEN TINY_EYES_POOL_TOKEN=$TOKEN \
    PYTHONPATH=src nohup runs/v2-smoke/venv/bin/python -m tiny_eyes.v2_demo --port "$PORT" \
      --model original=runs/v2-smoke/hf --model "trained=${2:-runs/weights/hf_v2pilot2_step20}" --device auto \
      > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PID"; disown || true
    for _ in $(seq 1 60); do curl -sf -o /dev/null "http://127.0.0.1:$PORT/" && break; sleep 1; done
    alive && echo "demo up: http://127.0.0.1:$PORT (log $LOG)" || { echo "failed, see $LOG"; exit 1; }
    ;;
  stop)
    alive && kill "$(cat "$PID")" && echo "stopped" || echo "not running"
    rm -f "$PID"
    ;;
  status)
    alive && echo "running (pid $(cat "$PID")) http://127.0.0.1:$PORT" || echo "stopped"
    ;;
  *) echo "usage: $0 start [ckpt] | stop | status" >&2; exit 2 ;;
esac
