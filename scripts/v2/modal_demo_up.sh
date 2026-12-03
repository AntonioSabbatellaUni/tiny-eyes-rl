#!/usr/bin/env bash
# One command for the v2 demo with the models on Modal: deploy the GPU endpoints, start the page and
# browser on this machine, open it. Ctrl-C stops the page and the Modal app (GPU billing ends).
#   scripts/v2/modal_demo_up.sh
# Env: PORT (8093), DEMO_MODELS / GPU / SCALEDOWN (see scripts/v2/modal_demo.py), KEEP_MODAL=1 to
# leave the app deployed on exit (idle containers still stop after SCALEDOWN seconds).
set -euo pipefail
cd "$(dirname "$0")/../.."
PORT=${PORT:-8093}
MODAL=$(command -v modal || echo "$HOME/.local/bin/modal")
MODAL_PY=$(dirname "$(readlink -f "$MODAL")")/python  # the uv-tool Python that has the modal SDK
DEMO_PY=runs/v2-smoke/venv/bin/python

if curl -s -o /dev/null -m 2 "http://127.0.0.1:$PORT/"; then echo "port $PORT is busy (set PORT)"; exit 1; fi
"$MODAL" deploy scripts/v2/modal_demo.py > runs/v2-demo/modal_deploy.log 2>&1 \
  || { tail -20 runs/v2-demo/modal_deploy.log; exit 1; }
read -r -a MODEL_ARGS <<< "$("$MODAL_PY" scripts/v2/modal_demo.py)"
echo "models: ${MODEL_ARGS[*]}"
export GPU=${GPU:-A10G}  # the page shows it next to the GPU light
TINY_EYES_MODEL_TOKEN=$(cat "$HOME/.config/tiny-eyes/model_server_token")
export TINY_EYES_MODEL_TOKEN

stop_modal() { [ "${KEEP_MODAL:-0}" = 1 ] || "$MODAL" app stop -y tiny-eyes-v2-demo > /dev/null 2>&1 || true; }
trap stop_modal EXIT
(for _ in $(seq 30); do curl -sf -m 1 "http://127.0.0.1:$PORT/api/models" > /dev/null && break; sleep 1; done
 open "http://127.0.0.1:$PORT" 2>/dev/null || true) &
PYTHONPATH=src "$DEMO_PY" -m tiny_eyes.v2_demo --port "$PORT" "${MODEL_ARGS[@]}"
