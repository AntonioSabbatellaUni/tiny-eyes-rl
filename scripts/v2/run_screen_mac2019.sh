#!/usr/bin/env bash
# Run a MiniWoB screen ON the 2019 Mac: episode driver and env pool on loopback, policy from the
# shared M5 model server (OpenAI-compatible, reached on the Mac at 127.0.0.1:8100).
#
#   scripts/v2/run_screen_mac2019.sh <name> [miniwob_screen.py args...]
#   scripts/v2/run_screen_mac2019.sh click-button-s42 --tasks browsergym/miniwob.click-button \
#       --seeds 42 --group-size 8
#
# Prerequisites:
#   - tey-env-server running on the Mac (scripts/v2/env_service_mac2019.sh status)
#   - the model server on the M5 at :8100, reverse-forwarded to the Mac's 127.0.0.1:8100 by its
#     own tunnel (owned by the model-server session; this script does not create it)
#   - ~/tey-driver/venv with Pillow on the Mac (created once: python3 -m venv + pip install pillow)
#
# The driver bundle (scripts/v2/miniwob_screen.py, src/tiny_eyes, manifests) is synced from this
# repo into ~/tey-driver on the Mac. Results land in results/v2/mac2019/<name>.jsonl on the M5.
# Only the Mac's own ~/tey-driver tree is written; nothing else on the Mac is touched.
set -euo pipefail

MAC=${MAC:-100.82.143.17}
MODEL_URL=${MODEL_URL:-http://127.0.0.1:8100/v1}
ENV_URL=${ENV_URL:-http://127.0.0.1:19201}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
name=${1:?usage: $0 <name> [miniwob_screen args...]}
shift
OUT=$REPO/results/v2/mac2019
mkdir -p "$OUT"

ssh -o BatchMode=yes "$MAC" 'mkdir -p ~/tey-driver/scripts/v2 ~/tey-driver/results'
rsync -a "$REPO/scripts/v2/miniwob_screen.py" "$MAC":tey-driver/scripts/v2/
rsync -a --delete "$REPO/src/tiny_eyes/" "$MAC":tey-driver/src/tiny_eyes/ --exclude __pycache__
rsync -a "$REPO/manifests/" "$MAC":tey-driver/manifests/

# args are shell-quoted locally and passed as one string; the token stays in the Mac's env file
quoted=$(printf '%q ' "$@")
ssh -o BatchMode=yes "$MAC" "set -e; cd ~/tey-driver; . ~/tey-env-server/env; \
  export TINY_EYES_V2_ENV_TOKEN=\$TINY_EYES_POOL_TOKEN; mkdir -p results; \
  ./venv/bin/python scripts/v2/miniwob_screen.py --model-url '$MODEL_URL' --env-url '$ENV_URL' \
    --output results/$name.jsonl $quoted" 2>&1 | tail -n 200

scp -q -o BatchMode=yes "$MAC":tey-driver/results/"$name".jsonl "$OUT/$name.jsonl"
echo "wrote $OUT/$name.jsonl ($(wc -l < "$OUT/$name.jsonl" | tr -d ' ') episodes)"
