#!/usr/bin/env bash
# MiniWoB screen on the 2019 Mac: the browser runs in a tey-* container there (tiny-eyes-env, with
# the env stack), the policy runs on the M5 model server through the reverse tunnel.
# Full notes: docs/V2_MODEL_SERVER.md.
#
#   scripts/v2/miniwob_screen_mac2019.sh sync                 # code + manifest + token file to the Mac
#   scripts/v2/miniwob_screen_mac2019.sh run NAME [miniwob_screen args...]
#   scripts/v2/miniwob_screen_mac2019.sh fetch NAME           # copy the Mac's out/NAME.jsonl to results/v2/
#
# Example (the verification run):
#   scripts/v2/miniwob_screen_mac2019.sh run click-button-remote --tasks browsergym/miniwob.click-button \
#       --seeds 42 --group-size 2
#
# Container: name tey-model-screen-NAME (only that one is ever created or removed here), --rm.
# The model URL inside the container is http://host.internal:8100/v1: host.internal reaches the Mac's
# loopback, where the reverse tunnel from model_server_up.sh lands. Token: in an env file on the Mac
# (chmod 600), copied over ssh stdin, never on a command line.
set -euo pipefail

MAC=${MAC:-100.82.143.17}
DOCKER=/usr/local/bin/docker
REPO=$(cd "$(dirname "$0")/../.." && pwd)
REMOTE=tey-model-client
MODEL_URL=${MODEL_URL:-http://host.internal:8100/v1}
CPUS=${CPUS:-2}
MEM=${MEM:-3g}
TOKEN_FILE=${TINY_EYES_MODEL_TOKEN_FILE:-$HOME/.config/tiny-eyes/model_server_token}
cmd=${1:-help}

sync_code() {
  ssh -o BatchMode=yes "$MAC" "mkdir -p ~/$REMOTE/scripts/v2 ~/$REMOTE/src/tiny_eyes ~/$REMOTE/manifests ~/$REMOTE/out"
  rsync -a "$REPO/scripts/v2/miniwob_screen.py" "$MAC:$REMOTE/scripts/v2/"
  rsync -a --exclude __pycache__ "$REPO/src/tiny_eyes/" "$MAC:$REMOTE/src/tiny_eyes/"
  rsync -a "$REPO/manifests/v2_miniwob_tasks.json" "$MAC:$REMOTE/manifests/"
  if [ -s "$TOKEN_FILE" ]; then
    # token on stdin, written 600 on the Mac as an env file
    ssh -o BatchMode=yes "$MAC" 'umask 077; cat > ~/'"$REMOTE"'/env' \
      < <(printf 'TINY_EYES_MODEL_TOKEN=%s\n' "$(cat "$TOKEN_FILE")")
  fi
  echo "synced to $MAC:~/$REMOTE (code sha256 $(cat "$REPO/scripts/v2/miniwob_screen.py" "$REPO/src/tiny_eyes/v2_model_client.py" | shasum -a 256 | cut -c1-12))"
}

run_screen() {
  local name=$1; shift
  [[ "$name" =~ ^[a-z0-9-]+$ ]] || { echo "NAME must match [a-z0-9-]+" >&2; exit 2; }
  local cname="tey-model-screen-$name"
  local args=""
  for a in "$@"; do args+=" $(printf '%q' "$a")"; done
  ssh -o BatchMode=yes "$MAC" "$DOCKER rm -f $cname >/dev/null 2>&1 || true; \
    $DOCKER run --rm --name $cname --cpus $CPUS --memory $MEM --memory-swap $MEM --shm-size 1g \
      --pids-limit 256 --env-file \$HOME/$REMOTE/env \
      -v \$HOME/$REMOTE/scripts/v2/miniwob_screen.py:/app/scripts/v2/miniwob_screen.py:ro \
      -v \$HOME/$REMOTE/src/tiny_eyes:/app/src/tiny_eyes:ro \
      -v \$HOME/$REMOTE/manifests:/app/manifests:ro \
      -v \$HOME/$REMOTE/out:/app/out \
      -w /app tiny-eyes-env python3 scripts/v2/miniwob_screen.py \
      --model-url $MODEL_URL --worker process --output out/$name.jsonl$args"
}

fetch() {
  local name=$1
  mkdir -p "$REPO/results/v2"
  ssh -o BatchMode=yes "$MAC" "cat ~/$REMOTE/out/$name.jsonl" > "$REPO/results/v2/$name.jsonl"
  echo "fetched results/v2/$name.jsonl ($(wc -l < "$REPO/results/v2/$name.jsonl" | tr -d ' ') episodes)"
}

case "$cmd" in
  sync) sync_code ;;
  run)
    shift
    [ $# -ge 1 ] || { echo "usage: $0 run NAME [miniwob_screen args]" >&2; exit 2; }
    name=$1; shift
    run_screen "$name" "$@"
    fetch "$name"
    ;;
  fetch) fetch "${2:?NAME}" ;;
  *) sed -n '2,20p' "$0"; exit 2 ;;
esac
