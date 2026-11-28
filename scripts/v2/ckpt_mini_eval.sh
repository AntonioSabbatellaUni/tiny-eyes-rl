#!/usr/bin/env bash
# Small fixed benchmark of one exported checkpoint on a Modal A10G (MODE=vllm modal_demo.py).
#   scripts/v2/ckpt_mini_eval.sh <hf_repo@revision> <out_dir>
# MiniWoB 13 test families x seed 200000 (max 12 steps) and WebShop 13 human test goals (max 10
# decisions), greedy, thinking per configs/v2/pilot.env, both at concurrency 13 in parallel; then
# `modal app stop`. Writes <out_dir>/{miniwob_test,webshop_heldout}.jsonl and summary.json (one line).
# Costs money (~15 min of A10G). Env: M5_PY (eval venv), GPU (A10G).
set -euo pipefail
REF=${1:?hf_repo@revision}; OUT=${2:?out_dir}
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"
PY=${M5_PY:-$REPO/runs/v2-smoke/venv/bin/python}
APP=tiny-eyes-v2-vllm
set -a; . configs/v2/pilot.env; set +a
mkdir -p "$OUT"
say() { echo "$(date +%T) [mini-eval $REF] $*"; }
trap 'modal app stop -y "$APP" >/dev/null 2>&1 || true' EXIT

# status output captured first: a `status | grep -q` pipe can die of SIGPIPE under pipefail
st=$(scripts/v2/tunnel_mac2019.sh status 2>&1) || true
grep -Eq '^env-server.*"ok": true' <<< "$st" || { scripts/v2/tunnel_mac2019.sh up >/dev/null 2>&1 || true
  st=$(scripts/v2/tunnel_mac2019.sh status 2>&1) || true; }
grep -Eq '^env-server.*"ok": true' <<< "$st" || { say "env-server tunnel down"; exit 2; }

say "deploy"
MODE=vllm GPU=${GPU:-A10G} PILOT_INIT_MODEL="$REF" modal deploy scripts/v2/modal_demo.py > "$OUT/deploy.log" 2>&1 \
  || { say "modal deploy failed (see $OUT/deploy.log)"; exit 1; }
# the deploy output wraps long URLs; ask the deployed app for its endpoint (prints <url>/v1)
url=$(MODE=vllm PILOT_INIT_MODEL="$REF" "${MODAL_PY:-$HOME/.local/share/uv/tools/modal/bin/python}" scripts/v2/modal_demo.py 2>/dev/null | tail -1)
url=${url%/v1}
[ -n "$url" ] || { say "no URL in deploy output (see $OUT/deploy.log)"; exit 1; }
TINY_EYES_MODEL_TOKEN=$(cat "$HOME/.config/tiny-eyes/model_server_token"); export TINY_EYES_MODEL_TOKEN
TINY_EYES_V2_ENV_TOKEN=$(cat "${TINY_EYES_POOL_TOKEN_FILE:-$HOME/.config/tiny-eyes/env_pool_token}"); export TINY_EYES_V2_ENV_TOKEN
for _ in $(seq 60); do  # cold start ~4 min
  curl -sfL -m 30 -H "Authorization: Bearer $TINY_EYES_MODEL_TOKEN" "$url/v1/models" >/dev/null && break; sleep 10
done
curl -sfL -m 30 -H "Authorization: Bearer $TINY_EYES_MODEL_TOKEN" "$url/v1/models" >/dev/null || { say "/v1/models never answered"; exit 1; }

say "benchmark ($url)"
common=(--temperature 0 --max-new-tokens "$PILOT_MAX_NEW_TOKENS" --thinking "$PILOT_ENABLE_THINKING" --concurrency 13 --model-url "$url/v1")
tasks=$("$PY" scripts/v2/suite_args.py miniwob-test)
env PYTHONPATH=src HF_HUB_OFFLINE=1 "$PY" scripts/v2/miniwob_screen.py --purpose eval "${common[@]}" \
  --env-url http://127.0.0.1:19201 --tasks ${tasks//,/ } --seeds 200000 --group-size 1 --max-steps 12 \
  --screenshot-policy initial+on_demand --output "$OUT/miniwob_test.jsonl" > "$OUT/miniwob.log" 2>&1 & mw=$!
env PYTHONPATH=src HF_HUB_OFFLINE=1 "$PY" scripts/v2/webshop_rollouts.py "${common[@]}" \
  --base http://127.0.0.1:3310 --split test --indices "$("$PY" scripts/v2/suite_args.py webshop-test)" \
  --samples 1 --max-decisions 10 --out "$OUT/webshop_heldout.jsonl" > "$OUT/webshop.log" 2>&1 & ws=$!
rc=0; wait $mw || rc=$?; wait $ws || rc=$?
modal app stop -y "$APP" >/dev/null 2>&1 || true
PYTHONPATH=src "$PY" -m tiny_eyes.v2_mini_eval "$OUT/miniwob_test.jsonl" "$OUT/webshop_heldout.jsonl" \
  --label "$REF" > "$OUT/summary.json"
say "$(cat "$OUT/summary.json") (client exit $rc)"
exit $rc
