#!/usr/bin/env bash
# Small fixed benchmark of one exported checkpoint on a Modal A10G (MODE=vllm modal_demo.py).
#   scripts/v2/ckpt_mini_eval.sh <hf_repo@revision> <out_dir>
# MiniWoB 13 test families x seed 200000 (max 12 steps) and WebShop 13 human test goals (max 10
# decisions), greedy, thinking per configs/v2/pilot.env, in parallel (MiniWoB concurrency 4: the env pool is
# shared with training; WebShop 13), then `modal app stop` of its own app (APP_NAME, default
# tiny-eyes-v2-minieval). Deadline MINI_EVAL_DEADLINE_S (1500). Writes <out_dir>/{miniwob_test,webshop_heldout}.jsonl and summary.json (one line);
# exits nonzero when a client failed or the summary is not complete (the launcher then retries).
# Costs money (~15 min of A10G). Env: M5_PY (eval venv), GPU (A10G).
set -euo pipefail
REF=${1:?hf_repo@revision}; OUT=${2:?out_dir}
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"
PY=${M5_PY:-$REPO/runs/v2-smoke/venv/bin/python}
APP=${APP_NAME:-tiny-eyes-v2-minieval}  # own app: never stops the demo/benchmark app
DEADLINE=${MINI_EVAL_DEADLINE_S:-1500}
set -a; . configs/v2/pilot.env; set +a
mkdir -p "$OUT"
say() { echo "$(date +%T) [mini-eval $REF] $*"; }
kids=()
cleanup() {
  [ ${#kids[@]} -gt 0 ] && kill "${kids[@]}" 2>/dev/null
  [ "${deployed:-0}" = 1 ] && modal app stop -y "$APP" >/dev/null 2>&1
  return 0
}
trap cleanup EXIT
trap 'say "deadline ${DEADLINE}s or signal: stopping"; exit 124' TERM INT
( sleep "$DEADLINE"; kill -TERM $$ 2>/dev/null ) & kids+=($!)

# the launcher heals the tunnel; here a down env-server only skips this step
st=$(scripts/v2/tunnel_mac2019.sh status 2>&1) || true
# a skip (nothing deployed) gives back the launcher's try (vast_pilot.sh .tries), at most 10 times per step
if ! grep -Eq '^env-server.*"ok": true' <<< "$st"; then
  skips=$(( $(cat "$OUT/.skips" 2>/dev/null || echo 0) + 1 )); echo $skips > "$OUT/.skips"
  t=$(cat "$OUT/.tries" 2>/dev/null || echo 0)
  [ $skips -le 10 ] && [ "$t" -gt 0 ] && echo $((t - 1)) > "$OUT/.tries"
  say "env-server tunnel down: skipped ($skips)"; exit 2
fi

say "deploy ($APP)"
APP_NAME=$APP MODE=vllm GPU=${GPU:-A10G} PILOT_INIT_MODEL="$REF" modal deploy scripts/v2/modal_demo.py > "$OUT/deploy.log" 2>&1 \
  || { say "modal deploy failed (see $OUT/deploy.log)"; exit 1; }
deployed=1
# ask the deployed app for its endpoint (prints <url>/v1); keep only the last URL of stdout
out=$(APP_NAME=$APP MODE=vllm PILOT_INIT_MODEL="$REF" "${MODAL_PY:-$HOME/.local/share/uv/tools/modal/bin/python}" scripts/v2/modal_demo.py 2>/dev/null) || true
url=$(grep -Eo 'https://[^ ]+' <<< "$out" | tail -1) || true
url=${url%/v1}
[ -n "$url" ] || { say "no endpoint URL from modal_demo.py"; exit 1; }
TINY_EYES_MODEL_TOKEN=$(cat "$HOME/.config/tiny-eyes/model_server_token"); export TINY_EYES_MODEL_TOKEN
TINY_EYES_V2_ENV_TOKEN=$(cat "${TINY_EYES_POOL_TOKEN_FILE:-$HOME/.config/tiny-eyes/env_pool_token}"); export TINY_EYES_V2_ENV_TOKEN
for _ in $(seq 60); do  # cold start ~4 min
  curl -sfL -m 30 -H "Authorization: Bearer $TINY_EYES_MODEL_TOKEN" "$url/v1/models" >/dev/null && break; sleep 10
done
curl -sfL -m 30 -H "Authorization: Bearer $TINY_EYES_MODEL_TOKEN" "$url/v1/models" >/dev/null || { say "/v1/models never answered"; exit 1; }

say "benchmark ($url)"
common=(--temperature 0 --max-new-tokens "$PILOT_MAX_NEW_TOKENS" --thinking "$PILOT_ENABLE_THINKING" --model-url "$url/v1")
tasks=$("$PY" scripts/v2/suite_args.py miniwob-test)
env PYTHONPATH=src HF_HUB_OFFLINE=1 "$PY" scripts/v2/miniwob_screen.py --purpose eval "${common[@]}" --concurrency 4 \
  --env-url http://127.0.0.1:19201 --tasks ${tasks//,/ } --seeds 200000 --group-size 1 --max-steps 12 \
  --screenshot-policy initial+on_demand --output "$OUT/miniwob_test.jsonl" > "$OUT/miniwob.log" 2>&1 & mw=$!; kids+=($mw)
env PYTHONPATH=src HF_HUB_OFFLINE=1 "$PY" scripts/v2/webshop_rollouts.py "${common[@]}" --concurrency 13 \
  --base http://127.0.0.1:3310 --split test --indices "$("$PY" scripts/v2/suite_args.py webshop-test)" \
  --samples 1 --max-decisions 10 --out "$OUT/webshop_heldout.jsonl" > "$OUT/webshop.log" 2>&1 & ws=$!; kids+=($ws)
rc=0; wait $mw || rc=$?; wait $ws || rc=$?
modal app stop -y "$APP" >/dev/null 2>&1 || true; deployed=0
n_mw=$(tr ',' '\n' <<< "$tasks" | grep -c .); n_ws=$(tr ',' '\n' <<< "$("$PY" scripts/v2/suite_args.py webshop-test)" | grep -c .)
PYTHONPATH=src "$PY" -m tiny_eyes.v2_mini_eval "$OUT/miniwob_test.jsonl" "$OUT/webshop_heldout.jsonl" \
  --label "$REF" --expected "$n_mw,$n_ws" > "$OUT/summary.json"
say "$(cat "$OUT/summary.json") (client exit $rc)"
# incomplete (infra errors / missing episodes): keep the summary for inspection, fail so the launcher retries
grep -q '"complete": true' "$OUT/summary.json" || { [ $rc -ne 0 ] || rc=3; say "incomplete eval (exit $rc)"; }
exit $rc
