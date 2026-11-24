#!/usr/bin/env bash
# Run ON the GPU box after WebShop Small is provisioned and vLLM is running.
# Env-only sweep 16/32/64/128 slots, then eval concurrency 12/32/64. Output includes
# reset/step percentiles and errors from bench_env_pool plus host CPU/RAM samples and GPU CSV.
set -euo pipefail
REPO=${REPO:-/workspace/tiny-eyes-rl}
PY=${PY:-/venv/env/bin/python}
URL=${URL:-http://127.0.0.1:19201}
VLLM=${VLLM:-http://127.0.0.1:18010/v1}
MODEL=${MODEL:-base}
PORT=${PORT:-19201}
OUT=${OUT:-/workspace/results/box-env-bench-$(date -u +%Y%m%dT%H%M%SZ)}
DURATION=${DURATION:-120}
WARMUP=${WARMUP:-20}
mkdir -p "$OUT" /workspace/logs
TINY_EYES_POOL_TOKEN=${TINY_EYES_POOL_TOKEN:-${TINY_EYES_V2_ENV_TOKEN:-}}
: "${TINY_EYES_POOL_TOKEN:?source the protected run env containing TINY_EYES_V2_ENV_TOKEN}"

for slots in 16 32 64 128; do
  workers=$slots; [ "$workers" -le 16 ] || workers=16
  contexts=$((slots / workers))
  REPO="$REPO" STATE=/workspace/env-services LOGS=/workspace/logs \
    bash "$REPO/scripts/v2/box_env_services.sh" stop
  REPO="$REPO" STATE=/workspace/env-services LOGS=/workspace/logs \
    PY="$PY" PORT="$PORT" WORKERS="$workers" CONTEXTS="$contexts" \
    bash "$REPO/scripts/v2/box_env_services.sh" start
  for _ in $(seq 1 60); do curl -fsS "$URL/health" >/dev/null && break; sleep 2; done
  pslog="$OUT/host_${slots}.log"
  (while kill -0 $$ 2>/dev/null; do
     ps -e -o %cpu=,rss=,comm= | awk '{cpu+=$1; rss+=$2} END {printf "cpu=%.1f%% mem=%.0fMiB\n",cpu,rss/1024}' >> "$pslog"
     sleep 5
   done) & sampler=$!
  TINY_EYES_POOL_TOKEN="$TINY_EYES_POOL_TOKEN" "$PY" "$REPO/scripts/v2/bench_env_pool.py" \
    --url "$URL" --contexts "$slots" --duration "$DURATION" --warmup "$WARMUP" \
    --out "$OUT/raw_${slots}.jsonl" > "$OUT/env_${slots}.json"
  kill "$sampler" 2>/dev/null || true
  printf 'slots=%s workers=%s contexts_per_worker=%s\n' "$slots" "$workers" "$contexts" | tee -a "$OUT/layout.txt"
done

TASKS=$(cd "$REPO" && "$PY" scripts/v2/suite_args.py miniwob-test)
SEEDS=${SEEDS:-200000}
# Ensure the 16-worker pool remains available for the eval sweep.
REPO="$REPO" STATE=/workspace/env-services LOGS=/workspace/logs PY="$PY" PORT="$PORT" \
  WORKERS=16 CONTEXTS=8 bash "$REPO/scripts/v2/box_env_services.sh" start
for concurrency in 12 32 64; do
  TINY_EYES_V2_ENV_SLOTS=$concurrency TINY_EYES_V2_ENV_TOKEN="$TINY_EYES_POOL_TOKEN" \
    "$PY" "$REPO/scripts/v2/miniwob_screen.py" --purpose eval --model-url "$VLLM" \
    --model-name "$MODEL" --env-url "$URL" --tasks $TASKS --seeds "$SEEDS" \
    --group-size 1 --concurrency "$concurrency" --temperature 0 --max-steps 12 \
    --max-new-tokens 128 --screenshot-policy initial+on_demand \
    --output "$OUT/eval_${concurrency}.jsonl" 2>&1 | tee "$OUT/eval_${concurrency}.log"
done
cp /workspace/logs/gpu_util.csv "$OUT/gpu_util.csv" 2>/dev/null || true
printf 'Benchmark output: %s\n' "$OUT"
