#!/usr/bin/env bash
# Benchmark the v2 env pool on the 2019 Intel Mac (OrbStack), driven from the M5 over SSH.
#
#   TINY_EYES_POOL_TOKEN=$(openssl rand -hex 16) scripts/v2/bench_env_pool_mac.sh 4 8 16 32
#
# Per level N: start container tey-pool-N (2 Chromium workers x N/2 contexts, limits below),
# wait for /health through an SSH tunnel, sample docker/host stats in the background, run the
# isolation check, then REPS timed load runs. Only tey-pool-N is ever removed, by name.
# The guard at the top refuses to run unless the live demo and the shopping-admin container are up.
set -euo pipefail

MAC=${MAC:-mac2019}  # ssh alias (~/.ssh/config: Host mac2019)
DOCKER=/usr/local/bin/docker
PORT=${PORT:-19101}
REPS=${REPS:-3}
DUR=${DUR:-90}
WARM=${WARM:-15}
CPUS=4          # the OrbStack Docker VM exposes 4 CPUs in total
MEM=4g          # the VM has ~5.9 GiB in total, shared with the live containers
REPO=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${OUT:-$REPO/results/v2/env_pool_bench}
TOKEN=${TINY_EYES_POOL_TOKEN:?set TINY_EYES_POOL_TOKEN (openssl rand -hex 16)}
[ $# -gt 0 ] || set -- 4 8 16 32

mkdir -p "$OUT"/{raw,summary,stats,isolation}

echo "== guard: live workloads must be running"
ssh "$MAC" "$DOCKER ps --format '{{.Names}}' | grep -qx tey-demo-app && $DOCKER ps --format '{{.Names}}' | grep -qx tey-wa-shopping-admin && pgrep -x llama-server >/dev/null"
echo "   demo + shopping-admin + llama-server up"

echo "== sync server module to the Mac bench dir (not the working tree)"
ssh "$MAC" 'mkdir -p ~/tey-pool-bench/src/tiny_eyes'
rsync -a "$REPO/src/tiny_eyes/__init__.py" "$REPO/src/tiny_eyes/v2_env_server.py" "$REPO/src/tiny_eyes/v2_obs.py" \
  "$MAC":tey-pool-bench/src/tiny_eyes/

if ! lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  ssh -f -N -o ExitOnForwardFailure=yes -o BatchMode=yes -L "$PORT":127.0.0.1:"$PORT" "$MAC"
fi

for N in "$@"; do
  name=tey-pool-$N
  per=$((N / 2))
  echo "== N=$N ($name: 2 workers x $per contexts)"
  ssh "$MAC" "$DOCKER rm -f $name >/dev/null 2>&1 || true; \
    TINY_EYES_POOL_TOKEN='$TOKEN' $DOCKER run -d --name $name --init \
      --cpus $CPUS --memory $MEM --memory-swap $MEM --pids-limit 512 --shm-size 1g \
      -p 127.0.0.1:$PORT:9000 -e TINY_EYES_POOL_TOKEN -v \$HOME/tey-pool-bench/src:/pool/src:ro \
      -w /pool --entrypoint sh tiny-eyes-env \
      -c 'PYTHONPATH=/pool/src exec python -m tiny_eyes.v2_env_server --host 0.0.0.0 --port 9000 --workers 2 --contexts-per-worker $per' >/dev/null"

  for _ in $(seq 1 60); do
    curl -sf -H "Authorization: Bearer $TOKEN" "http://127.0.0.1:$PORT/health" >/dev/null && break
    sleep 2
  done
  curl -sf -H "Authorization: Bearer $TOKEN" "http://127.0.0.1:$PORT/health" | tee "$OUT/summary/health_n$N.json"
  echo

  # host + container sampling, 4 s apart, for the whole level
  samples=$(( (REPS * (DUR + WARM + 30) + 120) / 4 ))
  ssh -T "$MAC" "for i in \$(seq 1 $samples); do date -u +%FT%TZ; \
      $DOCKER stats --no-stream --format '{{.Name}} cpu={{.CPUPerc}} mem={{.MemUsage}}' \
        $name tey-demo-app tey-wa-shopping-admin 2>/dev/null; \
      uptime; sleep 4; done" > "$OUT/stats/n$N.log" 2>&1 &
  sampler=$!

  python3 "$REPO/scripts/v2/bench_env_pool.py" --url "http://127.0.0.1:$PORT" --mode isolation \
    --contexts "$N" --rounds 6 > "$OUT/isolation/n$N.json"

  for r in $(seq 1 "$REPS"); do
    python3 "$REPO/scripts/v2/bench_env_pool.py" --url "http://127.0.0.1:$PORT" --contexts "$N" \
      --duration "$DUR" --warmup "$WARM" --seed "$((1000 + r))" \
      --out "$OUT/raw/n${N}_r${r}.jsonl" > "$OUT/summary/n${N}_r${r}.json"
    echo "   rep $r done"
  done

  curl -sf -H "Authorization: Bearer $TOKEN" "http://127.0.0.1:$PORT/metrics" > "$OUT/summary/metrics_n$N.json" || true
  ssh "$MAC" "$DOCKER inspect $name --format 'oom_killed={{.State.OOMKilled}} status={{.State.Status}} restarts={{.RestartCount}}'" \
    | tee "$OUT/summary/state_n$N.txt"
  kill "$sampler" 2>/dev/null || true
  wait "$sampler" 2>/dev/null || true
  ssh "$MAC" "$DOCKER rm -f $name >/dev/null"
  echo "   removed $name (only this container)"
done
echo "== done: $OUT"
