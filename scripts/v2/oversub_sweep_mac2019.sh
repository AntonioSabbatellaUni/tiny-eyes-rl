#!/usr/bin/env bash
# Sweep workers x contexts on the 2019 Mac pool, no LLM (random BID clicks). Bench runs on the Mac itself.
set -u
cd ~/projects/tiny-eyes-rl
OUT=results/v2/env_pool_bench/oversub
scp -q scripts/v2/bench_env_pool.py 100.82.143.17:tey-env-server/bench_env_pool.py
for cfg in ${CFGS:-6x8 8x8 8x10}; do
  w=${cfg%x*}; c=${cfg#*x}; n=$((w*c))
  echo "== $cfg ($n slots) $(date +%H:%M:%S)"
  ENV_WORKERS=$w ENV_CONTEXTS=$c ENV_MEM=8g ENV_PIDS=8192 ENV_SHM=2g scripts/v2/env_service_mac2019.sh deploy env | tail -1
  sleep 20
  ssh -o BatchMode=yes 100.82.143.17 "( while true; do /usr/local/bin/docker stats --no-stream --format '{{.CPUPerc}} {{.MemUsage}}' tey-env-server; sleep 4; done ) > ~/tey-env-server/stats_$cfg.txt 2>&1 & SP=\$!; \
    set -a; . ~/tey-env-server/env; set +a; python3 ~/tey-env-server/bench_env_pool.py --url http://127.0.0.1:19201 --contexts $n --duration 90 --warmup 15 --out ~/tey-env-server/oversub_$cfg.jsonl > ~/tey-env-server/oversub_$cfg.summary.json 2>&1; kill \$SP; /usr/local/bin/docker exec tey-env-server cat /sys/fs/cgroup/pids.peak 2>/dev/null > ~/tey-env-server/pids_$cfg.txt"
  scp -q 100.82.143.17:"tey-env-server/oversub_$cfg.*" 100.82.143.17:"tey-env-server/stats_$cfg.txt" 100.82.143.17:"tey-env-server/pids_$cfg.txt" $OUT/
  tail -c 1500 $OUT/oversub_$cfg.summary.json
done
echo "== restore 2x8"; ENV_WORKERS=2 ENV_CONTEXTS=8 scripts/v2/env_service_mac2019.sh deploy env | tail -1
echo DONE
