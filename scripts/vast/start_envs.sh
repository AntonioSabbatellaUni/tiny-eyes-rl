#!/usr/bin/env bash
# Start N env workers (ports 9000..) + the lease pool (8900), detached. Logs in /workspace/logs.
set -euo pipefail
N=${1:-8}
mkdir -p /workspace/logs
set -a; . /etc/environment; set +a
export MIRAGE_THREADS=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
pkill -f "tiny_eyes.server|tiny_eyes.pool" || true
urls=()
for i in $(seq 0 $((N - 1))); do
  port=$((9000 + i))
  nohup taskset -c "2-$(( $(nproc --all) - 1 ))" /venv/env/bin/python -m tiny_eyes.server --port $port > /workspace/logs/env_$port.log 2>&1 &
  urls+=("http://127.0.0.1:$port")
done
nohup /venv/env/bin/python -m tiny_eyes.pool --port 8900 --workers "$(IFS=,; echo "${urls[*]}")" \
  > /workspace/logs/pool.log 2>&1 &
sleep 2
for i in $(seq 0 $((N - 1))); do curl -sf "http://127.0.0.1:$((9000 + i))/health" > /dev/null || echo "worker $i not up"; done
echo "envs: $N workers + pool on :8900"
