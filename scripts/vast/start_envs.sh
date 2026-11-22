#!/usr/bin/env bash
# Start P env worker processes x K slots each (ports 9000..) + the lease pool (8900), detached.
#   start_envs.sh [P] [K]     default P = free cores (all minus 2), K = 2
# One process per core: Mirage is CPU-bound and serialized per process, so K>2-3 slots per
# process only overlaps browser waits. Env overrides: PY, LOGS, CORES (taskset range).
set -euo pipefail
ALL=$(nproc --all)
P=${1:-$(( ALL > 3 ? ALL - 2 : 1 ))}
K=${2:-2}
PY=${PY:-/venv/env/bin/python}
LOGS=${LOGS:-/workspace/logs}
CORES=${CORES:-$(( ALL > 3 ? 2 : 0 ))-$(( ALL - 1 ))}   # keep cores 0-1 free
mkdir -p "$LOGS"
[ -f /etc/environment ] && { set -a; . /etc/environment; set +a; }
export MIRAGE_THREADS=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
stop_old() {  # pkill without procps (slim containers): scan /proc
  for d in /proc/[0-9]*; do
    tr '\0' ' ' < "$d/cmdline" 2>/dev/null | grep -qE "tiny_eyes[.](server|pool)" && kill "${d#/proc/}" 2>/dev/null
  done; sleep 1; true
}
stop_old
urls=()
for i in $(seq 0 $((P - 1))); do
  port=$((9000 + i))
  nohup taskset -c "$CORES" "$PY" -m tiny_eyes.server --port $port --slots "$K" > "$LOGS/env_$port.log" 2>&1 &
  for k in $(seq 0 $((K - 1))); do urls+=("http://127.0.0.1:$port/s/$k"); done
done
nohup "$PY" -m tiny_eyes.pool --port 8900 --workers "$(IFS=,; echo "${urls[*]}")" > "$LOGS/pool.log" 2>&1 &
for i in $(seq 0 $((P - 1))); do   # browser + Mirage load takes a few seconds
  for _ in $(seq 60); do "$PY" -c "import urllib.request as u; u.urlopen('http://127.0.0.1:$((9000 + i))/health', timeout=2)" 2>/dev/null && break; sleep 1; done \
    || echo "worker $i not up (see $LOGS/env_$((9000 + i)).log)"
done
echo "envs: $P processes x $K slots = ${#urls[@]} parallel envs, pool on :8900"
