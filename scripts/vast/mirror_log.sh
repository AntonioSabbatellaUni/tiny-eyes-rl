#!/usr/bin/env bash
# Run on the Mac: every 60 s overwrite runs/vast_live.log with the tail of the remote training log
# plus pids / GPU / CPU, so we still know where a run got to if the instance becomes unreachable.
# usage: scripts/vast/mirror_log.sh <host> <port> [log_name]
HOST=$1; PORT=$2; LOG=${3:-smoke_outer}
OUT="$(dirname "$0")/../../runs/vast_live.log"
mkdir -p "$(dirname "$OUT")"
while true; do
  ssh -i ~/.ssh/vast_ai_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=20 -p "$PORT" "root@$HOST" "
    echo \"== \$(date -u +%FT%TZ)\"; read c < /sys/fs/cgroup/pids.current; echo \"pids \$c\";
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader;
    top -bn1 | sed -n 3p; tail -n 200 /workspace/logs/$LOG.log" 2>/dev/null > "$OUT.tmp" \
    && mv "$OUT.tmp" "$OUT" || echo "$(date -u +%FT%TZ) unreachable" >> "$OUT"
  sleep 60
done
