#!/usr/bin/env bash
# Pause (stop, not destroy) a vast instance once it has been idle for IDLE_MIN minutes.
# Idle = GPU util < GPU_MAX % AND container CPU < CPU_MAX % of one core (both idle, so CPU-only
# env jobs or GPU-only jobs keep it alive). Runs on the Mac, never puts the API key on the box.
#
#   nohup scripts/vast/idle_watchdog.sh 62148579 > runs/watchdog.log 2>&1 < /dev/null &
#
# Keep it up on purpose: `ssh <box> touch /workspace/KEEP_ALIVE` (remove the file to re-arm).
# Exits when the instance is no longer running.
ID=${1:?instance id}
IDLE_MIN=${IDLE_MIN:-15} EVERY=${EVERY:-120} GPU_MAX=${GPU_MAX:-5} CPU_MAX=${CPU_MAX:-50}
# Optional budget guard (vast_pilot.sh sets it): stop after HARD_STOP_HOURS even if KEEP_ALIVE
# is present, so a crashed launcher cannot leave a rented box running. Unset = no hard stop.
HARD_STOP_HOURS=${HARD_STOP_HOURS:-}
START=$(date +%s)
K=$(cat ~/.config/vastai/vast_api_key)
api() { curl -s -m 20 -H "Authorization: Bearer $K" "$@"; }

info() {  # -> "status ip port" (direct ssh: the ssh*.vast.ai proxy is unreliable)
  api "https://console.vast.ai/api/v1/instances/" | python3 -c '
import sys, json
for i in json.load(sys.stdin).get("instances", []):
    if str(i["id"]) == sys.argv[1]:
        p = ((i.get("ports") or {}).get("22/tcp") or [{}])[0].get("HostPort")
        print(i.get("actual_status"), i.get("public_ipaddr"), p)' "$ID"
}

# stop, then retry every STOP_EVERY s until vast reports the instance is no longer running
stop_confirmed() {
  # done once vast no longer reports it running (also when the PUT is refused because it already stopped)
  until api -X PUT -H "Content-Type: application/json" -d '{"state":"stopped"}' \
          "https://console.vast.ai/api/v0/instances/$ID/" >/dev/null 2>&1; sleep 5
        [ "$(info 2>/dev/null | cut -d' ' -f1)" != running ]; do
    echo "$(date +%T) stop of $ID not confirmed, retrying in ${STOP_EVERY:-30}s"; sleep "${STOP_EVERY:-30}"
  done
  echo "$(date +%T) $ID stopped"
}

# prints "<max gpu util %> <container cpu % of one core over 10 s> <keep_alive 0/1>"
PROBE='u() { v=$(awk "/usage_usec/{print \$2}" /sys/fs/cgroup/cpu.stat 2>/dev/null)
  [ -n "$v" ] && echo $v || echo $(( $(cat /sys/fs/cgroup/cpuacct/cpuacct.usage) / 1000 )); }
a=$(u); sleep 10; b=$(u)
g=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | sort -n | tail -1)
echo "$g $(( (b - a) / 100000 )) $([ -e /workspace/KEEP_ALIVE ] && echo 1 || echo 0)"'

idle=0
while true; do
  read -r status host port <<< "$(info 2>/dev/null)"
  # hard stop first, so an empty API reply cannot postpone it (HARD_STOP_HOURS may be fractional)
  if [ -n "$HARD_STOP_HOURS" ] && awk -v e=$(( $(date +%s) - START )) -v h="$HARD_STOP_HOURS" 'BEGIN{exit !(e >= h * 3600)}'; then
    echo "$(date +%T) hard stop after ${HARD_STOP_HOURS} h budget -> stopping $ID"
    stop_confirmed; exit 0
  fi
  # an empty or broken API reply is not a state: retry instead of leaving the box unguarded
  if [ -z "$status" ]; then echo "$(date +%T) status read failed, retrying"; sleep "$EVERY"; continue; fi
  if [ "$status" != "running" ]; then echo "$(date +%T) status=$status, watchdog exits"; exit 0; fi
  read -r gpu cpu keep <<< "$(ssh -i ~/.ssh/vast_ai_ed25519 -o IdentitiesOnly=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes \
      -p "$port" "root@$host" "$PROBE" 2>/dev/null < /dev/null)"
  if [ -z "$gpu" ]; then
    echo "$(date +%T) probe failed (ssh), not counting"
  elif [ "$keep" = 1 ]; then
    idle=0; echo "$(date +%T) gpu=$gpu% cpu=$cpu% KEEP_ALIVE"
  elif [ "$gpu" -lt "$GPU_MAX" ] && [ "$cpu" -lt "$CPU_MAX" ]; then
    idle=$((idle + EVERY)); echo "$(date +%T) gpu=$gpu% cpu=$cpu% idle ${idle}s"
  else
    idle=0; echo "$(date +%T) gpu=$gpu% cpu=$cpu% busy"
  fi
  if [ "$idle" -ge $((IDLE_MIN * 60)) ]; then
    echo "$(date +%T) idle ${IDLE_MIN} min -> stopping $ID"
    stop_confirmed; exit 0
  fi
  sleep "$EVERY"
done
