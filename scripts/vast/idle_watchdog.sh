#!/usr/bin/env bash
# Pause (stop, not destroy) a vast instance once it has been idle for IDLE_MIN minutes.
# Owner rule (2026-12-10): 5 idle minutes are enough to pause; outputs must already be saved by the job.
# Idle = GPU util < GPU_MAX % AND container CPU < CPU_MAX % of one core (both idle, so CPU-only
# env jobs or GPU-only jobs keep it alive). Runs on the Mac, never puts the API key on the box.
#
#   nohup scripts/vast/idle_watchdog.sh 62148579 > runs/watchdog.log 2>&1 < /dev/null &
#
# Keep it up on purpose for the expected job time: `ssh <box> 'echo 90 > /workspace/KEEP_ALIVE'` (minutes,
# counted from the file's mtime; an empty file = KEEP_ALIVE_MIN). Expired or removed -> idle pause re-arms.
# Exits when vast reports the instance exited/stopped/offline (or missing 3 reads in a row).
ID=${1:?instance id}
IDLE_MIN=${IDLE_MIN:-5} EVERY=${EVERY:-60} GPU_MAX=${GPU_MAX:-5} CPU_MAX=${CPU_MAX:-50} KEEP_ALIVE_MIN=${KEEP_ALIVE_MIN:-20}
# Optional budget guard (vast_pilot.sh sets it): stop after HARD_STOP_HOURS even if KEEP_ALIVE
# is present, so a crashed launcher cannot leave a rented box running. Unset = no hard stop.
HARD_STOP_HOURS=${HARD_STOP_HOURS:-}
START=$(date +%s)
# key via a curl config on a file descriptor: never in argv (ps) or logs
api() { curl -s -m 20 --config <(printf 'header = "Authorization: Bearer %s"\n' "$(cat ~/.config/vastai/vast_api_key)") "$@"; }

info() {  # -> "status ip port" (direct ssh: the ssh*.vast.ai proxy is unreliable)
  api "https://console.vast.ai/api/v1/instances/" | python3 -c '
import sys, json
for i in json.load(sys.stdin)["instances"]:
    if str(i["id"]) == sys.argv[1]:
        p = ((i.get("ports") or {}).get("22/tcp") or [{}])[0].get("HostPort")
        print(i.get("actual_status"), i.get("public_ipaddr"), p); break
else:
    print("missing")' "$ID"
}

# vast states that mean "not billing GPU time"; empty/garbled reads and loading keep it on.
# 'missing' (not in the listing) counts only after 3 reads in a row.
missing=0
gone_now() {
  if [ "$1" = missing ]; then missing=$((missing + 1)); [ "$missing" -ge 3 ]; return; fi
  missing=0; case "$1" in exited|stopped|offline) return 0 ;; esac; return 1
}
# stop, then (re)send it until vast reports a not-running state (also when the PUT is refused
# because the box already stopped)
stop_confirmed() {
  missing=0
  until api -X PUT -H "Content-Type: application/json" -d '{"state":"stopped"}' \
          "https://console.vast.ai/api/v0/instances/$ID/" >/dev/null 2>&1; sleep "${STOP_SETTLE:-5}"
        gone_now "$(info 2>/dev/null | cut -d' ' -f1)"; do
    echo "$(date +%T) stop of $ID not confirmed, retrying in ${STOP_EVERY:-30}s"; sleep "${STOP_EVERY:-30}"
  done
  echo "$(date +%T) $ID stopped"
}

# prints "<max gpu util %> <container cpu % of one core over 10 s> <keep_alive 0/1>"
PROBE='k() { f=/workspace/KEEP_ALIVE; t=$(stat -c %Y $f 2>/dev/null) || { echo 0; return; }
  m=$(head -c 8 $f 2>/dev/null | tr -dc 0-9); m=$((10#${m:-'"$KEEP_ALIVE_MIN"'}))
  [ $(( $(date +%s) - t )) -lt $(( m * 60 )) ] && echo 1 || echo 0; }
u() { v=$(awk "/usage_usec/{print \$2}" /sys/fs/cgroup/cpu.stat 2>/dev/null)
  [ -n "$v" ] && echo $v || echo $(( $(cat /sys/fs/cgroup/cpuacct/cpuacct.usage) / 1000 )); }
a=$(u); sleep 10; b=$(u)
g=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | sort -n | tail -1)
echo "$g $(( (b - a) / 100000 )) $(k)"'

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
  if [ "$status" != "running" ]; then
    if gone_now "$status"; then echo "$(date +%T) status=$status, watchdog exits"; exit 0; fi
    echo "$(date +%T) status=$status, still guarding"; sleep "$EVERY"; continue
  fi
  read -r gpu cpu keep <<< "$(ssh -i ~/.ssh/vast_ai_ed25519 -o IdentitiesOnly=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes \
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
