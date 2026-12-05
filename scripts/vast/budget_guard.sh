#!/usr/bin/env bash
# Hard budget stop for one vast instance: stop (pause, never destroy) when EITHER limit is reached.
#   spend  = elapsed hours x the instance's dph_total (vast API)  >= PILOT_MAX_USD   (default $4)
#   hours  = elapsed wall clock                                    >= HARD_STOP_HOURS (default 8)
# It complements idle_watchdog.sh (which pauses idle boxes); the launcher runs both. Storage cost is
# not in dph_total: check the vast console for the disk line.
#
#   scripts/vast/budget_guard.sh <instance_id>            (env: PILOT_MAX_USD, HARD_STOP_HOURS, EVERY)
#   BUDGET_GUARD_TEST=1 ...                               read status/price from env, no API (tests)
#
# The API key is read from ~/.config/vastai/vast_api_key and passed to curl through a config on a
# file descriptor, so it never appears in a command line or in the log.
set -euo pipefail
ID=${1:?instance id}
MAX_USD=${PILOT_MAX_USD:-4}
MAX_HOURS=${HARD_STOP_HOURS:-8}
EVERY=${EVERY:-120}
STOP_EVERY=${STOP_EVERY:-30}   # retry delay until vast reports the instance not running
START=${BUDGET_START_EPOCH:-$(date +%s)}
TEST=${BUDGET_GUARD_TEST:-0}

api_get() {
  curl -s -m 20 --config <(printf 'header = "Authorization: Bearer %s"\n' "$(cat "$HOME/.config/vastai/vast_api_key")") \
    "https://console.vast.ai/api/v1/instances/"
}

# -> "<status> <dph_total>" for ID; 'missing' when the instance is not in this account
fields() {
  if [ "$TEST" = 1 ]; then echo "${BUDGET_TEST_STATUS:-running} ${BUDGET_TEST_DPH:-0}"; return; fi
  api_get | python3 -c '
import json, sys
found = [i for i in json.load(sys.stdin).get("instances", []) if str(i["id"]) == sys.argv[1]]
if not found:
    print("missing 0")
else:
    print(found[0].get("actual_status"), found[0].get("dph_total") or 0)' "$ID"
}

stop_instance() {
  if [ "$TEST" = 1 ]; then echo "STOP $ID (test: no API call)"; return; fi
  curl -s -m 20 --config <(printf 'header = "Authorization: Bearer %s"\n' "$(cat "$HOME/.config/vastai/vast_api_key")") \
    -X PUT -H 'Content-Type: application/json' -d '{"state":"stopped"}' \
    "https://console.vast.ai/api/v0/instances/$ID/" | python3 -c '
import json, sys
sys.exit(0 if json.load(sys.stdin).get("success") is True else 1)'
}

# vast states that mean "not billing GPU time"; anything else (running, loading, created, an empty or
# garbled read) keeps the guard on. 'missing' counts only after 3 reads in a row (a partial listing).
off() { case "$1" in exited|stopped|offline) return 0 ;; esac; return 1; }
missing=0
gone_now() {  # <status>: 0 when the instance is confirmed not running
  if [ "$1" = missing ]; then missing=$((missing + 1)); [ "$missing" -ge 3 ]; return; fi
  missing=0; off "$1"
}

# stop, then keep (re)sending it until vast reports a not-running state (a rejected or lost PUT
# must not leave a paid GPU up; a PUT refused because the box already stopped also ends here)
stop_confirmed() {
  if [ "$TEST" = 1 ]; then stop_instance; return; fi
  missing=0
  until stop_instance 2>/dev/null; sleep "${STOP_SETTLE:-5}"; gone_now "$(fields 2>/dev/null | cut -d' ' -f1)"; do
    echo "$(date +%T) budget guard: stop of $ID not confirmed, retrying in ${STOP_EVERY}s"
    sleep "$STOP_EVERY"
  done
  echo "$(date +%T) budget guard: $ID stopped"
}

# decide <elapsed seconds> <status> <dph> -> prints "stop <reason>" or "continue <spend>"
decide() {
  awk -v s="$1" -v st="$2" -v r="$3" -v cap="$MAX_USD" -v hmax="$MAX_HOURS" 'BEGIN {
    h = s / 3600; spend = h * r;
    if (st == "" && h < hmax) { print "retry"; exit }  # empty API reply: not a state
    if (st ~ /^(exited|stopped|offline|missing)$/) { print "gone " st; exit }  # loading etc.: keep guarding
    if (h >= hmax) { printf "stop hours %.2f >= %s\n", h, hmax; exit }
    if (r > 0 && spend >= cap) { printf "stop spend %.2f >= %s (rate %s/h)\n", spend, cap, r; exit }
    printf "continue %.2f USD %.2f h\n", spend, h
  }'
}

while true; do
  read -r status dph <<< "$(fields 2>/dev/null)"
  verdict=$(decide $(( $(date +%s) - START )) "$status" "$dph")
  case "$verdict" in
    stop*) echo "$(date +%T) budget guard: ${verdict#stop }"; stop_confirmed; exit 0 ;;
    gone*) if gone_now "${verdict#gone }"; then echo "$(date +%T) instance $ID is ${verdict#gone }: budget guard exits"; exit 0; fi
           echo "$(date +%T) budget guard: instance $ID ${verdict#gone } (read $missing/3), retrying" ;;
    retry) echo "$(date +%T) budget guard: status read failed, retrying" ;;
    *) echo "$(date +%T) budget guard: ${verdict#continue }" ;;
  esac
  [ "$TEST" = 1 ] && exit 0
  sleep "$EVERY"
done
