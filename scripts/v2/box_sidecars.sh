#!/usr/bin/env bash
# Box-side sidecars for a GRPO run, started by run_grpo_pilot_box.sh itself (so they run whenever training
# runs, without depending on the M5 launcher's ssh session). Each is a detached session (setsid -f), with
# a pid file under /workspace/logs/sidecars/; `start` is idempotent.
#
#   box_sidecars.sh start <run>    gpu logger + pool logger + checkpoint exporter
#   box_sidecars.sh stop           all three
#   box_sidecars.sh status
#
#   gpu       nvidia-smi every 5 s            -> /workspace/logs/gpu_util.csv
#   pool      env-pool /metrics every 5 s     -> /workspace/logs/pool_metrics.csv (needs TINY_EYES_V2_ENV_URL)
#   export    every 60 s: for each finished global_step_N (tracker >= N) not yet exported: verl model_merger
#             -> /workspace/hf_<run>_stepN (+SHA256SUMS), push to the private HF repo branch stepN
#             (PILOT_HF_REPO, token /workspace/secrets/hf_write_token), then touch .pushed.
#             Runs right after each save, before max_actor_ckpt_to_keep can prune it. Skipped for smoke-* runs.
#             Log: /workspace/logs/export.log
set -uo pipefail
REPO=${REPO:-/workspace/tiny-eyes-rl}
PY=${BOX_PY:-/venv/main/bin/python}
LOGS=/workspace/logs
PIDS=$LOGS/sidecars
TOKEN_FILE=${TOKEN_FILE:-/workspace/secrets/hf_write_token}
mkdir -p "$PIDS"

alive() { [ -f "$PIDS/$1.pid" ] && kill -0 "$(cat "$PIDS/$1.pid")" 2>/dev/null; }

launch() {  # launch <name> <command...>: detached session, pid recorded
  local name=$1; shift
  alive "$name" && { echo "$name: already running (pid $(cat "$PIDS/$name.pid"))"; return 0; }
  setsid bash -c 'echo $$ > "$0"; exec "${@}"' "$PIDS/$name.pid" "$@" > "$LOGS/sidecar_$name.out" 2>&1 < /dev/null &
  sleep 1
  alive "$name" && echo "$name: started (pid $(cat "$PIDS/$name.pid"))" || echo "$name: FAILED to start (see $LOGS/sidecar_$name.out)"
}

gpu_loop() {
  while true; do
    nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
      --format=csv,noheader >> "$LOGS/gpu_util.csv" 2>/dev/null
    sleep 5
  done
}

push_rollouts() {  # push_rollouts <run> <step>: snapshot /workspace/rollouts/<run> to a private HF dataset branch
  local run=$1 n=$2 src=/workspace/rollouts/$1 snap=/workspace/rollouts_snap_$1 repo=Antonyo/tiny-eyes-v2-$1-rollouts
  [ -d "$src" ] && [ -f "$TOKEN_FILE" ] || return 0
  [ "$(cat "$snap/.pushed" 2>/dev/null)" = "step$n" ] && return 0
  rm -rf "$snap" && cp -r "$src" "$snap" \
    && find "$snap" -name '*.jsonl' -exec "$PY" -c 'import sys
for p in sys.argv[1:]:  # writers may be mid-line: drop a torn last line
    b = open(p, "rb").read(); open(p, "wb").write(b[:b.rfind(b"\n") + 1])' {} + \
    && (cd "$snap" && find . -type f ! -name SHA256SUMS ! -name '.*' -print0 | xargs -0 sha256sum > SHA256SUMS) \
    && "$PY" "$REPO/scripts/v2/hf_checkpoint.py" push --folder "$snap" --repo-id "$repo" --revision "step$n" \
      --repo-type dataset --token-file "$TOKEN_FILE" --run "$run" && echo "step$n" > "$snap/.pushed" \
    && echo "$(date +%T) rollouts step $n: pushed to $repo" || echo "$(date +%T) rollouts step $n: push FAILED"
}

export_loop() {
  local run=$1 repo override=${PILOT_HF_REPO:-}
  # shellcheck disable=SC1091
  set -a; . "$REPO/configs/v2/pilot.env"; set +a
  [ -n "$override" ] && PILOT_HF_REPO=$override   # the run's env file wins over the repo default
  repo=${PILOT_HF_REPO//\{run\}/$run}
  while true; do
    local done_n n src dst
    done_n=$(cat "/workspace/ckpt/$run/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
    for src in /workspace/ckpt/"$run"/global_step_*; do
      [ -d "$src/actor/huggingface" ] || continue
      n=${src##*global_step_}
      [ "$n" -le "$done_n" ] || continue
      dst=/workspace/hf_${run}_step$n
      [ "$(cat "$dst/.pushed" 2>/dev/null)" = "$repo@step$n" ] && continue
      exec 9> "/workspace/hf_${run}_step$n.lock"   # shared with pull_pilot.sh: one merge/push at a time
      flock -n 9 || { exec 9>&-; continue; }
      if [ ! -f "$dst/.ok" ]; then
        echo "$(date +%T) step $n: merge"
        "$PY" -m verl.model_merger merge --backend fsdp --local_dir "$src/actor" --target_dir "$dst" \
          > "$LOGS/merge_${run}_$n.log" 2>&1 \
          && cp /workspace/models/qwen3.5-0.8b-original/*preprocessor_config.json "$dst/" \
          && (cd "$dst" && find . -type f ! -name SHA256SUMS ! -name '.*' -print0 | xargs -0 sha256sum > SHA256SUMS) \
          && touch "$dst/.ok" || { echo "$(date +%T) step $n: merge FAILED (see merge_${run}_$n.log)"; exec 9>&-; continue; }
      fi
      [ -f "$TOKEN_FILE" ] || { echo "$(date +%T) step $n: no HF token on the box; merged only"; exec 9>&-; continue; }
      echo "$(date +%T) step $n: push to $repo@step$n"
      "$PY" "$REPO/scripts/v2/hf_checkpoint.py" push --folder "$dst" --repo-id "$repo" --revision "step$n" \
        --token-file "$TOKEN_FILE" --run "$run" && echo "$repo@step$n" > "$dst/.pushed" \
        && echo "$(date +%T) step $n: pushed" || echo "$(date +%T) step $n: push FAILED, retry next round"
      exec 9>&-
    done
    # rollouts are cumulative: push them once per new checkpoint (latest step); a failure retries next round
    [ "$done_n" -gt 0 ] && push_rollouts "$run" "$done_n"
    sleep 60
  done
}

case "${1:-status}" in
  start)
    run=${2:?run name}
    export -f gpu_loop export_loop push_rollouts
    export REPO PY LOGS TOKEN_FILE
    launch gpu bash -c gpu_loop
    if [ -n "${TINY_EYES_V2_ENV_URL:-}" ]; then
      launch pool "$PY" "$REPO/scripts/v2/pool_metrics_log.py" --url "$TINY_EYES_V2_ENV_URL" --out "$LOGS/pool_metrics.csv"
    else
      echo "pool: TINY_EYES_V2_ENV_URL unset, not started"
    fi
    case "$run" in
      smoke-*) echo "export: smoke run, not started" ;;
      *) launch "export" bash -c "export_loop $run >> $LOGS/export.log 2>&1" ;;
    esac
    ;;
  stop)
    for n in gpu pool export; do alive "$n" && kill -- -"$(cat "$PIDS/$n.pid")" 2>/dev/null; rm -f "$PIDS/$n.pid"; done
    echo stopped
    ;;
  status)
    for n in gpu pool export; do alive "$n" && echo "$n: running" || echo "$n: stopped"; done
    ;;
  *) echo "usage: $0 start <run>|stop|status" >&2; exit 2 ;;
esac
