#!/usr/bin/env bash
# One staged command for the v2 GPU sequence on a vast.ai instance the owner has already approved and rented.
#
#   scripts/v2/vast_pilot.sh --instance <ID> --variant axtree|mm [--stages smoke,baseline,screen,pilot,eval]
#        [--run NAME] [--curriculum PATH] [--env-url URL] [--max-usd X] [--max-hours H]
#        [--skip-setup] [--keep-up] [--dry-run]
#
# Stages, always run in this order (any subset; default = PILOT_STAGES in configs/v2/pilot.env):
#   smoke     1 GRPO update on CUDA (run_grpo_pilot.sh with PILOT_UPDATES=1). Nothing is published.
#   baseline  frozen eval of the ORIGINAL model under vLLM: MiniWoB test, WebShop held-out (human goals),
#             WebArena eval subset, day-to-day test. Label "base".
#   screen    vLLM screen: MiniWoB candidate families and curated WebShop train goals ->
#             manifests/v2_curriculum_RUN.json (scripts/v2/curriculum_manifest.py).
#   pilot     GRPO on the curriculum mixture, PILOT_UPDATES updates; checkpoints at 10 and 20 go to the
#             private HF repo; this Mac pulls and verifies them.
#   eval      frozen eval of step10 and step20 (HF exports on the box). Labels "step10", "step20".
# After eval: results/v2/<date>_<run>_eval.md (base / step10 / step20 table, scripts/v2/eval_table.py).
#
# Every run first: preflight (M5 tools and env services), instance status and the cost
# estimate against PILOT_MAX_USD and PILOT_MAX_HOURS before any resume, the two watchdogs (idle pause and
# the budget guard), caffeinate for this Mac, the M5 <-> box tunnel (scripts/v2/tunnel_box.sh), repo sync,
# setup once, and the original and configured GRPO init models staged with sha256 checks.
#
# Teardown: the keep-alive is released and the tunnel closed. The instance is PAUSED (stop, never destroy)
# only when every selected stage passed; --keep-up never pauses. After a failure the watchdogs stop it.
#
# This script never rents or creates an instance. It never prints the API key (0600 header file, removed on
# exit). The HF write token (TINY_EYES_HF_WRITE_TOKEN) goes to the box over ssh stdin, mode 600.
set -euo pipefail

usage() { sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'; }

INSTANCE=""; VARIANT=""; RUN=""; ENV_URL=""; MAX_HOURS=""; MAX_USD=""; STAGES=""; CURRICULUM=""
SKIP_SETUP=0; KEEP_UP=0; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --instance) INSTANCE=$2; shift 2 ;;
    --variant) VARIANT=$2; shift 2 ;;
    --run) RUN=$2; shift 2 ;;
    --stages) STAGES=$2; shift 2 ;;
    --curriculum) CURRICULUM=$2; shift 2 ;;
    --env-url) ENV_URL=$2; shift 2 ;;
    --max-hours) MAX_HOURS=$2; shift 2 ;;
    --max-usd) MAX_USD=$2; shift 2 ;;
    --skip-setup) SKIP_SETUP=1; shift ;;
    --keep-up) KEEP_UP=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
OVERRIDES=$(env | grep -E '^(PILOT_|TINY_EYES_ACTION_FORMAT=|TINY_EYES_V2_OBS_HISTORY=)' || true)
set -a; . "$REPO/configs/v2/pilot.env"; set +a   # exported: pull_pilot.sh reads the PILOT_* values
while IFS= read -r kv; do [ -n "$kv" ] && export "$kv"; done <<< "$OVERRIDES"
PILOT_ENV_SLOTS=${PILOT_ENV_SLOTS:-16}
case "$PILOT_ENV_HOST" in mac2019|box) ;; *) echo "PILOT_ENV_HOST must be mac2019 or box" >&2; exit 2 ;; esac
PILOT_EVAL_CONCURRENCY=${PILOT_EVAL_CONCURRENCY:-$PILOT_ENV_SLOTS}

[ "$DRY" = 1 ] && INSTANCE=${INSTANCE:-"<instance-id>"}
[ -n "$INSTANCE" ] || { echo "--instance is required (the approved, already-rented vast instance id)" >&2; exit 2; }
case "$VARIANT" in axtree|mm) ;; *) echo "--variant must be axtree or mm" >&2; exit 2 ;; esac

ALL_STAGES="smoke baseline screen pilot eval"
SEL=" "
for s in $(echo "${STAGES:-$PILOT_STAGES}" | tr ',' ' '); do
  case " $ALL_STAGES " in *" $s "*) SEL="$SEL$s " ;; *) echo "unknown stage: $s (smoke,baseline,screen,pilot,eval)" >&2; exit 2 ;; esac
done
want() { case "$SEL" in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
ORDERED=""; for s in $ALL_STAGES; do want "$s" && ORDERED="$ORDERED $s"; done
ORDERED=${ORDERED# }

RUN=${RUN:-v2pilot-$VARIANT-$(date -u +%Y%m%d%H%M)}
MAX_HOURS=${MAX_HOURS:-$PILOT_MAX_HOURS}
MAX_USD=${MAX_USD:-$PILOT_MAX_USD}
CURRICULUM=${CURRICULUM:-$REPO/manifests/v2_curriculum_$RUN.json}
ENV_BOX_URL="http://127.0.0.1:$PILOT_ENV_PORT"
ENV_URL=${ENV_URL:-$ENV_BOX_URL}
KEY_FILE=$HOME/.config/vastai/vast_api_key
SSH_KEY=$HOME/.ssh/vast_ai_ed25519
API_LIST=https://console.vast.ai/api/v1/instances/
API_INST=https://console.vast.ai/api/v0/instances/$INSTANCE/
BOX=/workspace/tiny-eyes-rl
BOXRES=/workspace/results/$RUN
VLLM_BOX=http://127.0.0.1:$PILOT_VLLM_PORT/v1
VLLM_M5=http://127.0.0.1:$PILOT_M5_VLLM_PORT/v1
# run_grpo_pilot_box.sh refuses optimizer_offload=False without these two flags (budgets are validated by the smoke)
OFFLOAD_FLAGS=""; [ "${PILOT_OPTIMIZER_OFFLOAD:-True}" = False ] && OFFLOAD_FLAGS="--disable-optimizer-offload --token-budget-validated"
PILOT_INIT_MODEL_DIR=${PILOT_INIT_MODEL_DIR:-/workspace/models/v2pilot-init}
export M5_PY=${M5_PY:-$REPO/runs/v2-smoke/venv/bin/python}
[ "$DRY" = 0 ] || [ -x "$M5_PY" ] || M5_PY=python3
LOCAL_RUN=$REPO/runs/$RUN
RES=$REPO/results/v2/$RUN
HOST="<box-ip>"; PORT="<ssh-port>"; HDR=""; KEEP_SET=0; PAUSED=0; TUNNEL_UP=0; TIMED_STAGE=""
TRAIN_RC=""; BOX_READY=0; STAGE_FAILS=0; CAFFEINATE_PID=""
TOKEN_FILE=/workspace/secrets/hf_write_token
# Secrets default to the local files (700/600), so a run needs no manual exports; values are never printed.
SECRETS=$HOME/.config/tiny-eyes
[ -z "${TINY_EYES_HF_WRITE_TOKEN:-}" ] && [ -f "$SECRETS/hf_write_token" ] && TINY_EYES_HF_WRITE_TOKEN=$(cat "$SECRETS/hf_write_token")
# box: the pool token is generated on the box (below) unless one is given
[ "$PILOT_ENV_HOST" = mac2019 ] && [ -z "${TINY_EYES_V2_ENV_TOKEN:-}" ] && [ -f "$SECRETS/env_pool_token" ] && TINY_EYES_V2_ENV_TOKEN=$(cat "$SECRETS/env_pool_token")
HF_REPO=${PILOT_HF_REPO//\{run\}/$RUN}
STEP=0
EST_TERMS="$PILOT_EST_HOURS_OVERHEAD"
[ "$SKIP_SETUP" = 1 ] || EST_TERMS="$EST_TERMS+$PILOT_EST_HOURS_SETUP"
for s in $ORDERED; do
  case $s in
    smoke) EST_TERMS="$EST_TERMS+$PILOT_EST_HOURS_SMOKE" ;;
    baseline) EST_TERMS="$EST_TERMS+$PILOT_EST_HOURS_BASELINE" ;;
    screen) EST_TERMS="$EST_TERMS+$PILOT_EST_HOURS_SCREEN" ;;
    pilot) EST_TERMS="$EST_TERMS+$PILOT_EST_HOURS_PILOT" ;;
    eval) EST_TERMS="$EST_TERMS+$PILOT_EST_HOURS_EVAL" ;;
  esac
done
EST_HOURS=$(awk "BEGIN{print $EST_TERMS}")

say() { printf '%s %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }  # stderr: $(job_wait) must return only the exit code
step() { STEP=$((STEP + 1)); printf '\n== [%d] %s\n' "$STEP" "$*"; }
show() { printf '   $ %s\n' "$*"; }

# run <cmd...>: print the command; execute unless --dry-run
run() { show "$(printf '%q ' "$@")"; [ "$DRY" = 1 ] || "$@"; }

BOX_SSH=(-i "$SSH_KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15
         -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=15)

# rssh '<remote shell>': run on the box over the direct ssh port
rssh() {
  if [ "$DRY" = 1 ]; then printf '   $ ssh root@%s:%s <<remote>>\n' "$HOST" "$PORT"; printf '%s\n' "$1" | sed 's/^/       | /'; return 0; fi
  ssh "${BOX_SSH[@]}" -p "$PORT" "root@$HOST" "$1"
}

# api <METHOD> <url> [json]: vast REST call with the key in a 0600 header file (never printed)
api() {
  local method=$1 url=$2 body=${3:-}
  if [ "$DRY" = 1 ]; then show "curl -s -K <header: Authorization from $KEY_FILE> -X $method $url${body:+ -d '$body'}"; return 0; fi
  if [ -n "$body" ]; then curl -s -m 30 -K "$HDR" -X "$method" -H 'Content-Type: application/json' -d "$body" "$url"
  else curl -s -m 30 -K "$HDR" -X "$method" "$url"; fi
}

stop_instance() {
  api PUT "$API_INST" '{"state":"stopped"}' | "$M5_PY" -c '
import json, sys
sys.exit(0 if json.load(sys.stdin).get("success") is True else 1)
'
}

# instance_fields -> "<status> <ip> <ssh port> <dph_total>" for INSTANCE
instance_fields() {
  api GET "$API_LIST" | "$M5_PY" -c '
import json, sys
found = [i for i in json.load(sys.stdin).get("instances", []) if str(i["id"]) == sys.argv[1]]
if not found:
    sys.exit("instance " + sys.argv[1] + " is not in this account")
i = found[0]
port = ((i.get("ports") or {}).get("22/tcp") or [{}])[0].get("HostPort")
print(i.get("actual_status"), i.get("public_ipaddr"), port, i.get("dph_total") or 0)' "$INSTANCE"
}

# job_start <name> <remote command>: nohup on the box; exit code in /workspace/logs/<name>.exit
# The job runs in its own session (setsid) with every fd redirected, and the ssh has no stdin (-n) and a
# 90 s cap: on vast boxes the start ssh used to stay open for the whole job, so nothing after it ran
# (v2pilot2: no checkpoint pulls). The job is tracked through its .exit file, never through this ssh.
job_start() {
  local cmd="mkdir -p /workspace/logs /workspace/pilot && rm -f /workspace/logs/$1.exit && cd $BOX && rm -f /workspace/logs/$1.pid && setsid nohup bash -c 'echo \$\$ > /workspace/logs/$1.pid; set -a; . /workspace/pilot/$RUN.env; set +a; $2; echo \$? > /workspace/logs/$1.exit' > /workspace/logs/$1.nohup 2>&1 < /dev/null & echo started $1"
  if [ "$DRY" = 1 ]; then rssh "$cmd"; return 0; fi
  local attempt rc pid waited
  # ssh exits 255 when it cannot connect (v2pilot3: one timeout = job never started, smoke "failed" 97)
  for attempt in 1 2 3 4 5; do
    ssh -n "${BOX_SSH[@]}" -p "$PORT" "root@$HOST" "$cmd" &
    pid=$! waited=0
    while kill -0 "$pid" 2>/dev/null && [ "$waited" -lt 90 ]; do sleep 1; waited=$((waited + 1)); done
    if kill -0 "$pid" 2>/dev/null; then  # macOS has no timeout(1)
      kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true  # set -e: a killed ssh must not end the launcher
      say "job $1: start ssh held open past 90 s; closed it (job tracked by its .exit file)"; return 0
    fi
    rc=0; wait "$pid" || rc=$?
    [ "$rc" -ne 255 ] && return "$rc"
    say "job $1: start ssh could not connect (attempt $attempt/5); retrying in 15 s"; sleep 15
  done
  return 255
}

# heal_sleep: sleep 2 min, checking the M5->Mac env-pool forward every 10 s. When the env-server
# line is DOWN (or status itself fails), restart the Mac tunnel and re-ensure the box tunnel, so the
# agent loop's 180 s transport wait keeps the step. WebShop/synth DOWN alone does not heal (it would
# kill healthy leases every 10 s).
heal_sleep() {
  local i j out mac=$REPO/scripts/v2/tunnel_mac2019.sh log=$LOCAL_RUN/tunnel_heal.log
  [ "$PILOT_ENV_HOST" = mac2019 ] || { sleep 120; return 0; }  # box: the pool is local, nothing to heal
  for i in $(seq 12); do
    sleep 10
    out=$("$mac" status 2>&1) || out="$out FAILED"
    grep -Eq '^env-server.*DOWN|FAILED' <<< "$out" || continue
    say "env tunnel DOWN; healing (tunnel_mac2019.sh down/up + box tunnel)"
    { echo "--- $(date) status: $out"; "$mac" down
      for j in 1 2 3 4 5 6 7 8 9 10; do
        out=$("$mac" status 2>&1) || true
        case "$out" in *"tunnel: down"*) break ;; esac; sleep 1
      done
      "$mac" up && "$REPO/scripts/v2/tunnel_box.sh" up "$HOST" "$PORT"; } >>"$log" 2>&1 \
      || say "env tunnel heal failed (see $log); retrying in 10 s"
    out=$("$mac" status 2>&1) || out="$out FAILED"
    echo "$out" >>"$log"
    if grep -Eq '^env-server.*DOWN|FAILED' <<< "$out"; then say "env tunnel still DOWN after heal"
    else say "env tunnel healed"; fi
  done
}

# job_wait <name> [pull-hook]: poll every 2 min; prints the exit code; 1 when the box stays unreachable 30 min
job_wait() {
  local name=$1 hook=${2:-} fails=0 state
  if [ "$DRY" = 1 ]; then printf '   $ poll /workspace/logs/%s.exit every 2 min until it exists%s\n' "$name" "${hook:+; each round: $hook}" >&2; echo 0; return 0; fi
  while true; do
    # A job whose process is gone without an .exit file (never started, or killed) ends as 97.
    if state=$(rssh "if [ -f /workspace/logs/$name.exit ]; then echo DONE \$(cat /workspace/logs/$name.exit); \
        elif [ -f /workspace/logs/$name.pid ] && kill -0 \$(cat /workspace/logs/$name.pid) 2>/dev/null; then echo RUNNING; \
        else echo DONE 97; fi" 2>/dev/null); then
      fails=0
    else
      fails=$((fails + 1)); say "box unreachable ($fails/15) while waiting for $name"
      [ "$fails" -ge 15 ] && return 1
      sleep 120; continue
    fi
    [ -n "$hook" ] && { $hook || say "pull round failed (see $LOCAL_RUN/pull.log); retrying next round"; }
    case "$state" in DONE*) echo "${state#DONE }"; return 0 ;; esac
    say "job $name: running"
    heal_sleep
  done
}

die() { say "STOP: $*"; exit 1; }

# Persist the active stage even when a later command exits early.
stage_time() {
  [ "$DRY" = 0 ] || return 0
  "$M5_PY" - "$LOCAL_RUN/manifest.json" "$1" "$2" <<'PYTIME'
import datetime as dt
import json
import sys
from pathlib import Path

path, stage, event = Path(sys.argv[1]), *sys.argv[2:]
manifest = json.loads(path.read_text())
manifest.setdefault("stage_times", {}).setdefault(stage, {})[event] = (
    dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
)
tmp = path.with_suffix(".tmp")
tmp.write_text(json.dumps(manifest, indent=1) + "\n")
tmp.replace(path)
PYTIME
}
stage_begin() { TIMED_STAGE=$1; stage_time "$1" start_utc; }
stage_end() { stage_time "$TIMED_STAGE" end_utc; TIMED_STAGE=""; }

cleanup() {
  local rc=$?
  if [ "$DRY" = 0 ]; then
    [ -z "$TIMED_STAGE" ] || stage_end || true
    [ -n "$HDR" ] && rm -f "$HDR"
    [ -n "$CAFFEINATE_PID" ] && kill "$CAFFEINATE_PID" 2>/dev/null || true
    if [ "$BOX_READY" = 1 ]; then
      ssh "${BOX_SSH[@]}" -p "$PORT" "root@$HOST" \
          "$BOX/scripts/v2/box_vllm.sh stop >/dev/null 2>&1; $BOX/scripts/v2/box_env_services.sh stop >/dev/null 2>&1; rm -f $TOKEN_FILE /workspace/KEEP_ALIVE" < /dev/null 2>/dev/null || true
    fi
    [ "$TUNNEL_UP" = 1 ] && "$REPO/scripts/v2/tunnel_box.sh" down "$HOST" > /dev/null 2>&1 || true
    # The watchdogs stay running on purpose: they are the cost guard after this launcher exits.
    if [ "$PAUSED" = 0 ] && [ "$KEEP_SET" = 1 ]; then
      say "keep-alive released; the watchdogs may stop the box once idle or at the budget cap. Instance NOT paused: rc=$rc"
    fi
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# ---------------------------------------------------------------------------------------------
step "preflight: M5 tools, files, Python entry points and environment services"
show "# stages (canonical order): ${ORDERED:-none}   run: $RUN   variant: $VARIANT"
[ "$DRY" = 1 ] || [ -x "$M5_PY" ] || die "project Python is missing at $M5_PY (runs/v2-smoke/venv); create the venv or set M5_PY"
[ "$DRY" = 1 ] || [[ "$INSTANCE" =~ ^[0-9]+$ ]] || die "invalid instance id"
m5_help="eval_table suite_args"
if want screen; then m5_help="$m5_help webshop_rollouts curriculum_manifest"; fi
case "${PILOT_EVAL_M5_SUITES:-0}" in 0|1|webshop) ;; *) die "PILOT_EVAL_M5_SUITES must be 0, 1 or webshop" ;; esac
if { want baseline || want eval; } && [ "${PILOT_EVAL_M5_SUITES:-0}" != 0 ]; then
  m5_help="$m5_help webshop_rollouts"
  [ "$PILOT_EVAL_M5_SUITES" = 1 ] && m5_help="$m5_help webarena_rollouts daytoday_bench"
fi
if want pilot && [ "$PILOT_CHECKPOINT_TRANSFER" = hf ]; then m5_help="$m5_help hf_checkpoint"; fi
for script in $m5_help; do
  run env PYTHONPATH=src HF_HUB_OFFLINE=1 "$M5_PY" "scripts/v2/$script.py" --help >/dev/null \
    || die "$script.py failed its import check in $M5_PY"
done

run bash -c "for t in curl ssh rsync shasum python3 awk; do command -v \$t >/dev/null || { echo missing \$t; exit 1; }; done"
run test -f "$KEY_FILE"
run test -f "$SSH_KEY"
run test -f "$REPO/configs/agent_loop_v2_$VARIANT.yaml"
run test -f "$REPO/scripts/v2/hf_checkpoint.py"
run test -x "$REPO/scripts/v2/box_vllm.sh"
run test -x "$REPO/scripts/v2/tunnel_box.sh"
run test -x "$REPO/scripts/vast/budget_guard.sh"
run test -x "$REPO/scripts/vast/idle_watchdog.sh"
run test -f "$REPO/runs/v2-smoke/hf/model.safetensors-00001-of-00001.safetensors"
run shasum -a 256 "$REPO/runs/v2-smoke/hf/model.safetensors-00001-of-00001.safetensors"
show "# expected sha256 = PILOT_MODEL_SHA256 ($PILOT_MODEL_SHA256)"
if [ "$PILOT_CHECKPOINT_TRANSFER" = hf ]; then
  run "$M5_PY" -c "import huggingface_hub" || die "install huggingface_hub in $M5_PY (runs/v2-smoke/venv)"
  show "# checkpoints: HF private repo $HF_REPO (branch step<N> per copy); rsync fallback on any HF failure"
  if [ "$DRY" = 0 ]; then
    case "$HF_REPO" in *'<'*|'') die "PILOT_HF_REPO is a placeholder ($HF_REPO): set it to a private repo name, or PILOT_CHECKPOINT_TRANSFER=rsync" ;; esac
    [ -n "${TINY_EYES_HF_WRITE_TOKEN:-}" ] || die "TINY_EYES_HF_WRITE_TOKEN is not set: a WRITE token is needed (the local HF token is read-only). Or PILOT_CHECKPOINT_TRANSFER=rsync"
  else
    show "# TINY_EYES_HF_WRITE_TOKEN: $([ -n "${TINY_EYES_HF_WRITE_TOKEN:-}" ] && echo set || echo 'NOT set (a real run refuses to start without it)') (presence only, value never read)"
  fi
fi
if want pilot && ! want screen; then
  show "# pilot needs the curriculum manifest: $CURRICULUM (real run refuses if missing; run screen first or pass --curriculum)"
fi
show "# real run also writes $LOCAL_RUN/manifest.json (git HEAD, uncommitted count, config sha256)"
show "# GRPO: enable_thinking=$PILOT_ENABLE_THINKING, thought_budget=$PILOT_MAX_NEW_TOKENS, action_tokens=$PILOT_ACTION_TOKENS, init=$PILOT_INIT_MODEL"
[[ "$PILOT_INIT_MODEL_SHA256" =~ ^[a-f0-9]{64}$ ]] || die "PILOT_INIT_MODEL_SHA256 must be a 64-character sha256"
[ "$DRY" = 1 ] || {
  got=$(shasum -a 256 "$REPO/runs/v2-smoke/hf/model.safetensors-00001-of-00001.safetensors" | cut -d' ' -f1)
  [ "$got" = "$PILOT_MODEL_SHA256" ] || die "local checkpoint hash mismatch"
  if want pilot && ! want screen && [ ! -f "$CURRICULUM" ]; then die "pilot stage needs $CURRICULUM (run the screen stage first, or pass --curriculum PATH)"; fi
  if [ -n "$ORDERED" ] && [ "$PILOT_ENV_HOST" = mac2019 ]; then
    [ -n "${TINY_EYES_V2_ENV_TOKEN:-}" ] || die "env-pool token missing (expected $SECRETS/env_pool_token)"
    TINY_EYES_V2_ENV_TOKEN="$TINY_EYES_V2_ENV_TOKEN" PYTHONPATH=src "$M5_PY" - "$ENV_BOX_URL" <<'PYLEASE' \
      || die "env-pool lease check failed through the M5 forward at $ENV_BOX_URL"
import asyncio
import os
import sys

from tiny_eyes.train.v2_env import RemoteEnv

async def check():
    env = RemoteEnv(sys.argv[1], token=os.environ["TINY_EYES_V2_ENV_TOKEN"], timeout=5)
    await env.open()
    await env._release()

try:
    asyncio.run(check())
except Exception as exc:
    sys.exit(f"env-pool lease round trip failed ({type(exc).__name__})")
PYLEASE
  fi
  if want screen && [ "$PILOT_ENV_HOST" = mac2019 ]; then
    curl -fsS --max-time 5 http://127.0.0.1:3311/ >/dev/null || die "WebShop screen forward on port 3311 failed"
  fi
  if { want baseline || want eval; } && [ "${PILOT_EVAL_M5_SUITES:-0}" != 0 ]; then
    curl -fsS --max-time 5 http://127.0.0.1:3310/ >/dev/null || die "WebShop held-out forward on port 3310 failed"
  fi
  mkdir -p "$LOCAL_RUN" "$RES"
  "$M5_PY" - "$REPO" "$LOCAL_RUN/manifest.json" "$RUN" "$VARIANT" "$INSTANCE" "$MAX_HOURS" "$MAX_USD" "$ORDERED" <<'PY'
import datetime as dt, hashlib, json, subprocess, sys
repo, out, run, variant, instance, hours, usd, stages = sys.argv[1:9]
def sha(rel):
    return hashlib.sha256(open(f"{repo}/{rel}", "rb").read()).hexdigest()
def git(*args):
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True).stdout.strip()
files = ["configs/v2/pilot.env", f"configs/agent_loop_v2_{variant}.yaml", "scripts/v2/run_grpo_pilot.sh",
         "scripts/v2/run_grpo_pilot_box.sh", "scripts/v2/gpu_stage_memory.py",
         "scripts/v2/make_dataset.py", "scripts/v2/hf_checkpoint.py", "scripts/v2/pull_pilot.sh",
         "scripts/v2/box_vllm.sh", "scripts/v2/tunnel_box.sh", "scripts/vast/budget_guard.sh",
         "scripts/v2/miniwob_screen.py", "manifests/v2_miniwob_tasks.json", "manifests/v2_miniwob_tasks.proposed.json"]
manifest = {"run": run, "variant": variant, "instance_id": instance,
            "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "git_head": git("rev-parse", "HEAD"), "git_uncommitted_paths": len(git("status", "--porcelain").splitlines()),
            "max_hours": float(hours), "max_usd": float(usd), "stages": stages.split(),
            "sha256": {rel: sha(rel) for rel in files}}
open(out, "w").write(json.dumps(manifest, indent=1) + "\n")
PY
  say "run=$RUN variant=$VARIANT instance=$INSTANCE stages=$ORDERED (manifest.json written)"
}

# ---------------------------------------------------------------------------------------------
step "instance $INSTANCE: read status and price (never rent or create)"
if [ "$DRY" = 1 ]; then
  api GET "$API_LIST"
  show "# if status != running: PUT $API_INST {\"state\":\"running\"}, then poll until running (max 20 min)"
  show "# price: dph_total from the same listing (dry run uses PILOT_REF_USD_PER_HOUR=$PILOT_REF_USD_PER_HOUR)"
else
  HDR=$(mktemp)
  chmod 600 "$HDR"
  printf 'header = "Authorization: Bearer %s"\n' "$(cat "$KEY_FILE")" > "$HDR"
  fields=$(instance_fields)
  read -r status ip port dph <<< "$fields"
  say "status=$status price=\$$dph/h"
fi
RATE=${dph:-$PILOT_REF_USD_PER_HOUR}
[ "$DRY" = 1 ] && RATE=$PILOT_REF_USD_PER_HOUR
EST_USD=$(awk -v h="$EST_HOURS" -v r="$RATE" 'BEGIN{printf "%.2f", h * r}')

# ---------------------------------------------------------------------------------------------
step "cost estimate against the caps: stages [$ORDERED] ~${EST_HOURS} h x \$$RATE/h = ~\$$EST_USD (cap \$$MAX_USD, ${MAX_HOURS} h)"
show "# the estimate uses PILOT_EST_HOURS_* from configs/v2/pilot.env"
if [ "$DRY" = 0 ]; then
  awk -v h="$EST_HOURS" -v r="$RATE" -v c="$MAX_USD" 'BEGIN{exit !(h * r > c)}' && die "estimate \$$EST_USD exceeds PILOT_MAX_USD=$MAX_USD: select fewer stages or raise the cap knowingly"
  awk -v h="$EST_HOURS" -v c="$MAX_HOURS" 'BEGIN{exit !(h > c)}' && die "estimate ${EST_HOURS} h exceeds ${MAX_HOURS} h"
else
  if awk -v h="$EST_HOURS" -v r="$RATE" -v c="$MAX_USD" 'BEGIN{exit !(h * r > c)}' || awk -v h="$EST_HOURS" -v c="$MAX_HOURS" 'BEGIN{exit !(h > c)}'; then
    show "# WOULD REFUSE a real run: the estimate is over the cap (\$$EST_USD vs \$$MAX_USD, ${EST_HOURS} h vs ${MAX_HOURS} h)."
    show "# Choose fewer stages (--stages), a shorter pilot (PILOT_UPDATES), or raise the cap knowingly (--max-usd)."
  else
    show "# estimate within the caps: a real run proceeds"
  fi
fi

if [ "$DRY" = 0 ]; then
  if [ "$status" != running ]; then
    reply=$(api PUT "$API_INST" '{"state":"running"}') || die "instance start request failed"
    result=$("$M5_PY" -c '
import json, sys
reply = json.load(sys.stdin)
print("ok" if reply.get("success") is True else reply.get("error", "failed"))
' <<< "$reply") || die "invalid instance start response"
    case "$result" in
      ok) ;;
      resources_unavailable)
        stop_instance || die "resources unavailable and Vast did not confirm canceling the queued start"
        die "resources unavailable; canceled the queued start"
        ;;
      *) die "Vast rejected the instance start request" ;;
    esac
    for _ in $(seq 40); do
      sleep 30
      fields=$(instance_fields) || continue
      read -r status ip port dph <<< "$fields"
      [ "$status" = running ] && break
    done
    if [ "$status" != running ]; then
      stop_instance || die "start timed out and Vast did not confirm stopping the instance"
      die "instance did not reach running (status=$status); stop requested"
    fi
  fi
  HOST=$ip; PORT=$port
  say "waiting for box ssh: root@$HOST port $PORT"
  deadline=$((SECONDS + 295))
  until rssh true </dev/null >/dev/null 2>&1; do
    if [ "$SECONDS" -ge "$deadline" ]; then
      stop_instance || die "box SSH unreachable and Vast did not confirm stopping the instance"
      die "box SSH unreachable after five minutes; stop requested"
    fi
    sleep 5
  done
  BOX_READY=1
  # The vast image drops a client after 2 missed 10 s keepalives (sshd ClientAliveCountMax 2): a 20 s
  # network stall killed the env tunnel and long waits (v2pilot4). Allow 10 min instead.
  rssh "sed -i 's/^ClientAliveCountMax .*/ClientAliveCountMax 60/' /etc/ssh/sshd_config && sshd -t && pkill -HUP -o sshd" \
    || say "warning: could not relax the box sshd keepalive"
fi

# ---------------------------------------------------------------------------------------------
step "watchdogs: idle pause (idle_watchdog.sh, hard stop after ${MAX_HOURS} h) and budget guard (\$$MAX_USD or ${MAX_HOURS} h)"
rssh "echo $(awk -v h="$MAX_HOURS" 'BEGIN{m = h * 60; printf "%d", (m > int(m)) ? int(m) + 1 : m}') > /workspace/KEEP_ALIVE && echo keep-alive set for ${MAX_HOURS} h"
[ "$DRY" = 1 ] || KEEP_SET=1
show "HARD_STOP_HOURS=$MAX_HOURS nohup $REPO/scripts/vast/idle_watchdog.sh $INSTANCE > $LOCAL_RUN/watchdog.log 2>&1 < /dev/null &"
show "PILOT_MAX_USD=$MAX_USD HARD_STOP_HOURS=$MAX_HOURS nohup $REPO/scripts/vast/budget_guard.sh $INSTANCE > $LOCAL_RUN/budget.log 2>&1 < /dev/null &"
show "caffeinate -dims -w \$\$   # this Mac must stay awake: the M5 tunnel and the watchdogs run here"
if [ "$DRY" = 0 ]; then
  # Match only watchdog invocations for this ID, including launchers from other worktrees.
  pkill -f "(^|[ /])(idle_watchdog|budget_guard)[.]sh $INSTANCE$" || true
  HARD_STOP_HOURS=$MAX_HOURS nohup "$REPO/scripts/vast/idle_watchdog.sh" "$INSTANCE" > "$LOCAL_RUN/watchdog.log" 2>&1 < /dev/null &
  PILOT_MAX_USD=$MAX_USD HARD_STOP_HOURS=$MAX_HOURS nohup "$REPO/scripts/vast/budget_guard.sh" "$INSTANCE" > "$LOCAL_RUN/budget.log" 2>&1 < /dev/null &
  command -v caffeinate >/dev/null && { caffeinate -dims -w $$ & CAFFEINATE_PID=$!; }
fi

# ---------------------------------------------------------------------------------------------
ensure_env_tunnel() {
  run env ENV_HOST="$PILOT_ENV_HOST" "$REPO/scripts/v2/tunnel_box.sh" up "$HOST" "$PORT" || die "could not establish the box tunnel"
  [ "$DRY" = 1 ] || TUNNEL_UP=1
  [ "$DRY" = 1 ] || rssh "set -e; . /workspace/pilot/$RUN.env
    printf 'header = \"Authorization: Bearer %s\"\\n' \"\$TINY_EYES_V2_ENV_TOKEN\" |
    curl -fsS --max-time 5 --config - \"\$TINY_EYES_V2_ENV_URL/health\" >/dev/null" \
    || die "box cannot reach the env pool through $ENV_URL"
}

# ---------------------------------------------------------------------------------------------
step "sync this repo to the box (code and configs only; no runs/, results/, venvs or weights)"
run rsync -a --exclude runs/ --exclude results/ --exclude .venv/ --exclude .git/ --exclude scratch_tmp/ \
    --exclude .ruff_cache/ --exclude .pytest_cache/ --exclude __pycache__/ --exclude '*.safetensors' \
    --exclude .DS_Store -e "ssh ${BOX_SSH[*]} -p $PORT" \
    "$REPO/" "root@$HOST:$BOX/"

# ---------------------------------------------------------------------------------------------
step "setup once (scripts/vast/setup.sh: veRL pin 453954b3, Playwright, env venv); vLLM must be the v1 template build (0.23.1rc)"
if [ "$SKIP_SETUP" = 1 ]; then
  show "# --skip-setup: setup not run"
else
  stage_begin setup
  rssh "test -f /workspace/.setup_ok || (REPO=$BOX bash $BOX/scripts/vast/setup.sh && touch /workspace/.setup_ok)"
  stage_end
fi
vllm_check='import vllm, verl, transformers, fla; from transformers.integrations.hub_kernels import resolve_internal_import as r; g = r(fla, "ops.gated_delta_rule.chunk_gated_delta_rule"); print("vllm", vllm.__version__, "transformers", transformers.__version__, "fla", fla.__version__, "gdn", g.__module__)'
if [ "$DRY" = 1 ]; then
  rssh "/venv/main/bin/python -c '$vllm_check'"
  show "# abort unless vllm is the v1 template build 0.23.1rc"
else
  versions=$(rssh "/venv/main/bin/python -c '$vllm_check'") || die "trainer env check failed"
  say "$versions"
  case "$versions" in "vllm 0.23.1rc"*) ;; *) die "expected the v1 template vLLM 0.23.1rc; got: $versions" ;; esac
  case "$versions" in *"gdn fla."*) ;; *) die "Qwen3.5 GatedDeltaNet is not on the fla kernels (slow torch path): $versions" ;; esac
fi
if [ "$PILOT_CHECKPOINT_TRANSFER" = hf ]; then
  rssh "/venv/main/bin/python -c 'import hf_transfer' 2>/dev/null || uv pip install --python /venv/main/bin/python -q hf_transfer || echo 'hf_transfer not installed: HF copies use the plain HTTP path'"
fi

# ---------------------------------------------------------------------------------------------
step "stage the original Qwen3.5-0.8B at the pinned revision; box sha256 must equal the local hash"
rssh "mkdir -p /workspace/models/qwen3.5-0.8b-original && /venv/main/bin/python -c 'from huggingface_hub import snapshot_download as s; s(\"$PILOT_MODEL_REPO\", revision=\"$PILOT_MODEL_REVISION\", local_dir=\"/workspace/models/qwen3.5-0.8b-original\")' && sha256sum /workspace/models/qwen3.5-0.8b-original/model.safetensors-00001-of-00001.safetensors | cut -c1-64 | grep -qx $PILOT_MODEL_SHA256 && echo model sha256 ok"

# ---------------------------------------------------------------------------------------------
step "remote environment client configuration (protected env file; values never printed)"
env_keys="TINY_EYES_V2_ENV_PYTHON TINY_EYES_V2_ENV_URL TINY_EYES_V2_ENV_SLOTS"
[ -n "$OVERRIDES" ] && env_keys+=" $(printf '%s\n' "$OVERRIDES" | cut -d= -f1 | tr '\n' ' ')"
[ -n "${TINY_EYES_V2_ENV_TOKEN:-}" ] && env_keys+=" TINY_EYES_V2_ENV_TOKEN"
show "env file /workspace/pilot/$RUN.env (mode 600, values never printed): $env_keys"
if [ "$PILOT_CHECKPOINT_TRANSFER" = hf ]; then
  show "HF write token -> $TOKEN_FILE on the box (mode 600, over ssh stdin; value never printed)"
fi
if [ "$DRY" = 0 ]; then
  ENV_FILE=$(mktemp)
  {
    printf 'TINY_EYES_V2_ENV_PYTHON=%q\n' /venv/env/bin/python
    printf 'TINY_EYES_V2_ENV_URL=%q\n' "$ENV_URL"
    printf 'TINY_EYES_V2_ENV_SLOTS=%q\n' "$PILOT_ENV_SLOTS"
    printf 'PILOT_OPTIMIZER_OFFLOAD=%q\nPILOT_USE_DYNAMIC_BSZ=%q\nPILOT_LOG_PROB_USE_DYNAMIC_BSZ=%q\n' \
      "${PILOT_OPTIMIZER_OFFLOAD:-True}" "${PILOT_USE_DYNAMIC_BSZ:-true}" "${PILOT_LOG_PROB_USE_DYNAMIC_BSZ:-true}"
    printf 'PILOT_PPO_MICRO_BATCH_PER_GPU=%q\nPILOT_PPO_MAX_TOKEN_LEN_PER_GPU=%q\nPILOT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU=%q\n' \
      "${PILOT_PPO_MICRO_BATCH_PER_GPU:-1}" "${PILOT_PPO_MAX_TOKEN_LEN_PER_GPU:-8192}" "${PILOT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-8192}"
    printf 'PILOT_MAX_PROMPT_LEN=%q\nPILOT_MAX_RESPONSE_LEN=%q\nPILOT_INIT_MODEL_DIR=%q\n' \
      "${PILOT_MAX_PROMPT_LEN:-4096}" "${PILOT_MAX_RESPONSE_LEN:-4096}" "$PILOT_INIT_MODEL_DIR"
    [ -n "${TINY_EYES_V2_ENV_TOKEN:-}" ] && printf 'TINY_EYES_V2_ENV_TOKEN=%q\n' "$TINY_EYES_V2_ENV_TOKEN"
    while IFS= read -r kv; do [ -n "$kv" ] && printf '%s=%q\n' "${kv%%=*}" "${kv#*=}"; done <<< "$OVERRIDES"
  } > "$ENV_FILE"
  ssh "${BOX_SSH[@]}" -p "$PORT" "root@$HOST" \
      "umask 077; mkdir -p /workspace/pilot /workspace/logs; cat > /workspace/pilot/$RUN.env" < "$ENV_FILE"
  rm -f "$ENV_FILE"
  # The vast vLLM template restarts its own vLLM on every boot (42 GB): stop it even with --skip-setup
  [ "$DRY" = 1 ] || rssh "supervisorctl stop vllm model-ui >/dev/null 2>&1; sed -i 's/^autostart=true/autostart=false/' /etc/supervisor/conf.d/vllm*.conf 2>/dev/null; pkill -9 -f 'VLLM::EngineCore' || true" || true
  # GPU/pool logs and checkpoint export: box_sidecars.sh, started by run_grpo_pilot_box.sh on the box
  if [ "$PILOT_CHECKPOINT_TRANSFER" = hf ]; then
    TOK_FILE=$(mktemp); chmod 600 "$TOK_FILE"; printf '%s' "$TINY_EYES_HF_WRITE_TOKEN" > "$TOK_FILE"
    if ! ssh "${BOX_SSH[@]}" -p "$PORT" "root@$HOST" \
        "umask 077; mkdir -p /workspace/secrets; cat > $TOKEN_FILE" < "$TOK_FILE"; then
      rm -f "$TOK_FILE"; die "could not copy the HF write token to the box"
    fi
    rm -f "$TOK_FILE"
  fi
fi
if [ "$PILOT_ENV_HOST" = box ]; then
  step "env pool on the box (PILOT_ENV_HOST=box): WebShop Small venv once, env server + WebShop replicas on loopback"
  # Token: generated on the box into the protected env file when none was given (never printed).
  rssh "set -e; f=/workspace/pilot/$RUN.env; grep -q '^TINY_EYES_V2_ENV_TOKEN=' \$f || (umask 077; printf 'TINY_EYES_V2_ENV_TOKEN=%s\\n' \$(/venv/main/bin/python -c 'import secrets; print(secrets.token_hex(16))') >> \$f)
    bash $BOX/scripts/v2/setup_box_webshop_venv.sh
    set -a; . \$f; set +a; REPO=$BOX bash $BOX/scripts/v2/box_env_services.sh stop; REPO=$BOX bash $BOX/scripts/v2/box_env_services.sh start" || [ "$DRY" = 1 ] || die "box env pool did not start"
fi

# The private step20 checkpoint is staged after the protected HF token is available on the box.
INIT_MODEL_REPO=${PILOT_INIT_MODEL%@*}
INIT_MODEL_REVISION=${PILOT_INIT_MODEL##*@}
[ "$INIT_MODEL_REPO" != "$INIT_MODEL_REVISION" ] && [ -n "$INIT_MODEL_REPO" ] || die "PILOT_INIT_MODEL must be repo@revision"
step "stage GRPO init checkpoint $PILOT_INIT_MODEL and verify model.safetensors sha256"
rssh "test -s $TOKEN_FILE && mkdir -p $PILOT_INIT_MODEL_DIR && HF_TOKEN=\$(cat $TOKEN_FILE) PILOT_INIT_REPO='$INIT_MODEL_REPO' PILOT_INIT_REVISION='$INIT_MODEL_REVISION' /venv/main/bin/python -c 'import os; from huggingface_hub import snapshot_download as s; s(repo_id=os.environ[\"PILOT_INIT_REPO\"], revision=os.environ[\"PILOT_INIT_REVISION\"], local_dir=\"$PILOT_INIT_MODEL_DIR\", token=os.environ[\"HF_TOKEN\"])' && sha256sum $PILOT_INIT_MODEL_DIR/model.safetensors | cut -d' ' -f1 | grep -qx $PILOT_INIT_MODEL_SHA256 && cp /workspace/models/qwen3.5-0.8b-original/*preprocessor_config.json $PILOT_INIT_MODEL_DIR/ && echo init model sha256 ok"

# ---------------------------------------------------------------------------------------------
# stage_eval <label> <model dir on the box> : vLLM on the model, remote MiniWoB/WebShop,
# optional Mac-side WebArena/day-to-day, then vLLM stopped. Results: results/v2/RUN/<label>/
stage_eval() {
  local label=$1 model=$2 seeds
  ensure_env_tunnel
  [ "$DRY" = 1 ] || rssh "python3 $BOX/scripts/v2/gpu_stage_memory.py begin eval-$label"
  seeds=$(seq -s ' ' "$PILOT_EVAL_SEED_BASE" $((PILOT_EVAL_SEED_BASE + PILOT_EVAL_MINIWOB_SEEDS - 1)))
  step "frozen eval [$label] on the box: vLLM ($model), MiniWoB test"
  rssh "MAX_LEN=$PILOT_VLLM_MAX_LEN $BOX/scripts/v2/box_vllm.sh start $model $label $PILOT_VLLM_GPU_UTIL && $BOX/scripts/v2/box_vllm.sh wait" \
    || [ "$DRY" = 1 ] || die "vLLM did not come up for $label"
  if [ "$DRY" = 0 ] && [ "${PILOT_EVAL_M5_SUITES:-0}" != 0 ]; then
    curl -sf -m 10 "$VLLM_M5/models" > /dev/null || die "M5 cannot reach box vLLM through $VLLM_M5 (tunnel down?)"
  fi
  local tasks; tasks=$("$M5_PY" "$REPO/scripts/v2/suite_args.py" miniwob-test)
  job_start "eval-$RUN-$label" "mkdir -p $BOXRES/$label && cd $BOX && PYTHONPATH=src /venv/env/bin/python scripts/v2/miniwob_screen.py --purpose eval --model-url $VLLM_BOX --model-name $label --env-url $ENV_BOX_URL --tasks ${tasks//,/ } --seeds $seeds --group-size 1 --concurrency ${PILOT_EVAL_CONCURRENCY:-${PILOT_ENV_SLOTS:-32}} --temperature 0 --max-steps $PILOT_MAX_TURNS --max-new-tokens $PILOT_MAX_NEW_TOKENS --thinking $PILOT_ENABLE_THINKING --screenshot-policy initial+on_demand --output $BOXRES/$label/miniwob_test.jsonl"
  local rc; rc=$(job_wait "eval-$RUN-$label") || die "eval $label: box lost"
  [ "$rc" = 0 ] || die "MiniWoB test eval [$label] exited $rc (see /workspace/logs/eval-$RUN-$label.nohup)"
  pull_dir "$BOXRES/$label" "$RES/$label"
  # Mac-side suites are optional during a paid run: PILOT_EVAL_M5_SUITES=1 WebShop + WebArena + day-to-day,
  # =webshop WebShop held-out only (the same 13 human goals as the Modal benchmark).
  if [ "${PILOT_EVAL_M5_SUITES:-0}" = 0 ]; then
    rssh "$BOX/scripts/v2/box_vllm.sh stop" || true
    [ "$DRY" = 1 ] || rssh "python3 $BOX/scripts/v2/gpu_stage_memory.py end eval-$label" || true
    return 0
  fi
  run mkdir -p "$RES/$label"
  local wshop_test; wshop_test=$("$M5_PY" "$REPO/scripts/v2/suite_args.py" webshop-test)
  run env PYTHONPATH=src HF_HUB_OFFLINE=1 "$M5_PY" scripts/v2/webshop_rollouts.py \
        --model-url "$VLLM_M5" --model-name "$label" --base http://127.0.0.1:3310 \
        --split test --indices "$wshop_test" --samples 1 --temperature 0 --max-decisions "$PILOT_EVAL_MAX_DECISIONS" \
        --max-new-tokens "$PILOT_MAX_NEW_TOKENS" --thinking "$PILOT_ENABLE_THINKING" \
        --out "results/v2/$RUN/$label/webshop_heldout.jsonl"
  if [ "$PILOT_EVAL_M5_SUITES" = 1 ]; then
    local wa_ids; wa_ids=$("$M5_PY" "$REPO/scripts/v2/suite_args.py" webarena-eval "$PILOT_EVAL_WEBARENA_N")
    run env PYTHONPATH=src HF_HUB_OFFLINE=1 TINY_EYES_WA_RUN_ROOT="$RES/$label/webarena_eval" \
        "$M5_PY" scripts/v2/webarena_rollouts.py \
        --model-url "$VLLM_M5" --model-name "$label" --tasks "$wa_ids" --samples 1 --temperature 0 \
        --max-decisions "$PILOT_EVAL_MAX_DECISIONS" --out "results/v2/$RUN/$label/webarena_heldout.jsonl"
    run env PYTHONPATH=src HF_HUB_OFFLINE=1 "$M5_PY" scripts/v2/daytoday_bench.py \
        --model-url "$VLLM_M5" --model-name "$label" --split test --run-name "$label" \
        --out-dir "results/v2/$RUN/$label" --max-decisions "$PILOT_EVAL_MAX_DECISIONS" \
        --max-new-tokens "$PILOT_MAX_NEW_TOKENS" --thinking "$PILOT_ENABLE_THINKING" \
        --screenshot-policy initial+on_demand
  fi
  rssh "$BOX/scripts/v2/box_vllm.sh stop" || true
  [ "$DRY" = 1 ] || rssh "python3 $BOX/scripts/v2/gpu_stage_memory.py end eval-$label" || true
}

# pull_dir <box dir> <local dir>: rsync from the box, the same path as the HF/rsync checkpoint copies
pull_dir() {
  if [ "$DRY" = 1 ]; then show "rsync -a -e ssh root@$HOST:$1/ $2/"; return 0; fi
  mkdir -p "$2"
  rsync -a -e "ssh ${BOX_SSH[*]} -p $PORT" "root@$HOST:$1/" "$2/"
}

# ---------------------------------------------------------------------------------------------
if want smoke; then
  stage_begin smoke
  ensure_env_tunnel
  step "stage smoke: 1 GRPO update on CUDA (MiniWoB train list from manifests/v2_miniwob_tasks.json; nothing published)"
  [ "$DRY" = 1 ] || rssh "python3 $BOX/scripts/v2/gpu_stage_memory.py begin smoke-$RUN"
  rssh "/venv/main/bin/python $BOX/scripts/v2/make_dataset.py /workspace/data/v2"
  # PILOT_SMOKE_AB_OFFLOAD=1: a second smoke with optimizer_offload=False for the offload A/B
  smokes="smoke-$RUN"; [ "${PILOT_SMOKE_AB_OFFLOAD:-0}" = 1 ] && smokes+=" smoke-nooffload-$RUN"
  for s in $smokes; do
    flags=$OFFLOAD_FLAGS; [ "$s" = "smoke-$RUN" ] || flags="--disable-optimizer-offload --token-budget-validated"
    # the A/B smoke must not share the GPU with leftovers of the first one (Ray/vLLM): wait until it is free
    [ "$DRY" = 1 ] || [ "$s" = "smoke-$RUN" ] || rssh 'for i in $(seq 60); do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$m" -lt 2000 ] && exit 0; sleep 5; done; exit 1' \
      || die "GPU still busy before $s"
    [ "$DRY" = 1 ] || [ "$s" = "smoke-$RUN" ] || rssh "python3 $BOX/scripts/v2/gpu_stage_memory.py begin $s"
    job_start "$s" "PILOT_UPDATES=1 PILOT_SAVE_EVERY=1 PILOT_EVAL_EVERY=1 REPO=$BOX scripts/v2/run_grpo_pilot_box.sh $VARIANT $s $flags" \
      || true
    rc=$(job_wait "$s") || die "smoke: box lost"
    [ "$DRY" = 1 ] || rssh "python3 $BOX/scripts/v2/gpu_stage_memory.py end $s" || true
    if [ "$DRY" = 0 ]; then
      [ "$rc" = 0 ] || die "$s failed (exit $rc)"
      rssh "test -d /workspace/ckpt/$s/global_step_1" || die "$s step 1 checkpoint missing"
      say "$s PASSED: 1 update, checkpoint written"
      # veRL console metrics of step 1: per-phase timings and actor peak memory
      say "$s step 1: $(rssh "grep -a -oE 'step:1 .*' /workspace/logs/$s.nohup | tr ' ' '\\n' | grep -E '^(timing_s/(gen|old_log_prob|update_actor|step)|actor/perf/max_memory_allocated_gb):' | tr '\\n' ' '" || true)"
    fi
  done
  stage_end
fi

if want baseline; then
  stage_begin baseline
  stage_eval base /workspace/models/qwen3.5-0.8b-original
  stage_end
fi

if want screen; then
  stage_begin screen
  ensure_env_tunnel
  step "stage screen: vLLM on the GRPO init model; MiniWoB (box) and WebShop (M5) train goals in parallel via the 2019 Mac, then the curriculum manifest"
  [ "$DRY" = 1 ] || rssh "python3 $BOX/scripts/v2/gpu_stage_memory.py begin screen-$RUN"
  rssh "MAX_LEN=$PILOT_VLLM_MAX_LEN $BOX/scripts/v2/box_vllm.sh start $PILOT_INIT_MODEL_DIR init $PILOT_VLLM_GPU_UTIL && $BOX/scripts/v2/box_vllm.sh wait" || [ "$DRY" = 1 ] || die "vLLM did not come up for screen"
  scr_tasks=$("$M5_PY" "$REPO/scripts/v2/suite_args.py" miniwob-screen)
  job_start "screen-$RUN" "mkdir -p $BOXRES/screen && cd $BOX && PYTHONPATH=src /venv/env/bin/python scripts/v2/miniwob_screen.py --purpose screen --model-url $VLLM_BOX --model-name init --env-url $ENV_BOX_URL --tasks ${scr_tasks//,/ } --seeds ${PILOT_SCREEN_SEEDS//,/ } --group-size $PILOT_SCREEN_GROUP --concurrency ${PILOT_EVAL_CONCURRENCY:-${PILOT_ENV_SLOTS:-32}} --max-steps $PILOT_MAX_TURNS --max-new-tokens $PILOT_MAX_NEW_TOKENS --thinking $PILOT_ENABLE_THINKING --screenshot-policy initial+on_demand --temperature 0.8 --output $BOXRES/screen/miniwob.jsonl"
  ws_train=$("$M5_PY" "$REPO/scripts/v2/suite_args.py" webshop-train "$PILOT_SCREEN_WEBSHOP_GOALS")
  run mkdir -p "$RES/screen"
  run env PYTHONPATH=src HF_HUB_OFFLINE=1 "$M5_PY" scripts/v2/webshop_rollouts.py \
        --model-url "$VLLM_M5" --model-name init --base http://127.0.0.1:3311 \
        --split train --indices "$ws_train" --samples "$PILOT_SCREEN_WEBSHOP_SAMPLES" --temperature 0.8 \
        --concurrency "$PILOT_SCREEN_WEBSHOP_CONCURRENCY" \
        --max-new-tokens "$PILOT_MAX_NEW_TOKENS" --thinking "$PILOT_ENABLE_THINKING" \
        --max-decisions "$PILOT_EVAL_MAX_DECISIONS" --out "results/v2/$RUN/screen/webshop.jsonl"
  rc=$(job_wait "screen-$RUN") || die "screen: box lost"
  [ "$rc" = 0 ] || die "MiniWoB screen exited $rc (see /workspace/logs/screen-$RUN.nohup)"
  pull_dir "$BOXRES/screen" "$RES/screen"
  rssh "$BOX/scripts/v2/box_vllm.sh stop" || true
  [ "$DRY" = 1 ] || rssh "python3 $BOX/scripts/v2/gpu_stage_memory.py end screen-$RUN" || true
  run "$M5_PY" scripts/v2/curriculum_manifest.py --run "$RUN" \
      --miniwob "results/v2/$RUN/screen/miniwob.jsonl" --webshop "results/v2/$RUN/screen/webshop.jsonl" \
      --candidates manifests/v2_miniwob_tasks.proposed.json --max-success "$PILOT_SCREEN_MAX_SUCCESS" \
      --mix "miniwob=$PILOT_MIX_MINIWOB,webshop=$PILOT_MIX_WEBSHOP,webarena=$PILOT_MIX_WEBARENA" \
      --out "manifests/v2_curriculum_$RUN.json" --report "results/v2/$RUN/screen/curriculum.md" \
      --created "$(date -u +%Y-%m-%d)"
  show "# WebArena: no screening (eval-only by policy; 0 mixed groups in the 2026-11-24 rollouts)"
  stage_end
fi

mini_eval_running() { [ -f "$RES/mini_eval/.pid" ] && kill -0 "$(cut -d' ' -f1 "$RES/mini_eval/.pid")" 2>/dev/null; }

if want pilot; then
  stage_begin pilot
  ensure_env_tunnel
  step "stage pilot: GRPO on MiniWoB + WebShop (targets 50%/35%; WebArena 15% remains eval-only), $PILOT_UPDATES updates"
  [ "$DRY" = 1 ] || rssh "python3 $BOX/scripts/v2/gpu_stage_memory.py begin pilot-$RUN"
  if [ -f "$CURRICULUM" ]; then
    "$M5_PY" - "$CURRICULUM" <<'PY'
import json, sys
manifest = json.load(open(sys.argv[1]))
tasks = [t for t in manifest.get("tasks", []) if t.get("status") == "train"]
counts, weights = {}, {}
for task in tasks:
    env = task.get("env") or task.get("task", "").split("/", 1)[0]
    counts[env] = counts.get(env, 0) + 1
    weights[env] = weights.get(env, 0.0) + float(task.get("weight", 0.0))
shares = ", ".join(f"{env} {100 * weights[env]:.1f}% ({counts[env]} tasks)" for env in sorted(counts))
print(f"   curriculum: {shares}; eval-only: WebArena")
PY
  else
    show "# curriculum: $CURRICULUM (not found locally; real run refuses until it exists)"
  fi
  if [ "$DRY" = 0 ]; then
    [ -f "$CURRICULUM" ] || die "curriculum $CURRICULUM not found"
    rsync -a -e "ssh ${BOX_SSH[*]} -p $PORT" "$CURRICULUM" "root@$HOST:$BOX/manifests/"
  else
    show "rsync $CURRICULUM root@$HOST:$BOX/manifests/"
  fi
  rssh "/venv/main/bin/python $BOX/scripts/v2/make_dataset.py /workspace/data/v2 --curriculum $BOX/manifests/$(basename "$CURRICULUM")"
  job_start "$RUN" "REPO=$BOX scripts/v2/run_grpo_pilot_box.sh $VARIANT $RUN $OFFLOAD_FLAGS" || true
  show "# monitor every 2 min; each round pulls the finished checkpoints (HF private repo, rsync fallback) and verifies them here"
  if [ "$DRY" = 1 ]; then
    show "each round: $REPO/scripts/v2/pull_pilot.sh $HOST $PORT $RUN $REPO/runs/weights"
    TRAIN_RC=0
  else
    pull_round() {
      local verdict
      verdict=$(rssh "grep -a -oE 'step:[0-9]+ .*' /workspace/logs/train_$RUN.log 2>/dev/null" \
        | PILOT_GUARD_MIN_ENTROPY=$PILOT_GUARD_MIN_ENTROPY PILOT_GUARD_MAX_GRAD=$PILOT_GUARD_MAX_GRAD python3 "$REPO/scripts/v2/train_guard.py") || true
      if [ -n "$verdict" ]; then  # divergence guard: kill the job's session; saved checkpoints stay
        say "!!!!!! DIVERGENCE GUARD: $verdict -> stopping training (exit 98) !!!!!!"
        GUARD_FIRED=1  # no more mini-evals for this run
        # .exit first (job_wait then returns 98 -> final pull + report), again after the kill in case the
        # dying job wrapper wrote its own code; then free the GPU (Ray actors, vLLM engine) for the final pull
        rssh "echo 98 > /workspace/logs/$RUN.exit; kill -TERM -- -\$(cat /workspace/logs/$RUN.pid) 2>/dev/null; sleep 20; \
          echo 98 > /workspace/logs/$RUN.exit; ray stop --force >/dev/null 2>&1; pkill -9 -f 'VLLM::EngineCore' || true" || true
      fi
      "$REPO/scripts/v2/pull_pilot.sh" "$HOST" "$PORT" "$RUN" "$REPO/runs/weights" >> "$LOCAL_RUN/pull.log" 2>&1
      [ "${PILOT_CKPT_MINI_EVAL:-0}" = 1 ] && [ "${GUARD_FIRED:-0}" = 0 ] && mini_eval_round
      return 0
    }
    # Opt-in (PILOT_CKPT_MINI_EVAL=1, HF transfer): the oldest verified step without a summary gets
    # scripts/v2/ckpt_mini_eval.sh in the background, one at a time; later steps wait for the next round.
    # A step that ended without a complete summary.json is retried once (.tries), then reported as failed.
    mini_eval_round() {
      [ "$PILOT_CHECKPOINT_TRANSFER" = hf ] || return 0
      mini_eval_running && return 0
      local ok n d
      for ok in $(ls -d "$REPO"/runs/weights/hf_"${RUN}"_step*/.ok 2>/dev/null | sort -V); do
        n=${ok%/.ok}; n=${n##*_step}; d=$RES/mini_eval/step$n
        grep -qs '"complete": true' "$d/summary.json" && continue
        [ "$(cat "$d/.tries" 2>/dev/null || echo 0)" -ge 2 ] && continue
        mkdir -p "$d"; echo $(( $(cat "$d/.tries" 2>/dev/null || echo 0) + 1 )) > "$d/.tries"
        nohup "$REPO/scripts/v2/ckpt_mini_eval.sh" "${PILOT_HF_REPO//\{run\}/$RUN}@step$n" "$d" \
          >> "$d/run.log" 2>&1 < /dev/null &
        echo "$! $n" > "$RES/mini_eval/.pid"; say "mini-eval step$n started (try $(cat "$d/.tries"); log: $d/run.log)"
        return 0
      done
    }
    TRAIN_RC=$(job_wait "$RUN" pull_round) || die "pilot: box lost"
  fi
  show "# final pull, then the reload check of the last export (real vision tensors, finite logits)"
  run "$REPO/scripts/v2/pull_pilot.sh" "$HOST" "$PORT" "$RUN" "$REPO/runs/weights"
  if [ "$PILOT_CHECKPOINT_TRANSFER" = hf ]; then rssh "rm -f $TOKEN_FILE"; fi
  [ "$DRY" = 1 ] || rssh "python3 $BOX/scripts/v2/gpu_stage_memory.py end pilot-$RUN" || true
  check_ok=0
  if [ "$DRY" = 1 ]; then
    rssh "cd $BOX && /venv/main/bin/python scripts/v2/check_hf_export.py /workspace/hf_${RUN}_step$PILOT_UPDATES"
  else
    check=$(rssh "cd $BOX && /venv/main/bin/python scripts/v2/check_hf_export.py /workspace/hf_${RUN}_step$PILOT_UPDATES" 2>&1) || true
    printf '%s\n' "$check" > "$LOCAL_RUN/export_check.txt"
    case "$check" in *'"ok": true'*) check_ok=1 ;; esac
    say "export check ok=$check_ok (details: $LOCAL_RUN/export_check.txt); training exit code: ${TRAIN_RC:-?}"
    if [ "${TRAIN_RC:-1}" != 0 ] || [ "$check_ok" != 1 ]; then STAGE_FAILS=$((STAGE_FAILS + 1)); fi
  fi
  if [ "${PILOT_CKPT_MINI_EVAL:-0}" = 1 ] && [ -d "$RES/mini_eval" ]; then
    for _ in $(seq 40); do mini_eval_running || break; sleep 30; done  # bounded wait: <= 20 min
    say "mini-eval per pulled step (a running one keeps running in the background):"
    for ok in $(ls -d "$REPO"/runs/weights/hf_"${RUN}"_step*/.ok 2>/dev/null | sort -V); do
      n=${ok%/.ok}; n=${n##*_step}; d=$RES/mini_eval/step$n
      if grep -qs '"complete": true' "$d/summary.json"; then st=done; elif mini_eval_running && [ "$(cut -d' ' -f2 "$RES/mini_eval/.pid")" = "$n" ]; then st=running
      elif [ -f "$d/.tries" ]; then st=failed; else st=not-run; fi
      printf 'step%s %s %s\n' "$n" "$st" "$(cat "$d/summary.json" 2>/dev/null)"
    done | "$M5_PY" -c '
import json, sys
k = ["miniwob_successes", "miniwob_episodes", "webshop_purchases", "webshop_full", "webshop_episodes",
     "webshop_mean_reward", "share_click", "share_fill", "share_unparseable", "share_rejected",
     "mean_thinking_tokens"]
print(" | ".join(["step", "status", *k]))
for line in sys.stdin:
    step, status, rest = (line.rstrip("\n").split(" ", 2) + [""])[:3]
    d = json.loads(rest) if rest.strip() else {}
    print(" | ".join([step, status, *(str(d.get(x, "")) for x in k)]))' || true
  fi
  stage_end
fi

if want eval; then
  for n in $(printf '%s\n' 10 "$PILOT_UPDATES" | sort -un); do  # a 10-update run evaluates step10 once
    if [ "$DRY" = 0 ]; then
      rssh "test -f /workspace/hf_${RUN}_step$n/SHA256SUMS" > /dev/null 2>&1 \
        || { say "eval step$n: /workspace/hf_${RUN}_step$n is missing (run the pilot stage first)"; STAGE_FAILS=$((STAGE_FAILS + 1)); continue; }
    else
      show "# check: /workspace/hf_${RUN}_step$n/SHA256SUMS exists on the box"
    fi
    stage_begin "eval-step$n"
    stage_eval "step$n" "/workspace/hf_${RUN}_step$n"
    stage_end
  done
fi

# ---------------------------------------------------------------------------------------------
step "result table: base / step10 / step20 over MiniWoB test, WebShop held-out, WebArena held-out, day-to-day test"
if [ "$DRY" = 1 ]; then
  show "$M5_PY scripts/v2/eval_table.py --run $RUN   # -> results/v2/<date>_${RUN}_eval.md (+ .json)"
else
  run "$M5_PY" scripts/v2/eval_table.py --run "$RUN" || STAGE_FAILS=$((STAGE_FAILS + 1))
fi

# ---------------------------------------------------------------------------------------------
step "pause (stop, never destroy): only when every selected stage passed and --keep-up is not set"
if [ "$DRY" = 1 ]; then
  rssh "rm -f /workspace/KEEP_ALIVE"
  show "# on success: close the M5 tunnel, stop the box vLLM (if any), api PUT state=stopped"
  api PUT "$API_INST" '{"state":"stopped"}'
  show "# the disk is kept while stopped; destroy only with a separate, explicit approval"
elif [ "$STAGE_FAILS" = 0 ] && [ "$KEEP_UP" = 0 ]; then
  rssh "rm -f /workspace/KEEP_ALIVE"
  KEEP_SET=0
  stop_instance || die "Vast did not confirm stopping the instance"
  PAUSED=1
  say "instance $INSTANCE paused (stopped, disk kept). Checkpoints: $REPO/runs/weights/*${RUN}*; results: $RES"
else
  say "NOT paused: $STAGE_FAILS stage failure(s) or --keep-up. The watchdogs (idle, budget \$$MAX_USD, ${MAX_HOURS} h) guard the box;"
  say "to pause after inspection: stop instance $INSTANCE in the console or with the vast API (state=stopped)."
  exit 1
fi

if [ "$DRY" = 1 ]; then
  echo; echo "dry-run complete: nothing was rented, started, paused, copied, uploaded or written to the box. Run without --dry-run to execute."
else
  say "done: $RUN (stages: $ORDERED)"
fi
