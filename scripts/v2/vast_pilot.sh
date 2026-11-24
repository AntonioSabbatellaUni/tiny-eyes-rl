#!/usr/bin/env bash
# One command for the v2 GRPO pilot on a vast.ai GPU that the owner has already approved and rented.
#
#   scripts/v2/vast_pilot.sh --instance <ID> --variant axtree|mm [--run NAME] [--env-url URL]
#                            [--max-hours H] [--skip-setup] [--dry-run]
#
# Steps (every one is printed by --dry-run, which touches nothing and calls no API):
#   1 preflight (local)           2 instance status; start ONLY if stopped
#   3 KEEP_ALIVE + idle watchdog  4 sync repo        5 setup once (veRL pin, vLLM 0.32, hf_transfer)
#   6 stage Qwen3.5-0.8B original, sha256 checked    7 dataset
#   8 run the pilot on the box    9 monitor + pull checkpoints (HF Hub private repo by default,
#                                   rsync fallback; sha256 checked on this Mac)
#   10 reload check of the final export                11 pause (stop, never destroy), only if all verified
#
# This script never rents or creates an instance. It never prints the API key: it reads
# ~/.config/vastai/vast_api_key into a 0600 curl header file that is removed on exit.
# HF write token: TINY_EYES_HF_WRITE_TOKEN (a WRITE token; the local HF token is read-only). It is
# copied to /workspace/secrets/hf_write_token on the box (0600, over ssh stdin), never printed,
# never on a command line, and removed from the box after the final pull and on exit.
set -euo pipefail

usage() { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; }

INSTANCE=""; VARIANT=""; RUN=""; ENV_URL=""; MAX_HOURS=""; SKIP_SETUP=0; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --instance) INSTANCE=$2; shift 2 ;;
    --variant) VARIANT=$2; shift 2 ;;
    --run) RUN=$2; shift 2 ;;
    --env-url) ENV_URL=$2; shift 2 ;;
    --max-hours) MAX_HOURS=$2; shift 2 ;;
    --skip-setup) SKIP_SETUP=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

REPO=$(cd "$(dirname "$0")/../.." && pwd)
OVERRIDES=$(env | grep '^PILOT_' || true)
set -a; . "$REPO/configs/v2/pilot.env"; set +a   # exported: pull_pilot.sh reads the PILOT_HF_* values
while IFS= read -r kv; do [ -n "$kv" ] && export "$kv"; done <<< "$OVERRIDES"
[ "$DRY" = 1 ] && INSTANCE=${INSTANCE:-"<instance-id>"}
[ -n "$INSTANCE" ] || { echo "--instance is required (the approved, already-rented vast instance id)" >&2; exit 2; }
case "$VARIANT" in axtree|mm) ;; *) echo "--variant must be axtree or mm" >&2; exit 2 ;; esac
RUN=${RUN:-v2pilot-$VARIANT-$(date -u +%Y%m%d%H%M)}
MAX_HOURS=${MAX_HOURS:-$PILOT_MAX_HOURS}
KEY_FILE=$HOME/.config/vastai/vast_api_key
SSH_KEY=$HOME/.ssh/vast_ai_ed25519
API_LIST=https://console.vast.ai/api/v1/instances/
API_INST=https://console.vast.ai/api/v0/instances/$INSTANCE/
BOX=/workspace/tiny-eyes-rl
LOCAL_RUN=$REPO/runs/$RUN
HOST="<box-ip>"; PORT="<ssh-port>"; HDR=""; KEEP_SET=0; WATCH_PID=""; PAUSED=0
state=""; check_ok=0; TRAIN_RC=""; BOX_READY=0
TOKEN_FILE=/workspace/secrets/hf_write_token
HF_REPO=${PILOT_HF_REPO//\{run\}/$RUN}
STEP=0

say() { printf '%s %s\n' "$(date -u +%H:%M:%S)" "$*"; }
step() { STEP=$((STEP + 1)); printf '\n== [%d] %s\n' "$STEP" "$*"; }
show() { printf '   $ %s\n' "$*"; }

# run <cmd...>: print the command; execute unless --dry-run
run() { show "$(printf '%q ' "$@")"; [ "$DRY" = 1 ] || "$@"; }

# rssh '<remote shell>': run on the box over the direct ssh port
rssh() {
  if [ "$DRY" = 1 ]; then printf '   $ ssh root@%s:%s <<remote>>\n' "$HOST" "$PORT"; printf '%s\n' "$1" | sed 's/^/       | /'; return 0; fi
  ssh -i "$SSH_KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=20 \
      -o StrictHostKeyChecking=no -p "$PORT" "root@$HOST" "$1"
}

# api <METHOD> <url> [json]: vast REST call with the key in a 0600 header file (never printed)
api() {
  local method=$1 url=$2 body=${3:-}
  if [ "$DRY" = 1 ]; then show "curl -s -K <header: Authorization from $KEY_FILE> -X $method $url${body:+ -d '$body'}"; return 0; fi
  [ -n "$HDR" ] || { HDR=$(mktemp); chmod 600 "$HDR"; printf 'header = "Authorization: Bearer %s"\n' "$(cat "$KEY_FILE")" > "$HDR"; }
  if [ -n "$body" ]; then curl -s -m 30 -K "$HDR" -X "$method" -H 'Content-Type: application/json' -d "$body" "$url"
  else curl -s -m 30 -K "$HDR" -X "$method" "$url"; fi
}

# instance_fields -> "<status> <ip> <ssh port>" for INSTANCE
instance_fields() {
  api GET "$API_LIST" | python3 -c '
import json, sys
found = [i for i in json.load(sys.stdin).get("instances", []) if str(i["id"]) == sys.argv[1]]
if not found:
    sys.exit("instance " + sys.argv[1] + " is not in this account")
i = found[0]
port = ((i.get("ports") or {}).get("22/tcp") or [{}])[0].get("HostPort")
print(i.get("actual_status"), i.get("public_ipaddr"), port)' "$INSTANCE"
}

cleanup() {
  local rc=$?
  if [ "$DRY" = 0 ]; then
    [ -n "$HDR" ] && rm -f "$HDR"
    if [ "$BOX_READY" = 1 ] && [ "${PILOT_CHECKPOINT_TRANSFER:-}" = hf ]; then
      ssh -i "$SSH_KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 -p "$PORT" \
          "root@$HOST" "rm -f $TOKEN_FILE" < /dev/null 2>/dev/null || true
    fi
    # The watchdog is left running on purpose: it is the cost guard after this launcher exits.
    if [ "$KEEP_SET" = 1 ] && [ "$PAUSED" = 0 ]; then
      # Release the keep-alive so the watchdog can stop an idle box after a failure or interrupt.
      ssh -i "$SSH_KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10 -p "$PORT" \
          "root@$HOST" "rm -f /workspace/KEEP_ALIVE" < /dev/null 2>/dev/null || true
      say "keep-alive released (the watchdog may stop the box once idle). Instance NOT paused: rc=$rc"
    fi
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

# ---------------------------------------------------------------------------------------------
step "preflight (local, read-only): tools, pilot files, key present (contents not read)"
run bash -c "for t in curl ssh rsync shasum python3; do command -v \$t >/dev/null || { echo missing \$t; exit 1; }; done"
run test -f "$KEY_FILE"
run test -f "$SSH_KEY"
run test -f "$REPO/configs/agent_loop_v2_$VARIANT.yaml"
run test -f "$REPO/configs/v2/pilot.env"
run test -f "$REPO/scripts/v2/hf_checkpoint.py"
if [ "$PILOT_CHECKPOINT_TRANSFER" = hf ]; then
  run python3 -c "import huggingface_hub"   # this Mac downloads and verifies the HF copies
  show "# checkpoints: HF private repo $HF_REPO (branch step<N> per copy); rsync fallback on any HF failure"
  if [ "$DRY" = 0 ]; then
    case "$HF_REPO" in *'<'*|'') say "PILOT_HF_REPO is a placeholder ($HF_REPO): set it to a private repo name, or PILOT_CHECKPOINT_TRANSFER=rsync"; exit 1 ;; esac
    [ -n "${TINY_EYES_HF_WRITE_TOKEN:-}" ] || { say "TINY_EYES_HF_WRITE_TOKEN is not set: a WRITE token is needed (the local HF token is read-only). Or PILOT_CHECKPOINT_TRANSFER=rsync"; exit 1; }
  else
    show "# TINY_EYES_HF_WRITE_TOKEN: $([ -n "${TINY_EYES_HF_WRITE_TOKEN:-}" ] && echo set || echo 'NOT set (a real run refuses to start without it)') (presence only, value never read)"
  fi
fi
run test -f "$REPO/runs/v2-smoke/hf/model.safetensors-00001-of-00001.safetensors"
run shasum -a 256 "$REPO/runs/v2-smoke/hf/model.safetensors-00001-of-00001.safetensors"
show "# expected sha256 = PILOT_MODEL_SHA256 ($PILOT_MODEL_SHA256)"
show "# real run also writes $LOCAL_RUN/manifest.json (git HEAD, uncommitted paths, config sha256)"
[ "$DRY" = 1 ] || {
  got=$(shasum -a 256 "$REPO/runs/v2-smoke/hf/model.safetensors-00001-of-00001.safetensors" | cut -d' ' -f1)
  [ "$got" = "$PILOT_MODEL_SHA256" ] || { say "local checkpoint hash mismatch"; exit 1; }
  mkdir -p "$LOCAL_RUN"
  python3 - "$REPO" "$LOCAL_RUN/manifest.json" "$RUN" "$VARIANT" "$INSTANCE" "$MAX_HOURS" "${ENV_URL:-}" "$PILOT_CHECKPOINT_TRANSFER" "$HF_REPO" <<'PY'
import datetime as dt, hashlib, json, subprocess, sys
repo, out, run, variant, instance, hours, env_url, transfer, hf_repo = sys.argv[1:10]
def sha(rel):
    return hashlib.sha256(open(f"{repo}/{rel}", "rb").read()).hexdigest()
def git(*args):
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True).stdout.strip()
files = ["configs/v2/pilot.env", f"configs/agent_loop_v2_{variant}.yaml", "scripts/v2/run_grpo_pilot.sh",
         "scripts/v2/make_dataset.py", "scripts/v2/hf_checkpoint.py", "scripts/v2/pull_pilot.sh",
         "manifests/v2_miniwob_tasks.json"]
manifest = {"run": run, "variant": variant, "instance_id": instance,
            "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "git_head": git("rev-parse", "HEAD"), "git_uncommitted_paths": len(git("status", "--porcelain").splitlines()),
            "max_hours": float(hours), "env_url": env_url or None,
            "checkpoint_transfer": transfer, "hf_repo": hf_repo or None,
            "sha256": {rel: sha(rel) for rel in files}}
open(out, "w").write(json.dumps(manifest, indent=1) + "\n")
PY
  say "run=$RUN variant=$VARIANT instance=$INSTANCE max_hours=$MAX_HOURS logs=$LOCAL_RUN (manifest.json written)"
}

# ---------------------------------------------------------------------------------------------
step "instance $INSTANCE: read status; start it only if it is stopped (never rent or create)"
if [ "$DRY" = 1 ]; then
  api GET "$API_LIST"
  show "# if status != running: PUT $API_INST {\"state\":\"running\"}, then poll until running (max 20 min)"
else
  fields=$(instance_fields)
  read -r status ip port <<< "$fields"
  say "status=$status"
  if [ "$status" != running ]; then
    api PUT "$API_INST" '{"state":"running"}' > /dev/null
    for _ in $(seq 40); do
      sleep 30
      read -r status ip port <<< "$(instance_fields)"
      [ "$status" = running ] && break
    done
    [ "$status" = running ] || { say "instance did not reach running (status=$status)"; exit 1; }
  fi
  HOST=$ip; PORT=$port; BOX_READY=1
  say "box ssh: root@$HOST port $PORT"
fi

# ---------------------------------------------------------------------------------------------
step "keep-alive for the whole run, and arm the idle watchdog with the budget hard stop"
rssh "touch /workspace/KEEP_ALIVE && echo keep-alive set"
[ "$DRY" = 1 ] || KEEP_SET=1
show "HARD_STOP_HOURS=$MAX_HOURS nohup $REPO/scripts/vast/idle_watchdog.sh $INSTANCE > $LOCAL_RUN/watchdog.log 2>&1 < /dev/null &"
if [ "$DRY" = 0 ]; then
  HARD_STOP_HOURS=$MAX_HOURS nohup "$REPO/scripts/vast/idle_watchdog.sh" "$INSTANCE" \
    > "$LOCAL_RUN/watchdog.log" 2>&1 < /dev/null &
  WATCH_PID=$!
fi

# ---------------------------------------------------------------------------------------------
step "sync this repo to the box (code and configs only; no runs/, results/, venvs or weights)"
run rsync -a --exclude runs/ --exclude results/ --exclude .venv/ --exclude .git/ --exclude scratch_tmp/ \
    --exclude .ruff_cache/ --exclude .pytest_cache/ --exclude __pycache__/ --exclude '*.safetensors' \
    --exclude .DS_Store -e "ssh -i $SSH_KEY -o IdentitiesOnly=yes -p $PORT" \
    "$REPO/" "root@$HOST:$BOX/"

# ---------------------------------------------------------------------------------------------
step "setup once (scripts/vast/setup.sh: veRL pin 453954b3, Playwright, env venv); vLLM must be 0.32.x as in v1"
if [ "$SKIP_SETUP" = 1 ]; then
  show "# --skip-setup: setup not run"
else
  rssh "test -f /workspace/.setup_ok || (REPO=$BOX bash $BOX/scripts/vast/setup.sh && touch /workspace/.setup_ok)"
fi
vllm_check='import vllm, verl, transformers; print("vllm", vllm.__version__, "transformers", transformers.__version__)'
if [ "$DRY" = 1 ]; then
  rssh "/venv/main/bin/python -c '$vllm_check'"
  show "# abort unless vllm starts with 0.32 (v1 template version)"
else
  versions=$(rssh "/venv/main/bin/python -c '$vllm_check'") || { say "trainer env check failed"; exit 1; }
  say "$versions"
  case "$versions" in "vllm 0.32."*) ;; *) say "expected vLLM 0.32.x as in v1; got: $versions"; exit 1 ;; esac
fi
if [ "$PILOT_CHECKPOINT_TRANSFER" = hf ]; then
  rssh "/venv/main/bin/python -c 'import hf_transfer' 2>/dev/null || uv pip install --python /venv/main/bin/python -q hf_transfer || echo 'hf_transfer not installed: HF copies use the plain HTTP path'"
fi

# ---------------------------------------------------------------------------------------------
step "stage the original Qwen3.5-0.8B at the pinned revision; box sha256 must equal the local hash"
rssh "mkdir -p /workspace/models/qwen3.5-0.8b-original && /venv/main/bin/python -c 'from huggingface_hub import snapshot_download as s; s(\"$PILOT_MODEL_REPO\", revision=\"$PILOT_MODEL_REVISION\", local_dir=\"/workspace/models/qwen3.5-0.8b-original\")' && sha256sum /workspace/models/qwen3.5-0.8b-original/model.safetensors | cut -c1-64 | grep -qx $PILOT_MODEL_SHA256 && echo model sha256 ok"

# ---------------------------------------------------------------------------------------------
step "dataset on the box (train families 3, validation families 2; test families refused)"
rssh "/venv/main/bin/python $BOX/scripts/v2/make_dataset.py /workspace/data/v2"

# ---------------------------------------------------------------------------------------------
step "start the pilot on the box (nohup; exit code written to /workspace/logs/$RUN.exit)"
env_keys="TINY_EYES_V2_ENV_PYTHON"
[ -n "$OVERRIDES" ] && env_keys+=" $(printf '%s\n' "$OVERRIDES" | cut -d= -f1 | tr '\n' ' ')"
[ -n "$ENV_URL" ] && env_keys+=" TINY_EYES_V2_ENV_URL"
[ -n "${TINY_EYES_V2_ENV_TOKEN:-}" ] && env_keys+=" TINY_EYES_V2_ENV_TOKEN"
show "env file /workspace/pilot/$RUN.env (mode 600, values never printed): $env_keys"
if [ "$PILOT_CHECKPOINT_TRANSFER" = hf ]; then
  show "HF write token -> $TOKEN_FILE on the box (mode 600, over ssh stdin; value never printed)"
fi
if [ "$DRY" = 0 ]; then
  ENV_FILE=$(mktemp)
  {
    printf 'TINY_EYES_V2_ENV_PYTHON=%q\n' /venv/env/bin/python
    [ -n "$ENV_URL" ] && printf 'TINY_EYES_V2_ENV_URL=%q\n' "$ENV_URL"
    [ -n "${TINY_EYES_V2_ENV_TOKEN:-}" ] && printf 'TINY_EYES_V2_ENV_TOKEN=%q\n' "$TINY_EYES_V2_ENV_TOKEN"
    while IFS= read -r kv; do [ -n "$kv" ] && printf '%s=%q\n' "${kv%%=*}" "${kv#*=}"; done <<< "$OVERRIDES"
  } > "$ENV_FILE"
  # the file travels over ssh stdin, never on a command line
  ssh -i "$SSH_KEY" -o IdentitiesOnly=yes -o BatchMode=yes -p "$PORT" "root@$HOST" \
      "umask 077; mkdir -p /workspace/pilot /workspace/logs; cat > /workspace/pilot/$RUN.env" < "$ENV_FILE"
  rm -f "$ENV_FILE"
  if [ "$PILOT_CHECKPOINT_TRANSFER" = hf ]; then
    TOK_FILE=$(mktemp); chmod 600 "$TOK_FILE"; printf '%s' "$TINY_EYES_HF_WRITE_TOKEN" > "$TOK_FILE"
    if ! ssh -i "$SSH_KEY" -o IdentitiesOnly=yes -o BatchMode=yes -p "$PORT" "root@$HOST" \
        "umask 077; mkdir -p /workspace/secrets; cat > $TOKEN_FILE" < "$TOK_FILE"; then
      rm -f "$TOK_FILE"; say "could not copy the HF write token to the box"; exit 1
    fi
    rm -f "$TOK_FILE"
  fi
fi
rssh "cd $BOX && nohup bash -c 'set -a; . /workspace/pilot/$RUN.env; set +a; REPO=$BOX scripts/v2/run_grpo_pilot.sh $VARIANT $RUN; echo \$? > /workspace/logs/$RUN.exit' > /workspace/logs/$RUN.nohup 2>&1 < /dev/null & echo started"

# ---------------------------------------------------------------------------------------------
step "monitor every 2 min; pull each finished checkpoint (HF Hub private repo, rsync fallback) and verify it on this Mac"
if [ "$DRY" = 1 ]; then
  show "loop: rssh 'if [ -f /workspace/logs/$RUN.exit ]; then echo DONE \$(cat ...); else echo RUNNING <last step>; fi'"
  show "      each round: $REPO/scripts/v2/pull_pilot.sh $HOST $PORT $RUN $REPO/runs/weights"
else
  fails=0
  while true; do
    if state=$(rssh "if [ -f /workspace/logs/$RUN.exit ]; then echo DONE \$(cat /workspace/logs/$RUN.exit); else echo RUNNING \$(grep -o 'step:[0-9]*' /workspace/logs/train_$RUN.log 2>/dev/null | tail -1); fi" 2>/dev/null); then
      fails=0
    else
      fails=$((fails + 1)); say "box unreachable ($fails/15)"
      [ "$fails" -ge 15 ] && { say "box unreachable for 30 min; the pilot may still be running on it"; exit 1; }
      sleep 120; continue
    fi
    say "box: $state"
    "$REPO/scripts/v2/pull_pilot.sh" "$HOST" "$PORT" "$RUN" "$REPO/runs/weights" >> "$LOCAL_RUN/pull.log" 2>&1 \
      || say "pull round failed (see $LOCAL_RUN/pull.log); retrying next round"
    case "$state" in DONE*) break ;; esac
    status=$(instance_fields 2>/dev/null | cut -d' ' -f1 || true)
    [ -n "$status" ] || status=running  # API blip: keep watching, do not abort the pilot's monitor
    [ "$status" = running ] || { say "instance is $status: stopping the launcher, rerun to resume pulls"; exit 1; }
    sleep 120
  done
fi
TRAIN_RC=${state#DONE }

# ---------------------------------------------------------------------------------------------
step "final pull, then the reload check of the last export (real vision tensors, finite logits)"
run "$REPO/scripts/v2/pull_pilot.sh" "$HOST" "$PORT" "$RUN" "$REPO/runs/weights"
if [ "$PILOT_CHECKPOINT_TRANSFER" = hf ]; then
  rssh "rm -f $TOKEN_FILE"   # the write token leaves the box with the last pull
fi
LAST=$PILOT_UPDATES
if [ "$DRY" = 1 ]; then
  rssh "cd $BOX && /venv/main/bin/python scripts/v2/check_hf_export.py /workspace/hf_${RUN}_step$LAST"
else
  check=$(rssh "cd $BOX && /venv/main/bin/python scripts/v2/check_hf_export.py /workspace/hf_${RUN}_step$LAST" 2>&1) || true
  printf '%s\n' "$check" > "$LOCAL_RUN/export_check.txt"
  check_ok=0; case "$check" in *'"ok": true'*) check_ok=1 ;; esac
  say "export check ok=$check_ok (details: $LOCAL_RUN/export_check.txt)"
  say "training exit code: ${TRAIN_RC:-?}"
fi

# ---------------------------------------------------------------------------------------------
step "pause (stop, never destroy) only when training exited 0, every copy is verified and the reload check passed"
if [ "$DRY" = 1 ]; then
  rssh "rm -f /workspace/KEEP_ALIVE"
  api PUT "$API_INST" '{"state":"stopped"}'
  show "# the disk is kept while stopped; destroy only with a separate, explicit approval"
else
  if [ "${TRAIN_RC:-1}" = 0 ] && [ "$check_ok" = 1 ]; then
    rssh "rm -f /workspace/KEEP_ALIVE"
    KEEP_SET=0
    api PUT "$API_INST" '{"state":"stopped"}' > /dev/null
    PAUSED=1
    say "instance $INSTANCE paused (stopped, disk kept). Checkpoints: $REPO/runs/weights/*${RUN}*"
  else
    say "NOT paused: training rc=${TRAIN_RC:-?} or export check failed. Box stays up for inspection;"
    say "the watchdog hard stop (${MAX_HOURS} h) is the cost guard. The launcher never restarts a run;"
    say "to pause after inspection, stop instance $INSTANCE in the console or with the vast API (state=stopped)."
    exit 1
  fi
fi
if [ "$DRY" = 1 ]; then
  echo; echo "dry-run complete: nothing was rented, started, paused, copied or written. Run without --dry-run to execute."
else
  say "done: $RUN"
fi
