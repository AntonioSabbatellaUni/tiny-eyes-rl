#!/usr/bin/env bash
# Copy every finished v2 pilot checkpoint from the GPU box to this Mac, with sha256 verification.
#   pull_pilot.sh <host> <port> <run_name> [dest_root]
# For each complete global_step_N on the box (verl's latest_checkpointed_iteration.txt >= N):
#   1. native checkpoint  /workspace/ckpt/<run>/global_step_N/ -> runs/weights/native_<run>_stepN/
#      (actor weights + AdamW optimizer state: enough to resume the exact run)
#   2. HF export          verl model_merger -> /workspace/hf_<run>_stepN -> runs/weights/hf_<run>_stepN/
#      (plus the original model's image/video preprocessor configs, which the merger does not write)
# Transfer (configs/v2/pilot.env, or the caller's PILOT_* environment):
#   PILOT_CHECKPOINT_TRANSFER=hf (default): the box pushes the copy to a PRIVATE Hugging Face model
#     repo, branch step<N> (scripts/v2/hf_checkpoint.py push; WRITE token read on the box from
#     /workspace/secrets/hf_write_token, never printed). This Mac downloads it with snapshot_download
#     and checks every file against SHA256SUMS. The native copy goes to <PILOT_HF_REPO>-native only
#     with PILOT_HF_NATIVE=1 (off by default: about 11 GB per step).
#   rsync: the box-to-Mac copy. Used for every copy when the transfer is rsync, and for one copy when
#     its HF round fails (the failure is printed, the copy is retried by rsync at once).
# Each box directory gets a SHA256SUMS written on the box; the Mac re-checks it after copying and
# only then writes .ok. Re-running skips finished copies. Nothing is deleted on the box.
set -euo pipefail
HOST=${1:?host}; PORT=${2:?port}; RUN=${3:?run name}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DEST=${4:-$REPO/runs/weights}
BOX_REPO=${BOX_REPO:-/workspace/tiny-eyes-rl}
TOKEN_FILE=/workspace/secrets/hf_write_token
HF_HELPER=$REPO/scripts/v2/hf_checkpoint.py
SSH_OPTS=(-i "$HOME/.ssh/vast_ai_ed25519" -o IdentitiesOnly=yes -o BatchMode=yes
          -o ConnectTimeout=20 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p "$PORT")
remote() { ssh "${SSH_OPTS[@]}" "root@$HOST" "$1" < /dev/null; }
say() { echo "$(date +%T) $*"; }
mkdir -p "$DEST"

# pilot_value NAME: the caller's value when it is set (vast_pilot.sh exports PILOT_*), else pilot.env
pilot_value() {
  local name=$1 value=${!1-}
  if [ -z "$value" ]; then value=$(. "$REPO/configs/v2/pilot.env"; printf '%s' "${!name}"); fi
  printf '%s' "$value"
}
TRANSFER=$(pilot_value PILOT_CHECKPOINT_TRANSFER)
HF_REPO=$(pilot_value PILOT_HF_REPO)
HF_REPO=${HF_REPO//\{run\}/$RUN}
HF_NATIVE=$(pilot_value PILOT_HF_NATIVE)

done_n=$(remote "cat /workspace/ckpt/$RUN/latest_checkpointed_iteration.txt 2>/dev/null || echo 0")
steps=$(remote "ls -d /workspace/ckpt/$RUN/global_step_* 2>/dev/null | sed 's/.*global_step_//' | sort -n" || true)

verify() {  # verify <local dir>: the SHA256SUMS copied from the box must match every file
  (cd "$1" && shasum -a 256 -c SHA256SUMS > /dev/null)
}

# hf_copy <box dir> <local dir> <repo> <revision>: push on the box, download and verify here.
hf_copy() {
  local box_dir=$1 out=$2 repo=$3 rev=$4
  # Push only when the box exporter (box_sidecars.sh) has not pushed this exact repo@rev; same lock as it.
  remote "test \"\$(cat $box_dir/.pushed 2>/dev/null)\" = '$repo@$rev' || flock $box_dir.lock sh -c \
    'test \"\$(cat $box_dir/.pushed 2>/dev/null)\" = \"$repo@$rev\" || { test -f $TOKEN_FILE && /venv/main/bin/python $BOX_REPO/scripts/v2/hf_checkpoint.py push \
    --folder $box_dir --repo-id $repo --revision $rev --token-file $TOKEN_FILE --run $RUN && echo $repo@$rev > $box_dir/.pushed; }'" > /dev/null || return 1
  HF_TOKEN="${TINY_EYES_HF_WRITE_TOKEN:-$(cat "$HOME/.config/tiny-eyes/hf_write_token" 2>/dev/null)}" \
    "${M5_PY:-$REPO/runs/v2-smoke/venv/bin/python}" "$HF_HELPER" pull --repo-id "$repo" --revision "$rev" --dest "$out" > /dev/null || return 1
}

# copy_box_dir <kind> <box dir> <local dir> <HF repo or empty> <revision>
copy_box_dir() {
  local kind=$1 box_dir=$2 out=$3 repo=$4 rev=$5
  if [ "$TRANSFER" = hf ] && [ -n "$repo" ]; then
    say "$kind: HF upload to $repo@$rev (private repo)"
    if hf_copy "$box_dir" "$out" "$repo" "$rev"; then
      touch "$out/.ok"; say "$kind: HF copy saved and verified ($out)"; return 0
    fi
    say "$kind: HF transfer FAILED; falling back to rsync for this copy"
    rm -rf "$out"
  fi
  mkdir -p "$out"
  rsync -a --partial -e "ssh ${SSH_OPTS[*]}" "root@$HOST:$box_dir/" "$out/" \
    && verify "$out" && touch "$out/.ok" && say "$kind: rsync copy saved and verified ($out)" \
    || { say "$kind: rsync copy/verify FAILED, will retry"; rm -f "$out/.ok"; return 1; }
}

for n in $steps; do
  [ "$n" -le "$done_n" ] || { say "step $n not finished yet (tracker says $done_n)"; continue; }

  # 1. native checkpoint
  out="$DEST/native_${RUN}_step$n"
  # The native checkpoint (weights + AdamW, ~11 GB) stays on the box unless asked for: rsync from far boxes
  # runs at ~1 MB/s (hours). PILOT_HF_NATIVE=1 uploads it to <repo>-native from the box instead.
  if [ ! -f "$out/.ok" ] && { [ "$HF_NATIVE" = 1 ] || [ "${PILOT_COPY_NATIVE:-0}" = 1 ]; }; then
    say "step $n: native checkpoint -> hashing on the box"
    remote "cd /workspace/ckpt/$RUN/global_step_$n && find . -type f ! -name SHA256SUMS -print0 | xargs -0 sha256sum > SHA256SUMS"
    native_repo=""; [ "$HF_NATIVE" = 1 ] && native_repo="$HF_REPO-native"
    copy_box_dir "step $n native" "/workspace/ckpt/$RUN/global_step_$n" "$out" "$native_repo" "step$n" || exit 1
  fi

  # 2. HF export (merged on the box, copied and verified here)
  out="$DEST/hf_${RUN}_step$n"
  if [ ! -f "$out/.ok" ]; then
    say "step $n: HF merge on the box"
    remote "[ -f /workspace/hf_${RUN}_step$n/.ok ] || flock /workspace/hf_${RUN}_step$n.lock sh -c '[ -f /workspace/hf_${RUN}_step$n/.ok ] || ( /venv/main/bin/python -m verl.model_merger merge --backend fsdp \
      --local_dir /workspace/ckpt/$RUN/global_step_$n/actor --target_dir /workspace/hf_${RUN}_step$n \
      > /workspace/logs/merge_${RUN}_$n.log 2>&1 && \
      cp /workspace/models/qwen3.5-0.8b-original/*preprocessor_config.json /workspace/hf_${RUN}_step$n/ && \
      cd /workspace/hf_${RUN}_step$n && \
      find . -type f ! -name SHA256SUMS ! -name \".*\" -print0 | xargs -0 sha256sum > SHA256SUMS && touch .ok )'" \
      || { say "step $n: HF merge failed (see /workspace/logs/merge_${RUN}_$n.log)"; exit 1; }
    hf_repo=""; [ "$TRANSFER" = hf ] && hf_repo=$HF_REPO
    copy_box_dir "step $n HF export" "/workspace/hf_${RUN}_step$n" "$out" "$hf_repo" "step$n" || exit 1
  fi
done
# rollouts (every episode of every step) -> runs/<run>/rollouts, gitignored
mkdir -p "$REPO/runs/$RUN/rollouts"
rsync -a --partial -e "ssh ${SSH_OPTS[*]}" "root@$HOST:/workspace/rollouts/$RUN/" "$REPO/runs/$RUN/rollouts/" \
  && say "rollouts copied to runs/$RUN/rollouts" || say "rollouts copy FAILED (or none on the box)"
say "pull complete for $RUN (tracker: $done_n, transfer: $TRANSFER${HF_REPO:+, repo $HF_REPO})"
