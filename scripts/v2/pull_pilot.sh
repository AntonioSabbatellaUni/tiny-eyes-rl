#!/usr/bin/env bash
# Copy every finished v2 pilot checkpoint from the GPU box to this Mac, with sha256 verification.
#   pull_pilot.sh <host> <port> <run_name> [dest_root]
# For each complete global_step_N on the box (verl's latest_checkpointed_iteration.txt >= N):
#   1. native checkpoint  /workspace/ckpt/<run>/global_step_N/  -> runs/weights/native_<run>_stepN/
#      (actor weights + AdamW optimizer state: enough to resume the exact run)
#   2. HF export          verl model_merger -> /workspace/hf_<run>_stepN -> runs/weights/hf_<run>_stepN/
# Each box directory gets a SHA256SUMS written on the box; the Mac re-checks it after copying and
# only then writes .ok. Re-running skips finished copies. Nothing is deleted on the box.
set -euo pipefail
HOST=${1:?host}; PORT=${2:?port}; RUN=${3:?run name}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DEST=${4:-$REPO/runs/weights}
SSH_OPTS=(-i "$HOME/.ssh/vast_ai_ed25519" -o IdentitiesOnly=yes -o BatchMode=yes
          -o ConnectTimeout=20 -o StrictHostKeyChecking=no -p "$PORT")
remote() { ssh "${SSH_OPTS[@]}" "root@$HOST" "$1" < /dev/null; }
say() { echo "$(date +%T) $*"; }
mkdir -p "$DEST"

done_n=$(remote "cat /workspace/ckpt/$RUN/latest_checkpointed_iteration.txt 2>/dev/null || echo 0")
steps=$(remote "ls -d /workspace/ckpt/$RUN/global_step_* 2>/dev/null | sed 's/.*global_step_//' | sort -n" || true)

verify() {  # verify <local dir>: the SHA256SUMS copied from the box must match every file
  (cd "$1" && shasum -a 256 -c SHA256SUMS > /dev/null)
}

for n in $steps; do
  [ "$n" -le "$done_n" ] || { say "step $n not finished yet (tracker says $done_n)"; continue; }

  # 1. native checkpoint
  out="$DEST/native_${RUN}_step$n"
  if [ ! -f "$out/.ok" ]; then
    say "step $n: native checkpoint -> hashing on the box"
    remote "cd /workspace/ckpt/$RUN/global_step_$n && find . -type f ! -name SHA256SUMS -print0 | xargs -0 sha256sum > SHA256SUMS"
    say "step $n: copying native checkpoint"
    mkdir -p "$out"
    rsync -a --partial -e "ssh ${SSH_OPTS[*]}" "root@$HOST:/workspace/ckpt/$RUN/global_step_$n/" "$out/" \
      && verify "$out" && touch "$out/.ok" && say "step $n: native saved and verified ($out)" \
      || { say "step $n: native copy/verify FAILED, will retry"; rm -f "$out/.ok"; exit 1; }
  fi

  # 2. HF export (merged on the box, copied and verified here)
  out="$DEST/hf_${RUN}_step$n"
  if [ ! -f "$out/.ok" ]; then
    say "step $n: HF merge on the box"
    remote "[ -f /workspace/hf_${RUN}_step$n/.ok ] || ( /venv/main/bin/python -m verl.model_merger merge --backend fsdp \
      --local_dir /workspace/ckpt/$RUN/global_step_$n/actor --target_dir /workspace/hf_${RUN}_step$n \
      > /workspace/logs/merge_${RUN}_$n.log 2>&1 && cd /workspace/hf_${RUN}_step$n && \
      find . -type f ! -name SHA256SUMS -print0 | xargs -0 sha256sum > SHA256SUMS && touch .ok )" \
      || { say "step $n: HF merge failed (see /workspace/logs/merge_${RUN}_$n.log)"; exit 1; }
    mkdir -p "$out"
    rsync -a --partial -e "ssh ${SSH_OPTS[*]}" "root@$HOST:/workspace/hf_${RUN}_step$n/" "$out/" \
      && verify "$out" && touch "$out/.ok" && say "step $n: HF export saved and verified ($out)" \
      || { say "step $n: HF copy/verify FAILED, will retry"; rm -f "$out/.ok"; exit 1; }
  fi
done
say "pull complete for $RUN (tracker: $done_n)"
