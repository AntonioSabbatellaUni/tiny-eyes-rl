#!/usr/bin/env bash
# Auto-save off the box: whenever verl writes a new checkpoint (global_step_N), merge it to HF
# safetensors on the box and copy it to the Mac (sha256-checked). Rented boxes can vanish or be
# taken while paused, so every checkpoint must also exist here.
#
#   nohup scripts/vast/pull_weights.sh <ssh-host> <ssh-port> <run-name> > runs/pull_<run>.log 2>&1 < /dev/null &
#
# Box layout: /workspace/ckpt/<run>/global_step_N/actor -> /workspace/hf_<run>_stepN
# Mac copy:   runs/weights/hf_<run>_stepN   (exits when the box is unreachable for ~30 min)
HOST=${1:?host} PORT=${2:?port} RUN=${3:?run name}
EVERY=${EVERY:-120}
DEST=$(cd "$(dirname "$0")/../.." && pwd)/runs/weights
mkdir -p "$DEST"
SSH=(ssh -i ~/.ssh/vast_ai_ed25519 -o IdentitiesOnly=yes -o ConnectTimeout=15 -o BatchMode=yes
     -o StrictHostKeyChecking=no -p "$PORT" "root@$HOST")
fails=0
while true; do
  steps=$("${SSH[@]}" "ls -d /workspace/ckpt/$RUN/global_step_* 2>/dev/null | sed 's/.*_//' | sort -n" < /dev/null 2>/dev/null)
  if [ $? -ne 0 ]; then
    fails=$((fails + 1)); echo "$(date +%T) box unreachable ($fails)"
    [ "$fails" -ge 15 ] && { echo "$(date +%T) giving up"; exit 1; }
    sleep "$EVERY"; continue
  fi
  fails=0
  for n in $steps; do
    out="$DEST/hf_${RUN}_step$n"
    [ -f "$out/.ok" ] && continue
    # verl writes the checkpoint dir before it is complete: wait for its tracker file to say n
    done_n=$("${SSH[@]}" "cat /workspace/ckpt/$RUN/latest_checkpointed_iteration.txt 2>/dev/null" < /dev/null 2>/dev/null)
    [ "${done_n:-0}" -lt "$n" ] && continue
    echo "$(date +%T) step $n: merging to HF on the box"
    "${SSH[@]}" "[ -f /workspace/hf_${RUN}_step$n/.ok ] || (nice -n 10 /venv/main/bin/python -m verl.model_merger merge \
        --backend fsdp --local_dir /workspace/ckpt/$RUN/global_step_$n/actor \
        --target_dir /workspace/hf_${RUN}_step$n > /workspace/logs/merge_${RUN}_$n.log 2>&1 \
        && cd /workspace/hf_${RUN}_step$n && sha256sum *.safetensors > SHA256SUMS && touch .ok)" < /dev/null \
      || { echo "$(date +%T) step $n: merge failed (see /workspace/logs/merge_${RUN}_$n.log)"; continue; }
    echo "$(date +%T) step $n: copying"
    rsync -a --partial -e "ssh -i $HOME/.ssh/vast_ai_ed25519 -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -p $PORT" \
      "root@$HOST:/workspace/hf_${RUN}_step$n/" "$out/" \
      && (cd "$out" && shasum -a 256 -c SHA256SUMS > /dev/null) && echo "$(date +%T) step $n: saved $out" \
      || { echo "$(date +%T) step $n: copy/checksum failed, retrying next round"; rm -f "$out/.ok"; }
  done
  sleep "$EVERY"
done
