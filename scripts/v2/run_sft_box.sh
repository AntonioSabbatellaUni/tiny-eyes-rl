#!/usr/bin/env bash
# Optional SFT stage on the GPU box (docs/V2_PILOT_RUNBOOK.md, "SFT stage"): LoRA on the SFT set from
# scripts/v2/build_sft_data.py, init from an HF checkpoint (default r10 = v2tools-p2@step30), merged
# output in /workspace/hf_<run>_sft, the layout box_vllm.sh serves.
#   run_sft_box.sh [--dry-run] <run> <sft.jsonl> [<repo-id>@<stepN> | <local HF dir>] [sft_train.py args...]
# Env: PY (/venv/main/bin/python), REPO (/workspace/tiny-eyes-rl).
# Trains into <out>.tmp and publishes <out> (with SHA256SUMS and .ok) only after a complete export.
set -euo pipefail
dry=0
[ "${1:-}" = --dry-run ] && { dry=1; shift; }
[ $# -ge 2 ] || { sed -n 2,6p "$0" >&2; exit 2; }
run=$1 data=$2 init=${3:-Antonyo/tiny-eyes-v2-v2tools-p2@step30}
shift $(( $# >= 3 ? 3 : 2 ))
PY=${PY:-/venv/main/bin/python}
REPO=${REPO:-/workspace/tiny-eyes-rl}
out=/workspace/hf_${run}_sft
step() { echo "+ $(printf '%q ' "$@")"; [ "$dry" = 1 ] || "$@"; }

if [ -d "$init" ]; then
  src=$init
else
  src=/workspace/init_${init//[\/@]/_}
  if [ ! -f "$src/.ok" ]; then
    step "$PY" "$REPO/scripts/v2/hf_checkpoint.py" pull --repo-id "${init%@*}" --revision "${init#*@}" --dest "$src"
    [ "$dry" = 1 ] || touch "$src/.ok"
  fi
fi
step rm -rf "$out.tmp"
step "$PY" "$REPO/scripts/v2/sft_train.py" --init "$src" --data "$data" --out "$out.tmp" "$@"
echo "+ seal: SHA256SUMS + .ok in $out.tmp, then replace $out"
if [ "$dry" = 0 ]; then
  (cd "$out.tmp" && find . -type f ! -name SHA256SUMS ! -name '.*' -print0 | xargs -0 sha256sum > SHA256SUMS && touch .ok)
  rm -rf "$out" && mv "$out.tmp" "$out"
fi
