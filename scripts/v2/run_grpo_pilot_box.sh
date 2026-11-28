#!/usr/bin/env bash
# Next-run training wrapper. Keeps the pilot's 8 prompts x 8 rollouts unchanged unless overridden.
set -euo pipefail
usage() { echo "usage: $0 <axtree|mm> <run> [--agent-workers N|--max-parallel-trajectories N] [--ppo-micro-batch N] [--static-bsz] [--ppo-max-token-len N] [--log-prob-max-token-len N] [hydra overrides...]"; }
workers=${PILOT_AGENT_WORKERS:-2}
micro=${PILOT_PPO_MICRO_BATCH_PER_GPU:-1}
dynamic=${PILOT_USE_DYNAMIC_BSZ:-true}
log_dynamic=${PILOT_LOG_PROB_USE_DYNAMIC_BSZ:-true}
token_cap=${PILOT_PPO_MAX_TOKEN_LEN_PER_GPU:-8192}
log_token_cap=${PILOT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-8192}
offload=${PILOT_OPTIMIZER_OFFLOAD:-True}
allow_offload_false=${PILOT_ALLOW_OFFLOAD_FALSE:-0}
validated_budget=${PILOT_OFFLOAD_FALSE_TOKEN_BUDGET_VALIDATED:-0}
args=()
while [ $# -gt 0 ]; do
  case "$1" in
    --agent-workers|--max-parallel-trajectories) workers=$2; shift 2 ;;
    --ppo-micro-batch) micro=$2; shift 2 ;;
    --dynamic-bsz) dynamic=true; log_dynamic=true; shift ;;
    --static-bsz) dynamic=false; log_dynamic=false; shift ;;
    --ppo-max-token-len) token_cap=$2; shift 2 ;;
    --log-prob-max-token-len) log_token_cap=$2; shift 2 ;;
    --disable-optimizer-offload) offload=False; allow_offload_false=1; shift ;;
    --token-budget-validated) validated_budget=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) args+=("$1"); shift ;;
  esac
done
[ "${#args[@]}" -ge 2 ] || { usage >&2; exit 2; }
export PILOT_AGENT_WORKERS=$workers
if [ "$offload" = False ] || [ "$offload" = false ]; then
  [ "$allow_offload_false" = 1 ] && [ "$validated_budget" = 1 ] && \
    [[ "$token_cap" =~ ^[1-9][0-9]*$ && "$log_token_cap" =~ ^[1-9][0-9]*$ ]] || {
      echo "optimizer offload can be disabled only with --disable-optimizer-offload --token-budget-validated and positive PPO/log-prob token budgets already validated on this box" >&2
      exit 2
    }
fi
# Preserve the pilot's 8 prompts x 8 rollouts by default; env slots only bound concurrent environments.
extra=("actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$micro"
       "actor_rollout_ref.actor.use_dynamic_bsz=$dynamic"
       "actor_rollout_ref.actor.fsdp_config.optimizer_offload=$offload"
       "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=$log_dynamic"
       "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$micro"
       "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$log_token_cap")
[[ "$token_cap" =~ ^[1-9][0-9]*$ ]] || { echo "invalid PPO token budget: $token_cap" >&2; exit 2; }
[[ "$log_token_cap" =~ ^[1-9][0-9]*$ ]] || { echo "invalid log-prob token budget: $log_token_cap" >&2; exit 2; }
extra+=("actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$token_cap")
# Box-side GPU/pool logs and checkpoint export: started here so they live exactly as long as training,
# independent of the launcher's ssh session (scripts/v2/box_sidecars.sh).
bash "$(dirname "$0")/box_sidecars.sh" start "${args[1]}" || echo "sidecars failed to start (training continues)" >&2
exec "$(dirname "$0")/run_grpo_pilot.sh" "${args[@]}" "${extra[@]}"
