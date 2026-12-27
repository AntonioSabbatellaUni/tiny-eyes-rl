#!/usr/bin/env bash
# v2 GRPO pilot on the GPU box (run by scripts/v2/vast_pilot.sh, or by hand on the box).
#   run_grpo_pilot.sh <axtree|mm> <run_name> [extra hydra overrides...]
# Env: REPO, MODEL, DATA, CKPT, LOGS (box paths), TINY_EYES_V2_ENV_URL (remote env server, optional),
#      TINY_EYES_V2_ENV_PYTHON (local env worker python, default /venv/env/bin/python on the box).
#   PRINT_ONLY=1  print the exact command (with shell quoting) and exit; nothing is started.
set -euo pipefail
VARIANT=${1:?usage: run_grpo_pilot.sh <axtree|mm> <run_name> [overrides...]}
NAME=${2:?run name}
shift 2
REPO=${REPO:-/workspace/tiny-eyes-rl}
# setup.sh puts MINIWOB_URL in /etc/environment; a non-login nohup shell does not load it.
[ -f /etc/environment ] && { set -a; . /etc/environment; set +a; }
OVERRIDES=$(env | grep '^PILOT_' || true)   # e.g. PILOT_UPDATES=1 for the 1-update smoke
. "$REPO/configs/v2/pilot.env"
while IFS= read -r kv; do [ -n "$kv" ] && export "$kv"; done <<< "$OVERRIDES"
case "$VARIANT" in
  axtree) AGENT_CFG="$REPO/configs/agent_loop_v2_axtree.yaml" ;;
  mm)     AGENT_CFG="$REPO/configs/agent_loop_v2_mm.yaml" ;;
  *) echo "unknown variant: $VARIANT (axtree|mm)" >&2; exit 2 ;;
esac
MODEL=${MODEL:-${PILOT_INIT_MODEL_DIR:-/workspace/models/qwen3.5-0.8b-original}}
DATA=${DATA:-/workspace/data/v2}
CKPT=${CKPT:-/workspace/ckpt}
LOGS=${LOGS:-/workspace/logs}
ROLLOUTS=${ROLLOUTS:-/workspace/rollouts}
NCPU=${NCPU:-$(nproc --all 2>/dev/null || getconf _NPROCESSORS_ONLN)}
# Ray starts one idle worker per CPU (~10 threads each): on a 96-core box that hit the container pids.max
# (2816 on a vast RTX 6000 Ada) and every worker aborted at start. One GPU needs far fewer.
[ "$NCPU" -gt 16 ] && NCPU=16

export TINY_EYES_V2_MAX_LOCAL_ENVS=$PILOT_MAX_LOCAL_ENVS TINY_EYES_V2_MAX_TURNS=$PILOT_MAX_TURNS
# read by configs/agent_loop_v2_*.yaml: a value that is not exported silently becomes the default there
export PILOT_ENABLE_THINKING PILOT_MAX_NEW_TOKENS PILOT_ACTION_TOKENS PILOT_MAX_TURNS PILOT_MASK_TRUNCATED
export TINY_EYES_V2_INVALID_PENALTY=${PILOT_INVALID_PENALTY:-0}
export TINY_EYES_V2_EMPTY_PENALTY=${PILOT_EMPTY_PENALTY:-0}
export TINY_EYES_V2_PERFECT_BONUS=${PILOT_PERFECT_BONUS:-0}
export TINY_EYES_V2_MAX_EMPTY_STREAK=${PILOT_MAX_EMPTY_STREAK:-0}
export TINY_EYES_V2_START_JITTER_S=${PILOT_START_JITTER_S:-0}  # random 0..N s before each episode's first lease
export TINY_EYES_V2_TRAJ_DIR=${TINY_EYES_V2_TRAJ_DIR:-$ROLLOUTS/$NAME/episodes}  # one jsonl line per episode
export TINY_EYES_V2_TRAJ_SCREENSHOTS=${PILOT_TRAJ_SCREENSHOTS:-0}
export TINY_EYES_V2_ENV_PYTHON=${TINY_EYES_V2_ENV_PYTHON:-/venv/env/bin/python}
export VLLM_USE_V1=1 HF_HUB_DISABLE_TELEMETRY=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RAY_DEDUP_LOGS=0  # train_guard.py counts the browser-failure lines
export RAY_ADDRESS=local OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export VERL_TRAINING_WORKER_OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false

ARGS=(
  algorithm.adv_estimator=grpo
  data.train_files="$DATA/train.parquet" data.val_files="$DATA/val.parquet"
  data.train_batch_size="$PILOT_PROMPTS_PER_UPDATE" data.val_batch_size="${PILOT_VAL_BATCH:-64}"  # <= env pool contexts
  data.max_prompt_length="$PILOT_MAX_PROMPT_LEN" data.max_response_length="$PILOT_MAX_RESPONSE_LEN"
  +data.apply_chat_template_kwargs.enable_thinking="$PILOT_ENABLE_THINKING"
  data.return_raw_chat=True data.filter_overlong_prompts=False
  data.dataloader_num_workers=1 reward.num_workers=1
  actor_rollout_ref.model.path="$MODEL"
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa
  actor_rollout_ref.model.use_remove_padding=False
  actor_rollout_ref.model.use_fused_kernels="${PILOT_FUSED_KERNELS:-False}"  # chunked log-prob: no full-vocab logits
  actor_rollout_ref.actor.optim.lr="$PILOT_LR"
  actor_rollout_ref.actor.ppo_mini_batch_size="$PILOT_MINI_BATCH_PROMPTS"
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
  actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
  actor_rollout_ref.actor.entropy_checkpointing=True
  actor_rollout_ref.actor.entropy_coeff=0 actor_rollout_ref.actor.calculate_entropy=False  # no entropy forward
  # KL anchor to the frozen init (ref = same model.path); v2pilot5 collapsed without it
  actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef="$PILOT_KL_COEF"
  actor_rollout_ref.actor.kl_loss_type=low_var_kl algorithm.use_kl_in_reward=False
  actor_rollout_ref.actor.optim.clip_grad="$PILOT_CLIP_GRAD"   # veRL default is already 1.0; explicit
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="$PILOT_OPTIMIZER_OFFLOAD"
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=async
  actor_rollout_ref.rollout.n="$PILOT_ROLLOUTS_PER_PROMPT"
  actor_rollout_ref.rollout.temperature="$PILOT_TEMPERATURE"
  actor_rollout_ref.rollout.top_p="$PILOT_TOP_P"
  actor_rollout_ref.rollout.val_kwargs.do_sample=False actor_rollout_ref.rollout.val_kwargs.n=1
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.calculate_log_probs="$PILOT_ROLLOUT_LOGPROBS"
  actor_rollout_ref.rollout.gpu_memory_utilization="$PILOT_GPU_MEM_UTIL"
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz="$PILOT_LOG_PROB_USE_DYNAMIC_BSZ"
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="$PILOT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU"
  actor_rollout_ref.rollout.agent.default_agent_loop=tiny_eyes_v2
  actor_rollout_ref.rollout.agent.agent_loop_config_path="$AGENT_CFG"
  actor_rollout_ref.rollout.agent.num_workers="$PILOT_AGENT_WORKERS"
  actor_rollout_ref.rollout.multi_turn.enable=True
  actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode=strict
  transfer_queue.backend.SimpleStorage.num_data_storage_units=1
  +ray_kwargs.ray_init.object_store_memory=2000000000
  ray_kwargs.ray_init.num_cpus=$(( NCPU - 3 ))
  trainer.n_gpus_per_node=1 trainer.nnodes=1
  trainer.v1.sampler.custom_sampler.path="$REPO/src/tiny_eyes/train/v2_grpo_buffer.py"
  trainer.v1.sampler.custom_sampler.name=CompleteGRPOReplayBuffer
  "+trainer.v1.sampler.sampler_kwargs.expected_sessions=\${actor_rollout_ref.rollout.n}"
  trainer.project_name=tiny-eyes-rl trainer.experiment_name="$NAME"
  trainer.logger='["console"]'
  trainer.val_before_train="${PILOT_VAL_BEFORE_TRAIN:-True}"
  trainer.test_freq="$PILOT_EVAL_EVERY" trainer.save_freq="$PILOT_SAVE_EVERY" trainer.max_actor_ckpt_to_keep="${PILOT_KEEP_CKPTS:-2}"
  trainer.default_local_dir="$CKPT/$NAME"
  trainer.rollout_data_dir="$ROLLOUTS/$NAME/verl"   # veRL per-step jsonl: input/output/score
  trainer.total_training_steps="$PILOT_UPDATES"
  ${PILOT_MAX_NUM_SEQS:+actor_rollout_ref.rollout.max_num_seqs=$PILOT_MAX_NUM_SEQS}  # vLLM seq cap; unset = veRL default
  "$@"
)

if [ "${PRINT_ONLY:-0}" = 1 ]; then
  printf 'env TINY_EYES_V2_MAX_LOCAL_ENVS=%s TINY_EYES_V2_MAX_TURNS=%s TINY_EYES_V2_ENV_PYTHON=%s' \
    "$TINY_EYES_V2_MAX_LOCAL_ENVS" "$TINY_EYES_V2_MAX_TURNS" "$TINY_EYES_V2_ENV_PYTHON"
  [ -n "${TINY_EYES_V2_ENV_URL:-}" ] && printf ' TINY_EYES_V2_ENV_URL=<set>'
  printf ' agent_loop=%s\n' "$AGENT_CFG"
  printf '/venv/main/bin/python -m verl.trainer.main_ppo'
  printf ' %q' "${ARGS[@]}"
  printf ' | tee %q\n' "$LOGS/train_$NAME.log"
  exit 0
fi

mkdir -p "$DATA" "$CKPT" "$LOGS" "$ROLLOUTS/$NAME"
/venv/main/bin/python -m verl.trainer.main_ppo "${ARGS[@]}" 2>&1 | tee "$LOGS/train_$NAME.log"
