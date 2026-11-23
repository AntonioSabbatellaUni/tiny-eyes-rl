#!/usr/bin/env bash
# GRPO with verl on 1 GPU. Usage: run_grpo.sh <run_name> [extra hydra overrides...]
# Smoke test: run_grpo.sh smoke trainer.total_training_steps=2 data.train_batch_size=4
set -euo pipefail
NAME=${1:-pilot}; shift || true
REPO=/workspace/tiny-eyes-rl
DATA=/workspace/data
mkdir -p $DATA /workspace/ckpt /workspace/logs
/venv/main/bin/python $REPO/scripts/make_dataset.py $DATA
export TINY_EYES_POOL=http://127.0.0.1:8900 TINY_EYES_THINK_BUDGET=512 TINY_EYES_MAX_TURNS=6
export VLLM_USE_V1=1 HF_HUB_DISABLE_TELEMETRY=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# The vast template runs its own Ray head and sets RAY_ADDRESS=127.0.0.1 (no port), which Ray
# rejects. Let verl start a fresh local Ray instead.
supervisorctl stop ray > /dev/null 2>&1 || true
rm -f /tmp/ray/ray_current_cluster
export RAY_ADDRESS=local
# Container caps processes+threads at 3840 (cgroup pids.max): keep thread pools small.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VERL_TRAINING_WORKER_OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false

# GPU usage every 2 s (summary: scripts/gpu_util_summary.py /workspace/logs/gpu_$NAME.csv)
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw \
  --format=csv,noheader,nounits -l 2 > /workspace/logs/gpu_$NAME.csv 2>&1 &
GPU_LOG=$!; trap 'kill $GPU_LOG 2>/dev/null' EXIT

# Keep cores 0-1 free for sshd/system: everything we start is pinned to cores 2..N-1.
CORES="2-$(( $(nproc --all) - 1 ))"
taskset -c "$CORES" nice -n 5 /venv/main/bin/python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files=$DATA/train.parquet data.val_files=$DATA/val.parquet \
  data.train_batch_size=16 data.max_prompt_length=1536 data.max_response_length=3072 \
  data.return_raw_chat=True data.filter_overlong_prompts=False \
  data.dataloader_num_workers=2 reward.num_workers=1 actor_rollout_ref.rollout.agent.num_workers=2 \
  actor_rollout_ref.model.path=Qwen/Qwen3.5-0.8B \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.model.use_remove_padding=False \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=16 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
  actor_rollout_ref.actor.entropy_checkpointing=True \
  actor_rollout_ref.actor.use_kl_loss=False algorithm.use_kl_in_reward=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=False actor_rollout_ref.rollout.val_kwargs.n=1 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.calculate_log_probs=False \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.agent.default_agent_loop=tiny_eyes_agent \
  actor_rollout_ref.rollout.agent.agent_loop_config_path=$REPO/configs/agent_loop.yaml \
  actor_rollout_ref.rollout.multi_turn.enable=True \
  transfer_queue.backend.SimpleStorage.num_data_storage_units=1 \
  +ray_kwargs.ray_init.object_store_memory=2000000000 \
  ray_kwargs.ray_init.num_cpus=$(( $(nproc --all) - 3 )) \
  trainer.n_gpus_per_node=1 trainer.nnodes=1 \
  trainer.project_name=tiny-eyes-rl trainer.experiment_name=$NAME \
  trainer.logger='["console"]' trainer.val_before_train=True \
  trainer.test_freq=10 trainer.save_freq=10 \
  trainer.default_local_dir=/workspace/ckpt/$NAME \
  trainer.total_training_steps=200 \
  "$@" 2>&1 | tee /workspace/logs/train_$NAME.log
