# v2 trainer preflight (2026-11-24)

This is preparation evidence, not a veRL readiness claim. No GPU resource was rented and no
veRL/vLLM training process was run. The local Apple Silicon environment has Transformers 5.24.0
and Torch 2.15.0, but neither `verl` nor `vllm` is installed. The existing v1 training scripts,
weights, and results were left untouched.

## Pin and checkpoint

- veRL source pin from `scripts/vast/setup.sh`: `453954b3cb68575803ba4ff769032dda655b8f99`.
- Checked out that exact commit at `/tmp/verl-v2-src` for source review.
- The source includes image-aware `ToolAgentLoop`: it carries raw images through
  `server_manager.generate(image_data=...)`, merges tool context with `ct_merge_context_msg`,
  and returns `multi_modal_data`; `AgentLoopBase` builds processor inputs downstream.
- Qwen's actual checkpoint is `runs/v2-smoke/hf`, the original post-trained
  `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17`, not the step40 model. Existing
  `results/v2/2026-11-24_local_smoke.md` records the shard hash, local inference, and BrowserGym
  click reward. `runs/v2-smoke/page.png` is the screenshot from MiniWoB seed 42 (`control.png`
  is seed 43).

## Local processor mapping check

Run with the existing checkpoint environment:

```sh
HF_HUB_OFFLINE=1 runs/v2-smoke/venv/bin/python scripts/v2/check_processor_mapping.py \
  runs/v2-smoke/hf runs/v2-smoke/page.png
```

Observed: text prompt has 25 token IDs and no `pixel_values`; screenshot prompt has 187 IDs,
`pixel_values` shape `[640, 1536]`, `image_grid_thw=[[1,20,32]]`, and ordered vision start,
image-pad, and vision-end markers. This validates local Transformers processor mapping only.
It does not establish vLLM token deduplication, veRL actor-side feature alignment, rollout masks,
or an image-conditioned optimizer update.

## Existing episode mask and reward evidence

The existing `tests/test_episode.py` covers sampled action/thinking tokens versus inserted
observation tokens, and the local checkpoint smoke log records a native BrowserGym seed-42
`click('12')` reward of `1.0` with termination. The same task also has native reward `0.0` for
the bad literal `click('BID')`, but that is an invalid-action control rather than a policy
rollout. Together these are a real task positive and negative control, not an RL group. No
meaningful sampled mixed-reward GRPO group has yet been captured.

## Trainer implementation and remaining gate

`src/tiny_eyes/train/v2_agent_loop.py` is an independent veRL loop named `tiny_eyes_v2`. It runs
the BrowserGym line worker used by the local screen pilot in a per-trajectory isolated Docker
process, shares its frozen prompt/parser, uses veRL CT methods to merge assistant and context
messages, retains returned image objects, and emits native BrowserGym reward and trajectory
provenance. Screenshots enter only after `get_screenshot()` was sampled. A `required` screenshot
policy is a fail-fast diagnostic, not a way to force images into training. The dedicated launcher
is `scripts/v2/run_grpo_smoke.sh`; its dataset reads train/validation families from
`manifests/v2_miniwob_tasks.json` and excludes all test families.

Local processor mapping and CT fixture checks validate processor/CT token alignment, including
image tokens excluded from policy masks. No CUDA veRL update has run. The policy-controlled
one-image update remains a target gate: a real rollout must select the screenshot request, pass
its image through the loop, receive a native reward, and participate in a mixed GRPO update with
a nonconstant reward group. Until the launcher completes and logs those facts, do not call G7
passed.

The pinned veRL config declares `freeze_vision_tower`, but the pinned actor implementation does
not consume it; the v2 launcher therefore does not claim to freeze vision weights. Checkpoint
vision-tensor checksums before and after an update, or add a tested freeze path before a production
run if keeping the vision tower fixed is a requirement.

## Target one-update GPU smoke command

On the already provisioned Linux training box (this command starts no remote resource), stage the
original HF checkpoint at the configured local model path, prepare the pinned trainer environment,
then run:

```sh
MODEL=/workspace/models/qwen3.5-0.8b-original \
TINY_EYES_V2_DOCKER_IMAGE=tiny-eyes-env \
scripts/v2/run_grpo_smoke.sh v2_smoke
```

This is a target, not run evidence. It uses GRPO group size 8, thinking disabled, 128 generated
tokens per decision, up to 12 decisions and at most one screenshot per
trajectory. It samples two train prompts (16 rollouts). Verify varied native rewards within a
group, sampled-token masks, finite gradients, an actual update, and checkpoint output. Screenshot
use is optional by policy; inspect trajectory provenance and require an image-bearing rollout
before claiming a multimodal update.

## Resume, export, reload target

The pinned trainer supports explicit checkpoint resume via `trainer.resume_mode=resume_path` and
`trainer.resume_from_path=/workspace/ckpt/NAME/global_step_N`. Full resume requires veRL's native
actor, optimizer, trainer, and dataloader checkpoint files; an HF merged export alone cannot
resume optimizer state. After verifying the native checkpoint is complete, resume using the same
configuration and increase `trainer.total_training_steps` above `N`. Export actor weights using
the pinned merger command:

```sh
/venv/main/bin/python -m verl.model_merger merge --backend fsdp \
  --local_dir /workspace/ckpt/v2_smoke/global_step_1/actor \
  --target_dir /workspace/exports/v2_smoke_step1
```

Reload the exported directory with `AutoProcessor` and `AutoModelForImageTextToText`, confirm
vision tensors and processor files are present, and run text and real-image inference. Record
checksums for the native checkpoint and export. No such veRL checkpoint exists yet, so resume,
export, and reload have not been performed.

## Actor micro-batch padding

At the pin above, `main_ppo.py` uses `AgentLoopManagerTQ` by default. It queues the real
prompt and response tokens together, without fixed-width padding. Both old log-prob inference
and actor updates use `ActorRolloutRefWorker` in `engine_workers.py`. With
`use_remove_padding=False`, `FSDPEngineWithLMHead.prepare_model_inputs` in
`verl/workers/engine/fsdp/transformer_impl.py` converts the jagged input to a dense,
right-padded tensor sized to the longest sequence in that micro-batch. It carries mRoPE
positions on the same token axis. Micro-batch size one therefore has no sequence padding.
The engine repacks valid outputs, and `response_from_nested` selects the response-token
scores for the trainer. No setup patch is needed for this pin.

Run the CPU comparison against a fixed-width, left/right-padded baseline:

```sh
HF_HUB_OFFLINE=1 runs/v2-smoke/venv/bin/python scripts/v2/check_actor_padding.py runs/v2-smoke/hf
```

The comparison uses a random fp32 Qwen3.5 text model with linear and full attention and
four-axis position IDs. It checks response log-probs and times forward plus backward
for micro-batches of one and two. It exercises the model's input layouts without Ray,
FSDP, vision inputs, or CUDA.
