# v2pilot1 regression diagnosis

MiniWoB step 10 lost all nine baseline successes. Step 20 retained two of the
nine and solved none of the 30 baseline failures. These are paired results for
the same 39 task and seed combinations. Truncated episodes rose from 19/39 at
base to 38/39 at step 10 and 36/39 at step 20. This is a small, clustered
held-out sample. The lower invalid-action rate coincided with longer episodes
and fewer successes.

## Verified failure modes

**Partial GRPO groups.** The [training log](../../runs/v2pilot1/train_v2pilot1.log)
at step 19 reports minimum, mean, and maximum reward 1.0, identical advantages
of approximately 0.999999, and gradient norm 15.44. Centered GRPO gives zero
advantage to a complete, constant-reward group. The pinned veRL implementation
gives singleton groups a baseline of zero and a standard deviation of one.
Running that exact advantage function locally reproduced the step-19 value for
singleton groups and zero for a complete all-ones group. The run logged
`503 pool_exhausted` and `503 infra_error`, and the pinned replay buffer can
materialize surviving sessions of a failed group. The pilot did not dump
individual rollout groups, so the exact membership of the step-19 batch is
unavailable. The new sampler checks that all eight sessions survive per
prompt, verifies stored prompt IDs, and logs the number of groups with varied
rewards. The lease client now waits for a slot when the pool explicitly
reports exhaustion.

**Initial image tokenization.** The loop rendered a chat message with the
initial screenshot but omitted `images=` from veRL's initial tokenizer
call. With the actual veRL source pin and Transformers 5.16.1 from the pilot,
a 332 × 214 screenshot produced one image placeholder before the fix and the
expected 70 after it. The discrepancy of 69 positions matches the logged
multimodal position-ID shape error of 1001 versus 932. A 498 × 321 screenshot
similarly expanded from one to 160 after the fix. This reproduction uses the
Qwen processor and pinned token builder on CPU. The vLLM and actor update
path still needs a fresh CUDA smoke.

**WebShop behavior and isolation.** The base spent 130/130 decisions focusing
the search box. Each trained checkpoint submitted 13 searches, then made 117
`fill` calls rejected after parsing. The usual failure was filling a product
link with its product ID. The WebShop adapter only supports `fill` on a
searchbox. The old training worker also derived the backend session ID from
the goal and seed shared by a GRPO group. WebShop stores terminal state and
reward by that ID. The new worker and evaluator use fresh session IDs for
every rollout and hide those IDs from model-facing URLs.

## Prompt probe and experiment order

An experimental role-specific WebShop prompt was tried offline on five
synthetic validation goals with greedy MLX inference. Step 20 obtained two
partial scores (0.75 and 0.60) with the candidate and zero reward with the
generic prompt. The base earned zero reward with both, and the candidate led
to 50/50 invalid replies for the base. These were small development probes.
The experiment left the default prompt unchanged. Local traces are in
[webshop_prompt_final.jsonl](../../runs/v2-diagnosis/webshop_prompt_final.jsonl).

Before attributing the full regression to the optimizer or changing the
curriculum, start a fresh canary from the original checkpoint. Run one
text-only and one multimodal update with complete groups and measurable
reward variation. Compare rollout versus actor log probabilities on the
same trajectory and verify checkpoint reload. Evaluate base and the early
checkpoints on identical fixed tasks and inference settings. Keep the
reported MiniWoB test split out of curriculum selection. If updates are
healthy and WebShop groups still seldom vary, use a small run with more
informative groups and compare against the same baseline before increasing
the run length.

## Related work

- [DAPO](https://arxiv.org/abs/2503.14476) motivates filtering constant-reward
  groups. A valid constant group contributes zero outcome advantage.
- [GiGPO](https://arxiv.org/abs/2505.10978) studies delayed reward and per-step
  credit assignment on multistep agents, including WebShop.
- [Diagnosing Training Inference Mismatch](https://arxiv.org/abs/2605.14220)
  isolates log-probability differences between rollout and training engines.
  The pilot logged such differences, but their causal role here is open.
