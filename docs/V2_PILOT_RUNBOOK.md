# v2 GRPO pilot runbook (Qwen3.5-0.8B, BrowserGym, AXTree ± on-demand screenshot)

Status 2026-12-05: the launcher has run real pilots through v2pilot8 (see docs/DIARY.md). The owner's
approval is still the gate before any GPU spend. The pre-launch gate status and offer snapshot of 2026-11-24
are in [archive/V2_PILOT_RUNBOOK_prelaunch_2026-11-24.md](archive/V2_PILOT_RUNBOOK_prelaunch_2026-11-24.md).

Inputs: `docs/SPEC_V2.md` (owner decisions on top), `docs/archive/V2_TRAINER_PREFLIGHT.md`, `src/tiny_eyes/train/v2_agent_loop.py`,
`scripts/v2/vast_pilot.sh`, `scripts/v2/make_dataset.py`, `scripts/vast/setup.sh`, `docs/DIARY.md`.

---

## 1. Pilot configuration (two variants, one set of hyperparameters)

Shared (`configs/v2/pilot.env`, sourced by the GPU-box launcher and the Mac launcher):

`configs/v2/pilot.env` is the source of truth; every `PILOT_*` value there can be overridden from the caller's
environment. Key defaults (2026-12-05): `Qwen/Qwen3.5-0.8B` at a pinned revision and sha256, init `PILOT_INIT_MODEL`;
GRPO with 8 prompts x 8 rollouts = 64 trajectories per update, one optimizer step per update; 20 updates,
checkpoints every 5, validation every 10; low_var_kl to the init model `PILOT_KL_COEF=0.01`, grad clip 1.0;
lr 1e-6; temperature 0.8, top_p 0.95 (eval greedy); prompt <= 4096, response <= 9216 tokens; thinking on
(512 thought + 48 action tokens), 12 turns; optimizer offload off; rollout logprobs on; empty-reply penalty
0.05 with an empty-streak stop at 2; invalid penalty 0; budget guard $4 / 8 h. Read the file for the rest.

Variants (`configs/agent_loop_v2_{axtree,mm}.yaml`):

| Variant | `screenshot_policy` | `max_screenshots` | Prompt | Behaviour |
|---|---|---|---|---|
| **(a) axtree** (fallback) | `none` | 0 | the frozen v2 prompt **minus** the `get_screenshot()` sentence | a screenshot request is rejected as an invalid action with feedback; no image can reach the model |
| **(b) mm** (multimodal, default) | `initial+on_demand` | 4, initial included | the frozen v2 prompt, with one sentence saying that the first message carries a screenshot (`SYSTEM_INITIAL`) | **one screenshot is attached to the first observation of every episode** (automatic); later pixels only after the policy's own `get_screenshot()`; ≤ 4 per episode in total |

Owner decision 24/11 evening (SPEC_V2, top, item 6): *initial screenshot + on demand*. The evidence is [image action probe](https://github.com/AntonioSabbatellaUni/tiny-eyes-rl/blob/3181e571ce304f011034f60ba21180dd3a09aa5e/results/v2/2026-11-24_image_action_probe.md) (screenshot + AXTree 12/15, AXTree only 10/15). The policy `on_demand` (the earlier mm default, `optional` is still accepted) and `none` stay available. Legacy names still work: `off` = `none`, `optional` = `on_demand`. The `none` value needs no quotes in YAML; a bare `off` would parse as boolean `false`, which is why the legacy name is aliased and not used.

Mechanics of the initial screenshot (`src/tiny_eyes/train/v2_agent_loop.py`): the loop asks the env for one screenshot right after `reset`, before any model call. The image is the first user message (image, then text), is kept in the context for the whole episode, is counted in `screenshots_delivered` and `screenshot_requests`, and is reported as `initial_screenshot: true`. It is part of the prompt tokens, never of the response mask. If the env cannot return the image, the episode fails as an infra error, not as a zero reward.

The two variants differ only in the screenshot contract. Same tasks, seeds, budget, sampling and verifier (SPEC §8).

Task split (`manifests/v2_miniwob_tasks.json`, unchanged):
- train: click-button, enter-text, login-user
- validation: form-sequence, click-dialog
- test: 13 families. The loop and the env client refuse them (`guard_task`), so they cannot reach training by a bad dataset.

---

## 2. Env: local workers or a remote pool, behind one flag

`src/tiny_eyes/train/v2_env.py` (no verl imports). Both transports return the same message shapes to the loop.

| Mode | Selected by | What runs | Limits |
|---|---|---|---|
| local (default) | `TINY_EYES_V2_ENV_PYTHON` (box: `/venv/env/bin/python`) or Docker `TINY_EYES_V2_DOCKER_IMAGE` | one BrowserGym worker process per trajectory | `TINY_EYES_V2_MAX_LOCAL_ENVS` (default 4): each worker is a Chromium, so this bounds pids and RAM (v1 hit the pids cap) |
| remote (flag) | `TINY_EYES_V2_ENV_URL` (+ `TINY_EYES_V2_ENV_TOKEN`, the pool's bearer token) | the env pool `tiny_eyes.v2_env_server` (other workstream, 2019 Mac), reached through a tunnel | pool `--ttl-s` (default 300 s) must exceed the longest gap between calls |

`TINY_EYES_V2_SCREENSHOT_SOM` (default `1`): every screenshot sent to the policy (pool, local worker, demo) gets set-of-marks,
the BIDs of the visible clickable elements shown in the tree drawn as thin boxes with labels just outside them; `0` sends raw pixels.

Remote protocol: the pool's own lease protocol, not a second one. `POST /leases`, then `/leases/<id>/reset`, `/step`, `/screenshot`, `/release`, with `request_id` on every mutation and `obs_version` checks. Errors map as follows:
- `action_error` (200 with `error`): an action-error message. The episode goes on.
- `infra_error` (503), a 4xx, or a timeout: `EnvError`. The trajectory fails as infra. It is **not** a zero reward, and mutations are never retried blindly.
- A step that hits the step budget returns `[action_error?, result]` with `truncated`. The loop stops with the native reward.
- Release returns no reward, so the client keeps the last native reward and terminal flags.

Tunnel (operator step, not done by the launcher): the pool binds to loopback on the 2019 Mac, and a reverse SSH tunnel makes it reachable from the GPU box's `127.0.0.1`. Pass that URL with `--env-url`. Pass the token only through the environment: it goes to the box in a 600-mode env file over ssh stdin, never on a command line, and it is never printed.

Verified: the remote client against the real pool server with a fake browser (contract, action errors, screenshots, budget, no retry on 5xx, token refusal, lease release, reserved-task refusal), and the whole loop end-to-end over HTTP (`test_loop_runs_end_to_end_against_the_real_env_pool`).

---

## 3. The one-command launcher

### 3.1 Usage

The HF write token is read from the environment at launch (section 3.5). It is never in a file of this repo.

```sh
# read-only offer search (no instance touched; key read from ~/.config/vastai/vast_api_key, never printed)
python3 scripts/v2/vast_offers.py --top 5

# dry run: prints every step, calls no API, opens no ssh, creates no file
scripts/v2/vast_pilot.sh --dry-run --variant mm --instance <ID>

# the real run, only after approval, on an instance the owner has already rented
scripts/v2/vast_pilot.sh --instance <ID> --variant axtree --run v2pilot-axtree-1   # env URL defaults to http://127.0.0.1:19201 (PILOT_ENV_PORT), the box end of tunnel_box.sh's forward to the Mac pool
# 1-update smoke (G7 gate) before the 20-update pilot:
scripts/v2/vast_pilot.sh --instance <ID> --variant mm --run v2smoke-mm --stages smoke
```

The launcher **never rents or creates** an instance. When renting by hand from template `765def108d6d702f27625462802fd6f6`, pin `"image":"vastai/vllm:hy4-cuda-13.2"` (Python 3.12, vLLM 0.23.1rc): the template now defaults to `ergo-cuda-13.2` (Python 3.14), which `scripts/vast/setup.sh` rejects. It starts a stopped instance only if asked to through the API, and it pauses (stops; it never destroys) only after verified checkpoints. `PILOT_*` variables in the caller's environment override `pilot.env` (used for the smoke).

### 3.2 Steps (as printed by `--dry-run`)

1. **Preflight, local, read-only.** Tools present, key file present (contents never read), configs present, local checkpoint sha256 equals the pin. With HF transfer: `huggingface_hub` importable on this Mac, the repo name is not a placeholder, and `TINY_EYES_HF_WRITE_TOKEN` is set (presence only). Writes `runs/<run>/manifest.json`: git HEAD, count of uncommitted paths, sha256 of the configs, the transfer helper and the launcher, variant, instance, budget, transfer mode and HF repo name.
2. **Instance.** Reads status. Starts it only if stopped (`PUT state=running`), then waits up to 20 min.
3. **Keep-alive and watchdog.** `echo <minutes> > /workspace/KEEP_ALIVE` on the box (the expected job time; an empty file lasts 20 min, then the 5-minute idle pause re-arms), then the idle watchdog with `HARD_STOP_HOURS=8`. The keep-alive keeps the box up for the whole run and pull. The hard stop is the cost guard even if the launcher dies. The trap removes the keep-alive on any exit, so an idle box can still be stopped.
4. **Sync** the repo to `/workspace/tiny-eyes-rl` (no `runs/`, `results/`, venvs or weights).
5. **Setup once** (`scripts/vast/setup.sh`: veRL pinned at `453954b3…`, Playwright, the env venv). Then checks that `vllm` in `/venv/main` is the template build **0.23.1rc** (enforced by `vast_pilot.sh`; the header comment of `scripts/vast/setup.sh` still says 0.32). The Modal demo/eval image pins `vllm==0.32.0` (`scripts/v2/modal_demo.py`) and that veRL imports. With HF transfer it also installs `hf_transfer` on the box (optional; without it the HF copies still work, only slower).
6. **Stage** Qwen3.5-0.8B at the pinned revision. The box's sha256 must equal the pin.
7. **Dataset** (`make_dataset.py`).
8. **Start** the pilot under `nohup` on the box. The exit code goes to `/workspace/logs/<run>.exit`. The env file has the env-worker python, the env URL (if any), the token (if any) and any `PILOT_*` overrides. The HF write token goes to its own file, `/workspace/secrets/hf_write_token` (mode 600), over ssh stdin, not into the env file, so the training process does not see it.
9. **Monitor** every 2 min. Each round runs `pull_pilot.sh`: each finished `global_step_N` gets an HF export (and a native copy: weights + AdamW state), each pushed by the box to a private HF repo, branch `step<N>`, downloaded here and sha256-verified before `.ok`. Any HF failure falls back to rsync for that copy. Copies land in `runs/weights/native_<run>_stepN/` and `runs/weights/hf_<run>_stepN/`.
10. **Final pull and reload check** of the last export: `check_hf_export.py` loads the export, checks vision tensors and processor files, and runs text and image forward passes with finite logits. The box's write token is removed right after the final pull (and on any launcher exit).
11. **Pause** only if training exited 0, every copy verified and the reload check passed. Otherwise the box stays up for inspection, and the hard stop bounds the cost.

### 3.5 Checkpoint transfer through the Hugging Face Hub (owner decision 24/11 evening)

Why: the v1 pulls ran at 0.7–1 MB/s over rsync, so the tail after training took hours (archived §6.2). The box now uploads each finished copy to a private HF model repo, and this Mac downloads it. rsync stays as the fallback.

**A WRITE token is required.** The local Hugging Face token in this workspace is **read-only**: it can download, but it cannot create a repo or upload. Create a fine-grained token for the account that owns the pilot repos, with write access only to `<hf-user>/tiny-eyes-v2-*`, and export it only for the launch:

```sh
export TINY_EYES_HF_WRITE_TOKEN="$(cat ~/.config/tiny-eyes/hf_write_token)"   # kept outside the repo
scripts/v2/vast_pilot.sh --instance <ID> --variant mm --run v2pilot-mm-1 --env-url <URL>
```

- The token is never in git, never on a command line, never printed. The launcher copies it to `/workspace/secrets/hf_write_token` on the box (mode 600, over ssh stdin). The box reads it only in the push step (`scripts/v2/hf_checkpoint.py push --token-file`), never in the training environment. It is removed after the final pull and on any launcher exit.
- **Revoke the token** in the HF settings after the run. The launcher cannot do that for you.
- The dry-run and the preflight report only whether the variable is set, never its value.

**Repos and branches.** `PILOT_HF_REPO` in `configs/v2/pilot.env` (default `<hf-user>/tiny-eyes-v2-{run}`, `{run}` = run name; the placeholder is refused by a real launch, so set it to your namespace first). Each repo is **private**: created private on the first push, and an existing repo that is not private is refused before any upload. Each saved step is one branch: `step10`, `step20`. The branch holds the folder exactly as the box hashed it (`SHA256SUMS` included).

**Verification.** The box hashes its files (`SHA256SUMS`) before the push, and `hf_checkpoint.py push` checks them again before uploading. This Mac downloads the branch with `snapshot_download` using the local **read** token (it can read the private repos of the same account), then checks every listed file by sha256. The `.ok` marker is written only after a match.

**Native checkpoints (off by default).** `PILOT_HF_NATIVE=1` also pushes the native copy (weights + AdamW state) to `<PILOT_HF_REPO>-native`, branch `step<N>`.

**Sizes** (estimates from archived §6.2 and §8.7, not measured on HF):

| Copy | Size | 20-update pilot, two steps (10 and 20, the evaluated ones; the box saves every 5) |
|---|---|---|
| HF export (`hf_<run>_stepN`) | ≈ 1.7 GB | ≈ 3.4 GB |
| Native (`native_<run>_stepN`, weights + AdamW) | ≈ 11 GB | ≈ 22 GB, only with `PILOT_HF_NATIVE=1` |

Check the private storage limit of the HF account before you set `PILOT_HF_NATIVE=1`. This repo does not know that limit.

**Fallback.** `PILOT_CHECKPOINT_TRANSFER=rsync` moves every copy over rsync (the previous path). Without it, any HF failure of one copy is printed and that copy is retried over rsync at once.

**Mac prerequisites.** The launcher uses `M5_PY` (default `runs/v2-smoke/venv/bin/python`) to check its Python entry points and import `huggingface_hub`. The env-pool forward and the WebShop forwards for the selected stages must be active before launch. The launcher checks them before resuming the box.

### 3.3 What it does not do

- It never restarts a run. Re-running with the same name would start a second training on it.
- It cannot survive a SIGKILL of the Mac. Then the keep-alive stays, the hard stop still fires after 8 h, and an idle box is stopped by the watchdog. The write token is then still on the box: revoke it.
- The 16k sequence assumes the rollout engine's memory behaves as in v1. §5 says what to measure first.

### 3.4 Reload and export check

`scripts/v2/check_hf_export.py <export_dir>` runs on the box after training and prints one JSON line. It checks: `config.json`, `preprocessor_config.json` and `tokenizer.json` present; more than 0 vision tensors (the safetensors keys); text and text+image forward passes with finite logits; a short greedy text generation. Exit code 1 on any failure. Runs on the box after each pilot.

---

## 4. Local correctness checks (no CUDA, no verl)

Tests: `tests/test_v2_loop.py`, `tests/test_v2_env.py`, `tests/test_v2_pilot.py`, helpers in `tests/v2_fakes.py`. The loop runs against a verl stand-in whose CT helpers keep the pinned contract: sampled tokens get mask 1, everything appended gets mask 0. This checks **our** bookkeeping, not verl's. The pinned verl loop check (`runs/v2-smoke/review_loop.py`) still needs the pinned source at `/tmp/verl-v2-src` and the processor.

| Requirement | Test(s) | What is asserted |
|---|---|---|
| Response mask covers only sampled tokens (no observation or image tokens) | `test_mask_covers_only_sampled_tokens`, `test_loop_runs_end_to_end_against_the_real_env_pool` | trained tokens == exactly the generated ids; no image pad id in the trained tokens |
| Native reward propagated | `test_native_reward_propagates_from_terminal_result`, `test_stop_without_success_is_native_zero`, `test_worker_error_is_an_infra_failure_not_a_zero_reward`, `test_remote_*` | reward 1.0 from the env's result; 0.0 from a native stop; a worker error raises instead of scoring 0 |
| logprob length == mask length | `test_logprob_length_equals_mask_length` | same length for ids, mask and logprobs; sampled logprobs only on mask-1 positions |
| Screenshot tokens only after `get_screenshot()` | `test_screenshot_pixels_reach_the_model_only_after_the_request`, `test_no_screenshot_tokens_without_a_request`, `test_screenshot_request_is_rejected_when_policy_is_off`, `test_screenshot_budget_is_enforced_with_feedback` | model images per call `[0,0,1]`; one screenshot per request; 0 images when off; budget enforced with feedback |
| Context overflow never crashes or truncates an image | `test_context_overflow_stops_cleanly_instead_of_crashing` | reverted to the last complete step, native stop |
| AXTree prompt never names the tool | `test_axtree_prompt_never_advertises_the_screenshot_tool`, `test_policy_gets_the_variant_system_prompt` | no `get_screenshot` in variant (a) |
| Reserved test tasks refused | `test_guard_refuses_reserved_test_tasks`, `test_remote_refuses_reserved_test_task_before_any_request` | refused before any request |
| Launcher safety | `test_launcher_dry_run_prints_every_step_and_touches_nothing` | 11 steps printed; no API key or token in output; stubs for curl/ssh/rsync never called |
| Initial screenshot (owner decision 24/11 evening) | `test_initial_screenshot_is_in_the_first_prompt_and_never_trained`, `test_initial_screenshot_counts_against_the_budget`, `test_failed_initial_screenshot_is_an_infra_error_not_a_zero`, `test_initial_policy_end_to_end_against_the_real_env_pool` | image tokens in the first prompt only; never in the mask; budget includes the initial one; a failed screenshot is an infra error |
| HF checkpoint transfer | `tests/test_v2_hf_checkpoint.py`, `test_pull_falls_back_to_rsync_when_the_hf_push_fails`, `test_pull_with_rsync_transfer_never_touches_hf` | sha256 checked before upload and after download; private repo only; token only from its file; the rsync fallback runs when HF fails |

Mutation check: breaking the context-mask rule (observations marked trainable) or adding screenshot pixels to the trainable tokens makes **4 tests fail**. The file was restored afterwards.

Not covered locally: the veRL side (CT with real processors, `image_grid_thw`, vLLM `image_data`), rollout logprobs from vLLM, the GPU update, and the screenshot token count with the pool's real viewport (the tests use 160 tokens per image, which is the smoke measurement at 640×1536; the pool screenshot is 332×214 CSS px, so the real count will differ and must be measured).

---

## 5. Memory estimate (ANALYTIC, not measured)

Source: `scripts/v2/memory_estimate.py` (shape from `runs/v2-smoke/hf/config.json`: hidden 1024, 24 layers, 6 full-attention, vocab 248 320, 2 KV heads, head dim 256; 0.8 B parameters).

Assumptions (all labelled estimates): fp32 master weights + fp32 grads + bf16 compute copy; AdamW m and v in fp32 (offload moves them to CPU); gradient-checkpointed layer inputs; one recomputed layer; logits in bf16 + fp32 upcast; 1 GB overhead. Calibration: the model gives ≈17.6 GB for 8k on-GPU optimizer with chunked logits. v1 observed about 19.6 GB for the trainer at roughly 4–5k-token sequences. That is the same order of magnitude, not a calibration. vLLM at `gpu_memory_utilization=0.45`. Fit threshold: 92% of VRAM.

```
ESTIMATE (analytic, not measured). Qwen3.5-0.8B full FT, 1 GPU, colocated vLLM at 0.45.
trainer peak = one update step alone. 'co-res' = vLLM still holding 0.45 x VRAM (if it is
not released during the update). fit = peak <= 92% of VRAM. 'full' logits = all tokens at
once (the v1 OOM case); 'chunked' = 1024 rows at a time.

  seq    optim   logits |    peak |  24GB  48GB |  co-res 24GB  fit |  co-res 48GB  fit
   8k  offload  chunked |   11.2G |   yes   yes |        22.0G  yes |        32.8G  yes
   8k  offload     full |   21.9G |   yes   yes |        32.7G   NO |        43.5G  yes
   8k   on-GPU  chunked |   17.6G |   yes   yes |        28.4G   NO |        39.2G  yes
   8k   on-GPU     full |   28.3G |    NO   yes |        39.1G   NO |        49.9G   NO
  16k  offload  chunked |   11.8G |   yes   yes |        22.6G   NO |        33.4G  yes
  16k  offload     full |   34.7G |    NO   yes |        45.5G   NO |        56.3G   NO
  16k   on-GPU  chunked |   18.2G |   yes   yes |        29.0G   NO |        39.8G  yes
  16k   on-GPU     full |   41.1G |    NO   yes |        51.9G   NO |        62.7G   NO
  32k  offload  chunked |   13.1G |   yes   yes |        23.9G   NO |        34.7G  yes
  32k  offload     full |   60.4G |    NO    NO |        71.2G   NO |        82.0G   NO
  32k   on-GPU  chunked |   19.5G |   yes   yes |        30.3G   NO |        41.1G  yes
  32k   on-GPU     full |   66.8G |    NO    NO |        77.6G   NO |        88.4G   NO

rollout phase (vLLM reserved + trainer fp32 weights resident):
  24 GB: 15.0 GB reserved; vLLM KV capacity ~627k tokens (12 KB/token; 32 trajectories x 16k would need 512k)
  48 GB: 25.8 GB reserved; vLLM KV capacity ~1506k tokens (12 KB/token; 32 trajectories x 16k would need 512k)
```

Reading:
- **Always use optimizer offload and chunked logits.** Full logits fail on 24 GB from 16k up, and at 32k on both cards. The on-GPU optimizer with full logits already fails on 24 GB at 8k. That is the v1 OOM, reproduced by the row "8k on-GPU full = 28.3 GB > 24 GB".
- **24 GB works for the trainer alone** (11–13 GB at 8k–32k with offload and chunking). It **does not** fit a 16k update if vLLM still holds 0.45 × 24 = 10.8 GB during the update (22.6 GB > 22.1 GB). Options: confirm that veRL releases the rollout engine during the update (vLLM sleep); or drop `gpu_memory_utilization` to 0.30 (7.2 GB; KV ≈ 340k tokens, which limits concurrency); or use 48 GB.
- **48 GB fits every offload + chunked row**, including 32k co-resident (34.7 GB).
- Attention: this assumes memory-efficient SDPA. If the math kernel is used (it materialises T² scores), 16k and 32k blow up, which is the first thing the smoke must check.

**Measure on the first update, and only then trust any row:** `torch.cuda.max_memory_allocated()` for the trainer, `nvidia-smi` peak during update and rollout, sequence length distribution, and whether vLLM memory drops during the update.

---

## 6. Budget

For the current time and cost estimate run the launcher with `--dry-run`: it prints the per-stage hours
(`PILOT_EST_HOURS_*`) and the cost at the instance's price (`PILOT_REF_USD_PER_HOUR` in a dry run). Use
`python3 scripts/v2/vast_offers.py --top 5` for live offers. The 2026-11-24 snapshot is archived.

---

## 7. Operating rules (from SPEC §12) and stop conditions

Run order: G7 smoke (1 update, mm variant, then axtree) → 10 updates → eval → decide → 20 updates. Stop and report if any of these happen:
- repeated OOM, or a memory peak above 92% of VRAM
- image reaches the model without a `get_screenshot()` request (leakage)
- `mask` ≠ sampled ids, or logprob length ≠ mask length
- an infra error counted as a reward
- a test-split task reached training
- validation regression in the paired evaluation, or no useful signal after 20 updates

Report per checkpoint: train and validation score per environment, screenshot requests, truncation, invalid actions, infra failures, timing, GPU and CPU telemetry, and the group-variance statistics (mixed-group fraction).

---

## 8. Open risks and decisions

**Decisions for the owner**
1. **Thinking.** `PILOT_ENABLE_THINKING` defaults to true (since v2pilot3). The v2 loop reuses v1's 512-token thought budget, forced-close mask, and separate 48-token action segment; `PILOT_ENABLE_THINKING=false` keeps the legacy action-only path. Caps: prompt 4096, response 9216 tokens (`PILOT_MAX_PROMPT_LEN`, `PILOT_MAX_RESPONSE_LEN`); dynamic token-budgeted batches at 13312 tokens.

With thinking enabled, Qwen3.5 opens each generated assistant turn with `<think>\n` and re-renders earlier assistant turns with their thought blocks. veRL Continuous Token appends sampled token IDs as generated and suffix-merges later environment context; the loop retains the complete thought/action message so the training response remains the exact token stream, even if rendered history differs.
2. **GPU choice** (archived §6.1): 48 GB A6000 for the first run, recommended.
3. **Remote pool or local workers on the box.** Remote avoids the per-trajectory Chromium and the pids cap. Local is simpler but capped at 4 envs (`TINY_EYES_V2_MAX_LOCAL_ENVS`). The 2019 Mac pool has to be up and tunnelled. Both need approval for use of that machine (SPEC §0, "don't stop others' jobs").

**Technical risks**
1. **CUDA path.** v2pilot1-8 ran on Vast with this launcher; the veRL image path (`ct_merge_context_msg`, `image_data`, processor grids) is exercised by those runs, not by a dedicated test.
2. **Rollout logprobs.** `calculate_log_probs=True` is new (v1 used False because the loop did not return logprobs). The loop now returns them when vLLM does. If veRL rejects them, set `PILOT_ROLLOUT_LOGPROBS=False`. The mask invariant still holds, and the mismatch metrics are lost.
3. **Vision weights train.** The pinned actor ignores `freeze_vision_tower` (preflight doc). The mm variant trains the vision encoder too, and the memory table counts all 0.8 B parameters. Freezing needs a tested path.
4. **Screenshot token count** with the pool's 332×214 viewport is unmeasured (§4). This changes the response budget only.
5. **Lease TTL** (300 s default on the pool): a slow generation between calls expires the lease and fails the episode as infra. Set `--ttl-s` on the pool.
6. **Pool contract** is the other workstream's file (`src/tiny_eyes/v2_env_server.py`). The client was written against it and tested against it. Any change there must keep the tests in `tests/test_v2_env.py` green.
7. **Pulls.** The native checkpoint is about 11 GB per step. At v1 speeds the tail takes hours. The pull runs during training, so only the final checkpoint is in the tail.
8. **Launcher real mode** has run v2pilot1-8 on Vast. After a launcher change, start with the 1-update smoke (`--stages smoke`) and watch the first 10 minutes.
9. **Uncommitted work.** The launcher syncs the working tree, not git HEAD. The manifest records `git_uncommitted_paths` so the run can be traced. Commit before the approval.
10. **Reload check** (`check_hf_export.py`) runs after each pilot. If it fails, the box stays up (§3.2 step 11).
11. **Initial screenshot in the first prompt.** Its image tokens count toward `PILOT_MAX_PROMPT_LEN` (4096; `filter_overlong_prompts=False`), so the prompt budget must include them. The number is unmeasured (§4). The pinned veRL `build_initial_tokens` with an image-bearing first message is **not** checked yet: `runs/v2-smoke/review_ct.py` covers the on-demand tool image only, and `/tmp/verl-v2-src` is not present on this Mac. Extend that check before the G7 smoke.
12. **Screenshot policy changed on 24/11 (evening).** The earlier screen results in `results/v2/miniwob_screen_*.jsonl` were made with on-demand screenshots only. They are not comparable with `initial+on_demand` runs.
13. **HF transfer, unmeasured.** Upload and download speed, the HF private storage limit, and the write token's scope are not tested against the real Hub. The stubs cover the fallback and the checks, not the network.

---

## 9. Commands (reference)

```sh
# tests: the README venv + `pytest -q` (as in CI) is the default; the env image (docker/env/Dockerfile) also works
.venv/bin/python -m pytest -q
docker run --rm -v "$PWD":/w -w /w tiny-eyes-env sh -c 'pip install -q pytest; PYTHONPATH=src python -m pytest -q tests'

# memory model and budget (read-only)
python3 scripts/v2/memory_estimate.py
python3 scripts/v2/vast_offers.py --top 5

# launcher: dry run, then the real run after approval
scripts/v2/vast_pilot.sh --dry-run --variant mm --instance <ID>
scripts/v2/vast_pilot.sh --instance <ID> --variant mm --run v2pilot-mm-1 --env-url <URL>

# GPU-box only, by hand (what the launcher runs)
PRINT_ONLY=1 NCPU=16 REPO=$PWD scripts/v2/run_grpo_pilot.sh mm check   # prints the exact hydra command
scripts/v2/run_grpo_pilot.sh mm v2pilot-mm-1                           # the training run
/venv/main/bin/python scripts/v2/check_hf_export.py /workspace/hf_v2pilot-mm-1_step20

# pulls (Mac side; the launcher calls it every round)
scripts/v2/pull_pilot.sh <host> <port> <run> runs/weights

# checksum check of a folder (SHA256SUMS in it), and the HF copy helper (push runs on the box)
python3 scripts/v2/hf_checkpoint.py verify --folder runs/weights/hf_<run>_step20
python3 scripts/v2/hf_checkpoint.py pull --repo-id <hf-user>/tiny-eyes-v2-<run> --revision step20 --dest runs/weights/hf_<run>_step20
```

Files added or changed for this work:

| File | Role |
|---|---|
| `src/tiny_eyes/train/v2_agent_loop.py` | verl loop: screenshot gating, budget, overflow, native stop, env through the transport |
| `src/tiny_eyes/train/v2_env.py` | local worker or remote pool client, one flag, test-split guard, local concurrency bound |
| `src/tiny_eyes/v2_prompt_variants.py` | AXTree prompt derived from the frozen prompt (guarded if it changes) |
| `configs/agent_loop_v2_{axtree,mm}.yaml`, `configs/v2/pilot.env` | the two variants and shared settings |
| `scripts/v2/run_grpo_pilot.sh` | box-side veRL command (`PRINT_ONLY=1` prints it) |
| `scripts/v2/vast_pilot.sh` | one-command launcher (Mac), dry-run mode |
| `scripts/v2/pull_pilot.sh` | native + HF checkpoint copies: HF Hub private repo by default, rsync fallback, sha256 on both ends |
| `scripts/v2/hf_checkpoint.py` | HF push (box, WRITE token from a file, private repos only) and pull + sha256 verify (Mac) |
| `scripts/v2/check_hf_export.py` | export reload check (box, GPU) |
| `scripts/v2/vast_offers.py` | read-only offer search and budget model |
| `scripts/v2/memory_estimate.py` | analytic memory model |
| `scripts/vast/idle_watchdog.sh` | `HARD_STOP_HOURS` budget guard (unset = unchanged v1 behaviour) |
| `tests/test_v2_loop.py`, `tests/test_v2_env.py`, `tests/test_v2_pilot.py`, `tests/v2_fakes.py` | the checks above |

## 10. Staged GPU sequence (smoke, baseline, screen, pilot, eval)

A real run needs the owner's explicit GPU approval (cap `PILOT_MAX_USD` / `PILOT_MAX_HOURS`).

### 10.1 Commands (one per stage; the real run is the same line without `--dry-run`)

```bash
# dry run of the whole sequence: prints every step and the cost estimate; calls no API, opens no ssh
scripts/v2/vast_pilot.sh --dry-run --variant mm --instance <ID> --run <RUN>

# one stage at a time, after approval (each prepares the box first: setup once, staged model, tunnel, watchdogs)
scripts/v2/vast_pilot.sh --instance <ID> --variant mm --run <RUN> --stages smoke        # 1 CUDA GRPO update
scripts/v2/vast_pilot.sh --instance <ID> --variant mm --run <RUN> --stages baseline     # frozen eval, original model
scripts/v2/vast_pilot.sh --instance <ID> --variant mm --run <RUN> --stages screen       # vLLM screen -> curriculum manifest
scripts/v2/vast_pilot.sh --instance <ID> --variant mm --run <RUN> --stages pilot        # 20 GRPO updates, ckpt 10 + 20 to HF
scripts/v2/vast_pilot.sh --instance <ID> --variant mm --run <RUN> --stages eval         # frozen eval step10, step20
# or the whole sequence: omit --stages (PILOT_STAGES = smoke,baseline,screen,pilot,eval)
```

Flags: `--curriculum PATH` (pilot without a screen in the same run), `--max-usd X`, `--max-hours H`,
`--skip-setup`, `--keep-up` (never pause). Stages always run in canonical order. An unknown stage is refused.

Result files: `results/v2/<RUN>/{base,step10,step20}/` and the table `results/v2/<date>_<RUN>_eval.md` (+ `.json`).

### 10.2 Tunnel design (chosen: M5 is the only hop)

```
2019 Mac tey-env-server :19201 --(ssh -L, tunnel_mac2019.sh)--> M5 127.0.0.1:19201
M5 127.0.0.1:19201 --(ssh -R, tunnel_box.sh)--> box 127.0.0.1:19201   (MiniWoB env pool, bearer token)
box 127.0.0.1:8000 (vLLM) --(ssh -L)--> M5 127.0.0.1:18000             (M5-side suites: WebShop, WebArena, day-to-day)
```

Why this one: the M5 already holds the keys to the Mac (tunnel_mac2019.sh) and to the box (the launcher), so no
new key or route is created. The Mac has no route to the box; the box has no route to the Mac. Every forward binds
127.0.0.1; `GatewayPorts` is not used. The env token still gates the pool. Limits: the M5 must stay awake (the
launcher runs `caffeinate -dims` and the tunnel drops if the M5 sleeps); WebShop/WebArena/day-to-day run on the
M5 because their evaluator and browser venvs live there (`runs/v2-smoke/venv`, `runs/v2-wa/venv`).
The M5 forwards for WebArena (Mac 7780) and WebShop synthetic (Mac 3301 -> M5 3311) are made only when the M5
port is free; their Mac-side listeners are assumed, not verified here.

**`PILOT_ENV_HOST=box`** (configs/v2/pilot.env; default `mac2019`): no Mac in the training path. After setup the
launcher provisions WebShop Small once in `/venv/webshop` (`scripts/v2/setup_box_webshop_venv.sh`, pinned like
`docker/env/Dockerfile.webshop-small`, marker `/workspace/.webshop_ok`), then `scripts/v2/box_env_services.sh start`
runs the env pool (8 workers x 8 contexts, `ENV_WORKERS`/`ENV_CONTEXTS`) on box 127.0.0.1:19201 and 3 WebShop
replicas on 127.0.0.1:3301-3303 (nohup, pid files in `/workspace/env-services`). A pool token is generated on the
box into the 600-mode run env file unless `TINY_EYES_V2_ENV_TOKEN` is given. `tunnel_box.sh` (ENV_HOST=box) then
carries only the vLLM forward and M5 3311 -> box 3301 for the WebShop screen; the services stop at teardown.
Opt-in M5 eval suites (`PILOT_EVAL_M5_SUITES`, ports 3310/7780) still need the Mac tunnel (`tunnel_mac2019.sh up`).

### 10.3 Budget guard and watchdogs

- Estimate before any spend: the sum of `PILOT_EST_HOURS_*` (configs/v2/pilot.env, PROPOSALS) x the instance's
  `dph_total`. A real run refuses when the estimate is over `PILOT_MAX_USD` (4) or `PILOT_MAX_HOURS` (8).
- `scripts/vast/budget_guard.sh` stops (pauses) the box at spend >= cap (elapsed h x dph_total) or at 8 h.
  Storage is not in `dph_total`: check the console disk line.
- `scripts/vast/idle_watchdog.sh` pauses a box idle for 5 min (GPU < 5 %, CPU < 50 %, no unexpired KEEP_ALIVE) and hard-stops at 8 h. Work started outside the pilot
  that stays GPU- and CPU-light (setup, model downloads) needs a timed lease first: `echo 45 > /workspace/KEEP_ALIVE`.
- Pause happens at the end only when every selected stage passed (`--keep-up` never pauses). After a failure the
  two watchdogs keep the box within the caps.

**Cost:** run `--dry-run` for the current estimate; a full sequence over `PILOT_MAX_USD`/`PILOT_MAX_HOURS` is refused. Run stages separately or raise the cap knowingly (`--max-usd`).

### 10.4 Screening, curriculum and frozen eval

- Run `scripts/v2/vast_pilot.sh --instance <ID> --variant axtree --run <RUN> --stages screen` to
  screen 25 MiniWoB families (seeds 42 and 43, 8 samples each) and 52 synthetic WebShop goals (8 samples
  each). The stage runs the curriculum builder automatically. MiniWoB screening uses the launcher's
  initial+on-demand screenshot policy. WebArena remains eval-only.
- WebShop candidates come from the existing synthetic train split, one goal per ASIN, with categories
  inferred from the goal instructions: 26 apparel/footwear, 15 home/lighting, 6 personal care,
  4 electronics, and 1 grocery. The list interleaves categories and covers color, size, style, and
  flavor constraints. All held-out splits are preserved.
- The screen serves the GRPO init model (`PILOT_INIT_MODEL`), so the curriculum is selected for the model
  that is trained next. MiniWoB (box, 32 parallel) and WebShop (M5, `PILOT_SCREEN_WEBSHOP_CONCURRENCY`
  parallel) run at the same time. Estimate ~0.6 h; actual runtime is unmeasured.
- `scripts/v2/curriculum_manifest.py`: a group is a prompt's rollouts (MiniWoB: task x seed; WebShop: goal).
  A task with no mixed group is dropped (no reward variance); `--max-success` (`PILOT_SCREEN_MAX_SUCCESS=0.9`)
  drops near-solved MiniWoB families. Target mixture MiniWoB 50 / WebShop 50 / WebArena 0 (`PILOT_MIX_*`;
  WebArena stays eval-only). `--reweight MANIFEST --trajectories ...` reweights an existing manifest from
  training trajectories without a new screen (v2pilot8: `manifests/v2_curriculum_v2pilot8.json`). Dataset rows
  carry `env_type` and `split`; WebShop accepts only manifest train goals. `PILOT_PERFECT_BONUS`
  (-> `TINY_EYES_V2_PERFECT_BONUS`, default 0; v2pilot8 used 0.5) adds a train-only bonus for a perfect
  WebShop purchase. Human goals on :3300 and validation/generalization goals are excluded from training.
- Frozen eval, greedy (temperature 0), frozen prompt and parser (`tiny_eyes.v2_policy`), the same screenshot policy:
  MiniWoB test (13 families x 8 seeds, seeds from 200000: disjoint from train and validation), WebShop held-out
  (13 human goals, `test` split: never trained), WebArena eval subset (first 40 of 104 eval_only tasks), day-to-day
  test split (10 tasks).
- Table (`scripts/v2/eval_table.py`): success (completed/episodes), invalid replies per completed episode, generated
  tokens per completed episode, wall-clock s per completed episode. "Completed" = an outcome without an
  infrastructure error (WebArena: a native score exists; day-to-day: not runner-error or site-blocked).
  Not recorded by a suite = n/a, never 0.
- Mac/M5-side suites during a paid eval are opt-in: `PILOT_EVAL_M5_SUITES=0` (default, box suites only),
  `webshop`, or `1` (WebShop + WebArena + day-to-day).
- Native checkpoints (weights + AdamW, ~11 GB per step) are not copied by default: `PILOT_HF_NATIVE=1` pushes
  them to `<repo>-native` from the box, `PILOT_COPY_NATIVE=1` copies them over rsync without HF.
- Action format: `TINY_EYES_ACTION_FORMAT=tools` (default `text`) in the caller's environment is forwarded to the
  box with the `PILOT_*` overrides and switches training and eval to native Qwen tool calls (shared
  `tool_contract`, see SPEC_V2 §4.4).
- vLLM (`scripts/v2/box_vllm.sh`): loopback only; `eos_token_id` is set to `<|endoftext|>` and `<|im_end|>` from the
  model's tokenizer (the checkpoint's config only lists `<|endoftext|>`, so generation would not stop).
  The client takes token counts from `usage` for single-choice vLLM replies (`v2_model_client.py`).

### 10.5 Open risks (not resolved by this change)

1. **Live runs.** The staged sequence (box vLLM with `--override-generation-config` and `--limit-mm-per-prompt`, the
   remote env through the reverse tunnel, the CUDA smoke) ran in v2pilot1-8; the mac2019 tunnel still drops (Broken pipe).
2. WebShop uses the synthetic service on Mac :3301; the env-server container must be able to reach its configured
   `TINY_EYES_V2_WEBSHOP_URL` before pilot launch. The separate 3311 SSH forward is for M5-side verification.
3. WebArena has 0 mixed groups (32 rollouts, 0 success) and is eval-only by policy: 15 % of the mixture is reallocated.
4. WebShop/WebArena/day-to-day screenshot policy: those rollout drivers are text-only, so initial+on_demand is not
   applied there; only MiniWoB screen/eval and day-to-day (`daytoday_bench.py`) pass the screenshot policy.
5. Check the full-sequence estimate against the cap with `--dry-run` (section 10.3).
6. The Mac side of the WebArena (7780) and WebShop synthetic (3301) forwards is assumed, not verified.
7. The watchdog edit for the dollar cap was refused by the shell safety check, so the cap lives in the separate
   `scripts/vast/budget_guard.sh`, which the launcher starts next to `idle_watchdog.sh`.

## 11. Environment host and training controls

The launcher uses the 2019 Mac for environments through `tunnel_box.sh`; its default
pool capacity is 64 leases (8 workers x 8 contexts, `env_service_mac2019.sh`). The Mac-side
services are managed with `scripts/v2/env_service_mac2019.sh` and tunneled with
`scripts/v2/tunnel_mac2019.sh`.

Training remains 8 prompts × 8 rollouts by default (`configs/v2/pilot.env`). `scripts/v2/run_grpo_pilot_box.sh` exposes `--max-parallel-trajectories N` (alias
`--agent-workers N`), `--ppo-micro-batch N`, `--static-bsz`,
`--ppo-max-token-len N`, and `--log-prob-max-token-len N`. Defaults are in `configs/v2/pilot.env`: optimizer offload off (A/B 2026-11-28), dynamic PPO and log-prob batches at
13312 tokens per GPU, prompt 4096 / response 9216 tokens. Disabling
offload now requires `--disable-optimizer-offload --token-budget-validated` plus explicit
PPO and log-prob token budgets, or `PILOT_ALLOW_OFFLOAD_FALSE=1` and
`PILOT_OFFLOAD_FALSE_TOKEN_BUDGET_VALIDATED=1` with both positive budgets set. Only use that
path after the token budget has been validated on the box. The batch-size controls do not
change 8 prompts × 8 rollouts; larger GRPO batches remain an explicit config change.

The 5-second GPU utilization logger is split into per-stage records under
`/workspace/logs/gpu_stages/` by `scripts/v2/gpu_stage_memory.py`; each stage JSON includes
peak memory, peak utilization, and its samples. These are nvidia-smi sampled peaks, so a
shorter spike between samples may not appear.

## 12. SFT data (teacher + self-distillation)

Successful train-split episodes in the student's exact chat format (tools mode, thinking on).
`scripts/v2/miniwob_screen.py` and `scripts/v2/webshop_rollouts.py` record the full conversation
(`messages` + `tools`) when `TINY_EYES_ACTION_FORMAT=tools`; GRPO trajectories already carry the rendered
`text`. Teacher rollouts (vLLM serving the teacher at `$TEACHER_URL`), full observation history as in training,
screenshot policy `initial+on_demand` as in RL (`PILOT_VARIANT=mm`; the records keep every screenshot the
teacher got as base64 PNG, set-of-marks labels included, and SFT trains on them), fresh seeds (not 42/43, nor 100000+ val/test/dev):

```bash
export TINY_EYES_ACTION_FORMAT=tools TINY_EYES_V2_OBS_HISTORY=full
python scripts/v2/miniwob_screen.py --model-url "$TEACHER_URL" --thinking true --screenshot-policy initial+on_demand \
  --tasks $(python scripts/v2/suite_args.py miniwob-screen | tr , ' ') --seeds $(seq 1000 1003) --group-size 4 \
  --env-url "$ENV_URL" --concurrency 8 --output runs/sft/teacher_miniwob.jsonl
python scripts/v2/webshop_rollouts.py --model-url "$TEACHER_URL" --thinking true --split train --samples 4 \
  --concurrency 8 --out runs/sft/teacher_webshop.jsonl
python scripts/v2/build_sft_data.py runs/sft/sft.jsonl runs/sft/teacher_*.jsonl runs/r1*/rollouts/episodes/traj_*.jsonl
```

The builder keeps MiniWoB reward >= 1 and WebShop reward 1.0 (`--min-webshop`), drops validation/test families
(both MiniWoB manifests), non-train WebShop goals, val/test/dev seeds and episodes whose image pixels are missing
(GRPO trajectories), dedupes, and caps
each task at `--per-family` (10).

**Teacher on Modal, envs on the Mac (no Vast box; done 2026-12-09).**
- Teacher: Qwen/Qwen3.5-35B-A3B-FP8 needs an A100-80GB. On an L40S (48 GB) only 0.4 GB is left for the KV cache, below one 16k request.
  `modal app stop` disables the app, so the next run needs a new `deploy`.
- MiniWoB: the env pool runs locally from a clone of miniwob-plusplus at the commit `scripts/vast/setup.sh` pins
  (16 GB Mac: 4 workers x 4 contexts).
- The prompt carries the local `file://` URL. Before training, rewrite it to the box path
  `file:///opt/miniwob-plusplus/miniwob/html/miniwob/`.

```bash
MODE=vllm GPU=A100-80GB APP_NAME=tiny-eyes-teacher PILOT_INIT_MODEL=Qwen/Qwen3.5-35B-A3B-FP8 SCALEDOWN=300 \
  modal deploy scripts/v2/modal_demo.py
TEACHER_URL=$(MODE=vllm APP_NAME=tiny-eyes-teacher python scripts/v2/modal_demo.py)
MINIWOB_URL=file://$HOME/.cache/tiny-eyes/miniwob-plusplus/miniwob/html/miniwob/ TINY_EYES_POOL_TOKEN=... \
  python -m tiny_eyes.v2_env_server --port 19201 --workers 4 --contexts-per-worker 4
# then miniwob_screen.py as above, with TINY_EYES_MODEL_TOKEN and TINY_EYES_V2_ENV_TOKEN set
modal app stop -y tiny-eyes-teacher
```

## 13. SFT stage (optional, before GRPO)

LoRA (rank 16, alpha 32, lr 5e-5, 1 epoch, batch 1 x 8 accumulation) on the SFT set built by
`scripts/v2/build_sft_data.py` (`{"messages", "tools"}` per line). Each episode is rendered with the init
checkpoint's chat template (tools, thinking on); the loss covers only assistant turns (`<think>…</think>`, the
`<tool_call>` and `<|im_end|>`). An episode whose earlier turns the template would rewrite, or longer than
`--max-len` (8192), is skipped, never cut. The merged model goes to `/workspace/hf_<run>_sft` in the GRPO export
layout, so `box_vllm.sh start /workspace/hf_<run>_sft <name>` serves it and a GRPO run can start from it.

```bash
scripts/v2/run_sft_box.sh --dry-run r12-sft /workspace/sft.jsonl            # print the commands
scripts/v2/run_sft_box.sh r12-sft /workspace/sft.jsonl Antonyo/tiny-eyes-v2-v2tools-p2@step30 --lr 1e-4
```

**Offline top-K distillation (opt-in).** `TINY_EYES_TEACHER_TOPK=K` makes the vLLM client also request
`logprobs`/`top_logprobs=K` (token ids via `return_tokens_as_token_ids`); `webshop_rollouts.py` stores them per
decision (`teacher_topk`, one segment per request: thought, then action). Live capture in `daytoday_bench.py` /
`miniwob_screen.py` is not wired yet. `build_sft_data.py` carries them per assistant turn, and
`--kd-alpha A` trains on `(1-A)*CE + A*T^2*KL(teacher top-K renormalized || student on the same K ids)`.
A turn whose teacher ids do not occur in order in its re-tokenized labels falls back to CE; the audit prints
the counts. Teacher can be Qwen/Qwen3.5-35B-A3B-FP8 or Qwen/Qwen3.6-35B-A3B-FP8: both share the 0.8B student's
248,044-token base vocab and special-token ids (checked 2026-12-17), but their pre-tokenizer differs (accent marks),
so some turns re-tokenize differently and fall back to CE. Before any GPU run, run
`sft_train.py --audit-only --kd-alpha 0.5` on the real teacher data and read the aligned vs ce_fallback counts:
thought segments may often fall back to CE because the client re-wraps the thought; go only if >= 90% of KD turns are
aligned (a turn whose thought misaligns loses its action KD too).

```bash
TINY_EYES_TEACHER_TOPK=20 python scripts/v2/webshop_rollouts.py --model-url "$TEACHER_URL" --thinking true \
  --split train --samples 4 --concurrency 8 --out runs/sft/teacher_webshop_kd.jsonl
python scripts/v2/build_sft_data.py runs/sft/sft_kd.jsonl runs/sft/teacher_webshop_kd.jsonl
python scripts/v2/sft_train.py --init DIR --data runs/sft/sft_kd.jsonl --audit-only --kd-alpha 0.5   # KD turn counts
python scripts/v2/sft_train.py --init DIR --data runs/sft/sft_kd.jsonl --out OUT --kd-alpha 0.5 --kd-temp 1.0
```

veRL's SFT trainer was not used: its multi-turn dataset reads `tools` from a parquet struct column (heterogeneous
tool schemas do not round-trip) and its FSDP checkpoint needs a separate merge. `peft` must be in the box venv.

## 14. On-policy distillation (GKD-style) — PREPARED, NOT YET RUN

**Status: prepared, not yet run.** Only `gkd_train.py --dry-run` (fake student/teacher on CPU) and
`tests/test_v2_gkd_train.py` have run. Nothing below has touched a GPU.

What it does: the student (Qwen3.5-0.8B) plays the train-split episodes with its own policy; the teacher
(Qwen/Qwen3.5-35B-A3B-FP8, vLLM) scores **the student's own tokens** (one prefill per episode, no generation);
LoRA (as §13) minimises, per assistant token, KL(teacher top-K renormalised ‖ student on the same ids)
(`--reverse-kl` flips it; `--ce-weight` adds CE on the student's token). One round = rollouts → score + train →
merged checkpoint → restart the student vLLM on it, so the data is at most one round off-policy.

- Rollouts: the existing drivers with `--model-url` = the student (`miniwob_screen.py`, `webshop_rollouts.py`,
  as §12, any reward). `gkd_train.py` reuses `build_sft_data.normalize` (malformed replies dropped), the
  `keep` split guard (reward ignored) and `sft_train.encode` (template rendering, assistant-only labels).
- Teacher scoring: `/v1/chat/completions` with the full conversation, `add_generation_prompt: false`,
  `max_tokens: 1`, `prompt_logprobs: K` (≤ vLLM `--max-logprobs`, default 20) and `return_token_ids: true`.
  Chat, not `/v1/completions` with token ids, because the episodes carry screenshots.
- Shared token ids: the teacher can be Qwen/Qwen3.5-35B-A3B-FP8 or Qwen/Qwen3.6-35B-A3B-FP8; both have the
  0.8B student's 248,044-token base vocab and special-token ids (checked 2026-12-17), but their pre-tokenizer
  differs (accent marks), so some episodes re-tokenize differently and are skipped. Startup aborts if the two
  vocabularies differ; an episode is skipped if the teacher's prompt token ids differ from the student's
  (template or image expansion mismatch). Every run first scores one row on the teacher (`--preflight` stops
  there) and aborts if its ids differ, aborts if the first 10 episodes are all skipped, and exits non-zero after
  saving if more than 10% are skipped.

GPU: one Vast A100-80GB holds everything: teacher vLLM at 0.55 (≈ 35 GB FP8 weights + KV for 8k prompts),
student vLLM at 0.10, the LoRA trainer (≈ 11–13 GB, §5) in the rest. Alternative: teacher on Modal
A100-80GB as in §12 (`TEACHER_URL`), student + trainer on the usual pilot box.

Cost per 100 updates (ANALYTIC, not measured): 100 updates × grad-accum 8 = 800 student episodes, e.g. 10
rounds × 80. Per round ≈ 10 min rollouts (env-bound, concurrency 8) + 2 min scoring + 4 min training + 3 min
export/restart ≈ 20 min → ≈ 3.3 h × $1.0–1.5/h (A100-80GB) ≈ **$3.5–5**. Bandwidth: one-time teacher download
≈ 35 GB × `inet_down_cost` (≈ $0.70 at $0.02/GB, $0 on a $0/GB host — prefer those) + student/LoRA pulls
< 2 GB; teacher responses are ≈ 9 MB per episode (21 log-probs per prompt position) but stay on localhost.
With the Modal teacher instead, those ≈ 7 GB per 100 updates cross the network (≈ $0.14 at $0.02/GB on the box
side; check Modal's egress pricing) and the teacher bills ≈ $2.5/h while warm.

Commands (box, after the §10 setup; envs as for the pilot; `peft` in the venv):

```bash
export TINY_EYES_ACTION_FORMAT=tools TINY_EYES_V2_OBS_HISTORY=full
python scripts/v2/gkd_train.py --dry-run                        # CPU smoke, no weights
hf download Qwen/Qwen3.5-35B-A3B-FP8 --local-dir /workspace/teacher
STATE=/workspace/vllm_teacher PORT=18020 scripts/v2/box_vllm.sh start /workspace/teacher teacher 0.55
STATE=/workspace/vllm_teacher PORT=18020 scripts/v2/box_vllm.sh wait
CKPT=/workspace/init_Antonyo_tiny-eyes-v2-v2tools-p2_step30            # pulled as in §13
for r in $(seq 1 10); do
  scripts/v2/box_vllm.sh start "$CKPT" student 0.10 && scripts/v2/box_vllm.sh wait
  python scripts/v2/miniwob_screen.py --model-url http://127.0.0.1:18010/v1 --thinking true \
    --tasks $(python scripts/v2/suite_args.py miniwob-screen | tr , ' ') --seeds $(seq $((2000+r*4)) $((2003+r*4))) \
    --group-size 2 --env-url "$ENV_URL" --concurrency 8 --output runs/gkd/r$r.jsonl
  scripts/v2/box_vllm.sh stop
  python scripts/v2/gkd_train.py --init "$CKPT" --data runs/gkd/r$r.jsonl --teacher-url http://127.0.0.1:18020/v1 \
    --teacher-tokenizer /workspace/teacher --out /workspace/hf_gkd_r$r
  CKPT=/workspace/hf_gkd_r$r
done
STATE=/workspace/vllm_teacher scripts/v2/box_vllm.sh stop
```

Untested: the vLLM 0.23.1rc response fields (`prompt_logprobs`, `prompt_token_ids` on chat completions),
token-id equality between the two servers' templates/image processors, the memory split above, and whether
the full `[L, V]` student logits fit at 8k (as in §13: only the loss positions are used, but the model
materialises all of them).

## 15. Teacher-proposed live train tasks (InSTA-style pilot)

`python -m tiny_eyes.v2_propose` (`propose`, `drop-blocked`, `judge`): the teacher reads each seed start page
(`manifests/v2_live_propose_sites.json`, 18 new domains) and proposes 5 tasks (1/3 navigation, 2/3 answer).
A proposal is kept only if it is on the seed site, `requires_browsing` is true, the answer string is in the text of
its `source_url` (plain HTTP), and the teacher cannot answer it from memory; navigation checks are built as
`^<target URL>`. `judge` asks the teacher whether each episode really finished (evidence from the last observation,
needs `--record-messages`) and prints checker agreement and the gate counts.
Teacher: `Qwen/Qwen3.6-35B-A3B-FP8` on Modal A100-80GB.
**Live sites are for teacher SFT trajectory generation only, never for RL rollouts.** All live fetches
(propose and episodes) go through `tiny_eyes.polite`: robots.txt is read once per host, URLs disallowed for `*`
are refused, a host whose robots.txt gives GPTBot/ClaudeBot/anthropic-ai `Disallow: /` is skipped entirely, and
each host gets at most one page load per max(Crawl-delay, 5 s) per process; the shards below are one per site so
no two processes share a host.
Run propose/judge without `TINY_EYES_ACTION_FORMAT=tools` (their calls are plain chat, thinking off).

```bash
export TINY_EYES_MODEL_TOKEN="$(cat ~/.config/tiny-eyes/model_server_token)" PYTHONPATH=src
PY=runs/v2-smoke/venv/bin/python; O=runs/live-gen; mkdir -p $O
MODE=vllm GPU=A100-80GB APP_NAME=tiny-eyes-teacher PILOT_INIT_MODEL=Qwen/Qwen3.6-35B-A3B-FP8 SCALEDOWN=120 \
  modal deploy scripts/v2/modal_demo.py
TEACHER_URL=$(MODE=vllm APP_NAME=tiny-eyes-teacher ~/.local/share/uv/tools/modal/bin/python scripts/v2/modal_demo.py)
curl --fail --max-time 900 "${TEACHER_URL%/v1}/health"     # first start downloads ~35 GB inside Modal
$PY -m tiny_eyes.v2_propose propose --teacher-url "$TEACHER_URL" --out $O/tasks.json 2> $O/dropped.log
$PY scripts/v2/daytoday_bench.py --manifest $O/tasks.json --preflight-sites --out-dir $O
$PY -m tiny_eyes.v2_propose drop-blocked $O/tasks.json $O/*_site_preflight.jsonl
# daytoday_bench is sequential: one process per shard (one Chromium each on the Mac)
# one shard per site, so the per-host interval holds across shards (18 sites -> up to 18 shards)
$PY -c "import json,collections as c;d=c.defaultdict(list);[d[t['site']].append(t['id']) for t in json.load(open('$O/tasks.json'))['tasks']];print('\n'.join(','.join(v) for v in d.values()))" > $O/shards.txt
n=0; while read -r ids; do n=$((n+1)); TINY_EYES_ACTION_FORMAT=tools TINY_EYES_V2_OBS_HISTORY=full \
  $PY scripts/v2/daytoday_bench.py --manifest $O/tasks.json --split all --only "$ids" --run-name gen-s$n \
  --model-url "$TEACHER_URL" --model-name teacher --thinking true --record-messages --out-dir $O > $O/s$n.log 2>&1 &
done < $O/shards.txt; wait
$PY -m tiny_eyes.v2_propose judge --teacher-url "$TEACHER_URL" --manifest $O/tasks.json --out $O/judged.jsonl \
  $O/*_daytoday_gen-s*.jsonl
modal app stop -y tiny-eyes-teacher
```

**Gate:** >= 30 verified successes (checker and judge both yes) across >= 10 sites, judge/checker agreement >= 80%
(`judge` prints `verified_successes`, `verified_sites`, `agreement`).

**Self-hosted WebArena-Verified sites (train only).** `manifests/v2_selfhosted_propose_sites.json` seeds
shopping (`http://localhost:7770/`, `wa-shopping`, `k: 30`) and reddit/Postmill (`wa-reddit`: `/all/hot` and `/forums`,
`k: 15` each; teacher calls ask for <= 8 tasks). Sites are keyed by localhost host:port; train manifests accept
`http://localhost:PORT` start URLs and have no >= 10 sites rule (frozen dev/test stay https-only). No robots/polite
delay on localhost, so shard freely. **The official WebArena-Verified tasks are eval-only: never use them as train
tasks.** Run everything ON THE ENV HOST, where localhost:7770/9999 are the WebArena containers; export `PY`,
`PYTHONPATH=src`, `TINY_EYES_MODEL_TOKEN` and `TEACHER_URL` there first (the Modal teacher URL is public, bearer-protected):

For recollection, `scripts/v2/teacher_recollect.sh` runs a one-live/one-WA preflight, then the main sharded collection,
one retry pass, judge, select and build. Its input is the `teacher_tasks.json` written by
`select_teacher_records.py` (tasks the teacher already solved); pass it as `TEACHER_TASKS_MANIFEST`, or copy it to
`$TEACHER_OUT_DIR/tasks.json` (default dir `runs/recollect-20261220`). Run both commands on the env host:

```bash
scripts/v2/teacher_recollect.sh
STAGE=main scripts/v2/teacher_recollect.sh
```

```bash
O=runs/selfhosted-gen; mkdir -p $O
$PY -m tiny_eyes.v2_propose propose --teacher-url "$TEACHER_URL" \
  --sites manifests/v2_selfhosted_propose_sites.json --out $O/tasks.json 2> $O/dropped.log
# no per-host delay: 8 shards of task ids (round-robin), one Chromium each
$PY -c "import json;t=[x['id'] for x in json.load(open('$O/tasks.json'))['tasks']];print('\n'.join(','.join(t[i::8]) for i in range(8) if t[i::8]))" > $O/shards.txt
n=0; while read -r ids; do n=$((n+1)); TINY_EYES_ACTION_FORMAT=tools TINY_EYES_V2_OBS_HISTORY=full \
  $PY scripts/v2/daytoday_bench.py --manifest $O/tasks.json --split train --only "$ids" --run-name sh-s$n \
  --model-url "$TEACHER_URL" --model-name teacher --thinking true --record-messages --out-dir $O > $O/s$n.log 2>&1 &
done < $O/shards.txt; wait
$PY -m tiny_eyes.v2_propose judge --teacher-url "$TEACHER_URL" --manifest $O/tasks.json --out $O/judged.jsonl \
  $O/*_daytoday_sh-s*.jsonl
```

**Cost (estimate):** A100-80GB on Modal ~ $2.5/h. Load ~10 min (the first deploy also downloads the weights into the
`tiny-eyes-hf-cache` volume, billed as GPU time), propose ~5 min, ~100 episodes x 15 decisions at concurrency ~18
~ 30-40 min, judge ~3 min, idle stop 2 min: ~1 h, ~$2.5-3.5. Bandwidth $0: Modal bills no
ingress/egress, the weight download stays inside Modal; Mac <-> Modal traffic is prompts/replies (< 100 MB).
