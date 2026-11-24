# v2 GRPO pilot runbook (Qwen3.5-0.8B, BrowserGym, AXTree ± on-demand screenshot)

Status 2026-11-24, branch `feat/browsergym-rl-v2`. **Nothing is rented, started, paused or changed on vast.ai.**
Every GPU step below is ready and dry-run checked but has **not** run on CUDA. The owner's approval
is the gate before any spend (SPEC_V2 G6).

Inputs: `docs/SPEC_V2.md` (owner decisions on top), `docs/V2_TRAINER_PREFLIGHT.md`, `src/tiny_eyes/train/v2_agent_loop.py`,
`scripts/v2/run_grpo_smoke.sh`, `configs/agent_loop_v2.yaml`, `scripts/v2/make_dataset.py`, v1 `scripts/vast/*`, `docs/DIARY.md`.

---

## 0. What is ready, what is not

| Gate | State | Evidence |
|---|---|---|
| Pilot config, both variants | **ready** | §1, `configs/v2/pilot.env`, `configs/agent_loop_v2_{axtree,mm}.yaml` |
| Env transport: local worker or remote pool | **ready** (remote tested against the real `tiny_eyes.v2_env_server`, fake browser) | §2, 207 tests |
| One-command launcher | **ready, dry-run verified**; real mode untested against a live instance (by design) | §3 |
| Local correctness checks (no CUDA) | **passing** | §4 |
| Memory estimate | **estimate only** (analytic, to be measured on the first update) | §5 |
| Budget and offers | **snapshot 2026-11-24 16:54 UTC**, must be re-queried before approval | §6 |
| G7: veRL multi-turn with an image, one real update | **not run** (needs the GPU) | §8 |
| G9: checkpoint reload and real inference | **script written, not run** (`scripts/v2/check_hf_export.py`) | §3.4 |

Test command, as specified:
```sh
docker run --rm -v "$PWD":/w -w /w tiny-eyes-env sh -c 'pip install -q pytest; PYTHONPATH=src python -m pytest -q tests'
```
Result: **207 passed, 1 skipped** (the skip is the torch-only optimizer test, as before). Baseline before this work was 76 passed, 1 skipped.
`ruff check` is clean on every file added or changed here. The remaining ruff findings are in files from other workstreams and were not touched.

---

## 1. Pilot configuration (two variants, one set of hyperparameters)

Shared (`configs/v2/pilot.env`, sourced by the GPU-box launcher and the Mac launcher):

| Setting | Value | Note |
|---|---|---|
| Model | `Qwen/Qwen3.5-0.8B` @ `2fc06364…` | original post-trained checkpoint, not `-Base`, not step40 |
| Checkpoint check | sha256 `04b1c301…e4696` | the published LFS hash; the local smoke shard matches it |
| Algorithm / optimizer | GRPO, AdamW, KL off, lr `1e-6` | lr is the v1 reference value, to validate |
| Group | 4 prompts × 8 rollouts = 32 trajectories per update | `data.train_batch_size=4`, `rollout.n=8` |
| Optimizer steps | 1 per update (`ppo_mini_batch_size=4`) | on-policy, no hidden multi-epoch |
| Updates | **20** (10 → eval, 20 → decision) | SPEC §12 |
| Native checkpoint | veRL `save_freq=10`: steps 10 and 20 | full actor **and AdamW state** (resumable) |
| HF export | merged from each native checkpoint | step 0 = the original HF checkpoint, sha256-checked |
| Validation | greedy, step 0 (before training), 10, 20 | `test_freq=10`, `val_before_train=True` |
| Sampling | temperature 0.8, top_p 0.95 | eval greedy |
| Context | prompt ≤ 4096, response ≤ 12288 (≈16k sequence) | 12 turns × (128 generated + observation) |
| Thinking | **disabled**, 128 tokens per decision | see open decision §8.1 |
| Optimizer offload | on | v1 lesson: CUDA OOM in log-prob/entropy without it |
| Rollout logprobs | on (`calculate_log_probs=True`) | v1 had it off; check in the G7 smoke, §8.2 |
| Budget guard | 8 h hard stop (watchdog) | worst-case exposure ≈ $4 at $0.49/h |

Variants (`configs/agent_loop_v2_{axtree,mm}.yaml`):

| Variant | `screenshot_policy` | `max_screenshots` | Prompt | Behaviour |
|---|---|---|---|---|
| **(a) axtree** (fallback) | `none` | 0 | the frozen v2 prompt **minus** the `get_screenshot()` sentence | a screenshot request is rejected as an invalid action with feedback; no image can reach the model |
| **(b) mm** (multimodal, default) | `initial+on_demand` | 4, initial included | the frozen v2 prompt, with one sentence saying that the first message carries a screenshot (`SYSTEM_INITIAL`) | **one screenshot is attached to the first observation of every episode** (automatic); later pixels only after the policy's own `get_screenshot()`; ≤ 4 per episode in total |

Owner decision 24/11 evening (SPEC_V2, top, item 6): *initial screenshot + on demand*. The evidence is `results/v2/2026-11-24_image_action_probe.md` (screenshot + AXTree 12/15, AXTree only 10/15). The policy `on_demand` (the earlier mm default, `optional` is still accepted) and `none` stay available. Legacy names still work: `off` = `none`, `optional` = `on_demand`. The `none` value needs no quotes in YAML; a bare `off` would parse as boolean `false`, which is why the legacy name is aliased and not used.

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
scripts/v2/vast_pilot.sh --dry-run --variant mm --instance <ID> --env-url http://127.0.0.1:18900

# the real run, only after approval, on an instance the owner has already rented
scripts/v2/vast_pilot.sh --instance <ID> --variant axtree --run v2pilot-axtree-1 --env-url http://127.0.0.1:18900
# 1-update smoke (G7 gate) before the 20-update pilot:
PILOT_UPDATES=1 PILOT_SAVE_EVERY=1 PILOT_EVAL_EVERY=1 scripts/v2/vast_pilot.sh --instance <ID> --variant mm --run v2smoke-mm
```

The launcher **never rents or creates** an instance. It starts a stopped instance only if asked to through the API, and it pauses (stops; it never destroys) only after verified checkpoints. `PILOT_*` variables in the caller's environment override `pilot.env` (used for the smoke).

### 3.2 Steps (as printed by `--dry-run`)

1. **Preflight, local, read-only.** Tools present, key file present (contents never read), configs present, local checkpoint sha256 equals the pin. With HF transfer: `huggingface_hub` importable on this Mac, the repo name is not a placeholder, and `TINY_EYES_HF_WRITE_TOKEN` is set (presence only). Writes `runs/<run>/manifest.json`: git HEAD, count of uncommitted paths, sha256 of the configs, the transfer helper and the launcher, variant, instance, budget, transfer mode and HF repo name.
2. **Instance.** Reads status. Starts it only if stopped (`PUT state=running`), then waits up to 20 min.
3. **Keep-alive and watchdog.** `touch /workspace/KEEP_ALIVE` on the box, then the idle watchdog with `HARD_STOP_HOURS=8`. The keep-alive keeps the box up for the whole run and pull. The hard stop is the cost guard even if the launcher dies. The trap removes the keep-alive on any exit, so an idle box can still be stopped.
4. **Sync** the repo to `/workspace/tiny-eyes-rl` (no `runs/`, `results/`, venvs or weights).
5. **Setup once** (`scripts/vast/setup.sh`: veRL pinned at `453954b3…`, Playwright, the env venv). Then checks `vllm` is the v1 template build **0.23.1rc** (used with veRL in v1 pilot2) and that veRL imports. With HF transfer it also installs `hf_transfer` on the box (optional; without it the HF copies still work, only slower).
6. **Stage** Qwen3.5-0.8B at the pinned revision. The box's sha256 must equal the pin.
7. **Dataset** (`make_dataset.py`).
8. **Start** the pilot under `nohup` on the box. The exit code goes to `/workspace/logs/<run>.exit`. The env file has the env-worker python, the env URL (if any), the token (if any) and any `PILOT_*` overrides. The HF write token goes to its own file, `/workspace/secrets/hf_write_token` (mode 600), over ssh stdin, not into the env file, so the training process does not see it.
9. **Monitor** every 2 min. Each round runs `pull_pilot.sh`: each finished `global_step_N` gets an HF export (and a native copy: weights + AdamW state), each pushed by the box to a private HF repo, branch `step<N>`, downloaded here and sha256-verified before `.ok`. Any HF failure falls back to rsync for that copy. Copies land in `runs/weights/native_<run>_stepN/` and `runs/weights/hf_<run>_stepN/`.
10. **Final pull and reload check** of the last export: `check_hf_export.py` loads the export, checks vision tensors and processor files, and runs text and image forward passes with finite logits. The box's write token is removed right after the final pull (and on any launcher exit).
11. **Pause** only if training exited 0, every copy verified and the reload check passed. Otherwise the box stays up for inspection, and the hard stop bounds the cost.

### 3.5 Checkpoint transfer through the Hugging Face Hub (owner decision 24/11 evening)

Why: the v1 pulls ran at 0.7–1 MB/s over rsync, so the tail after training took hours (§6.2). The box now uploads each finished copy to a private HF model repo, and this Mac downloads it. rsync stays as the fallback.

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

**Sizes** (estimates from §6.2 and §8.7, not measured on HF):

| Copy | Size | 20-update pilot, saves at 10 and 20 |
|---|---|---|
| HF export (`hf_<run>_stepN`) | ≈ 1.7 GB | ≈ 3.4 GB |
| Native (`native_<run>_stepN`, weights + AdamW) | ≈ 11 GB | ≈ 22 GB, only with `PILOT_HF_NATIVE=1` |

Check the private storage limit of the HF account before you set `PILOT_HF_NATIVE=1`. This repo does not know that limit.

**Fallback.** `PILOT_CHECKPOINT_TRANSFER=rsync` moves every copy over rsync (the previous path). Without it, any HF failure of one copy is printed and that copy is retried over rsync at once.

**Mac prerequisites.** `python3 -c "import huggingface_hub"` must work (`pip install huggingface_hub hf_transfer`). The launcher's preflight checks it in a real run. `hf_transfer` is optional and only speeds up transfers.

### 3.3 What it does not do

- It never restarts a run. Re-running with the same name would start a second training on it.
- It cannot survive a SIGKILL of the Mac. Then the keep-alive stays, the hard stop still fires after 8 h, and an idle box is stopped by the watchdog. The write token is then still on the box: revoke it.
- The 16k sequence assumes the rollout engine's memory behaves as in v1. §5 says what to measure first.

### 3.4 Reload and export check

`scripts/v2/check_hf_export.py <export_dir>` runs on the box after training and prints one JSON line. It checks: `config.json`, `preprocessor_config.json` and `tokenizer.json` present; more than 0 vision tensors (the safetensors keys); text and text+image forward passes with finite logits; a short greedy text generation. Exit code 1 on any failure. **Not run yet** (it needs the box).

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

### 6.1 Offers (read-only snapshot, 2026-11-24 16:54 UTC)

Query: `scripts/v2/vast_offers.py` (`POST /api/v0/bundles/`). Filters: verified, rentable, not rented, one full GPU (`gpu_frac=1`), reliability > 0.98, host RAM ≥ 64 GB, effective cores ≥ 16, disk ≥ 100 GB. Returned per GPU: RTX 3090 8, RTX 4090 15, RTX A6000 1, **L40S 0** (no full-GPU L40S offer under these filters). 24 pass. Raw: `runs/vast_offers_20261124T1654Z.json` (gitignored, no IP addresses).

Top 5 by $/h. Hours and cost are **estimates** from §6.2, at 3 / 4 / 6 min per update (low / base / high):

| # | Offer | GPU (VRAM) | $/h | reliability | cores / RAM | disk | upload | est. hours (low–base–high) | est. USD (low–base–high) | location |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 61198988 | RTX 4090 (24 GB) | 0.459 | 0.9975 | 32 / 108 GB | 568 GB | 7 282 Mbps | 2.25–2.59–3.25 | 1.04–1.19–1.49 | California, US |
| 2 | 61818911 | RTX 3090 (24 GB) | 0.465 | 0.9975 | 40 / 126 GB | 1 201 GB | 561 Mbps | 2.30–2.63–3.30 | 1.07–1.22–1.53 | Sweden |
| 3 | 57681497 | RTX 3090 (24 GB) | 0.465 | 0.9975 | 40 / 126 GB | 3 096 GB | 915 Mbps | 2.28–2.61–3.28 | 1.06–1.21–1.52 | Sweden |
| 4 | 60725751 | **RTX A6000 (48 GB)** | 0.487 | 0.9971 | 16 / 94 GB | 386 GB | 168 Mbps | 2.42–2.75–3.42 | 1.18–1.34–1.66 | Arizona, US |
| 5 | 61199763 | RTX 4090 (24 GB) | 0.513 | 0.9967 | 32 / 108 GB | 875 GB | 5 189 Mbps | 2.26–2.59–3.26 | 1.16–1.33–1.67 | California, US |

**Recommendation.** For the first real run, **offer 60725751 (A6000, 48 GB)**. It costs about $0.15 more per pilot than the cheapest option, and it is the only listed option with headroom for the 16k co-resident case that §5 says does not fit 24 GB. If the first update validates the 24 GB configuration, the 4090 in California (61198988) is the cheapest, with the fastest upload, and the best choice for a second run. Cost is dominated by hours, so the choice is about memory, not price.

The shortlist is per-hour and changes quickly. **Re-query before the approval request**, and approve a specific offer ID.

### 6.2 Time and cost model

`pilot_hours = 0.75 setup + 20 × minutes_per_update / 60 + 0.3 eval + 0.2 export + tail`, with `tail = 12.5 GB × 8 / upload_Mbps / 3600`.

- Per update: baseline 4 min (the v1 measurement was 3–4 min per update with 16 prompts × 8 rollouts). The pilot has 4 prompts, so the update step is smaller, but trajectories are up to 12 turns instead of 6, so the rollout tail is longer. Low 3 min, high 6 min: an estimate.
- Tail: the native checkpoint at step 20 (about 11 GB, from v1) plus its HF export (1.7 GB), pulled after training.
- Cost = `$/h × hours`. `$/h` is the offer's `dph_total` as listed. Transfer charges are not modelled: check the console.

**Sensitivity.** The v1 pulls ran at 0.7–1 MB/s from one host. At 1 MB/s the tail alone is about 3.5 h, so a pilot costs roughly $2.8–3.0 and takes about 6 h, past the default 6 h of the old guard. The current 8 h guard covers it (max exposure ≈ $4). Choose a high-upload offer, or check the measured upload with a short test, before the approval.

Setup and evaluation are included in the estimate. Budget cap requested: **$4.00** (8 h hard stop at $0.49/h). Expected on the recommended offer 60725751: **$1.18–1.66** (base $1.34), setup and evaluation included.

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
1. **Thinking.** The pilot disables thinking and uses 128 tokens per decision, as the local screen did. SPEC §10 suggests a 512 reference budget "if compatible with the tool protocol". Enabling it roughly quadruples the response budget and the memory in §5. Not decided here.
2. **GPU choice** (§6.1): 48 GB A6000 for the first run, recommended.
3. **Remote pool or local workers on the box.** Remote avoids the per-trajectory Chromium and the pids cap. Local is simpler but capped at 4 envs (`TINY_EYES_V2_MAX_LOCAL_ENVS`). The 2019 Mac pool has to be up and tunnelled. Both need approval for use of that machine (SPEC §0, "don't stop others' jobs").

**Technical risks**
1. **Nothing has run on CUDA.** The loop's veRL path (image messages through `ct_merge_context_msg`, `image_data`, processor grids) is covered only by the pinned-source check from the preflight, not in this run.
2. **Rollout logprobs.** `calculate_log_probs=True` is new (v1 used False because the loop did not return logprobs). The loop now returns them when vLLM does. If veRL rejects them, set `PILOT_ROLLOUT_LOGPROBS=False`. The mask invariant still holds, and the mismatch metrics are lost.
3. **Vision weights train.** The pinned actor ignores `freeze_vision_tower` (preflight doc). The mm variant trains the vision encoder too, and the memory table counts all 0.8 B parameters. Freezing needs a tested path.
4. **Screenshot token count** with the pool's 332×214 viewport is unmeasured (§4). This changes the response budget only.
5. **Lease TTL** (300 s default on the pool): a slow generation between calls expires the lease and fails the episode as infra. Set `--ttl-s` on the pool.
6. **Pool contract** is the other workstream's file (`src/tiny_eyes/v2_env_server.py`, uncommitted at the time of writing). The client was written against it and tested against it. Any change there must keep the tests in `tests/test_v2_env.py` green.
7. **Pulls.** The native checkpoint is about 11 GB per step. At v1 speeds the tail takes hours. The pull runs during training, so only the final checkpoint is in the tail.
8. **Launcher real mode** is untested against a live instance. Its only offline checks are the dry-run, the instance-parser snippet and the manifest snippet. The first live run should be the 1-update smoke, and the operator should watch the first 10 minutes.
9. **Uncommitted work.** The launcher syncs the working tree, not git HEAD. The manifest records `git_uncommitted_paths` so the run can be traced. Commit before the approval.
10. **Reload check** (`check_hf_export.py`) has not run. If it fails, the box stays up (§3.2 step 11).
11. **Initial screenshot in the first prompt.** Its image tokens count toward `PILOT_MAX_PROMPT_LEN` (4096; `filter_overlong_prompts=False`), so the prompt budget must include them. The number is unmeasured (§4). The pinned veRL `build_initial_tokens` with an image-bearing first message is **not** checked yet: `runs/v2-smoke/review_ct.py` covers the on-demand tool image only, and `/tmp/verl-v2-src` is not present on this Mac. Extend that check before the G7 smoke.
12. **Screenshot policy changed on 24/11 (evening).** The earlier screen results in `results/v2/miniwob_screen_*.jsonl` were made with on-demand screenshots only. They are not comparable with `initial+on_demand` runs.
13. **HF transfer, unmeasured.** Upload and download speed, the HF private storage limit, and the write token's scope are not tested against the real Hub. The stubs cover the fallback and the checks, not the network.

---

## 9. Commands (reference)

```sh
# tests (the required command)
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

## 10. Staged GPU sequence (smoke, baseline, screen, pilot, eval) — status 2026-11-24 evening

**Status: built and dry-run tested; NOTHING rented, started, paused, copied or written to any box.** The real
run needs the owner's explicit GPU approval (48 GB, cap $4 / 8 h, owner decision in docs/V2_NEXT.md).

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

### 10.3 Budget guard and watchdogs

- Estimate before any spend: the sum of `PILOT_EST_HOURS_*` (configs/v2/pilot.env, PROPOSALS) x the instance's
  `dph_total`. A real run refuses when the estimate is over `PILOT_MAX_USD` (4) or `PILOT_MAX_HOURS` (8).
- `scripts/vast/budget_guard.sh` stops (pauses) the box at spend >= cap (elapsed h x dph_total) or at 8 h.
  Storage is not in `dph_total`: check the console disk line.
- `scripts/vast/idle_watchdog.sh` pauses an idle box (GPU < 5 %, CPU < 50 %, no KEEP_ALIVE) and hard-stops at 8 h.
- Pause happens at the end only when every selected stage passed (`--keep-up` never pauses). After a failure the
  two watchdogs keep the box within the caps.

**Dry-run result (proposed numbers, $0.49/h reference):** the full sequence is ~8.25 h = ~$4.04, over the $4 cap
and 8 h, so a real full run is refused as configured. Options for the owner: run stages separately (the setup
0.75 h is counted only once on a fresh box), shorten the pilot, or raise the cap knowingly (`--max-usd`).

### 10.4 Screening, curriculum and frozen eval

- Screen (vLLM, original model, initial+on_demand screenshots, temperature 0.8): the 7 MiniWoB train families
  of manifests/v2_miniwob_tasks.proposed.json (no new families, owner decision) x seeds 42,43 x group 8, and the
  first 16 WebShop train goals x 8 samples (synthetic pool on Mac 3301). WebArena is not screened (eval-only).
- `scripts/v2/curriculum_manifest.py`: a group is a prompt's rollouts (MiniWoB: task x seed; WebShop: goal).
  A task with no mixed group is dropped (no reward variance). Target mixture MiniWoB 50 / WebShop 35 / WebArena 15.
  Shares of environments that cannot be trained, or have no mixed group, are re-normalised and recorded in
  `reallocated_from`. The v2 lease loop now trains MiniWoB and WebShop; WebArena stays `eval_only`, so its 15%
  is reallocated and MiniWoB/WebShop normalize to 58.8%/41.2%. Dataset rows carry `env_type` and `split`; WebShop
  accepts only manifest train goals and passes its native purchase reward unchanged. Human goals on :3300 and
  validation/generalization goals are excluded from training.
- Frozen eval, greedy (temperature 0), frozen prompt and parser (`tiny_eyes.v2_policy`), the same screenshot policy:
  MiniWoB test (13 families x 8 seeds, seeds from 200000: disjoint from train and validation), WebShop held-out
  (13 human goals, `test` split: never trained), WebArena eval subset (first 40 of 104 eval_only tasks), day-to-day
  test split (10 tasks).
- Table (`scripts/v2/eval_table.py`): success (completed/episodes), invalid replies per completed episode, generated
  tokens per completed episode, wall-clock s per completed episode. "Completed" = an outcome without an
  infrastructure error (WebArena: a native score exists; day-to-day: not runner-error or site-blocked).
  Not recorded by a suite = n/a, never 0.
- vLLM (`scripts/v2/box_vllm.sh`): loopback only; `eos_token_id` is set to `<|endoftext|>` and `<|im_end|>` from the
  model's tokenizer (the checkpoint's config only lists `<|endoftext|>`, so generation would not stop).
  The client takes token counts from `usage` for single-choice vLLM replies (`v2_model_client.py`).

### 10.5 Open risks (not resolved by this change)

1. **Not run on a GPU.** vLLM 0.32 with `--override-generation-config`, `--limit-mm-per-prompt` and Qwen3.5 multimodal
   serving, the remote env through the reverse tunnel, and the 1-update CUDA smoke are all untested live.
2. WebShop uses the synthetic service on Mac :3301; the env-server container must be able to reach its configured
   `TINY_EYES_V2_WEBSHOP_URL` before pilot launch. The separate 3311 SSH forward is for M5-side verification.
3. WebArena has 0 mixed groups (32 rollouts, 0 success) and is eval-only by policy: 15 % of the mixture is reallocated.
4. WebShop/WebArena/day-to-day screenshot policy: those rollout drivers are text-only, so initial+on_demand is not
   applied there; only MiniWoB screen/eval and day-to-day (`daytoday_bench.py`) pass the screenshot policy.
5. The full sequence estimate exceeds the cap at the reference price (section 10.3).
6. The Mac side of the WebArena (7780) and WebShop synthetic (3301) forwards is assumed, not verified.
7. The watchdog edit for the dollar cap was refused by the shell safety check, so the cap lives in the separate
   `scripts/vast/budget_guard.sh`, which the launcher starts next to `idle_watchdog.sh`.

## 11. Next run: box-local environments and concurrency sweep

The in-place `vast_pilot.sh` remains the current launcher. The separate
`scripts/v2/vast_pilot_next.sh` is the reviewable next-run copy; it defaults to
`PILOT_ENV_HOST=mac2019` until box services have been provisioned and validated.
Choose the box explicitly with `--env-host box` (or `PILOT_ENV_HOST=box`). The box
pool binds only to `127.0.0.1:$PILOT_ENV_PORT` and requires the bearer token carried
in the launcher's protected run env file. Its capacity is `PILOT_ENV_WORKERS` Chromium
processes × `PILOT_ENV_CONTEXTS` isolated contexts each. Playwright calls serialize
inside a worker, so increase worker processes when throughput is CPU-bound; contexts
mainly provide lease isolation. Box defaults are 8 × 4 (32 leases); Mac default eval
concurrency is 8, and box default eval/screen concurrency follows the configured slots.
Set `PILOT_ENV_WORKERS=4|8|16`, `PILOT_ENV_CONTEXTS`, or `PILOT_ENV_SLOTS` before launch.

WebShop Small also runs on the box at `127.0.0.1:3000`. With Docker available, use the
existing `tiny-eyes-webshop-small` image derived from `docker/env/Dockerfile.webshop-small`.
Without Docker, provision the pinned Python app, data, and Lucene index once with
`scripts/v2/setup_box_webshop_venv.sh`; it installs under `/venv/webshop` and `/opt/webshop`.
The launcher starts both services through `scripts/v2/box_env_services.sh`. For a manual
start, source the protected run env first, then run `REPO=$PWD bash scripts/v2/box_env_services.sh start`.

Training remains 4 prompts × 8 rollouts by default. The separate
`scripts/v2/run_grpo_pilot_box.sh` exposes `--max-parallel-trajectories N` (alias
`--agent-workers N`), `--ppo-micro-batch N`, `--static-bsz`,
`--ppo-max-token-len N`, and `--log-prob-max-token-len N`. The next-run defaults keep
optimizer offload enabled, use dynamic token-budgeted PPO and log-prob batches at 8192
tokens per GPU, and cap prompts/responses at 4096 tokens each (matching vLLM's 8192-token
context limit). The new L40 run OOMed at update 5 with optimizer offload disabled despite
entropy chunking/checkpointing and micro-batch 1; WebShop trajectories are longer. Disabling
offload now requires `--disable-optimizer-offload --token-budget-validated` plus explicit
PPO and log-prob token budgets, or `PILOT_ALLOW_OFFLOAD_FALSE=1` and
`PILOT_OFFLOAD_FALSE_TOKEN_BUDGET_VALIDATED=1` with both positive budgets set. Only use that
path after the token budget has been validated on the box. The batch-size controls do not
change 4 prompts × 8 rollouts; larger GRPO batches remain an explicit config change.

The 5-second GPU utilization logger is split into per-stage records under
`/workspace/logs/gpu_stages/` by `scripts/v2/gpu_stage_memory.py`; each stage JSON includes
peak memory, peak utilization, and its samples. These are nvidia-smi sampled peaks, so a
shorter spike between samples may not appear.

After WebShop is provisioned and vLLM is serving on the box, run the benchmark on the box:

```bash
set -a; . /workspace/pilot/<RUN>.env; set +a
scripts/v2/bench_box_envs.sh
```

It sweeps 16/32/64/128 client slots with worker layouts capped at 16 Chromium processes,
recording per-op reset/step p50/p95, errors, throughput, host CPU/RAM samples, and copying
`/workspace/logs/gpu_util.csv` (5-second samples from the launcher). It then runs the frozen
MiniWoB eval at concurrency 12/32/64 against the local vLLM endpoint. Set `DURATION` and
`WARMUP` to change each env-only load interval, `VLLM`, `MODEL`, `SEEDS`, or `OUT` as needed.

Risks to validate before selecting `PILOT_ENV_HOST=box`: the L40's sustainable Chromium
worker count is not measured yet; 128 leases do not mean 128 parallel browser calls when
workers serialize; WebShop's Python 3.8 / Java / Lucene provisioning is CPU- and disk-heavy;
and PPO dynamic batching/token limits need a smoke run. The initial 8192 token budgets
have not yet been validated on the box; keep optimizer offload enabled until they are.
