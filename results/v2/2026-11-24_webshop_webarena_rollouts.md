# v2 rollouts: WebShop and WebArena-Verified shopping_admin (original Qwen3.5-0.8B, frozen v2 prompt/parser)

Date: 2026-11-24 · Branch `feat/browsergym-rl-v2` · Model: `runs/v2-smoke/hf` (original post-trained checkpoint), bf16, MPS on the M5, temperature 0.8, top_p 0.95, thinking disabled, 128 new tokens per decision.

## Status

| Part | Status |
|---|---|
| WebArena-Verified shopping_admin, 8 tasks x 4 samples | **done** (32 episodes, native evaluator) |
| WebShop, human-goal set (13 goals, test split) | 8 episodes run (index 0 only, before the server limit was found) |
| WebShop, synthetic train pool (6,910 goals) | server built and verified on the 2019 Mac; **rollouts not run yet** |
| WebShop rollouts from the 2019 Mac against the shared model server (`http://localhost:8100/v1`) | **blocked**: that server does not answer yet, and `docs/V2_MODEL_SERVER.md` is not in the repo |

## 1. WebArena-Verified shopping_admin (done)

Tasks: 11, 41, 62, 77, 94, 112, 184, 199 (retrieve, read-only, from `runs/v2-wa/source/tasks.json`). 4 samples each, max 15 decisions. Observation: a BrowserGym-style tree built in the page (BID per visible interactive node, `StaticText`/`heading` lines). Final answer: `send_msg_to_user('<answer>')` (checked before the frozen parser; the frozen grammar does not include it). Scoring: `webarena-verified eval-tasks`, one call per sample directory.

| Task | Samples (score) | Outcome | Decisions/episode | Invalid/episode | Prompt tokens per decision (mean/max) | Tree tokens (est. chars/4, mean) |
|---|---|---|---|---|---|---|
| 11 | 0, 0, 0, 0 | all fail | 2.8 | 0.75 | 2645 / 4610 | 646 |
| 41 | 0, 0, 0, 0 | all fail | 7.2 | 3.25 | 3378 / 5173 | 628 |
| 62 | 0, 0, 0, 0 | all fail | 8.2 | 6.75 | 4131 / 5025 | 677 |
| 77 | 0, 0, 0, 0 | all fail | 8.2 | 7.50 | 3930 / 4854 | 673 |
| 94 | 0, 0, 0, 0 | all fail | 11.5 | 10.75 | 4295 / 5080 | 685 |
| 112 | 0, 0, 0, 0 | all fail | 11.8 | 9.50 | 4283 / 5249 | 698 |
| 184 | 0, 0, 0, 0 | all fail | 14.2 | 12.75 | 4552 / 6377 | 751 |
| 199 | 0, 0, 0, 0 | all fail | 13.0 | 11.00 | 4270 / 5209 | 688 |

Totals (32 episodes):

- **Reward:** 0 on all 32. Mixed groups: **0 of 8**. No task gives GRPO signal.
- **Answers:** 15 of 32 episodes gave an answer (the rest ran out of decisions). All 15 were wrong. 7 answered with the literal placeholder `<answer>`, copied from the goal text. 3 were prose sentences ("The total number of ... is not directly visible"). 5 were short values that were wrong (for example `4`, `96`, `19`, `0` for task 11).
- **Decisions:** 308 total (15 answers, 44 native actions, 249 invalid). 217 replies had no permitted call (prose, or several lines with none valid). 32 were permitted calls that raised a Playwright error (a stale or hidden BID). 44 native actions ran: 38 `click`, 4 `hover`, 2 `focus`.
- **Tree size:** 628–751 estimated tokens per tree on these pages (about 2.2k characters on the dashboard, about 8.7k on the review grid). This is our tree, not BrowserGym's AXTree, which would be larger. Prompt length grows with history (3 exchanges kept), with a maximum of 6.4k prompt tokens over all decisions.
- **Wall time:** 42.6 s per episode on average (login ~3 s per episode, plus generation on MPS).

Read: the 0.8B model does not carry a multi-step admin task through to a correct answer. The failure is in the answer format and in choosing valid calls, not in the evaluator (see section 4). The evaluator's own check passed: the 8 expected answers each score 1.0 when fed as the answer.

## 2. WebShop: what the server actually serves

- **Human goals (the `tey-webshop-server` on the Mac, port 3300):** upstream `get_goals(...)` defaults to `human_goals=True`, and on this 1000-product mirror that gives **13 goals**. Indices 0–12 return 200. Indices 13–999 return HTTP 500 (`IndexError: list index out of range` in `app.py`). Scan: `results/v2/webshop_reset_scan.json`. The earlier plan of 800 train indices did not hold.
- **Run on the human server before the scan:** 8 episodes on index 0 (`results/v2/webshop_human_index0_rollouts.jsonl`). Rewards: 0.00 x5, 0.67 x3. Mixed: yes (1 group). This is test-split data, so it is not a training signal.
- **Synthetic goals (`tey-webshop-synth`, Mac port 3301, built from the same image):** a derived image changes two lines in `app.py`: `load_products(..., human_goals=False)` and `get_goals(..., human_goals=False)`, as the upstream text env does. Data, search index and the `random.seed(233)` startup are unchanged. Results:
  - **Goals available:** **6,910** (indices 0–6909 return 200; 6910 and above return 500). 415 distinct ASINs and 382 distinct attribute combinations.
  - **Determinism:** instruction text identical across a container restart for 11 probe indices (0, 1, 2, 3, 4, 100, 1000, 3000, 5000, 6000, 6909). `results/v2/webshop_synth_fingerprint_run{1,2}.json`.
  - **Native reward, scripted policies, 5 synthetic goals (0–4):** good > bad on 3 of 5. Ties on goals 0 and 3 (goal 0: both 0; goal 3: both 1.0). Rewards in [0, 1]. Good: 0, 0.857, 0.833, 1.0, 0.889. Bad: 0, 0.714, 0.667, 1.0, 0.778. `results/v2/webshop_synth_good_bad.jsonl`.
  - Note: a plain human-goal derived image was not enough. Its `load_products` also needs `human_goals=False`, or the goal list is empty (HTTP 500 on index 0).
- **Splits** (`manifests/v2_webshop_tasks.json`, built by `scripts/v2/make_webshop_splits.py`, seed 20261124):

| Split | Source | Count | Rule |
|---|---|---|---|
| train | synthetic | 200 | random sample of synthetic goals |
| validation | synthetic | 100 | held-out synthetic goals; ASINs and attribute combinations may repeat train |
| generalization test | synthetic | 100 | ASIN **and** attribute combination both never appear in train (novel pool: 1,606 goals) |
| test | human | 13 | eval only, never trained on |

Train covers 89 distinct ASINs and 200 goals. Assertions in the script check that the splits are disjoint and that the generalization goals are really unseen.

## 3. Still to run

1. **WebShop rollouts (train, validation, generalization, test), from the 2019 Mac.** Need the shared model server: `http://localhost:8100/v1`, reachable from the Mac through the reverse tunnel. It does not answer yet, and nothing is listed in `docs/V2_MODEL_SERVER.md` (the file is not in the repo). `scripts/v2/webshop_rollouts.py` is written for a local MPS model and must be changed to call an OpenAI-compatible endpoint before it can run there. Plan: 200 train goals x 8 samples at max 10 decisions; 100 validation and 100 generalization goals at 8 samples each; 13 test goals at 8 samples each (test reported, not trained on).
2. Once the rollouts run, report per split: native reward distribution, mixed-group fraction, and invalid rate.

## 4. Caveats and deviations

- **Observation:** our tree is a BrowserGym-style approximation built in the page (no BrowserGym install on the M5). Token counts come from this tree.
- **Final answer:** `send_msg_to_user(...)` is outside the frozen grammar. It is checked before `parse_reply`, and `v2_policy.py` is not modified. The goal text ends with an instruction to reply with it. That instruction is an action-format hint, not a task hint.
- **Answer normalisation:** the answer string is parsed as JSON when possible and otherwise wrapped as one string. The evaluator makes the final decision.
- **WebShop mapping:** a click on the search box is a no-op (focus). Typing (`fill` on the search box) submits the search at once, which maps `search[...]` directly. A stale or unknown BID, or a call WebShop has no equivalent for (hover, select_option, press), is an invalid action.
- **History:** the last 3 (observation, reply, result) exchanges are kept in the prompt, not the full history the v2 loop keeps. This keeps prompts under 7k tokens on MPS.
- **One run only:** 8 samples on WebShop index 0 (human set), 4 samples on each WebArena task.

## 5. Files

- `scripts/v2/webarena_rollouts.py`, `scripts/v2/webshop_rollouts.py`, `scripts/v2/rollout_model.py`, `scripts/v2/summarize_rollouts.py`, `scripts/v2/make_webshop_splits.py`
- `src/tiny_eyes/v2_rollouts.py` (pure helpers), `tests/test_v2_rollouts.py`
- `results/v2/webarena_rollouts.jsonl` (32 episodes), `runs/v2-wa/rollouts/s{0..3}/<task>/` (HAR, answer, native `eval_result.json`)
- `results/v2/webshop_human_index0_rollouts.jsonl` (8 human-set episodes), `results/v2/webshop_reset_scan.json`
- `results/v2/webshop_synth_goals.json` (goal dump, 6,910 goals), `results/v2/webshop_synth_fingerprint_run{1,2}.json`, `results/v2/webshop_synth_good_bad.jsonl`
- `manifests/v2_webshop_tasks.json`, `manifests/v2_webarena_tasks.json`
- Mac: container `tey-webshop-synth` (image `tiny-eyes-webshop-synth`, built from `~/tey-webshop-synth/Dockerfile`), port 127.0.0.1:3301. `tey-webshop-server` (3300) is unchanged.
