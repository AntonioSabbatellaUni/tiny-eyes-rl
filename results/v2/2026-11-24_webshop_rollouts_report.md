# v2 WebShop rollouts (cut run) and WebArena regression — 2026-11-24

Model: the shared server (`v2-smoke/hf`, MLX, `http://host.internal:8100/v1` from the 2019 Mac), frozen v2 prompt and parser, thinking off, temperature 0.8, top_p 0.95, 128 new tokens, max 10 decisions (WebShop). Drivers run in container `tey-webshop-rollouts` on the 2019 Mac. Environment: WebShop human goals (`tey-webshop-server`, :3300) for test; synthetic goals (`tey-webshop-synth`, :3301) for train.

## Scope (cut run, owner decision)

- **Test:** the 13 human goals, **2 samples each** (26 episodes). The owner asked for "whatever is done", but the first pass had finished only 2 goals (11 episodes), so I re-ran the full 13 goals at 2 samples instead of reporting 2 goals.
- **Train:** the first 40 of the 200 train goals (manifest order), **4 samples each** (160 episodes). Enough to estimate the mixed-group fraction for GRPO.
- **Not run locally:** validation and generalization (100 goals each in the manifest). They run in the GPU baseline stage.
- The earlier 56-episode test pass crashed on an HTTP 404 (fixed: action-time HTTP errors are invalid actions). The partial test file is at `results/v2/cut_run_partial/` on the Mac.

## Results

| split | episodes (goals × samples) | % purchase | mean reward | % reward = 1 | groups with variance | action validity | mean decisions |
|---|---|---|---|---|---|---|---|
| test (human) | 26 (13 × 2) | 7.7% | 0.058 | 3.8% | 2 / 13 | 46% | 9.0 |
| train (synthetic, 40 goals) | 160 (40 × 4) | 3.8% | 0.017 | 0.0% | 4 / 40 | 44% | 9.7 |

- **Purchase rate:** 2 of 26 (test), 6 of 160 (train).
- **Action validity:** the share of decisions not rejected by the parser or by WebShop. A search-box click counts as valid (it is a no-op), so validity overstates progress. The productive share is much lower: train 52 of 1,557 decisions were a search or a result click (3.3%), and test 11 of 233 (4.7%).
- **Mixed groups:** 4 of 40 train goals have variance across their 4 samples; 2 of 13 test goals across 2 samples. The sample size is too small to set a mixed-group fraction. A GPU run with 8 samples per goal is needed.
- **Decision kinds (train):** search-box focus 636, invalid 865, search 24, click 28, done 4.

## Typical failure: the search-box loop

- 88 of 160 train episodes (55%) ended without a purchase after at least 3 focus clicks on the search box. Test: 12 of 26.
- The model clicks the search box (a no-op in our mapping, as in BrowserGym), sees the same page again, and repeats the click until it runs out of decisions. Typing never starts. 132 of 160 train episodes never issued a search or result click before ending.
- Most remaining invalid decisions were replies with no permitted call (757 in train). Those are prose or multi-sentence replies, which is the same failure the WebArena traces show. 108 were permitted calls that WebShop rejected: an HTTP error (for example a link it does not serve) or a BID with no WebShop equivalent.
- The 0.8B model does not carry an episode through to a purchase in 10 decisions. This points at the frozen prompt and the decision budget, not at the reward. The reward itself behaves as expected on the scripted policies (see below).

## Reward ties (good vs bad scripted policies, 5 synthetic goals)

- Goal 3: both policies bought the same product (B09LSKQF8C) with no options. The product matches the instruction, so 1.0 for both is correct.
- Goal 0: both bought B07XTK3P89 and both scored 0. The good policy chose a size option that does not match the instruction, and the bad policy chose none. Both are wrong, so 0 for both is correct.
- No adapter bug found. The ties are legitimate.

## WebArena shopping_admin regression (8 tasks × 2 samples), eval only

- Run on the 2019 Mac host (the site is on the Mac; the container cannot reach port 7780 through OrbStack's host gateway), scored with the pinned evaluator (webarena-verified 1.2.3, commit 6473f72) on the M5.
- Result: **1 of 16 episodes scored 1.0** (task 41, sample 0: "hollister"). The other 15 scored 0.
- The model answered on its **first decision in 11 of 16 episodes**, without navigating. The one success is likely a guess (the top search term is visible on the dashboard).
- v1 of this regression (before the parser fix): all 16 failed the parser because the model wrote `send_msg_to_user "5"` without parentheses. The parser now accepts the quoted form with or without parentheses. v1 is kept at `results/v2/webarena_regression_v1_strict_answer.jsonl`.
- WebArena stays eval-only. It is the benchmark, and no task is eligible for GRPO training (see `manifests/v2_webarena_tasks.json`).

## Files

- `results/v2/webshop_test.jsonl` (26 episodes), `results/v2/webshop_train.jsonl` (160 episodes)
- `results/v2/webarena_regression.jsonl` (v2), `results/v2/webarena_regression_v1_strict_answer.jsonl` (v1)
- `runs/v2-wa/regression/s{0,1}/<task>/` (HAR, answer, native `eval_result.json`)
- `scripts/v2/summarize_webshop_splits.py` (the metrics above)
- `manifests/v2_webshop_tasks.json` (validation and generalization are defined there but were not run locally)
