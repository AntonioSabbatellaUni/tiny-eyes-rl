# v2 — restart point (2026-11-24 19:35)

Agents stopped at the Claude 5-hour limit. WIP committed on `feat/browsergym-rl-v2` (331 tests pass);
`main` = last verified state (93a6025). No GPU running.

## Done / verified
- AXTree + bid actions; screenshot policy `initial+on_demand`; parser v3 (first call per line).
- MiniWoB train: 7 v3-mixed families (manifests/v2_miniwob_tasks.proposed.json); 3 pending re-check.
- Env pool on the 2019 Mac (N=8 knee), `tey-env-server`, tunnel `scripts/v2/tunnel_mac2019.sh`.
- WebShop: human (13, test) on :3300, synthetic (6910) `tey-webshop-synth` :3301; splits in manifests/v2_webshop_tasks.json.
- WebArena shopping_admin + native evaluator; 32 model rollouts all 0 (see corrections).
- Launcher + HF checkpoint transfer (token in ~/.config/tiny-eyes/hf_write_token, repo Antonyo/tiny-eyes-v2-{run}).

## In progress when stopped (check state, finish)
- Shared MLX model server on M5 :8100 (src/tiny_eyes/v2_model_server.py, docs/V2_MODEL_SERVER.md) — not serving yet.
- AXTree compression (src/tiny_eyes/v2_obs.py, docs/V2_OBS_COMPRESSION.md) — integration/bench unverified.
- Day-to-day benchmark (manifests/v2_daytoday_tasks.json, scripts/v2/daytoday_bench.py) — baseline partial.
- Wikipedia Kiwix subset (manifests/v2_wikipedia_tasks.json) — unfinished.
- Single GPU launch sequence (--stages smoke,baseline,screen,pilot,eval) — unfinished.

## Owner corrections (24/11 evening) — apply on restart
1. WebShop: native synthetic goals OK (no LLM-generated instructions). Investigate a light catalog subset
   prioritized around the original human-written instructions (more linguistic diversity). Verify the two
   reward ties in the scripted good/bad test before training. Report: % reaching purchase, mean reward,
   % reward=1, groups with variance, action validity.
2. Wikipedia: native WebArena-Verified tasks / existing benchmarks first; NO custom infobox tasks for now.
3. WebArena: do not exclude yet. 217/308 decisions had no valid action and 7/15 answers copied the
   `<answer>` placeholder → fix generic goal formatting, check parser/generation budget, multi-action
   handling, termination via send_msg_to_user, apply compression; then a SMALL regression test.
4. MiniWoB: 7 families enough; no more screening.
5. Priorities: model server → WebShop rollouts → GPU readiness. Then ask for GPU approval (48 GB, ≤ $4).
