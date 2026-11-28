# v2pilot5 plan: multi-step tasks and WebShop option choice

State on 2026-11-28. Sources: `results/v2/2026-11-27_modal_vllm_benchmark.md`, the v2pilot4 screen, and a
read-only review by a second agent of `origin/main` 6e7594b. Every review claim used here was checked in the code.

## Findings

- **WebShop shortcut.** v2pilot4 buys the first result without choosing options. The options are rendered as
  radios, but without their group or selected state (`src/tiny_eyes/v2_rollouts.py:54-76`). In the screen,
  choosing options gave nearly all full-credit purchases, but buying directly had a higher mean reward,
  because option paths often ran out of the 6 training turns (`PILOT_MAX_TURNS=6`). RL reinforced the shortcut.
- **Long MiniWoB tasks never train.** At 6 turns, book-flight, enter-date, enter-time, daily-calendar,
  multi-layouts and others always fail and the screen drops them. drag-items has no action in the parser
  (`src/tiny_eyes/v2_policy.py:13-35`).
- **Bugs.**
  - The curriculum counts any WebShop reward > 0 as success (`src/tiny_eyes/v2_curriculum.py:40-46`), so a
    {0.5, 1.0} group is dropped as all-success.
  - The Vast WebShop eval omits the required `--split` (`scripts/v2/vast_pilot.sh:553-558`).
  - `PILOT_VLLM_MAX_LEN` is never passed; `box_vllm.sh` uses `MAX_LEN`, which defaults to 8192.
  - The launcher still starts from v2pilot3 step 10.

## Plan

Each phase has a gate that must pass before the next one starts.

| Phase | Work | Gate | Cost |
|---|---|---|---|
| A | Render radio group + selected state; graded WebShop "mixed" in the curriculum; 6 → 12 turns; prompt 4096 / token caps 13312; init v2pilot4 step 10 + SHA; vLLM `MAX_LEN` passed; eval `--split test`; Ray CPU cap; smoke fail-fast; first-prompt length check | `pytest`, `ruff`, launcher `PRINT_ONLY` shows the right arguments | free |
| B | Modal endpoint check (thought length, parseable actions, one known positive per env); trajectory lengths at 12 turns (p95/max vs caps); WebShop reward at turn 6 vs 12 | p95 under the caps; option paths pay more at 12 turns | ~$1–2 |
| C | Re-screen with v2pilot4 step 10 at 12 turns, groups of 8; 8 more samples only for promising all-fail families | Counts and unique IDs right, no infra errors; test families stay out | ~$3–5 |
| D | CUDA smoke with final caps and a real long batch; train 10 steps (LR 1e-6, KL off); benchmark against v2pilot4 step 10 | Finite log-probs, a mixed group, an update, a reloadable checkpoint, VRAM headroom | ~$1–2 GPU, needs the owner's OK |

## Benchmark changes

- MiniWoB: 8 seeds per family instead of 3, with gains and losses reported per family.
- WebShop: report purchases, full-credit purchases and option-match rate alongside the mean reward.
- Always compare in pairs: same task and seed for the old and the new model.

## Not changing in this run

- The WebShop reward: native reward already credits options.
- LR and KL: one change at a time.
- `done()` training: MiniWoB and WebShop end on success.
- Training on Modal: the training stack is built for Vast, which is cheaper per GPU hour.
