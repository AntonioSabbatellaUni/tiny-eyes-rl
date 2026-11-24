# MiniWoB screen v2 (2026-11-24)

Original Qwen3.5-0.8B checkpoint (`runs/v2-smoke/hf`), frozen prompt `browsergym-bid-v2`, stochastic
sampling (temp 0.8, top_p 0.95), 8 samples per (family, seed), seeds 42 and 43 (train seeds from
the manifest), max 12 decisions, BID actions only. Data: `results/v2/miniwob_screen_v2.jsonl`
(320 episodes, 20 families). Summary script: `scripts/v2/summarize_miniwob_screen.py`.

Cells are successes/8. "mixed" means at least one seed had a group with 0 < successes < 8.
Avg decisions counts model replies per episode; avg gen tokens is total generated tokens.
Failure counts are over zero-reward episodes.

| family | split | seed 42 | seed 43 | mixed? | avg decisions | avg gen tokens | typical failure |
|---|---|---|---|---|---|---|---|
| ascending-numbers | unassigned | 0/8 | 0/8 | no | 11.3 | 203 | invalid_replies (15), ended_zero_reward (1) |
| click-button | train | 8/8 | 8/8 | no | 1.0 | 6 | none |
| click-button-sequence | unassigned | 8/8 | 8/8 | no | 2.0 | 12 | none |
| click-collapsible | unassigned | 0/8 | 0/8 | no | 1.3 | 8 | ended_zero_reward (15), gave_up_done (1) |
| click-dialog | validation | 8/8 | 8/8 | no | 1.0 | 6 | none |
| click-option | unassigned | 0/8 | 0/8 | no | 1.0 | 6 | ended_zero_reward (16) |
| click-scroll-list | unassigned | 0/8 | 0/8 | no | 2.4 | 33 | ended_zero_reward (14), invalid_replies (1) |
| click-test | unassigned | 8/8 | 8/8 | no | 1.0 | 6 | none |
| enter-date | unassigned | 0/8 | 0/8 | no | 5.1 | 78 | ended_zero_reward (10), timeout_no_success (4) |
| enter-password | unassigned | 0/8 | 0/8 | no | 5.1 | 114 | ended_zero_reward (10), invalid_replies (6) |
| enter-text | train | 4/8 | 6/8 | yes | 3.4 | 44 | ended_zero_reward (4), invalid_replies (2) |
| enter-time | unassigned | 0/8 | 0/8 | no | 2.0 | 18 | ended_zero_reward (14), invalid_replies (1) |
| focus-text | unassigned | 8/8 | 8/8 | no | 1.0 | 6 | none |
| form-sequence | validation | 0/8 | 0/8 | no | 3.8 | 29 | ended_zero_reward (13), timeout_no_success (2) |
| login-user | train | 2/8 | 0/8 | yes | 10.1 | 249 | invalid_replies (10), ended_zero_reward (2) |
| odd-or-even | unassigned | 0/8 | 0/8 | no | 1.8 | 13 | ended_zero_reward (15), timeout_no_success (1) |
| sign-agreement | unassigned | 8/8 | 8/8 | no | 1.0 | 6 | none |
| simple-arithmetic | unassigned | 0/8 | 1/8 | yes | 4.1 | 34 | ended_zero_reward (11), timeout_no_success (3) |
| text-transform | unassigned | 0/8 | 0/8 | no | 10.2 | 109 | timeout_no_success (13), ended_zero_reward (3) |
| unicode-test | unassigned | 8/8 | 8/8 | no | 1.0 | 6 | none |

Test-split families were never sampled (the screen script now refuses any manifest test family).
The five baseline families (click-button, enter-text, login-user, form-sequence, click-dialog) were
re-run under v2 so the comparison is like-for-like; v1 results in `miniwob_screen_raw.jsonl` are
not comparable.

## Diagnosis and fixes

1. **Echoed tree line (prompt bug, fixed).** The v1 system prompt included the example
   `[97] button 'Save' has BID 97; call click('97')`. The model copied that shape back
   (`[24] button 'Submit' has BID 24; click('24')`, `[20] checkbox ''`) and the parser rejected it.
   v2 describes the BID in words and shows only the bare call.
2. **Generation did not stop at the chat turn end (format bug, fixed).** `config.json` EOS is
   `<|endoftext|>` (248044) but a chat turn ends with `<|im_end|>` (248046). Replies ran on into
   a fake `user`/`<think>` turn, so they became multi-line and were rejected (login-user,
   form-sequence). `generate()` now stops on both tokens. No continuation artifacts remain in v2.
3. **Test guard (safety fix).** The screen script only blocked click-tab. It now reads the split
   from `manifests/v2_miniwob_tasks.json`, which blocks all 13 test families.
4. **login-user, genuine policy weakness (left for RL).** The password field shows only
   `value='••'`, so the model can't confirm the fill and keeps re-filling it. It also still sends
   several calls in one reply (rejected). The oracle is three steps (fill, fill, click), so the task is solvable.
5. **form-sequence, not solvable with BID actions.** The slider is a focusable `generic` node
   (AXTree id 47) that BrowserGym's flattened tree drops, so no BID exists for it. An oracle run
   that clicks checkbox 21 and Submit gets reward 0. The format fix removes the echoed lines, but
   the family stays at 0 and should not be used for RL.

## Proposed split (`manifests/v2_miniwob_tasks.proposed.json`)

- **train (3):** enter-text (4/8, 6/8, mixed), login-user (2/8, 0/8, mixed), simple-arithmetic (0/8, 1/8, mixed).
- **validation (2):** click-dialog (8/8, 8/8, saturated, sanity check), click-button-sequence (8/8, 8/8, sanity check).
- **test:** unchanged, 13 families.
- **excluded:** form-sequence (unsolvable under BID), 5 saturated families, 9 families at 0/8 on both seeds.

**Shortfall:** the target was at least 8 train families with mixed or 1–6/8 groups. This screen gives
only 3. Nine candidates are at 0/8 on both seeds, so they can't supply GRPO signal yet. The 0/8
families are mostly format or policy failures (ascending-numbers and enter-password show many
invalid replies; text-transform mostly times out at 12 decisions), so they need follow-up before
they count as "no signal" tasks. Next step: screen the still-unscreened non-test families
(read-table, phone-book, number-checkboxes, guess-number, simple-algebra, enter-text-2) and
inspect the invalid-reply cases before concluding those families are unlearnable.

## Tests

`docker run --rm -v "$PWD":/w -w /w tiny-eyes-env sh -c 'pip install -q pytest; PYTHONPATH=src python -m pytest -q tests'`
→ **127 passed, 1 skipped** (final run after all edits). An earlier run right after the policy
edits reported 76 passed, 1 skipped; the file set under `tests/` is the same, so the count difference is unexplained and was not investigated.
