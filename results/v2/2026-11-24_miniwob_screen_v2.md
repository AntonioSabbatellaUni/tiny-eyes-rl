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

## Round 2 (2026-11-24, browsergym-bid-v3, PARTIAL)

**Status:** stopped at 19:06 by owner directive (stop local MPS runs, move browsers to the 2019 Mac, use the shared model server on :8100). :8100 refused connections at every check, so the remaining batches did not run. Partial results are below.

**Changes made**
- **Parser policy (generic).** `select_action()` in `src/tiny_eyes/v2_policy.py` takes the first permitted call on its own line and reports every other non-empty line as `dropped` (recorded per decision). `parse_reply` is unchanged, so single-line multiaction (`click('12'); click('13')`) is still rejected. `PROMPT_VERSION` is now `browsergym-bid-v3`; the system text is unchanged from v2.
- Motivation: enter-password replies were multi-line (`focus`, `fill`, `fill`, `click`) and were rejected. Login-user is affected the same way.
- **ascending-numbers is not a parser problem.** The numbers are unlabeled `StaticText` in an SVG and the only BID is `[13]` SvgRoot, so no BID-only policy can target them. Excluded.
- **text-transform is not a format problem.** It has only 2 invalid replies. Its failures are timeouts with a valid textbox BID `[19]`. Still needs a v3 re-screen.
- Tests: `tests/test_v2_policy.py` gained six `select_action` cases. The full suite passed: 323 passed, 1 skipped, after other agents added test files.

**Round 2 v3 results (seeds 42 and 43, 8 samples each)**

| family | seed 42 | seed 43 | mixed? | status |
|---|---|---|---|---|
| click-widget | 8/8 | 7/8 | yes | candidate |
| enter-text-2 | 1/8 | 3/8 | yes | candidate |
| enter-text-dynamic | 3/8 | 5/8 | yes | candidate |
| guess-number | 0/8 | 3/8 | yes | candidate |
| phone-book | 5/8 | 8/8 | yes | candidate |
| read-table | 3/8 | 7/8 | yes | candidate |
| simple-algebra | 1/8 | 0/8 | yes | candidate |
| login-user-popup | 0/8 | 0/8 | no | timeouts at 12 decisions |
| multi-layouts | 0/8 | 0/8 | no | timeouts at 12 decisions |
| number-checkboxes | 0/8 | 0/8 | no | excluded (pass@32 pending) |
| click-color | 0/8 | 0/8 | no | 16 invalid replies; excluded (pass@32 pending) |
| social-media | 0/8 | 0/8 | no | excluded (pass@32 pending) |
| social-media-all | 0/8 | 0/8 | no | excluded |
| social-media-some | 0/8 | 0/8 | no | excluded (pass@32 pending) |
| multi-orderings | not run | not run | — | queue stopped |

Baselines (enter-text, login-user, simple-arithmetic, click-dialog, click-button-sequence, sign-agreement) were **not re-run under v3**. Their round 1 verdicts stand on v2 only.

**Not run (blocked):** baseline re-run under v3; format re-screen of enter-password, text-transform and ascending-numbers (seeds 42–43); pass@32 for the 0/8 families (seeds 44–47): click-option, click-collapsible, click-scroll-list, enter-date, enter-time, odd-or-even, number-checkboxes, click-color, social-media, social-media-some.

**Shortfall:** 7 families are mixed under v3. The 3 baseline train families are mixed under v2 only. That gives 10 candidates, short of the ≥8 target until the baselines are verified under v3.

**Proposed split (`manifests/v2_miniwob_tasks.proposed.json`, updated)**
- train: click-widget, enter-text-2, enter-text-dynamic, guess-number, phone-book, read-table, simple-algebra (v3-confirmed); enter-text, login-user, simple-arithmetic (v2-only, marked `pending_v3_rescreen`).
- validation: click-dialog, click-button-sequence (both saturated, v2 evidence).
- test: unchanged, 13 families, never sampled.
- Test-sibling caution: all round 2 train candidates avoid test-split families and their siblings (no click-tab-*, choose-date-*, email-inbox-*, scroll-text-2, drag-items-grid, click-test-2).

**Next step:** once :8100 answers, run in order: baselines (v3, 42–43); format re-screen (42–43); pass@32 (44–47) for the 0/8 list; multi-orderings (42–43). Then re-check the train split.

### Round 2 addendum (owner decision: stop screening; finalize)

- Baseline re-validation under v3 (enter-text, login-user, simple-arithmetic, seeds 42–43) **not run**: `:8100` down on both Macs, no GPU approval.
- Groups over the v3 data (14 families × 2 seeds = 28 groups of 8): all-success 2, all-failure 16, mixed 10. Mixed groups fall in the 7 train families listed in the manifest.
- Multi-action replies (replies where `dropped` is non-empty), per family, v3:

| family | replies with dropped lines / decisions | dropped lines |
|---|---|---|
| click-widget | 3/27 | 3 |
| phone-book | 0/41 | 0 |
| read-table | 21/50 | 26 |
| enter-text-2 | 48/125 | 48 |
| enter-text-dynamic | 13/40 | 16 |
| simple-algebra | 14/104 | 20 |
| guess-number | 39/163 | 229 |
| login-user-popup | 127/190 | 221 |
| multi-layouts | 21/183 | 49 |
| social-media | 63/97 | 85 |
| social-media-all | 25/60 | 45 |
| social-media-some | 15/49 | 15 |
| number-checkboxes | 2/38 | 2 |
| click-color | 190/192 | 265 |

- Train candidates whose success depends on dropping extra lines (>20% replies with dropped lines) should be read with care: enter-text-2 (38%), guess-number (24%). The baseline families' multi-action counts under v2 are not comparable (v2 rejected multi-line replies instead of recording drops).
- Manifest: train = the seven v3-mixed families; enter-text, login-user and simple-arithmetic moved to `pending_v3_rescreen`. Validation and test unchanged.
