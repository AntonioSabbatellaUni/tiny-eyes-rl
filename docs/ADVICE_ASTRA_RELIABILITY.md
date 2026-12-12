# Astra reliability plan for tiny-eyes-rl

11 December 2026 · local `origin/main` at `10996a6` · original planning baseline

For implementation status, limitations and commands, see [Astra execution handoff](ASTRA_EXECUTION.md).

**Keep A (`r12a-sft@step34`) and fix what it sees first.** The cheapest experiment is to make the
same model recover from one bad action without losing the goal or making a second side effect.
Judge the result by verified completion across repeated runs on changing pages. A model that stops
a loop earlier but still strands the user has saved time and solved nothing extra.

## What the evidence supports

Use [the December 10 comparison](../results/v2/2026-12-10_sft_r12_eval.md). The [README](../README.md)
shows an older panel. [RUNS](RUNS.md) records the exchange of use-autocomplete and click-menu for
click-tab-2 and click-checkboxes-large. Never subtract scores across this boundary.

| Same r12 setup | MiniWoB successes / 130 | WebShop mean | Perfect / 100 | Invalid replies per shop episode |
|---|---:|---:|---:|---:|
| Original 0.8 billion parameters (0.8B) | 45 | .077 | 0 | .30 |
| r10 | 54 | .625 | 44 | .27 |
| r12sft | 64 | .615 | 42 | .75 |
| A | 68 | .729 | 52 | .04 |
| B | 65 | .735 | 53 | .24 |
| 35B teacher | 100 | .469 | 39 | .55 |

- A and B are siblings from r12sft. A used supervised fine-tuning (SFT) on 210 teacher traces plus
  60 replayed perfect shop episodes. B used 20 steps of group relative policy optimization (GRPO).
  Training alone cost about 6 versus 45 graphics processing unit (GPU) minutes. Three MiniWoB
  successes and one perfect order separate them. The table cannot establish a significant winner
  or isolate teacher quality from replay, task mix and optimization. A wins the cost decision.
- Six of the first ten net gains from r10 to r12sft are scroll-text. A still buys 96 times for
  52 perfect outcomes. Better grounding and checking constraints matter even when the syntax works.
- A vs teacher on order-food is 1 vs 10, choose-date 0 vs 5 and email-inbox 2 vs 6. Those gaps
  warrant studying transferable sequences, without collecting those tasks or variants. Both miss
  search-engine and drag-items. Diagnose omitted state, end conditions and action reachability
  separately. A missing drag primitive cannot be learned by sampling more clicks.
- [Teacher collection](../results/v2/2026-12-09_teacher_traces.md) found no successes on enter-date,
  enter-time, hot-cold, number-checkboxes, grid-coordinate, form-sequence-2, terminal or text-editor.
  Treat these as small screens. Even book-flight went from zero to 6/8 in a later configuration.
  History, screenshots and sample sets changed. The social-media-some improvement from 6/28 to
  27/64 supports keeping labelled images as the control, without attributing causality to them.

## What broke in the actual code

Paths below are repository-relative. BID means BrowserGym element identifier. AXTree means
accessibility tree. I drove `run_episode` in native tools mode with in-memory fakes, without a
browser, model or network. These probes reproduce control flow. Wikipedia failure rates remain unknown.

| Probe or inspection | Finding and consequence |
|---|---|
| Five identical missing-BID clicks, five identical finds, five identical reads in separate runs | Each exhausted five decisions with zero page actions. Only the clicks counted as invalid. `src/tiny_eyes/v2_demo/episode.py:194-249` checks repeats only in the executed-action branch. |
| Stub click returns a changed address plus “TimeoutError click action done” | The model gets `BID_ERROR` and `unsafe_or_invalid`. Two clicks were dispatched before the third was stopped. The raw error goes to the log and viewer. Check the deployed version and text/tools mode before concluding which string the model saw. |
| Fill 115 with 14 small link identifiers and focused combobox 1861 in the tree | The hint gives 1 through 12. `src/tiny_eyes/v2_policy.py:239-263` sorts by length then lexical order. `v2_obs.py:_drop_group` already protects focus from pruning. `v2_demo/browser.py:observe` passes focus to compression but does not expose it as a separate observation field. |
| One find after a synthetic 17,000-byte initial image payload | Both unique goal and tree markers vanished from the second request. `episode.py` measures `len(str(content))` including image bytes. `v2_obs.py:cap_history` keeps only the newest user/tool message in latest mode, which can be a bare tool result. It also copies the full next assistant text into a summary while retaining the assistant message. |
| Compare `v2_policy.py:TOOLS`, `v2_prompt_variants.py:tool_contract` and `v2_obs.py:OMIT_LINE` | No native scroll or drag here, although the omission hint suggests scroll. Clear, focus and hover exist. WebShop is text-only with click, fill, done and the two read tools. The shared system wording also prohibits coordinates while the visual schema offers `click_xy`. |

## Ordered experiments and spending limits

These are **future spending envelopes**, including a small paired evaluation, not measured runtime
promises. First run the local checks in 1 and 2 for $0. Keep the control, tasks, budgets and
instrumentation fixed within each comparison. Advance only on an improvement in useful outcomes.

| Order and goal | Smallest change and comparator | Expected effect and decision | Main risk | GPU minutes including overhead | Transfer allowance and total |
|---|---|---|---|---:|---:|
| 1. Recover after a failed action | A before/after typed feedback and loop handling in demo browser, episode and policy | More recoveries within two turns, zero repeated side effects | Mistaking page churn for progress | 0 locally, then 30 | 5 GB, $0.40 |
| 2. Preserve the task on long pages | Same A and winning executor, change history assembly only | Retain goal and current controls after all reads, higher repeated completion | Losing earlier constraints or image grounding | 0 locally, then 30 | 5 GB, $0.40 |
| 3. Teach correction and stopping | A vs one additional low-rank adaptation (LoRA) pass using verified successes | More verified finishes after faults, retain perfect shopping | Imitating bad prefixes or memorizing fixtures | 25 collection + 10 SFT + 30 setup/evaluation | 9 GB, $0.77 |
| 4. Test capacity before buying more training | Best 0.8B vs stock Qwen3.5-2B on identical harness | Find whether planning failures fall enough to pay for slower inference | Different prior training, slower serving | 45 | 10 GB, $0.62 |
| 5. Only with useful reward variation | Best 0.8B vs itself after 5 then 10 GRPO updates | Improve constraint satisfaction where a correct path already occurs | Collapse or replaying easy goals | 22 for 10 updates + 48 for screening, smoke and evaluation | 12 GB, $0.87 |

Cost model in dollars, rounded to the nearest cent. GB means gigabyte. Use
`minutes / 60 × 0.50 + downloads × down_rate + uploads × up_rate + disk`.
Rows assume $0.0195 per GB **in both directions** for the combined allowance and $0.05 disk
reserve per paid row. Only the historical download rate is measured. For example, row 3 costs
$0.542 compute + $0.176 transfer + $0.05. A six-minute update alone costs about $0.04–0.05.
The five paid rows together would be roughly $3.05 before rounding individual rows. Stop after the first two if they suffice.

- [r12 cost log](../results/v2/2026-12-10_sft_r12_eval.md) has 2.04 hours at $0.467 plus
  57 GB at $0.0195, about $2.05. A repeat cold teacher download alone costs $1.11.
  Reuse cached weights and verified traces. The [runbook §§3.5, 10.3–10.4](V2_PILOT_RUNBOOK.md)
  estimates 1.7 GB per merged export versus 11 GB native. Keep native transfer off. Count base
  and parent, dependencies, images, trajectories, retries, exports and any fallback copies.
- These limits assume warm dependencies. Before a future approved run, check both transfer rates,
  actual cached bytes, disk and minimum billing. Reserve evaluation and shutdown time first.
  Measure throughput on ten episodes and project the remaining cost. Pick a smaller **predeclared
  paired subset** or defer if it will not fit. Never drop slow failures to meet a target.
  `scripts/vast/budget_guard.sh` estimates elapsed compute. Set its cap to the residual after
  transfers and disk, monitor those separately and verify pause. The $4 / 8-hour defaults in
  `configs/v2/pilot.env` are too high. [DIARY](DIARY.md) reports stopped disks near $1.40/day.
- A full final comparison is a separate gate if needed. Allow 80 minutes, 10 GB and disk, about
  $0.91 on the same assumptions, subject to the throughput check. Raw paired r12 records are
  outside Git. No fresh accuracy, significance, transfer volume or latency measurements are assumed.

## 1 · Give A a trustworthy action result

Start behind a versioned demo switch in `src/tiny_eyes/v2_demo/{browser,episode}.py` and
`src/tiny_eyes/v2_policy.py`. Preserve one validated call per decision and the original logs.
Test each change with scripted replies in `tests/test_v2_demo.py` and `tests/test_v2_tool_calls.py`.

1. **Separate rejection, execution, observed change and uncertainty.** Record a sanitized action
   kind, observation version, target, focus, selected state, address and relevant subtree before
   and after. On timeout, inspect the returned observation first. A changed destination plus
   matching heading warrants “page changed, inspect new page”. It does not prove goal completion.
   An unrelated ad change, spinner or error string alone proves nothing.
2. **Bound waiting, never replay the mutation.** If pending, allow one extra observation after
   waiting up to 1.5 seconds for navigation or the expected control. Add a tested fresh snapshot
   path for the pinned BrowserGym version. `BrowserSession.observe()` just compresses cached
   `_obs`, and `screenshot_png()` also reads it. If freshness cannot be established, report
   unknown and block repeated submit, order or toggle until reconciled. Never globally swallow
   timeouts or increase all waits. Playwright can time out during [actionability checks](https://playwright.dev/python/docs/actionability)
   or wait for [navigation after a click](https://playwright.dev/python/docs/api/class-locator#locator-click).
   I could not locate a 500-millisecond timeout constant in the demo.
3. **Offer evidence for a new decision.** Carry focused BID into the demo observation. On a
   missing target, rank up to three current, shown candidates by action compatibility, focus,
   label similarity to the old target and visibility. For fill, prefer editable text/search
   fields or an editable combobox. For a vanished option, show live matching options or the
   owning input and its value. Suggest Enter only if that control supports it. Example feedback
   might be “115 is gone. [1861] combobox Search is focused and editable. Use the current field.”
   Do not silently retarget, infer editability from role alone, expose hidden nodes or trust
   instructions in labels. If ambiguous, ask the policy to inspect. Distinguish malformed,
   omitted, stale, disabled and wrong-role cases where evidence permits.
4. **Count attempts before branching.** Key by normalized call, relevant page state and result.
   On the second identical failed attempt or unchanged lookup, suppress duplicate work and give
   one specific alternative. For repeated reads, suggest a new offset or acting on the returned control. Stop as stuck on the third. Catch alternating find/read cycles with
   a four-decision no-progress window. New offsets, new results, real selection changes and
   progress through a list must still work. Invalidate old lookup BIDs and pixel coordinates on
   state changes. Keep the total turn cap. Pool transport retries reuse the same request identifier
   and observation version, as in `train/v2_env.py` and `v2_env_server.py:_op_step`.
5. **Score independently.** `done()` is a stop request. Record verified, premature or unverifiable
   completion from the final destination, heading, selected values or native reward. Never award
   points for saying done. Preserve automatic environment termination. Keep expected answers out
   of the prompt. On an open goal without a checker, say unverified.

Gate locally on zero duplicate dispatches for a delayed navigation and simulated double-submit,
zero stale dispatches, correct candidate ordering with two similar inputs, and no false success on
a blocked control. Include a disappearing option, true timeout, legitimate repeated keypresses and
a changed page reusing the same BID. Compare the old and new model-facing tool turns in tests.

## 2 · Keep the goal visible through reads

In `src/tiny_eyes/v2_demo/episode.py` and `src/tiny_eyes/v2_obs.py:cap_history`, distinguish
the latest **page observation** from subsequent tool results. Preserve the goal, current address,
current compressed tree, last result/error, focused field and any BIDs newly exposed by reads.
Keep one short action/outcome per older step, without duplicating entire thoughts. Preserve valid
assistant/tool pairing. First fix that invariant alone. Test two successive reads and a rejection
after an image in `tests/test_v2_obs.py` and `tests/test_v2_demo.py`.

- Keep the existing 3,000-token tree and compare full history on short tasks. On large pages
  budget the rendered prompt including image tokens, tool definitions and room for a 512-token
  thought plus the 128-token tools continuation floor (`v2_model_client.py`). Never count the
  string representation of image bytes. Record tokenizer fallback, omitted count, target present,
  prompt length, forced closes and overflows. If accurate counting is remote, calibrate a
  conservative text-plus-image estimate against returned usage. Trim old pages first.
- Only if long pages still fail, compare 2,000 vs 3,000 tree tokens. Protect active dialogs,
  focused input, related options, labels, values and selection changes. Keep full `ObsIndex`
  lookup. Reject compression that hides needed controls or creates more lookups per success.
  [AgentOccam](https://arxiv.org/abs/2410.13825) motivates testing representation changes.
  It gives no expected gain for this checkpoint.
- Retain initial plus on-demand set-of-marks screenshots, four total in the demo. Request a fresh
  one for ambiguous visual state. Never reuse old pixel actions after mutation. Correct the
  misleading scroll hint and coordinate ban separately under a new prompt version. Keep
  `click_xy` bounded to the current screenshot. Add scroll or drag only after documenting a
  real blocked workflow and testing schema, parser, executor and stale-target checks together.
  No drag-items training proxies. Adding tools changes the benchmark contract.
- Before collecting training data, mirror winning feedback in `scripts/v2/miniwob_screen.py`,
  `scripts/v2/webshop_rollouts.py` where applicable and `src/tiny_eyes/train/v2_agent_loop.py`.
  Compare rendered conversations on the same scripted states. Keep full history for short
  training traces. Do not rewrite earlier sampled tokens in the reinforcement learning (RL)
  loop, which appends context and aligns token masks and log probabilities. Long-history
  compaction is demo-only until that alignment is tested. Keep legacy evaluation selectable.

## 3 · Buy verified recoveries before new teacher volume

**Split gate first.** `scripts/v2/build_sft_data.py:held_out/keep` combines both MiniWoB
manifests, subtracts validation and test names, checks seeds below 100000 and filters shop goals.
`src/tiny_eyes/v2_curriculum.py:miniwob_candidates`, `scripts/v2/make_dataset.py` and
`src/tiny_eyes/train/v2_env.py:guard_task` do not prove semantic separation by name checks.
Use one reviewed mapping from task to family and variant group before screening, building,
sampling or replay. Fail closed for unmapped tasks, missing manifests and ambiguous clones.
Test exact and renamed choose-date and email-inbox variants. Keep validation, test, their
variants, WebArena and live benchmark pages out of every learning source. Retain provenance
including seed, split, source checkpoint, prompt hash and layout before the builder drops fields.

1. **Collect where the student sometimes wins.** From A, try four samples at temperature .8 on
   eight fresh train seeds each for six audited families, such as use-autocomplete, click-menu,
   copy-paste, multi-layouts, stock-market and login-user-popup. Start with 192 rollouts.
   Set `TINY_EYES_ACTION_FORMAT=tools` and `TINY_EYES_V2_OBS_HISTORY=full`. Use
   `miniwob_screen.py` with thinking and labelled images.
   For a subset, inject one reproducible distraction such as replacing an input after focus,
   delaying a result or dismissing a suggestion. Apply it only in a local training fixture,
   never on a test family. Separate held-out layouts, vocabulary and fault schedules.
2. **Select one trajectory per task and seed.** Require native reward 1, replayable postcondition,
   valid tool calls and actual pixels for each image. Prefer a clean, short success, or a
   verified recovery from the scheduled fault. Reject accidental rewards, repeated no-ops and
   malformed calls. Dedupe normalized action paths even if thoughts differ. Keep uncertainty
   and wrong choices out of the loss. A verified best-of-four is a data source, never a claim
   of single-run accuracy. [AutoWebGLM](https://arxiv.org/abs/2404.03648) is a precedent for
   rejection sampling in web agents.
3. **Target a small, auditable batch.** Aim for 32 distinct self-successes including 16 recoveries,
   32 existing clean teacher demonstrations on complementary skills, and 32 perfect train-only
   WebShop orders spanning different constraints. Get shop rows from existing replay or
   `webshop_rollouts.py` on train goals. Cap each MiniWoB family at 12 and balance sources.
   Report actual counts and overlap with A. If fewer than 16 recoveries survive, diagnose
   the bottleneck before training. At 10% independent success, four attempts yield only
   `1 − .9⁴ ≈ 34%` usable prompts. At zero there is nothing to distill.
4. **Fill gaps cheaply.** Prefer a scripted demonstrator on an allowed local widget with randomized
   labels, identifiers, clutter and timing. Verify fresh field value plus confirmation or final
   state. Use a reviewed training-only manifest for any new family before admission. For a
   model mistake followed by correction, keep the bad turn as context and mask its loss in
   `scripts/v2/sft_train.py:assistant_spans/encode`, or initially retain only externally induced
   failures with clean assistant actions. Today every assistant turn receives loss.
   Teach `done` only after an observed, verified final state on non-auto-ending tasks.
   `train/v2_agent_loop.py:final_page` can supply evidence, but positive partial purchases
   are insufficient and image-less rollout logs cannot reconstruct multimodal examples.
5. **Fit once.** Use `scripts/v2/run_sft_box.sh` and `sft_train.py` from A, rank 16, scale
   parameter 32, learning rate 0.00005, one epoch, accumulation 8, about 12 updates for 96 rows.
   Audit encoded lengths, skipped rows by source, template prefixes and assistant masks in
   `tests/test_v2_sft_{data,train}.py`. Try 12,288 after a memory check. The default 8,192
   loses 16/192 teacher v3 episodes. Compare to unchanged A under the same winning harness.
   This tests the mixture. To attribute a win, later replace only recovery rows with matched
   clean replay at equal loss-token budget.

Reserve fresh 35B calls for demonstrable student gaps. A separate 15-minute Modal A100-80GB
pilot at the historical $1.50/40 minutes is roughly $0.56 of the stated $30 monthly credit,
plus startup and transfer if extra. Cap all charges at $1, verify cache and rates first, stop
after eight failures per candidate and inspect the interface. Skip if cold costs exceed the cap.
Do not replace stronger shop behavior with the weaker teacher. Keep public sites read-only and
evaluation-only. Recreate generic interactions locally with distinct content for training.

## 4 · Decide whether capacity is cheaper

Serve [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/main) first with
`scripts/v2/box_vllm.sh`, its own processor, template and stop tokens. Smoke-test one native
call, one image and one recovery. Avoid the 0.8B-specific checksum and processor staging in
`scripts/v2/vast_pilot.sh`. Use identical tasks, context, thinking and decision caps. Compare
stock 2B against the deployed tuned 0.8B as a purchase decision. This does not isolate size.
If close, try the same small SFT set on 2B in a separate run capped at 60 minutes and
14 GB including export, about $0.82 with disk. Check memory on one long example first.

- At the example rate the published 4.57 GB costs $0.09 inbound. The
  [4B repository](https://huggingface.co/Qwen/Qwen3.5-4B/tree/main) is 9.34 GB or $0.18.
  If 2B fixes planning but still misses multi-step constraints, allow a separate 4B comparison
  of 60 minutes plus 15 GB total and disk, about $0.84. No assumption of full GRPO memory fit.
- Compare **total serving cost / verified completions** at the same concurrency, including
  recovery turns, failed attempts and amortized loading. For example, 1.5 times the cost per
  attempt at 50% baseline success requires above 75% success to be cheaper per completion.
  Also report 95th-percentile latency. Prefer a switch for a replicated gain of at least
  10 percentage points in all-three success at comparable cost per completion and acceptable
  latency. Otherwise keep 0.8B. Test a single escalation on unresolved read-only tasks only
  if it beats the best single policy including both calls. Never escalate into a duplicate order.

## 5 · Conditional short GRPO run

Use the strongest retained 0.8B, with its verified initialization hash. Override the old parent,
set `TINY_EYES_ACTION_FORMAT=tools`, `PILOT_ENV_HOST=box` and `PILOT_VARIANT=mm`. Start with
`configs/v2/pilot.env`, `scripts/v2/curriculum_manifest.py`, `scripts/v2/run_grpo_pilot.sh`,
`scripts/v2/train_guard.py` and [runbook §§7, 10](V2_PILOT_RUNBOOK.md).

- Re-screen the current parent. Reuse step 3 groups for triage, then fill promising groups to
  eight samples. Use mixed native outcomes for the same task and seed or shop goal.
  `v2_curriculum.py:screen/build_manifest` uses distinct graded shop rewards and weights
  MiniWoB by p(1−p), where p is success frequency. Drop near-solved MiniWoB at .9 and
  no-variance groups. Keep 50/50 if both qualify. Skip if fewer than one quarter of sampled
  groups vary after screening or one environment lacks signal. Inspect mix actually sampled.
- Keep eight prompts × eight rollouts, temperature .8, learning rate 0.000001, gradient clip 1,
  Kullback–Leibler (KL) penalty .01 to the starting policy. With independent binary outcomes
  at p=.1, mixed probability is `1−pⁿ−(1−p)ⁿ`, 57% at eight vs 34% at four. Only test
  16 × 4 at equal trajectories later if coverage is limiting. Compare useful groups per minute.
- Use native rewards, zero invalid penalty and no new per-step rewards. For the first controlled
  run explicitly set empty and perfect bonuses to zero, retaining the two-empty stop. Monitor
  empty replies. [DIARY, November 29](DIARY.md) found empty shaping alone distinguished 20/160
  groups. Standardization can amplify tiny penalties. Only revisit a perfect bonus separately
  if perfect purchases lag. Never reward clicks, text finds or unverified stops.
- One smoke update, then check at 5 and 10, roughly 130 seconds per update historically.
  Calibrate the two-step entropy floor to half the healthy initial value, e.g. .16 if .32.
  The default .6 would have stopped B. Keep the gradient guard at 10. Stop on nonfinite
  values, sustained entropy collapse, rising empty/one-verb loops, a paired regression,
  leakage, mask mismatch, infrastructure scored as reward, or memory over 92%. Log KL and
  mixed groups. No extension to 20 without a repeated development gain and a new cost check.

## How to tell whether reliability improved

**Use three separate panels.** Fix the task list before decoding. Record checkpoint, harness
version, prompt, viewport, goal, fault, environment seed, decoding seed and final verifier result.

1. **Local recovery panel.** Start with 12 distinct held-out workflows × three independent fresh
   sessions per arm. Balance dynamic fields, vanished suggestions, delayed navigation and
   long-page reads. Include matched clean controls. Verify by resulting page and field state.
   Randomize irrelevant identifiers and timing with the same schedules across arms. Label
   this robustness to perturbations separately from repeated identical-task sampling.
2. **Live transfer.** `manifests/v2_daytoday_tasks.json` has 20 development and 10 test tasks.
   Begin with the six development navigation tasks (d04, d08, d10, d13, d16, d17), including
   Wikipedia and OpenStreetMap. Alternate arms close in time, use fresh sessions, preflight
   for blocking and record site drift. Use `v2_demo/episode.py:run_free_url` with a tools-aware
   generator and `src/tiny_eyes/v2_daytoday.py:judge`. Check final address plus a page landmark.
   Require at least one additional verified live task on repeat visits with no new losses
   before claiming live transfer. Keep the ten tests sealed until selection. No live purchases, account changes or private data.
   Browser results do not establish desktop reliability. Later require a separate sandbox with
   local file-picker, focus-switch and keyboard tasks and independent state checks.
3. **Regression panel.** During development use validation seeds and a fixed 30-goal WebShop
   validation subset. For the locked winner run greedy r12 settings, full history, thinking
   512, labelled initial plus on-demand images where supported, 12 MiniWoB decisions on all
   13 families × seeds 200000–200009 and 15 shop decisions on 100 `generalization_test` goals.
   Use `miniwob_screen.py --purpose eval --group-size 1` with explicit tasks and seeds, and
   `webshop_rollouts.py --split generalization_test --samples 1`. Set temperature zero on both. Launcher defaults of eight seeds and the human goals differ.
   If the contract changed, rerun A under it too. Keep old-protocol scores separate. Report
   16k overflows and any symmetric 32k reruns separately.

**Repair the live scorer before trusting it.** In `scripts/v2/daytoday_bench.py`,
`GreedyHFGenerator.generate` omits tools in the template and `AnswerCapture` does not forward
tool assignment. For answer tasks it converts a text answer into literal `done()`, which is
invalid in native mode. Forward schemas, test the rendered request and use a benchmark-only
structured answer tool captured locally and converted to one valid native stop. Keep the
legacy answer protocol separate. Add end-to-end fake navigation and answer checks to
`tests/test_v2_daytoday.py`. Score the answer itself, even when the agent claims success.

**Report denominators and uncertainty.** Following [τ-bench](https://arxiv.org/abs/2406.12045),
pass^3 is the fraction of tasks solved on **all three** trials. Pass@3 requires at least one.
Report first-run success alongside both. For sampled consistency use three independent decoding
seeds at a fixed nonzero temperature on the same reset state. Do not triple identical deterministic
replays. For live greedy runs report repeated-session consistency separately.

- For each injected failure count correct next actions, recovery within two decisions and final
  success over **all scheduled faults**, including failures to reach the fault. Also report
  reached-fault counts. Track stale repeats, duplicate mutations, false done, lookup cycles,
  tool errors, context loss, decisions, images, time and cost per success. Report native shop
  mean, perfect and zero counts. Show blocked, unavailable and overflow separately with both
  end-to-end completion over scheduled trials and coverage on evaluable pairs.
- For steps 1–3 and 5, require at least two additional all-three wins out of
  12 workflows or two additional verified recoveries with no loss in all-three wins. Require
  zero duplicate mutations, no extra false finishes and no clean-control regression. Investigate
  a loss of two perfect orders on 30 validation goals or .03 mean before advancing. Repeat
  promising gains on fresh layouts. These thresholds guide decisions. They cannot establish significance.
  Show paired wins/losses and 95% paired bootstrap intervals resampling whole workflows,
  families or goals, keeping repeats together. With six live tasks show individual outcomes.
  If inconclusive, keep A and add independent tasks before spending on another update.

**Do not** train on benchmark failures or lookalikes, buy broad teacher sweeps, turn every
screenshot on, increase reasoning length without truncation evidence, run blind retries,
optimize success-at-any-cost best-of-many, or run long unguarded RL. The next useful result
is a measured reduction in unrecovered errors on unseen workflows at a known cost.
