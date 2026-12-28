![tiny-eyes-rl pixel-art banner showing an agent clicking a browser button](docs/figures/tiny-eyes-banner.webp)

# tiny-eyes-rl

Train a small Qwen model to use a browser with GRPO. v2 uses BrowserGym
accessibility trees and element-ID actions, with screenshots in the multimodal variant.

## v1 (closed)

The Mirage pixel-coordinate agent improved from **93/300 to 152/300** on 300
paired held-out episodes after 20 GRPO updates. See the [v1 tag](https://github.com/AntonioSabbatellaUni/tiny-eyes-rl/tree/v1)
for the code and paired evaluation.

![v1: held-out accuracy on 300 paired episodes](docs/figures/pilot1_eval300.png)
![v1: training reward per step](docs/figures/pilot1_train_reward.png)

## v2

A Qwen3.5-0.8B agent with thinking, trained with GRPO on MiniWoB and WebShop through accessibility-tree element IDs.

```mermaid
graph LR
  base([Qwen3.5-0.8B base])
  base --> r01[r01 v2pilot1<br/>regressed]:::dead
  base --> r02[r02 v2pilot2<br/>harness fixes]
  r02 -- "@step20" --> r03[r03 v2pilot3<br/>thinking on]
  r03 -.-> r04[r04 v2pilot4-fast10<br/>WebShop 0.63]
  r04 -- "@step10" --> r05[r05 v2pilot5<br/>collapsed on fill]:::dead
  r04 -.-> r06[r06 v2pilot6<br/>KL to init; empty think]:::dead
  r06 -.-> r07[r07 v2pilot7<br/>wide eval 51/130]
  r07 -- "@step10" --> r08[r08 v2pilot8<br/>wide eval 53/130, WebShop 0.79<br/>REFERENCE]:::ref
  r08 -- "@step20" --> r09[r09-tools<br/>native tools<br/>dblclick bug]
  r09 -- "@step10" --> r10[r10-drop-dblclick<br/>45/130, WebShop 0.72<br/>51 perfect]
  r10 -- "@step30" --> r11["r11-more-miniwob<br/>p(1-p) curriculum<br/>no clear gain over r10<br/>entropy stop"]
  r10 -- "@step30" --> sft[["SFT + RL runs<br/>(tree below)"]]:::latest
  classDef dead fill:#eee,stroke:#999,color:#777
  classDef ref fill:#dff3e4,stroke:#2e8b57
  classDef latest fill:#dbe9ff,stroke:#2a78d6
```

Arrows start at the parent checkpoint; dashed arrows are parents the DIARY does not record. Grey runs were dead ends.
Every run up to r11 is GRPO only. **r10@step30 is the last pure-RL checkpoint** and the root of every SFT run below.

Frozen eval, same episodes for every model (13 MiniWoB test families x 10 seeds; 100 unseen WebShop goals):

| checkpoint | MiniWoB test | WebShop mean | WebShop perfect |
|---|---|---|---|
| base Qwen3.5-0.8B | 36/130 | 0.088 | 0/100 |
| **r08@step20** (HF `v2pilot8@step20`, reference, text actions) | **52/130** | 0.519 | 15/100 |
| r10-drop-dblclick@step30 (HF `v2tools-p2@step30`) | 45/130 | **0.722** | **51/100** |
| r11-more-miniwob@step10 (HF `r11-more-miniwob@step10`) | 46/130 | 0.695 | 48/100 |

r10 beats r08 on WebShop (+0.20, 95% CI +0.14 to +0.27) but loses 7 MiniWoB episodes (use-autocomplete),
so r08 stays the reference. Details and paired tests: [results/v2/2026-12-08_frozen_eval_r10_r11.md](results/v2/2026-12-08_frozen_eval_r10_r11.md).

![r10-drop-dblclick: training reward per GRPO update](docs/figures/r10-drop-dblclick_reward.png)

![r11-more-miniwob: training reward per GRPO update (stopped at step 14)](docs/figures/r11-more-miniwob_reward.png)

**From r12: new panel and setup** (set-of-marks screenshots, `click_xy`, full observation history; `click-tab-2`
and `click-checkboxes-large` replace `use-autocomplete` and `click-menu` in the 13 test families), so these numbers
are not comparable 1:1 with the table above:

| checkpoint | training | MiniWoB test | WebShop mean | WebShop perfect |
|---|---|---|---|---|
| base Qwen3.5-0.8B | — | 45/130 | 0.077 | 0/100 |
| r10@step30 | GRPO | 54/130 | 0.625 | 44/100 |
| r12sft@step32 | r10 + SFT (teacher + own WebShop traces) | 64/130 | 0.615 | 42/100 |
| **r12a-sft@step34** | r12sft + SFT on 35B traces (6 min) | **68/130** | 0.729 | 52/100 |
| r12-rl@step20 | r12sft + 20 GRPO steps (45 min) | 65/130 | **0.735** | **53/100** |
| Qwen3.5-35B-A3B-FP8 (teacher) | — | 100/130 | 0.469 | 39/100 |

Teacher SFT on non-test families matches 20 GRPO steps at about 1/8 of the GPU time. Per-family tables and costs:
[results/v2/2026-12-10_sft_r12_eval.md](results/v2/2026-12-10_sft_r12_eval.md).

### From r10: SFT and RL mixed

From r12 the runs combine teacher SFT (imitating Qwen3.5-35B traces and the agent's own perfect WebShop purchases)
with GRPO. Run names follow `rNN-<change>`. Results files call r12a-sft "A", r12-rl "B" and r13-recovery-sft "C".

```mermaid
graph LR
  r10([r10@step30<br/>pure GRPO<br/>54/130, WebShop 0.625])
  r10 -- "SFT" --> r12sft["r12sft<br/>teacher + own WebShop traces<br/>64/130, WebShop 0.615"]
  r12sft -- "SFT @step32" --> r12a["r12a-sft (A)<br/>35B skill-family traces<br/>68/130, WebShop 0.729<br/>CONTROL"]:::ref
  r12sft -- "GRPO @step32" --> r12rl["r12-rl (B)<br/>20 GRPO steps<br/>65/130, WebShop 0.735"]
  r12a -- "SFT @step34" --> r13["r13-recovery-sft (C)<br/>recovery traces, 12 updates<br/>mixed: kept A"]
  r12a -- "SFT @step34" --> r13a["r13a-teacher<br/>35B traces from live and self-hosted sites, 59 steps<br/>gate not met: kept A"]
  r12a -- "SFT @step34" --> r14b["r14b-teacher<br/>full 35B MiniWoB episodes, 26 steps<br/>trained tasks up, new tasks equal: kept A"]
  r14b -- "SFT" --> r15b["r15b-variety<br/>five added task types, 26 steps<br/>dev exam 27/90, A 30/90: kept A"]
  r12a -- "SFT @step34" --> r15["r15-variety<br/>same data as r15b, 26 steps<br/>dev exam 24/90: kept A"]
  r12a -- "GRPO @step34" --> r16["r16<br/>RL, 20 updates<br/>dev exam: WebShop 0.792 vs 0.716, MiniWoB 57/90 vs 55/90<br/>not confirmed on 160 new goals: kept A"]
  r12a -- "GRPO @step34" --> r17["r17<br/>RL, right settings, harder goals<br/>160 new goals 0.658, A 0.682: kept A"]
  r12a -. "harness only, no training" .-> h["live harness modes<br/>recovery / history / progress<br/>no gain"]:::dead
  classDef dead fill:#eee,stroke:#999,color:#777
  classDef ref fill:#dff3e4,stroke:#2e8b57
```

- **Eval protocol v2-2026-12-11** ([#87](https://github.com/AntonioSabbatellaUni/tiny-eyes-rl/pull/87)): r12a-sft
  re-evaluated at 65/130 and WebShop 0.714 (54 perfect). This is the new baseline; the r12 numbers above use the
  older protocol. [results/v2/2026-12-12_astra_rebaseline_A.md](results/v2/2026-12-12_astra_rebaseline_A.md).
- **Harness modes on six live sites × 3 sessions**: legacy and recovery solve 3/6 tasks at least once, history 2/6.
  The `progress` cue (a hint after a useless click) gives 7/18 against 8/18 for recovery. The 0.8B mostly ignores
  corrective text. [results/v2/2026-12-13_progress_cue_live.md](results/v2/2026-12-13_progress_cue_live.md).
- **r13-recovery-sft** on dev panels (no frozen eval), with stock Qwen3.5-2B as an outside reference:

| dev panel | r12a-sft (A) | r13-recovery-sft (C) | Qwen3.5-2B stock |
|---|---|---|---|
| MiniWoB clean, solved / 36 | 33 | 32 | 33 |
| MiniWoB after a rejected click / 36 | 30 | 32 | 32 |
| MiniWoB after two repeated clicks / 36 | 35 | 34 | 14 |
| WebShop validation, perfect / 30 | 15 | 16 | 1 (4 context overflows) |

  C is not a clear gain, so r12a-sft stays the control. The trained 0.8B is far ahead of the stock 2B on WebShop.
  [results/v2/2026-12-13_r13_recovery.md](results/v2/2026-12-13_r13_recovery.md).
- **More SFT on 35B traces (r13a to r15)**: four runs, none better than A on tasks left out of training, so
  r12a-sft stays the control. Where a new run scores lower, the gap is too small to prove it is worse. Numbers are
  successes unless noted; the exams differ, so compare only within a row:

| run | A | new run | exam | details |
|---|---|---|---|---|
| r13a-teacher | 13 | 11 | 36 usable live pairs of 57 | [r13a](results/v2/2026-12-21_r13a.md) |
| r13a-teacher | 0.710 | 0.664 | WebShop mean reward, 29 goals | same file |
| r14b-teacher | 35 | **52** | 135 episodes, trained task types, new seeds | [r14b](results/v2/2026-12-22_r14b.md) |
| r14b-teacher | 63 | 63 | 130 episodes, 13 frozen test types | same file |
| r15b-variety (from r14b) | 30 | 27 | 90 episodes, 6 types left out of both runs* | [r15](results/v2/2026-12-23_r15b.md) |
| r15-variety (from A) | 30 | 24 | same 90 episodes* | same file |

\* One of the six, form-sequence-3, was in the data of r12sft, the parent of A. Without it: A 22, r15b 20, r15 20 of 75.

Training reward includes the train-only WebShop perfect-purchase bonus (up to +0.5), so it can exceed 1.

- Every run, its parent and its result: [docs/RUNS.md](docs/RUNS.md). History: [docs/DIARY.md](docs/DIARY.md).

Charts: `scripts/plot_progress.py train_<run>.log docs/figures` (veRL log) or the v1 CSV.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]" browsergym-miniwob==0.14.3 pillow pyyaml
.venv/bin/ruff check .
.venv/bin/python -m pytest -q

# Preview the GPU smoke stage for an already-rented Vast instance.
scripts/v2/vast_pilot.sh --instance INSTANCE_ID --variant axtree --stages smoke --dry-run
```

See the [v2 specification](docs/SPEC_V2.md), [GPU pilot runbook](docs/V2_PILOT_RUNBOOK.md),
[demo on Modal](docs/V2_DEMO.md) and [live demo guide](scripts/demo/README.md).
