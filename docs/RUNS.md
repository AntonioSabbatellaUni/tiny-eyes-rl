# v2 runs

One row per GRPO run, Qwen3.5-0.8B with thinking. The story behind each run is in [DIARY.md](DIARY.md).

**Naming.** New runs are `r<NN>-<change>`: a sequence number and the one thing that differs from the parent
run (for example `r11-bigbatch`). Launch with `--run <name>`: the launchers otherwise default to a timestamped `v2pilot-*` name, and `{run}` in `PILOT_HF_REPO` expands to it literally. For old runs, scripts need the HF name, not the alias. A checkpoint is `<run>@step<N>`, for example `r10-drop-dblclick@step30`.
Weights live in the private HF repo `Antonyo/tiny-eyes-v2-<HF name>`, on branch `step<N>`.
Older runs keep their original HF name, listed in the "HF name" column. "?" marks details not recorded in the DIARY.

**Curriculum rule.** MiniWoB families are sampled in proportion to their learnability p(1-p), where p is the
screen success rate of the parent checkpoint (highest at p = 0.5; GRPO learns nothing from tasks always or never
solved). Source: Foster et al. 2025, *Learning to Reason at the Frontier of Learnability*
([arXiv:2502.12272](https://arxiv.org/abs/2502.12272)), after *Prioritized Level Replay* (Jiang et al. 2020,
[arXiv:2010.03934](https://arxiv.org/abs/2010.03934)). Implemented in `src/tiny_eyes/v2_curriculum.py`, used from r11.

**Eval columns.**
- *Wide eval* is the frozen Modal eval: 13 MiniWoB test families x seeds 200000-200009, plus 13 human WebShop goals.
  It reports MiniWoB successes / 130, then WebShop mean reward.
- *Val* is the in-training veRL validation, greedy, on the same rows at every validation step.
  Until r09 the panel was 2 MiniWoB families x 12 seeds plus 24 WebShop goals.
  From r10 it also covers 13 test families x 8 dev seeds and 100 WebShop goals (#60).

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
  r10 -- "@step30" --> r12sft["r12sft (SFT)<br/>teacher + WebShop traces<br/>64/130, WebShop 0.62"]
  r12sft -- "@step32" --> r12a["r12a-sft (SFT)<br/>35B skill-family traces<br/>68/130, WebShop 0.73"]:::latest
  r12sft -- "@step32" --> r12rl["r12-rl (GRPO)<br/>20 steps<br/>65/130, WebShop 0.74"]:::latest
  r12a -- "@step34" --> r13["r13-recovery-sft (SFT)<br/>recovery traces<br/>dev only, mixed"]
  r12a -- "@step34" --> r13a["r13a-teacher (SFT)<br/>35B traces, live + self-hosted<br/>gate not met"]
  r12a -- "@step34" --> r14b["r14b-teacher (SFT)<br/>full 35B MiniWoB episodes<br/>63/130, same as A"]
  r14b -- "@final" --> r15b["r15b-variety (SFT)<br/>five more task types<br/>dev 27/90, A 30/90"]
  r12a -- "@step34" --> r15["r15-variety (SFT)<br/>same data as r15b<br/>dev 24/90"]
  classDef dead fill:#eee,stroke:#999,color:#777
  classDef ref fill:#dff3e4,stroke:#2e8b57
  classDef latest fill:#dbe9ff,stroke:#2a78d6
```

Arrows start at the parent checkpoint; dashed arrows are parents the DIARY does not record. Grey runs were dead ends.

| run | date | HF name | parent | change vs parent | GPU, steps, cost | result | best |
|---|---|---|---|---|---|---|---|
| r01 | 2026-11-25 | v2pilot1 | base | first v2 run (text BID actions) | L40, 20 | regressed: MiniWoB 9 → 2/39 (harness bugs) | — |
| r02 | 2026-11-25 | v2pilot2 | base | r01 harness bugs fixed | L40, 20, $0.60 | train reward 0.29 → 0.51; MiniWoB test below base | — |
| r03 | 2026-11-26 | v2pilot3 | r02@step20 | thinking on (512-token budget) | L40, 20 | MiniWoB 11/39 = base | — |
| r04 | 2026-11-27 | v2pilot4-fast10 | r03? | ? | ?, 10 | MiniWoB 15/39, WebShop 0.63 | r04@step10 |
| r05 | 2026-11-28 | v2pilot5 | r04@step10 | 12 turns, prompt 4096, curriculum | 6000 Ada, 20 | collapsed onto `fill()` (entropy 0.9 → 0.46) | — |
| r06 | 2026-11-29 | v2pilot6 | ? | KL 0.01 to init, curriculum without near-solved tasks | 4090 48GB, 20 | stable, eval flat; learned empty `<think>` replies | — |
| r07 | ? | v2pilot7 | ? | ? | ?, ≥10 | wide eval 51/130, WebShop 0.641 | r07@step10 |
| r08 | 2026-12-03 | v2pilot8 | r07@step10 | WebShop perfect-purchase bonus 0.5 | Vast, 20, ~$1 | wide eval 53/130, WebShop 0.788 (13/13 buys) | **r08@step20** (reference) |
| r09-tools | 2026-12-06 | v2tools-p1 | r08@step20 | native Qwen tool calls; envs on the GPU box | L40S, 40, ~$1 | val WebShop 0.23 → 0.75 (s30); click-button-sequence 0.92 → 0 (`dblclick`) | r09@step10 |
| r10-drop-dblclick | 2026-12-08 | v2tools-p2 | r09@step10 | no `dblclick` tool (#58), dev val panel (#60) | CMP 170HX, 30, ~$0.6 | val step 0 → 30: WebShop 0.40 → 0.77; click-button-sequence 0.92 → 1.0; 13 test families (dev seeds) 0.35 → 0.40 | r10@step30: frozen 45/130, WebShop 0.722 (51 perfect) |
| r11-more-miniwob | 2026-12-08 | r11-more-miniwob | r10@step30 | MiniWoB curriculum by learnability p(1-p), 9 new families (#65) | CMP 170HX, 14 of 30 (entropy guard 0.25), ~$0.5 | frozen 46/130, WebShop 0.695: no clear improvement over r10 | r11@step10 |
| r12sft | 2026-12-10 | r12sft | r10@step30 | LoRA SFT: 192 teacher v3 traces + 60 r10 perfect WebShop (no RL) | CMP 170HX, 32 SFT steps, ~$2.1 with 4 evals | frozen 64/130, WebShop 0.615 (42 perfect); r10 same setup 54/130 | r12sft@step32 |
| r12a-sft | 2026-12-10 | r12a-sft | r12sft@step32 | LoRA SFT: 210 Qwen3.5-35B traces, 14 skill-matched train families + 60 WebShop (no RL) | CMP 170HX, 34 SFT steps, ~6 min | frozen 68/130, WebShop 0.729 (52 perfect) | r12a-sft@step34 |
| r12-rl | 2026-12-10 | r12-rl | r12sft@step32 | GRPO, curriculum from an r12sft screen (`v2_curriculum_r12-rl`), entropy guard off | CMP 170HX, 20, ~$2.05 with A (~$1.10 bandwidth) | frozen 65/130, WebShop 0.735 (53 perfect) | r12-rl@step20 |
| r13-recovery-sft | 2026-12-13 | r13c_sft | r12a-sft@step34 | LoRA SFT, 96 examples: 18 rejected-click + 14 repeated-focus recoveries from A, 32 q35b teacher, 32 perfect WebShop; injected turns zero loss | Modal L40S, 12 SFT updates, ~$1.0-1.2 with dev evals | dev only: stale 32/36 (A 30), repeat 34/36 (A 35), WebShop perfect 16/30 (A 15); keep A | Modal volume `hf_r13c_sft` (not on HF) |
| r13a-teacher | 2026-12-21 | r13a-teacher_sft | r12a-sft@step34 | LoRA SFT, 471 rows: 183 Qwen3.6-35B rows (126 tasks, 14 sites) + replay | Modal, 59 SFT steps, ~$0.45 (estimate, ~$0 bandwidth) | dev only: live 11 vs A 13 on 36 of 57 pairs, WebShop 0.664 vs A 0.710 on 29 goals; no MiniWoB; keep A | Modal volume `hf_r13a-teacher_sft` (not on HF) |
| r14b-teacher | 2026-12-22 | r14b-teacher_sft | r12a-sft@step34 | LoRA SFT, 202 rows: 72 full Qwen3.6-35B MiniWoB episodes (9 train families) + 60 WebShop + 70 skill replay | Modal L40S, 26 SFT steps, ~4 min | test families 63/130 vs A 63/130 (same setup); trained families, new seeds 52/135 vs A 35/135; WebShop not run; keep A | Modal volume `hf_r14b-teacher_sft` (not on HF) |
| r15b-variety | 2026-12-23 | r15b-variety_sft | r14b-teacher_sft | LoRA SFT, 202 rows: 36 new Qwen3.6-35B wins (5 types not in r14b, 4 already in r12sft) + 36 from r14b + 60 WebShop + 70 skill replay | Modal L40S, 26 SFT steps, ~$1.3 with collection and dev exams (estimate, ~$0 bandwidth) | dev exam, 6 types not in the r14b/r15b data (form-sequence-3 was in r12sft): r15b 27/90, r14b 23/90, A 30/90; keep A | Modal volume `hf_r15b-variety_sft` (not on HF) |
| r15-variety | 2026-12-23 | r15-variety_sft | r12a-sft@step34 | LoRA SFT, the same 202 rows as r15b, from A instead of r14b | Modal L40S, 26 SFT steps, ~$0.45 with the dev exam (estimate, ~$0 bandwidth) | dev exam: 24/90, A 30/90 (2 won, 8 lost); keep A | Modal volume `hf_r15-variety_sft` (not on HF) |
| r16 | 2026-12-26 | r16 | r12a-sft@step34 | GRPO, curriculum from a screen of A (`v2_curriculum_r16`: 13 MiniWoB types, 48 WebShop goals) | CMP 170HX, 20, ~$0.67 + ~$0.40 Modal exams (~$0 bandwidth) | dev exam: WebShop 0.792 vs A 0.716 (30 goals not in training, 13 of them on a product seen in training), MiniWoB 57/90 vs A 55/90; not confirmed on 160 new goals (r17 page): 0.646 vs A 0.682; keep A | r16@step20 |
| r17 | 2026-12-27 | r17 | r12a-sft@step34 | GRPO with the agent settings that r16 lost (#128) and harder WebShop goals (`v2_curriculum_r17`: 13 MiniWoB types, 96 goals) | CMP 170HX, 20, $1.09 + ~$0.40 Modal (~$0 bandwidth) | 160 new WebShop goals 0.658 vs A 0.682, MiniWoB 55/90 vs A 55/90; keep A | r17@step20 |

**Frozen panel change from r12.** `use-autocomplete` and `click-menu` moved from MiniWoB test to the train
candidates (SFT/RL targets); `click-tab-2` and `click-checkboxes-large` (variants of test families, never trained)
joined the test list. Still 13 test families, but MiniWoB frozen numbers before r12 are not 1:1 comparable with r12+.

## Smoke and bench runs

They test the pipeline, not the model.

| name | date | tested | outcome |
|---|---|---|---|
| v2tools-smoke | 2026-12-06 | r08@step20, native tools, envs on the box | 112/112 episodes, pipeline OK |
| cmp-bench | 2026-12-06 | CMP 170HX hosts | never reached running |
