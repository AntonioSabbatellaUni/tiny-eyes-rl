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
  r10 -- "@step30" --> r11["r11-more-miniwob<br/>p(1-p) curriculum<br/>no clear gain over r10<br/>entropy stop"]:::latest
  classDef dead fill:#eee,stroke:#999,color:#777
  classDef ref fill:#dff3e4,stroke:#2e8b57
  classDef latest fill:#dbe9ff,stroke:#2a78d6
```

Arrows start at the parent checkpoint; dashed arrows are parents the DIARY does not record. Grey runs were dead ends.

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
