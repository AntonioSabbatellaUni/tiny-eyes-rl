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
  r06 -.-> r07[r07 v2pilot7<br/>51/130]
  r07 -- "@step10" --> r08[r08 v2pilot8<br/>53/130, WebShop 0.79<br/>REFERENCE]:::ref
  r08 -- "@step20" --> r09[r09-tools<br/>native tools<br/>dblclick bug]
  r09 -- "@step10" --> r10[r10-drop-dblclick<br/>val WebShop 0.40→0.77]:::latest
  classDef dead fill:#eee,stroke:#999,color:#777
  classDef ref fill:#dff3e4,stroke:#2e8b57
  classDef latest fill:#dbe9ff,stroke:#2a78d6
```

Arrows start at the parent checkpoint; dashed arrows are parents the DIARY does not record. Grey runs were dead ends.

| checkpoint | role | eval | MiniWoB test families | WebShop |
|---|---|---|---|---|
| r08@step20 (HF `v2pilot8@step20`) | reference | frozen wide eval | 53/130 | 0.788 (13 human goals) |
| r09-tools@step10 (HF `v2tools-p1@step10`) | parent of r10 | in-training val, step 0 of r10 | 0.35 (dev seeds) | 0.40 (100 goals) |
| r10-drop-dblclick@step30 (HF `v2tools-p2@step30`) | latest run | in-training val, step 30 | 0.40 (dev seeds) | 0.77 (100 goals) |

The two eval types use different panels, so compare rows only within the same eval. A frozen eval of base,
r08 and r10 on the same episodes is running.

![r10-drop-dblclick: training reward per GRPO update](docs/figures/r10-drop-dblclick_reward.png)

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
