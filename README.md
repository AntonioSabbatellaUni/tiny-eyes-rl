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

v2pilot2 (Qwen3.5-0.8B, 20 GRPO updates, MiniWoB + WebShop): training reward 0.29 (updates 1–10) → 0.51 (11–20).
Held-out results so far are mixed (day-to-day 0/10 → 2/10, MiniWoB test below base); next run adds thinking.

![v2pilot2: training reward per update](docs/figures/v2pilot2_reward.png)

Charts: `scripts/plot_progress.py train_<run>.log docs/figures` (veRL log) or the v1 CSV.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]" browsergym-miniwob==0.14.3
.venv/bin/ruff check .
.venv/bin/python -m pytest -q

# Preview the GPU smoke stage for an already-rented Vast instance.
scripts/v2/vast_pilot.sh --instance INSTANCE_ID --variant axtree --stages smoke --dry-run
```

See the [v2 specification](docs/SPEC_V2.md), [GPU pilot runbook](docs/V2_PILOT_RUNBOOK.md),
and [live demo guide](scripts/demo/README.md).
