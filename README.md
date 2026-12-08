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

- **Reference checkpoint: r08@step20** (HF `Antonyo/tiny-eyes-v2-v2pilot8@step20`). Wide eval: 53/130 MiniWoB test,
  WebShop mean reward 0.788 (13/13 buys).
- **Latest run: r10-drop-dblclick** (from r09@step10): native tool calls without `dblclick`. In-training validation,
  step 0 → 30: WebShop 0.40 → 0.77, MiniWoB test families on dev seeds 0.35 → 0.40. Frozen eval against base and
  r08 pending.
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
