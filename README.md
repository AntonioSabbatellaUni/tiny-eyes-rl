# tiny-eyes-rl

> **Goal:** teach a tiny LLM to use a computer through tiny eyes. It sees the screen only
> through a 21 MB vision model ([Mirage](https://huggingface.co/Cactus-Compute/mirage)),
> acts with mouse and keyboard at pixel coordinates, and learns with RL. No DOM, no big VLM.
> The question: **how far can a cheap, fast, pixel-only agent go?**

```
browser (Playwright) ──screenshot──► Mirage ──► text observation (texts/objects + pixel centres)
        ▲                                              │
        │ mouse/keyboard at coordinates                ▼
        └──────────── action ◄──────────── policy (Qwen3.5-0.8B, capped thinking) — runs OUTSIDE
reward: from the page DOM / task state (the policy never sees the DOM)
```

## Scope
- **Environments:** MiniWoB++ (text-based tasks only, browser zoomed in) and WebShop (small ~1k product set).
- **Policy:** Qwen3.5-0.8B with capped thinking, served from an OpenAI-compatible endpoint
  (vast.ai GPU or another machine). The model is never run inside these containers.
- **Training:** SFT warm start, then GRPO on vast.ai.

## Dev
```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/ruff check . && .venv/bin/pytest
```
CI (GitHub Actions) runs lint + unit tests on every push/PR. Unit tests need no Mirage, browser or model.

## Infra
- Everything runs in OrbStack/Docker containers, so nothing is installed on the host.
- Resource cap for the env stack: **1 vCPU, 4 GB RAM, ≤10 GB disk**.
- Services: `env` (Chromium + Playwright + MiniWoB + Mirage + HTTP Gym API) and `webshop`.
- Mirage telemetry off: `CACTUS_TELEMETRY=0`.

## Data & results
| What | Where |
|---|---|
| Code + configs | git |
| Every run (trajectories, logs, screenshots) | `runs/` as JSONL, **not in git** |
| Benchmark summaries | `results/*.csv` / markdown tables, **in git** |
| Raw data worth keeping/sharing (and SFT data) | Hugging Face Hub, private dataset |
| Training curves (GRPO) | W&B (later) |
| Analysis | DuckDB straight on JSONL/Parquet (no DB server) |

No Git LFS, no database server.

```
runs/<date>_<name>/
├── config.yaml        # model, tasks, seeds, thinking cap, Mirage version
├── trajectories.jsonl # one line per step: obs, thinking, action, reward, latency, tokens
├── metrics.json       # success rate, mean steps, latency/step, ...
└── screens/           # sampled screenshots only
```

**Screenshots (keep disk small):**
- Mirage always gets the **lossless screenshot in memory**: compression artifacts hurt OCR, so what is saved is never what the model saw.
- Saved copies are **WebP, quality ~50**, which is usually tens of KB instead of hundreds for a PNG.
- Save **only a sample**: every step of failed episodes, first and last step of successful ones.

## Roadmap
- [ ] 1. `env` container + MiniWoB: Mirage OCR readable on zoomed pages; one task end-to-end with a scripted policy
- [ ] 2. `webshop` container: one task end-to-end with a scripted policy
- [ ] 3. HTTP env API (`reset` / `step`) + external LLM policy baseline (0.8B vs a strong API model as ceiling)
- [ ] 4. Failure analysis: perception vs policy errors
- [ ] 5. SFT + GRPO on vast.ai
- [ ] 6. Benchmark: success rate, steps, latency/step, tokens; 0.8B before vs after RL, vs strong API model, per task family

Full background, Mirage API notes and test results: Obsidian note
`ideas/mirage-web-rl/Handoff - Mirage web agent RL environment.md`.
