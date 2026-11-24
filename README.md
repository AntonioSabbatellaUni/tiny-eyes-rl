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

## Run the env (OrbStack/Docker)
```bash
docker compose build   # ~1.5 GB image: Chromium + MiniWoB + Mirage baked in
docker compose run --rm env python scripts/scripted_eval.py 10          # scripted policy, 3 tasks x 10 seeds
docker compose run --rm env python scripts/llm_eval.py 10 512           # LLM policy, thinking budget 512
docker compose run --rm env python scripts/llm_eval.py 5 512 --samples=8 miniwob.enter-text   # pass@8
```
The LLM scripts expect the model in LM Studio on the host (see "Policy model").

`scripts/scripted_eval.py` runs a hand-written policy (no LLM) through the full loop
(screenshot → 3× upscale → Mirage → action → reward) and writes `runs/<date>_scripted/`.

### Env service for training (v2)
`src/tiny_eyes/fastenv.py` + `server.py`: one persistent Chromium and one Mirage per process,
K isolated browser contexts ("slots") served over HTTP, no BrowserGym on the hot path. Same
episodes as BrowserGym for the same seed, native 4.5× render for Mirage, Mirage results cached
by pixel hash (GRPO's n samples share pages).
```bash
scripts/vast/start_envs.sh 14 2        # 14 processes x 2 slots + lease pool on :8900
python scripts/e2e_envs.py 10 8 8      # trainer-like check: 10 seeds x 3 tasks x 8 samples
python scripts/bench_env.py validate 10   # v1 (BrowserGym) vs v2 on the same seeds
```

| 1 vCPU, Apple M5 container | v1 BrowserGym | v2 |
|---|---|---|
| step | 1.06 s | 0.44 s |
| reset / task switch | 0.88 s (new browser) | 0.35 s (page load) |
| throughput, K=2 slots | ~1 obs/s | 3.0 obs/s, 8.3 with 8 samples/seed (cache) |

Mirage is the floor (~0.27 s/obs on ARM) and is **~25× slower on x86** (7 s/obs on an i9-9880H),
so env CPUs should be ARM (Apple Silicon, Graviton, Grace) or be many.

## Action language (what the policy outputs)
| Action | Effect |
|---|---|
| `click(id)` | click the centre of element `id` |
| `click_text(id, "word")` | click a word inside a text line (position interpolated in the line box) |
| `click_xy(x, y)` | click raw pixels (escape hatch when Mirage misses an element) |
| `fill(id, "text")` | click the field, clear it, type, in one step (forms) |
| `type("text")` / `press("Enter")` | keyboard |
| `scroll("down")` / `scroll("up")` | scroll 300 px |
| `zoom(x, y, pct)` | **look closer**: re-run Mirage on a `pct`% crop (100–800) centred on (x, y). Perception only, the page is untouched; new element ids map back to page pixels |
| `done()` | end the episode |

A turn may contain up to 3 actions separated by `;` (e.g. `fill(3, "Myron"); click(2)`), executed in
order on the same observation and stopped at the first error.

Everything becomes mouse/keyboard events at coordinates (`src/tiny_eyes/actions.py`); the DOM is
never used to act. Invalid actions cost a step but do not crash the episode.

## Results (v1, tag `v1`)
Qwen3.5-0.8B, GRPO only (no SFT), 40 updates on click-button / click-link / enter-text.
Held-out, greedy, 300 paired episodes: **125/300 → 210/300** (step 0 → step 40, merged obs);
details in `results/2026-11-23_paired_eval_pilot1.md` and `docs/DIARY.md`.

![Held-out accuracy on 300 paired episodes](results/figures/pilot1_eval300.png)
![Training reward per step](results/figures/pilot1_train_reward.png)

Next: v2, see [`docs/SPEC_V2.md`](docs/SPEC_V2.md).

## Findings so far
- **Thread cap matters:** Mirage auto-detects all host cores. Under a 1 vCPU limit that thrashes
  (10–16 s/screenshot). With `cactus.set_threads(1)` (`MIRAGE_THREADS=1`) it takes ~0.3 s.
- Scripted baseline, 10 seeds each (`results/2026-11-22_scripted_baseline.csv`):

  | Task | Success | Perception miss | Mirage s/step |
  |---|---|---|---|
  | click-button | 10/10 | 0/10 | 0.29 |
  | click-link | 8/10 | 1/10 | 0.37 |
  | enter-text | 4/10 | 1/10 | 0.24 |

- Mirage returns **line-level** text boxes, so `click-link` needs `click_text` (0/1 → 8/10).
- Mirage often labels the Submit button itself "text box", and inputs as "white rectangle":
  the labels are ambiguous, so picking the right field is left to the policy. The scripted
  heuristic only gets enter-text to 4/10.
- **Why the scripted policy is not 100%:** perception misses, ambiguous labels, imprecise
  word positions in `click_text`, and above all **one shot, no retries**: it never looks at
  the result. Recovering from these is what the LLM policy (and RL) should learn.
- **`zoom` recovers perception misses:** both missed targets in the scripted run were found
  with `zoom(80, 130, 200)` ("Proin" link, enter-text input field), at ~0.2–0.4 s per zoom.
  300% lost the input field again, so choosing the zoom level is part of the policy's job
  (`scripts/try_zoom.py`).

## Policy model (local, for baselines)
- Qwen3.5-0.8B **Q8_0 GGUF** (unsloth) in **LM Studio** on the host, port 1234, id `qwen3.5-0.8b`.
  The container reaches it at `http://host.docker.internal:1234/v1`. (The MLX "OptiQ" build fails
  to load in LM Studio.)
- **Thinking cap = budget forcing** over raw `/v1/completions` with the Qwen chat template:
  generate `<think>` up to N tokens (stop at `</think>`), force-close `</think>`, then generate
  the action (stop at newline). LM Studio ignores `enable_thinking`, and with chat completions an
  uncapped think never reaches an answer within 512 tokens.
- Preflight (`scripts/preflight_llm.py`, ~100 tok/s on the M5):

  | Think budget | Time | Answer |
  |---|---|---|
  | 0 | 0.2 s | `click(26, 111)` (pixels, wrong format) |
  | 128 | 1.2 s | `click(2)` ✅ |
  | 256 | 2.4 s | `click(2)` ✅ |

- **How often does the 0.8B close `</think>` on its own?** 30 real MiniWoB observations × 2
  samples, policy prompt from `src/tiny_eyes/prompt.py` (`scripts/think_length.py`):

  | Budget | 64 | 128 | 256 | 512 | 1024 |
  |---|---|---|---|---|---|
  | Natural finish | 2% | 17% | 27% | 43% | 57% |

  Median natural length 308 tokens; 43% never close within 1024. So with a 128–256 budget,
  **75–85% of thoughts are cut by force**. Hence: cut cleanly (sentence end locally, top-10
  `</think>` window with vLLM for SFT data), and let RL teach shorter thinking.

- **First LLM baseline** — Qwen3.5-0.8B, thinking budget 512 (forced), held-out prompt variant,
  10 seeds, max 8 steps (`results/2026-11-22_llm_baseline_qwen3.5-0.8b_think512.csv`):

  | Task | LLM 0.8B | Scripted | Invalid actions | Natural think finish | LLM s/step |
  |---|---|---|---|---|---|
  | click-button | 9/10 | 10/10 | 30% | 39% | 3.9 |
  | click-link | 6/10 | 8/10 | 14% | 29% | 4.8 |
  | enter-text | **0/10** | 4/10 | 7% | 13% | 5.1 |

  Failure modes (what RL should fix): passes text instead of ids (`click_text("no", "no")`),
  repeats the same action in loops, prefers raw `click_xy`, **never uses `zoom`**, and in
  enter-text clicks Submit (or types) before filling the field. Thinking dominates time
  (~4–5 s vs 0.3 s for Mirage).

- **Prompt v2 + multi-action turns** (enter-text, 5 seeds × 8 samples, budget 512):

  | | Success | pass@8 | Invalid actions | Multi-action turns |
  |---|---|---|---|---|
  | v1: one action per turn | 0/40 | 0/5 | 28% | — |
  | v2: rules + `fill` hint + up to 3 actions with `;` | 9/40 | 3/5 | 2% | 89% |

  pass@8 > 0 is what GRPO needs: with v1 it had no signal at all on this task.
- **Full baseline, prompt v1 vs v2** (10 seeds, held-out prompt, budget 512):

  | Task | v1 | v2 | Scripted |
  |---|---|---|---|
  | click-button | 9/10 | **10/10** | 10/10 |
  | click-link | 6/10 | 6/10 | 8/10 |
  | enter-text | 0/10 | **4/10** | 4/10 |
  | **Total** | 15/30 | **20/30** | 22/30 |

  The 0.8B with prompt v2 now matches the hand-written policy on enter-text. `zoom` is still never used.
- **Ceiling and zoom check** (10 seeds, prompt v2, budget 512):

  | Task | 0.8B | **9B** (vLLM on vast.ai) | Scripted | Scripted + zoom fallback |
  |---|---|---|---|---|
  | click-button | 10/10 | 10/10 | 10/10 | — |
  | click-link | 6/10 | 8/10 | 8/10 | **9/10** |
  | enter-text | 4/10 | **2/10** | 4/10 | 4/10 |

  - A zoom fallback removes all perception misses for the scripted policy (click-link 8 → 9/10),
    yet **neither the 0.8B nor the 9B ever calls `zoom`**: learning to use it is a clear RL target.
  - The 9B closes `</think>` on its own 61–100% of the time (vs 13–39% for the 0.8B) and thinks
    less (131–361 tokens), but is not better on enter-text: the env/prompt side, not model size,
    limits that task.
  Per-seed successes vary widely (6/8, 2/8, 1/8, 0/8, 0/8).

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

## Design rules
- **Pluggable observation.** Every `env.step` returns both the lossless screenshot and Mirage's
  text observation. The policy adapter picks what to use: text only (v1, LLM + Mirage), image
  only (later, a small VLM), or both. Envs, actions, reward, logging and the SFT → GRPO loop
  stay the same, which enables the key comparison: **tiny eyes (LLM + Mirage) vs pixels (VLM)**,
  success vs compute.
- **Replayable episodes.** Each episode logs its task id + seed + actions, so successful
  trajectories can be **replayed** to regenerate full-quality screenshots (e.g. for future VLM
  training). The WebP q≈50 copies are only for debugging.

## Roadmap
- [x] 1. `env` container + MiniWoB: Mirage OCR readable on upscaled pages; one task end-to-end with a scripted policy
- [ ] 2. `webshop` container: one task end-to-end with a scripted policy
- [x] 1b. Action language (`click_text`, `fill`, `scroll`, …) + env wrapper + scripted baseline
- [x] 3a. LLM policy runner (budget forcing, prompt variants) + first 0.8B baseline
- [ ] 3b. Strong-model ceiling, more tasks/seeds, HTTP env API for training
- [ ] 4. Failure analysis: perception vs policy errors
- [ ] 5. SFT + GRPO on vast.ai with **verl** (agent loop, colocated vLLM + FSDP; scales to multi-GPU)
- [ ] 5b. Optimizer ablation: AdamW (pilot default) vs **Muon + aux AdamW** (`src/tiny_eyes/train/optim.py`,
  already implemented and tested): reward vs updates, stability, memory. Relevant for training on
  8–12 GB GPUs later.
- [ ] 6. Benchmark: success rate, steps, latency/step, tokens; 0.8B before vs after RL, vs strong API model, per task family
- [ ] 7. (later) VLM policy on the same envs via the image adapter; compare with LLM + Mirage

Full background, Mirage API notes and test results: Obsidian note
`ideas/mirage-web-rl/Handoff - Mirage web agent RL environment.md`.
