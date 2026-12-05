# V2 pilot runbook: pre-launch status and offers (archived 2026-12-05)

Moved from docs/V2_PILOT_RUNBOOK.md. Snapshot of 2026-11-24, before the first real pilot; stale.

## 0. What is ready, what is not

| Gate | State | Evidence |
|---|---|---|
| Pilot config, both variants | **ready** | §1, `configs/v2/pilot.env`, `configs/agent_loop_v2_{axtree,mm}.yaml` |
| Env transport: local worker or remote pool | **ready** (remote tested against the real `tiny_eyes.v2_env_server`, fake browser) | §2, 207 tests |
| One-command launcher | **ready, dry-run verified**; real mode untested against a live instance (by design) | §3 |
| Local correctness checks (no CUDA) | **passing** | §4 |
| Memory estimate | **estimate only** (analytic, to be measured on the first update) | §5 |
| Budget and offers | **snapshot 2026-11-24 16:54 UTC**, must be re-queried before approval | §6 |
| G7: veRL multi-turn with an image, one real update | **not run** (needs the GPU) | §8 |
| G9: checkpoint reload and real inference | **script written, not run** (`scripts/v2/check_hf_export.py`) | §3.4 |

Test command, as specified:
```sh
docker run --rm -v "$PWD":/w -w /w tiny-eyes-env sh -c 'pip install -q pytest; PYTHONPATH=src python -m pytest -q tests'
```
Result: **207 passed, 1 skipped** (the skip is the torch-only optimizer test, as before). Baseline before this work was 76 passed, 1 skipped.
`ruff check` is clean on every file added or changed here. The remaining ruff findings are in files from other workstreams and were not touched.

---


| Setting | Value | Note |
|---|---|---|
| Model | `Qwen/Qwen3.5-0.8B` @ `2fc06364…` | original post-trained checkpoint, not `-Base`, not step40 |
| Checkpoint check | sha256 `04b1c301…e4696` | the published LFS hash; the local smoke shard matches it |
| Algorithm / optimizer | GRPO, AdamW, KL off, lr `1e-6` | lr is the v1 reference value, to validate |
| Group | 8 prompts × 8 rollouts = 64 trajectories per update | `data.train_batch_size=8`, `rollout.n=8` |
| Optimizer steps | 1 per update (`ppo_mini_batch_size=8`) | on-policy, no hidden multi-epoch |
| Updates | **20** (10 → eval, 20 → decision) | SPEC §12 |
| Native checkpoint | veRL `save_freq=10`: steps 10 and 20 | full actor **and AdamW state** (resumable) |
| HF export | merged from each native checkpoint | step 0 = the original HF checkpoint, sha256-checked |
| Validation | greedy, step 0 (before training), 10, 20 | `test_freq=10`, `val_before_train=True` |
| Sampling | temperature 0.8, top_p 0.95 | eval greedy |
| Context | prompt ≤ 4096, response ≤ 10240 (≈14.3k sequence) | 6 turns × (512 thought + 48 action + observation) |
| Thinking | enabled, 512 thought tokens + 48 action tokens per decision | v1 budget forcing; forced `</think>` has mask 0 |
| Optimizer offload | on | v1 lesson: CUDA OOM in log-prob/entropy without it |
| Rollout logprobs | on (`calculate_log_probs=True`) | v1 had it off; check in the G7 smoke, §8.2 |
| Budget guard | 8 h hard stop (watchdog) | worst-case exposure ≈ $4 at $0.49/h |


### 6.1 Offers (read-only snapshot, 2026-11-24 16:54 UTC)

Query: `scripts/v2/vast_offers.py` (`POST /api/v0/bundles/`). Filters: verified, rentable, not rented, one full GPU (`gpu_frac=1`), reliability > 0.98, host RAM ≥ 64 GB, effective cores ≥ 16, disk ≥ 100 GB. Returned per GPU: RTX 3090 8, RTX 4090 15, RTX A6000 1, **L40S 0** (no full-GPU L40S offer under these filters). 24 pass. Raw: `runs/vast_offers_20261124T1654Z.json` (gitignored, no IP addresses).

Top 5 by $/h. Hours and cost are **estimates** from §6.2, at 3 / 4 / 6 min per update (low / base / high):

| # | Offer | GPU (VRAM) | $/h | reliability | cores / RAM | disk | upload | est. hours (low–base–high) | est. USD (low–base–high) | location |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 61198988 | RTX 4090 (24 GB) | 0.459 | 0.9975 | 32 / 108 GB | 568 GB | 7 282 Mbps | 2.25–2.59–3.25 | 1.04–1.19–1.49 | California, US |
| 2 | 61818911 | RTX 3090 (24 GB) | 0.465 | 0.9975 | 40 / 126 GB | 1 201 GB | 561 Mbps | 2.30–2.63–3.30 | 1.07–1.22–1.53 | Sweden |
| 3 | 57681497 | RTX 3090 (24 GB) | 0.465 | 0.9975 | 40 / 126 GB | 3 096 GB | 915 Mbps | 2.28–2.61–3.28 | 1.06–1.21–1.52 | Sweden |
| 4 | 60725751 | **RTX A6000 (48 GB)** | 0.487 | 0.9971 | 16 / 94 GB | 386 GB | 168 Mbps | 2.42–2.75–3.42 | 1.18–1.34–1.66 | Arizona, US |
| 5 | 61199763 | RTX 4090 (24 GB) | 0.513 | 0.9967 | 32 / 108 GB | 875 GB | 5 189 Mbps | 2.26–2.59–3.26 | 1.16–1.33–1.67 | California, US |

**Recommendation.** For the first real run, **offer 60725751 (A6000, 48 GB)**. It costs about $0.15 more per pilot than the cheapest option, and it is the only listed option with headroom for the 16k co-resident case that §5 says does not fit 24 GB. If the first update validates the 24 GB configuration, the 4090 in California (61198988) is the cheapest, with the fastest upload, and the best choice for a second run. Cost is dominated by hours, so the choice is about memory, not price.

The shortlist is per-hour and changes quickly. **Re-query before the approval request**, and approve a specific offer ID.

### 6.2 Time and cost model

`pilot_hours = 0.75 setup + 20 × minutes_per_update / 60 + 0.3 eval + 0.2 export + tail`, with `tail = 12.5 GB × 8 / upload_Mbps / 3600`.

- Per update: baseline 4 min (the v1 measurement was 3–4 min per update with 16 prompts × 8 rollouts). The pilot has 4 prompts, so the update step is smaller, but trajectories are up to 12 turns instead of 6, so the rollout tail is longer. Low 3 min, high 6 min: an estimate.
- Tail: the native checkpoint at step 20 (about 11 GB, from v1) plus its HF export (1.7 GB), pulled after training.
- Cost = `$/h × hours`. `$/h` is the offer's `dph_total` as listed. Transfer charges are not modelled: check the console.

**Sensitivity.** The v1 pulls ran at 0.7–1 MB/s from one host. At 1 MB/s the tail alone is about 3.5 h, so a pilot costs roughly $2.8–3.0 and takes about 6 h, past the default 6 h of the old guard. The current 8 h guard covers it (max exposure ≈ $4). Choose a high-upload offer, or check the measured upload with a short test, before the approval.

Setup and evaluation are included in the estimate. Budget cap requested: **$4.00** (8 h hard stop at $0.49/h). Expected on the recommended offer 60725751: **$1.18–1.66** (base $1.34), setup and evaluation included.

---

