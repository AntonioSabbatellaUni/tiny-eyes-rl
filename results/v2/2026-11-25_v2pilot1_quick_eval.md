# v2pilot1 quick evaluation — 2026-11-25

## Comparison

All models used the same greedy decoding settings. MiniWoB used the 13 manifest test families, seeds `200000–200002`, `initial+on_demand` screenshots, 12 env leases, and one sample per family/seed. WebShop used all 13 human test goals with one sample each. Day-to-day used its 10-task test split. Success means reward `1.0` for MiniWoB and WebShop, and the benchmark's `success` verdict for day-to-day. Invalid-action rate is invalid actions divided by decisions.

| Suite | Model | Successes / total | Mean reward (WebShop) | Invalid-action rate | Mean decisions | Wall time |
|---|---|---:|---:|---:|---:|---:|
| MiniWoB | Base | 9 / 39 | — | 29.9% | 6.44 | 2m 15s |
| MiniWoB | Step 10 | 0 / 39 | — | 11.1% | 11.08 | 3m 07s |
| MiniWoB | Step 20 | 2 / 39 | — | 11.0% | 11.18 | 3m 08s |
| WebShop | Base | 0 / 13 | 0.000 | 0.0% | 10.00 | 28s |
| WebShop | Step 10 | 0 / 13 | 0.000 | 90.0% | 10.00 | 1m 34s |
| WebShop | Step 20 | 0 / 13 | 0.000 | 90.0% | 10.00 | 1m 44s |
| Day-to-day | Base | 0 / 10 | — | 68.3% | 6.30 | 1m 30s |
| Day-to-day | Step 10 | 0 / 10 | — | 51.9% | 5.40 | 1m 40s |
| Day-to-day | Step 20 | 1 / 10 | — | 36.0% | 5.00 | 2m 04s |

Wall time is elapsed suite time for MiniWoB and WebShop, and the sum of recorded episode wall times for day-to-day. Decision means are per episode. The WebShop mean reward is over all 13 goals.

## MiniWoB by family

Full-credit episodes out of three seeds per family:

| Family | Base | Step 10 | Step 20 |
|---|---:|---:|---:|
| choose-date | 0 / 3 | 0 / 3 | 0 / 3 |
| choose-list | 1 / 3 | 0 / 3 | 0 / 3 |
| click-checkboxes | 1 / 3 | 0 / 3 | 1 / 3 |
| click-link | 0 / 3 | 0 / 3 | 0 / 3 |
| click-menu | 0 / 3 | 0 / 3 | 0 / 3 |
| click-tab | 3 / 3 | 0 / 3 | 0 / 3 |
| drag-items | 0 / 3 | 0 / 3 | 0 / 3 |
| email-inbox | 1 / 3 | 0 / 3 | 0 / 3 |
| navigate-tree | 2 / 3 | 0 / 3 | 0 / 3 |
| order-food | 0 / 3 | 0 / 3 | 0 / 3 |
| scroll-text | 0 / 3 | 0 / 3 | 0 / 3 |
| search-engine | 0 / 3 | 0 / 3 | 0 / 3 |
| use-autocomplete | 1 / 3 | 0 / 3 | 1 / 3 |

## Training and GPU figures

- [Training reward, step timing, and peak memory](../figures/v2pilot1_training_curve.png)
- [GPU utilization and VRAM (5-second samples)](../figures/v2pilot1_gpu_util.png)

The training chart uses `critic/rewards/mean`, `timing_s/{gen,old_log_prob,update_actor}`, and peak allocated/reserved memory from the training log. Per-environment validation reward is shown where logged (step 0 and final step 20). The GPU chart parses 1,227 samples from `gpu_util.csv`.

## Caveats and artifacts

- Three MiniWoB seeds give a noisy estimate. The MiniWoB, WebShop, and day-to-day test splits were held out from training.
- The day-to-day runner used the existing `runs/v2-smoke/venv` for its BrowserGym/Chromium dependencies; inference still went to the one-at-a-time MLX model server.
- Raw outputs: [MiniWoB runs](quick_eval/), [WebShop runs](quick_eval/), and [day-to-day runs](quick_eval/).
- The base, step 10, and step 20 MLX exports are bf16 and are under `runs/v2-mlx/models/`. The model server and reverse tunnel are stopped.
