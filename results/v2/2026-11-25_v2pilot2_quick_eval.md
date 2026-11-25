# v2pilot2 quick evaluation — 2026-11-25

## Comparison

All models used greedy decoding. MiniWoB used the 13 manifest test families, seeds `200000–200002`, `initial+on_demand` screenshots, one sample per family/seed, and 24 env leases. WebShop used all 13 human test goals with one sample each and 10 decisions maximum. Day-to-day used its 10-task test split. Success means reward `1.0` for MiniWoB and WebShop, and the benchmark's `success` verdict for day-to-day. Invalid-action rate is invalid actions divided by decisions.

| Suite | Model | Successes / total | Mean reward (WebShop) | Invalid-action rate | Mean decisions | Wall time |
|---|---|---:|---:|---:|---:|---:|
| MiniWoB | Base | 9 / 39 | — | 29.9% | 6.44 | 2m 37s |
| MiniWoB | Step 10 | 2 / 39 | — | 13.7% | 8.77 | 2m 00s |
| MiniWoB | Step 20 | 5 / 39 | — | 10.6% | 8.72 | 1m 46s |
| WebShop | Base | 0 / 13 | 0.000 | 0.0% | 10.00 | 39s |
| WebShop | Step 10 | 0 / 13 | 0.000 | 90.8% | 10.00 | 1m 22s |
| WebShop | Step 20 | 0 / 13 | 0.000 | 90.0% | 10.00 | 1m 06s |
| Day-to-day | Base | 0 / 10 | — | 65.6% | 6.40 | 2m 25s |
| Day-to-day | Step 10 | 1 / 10 | — | 29.2% | 4.80 | 1m 57s |
| Day-to-day | Step 20 | 2 / 10 | — | 0.0% | 6.80 | 3m 08s |

MiniWoB and WebShop wall times are elapsed suite time. Day-to-day wall time is the sum of recorded episode times. WebShop mean reward is over all 13 goals. The environment pool reported 8 workers and 64 slots; MiniWoB ran at concurrency 24. The base was rerun against the updated services, including the native amd64 WebShop service.

## v2pilot1 reference comparison

The earlier v2pilot1 step 10 and step 20 rows are included for context; they used the same benchmark splits and original day-to-day pipeline.

| Model | MiniWoB successes | WebShop successes (mean reward) | Day-to-day successes |
|---|---:|---:|---:|
| v2pilot1 Base | 9 / 39 | 0 / 13 (0.000) | 0 / 10 |
| v2pilot1 Step 10 | 0 / 39 | 0 / 13 (0.000) | 0 / 10 |
| v2pilot1 Step 20 | 2 / 39 | 0 / 13 (0.000) | 1 / 10 |
| v2pilot2 Base | 9 / 39 | 0 / 13 (0.000) | 0 / 10 |
| v2pilot2 Step 10 | 2 / 39 | 0 / 13 (0.000) | 1 / 10 |
| v2pilot2 Step 20 | 5 / 39 | 0 / 13 (0.000) | 2 / 10 |

## MiniWoB by family

Full-credit episodes out of three seeds per family:

| Family | Base | Step 10 | Step 20 |
|---|---:|---:|---:|
| choose-date | 0 / 3 | 0 / 3 | 0 / 3 |
| choose-list | 1 / 3 | 1 / 3 | 1 / 3 |
| click-checkboxes | 1 / 3 | 1 / 3 | 0 / 3 |
| click-link | 0 / 3 | 0 / 3 | 0 / 3 |
| click-menu | 0 / 3 | 0 / 3 | 0 / 3 |
| click-tab | 3 / 3 | 0 / 3 | 0 / 3 |
| drag-items | 0 / 3 | 0 / 3 | 0 / 3 |
| email-inbox | 1 / 3 | 0 / 3 | 0 / 3 |
| navigate-tree | 2 / 3 | 0 / 3 | 2 / 3 |
| order-food | 0 / 3 | 0 / 3 | 0 / 3 |
| scroll-text | 0 / 3 | 0 / 3 | 2 / 3 |
| search-engine | 0 / 3 | 0 / 3 | 0 / 3 |
| use-autocomplete | 1 / 3 | 0 / 3 | 0 / 3 |

## Paired MiniWoB results

Compared episode-by-episode with the v2pilot2 base using the same family and seed:

- **Step 10 kept 2 of 9 base successes:** choose-list seed `200002` and click-checkboxes seed `200001`. It lost the three click-tab successes, email-inbox `200002`, navigate-tree seeds `200000` and `200001`, and use-autocomplete `200002`. It gained no new successes.
- **Step 20 kept 3 of 9 base successes:** choose-list `200002` and navigate-tree seeds `200000` and `200001`. It lost click-checkboxes `200001`, the three click-tab successes, email-inbox `200002`, and use-autocomplete `200002`. It gained scroll-text seeds `200001` and `200002`.

## Raw outputs and notes

- MiniWoB: [base](v2pilot2/base_miniwob.jsonl), [step 10](v2pilot2/step10_miniwob.jsonl), [step 20](v2pilot2/step20_miniwob.jsonl)
- WebShop: [base](v2pilot2/base_webshop.jsonl), [step 10](v2pilot2/step10_webshop.jsonl), [step 20](v2pilot2/step20_webshop.jsonl)
- Day-to-day: [base](v2pilot2/2026-11-24_daytoday_v2pilot2_base.jsonl), [step 10](v2pilot2/2026-11-24_daytoday_v2pilot2_step10.jsonl), [step 20](v2pilot2/2026-11-24_daytoday_v2pilot2_step20.jsonl)

All three final day-to-day runs use pipeline fingerprint `b0cc008a7ab1ece2`, matching the v2pilot1 report runs. The working tree changed during evaluation, and one intermediate step20 day-to-day attempt stopped at import time before any episode; it was excluded. The final step20 run and all other final JSONLs contain complete episode counts. Live day-to-day sites can change between runs. The shared MLX model server and its reverse tunnel are stopped.
