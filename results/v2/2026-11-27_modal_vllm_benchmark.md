# Modal vLLM benchmark, thinking on — 2026-11-27

Four checkpoints, each pulled from Hugging Face and served one at a time with vLLM 0.32.0 on a Modal A10G
(`MODE=vllm scripts/v2/modal_demo.py`). Clients ran on the M5; MiniWoB and WebShop came from the 2019 Mac
through `scripts/v2/tunnel_mac2019.sh`.

Settings match `2026-11-25_v2pilot2_quick_eval.md` except thinking: greedy, thinking on with a 512-token
budget and 48 action tokens. MiniWoB used the 13 held-out test families, seeds 200000–200002, max 12 steps,
`initial+on_demand` screenshots. WebShop used the 13 human test goals, max 10 decisions. Day-to-day used its
10-task test split. The 2026-11-25 numbers had thinking off, so they are not comparable.

| Model (HF ref) | MiniWoB | WebShop purchases | WebShop full credit | WebShop mean reward | Day-to-day |
|---|---:|---:|---:|---:|---:|
| Base (`Qwen/Qwen3.5-0.8B`) | 11 / 39 | 0 / 13 | 0 / 13 | 0.000 | 2 / 10 |
| v2pilot2 step 20 | 11 / 39 | 3 / 13 | 1 / 13 | 0.192 | 2 / 10 |
| v2pilot3 step 10 | 11 / 39 | 10 / 13 | 0 / 13 | 0.288 | 1 / 10 |
| v2pilot4-fast10 step 10 | 15 / 39 | 12 / 13 | 1 / 13 | 0.628 | 2 / 10 |

MiniWoB per family, base → v2pilot4: scroll-text 1 → 3, use-autocomplete 0 → 2, choose-list 1 → 2,
email-inbox 1 → 0. choose-date, click-link, click-menu, drag-items, order-food and search-engine are 0 for
every model. With one sample per family and seed, +4 / 39 is directional.

WebShop: v2pilot4 almost always searches, clicks the first result and presses Buy Now in 3 decisions without
choosing options, so most purchases score 0.5–0.75. The option radios are in the observation, but their
group and selected state are not. In the v2pilot4 screen (416 sampled episodes of v2pilot3 step 10), episodes
with ≥3 clicks gave 20 of the 24 full-credit purchases but a lower mean reward (0.25 vs 0.35), because they
often ran out of the 6 training turns. Plan: `docs/archive/PLAN_V2PILOT5.md`.

Cost: about $2–2.5 of Modal, including about 40 min lost on L4 queueing and a missing-nvcc FlashInfer crash.
Each model took about 4 min of cold start and 9 min of benchmark.
