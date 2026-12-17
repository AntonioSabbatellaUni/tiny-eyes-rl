# Teacher trajectory collection: live sites + self-hosted WebArena (2026-12-17)

Teacher `Qwen/Qwen3.6-35B-A3B-FP8` (vLLM, Modal A100-80GB) proposes read-only tasks (`tiny_eyes.v2_propose propose`),
solves them with native tool calls and thinking on (`scripts/v2/daytoday_bench.py --record-messages`), and a teacher
judge rechecks each finished episode (`v2_propose judge`). Browsers ran on the env host (2019 Mac); live sites through
`tiny_eyes.polite` (robots.txt, AI-bot opt-outs skipped, >= 5 s per host). Live sites are for SFT generation only.
Raw records stay outside git (`runs/collect-20261217/`, `runs/collect-20261217/pilot/`).

## Runs

| Run | GPU time | Cost | Tasks proposed -> kept | Episodes |
|---|---|---|---|---|
| Pilot (round 1 + round 2 after the parser fix) | ~30 min | ~$1.3 | live 62 on 15 sites, WebArena 63 | 126 |
| Collection | ~38 min | ~$1.6 | 272 asked -> live 85 on 17 sites, WebArena 119 | 204 (1 lost) |

Bandwidth $0 (Modal bills no egress; teacher weights were prefetched into the volume by a CPU job).

## Result (pilot re-judged with the fixed judge + collection)

| | Episodes | Checker pass | Verified (checker + judge) | Sites |
|---|---|---|---|---|
| Live sites | 145 | 105 | 87 | 17 |
| WebArena shopping + reddit | 182 | 130 | 83 | 2 |
| **Total** | **327** | **235** | **170** | **19** |

"Checker pass" includes 6 train-only loose matches (answer contains the expected string as whole words).
Judge/checker agreement: live 79%, WebArena 64% (gate was 80%).

## Problems found and fixed during the runs

- Qwen3.6 ignores `enable_thinking=false`: it writes ~3-4k tokens of plain-text reasoning with draft JSON before the
  final JSON, and the 4096-token reply cap cut it. Fixed in #105 (last JSON wins, budget fitted to the 16k context).
- The judge read the last `user` message, i.e. the start page; tool-call episodes return pages as `tool` messages.
  Fixed in #106. Agreement still stayed below 80% because recorded episodes keep only the last page in full
  (earlier pages are `[earlier page omitted ...]`), so the judge cannot see an answer read before the last step.
- 30 parallel Chromium on the 2019 Mac made 11 live start pages time out (10 s); 25 with 2 s staggered starts ran clean.
- esa.int refused by robots.txt (skipped as designed).

## Next

Luna samples the checker-pass trajectories (verified, disagreements, loose) before they become SFT rows; then SFT
from A with ~30% replay and the frozen + live-dev evals.
