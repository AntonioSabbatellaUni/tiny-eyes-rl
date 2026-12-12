# Checkpoint A under eval protocol v2-2026-12-11 — 2026-12-12

First execution step of [ASTRA_EXECUTION.md](../../docs/ASTRA_EXECUTION.md), with no training.
Checkpoint A is `Antonyo/tiny-eyes-v2-r12a-sft@step34`. It was served with vLLM 0.32.0 on a Modal A10G
(`MODE=vllm scripts/v2/modal_demo.py`, 16,384-token context). The clients ran on the M5. MiniWoB and the
synthetic WebShop came from the 2019 Mac through an SSH tunnel.

Recipe: tools format, full history, `initial+on_demand` screenshots, thinking on with a 512-token budget, T=0.
Raw files are in `runs/astra/` and stay out of git.

## Frozen panel: A, old protocol against new

| | 2026-12-10 (old protocol) | 2026-12-12 (v2-2026-12-11) |
|---|---:|---:|
| MiniWoB, 13 test families × 10 seeds | 68 / 130 | **65 / 130** |
| WebShop generalization_test, mean reward | 0.729 | **0.714** |
| WebShop perfect | 52 | **54** |
| WebShop purchases | 96 | **91** |
| WebShop invalid actions per episode | 0.04 | **0.18** |

MiniWoB per family, old → new: choose-date 0 → 0, choose-list 3 → 2, click-checkboxes 10 → 9,
click-checkboxes-large 9 → 8, click-link 10 → 10, click-tab 10 → 10, click-tab-2 8 → 5, drag-items 0 → 0,
email-inbox 2 → 2, navigate-tree 8 → 10, order-food 1 → 2, scroll-text 7 → 7, search-engine 0 → 0.

The −3 MiniWoB and −0.015 WebShop are within single-sample noise. This panel is the new A baseline.
One WebShop episode ended in `error` and is counted as 0.

## Live development panel: harness modes on A

Six real-site development tasks (d04, d08, d10, d13, d16, d17) × three greedy sessions per mode, scored by
`scripts/v2/reliability.py --suite live --expected 6 --k 3`.

| Mode | scored / 18 | first | pass_all | pass_any | blocked repeats | other failures |
|---|---:|---:|---:|---:|---:|---|
| legacy | 16 | 0.33 | 0.33 | 0.50 | 0 | 2 runner errors, 2 premature done |
| recovery | 18 | 0.33 | 0.33 | 0.50 | 7 | none |
| history | 18 | 0.17 | 0.17 | 0.33 | 13 | none |

Paired by task: recovery against legacy has 4 ties and 2 tasks unscored in legacy. History against
recovery has 5 ties and 1 loss. Recovery removes runner errors and premature stops, but the guard
now blocks repeats instead of the model finding another action. It gives no success gain. History is worse.
Keep legacy or recovery for the next checkpoints. The next lever is the policy (SFT with error
recovery), not the harness.

## Infrastructure and cost

The SSH tunnel to the 2019 Mac dropped several times (`Operation timed out` on the Tailscale address).
With `-f`, nothing restarted it, and MiniWoB stopped after 8 consecutive transport errors. Errored
episodes were archived and rerun until all 130 were scored. A foreground `ssh -N` restart loop
recovered a drop in 2 s with zero lost episodes.

Modal: four cold starts and about 60 min of A10G in total, about $1.1. Bandwidth was $0.
Without the tunnel drops it would have been about 25 min, about $0.45.
