# Progress cue on live tasks: no go — 2026-12-13

## Setup

- **Checkpoint:** A, `Antonyo/tiny-eyes-v2-r12a-sft@step34`, served on a Modal A10G (vLLM 0.32.0).
- **Arms:** `recovery` (control) against `progress`. `progress` is identical except for the feedback after a
  click that changed nothing:
  - a click on a focused search field gets "use fill";
  - a click on a link to the current page gets "check the goal or try another control".
- **Panel:** the six live dev tasks (d04, d08, d10, d13, d16, d17), three greedy sessions per arm. Both arms ran
  concurrently from the same checkout.
- **Pre-registered go rule:** a task at 0/3 in the control reaches 3/3, with no lost wins.
- **Raw data:** `runs/astra/{ctrl,cue}/` and `runs/v2-demo/trajectories/daytoday-{ctrl,cue}-*`, not in git.

## Results

| task | recovery | progress |
|---|---:|---:|
| d04 | 0/3 | 0/3 |
| d08 | 3/3 | 2/3 |
| d10 | 0/3 | 1/3 |
| d13 | 2/3 | 1/3 |
| d16 | 0/3 | 0/3 |
| d17 | 3/3 | 3/3 |
| **total** | **8/18** | **7/18** |
| blocked repeats | 8 | 16 |

`reliability.py --suite live --expected 6 --k 3`:
- recovery: pass_any 0.50, pass_all 0.33;
- progress: pass_any 0.67, pass_all 0.17;
- paired: 5 ties, 1 loss.

**Verdict: no go.** No task reached 3/3, and d08 and d13 each lost a win.

## What the trajectories show

- **d10 (focused search field).** The cue reached the model in all three sessions. Once the model switched to
  `fill` and arrived. Twice it clicked the same field three more times.
- **d16 (self-link).** Twice the cue reached the model and it repeated the same click anyway. Once it went to
  another link and repeated that one.
- **d08 and d13.** The "check the goal" cue after arrival led once to `done()`. Other times the model wandered
  off a correct page.

A 0.8B mostly ignores corrective text in the tool result. Feedback in the harness cannot replace the missing
transitions in the policy, from focus to typing and from a self-link to lookup or stop. If those transitions
are to be fixed, it must be through training data from unrelated train families, not through prompt-time hints.

## Cost

One Modal A10G, about 15 min billed (14:02–14:17), about $0.28. Bandwidth $0. The live browser ran on the M5,
so the 2019-Mac tunnel was not used.
