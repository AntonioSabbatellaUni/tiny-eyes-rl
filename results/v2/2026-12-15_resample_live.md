# Resample on repeat: live dev check on A — 2026-12-15

Question: the 0.8B ignores corrective text, and live failures are mostly repeated actions. Does
it help to re-sample the same prompt (temperature 0.8, up to 3 tries) when the model is about
to repeat its previous action, and take the first different valid action?

Decision rule, fixed before the run (same as the r13 live check): go only if a task that the
control solves 0/3 reaches 3/3, no task loses successes, and loops do not rise.

## Setup

- A = `Antonyo/tiny-eyes-v2-r12a-sft@step34` on Modal A10G (`MODE=vllm`).
- Control is `--harness recovery`. Candidate is `--harness resample`, which is the same as recovery plus the resample step.
- `astra.py live`: dev tasks d04, d08, d10, d13, d16, d17, seeds 0–2, tools, full history, thinking 512,
  15 decisions, greedy (temperature 0) except the resample calls.
- The first candidate run hit a bug: `AnswerCapture` did not forward `temperature`, which is fixed in this PR.
  The affected sessions were re-run after the fix. Because of the fix, the pipeline fingerprint differs between the two arms, so
  `reliability.py` refuses to pair them. The fix does not touch the recovery path, so the counts below are by hand.

## Result

| task | recovery | resample |
|---|---:|---:|
| d04 Wikipedia article | 0/3 | 0/3 |
| d08 GitHub issues | 3/3 | 3/3 |
| d10 HF model page | 0/3 | 2/3 |
| d13 arXiv abstract | 3/3 | 0/3 |
| d16 Python docs json | 0/3 | 1/3 |
| d17 OSM search | 1/3 | 2/3 |
| **total** | **7/18** | **8/18** |

Resample triggered in 12 of 18 candidate episodes and changed the action 17 times in total.
In 1 of those 12 episodes all three samples repeated the same action.

Stuck-repeat endings went from 8 (recovery) to 6 (resample), and premature done from 1 to 2.
Context overflow (d17) went from 2 to 1, and resample had one step-limit ending.

**No go.** d10 rose from 0/3 to 2/3 (not 3/3), and d13 fell from 3/3 to 0/3 (all three ended stuck-repeat).
The net +1 is within noise. The recovery arm itself is unstable across days: in the r13 live check the same
recovery arm of A had d13 at 0/3 and d16 at 2/3, against 3/3 and 0/3 here. So 3 seeds cannot tell whether resample
helps or hurts on single tasks. The panel only shows that it does not give a clear gain.

Limit: discarded samples still count in AnswerCapture token statistics, and the step record keeps the
first sample's thinking-token count. The success counts are not affected.

## Also settled for free: WebShop train is not a place for a loop penalty

In existing WebShop train trajectories, only 6 of r10's 113 failures loop (5%). A's validation run has 1 loop in 15 failures.
Almost all failures are wrong or partial purchases. A loop penalty in GRPO would rarely fire, which matches the
MiniWoB train replay (0 of 10 failed train/val episodes would be penalized). No GPU was rented.

Cost: about $0.5 Modal A10G (two short deploys), $0 bandwidth.
