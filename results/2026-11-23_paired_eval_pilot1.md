# Paired evaluation: pilot1, 2026-11-23

Greedy, think budget 512, seeds 100020–100119, 100 episodes per task; 40 concurrent browser slots on one RTX 3090. All 900 task/seed rows are unique and complete.

| Task | Step 0 | Step 20 | Step 20 old IDs |
|---|---:|---:|---:|
| miniwob.click-button | 61/100 | 84/100 | 89/100 |
| miniwob.click-link | 23/100 | 51/100 | 52/100 |
| miniwob.enter-text | 9/100 | 17/100 | 15/100 |
| Overall | 93/300 | 152/300 | 156/300 |

## Exact paired McNemar tests

```text
300 paired episodes  A=runs/eval/step0.jsonl  B=runs/eval/step20.jsonl
task                            n  A ok  B ok  B-only  A-only        p
miniwob.click-button          100    61    84      29       6   0.0001
miniwob.click-link            100    23    51      33       5   0.0000
miniwob.enter-text            100     9    17      12       4   0.0768
ALL                           300    93   152      74      15   0.0000
```

```text
300 paired episodes  A=runs/eval/step20_oldids.jsonl  B=runs/eval/step20.jsonl
task                            n  A ok  B ok  B-only  A-only        p
miniwob.click-button          100    89    84       4       9   0.2668
miniwob.click-link            100    52    51       3       4   1.0000
miniwob.enter-text            100    15    17       7       5   0.7744
ALL                           300   156   152      14      18   0.5966
```

Main overall exact p=1.534206063e-10; printed 0.0000 values above are rounded, not zero. The main improvement is +59/300 (+19.7 percentage points); enter-text alone is not significant at 0.05. The ID comparison is not significant (overall p=0.5966), and does not establish equivalence.

## Environment failures

Zero success=null rows in each run. Zero embedded env-failure errors in the saved turns.

## Enter-text diagnosis

Classes overlap. First fill only; fake targets are within 8 px on each axis of Submit text. Other targets are likely real fields, without DOM verification. Budget class f means at least one turn has natural=false; this can also include an early EOS, so it is a forced-close proxy.

| Class | Step 0 count / successes | Step 20 count / successes |
|---|---:|---:|
| (a) Fake field / Submit fill | 35 / 0 | 61 / 0 |
| (b) Other element fill | 11 / 9 | 23 / 17 |
| (c) Wrong typed string | 1 / 0 | 0 / 0 |
| (d) Submit before fill | 1 / 0 | 2 / 0 |
| (e) No fill | 54 / 0 | 16 / 0 |
| (f) Forced thought close (any turn) | 100 / 9 | 60 / 7 |

All 61 step-20 fake-field episodes failed; 17/23 other-target episodes succeeded. This supports perception ambiguity as a major enter-text failure source. Training reduced no-fill episodes (54 → 16), but increased fake-field fills (35 → 61).

Three step-20 examples:

- Seed 100028, success=True: `fill(2, "Lyda"); click(3)`
```text
[1] "Submit" (text) @ (80, 174)
[2] <text box> (text box) @ (106, 113)
```

- Seed 100020, success=False: `fill(2, "Annis"); click(1)`
```text
[1] "Submit" (text) @ (93, 165)
[2] <text box> (text box) @ (93, 165)
```

- Seed 100032, success=False: `fill(2, "Dannie"); click(1)`
```text
[1] "Submit" (text) @ (77, 179)
[2] <text box> (text box) @ (77, 179)
```

## Execution notes

Eval times: base 272 s; step20 120 s; old IDs 118 s (510 s total episode evaluation). End-to-end approximately 21 minutes, including loading, smoke test and analysis. Fixed paired_eval.py to GET /lease instead of POST; smoke rerun passed (1/2 successes). Port 8000 belongs to Caddy, so vLLM used 18000 and --llm override. No supervisor changes. Diagnosis uses saved pre-action observations.

Results copied to runs/eval on the Mac. Stopped only evaluation vLLM and environment services via the requested cleanup; no vLLM/server/pool processes remained, GPU memory 1 MiB. KEEP_ALIVE removed. Instance was not stopped, restarted or destroyed; no vast API calls.

## Merge eval

Commit b0cdabc, TINY_EYES_MERGE_PX=8, same 100 seeds/task and greedy think-512 configuration. Workers restarted for each model. Both runs completed all 300 unique task/seed pairs; zero null outcomes or embedded environment failures.

| Task | Step20 | Step20 merge | Step0 | Step0 merge |
|---|---:|---:|---:|---:|
| miniwob.click-button | 84/100 | 88/100 | 61/100 | 65/100 |
| miniwob.click-link | 51/100 | 58/100 | 23/100 | 32/100 |
| miniwob.enter-text | 17/100 | 34/100 | 9/100 | 28/100 |
| Overall | 152/300 | 180/300 | 93/300 | 125/300 |

Exact paired McNemar (A=original observation, B=merge):

```text
300 paired episodes  A=runs/eval/step20.jsonl  B=runs/eval/step20_merge.jsonl
task                            n  A ok  B ok  B-only  A-only        p
miniwob.click-button          100    84    88      12       8   0.5034
miniwob.click-link            100    51    58      12       5   0.1435
miniwob.enter-text            100    17    34      20       3   0.0005
ALL                           300   152   180      44      16   0.0004
```

```text
300 paired episodes  A=runs/eval/step0.jsonl  B=runs/eval/step0_merge.jsonl
task                            n  A ok  B ok  B-only  A-only        p
miniwob.click-button          100    61    65      24      20   0.6516
miniwob.click-link            100    23    32      21      12   0.1628
miniwob.enter-text            100     9    28      23       4   0.0003
ALL                           300    93   125      68      36   0.0022
```

Merge improves enter-text significantly for both models; button and link differences individually are not significant at 0.05. Step20 overall gains 28/300 (+9.3 percentage points), base gains 32/300 (+10.7 points).

Enter-text classes overlap; count / successes:

| Class | Step20 merge |
|---|---:|
| (a) Fake field / Submit fill | 31 / 0 |
| (b) Other field fill | 50 / 34 |
| (c) Wrong string | 0 / 0 |
| (d) Submit before fill | 5 / 0 |
| (e) No fill | 19 / 0 |
| (f) Forced thought close, any turn | 61 / 15 |

Fake-field fills fall from 61 to 31; all remaining 31 fail. Other-field fills rise from 23 to 50, with 34 successes. Coordinate classification includes the merged Submit element itself; merge does not prevent the policy from filling Submit. Some traces retain a separate `<text>` detection at Submit.

Examples:

- Seed 100021, success=False: `fill(2, "Vina"); click(1)`
```text
[1] "Submit" (text) @ (92, 155)
[2] <text> (text) @ (92, 155)
```

- Seed 100022, success=False: `fill(1, "Vina"); click(1)`
```text
[1] "Submit" (text/text box) @ (76, 156)
```

- Seed 100033, success=False: `fill(2, "Macie"); click(1)`
```text
[1] "Submit" (text) @ (83, 147)
[2] <text> (text) @ (83, 148)
```

Runtime: step20 merge 255 s; base merge 185 s. Optional base phase including restart/loading completed under ten minutes. No code fixes were needed. Outputs copied to the Mac; cleanup verified no evaluation vLLM/server/pool processes, GPU 1 MiB, KEEP_ALIVE removed. Instance left running for its watchdog.
