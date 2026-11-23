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

## Resume to step 30

Resumed checkpoint20 model, optimizer, RNG and scheduler; updates21–30 completed. TEXT_SEEDS=2000 (50% text), batch/mini-batch4, merge8, env10x3. CUDA allocator OOM mapping warnings recovered; no fatal OOM/Ray failure, and no fallback overrides used.

| Step | Reward | Gen s | Update s |
|---|---:|---:|---:|
| 21 | 0.25000 | 40.3 | 141.7 |
| 22 | 0.46875 | 38.4 | 103.4 |
| 23 | 0.25000 | 40.3 | 116.2 |
| 24 | 0.43750 | 32.3 | 138.2 |
| 25 | 0.31250 | 34.3 | 104.8 |
| 26 | 0.25000 | 26.2 | 133.7 |
| 27 | 0.43750 | 40.3 | 107.5 |
| 28 | 0.68750 | 34.3 | 106.1 |
| 29 | 0.65625 | 46.3 | 135.1 |
| 30 | 0.40625 | 42.3 | 101.8 |

Step30 val: button19/20 (.95), link12/20 (.60), text11/20 (.55), total42/60. Saved /workspace/ckpt/pilot1/global_step_30; merged /workspace/hf_pilot1_step30. Disk38GB free before save, no checkpoint deletion.

Same paired seeds100020–100119, think512, eval env20x2. Step0 uses original observations, so that comparison combines training and perception changes.

| Task | Step0 | Step20 merge | Step30 merge |
|---|---:|---:|---:|
| miniwob.click-button | 61/100 | 88/100 | 94/100 |
| miniwob.click-link | 23/100 | 58/100 | 61/100 |
| miniwob.enter-text | 9/100 | 34/100 | 48/100 |
| Overall | 93/300 | 180/300 | 203/300 |

Exact paired McNemar:

```text
300 paired episodes  A=runs/eval/step20_merge.jsonl  B=runs/eval/step30_merge.jsonl
task                            n  A ok  B ok  B-only  A-only        p
miniwob.click-button          100    88    94       8       2   0.1094
miniwob.click-link            100    58    61      10       7   0.6291
miniwob.enter-text            100    34    48      19       5   0.0066
ALL                           300   180   203      37      14   0.0018
```

```text
300 paired episodes  A=runs/eval/step0.jsonl  B=runs/eval/step30_merge.jsonl
task                            n  A ok  B ok  B-only  A-only        p
miniwob.click-button          100    61    94      34       1   0.0000
miniwob.click-link            100    23    61      43       5   0.0000
miniwob.enter-text            100     9    48      42       3   0.0000
ALL                           300    93   203     119       9   0.0000
```

Step0→step30 overall exact p=1.21032599e-25; printed zeros are rounding. Step20→step30 overall p=.0018, text p=.0066. Zero null outcomes. One embedded /step500 error: button seed100110 emitted click_xy(4,"Previous"), causing numeric coordinate parsing ValueError; counted as failure.

Enter-text classes overlap; count/successes:

| Class | Count / successes |
|---|---:|
| (a) Fake field/Submit fill | 24 / 0 |
| (b) Other field fill | 67 / 48 |
| (c) Wrong string | 0 / 0 |
| (d) Premature Submit | 0 / 0 |
| (e) No fill | 9 / 0 |
| (f) Forced thought close, any turn | 43 / 17 |

Fake-field fills31→24, other fills50→67, no fills19→9. Diagnosis is coordinate-based without DOM verification.

### GPU logger

Logger began late; training summary covers only final training minutes. Minute boundaries inclusive; eval window includes idle time around106s evaluation.

All sampled phases
```text
380 samples (~13 min)
GPU util: mean 23%  median 11%  >=90%: 5%  <10% (idle): 49%
memory: mean 14.9 GiB  max 23.4 GiB
power: mean 143 W  max 290 W
```

Partial training through17:43 UTC
```text
138 samples (~5 min)
GPU util: mean 27%  median 21%  >=90%: 2%  <10% (idle): 16%
memory: mean 19.6 GiB  max 23.4 GiB
power: mean 168 W  max 282 W
```

Eval17:49–17:51 UTC
```text
90 samples (~3 min)
GPU util: mean 33%  median 30%  >=90%: 10%  <10% (idle): 46%
memory: mean 19.3 GiB  max 19.3 GiB
power: mean 165 W  max 285 W
```

Approximately44 minutes end-to-end; trainer progress32m34s including validation; paired eval106s. Copied training log to runs/pilot1/train_pilot1_resume30.log, GPU CSV to runs/pilot1/gpu_util_resume30.csv, eval outputs to runs/eval. Cleanup verified: trainer/Ray, vLLM, envs and logger PID26416 stopped; GPU1MiB; KEEP_ALIVE removed. Checkpoints/HF model preserved; instance left running for watchdog.

## Run pilot2 (20→40)

New RTX3090 box, vLLM0.23.1rc dev build, env6x3 and Ray10CPUs. Started fresh optimizer/trainer from step20 HF weights, resume disabled: k corresponds to overall20+k. This is a separate branch from pilot1 step30, not a continuation of that checkpoint. TEXT_SEEDS3000/LINK_SEEDS2000 (6000 rows total:50% text,33% link,17% button); merge8; batch/mini-batch4. No fatal compatibility/PID error, no fallback or reinstall. CUDA allocator OOM mapping warnings recovered.

| Pilot2 k (overall) | Reward | Gen s | Update s | Step s | PIDs sampled |
|---|---:|---:|---:|---:|---:|
| 1 (21) | 0.46875 | 40.3 | 140.1 | 211.4 | 2787 |
| 2 (22) | 0.25000 | 44.2 | 179.2 | 259.7 | 2779 |
| 3 (23) | 0.53125 | 38.3 | 154.4 | 224.2 | 2781 |
| 4 (24) | 0.40625 | 42.2 | 189.0 | 269.2 | 2786 |
| 5 (25) | 0.43750 | 30.2 | 129.6 | 186.9 | 2786 |
| 6 (26) | 0.56250 | 34.2 | 163.3 | 228.8 | 2786 |
| 7 (27) | 0.81250 | 58.3 | 200.6 | 299.1 | 2787 |
| 8 (28) | 0.12500 | 56.3 | 177.3 | 271.6 | 2789 |
| 9 (29) | 0.53125 | 56.3 | 148.6 | 236.1 | 2795 |
| 10 (30) | 0.28125 | 40.2 | 138.3 | 220.4 | 2791 |
| 11 (31) | 0.59375 | 56.3 | 163.6 | 252.7 | 2807 |
| 12 (32) | 0.28125 | 44.3 | 136.5 | 209.1 | 2813 |
| 13 (33) | 0.78125 | 44.2 | 132.6 | 205.1 | 2810 |
| 14 (34) | 0.40625 | 62.3 | 133.6 | 223.8 | 2808 |
| 15 (35) | 0.40625 | 64.3 | 121.8 | 212.1 | 2793 |
| 16 (36) | 0.28125 | 70.3 | 151.4 | 252.7 | 2793 |
| 17 (37) | 0.34375 | 46.3 | 135.2 | 208.7 | 2797 |
| 18 (38) | 0.28125 | 52.3 | 157.0 | 239.8 | 2808 |
| 19 (39) | 0.37500 | 52.2 | 230.9 | 333.5 | 2801 |
| 20 (40) | 0.53125 | 56.3 | 168.3 | 278.6 | 879 |

PIDs sampled after completion, not peak; k20 sample879 was after processes exited. Highest observed during validation2834, below3500 fallback threshold.

| Validation | Button /20 | Link /20 | Text /20 | Total /60 |
|---|---:|---:|---:|---:|
| k0 | 17 | 11 | 10 | 38 |
| k10 | 20 | 11 | 11 | 42 |
| k20 | 20 | 10 | 8 | 38 |

Checkpoints saved at k10/k20. Parent copier converted and verified HF weights; waited for /workspace/hf_pilot2_step20/.ok, then served as step40:18000. No merger run by this worker. Paired eval used env12x2,concurrency24,same100 seeds/task,think512. Different box/vLLM version is a comparison caveat.

| Task | Step20 merge | Step30 merge | Step40 merge |
|---|---:|---:|---:|
| miniwob.click-button | 88/100 | 94/100 | 95/100 |
| miniwob.click-link | 58/100 | 61/100 | 59/100 |
| miniwob.enter-text | 34/100 | 48/100 | 56/100 |
| Overall | 180/300 | 203/300 | 210/300 |

Exact paired McNemar:

```text
300 paired episodes  A=runs/eval/step30_merge.jsonl  B=runs/eval/step40_merge.jsonl
task                            n  A ok  B ok  B-only  A-only        p
miniwob.click-button          100    94    95       2       1   1.0000
miniwob.click-link            100    61    59      11      13   0.8388
miniwob.enter-text            100    48    56      23      15   0.2559
ALL                           300   203   210      36      29   0.4570
```

```text
300 paired episodes  A=runs/eval/step20_merge.jsonl  B=runs/eval/step40_merge.jsonl
task                            n  A ok  B ok  B-only  A-only        p
miniwob.click-button          100    88    95       8       1   0.0391
miniwob.click-link            100    58    59      10       9   1.0000
miniwob.enter-text            100    34    56      28       6   0.0002
ALL                           300   180   210      46      16   0.0002
```

Complete300 unique pairs; null outcomes0, episodes with embedded env-failure errors0. No significant overall difference vs step30; significant improvement vs step20.

Enter-text classes overlap; count/successes:

| Class | Count / successes |
|---|---:|
| (a) Fake field/Submit fill | 19 / 0 |
| (b) Other field fill | 80 / 56 |
| (c) Wrong string | 0 / 0 |
| (d) Premature Submit | 1 / 0 |
| (e) No fill | 1 / 0 |
| (f) Forced thought close, any turn | 1 / 1 |

Coordinate-based diagnosis without DOM verification. Fake-field fills24→19 vs step30, other fills67→80; no-fill9→1.

GPU training logger (ends with run_grpo.sh; excludes paired eval):
```text
2736 samples (~91 min)
GPU util: mean 25%  median 17%  >=90%: 3%  <10% (idle): 23%
memory: mean 17.7 GiB  max 23.6 GiB
power: mean 157 W  max 201 W
```

Time: trainer progress1h21m52s; paired eval562s; approximately107min end-to-end including setup, initial validation, copier wait and evaluation loading. GPU logger covers~91min. Logs copied to runs/pilot2/train_pilot2.log and runs/pilot2/gpu_pilot2.csv; eval outputs copied to runs/eval. Cleanup verified no own trainer/vLLM/env/pool/logger processes, GPU19MiB, KEEP_ALIVE removed. Checkpoints/HF preserved; instance not stopped/destroyed and no vast API calls.
