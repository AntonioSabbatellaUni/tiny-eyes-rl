# Astra execution handoff

Run from the root of the `te-astra` worktree. The [advice](ADVICE_ASTRA_RELIABILITY.md) describes
the original baseline and spending assumptions. This revision adds a reproducible first pass.
The **first comparison is unchanged A against itself**. No new checkpoint is needed.

## What the review changed

| Priority | Issue | Current behavior and check |
|---|---|---|
| High | Native schemas were lost by the live benchmark wrapper. Text answers became invalid native stops. | `v2_daytoday.py` forwards schemas and captures the benchmark-only answer tool locally. The local greedy generator reuses the demo's two-stage budget. Check `tests/test_v2_daytoday.py`. Rerun the control with this code. |
| High | A stripped thinking delimiter had a training mask of one with a dummy log probability. An overflowing image could survive rollback without its placeholder. | `train/v2_agent_loop.py` masks reconstructed delimiters and rolls back undelivered images. See `tests/test_v2_loop.py`. Verify against the real backend during the one-update smoke. |
| High | Unavailable episodes could look like zero reward and create false mixed groups. | `v2_curriculum.py` refuses unscored and injected screens. `v2_eval_table.py` separates outages and overflow. `make_dataset.py` checks MiniWoB membership across both manifests. `webshop_rollouts.py` checks split membership for explicit indices. |
| High | Screen workers could reject a BID obtained by a read and lose a terminal result after an action error. | `miniwob_screen.py` preserves lookup targets until the next observation and handles the final result. Local generation respects temperature. Use the remote server for matched 512-token thinking plus action continuation. |
| Medium | Timeout, stale identifier and repeated read all looked like generic failures or ran out the clock. | Opt-in demo modes below. Tests use scripted replies. One refresh uses BrowserGym 0.14.3's private `_get_obs`. Verify it on the pinned browser before a live comparison. |
| Medium | SFT could imitate the deliberate mistake or count duplicates as extra demonstrations. | `build_sft_data.py --best-of` keeps a short clean success per seed or shop goal. The injected action is context only. `sft_train.py --audit-only` checks templating, masks and lengths without model weights. |

## Reproduce a panel

`scripts/v2/astra.py` prints commands by default. **Only append `--execute` for a separately
approved run.** It never provisions services, rents or trains. Use the Python environment with the
dependencies of the selected driver. Defaults are an existing thinking-capable vLLM server on
loopback port 18010, MiniWoB pool on 19201 and synthetic WebShop on 3301. Override with
`--model-url`, `--pool`, `--shop` or `--workers`. Use service addresses without credentials.
Check the served checkpoint, its processor, revision and 16,384-token context before each arm.
Use a unique served name and run label per checkpoint. The label does not load weights.

The live driver also needs local Chromium and BrowserGym. Use an isolated signed-out browser,
supervised read-only navigation, and the six listed development tasks only. No action sandbox
is implied by their goals. Raw output is private under `runs/astra/RUN/PANEL/`. Live transcripts
also use `runs/v2-demo/trajectories/`. Use fresh labels for reruns. The panel driver refuses
to overwrite a directory.

```bash
python scripts/v2/astra.py live a0 --harness legacy
python scripts/v2/astra.py live a1 --harness recovery
python scripts/v2/astra.py live a2 --harness history
```

Legacy is the original demo loop with the repaired benchmark adapter. Recovery adds current-role
hints, timeout reconciliation and duplicate guards. History adds retention of the current page,
goal and reads with an approximate image allowance. These switches are demo-only. A timeout
blocks the same action on the original address. This cannot guarantee exactly-once effects when
the model changes verbs or identifiers. The live checker still uses the manifest's address rule.
Inspect destination headings and duplicate effects before treating a result as verified.

After execution, run the following comparison for a0 against a1 and then a1 against a2.
The three greedy sessions measure site and timing variability. They are not independent samples
of a stochastic policy.

```bash
python scripts/v2/reliability.py --suite live --expected 6 --k 3 \
  --control runs/astra/a0/live/*.jsonl --candidate runs/astra/a1/live/*.jsonl
```

## Checkpoint selection and synthetic data

Run each development panel for A and again for every candidate, including stock 2B.
Serve 2B with its own processor and stop configuration using `scripts/v2/box_vllm.sh`.
Use the same winning live mode on each checkpoint. Never apply the 0.8B staging pins to 2B.

| Panel | Contents | Scorer suite, expected, k |
|---|---|---|
| clean | Two validation families × six seeds × three samples | miniwob, 12, 3 |
| probe | Same panel with one synthetic invalid click before generation | miniwob, 12, 3 |
| shop-dev | 30 fixed validation goals, greedy | webshop, 30, 1 |
| collect | Six training families × eight seeds × four samples with injected click | SFT input only |
| shop-replay | 52 train goals × four samples | Optional SFT input |
| screen | Six train families × two seeds × eight samples and 24 train shop goals × eight | Curriculum only |
| frozen | 130 r12 MiniWoB episodes and 100 generalization goals | miniwob, 130, 1 and webshop, 100, 1 |

```bash
python scripts/v2/astra.py clean A
python scripts/v2/astra.py probe A
python scripts/v2/astra.py shop-dev A
python scripts/v2/reliability.py --suite miniwob --expected 12 --k 3 \
  --control runs/astra/A/probe/miniwob.jsonl --candidate runs/astra/C/probe/miniwob.jsonl
python scripts/v2/reliability.py --suite webshop --expected 30 --k 1 \
  --control runs/astra/A/shop-dev/webshop.jsonl --candidate runs/astra/C/shop-dev/webshop.jsonl
```

Compare like panels. The probe simulates a parser rejection, not a changing page. It consumes no
model decision and never reaches the browser. `valid_action_within_two` measures regained control.
Require native success as well. `pass_all` means every trial succeeded, `pass_any` means at
least one did. Both use scheduled trials. WebShop success here requires a perfect purchase.
Check scored coverage and paired wins/losses before interpreting gains. Repeat borderline results
on fresh tasks. Do not select using the frozen panel.

### One additional SFT pass

Prefer cached raw teacher and perfect train shop rollout files. Supply raw messages, actions and
pixels, not a previous builder output that discarded seeds. Use the correct box paths for local
MiniWoB pages. The following preparation commands are for the execution agent.

```bash
python scripts/v2/astra.py collect A
python scripts/v2/astra.py shop-replay A
python scripts/v2/build_sft_data.py runs/astra/mix.jsonl \
  runs/astra/A/collect/miniwob.jsonl "$TEACHER_RAW" "$SHOP_RAW" --astra-mix
python scripts/v2/sft_train.py --init "$A_DIR" --data runs/astra/mix.jsonl --max-len 12288 --audit-only
scripts/v2/run_sft_box.sh --dry-run r13-recovery runs/astra/mix.jsonl "$A_DIR" --max-len 12288
```

Set `A_DIR` to the verified local r12a-sft step 34 export, `TEACHER_RAW` to the audited clean
train screen and `SHOP_RAW` to the train rollouts. Check that the teacher source and prompts are
correct. Source names alone cannot prove provenance. The mix requires 32 distinct examples per
source, 12 maximum per MiniWoB task. If short, stop and inspect yield. A fresh collection block
uses a different run name and `--start 7108`. Combine only raw shards of the same cohort.
After a clean audit and cost check, the SFT wrapper without `--dry-run` fits and exports.
Use a new run name because the wrapper replaces an existing export of the same name.

### Conditional GRPO and final comparison

```bash
python scripts/v2/astra.py screen C
python scripts/v2/curriculum_manifest.py --run r14-short --max-success 0.9 \
  --mix miniwob=0.5,webshop=0.5,webarena=0 \
  --miniwob runs/astra/C/screen/miniwob.jsonl --webshop runs/astra/C/screen/webshop.jsonl \
  --out runs/astra/C/curriculum.json --report runs/astra/C/curriculum.md
```

Require 96 MiniWoB and 192 WebShop records with all eight unique samples per group. Inspect the
report for at least nine mixed groups of 36 and signal in both environments. Do not train on
validation, injected screen rows or test variants. Review semantic variants before adding families.

Use [the pilot runbook](V2_PILOT_RUNBOOK.md) with the verified winning parent and matching digest.
Pass `--curriculum runs/astra/C/curriculum.json` to the launcher from the machine holding that file.
Use these caller overrides for the short run. Perform the smoke first and calibrate entropy before
the pilot. Do not use a default full-stage launch.

```bash
export TINY_EYES_ACTION_FORMAT=tools TINY_EYES_V2_OBS_HISTORY=full PILOT_ENV_HOST=box
export PILOT_VARIANT=mm PILOT_UPDATES=10 PILOT_SAVE_EVERY=5 PILOT_EVAL_EVERY=5
export PILOT_INVALID_PENALTY=0 PILOT_EMPTY_PENALTY=0 PILOT_PERFECT_BONUS=0
export PILOT_GUARD_MIN_ENTROPY=0.16 PILOT_GUARD_MAX_GRAD=10 PILOT_KL_COEF=0.01
export PILOT_HF_NATIVE=0 PILOT_COPY_NATIVE=0
```

Set `PILOT_INIT_MODEL` and `PILOT_INIT_MODEL_SHA256` together. Replace the illustrative entropy
floor with half the healthy starting entropy. Verify the effective configuration, group variance,
memory and token masks during smoke. Check validation at step 5. Stop on regressions.
Use `astra.py frozen` for the locked control and winner, then score both files separately.

**Spend is not automatically capped by these scripts.** Measure a short batch before continuing,
include actual download and upload rates and storage, reserve shutdown time, and respect the
roughly $1 experiment limit. Existing launcher guards cover compute. Defer if the stage estimates
or actual costs do not fit. Nothing here establishes an accuracy gain without new runs.
