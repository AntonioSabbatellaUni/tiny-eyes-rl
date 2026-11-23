# Live Tiny Eyes demo

Open **http://100.82.143.17:8090** from the M5 (Tailscale connected).

On the 2019 Mac:

```sh
~/tiny-eyes-demo/start.sh
~/tiny-eyes-demo/stop.sh
```

From the M5:

```sh
ssh 100.82.143.17 '~/tiny-eyes-demo/start.sh'
ssh 100.82.143.17 '~/tiny-eyes-demo/stop.sh'
```

`start.sh` is idempotent, refuses occupied model ports, and leaves unrelated processes alone.
`stop.sh` addresses only `tey-demo-app`, `tey-demo-convert`, `tey-demo-test`, and saved model
PIDs whose commands still identify the demo models. It never stops other containers or servers.
The app uses at most three Docker CPUs and 4 GiB RAM; each native model uses four threads.
No host packages are installed. No service is registered to launch at login.

| Port | Process | Location / logs |
|---|---|---|
| 8090 | `tey-demo-app`, `tiny-eyes-env:latest` | `~/tiny-eyes-demo/repo`; `docker logs tey-demo-app` |
| 8091 | native `llama-server`, original Q8_0 | `~/tiny-eyes-demo/logs/original.log` |
| 8092 | native `llama-server`, trained Q8_0 | `~/tiny-eyes-demo/logs/trained.log` |

Model files are in `~/models/tiny-eyes-rl/`:

- `qwen3.5-0.8b-base-q8_0.gguf`
- `qwen3.5-0.8b-tiny-eyes-step40-q8_0.gguf`

Both are converted using llama.cpp **b9190 / b64739e**, matching the native server. The trained
HF source is `runs/weights/hf_pilot2_step20` on the M5 (40 cumulative GRPO steps). It is copied
by tar/SSH, then checked against its `SHA256SUMS`. The original is the public
`Qwen/Qwen3.5-0.8B` HF model. `convert.sh` runs in a throwaway `tey-demo-convert` Python
container with CPU torch; sources/tooling are under `~/tiny-eyes-demo/`. Intermediate HF
sources/tooling can be removed after verification; serving requires only GGUFs and the repo.
PID files live in `~/tiny-eyes-demo/pids/`. Model logs and conversion log are under `logs/`.

## Using it

Choose a MiniWoB task, an optional seed, and original/trained/both. The trained tasks are
listed first. Both agents get the same seed, isolated contexts in one Chromium, and concurrent
policy calls. Mirage calls share a serialized worker/cache. MiniWoB goal/reward/done are the
training environment's own values. Episodes allow eight steps, including actions in a
multi-action reply. Unparsable replies also consume a decision turn.

Free URL uses an 800×500 CSS viewport (1200×750 policy image), compared with MiniWoB's
unchanged 332×214 defaults. Supply an HTTP(S) URL and goal. It has **no reward or automated
success check**; it ends at `done()`, 15 steps, or Stop. It uses a fresh isolated context and
no saved user login. Some websites reject automation, need consent, or exceed Mirage's OCR
capacity; an unsuccessful attempt is expected. All actions still use coordinates, never DOM.

Each pane shows the policy-resolution screenshot, last click marker, goal, phases, elements,
thinking/token count, actions, errors, reward/done, and LLM/Mirage timings. Thinking is shown
after the model call completes. Stop prevents the next action; the current blocking model or
Mirage call must finish (model HTTP timeout: 300 s). Closing the viewer also requests a stop
when the SSE disconnect is detected. One comparison may run at a time to bound host usage.
Mirage often takes 6–7 s per uncached observation on this Intel Mac. There is no authentication
or TLS: this is a demo for a trusted network, and the three services bind to `0.0.0.0`.

Both models use the existing `LLMPolicy`, temperature 0, thinking budget 512 (plus the existing
sentence-ending extension), merged observations, and `sample_variant(seed, True)` /
`chat_prompt` exactly as eval does. Q8 inference can differ from the reported bf16 benchmark.
The 31% → 70% header quotes the historical 300-episode evaluation; this live demo is not a
fresh benchmark.

## Deploy code changes

From this repository on the M5:

```sh
rsync -az --exclude runs/ --exclude .git/ --exclude .venv/ --exclude __pycache__/ \
  ./ 100.82.143.17:tiny-eyes-demo/repo/
scp scripts/demo/start.sh scripts/demo/stop.sh 100.82.143.17:tiny-eyes-demo/
ssh 100.82.143.17 'docker restart tey-demo-app'
```

## API and checks

`GET /api/tasks` lists tasks. `GET /api/run` is an SSE stream; its query takes `id`,
`mode=miniwob|url`, `agent=original|trained|both`, `task`, `seed`, `url`, and `goal`.
`POST /api/stop?id=...` requests stop for that run. SSE `data` is one JSON object per event:
`start`, `status`, `observation`, `decision`, `step`, `error`, `outcome`, then `complete`.
Comments are sent as keepalives during slow calls.

```sh
curl -N 'http://100.82.143.17:8090/api/run?id=manual-1&mode=miniwob&task=click-button&seed=42&agent=both'
curl -X POST 'http://100.82.143.17:8090/api/stop?id=manual-1'
docker run --rm --name tey-demo-test -v "$PWD:/app" -w /app tiny-eyes-env:latest \
  sh -c 'pip -q install pytest; PYTHONPATH=src python -m pytest -q tests'
```

Torch-dependent optimizer tests skip in the environment image, and can be run in the
conversion container with its CPU torch plus pytest/pillow/numpy. Demo smoke-test evidence
is saved on the M5 in `runs/demo/` (not committed).

## Verified on the 2019 Mac (2026-11-23)

- All **40 unit tests passed**, including optimizer tests in the CPU-torch conversion container.
- Pinned ruff passes for changed Python files; whole-repo lint still reports two existing E702
  errors in `scripts/paired_eval.py` (untouched).
- Page fetched from the M5 with HTTP 200. Real viewer checked in light/dark mode at 1024 px;
  task controls stay on one row without horizontal overflow.
- Both native completion smokes returned coherent text and fingerprint `b9190-b64739e`.
- SHA-256 of transferred trained weights verified on the 2019 Mac.

Concurrent SSE run, `click-button`, seed **42**:

| Agent | Outcome | Decision turns | Step wall time | LLM | Mirage | Total incl. initial observation |
|---|---|---:|---:|---:|---:|---:|
| Original | success / reward 1 | 1 | 35.31 s | 30.26 s | 4.78 s | 40.39 s |
| RL-trained | success / reward 1 | 1 | 21.88 s | 16.08 s | 5.52 s | 26.97 s |

Original used `click(2)` (528 thinking tokens, including the sentence extension). Trained used
`fill(2, "Submit")` (148 thinking tokens); the click inside `fill` activated the button and
MiniWoB awarded success. The reward is shown exactly as the task reports it.

Free URL: original on `https://example.com`, goal “click the More information link”, reached
IANA's **Example Domains** page at turn 3 by clicking the visible **Learn more** link after
some misplaced `fill` attempts. It was stopped during thinking turn 4, with no further browser
action, no errors/crash, and no score. Total 170.45 s including the stopped thinking call.
Executed turn wall times: 36.94, 52.74, 40.08 s (five browser actions across three turns).

Stop before the first decision was also checked: both agents reported stopped at step 0.
Stop/start and repeated start were tested, with the three services healthy afterward.
The throwaway conversion container was removed by name; its HF sources and logs remain.
A full 300-episode benchmark was not rerun.

Evidence on the M5: `runs/demo/{both-seed42.jsonl,summary.json,free-url.jsonl,stop.jsonl,
original-completion.json,trained-completion.json,trained-sha256.txt,gguf-sha256.txt,STATUS.log}`.

## Persistent run history

The app mounts `~/tiny-eyes-demo/logs` at `/logs`. Each produced SSE event is appended to
`~/tiny-eyes-demo/logs/runs.jsonl`, excluding the base64 image. It includes UTC timestamp,
run id, agent, step, actions/errors, timings/outcome, and the run's site mode, task, seed,
URL and goal. MiniWoB's generated goal becomes available at the first observation. Events
and final outcomes are recorded even when the viewer disconnects. The journal retains the
last 50 runs; screenshots are not saved. Use a unique id for every API run.

```sh
ssh 100.82.143.17 'tail -f ~/tiny-eyes-demo/logs/runs.jsonl'
ssh 100.82.143.17 'docker logs --tail 30 tey-demo-app'
curl http://100.82.143.17:8090/api/runs
```

Stdout has a single start and end line for each run. `/api/runs` and the viewer's **Recent
runs** list expose the latest 20 summaries. They survive container recreation. Interrupted
runs are marked as such when the journal is loaded. The journal records goals and model
thinking; keep it within the trusted demo network.

Before **any** maintenance restart, verify both model `/slots` responses have no
`is_processing: true` and the app `/api/status` has an empty `active` list. The helper below
checks both and atomically blocks new app runs until restart (or explicit unlock):

```sh
ssh 100.82.143.17 'docker exec tey-demo-app python scripts/demo/idle.py --lock'
# Only proceed with the planned restart if the helper exits 0.
# To cancel maintenance without restarting:
curl -X POST 'http://100.82.143.17:8090/api/maintenance?enabled=0'
```

The first migration from the older app used a conservative established-SSE-socket and
Chromium-renderer check because that version lacked `/api/status`. Subsequent maintenance
uses the explicit app state and gate. Never stop an active run for deployment.
