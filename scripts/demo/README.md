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

Free URL defaults to **Helpers ON**: 1280×800 CSS (1920×1200 policy pixels), rendered at
device scale 1.5. Helpers OFF restores the old 800×500 CSS viewport and scale 4.5. MiniWoB's
332×214 CSS defaults and scale 4.5 remain unchanged. Supply an HTTP(S) URL and goal. Free URL
has **no reward or automated success check**; it ends at `done()`, 15 **decisions**, or Stop.
A free-URL decision may execute up to three actions without consuming additional decisions. It uses a fresh isolated context and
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
`start`, `status`, `preview`, `observation`, `decision`, `feedback`, `step`, `error`, `outcome`, then `complete`.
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

## AMD Metal experiment (2026-11-24): rejected; CPU remains live

Built the same **b9190 / b64739e** in `~/tiny-eyes-demo/llama.cpp-metal` using the existing
Apple compiler and temporary `nix shell nixpkgs#cmake`, without a Nix profile or system install.
Reproduce with `scripts/demo/build-metal.sh` (copy it to `~/tiny-eyes-demo/build-metal.sh`).
It enables Metal and embedded runtime-compiled shaders, disables CURL and the bundled UI,
and builds only `llama-server`, `llama-bench`, and `llama-cli` (plus their dependencies),
with two low-priority build jobs. The build number is explicitly 9190 because the source
clone is shallow. No llama.cpp source was patched.

`--list-devices` reports **MTL0: AMD Radeon Pro Vega 20, 4080 MiB**, plus Accelerate. The GPU
has no unified memory or SIMD-group matrix multiply. Initial runtime shader setup takes time;
subsequent temporary server startup was 2–3 seconds. The three demo services remained on CPU
throughout this experiment; no production model PID was replaced.

Same trained Q8_0 model, four threads, `llama-bench -p 512 -n 128`:

| Backend / conditions | pp512 tok/s | tg128 tok/s |
|---|---:|---:|
| Installed CPU / app and model servers idle, 3 reps | 196.56 ± 2.03 | 27.22 ± 0.17 |
| Default Metal `-ngl 99 --device MTL0`, 1 rep | 18.62 | 8.79 |
| Metal with `GGML_METAL_SHARED_BUFFERS_ENABLE=1`, 1 rep | 16.98 | 7.73 |
| CPU during active user demo runs, 3 reps | 78.27 ± 7.85 | 11.71 ± 1.83 |

Metal measurements were taken alongside live CPU demo activity, so these are not isolated
hardware comparisons. The idle CPU measurement was checked before/after: no active app run,
no new recent-run ids, and unchanged model slot task ids. Metal was slower even against the
contended CPU measurement, and failed output validation independently of speed.

The real shared-buffer `/completion` request used the held-out browser prompt, temperature 0,
`n_predict=512`: **all 512 generated tokens were `@`** (707 prompt tokens, 46.00 s prefill,
74.83 s generation, 6.84 tok/s). A default-buffer control with a short arithmetic prompt,
temperature 0 and `n_predict=512` also returned only `@`; it was canceled after 32 streamed
chunks. Neither configuration produced coherent output. The server explicitly warned that
layer 3's Flash Attention tensor was assigned to CPU due to missing support, then disabled
auto Flash Attention. No hard Metal driver error was emitted. Numerical corruption's root
cause was not established; GPU benchmarks do not represent usable model inference.

The initial default three-repeat benchmark was stopped after roughly two minutes before
its first result. A one-repeat/no-warmup control completed; the apparent stall was very slow
GPU work, not a proven deadlock. `GGML_METAL_NO_RESIDENCY` had no effect in this x86 build
(the upstream conditional compiles that environment check out). Shared buffers did not fix
output corruption. Further GPU tuning and running both models in 4 GB VRAM were skipped
because the correctness and speed requirements already failed.

**CPU remains the only configured production backend.** `start.sh` retains the native CPU
command and preserves the running servers' `--poll 0` setting. The temporary GPU server on
8093 and benchmark processes were stopped; all other containers and user processes were
left untouched. Build products and diagnostics remain under `~/tiny-eyes-demo/` (about
4.1 GiB including HF sources; GGUFs add about 1.6 GiB, under the 10 GiB budget).

Final logged app replay, `click-button`, seed 42, both CPU agents:

| Agent | Outcome / turns | Step wall time | LLM | Mirage | Earlier CPU step |
|---|---|---:|---:|---:|---:|
| Original | success / 1 | 41.97 s | 35.64 s | 6.05 s | 35.31 s |
| Trained | success / 1 | 24.56 s | 18.07 s | 6.19 s | 21.88 s |

This replay overlapped diagnostics, so timing differences are not a model change. All 18
SSE events were verified in the persistent journal, without images, and `/api/runs` returned
the matching completed two-agent summary. The Mirage box overlay remains intact.

Remote diagnostic files are under `~/tiny-eyes-demo/logs/`: `build-metal*.log`,
`bench-cpu{,-idle}.{json,log}`, `bench-metal-{default,shared}.{json,log}`, `metal-smoke.log`,
and `metal-completion.json`. M5 evidence is under `runs/demo/`, including the default stream
control, idle-check snapshots, `final-cpu-both.jsonl`, and `logged-seed42{,-summary}.json*`.

## Free-URL helpers and browser controls (Phase C)

The **Helpers (wide viewport, no-change note, focused field)** checkbox is enabled by default
for free URLs and disabled/ignored for MiniWoB. API clients use `helpers=1|0` (free default 1,
MiniWoB always 0). The setting is saved in the event journal and recent-run summaries.
MiniWoB still uses the exact held-out training/eval prompt, raw action history, original
viewport/scale, merged perception and 8-action environment budget. Its model observation
is never filtered or augmented by these helpers; unit tests check this explicitly.

With helpers ON for free URLs only:

- **Wide render:** 1280×800 CSS at device scale 1.5. Policy screenshots and all action/box
  coordinates stay at `OBS_SCALE=1.5`, i.e. 1920×1200 pixels. The prompt states those pixel
  bounds. On Italian Wikipedia this makes the search input visibly expanded, not an icon.
- **No-change note:** compare hashes of the unannotated policy screenshots before/after all
  actions in one reply. Exact pixel equality appends `(the page did not change after your
  actions)` to the next prompt's history. Click markers and overlay boxes do not affect it.
- **Focused-field DOM helper — DEMO ONLY, NOT TRAINING/EVAL:** after a reply attempting
  `fill` or `type`, read only `document.activeElement`'s tag, type, value and placeholder.
  The next observation gains e.g. `(focused field: <input type=search placeholder="Cerca">
  contains "Gabriele d'Annunzio")` or `(no text field is focused)`. This does not discover
  targets or perform DOM-based actions. Values are limited to 500 characters, placeholders
  to 200, and password values in this helper line are redacted (literal model actions are still logged). Focus after a navigation may legitimately be
  lost, so this line describes current focus rather than scoring the previous typing.
- **Giant-element filtering:** discard elements with boxes covering over 35% of the policy
  image from the actual model observation and the slot's action references. Retained ids
  are not renumbered by the filter. This heuristic can hide a genuinely large control; disable
  Helpers for such a page. The overlay also suppresses giant boxes. In MiniWoB,
  giant elements remain in the model observation, matching training/eval.
- **Labelled history:** id-based actions include what the id meant when the action was
  chosen, e.g. `click(23) [<webpage>]` or `fill(31, "...") ["Cerca in Wikipedia"]`.
  Later actions in the same reply use that reply's original ids. Every helper-enabled
  observation states `(element ids are renumbered at every observation)`.

Free URLs now allow 15 **decisions**, with helpers either ON or OFF; the old 15-single-action
termination is removed only for free URLs. Logs/outcomes record `action_count` separately
and `page_url` after each decision. Helpers emit labelled `feedback` events containing their
exact lines. This remains an unscored experiment, separate from the historical MiniWoB
benchmark quoted in the header.

The free-URL **Recent** dropdown automatically stores the last 15 URL/goal/helper combinations
in this browser's localStorage, deduplicated by those fields. Selecting one fills the form
without starting a run. Nothing is synced to other browsers/accounts. If storage is blocked,
the in-page list still works for that page session.

**Progressive rendering:** a `preview` event delivers the policy-resolution screenshot
immediately after capture, before Mirage. The viewer clears stale boxes, then adds the new
boxes when the full `observation` arrives. Model decisions still wait for full perception.
The optional screenshot callback is demo telemetry; training/eval leave it unset and the
raw perception image is unchanged. History explicitly labels Model thinking, Actions and
Next prompt helpers; free URL counters say Decision and show total actions.

Viewport diagnostic, run only with app and both model servers idle:

```sh
ssh 100.82.143.17 'docker exec tey-demo-app python scripts/demo/probe-wikipedia.py --width 1280 --dsf 1.5'
```

Observed: search input `Cerca in Wikipedia` visible at CSS `[306,17,400.4,32]`; policy image
1920×1200; Mirage **6.20 s**, full navigation/perception **7.02 s**. Mirage detected the
placeholder inside the actual field (id 27 in that observation). No 1366-pixel fallback was
needed. Scale 1.5 avoids the 20.7-megapixel capture that scale 4.5 would create at this width.
The diagnostic's DOM visibility inspection is never passed to the policy.

Reproduce the requested helper-enabled trial:

```sh
python3 scripts/demo/smoke.py --agent both --helpers 1 --seed 42 \
  --free-url https://it.wikipedia.org/wiki/Pagina_principale \
  --goal "cerca la pagina di gabriele d'annunzio" \
  --output runs/demo/wikipedia-helpers-on.jsonl
```

The helpers-OFF baseline is the supplied user run: 800-pixel viewport, hidden search input,
repeated `fill(11, "Gabriele d'Annunzio"); click(11); press("Enter")`, identical screenshots
(Mirage cache hits), and termination at decision 6 due to the old 15-action cap. It was not
rerun because it is expensive and already demonstrates that failure. No original-model
OFF outcome was supplied; this is not a paired success-rate benchmark.

### Failure-analysis playback (Phase D)

`scripts/demo/playback.py` calls **the same `Demo.agent` loop** as the viewer, with an
optional recorder and a six-decision cap. It wraps `LLMPolicy._complete` without changing
prompt construction, budget forcing, transport, or action execution. Each completion's
exact prompt (including thinking extension and action-generation requests), returned text,
token count and finish reason are saved. The live app needs no restart for this harness.

Run inside `tiny-eyes-env:latest`, with repo `/app`, `PYTHONPATH=/app/src`,
`MIRAGE_THREADS=1`, and the remote `~/tiny-eyes-demo/playback` mounted at `/playback`:

```sh
python scripts/demo/playback.py --task 1 --output /playback
# After reviewing task 1:
python scripts/demo/playback.py --task 2 3 4 5 6 --output /playback
```

For a dedicated worker on the 2019 Mac (the name must be unused):

```sh
docker run --name tey-demo-playback --cpus 2 --memory 4g --shm-size 1g \
  -e PYTHONPATH=/app/src -e MIRAGE_THREADS=1 \
  -v "$HOME/tiny-eyes-demo/repo:/app:ro" \
  -v "$HOME/tiny-eyes-demo/playback:/playback" -w /app \
  tiny-eyes-env:latest python scripts/demo/playback.py --task 1 --output /playback
```

An exited `tey-demo-playback` can be removed by that exact name before creating the next
worker. Leave the live `tey-demo-app` and native model processes running.

Tasks are Italian Wikipedia, English Wikipedia, DuckDuckGo HTML, DuckDuckGo, example.com,
and Hacker News. Agents run **sequentially**, original then trained. Before each episode,
the harness waits for live `/api/status` to report no active run and no maintenance. A user
can continue using the live app; if a user starts during an episode, the harness pauses
before its next episode. Model latency can reflect shared-machine contention.

Each timestamped directory contains `manifest.json`, a self-contained `index.html`, and
`original/` + `trained/record.json`, event journals and per-decision directories. Raw images
have no annotations; boxed images use viewer colours and ids, with red crosses at resolved
click/fill coordinates. Before/after URLs/titles, intermediate actions, helper feedback,
perception/LLM timings and element counts are recorded. Prompt screenshots are at policy
resolution, 1920×1200 (1280×800 CSS, scale 1.5). Final body text and URL/title reads are
**evaluation-only DOM helpers** and never enter policy observations. Focused-field DOM
feedback remains the explicit demo-only helper described above.

The benchmark stops after a decision leaves the task's site family; this is recorded as
`scope_stop` and limits unrelated navigation/form interactions. This containment rule is
benchmark-only and is not a proposed scaffolding fix. Success uses the requested final-URL
criteria with a challenge-page text veto. Human failure tags and notes live on each step
in `record.json`; after review, rebuild the self-contained HTML with:

```sh
python scripts/demo/playback.py --render /playback/<run>
rsync -a 100.82.143.17:tiny-eyes-demo/playback/ runs/demo/playback/
```

Playback artifacts can include typed text and page contents. They stay in the two specified
workspaces (`runs/` is gitignored); no artifact is published by this harness.

Every decision also records the **well-formed raw action list/count** (same extractor with
its cap raised only for analysis), policy-parsed count, and actually attempted count.
`raw_has_done` and `cap_dropped_done` expose terminal calls lost beyond the existing
three-action parser cap. Per-action `url_changed` / `post_navigation` and per-decision
`post_nav_action_count` expose actions that continue after a URL change (including fragment
changes). `post_nav_mutating_action_count` excludes terminal `done()` and perception-only
`zoom()`; only this count raises the `post-nav-actions` diagnostic. Derived `diagnostic_tags`
flag dropped terminal calls and unsafe post-navigation actions mechanically; primary `failure_tag` and notes
are human judgement. These fields can be rebuilt from existing records by `--render`,
without rerunning inference. The production parser and navigation behavior are unchanged.

The 2026-11-24 diagnostic and ranked proposals are in
[the real-site bench report](../../results/2026-11-24_realsite_bench.md). Playback artifacts
remain gitignored; the report's local links work after syncing `runs/demo/playback/`.

### Free-URL scaffolding v2 (Phase E)

With URL mode + Helpers ON, `scaffold_v2=1` is now the default. `scaffold_v2=0` explicitly
replays the previous scaffolding; Helpers OFF also disables v2. MiniWoB always forces this
flag OFF, even if the client requests it. Tests pin the pre-v2 byte hashes of `prompt.py`,
`policy.py`, `actions.py`, `fastenv.py`, `observation.py`, and `env.py`, and retain the exact
MiniWoB prompt/action-budget regression test. Their contents are unchanged.

- **Reply handling:** the demo parses the entire returned answer, keeps up to three browser
  actions, and treats `done()` anywhere as separate terminal intent. A URL change stops
  remaining browser actions; the new document is perceived before terminal intent ends the
  episode. If the URL changed after screenshot capture, it captures/perceives again.
  Skipped-action counts/reasons appear in the next observation and feedback. The underlying
  policy's 512-token thinking budget, sentence extension, and 48-token answer limit stay the
  same. A terminal call beyond the returned text cannot be recovered.
- **Repeat guard:** a failed or pixel-identical action is remembered by frame hash, kind,
  resolved point and typed text (or unresolved call). Repeating it on the same frame emits
  an error without calling `Slot.step`. Zoom is exempt. Changed pixels are not proof of goal
  progress; this guard does not detect every navigation/selection cycle.
- **Blocked outcome:** main-document HTTP errors (including 403/418), the DDG 418 URL,
  recognizable support/error text and CAPTCHA challenges end with `blocked`, including before
  the first model call. UI and persistent logs include the reason/status. This recognizes
  failure; it does not bypass a challenge. Text detection is heuristic and may misclassify a
  page discussing the same error text.
- **DOM role annotations (DEMO ONLY):** inspect visible input/textarea/contenteditable,
  button and link geometry; tag overlapping **existing Mirage boxes**, adding an input's
  placeholder. No DOM target, text, href or locator is added to the action set. Actions still
  use Mirage coordinates through the unchanged environment. Order inputs first, then buttons,
  then links, then other elements. Renumber to 1..N; retain detector-confidence order within
  each group. Drop lowest-ranked plain text to approach 30 entries; controls and non-text
  objects are retained, so the list can exceed 30. Complete Mirage misses and large grouped
  text remain possible, and dynamic layout between capture and annotation can misalign roles.
- **History:** each line is prefixed with its decision number. Historical ids are not given
  a new version syntax. Existing semantic action labels and the renumbering warning remain.

V2 playback also saves an initial raw/boxed frame for zero-decision blocked episodes. Guard,
role, skipped-action and terminal-intent events are recorded separately from actions actually
executed. The production event journal carries `scaffold_v2` and blocked reasons.

Repeat the matched bench in a dedicated `tey-demo-*` worker, mounting
`~/tiny-eyes-demo/playback-v2` as `/playback`:

```sh
python scripts/demo/playback.py --task 1 2 3 4 5 6 --scaffold-v2 1 --output /playback
rsync -a 100.82.143.17:tiny-eyes-demo/playback-v2/ runs/demo/playback-v2/
```

The v1 playbacks stay untouched. The matched protocol uses the original Phase D goals
(including `tiny eyes reinforcement learning` for both DuckDuckGo tasks), seed 42 and six
maximum decisions. Site contents and server blocks can vary with time; this is a diagnostic
comparison of single trials, not a controlled success-rate estimate.
