# WebArena-Verified smoke test — shopping_admin (v1.2.3)

Date: 2026-11-24. Branch `feat/browsergym-rl-v2`. Host for the environment: 2019 Intel Mac (`100.82.143.17`, 16 logical cores, 32 GB RAM, Docker via `/usr/local/bin/docker`). Driver and evaluator: M5 Mac.

**Result: works end to end.** The native evaluator gives 1.0 for the correct answers and 0.0 for the off-by-one answers, on 2 retrieve tasks (task 11, task 77).

## 1. Environment (2019 Mac)

Started with the same port mapping and env var that `webarena-verified env start --site shopping_admin` uses (from `environments/container/config.py` and `manager.py`: container port 80, env-ctrl 8877; host ports 7780/7781; `WA_ENV_CTRL_EXTERNAL_SITE_URL=http://localhost:7780`):

```bash
ssh 100.82.143.17 '/usr/local/bin/docker run -d --name tey-wa-shopping-admin \
  -p 7780:80 -p 7781:8877 -e WA_ENV_CTRL_EXTERNAL_SITE_URL=http://localhost:7780 \
  am1n3e/webarena-verified-shopping_admin@sha256:d0531dd27ed98d0c459ff9e88118bf2ed8b660b0ed99c38837db46c065a5be13'
```

Access from the M5 through an SSH tunnel (left open):

```bash
ssh -f -N -o ExitOnForwardFailure=yes -L 7780:localhost:7780 -L 7781:localhost:7781 100.82.143.17
```

| Measure | Value |
|---|---|
| Time from `docker run` to first HTTP 200 on `/` | ~16 s (polled every 2 s) |
| Login works (Playwright, `admin`/`admin1234`) | ~3 s after first HTTP 200 |
| Container RAM, idle, after start | 1.06–1.07 GiB (Docker VM limit 5.86 GiB) |
| Container CPU | peak ~330 % during startup; 0.7 % idle |
| Demo app (`tey-demo-app`) during test | untouched, still `Up 5 hours`, 175 MiB |
| llama-server (8091, 8092) | untouched; RSS ~295 MB and ~150 MB |

Nothing was stopped on the 2019 Mac. The only container created is `tey-wa-shopping-admin`. It is **left running** because it is cheap (about 1 GB idle).

Stop / restart / remove (only this container):

```bash
ssh 100.82.143.17 '/usr/local/bin/docker stop tey-wa-shopping-admin'    # stop
ssh 100.82.143.17 '/usr/local/bin/docker start tey-wa-shopping-admin'   # restart (keeps ports)
ssh 100.82.143.17 '/usr/local/bin/docker rm -f tey-wa-shopping-admin'   # remove
```

## 2. Scripted agent and native evaluation (M5)

Tasks (from `runs/v2-wa/source/tasks.json`, both `retrieve`, both `AgentResponseEvaluator`):

- **task 11**: "Get the total number of reviews that our store received so far that mention term "disappointed"". Expected `[6]`.
- **task 77**: "Get the total number of Pending reviews amongst all the reviews". Expected `[5]`.

The scripted agent (`scripts/v2/webarena_smoke.py`) logs in, opens the Magento review grid and filters it: by the Detail keyword for task 11, by Status=Pending for task 77. It reads `#reviewGrid-total-count` and writes `agent_response.json`. A HAR is recorded with Playwright (`record_har_path`), since the evaluator reads `network.har` too.

- `correct` mode writes the value read from the UI.
- `wrong` mode writes that value +1. It is a negative control, not a model error.

Commands (repo root):

```bash
python3 scripts/v2/webarena_smoke.py --mode correct --out runs/v2-wa/out --results results/v2/webarena_smoke_correct.json
python3 scripts/v2/webarena_smoke.py --mode wrong   --out runs/v2-wa/out --results results/v2/webarena_smoke_wrong.json
cd runs/v2-wa
venv/bin/webarena-verified eval-tasks --task-ids 11,77 --output-dir out/correct
venv/bin/webarena-verified eval-tasks --task-ids 11,77 --output-dir out/wrong
```

Output layout the evaluator expects: `out/<mode>/<task_id>/{agent_response.json, network.har}`. Results go to `out/<mode>/<task_id>/eval_result.json`.

| Task | Mode | UI value | Answer written | Native eval `status` | `score` |
|---|---|---|---|---|---|
| 11 | correct | 6 | `[6]` | success | **1.0** |
| 11 | wrong | 6 | `[7]` | failure | **0.0** |
| 77 | correct | 5 | `[5]` | success | **1.0** |
| 77 | wrong | 5 | `[6]` | failure | **0.0** |

Timings (second clean run, from `results/v2/webarena_smoke_*.json`):

| Task | Mode | Login | Task steps | Total |
|---|---|---|---|---|
| 11 | correct | 2.6 s | 1.5 s | 4.2 s |
| 77 | correct | 1.9 s | 1.2 s | 3.2 s |
| 11 | wrong | 1.3 s | 1.1 s | — |
| 77 | wrong | 1.2 s | 1.1 s | — |

Each task runs in its own browser context, with a fresh login. Both modes were run on the same site state.

## 3. AXTree size (start page, approximate)

Measured with Playwright's `aria_snapshot()` of `body` (`scripts/v2/wa_ax_size.py`). Tokens are estimated as chars/4. Results are in `results/v2/webarena_ax_size.json`.

| Page | URL | Chars | Tokens (~chars/4) |
|---|---|---|---|
| Start URL (root, pre-login) | `http://localhost:7780/` | 6,976 | **~1,744** |
| Admin login | `/admin` | 553 | ~138 |
| Dashboard (after login) | `/admin/admin/dashboard/` | 7,389 | ~1,847 |
| Reviews grid (task 11/77 page) | `/admin/review/product/index/` | 18,246 | ~4,561 |

**Caveat:** this is Playwright's aria snapshot, not BrowserGym's AXTree. BrowserGym is not installed on the M5, and its format adds `bid` attributes and more structure. Expect it to be larger, perhaps 1.5–2×. This needs to be measured with BrowserGym before using these numbers for the context budget.

## 4. Deviations from the plan / blockers

- **Not BrowserGym.** The driver is Playwright directly, with the host Python 3.14 and the cached `chromium_headless_shell-1217`. The Playwright in that environment expects another build, so the launch uses an explicit `executable_path`. The `tiny-eyes-env` image was not used. The spec says BrowserGym is the primary observation layer, so the next step is to measure the same pages with BrowserGym's AXTree.
- **Container started with `docker run`, not `webarena-verified env start`.** That command controls the local Docker, and the Mac that runs the container is remote. I used the same image, ports and env var as the package's config. The documented command should work once `DOCKER_HOST` points to the 2019 Mac.
- **The "wrong" response is synthetic.** It proves the evaluator scores a wrong answer as 0, not that a real agent fails this way.
- **Only 2 read-only tasks, both simple counts on one grid.** They do not exercise navigation, multi-step plans, or pages with many elements. Coverage is minimal.
- **Stray files:** an early `scripts/v2/wa_probe.py` and `wa_explore.py` were exploration only and were removed. The `runs/v2-wa/out/` HAR files are about 1.4 MB each and are local artifacts.

## 5. Files

- `scripts/v2/webarena_smoke.py`: scripted agent, answer writer, HAR recorder, timings.
- `scripts/v2/wa_ax_size.py`: AXTree size per page.
- `results/v2/webarena_smoke_correct.json`, `results/v2/webarena_smoke_wrong.json`: per-task timings and answers.
- `results/v2/webarena_ax_size.json`: AXTree sizes.
- `runs/v2-wa/out/{correct,wrong}/{11,77}/`: `agent_response.json`, `network.har`, `eval_result.json`.
